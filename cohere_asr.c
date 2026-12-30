#include "internal.h"
#include <math.h>
#include <string.h>
#include <strings.h>
#include <time.h>

double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
const char *cohere_variant(const cohere_ctx *m) {
    return m->nenc == 24 ? "Transcribe 2 Nano" : "Transcribe 2";
}
const char *cohere_languages(void) {
    return "auto, Arabic (ar), German (de), Greek (el), English (en), Spanish (es), "
           "French (fr), Italian (it), Japanese (ja), Korean (ko), Dutch (nl), "
           "Polish (pl), Portuguese (pt), Vietnamese (vi), Chinese (zh)";
}
int cohere_language_id(const char *s) {
    static const struct {
        const char *code, *name;
        int id;
    } languages[] = {{"ar", "Arabic", 28},      {"de", "German", 76},   {"el", "Greek", 77},
                     {"en", "English", 62},     {"es", "Spanish", 169}, {"fr", "French", 69},
                     {"it", "Italian", 97},     {"ja", "Japanese", 98}, {"ko", "Korean", 110},
                     {"nl", "Dutch", 60},       {"pl", "Polish", 148},  {"pt", "Portuguese", 149},
                     {"vi", "Vietnamese", 194}, {"zh", "Chinese", 50},  {NULL, NULL, 0}};
    if (!s || !strcasecmp(s, "auto")) return 21;
    for (int i = 0; languages[i].code; i++)
        if (!strcasecmp(s, languages[i].code) || !strcasecmp(s, languages[i].name))
            return languages[i].id;
    return -1;
}

#define WORK(ptr, size)                                                                            \
    do {                                                                                           \
        if (!((ptr) = dev_alloc(m->dev, (size), NULL))) goto fail;                                 \
    } while (0)
static cohere_ctx *load(const char *dir, int threads, int timed) {
    if (!dir || threads < 0) return NULL;
    cohere_ctx *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    if (timed) {
        m->times = calloc(1, sizeof(timing));
        if (!m->times) goto fail;
        m->times->scores = malloc(MAX_STEPS * CTC_PAD * sizeof(float));
        m->times->boundaries = malloc(MAX_FRAMES * 32 * sizeof(float));
        if (!m->times->scores || !m->times->boundaries) goto fail;
    }
    m->dev = dev_open(threads);
    if (!m->dev || !load_checkpoint(m, dir)) goto fail;
    dev_weights_done(m->dev);
    m->features = malloc((MAX_FRAMES * BANDS + 35 * RATE) * sizeof(float));
    if (!m->features) goto fail;
    WORK(m->mel, MAX_FRAMES * BANDS);
    if (timed) WORK(m->times->hidden, MAX_FRAMES * WORD_WIDTH);
    WORK(m->sub1, ((MAX_FRAMES + 1) / 2) * 64 * 256);
    WORK(m->sub2, ((MAX_FRAMES + 3) / 4) * 32 * 256);
    /* The encoder and decoder share scratch buffers. The first parallel
     * step can have a full prompt in every slot, wider than Nano's encoder. */
    _Static_assert(MAX_SLOTS * PROMPT <= ROWS_MAX, "prompt batch exceeds row metadata");
    int h = MAX_STEPS * m->width;
    if (h < MAX_SLOTS * PROMPT * DEC) h = MAX_SLOTS * PROMPT * DEC;
    WORK(m->x, h);
    WORK(m->z, h);
    WORK(m->u, 3 * h);
    WORK(m->v, 3 * h);
    WORK(m->q, h);
    WORK(m->k, h);
    WORK(m->val, h);
    WORK(m->att, h);
    WORK(m->projected, MAX_STEPS * DEC);
    WORK(m->logits, VOCAB);
    WORK(m->scores, 8 * MAX_STEPS * MAX_STEPS); /* attention_gemm() */
    for (int i = 0; i < m->ndec; i++) {
        dec_layer *l = m->dec + i;
        WORK(l->key, LIMIT * KV);
        WORK(l->value, LIMIT * KV);
        WORK(l->audio_key, MAX_STEPS * DEC);
        WORK(l->audio_value, MAX_STEPS * DEC);
    }
    if (!dev_sync(m->dev)) goto fail;
    return m;
fail:
    cohere_free(m);
    return NULL;
}
#undef WORK

cohere_ctx *cohere_load(const char *dir, int threads) {
    return load(dir, threads, 0);
}
cohere_ctx *cohere_load_timed(const char *dir, int threads) {
    return load(dir, threads, 1);
}

void cohere_free(cohere_ctx *m) {
    if (!m) return;
    dev_close(m->dev);
    for (int i = 0; i < VOCAB; i++) free(m->vocab[i]);
    if (m->times) {
        bpe_free(m->times);
        free(m->times->scores);
        free(m->times->boundaries);
        free(m->times);
    }
    free(m->features);
    free(m);
}

static void residual(cohere_ctx *m, affine layer, buf input, int rows, int w, int in, int half) {
    linear(m->dev, m->z, input, layer.w, rows, w, in);
    launch(m->dev, RESIDUAL, m->x, m->z, layer.b, NULL, rows * w, w, half, layer.b != NULL);
}
static void feed_forward(cohere_ctx *m, feedforward *f, int rows, int w) {
    device *d = m->dev;
    launch(d, NORM, m->z, m->x, f->norm, NULL, rows, w, 0, 0);
    linear(d, m->u, m->z, f->gate.w, rows, 3 * w, w);
    linear(d, m->v, m->z, f->up.w, rows, 3 * w, w);
    if (f->gate.b) {
        launch(d, BIAS, m->u, m->u, f->gate.b, NULL, rows * 3 * w, 3 * w, 0, 0);
        launch(d, BIAS, m->v, m->v, f->up.b, NULL, rows * 3 * w, 3 * w, 0, 0);
    }
    launch(d, SILU_GATE, m->u, m->u, m->v, NULL, rows * 3 * w, 0, 0, 0);
    /* Only the two Macaron feed-forward branches have half residuals. */
    residual(m, f->down, m->u, rows, w, 3 * w, f->gate.b != NULL);
}
static void self_attention(cohere_ctx *m, attention *a, int rows, int w, dec_layer *cache,
                           int pos) {
    device *d = m->dev;
    int dim = w / 8, heads = cache ? 4 : 8, kv = heads * dim;
    launch(d, NORM, m->z, m->x, a->norm, NULL, rows, w, 0, 0);
    linear(d, m->q, m->z, a->q, rows, w, w);
    linear(d, m->k, m->z, a->k, rows, kv, w);
    linear(d, m->val, m->z, a->v, rows, kv, w);
    launch(d, HEAD_NORM, m->q, m->q, a->qn, NULL, rows * 8, dim, 8, pos);
    launch(d, HEAD_NORM, cache ? cache->key : m->k, m->k, a->kn, NULL, rows * heads, dim, heads,
           pos);
    if (cache) {
        launch(d, CACHE, cache->value, m->val, NULL, NULL, rows * KV, pos * KV, 0, 0);
        launch(d, ATTENTION, m->att, m->q, cache->key, cache->value, rows, pos + rows, dim, heads);
    } else if (!attention_gemm(d, m->att, m->q, m->k, m->val, m->scores, rows, dim, heads))
        launch(d, ATTENTION, m->att, m->q, m->k, m->val, rows, rows, dim, heads);
    residual(m, a->out, m->att, rows, w, w, 0);
}

/* Three 2D stride-2 convolutions. The last two are separable. Restore the
 * checkpoint's channel-major order within each frame before projection. */
static int subsample(cohere_ctx *m, int t) {
    device *d = m->dev;
    int freq = BANDS;
    for (int step = 0; step < 3; step++) {
        int idx = step ? 3 * step - 1 : 0;
        affine f = m->conv[idx];
        int rows = ((t + 1) / 2) * (freq / 2);
        launch(d, SUBSAMPLE, step ? m->sub2 : m->sub1, step ? m->sub1 : m->mel, f.w, f.b,
               rows * 256, t, freq, step ? 256 : 1);
        if (step) {
            affine pw = m->conv[idx + 1];
            linear(d, m->sub1, m->sub2, pw.w, rows, 256, 256);
            launch(d, BIAS_SILU, m->sub1, m->sub1, pw.b, NULL, rows * 256, 256, 0, 0);
        }
        t = (t + 1) / 2;
        freq /= 2;
    }
    launch(d, TRANSPOSE, m->sub2, m->sub1, NULL, NULL, t * 4096, 0, 0, 0);
    linear(d, m->x, m->sub2, m->sub.w, t, m->width, 4096);
    launch(d, BIAS, m->x, m->x, m->sub.b, NULL, t * m->width, m->width, 0, 0);
    return t;
}
static int encode(cohere_ctx *m, const float *pcm, int count, int timed) {
    device *d = m->dev;
    log_mel(m->features, pcm, count);
    dev_write(d, m->mel, m->features, (count / 160) * BANDS);
    int t = subsample(m, count / 160), w = m->width;
    for (int i = 0; i < m->nenc; i++) {
        enc_layer *l = m->enc + i;
        feed_forward(m, &l->ff[0], t, w);
        self_attention(m, &l->self, t, w, NULL, 0);
        launch(d, NORM, m->z, m->x, l->norm, NULL, t, w, 0, 0);
        linear(d, m->u, m->z, l->pw1.w, t, 2 * w, w);
        launch(d, GLU, m->v, m->u, l->pw1.b, NULL, t * w, w, 0, 0);
        launch(d, DEPTH, m->u, m->v, l->dw, l->bias, t * w, w, 0, 0);
        residual(m, l->pw2, m->u, t, w, w, 0);
        feed_forward(m, &l->ff[1], t, w);
        if (timed) timing_forward(m, i, t, count / 160);
    }
    launch(d, NORM, m->z, m->x, m->enc_norm, NULL, t, w, 0, 0);
    linear(d, m->projected, m->z, m->bridge, t, DEC, w);
    /* Cross-attention keys and values do not change during generation. */
    for (int i = 0; i < m->ndec; i++) {
        dec_layer *l = m->dec + i;
        linear(d, l->audio_key, m->projected, l->cross.k, t, DEC, DEC);
        linear(d, l->audio_value, m->projected, l->cross.v, t, DEC, DEC);
        launch(d, HEAD_NORM, l->audio_key, l->audio_key, l->cross.kn, NULL, t * 8, 128, 0, 0);
    }
    return dev_sync(d) ? t : 0;
}
/* Evaluate all prompt rows together. The four-KV-head self-attention
 * masks future positions. Only the last row needs output logits. */
static void decode_step(cohere_ctx *m, int t, const int *tokens, int pos, int rows) {
    device *d = m->dev;
    for (int r = 0; r < rows; r++) embedding(d, m->x, r, m->embedding, tokens[r]);
    for (int i = 0; i < m->ndec; i++) {
        dec_layer *l = m->dec + i;
        self_attention(m, &l->self, rows, DEC, l, pos);
        attention *a = &l->cross;
        launch(d, NORM, m->z, m->x, a->norm, NULL, rows, DEC, 0, 0);
        linear(d, m->q, m->z, a->q, rows, DEC, DEC);
        launch(d, HEAD_NORM, m->q, m->q, a->qn, NULL, rows * 8, 128, 0, 0);
        launch(d, ATTENTION, m->att, m->q, l->audio_key, l->audio_value, rows, t, 128, 8);
        residual(m, a->out, m->att, rows, DEC, DEC, 0);
        feed_forward(m, &l->ff, rows, DEC);
    }
    launch(d, NORM, m->z, m->x, m->dec_norm, NULL, 1, DEC, (rows - 1) * DEC, 0);
    linear(d, m->logits, m->z, m->embedding, 1, VOCAB, DEC);
}
static int decode(cohere_ctx *m, int t, const int *prompt, int token, int pos) {
    device *d = m->dev;
    if (pos == PROMPT - 1)
        decode_step(m, t, prompt, 0, PROMPT);
    else if (!dev_replay(d, token, pos, t)) {
        decode_step(m, t, &token, pos, 1);
        if (!dev_commit(d)) decode_step(m, t, &token, pos, 1);
    }
    return top_token(d, m->logits);
}

typedef struct {
    char *text;
    size_t len, capacity;
    const cohere_options *opts;
    int first, space;
    unsigned char pending[5];
    int have, need;
} output;
static int append(output *out, const char *s) {
    if (out->first && *s == ' ') s++;
    if (!*s) return 1;
    size_t n = strlen(s);
    if (out->len + n + 2 > out->capacity) {
        size_t cap = 2 * (out->len + n + 2);
        char *tmp = realloc(out->text, cap);
        if (!tmp) return 0;
        out->text = tmp;
        out->capacity = cap;
    }
    size_t start = out->len;
    if (out->first && out->space && out->len && out->text[out->len - 1] != ' ' && *s != ' ')
        out->text[out->len++] = ' ';
    out->first = 0;
    memcpy(out->text + out->len, s, n + 1);
    out->len += n;
    if (out->opts->emit) out->opts->emit(out->text + start, out->opts->userdata);
    return 1;
}
static int piece(output *out, cohere_ctx *m, int id) {
    /* Hold byte fallback tokens until the callback can receive a complete
     * Unicode scalar. A malformed sequence becomes U+FFFD. */
    if (id < 255) return 1;
    if (id > 510) {
        if (out->have && !append(out, "�")) return 0;
        out->have = 0;
        return append(out, m->vocab[id]);
    }
    unsigned char c = id - 255;
    if (out->have && (c & 192) != 128) {
        out->have = 0;
        if (!append(out, "�")) return 0;
    }
    if (!out->have) {
        if (!c || (c >= 128 && c < 194) || c > 244) return append(out, "�");
        out->need = c < 128 ? 1 : c < 224 ? 2 : c < 240 ? 3 : 4;
    }
    out->pending[out->have++] = c;
    if (out->have < out->need) return 1;
    out->pending[out->have] = 0;
    out->have = 0;
    unsigned a = out->pending[0], b = out->pending[1];
    if ((a == 224 && b < 160) || (a == 237 && b >= 160) || (a == 240 && b < 144) ||
        (a == 244 && b >= 144))
        return append(out, "�");
    return append(out, (char *)out->pending);
}
static int quiet_cut(const float *samples, int end, int window) {
    if (window < 3200) return end;
    int best = end - window;
    double lowest = INFINITY;
    for (int i = best; i + 1600 < end; i += 1600) {
        double energy = 0;
        for (int j = 0; j < 1600; j++) energy += samples[i + j] * samples[i + j];
        if (energy < lowest) {
            lowest = energy;
            best = i;
        }
    }
    return best;
}
/* Parallel decoding of one recording. The quiet cuts depend only on the
 * samples, so all chunks are known up front. Up to `slots` chunks decode
 * together: each decoder step evaluates every running chunk, and a slot
 * that finishes takes the next chunk after its encoder pass. A chunk's text
 * and word times are built as run() builds them, then emitted in chunk
 * order as soon as all earlier chunks are complete. */
typedef struct {
    char *text;
    double start, end;
} timed_word;
typedef struct {
    size_t start;
    int count, done, nwords, capacity, failed;
    char *text;
    timed_word *words;
} chunk;
typedef struct {
    int chunk, pos, last, frames, nids;
    int ids[LIMIT];
    float *scores, *boundaries;
} decoder_slot;

static int parallel_init(cohere_ctx *m, int slots) {
    if (m->slots) return 1;
    for (int i = 0; i < m->ndec; i++)
        if (!(m->slot_key[i] = dev_alloc(m->dev, (size_t)slots * LIMIT * KV, NULL)) ||
            !(m->slot_value[i] = dev_alloc(m->dev, (size_t)slots * LIMIT * KV, NULL)) ||
            !(m->slot_audio_key[i] = dev_alloc(m->dev, (size_t)slots * MAX_STEPS * DEC, NULL)) ||
            !(m->slot_audio_value[i] = dev_alloc(m->dev, (size_t)slots * MAX_STEPS * DEC, NULL)))
            return 0;
    if (!(m->slot_logits = dev_alloc(m->dev, (size_t)slots * VOCAB, NULL))) return 0;
    m->slots = slots;
    return 1;
}
/* decode_step() over the uploaded rows. Only the rows in rows_upload()'s
 * selection need logits. */
static int parallel_step(cohere_ctx *m, int rows, int selected, int *ids) {
    device *d = m->dev;
    const int dim = DEC / 8, cache = LIMIT * KV, audio = MAX_STEPS * DEC;
    rows_launch(d, ROW_EMBED, m->x, m->embedding, NULL, NULL, rows, 0, 0, 0);
    for (int i = 0; i < m->ndec; i++) {
        dec_layer *l = m->dec + i;
        attention *a = &l->self;
        launch(d, NORM, m->z, m->x, a->norm, NULL, rows, DEC, 0, 0);
        linear(d, m->q, m->z, a->q, rows, DEC, DEC);
        linear(d, m->k, m->z, a->k, rows, KV, DEC);
        linear(d, m->val, m->z, a->v, rows, KV, DEC);
        rows_launch(d, ROW_HEAD_NORM, m->q, m->q, a->qn, NULL, rows, 8, dim, 0);
        rows_launch(d, ROW_HEAD_NORM, m->slot_key[i], m->k, a->kn, NULL, rows, 4, dim, cache);
        rows_launch(d, ROW_CACHE, m->slot_value[i], m->val, NULL, NULL, rows, KV, 0, cache);
        rows_launch(d, ROW_ATTENTION, m->att, m->q, m->slot_key[i], m->slot_value[i], rows, dim, 4,
                    cache);
        residual(m, a->out, m->att, rows, DEC, DEC, 0);
        a = &l->cross;
        launch(d, NORM, m->z, m->x, a->norm, NULL, rows, DEC, 0, 0);
        linear(d, m->q, m->z, a->q, rows, DEC, DEC);
        launch(d, HEAD_NORM, m->q, m->q, a->qn, NULL, rows * 8, 128, 0, 0);
        rows_launch(d, ROW_ATTENTION, m->att, m->q, m->slot_audio_key[i], m->slot_audio_value[i],
                    rows, 128, 8, audio);
        residual(m, a->out, m->att, rows, DEC, DEC, 0);
        feed_forward(m, &l->ff, rows, DEC);
    }
    rows_launch(d, ROW_GATHER, m->u, m->x, NULL, NULL, selected, DEC, 0, 0);
    launch(d, NORM, m->z, m->u, m->dec_norm, NULL, selected, DEC, 0, 0);
    linear(d, m->slot_logits, m->z, m->embedding, selected, VOCAB, DEC);
    return rows_select(d, m->slot_logits, selected, ids);
}
static int greedy_batch(cohere_ctx *m, decoder_slot *slot, int slots, const int *prompt,
                        int *rows) {
    int ids[MAX_SLOTS], owner[MAX_SLOTS];
    /* A new chunk enters with its prompt rows, a running one with its
     * last token. Each needs the logits of its final row. */
    int *rslot = rows, *rpos = rows + ROWS_MAX, *rtok = rows + 2 * ROWS_MAX,
        *rframes = rows + 3 * ROWS_MAX, *rsel = rows + 4 * ROWS_MAX;
    int nrows = 0, selected = 0;
    for (int s = 0; s < slots; s++) {
        if (slot[s].chunk < 0) continue;
        int first = slot[s].pos, count = first ? 1 : PROMPT;
        for (int j = 0; j < count; j++, nrows++) {
            rslot[nrows] = s;
            rpos[nrows] = first + j;
            rtok[nrows] = first ? slot[s].last : prompt[j];
            rframes[nrows] = slot[s].frames;
        }
        rsel[selected] = nrows - 1;
        owner[selected++] = s;
    }
    if (!rows_upload(m->dev, rows) || !parallel_step(m, nrows, selected, ids)) return 0;
    for (int k = 0; k < selected; k++) {
        decoder_slot *s = slot + owner[k];
        int id = ids[k], pos = s->pos ? s->pos : PROMPT - 1;
        if (id < 0 || id >= VOCAB) return 0;
        s->last = id;
        if (id == EOS) continue;
        if (pos == LIMIT - 2) {
            fprintf(stderr, "Decoder reached the 512-token limit. Try a shorter segment.\n");
            return 0;
        }
        s->ids[s->nids++] = id;
        s->pos = pos + 1;
    }
    return 1;
}

/* The encoder and prompt ran together when each chunk entered its slot.
 * Pack only running chunks. A fresh prompt already has its first choices. */
static int beam_batch(cohere_ctx *m, decoder_slot *slot, int slots, beam_state *beam) {
    beam_input input[MAX_SLOTS];
    beam_choices out[MAX_SLOTS * BEAM_SIZE];
    int n = 0;
    for (int s = 0; s < slots; s++) {
        if (slot[s].chunk >= 0 && beam[s].step) input[n++] = beam[s].path[beam[s].step];
    }
    if (n && !dev_beam.step(m, input, n, out)) return 0;
    int row = 0;
    for (int s = 0; s < slots; s++) {
        if (slot[s].chunk < 0) continue;
        const beam_choices *choices = beam[s].step ? out + BEAM_SIZE * row++ : &beam[s].first;
        int len = beam_advance(beam + s, choices, slot[s].ids);
        if (len < 0) return 0;
        slot[s].last = len ? EOS : 0;
        if (len) slot[s].nids = len - 1;
    }
    return 1;
}

static void keep_word(const char *word, double start, double end, void *arg) {
    chunk *c = arg;
    if (c->nwords == c->capacity) {
        int capacity = c->capacity ? 2 * c->capacity : 64;
        timed_word *tmp = realloc(c->words, capacity * sizeof *tmp);
        if (!tmp) {
            c->failed = 1;
            return;
        }
        c->words = tmp;
        c->capacity = capacity;
    }
    char *text = strdup(word);
    if (!text)
        c->failed = 1;
    else
        c->words[c->nwords++] = (timed_word){text, start, end};
}
/* The text and word times of a finished chunk, as run() builds them. */
static int finish(cohere_ctx *m, const cohere_options *opts, int lang, chunk *c, decoder_slot *s,
                  cohere_stats *st) {
    cohere_options local = *opts;
    local.emit = NULL;
    output out = {.text = calloc(1, 1), .capacity = 1, .opts = &local, .first = 1};
    int pieces[LIMIT], npieces = 0;
    if (!out.text) return 0;
    for (int i = 0; i < s->nids; i++) {
        int id = s->ids[i];
        if (!piece(&out, m, id)) goto fail;
        int end = (int)out.len;
        pieces[npieces++] = (id >= 255 && id <= 510) ? -1 - end : end;
        st->tokens++;
    }
    if (out.have && !append(&out, "�")) goto fail;
    if (opts->word) {
        if (s->scores) {
            memcpy(m->times->scores, s->scores, (size_t)s->frames * CTC_PAD * sizeof(float));
            memcpy(m->times->boundaries, s->boundaries,
                   (size_t)(c->count / 160) * 32 * sizeof(float));
        }
        local.word = keep_word;
        local.userdata = c;
        if (!align_words(m, &local, out.text, pieces, npieces, lang, c->count / 160,
                         (double)c->start / RATE) ||
            c->failed)
            goto fail;
    }
    c->text = out.text;
    c->done = 1;
    return 1;
fail:
    free(out.text);
    return 0;
}
static void release(chunk *c) {
    for (int i = 0; i < c->nwords; i++) free(c->words[i].text);
    free(c->words);
    free(c->text);
    c->words = NULL;
    c->text = NULL;
    c->nwords = 0;
}
/* Join the next complete chunks to the output as run() does. */
static int flush(const cohere_options *opts, int lang, output *out, chunk *chunks, int nchunks,
                 int *emitted) {
    for (; *emitted < nchunks && chunks[*emitted].done; ++*emitted) {
        chunk *c = chunks + *emitted;
        size_t start = out->len;
        out->first = 1;
        if (c->text && !append(out, c->text)) return 0;
        if (lang == 21 && out->len > start) out->space = !mostly_cjk(out->text + start);
        for (int i = 0; i < c->nwords; i++)
            opts->word(c->words[i].text, c->words[i].start, c->words[i].end, opts->userdata);
        release(c);
    }
    return 1;
}
static char *run_parallel(cohere_ctx *m, const float *pcm, size_t n, const cohere_options *opts,
                          cohere_stats *stats, int lang, int limit, int window, int slots) {
    if (slots > MAX_SLOTS) slots = MAX_SLOTS;
    int search = opts->beam_size == BEAM_SIZE;
    if (!search) {
        if (!parallel_init(m, slots)) return NULL;
        if (slots > m->slots) slots = m->slots;
    }
    int timed = opts->word != NULL, nchunks = 0, capacity = 0, emitted = 0, next = 0, active = 0;
    double begin = now_ms();
    cohere_stats st = {.audio_sec = (double)n / RATE};
    output out = {
        .text = calloc(1, 1), .capacity = 1, .opts = opts, .space = lang != 50 && lang != 98};
    chunk *chunks = NULL;
    decoder_slot *slot = NULL;
    beam_state *beam = NULL;
    int *rows = NULL, ok = 0, audible = 0;
    if (!out.text) goto done;
    for (size_t at = 0; at < n;) {
        size_t left = n - at;
        int count = left > (size_t)limit ? quiet_cut(pcm + at, limit, window) : (int)left;
        int sound = 0;
        for (int i = 0; i < count && !sound; i++) sound = pcm[at + i] != 0;
        if (nchunks == capacity) {
            capacity = capacity ? 2 * capacity : 256;
            chunk *tmp = realloc(chunks, capacity * sizeof *tmp);
            if (!tmp) goto done;
            chunks = tmp;
        }
        /* Silent or tiny chunks are complete without decoding, as in run(). */
        chunks[nchunks++] = (chunk){.start = at, .count = count, .done = !sound || count < 320};
        if (!chunks[nchunks - 1].done) audible++;
        at += count;
    }
    st.segments = nchunks;
    if (slots > audible) slots = audible ? audible : 1;
    slot = calloc(slots, sizeof *slot);
    if (search)
        beam = malloc(slots * sizeof *beam);
    else
        rows = malloc(5 * ROWS_MAX * sizeof(int));
    if (!slot || (!beam && !rows)) goto done;
    for (int s = 0; s < slots; s++) {
        slot[s].chunk = -1;
        if (timed && slots > 1 &&
            (!(slot[s].scores = malloc((size_t)MAX_STEPS * CTC_PAD * sizeof(float))) ||
             !(slot[s].boundaries = malloc((size_t)MAX_FRAMES * 32 * sizeof(float)))))
            goto done;
    }
    const int prompt[PROMPT] = {13764, 7, 4, 5, opts->clean ? 222 : 221, lang};
    for (;;) {
        if (!flush(opts, lang, &out, chunks, nchunks, &emitted)) goto done;
        for (int s = 0; s < slots && next < nchunks; s++) {
            if (slot[s].chunk >= 0) continue;
            while (next < nchunks && chunks[next].done) next++;
            if (next == nchunks) break;
            chunk *c = chunks + next;
            double start = now_ms();
            int t = encode(m, pcm + c->start, c->count, timed);
            if (!t) goto done;
            if (!beam) {
                for (int i = 0; i < m->ndec; i++) {
                    size_t offset = (size_t)s * MAX_STEPS * DEC, count = (size_t)t * DEC;
                    dev_copy(m->dev, m->slot_audio_key[i], offset, m->dec[i].audio_key, count);
                    dev_copy(m->dev, m->slot_audio_value[i], offset, m->dec[i].audio_value, count);
                }
            }
            if (slot[s].scores) {
                memcpy(slot[s].scores, m->times->scores, (size_t)t * CTC_PAD * sizeof(float));
                memcpy(slot[s].boundaries, m->times->boundaries,
                       (size_t)(c->count / 160) * 32 * sizeof(float));
            }
            st.encode_ms += now_ms() - start;
            slot[s].chunk = next++;
            slot[s].pos = slot[s].nids = 0;
            slot[s].frames = t;
            if (beam) {
                decode_step(m, t, prompt, 0, PROMPT);
                beam[s].step = 0;
                beam[s].path[0] = (beam_input){.slot = s, .pos = PROMPT - 1, .frames = t};
                if (!dev_beam.prompt(m, slots, &beam[s].path[0], &beam[s].first)) goto done;
            }
            active++;
        }
        if (!active) break;
        if (beam) {
            if (!beam_batch(m, slot, slots, beam)) goto done;
        } else if (!greedy_batch(m, slot, slots, prompt, rows))
            goto done;
        for (int k = 0; k < slots; k++) {
            decoder_slot *s = slot + k;
            if (s->chunk >= 0 && s->last == EOS) {
                if (!finish(m, opts, lang, chunks + s->chunk, s, &st)) goto done;
                s->chunk = -1;
                active--;
            }
        }
    }
    ok = flush(opts, lang, &out, chunks, nchunks, &emitted) && emitted == nchunks;
done:
    for (int c = 0; c < nchunks; c++) release(chunks + c);
    for (int s = 0; slot && s < slots; s++) {
        free(slot[s].scores);
        free(slot[s].boundaries);
    }
    free(chunks);
    free(slot);
    free(beam);
    free(rows);
    if (!ok) {
        free(out.text);
        return NULL;
    }
    st.decode_ms = now_ms() - begin - st.encode_ms;
    if (stats) *stats = st;
    return out.text;
}

static char *run(cohere_ctx *m, const float *pcm, size_t n, cohere_reader reader, void *reader_data,
                 const cohere_options *opts, cohere_stats *stats) {
    cohere_options defaults = {0};
    if (!opts) opts = &defaults;
    int lang = cohere_language_id(opts->language);
    double seg = opts->segment_sec ? opts->segment_sec : 35;
    double win = opts->search_sec ? opts->search_sec : 5;
    if (!m || beam_error(opts, reader != NULL) || (opts->word && !m->times) ||
        (!reader && (!pcm || !n)) || lang < 0 || !(seg >= 1 && seg <= 35) ||
        !(win >= 0 && win <= 35))
        return NULL;
    int limit = (int)(seg * RATE), window = (int)(fmin(win, seg / 2) * RATE);
    int beam = opts->beam_size == BEAM_SIZE;
    int slots = 1;
    if (!reader && opts->parallel != 1 && n > (size_t)limit) {
        int fit = dev_parallel(m, beam ? BEAM_SIZE : 1);
        slots = fit && opts->parallel > 0 ? opts->parallel : fit;
        if (!slots && beam) return NULL;
    }
    if (beam || slots > 1) return run_parallel(m, pcm, n, opts, stats, lang, limit, window, slots);
    cohere_stats st = {.audio_sec = (double)n / RATE};
    output out = {
        .text = calloc(1, 1), .capacity = 1, .opts = opts, .space = lang != 50 && lang != 98};
    if (!out.text) return NULL;
    int prompt[PROMPT] = {13764, 7, 4, 5, opts->clean ? 222 : 221, lang};
    float *buffer = NULL;
    int eof = !reader;
    if (reader) {
        buffer = malloc(((size_t)limit + 1) * sizeof(float));
        if (!buffer) goto fail;
        pcm = buffer;
    }
    size_t processed = 0;
    while (n || !eof) {
        /* Look ahead one sample so the last chunk is not cut needlessly. */
        while (!eof && n <= (size_t)limit) {
            size_t space = limit + 1 - n;
            size_t got = reader(buffer + n, space, reader_data);
            if (got > space) goto fail;
            if (!got) eof = 1;
            n += got;
            st.audio_sec += (double)got / RATE;
        }
        if (!n) break;
        int count = n > (size_t)limit ? quiet_cut(pcm, limit, window) : (int)n;
        int sound = 0;
        for (int i = 0; i < count; i++)
            if (pcm[i] != 0) {
                sound = 1;
                break;
            }
        st.segments++;
        if (sound && count >= 320) {
            double begin = now_ms();
            int t = encode(m, pcm, count, opts->word != NULL);
            if (!t) goto fail;
            double mid = now_ms();
            st.encode_ms += mid - begin;
            int id = 0, pieces[LIMIT], npieces = 0;
            size_t start = out.len;
            out.first = 1;
            for (int pos = PROMPT - 1; pos < LIMIT - 1; pos++) {
                id = decode(m, t, prompt, id, pos);
                if (id < 0 || id >= VOCAB) goto fail;
                if (id == EOS) break;
                if (!piece(&out, m, id)) goto fail;
                int end = (int)(out.len - start);
                /* Individual fallback bytes have no standalone word in the
                 * processor's Japanese/Chinese piece-level alignment. */
                pieces[npieces++] = (id >= 255 && id <= 510) ? -1 - end : end;
                st.tokens++;
            }
            if (id != EOS) {
                fprintf(stderr, "Decoder reached the 512-token limit. Try a shorter segment.\n");
                goto fail;
            }
            if (out.have && !append(&out, "�")) goto fail;
            out.have = 0;
            if (lang == 21 && out.len > start) out.space = !mostly_cjk(out.text + start);
            if (opts->word && !align_words(m, opts, out.text + start, pieces, npieces, lang,
                                           count / 160, (double)processed / RATE))
                goto fail;
            st.decode_ms += now_ms() - mid;
        }
        processed += count;
        n -= count;
        if (reader)
            memmove(buffer, buffer + count, n * sizeof(float));
        else
            pcm += count;
    }
    if (!st.segments) goto fail;
    free(buffer);
    if (stats) *stats = st;
    return out.text;
fail:
    free(buffer);
    free(out.text);
    return NULL;
}

char *cohere_transcribe(cohere_ctx *m, const float *pcm, size_t n, const cohere_options *opts,
                        cohere_stats *stats) {
    return run(m, pcm, n, NULL, NULL, opts, stats);
}
char *cohere_transcribe_stream(cohere_ctx *m, cohere_reader reader, void *data,
                               const cohere_options *opts, cohere_stats *stats) {
    return run(m, NULL, 0, reader, data, opts, stats);
}
