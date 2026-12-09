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
    int h = MAX_STEPS * m->width;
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
    } else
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
typedef struct {
    size_t scanned;
    int voiced, quiet;
    double peak_power;
} pause_search;

/* Inspect each 10 ms frame once. After 120 ms of voiced frames, look for
 * 300 ms below both -40 dBFS and 20 dB under the peak frame power.
 * The ordinary segment limit and EOF still deliver quiet or continuous speech. */
static int microphone_pause(pause_search *p, const float *pcm, size_t n) {
    const int frame = RATE / 100;
    while (p->scanned + frame <= n) {
        double power = 0;
        for (int i = 0; i < frame; i++) {
            double v = pcm[p->scanned + i];
            power += v * v;
        }
        power /= frame;
        p->scanned += frame;
        p->peak_power = fmax(p->peak_power, power);
        if (power >= fmax(1e-5, p->peak_power * .02)) p->voiced++;
        if (p->voiced >= 12 && power < fmin(1e-4, p->peak_power * .01))
            p->quiet++;
        else
            p->quiet = 0;
        if (p->quiet >= 30 && p->scanned >= RATE / 2) return (int)p->scanned;
    }
    return 0;
}

static char *run(cohere_ctx *m, const float *pcm, size_t n, cohere_reader reader, void *reader_data,
                 const cohere_options *opts, cohere_stats *stats, int detect_pauses) {
    cohere_options defaults = {0};
    if (!opts) opts = &defaults;
    int lang = cohere_language_id(opts->language);
    double seg = opts->segment_sec ? opts->segment_sec : 35;
    double win = opts->search_sec ? opts->search_sec : 5;
    if (!m || (opts->word && !m->times) || (!reader && (!pcm || !n)) || lang < 0 ||
        !(seg >= 1 && seg <= 35) || !(win >= 0 && win <= 35))
        return NULL;
    int limit = (int)(seg * RATE), window = (int)(fmin(win, seg / 2) * RATE);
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
        pause_search pause = {0};
        int count = 0;
        /* Look ahead one sample so the last chunk is not cut needlessly. */
        while (!eof) {
            if (detect_pauses && window >= RATE / 5) {
                size_t available = n < (size_t)limit ? n : (size_t)limit;
                count = microphone_pause(&pause, pcm, available);
            }
            if (count || n > (size_t)limit) break;
            size_t space = limit + 1 - n;
            size_t got = reader(buffer + n, space, reader_data);
            if (got > space) goto fail;
            if (!got) eof = 1;
            n += got;
            st.audio_sec += (double)got / RATE;
        }
        if (!n) break;
        if (!count) count = n > (size_t)limit ? quiet_cut(pcm, limit, window) : (int)n;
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
                if (id == 3) break;
                if (!piece(&out, m, id)) goto fail;
                int end = (int)(out.len - start);
                /* Individual fallback bytes have no standalone word in the
                 * processor's Japanese/Chinese piece-level alignment. */
                pieces[npieces++] = (id >= 255 && id <= 510) ? -1 - end : end;
                st.tokens++;
            }
            if (id != 3) {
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
    return run(m, pcm, n, NULL, NULL, opts, stats, 0);
}
char *cohere_transcribe_stream(cohere_ctx *m, cohere_reader reader, void *data,
                               const cohere_options *opts, cohere_stats *stats) {
    return run(m, NULL, 0, reader, data, opts, stats, 0);
}

char *cohere_transcribe_microphone_stream(cohere_ctx *m, cohere_reader reader, void *data,
                                          const cohere_options *opts) {
    return run(m, NULL, 0, reader, data, opts, NULL, 1);
}
