/* Optional word timing. The CTC path aligns the recognized text at 80 ms.
 * The boundary network refines those anchors on the original 10 ms grid. */
#include "internal.h"
#include <locale.h>
#include <math.h>
#include <string.h>
#include <wctype.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif

void timing_forward(cohere_ctx *m, int layer, int steps, int frames) {
    timing *h = m->times;
    device *d = m->dev;
    if (layer == 8) {
        linear(d, m->sub2, m->x, h->ctc, steps, CTC_PAD, m->width);
        dev_read(d, h->scores, m->sub2, steps * CTC_PAD);
    }
    if (layer != (m->nenc == 24 ? 18 : 24)) return;
    /* The main encoder needs only x across this call. Reuse its large
     * subsampler and MLP workspaces for the dilated boundary network. */
    int count = frames * 256;
    linear(d, m->z, m->x, h->enc, steps, 256, m->width);
    launch(d, WINDOW, m->sub1, m->mel, NULL, NULL, frames * 640, 128, frames, 1);
    linear(d, h->hidden, m->sub1, h->mel, frames, 256, 640);
    launch(d, ADD_SUB, h->hidden, m->z, h->sub, NULL, count, 0, 0, 0);
    for (int i = 0; i < 4; i++) {
        launch(d, GROUP_NORM, m->u, h->hidden, h->norm[i], h->offset[i], count, 0, 0, 0);
        launch(d, WINDOW, m->sub1, m->u, NULL, NULL, count * 5, 256, frames, 1 << i);
        linear(d, m->v, m->sub1, h->conv[i].w, frames, 256, 1280);
        launch(d, GELU, m->v, m->v, h->conv[i].b, NULL, count, 0, 0, 0);
        linear(d, m->u, m->v, h->point[i].w, frames, 256, 256);
        launch(d, RESIDUAL, h->hidden, m->u, h->point[i].b, NULL, count, 256, 0, 1);
    }
    linear(d, m->u, h->hidden, h->classifier, frames, 32, 256);
    dev_read(d, h->boundaries, m->u, frames * 32);
}

enum { TABLE = 65536, MAX_LABELS = 2 * MAX_STEPS };
typedef struct {
    int a, b, id, rank;
} merge;
typedef struct bpe {
    char *tokens[BLANK + 1];
    unsigned short lookup[TABLE];
    merge pairs[TABLE];
    locale_t locale;
} bpe;
int bpe_init(timing *h) {
    bpe *b = h->bpe = calloc(1, sizeof(bpe));
    if (!b) return 0;
    b->locale = newlocale(LC_CTYPE_MASK, "C.UTF-8", NULL);
    if (!b->locale) b->locale = newlocale(LC_CTYPE_MASK, "en_US.UTF-8", NULL);
    return b->locale != NULL;
}
void bpe_free(timing *h) {
    bpe *b = h->bpe;
    if (!b) return;
    if (b->locale) freelocale(b->locale);
    for (int i = 0; i <= BLANK; i++) free(b->tokens[i]);
    free(b);
}
static unsigned slot(bpe *b, const char *s) {
    unsigned code = 2166136261u;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) code = (code ^ *p) * 16777619u;
    unsigned i = code % TABLE;
    while (b->lookup[i] && strcmp(b->tokens[b->lookup[i] - 1], s)) i = (i + 1) % TABLE;
    return i;
}
static int token(bpe *b, const char *s) {
    return (int)b->lookup[slot(b, s)] - 1;
}
int bpe_token(timing *h, const char *name, int id) {
    bpe *b = h->bpe;
    unsigned i = slot(b, name);
    if (b->lookup[i] || b->tokens[id]) return 0;
    b->lookup[i] = id + 1;
    b->tokens[id] = strdup(name);
    return b->tokens[id] != NULL;
}
static merge *pair_slot(bpe *b, int left, int right) {
    unsigned i = ((unsigned)left * 4099u + (unsigned)right * 251u) % TABLE;
    while (b->pairs[i].rank && (b->pairs[i].a != left || b->pairs[i].b != right))
        i = (i + 1) % TABLE;
    return b->pairs + i;
}
int bpe_merge(timing *h, const char *left, const char *right, int rank) {
    bpe *b = h->bpe;
    char joined[512];
    snprintf(joined, sizeof joined, "%s%s", left, right);
    int x = token(b, left), y = token(b, right), z = token(b, joined);
    if (x < 0 || y < 0 || z < 0 || rank >= 30000) return 0;
    *pair_slot(b, x, y) = (merge){x, y, z, rank + 1};
    return 1;
}

static unsigned codepoint(const char **ptr) {
    const unsigned char *p = (const unsigned char *)*ptr;
    unsigned u = *p++;
    int n = u < 128 ? 0 : u < 224 ? 1 : u < 240 ? 2 : 3;
    if (n) u &= (1u << (6 - n)) - 1;
    for (int i = 0; i < n; i++) {
        if ((*p & 192) != 128) {
            u = 0xfffd;
            break;
        }
        u = u * 64 + (*p++ & 63);
    }
    *ptr = (const char *)p;
    return u;
}
static int utf8(char *p, unsigned u) {
    int length = u < 128 ? 1 : u < 2048 ? 2 : u < 65536 ? 3 : 4;
    p[length] = 0;
    for (int i = length - 1; i > 0; i--) {
        p[i] = (char)(128 | (u & 63));
        u >>= 6;
    }
    p[0] = (char)(u | (length == 1 ? 0 : length == 2 ? 192 : length == 3 ? 224 : 240));
    return length;
}
int mostly_cjk(const char *text) {
    int script = 0, other = 0;
    while (*text) {
        unsigned u = codepoint(&text);
        if ((u >= 0x3040 && u <= 0x30ff) || (u >= 0x3400 && u <= 0x9fff) ||
            (u >= 0x20000 && u <= 0x2ffff))
            script++;
        else if ((u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') || u >= 0xa0)
            other++;
    }
    return script > other;
}

/* Case-fold the transcript, discard punctuation except decimal points, then
 * apply the alignment tokenizer's ranked BPE merges within each word. */
static int labels(bpe *b, const char *word, int *out, int space) {
    int seq[4096] = {BLANK}, n = 1;
    unsigned prev = 0;
    while (*word) {
        unsigned u = codepoint(&word);
        if (u >= 0xff01 && u <= 0xff5e) u -= 0xfee0;
        u = towlower_l(u, b->locale);
        if (u == 0x3c2) u = 0x3c3;
        const char *peek = word;
        if ((u == '.' || u == 0x66b) && iswdigit_l(prev, b->locale) && *peek &&
            iswdigit_l(codepoint(&peek), b->locale))
            u = '.';
        else if (!iswalnum_l(u, b->locale) && !(u >= 0x300 && u < 0x370) &&
                 !(u >= 0x64b && u <= 0x65f))
            continue;
        prev = u;
        if (n > 4090) return -1;
        if (u == 0xdf) {
            seq[n++] = token(b, "s");
            seq[n++] = token(b, "s");
            continue;
        }
        char bytes[5];
        int len = utf8(bytes, u), id = token(b, bytes);
        if (id >= 0)
            seq[n++] = id;
        else
            for (int j = 0; j < len; j++) seq[n++] = 1 + (unsigned char)bytes[j];
    }
    while (n > 1) {
        int at = -1, rank = INT32_MAX, replacement = 0;
        for (int i = 1; i < n; i++) {
            merge *m = pair_slot(b, seq[i - 1], seq[i]);
            if (m->rank && m->rank < rank) {
                rank = m->rank;
                at = i;
                replacement = m->id;
            }
        }
        if (at < 0) break;
        seq[at - 1] = replacement;
        memmove(seq + at, seq + at + 1, (n - at - 1) * sizeof(int));
        n--;
    }
    int used = 0;
    for (int i = 0; i < n; i++)
        if (seq[i] != BLANK) {
            if (used == space || seq[i] < 0) return -1;
            out[used++] = seq[i];
        }
    return used;
}

typedef struct {
    char *name;
    int first, last;
    int start, end;
} word;

enum { STEP = 8, RADIUS = 48, MIN_DURATION = 6 };

/* Every path emits exactly one label (or blank) per frame, so the common
 * log-softmax denominator cancels. Store only a two-bit transition per
 * state in a byte, and keep two rows of scores. */
static int anchors(timing *h, const int *ids, int count, int frames, int *start, int *stop) {
    int needed = count;
    for (int i = 1; i < count; i++) needed += ids[i] == ids[i - 1];
    int split = needed > frames ? 2 : 1, time = frames * split;
    if (needed > time) return 0;
    int states = 2 * count + 1;
    unsigned char *path = malloc((size_t)time * states);
    if (!path) return 0;
    float table[2][MAX_LABELS * 2 + 1];
    for (int j = 0; j < states; j++) table[0][j] = j ? -INFINITY : 0;
    for (int t = 0; t < time; t++) {
        float *prev = table[t % 2], *cur = table[(t + 1) % 2];
        float *logits = h->scores + (t / split) * CTC_PAD;
        for (int j = 0; j < states; j++) {
            int id = j % 2 ? ids[j / 2] : BLANK, move = 0;
            if (j && prev[j - 1] > prev[j]) move = 1;
            if (j >= 3 && j % 2 && id != ids[j / 2 - 1] && prev[j - 2] > prev[j - move]) move = 2;
            path[t * states + j] = move;
            cur[j] = prev[j - move] + (logits[id] + h->ctc_bias[id]);
        }
    }
    float *end = table[time % 2];
    int state = states - 1;
    if (end[state - 1] > end[state]) state--;
    for (int t = time - 1; t >= 0; t--) {
        if (state % 2) {
            int i = state / 2;
            start[i] = t * (STEP / split);
            if (!stop[i]) stop[i] = (t + 1) * (STEP / split);
        }
        state -= path[t * states + state];
    }
    free(path);
    return split;
}

static double boundary_logit(const timing *h, int frames, int t, int end) {
    int pos = t == frames ? frames - 1 : t;
    return h->boundaries[pos * 32 + end] + h->out_bias[end];
}

static double boundary_score(double prev, double logit, int distance) {
    return prev - log1p(exp(-logit)) - .05 * distance;
}

/* Constrained maximum-score boundary path. A running maximum gives linear
 * work in the 97-position search window, including the minimum duration. */
static int refine(timing *h, int frames, word *words, int nw) {
    enum { RANGE = 2 * RADIUS + 1 };
    int *trace = malloc((size_t)2 * nw * RANGE * sizeof(int));
    if (!trace) return 0;
    double scores[2][RANGE];
    int low[2 * MAX_LABELS], last = -1, winning = -1;
    for (int i = 0; i < 2 * nw; i++) {
        int anchor = i % 2 ? words[i / 2].end : words[i / 2].start;
        int left = anchor > RADIUS ? anchor - RADIUS : 0;
        int right = anchor + RADIUS < frames ? anchor + RADIUS : frames;
        low[i] = left;
        double best = i ? -INFINITY : 0, top = -INFINITY;
        int at = -1, j = i ? low[i - 1] : 0;
        for (int t = left; t <= right; t++) {
            if (i) {
                for (; j <= last && j <= t - (i % 2 ? MIN_DURATION : 0); j++) {
                    double v = scores[(i - 1) % 2][j - low[i - 1]];
                    if (v >= best) {
                        best = v;
                        at = j;
                    }
                }
            }
            double logit = boundary_logit(h, frames, t, i % 2);
            double val = boundary_score(best, logit, abs(t - anchor));
            scores[i % 2][t - left] = val;
            trace[i * RANGE + t - left] = at;
            if (val > top) {
                top = val;
                winning = t;
            }
        }
        if (!isfinite(top)) {
            free(trace);
            return 0;
        }
        last = right;
    }
    for (int i = nw * 2 - 1; i >= 0; i--) {
        if (i % 2)
            words[i / 2].end = winning;
        else
            words[i / 2].start = winning;
        winning = trace[i * RANGE + winning - low[i]];
    }
    free(trace);
    return 1;
}

/* Count labels that beat blank. The earliest first label and latest last
 * label must leave room for all intervening labels to bracket a word. */
static int support(const timing *h, const int *ids, int n, int from, int to, int *bracketed) {
    int count = 0, first = to / STEP, last = -1;
    for (int i = 0; i < n; i++) {
        int id = ids[i], seen = 0;
        for (int t = from / STEP; t < to / STEP; t++) {
            const float *row = h->scores + t * CTC_PAD;
            if (row[id] + h->ctc_bias[id] > row[BLANK] + h->ctc_bias[BLANK]) {
                seen = 1;
                if (i == 0) first = t;
                if (i != n - 1) break;
                last = t;
            }
        }
        count += seen;
    }
    *bracketed = last - first + 1 >= n;
    return count;
}

/* Omitted speech can take some labels of a word across a pause. Only
 * reconsider a single gap that the two refinement windows cannot bridge. */
static void correct_gap(const timing *h, int frames, const int *ids, const int *start,
                        const int *stop, word *w) {
    int first = w->first, last = w->last, gap = 0;
    for (int i = first + 1; i <= last; i++) {
        if (start[i] - stop[i - 1] <= 2 * RADIUS) continue;
        if (gap) return;
        gap = i;
    }
    if (!gap) return;

    /* Compare the same labels on both sides. A repeated label could
     * count the same acoustic evidence twice. */
    for (int i = first; i <= last; i++)
        for (int j = first; j < i; j++)
            if (ids[i] == ids[j]) return;

    int n = last - first + 1, left_edges, right_edges;
    int left = support(h, ids + first, n, start[first], stop[gap - 1] + RADIUS, &left_edges);
    int right = support(h, ids + first, n, start[gap] - RADIUS, stop[last], &right_edges);
    if (left == right && left_edges == right_edges) return;
    int end = left == right ? left_edges : left > right;

    /* A lone label can be part of a word interrupted by a pause. Require
     * both endpoints on the chosen side in that case or if it is short. */
    int span = end ? stop[gap - 1] - start[first] : stop[last] - start[gap];
    if ((gap == first + 1 || gap == last || span < STEP * n) && !(end ? left_edges : right_edges))
        return;

    /* Reserve a CTC frame per displaced label, keeping the windows apart. */
    int extra = STEP * (end ? last - gap + 1 : gap - first);
    if (start[gap] - stop[gap - 1] - extra <= 2 * RADIUS) return;

    /* Require the boundary head to agree. Moving only inward after
     * refinement preserves both neighbors and the opposite boundary. */
    int *edge = end ? &w->end : &w->start;
    int old = end ? stop[last] : start[first];
    double logit = boundary_logit(h, frames, *edge, end);
    if (logit >= 0) return;
    double best = boundary_score(0, logit, abs(*edge - old));
    int anchor = end ? stop[gap - 1] + extra : start[gap] - extra;
    int lo = w->start + (end ? MIN_DURATION : 1);
    int hi = w->end - (end ? 1 : MIN_DURATION);
    int at = *edge;
    for (int t = anchor - RADIUS; t <= anchor + RADIUS; t++) {
        if (t < lo || t > hi) continue;
        double value = boundary_score(0, boundary_logit(h, frames, t, end), abs(t - anchor));
        if (value > best) {
            best = value;
            at = t;
        }
    }
    if (boundary_logit(h, frames, at, end) > 0) *edge = at;
}

int align_words(cohere_ctx *m, const cohere_options *opts, const char *text, const int *pieces,
                int npieces, int lang, int frames, double offset) {
    if (!*text) return 1;
    int cjk = lang == 50 || lang == 98 || (lang == 21 && mostly_cjk(text));
    char *copy = strdup(text);
    if (!copy) return 0;
    word words[MAX_LABELS];
    int ids[MAX_LABELS], nw = 0, n = 0;
    int pos = 0, idx = 0;
    while (text[pos]) {
        while (text[pos] == ' ') pos++;
        if (!text[pos]) break;
        int end = pos;
        if (cjk) {
            int skip = 0;
            while (idx < npieces && end <= pos) {
                int boundary = pieces[idx++];
                skip = boundary < 0;
                end = skip ? -1 - boundary : boundary;
            }
            if (end <= pos) break;
            if (skip) {
                pos = end;
                continue;
            }
        } else
            while (text[end] && text[end] != ' ') end++;
        /* Use one independent string for adjacent pieces without spaces. */
        char saved = copy[end];
        copy[end] = 0;
        int got = labels(m->times->bpe, copy + pos, ids + n, MAX_LABELS - n);
        if (got < 0) goto fail;
        if (got) {
            char *name = strdup(copy + pos);
            if (!name) goto fail;
            words[nw++] = (word){name, n, n + got - 1, 0, 0};
            n += got;
        }
        copy[end] = saved;
        pos = end;
    }
    if (n) {
        int start[MAX_LABELS] = {0}, stop[MAX_LABELS] = {0};
        int split = anchors(m->times, ids, n, (frames + STEP - 1) / STEP, start, stop);
        if (!split) goto fail;
        for (int i = 0; i < nw; i++) {
            words[i].start = start[words[i].first];
            words[i].end = stop[words[i].last];
        }
        int check_gaps = refine(m->times, frames, words, nw) && split == 1;
        for (int i = 0; i < nw; i++) {
            word w = words[i];
            if (check_gaps) correct_gap(m->times, frames, ids, start, stop, &w);
            opts->word(w.name, offset + w.start * .01, offset + fmin(w.end, frames) * .01,
                       opts->userdata);
        }
    }
    for (int i = 0; i < nw; i++) free(words[i].name);
    free(copy);
    return 1;
fail:
    for (int i = 0; i < nw; i++) free(words[i].name);
    free(copy);
    fprintf(stderr, "Cannot align transcript to available frames\n");
    return 0;
}
