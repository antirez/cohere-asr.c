/* Optional hotwords: names and terms that greedy decoding should prefer.
 * Before each choice, a token that starts a term gets `boost` added to its
 * logit, a token that continues a term the text has already begun gets
 * twice that, and one that does both gets the sum. The decoder conditions
 * on its own output: a started term needs the larger bonus to be completed,
 * while a large one for first tokens makes the text loop. Only the index
 * and bonus of the affected logits are sent to the device. The 1:2 ratio
 * follows CrispASR. */
#include "internal.h"
#include <string.h>

enum { TERM = 256, TERM_TOKENS = 4096 };
typedef struct {
    const char *text;
    int id;
} entry;
struct hotwords {
    double boost;
    int tokens[TERM_TOKENS + TERM + 1], count; /* each term is preceded by its length */
    int npairs;
    entry sorted[VOCAB];
    unsigned char gain[VOCAB]; /* 1 starts a term, 2 continues one; zero between calls */
    float pairs[2 * MAX_SLOTS * TERM_TOKENS];
};

static int by_text(const void *a, const void *b) {
    return strcmp(((const entry *)a)->text, ((const entry *)b)->text);
}
static int lookup(const hotwords *h, const char *s, int n) {
    char text[TERM + 1];
    memcpy(text, s, n);
    text[n] = 0;
    entry key = {text, 0}, *e = bsearch(&key, h->sorted, VOCAB, sizeof key, by_text);
    return e ? e->id : -1;
}
/* The tokenizer is a ranked BPE whose ids follow the merge order: joining
 * the pair with the lowest id first needs no merge table. Characters
 * outside the vocabulary become byte tokens. */
static int encode_term(const hotwords *h, const char *s, int bytes, int *out) {
    int at[TERM + 1], n = 0, used = 0;
    for (int i = 0; i < bytes; i++)
        if ((s[i] & 192) != 128) at[n++] = i;
    at[n] = bytes;
    for (;;) {
        int best = VOCAB, where = 0;
        for (int i = 0; i + 1 < n; i++) {
            int id = lookup(h, s + at[i], at[i + 2] - at[i]);
            if (id >= 0 && id < best) {
                best = id;
                where = i;
            }
        }
        if (best == VOCAB) break;
        n--;
        memmove(at + where + 1, at + where + 2, (n - where) * sizeof *at);
    }
    for (int i = 0; i < n; i++) {
        int id = lookup(h, s + at[i], at[i + 1] - at[i]);
        if (id >= 0)
            out[used++] = id;
        else
            for (int j = at[i]; j < at[i + 1]; j++) out[used++] = 255 + (unsigned char)s[j];
    }
    /* Without a joined form (" 東京", " Łódź") the space is a token of its
     * own. Prefer the term, not the space. */
    if (used > 1 && *out == 13764) memmove(out, out + 1, --used * sizeof *out);
    return used;
}
/* One term per line, encoded as the decoder writes it: after a space. */
static int encode_list(hotwords *h, const char *s) {
    if (!strncmp(s, "\xEF\xBB\xBF", 3)) s += 3; /* byte order mark */
    while (*s) {
        char term[TERM];
        int n = 0;
        for (; *s && *s != '\n'; s++) {
            if (strchr(" \t\r", *s)) continue;
            int space = !n || strchr(" \t\r", s[-1]);
            if (n + space >= TERM) return 0;
            if (space) term[n++] = ' ';
            term[n++] = *s;
        }
        if (*s) s++;
        if (!n) continue;
        int *out = h->tokens + h->count;
        *out = encode_term(h, term, n, out + 1);
        h->count += 1 + *out;
        if (h->count > TERM_TOKENS) return 0;
    }
    return 1;
}
int hotwords_init(cohere_ctx *m, const cohere_options *opts) {
    hotwords *h = m->hot;
    if (h) h->count = h->npairs = 0;
    if (!opts->hotwords) return 1;
    if (!(opts->hotword_boost >= 0 && opts->hotword_boost <= 100)) return 0;
    if (!h) {
        if (!(h = m->hot = calloc(1, sizeof *h))) return 0;
        for (int i = 0; i < VOCAB; i++) h->sorted[i] = (entry){m->vocab[i], i};
        qsort(h->sorted, VOCAB, sizeof *h->sorted, by_text);
    }
    if (!m->bonus && !(m->bonus = dev_alloc(m->dev, sizeof h->pairs / sizeof(float), NULL)))
        return 0;
    h->boost = opts->hotword_boost ? opts->hotword_boost : 1;
    if (encode_list(h, opts->hotwords)) return 1;
    fprintf(stderr, "Hotwords exceed %d tokens (one extra per term) or %d bytes in one line\n",
            TERM_TOKENS, TERM - 1);
    return 0;
}
/* Queue the bonuses for one row of logits, given the n tokens decoded so far. */
void hotwords_add(cohere_ctx *m, int row, const int *ids, int n) {
    hotwords *h = m->hot;
    if (!h || !h->count) return;
    int first = h->npairs;
    for (const int *t = h->tokens; t < h->tokens + h->count; t += 1 + *t)
        for (int k = 0; k < *t && k <= n; k++) {
            if (memcmp(ids + n - k, t + 1, k * sizeof *ids)) continue;
            int id = t[1 + k];
            if (!h->gain[id]) h->pairs[2 * h->npairs++] = row * VOCAB + id;
            h->gain[id] |= k ? 2 : 1;
        }
    for (int i = first; i < h->npairs; i++) {
        int id = (int)h->pairs[2 * i] - row * VOCAB;
        h->pairs[2 * i + 1] = h->gain[id] * h->boost;
        h->gain[id] = 0;
    }
}
/* Send the queued pairs and return their number for ADD_PAIRS. */
int hotwords_upload(cohere_ctx *m) {
    if (!m->hot || !m->hot->npairs) return 0;
    int n = m->hot->npairs;
    dev_write(m->dev, m->bonus, m->hot->pairs, 2 * n);
    m->hot->npairs = 0;
    return n;
}
