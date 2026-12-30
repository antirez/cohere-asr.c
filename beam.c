#include "internal.h"
#include <math.h>

const char *beam_error(const cohere_options *opts, int stream) {
    if (!opts->beam_size || opts->beam_size == 1) return NULL;
    if (opts->beam_size != BEAM_SIZE) return "Unsupported beam size";
    if (!dev_beam.prompt) return "Beam search requires CUDA or Metal";
    if (stream) return "Beam search is unavailable with --stream";
    if (opts->parallel < 0 || opts->parallel > MAX_SLOTS) return "Invalid parallel chunk count";
    return NULL;
}

typedef struct {
    double score;
    int parent, token;
} candidate;

/* Visit parents in rank order and their children in token rank order.
 * Inserting after equal scores preserves that order on ties. */
static void consider(candidate *best, int *n, int parent, int token, double score) {
    if (*n == BEAM_SIZE && score <= best[BEAM_SIZE - 1].score) return;
    int i = *n < BEAM_SIZE ? (*n)++ : BEAM_SIZE - 1;
    while (i && score > best[i - 1].score) {
        best[i] = best[i - 1];
        i--;
    }
    best[i] = (candidate){score, parent, token};
}

/* Prune one chunk independently of the others in the batch. Backpointers
 * let children share the history of a prefix without moving its tokens. */
int beam_advance(beam_state *s, const beam_choices *row, int *ids) {
    int step = s->step;
    const beam_input *in = &s->path[step];
    candidate best[BEAM_SIZE];
    int n = 0;
    for (int p = 0; p < (step ? BEAM_SIZE : 1); p++) {
        /* Finished paths compete for a slot without paying for EOS twice. */
        if (in->token[p] == EOS) {
            consider(best, &n, p, EOS, s->score[p]);
            continue;
        }
        /* A sixth child cannot enter the global top five. Normalize
         * over the entire vocabulary before comparing different parents. */
        const beam_choices *c = row + p;
        double peak = c->logit[0], base = (step ? s->score[p] : 0) - log(c->sum);
        if (!isfinite(peak) || !isfinite(base)) return -1;
        for (int j = 0; j < BEAM_SIZE; j++)
            consider(best, &n, p, c->id[j], base + (c->logit[j] - peak));
    }
    /* Additional log probabilities cannot improve a live path's score. */
    if (best[0].token == EOS) {
        ids[step] = EOS;
        int p = best[0].parent, end = step;
        for (int i = step; i > 0; i--) {
            ids[i - 1] = s->path[i].token[p];
            if (ids[i - 1] == EOS) end = i - 1;
            p = s->path[i].parent[p];
        }
        return end + 1;
    }
    if (in->pos == LIMIT - 2) {
        fprintf(stderr, "Decoder reached the 512-token limit. Try a shorter segment.\n");
        return -1;
    }
    beam_input *next = &s->path[++s->step];
    next->slot = in->slot;
    next->pos = in->pos + 1;
    next->frames = in->frames;
    for (int i = 0; i < BEAM_SIZE; i++) {
        s->score[i] = best[i].score;
        next->token[i] = best[i].token;
        next->parent[i] = best[i].parent;
    }
    return 0;
}
