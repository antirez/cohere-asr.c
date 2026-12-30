/* Exercise pruning and backtracking with deterministic logits, without a GPU. */
#include "internal.h"
#include <assert.h>
#include <math.h>

const beam_ops dev_beam = {0};
enum { IMMEDIATE, REPARENT, RETAIN, LONG, INVALID };
static void logits(const beam_input *in, beam_choices *out) {
    int pos = in->pos, first = pos == PROMPT - 1;
    for (int p = 0; p < (first ? 1 : BEAM_SIZE); p++)
        out[p] = (beam_choices){.sum = 5, .id = {10, 11, 12, 13, 14}};
    switch (in->frames) {
    case IMMEDIATE:
        assert(first);
        out[0].id[0] = EOS;
        break;
    case REPARENT:
        /* Only the fifth prefix survives. All its children have greater
         * probability despite the other parents' larger raw logits. */
        if (pos == PROMPT) {
            for (int p = 0; p < BEAM_SIZE; p++) {
                assert(in->parent[p] == 0 && in->token[p] == 10 + p);
                if (p == 4) continue;
                out[p].sum = 12;
                for (int j = 0; j < BEAM_SIZE; j++) out[p].logit[j] = 100;
            }
        } else if (!first) {
            assert(pos == PROMPT + 1);
            for (int p = 0; p < BEAM_SIZE; p++) {
                assert(in->parent[p] == 4 && in->token[p] == 10 + p);
                out[p].id[0] = EOS;
                /* Row offsets cannot break a tie in probabilities. */
                for (int j = 0; j < BEAM_SIZE; j++) out[p].logit[j] = 100 * p;
            }
        }
        break;
    case RETAIN:
        /* EOS starts second. Its unchanged score beats every extension. */
        if (first)
            out[0] = (beam_choices){
                .sum = 1.7, .id = {10, EOS, 11, 12, 13}, .logit = {0, -.5f, -4, -4, -4}};
        else
            assert(pos == PROMPT && in->token[1] == EOS);
        break;
    case LONG:
        if (pos == LIMIT - 2) out[0].id[0] = EOS;
        break;
    case INVALID:
        out[0].sum = NAN;
        break;
    }
}

static int search(beam_state *s, int mode, int *ids) {
    s->step = 0;
    s->path[0] = (beam_input){.slot = 3, .pos = PROMPT - 1, .frames = mode};
    for (;;) {
        const beam_input *in = &s->path[s->step];
        assert(in->slot == 3 && in->frames == mode && in->pos == PROMPT - 1 + s->step);
        beam_choices out[BEAM_SIZE];
        logits(in, out);
        int n = beam_advance(s, out, ids);
        if (n) return n;
    }
}

int main(void) {
    int ids[LIMIT];
    beam_state s;
    assert(search(&s, IMMEDIATE, ids) == 1 && ids[0] == EOS);
    assert(search(&s, REPARENT, ids) == 3 && ids[0] == 14 && ids[1] == 10 && ids[2] == EOS);
    assert(search(&s, RETAIN, ids) == 1 && ids[0] == EOS);
    assert(search(&s, LONG, ids) == LIMIT - PROMPT && ids[LIMIT - PROMPT - 1] == EOS);
    assert(search(&s, INVALID, ids) == -1);
    puts("Beam search: ranking, ties, finished paths, cache ancestry and slot reuse passed");
    return 0;
}
