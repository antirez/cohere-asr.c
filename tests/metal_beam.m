/* Exercise the Metal selector directly, without a model. Supply the last
 * prompt row's logits and one layer of cache storage ourselves. */
#include "internal.h"
#include <assert.h>
#include <math.h>

int main(void) {
    cohere_ctx m = {.dev = dev_open(0)};
    assert(m.dev);
    float logits[VOCAB] = {0};
    m.logits = dev_alloc(m.dev, VOCAB, logits);
    assert(m.logits);

    /* The prompt keys only participate in a CPU copy. No GPU work can
     * keep this buffer alive after dev_close, even without a pool drain. */
    m.ndec = 1;
    m.dec[0].key = m.dec[0].value = dev_alloc(m.dev, PROMPT * KV, NULL);
    assert(m.dec[0].key);
    __weak id prompt = (__bridge id)m.dec[0].key;
    assert(prompt);

    beam_input in = {.pos = PROMPT - 1};
    beam_choices out;
    assert(dev_beam.prompt(&m, 1, &in, &out));
    assert(out.sum == VOCAB);
    for (int i = 0; i < BEAM_SIZE; i++) assert(out.id[i] == i && out.logit[i] == 0);

    /* Several winners share a lane. Others tie across SIMD groups.
     * The many lower logits must still contribute to the denominator. */
    for (int i = 0; i < VOCAB; i++) logits[i] = -9;
    int ids[] = {513, 1, 257, 511, VOCAB - 1};
    for (int i = 0; i < BEAM_SIZE; i++) logits[ids[i]] = i ? -2 : -1;
    dev_write(m.dev, m.logits, logits, VOCAB);
    assert(dev_beam.prompt(&m, 1, &in, &out));
    for (int i = 0; i < BEAM_SIZE; i++)
        assert(out.id[i] == ids[i] && out.logit[i] == logits[ids[i]]);
    double sum = 1 + 4 * exp(-1.) + (VOCAB - 5) * exp(-8.);
    assert(fabs(out.sum - sum) < 1e-5 * sum);
    dev_close(m.dev);
    assert(!prompt);
    puts("Metal beam: top five, ties, normalization and cache release passed");
}
