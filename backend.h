/* Backend interface. Activations use contiguous row-major float32. Only
 * dense weights have backend-specific storage. All sizes are in elements. */
#ifndef BACKEND_H
#define BACKEND_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct device device;
typedef void *buf;

device *dev_open(int threads);
void dev_close(device *d);
void dev_weights_done(device *d); /* release any upload-only storage */
int dev_sync(device *d);
buf dev_alloc(device *d, size_t count, const float *init);
/* per_token marks decoder matrices used at each generation step. */
buf dev_weight(device *d, size_t count, const uint16_t *bf16, int per_token);
void dev_write(device *d, buf dest, const float *src, size_t count);
void dev_read(device *d, float *dest, buf src, size_t count);
void linear(device *d, buf y, buf x, buf weight, int rows, int out, int in);
void embedding(device *d, buf y, int row, buf table, int token);
int top_token(device *d, buf logits);
/* On a cache miss the caller records the ordinary decoder step. A failed
 * capture disables graphs and requests one immediate eager retry. */
int dev_replay(device *d, int token, int pos, int frames);
int dev_commit(device *d);

/* A beam step extends each row from its parent's cache. The first step
 * reads just the last prompt row. Return the best tokens in descending
 * logit order (lower token ID first on ties) and the full softmax sum
 * relative to the maximum. Backends without beam search leave both operations unset. */
enum { BEAM_SIZE = 5 };
typedef struct {
    int slot, pos, frames, token[BEAM_SIZE], parent[BEAM_SIZE];
} beam_input;
typedef struct {
    double sum;
    int id[BEAM_SIZE];
    float logit[BEAM_SIZE];
} beam_choices;
struct cohere_ctx;
typedef struct {
    /* Save one encoded chunk and its prompt in a slot. */
    int (*prompt)(struct cohere_ctx *, int slots, const beam_input *, beam_choices *);
    /* The output has BEAM_SIZE rows per active chunk, in input order. */
    int (*step)(struct cohere_ctx *, const beam_input *, int active, beam_choices *);
} beam_ops;
extern const beam_ops dev_beam;

/* Parallel decoding of the chunks of one recording (CUDA only). Each
 * decoder row has its own slot, position, token and audio length. Other
 * backends return 0 from dev_parallel() and never receive the calls below.
 * Otherwise it returns how many slots fit at this search width (1 to 16). rows_upload()
 * takes five arrays of ROWS_MAX: slot, position, token, frames, and the rows
 * whose logits rows_select() returns. */
enum { ROWS_MAX = 1024 };
enum row_op { ROW_EMBED, ROW_HEAD_NORM, ROW_CACHE, ROW_ATTENTION, ROW_GATHER };
int dev_parallel(const struct cohere_ctx *m, int width);
int rows_upload(device *d, const int *rows);
void rows_launch(device *d, enum row_op op, buf y, buf a, buf b, buf c, int n, int p, int q, int r);
int rows_select(device *d, buf logits, int n, int *ids);
void dev_copy(device *d, buf y, size_t offset, buf a, size_t count);
/* Encoder self-attention with BLAS, or 0 to use the ATTENTION operation. */
int attention_gemm(device *d, buf y, buf q, buf k, buf v, buf scores, int t, int dim, int heads);

/* Small operations use the same argument layout on all three GPUs. */
#include "ops.h"
void launch(device *d, enum operation op, buf y, buf a, buf b, buf c, int n, int p, int q, int r);
#ifdef __cplusplus
}
#endif
#endif
