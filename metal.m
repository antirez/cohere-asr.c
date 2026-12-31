#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "internal.h"
#include "metal_beam.h"
#include <stdio.h>
#include <string.h>

/* Embed source so the executable also works outside the build directory.
 * Compilation uses Metal.framework, no separately installed shader tools. */
static const unsigned char shaders[] = {
#include "build/shaders.h"
};
typedef struct {
    int n, p, q, r, op;
} Params;
enum pipeline {
    POINT,
    HEADS,
    RMS,
    ATTEND,
    SELECT,
    ROW,
    GEMV,
    PACK,
    GEMM,
    GROUP,
    PROJECT,
    EMBED,
    STORE,
    TOP,
    BEAM_HEADS,
    BEAM_ATTEND,
    COUNT
};
@interface MetalState : NSObject {
  @public
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    id<MTLComputePipelineState> pipelines[COUNT];
    NSMutableArray<id<MTLBuffer>> *owned;
    id<MTLBuffer> scratch, token;
    id<MTLBuffer> keys[8], values[8], audioKeys[8], audioValues[8];
    id<MTLBuffer> rows, previous, results;
    int first[MAX_SLOTS], slots;
    BOOL parallel, failed;
}
@end
@implementation MetalState
@end

static MetalState *state(device *d) {
    return (__bridge MetalState *)(void *)d;
}
static id<MTLBuffer> buffer(buf b) {
    return (__bridge id<MTLBuffer>)b;
}
/* MTLBuffer.contents returns an interior pointer. The context owns each
 * buffer for the duration of its use. Give ARC a precise lifetime here so
 * it doesn't autorelease the buffer and keep old caches alive in C clients
 * that have no surrounding autorelease pool. */
static void *contents(NS_VALID_UNTIL_END_OF_SCOPE id<MTLBuffer> b) {
    return b.contents;
}
const char *cohere_backend(void) {
    return "Metal";
}
device *dev_open(int threads) {
    (void)threads;
    @autoreleasepool {
        MetalState *s = [MetalState new];
        s->gpu = MTLCreateSystemDefaultDevice();
        s->queue = [s->gpu newCommandQueue];
        s->owned = [NSMutableArray array];
        if (!s->queue) {
            fprintf(stderr, "No Metal device\n");
            return NULL;
        }
        NSError *err = nil;
        NSString *code = [[NSString alloc] initWithBytes:shaders
                                                  length:sizeof(shaders)
                                                encoding:NSUTF8StringEncoding];
        MTLCompileOptions *options = [MTLCompileOptions new];
        id<MTLLibrary> lib = [s->gpu newLibraryWithSource:code options:options error:&err];
        if (!lib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            return NULL;
        }
        NSArray *names = @[
            @"pointwise", @"head_norm", @"rms_norm", @"attend", @"select_token", @"token_row",
            @"matrix_vector", @"pack_rows", @"matmul", @"group_norm", @"beam_linear", @"beam_embed",
            @"beam_store", @"beam_top", @"head_norm", @"attend"
        ];
        for (int i = 0; i < COUNT; i++) {
            /* Specialize away the extra buffer and cache indirection for
             * the encoder, prompt and greedy decoder. */
            bool beam = i == BEAM_HEADS || i == BEAM_ATTEND;
            id<MTLFunction> fn;
            if (beam || i == HEADS || i == ATTEND) {
                MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
                [values setConstantValue:&beam type:MTLDataTypeBool atIndex:0];
                fn = [lib newFunctionWithName:names[i] constantValues:values error:&err];
            } else {
                fn = [lib newFunctionWithName:names[i]];
            }
            if (!fn) {
                fprintf(stderr, "Metal function %s unavailable: %s\n", [names[i] UTF8String],
                        err ? err.localizedDescription.UTF8String : "missing shader");
                return NULL;
            }
            s->pipelines[i] = [s->gpu newComputePipelineStateWithFunction:fn error:&err];
            if (!s->pipelines[i] || s->pipelines[i].threadExecutionWidth != 32 ||
                s->pipelines[i].maxTotalThreadsPerThreadgroup < 256) {
                fprintf(stderr, "Metal pipeline %s unavailable: %s\n", [names[i] UTF8String],
                        err ? err.localizedDescription.UTF8String : "unsupported threadgroup");
                return NULL;
            }
        }
        s->scratch = [s->gpu newBufferWithLength:16 * 1024 * 1024
                                         options:MTLResourceStorageModePrivate];
        s->token = [s->gpu newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if (!s->scratch || !s->token) return NULL;
        return (device *)(__bridge_retained void *)s;
    }
}
int dev_sync(device *d) {
    @autoreleasepool {
        MetalState *s = state(d);
        if (s->command) {
            [s->encoder endEncoding];
            [s->command commit];
            [s->command waitUntilCompleted];
            if (s->command.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "Metal: %s\n", s->command.error.localizedDescription.UTF8String);
                s->failed = YES;
            }
            s->encoder = nil;
            s->command = nil;
        }
        return !s->failed;
    }
}
void dev_weights_done(device *d) {
    (void)d;
}
void dev_close(device *d) {
    if (d) {
        dev_sync(d);
        CFBridgingRelease((void *)d);
    }
}
static buf allocate(device *d, size_t bytes) {
    MetalState *s = state(d);
    id<MTLBuffer> b = [s->gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) {
        s->failed = YES;
        return NULL;
    }
    [s->owned addObject:b];
    return (__bridge void *)b;
}
buf dev_alloc(device *d, size_t count, const float *init) {
    buf b = allocate(d, count * 4);
    if (b && init) memcpy(contents(buffer(b)), init, count * 4);
    return b;
}
buf dev_weight(device *d, size_t count, const uint16_t *src, int per_token) {
    (void)per_token;
    buf b = allocate(d, count * 2);
    if (!b) return NULL;
    _Float16 *dst = contents(buffer(b));
    /* The checkpoint is mapped. Convert separate pages in parallel
     * and wait for all readers before the loader releases the mapping. */
    const size_t chunk = 131072;
    size_t jobs = (count + chunk - 1) / chunk;
    dispatch_apply(jobs, DISPATCH_APPLY_AUTO, ^(size_t job) {
      size_t end = (job + 1) * chunk;
      if (end > count) end = count;
      for (size_t i = job * chunk; i < end; i++) {
          uint32_t bits = (uint32_t)src[i] << 16;
          float f;
          memcpy(&f, &bits, 4);
          dst[i] = (_Float16)f;
      }
    });
    return b;
}
void dev_write(device *d, buf y, const float *x, size_t count) {
    if (dev_sync(d)) memcpy(contents(buffer(y)), x, count * 4);
}
void dev_read(device *d, float *y, buf x, size_t count) {
    if (dev_sync(d)) memcpy(y, contents(buffer(x)), count * 4);
}

static void dispatch(device *d, enum pipeline op, buf y, buf a, buf b, buf c, Params params, int nx,
                     int ny) {
    MetalState *s = state(d);
    if (s->failed) return;
    if (!s->command) {
        @autoreleasepool {
            s->command = [s->queue commandBuffer];
            s->encoder = [s->command computeCommandEncoder];
        }
        if (!s->encoder) {
            s->failed = YES;
            return;
        }
    }
    id<MTLComputeCommandEncoder> enc = s->encoder;
    [enc setComputePipelineState:s->pipelines[op]];
    [enc setBuffer:buffer(y) offset:0 atIndex:0];
    [enc setBuffer:buffer(a) offset:0 atIndex:1];
    [enc setBuffer:buffer(b ? b : a) offset:0 atIndex:2];
    [enc setBuffer:buffer(c ? c : a) offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof params atIndex:4];
    if (op == BEAM_HEADS || op == BEAM_ATTEND) [enc setBuffer:s->rows offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(nx, ny, 1)
        threadsPerThreadgroup:MTLSizeMake(op == GEMM || op == PROJECT ? 128 : 256, 1, 1)];
}
static int groups(int n) {
    return (n + 255) / 256;
}
void launch(device *d, enum operation op, buf y, buf a, buf b, buf c, int n, int p, int q, int r) {
    Params s = {n, p, q, r, op};
    enum pipeline pipeline = POINT;
    int count = groups(n);
    if (op == GROUP_NORM) {
        pipeline = GROUP;
        count = 1;
    }
    if (op == NORM) {
        pipeline = RMS;
        count = n;
    }
    if (op == HEAD_NORM) {
        pipeline = HEADS;
        count = (n + 7) / 8;
    }
    if (op == ATTENTION) {
        pipeline = ATTEND;
        count = n * 8;
    }
    dispatch(d, pipeline, y, a, b, c, s, count, 1);
}
void linear(device *d, buf y, buf x, buf w, int m, int n, int k) {
    if (m == 1) {
        dispatch(d, GEMV, y, x, w, NULL, (Params){n, k, 0, 0, 0}, (n + 7) / 8, 1);
    } else {
        MetalState *s = state(d);
        buf tmp = (__bridge void *)s->scratch;
        int pad = ((m + 31) / 32) * 32 * k;
        if (pad * 2 > (int)s->scratch.length || n % 32 || k % 8) {
            s->failed = YES;
            return;
        }
        dispatch(d, PACK, tmp, x, NULL, NULL, (Params){m * k, pad, 0, 0, 0}, groups(pad), 1);
        dispatch(d, GEMM, y, tmp, w, NULL, (Params){m, n, k, 0, 0}, n / 32, (m + 31) / 32);
    }
}
void embedding(device *d, buf y, int row, buf w, int token) {
    dispatch(d, ROW, y, w, NULL, NULL, (Params){token, row, 0, 0, 0}, 4, 1);
}
int dev_replay(device *d, int token, int pos, int frames) {
    (void)d;
    (void)token;
    (void)pos;
    (void)frames;
    return 0;
}
int dev_commit(device *d) {
    (void)d;
    return 1;
}
enum { BEAM_KV = BEAM_SIZE * LIMIT * KV, BEAM_AUDIO = MAX_STEPS * DEC };
_Static_assert(BEAM_SIZE == 5 && LIMIT == 512 && KV == 512 && DEC == 1024, "Metal beam layout");

int dev_parallel(const cohere_ctx *m, int width) {
    if (width != BEAM_SIZE) return 0;
    /* Leave at least half the remaining working set for other allocations.
     * Already allocated slots can be reused even when the budget is tight. */
    MetalState *s = state(m->dev);
    size_t budget = s->gpu.recommendedMaxWorkingSetSize, used = s->gpu.currentAllocatedSize;
    size_t bytes = 2 * (BEAM_KV + BEAM_AUDIO) * m->ndec * sizeof(float);
    if (m->times) bytes += (MAX_STEPS * CTC_PAD + MAX_FRAMES * 32) * sizeof(float);
    int fit = budget > used ? (int)((budget - used) / (2 * bytes)) : 1;
    if (fit < s->slots) fit = s->slots;
    return fit > 8 ? 8 : fit < 1 ? 1 : fit;
}

static id<MTLBuffer> shared(MetalState *s, size_t bytes) {
    return [s->gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

/* Grow between recordings. One slot can read the original audio buffers.
 * Keep these allocations outside owned so resizing releases the old cache. */
static int beam_alloc(MetalState *s, int slots, int layers) {
    s->parallel = slots > 1;
    if (slots <= s->slots) return 1;
    s->slots = 0;
    int n = slots * BEAM_SIZE;
    size_t logits = (size_t)n * VOCAB * sizeof(float);
    if (logits > s->scratch.length) {
        id<MTLBuffer> larger = [s->gpu newBufferWithLength:logits
                                                   options:MTLResourceStorageModePrivate];
        if (!larger) return 0;
        s->scratch = larger;
    }
    s->rows = shared(s, n * sizeof(BeamRow));
    s->previous = shared(s, n * sizeof(BeamRow));
    s->results = shared(s, n * sizeof(BeamResult));
    if (!s->rows || !s->previous || !s->results) return 0;
    for (int i = 0; i < layers; i++) {
        size_t bytes = slots * BEAM_KV * sizeof(float);
        s->keys[i] = shared(s, bytes);
        s->values[i] = shared(s, bytes);
        if (!s->keys[i] || !s->values[i]) return 0;
        if (slots > 1) {
            bytes = slots * BEAM_AUDIO * sizeof(float);
            s->audioKeys[i] = shared(s, bytes);
            s->audioValues[i] = shared(s, bytes);
            if (!s->audioKeys[i] || !s->audioValues[i]) return 0;
        }
    }
    s->slots = slots;
    return 1;
}

static int beam_select(device *d, buf logits, int n, beam_choices *out) {
    MetalState *s = state(d);
    dispatch(d, TOP, (__bridge buf)s->results, logits, NULL, NULL, (Params){.n = VOCAB}, n, 1);
    if (!dev_sync(d)) return 0;
    const BeamResult *r = contents(s->results);
    for (int i = 0; i < n; i++) {
        if (!(r[i].sum >= 1 && r[i].sum <= VOCAB)) return 0;
        for (int j = 0; j < BEAM_SIZE; j++)
            if ((unsigned)r[i].id[j] >= VOCAB) return 0;
        out[i].sum = r[i].sum;
        memcpy(out[i].id, r[i].id, sizeof r[i].id);
        memcpy(out[i].logit, r[i].logit, sizeof r[i].logit);
    }
    return 1;
}

static int beam_prompt(cohere_ctx *m, int slots, const beam_input *in, beam_choices *out) {
    MetalState *s = state(m->dev);
    if (!beam_alloc(s, slots, m->ndec) || !beam_select(m->dev, m->logits, 1, out)) return 0;
    /* Selection synchronized the prompt. No CPU/GPU overlap on these buffers. */
    for (int i = 0; i < m->ndec; i++) {
        dec_layer *l = m->dec + i;
        int base = in->slot * BEAM_KV;
        size_t bytes = PROMPT * KV * sizeof(float);
        memcpy((float *)contents(s->keys[i]) + base, contents(buffer(l->key)), bytes);
        memcpy((float *)contents(s->values[i]) + base, contents(buffer(l->value)), bytes);
        if (s->parallel) {
            base = in->slot * BEAM_AUDIO;
            bytes = in->frames * DEC * sizeof(float);
            memcpy((float *)contents(s->audioKeys[i]) + base, contents(buffer(l->audio_key)),
                   bytes);
            memcpy((float *)contents(s->audioValues[i]) + base, contents(buffer(l->audio_value)),
                   bytes);
        }
    }
    return 1;
}

/* Compact active rows without moving keys or values. Children can share a
 * parent, so read offsets from the previous step until all rows are ready. */
static void beam_rows(MetalState *s, const beam_input *in, int active) {
    id<MTLBuffer> tmp = s->previous;
    s->previous = s->rows;
    s->rows = tmp;
    BeamRow *row = contents(s->rows);
    const BeamRow *old = contents(s->previous);
    for (int i = 0; i < active; i++, in++) {
        int base = in->slot * BEAM_KV, pos = in->pos;
        int first = s->first[in->slot];
        s->first[in->slot] = i * BEAM_SIZE;
        for (int r = 0; r < BEAM_SIZE; r++, row++) {
            row->token = in->token[r];
            row->pos = pos;
            row->frames = in->frames;
            row->audio = in->slot * BEAM_AUDIO;
            if (pos == PROMPT) {
                for (int j = 0; j < PROMPT; j++) row->offset[j] = base + j * KV;
            } else {
                memcpy(row->offset, old[first + in->parent[r]].offset, pos * sizeof(int));
            }
            row->offset[pos] = base + (r * LIMIT + pos) * KV;
        }
    }
}

/* Four SIMD groups per threadgroup, each producing two rows by four columns. */
static void project(device *d, buf y, buf x, buf w, int rows, int n, int k, int add) {
    dispatch(d, PROJECT, y, x, w, NULL, (Params){n, k, add, rows, 0}, ((rows + 1) / 2) * (n / 16),
             1);
}

static int beam_step(cohere_ctx *m, const beam_input *in, int active, beam_choices *out) {
    device *d = m->dev;
    MetalState *s = state(d);
    beam_rows(s, in, active);
    int n = active * BEAM_SIZE;
    buf rows = (__bridge buf)s->rows;
    dispatch(d, EMBED, m->x, m->embedding, rows, NULL, (Params){0}, n * DEC / 256, 1);
    for (int i = 0; i < m->ndec; i++) {
        dec_layer *l = m->dec + i;
        buf key = (__bridge buf)s->keys[i], value = (__bridge buf)s->values[i];
        attention *a = &l->self;
        launch(d, NORM, m->z, m->x, a->norm, NULL, n, DEC, 0, 0);
        project(d, m->q, m->z, a->q, n, DEC, DEC, 0);
        project(d, m->k, m->z, a->k, n, KV, DEC, 0);
        project(d, m->val, m->z, a->v, n, KV, DEC, 0);
        dispatch(d, BEAM_HEADS, m->q, m->q, a->qn, NULL, (Params){n * 8, 128, 8, 0, 0}, n, 1);
        dispatch(d, BEAM_HEADS, key, m->k, a->kn, NULL, (Params){n * 4, 128, 4, 0, 0}, (n + 1) / 2,
                 1);
        dispatch(d, STORE, value, m->val, rows, NULL, (Params){0}, n * KV / 256, 1);
        dispatch(d, BEAM_ATTEND, m->att, m->q, key, value, (Params){n, 0, 128, 4, 0}, n * 8, 1);
        project(d, m->x, m->att, a->out.w, n, DEC, DEC, 1);

        a = &l->cross;
        key = !s->parallel ? l->audio_key : (__bridge buf)s->audioKeys[i];
        value = !s->parallel ? l->audio_value : (__bridge buf)s->audioValues[i];
        launch(d, NORM, m->z, m->x, a->norm, NULL, n, DEC, 0, 0);
        project(d, m->q, m->z, a->q, n, DEC, DEC, 0);
        launch(d, HEAD_NORM, m->q, m->q, a->qn, NULL, n * 8, 128, 0, 0);
        dispatch(d, BEAM_ATTEND, m->att, m->q, key, value, (Params){n, 0, 128, 8, 0}, n * 8, 1);
        project(d, m->x, m->att, a->out.w, n, DEC, DEC, 1);

        launch(d, NORM, m->z, m->x, l->ff.norm, NULL, n, DEC, 0, 0);
        project(d, m->u, m->z, l->ff.gate.w, n, 3 * DEC, DEC, 0);
        project(d, m->v, m->z, l->ff.up.w, n, 3 * DEC, DEC, 0);
        launch(d, SILU_GATE, m->u, m->u, m->v, NULL, n * 3 * DEC, 0, 0, 0);
        project(d, m->x, m->u, l->ff.down.w, n, DEC, 3 * DEC, 1);
    }
    launch(d, NORM, m->z, m->x, m->dec_norm, NULL, n, DEC, 0, 0);
    buf logits = (__bridge buf)s->scratch;
    project(d, logits, m->z, m->embedding, n, VOCAB, DEC, 0);
    return beam_select(d, logits, n, out);
}
const beam_ops dev_beam = {beam_prompt, beam_step};

/* Parallel greedy decoding and attention_gemm() are CUDA only. */
int rows_upload(device *d, const int *rows) {
    (void)d;
    (void)rows;
    return 0;
}
void rows_launch(device *d, enum row_op op, buf y, buf a, buf b, buf c, int n, int p, int q,
                 int r) {
    (void)d, (void)op, (void)y, (void)a, (void)b, (void)c, (void)n, (void)p, (void)q, (void)r;
}
int rows_select(device *d, buf logits, int n, int *ids) {
    (void)d, (void)logits, (void)n, (void)ids;
    return 0;
}
void dev_copy(device *d, buf y, size_t offset, buf a, size_t count) {
    (void)d, (void)y, (void)offset, (void)a, (void)count;
}
int attention_gemm(device *d, buf y, buf q, buf k, buf v, buf scores, int t, int dim, int heads) {
    (void)d, (void)y, (void)q, (void)k, (void)v, (void)scores, (void)t, (void)dim, (void)heads;
    return 0;
}
int top_token(device *d, buf logits) {
    MetalState *s = state(d);
    dispatch(d, SELECT, (__bridge void *)s->token, logits, NULL, NULL, (Params){0}, 1, 1);
    return dev_sync(d) ? *(int *)contents(s->token) : -1;
}
