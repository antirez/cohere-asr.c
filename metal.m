#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "cohere_asr.h"
#include "backend.h"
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
enum pipeline { POINT, HEADS, RMS, ATTEND, SELECT, ROW, GEMV, PACK, GEMM, GROUP, COUNT };
@interface MetalState : NSObject {
  @public
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    id<MTLComputePipelineState> pipelines[COUNT];
    NSMutableArray<id<MTLBuffer>> *owned;
    id<MTLBuffer> scratch, token;
    BOOL failed;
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
            @"matrix_vector", @"pack_rows", @"matmul", @"group_norm"
        ];
        for (int i = 0; i < COUNT; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (!fn) return NULL;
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
    if (b && init) memcpy(buffer(b).contents, init, count * 4);
    return b;
}
buf dev_weight(device *d, size_t count, const uint16_t *src, int per_token) {
    (void)per_token;
    buf b = allocate(d, count * 2);
    if (!b) return NULL;
    _Float16 *dst = buffer(b).contents;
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
    if (dev_sync(d)) memcpy(buffer(y).contents, x, count * 4);
}
void dev_read(device *d, float *y, buf x, size_t count) {
    if (dev_sync(d)) memcpy(y, buffer(x).contents, count * 4);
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
    [enc dispatchThreadgroups:MTLSizeMake(nx, ny, 1)
        threadsPerThreadgroup:MTLSizeMake(op == GEMM ? 128 : 256, 1, 1)];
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
/* Beam search, parallel decoding and attention_gemm() are CUDA only. */
const beam_ops dev_beam = {0};
int dev_parallel(const cohere_ctx *m, int width) {
    (void)m;
    (void)width;
    return 0;
}
int rows_upload(device *d, const int *rows) {
    (void)d;
    (void)rows;
    return 0;
}
void rows_launch(device *d, enum row_op op, buf y, buf a, buf b, buf c, int n, int p, int q, int r) {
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
    return dev_sync(d) ? *(int *)s->token.contents : -1;
}
