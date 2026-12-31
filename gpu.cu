/* Native CUDA and HIP backends. All work is ordered on a private stream.
 * Copy back token IDs and (when requested) alignment scores. */
#include "internal.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <cmath>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#define GPU(name) hip##name
using Blas = rocblas_handle;
#define CREATE rocblas_create_handle
#define DESTROY rocblas_destroy_handle
#define SET_STREAM rocblas_set_stream
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#define GPU(name) cuda##name
using Blas = cublasHandle_t;
#define CREATE cublasCreate
#define DESTROY cublasDestroy
#define SET_STREAM cublasSetStream
#endif

#include "gpu_kernels.h"
struct device {
    GPU(Stream_t) stream;
    Blas blas;
    struct Block {
        char *ptr;
        size_t length, offset;
    };
    Block blocks[256];
    int used, failed;
    half *scratch;
    void *staging, *mapped;
    int *token;
    GPU(GraphExec_t) graph;
    bool capturing, eager;
    DecodeStep *step;
    DecodeStep host_step;
    int *rows, *ids; /* parallel decoding, gpu_parallel.h */
    bool gemm_attention;
#if !defined(__HIPCC__)
    struct BeamState *beam;
    float *beam_cache;
    int beam_slots;
    cudaGraphExec_t beam_graph[MAX_SLOTS];
    bool beam_eager;
#endif
};

static bool check(device *d, int err, const char *op, int line) {
    if (!err) return true;
    if (!d->failed)
        fprintf(stderr, "%s: %s failed (%d) at gpu.cu:%d\n", cohere_backend(), op, err, line);
    d->failed = 1;
    return false;
}
#define CHECK(call) check(d, (int)(call), #call, __LINE__)
/* The context owns all tensors for the same lifetime. Suballocate from
 * aligned slabs to avoid thousands of synchronizing driver malloc/free calls.
 * Reuse the tails of earlier slabs for the many short norm/bias vectors. */
static void *allocate(device *d, size_t size) {
    if (d->failed) return nullptr;
    size = (size + 255) & ~size_t(255);
    for (int i = 0; i < d->used; i++) {
        auto &block = d->blocks[i];
        if (size <= block.length - block.offset) {
            char *p = block.ptr + block.offset;
            block.offset += size;
            return p;
        }
    }
    if (d->used == 256) return nullptr;
    constexpr size_t slab = 64u << 20;
    size_t bytes = size > slab ? size : slab;
    void *p = nullptr;
    auto err = GPU(Malloc)(&p, bytes);
#ifdef __HIPCC__
    bool oom = err == hipErrorOutOfMemory;
#else
    bool oom = err == cudaErrorMemoryAllocation;
#endif
    if (oom && bytes > size) {
        (void)GPU(GetLastError)();
        bytes = size;
        err = GPU(Malloc)(&p, bytes);
    }
    if (!CHECK(err)) return nullptr;
    d->blocks[d->used++] = {(char *)p, bytes, size};
    return p;
}
static constexpr int scratch_count = 14976 * 1280;
static int groups(int n) {
    return (n + 255) / 256;
}
const char *cohere_backend(void) {
#if defined(__HIPCC__)
    return "ROCm/rocBLAS";
#else
    return "CUDA/cuBLAS";
#endif
}
device *dev_open(int threads) {
    (void)threads;
    device *d = new (std::nothrow) device{};
    if (!d) return nullptr;
    if (!CHECK(GPU(StreamCreateWithFlags)(&d->stream, GPU(StreamNonBlocking))) ||
        !CHECK(CREATE(&d->blas)) || !CHECK(SET_STREAM(d->blas, d->stream))) {
        dev_close(d);
        return nullptr;
    }
    d->scratch = (half *)allocate(d, scratch_count * 2);
    d->token = (int *)allocate(d, sizeof(int));
    const char *graphs = getenv("COHERE_GRAPHS");
    d->eager = graphs && !strcmp(graphs, "0");
    const char *gemm = getenv("COHERE_GEMM_ATTENTION");
    d->gemm_attention = !gemm || strcmp(gemm, "0");
    d->step = (DecodeStep *)allocate(d, sizeof(DecodeStep));
    if (!d->token || !d->scratch || !d->step) {
        dev_close(d);
        return nullptr;
    }
#if !defined(__HIPCC__)
    /* Reuse pinned storage to avoid driver faults on the file mapping.
     * On integrated GPUs the conversion kernel can read this directly.
     * Low pin limits or unavailable mapping fall back to ordinary copies. */
    int dev, integrated = 0;
    if (cudaHostAlloc(&d->staging, scratch_count * 2, cudaHostAllocMapped) != cudaSuccess) {
        (void)cudaGetLastError();
        d->staging = nullptr;
    } else if (cudaGetDevice(&dev) != cudaSuccess ||
               cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess ||
               (integrated && cudaHostGetDevicePointer(&d->mapped, d->staging, 0) != cudaSuccess)) {
        (void)cudaGetLastError();
        d->mapped = nullptr;
    }
#endif
    return d;
}
void dev_weights_done(device *d) {
#if defined(__HIPCC__)
    (void)d;
#else
    if (d->staging) CHECK(cudaFreeHost(d->staging));
    d->staging = d->mapped = nullptr;
#endif
}
int dev_sync(device *d) {
    CHECK(GPU(GetLastError)());
    CHECK(GPU(StreamSynchronize)(d->stream));
    return !d->failed;
}
#if !defined(__HIPCC__)
/* A captured step references the current chunk-cache layout. */
static void beam_release(device *d) {
    for (auto &graph : d->beam_graph) {
        if (graph) CHECK(cudaGraphExecDestroy(graph));
        graph = nullptr;
    }
    if (d->beam_cache) CHECK(cudaFree(d->beam_cache));
    d->beam_cache = nullptr;
    d->beam_slots = 0;
}
#endif
void dev_close(device *d) {
    if (!d) return;
    if (d->stream) CHECK(GPU(StreamSynchronize)(d->stream));
    if (d->graph) CHECK(GPU(GraphExecDestroy)(d->graph));
#if !defined(__HIPCC__)
    beam_release(d);
#endif
    dev_weights_done(d);
    while (d->used) CHECK(GPU(Free)(d->blocks[--d->used].ptr));
    if (d->blas) CHECK(DESTROY(d->blas));
    if (d->stream) CHECK(GPU(StreamDestroy)(d->stream));
    delete d;
}
void dev_write(device *d, buf y, const float *x, size_t count) {
    CHECK(GPU(MemcpyAsync)(y, x, count * 4, GPU(MemcpyHostToDevice), d->stream));
}
void dev_read(device *d, float *y, buf x, size_t count) {
    CHECK(GPU(MemcpyAsync)(y, x, count * 4, GPU(MemcpyDeviceToHost), d->stream));
    dev_sync(d);
}
buf dev_alloc(device *d, size_t count, const float *init) {
    void *p = allocate(d, count * 4);
    if (p && init) {
        /* Initializers may live on the caller's stack. */
        if (!CHECK(GPU(Memcpy)(p, init, count * 4, GPU(MemcpyHostToDevice)))) return nullptr;
    }
    return p;
}
__global__ void unpack_bf16(half *y, const uint16_t *src, int count) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) y[i] = __float2half(__uint_as_float((unsigned)src[i] << 16));
}
buf dev_weight(device *d, size_t count, const uint16_t *src, int per_token) {
    (void)per_token;
    if (count > scratch_count) return nullptr;
    half *w = (half *)allocate(d, count * 2);
    if (d->staging) {
        memcpy(d->staging, src, count * sizeof(uint16_t));
        src = (const uint16_t *)d->staging;
    }
    if (!w) return nullptr;
    if (!d->mapped &&
        !CHECK(GPU(MemcpyAsync)(d->scratch, src, count * 2, GPU(MemcpyHostToDevice), d->stream)))
        return nullptr;
    const uint16_t *input = d->mapped ? (const uint16_t *)d->mapped : (const uint16_t *)d->scratch;
    unpack_bf16<<<groups(count), 256, 0, d->stream>>>(w, input, (int)count);
    /* Make sure the file mapping may be released, including on load errors. */
    return dev_sync(d) ? w : nullptr;
}
#ifdef COHERE_GFX11
/* One RDNA 3 wave computes a 32 x 64 tile of X W^T. Replicate each
 * 16-element input fragment between the two half-waves. The output
 * fragments hold alternating rows, even in lanes 0..15 and odd in 16..31.
 * RDNA 3 layout: https://gpuopen.com/learn/wmma_on_rdna3/ */
using H16 = _Float16 __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
__global__ void wmma_gemm(float *__restrict__ out, const H16 *__restrict__ x,
                          const H16 *__restrict__ w, int rows, int cols, int k16) {
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 16;
    int row = blockIdx.y * 64 + (wave / 2) * 32;
    int col = blockIdx.x * 128 + (wave % 2) * 64;
    if (row >= rows || col >= cols) return;
    F8 acc[2][4] = {};
    for (int k = 0; k < k16; k++) {
        H16 a = x[(row + lane) * k16 + k], b = x[(row + lane + 16) * k16 + k];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            H16 frag = w[(col + lane + j * 16) * k16 + k];
            acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, frag, acc[0][j]);
            acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag, acc[1][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int p = 0; p < 8; p++) {
            int r = row + i * 16 + 2 * p + (threadIdx.x / 16) % 2;
            if (r < rows) {
#pragma unroll
                for (int j = 0; j < 4; j++) out[r * cols + col + j * 16 + lane] = acc[i][j][p];
            }
        }
    }
}
#endif
void linear(device *d, buf y, buf x, buf w, int m, int n, int k) {
    if (d->failed) return;
    if (m == 1) {
        Params s = {n, k, 0, 0, 0};
        matrix_vector<<<(n + 7) / 8, 256, 0, d->stream>>>((float *)y, (float *)x, (half *)w, s);
        return;
    }
    int real = m;
#ifdef COHERE_GFX11
    bool use_wmma = n % 64 == 0 && k % 16 == 0;
    if (use_wmma) m = ((m + 31) / 32) * 32;
#endif
    if (m * k > scratch_count) {
        d->failed = 1;
        return;
    }
    Params s = {real * k, m * k, 0, 0, 0};
    cast_half<<<groups(m * k), 256, 0, d->stream>>>(d->scratch, (float *)x, s);
#ifdef COHERE_GFX11
    if (use_wmma) {
        dim3 grid((n + 127) / 128, (m + 63) / 64);
        wmma_gemm<<<grid, 128, 0, d->stream>>>((float *)y, (const H16 *)d->scratch, (const H16 *)w,
                                               real, n, k / 16);
        return;
    }
#endif
    const float one = 1, zero = 0;
    /* Row-major X W^T = column-major (W^T X)^T with leading dimension k. */
#if defined(__HIPCC__)
    CHECK(rocblas_gemm_ex(d->blas, rocblas_operation_transpose, rocblas_operation_none, n, m, k,
                          &one, w, rocblas_datatype_f16_r, k, d->scratch, rocblas_datatype_f16_r, k,
                          &zero, y, rocblas_datatype_f32_r, n, y, rocblas_datatype_f32_r, n,
                          rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
#else
    CHECK(cublasGemmEx(d->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w, CUDA_R_16F, k,
                       d->scratch, CUDA_R_16F, k, &zero, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT));
#endif
}
void embedding(device *d, buf y, int row, buf w, int token) {
    Params s = {token, row, 0, 0, 0, d->capturing ? d->step : nullptr};
    token_row<<<4, 256, 0, d->stream>>>((float *)y, (half *)w, s);
}
/* Every step writes the same buffers and launches the same grid sizes,
 * including across different audio lengths. Only three scalar inputs vary.
 * The copy is ordered after the prompt and before capture or replay. */
int dev_replay(device *d, int token, int pos, int frames) {
    if (d->eager || d->failed) return 0;
    d->host_step = {token, pos, frames};
    if (!CHECK(GPU(MemcpyAsync)(d->step, &d->host_step, sizeof(DecodeStep), GPU(MemcpyHostToDevice),
                                d->stream)))
        return 0;
    if (d->graph) {
        CHECK(GPU(GraphLaunch)(d->graph, d->stream));
        return 1;
    }
    if (GPU(StreamBeginCapture)(d->stream, GPU(StreamCaptureModeThreadLocal)) != GPU(Success)) {
        (void)GPU(GetLastError)();
        d->eager = true;
    } else
        d->capturing = true;
    return 0;
}
static bool end_capture(device *d, GPU(GraphExec_t) *exec) {
    GPU(Graph_t) graph = nullptr;
    auto err = GPU(StreamEndCapture)(d->stream, &graph);
    if (err == GPU(Success) && graph) {
#if defined(__HIPCC__) || CUDART_VERSION < 12000
        err = GPU(GraphInstantiate)(exec, graph, nullptr, nullptr, 0);
#else
        err = cudaGraphInstantiate(exec, graph, 0);
#endif
    }
    if (graph) CHECK(GPU(GraphDestroy)(graph));
    if (err != GPU(Success) || !*exec) {
        *exec = nullptr;
        (void)GPU(GetLastError)();
        return false;
    }
    return true;
}
int dev_commit(device *d) {
    if (!d->capturing) return 1;
    d->capturing = false;
    if (!end_capture(d, &d->graph)) {
        d->eager = true;
        return 0;
    }
    CHECK(GPU(GraphLaunch)(d->graph, d->stream));
    return 1;
}
int top_token(device *d, buf logits) {
    int id = -1;
    select_token<<<1, 256, 0, d->stream>>>(d->token, (float *)logits);
    CHECK(GPU(MemcpyAsync)(&id, d->token, 4, GPU(MemcpyDeviceToHost), d->stream));
    return dev_sync(d) ? id : -1;
}
void launch(device *d, enum operation op, buf y, buf a, buf b, buf c, int n, int p, int q, int r) {
    if (d->failed) return;
    Params s = {n, p, q, r, (int)op, d->capturing ? d->step : nullptr};
#define DISPATCH(kernel, num)                                                                      \
    kernel<<<num, 256, 0, d->stream>>>((float *)y, (float *)a, (float *)b, (float *)c, s)
    switch (op) {
    case GROUP_NORM:
        DISPATCH(group_norm, 1);
        break;
    case NORM:
        DISPATCH(rms_norm, n);
        break;
    case HEAD_NORM:
        DISPATCH(head_norm, (n + 7) / 8);
        break;
    case ATTENTION:
        DISPATCH(attend, n * 8);
        break;
    default:
        DISPATCH(pointwise, groups(n));
        break;
    }
#undef DISPATCH
}

#include "gpu_parallel.h"
#if defined(__HIPCC__)
const beam_ops dev_beam = {};
#else
#include "gpu_beam.h"
#endif
