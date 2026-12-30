/* Compiled as CUDA, HIP or Metal Shading Language. The host dispatches
 * fixed 256-thread groups, eight 32-lane subgroups on the tested GPUs.
 * Tensor addressing and reduction order are identical across backends. */
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define KERNEL kernel
#define GLOBAL device
#define LOCAL threadgroup
#define FN inline
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define GRID                                                                                       \
    , uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],               \
        uint block [[threadgroup_position_in_grid]]
#define INDEX
constant bool beam [[function_constant(0)]];
#define BEAM_ARGS , device const BeamRow *rows [[buffer(5), function_constant(beam)]]
#define PARAMS constant Params &s [[buffer(4)]]
#define ARG(T, x, id) device T *x [[buffer(id)]]
#define RSQRT rsqrt
#define WARP_SUM(x) simd_sum(x)
#else
#define KERNEL __global__
#define GLOBAL
#define LOCAL __shared__
#define FN __device__ __forceinline__
#define SYNC __syncthreads()
#define GRID
#define INDEX                                                                                      \
    const int lane = threadIdx.x, block = blockIdx.x;                                              \
    [[maybe_unused]] const int i = block * 256 + lane
#define BEAM_ARGS
#define PARAMS Params s
#define ARG(T, x, id) T *x
#define RSQRT rsqrtf
FN float warp_sum(float x) {
    for (int delta = 16; delta; delta >>= 1) {
#if defined(__HIPCC__)
        x += __shfl_down(x, delta, 32);
#else
        x += __shfl_down_sync(0xffffffffu, x, delta);
#endif
    }
    return x;
}
#define WARP_SUM(x) warp_sum(x)
#endif

struct DecodeStep {
    int token, position, frames;
};
struct Params {
    int n, p, q, r, op;
#ifndef __METAL_VERSION__
    const DecodeStep *step = nullptr;
#endif
};
#define FLOAT_ARGS                                                                                 \
    ARG(float, y, 0), ARG(const float, a, 1), ARG(const float, b, 2), ARG(const float, c, 3),      \
        PARAMS GRID
FN float gate(float x) {
    return 1.f / (1.f + exp(-x));
}

/* Only the non-reduction operations share this entry point. */
KERNEL void pointwise(FLOAT_ARGS) {
    INDEX;
    int n = s.n, p = s.p, q = s.q, r = s.r;
    if ((int)i >= n) return;
    int idx = (int)i;
    switch (s.op) {
    case BIAS:
    case BIAS_SILU: {
        float x = a[i] + b[idx % p];
        y[i] = s.op == BIAS ? x : x * gate(x);
        break;
    }
    case RESIDUAL:
        y[i] += (a[i] + (r ? b[idx % p] : 0.f)) * (q ? .5f : 1.f);
        break;
    case SILU_GATE:
        y[i] = a[i] * gate(a[i]) * b[i];
        break;
    case GLU: {
        int j = idx / p * (2 * p) + idx % p;
        y[i] = (a[j] + b[idx % p]) * gate(a[j + p] + b[idx % p + p]);
        break;
    }
    case DEPTH: {
        int ch = idx % p;
        float z = c[ch];
        for (int j = 0; j < 9; j++) {
            int k = idx + (j - 4) * p;
            if (k >= 0 && k < n) z += a[k] * b[ch * 9 + j];
        }
        y[i] = z * gate(z);
        break;
    }
    case SUBSAMPLE: {
        int ch = idx % 256, t = idx / 256 / (q / 2), f = idx / 256 % (q / 2);
        float z = c[ch];
        for (int u = 0; u < 3; u++)
            for (int v = 0; v < 3; v++) {
                int h = t * 2 + u - 1, w = f * 2 + v - 1;
                if (h >= 0 && h < p && w >= 0 && w < q)
                    z += a[(h * q + w) * r + (r == 1 ? 0 : ch)] * b[ch * 9 + u * 3 + v];
            }
        y[i] = r == 1 ? z * gate(z) : z;
        break;
    }
    case TRANSPOSE:
        y[i] = a[(idx / 4096) * 4096 + (idx % 16) * 256 + (idx / 16) % 256];
        break;
    case CACHE:
#ifndef __METAL_VERSION__
        if (s.step) p = s.step->position * n;
#endif
        y[i + p] = a[i];
        break;
    case WINDOW: {
        int t = idx / (p * 5) + (idx % 5 - 2) * r;
        y[i] = t < 0 || t >= q ? 0.f : a[t * p + (idx / 5) % p];
        break;
    }
    case ADD_SUB:
        y[i] += a[(idx / 2048) * 256 + idx % 256] + b[idx % 2048];
        break;
    case GELU: {
        float x = a[i] + b[idx % 256];
        // Normal CDF via the Abramowitz and Stegun 7.1.26 approximation.
        float z = fabs(x) * .7071067811865475f;
        float t = 1.f / (1.f + .3275911f * z);
        float tail =
            (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - .284496736f) * t +
             .254829592f) *
            t * exp(-z * z);
        y[i] = .5f * x * (x >= 0.f ? 2.f - tail : tail);
        break;
    }
    }
}
/* One subgroup normalizes one head. Self-attention applies RoPE in the
 * same pass and the decoder's four key heads write straight into the cache.
 * Cross-attention passes q=0 and needs only the normalization. */
KERNEL void head_norm(FLOAT_ARGS BEAM_ARGS) {
    INDEX;
    int row = i / 32, x = lane % 32, dim = s.p, heads = s.q, pos = s.r;
    if (row >= s.n) return;
#ifndef __METAL_VERSION__
    if (s.step) pos = s.step->position;
#endif
    float sum = 0;
    for (int h = x; h < dim; h += 32) {
        float z = a[row * dim + h];
        sum += z * z;
    }
    sum = WARP_SUM(sum);
#if defined(__HIPCC__)
    sum = __shfl(sum, 0, 32);
#elif !defined(__METAL_VERSION__)
    sum = __shfl_sync(0xffffffffu, sum, 0);
#endif
    float scale = RSQRT(sum / dim + 2.44140625e-10f);
    if (!heads) {
        for (int h = x; h < dim; h += 32) y[row * dim + h] = a[row * dim + h] * scale * b[h];
        return;
    }
    int halfdim = dim / 2, dest = (heads == 4 ? pos * heads : 0) + row;
#ifdef __METAL_VERSION__
    if (beam) {
        device const BeamRow &item = rows[row / heads];
        /* The shared RoPE loop adds the query row to the base position. */
        pos = item.pos - row / heads;
        if (heads == 4) dest = item.offset[item.pos] / dim + row % heads;
    }
#endif
    for (int h = x; h < halfdim; h += 32) {
        float theta = (row / heads + pos) * pow(10000.f, -float(h) / halfdim);
        float co = cos(theta), si = sin(theta);
        float u = a[row * dim + h] * scale * b[h];
        float v = a[row * dim + h + halfdim] * scale * b[h + halfdim];
        y[dest * dim + h] = u * co - v * si;
        y[dest * dim + h + halfdim] = v * co + u * si;
    }
}

KERNEL void rms_norm(FLOAT_ARGS) {
    INDEX;
    LOCAL float sums[8];
    int base = block * s.p;
    a += s.q;
    float sum = 0;
    for (int j = lane; j < s.p; j += 256) {
        float x = a[base + j];
        sum += x * x;
    }
    sum = WARP_SUM(sum);
    if ((lane & 31) == 0) sums[lane / 32] = sum;
    SYNC;
    sum = 0;
    for (int j = 0; j < 8; j++) sum += sums[j];
    float scale = RSQRT(sum / s.p + 2.44140625e-10f);
    for (int j = lane; j < s.p; j += 256) y[base + j] = a[base + j] * scale * b[j];
}

KERNEL void attend(FLOAT_ARGS BEAM_ARGS) {
    INDEX;
    LOCAL float scores[512];
    LOCAL float scratch[8], partial[8 * 160];
    int keys = s.p, dim = s.q, kvheads = s.r;
#ifndef __METAL_VERSION__
    if (s.step) keys = kvheads == 4 ? s.step->position + 1 : s.step->frames;
#endif
    if (kvheads == 4 && s.n > 1) keys -= s.n - 1 - int(block / 8); /* causal prompt */
    int head = block % 8, kv = (head * kvheads / 8) * dim;
    int stride = kvheads * dim;
#ifdef __METAL_VERSION__
    device const int *offset = nullptr;
    if (beam) {
        device const BeamRow &item = rows[block / 8];
        keys = kvheads == 4 ? item.pos + 1 : item.frames;
        if (kvheads == 4)
            offset = item.offset;
        else
            kv += item.audio;
    }
#endif
    int warp = lane / 32, x = lane % 32;
    /* Each subgroup handles every eighth key. Keep the query resident
     * across keys. The encoder has 96 or 160 channels per head, decoder 128. */
    int base = block * dim + x;
    float q0 = a[base], q1 = a[base + 32], q2 = a[base + 64];
    float q3 = dim >= 128 ? a[base + 96] : 0, q4 = dim == 160 ? a[base + 128] : 0;
    float mx = -3.4028234e38f;
    for (int j = warp; j < keys; j += 8) {
        int k = j * stride + kv + x;
#ifdef __METAL_VERSION__
        if (offset) k = offset[j] + kv + x;
#endif
        float dot = q0 * b[k] + q1 * b[k + 32] + q2 * b[k + 64];
        if (dim >= 128) dot += q3 * b[k + 96];
        if (dim == 160) dot += q4 * b[k + 128];
        dot = WARP_SUM(dot) * RSQRT(float(dim));
        if (!x) {
            scores[j] = dot;
            mx = fmax(mx, dot);
        }
    }
    if (!x) scratch[warp] = mx;
    SYNC;
    mx = scratch[0];
    for (int j = 1; j < 8; j++) mx = fmax(mx, scratch[j]);
    SYNC;
    float sum = 0;
    for (int j = lane; j < keys; j += 256) {
        float z = exp(scores[j] - mx);
        scores[j] = z;
        sum += z;
    }
    sum = WARP_SUM(sum);
    if (!x) scratch[warp] = sum;
    SYNC;
    /* Split the value reduction over keys as well as channels. This
     * avoids a dependency chain as long as the utterance on a single lane. */
    float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0;
    for (int j = warp; j < keys; j += 8) {
        int k = j * stride + kv + x;
#ifdef __METAL_VERSION__
        if (offset) k = offset[j] + kv + x;
#endif
        float z = scores[j];
        v0 += z * c[k];
        v1 += z * c[k + 32];
        v2 += z * c[k + 64];
        if (dim >= 128) v3 += z * c[k + 96];
        if (dim == 160) v4 += z * c[k + 128];
    }
    int k = warp * 160 + x;
    partial[k] = v0;
    partial[k + 32] = v1;
    partial[k + 64] = v2;
    if (dim >= 128) partial[k + 96] = v3;
    if (dim == 160) partial[k + 128] = v4;
    SYNC;
    if ((int)lane < dim) {
        float v = 0;
        sum = 0;
        for (int j = 0; j < 8; j++) {
            sum += scratch[j];
            v += partial[j * 160 + lane];
        }
        y[block * dim + lane] = v / sum;
    }
}
KERNEL void select_token(ARG(int, y, 0), ARG(const float, a, 1) GRID) {
    INDEX;
    LOCAL int best[256];
    int k = lane;
    for (int j = lane + 256; j < 16384; j += 256)
        if (a[j] > a[k]) k = j;
    best[lane] = k;
    SYNC;
    for (int step = 128; step; step /= 2) {
        if ((int)lane < step) {
            int u = best[lane], v = best[lane + step];
            if (a[v] > a[u] || (a[u] == a[v] && v < u)) best[lane] = v;
        }
        SYNC;
    }
    if (!lane) y[0] = isfinite(a[best[0]]) ? best[0] : -1;
}

KERNEL void token_row(ARG(float, y, 0), ARG(const half, table, 1), PARAMS GRID) {
    INDEX;
    int token = s.n;
#ifndef __METAL_VERSION__
    if (s.step) token = s.step->token;
#endif
    if (i < 1024) y[s.p * 1024 + i] = float(table[token * 1024 + i]);
}
KERNEL void cast_half(ARG(half, y, 0), ARG(const float, a, 1), PARAMS GRID) {
    INDEX;
    if ((int)i < s.p) y[i] = (int)i < s.n ? half(a[i]) : half(0.f);
}
KERNEL void matrix_vector(ARG(float, y, 0), ARG(const float, a, 1), ARG(const half, w, 2),
                          PARAMS GRID) {
    INDEX;
    int row = block * 8 + lane / 32;
    if (row >= s.n) return;
    /* The decoder widths are multiples of 128. Four adjacent values per
     * lane keep the memory transactions wide and the four FMAs independent. */
    GLOBAL const float4 *x4 = (GLOBAL const float4 *)a;
    float sx = 0, sy = 0, sz = 0, sw = 0;
    for (int j = lane % 32; j < s.p / 4; j += 32) {
        float4 v = x4[j];
        int offset = row * (s.p / 4) + j;
#ifdef __METAL_VERSION__
        float4 h = float4(((device const half4 *)w)[offset]);
        sx += h.x * v.x;
        sy += h.y * v.y;
        sz += h.z * v.z;
        sw += h.w * v.w;
#else
        struct alignas(8) Pack {
            half2 a, b;
        };
        Pack h = ((const Pack *)w)[offset];
        float2 lo = __half22float2(h.a), hi = __half22float2(h.b);
        sx += lo.x * v.x;
        sy += lo.y * v.y;
        sz += hi.x * v.z;
        sw += hi.y * v.w;
#endif
    }
    float sum = (sx + sy) + (sz + sw);
    sum = WARP_SUM(sum);
    if ((lane & 31) == 0) y[row] = sum;
}

KERNEL void group_norm(FLOAT_ARGS) {
    INDEX;
    LOCAL float scratch[8];
    float mean = 0, scale = 0;
    for (int pass = 0; pass < 2; pass++) {
        float sum = 0;
        for (int j = lane; j < s.n; j += 256) {
            float x = a[j] - mean;
            sum += pass ? x * x : x;
        }
        sum = WARP_SUM(sum);
        if ((lane & 31) == 0) scratch[lane / 32] = sum;
        SYNC;
        sum = 0;
        for (int k = 0; k < 8; k++) sum += scratch[k];
        SYNC;
        if (!pass)
            mean = sum / s.n;
        else
            scale = RSQRT(sum / s.n + 1e-5f);
    }
    for (int j = lane; j < s.n; j += 256) y[j] = (a[j] - mean) * scale * b[lane] + c[lane];
}
