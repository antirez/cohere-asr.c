/* Parallel decoding of the chunks of one recording and the encoder
 * self-attention as batched SGEMMs, for the CUDA backend. Included at the
 * end of gpu.cu. The HIP build compiles the fallbacks at the bottom.
 *
 * A parallel decoder step evaluates a list of rows. Each row carries its
 * own slot (a chunk with its own self-attention cache and audio keys), its
 * absolute position and its input token. A new chunk enters with its six
 * prompt rows in one step, a running chunk with one row. The row kernels
 * repeat the arithmetic of head_norm, attend and select_token, so a single
 * slot reproduces the sequential decoder exactly. */
#if !defined(__HIPCC__)
struct Rows {
    const int *slot, *pos, *tok, *frames, *sel;
};
static Rows rows_of(device *d) {
    const int *r = d->rows;
    return {r, r + ROWS_MAX, r + 2 * ROWS_MAX, r + 3 * ROWS_MAX, r + 4 * ROWS_MAX};
}

__global__ void row_embed(float *y, const half *table, Rows rows) {
    int row = blockIdx.x / 4, i = (blockIdx.x % 4) * 256 + threadIdx.x;
    y[row * 1024 + i] = float(table[rows.tok[row] * 1024 + i]);
}
/* head_norm at each row's position. A nonzero stride sends the keys to
 * position pos of the row's slot, otherwise the queries stay in place. */
__global__ void row_head_norm(float *y, const float *a, const float *b, int n, int heads, int dim,
                              int stride, Rows rows) {
    INDEX;
    int row = i / 32, x = lane % 32;
    if (row >= n) return;
    int r = row / heads, pos = rows.pos[r];
    float sum = 0;
    for (int h = x; h < dim; h += 32) {
        float z = a[row * dim + h];
        sum += z * z;
    }
    sum = WARP_SUM(sum);
    sum = __shfl_sync(0xffffffffu, sum, 0);
    float scale = RSQRT(sum / dim + 2.44140625e-10f);
    int halfdim = dim / 2, dest = row;
    if (stride) {
        y += (size_t)rows.slot[r] * stride;
        dest = pos * heads + row % heads;
    }
    for (int h = x; h < halfdim; h += 32) {
        float theta = pos * pow(10000.f, -float(h) / halfdim);
        float co = cos(theta), si = sin(theta);
        float u = a[row * dim + h] * scale * b[h];
        float v = a[row * dim + h + halfdim] * scale * b[h + halfdim];
        y[dest * dim + h] = u * co - v * si;
        y[dest * dim + h + halfdim] = v * co + u * si;
    }
}
__global__ void row_cache(float *y, const float *a, int n, int width, int stride, Rows rows) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    int r = i / width;
    y[(size_t)rows.slot[r] * stride + rows.pos[r] * width + i % width] = a[i];
}
/* attend() on the row's slot. Self-attention (four key heads) sees
 * positions 0..pos, which is also the causal mask of a prompt. A beam
 * follows its parent's slot at each earlier position. */
template <bool Beam = false>
__global__ void row_attend(float *y, const float *a, const float *b, const float *c, int dim,
                           int kvheads, int stride, Rows rows, const int *owners = nullptr) {
    INDEX;
    LOCAL float scores[512];
    LOCAL float scratch[8], partial[8 * 160];
    int row = block / 8;
    int keys = kvheads == 4 ? rows.pos[row] + 1 : rows.frames[row];
    if (Beam) {
        owners += rows.slot[row] * LIMIT;
    } else {
        b += (size_t)rows.slot[row] * stride;
        c += (size_t)rows.slot[row] * stride;
    }
    int head = block % 8, kv = (head * kvheads / 8) * dim;
    int width = kvheads * dim;
    int warp = lane / 32, x = lane % 32;
    int base = block * dim + x;
    float q0 = a[base], q1 = a[base + 32], q2 = a[base + 64];
    float q3 = dim >= 128 ? a[base + 96] : 0, q4 = dim == 160 ? a[base + 128] : 0;
    float mx = -3.4028234e38f;
    for (int j = warp; j < keys; j += 8) {
        int k = j * width + kv + x + (Beam ? owners[j] : 0);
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
    float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0;
    for (int j = warp; j < keys; j += 8) {
        int k = j * width + kv + x + (Beam ? owners[j] : 0);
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
__global__ void row_gather(float *y, const float *a, int n, int width, Rows rows) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = a[rows.sel[i / width] * width + i % width];
}
/* select_token, one logits row per block. */
__global__ void row_select(int *y, const float *logits) {
    INDEX;
    LOCAL int best[256];
    const float *a = logits + (size_t)block * 16384;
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
    if (!lane) y[block] = isfinite(a[best[0]]) ? best[0] : -1;
}
/* Row-wise softmax of the attention scores, normalized in place. */
__global__ void row_softmax(float *s, int t) {
    INDEX;
    LOCAL float scratch[8];
    float *row = s + (size_t)block * t;
    int warp = lane / 32;
    float mx = -3.4028234e38f;
    for (int j = lane; j < t; j += 256) mx = fmax(mx, row[j]);
    for (int delta = 16; delta; delta >>= 1)
        mx = fmax(mx, __shfl_down_sync(0xffffffffu, mx, delta));
    if ((lane & 31) == 0) scratch[warp] = mx;
    SYNC;
    mx = scratch[0];
    for (int j = 1; j < 8; j++) mx = fmax(mx, scratch[j]);
    SYNC;
    float sum = 0;
    for (int j = lane; j < t; j += 256) {
        float z = exp(row[j] - mx);
        row[j] = z;
        sum += z;
    }
    sum = WARP_SUM(sum);
    if ((lane & 31) == 0) scratch[warp] = sum;
    SYNC;
    sum = 0;
    for (int j = 0; j < 8; j++) sum += scratch[j];
    float inv = 1.f / sum;
    for (int j = lane; j < t; j += 256) row[j] *= inv;
}

/* Each hypothesis has its own self-attention keys and values. All
 * hypotheses in the same chunk share the audio keys and values. */
static int slot_size(int width, bool audio) {
    return 2 * (width * LIMIT * KV + (audio ? MAX_STEPS * DEC : 0));
}
/* Budget half the free memory. A retained beam cache can be reused
 * even if its own allocation has reduced the amount now free. */
int dev_parallel(const cohere_ctx *m, int width) {
    device *d = m->dev;
    size_t free_bytes = 0, total = 0;
    if (d->failed || !CHECK(cudaMemGetInfo(&free_bytes, &total))) return 0;
    size_t floats = (size_t)m->ndec * slot_size(width, true);
    if (width == 1) floats += VOCAB;
    size_t n = free_bytes / 2 / (floats * sizeof(float));
    if (width == BEAM_SIZE && n < (size_t)d->beam_slots) n = d->beam_slots;
    return n > 16 ? 16 : n < 1 ? 1 : (int)n;
}
static bool rows_init(device *d) {
    if (d->failed) return false;
    if (!d->rows) {
        d->rows = (int *)allocate(d, 5 * ROWS_MAX * sizeof(int));
        d->ids = (int *)allocate(d, ROWS_MAX * sizeof(int));
    }
    return d->rows && d->ids;
}
int rows_upload(device *d, const int *rows) {
    if (!rows_init(d)) return 0;
    return CHECK(cudaMemcpyAsync(d->rows, rows, 5 * ROWS_MAX * sizeof(int), cudaMemcpyHostToDevice,
                                 d->stream));
}
void rows_launch(device *d, enum row_op op, buf y, buf a, buf b, buf c, int n, int p, int q,
                 int r) {
    if (d->failed) return;
    Rows rows = rows_of(d);
    float *out = (float *)y;
    const float *x = (const float *)a, *w = (const float *)b, *v = (const float *)c;
    switch (op) {
    case ROW_EMBED:
        row_embed<<<n * 4, 256, 0, d->stream>>>(out, (const half *)a, rows);
        break;
    case ROW_HEAD_NORM:
        row_head_norm<<<(n * p + 7) / 8, 256, 0, d->stream>>>(out, x, w, n * p, p, q, r, rows);
        break;
    case ROW_CACHE:
        row_cache<<<groups(n * p), 256, 0, d->stream>>>(out, x, n * p, p, r, rows);
        break;
    case ROW_ATTENTION:
        row_attend<<<n * 8, 256, 0, d->stream>>>(out, x, w, v, p, q, r, rows);
        break;
    case ROW_GATHER:
        row_gather<<<groups(n * p), 256, 0, d->stream>>>(out, x, n * p, p, rows);
        break;
    }
}
int rows_select(device *d, buf logits, int n, int *ids) {
    if (d->failed) return 0;
    row_select<<<n, 256, 0, d->stream>>>(d->ids, (const float *)logits);
    CHECK(cudaMemcpyAsync(ids, d->ids, n * sizeof(int), cudaMemcpyDeviceToHost, d->stream));
    return dev_sync(d);
}
void dev_copy(device *d, buf y, size_t offset, buf a, size_t count) {
    if (d->failed) return;
    CHECK(cudaMemcpyAsync((float *)y + offset, a, count * 4, cudaMemcpyDeviceToDevice, d->stream));
}
/* Unmasked encoder attention: S = Q K^T per head, row softmax, O = S V,
 * in FP32 like attend(). scores holds heads * t * t floats.
 * COHERE_GEMM_ATTENTION=0 keeps attend(). */
int attention_gemm(device *d, buf y, buf q, buf k, buf v, buf scores, int t, int dim, int heads) {
    if (d->failed || !d->gemm_attention) return 0;
    float *s = (float *)scores;
    const int ld = heads * dim;
    const float scale = 1.f / sqrtf((float)dim), one = 1, zero = 0;
    /* Row-major S_h = Q_h K_h^T is column-major S_h^T = K_h Q_h^T. */
    if (!CHECK(cublasSgemmStridedBatched(d->blas, CUBLAS_OP_T, CUBLAS_OP_N, t, t, dim, &scale,
                                         (const float *)k, ld, dim, (const float *)q, ld, dim,
                                         &zero, s, t, (long long)t * t, heads)))
        return 0;
    row_softmax<<<heads * t, 256, 0, d->stream>>>(s, t);
    /* Row-major O_h = S_h V_h is column-major O_h^T = V_h^T S_h^T. */
    return CHECK(cublasSgemmStridedBatched(d->blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, t, t, &one,
                                           (const float *)v, ld, dim, s, t, (long long)t * t, &zero,
                                           (float *)y, ld, dim, heads));
}
#else
/* Not yet ported to HIP: sequential decoding and attend(). */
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
void rows_launch(device *d, enum row_op op, buf y, buf a, buf b, buf c, int n, int p, int q,
                 int r) {
    (void)op, (void)y, (void)a, (void)b, (void)c, (void)n, (void)p, (void)q, (void)r;
    d->failed = 1;
}
int rows_select(device *d, buf logits, int n, int *ids) {
    (void)d, (void)logits, (void)n, (void)ids;
    return 0;
}
void dev_copy(device *d, buf y, size_t offset, buf a, size_t count) {
    (void)y, (void)offset, (void)a, (void)count;
    d->failed = 1;
}
int attention_gemm(device *d, buf y, buf q, buf k, buf v, buf scores, int t, int dim, int heads) {
    (void)d, (void)y, (void)q, (void)k, (void)v, (void)scores, (void)t, (void)dim, (void)heads;
    return 0;
}
#endif
