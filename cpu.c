#include "internal.h"
#include <assert.h>
#include <cblas.h>
#if defined(_OPENMP) && (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__)))
#define PACKED_MATVEC
#include <immintrin.h>
#endif
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#define PARALLEL_IF(expr) _Pragma(#expr)
#define PARALLEL(condition) PARALLEL_IF(omp parallel for schedule(static) num_threads(d->threads) if(condition))
#else
#define PARALLEL(condition)
#endif

enum { PANEL_ROWS = 32, PANEL_FLOATS = PANEL_ROWS * 4096 };

/* OpenBLAS receives the same [output,input] weight layout as the model.
 * The eight attention heads have independent workspaces. */
struct device {
    void *allocations[2304];
    int used, threads;
    float *panels; /* one scratch panel per OpenMP worker */
    float scores[8][LIMIT * LIMIT];
};
const char *cohere_backend(void) {
    return "OpenBLAS";
}
device *dev_open(int threads) {
    device *d = calloc(1, sizeof *d);
    if (!d) return NULL;
#ifdef _OPENMP
    /* One parallel region at a time. Avoid a second pool of spinning
     * OpenBLAS workers alongside the OpenMP parallel loops. */
    int available = omp_get_num_procs();
    d->threads = threads > 0 ? (threads < available ? threads : available) : 1;
    if (threads > 0) openblas_set_num_threads(1);
#if defined(PACKED_MATVEC) && !defined(__AVX512F__)
    if (d->threads > 1) d->panels = dev_alloc(d, (size_t)d->threads * PANEL_FLOATS, NULL);
#endif
#else
    if (threads > 0) openblas_set_num_threads(threads);
#endif
    return d;
}
void dev_weights_done(device *d) {
    (void)d;
}
void dev_close(device *d) {
    if (!d) return;
    while (d->used) free(d->allocations[--d->used]);
    free(d);
}
int dev_sync(device *d) {
    (void)d;
    return 1;
}
buf dev_alloc(device *d, size_t count, const float *init) {
    if (d->used >= 2304) return NULL;
    float *p = NULL;
    if (posix_memalign((void **)&p, 64, count * 4)) return NULL;
    d->allocations[d->used++] = p;
    if (init) memcpy(p, init, count * 4);
    return p;
}
/* Dense weights have a cache-line header. Keep the original 16 bits for
 * token projections, and for audio when panel storage is available. */
typedef struct {
    int packed;
    char pad[60];
} cpu_matrix;
static float expand(uint16_t word) {
    uint32_t bits = (uint32_t)word << 16;
    float x;
    memcpy(&x, &bits, 4);
    return x;
}
buf dev_weight(device *d, size_t count, const uint16_t *src, int per_token) {
#ifdef PACKED_MATVEC
    int packed = d->panels || (per_token && d->threads > 1);
#else
    (void)per_token;
    int packed = 0;
#endif
    size_t storage = packed ? (count + 1) / 2 : count;
    cpu_matrix *w = dev_alloc(d, sizeof(cpu_matrix) / 4 + storage, NULL);
    if (!w) return NULL;
    w->packed = packed;
    if (packed)
        memcpy(w + 1, src, count * sizeof(*src));
    else {
        float *out = (float *)(w + 1);
        for (size_t i = 0; i < count; i++) out[i] = expand(src[i]);
    }
    return w;
}
#ifdef PACKED_MATVEC
#if defined(__AVX512F__)
static inline __m512 widen16(const uint16_t *p) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16));
}
static inline float dot_bf16(const uint16_t *row, const float *x, int k) {
    __m512 a = _mm512_setzero_ps(), b = a, c = a, e = a;
    for (int j = 0; j < k; j += 64) {
        a = _mm512_fmadd_ps(widen16(row + j), _mm512_loadu_ps(x + j), a);
        b = _mm512_fmadd_ps(widen16(row + j + 16), _mm512_loadu_ps(x + j + 16), b);
        c = _mm512_fmadd_ps(widen16(row + j + 32), _mm512_loadu_ps(x + j + 32), c);
        e = _mm512_fmadd_ps(widen16(row + j + 48), _mm512_loadu_ps(x + j + 48), e);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, e)));
}
#else
static inline __m256 widen8(const uint16_t *p) {
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p)), 16));
}
static inline float dot_bf16(const uint16_t *row, const float *x, int k) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, e = a;
    for (int j = 0; j < k; j += 32) {
        a = _mm256_fmadd_ps(widen8(row + j), _mm256_loadu_ps(x + j), a);
        b = _mm256_fmadd_ps(widen8(row + j + 8), _mm256_loadu_ps(x + j + 8), b);
        c = _mm256_fmadd_ps(widen8(row + j + 16), _mm256_loadu_ps(x + j + 16), c);
        e = _mm256_fmadd_ps(widen8(row + j + 24), _mm256_loadu_ps(x + j + 24), e);
    }
    __m256 v = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, e));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(h);
}
#endif
static void packed_linear(device *d, float *out, const float *x, const uint16_t *w, int m, int n,
                          int k) {
    /* A prompt or a confirmed prefix shares each weight row across several tokens.
     * Keep the row in cache and enter the parallel region once per projection. */
    PARALLEL(1)
    for (int i = 0; i < n; i++) {
        const uint16_t *row = w + (size_t)i * k;
        for (int r = 0; r < m; r++) out[r * n + i] = dot_bf16(row, x + r * k, k);
    }
}
/* The encoder repeatedly reads the same large matrices for short windows.
 * Expand contiguous output rows in each worker's scratch space just before
 * BLAS uses them. The widest input is the 4096-channel subsampling output. */
static void panel_linear(device *d, float *out, const float *x, const uint16_t *w, int m, int n,
                         int k) {
    assert(k <= PANEL_FLOATS / PANEL_ROWS);
    PARALLEL(1)
    for (int i = 0; i < n; i += PANEL_ROWS) {
        int rows = n - i < PANEL_ROWS ? n - i : PANEL_ROWS;
        float *panel = d->panels + (size_t)omp_get_thread_num() * PANEL_FLOATS;
        const uint16_t *src = w + (size_t)i * k;
        for (int j = 0; j < rows * k; j++) panel[j] = expand(src[j]);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, rows, k, 1, x, k, panel, k, 0,
                    out + i, n);
    }
}
#endif
void dev_write(device *d, buf y, const float *x, size_t n) {
    (void)d;
    memcpy(y, x, n * 4);
}
void dev_read(device *d, float *y, buf x, size_t n) {
    (void)d;
    memcpy(y, x, n * 4);
}
void linear(device *d, buf y, buf x, buf w, int m, int n, int k) {
    (void)d;
    cpu_matrix *weight = w;
    w = weight + 1;
#ifdef PACKED_MATVEC
    if (weight->packed) {
        if (d->panels && m > PROMPT)
            panel_linear(d, y, x, w, m, n, k);
        else
            packed_linear(d, y, x, w, m, n, k);
        return;
    }
#endif
    int slices = 1;
#ifdef _OPENMP
    if ((size_t)m * n * k >= 262144) slices = d->threads;
    if (slices > n / 16) slices = n / 16;
    if (slices < 1) slices = 1;
#endif
    /* Split output channels on cache-line boundaries. Each worker writes
     * only its own columns, with the original output row stride. */
    PARALLEL(slices > 1)
    for (int i = 0; i < slices; i++) {
        int begin = (i * (n / 16) / slices) * 16,
            end = i + 1 == slices ? n : ((i + 1) * (n / 16) / slices) * 16;
        float *out = (float *)y + begin;
        float *a = (float *)w + begin * k;
        if (m == 1)
            cblas_sgemv(CblasRowMajor, CblasNoTrans, end - begin, k, 1, a, k, x, 1, 0, out, 1);
        else
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, end - begin, k, 1, x, k, a, k,
                        0, out, n);
    }
}
void embedding(device *d, buf y, int row, buf table, int token) {
    (void)d;
    y = (float *)y + row * DEC;
    cpu_matrix *weight = table;
    if (weight->packed) {
        const uint16_t *values = (const uint16_t *)(weight + 1) + token * DEC;
        for (int j = 0; j < DEC; j++) ((float *)y)[j] = expand(values[j]);
    } else
        memcpy(y, (float *)(weight + 1) + token * DEC, DEC * 4);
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
/* Parallel decoding and attention_gemm() are CUDA only. */
int dev_parallel(device *d, size_t slot_bytes) {
    (void)d;
    (void)slot_bytes;
    return 0;
}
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
    (void)d;
    float *v = logits;
    int best = 0;
    for (int i = 1; i < VOCAB; i++)
        if (v[i] > v[best]) best = i;
    return isfinite(v[best]) ? best : -1;
}

static float sigmoid(float x) {
    return 1 / (1 + expf(-x));
}
static void attend(device *d, float *out, const float *q, const float *k, const float *v, int rows,
                   int keys, int dim, int kvheads) {
    int width = dim * 8, stride = kvheads * dim;
    PARALLEL(rows > 1 || keys > 32)
    for (int h = 0; h < 8; h++) {
        float *s = d->scores[h];
        int kv = h * kvheads / 8 * dim;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, keys, dim, 1 / sqrtf(dim),
                    q + h * dim, width, k + kv, stride, 0, s, keys);
        for (int i = 0; i < rows; i++) {
            float *p = s + i * keys, mx = p[0], sum = 0;
            if (kvheads == 4 && rows > 1)
                for (int j = keys - rows + i + 1; j < keys; j++) p[j] = -INFINITY;
            for (int j = 1; j < keys; j++)
                if (p[j] > mx) mx = p[j];
            for (int j = 0; j < keys; j++) sum += (p[j] = expf(p[j] - mx));
            for (int j = 0; j < keys; j++) p[j] /= sum;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, dim, keys, 1, s, keys, v + kv,
                    stride, 0, out + h * dim, width);
    }
}
void launch(device *d, enum operation op, buf dst, buf src, buf weight, buf extra, int n, int p,
            int q, int r) {
    float *y = dst, *a = src, *b = weight, *c = extra;
    switch (op) {
    case BIAS:
    case BIAS_SILU:
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) {
            float x = a[i] + b[i % p];
            y[i] = op == BIAS ? x : x * sigmoid(x);
        }
        break;
    case RESIDUAL:
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) y[i] += (a[i] + (r ? b[i % p] : 0)) * (q ? .5f : 1);
        break;
    case SILU_GATE:
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) y[i] = a[i] * sigmoid(a[i]) * b[i];
        break;
    case GLU:
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) {
            int j = i / p * (2 * p) + i % p;
            y[i] = (a[j] + b[i % p]) * sigmoid(a[j + p] + b[i % p + p]);
        }
        break;
    case DEPTH:
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) {
            float s = c[i % p];
            for (int j = 0; j < 9; j++) {
                int k = i + (j - 4) * p;
                if (k >= 0 && k < n) s += a[k] * b[(i % p) * 9 + j];
            }
            y[i] = s * sigmoid(s);
        }
        break;
    case SUBSAMPLE:
        /* HWC storage. The first layer has a single input channel. */
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) {
            int ch = i % 256, t = i / 256 / (q / 2), f = i / 256 % (q / 2);
            float s = c[ch];
            for (int u = 0; u < 3; u++)
                for (int v = 0; v < 3; v++) {
                    int h = t * 2 + u - 1, w = f * 2 + v - 1;
                    if (h >= 0 && h < p && w >= 0 && w < q)
                        s += a[(h * q + w) * r + (r == 1 ? 0 : ch)] * b[ch * 9 + u * 3 + v];
                }
            y[i] = r == 1 ? s * sigmoid(s) : s;
        }
        break;
    case TRANSPOSE:
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) y[i] = a[(i / 4096) * 4096 + (i % 16) * 256 + (i / 16) % 256];
        break;
    case NORM:
        a += q;
        PARALLEL(n * p >= 32768)
        for (int i = 0; i < n; i++) {
            float s = 0;
            for (int j = 0; j < p; j++) {
                float z = a[i * p + j];
                s += z * z;
            }
            float scale = 1 / sqrtf(s / p + 2.44140625e-10f);
            for (int j = 0; j < p; j++) y[i * p + j] = a[i * p + j] * scale * b[j];
        }
        break;
    case HEAD_NORM:
        if (q == 4) y += r * KV;
        launch(d, NORM, y, a, b, NULL, n, p, 0, 0);
        if (!q) break;
        a = y;
        PARALLEL(n * p >= 32768)
        for (int t = 0; t < n / q; t++)
            for (int j = 0; j < p / 2; j++) {
                float theta = (t + r) * powf(1e4f, -2.f * j / p);
                float co = cosf(theta), si = sinf(theta);
                for (int h = 0; h < q; h++) {
                    int i = (t * q + h) * p + j;
                    float x = a[i], z = a[i + p / 2];
                    y[i] = x * co - z * si;
                    y[i + p / 2] = z * co + x * si;
                }
            }
        break;
    case ATTENTION:
        attend(d, y, a, b, c, n, p, q, r);
        break;
    case CACHE:
        memcpy(y + p, a, n * 4);
        break;
    case WINDOW:
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) {
            int t = i / (p * 5) + (i % 5 - 2) * r;
            y[i] = t < 0 || t >= q ? 0 : a[t * p + (i / 5) % p];
        }
        break;
    case ADD_SUB:
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) y[i] += a[(i / 2048) * 256 + i % 256] + b[i % 2048];
        break;
    case GELU:
        PARALLEL(n >= 32768)
        for (int i = 0; i < n; i++) {
            float x = a[i] + b[i % 256];
            y[i] = .5f * x * (1 + erff(x * .7071067811865475f));
        }
        break;
    case GROUP_NORM: {
        double sum = 0, sq = 0;
        for (int i = 0; i < n; i++) sum += a[i];
        float mean = sum / n;
        for (int i = 0; i < n; i++) {
            float z = a[i] - mean;
            sq += z * z;
        }
        float scale = 1 / sqrtf(sq / n + 1e-5f);
        for (int i = 0; i < n; i++) y[i] = (a[i] - mean) * scale * b[i % 256] + c[i % 256];
        break;
    }
    default:
        abort();
    }
}
