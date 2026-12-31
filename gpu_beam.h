/* CUDA beam search. Included by gpu.cu after gpu_parallel.h. The prompt
 * uses the ordinary decoder. Thereafter one row extends each retained
 * prefix. Only the top five tokens and normalizer per row return to the CPU. */
static_assert(MAX_SLOTS * BEAM_SIZE <= ROWS_MAX && int(BEAM_SIZE) <= PROMPT,
              "beam rows must fit in the shared decoder scratch space");
static_assert(MAX_SLOTS * BEAM_SIZE * VOCAB * sizeof(float) <= scratch_count * sizeof(half),
              "beam logits must fit in the unused GEMM workspace");

struct BeamState {
    int owners[MAX_SLOTS * BEAM_SIZE * LIMIT];
    beam_input input[MAX_SLOTS];
    beam_choices choices[MAX_SLOTS * BEAM_SIZE];
};

struct BeamCache {
    float *key, *value, *audio_key, *audio_value;
};

constexpr int beam_kv = BEAM_SIZE * LIMIT * KV;
constexpr int beam_audio = MAX_STEPS * DEC;
static int layer_size(int slots) {
    return slots * slot_size(BEAM_SIZE, slots > 1);
}

/* One self-attention slot per hypothesis, one cross-attention slot per
 * chunk. For a single chunk the encoder's output needs no copy. */
static BeamCache layer_cache(cohere_ctx *m, int i) {
    device *d = m->dev;
    int slots = d->beam_slots;
    float *key = d->beam_cache + (size_t)i * layer_size(slots);
    float *value = key + slots * beam_kv;
    float *audio = value + slots * beam_kv;
    if (slots == 1)
        return {key, value, (float *)m->dec[i].audio_key, (float *)m->dec[i].audio_value};
    return {key, value, audio, audio + slots * beam_audio};
}

struct BeamProjection {
    buf output, weights;
    int width;
};

/* Reduce a pair of columns in the same order as warp_sum. Lanes
 * with the given bit clear keep the first column and the others keep
 * the second, so both reductions share a single shuffle. */
__device__ static float beam_pair(float a, float b, int bit) {
    bool odd = threadIdx.x & bit;
    float other = __shfl_xor_sync(0xffffffffu, odd ? a : b, bit);
    return (odd ? b : a) + other;
}

/* Keep matrix_vector's FP32 inputs, FMA chains and warp reduction.
 * The regular multi-row linear() rounds activations to half, which can
 * change the winning path. */
template <int K, bool Add, bool Grouped, int Rows, int Cols>
__global__ void beam_linear(const float4 *__restrict__ x, BeamProjection a, BeamProjection b,
                            BeamProjection c) {
    int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * Cols, lane = threadIdx.x % 32;
    if (Grouped && col >= a.width) {
        col -= a.width;
        a = b;
        if (col >= b.width) {
            col -= b.width;
            a = c;
        }
    }
    constexpr int k4 = K / 4;
    const half *w = (const half *)a.weights;
    float *y = (float *)a.output + blockIdx.y * Rows * a.width;
    x += blockIdx.y * Rows * k4;
    struct alignas(8) Pack {
        half2 a, b;
    };
    /* Each warp reuses a weight across five prefixes, and each input
     * across several adjacent output columns. */
    float4 sums[Rows][Cols] = {};
#pragma unroll 2
    for (int j = lane; j < k4; j += 32) {
        float2 lo[Cols], hi[Cols];
#pragma unroll
        for (int i = 0; i < Cols; i++) {
            Pack h = ((const Pack *)w)[(col + i) * k4 + j];
            lo[i] = __half22float2(h.a);
            hi[i] = __half22float2(h.b);
        }
#pragma unroll
        for (int r = 0; r < Rows; r++) {
            float4 v = x[r * k4 + j];
#pragma unroll
            for (int i = 0; i < Cols; i++) {
                sums[r][i].x += lo[i].x * v.x;
                sums[r][i].y += lo[i].y * v.y;
                sums[r][i].z += hi[i].x * v.z;
                sums[r][i].w += hi[i].y * v.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; r++) {
        float v[Cols];
#pragma unroll
        for (int i = 0; i < Cols; i++) {
            float4 s = sums[r][i];
            v[i] = (s.x + s.y) + (s.z + s.w);
        }
        float value;
        if constexpr (Cols == 1) {
            value = WARP_SUM(v[0]);
        } else {
            value = beam_pair(beam_pair(v[0], v[2], 16), beam_pair(v[1], v[3], 16), 8);
#pragma unroll
            for (int delta = 4; delta; delta >>= 1)
                value += __shfl_down_sync(0xffffffffu, value, delta);
        }
        if (!(lane % (32 / Cols))) {
            int index = r * a.width + col + lane / (32 / Cols);
            y[index] = Add ? y[index] + value : value;
        }
    }
}

template <int K, bool Add, int Rows, int Cols>
static void beam_launch(device *d, int active, int threads, buf x, BeamProjection a,
                        BeamProjection b, BeamProjection c) {
    static_assert(Cols == 1 || Cols == 4);
    int width = a.width + b.width + c.width;
    dim3 grid(width * 32 / (threads * Cols), active * BEAM_SIZE / Rows);
    if (b.width)
        beam_linear<K, Add, true, Rows, Cols>
            <<<grid, threads, 0, d->stream>>>((float4 *)x, a, b, c);
    else
        beam_linear<K, Add, false, Rows, Cols>
            <<<grid, threads, 0, d->stream>>>((float4 *)x, a, b, c);
}

/* Q/K/V and the two feed-forward projections each share an input. Run
 * independent projections together. Use larger tiles across chunks, but
 * keep enough warps busy when only a single chunk remains. */
template <int K = DEC, bool Add = false>
static void beam_project(device *d, int active, buf x, BeamProjection a, BeamProjection b = {},
                         BeamProjection c = {}) {
    bool narrow = a.width + b.width + c.width <= 2 * DEC;
    if (active > 1)
        beam_launch<K, Add, BEAM_SIZE, 4>(d, active, narrow ? 256 : 128, x, a, b, c);
    else if (narrow)
        beam_launch<K, Add, 1, 1>(d, active, 512, x, a, b, c);
    else
        beam_launch<K, Add, BEAM_SIZE, 1>(d, active, 256, x, a, b, c);
}

/* Each position has one writer. Read all five old owners before overwriting
 * any. New keys are appended in the current row, older keys never move. */
__global__ void beam_rows(int *rows, int *owners, const beam_input *in) {
    int j = threadIdx.x;
    in += blockIdx.x;
    int first = in->slot * BEAM_SIZE;
    rows += blockIdx.x * BEAM_SIZE;
    owners += first * LIMIT;
    if (j < BEAM_SIZE) {
        rows[j] = first + j;
        rows[ROWS_MAX + j] = in->pos;
        rows[2 * ROWS_MAX + j] = in->token[j];
        rows[3 * ROWS_MAX + j] = in->frames;
        rows[4 * ROWS_MAX + j] = in->slot;
    }
    if (j > in->pos) return;
    int offset[BEAM_SIZE];
#pragma unroll
    for (int r = 0; r < BEAM_SIZE; r++) {
        if (j < PROMPT)
            offset[r] = first * LIMIT * KV;
        else if (j == in->pos)
            offset[r] = (first + r) * LIMIT * KV;
        else
            offset[r] = owners[in->parent[r] * LIMIT + j];
    }
#pragma unroll
    for (int r = 0; r < BEAM_SIZE; r++) owners[r * LIMIT + j] = offset[r];
}

/* Make floats sortable as unsigned integers. Flip the sign bit for positives,
 * invert all bits for negatives and rank both zeros equally. The low word
 * breaks ties in favor of the smaller token ID. */
using Rank = unsigned long long;
__device__ static Rank rank_token(float v, int id) {
    unsigned bits = __float_as_uint(v == 0 ? 0.f : v);
    unsigned ordered = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
    return (Rank(ordered) << 32) | ~unsigned(id);
}
__device__ static Rank warp_best(Rank key) {
    for (int s = 16; s; s >>= 1) key = max(key, __shfl_down_sync(0xffffffffu, key, s));
    return key;
}
__device__ static double warp_add(double v) {
    for (int s = 16; s; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
    return v;
}

constexpr int BEAM_THREADS = 512;
__global__ void beam_top(const float *logits, beam_choices *out) {
    __shared__ Rank best[BEAM_THREADS / 32];
    __shared__ double sums[BEAM_THREADS / 32];
    int i = threadIdx.x, warp = i / 32, lane = i % 32;
    const float *row = logits + blockIdx.x * VOCAB;
    out += blockIdx.x;
    Rank ceiling = ~Rank(0), local = 0;
    float peak = 0;
    for (int r = 0; r < BEAM_SIZE; r++) {
        /* Only the winner needs another scan of its column. */
        if (!r || local == ceiling) {
            local = 0;
            for (int j = i; j < VOCAB; j += BEAM_THREADS) {
                Rank key = rank_token(row[j], j);
                if (key < ceiling) local = max(local, key);
            }
        }
        Rank winner = warp_best(local);
        if (!lane) best[warp] = winner;
        __syncthreads();
        if (!warp) {
            winner = warp_best(lane < BEAM_THREADS / 32 ? best[lane] : 0);
            if (!lane) best[0] = winner;
        }
        __syncthreads();
        ceiling = best[0];
        int token = int(~unsigned(ceiling));
        if (!r) peak = row[token];
        if (!i) {
            out->id[r] = token;
            out->logit[r] = row[token];
        }
        __syncthreads();
    }
    double sum = 0;
    for (int j = i; j < VOCAB; j += BEAM_THREADS) sum += expf(row[j] - peak);
    sum = warp_add(sum);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = warp_add(lane < BEAM_THREADS / 32 ? sums[lane] : 0.);
        if (!lane) out->sum = sum;
    }
}

/* Use dense rows for the current batch, even when completed chunks
 * leave gaps in the cache. The selector array carries the audio slot. */
static void beam_step(cohere_ctx *m, int active) {
    device *d = m->dev;
    const int n = active * BEAM_SIZE;
    constexpr int dim = DEC / 8, cache = LIMIT * KV;
    float *logits = (float *)d->scratch;
    Rows audio = rows_of(d);
    audio.slot = audio.sel;
    beam_rows<<<active, LIMIT, 0, d->stream>>>(d->rows, d->beam->owners, d->beam->input);
    rows_launch(d, ROW_EMBED, m->x, m->embedding, nullptr, nullptr, n, 0, 0, 0);
    for (int i = 0; i < m->ndec; i++) {
        dec_layer *l = m->dec + i;
        BeamCache kv = layer_cache(m, i);
        attention *a = &l->self;
        launch(d, NORM, m->z, m->x, a->norm, nullptr, n, DEC, 0, 0);
        beam_project(d, active, m->z, {m->q, a->q, DEC}, {m->k, a->k, KV}, {m->val, a->v, KV});
        rows_launch(d, ROW_HEAD_NORM, m->q, m->q, a->qn, nullptr, n, 8, dim, 0);
        rows_launch(d, ROW_HEAD_NORM, kv.key, m->k, a->kn, nullptr, n, 4, dim, cache);
        rows_launch(d, ROW_CACHE, kv.value, m->val, nullptr, nullptr, n, KV, 0, cache);
        row_attend<true><<<n * 8, 256, 0, d->stream>>>((float *)m->att, (float *)m->q, kv.key,
                                                       kv.value, dim, 4, cache, rows_of(d),
                                                       d->beam->owners);
        beam_project<DEC, true>(d, active, m->att, {m->x, a->out.w, DEC});

        a = &l->cross;
        launch(d, NORM, m->z, m->x, a->norm, nullptr, n, DEC, 0, 0);
        beam_project(d, active, m->z, {m->q, a->q, DEC});
        launch(d, HEAD_NORM, m->q, m->q, a->qn, nullptr, n * 8, dim, 0, 0);
        row_attend<<<n * 8, 256, 0, d->stream>>>((float *)m->att, (float *)m->q, kv.audio_key,
                                                 kv.audio_value, dim, 8, beam_audio, audio);
        beam_project<DEC, true>(d, active, m->att, {m->x, a->out.w, DEC});

        launch(d, NORM, m->z, m->x, l->ff.norm, nullptr, n, DEC, 0, 0);
        beam_project(d, active, m->z, {m->u, l->ff.gate.w, 3 * DEC}, {m->v, l->ff.up.w, 3 * DEC});
        launch(d, SILU_GATE, m->u, m->u, m->v, nullptr, n * 3 * DEC, 0, 0, 0);
        beam_project<3 * DEC, true>(d, active, m->u, {m->x, l->ff.down.w, DEC});
    }
    launch(d, NORM, m->z, m->x, m->dec_norm, nullptr, n, DEC, 0, 0);
    beam_project(d, active, m->z, {logits, m->embedding, VOCAB});
    beam_top<<<n, BEAM_THREADS, 0, d->stream>>>(logits, d->beam->choices);
}

/* The greedy graph captures its original cache addresses. Grow the
 * independent beam cache before the first prompt of a larger batch. */
static int beam_prompt(cohere_ctx *m, int slots, const beam_input *in, beam_choices *out) {
    device *d = m->dev;
    if (!rows_init(d)) return 0;
    if (!d->beam) d->beam = (BeamState *)allocate(d, sizeof(BeamState));
    if (!d->beam) return 0;
    if (slots > d->beam_slots) {
        beam_release(d);
        size_t bytes = (size_t)layer_size(slots) * m->ndec * sizeof(float);
        if (!CHECK(cudaMalloc(&d->beam_cache, bytes))) return 0;
        d->beam_slots = slots;
    }
    for (int i = 0; i < m->ndec; i++) {
        BeamCache kv = layer_cache(m, i);
        dec_layer *l = m->dec + i;
        dev_copy(d, kv.key, in->slot * beam_kv, l->key, PROMPT * KV);
        dev_copy(d, kv.value, in->slot * beam_kv, l->value, PROMPT * KV);
        if (d->beam_slots > 1) {
            dev_copy(d, kv.audio_key, in->slot * beam_audio, l->audio_key, in->frames * DEC);
            dev_copy(d, kv.audio_value, in->slot * beam_audio, l->audio_value, in->frames * DEC);
        }
    }
    beam_top<<<1, BEAM_THREADS, 0, d->stream>>>((float *)m->logits, d->beam->choices);
    CHECK(cudaMemcpyAsync(out, d->beam->choices, sizeof(*out), cudaMemcpyDeviceToHost, d->stream));
    return dev_sync(d);
}

static int beam_eval(cohere_ctx *m, const beam_input *in, int active, beam_choices *out) {
    device *d = m->dev;
    if (!CHECK(cudaMemcpyAsync(d->beam->input, in, active * sizeof(*in), cudaMemcpyHostToDevice,
                               d->stream)))
        return 0;
    cudaGraphExec_t &graph = d->beam_graph[active - 1];
    if (!graph && !d->eager && !d->beam_eager) {
        if (cudaStreamBeginCapture(d->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            beam_step(m, active);
            d->beam_eager = !end_capture(d, &graph);
        } else {
            (void)cudaGetLastError();
            d->beam_eager = true;
        }
    }
    if (d->failed) return 0;
    if (graph)
        CHECK(cudaGraphLaunch(graph, d->stream));
    else
        beam_step(m, active);
    CHECK(cudaMemcpyAsync(out, d->beam->choices, active * BEAM_SIZE * sizeof(*out),
                          cudaMemcpyDeviceToHost, d->stream));
    return dev_sync(d);
}
const beam_ops dev_beam = {beam_prompt, beam_eval};
