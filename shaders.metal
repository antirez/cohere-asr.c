/* This file is appended to gpu_kernels.h at build time. */
#include <metal_simdgroup_matrix>

/* Pad only the time axis. All input and output channel counts in these
 * checkpoints are multiples of 32. */
kernel void pack_rows(device half *dst [[buffer(0)]],
                      device const float *src [[buffer(1)]],
                      constant Params &s [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    if(i<uint(s.p)) dst[i]=i<uint(s.n)?half(src[i]):half(0);
}

/* 32x32 output per threadgroup. Each SIMD group owns a 16x16 sub-tile.
 * W is already in [out,in] order, so transpose while loading its fragments. */
kernel void matmul(device float *out [[buffer(0)]],
                   device const half *x [[buffer(1)]],
                   device const half *w [[buffer(2)]],
                   constant Params &s [[buffer(4)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint laneid [[thread_index_in_simdgroup]]) {
    uint m=s.n,n=s.p,k=s.q;
    uint row=group.y*32+(sg/2)*16,col=group.x*32+(sg%2)*16;
    simdgroup_float8x8 acc00=make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_float8x8 acc01=acc00,acc10=acc00,acc11=acc00;
    for(uint i=0;i<k;i+=8) {
        simdgroup_half8x8 a0,a1,b0,b1;
        simdgroup_load(a0,x+row*k+i,k);
        simdgroup_load(a1,x+(row+8)*k+i,k);
        simdgroup_load(b0,w+col*k+i,k,ulong2(0),true);
        simdgroup_load(b1,w+(col+8)*k+i,k,ulong2(0),true);
        simdgroup_multiply_accumulate(acc00,a0,b0,acc00);
        simdgroup_multiply_accumulate(acc01,a0,b1,acc01);
        simdgroup_multiply_accumulate(acc10,a1,b0,acc10);
        simdgroup_multiply_accumulate(acc11,a1,b1,acc11);
    }
    threadgroup float tail[4*256];
    if(row+16<=m) {
        simdgroup_store(acc00,out+row*n+col,n);
        simdgroup_store(acc01,out+row*n+col+8,n);
        simdgroup_store(acc10,out+(row+8)*n+col,n);
        simdgroup_store(acc11,out+(row+8)*n+col+8,n);
    } else if(row<m) {
        threadgroup float *tile=tail+sg*256;
        simdgroup_store(acc00,tile,16);
        simdgroup_store(acc01,tile+8,16);
        simdgroup_store(acc10,tile+128,16);
        simdgroup_store(acc11,tile+136,16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=laneid;i<(m-row)*16;i+=32)
            out[(row+i/16)*n+col+i%16]=tile[i];
    }
}

/* Each SIMD group computes two rows by four output channels. Neighboring
 * threadgroups reuse the same weights across all active chunks. Keep
 * activations in float, since matmul's half conversion can change a path. */
kernel void beam_linear(ARG(float, y, 0), ARG(const float4, x, 1), ARG(const half4, w, 2),
                        PARAMS, uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    int tiles = (s.r + 1) / 2;
    int col = (group / tiles * 4 + lane / 32) * 4, k = s.p / 4;
    int first = (group % tiles) * 2;
    float4 sums[2][4] = {};
    for (int j = lane % 32; j < k; j += 32) {
        float4 weight[4];
        for (int c = 0; c < 4; c++) weight[c] = float4(w[(col + c) * k + j]);
        for (int r = 0; r < 2; r++) {
            float4 v = x[min(first + r, s.r - 1) * k + j];
            for (int c = 0; c < 4; c++) sums[r][c] += weight[c] * v;
        }
    }
    for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 4; c++) {
            /* Match matrix_vector's scalar reduction on Apple GPUs. */
#pragma clang fp reassociate(off)
            float4 v = sums[r][c];
            float z = simd_sum(v.w + v.z + v.y + v.x);
            int i = (first + r) * s.n + col + c;
            if (!(lane % 32) && first + r < s.r) y[i] = s.q ? y[i] + z : z;
        }
    }
}

kernel void beam_embed(ARG(float, y, 0), ARG(const half, table, 1), ARG(const BeamRow, rows, 2)
                       GRID) {
    y[i] = float(table[rows[i / 1024].token * 1024 + i % 1024]);
}

kernel void beam_store(ARG(float, y, 0), ARG(const float, x, 1), ARG(const BeamRow, rows, 2)
                       GRID) {
    device const BeamRow &row = rows[i / 512];
    y[row.offset[row.pos] + i % 512] = x[i];
}

/* One group per vocabulary row. Only the lane holding the last winner
 * needs to search its column again. Break ties by ascending token ID. */
kernel void beam_top(ARG(BeamResult, out, 0), ARG(const float, a, 1), PARAMS GRID) {
    threadgroup float values[8];
    threadgroup int ids[8];
    a += block * s.n;
    int x = lane % 32, warp = lane / 32, best = -1, prev = -1;
    float peak = 0, ceiling = 0, value = 0;
    for (int r = 0; r < 5; r++) {
        if (best == prev) {
            best = s.n;
            for (int j = lane; j < s.n; j += 256) {
                float z = a[j];
                if (r && (z > ceiling || (z == ceiling && j <= prev))) continue;
                if (best == s.n || z > value) {
                    best = j;
                    value = z;
                }
            }
        }
        float v = simd_max(value);
        int id = simd_min(value == v ? best : s.n);
        if (!x) {
            values[warp] = v;
            ids[warp] = id;
        }
        SYNC;
        v = simd_max(values[x % 8]);
        prev = simd_min(values[x % 8] == v ? ids[x % 8] : s.n);
        ceiling = v;
        if (!r) peak = v;
        if (!lane) {
            out[block].id[r] = prev;
            out[block].logit[r] = v;
        }
        SYNC;
    }
    float sum = 0;
    for (int j = lane; j < s.n; j += 256) sum += exp(a[j] - peak);
    sum = simd_sum(sum);
    if (!x) values[warp] = sum;
    SYNC;
    if (!warp) {
        sum = simd_sum(x < 8 ? values[x] : 0.f);
        if (!x) out[block].sum = sum;
    }
}
