import Foundation
import Metal

let metalSource = #"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float gelu_tanh(float x) {
    float inner = clamp(0.7978845608f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}
inline float silu(float x) { return x / (1.0f + exp(-x)); }

struct EmbedParams { uint token_id; uint pos; uint d; uint has_wpe; };
kernel void embed_add(
    device const half*  wte [[buffer(0)]],
    device const half*  wpe [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.d) {
        float v = float(wte[uint64_t(p.token_id) * p.d + tid]);
        if (p.has_wpe) v += float(wpe[uint64_t(p.pos) * p.d + tid]);
        out[tid] = v;
    }
}

struct NormParams { uint n; float eps; };
kernel void layernorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float*       y [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg[8];
    float sum = 0.0f;
    for (uint i = tid; i < p.n; i += 256) sum += x[i];
    sum = simd_sum(sum);
    if (lane == 0) tg[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float t = simd_sum((lane < 8) ? tg[lane] : 0.0f);
        if (lane == 0) tg[0] = t / float(p.n);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = tg[0];
    float vs = 0.0f;
    for (uint i = tid; i < p.n; i += 256) { float d = x[i] - mean; vs += d * d; }
    vs = simd_sum(vs);
    if (lane == 0) tg[sg_id] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float t = simd_sum((lane < 8) ? tg[lane] : 0.0f);
        if (lane == 0) tg[0] = rsqrt(t / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg[0];
    for (uint i = tid; i < p.n; i += 256) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg[8];
    float sq = 0.0f;
    for (uint i = tid; i < p.n; i += 256) sq += x[i] * x[i];
    sq = simd_sum(sq);
    if (lane == 0) tg[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float t = simd_sum((lane < 8) ? tg[lane] : 0.0f);
        if (lane == 0) tg[0] = rsqrt(t / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg[0];
    for (uint i = tid; i < p.n; i += 256) y[i] = x[i] * inv * w[i];
}

struct ActiveNormParams { uint n_active_tiles; uint is_sparse; float eps; };
kernel void active_rmsnorm_f32(
    device float*       ff         [[buffer(0)]],
    device const float* w          [[buffer(1)]],
    device const uint*  active_idx [[buffer(2)]],
    constant ActiveNormParams& p   [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg[8];
    uint n = p.n_active_tiles * 32;
    float sq = 0.0f;
    for (uint i = tid; i < n; i += 256) sq += ff[i] * ff[i];
    sq = simd_sum(sq);
    if (lane == 0) tg[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float t = simd_sum((lane < 8) ? tg[lane] : 0.0f);
        if (lane == 0) tg[0] = rsqrt(t / float(n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg[0];
    for (uint i = tid; i < n; i += 256) {
        uint a = i >> 5, j = i & 31;
        uint phys = p.is_sparse ? active_idx[a] : a;
        ff[i] = ff[i] * inv * w[phys * 32 + j];
    }
}

struct Pass1Params { uint n_in_active; };
kernel void flash3b_pass1_simd(
    device const float* x [[buffer(0)]],
    device const half*  B [[buffer(1)]],
    device half*        P [[buffer(2)]],
    constant Pass1Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  B_T[1024];
    threadgroup half  X_tg[1024];
    threadgroup float out_f[1024];
    uint k = tgid.x, a0 = tgid.y * 32;
    device const half* Bk = B + k * 1024;
    for (uint elem = tid; elem < 1024; elem += 128) {
        uint i = elem >> 5, j = elem & 31;
        B_T[j * 32 + i] = Bk[elem];
        X_tg[elem] = (a0 + i < p.n_in_active) ? half(x[(a0 + i) * 32 + j]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = 0; col < 32; col += 8) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA, mB;
            simdgroup_load(mA, X_tg + (sg * 8) * 32 + kk, 32);
            simdgroup_load(mB, B_T + kk * 32 + col, 32);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        simdgroup_store(acc, out_f + (sg * 8) * 32 + col, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint elem = tid; elem < 1024; elem += 128) {
        uint al = elem >> 5, i = elem & 31;
        if (a0 + al < p.n_in_active) P[((a0 + al) * 32 + k) * 32 + i] = half(out_f[elem]);
    }
}

// Fused Multi-Projection Pass 1 (Q+K+V in 1 dispatch, Gate+Up in 1 dispatch)
struct Pass1MultiParams { uint n_in_active; uint p_stride_halfs; };
kernel void flash3b_pass1_simd_multi(
    device const float* x  [[buffer(0)]],
    device const half*  B0 [[buffer(1)]],
    device const half*  B1 [[buffer(2)]],
    device const half*  B2 [[buffer(3)]],
    device half*        P  [[buffer(4)]],
    constant Pass1MultiParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  B_T[1024];
    threadgroup half  X_tg[1024];
    threadgroup float out_f[1024];
    uint k = tgid.x, a0 = tgid.y * 32, proj = tgid.z;
    device const half* B = (proj == 0) ? B0 : ((proj == 1) ? B1 : B2);
    device const half* Bk = B + k * 1024;
    for (uint elem = tid; elem < 1024; elem += 128) {
        uint i = elem >> 5, j = elem & 31;
        B_T[j * 32 + i] = Bk[elem];
        X_tg[elem] = (a0 + i < p.n_in_active) ? half(x[(a0 + i) * 32 + j]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = 0; col < 32; col += 8) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA, mB;
            simdgroup_load(mA, X_tg + (sg * 8) * 32 + kk, 32);
            simdgroup_load(mB, B_T + kk * 32 + col, 32);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        simdgroup_store(acc, out_f + (sg * 8) * 32 + col, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* P_out = P + proj * p.p_stride_halfs;
    for (uint elem = tid; elem < 1024; elem += 128) {
        uint al = elem >> 5, i = elem & 31;
        if (a0 + al < p.n_in_active) P_out[((a0 + al) * 32 + k) * 32 + i] = half(out_f[elem]);
    }
}

struct Pass2Params {
    uint n_out_active; uint n_in_active;
    uint seed_stride_r; uint seed_stride_c;
    uint is_sparse_out; uint is_sparse_in;
    uint epilogue; uint split_k;
};

inline void apply_epilogue(device float* out, uint r_slot, uint col, float val,
                           device const float* tile_gate, uint ep) {
    uint idx = r_slot * 32 + col;
    if (ep == 1)      out[idx] += val;
    else if (ep == 2) out[idx] = gelu_tanh(val) * tile_gate[r_slot];
    else if (ep == 3) out[idx] = gelu_tanh(val);
    else if (ep == 4) out[idx] = silu(val);
    else if (ep == 5) out[idx] *= (val * tile_gate[r_slot]);
    else if (ep == 6) out[idx] *= val;
    else              out[idx] = val;
}

kernel void flash3b_pass2(
    device const uchar* seeds      [[buffer(0)]],
    device const half*  scales     [[buffer(1)]],
    device const half*  P          [[buffer(2)]],
    device const float* bias       [[buffer(3)]],
    device const uint*  active_idx [[buffer(4)]],
    device const float* tile_gate  [[buffer(5)]],
    device float*       out        [[buffer(6)]],
    constant Pass2Params& p        [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  s_tile[2][256];
    threadgroup float out_tile[256];
    uint r0 = tgid * 8, r_loc = tid >> 4, bk = tid & 15;
    bool valid_r = (r0 + r_loc) < p.n_out_active;
    uint r_phys_u = valid_r ? (p.is_sparse_out ? active_idx[r0 + r_loc] : (r0 + r_loc)) : 0;

    if (valid_r) {
        uint c0 = p.is_sparse_in ? active_idx[0] : 0;
        uint t0 = r_phys_u * p.seed_stride_r + c0 * p.seed_stride_c;
        uchar pk = seeds[t0 * 16 + bk]; half sc = scales[t0];
        s_tile[0][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
    } else {
        s_tile[0][r_loc * 32 + bk * 2 + 0] = 0.0h;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint a = 0; a < p.n_in_active; ++a) {
        uint cur = a & 1, nxt = cur ^ 1;
        if (a + 1 < p.n_in_active) {
            if (valid_r) {
                uint cn = p.is_sparse_in ? active_idx[a + 1] : (a + 1);
                uint tn = r_phys_u * p.seed_stride_r + cn * p.seed_stride_c;
                uchar pk = seeds[tn * 16 + bk]; half sc = scales[tn];
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
            } else {
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = 0.0h;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = 0.0h;
            }
        }
        device const half* P_a = P + a * 1024 + sg * 8;
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA, mB;
            simdgroup_load(mA, s_tile[cur] + kk, 32);
            simdgroup_load(mB, P_a + kk * 32, 32);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, out_tile + sg * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint elem = tid; elem < 256; elem += 128) {
        uint rl = elem >> 5, col = elem & 31, r_slot = r0 + rl;
        if (r_slot < p.n_out_active) {
            uint rp = p.is_sparse_out ? active_idx[r_slot] : r_slot;
            apply_epilogue(out, r_slot, col, out_tile[elem] + bias[rp * 32 + col], tile_gate, p.epilogue);
        }
    }
}

kernel void flash3b_pass2_splitk(
    device const uchar* seeds      [[buffer(0)]],
    device const half*  scales     [[buffer(1)]],
    device const half*  P          [[buffer(2)]],
    device const uint*  active_idx [[buffer(3)]],
    device float*       partials   [[buffer(4)]],
    constant Pass2Params& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  s_tile[2][256];
    threadgroup float out_tile[256];
    uint r0 = tgid.x * 8, s = tgid.y;
    uint chunk = (p.n_in_active + p.split_k - 1) / p.split_k;
    uint a_start = s * chunk, a_end = min(a_start + chunk, p.n_in_active);
    if (a_start >= a_end) {
        for (uint elem = tid; elem < 256; elem += 128) {
            uint r_slot = r0 + (elem >> 5);
            if (r_slot < p.n_out_active) partials[(s * p.n_out_active + r_slot) * 32 + (elem & 31)] = 0.0f;
        }
        return;
    }
    uint r_loc = tid >> 4, bk = tid & 15;
    bool valid_r = (r0 + r_loc) < p.n_out_active;
    uint r_phys_u = valid_r ? (p.is_sparse_out ? active_idx[r0 + r_loc] : (r0 + r_loc)) : 0;

    if (valid_r) {
        uint c0 = p.is_sparse_in ? active_idx[a_start] : a_start;
        uint t0 = r_phys_u * p.seed_stride_r + c0 * p.seed_stride_c;
        uchar pk = seeds[t0 * 16 + bk]; half sc = scales[t0];
        s_tile[0][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
    } else {
        s_tile[0][r_loc * 32 + bk * 2 + 0] = 0.0h;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint a = a_start; a < a_end; ++a) {
        uint cur = (a - a_start) & 1, nxt = cur ^ 1;
        if (a + 1 < a_end) {
            if (valid_r) {
                uint cn = p.is_sparse_in ? active_idx[a + 1] : (a + 1);
                uint tn = r_phys_u * p.seed_stride_r + cn * p.seed_stride_c;
                uchar pk = seeds[tn * 16 + bk]; half sc = scales[tn];
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
            } else {
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = 0.0h;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = 0.0h;
            }
        }
        device const half* P_a = P + a * 1024 + sg * 8;
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA, mB;
            simdgroup_load(mA, s_tile[cur] + kk, 32);
            simdgroup_load(mB, P_a + kk * 32, 32);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, out_tile + sg * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint elem = tid; elem < 256; elem += 128) {
        uint r_slot = r0 + (elem >> 5);
        if (r_slot < p.n_out_active) partials[(s * p.n_out_active + r_slot) * 32 + (elem & 31)] = out_tile[elem];
    }
}

kernel void pass2_reduce_epilogue(
    device const float* partials   [[buffer(0)]],
    device const float* bias       [[buffer(1)]],
    device const uint*  active_idx [[buffer(2)]],
    device const float* tile_gate  [[buffer(3)]],
    device float*       out        [[buffer(4)]],
    constant Pass2Params& p        [[buffer(5)]],
    uint r_slot [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (r_slot >= p.n_out_active) return;
    float sum = 0.0f;
    for (uint s = 0; s < p.split_k; ++s) sum += partials[(s * p.n_out_active + r_slot) * 32 + lane];
    uint rp = p.is_sparse_out ? active_idx[r_slot] : r_slot;
    apply_epilogue(out, r_slot, lane, sum + bias[rp * 32 + lane], tile_gate, p.epilogue);
}

// Fused Q+K+V Split-K Pass 2 + Reduce (eliminates 6 serialized barriers/layer in F3B2 Attention)
struct QKVPass2Params {
    uint nQ; uint nK; uint nV;
    uint gQ; uint gK; uint gV;
    uint n_in; uint p_stride_halfs; uint split_k;
};

kernel void flash3b_pass2_qkv_splitk(
    device const uchar* q_seeds  [[buffer(0)]],
    device const half*  q_scales [[buffer(1)]],
    device const uchar* k_seeds  [[buffer(2)]],
    device const half*  k_scales [[buffer(3)]],
    device const uchar* v_seeds  [[buffer(4)]],
    device const half*  v_scales [[buffer(5)]],
    device const half*  P_multi  [[buffer(6)]],
    device float*       partials [[buffer(7)]],
    constant QKVPass2Params& p   [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  s_tile[2][256];
    threadgroup float out_tile[256];

    uint gx = tgid.x, s = tgid.y;
    uint proj, r0, nOut, outBase;
    device const uchar* seeds;
    device const half* scales;
    if (gx < p.gQ) {
        proj = 0; r0 = gx * 8; nOut = p.nQ; outBase = 0; seeds = q_seeds; scales = q_scales;
    } else if (gx < p.gQ + p.gK) {
        proj = 1; r0 = (gx - p.gQ) * 8; nOut = p.nK; outBase = p.nQ; seeds = k_seeds; scales = k_scales;
    } else {
        proj = 2; r0 = (gx - p.gQ - p.gK) * 8; nOut = p.nV; outBase = p.nQ + p.nK; seeds = v_seeds; scales = v_scales;
    }
    uint totOut = p.nQ + p.nK + p.nV;
    uint chunk = (p.n_in + p.split_k - 1) / p.split_k;
    uint a_start = s * chunk, a_end = min(a_start + chunk, p.n_in);
    if (a_start >= a_end) {
        for (uint elem = tid; elem < 256; elem += 128) {
            uint r_slot = r0 + (elem >> 5);
            if (r_slot < nOut) partials[(s * totOut + outBase + r_slot) * 32 + (elem & 31)] = 0.0f;
        }
        return;
    }

    uint r_loc = tid >> 4, bk = tid & 15;
    bool valid_r = (r0 + r_loc) < nOut;
    if (valid_r) {
        uint t0 = (r0 + r_loc) * p.n_in + a_start;
        uchar pk = seeds[t0 * 16 + bk]; half sc = scales[t0];
        s_tile[0][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
    } else {
        s_tile[0][r_loc * 32 + bk * 2 + 0] = 0.0h;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* P_proj = P_multi + proj * p.p_stride_halfs;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint a = a_start; a < a_end; ++a) {
        uint cur = (a - a_start) & 1, nxt = cur ^ 1;
        if (a + 1 < a_end) {
            if (valid_r) {
                uint tn = (r0 + r_loc) * p.n_in + (a + 1);
                uchar pk = seeds[tn * 16 + bk]; half sc = scales[tn];
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
            } else {
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = 0.0h;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = 0.0h;
            }
        }
        device const half* P_a = P_proj + a * 1024 + sg * 8;
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA, mB;
            simdgroup_load(mA, s_tile[cur] + kk, 32);
            simdgroup_load(mB, P_a + kk * 32, 32);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, out_tile + sg * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint elem = tid; elem < 256; elem += 128) {
        uint r_slot = r0 + (elem >> 5);
        if (r_slot < nOut) partials[(s * totOut + outBase + r_slot) * 32 + (elem & 31)] = out_tile[elem];
    }
}

kernel void pass2_qkv_reduce(
    device const float* partials [[buffer(0)]],
    device const float* q_bias   [[buffer(1)]],
    device const float* k_bias   [[buffer(2)]],
    device const float* v_bias   [[buffer(3)]],
    device float*       q_out    [[buffer(4)]],
    device float*       k_out    [[buffer(5)]],
    device float*       v_out    [[buffer(6)]],
    constant QKVPass2Params& p   [[buffer(7)]],
    uint idx  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint totOut = p.nQ + p.nK + p.nV;
    if (idx >= totOut) return;
    float sum = 0.0f;
    for (uint s = 0; s < p.split_k; ++s) sum += partials[(s * totOut + idx) * 32 + lane];
    if (idx < p.nQ) {
        q_out[idx * 32 + lane] = sum + q_bias[idx * 32 + lane];
    } else if (idx < p.nQ + p.nK) {
        uint r = idx - p.nQ;
        k_out[r * 32 + lane] = sum + k_bias[r * 32 + lane];
    } else {
        uint r = idx - p.nQ - p.nK;
        v_out[r * 32 + lane] = sum + v_bias[r * 32 + lane];
    }
}

// Fused Gate+Up Split-K Pass 2 + Fused SwiGLU Reduce (eliminates 3 serialized barriers/layer in F3B2 FFN)
struct GUPass2Params {
    uint n_out_active; uint n_in_active;
    uint is_sparse_out; uint p_stride_halfs; uint split_k;
};

kernel void flash3b_pass2_gateup_splitk(
    device const uchar* g_seeds    [[buffer(0)]],
    device const half*  g_scales   [[buffer(1)]],
    device const uchar* u_seeds    [[buffer(2)]],
    device const half*  u_scales   [[buffer(3)]],
    device const half*  P_multi    [[buffer(4)]],
    device const uint*  active_idx [[buffer(5)]],
    device float*       partials   [[buffer(6)]],
    constant GUPass2Params& p      [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  s_tile[2][256];
    threadgroup float out_tile[256];

    uint r0 = tgid.x * 8, s = tgid.y, proj = tgid.z;
    device const uchar* seeds = (proj == 0) ? g_seeds : u_seeds;
    device const half* scales = (proj == 0) ? g_scales : u_scales;
    device const half* P_proj = P_multi + proj * p.p_stride_halfs;

    uint chunk = (p.n_in_active + p.split_k - 1) / p.split_k;
    uint a_start = s * chunk, a_end = min(a_start + chunk, p.n_in_active);
    if (a_start >= a_end) {
        for (uint elem = tid; elem < 256; elem += 128) {
            uint r_slot = r0 + (elem >> 5);
            if (r_slot < p.n_out_active) {
                partials[((proj * p.split_k + s) * p.n_out_active + r_slot) * 32 + (elem & 31)] = 0.0f;
            }
        }
        return;
    }

    uint r_loc = tid >> 4, bk = tid & 15;
    bool valid_r = (r0 + r_loc) < p.n_out_active;
    uint r_phys = valid_r ? (p.is_sparse_out ? active_idx[r0 + r_loc] : (r0 + r_loc)) : 0;

    if (valid_r) {
        uint t0 = r_phys * p.n_in_active + a_start;
        uchar pk = seeds[t0 * 16 + bk]; half sc = scales[t0];
        s_tile[0][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
    } else {
        s_tile[0][r_loc * 32 + bk * 2 + 0] = 0.0h;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint a = a_start; a < a_end; ++a) {
        uint cur = (a - a_start) & 1, nxt = cur ^ 1;
        if (a + 1 < a_end) {
            if (valid_r) {
                uint tn = r_phys * p.n_in_active + (a + 1);
                uchar pk = seeds[tn * 16 + bk]; half sc = scales[tn];
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
            } else {
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = 0.0h;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = 0.0h;
            }
        }
        device const half* P_a = P_proj + a * 1024 + sg * 8;
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA, mB;
            simdgroup_load(mA, s_tile[cur] + kk, 32);
            simdgroup_load(mB, P_a + kk * 32, 32);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, out_tile + sg * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint elem = tid; elem < 256; elem += 128) {
        uint r_slot = r0 + (elem >> 5);
        if (r_slot < p.n_out_active) {
            partials[((proj * p.split_k + s) * p.n_out_active + r_slot) * 32 + (elem & 31)] = out_tile[elem];
        }
    }
}

kernel void pass2_gateup_reduce_swiglu(
    device const float* partials   [[buffer(0)]],
    device const float* g_bias     [[buffer(1)]],
    device const float* u_bias     [[buffer(2)]],
    device const uint*  active_idx [[buffer(3)]],
    device const float* tile_gate  [[buffer(4)]],
    device float*       ff_out     [[buffer(5)]],
    constant GUPass2Params& p      [[buffer(6)]],
    uint r_slot [[threadgroup_position_in_grid]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    if (r_slot >= p.n_out_active) return;
    float sg = 0.0f, su = 0.0f;
    for (uint s = 0; s < p.split_k; ++s) {
        sg += partials[(s * p.n_out_active + r_slot) * 32 + lane];
        su += partials[((p.split_k + s) * p.n_out_active + r_slot) * 32 + lane];
    }
    uint rp = p.is_sparse_out ? active_idx[r_slot] : r_slot;
    sg += g_bias[rp * 32 + lane];
    su += u_bias[rp * 32 + lane];
    float v = silu(sg) * su;
    if (p.is_sparse_out) v *= tile_gate[r_slot];
    ff_out[r_slot * 32 + lane] = v;
}

struct AttnParams { uint pos; uint d; uint n_heads; uint head_dim; };
kernel void attention_kv_decode(
    device const float* qkv     [[buffer(0)]],
    device half*        k_cache [[buffer(1)]],
    device half*        v_cache [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant AttnParams& p      [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint base = h * p.head_dim, chunks = p.head_dim / 32;
    float qv[4], kv[4], vv[4], acc[4];
    for (uint c = 0; c < chunks; ++c) {
        uint j = lane + c * 32;
        qv[c] = qkv[base + j]; kv[c] = qkv[p.d + base + j]; vv[c] = qkv[2 * p.d + base + j]; acc[c] = 0.0f;
        k_cache[uint64_t(p.pos) * p.d + base + j] = half(kv[c]);
        v_cache[uint64_t(p.pos) * p.d + base + j] = half(vv[c]);
    }
    float inv_sqrt_d = rsqrt(float(p.head_dim)), m_max = -1e30f, l_sum = 0.0f;
    for (uint t = 0; t <= p.pos; ++t) {
        float dot = 0.0f;
        if (t < p.pos) {
            device const half* kt = k_cache + uint64_t(t) * p.d + base;
            for (uint c = 0; c < chunks; ++c) dot += qv[c] * float(kt[lane + c * 32]);
        } else { for (uint c = 0; c < chunks; ++c) dot += qv[c] * kv[c]; }
        float sc = simd_sum(dot) * inv_sqrt_d, nm = max(m_max, sc);
        float alpha = exp(m_max - nm), prob = exp(sc - nm);
        l_sum = l_sum * alpha + prob; m_max = nm;
        if (t < p.pos) {
            device const half* vt = v_cache + uint64_t(t) * p.d + base;
            for (uint c = 0; c < chunks; ++c) acc[c] = acc[c] * alpha + prob * float(vt[lane + c * 32]);
        } else { for (uint c = 0; c < chunks; ++c) acc[c] = acc[c] * alpha + prob * vv[c]; }
    }
    float inv_l = 1.0f / l_sum;
    for (uint c = 0; c < chunks; ++c) out[base + lane + c * 32] = acc[c] * inv_l;
}

struct GQAParams { uint pos; uint d; uint kv_dim; uint n_heads; uint n_kv_heads; uint head_dim; float rope_theta; };
kernel void attention_gqa_rope_kv_decode(
    device const float* q_buf   [[buffer(0)]],
    device const float* k_buf   [[buffer(1)]],
    device const float* v_buf   [[buffer(2)]],
    device half*        k_cache [[buffer(3)]],
    device half*        v_cache [[buffer(4)]],
    device float*       out     [[buffer(5)]],
    constant GQAParams& p       [[buffer(6)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint group = p.n_heads / p.n_kv_heads, kvh = h / group;
    uint base_q = h * p.head_dim, base_kv = kvh * p.head_dim;
    uint chunks = p.head_dim / 32, half_d = p.head_dim / 2, half_chunks = half_d / 32;
    float qv[4], kv[4], vv[4], acc[4];
    for (uint c = 0; c < half_chunks; ++c) {
        uint j = lane + c * 32;
        float ang = float(p.pos) * pow(p.rope_theta, -float(2 * j) / float(p.head_dim));
        float cs = cos(ang), sn = sin(ang);
        float q0 = q_buf[base_q + j], q1 = q_buf[base_q + j + half_d];
        qv[c] = q0 * cs - q1 * sn; qv[c + half_chunks] = q0 * sn + q1 * cs;
        float k0 = k_buf[base_kv + j], k1 = k_buf[base_kv + j + half_d];
        kv[c] = k0 * cs - k1 * sn; kv[c + half_chunks] = k0 * sn + k1 * cs;
    }
    for (uint c = 0; c < chunks; ++c) { vv[c] = v_buf[base_kv + lane + c * 32]; acc[c] = 0.0f; }
    if ((h % group) == 0) {
        for (uint c = 0; c < chunks; ++c) {
            uint j = lane + c * 32;
            k_cache[uint64_t(p.pos) * p.kv_dim + base_kv + j] = half(kv[c]);
            v_cache[uint64_t(p.pos) * p.kv_dim + base_kv + j] = half(vv[c]);
        }
    }
    float inv_sqrt_d = rsqrt(float(p.head_dim)), m_max = -1e30f, l_sum = 0.0f;
    for (uint t = 0; t <= p.pos; ++t) {
        float dot = 0.0f;
        if (t < p.pos) {
            device const half* kt = k_cache + uint64_t(t) * p.kv_dim + base_kv;
            for (uint c = 0; c < chunks; ++c) dot += qv[c] * float(kt[lane + c * 32]);
        } else { for (uint c = 0; c < chunks; ++c) dot += qv[c] * kv[c]; }
        float sc = simd_sum(dot) * inv_sqrt_d, nm = max(m_max, sc);
        float alpha = exp(m_max - nm), prob = exp(sc - nm);
        l_sum = l_sum * alpha + prob; m_max = nm;
        if (t < p.pos) {
            device const half* vt = v_cache + uint64_t(t) * p.kv_dim + base_kv;
            for (uint c = 0; c < chunks; ++c) acc[c] = acc[c] * alpha + prob * float(vt[lane + c * 32]);
        } else { for (uint c = 0; c < chunks; ++c) acc[c] = acc[c] * alpha + prob * vv[c]; }
    }
    float inv_l = 1.0f / l_sum;
    for (uint c = 0; c < chunks; ++c) out[base_q + lane + c * 32] = acc[c] * inv_l;
}

struct RouterParams { uint d; uint bottleneck; uint n_tiles; uint n_shared; uint k_routed; float routed_scale; };
kernel void tile_router_v4_bitonic(
    device const float* h          [[buffer(0)]],
    device const float* down_w     [[buffer(1)]],
    device const float* ln_w       [[buffer(2)]],
    device const float* ln_b       [[buffer(3)]],
    device const float* layer_code [[buffer(4)]],
    device const float* up_w       [[buffer(5)]],
    device const float* up_b       [[buffer(6)]],
    device const float* bias       [[buffer(7)]],
    device uint*        active_idx [[buffer(8)]],
    device float*       tile_gate  [[buffer(9)]],
    constant RouterParams& p       [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_z[64], tg_logits[1024], tg_val[1024];
    threadgroup uint  tg_idx[1024];
    for (uint r = sg_id; r < p.bottleneck; r += 8) {
        float acc = 0.0f;
        device const float* row = down_w + r * p.d;
        for (uint c = lane; c < p.d; c += 32) acc += row[c] * h[c];
        float s = simd_sum(acc);
        if (lane == 0) tg_z[r] = s + layer_code[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float v = (lane < p.bottleneck) ? tg_z[lane] : 0.0f;
        float mean = simd_sum(v) / float(p.bottleneck);
        float diff = (lane < p.bottleneck) ? (v - mean) : 0.0f;
        float inv = rsqrt(simd_sum(diff * diff) / float(p.bottleneck) + 1e-5f);
        if (lane < p.bottleneck) tg_z[lane] = silu(diff * inv * ln_w[lane] + ln_b[lane]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < p.n_tiles; t += 256) {
        float acc = up_b[t];
        device const float* row = up_w + t * p.bottleneck;
        for (uint b = 0; b < p.bottleneck; ++b) acc += row[b] * tg_z[b];
        tg_logits[t] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n_shared) {
        active_idx[tid] = tid;
        tile_gate[tid] = 2.0f / (1.0f + exp(-tg_logits[tid]));
    }
    uint n_routed = p.n_tiles - p.n_shared;
    uint n_pad = (n_routed <= 256) ? 256 : ((n_routed <= 512) ? 512 : 1024);
    for (uint e = tid; e < n_pad; e += 256) {
        if (e < n_routed) { tg_val[e] = tg_logits[p.n_shared + e] + bias[e]; tg_idx[e] = e; }
        else              { tg_val[e] = -1e30f; tg_idx[e] = 0xFFFFFFFFu; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2; k <= n_pad; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint i = tid; i < n_pad; i += 256) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    float av = tg_val[i], bv = tg_val[ixj];
                    uint  ai = tg_idx[i], bi = tg_idx[ixj];
                    bool a_gt_b = (av > bv) || (av == bv && ai < bi);
                    bool want_desc = ((i & k) == 0);
                    if (want_desc ? (!a_gt_b) : a_gt_b) {
                        tg_val[i] = bv; tg_val[ixj] = av; tg_idx[i] = bi; tg_idx[ixj] = ai;
                    }
                }
            }
            if (j >= 32) threadgroup_barrier(mem_flags::mem_threadgroup);
            else         simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint m = tid; m < p.k_routed; m += 256) {
        uint tile_id = p.n_shared + tg_idx[m];
        active_idx[p.n_shared + m] = tile_id;
        tile_gate[p.n_shared + m] = p.routed_scale / (1.0f + exp(-tg_logits[tile_id]));
    }
}

struct LMHeadParams { uint vocab_size; uint d; };

kernel void embed_add_int4(
    device const uchar* wte_pk [[buffer(0)]],
    device const half*  wte_sc [[buffer(1)]],
    device const half*  wpe    [[buffer(2)]],
    device float*       out    [[buffer(3)]],
    constant EmbedParams& p    [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.d) {
        uint g = tid >> 5, j = tid & 31;
        uint n_grp = p.d >> 5;
        uchar pk = wte_pk[uint64_t(p.token_id) * (p.d >> 1) + g * 16 + (j >> 1)];
        int q = (j & 1) ? int((pk >> 4) & 0x0Fu) : int(pk & 0x0Fu);
        float v = float(q - 8) * float(wte_sc[uint64_t(p.token_id) * n_grp + g]);
        if (p.has_wpe) v += float(wpe[uint64_t(p.pos) * p.d + tid]);
        out[tid] = v;
    }
}

kernel void lm_head_int4(
    device const float* x      [[buffer(0)]],
    device const uchar* w_pk   [[buffer(1)]],
    device const half*  w_sc   [[buffer(2)]],
    device float*       logits [[buffer(3)]],
    constant LMHeadParams& p   [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sx[4096];
    for (uint i = tid; i < p.d; i += 256) sx[i] = x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_grp = p.d >> 5;
    uint row_bytes = p.d >> 1;
    for (uint m = 0; m < 4; ++m) {
        uint row = tgid * 32 + sg_id * 4 + m;
        if (row < p.vocab_size) {
            device const uchar* r_pk = w_pk + uint64_t(row) * row_bytes;
            device const half*  r_sc = w_sc + uint64_t(row) * n_grp;
            float sum = 0.0f;
            for (uint g = lane; g < n_grp; g += 32) {
                float sc = float(r_sc[g]);
                device const uchar* pk = r_pk + g * 16;
                uint xb = g << 5;
                float gs = 0.0f;
                #pragma unroll
                for (uint k = 0; k < 16; ++k) {
                    uchar b = pk[k];
                    gs += float(int(b & 0x0Fu) - 8) * sx[xb + k * 2];
                    gs += float(int((b >> 4) & 0x0Fu) - 8) * sx[xb + k * 2 + 1];
                }
                sum += gs * sc;
            }
            float tot = simd_sum(sum);
            if (lane == 0) logits[row] = tot;
        }
    }
}

kernel void lm_head_f16(
    device const float* x      [[buffer(0)]],
    device const half*  wte    [[buffer(1)]],
    device float*       logits [[buffer(2)]],
    constant LMHeadParams& p   [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 sx4[1024];
    uint d4 = p.d / 4;
    device const float4* x4 = (device const float4*)x;
    for (uint i = tid; i < d4; i += 256) sx4[i] = x4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0; m < 4; ++m) {
        uint row = tgid * 32 + sg_id * 4 + m;
        if (row < p.vocab_size) {
            device const half4* w4 = (device const half4*)(wte + uint64_t(row) * p.d);
            float4 acc4 = float4(0.0f);
            for (uint i = lane; i < d4; i += 32) acc4 += sx4[i] * float4(w4[i]);
            float s = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
            if (lane == 0) logits[row] = s;
        }
    }
}
"""#

struct EmbedParams { var tokenId: UInt32; var pos: UInt32; var d: UInt32; var hasWpe: UInt32 }
struct NormParams { var n: UInt32; var eps: Float }
struct ActiveNormParams { var nActiveTiles: UInt32; var isSparse: UInt32; var eps: Float }
struct Pass1Params { var nInActive: UInt32 }
struct Pass1MultiParams { var nInActive: UInt32; var pStrideHalfs: UInt32 }
struct Pass2Params {
    var nOutActive: UInt32; var nInActive: UInt32; var seedStrideR: UInt32; var seedStrideC: UInt32
    var isSparseOut: UInt32; var isSparseIn: UInt32; var epilogue: UInt32; var splitK: UInt32
}
struct QKVPass2Params {
    var nQ: UInt32; var nK: UInt32; var nV: UInt32
    var gQ: UInt32; var gK: UInt32; var gV: UInt32
    var nIn: UInt32; var pStrideHalfs: UInt32; var splitK: UInt32
}
struct GUPass2Params {
    var nOutActive: UInt32; var nInActive: UInt32
    var isSparseOut: UInt32; var pStrideHalfs: UInt32; var splitK: UInt32
}
struct AttnParams { var pos: UInt32; var d: UInt32; var nHeads: UInt32; var headDim: UInt32 }
struct GQAParams {
    var pos: UInt32; var d: UInt32; var kvDim: UInt32
    var nHeads: UInt32; var nKvHeads: UInt32; var headDim: UInt32; var ropeTheta: Float
}
struct RouterParams { var d: UInt32; var bottleneck: UInt32; var nTiles: UInt32; var nShared: UInt32; var kRouted: UInt32; var routedScale: Float }
struct LMHeadParams { var vocabSize: UInt32; var d: UInt32 }

struct ProjOffsets { let seeds: Int; let scales: Int; let bias: Int; let nTr: Int; let nTc: Int; let transposed: Bool }
struct RouterOffsets { let downW: Int; let lnW: Int; let lnB: Int; let layerCode: Int; let upW: Int; let upB: Int; let bias: Int }
struct LayerV1 {
    let ln1W: Int; let ln1B: Int; let sublnAttnW: Int; let ln2W: Int; let ln2B: Int; let sublnFfnW: Int
    let basis: [Int]; let qkv: ProjOffsets; let proj: ProjOffsets; let fc1: ProjOffsets; let fc2: ProjOffsets
    let isSparseLayer: Bool; let sparseIdx: Int; let activeFfnTiles: Int
}
struct LayerV2 {
    let ln1W: Int; let sublnAttnW: Int; let ln2W: Int; let sublnFfnW: Int
    let basis: [Int]; let q: ProjOffsets; let k: ProjOffsets; let v: ProjOffsets; let o: ProjOffsets
    let gate: ProjOffsets; let up: ProjOffsets; let down: ProjOffsets
    let isSparseLayer: Bool; let sparseIdx: Int; let activeFfnTiles: Int
}
struct ModelConfig {
    let isV2: Bool; let vocabSize: Int; let maxSeq: Int; let d: Int
    let nHeads: Int; let nKvHeads: Int; let headDim: Int; let nLayers: Int
    let denseInter: Int; let sparseInter: Int; let kBasis: Int; let isSparse: Bool
    let nTiles: Int; let nShared: Int; let kRouted: Int; let bottleneck: Int
    let routedScale: Float; let rmsEps: Float; let ropeTheta: Float
    let tieLMHead: Bool; let denseL0: Bool; let payloadBytes: Int
    let refLen: Int; let engLen: Int; let hasRefLogits: Bool
}

@inline(__always) func align64(_ n: Int) -> Int { (n + 63) & ~63 }

final class Flash3bEngineV3 {
    let device: MTLDevice; let queue: MTLCommandQueue; let cfg: ModelConfig
    let weightsBuf: MTLBuffer; let useFused: Bool; let int4LMHead: Bool
    let wteQ4Pk: MTLBuffer?; let wteQ4Sc: MTLBuffer?; let lmQ4Pk: MTLBuffer?; let lmQ4Sc: MTLBuffer?

    let wteOff: Int; let wpeOff: Int; let lnFWOff: Int; let lnFBOff: Int; let lmHeadOff: Int
    let routerOff: RouterOffsets?; let layersV1: [LayerV1]; let layersV2: [LayerV2]
    let effLinParams: Int; let actLinParams: Int; let seedBytes: Int

    let pEmbed: MTLComputePipelineState; let pLN: MTLComputePipelineState
    let pRMS: MTLComputePipelineState; let pActiveRMS: MTLComputePipelineState
    let pPass1Simd: MTLComputePipelineState; let pPass1Multi: MTLComputePipelineState
    let pPass2: MTLComputePipelineState; let pPass2SplitK: MTLComputePipelineState; let pPass2Reduce: MTLComputePipelineState
    let pQKVPass2: MTLComputePipelineState; let pQKVReduce: MTLComputePipelineState
    let pGUPass2: MTLComputePipelineState; let pGUReduce: MTLComputePipelineState
    let pAttn: MTLComputePipelineState; let pGQA: MTLComputePipelineState
    let pRouterBitonic: MTLComputePipelineState; let pLMHead: MTLComputePipelineState
    let pEmbedQ4: MTLComputePipelineState; let pLMHeadQ4: MTLComputePipelineState

    let xBuf: MTLBuffer; let normBuf: MTLBuffer
    let qkvBuf: MTLBuffer; let qBuf: MTLBuffer; let kBuf: MTLBuffer; let vBuf: MTLBuffer
    let attnBuf: MTLBuffer; let attnNormBuf: MTLBuffer; let ffBuf: MTLBuffer
    let pScratchBuf: MTLBuffer; let partialsBuf: MTLBuffer
    let activeIdxBuf: MTLBuffer; let tileGateBuf: MTLBuffer; let logitsBuf: MTLBuffer
    let kCache: [MTLBuffer]; let vCache: [MTLBuffer]

    let refIds: [UInt32]; let engIds: [UInt32]; let refLastLogits: [Float]
    let vocabStrings: [String]; let vocabByFirstChar: [Character: [(String, UInt32)]]

    init(path: String, useFused: Bool, int4LMHead: Bool = false) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { fatalError("No Metal") }
        self.device = dev; self.queue = q; self.useFused = useFused; self.int4LMHead = int4LMHead

        let data = try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
        func readU32(_ byteOff: Int) -> UInt32 { data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: byteOff, as: UInt32.self) } }

        let magic = readU32(0)
        let isV2: Bool; let cfg: ModelConfig
        if magic == 0x46334231 {
            isV2 = false
            let ffM = Int(readU32(7 * 4)), d = Int(readU32(4 * 4)), nH = Int(readU32(5 * 4))
            let pay = Int((UInt64(readU32(16 * 4)) << 32) | UInt64(readU32(15 * 4)))
            cfg = ModelConfig(
                isV2: false, vocabSize: Int(readU32(2 * 4)), maxSeq: Int(readU32(3 * 4)), d: d,
                nHeads: nH, nKvHeads: nH, headDim: d / nH, nLayers: Int(readU32(6 * 4)),
                denseInter: 4 * d, sparseInter: ffM * d, kBasis: Int(readU32(8 * 4)),
                isSparse: readU32(9 * 4) != 0, nTiles: Int(readU32(10 * 4)),
                nShared: Int(readU32(11 * 4)), kRouted: Int(readU32(12 * 4)),
                bottleneck: Int(readU32(13 * 4)), routedScale: Float(bitPattern: readU32(14 * 4)),
                rmsEps: 1e-5, ropeTheta: 10000.0, tieLMHead: true, denseL0: true,
                payloadBytes: pay, refLen: Int(readU32(17 * 4)), engLen: Int(readU32(18 * 4)),
                hasRefLogits: readU32(19 * 4) != 0
            )
        } else if magic == 0x46334232 {
            isV2 = true
            let pay = Int((UInt64(readU32(23 * 4)) << 32) | UInt64(readU32(22 * 4)))
            cfg = ModelConfig(
                isV2: true, vocabSize: Int(readU32(2 * 4)), maxSeq: Int(readU32(3 * 4)), d: Int(readU32(4 * 4)),
                nHeads: Int(readU32(5 * 4)), nKvHeads: Int(readU32(6 * 4)), headDim: Int(readU32(7 * 4)),
                nLayers: Int(readU32(8 * 4)), denseInter: Int(readU32(9 * 4)), sparseInter: Int(readU32(10 * 4)),
                kBasis: Int(readU32(11 * 4)), isSparse: readU32(12 * 4) != 0, nTiles: Int(readU32(13 * 4)),
                nShared: Int(readU32(14 * 4)), kRouted: Int(readU32(15 * 4)), bottleneck: Int(readU32(16 * 4)),
                routedScale: Float(bitPattern: readU32(17 * 4)), rmsEps: Float(bitPattern: readU32(18 * 4)),
                ropeTheta: Float(bitPattern: readU32(19 * 4)), tieLMHead: readU32(21 * 4) != 0,
                denseL0: readU32(27 * 4) != 0, payloadBytes: pay, refLen: Int(readU32(24 * 4)),
                engLen: Int(readU32(25 * 4)), hasRefLogits: readU32(26 * 4) != 0
            )
        } else { fatalError("Unknown .f3b magic") }
        self.cfg = cfg

        let sentinelPos = 128 + cfg.payloadBytes
        guard readU32(sentinelPos) == 0x53454E54 else { fatalError("Corrupt sentinel") }
        let wBuf = dev.makeBuffer(length: cfg.payloadBytes, options: .storageModeShared)!
        _ = data.withUnsafeBytes { raw in memcpy(wBuf.contents(), raw.baseAddress!.advanced(by: 128), cfg.payloadBytes) }
        self.weightsBuf = wBuf

        var off = 0
        func alloc(_ bytes: Int) -> Int { let s = off; off = align64(off + bytes); return s }
        func allocProj(_ outF: Int, _ inF: Int, _ tr: Bool, _ eff: inout Int, _ sb: inout Int) -> ProjOffsets {
            let nTr = outF / 32, nTc = inF / 32
            let sOff = alloc(nTr * nTc * (cfg.kBasis / 2)), scOff = alloc(nTr * nTc * 2), bOff = alloc(outF * 4)
            sb += nTr * nTc * (cfg.kBasis / 2 + 2); eff += outF * inF
            return ProjOffsets(seeds: sOff, scales: scOff, bias: bOff, nTr: nTr, nTc: nTc, transposed: tr)
        }

        self.wteOff = alloc(cfg.vocabSize * cfg.d * 2)
        if !isV2 {
            self.wpeOff = alloc(cfg.maxSeq * cfg.d * 2)
            self.lnFWOff = alloc(cfg.d * 4); self.lnFBOff = alloc(cfg.d * 4); self.lmHeadOff = self.wteOff
        } else {
            self.wpeOff = 0; self.lnFWOff = alloc(cfg.d * 4); self.lnFBOff = 0
            self.lmHeadOff = cfg.tieLMHead ? self.wteOff : alloc(cfg.vocabSize * cfg.d * 2)
        }

        if cfg.isSparse {
            let nSp = cfg.nLayers - (cfg.denseL0 ? 1 : 0), nRouted = cfg.nTiles - cfg.nShared
            self.routerOff = RouterOffsets(
                downW: alloc(cfg.bottleneck * cfg.d * 4), lnW: alloc(cfg.bottleneck * 4),
                lnB: alloc(cfg.bottleneck * 4), layerCode: alloc(nSp * cfg.bottleneck * 4),
                upW: alloc(nSp * cfg.nTiles * cfg.bottleneck * 4),
                upB: alloc(nSp * cfg.nTiles * 4), bias: alloc(nSp * nRouted * 4)
            )
        } else { self.routerOff = nil }

        var l1: [LayerV1] = []; var l2: [LayerV2] = []
        var effP = 0, actP = 0, seedB = 0, spCursor = 0
        for l in 0..<cfg.nLayers {
            let isSpL = cfg.isSparse && !(cfg.denseL0 && l == 0)
            let sIdx = isSpL ? spCursor : -1; if isSpL { spCursor += 1 }
            let lFF = isSpL ? cfg.sparseInter : cfg.denseInter
            let actTiles = isSpL ? (cfg.nShared + cfg.kRouted) : (lFF / 32)
            if !isV2 {
                let ln1W = alloc(cfg.d * 4), ln1B = alloc(cfg.d * 4), sAttn = alloc(cfg.d * 4)
                let ln2W = alloc(cfg.d * 4), ln2B = alloc(cfg.d * 4), sFfn = alloc(lFF * 4)
                let bases = (0..<4).map { _ in alloc(cfg.kBasis * 1024 * 2) }
                let qkv = allocProj(3 * cfg.d, cfg.d, false, &effP, &seedB)
                let proj = allocProj(cfg.d, cfg.d, false, &effP, &seedB)
                let fc1 = allocProj(lFF, cfg.d, false, &effP, &seedB)
                let fc2 = allocProj(cfg.d, lFF, true, &effP, &seedB)
                actP += 4 * cfg.d * cfg.d + 2 * (actTiles * 32) * cfg.d
                l1.append(LayerV1(ln1W: ln1W, ln1B: ln1B, sublnAttnW: sAttn, ln2W: ln2W, ln2B: ln2B,
                                  sublnFfnW: sFfn, basis: bases, qkv: qkv, proj: proj, fc1: fc1, fc2: fc2,
                                  isSparseLayer: isSpL, sparseIdx: sIdx, activeFfnTiles: actTiles))
            } else {
                let kvDim = cfg.nKvHeads * cfg.headDim
                let ln1W = alloc(cfg.d * 4), sAttn = alloc(cfg.d * 4), ln2W = alloc(cfg.d * 4), sFfn = alloc(lFF * 4)
                let bases = (0..<7).map { _ in alloc(cfg.kBasis * 1024 * 2) }
                let qP = allocProj(cfg.d, cfg.d, false, &effP, &seedB)
                let kP = allocProj(kvDim, cfg.d, false, &effP, &seedB)
                let vP = allocProj(kvDim, cfg.d, false, &effP, &seedB)
                let oP = allocProj(cfg.d, cfg.d, false, &effP, &seedB)
                let gP = allocProj(lFF, cfg.d, false, &effP, &seedB)
                let uP = allocProj(lFF, cfg.d, false, &effP, &seedB)
                let dP = allocProj(cfg.d, lFF, true, &effP, &seedB)
                actP += 2 * cfg.d * cfg.d + 2 * kvDim * cfg.d + 3 * (actTiles * 32) * cfg.d
                l2.append(LayerV2(ln1W: ln1W, sublnAttnW: sAttn, ln2W: ln2W, sublnFfnW: sFfn,
                                  basis: bases, q: qP, k: kP, v: vP, o: oP, gate: gP, up: uP, down: dP,
                                  isSparseLayer: isSpL, sparseIdx: sIdx, activeFfnTiles: actTiles))
            }
        }
        guard off == cfg.payloadBytes else { fatalError("Offset mismatch") }
        self.layersV1 = l1; self.layersV2 = l2
        self.effLinParams = effP; self.actLinParams = actP; self.seedBytes = seedB

        var cur = sentinelPos + 4
        self.refIds = (0..<cfg.refLen).map { _ in let v = readU32(cur); cur += 4; return v }
        self.engIds = (0..<cfg.engLen).map { _ in let v = readU32(cur); cur += 4; return v }
        var rLogits = [Float]()
        if cfg.hasRefLogits {
            rLogits = [Float](repeating: 0, count: cfg.vocabSize)
            _ = data.withUnsafeBytes { raw in rLogits.withUnsafeMutableBytes { dst in memcpy(dst.baseAddress!, raw.baseAddress!.advanced(by: cur), cfg.vocabSize * 4) } }
            cur += cfg.vocabSize * 4
        }
        self.refLastLogits = rLogits

        var vOffs = [UInt32](repeating: 0, count: cfg.vocabSize + 1)
        _ = data.withUnsafeBytes { raw in vOffs.withUnsafeMutableBytes { dst in memcpy(dst.baseAddress!, raw.baseAddress!.advanced(by: cur), (cfg.vocabSize + 1) * 4) } }
        cur += (cfg.vocabSize + 1) * 4
        let vBase = cur
        var vStrs = [String](); vStrs.reserveCapacity(cfg.vocabSize)
        var byChar = [Character: [(String, UInt32)]]()
        data.withUnsafeBytes { raw in
            let ptr = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            for i in 0..<cfg.vocabSize {
                let s = Int(vOffs[i]), e = Int(vOffs[i + 1])
                let str = (e > s) ? String(decoding: UnsafeBufferPointer(start: ptr.advanced(by: vBase + s), count: e - s), as: UTF8.self) : ""
                vStrs.append(str)
                if let fc = str.first, str.count <= 24 { byChar[fc, default: []].append((str, UInt32(i))) }
            }
        }
        for (ch, list) in byChar { byChar[ch] = list.sorted { $0.0.count > $1.0.count } }
        self.vocabStrings = vStrs; self.vocabByFirstChar = byChar

        let lib = try dev.makeLibrary(source: metalSource, options: nil)
        func mkP(_ n: String) throws -> MTLComputePipelineState { try dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
        self.pEmbed = try mkP("embed_add"); self.pLN = try mkP("layernorm_f32")
        self.pRMS = try mkP("rmsnorm_f32"); self.pActiveRMS = try mkP("active_rmsnorm_f32")
        self.pPass1Simd = try mkP("flash3b_pass1_simd"); self.pPass1Multi = try mkP("flash3b_pass1_simd_multi")
        self.pPass2 = try mkP("flash3b_pass2"); self.pPass2SplitK = try mkP("flash3b_pass2_splitk"); self.pPass2Reduce = try mkP("pass2_reduce_epilogue")
        self.pQKVPass2 = try mkP("flash3b_pass2_qkv_splitk"); self.pQKVReduce = try mkP("pass2_qkv_reduce")
        self.pGUPass2 = try mkP("flash3b_pass2_gateup_splitk"); self.pGUReduce = try mkP("pass2_gateup_reduce_swiglu")
        self.pAttn = try mkP("attention_kv_decode"); self.pGQA = try mkP("attention_gqa_rope_kv_decode")
        self.pRouterBitonic = try mkP("tile_router_v4_bitonic"); self.pLMHead = try mkP("lm_head_f16")
        self.pEmbedQ4 = try mkP("embed_add_int4"); self.pLMHeadQ4 = try mkP("lm_head_int4")

        let maxActTiles = max(3 * cfg.d / 32, (isV2 ? layersV2.map { $0.activeFfnTiles } : layersV1.map { $0.activeFfnTiles }).max() ?? 96)
        func mkBuf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(64, bytes), options: .storageModeShared)! }
        let kvDim = cfg.nKvHeads * cfg.headDim
        self.xBuf = mkBuf(cfg.d * 4); self.normBuf = mkBuf(cfg.d * 4)
        self.qkvBuf = mkBuf(3 * cfg.d * 4); self.qBuf = mkBuf(cfg.d * 4)
        self.kBuf = mkBuf(kvDim * 4); self.vBuf = mkBuf(kvDim * 4)
        self.attnBuf = mkBuf(cfg.d * 4); self.attnNormBuf = mkBuf(cfg.d * 4)
        self.ffBuf = mkBuf(maxActTiles * 32 * 4)
        self.pScratchBuf = mkBuf(maxActTiles * 32 * 32 * 2)
        self.partialsBuf = mkBuf(16 * maxActTiles * 32 * 4)
        self.activeIdxBuf = mkBuf(maxActTiles * 4); self.tileGateBuf = mkBuf(maxActTiles * 4)
        self.logitsBuf = mkBuf(cfg.vocabSize * 4)
                func quantizeTableG32(_ byteOff: Int) -> (MTLBuffer, MTLBuffer) {
            let nGrp = cfg.d / 32
            let pkBuf = dev.makeBuffer(length: cfg.vocabSize * (cfg.d / 2), options: .storageModeShared)!
            let scBuf = dev.makeBuffer(length: cfg.vocabSize * nGrp * 2, options: .storageModeShared)!
            let src = wBuf.contents().advanced(by: byteOff).assumingMemoryBound(to: Float16.self)
            let pk = pkBuf.contents().assumingMemoryBound(to: UInt8.self)
            let sc = scBuf.contents().assumingMemoryBound(to: Float16.self)
            for r in 0..<cfg.vocabSize {
                let rSrc = r * cfg.d, rPk = r * (cfg.d / 2), rSc = r * nGrp
                for g in 0..<nGrp {
                    let gBase = rSrc + g * 32
                    var mx: Float = 1e-6
                    for j in 0..<32 { let a = abs(Float(src[gBase + j])); if a > mx { mx = a } }
                    let s16 = Float16(max(mx / 7.0, 1e-4))
                    let invS = 1.0 / Float(s16)
                    sc[rSc + g] = s16
                    for k in 0..<16 {
                        let q0 = UInt8(max(-8, min(7, Int((Float(src[gBase + k * 2]) * invS).rounded()))) + 8)
                        let q1 = UInt8(max(-8, min(7, Int((Float(src[gBase + k * 2 + 1]) * invS).rounded()))) + 8)
                        pk[rPk + g * 16 + k] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
                    }
                }
            }
            return (pkBuf, scBuf)
        }
        if int4LMHead {
            let (wp, ws) = quantizeTableG32(self.wteOff)
            self.wteQ4Pk = wp; self.wteQ4Sc = ws
            if self.lmHeadOff == self.wteOff { self.lmQ4Pk = wp; self.lmQ4Sc = ws }
            else { let (lp, ls) = quantizeTableG32(self.lmHeadOff); self.lmQ4Pk = lp; self.lmQ4Sc = ls }
        } else {
            self.wteQ4Pk = nil; self.wteQ4Sc = nil; self.lmQ4Pk = nil; self.lmQ4Sc = nil
        }
        self.kCache = (0..<cfg.nLayers).map { _ in mkBuf(cfg.maxSeq * kvDim * 2) }
        self.vCache = (0..<cfg.nLayers).map { _ in mkBuf(cfg.maxSeq * kvDim * 2) }
    }

    private func encodePass1(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, basisOff: Int, nInTiles: Int) {
        var p1 = Pass1Params(nInActive: UInt32(nInTiles))
        enc.setComputePipelineState(pPass1Simd)
        enc.setBuffer(x, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: basisOff, index: 1)
        enc.setBuffer(pScratchBuf, offset: 0, index: 2); enc.setBytes(&p1, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 32, height: (nInTiles + 31) / 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func encodePass1Multi(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, b0: Int, b1: Int, b2: Int, nProjs: Int, nInTiles: Int) {
        var pm = Pass1MultiParams(nInActive: UInt32(nInTiles), pStrideHalfs: UInt32(nInTiles * 1024))
        enc.setComputePipelineState(pPass1Multi)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(weightsBuf, offset: b0, index: 1)
        enc.setBuffer(weightsBuf, offset: b1, index: 2)
        enc.setBuffer(weightsBuf, offset: b2, index: 3)
        enc.setBuffer(pScratchBuf, offset: 0, index: 4)
        enc.setBytes(&pm, length: MemoryLayout<Pass1MultiParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 32, height: (nInTiles + 31) / 32, depth: nProjs),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    private func chooseSplitK(nOutAct: Int, nInAct: Int) -> Int {
        let outGroups = (nOutAct + 7) / 8
        if outGroups >= 24 { return 1 }
        return max(1, min(8, min(nInAct, (24 + outGroups - 1) / outGroups)))
    }

    private func encodePass2(_ enc: MTLComputeCommandEncoder, proj: ProjOffsets,
                             nOutAct: Int, nInAct: Int, sparseOut: Bool, sparseIn: Bool,
                             epilogue: UInt32, out: MTLBuffer) {
        let sk = chooseSplitK(nOutAct: nOutAct, nInAct: nInAct)
        var pp = Pass2Params(nOutActive: UInt32(nOutAct), nInActive: UInt32(nInAct),
                             seedStrideR: UInt32(proj.transposed ? 1 : proj.nTc),
                             seedStrideC: UInt32(proj.transposed ? proj.nTr : 1),
                             isSparseOut: sparseOut ? 1 : 0, isSparseIn: sparseIn ? 1 : 0,
                             epilogue: epilogue, splitK: UInt32(sk))
        let nGroups = (nOutAct + 7) / 8
        if sk == 1 {
            enc.setComputePipelineState(pPass2)
            enc.setBuffer(weightsBuf, offset: proj.seeds, index: 0); enc.setBuffer(weightsBuf, offset: proj.scales, index: 1)
            enc.setBuffer(pScratchBuf, offset: 0, index: 2); enc.setBuffer(weightsBuf, offset: proj.bias, index: 3)
            enc.setBuffer(activeIdxBuf, offset: 0, index: 4); enc.setBuffer(tileGateBuf, offset: 0, index: 5)
            enc.setBuffer(out, offset: 0, index: 6); enc.setBytes(&pp, length: MemoryLayout<Pass2Params>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: nGroups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pPass2SplitK)
            enc.setBuffer(weightsBuf, offset: proj.seeds, index: 0); enc.setBuffer(weightsBuf, offset: proj.scales, index: 1)
            enc.setBuffer(pScratchBuf, offset: 0, index: 2); enc.setBuffer(activeIdxBuf, offset: 0, index: 3)
            enc.setBuffer(partialsBuf, offset: 0, index: 4); enc.setBytes(&pp, length: MemoryLayout<Pass2Params>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: nGroups, height: sk, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.setComputePipelineState(pPass2Reduce)
            enc.setBuffer(partialsBuf, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: proj.bias, index: 1)
            enc.setBuffer(activeIdxBuf, offset: 0, index: 2); enc.setBuffer(tileGateBuf, offset: 0, index: 3)
            enc.setBuffer(out, offset: 0, index: 4); enc.setBytes(&pp, length: MemoryLayout<Pass2Params>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: nOutAct, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
    }

    private func encodeFusedQKV(_ enc: MTLComputeCommandEncoder, L: LayerV2, nD: Int, kvTiles: Int) {
        encodePass1Multi(enc, x: normBuf, b0: L.basis[0], b1: L.basis[1], b2: L.basis[2], nProjs: 3, nInTiles: nD)
        let gQ = (nD + 7) / 8, gK = (kvTiles + 7) / 8, gV = (kvTiles + 7) / 8
        let totG = gQ + gK + gV
        let sk = max(1, min(8, min(nD, (30 + totG - 1) / totG)))
        var qp = QKVPass2Params(nQ: UInt32(nD), nK: UInt32(kvTiles), nV: UInt32(kvTiles),
                                gQ: UInt32(gQ), gK: UInt32(gK), gV: UInt32(gV),
                                nIn: UInt32(nD), pStrideHalfs: UInt32(nD * 1024), splitK: UInt32(sk))
        enc.setComputePipelineState(pQKVPass2)
        enc.setBuffer(weightsBuf, offset: L.q.seeds, index: 0); enc.setBuffer(weightsBuf, offset: L.q.scales, index: 1)
        enc.setBuffer(weightsBuf, offset: L.k.seeds, index: 2); enc.setBuffer(weightsBuf, offset: L.k.scales, index: 3)
        enc.setBuffer(weightsBuf, offset: L.v.seeds, index: 4); enc.setBuffer(weightsBuf, offset: L.v.scales, index: 5)
        enc.setBuffer(pScratchBuf, offset: 0, index: 6); enc.setBuffer(partialsBuf, offset: 0, index: 7)
        enc.setBytes(&qp, length: MemoryLayout<QKVPass2Params>.stride, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: totG, height: sk, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pQKVReduce)
        enc.setBuffer(partialsBuf, offset: 0, index: 0)
        enc.setBuffer(weightsBuf, offset: L.q.bias, index: 1)
        enc.setBuffer(weightsBuf, offset: L.k.bias, index: 2)
        enc.setBuffer(weightsBuf, offset: L.v.bias, index: 3)
        enc.setBuffer(qBuf, offset: 0, index: 4); enc.setBuffer(kBuf, offset: 0, index: 5); enc.setBuffer(vBuf, offset: 0, index: 6)
        enc.setBytes(&qp, length: MemoryLayout<QKVPass2Params>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: nD + 2 * kvTiles, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    private func encodeFusedGateUp(_ enc: MTLComputeCommandEncoder, L: LayerV2, nD: Int) {
        encodePass1Multi(enc, x: normBuf, b0: L.basis[4], b1: L.basis[5], b2: L.basis[5], nProjs: 2, nInTiles: nD)
        let gOut = (L.activeFfnTiles + 7) / 8
        let totG = 2 * gOut
        let sk = max(1, min(8, min(nD, (30 + totG - 1) / totG)))
        var gp = GUPass2Params(nOutActive: UInt32(L.activeFfnTiles), nInActive: UInt32(nD),
                               isSparseOut: L.isSparseLayer ? 1 : 0, pStrideHalfs: UInt32(nD * 1024), splitK: UInt32(sk))
        enc.setComputePipelineState(pGUPass2)
        enc.setBuffer(weightsBuf, offset: L.gate.seeds, index: 0); enc.setBuffer(weightsBuf, offset: L.gate.scales, index: 1)
        enc.setBuffer(weightsBuf, offset: L.up.seeds, index: 2); enc.setBuffer(weightsBuf, offset: L.up.scales, index: 3)
        enc.setBuffer(pScratchBuf, offset: 0, index: 4); enc.setBuffer(activeIdxBuf, offset: 0, index: 5)
        enc.setBuffer(partialsBuf, offset: 0, index: 6); enc.setBytes(&gp, length: MemoryLayout<GUPass2Params>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: gOut, height: sk, depth: 2), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pGUReduce)
        enc.setBuffer(partialsBuf, offset: 0, index: 0)
        enc.setBuffer(weightsBuf, offset: L.gate.bias, index: 1); enc.setBuffer(weightsBuf, offset: L.up.bias, index: 2)
        enc.setBuffer(activeIdxBuf, offset: 0, index: 3); enc.setBuffer(tileGateBuf, offset: 0, index: 4)
        enc.setBuffer(ffBuf, offset: 0, index: 5); enc.setBytes(&gp, length: MemoryLayout<GUPass2Params>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: L.activeFfnTiles, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    private func encodeLN(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, wOff: Int, bOff: Int, y: MTLBuffer) {
        var np = NormParams(n: UInt32(cfg.d), eps: cfg.rmsEps)
        enc.setComputePipelineState(pLN)
        enc.setBuffer(x, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: wOff, index: 1)
        enc.setBuffer(weightsBuf, offset: bOff, index: 2); enc.setBuffer(y, offset: 0, index: 3)
        enc.setBytes(&np, length: MemoryLayout<NormParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeRMS(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, wOff: Int, y: MTLBuffer) {
        var np = NormParams(n: UInt32(cfg.d), eps: cfg.rmsEps)
        enc.setComputePipelineState(pRMS)
        enc.setBuffer(x, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: wOff, index: 1)
        enc.setBuffer(y, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormParams>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeRouter(_ enc: MTLComputeCommandEncoder, s: Int) {
        guard let rOff = routerOff else { return }
        let nRouted = cfg.nTiles - cfg.nShared
        var rp = RouterParams(d: UInt32(cfg.d), bottleneck: UInt32(cfg.bottleneck),
                              nTiles: UInt32(cfg.nTiles), nShared: UInt32(cfg.nShared),
                              kRouted: UInt32(cfg.kRouted), routedScale: cfg.routedScale)
        enc.setComputePipelineState(pRouterBitonic)
        enc.setBuffer(normBuf, offset: 0, index: 0)
        enc.setBuffer(weightsBuf, offset: rOff.downW, index: 1); enc.setBuffer(weightsBuf, offset: rOff.lnW, index: 2)
        enc.setBuffer(weightsBuf, offset: rOff.lnB, index: 3); enc.setBuffer(weightsBuf, offset: rOff.layerCode + s * cfg.bottleneck * 4, index: 4)
        enc.setBuffer(weightsBuf, offset: rOff.upW + s * cfg.nTiles * cfg.bottleneck * 4, index: 5)
        enc.setBuffer(weightsBuf, offset: rOff.upB + s * cfg.nTiles * 4, index: 6)
        enc.setBuffer(weightsBuf, offset: rOff.bias + s * nRouted * 4, index: 7)
        enc.setBuffer(activeIdxBuf, offset: 0, index: 8); enc.setBuffer(tileGateBuf, offset: 0, index: 9)
        enc.setBytes(&rp, length: MemoryLayout<RouterParams>.stride, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeLayer(_ enc: MTLComputeCommandEncoder, l: Int, pos: Int) {
        let nD = cfg.d / 32
        if !cfg.isV2 {
            let L = layersV1[l]
            encodeLN(enc, x: xBuf, wOff: L.ln1W, bOff: L.ln1B, y: normBuf)
            encodePass1(enc, x: normBuf, basisOff: L.basis[0], nInTiles: nD)
            encodePass2(enc, proj: L.qkv, nOutAct: 3 * nD, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 0, out: qkvBuf)
            var ap = AttnParams(pos: UInt32(pos), d: UInt32(cfg.d), nHeads: UInt32(cfg.nHeads), headDim: UInt32(cfg.headDim))
            enc.setComputePipelineState(pAttn)
            enc.setBuffer(qkvBuf, offset: 0, index: 0); enc.setBuffer(kCache[l], offset: 0, index: 1)
            enc.setBuffer(vCache[l], offset: 0, index: 2); enc.setBuffer(attnBuf, offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: cfg.nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encodeRMS(enc, x: attnBuf, wOff: L.sublnAttnW, y: attnNormBuf)
            encodePass1(enc, x: attnNormBuf, basisOff: L.basis[1], nInTiles: nD)
            encodePass2(enc, proj: L.proj, nOutAct: nD, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 1, out: xBuf)
            encodeLN(enc, x: xBuf, wOff: L.ln2W, bOff: L.ln2B, y: normBuf)
            if L.isSparseLayer { encodeRouter(enc, s: L.sparseIdx) }
            encodePass1(enc, x: normBuf, basisOff: L.basis[2], nInTiles: nD)
            encodePass2(enc, proj: L.fc1, nOutAct: L.activeFfnTiles, nInAct: nD, sparseOut: L.isSparseLayer, sparseIn: false, epilogue: L.isSparseLayer ? 2 : 3, out: ffBuf)
            var anp = ActiveNormParams(nActiveTiles: UInt32(L.activeFfnTiles), isSparse: L.isSparseLayer ? 1 : 0, eps: cfg.rmsEps)
            enc.setComputePipelineState(pActiveRMS)
            enc.setBuffer(ffBuf, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: L.sublnFfnW, index: 1)
            enc.setBuffer(activeIdxBuf, offset: 0, index: 2); enc.setBytes(&anp, length: MemoryLayout<ActiveNormParams>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encodePass1(enc, x: ffBuf, basisOff: L.basis[3], nInTiles: L.activeFfnTiles)
            encodePass2(enc, proj: L.fc2, nOutAct: nD, nInAct: L.activeFfnTiles, sparseOut: false, sparseIn: L.isSparseLayer, epilogue: 1, out: xBuf)
        } else {
            let L = layersV2[l]; let kvTiles = (cfg.nKvHeads * cfg.headDim) / 32
            encodeRMS(enc, x: xBuf, wOff: L.ln1W, y: normBuf)
            if useFused {
                encodeFusedQKV(enc, L: L, nD: nD, kvTiles: kvTiles)
            } else {
                encodePass1(enc, x: normBuf, basisOff: L.basis[0], nInTiles: nD)
                encodePass2(enc, proj: L.q, nOutAct: nD, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 0, out: qBuf)
                encodePass1(enc, x: normBuf, basisOff: L.basis[1], nInTiles: nD)
                encodePass2(enc, proj: L.k, nOutAct: kvTiles, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 0, out: kBuf)
                encodePass1(enc, x: normBuf, basisOff: L.basis[2], nInTiles: nD)
                encodePass2(enc, proj: L.v, nOutAct: kvTiles, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 0, out: vBuf)
            }
            var gp = GQAParams(pos: UInt32(pos), d: UInt32(cfg.d), kvDim: UInt32(cfg.nKvHeads * cfg.headDim),
                               nHeads: UInt32(cfg.nHeads), nKvHeads: UInt32(cfg.nKvHeads),
                               headDim: UInt32(cfg.headDim), ropeTheta: cfg.ropeTheta)
            enc.setComputePipelineState(pGQA)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
            enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(kCache[l], offset: 0, index: 3)
            enc.setBuffer(vCache[l], offset: 0, index: 4); enc.setBuffer(attnBuf, offset: 0, index: 5)
            enc.setBytes(&gp, length: MemoryLayout<GQAParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: cfg.nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encodeRMS(enc, x: attnBuf, wOff: L.sublnAttnW, y: attnNormBuf)
            encodePass1(enc, x: attnNormBuf, basisOff: L.basis[3], nInTiles: nD)
            encodePass2(enc, proj: L.o, nOutAct: nD, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 1, out: xBuf)
            encodeRMS(enc, x: xBuf, wOff: L.ln2W, y: normBuf)
            if L.isSparseLayer { encodeRouter(enc, s: L.sparseIdx) }
            if useFused {
                encodeFusedGateUp(enc, L: L, nD: nD)
            } else {
                encodePass1(enc, x: normBuf, basisOff: L.basis[4], nInTiles: nD)
                encodePass2(enc, proj: L.gate, nOutAct: L.activeFfnTiles, nInAct: nD, sparseOut: L.isSparseLayer, sparseIn: false, epilogue: 4, out: ffBuf)
                encodePass1(enc, x: normBuf, basisOff: L.basis[5], nInTiles: nD)
                encodePass2(enc, proj: L.up, nOutAct: L.activeFfnTiles, nInAct: nD, sparseOut: L.isSparseLayer, sparseIn: false, epilogue: L.isSparseLayer ? 5 : 6, out: ffBuf)
            }
            var anp = ActiveNormParams(nActiveTiles: UInt32(L.activeFfnTiles), isSparse: L.isSparseLayer ? 1 : 0, eps: cfg.rmsEps)
            enc.setComputePipelineState(pActiveRMS)
            enc.setBuffer(ffBuf, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: L.sublnFfnW, index: 1)
            enc.setBuffer(activeIdxBuf, offset: 0, index: 2); enc.setBytes(&anp, length: MemoryLayout<ActiveNormParams>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encodePass1(enc, x: ffBuf, basisOff: L.basis[6], nInTiles: L.activeFfnTiles)
            encodePass2(enc, proj: L.down, nOutAct: nD, nInAct: L.activeFfnTiles, sparseOut: false, sparseIn: L.isSparseLayer, epilogue: 1, out: xBuf)
        }
    }

    @discardableResult
    func step(tokenId: UInt32, pos: Int, runLMHead: Bool = true) -> Double {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        var ep = EmbedParams(tokenId: tokenId, pos: UInt32(pos), d: UInt32(cfg.d), hasWpe: cfg.isV2 ? 0 : 1)
        if int4LMHead, let wpk = wteQ4Pk, let wsc = wteQ4Sc {
            enc.setComputePipelineState(pEmbedQ4)
            enc.setBuffer(wpk, offset: 0, index: 0); enc.setBuffer(wsc, offset: 0, index: 1)
            enc.setBuffer(weightsBuf, offset: wpeOff, index: 2); enc.setBuffer(xBuf, offset: 0, index: 3)
            enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.stride, index: 4)
        } else {
            enc.setComputePipelineState(pEmbed)
            enc.setBuffer(weightsBuf, offset: wteOff, index: 0); enc.setBuffer(weightsBuf, offset: wpeOff, index: 1)
            enc.setBuffer(xBuf, offset: 0, index: 2); enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.stride, index: 3)
        }
        enc.dispatchThreadgroups(MTLSize(width: (cfg.d + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        for l in 0..<cfg.nLayers { encodeLayer(enc, l: l, pos: pos) }
        if runLMHead {
            if cfg.isV2 { encodeRMS(enc, x: xBuf, wOff: lnFWOff, y: normBuf) }
            else        { encodeLN(enc, x: xBuf, wOff: lnFWOff, bOff: lnFBOff, y: normBuf) }
            var lp = LMHeadParams(vocabSize: UInt32(cfg.vocabSize), d: UInt32(cfg.d))
            if int4LMHead, let lpk = lmQ4Pk, let lsc = lmQ4Sc {
                enc.setComputePipelineState(pLMHeadQ4)
                enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(lpk, offset: 0, index: 1)
                enc.setBuffer(lsc, offset: 0, index: 2); enc.setBuffer(logitsBuf, offset: 0, index: 3)
                enc.setBytes(&lp, length: MemoryLayout<LMHeadParams>.stride, index: 4)
            } else {
                enc.setComputePipelineState(pLMHead)
                enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: lmHeadOff, index: 1)
                enc.setBuffer(logitsBuf, offset: 0, index: 2); enc.setBytes(&lp, length: MemoryLayout<LMHeadParams>.stride, index: 3)
            }
            enc.dispatchThreadgroups(MTLSize(width: (cfg.vocabSize + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    }

    func profileStages(pos: Int, iters: Int = 25) -> (embedNorm: Double, attn: Double, router: Double, ffn: Double, lmHead: Double) {
        let nD = cfg.d / 32
        func timeCB(_ body: (MTLComputeCommandEncoder) -> Void) -> Double {
            let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
            body(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
        }
        var tEN = 0.0, tAttn = 0.0, tRtr = 0.0, tFFN = 0.0, tLM = 0.0
        for _ in 0..<iters {
            tEN += timeCB { enc in
                var ep = EmbedParams(tokenId: 42, pos: UInt32(pos), d: UInt32(cfg.d), hasWpe: cfg.isV2 ? 0 : 1)
                enc.setComputePipelineState(pEmbed)
                enc.setBuffer(weightsBuf, offset: wteOff, index: 0); enc.setBuffer(weightsBuf, offset: wpeOff, index: 1)
                enc.setBuffer(xBuf, offset: 0, index: 2); enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.stride, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: (cfg.d + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            for l in 0..<cfg.nLayers {
                if !cfg.isV2 {
                    let L = layersV1[l]
                    tEN += timeCB { enc in encodeLN(enc, x: xBuf, wOff: L.ln1W, bOff: L.ln1B, y: normBuf) }
                    tAttn += timeCB { enc in
                        encodePass1(enc, x: normBuf, basisOff: L.basis[0], nInTiles: nD)
                        encodePass2(enc, proj: L.qkv, nOutAct: 3 * nD, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 0, out: qkvBuf)
                        var ap = AttnParams(pos: UInt32(pos), d: UInt32(cfg.d), nHeads: UInt32(cfg.nHeads), headDim: UInt32(cfg.headDim))
                        enc.setComputePipelineState(pAttn)
                        enc.setBuffer(qkvBuf, offset: 0, index: 0); enc.setBuffer(kCache[l], offset: 0, index: 1)
                        enc.setBuffer(vCache[l], offset: 0, index: 2); enc.setBuffer(attnBuf, offset: 0, index: 3)
                        enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 4)
                        enc.dispatchThreadgroups(MTLSize(width: cfg.nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                        encodeRMS(enc, x: attnBuf, wOff: L.sublnAttnW, y: attnNormBuf)
                        encodePass1(enc, x: attnNormBuf, basisOff: L.basis[1], nInTiles: nD)
                        encodePass2(enc, proj: L.proj, nOutAct: nD, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 1, out: xBuf)
                    }
                    tEN += timeCB { enc in encodeLN(enc, x: xBuf, wOff: L.ln2W, bOff: L.ln2B, y: normBuf) }
                    if L.isSparseLayer { tRtr += timeCB { enc in encodeRouter(enc, s: L.sparseIdx) } }
                    tFFN += timeCB { enc in
                        encodePass1(enc, x: normBuf, basisOff: L.basis[2], nInTiles: nD)
                        encodePass2(enc, proj: L.fc1, nOutAct: L.activeFfnTiles, nInAct: nD, sparseOut: L.isSparseLayer, sparseIn: false, epilogue: L.isSparseLayer ? 2 : 3, out: ffBuf)
                        var anp = ActiveNormParams(nActiveTiles: UInt32(L.activeFfnTiles), isSparse: L.isSparseLayer ? 1 : 0, eps: cfg.rmsEps)
                        enc.setComputePipelineState(pActiveRMS)
                        enc.setBuffer(ffBuf, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: L.sublnFfnW, index: 1)
                        enc.setBuffer(activeIdxBuf, offset: 0, index: 2); enc.setBytes(&anp, length: MemoryLayout<ActiveNormParams>.stride, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        encodePass1(enc, x: ffBuf, basisOff: L.basis[3], nInTiles: L.activeFfnTiles)
                        encodePass2(enc, proj: L.fc2, nOutAct: nD, nInAct: L.activeFfnTiles, sparseOut: false, sparseIn: L.isSparseLayer, epilogue: 1, out: xBuf)
                    }
                } else {
                    let L = layersV2[l]; let kvTiles = (cfg.nKvHeads * cfg.headDim) / 32
                    tEN += timeCB { enc in encodeRMS(enc, x: xBuf, wOff: L.ln1W, y: normBuf) }
                    tAttn += timeCB { enc in
                        if useFused {
                            encodeFusedQKV(enc, L: L, nD: nD, kvTiles: kvTiles)
                        } else {
                            encodePass1(enc, x: normBuf, basisOff: L.basis[0], nInTiles: nD)
                            encodePass2(enc, proj: L.q, nOutAct: nD, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 0, out: qBuf)
                            encodePass1(enc, x: normBuf, basisOff: L.basis[1], nInTiles: nD)
                            encodePass2(enc, proj: L.k, nOutAct: kvTiles, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 0, out: kBuf)
                            encodePass1(enc, x: normBuf, basisOff: L.basis[2], nInTiles: nD)
                            encodePass2(enc, proj: L.v, nOutAct: kvTiles, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 0, out: vBuf)
                        }
                        var gp = GQAParams(pos: UInt32(pos), d: UInt32(cfg.d), kvDim: UInt32(cfg.nKvHeads * cfg.headDim),
                                           nHeads: UInt32(cfg.nHeads), nKvHeads: UInt32(cfg.nKvHeads),
                                           headDim: UInt32(cfg.headDim), ropeTheta: cfg.ropeTheta)
                        enc.setComputePipelineState(pGQA)
                        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
                        enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(kCache[l], offset: 0, index: 3)
                        enc.setBuffer(vCache[l], offset: 0, index: 4); enc.setBuffer(attnBuf, offset: 0, index: 5)
                        enc.setBytes(&gp, length: MemoryLayout<GQAParams>.stride, index: 6)
                        enc.dispatchThreadgroups(MTLSize(width: cfg.nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                        encodeRMS(enc, x: attnBuf, wOff: L.sublnAttnW, y: attnNormBuf)
                        encodePass1(enc, x: attnNormBuf, basisOff: L.basis[3], nInTiles: nD)
                        encodePass2(enc, proj: L.o, nOutAct: nD, nInAct: nD, sparseOut: false, sparseIn: false, epilogue: 1, out: xBuf)
                    }
                    tEN += timeCB { enc in encodeRMS(enc, x: xBuf, wOff: L.ln2W, y: normBuf) }
                    if L.isSparseLayer { tRtr += timeCB { enc in encodeRouter(enc, s: L.sparseIdx) } }
                    tFFN += timeCB { enc in
                        if useFused {
                            encodeFusedGateUp(enc, L: L, nD: nD)
                        } else {
                            encodePass1(enc, x: normBuf, basisOff: L.basis[4], nInTiles: nD)
                            encodePass2(enc, proj: L.gate, nOutAct: L.activeFfnTiles, nInAct: nD, sparseOut: L.isSparseLayer, sparseIn: false, epilogue: 4, out: ffBuf)
                            encodePass1(enc, x: normBuf, basisOff: L.basis[5], nInTiles: nD)
                            encodePass2(enc, proj: L.up, nOutAct: L.activeFfnTiles, nInAct: nD, sparseOut: L.isSparseLayer, sparseIn: false, epilogue: L.isSparseLayer ? 5 : 6, out: ffBuf)
                        }
                        var anp = ActiveNormParams(nActiveTiles: UInt32(L.activeFfnTiles), isSparse: L.isSparseLayer ? 1 : 0, eps: cfg.rmsEps)
                        enc.setComputePipelineState(pActiveRMS)
                        enc.setBuffer(ffBuf, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: L.sublnFfnW, index: 1)
                        enc.setBuffer(activeIdxBuf, offset: 0, index: 2); enc.setBytes(&anp, length: MemoryLayout<ActiveNormParams>.stride, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        encodePass1(enc, x: ffBuf, basisOff: L.basis[6], nInTiles: L.activeFfnTiles)
                        encodePass2(enc, proj: L.down, nOutAct: nD, nInAct: L.activeFfnTiles, sparseOut: false, sparseIn: L.isSparseLayer, epilogue: 1, out: xBuf)
                    }
                }
            }
            tLM += timeCB { enc in
                if cfg.isV2 { encodeRMS(enc, x: xBuf, wOff: lnFWOff, y: normBuf) }
                else        { encodeLN(enc, x: xBuf, wOff: lnFWOff, bOff: lnFBOff, y: normBuf) }
                var lp = LMHeadParams(vocabSize: UInt32(cfg.vocabSize), d: UInt32(cfg.d))
                if int4LMHead, let lpk = lmQ4Pk, let lsc = lmQ4Sc {
                    enc.setComputePipelineState(pLMHeadQ4)
                    enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(lpk, offset: 0, index: 1)
                    enc.setBuffer(lsc, offset: 0, index: 2); enc.setBuffer(logitsBuf, offset: 0, index: 3)
                    enc.setBytes(&lp, length: MemoryLayout<LMHeadParams>.stride, index: 4)
                } else {
                    enc.setComputePipelineState(pLMHead)
                    enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(weightsBuf, offset: lmHeadOff, index: 1)
                    enc.setBuffer(logitsBuf, offset: 0, index: 2); enc.setBytes(&lp, length: MemoryLayout<LMHeadParams>.stride, index: 3)
                }
                enc.dispatchThreadgroups(MTLSize(width: (cfg.vocabSize + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
        let d = Double(iters)
        return (tEN / d, tAttn / d, tRtr / d, tFFN / d, tLM / d)
    }

    func encodeGreedy(_ text: String) -> [UInt32] {
        var out = [UInt32](); var idx = text.startIndex
        while idx < text.endIndex {
            var matched = false
            if let candidates = vocabByFirstChar[text[idx]] {
                let rem = text[idx...]
                for (tokStr, tid) in candidates where rem.hasPrefix(tokStr) {
                    out.append(tid); idx = text.index(idx, offsetBy: tokStr.count); matched = true; break
                }
            }
            if !matched { idx = text.index(after: idx) }
        }
        return out
    }

    func logitsPointer() -> UnsafePointer<Float> { UnsafePointer(logitsBuf.contents().assumingMemoryBound(to: Float.self)) }

    func sampleNext(history: [UInt32], temp: Float, topK: Int, repPen: Float) -> UInt32 {
        let ptr = logitsPointer(), V = cfg.vocabSize, recent = Set(history.suffix(32))
        var topVals = [Float](repeating: -Float.infinity, count: topK), topIds = [UInt32](repeating: 0, count: topK), minIdx = 0
        for i in 0..<V {
            var v = ptr[i]
            if recent.contains(UInt32(i)) { v = v > 0 ? (v / repPen) : (v * repPen) }
            if v > topVals[minIdx] {
                topVals[minIdx] = v; topIds[minIdx] = UInt32(i); minIdx = 0
                for j in 1..<topK { if topVals[j] < topVals[minIdx] { minIdx = j } }
            }
        }
        let maxV = topVals.max() ?? 0
        var probs = [Float](repeating: 0, count: topK), sumP: Float = 0
        for j in 0..<topK { let p = exp((topVals[j] - maxV) / temp); probs[j] = p; sumP += p }
        var r = Float.random(in: 0..<sumP)
        for j in 0..<topK { r -= probs[j]; if r <= 0 { return topIds[j] } }
        return topIds[0]
    }

    func decode(_ ids: [UInt32]) -> String { ids.map { Int($0) < vocabStrings.count ? vocabStrings[Int($0)] : "" }.joined() }

    func generate(promptIds: [UInt32], maxNew: Int, temp: Float, topK: Int, repPen: Float) -> (text: String, msPerTok: Double) {
        var ids = promptIds
        for (i, tid) in promptIds.enumerated() { step(tokenId: tid, pos: i, runLMHead: (i == promptIds.count - 1)) }
        let t0 = CFAbsoluteTimeGetCurrent()
        for s in 0..<maxNew {
            let nxt = sampleNext(history: ids, temp: temp, topK: topK, repPen: repPen)
            ids.append(nxt)
            if ids.count >= cfg.maxSeq { break }
            if s < maxNew - 1 { step(tokenId: nxt, pos: ids.count - 1, runLMHead: true) }
        }
        return (decode(ids).replacingOccurrences(of: "\n", with: " "), (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(maxNew))
    }
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    print("Usage: flash3b_engine_v3 <model.f3b> [--bench_tokens 128] [--unfused] [--prompt \"...\"] [--max_new 60]")
    exit(1)
}
func optStr(_ flag: String) -> String? {
    guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
    return args[i + 1]
}
let modelPath = args[1]
let useFused = !args.contains("--unfused")
let int4LMHead = args.contains("--int4_lm_head")
let benchTokens = Int(optStr("--bench_tokens") ?? "128") ?? 128
let maxNew = Int(optStr("--max_new") ?? "55") ?? 55
let temp = Float(optStr("--temp") ?? "0.72") ?? 0.72
let topK = Int(optStr("--top_k") ?? "30") ?? 30
let repPen = Float(optStr("--rep_pen") ?? "1.12") ?? 1.12

let engine = try Flash3bEngineV3(path: modelPath, useFused: useFused, int4LMHead: int4LMHead)
let c = engine.cfg
let modeLabel = c.isSparse ? String(format: "Sp-%.1f%%", Double(c.nShared + c.kRouted) / Double(c.nTiles) * 100.0) : "Dense"
let bpw = Double(engine.seedBytes * 8) / Double(engine.effLinParams)
let ram1tGB = Double(engine.seedBytes) / Double(engine.effLinParams) * 1000.0

print("============================================================================================")
print("Flash3b Engine v3 | \(c.isV2 ? "F3B2 (RMS+RoPE+GQA+SwiGLU)" : "F3B1 (GPT-2)") | GPU: \(engine.device.name)")
print("Kernels: \(useFused ? "v3 FUSED (QKV + Gate/Up SwiGLU + Bitonic + SplitK)" : "v2 UNFUSED (Serial Q/K/V + Gate/Up)")")
print(String(format: "Model: %dL d=%d %@ K=%d | Eff: %.1fM | Act: %.1fM | Seeds: %.2f MB (%.3f b/w -> %.1f GB/1T)",
             c.nLayers, c.d, modeLabel, c.kBasis, Double(engine.effLinParams)/1e6, Double(engine.actLinParams)/1e6,
             Double(engine.seedBytes)/1e6, bpw, ram1tGB))
print("============================================================================================")

if c.hasRefLogits && !engine.refIds.isEmpty {
    for (i, tid) in engine.refIds.enumerated() { engine.step(tokenId: tid, pos: i, runLMHead: (i == engine.refIds.count - 1)) }
    let mPtr = engine.logitsPointer()
    var dot = 0.0, nM = 0.0, nR = 0.0, maxE: Float = 0, sumE = 0.0
    for i in 0..<c.vocabSize {
        let mv = mPtr[i], rv = engine.refLastLogits[i]
        dot += Double(mv) * Double(rv); nM += Double(mv) * Double(mv); nR += Double(rv) * Double(rv)
        let e = abs(mv - rv); if e > maxE { maxE = e }; sumE += Double(e)
    }
    let cosSim = dot / (sqrt(nM) * sqrt(nR))
    func topKIds(_ fn: (Int) -> Float, _ k: Int) -> [Int] {
        var b = [(Int, Float)]()
        for i in 0..<c.vocabSize {
            let v = fn(i)
            if b.count < k { b.append((i, v)); b.sort { $0.1 > $1.1 } }
            else if v > b[k - 1].1 { b[k - 1] = (i, v); b.sort { $0.1 > $1.1 } }
        }
        return b.map { $0.0 }
    }
    let tM = topKIds({ mPtr[$0] }, 5), tR = topKIds({ engine.refLastLogits[$0] }, 5)
    print(String(format: "Parity: Cosine %.6f | MeanErr %.5f | MaxErr %.5f | Top-1 %@ | Top-5 %d/5",
                 cosSim, sumE / Double(c.vocabSize), maxE, tM[0] == tR[0] ? "PASS" : "DIFF",
                 Set(tM).intersection(Set(tR)).count))
}

if let pText = optStr("--prompt") {
    let g = engine.generate(promptIds: engine.encodeGreedy(pText), maxNew: maxNew, temp: temp, topK: topK, repPen: repPen)
    print(String(format: "\n[PROMPT | %.2f ms/tok]: %@", g.msPerTok, g.text))
} else if c.hasRefLogits {
    let g1 = engine.generate(promptIds: engine.refIds, maxNew: maxNew, temp: temp, topK: topK, repPen: repPen)
    let g2 = engine.generate(promptIds: engine.engIds, maxNew: maxNew, temp: temp, topK: topK, repPen: repPen)
    print(String(format: "\n[CODE | %.2f ms/tok]: %@", g1.msPerTok, String(g1.text.prefix(190))))
    print(String(format: "[ENG  | %.2f ms/tok]: %@", g2.msPerTok, String(g2.text.prefix(190))))
}

for w in 0..<16 { engine.step(tokenId: UInt32(w + 1), pos: w, runLMHead: true) }
var gpuFull = 0.0; let wF0 = CFAbsoluteTimeGetCurrent()
for t in 0..<benchTokens { gpuFull += engine.step(tokenId: UInt32((t * 37 + 13) % c.vocabSize), pos: t, runLMHead: true) }
let wallFull = (CFAbsoluteTimeGetCurrent() - wF0) * 1000.0
var gpuBlk = 0.0; let wB0 = CFAbsoluteTimeGetCurrent()
for t in 0..<benchTokens { gpuBlk += engine.step(tokenId: UInt32((t * 37 + 13) % c.vocabSize), pos: t, runLMHead: false) }
let wallBlk = (CFAbsoluteTimeGetCurrent() - wB0) * 1000.0

let fW = wallFull / Double(benchTokens), fG = gpuFull / Double(benchTokens)
let bW = wallBlk / Double(benchTokens), bG = gpuBlk / Double(benchTokens)
print(String(format: "\nFull Decode (%dL + lm_head) : Wall %5.2f ms/tok (%6.1f tok/s) | GPU %5.2f ms/tok (%6.1f tok/s)", c.nLayers, fW, 1000/fW, fG, 1000/fG))
print(String(format: "Blocks Only (excl. lm_head) : Wall %5.2f ms/tok (%6.1f tok/s) | GPU %5.2f ms/tok (%6.1f tok/s)", bW, 1000/bW, bG, 1000/bG))

let st = engine.profileStages(pos: 64, iters: 25)
let stSum = st.embedNorm + st.attn + st.router + st.ffn + st.lmHead
print("\nPer-Stage GPU Breakdown @ KV=64:")
print(String(format: "  Embed + Norms          : %5.3f ms (%4.1f%%)", st.embedNorm, st.embedNorm/stSum*100))
print(String(format: "  Attention (GQA/MHA)    : %5.3f ms (%4.1f%%)", st.attn, st.attn/stSum*100))
print(String(format: "  TileRouterV4           : %5.3f ms (%4.1f%%)", st.router, st.router/stSum*100))
print(String(format: "  Sparse FFN (v5 SIMD)   : %5.3f ms (%4.1f%%)", st.ffn, st.ffn/stSum*100))
print(String(format: "  lm_head (%d %@)   : %5.3f ms (%4.1f%%)", c.vocabSize, int4LMHead ? "INT4" : "FP16", st.lmHead, st.lmHead/stSum*100))
