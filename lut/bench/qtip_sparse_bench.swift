import Foundation
import Metal

struct QtipP {
    var M: UInt32
    var K: UInt32
    var T: UInt32
    var nAct: UInt32
    var splitN: UInt32
    var d: UInt32
    var pad0: UInt32
    var pad1: UInt32
}

let msl = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct QtipP {
    uint M;
    uint K;
    uint T;
    uint nAct;
    uint splitN;
    uint d;
    uint pad0;
    uint pad1;
};

// ============================================================================
// 1. Fast Walsh-Hadamard Transform (d=4096) in 16 KB Threadgroup SRAM
// ============================================================================
kernel void fwht_4096(
    device const float* x_in  [[buffer(0)]],
    device float*       x_out [[buffer(1)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    threadgroup float s[4096];
    uint base = tgid * 4096u;
    for (uint k = 0u; k < 8u; ++k) s[tid + k * 512u] = x_in[base + tid + k * 512u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 1u; len < 4096u; len <<= 1u) {
        for (uint k = 0u; k < 4u; ++k) {
            uint pair = tid + k * 512u;
            uint i0 = ((pair & ~(len - 1u)) << 1u) | (pair & (len - 1u));
            uint i1 = i0 + len;
            float a = s[i0], b = s[i1];
            s[i0] = a + b; s[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 0.015625f;
    for (uint k = 0u; k < 8u; ++k) x_out[base + tid + k * 512u] = s[tid + k * 512u] * inv;
}

// ============================================================================
// 2. QTIP 3-Op Register-Only Gaussian Decoder (1.5 ALU ops/weight, ZERO LUT!)
//    11.36 dB @ 2.0 b/w | 8.59 dB @ 1.5 b/w | std_raw = 0.87973 (folded in sc)
// ============================================================================
inline half2 qtip_3op_h2(uint s) {
    uint x = s * 0x9E3779B1u + 0x85EBCA6Bu;
    return as_type<half2>((x & 0x8FFF8FFFu) | 0x30003000u);
}

// ============================================================================
// 3. Cold-DRAM Speed-of-Light Reader (16 rows/TG, 8 lanes/row, coalesced)
// ============================================================================
kernel void sol_read_rows(
    device const uint4* W    [[buffer(0)]],
    device uint*        sink [[buffer(1)]],
    constant QtipP&     p    [[buffer(2)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]]
) {
    uint r = tgid * 16u + sg_id * 4u + (lane >> 3);
    if (r >= p.M) return;
    uint nb = p.K >> 6, lane8 = lane & 7u;
    device const uint4* wr = W + uint64_t(r) * nb;
    uint acc = 0u;
    for (uint b = lane8; b < nb; b += 8u) {
        uint4 v = wr[b];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) sink[0] = acc;
}

// ============================================================================
// 4. QTIP 2.0 b/w T=1 (Parallel tail-biting bit-slices, ZERO serial chain!)
// ============================================================================
inline float qtip2_blk_dot(uint4 blk, constant half4* xp) {
    uint64_t q0 = uint64_t(blk.w >> 24u) | (uint64_t(blk.x) << 8u);
    uint64_t q1 = uint64_t(blk.x >> 24u) | (uint64_t(blk.y) << 8u);
    uint64_t q2 = uint64_t(blk.y >> 24u) | (uint64_t(blk.z) << 8u);
    uint64_t q3 = uint64_t(blk.z >> 24u) | (uint64_t(blk.w) << 8u);
    half4 d = half4(0.0h);
    #define Q2_PAIR(Q, K, XI) d = fma(half4(qtip_3op_h2(uint((Q) >> ((K)*8u)) & 0xFFFu), qtip_3op_h2(uint((Q) >> ((K)*8u + 4u)) & 0xFFFu)), xp[(XI)], d)
    Q2_PAIR(q0, 0u,  0u); Q2_PAIR(q0, 1u,  1u); Q2_PAIR(q0, 2u,  2u); Q2_PAIR(q0, 3u,  3u);
    Q2_PAIR(q1, 0u,  4u); Q2_PAIR(q1, 1u,  5u); Q2_PAIR(q1, 2u,  6u); Q2_PAIR(q1, 3u,  7u);
    Q2_PAIR(q2, 0u,  8u); Q2_PAIR(q2, 1u,  9u); Q2_PAIR(q2, 2u, 10u); Q2_PAIR(q2, 3u, 11u);
    Q2_PAIR(q3, 0u, 12u); Q2_PAIR(q3, 1u, 13u); Q2_PAIR(q3, 2u, 14u); Q2_PAIR(q3, 3u, 15u);
    #undef Q2_PAIR
    return float((d.x + d.y) + (d.z + d.w));
}

kernel void qtip2_gemv_t1(
    constant half4*     x4h    [[buffer(0)]],
    device const uint4* W      [[buffer(1)]],
    device const half*  row_sc [[buffer(2)]],
    device const uint*  act_ch [[buffer(3)]],
    device float*       out    [[buffer(4)]],
    constant QtipP&     p      [[buffer(5)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint out_i = tgid * 16u + sg_id * 4u + row_in_sg;
    uint lim = (p.nAct > 0u) ? p.nAct : p.M;
    if (out_i >= lim) return;
    uint r = (p.nAct > 0u) ? act_ch[out_i] : out_i;
    uint nb = p.K >> 6;
    device const uint4* wr = W + uint64_t(r) * nb;
    float acc = 0.0f;
    for (uint b = lane8; b < nb; b += 8u) acc += qtip2_blk_dot(wr[b], x4h + b * 16u);
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    if (lane8 == 0u) out[out_i] = acc * float(row_sc[r]);
}

// ============================================================================
// 5. QTIP 1.5 b/w T=1 (Parallel tail-biting bit-slices, ZERO serial chain!)
//    1 block = 3 uint32 (96 bits = 32 steps x 3 bits -> 64 weights)
// ============================================================================
inline float qtip15_blk_dot(uint w0, uint w1, uint w2, constant half4* xp) {
    uint64_t lo = uint64_t(w2 >> 23u) | (uint64_t(w0) << 9u) | (uint64_t(w1) << 41u);
    uint64_t hi = uint64_t(w1 >> 7u)  | (uint64_t(w2) << 25u);
    half4 d = half4(0.0h);
    #define Q15_P(Q, K, XI) d = fma(half4(qtip_3op_h2(uint((Q) >> ((K)*6u)) & 0xFFFu), qtip_3op_h2(uint((Q) >> ((K)*6u + 3u)) & 0xFFFu)), xp[(XI)], d)
    Q15_P(lo, 0u,  0u); Q15_P(lo, 1u,  1u); Q15_P(lo, 2u,  2u); Q15_P(lo, 3u,  3u);
    Q15_P(lo, 4u,  4u); Q15_P(lo, 5u,  5u); Q15_P(lo, 6u,  6u); Q15_P(lo, 7u,  7u);
    Q15_P(hi, 0u,  8u); Q15_P(hi, 1u,  9u); Q15_P(hi, 2u, 10u); Q15_P(hi, 3u, 11u);
    Q15_P(hi, 4u, 12u); Q15_P(hi, 5u, 13u); Q15_P(hi, 6u, 14u); Q15_P(hi, 7u, 15u);
    #undef Q15_P
    return float((d.x + d.y) + (d.z + d.w));
}

kernel void qtip15_gemv_t1(
    constant half4*    x4h    [[buffer(0)]],
    device const uint* W      [[buffer(1)]],
    device const half* row_sc [[buffer(2)]],
    device const uint* act_ch [[buffer(3)]],
    device float*      out    [[buffer(4)]],
    constant QtipP&    p      [[buffer(5)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint out_i = tgid * 16u + sg_id * 4u + row_in_sg;
    uint lim = (p.nAct > 0u) ? p.nAct : p.M;
    if (out_i >= lim) return;
    uint r = (p.nAct > 0u) ? act_ch[out_i] : out_i;
    uint nb = p.K >> 6;
    device const uint* wr = W + uint64_t(r) * nb * 3u;
    float acc = 0.0f;
    for (uint b = lane8; b < nb; b += 8u) {
        uint o = b * 3u;
        acc += qtip15_blk_dot(wr[o], wr[o + 1u], wr[o + 2u], x4h + b * 16u);
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    if (lane8 == 0u) out[out_i] = acc * float(row_sc[r]);
}

// ============================================================================
// 6. QTIP 1.5 b/w AMX 32x8 GEMM (for T=2..8 Speculative Verify!)
//    128 threads (4 warps) -> 32 output rows x 64 K-tile in 4 KB SRAM!
//    Each thread decodes 16 weights (4 half4s) in parallel -> 8x AMX FMAs!
// ============================================================================
kernel void qtip15_amx_t8(
    constant half4*    x4h    [[buffer(0)]],
    device const uint* W      [[buffer(1)]],
    device const half* row_sc [[buffer(2)]],
    device const uint* act_ch [[buffer(3)]],
    device float*      out    [[buffer(4)]], // [T, lim]
    constant QtipP&    p      [[buffer(5)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    uint lim = (p.nAct > 0u) ? p.nAct : p.M;
    uint m0 = tgid * 32u;
    if (m0 >= lim) return;

    uint nb = p.K >> 6, k4 = p.K >> 2, nt = p.T;
    uint rl = tid >> 2, sub = tid & 3u; // 32 rows x 4 threads/row (each decodes 16 weights!)
    uint out_r = m0 + rl;
    bool valid_r = (out_r < lim);
    uint r = valid_r ? ((p.nAct > 0u) ? act_ch[out_r] : out_r) : 0u;
    device const uint* wr = W + uint64_t(r) * nb * 3u;

    threadgroup half W_sh[32 * 64]; // 4 KB
    threadgroup half X_sh[8 * 64];  // 1 KB
    threadgroup float O_sh[32 * 8]; // 1 KB
    threadgroup half4* W4 = (threadgroup half4*)W_sh;
    threadgroup half4* X4 = (threadgroup half4*)X_sh;

    uint x_ti = tid >> 4, x_v = tid & 15u;
    uint w_dst = rl * 16u + sub * 4u;
    simdgroup_float8x8 acc(0.0f);

    for (uint b = 0u; b < nb; ++b) {
        X4[tid] = (x_ti < nt) ? x4h[uint64_t(x_ti) * k4 + b * 16u + x_v] : half4(0.0h);

        if (valid_r) {
            uint o = b * 3u;
            uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
            uint64_t bits;
            uint sh;
            if (sub < 2u) {
                bits = uint64_t(w2 >> 23u) | (uint64_t(w0) << 9u) | (uint64_t(w1) << 41u);
                sh = sub * 24u;
            } else {
                bits = uint64_t(w1 >> 7u) | (uint64_t(w2) << 25u);
                sh = (sub - 2u) * 24u;
            }
            uint64_t q = bits >> sh;
            W4[w_dst + 0u] = half4(qtip_3op_h2(uint(q)        & 0xFFFu), qtip_3op_h2(uint(q >>  3u) & 0xFFFu));
            W4[w_dst + 1u] = half4(qtip_3op_h2(uint(q >>  6u) & 0xFFFu), qtip_3op_h2(uint(q >>  9u) & 0xFFFu));
            W4[w_dst + 2u] = half4(qtip_3op_h2(uint(q >> 12u) & 0xFFFu), qtip_3op_h2(uint(q >> 15u) & 0xFFFu));
            W4[w_dst + 3u] = half4(qtip_3op_h2(uint(q >> 18u) & 0xFFFu), qtip_3op_h2(uint(q >> 21u) & 0xFFFu));
        } else {
            W4[w_dst + 0u] = 0; W4[w_dst + 1u] = 0; W4[w_dst + 2u] = 0; W4[w_dst + 3u] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mw, mx;
        threadgroup const half* wp = W_sh + (sg_id * 8u) * 64u;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_load(mw, wp + ks, 64u, ulong2(0,0), false);
            simdgroup_load(mx, X_sh + ks, 64u, ulong2(0,0), true);
            simdgroup_multiply_accumulate(acc, mw, mx, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, O_sh + (sg_id * 8u) * 8u, 8u, ulong2(0,0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 32u * nt; idx += 128u) {
        uint t = idx >> 5, loc = idx & 31u;
        uint gr = m0 + loc;
        if (gr < lim) {
            uint src_r = (p.nAct > 0u) ? act_ch[gr] : gr;
            out[uint64_t(t) * lim + gr] = O_sh[loc * 8u + t] * float(row_sc[src_r]);
        }
    }
}

// ============================================================================
// 7. Neuron-Contiguous Sparse W_down^T (1.5 b/w) — ZERO SHUFFLES!
//    Grid: (d/64 = 64, splitN = 8) = 512 TGs, 128 threads/TG (4 warps)
//    Loops over active neurons in tiles of 32 -> decodes 32x64 into 4 KB SRAM
//    - T=1: 64 channels split across 128 threads (2 threads/ch, 16 neurons/thread -> 1 shuffle at end!)
//    - T=8: AMX simdgroup_half8x8 computes [8, 32] @ [32, 64] in 8 hardware FMAs!
// ============================================================================
kernel void qtip15_sparse_down_t1_sram(
    device const float* act      [[buffer(0)]], // [nAct]
    device const uint*  act_ch   [[buffer(1)]], // [nAct]
    device const uint*  WdT      [[buffer(2)]], // [inter, (d/64)*3]
    device const half*  row_sc   [[buffer(3)]], // [inter]
    device float*       part_out [[buffer(4)]], // [splitN, d]
    constant QtipP&     p        [[buffer(5)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]] // (d/64, splitN)
) {
    uint tid = sg_id * 32u + lane;
    uint blk = tgid.x; // 0 .. d/64 - 1 (64 contiguous d-channels)
    uint sp  = tgid.y;
    uint nb  = p.d >> 6;

    uint n_loc = tid >> 2, sub = tid & 3u; // 32 neurons x 4 threads/neuron
    uint w_dst = n_loc * 16u + sub * 4u;

    threadgroup half  W_sh[32 * 64]; // 4 KB
    threadgroup float A_sh[32];
    threadgroup half4* W4 = (threadgroup half4*)W_sh;

    // Each thread owns 1 of 64 channels (c_loc = tid & 63) and half the 32 neurons (half_n = tid >> 6 -> 0 or 1)!
    uint c_loc = tid & 63u, half_n = tid >> 6;
    float y_acc = 0.0f;

    for (uint base = sp * 32u; base < p.nAct; base += p.splitN * 32u) {
        uint idx = base + n_loc;
        bool valid = (idx < p.nAct);
        if (sub == 0u) {
            A_sh[n_loc] = valid ? (act[idx] * float(row_sc[act_ch[idx]])) : 0.0f;
        }
        if (valid) {
            uint j = act_ch[idx];
            uint o = (j * nb + blk) * 3u;
            uint w0 = WdT[o], w1 = WdT[o + 1u], w2 = WdT[o + 2u];
            uint64_t bits = (sub < 2u)
                ? (uint64_t(w2 >> 23u) | (uint64_t(w0) << 9u) | (uint64_t(w1) << 41u))
                : (uint64_t(w1 >> 7u)  | (uint64_t(w2) << 25u));
            uint64_t q = bits >> ((sub & 1u) * 24u);
            W4[w_dst + 0u] = half4(qtip_3op_h2(uint(q)        & 0xFFFu), qtip_3op_h2(uint(q >>  3u) & 0xFFFu));
            W4[w_dst + 1u] = half4(qtip_3op_h2(uint(q >>  6u) & 0xFFFu), qtip_3op_h2(uint(q >>  9u) & 0xFFFu));
            W4[w_dst + 2u] = half4(qtip_3op_h2(uint(q >> 12u) & 0xFFFu), qtip_3op_h2(uint(q >> 15u) & 0xFFFu));
            W4[w_dst + 3u] = half4(qtip_3op_h2(uint(q >> 18u) & 0xFFFu), qtip_3op_h2(uint(q >> 21u) & 0xFFFu));
        } else {
            W4[w_dst + 0u] = 0; W4[w_dst + 1u] = 0; W4[w_dst + 2u] = 0; W4[w_dst + 3u] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n0 = half_n * 16u;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            y_acc = fma(A_sh[n0 + k], float(W_sh[(n0 + k) * 64u + c_loc]), y_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Y_red[128];
    Y_red[tid] = y_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        part_out[sp * p.d + blk * 64u + tid] = Y_red[tid] + Y_red[tid + 64u];
    }
}

kernel void qtip15_sparse_down_t8_amx(
    device const float* act      [[buffer(0)]], // [8, nAct]
    device const uint*  act_ch   [[buffer(1)]], // [nAct]
    device const uint*  WdT      [[buffer(2)]], // [inter, (d/64)*3]
    device const half*  row_sc   [[buffer(3)]], // [inter]
    device float*       part_out [[buffer(4)]], // [splitN, 8, d]
    constant QtipP&     p        [[buffer(5)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]] // (d/64, splitN)
) {
    uint tid = sg_id * 32u + lane;
    uint blk = tgid.x, sp = tgid.y, nb = p.d >> 6, nt = p.T;
    uint n_loc = tid >> 2, sub = tid & 3u;
    uint w_dst = n_loc * 16u + sub * 4u;

    threadgroup half  W_sh[32 * 64]; // 4 KB: [32 neurons, 64 channels]
    threadgroup half  A_sh[8 * 32];  // 512 B: [8 tokens, 32 neurons]
    threadgroup float O_sh[8 * 64];  // 2 KB: [8 tokens, 64 channels]
    threadgroup half4* W4 = (threadgroup half4*)W_sh;

    // 4 warps cover 64 channels -> each warp computes 8 tokens x 16 channels (two 8x8 AMX tiles!)
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);

    for (uint base = sp * 32u; base < p.nAct; base += p.splitN * 32u) {
        // Load A_sh[8, 32] (256 elements -> 2 per thread)
        for (uint i = tid; i < 256u; i += 128u) {
            uint t = i >> 5, nl = i & 31u;
            uint idx = base + nl;
            A_sh[i] = (t < nt && idx < p.nAct) ? half(act[uint64_t(t) * p.nAct + idx] * float(row_sc[act_ch[idx]])) : 0.0h;
        }
        // Decode 32 neurons x 64 channels into W_sh
        uint idx = base + n_loc;
        if (idx < p.nAct) {
            uint j = act_ch[idx];
            uint o = (j * nb + blk) * 3u;
            uint w0 = WdT[o], w1 = WdT[o + 1u], w2 = WdT[o + 2u];
            uint64_t bits = (sub < 2u)
                ? (uint64_t(w2 >> 23u) | (uint64_t(w0) << 9u) | (uint64_t(w1) << 41u))
                : (uint64_t(w1 >> 7u)  | (uint64_t(w2) << 25u));
            uint64_t q = bits >> ((sub & 1u) * 24u);
            W4[w_dst + 0u] = half4(qtip_3op_h2(uint(q)        & 0xFFFu), qtip_3op_h2(uint(q >>  3u) & 0xFFFu));
            W4[w_dst + 1u] = half4(qtip_3op_h2(uint(q >>  6u) & 0xFFFu), qtip_3op_h2(uint(q >>  9u) & 0xFFFu));
            W4[w_dst + 2u] = half4(qtip_3op_h2(uint(q >> 12u) & 0xFFFu), qtip_3op_h2(uint(q >> 15u) & 0xFFFu));
            W4[w_dst + 3u] = half4(qtip_3op_h2(uint(q >> 18u) & 0xFFFu), qtip_3op_h2(uint(q >> 21u) & 0xFFFu));
        } else {
            W4[w_dst + 0u] = 0; W4[w_dst + 1u] = 0; W4[w_dst + 2u] = 0; W4[w_dst + 3u] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // AMX: [8, 32] @ [32, 16] per warp -> 4 steps of k=8!
        simdgroup_half8x8 ma, mw0, mw1;
        uint c_off = sg_id * 16u;
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_load(ma,  A_sh + ks,                     32u, ulong2(0,0), false);
            simdgroup_load(mw0, W_sh + ks * 64u + c_off,       64u, ulong2(0,0), false);
            simdgroup_load(mw1, W_sh + ks * 64u + c_off + 8u,  64u, ulong2(0,0), false);
            simdgroup_multiply_accumulate(acc0, ma, mw0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mw1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint c_off = sg_id * 16u;
    simdgroup_store(acc0, O_sh + c_off,      64u, ulong2(0,0), false);
    simdgroup_store(acc1, O_sh + c_off + 8u, 64u, ulong2(0,0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < nt * 64u; i += 128u) {
        uint t = i >> 6, c = i & 63u;
        part_out[(sp * nt + t) * p.d + blk * 64u + c] = O_sh[i];
    }
}

kernel void reduce_split_down(
    device const float* part [[buffer(0)]],
    device float*       out  [[buffer(1)]],
    constant QtipP&     p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x, t = gid.y;
    if (c >= p.d || t >= p.T) return;
    float s = 0.0f;
    for (uint sp = 0u; sp < p.splitN; ++sp) s += part[(sp * p.T + t) * p.d + c];
    out[t * p.d + c] = s;
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: msl, options: nil)
func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func mkB(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }

let pFwht   = mkP("fwht_4096")
let pSol    = mkP("sol_read_rows")
let pQ2T1   = mkP("qtip2_gemv_t1")
let pQ15T1  = mkP("qtip15_gemv_t1")
let pQ15T8  = mkP("qtip15_amx_t8")
let pDownT1 = mkP("qtip15_sparse_down_t1_sram")
let pDownT8 = mkP("qtip15_sparse_down_t8_amx")
let pRed    = mkP("reduce_split_down")

func bench(_ reps: Int, _ fn: (MTLComputeCommandEncoder) -> Void) -> Double {
    for _ in 0..<2 {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        fn(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    }
    var tot = 0.0
    for _ in 0..<reps {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        fn(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        tot += (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    }
    return tot / Double(reps)
}

@inline(__always)
func qtip3opCPU(_ s: UInt32) -> (Float, Float) {
    let x = s &* 0x9E3779B1 &+ 0x85EBCA6B
    let h = (x & 0x8FFF8FFF) | 0x30003000
    let lo = Float16(bitPattern: UInt16(truncatingIfNeeded: h))
    let hi = Float16(bitPattern: UInt16(truncatingIfNeeded: h >> 16))
    return (Float(lo), Float(hi))
}

let d = 4096, inter = 12288, nL = 36, nCold = 8
let nb = d / 64
let bytes2  = inter * nb * 16
let bytes15 = inter * nb * 12

var rng: UInt64 = 0x123456789ABCDEF
func nextU32() -> UInt32 { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return UInt32((rng &* 2685821657736338717) >> 32) }

let w2Bufs  = (0..<nCold).map { _ -> MTLBuffer in
    let b = mkB(bytes2); let p = b.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<(bytes2 / 4) { p[i] = nextU32() }; return b
}
let w15Bufs = (0..<nCold).map { _ -> MTLBuffer in
    let b = mkB(bytes15); let p = b.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<(bytes15 / 4) { p[i] = nextU32() }; return b
}
let rowScBuf = mkB(inter * 2)
do {
    let p = rowScBuf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<inter { p[i] = Float16(0.02 + 0.01 * Float(i & 7)) }
}

let xHalfBuf = mkB(8 * d * 2)
do {
    let ph = xHalfBuf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(8 * d) { ph[i] = Float16(Float(Int32(bitPattern: nextU32()) >> 20) / 2048.0) }
}
let actChBuf  = mkB(inter * 4)
let actValBuf = mkB(8 * inter * 4)
let outMatBuf = mkB(8 * inter * 4)
let partBuf   = mkB(16 * 8 * d * 4)
let downOut   = mkB(8 * d * 4)
let sinkBuf   = mkB(64)

print("==============================================================================================")
print("Phase 1 M1.1b: QTIP 3-Op Parallel + AMX T=8 + Zero-Shuffle Sparse Down | GPU: \(dev.name)")
print("Qwen3-8B Shapes: d=\(d), inter=\(inter), nL=\(nL) | Cold Ring: \(nCold)x matrices")
print("==============================================================================================")

var qpFull = QtipP(M: UInt32(inter), K: UInt32(d), T: 8, nAct: 0, splitN: 8, d: UInt32(d), pad0: 0, pad1: 0)
let msSol = bench(6) { enc in
    for i in 0..<nCold {
        enc.setComputePipelineState(pSol); enc.setBuffer(w2Bufs[i], offset: 0, index: 0); enc.setBuffer(sinkBuf, offset: 0, index: 1)
        enc.setBytes(&qpFull, length: MemoryLayout<QtipP>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (inter+15)/16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}
let mbCold2  = Double(nCold * bytes2) / 1e6
let mbCold15 = Double(nCold * bytes15) / 1e6

let msQ2_1 = bench(6) { enc in
    for i in 0..<nCold {
        enc.setComputePipelineState(pQ2T1); enc.setBuffer(xHalfBuf, offset: 0, index: 0); enc.setBuffer(w2Bufs[i], offset: 0, index: 1)
        enc.setBuffer(rowScBuf, offset: 0, index: 2); enc.setBuffer(actChBuf, offset: 0, index: 3); enc.setBuffer(outMatBuf, offset: 0, index: 4)
        enc.setBytes(&qpFull, length: MemoryLayout<QtipP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (inter+15)/16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}
let msQ15_1 = bench(6) { enc in
    for i in 0..<nCold {
        enc.setComputePipelineState(pQ15T1); enc.setBuffer(xHalfBuf, offset: 0, index: 0); enc.setBuffer(w15Bufs[i], offset: 0, index: 1)
        enc.setBuffer(rowScBuf, offset: 0, index: 2); enc.setBuffer(actChBuf, offset: 0, index: 3); enc.setBuffer(outMatBuf, offset: 0, index: 4)
        enc.setBytes(&qpFull, length: MemoryLayout<QtipP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (inter+15)/16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}
let msQ15_8 = bench(6) { enc in
    for i in 0..<nCold {
        enc.setComputePipelineState(pQ15T8); enc.setBuffer(xHalfBuf, offset: 0, index: 0); enc.setBuffer(w15Bufs[i], offset: 0, index: 1)
        enc.setBuffer(rowScBuf, offset: 0, index: 2); enc.setBuffer(actChBuf, offset: 0, index: 3); enc.setBuffer(outMatBuf, offset: 0, index: 4)
        enc.setBytes(&qpFull, length: MemoryLayout<QtipP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (inter+31)/32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

// Verify T=1 and T=8 AMX parity vs CPU (first 32 rows, token 0 and token 7)
func verifyQ15(_ buf: MTLBuffer) -> (Float, Float) {
    let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pQ15T1); enc.setBuffer(xHalfBuf, offset: 0, index: 0); enc.setBuffer(buf, offset: 0, index: 1)
    enc.setBuffer(rowScBuf, offset: 0, index: 2); enc.setBuffer(actChBuf, offset: 0, index: 3); enc.setBuffer(outMatBuf, offset: 0, index: 4)
    enc.setBytes(&qpFull, length: MemoryLayout<QtipP>.stride, index: 5)
    enc.dispatchThreadgroups(MTLSize(width: (inter+15)/16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let o1 = Array(UnsafeBufferPointer(start: outMatBuf.contents().assumingMemoryBound(to: Float.self), count: 32))

    let cb2 = queue.makeCommandBuffer()!; let enc2 = cb2.makeComputeCommandEncoder()!
    enc2.setComputePipelineState(pQ15T8); enc2.setBuffer(xHalfBuf, offset: 0, index: 0); enc2.setBuffer(buf, offset: 0, index: 1)
    enc2.setBuffer(rowScBuf, offset: 0, index: 2); enc2.setBuffer(actChBuf, offset: 0, index: 3); enc2.setBuffer(outMatBuf, offset: 0, index: 4)
    enc2.setBytes(&qpFull, length: MemoryLayout<QtipP>.stride, index: 5)
    enc2.dispatchThreadgroups(MTLSize(width: (inter+31)/32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    enc2.endEncoding(); cb2.commit(); cb2.waitUntilCompleted()
    let o8 = outMatBuf.contents().assumingMemoryBound(to: Float.self)

    let wp = buf.contents().assumingMemoryBound(to: UInt32.self)
    let xp = xHalfBuf.contents().assumingMemoryBound(to: Float16.self)
    let sp = rowScBuf.contents().assumingMemoryBound(to: Float16.self)
    var mx1: Float = 0, mx8: Float = 0
    for r in 0..<32 {
        var acc0: Float = 0, acc7: Float = 0
        for b in 0..<nb {
            let o = (r * nb + b) * 3
            let w0 = wp[o], w1 = wp[o+1], w2 = wp[o+2]
            let lo = UInt64(w2 >> 23) | (UInt64(w0) << 9) | (UInt64(w1) << 41)
            let hi = UInt64(w1 >> 7)  | (UInt64(w2) << 25)
            for s in 0..<32 {
                let st = (s < 16) ? UInt32((lo >> (s * 3)) & 0xFFF) : UInt32((hi >> ((s - 16) * 3)) & 0xFFF)
                let (g0, g1) = qtip3opCPU(st)
                let xi = b * 64 + s * 2
                acc0 += g0 * Float(xp[xi]) + g1 * Float(xp[xi + 1])
                acc7 += g0 * Float(xp[7*d + xi]) + g1 * Float(xp[7*d + xi + 1])
            }
        }
        acc0 *= Float(sp[r]); acc7 *= Float(sp[r])
        mx1 = max(mx1, abs(acc0 - o1[r]))
        mx8 = max(mx8, max(abs(acc0 - o8[r]), abs(acc7 - o8[7 * inter + r])))
    }
    return (mx1, mx8)
}
let (err1, err8) = verifyQ15(w15Bufs[0])

let solBW = mbCold2 / msSol
print(String(format: "[1] Cold-DRAM SoL       : %5.2f ms (%5.1f GB/s) on %.1f MB", msSol, solBW, mbCold2))
print(String(format: "    QTIP 2.0 b/w T=1    : %5.2f ms (%5.1f GB/s | %4.1f%% SoL)", msQ2_1, mbCold2/msQ2_1, 100*(mbCold2/msQ2_1)/solBW))
print(String(format: "    QTIP 1.5 b/w T=1    : %5.2f ms (%5.1f GB/s | %4.1f%% SoL) | CPU MaxErr=%.5f", msQ15_1, mbCold15/msQ15_1, 100*(mbCold15/msQ15_1)/solBW, err1))
print(String(format: "    QTIP 1.5 b/w T=8 AMX: %5.2f ms (%5.1f GB/s | %4.1f%% SoL) | CPU MaxErr=%.5f", msQ15_8, mbCold15/msQ15_8, 100*(mbCold15/msQ15_8)/solBW, err8))
print(String(format: "    -> Effective FP16 Weight BW (1.5 b/w): T=1 %.0f GB/s | T=8 %.0f GB/s equiv!!",
             (mbCold15/msQ15_1)*(16.0/1.5), (mbCold15/msQ15_8)*(16.0/1.5)*8.0))

print("\n[2] Neuron-Contiguous Dynamic Sparsity (1.5 b/w W_up + W_down^T -> Scaled to 36L Qwen3-8B):")
let splitN = 8
for pct in [100, 50, 35, 25] {
    let nAct = (inter * pct / 100) & ~3
    let cp = actChBuf.contents().assumingMemoryBound(to: UInt32.self)
    let vp = actValBuf.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<nAct { cp[i] = UInt32((i * inter) / nAct) }
    for i in 0..<(8 * nAct) { vp[i] = 0.25 * Float((i & 7) - 3) }

    var qpSp1 = QtipP(M: UInt32(inter), K: UInt32(d), T: 1, nAct: UInt32(nAct), splitN: UInt32(splitN), d: UInt32(d), pad0: 0, pad1: 0)
    var qpSp8 = QtipP(M: UInt32(inter), K: UInt32(d), T: 8, nAct: UInt32(nAct), splitN: UInt32(splitN), d: UInt32(d), pad0: 0, pad1: 0)

    let msUp1 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pQ15T1); enc.setBuffer(xHalfBuf, offset: 0, index: 0); enc.setBuffer(w15Bufs[i], offset: 0, index: 1)
            enc.setBuffer(rowScBuf, offset: 0, index: 2); enc.setBuffer(actChBuf, offset: 0, index: 3); enc.setBuffer(outMatBuf, offset: 0, index: 4)
            enc.setBytes(&qpSp1, length: MemoryLayout<QtipP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (nAct+15)/16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    } * (Double(nL) / Double(nCold))

    let msDn1 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pDownT1); enc.setBuffer(actValBuf, offset: 0, index: 0); enc.setBuffer(actChBuf, offset: 0, index: 1)
            enc.setBuffer(w15Bufs[i], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3); enc.setBuffer(partBuf, offset: 0, index: 4)
            enc.setBytes(&qpSp1, length: MemoryLayout<QtipP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: d/64, height: splitN, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.setComputePipelineState(pRed); enc.setBuffer(partBuf, offset: 0, index: 0); enc.setBuffer(downOut, offset: 0, index: 1)
            enc.setBytes(&qpSp1, length: MemoryLayout<QtipP>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (d+255)/256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    } * (Double(nL) / Double(nCold))

    let msUp8 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pQ15T8); enc.setBuffer(xHalfBuf, offset: 0, index: 0); enc.setBuffer(w15Bufs[i], offset: 0, index: 1)
            enc.setBuffer(rowScBuf, offset: 0, index: 2); enc.setBuffer(actChBuf, offset: 0, index: 3); enc.setBuffer(outMatBuf, offset: 0, index: 4)
            enc.setBytes(&qpSp8, length: MemoryLayout<QtipP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (nAct+31)/32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    } * (Double(nL) / Double(nCold))

    let msDn8 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pDownT8); enc.setBuffer(actValBuf, offset: 0, index: 0); enc.setBuffer(actChBuf, offset: 0, index: 1)
            enc.setBuffer(w15Bufs[i], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3); enc.setBuffer(partBuf, offset: 0, index: 4)
            enc.setBytes(&qpSp8, length: MemoryLayout<QtipP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: d/64, height: splitN, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.setComputePipelineState(pRed); enc.setBuffer(partBuf, offset: 0, index: 0); enc.setBuffer(downOut, offset: 0, index: 1)
            enc.setBytes(&qpSp8, length: MemoryLayout<QtipP>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (d+255)/256, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    } * (Double(nL) / Double(nCold))

    var dnErrStr = ""
    if pct == 25 {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pDownT8); enc.setBuffer(actValBuf, offset: 0, index: 0); enc.setBuffer(actChBuf, offset: 0, index: 1)
        enc.setBuffer(w15Bufs[0], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3); enc.setBuffer(partBuf, offset: 0, index: 4)
        enc.setBytes(&qpSp8, length: MemoryLayout<QtipP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: d/64, height: splitN, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(pRed); enc.setBuffer(partBuf, offset: 0, index: 0); enc.setBuffer(downOut, offset: 0, index: 1)
        enc.setBytes(&qpSp8, length: MemoryLayout<QtipP>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (d+255)/256, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        let wp = w15Bufs[0].contents().assumingMemoryBound(to: UInt32.self)
        let sp = rowScBuf.contents().assumingMemoryBound(to: Float16.self)
        let op = downOut.contents().assumingMemoryBound(to: Float.self)
        var ref0 = [Float](repeating: 0, count: 64), ref7 = [Float](repeating: 0, count: 64)
        for i in 0..<nAct {
            let j = Int(cp[i])
            let a0 = vp[i] * Float(sp[j]), a7 = vp[7 * nAct + i] * Float(sp[j])
            let o = (j * nb + 0) * 3
            let w0 = wp[o], w1 = wp[o+1], w2 = wp[o+2]
            let lo = UInt64(w2 >> 23) | (UInt64(w0) << 9) | (UInt64(w1) << 41)
            let hi = UInt64(w1 >> 7)  | (UInt64(w2) << 25)
            for s in 0..<32 {
                let st = (s < 16) ? UInt32((lo >> (s * 3)) & 0xFFF) : UInt32((hi >> ((s - 16) * 3)) & 0xFFF)
                let (g0, g1) = qtip3opCPU(st)
                ref0[s*2] += a0 * g0; ref0[s*2+1] += a0 * g1
                ref7[s*2] += a7 * g0; ref7[s*2+1] += a7 * g1
            }
        }
        var mx: Float = 0
        for c in 0..<64 { mx = max(mx, max(abs(ref0[c] - op[c]), abs(ref7[c] - op[7*d + c]))) }
        dnErrStr = String(format: " | DownAMX MaxErr=%.5f", mx)
    }

    let msGate1 = msQ15_1 * (Double(nL) / Double(nCold))
    let msGate8 = msQ15_8 * (Double(nL) / Double(nCold))
    let msAttn1 = msGate1 * (4096.0 * 2.5 / 12288.0)
    let msAttn8 = msGate8 * (4096.0 * 2.5 / 12288.0)
    let tot1 = msAttn1 + msGate1 + msUp1 + msDn1
    let tot8 = msAttn8 + msGate8 + msUp8 + msDn8
    print(String(format: "  Active %3d%% (%5d ch) | T=1: Up %4.1f + Dn %4.1f -> 36L Trunk %4.1f ms (%5.1f t/s) | T=8: Up %4.1f + Dn %4.1f -> 36L Trunk %4.1f ms (4t/s=%5.1f t/s)%@",
                 pct, nAct, msUp1, msDn1, tot1, 1000.0/tot1, msUp8, msDn8, tot8, 4000.0/(tot8+4.0), dnErrStr))
}
