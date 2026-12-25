import Foundation
import Metal

// ============================================================================
// FlashQTIP-Sparse v1.1 — Zero-Python Swift + Metal Engine (.fqts v1)
//   - Zero-copy page-aligned mmap
//   - Register-only 3-op QTIP synthesis (1.5 b/w & 2.0 b/w, L=12 row-continuous)
//   - In-SRAM Fast Walsh-Hadamard Transform (input-axis & W_down^T output-axis)
//   - Zero-CPU-sync GPU Weighted-TEAL dynamic neuron compaction
//   - Neuron-Contiguous Sparse W_down^T (T=1 SRAM & T=8 64x8 AMX)
// ============================================================================

struct NormP  { var T: UInt32; var d: UInt32; var eps: Float; var pad: UInt32 }
struct FwhtP  { var T: UInt32; var N: UInt32; var invSqrtN: Float; var pad: UInt32 }
struct QtipP  { var M: UInt32; var K: UInt32; var T: UInt32; var useAct: UInt32; var splitN: UInt32; var d: UInt32; var inter: UInt32; var fuseGate: UInt32 }
struct TealP  { var T: UInt32; var inter: UInt32; var tau: Float; var forceDense: UInt32 }
struct RopeP  { var T: UInt32; var pos0: UInt32; var nH: UInt32; var nKV: UInt32; var hd: UInt32; var hasNorm: UInt32; var hasBias: UInt32; var eps: Float; var theta: Float; var maxCtx: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct AttnP  { var T: UInt32; var pos0: UInt32; var nH: UInt32; var nKV: UInt32; var hd: UInt32; var maxCtx: UInt32; var scale: Float; var pad: UInt32 }
struct EmbP   { var T: UInt32; var d: UInt32; var V: UInt32; var pad: UInt32 }

let mslSource = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct NormP  { uint T; uint d; float eps; uint pad; };
struct FwhtP  { uint T; uint N; float invSqrtN; uint pad; };
struct QtipP  { uint M; uint K; uint T; uint useAct; uint splitN; uint d; uint inter; uint fuseGate; };
struct TealP  { uint T; uint inter; float tau; uint forceDense; };
struct RopeP  { uint T; uint pos0; uint nH; uint nKV; uint hd; uint hasNorm; uint hasBias; float eps; float theta; uint maxCtx; uint pad0; uint pad1; };
struct AttnP  { uint T; uint pos0; uint nH; uint nKV; uint hd; uint maxCtx; float scale; uint pad; };
struct EmbP   { uint T; uint d; uint V; uint pad; };

// ----------------------------------------------------------------------------
// 1. Embeddings (Group-32 INT8) & RMSNorm & Residual Add
// ----------------------------------------------------------------------------
kernel void embed_lookup_i8(
    device const uint*  tokIds [[buffer(0)]],
    device const char*  embQ   [[buffer(1)]],
    device const half*  embS   [[buffer(2)]],
    device float*       outX   [[buffer(3)]],
    constant EmbP&      p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]] // (d, T)
) {
    uint c = gid.x, t = gid.y;
    if (c >= p.d || t >= p.T) return;
    uint tok = tokIds[t];
    uint g = c >> 5;
    uint ng = p.d >> 5;
    float v = float(embQ[uint64_t(tok) * p.d + c]) * float(embS[uint64_t(tok) * ng + g]);
    outX[uint64_t(t) * p.d + c] = v;
}

kernel void rmsnorm_f32(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant NormP&     p   [[buffer(3)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]] // T
) {
    uint tid = sg_id * 32u + lane; // 256 threads
    uint base = tgid * p.d;
    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) { float v = x[base + i]; ss += v * v; }
    ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
    threadgroup float red[8];
    if (lane == 0u) red[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) tot += red[g];
        invRms = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = invRms;
    for (uint i = tid; i < p.d; i += 256u) out[base + i] = x[base + i] * sc * w[i];
}

kernel void add_resid_f32(
    device float*       x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    constant EmbP&      p [[buffer(2)]], // T = total floats
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.T) x[gid] += y[gid];
}

// ----------------------------------------------------------------------------
// 2. Fast Walsh-Hadamard Transform in 16 KB Threadgroup SRAM (N <= 4096)
// ----------------------------------------------------------------------------
kernel void fwht_sign_to_h(
    device const float* x_in  [[buffer(0)]],
    device const half*  signs [[buffer(1)]],
    device half*        x_out [[buffer(2)]],
    constant FwhtP&     p     [[buffer(3)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]] // 0..T-1
) {
    uint tid = sg_id * 32u + lane; // 256 threads
    uint N = p.N;
    uint base = tgid * N;
    threadgroup float s[4096];
    for (uint i = tid; i < N; i += 256u) s[i] = x_in[base + i] * float(signs[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint halfN = N >> 1;
    for (uint len = 1u; len < N; len <<= 1u) {
        for (uint pair = tid; pair < halfN; pair += 256u) {
            uint i0 = ((pair & ~(len - 1u)) << 1u) | (pair & (len - 1u));
            uint i1 = i0 + len;
            float a = s[i0], b = s[i1];
            s[i0] = a + b; s[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = p.invSqrtN;
    for (uint i = tid; i < N; i += 256u) x_out[base + i] = half(s[i] * inv);
}

kernel void fwht_inv_sign_add(
    device const float* y_rot [[buffer(0)]],
    device const half*  signs [[buffer(1)]],
    device float*       resid [[buffer(2)]],
    constant FwhtP&     p     [[buffer(3)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]] // 0..T-1
) {
    uint tid = sg_id * 32u + lane;
    uint N = p.N;
    uint base = tgid * N;
    threadgroup float s[4096];
    for (uint i = tid; i < N; i += 256u) s[i] = y_rot[base + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint halfN = N >> 1;
    for (uint len = 1u; len < N; len <<= 1u) {
        for (uint pair = tid; pair < halfN; pair += 256u) {
            uint i0 = ((pair & ~(len - 1u)) << 1u) | (pair & (len - 1u));
            uint i1 = i0 + len;
            float a = s[i0], b = s[i1];
            s[i0] = a + b; s[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = p.invSqrtN;
    for (uint i = tid; i < N; i += 256u) resid[base + i] += s[i] * inv * float(signs[i]);
}

// ----------------------------------------------------------------------------
// 3. QTIP 3-Op Register-Only Decoder (L=12 Row-Continuous, Pure-32-bit extract_bits)
// ----------------------------------------------------------------------------
inline half2 qtip_3op_h2(uint s) {
    uint x = s * 0x9E3779B1u + 0x85EBCA6Bu;
    return as_type<half2>((x & 0x8FFF8FFFu) | 0x30003000u);
}

#define Q_H4(W, A, B) half4(qtip_3op_h2(extract_bits((W), (A), 12u)), qtip_3op_h2(extract_bits((W), (B), 12u)))

// --- 2.0 b/w (k=4, 4 uints/block) T=1 GEMV (dense or sparse, optional fused gate_act multiply) ---
inline float qtip_blk_dot_k4(device const uint* wr, uint b, constant half4* xp) {
    uint o = b * 4u;
    uint pw = (b > 0u) ? wr[o - 1u] : 0u;
    uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u], w3 = wr[o + 3u];
    uint m0 = (pw >> 24u) | (w0 << 8u);
    uint m1 = (w0 >> 24u) | (w1 << 8u);
    uint m2 = (w1 >> 24u) | (w2 << 8u);
    uint m3 = (w2 >> 24u) | (w3 << 8u);
    half4 d = Q_H4(m0, 0u, 4u) * xp[0];
    d = fma(Q_H4(w0,  0u,  4u), xp[1],  d); d = fma(Q_H4(w0,  8u, 12u), xp[2],  d); d = fma(Q_H4(w0, 16u, 20u), xp[3],  d);
    d = fma(Q_H4(m1,  0u,  4u), xp[4],  d); d = fma(Q_H4(w1,  0u,  4u), xp[5],  d); d = fma(Q_H4(w1,  8u, 12u), xp[6],  d); d = fma(Q_H4(w1, 16u, 20u), xp[7],  d);
    d = fma(Q_H4(m2,  0u,  4u), xp[8],  d); d = fma(Q_H4(w2,  0u,  4u), xp[9],  d); d = fma(Q_H4(w2,  8u, 12u), xp[10], d); d = fma(Q_H4(w2, 16u, 20u), xp[11], d);
    d = fma(Q_H4(m3,  0u,  4u), xp[12], d); d = fma(Q_H4(w3,  0u,  4u), xp[13], d); d = fma(Q_H4(w3,  8u, 12u), xp[14], d); d = fma(Q_H4(w3, 16u, 20u), xp[15], d);
    return float((d.x + d.y) + (d.z + d.w));
}

// --- 1.5 b/w (k=3, 3 uints/block) T=1 GEMV ---
inline float qtip_blk_dot_k3(device const uint* wr, uint b, constant half4* xp) {
    uint o = b * 3u;
    uint pw = (b > 0u) ? wr[o - 1u] : 0u;
    uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
    uint m0 = (pw >> 23u) | (w0 << 9u);
    uint m1 = (w0 >> 21u) | (w1 << 11u);
    uint m2 = (w1 >> 22u) | (w2 << 10u);
    half4 d = Q_H4(m0, 0u, 3u) * xp[0];
    d = fma(half4(qtip_3op_h2(extract_bits(m0, 6u, 12u)), qtip_3op_h2(extract_bits(w0, 0u, 12u))), xp[1], d);
    d = fma(Q_H4(w0,  3u,  6u), xp[2],  d); d = fma(Q_H4(w0,  9u, 12u), xp[3],  d); d = fma(Q_H4(w0, 15u, 18u), xp[4],  d);
    d = fma(Q_H4(m1,  0u,  3u), xp[5],  d); d = fma(Q_H4(m1,  6u,  9u), xp[6],  d);
    d = fma(Q_H4(w1,  1u,  4u), xp[7],  d); d = fma(Q_H4(w1,  7u, 10u), xp[8],  d); d = fma(Q_H4(w1, 13u, 16u), xp[9],  d);
    d = fma(half4(qtip_3op_h2(extract_bits(w1, 19u, 12u)), qtip_3op_h2(extract_bits(m2, 0u, 12u))), xp[10], d);
    d = fma(Q_H4(m2,  3u,  6u), xp[11], d);
    d = fma(half4(qtip_3op_h2(extract_bits(m2, 9u, 12u)), qtip_3op_h2(extract_bits(w2, 2u, 12u))), xp[12], d);
    d = fma(Q_H4(w2,  5u,  8u), xp[13], d); d = fma(Q_H4(w2, 11u, 14u), xp[14], d); d = fma(Q_H4(w2, 17u, 20u), xp[15], d);
    return float((d.x + d.y) + (d.z + d.w));
}

inline void decode_half_k4(device const uint* wr, uint b, uint sub, threadgroup half4* W4, uint wd) {
    uint o = b * 4u;
    if (sub == 0u) {
        uint pw = (b > 0u) ? wr[o - 1u] : 0u;
        uint w0 = wr[o], w1 = wr[o + 1u];
        uint m0 = (pw >> 24u) | (w0 << 8u);
        uint m1 = (w0 >> 24u) | (w1 << 8u);
        W4[wd + 0u] = Q_H4(m0, 0u,  4u); W4[wd + 1u] = Q_H4(w0, 0u,  4u); W4[wd + 2u] = Q_H4(w0, 8u, 12u); W4[wd + 3u] = Q_H4(w0, 16u, 20u);
        W4[wd + 4u] = Q_H4(m1, 0u,  4u); W4[wd + 5u] = Q_H4(w1, 0u,  4u); W4[wd + 6u] = Q_H4(w1, 8u, 12u); W4[wd + 7u] = Q_H4(w1, 16u, 20u);
    } else {
        uint w1 = wr[o + 1u], w2 = wr[o + 2u], w3 = wr[o + 3u];
        uint m2 = (w1 >> 24u) | (w2 << 8u);
        uint m3 = (w2 >> 24u) | (w3 << 8u);
        W4[wd + 0u] = Q_H4(m2, 0u,  4u); W4[wd + 1u] = Q_H4(w2, 0u,  4u); W4[wd + 2u] = Q_H4(w2, 8u, 12u); W4[wd + 3u] = Q_H4(w2, 16u, 20u);
        W4[wd + 4u] = Q_H4(m3, 0u,  4u); W4[wd + 5u] = Q_H4(w3, 0u,  4u); W4[wd + 6u] = Q_H4(w3, 8u, 12u); W4[wd + 7u] = Q_H4(w3, 16u, 20u);
    }
}

inline void decode_half_k3(device const uint* wr, uint b, uint sub, threadgroup half4* W4, uint wd) {
    uint o = b * 3u;
    if (sub == 0u) {
        uint pw = (b > 0u) ? wr[o - 1u] : 0u;
        uint w0 = wr[o], w1 = wr[o + 1u];
        uint m0 = (pw >> 23u) | (w0 << 9u);
        uint m1 = (w0 >> 21u) | (w1 << 11u);
        W4[wd + 0u] = Q_H4(m0, 0u,  3u);
        W4[wd + 1u] = half4(qtip_3op_h2(extract_bits(m0, 6u, 12u)), qtip_3op_h2(extract_bits(w0, 0u, 12u)));
        W4[wd + 2u] = Q_H4(w0,  3u,  6u); W4[wd + 3u] = Q_H4(w0,  9u, 12u); W4[wd + 4u] = Q_H4(w0, 15u, 18u);
        W4[wd + 5u] = Q_H4(m1,  0u,  3u); W4[wd + 6u] = Q_H4(m1,  6u,  9u); W4[wd + 7u] = Q_H4(w1,  1u,  4u);
    } else {
        uint w1 = wr[o + 1u], w2 = wr[o + 2u];
        uint m2 = (w1 >> 22u) | (w2 << 10u);
        W4[wd + 0u] = Q_H4(w1,  7u, 10u); W4[wd + 1u] = Q_H4(w1, 13u, 16u);
        W4[wd + 2u] = half4(qtip_3op_h2(extract_bits(w1, 19u, 12u)), qtip_3op_h2(extract_bits(m2, 0u, 12u)));
        W4[wd + 3u] = Q_H4(m2,  3u,  6u);
        W4[wd + 4u] = half4(qtip_3op_h2(extract_bits(m2,  9u, 12u)), qtip_3op_h2(extract_bits(w2, 2u, 12u)));
        W4[wd + 5u] = Q_H4(w2,  5u,  8u); W4[wd + 6u] = Q_H4(w2, 11u, 14u); W4[wd + 7u] = Q_H4(w2, 17u, 20u);
    }
}

#define DEF_QTIP_T1(NAME, KBITS, DOTFN) \\
kernel void NAME( \\
    constant half4*    x4h     [[buffer(0)]], \\
    device const uint* W       [[buffer(1)]], \\
    device const half* row_sc  [[buffer(2)]], \\
    device const uint* actMeta [[buffer(3)]], \\
    device const uint* actCh   [[buffer(4)]], \\
    device float*      out     [[buffer(5)]], \\
    constant QtipP&    p       [[buffer(6)]], \\
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]] \\
) { \\
    uint lim = (p.useAct != 0u) ? actMeta[0] : p.M; \\
    uint row_in_sg = lane >> 3, lane8 = lane & 7u; \\
    uint out_i = tgid * 16u + sg_id * 4u + row_in_sg; \\
    if (out_i >= lim) return; \\
    uint r = (p.useAct != 0u) ? actCh[out_i] : out_i; \\
    uint nb = p.K >> 6; \\
    device const uint* wr = W + uint64_t(r) * nb * (KBITS); \\
    float acc = 0.0f; \\
    for (uint b = lane8; b < nb; b += 8u) acc += DOTFN(wr, b, x4h + b * 16u); \\
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u); \\
    if (lane8 == 0u) { \\
        float val = acc * float(row_sc[r]); \\
        if (p.fuseGate != 0u) out[out_i] *= val; else out[out_i] = val; \\
    } \\
}

DEF_QTIP_T1(qtip_t1_k4, 4u, qtip_blk_dot_k4)
DEF_QTIP_T1(qtip_t1_k3, 3u, qtip_blk_dot_k3)

#define DEF_QTIP_AMX(NAME, KBITS, DECFN) \\
kernel void NAME( \\
    constant half4*    x4h     [[buffer(0)]], \\
    device const uint* W       [[buffer(1)]], \\
    device const half* row_sc  [[buffer(2)]], \\
    device const uint* actMeta [[buffer(3)]], \\
    device const uint* actCh   [[buffer(4)]], \\
    device float*      out     [[buffer(5)]], \\
    constant QtipP&    p       [[buffer(6)]], \\
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]] \\
) { \\
    uint lim = (p.useAct != 0u) ? actMeta[0] : p.M; \\
    uint m0 = tgid * 64u; \\
    if (m0 >= lim) return; \\
    uint tid = sg_id * 32u + lane; \\
    uint nb = p.K >> 6, k4 = p.K >> 2, nt = p.T; \\
    uint outStride = (p.useAct != 0u) ? p.inter : p.M; \\
    uint rl = tid >> 1, sub = tid & 1u; \\
    uint out_r = m0 + rl; \\
    bool valid_r = (out_r < lim); \\
    uint r = valid_r ? ((p.useAct != 0u) ? actCh[out_r] : out_r) : 0u; \\
    device const uint* wr = W + uint64_t(r) * nb * (KBITS); \\
    threadgroup half W_sh[64 * 64]; \\
    threadgroup half X_sh[8 * 64]; \\
    threadgroup float O_sh[4 * 64]; \\
    threadgroup half4* W4 = (threadgroup half4*)W_sh; \\
    threadgroup half4* X4 = (threadgroup half4*)X_sh; \\
    uint x_ti = tid >> 4, x_v = tid & 15u; \\
    simdgroup_float8x8 a0(0.0f), a1(0.0f); \\
    for (uint b = 0u; b < nb; ++b) { \\
        X4[tid] = (x_ti < nt) ? x4h[uint64_t(x_ti) * k4 + b * 16u + x_v] : half4(0.0h); \\
        uint wd = rl * 16u + sub * 8u; \\
        if (valid_r) { DECFN(wr, b, sub, W4, wd); } else { for (uint i = 0u; i < 8u; ++i) W4[wd + i] = 0; } \\
        threadgroup_barrier(mem_flags::mem_threadgroup); \\
        simdgroup_half8x8 mw0, mw1, mx; \\
        threadgroup const half* wp0 = W_sh + (sg_id * 16u) * 64u; \\
        threadgroup const half* wp1 = wp0 + 8u * 64u; \\
        for (uint ks = 0u; ks < 64u; ks += 8u) { \\
            simdgroup_load(mw0, wp0 + ks, 64u, ulong2(0,0), false); \\
            simdgroup_load(mw1, wp1 + ks, 64u, ulong2(0,0), false); \\
            simdgroup_load(mx,  X_sh + ks, 64u, ulong2(0,0), true); \\
            simdgroup_multiply_accumulate(a0, mw0, mx, a0); \\
            simdgroup_multiply_accumulate(a1, mw1, mx, a1); \\
        } \\
        threadgroup_barrier(mem_flags::mem_threadgroup); \\
    } \\
    threadgroup float* os = O_sh + sg_id * 64u; \\
    simdgroup_store(a0, os, 8u, ulong2(0,0), false); \\
    simdgroup_barrier(mem_flags::mem_threadgroup); \\
    for (uint idx = lane; idx < 64u; idx += 32u) { \\
        uint gr = m0 + sg_id * 16u + (idx >> 3), t = idx & 7u; \\
        if (gr < lim && t < nt) { \\
            uint src_r = (p.useAct != 0u) ? actCh[gr] : gr; \\
            float val = os[idx] * float(row_sc[src_r]); \\
            uint64_t oi = uint64_t(t) * outStride + gr; \\
            if (p.fuseGate != 0u) out[oi] *= val; else out[oi] = val; \\
        } \\
    } \\
    simdgroup_barrier(mem_flags::mem_threadgroup); \\
    simdgroup_store(a1, os, 8u, ulong2(0,0), false); \\
    simdgroup_barrier(mem_flags::mem_threadgroup); \\
    for (uint idx = lane; idx < 64u; idx += 32u) { \\
        uint gr = m0 + sg_id * 16u + 8u + (idx >> 3), t = idx & 7u; \\
        if (gr < lim && t < nt) { \\
            uint src_r = (p.useAct != 0u) ? actCh[gr] : gr; \\
            float val = os[idx] * float(row_sc[src_r]); \\
            uint64_t oi = uint64_t(t) * outStride + gr; \\
            if (p.fuseGate != 0u) out[oi] *= val; else out[oi] = val; \\
        } \\
    } \\
}

DEF_QTIP_AMX(qtip_amx_k4, 4u, decode_half_k4)
DEF_QTIP_AMX(qtip_amx_k3, 3u, decode_half_k3)

// ----------------------------------------------------------------------------
// 4. GPU Weighted-TEAL SiLU + Dynamic Neuron Compaction (ZERO CPU sync!)
//    1 TG (256 threads = 8 warps), compacts active channels into actCh[]
//    and writes silu(gate) into gateAct[t * inter + pos]
// ----------------------------------------------------------------------------
kernel void silu_teal_compact(
    device const float* gateRaw [[buffer(0)]], // [T, inter]
    device const half*  chImp   [[buffer(1)]], // [inter]
    device uint*        actMeta [[buffer(2)]], // [0]=nAct this layer, [1]=cumulative nAct
    device uint*        actCh   [[buffer(3)]], // [inter]
    device float*       gateAct [[buffer(4)]], // [T, inter]
    constant TealP&     p       [[buffer(5)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint tid = sg_id * 32u + lane;
    threadgroup uint sgCnt[8];
    threadgroup uint sgOff[8];
    threadgroup uint totalSh;
    if (tid == 0u) totalSh = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < p.inter; base += 256u) {
        uint j = base + tid;
        bool keep = false;
        float sv[8];
        if (j < p.inter) {
            float maxA = 0.0f;
            for (uint t = 0u; t < p.T; ++t) {
                float x = gateRaw[uint64_t(t) * p.inter + j];
                float g = x / (1.0f + exp(-x));
                sv[t] = g;
                maxA = max(maxA, abs(g));
            }
            keep = (p.forceDense != 0u || p.tau <= 0.0f) ? true : ((maxA * float(chImp[j])) >= p.tau);
        }
        uint vote = keep ? 1u : 0u;
        uint pfx = simd_prefix_exclusive_sum(vote);
        uint sgTot = simd_sum(vote);
        if (lane == 0u) sgCnt[sg_id] = sgTot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint run = totalSh;
            for (uint w = 0u; w < 8u; ++w) { sgOff[w] = run; run += sgCnt[w]; }
            totalSh = run;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (keep) {
            uint dst = sgOff[sg_id] + pfx;
            actCh[dst] = j;
            for (uint t = 0u; t < p.T; ++t) gateAct[uint64_t(t) * p.inter + dst] = sv[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        actMeta[0] = totalSh;
        actMeta[1] += totalSh;
    }
}

// ----------------------------------------------------------------------------
// 5. Neuron-Contiguous Sparse W_down^T (T=1 SRAM & T=8 64x8 AMX, k=4 and k=3)
// ----------------------------------------------------------------------------
#define DEF_DOWN_T1(NAME, KBITS, DECFN) \\
kernel void NAME( \\
    device const float* act      [[buffer(0)]], \\
    device const uint*  actMeta  [[buffer(1)]], \\
    device const uint*  actCh    [[buffer(2)]], \\
    device const uint*  WdT      [[buffer(3)]], \\
    device const half*  row_sc   [[buffer(4)]], \\
    device float*       part_out [[buffer(5)]], \\
    constant QtipP&     p        [[buffer(6)]], \\
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]] \\
) { \\
    uint tid = sg_id * 32u + lane; \\
    uint blk = tgid.x, sp = tgid.y, nb = p.d >> 6; \\
    uint nAct = (p.useAct != 0u) ? actMeta[0] : p.inter; \\
    uint nl = tid >> 1, sub = tid & 1u; \\
    threadgroup half  W_sh[64 * 64]; \\
    threadgroup float A_sh[64]; \\
    threadgroup half4* W4 = (threadgroup half4*)W_sh; \\
    uint c_loc = tid & 63u, half_n = tid >> 6; \\
    float y_acc = 0.0f; \\
    for (uint base = sp * 64u; base < nAct; base += p.splitN * 64u) { \\
        uint idx = base + nl; \\
        bool valid = (idx < nAct); \\
        uint j = valid ? ((p.useAct != 0u) ? actCh[idx] : idx) : 0u; \\
        if (sub == 0u) A_sh[nl] = valid ? (act[idx] * float(row_sc[j])) : 0.0f; \\
        uint wd = nl * 16u + sub * 8u; \\
        if (valid) { \\
            device const uint* wr = WdT + uint64_t(j) * nb * (KBITS); \\
            DECFN(wr, blk, sub, W4, wd); \\
        } else { for (uint i = 0u; i < 8u; ++i) W4[wd + i] = 0; } \\
        threadgroup_barrier(mem_flags::mem_threadgroup); \\
        uint n0 = half_n * 32u; \\
        for (uint k = 0u; k < 32u; ++k) y_acc = fma(A_sh[n0 + k], float(W_sh[(n0 + k) * 64u + c_loc]), y_acc); \\
        threadgroup_barrier(mem_flags::mem_threadgroup); \\
    } \\
    threadgroup float Y_red[128]; \\
    Y_red[tid] = y_acc; \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    if (tid < 64u) part_out[sp * p.d + blk * 64u + tid] = Y_red[tid] + Y_red[tid + 64u]; \\
}

DEF_DOWN_T1(qtip_down_t1_k4, 4u, decode_half_k4)
DEF_DOWN_T1(qtip_down_t1_k3, 3u, decode_half_k3)

#define DEF_DOWN_AMX(NAME, KBITS, DECFN) \\
kernel void NAME( \\
    device const float* act      [[buffer(0)]], \\
    device const uint*  actMeta  [[buffer(1)]], \\
    device const uint*  actCh    [[buffer(2)]], \\
    device const uint*  WdT      [[buffer(3)]], \\
    device const half*  row_sc   [[buffer(4)]], \\
    device float*       part_out [[buffer(5)]], \\
    constant QtipP&     p        [[buffer(6)]], \\
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]] \\
) { \\
    uint tid = sg_id * 32u + lane; \\
    uint blk = tgid.x, sp = tgid.y, nb = p.d >> 6, nt = p.T; \\
    uint nAct = (p.useAct != 0u) ? actMeta[0] : p.inter; \\
    uint nl = tid >> 1, sub = tid & 1u; \\
    threadgroup half  W_sh[64 * 64]; \\
    threadgroup half  A_sh[8 * 64]; \\
    threadgroup float O_sh[8 * 64]; \\
    threadgroup half4* W4 = (threadgroup half4*)W_sh; \\
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f); \\
    for (uint base = sp * 64u; base < nAct; base += p.splitN * 64u) { \\
        for (uint i = tid; i < 512u; i += 128u) { \\
            uint t = i >> 6, nloc = i & 63u; \\
            uint idx = base + nloc; \\
            if (t < nt && idx < nAct) { \\
                uint j = (p.useAct != 0u) ? actCh[idx] : idx; \\
                A_sh[i] = half(act[uint64_t(t) * p.inter + idx] * float(row_sc[j])); \\
            } else { A_sh[i] = 0.0h; } \\
        } \\
        uint idx = base + nl; \\
        uint wd = nl * 16u + sub * 8u; \\
        if (idx < nAct) { \\
            uint j = (p.useAct != 0u) ? actCh[idx] : idx; \\
            device const uint* wr = WdT + uint64_t(j) * nb * (KBITS); \\
            DECFN(wr, blk, sub, W4, wd); \\
        } else { for (uint i = 0u; i < 8u; ++i) W4[wd + i] = 0; } \\
        threadgroup_barrier(mem_flags::mem_threadgroup); \\
        simdgroup_half8x8 ma, mw0, mw1; \\
        uint c_off = sg_id * 16u; \\
        for (uint ks = 0u; ks < 64u; ks += 8u) { \\
            simdgroup_load(ma,  A_sh + ks,                     64u, ulong2(0,0), false); \\
            simdgroup_load(mw0, W_sh + ks * 64u + c_off,       64u, ulong2(0,0), false); \\
            simdgroup_load(mw1, W_sh + ks * 64u + c_off + 8u,  64u, ulong2(0,0), false); \\
            simdgroup_multiply_accumulate(acc0, ma, mw0, acc0); \\
            simdgroup_multiply_accumulate(acc1, ma, mw1, acc1); \\
        } \\
        threadgroup_barrier(mem_flags::mem_threadgroup); \\
    } \\
    uint c_off = sg_id * 16u; \\
    simdgroup_store(acc0, O_sh + c_off,      64u, ulong2(0,0), false); \\
    simdgroup_store(acc1, O_sh + c_off + 8u, 64u, ulong2(0,0), false); \\
    threadgroup_barrier(mem_flags::mem_threadgroup); \\
    for (uint i = tid; i < nt * 64u; i += 128u) { \\
        uint t = i >> 6, c = i & 63u; \\
        part_out[(sp * nt + t) * p.d + blk * 64u + c] = O_sh[i]; \\
    } \\
}

DEF_DOWN_AMX(qtip_down_amx_k4, 4u, decode_half_k4)
DEF_DOWN_AMX(qtip_down_amx_k3, 3u, decode_half_k3)

kernel void reduce_split_down(
    device const float* part [[buffer(0)]],
    device float*       out  [[buffer(1)]],
    constant QtipP&     p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]] // (d, T)
) {
    uint c = gid.x, t = gid.y;
    if (c >= p.d || t >= p.T) return;
    float s = 0.0f;
    for (uint sp = 0u; sp < p.splitN; ++sp) s += part[(sp * p.T + t) * p.d + c];
    out[uint64_t(t) * p.d + c] = s;
}

// ----------------------------------------------------------------------------
// 6. QK-Norm + NeoX RoPE + KV Cache Write + Batched Causal GQA (T=1..8)
// ----------------------------------------------------------------------------
kernel void qk_norm_rope_kv(
    device float*       Q     [[buffer(0)]], // [T, nH * hd]
    device float*       K     [[buffer(1)]], // [T, nKV * hd]
    device const float* V     [[buffer(2)]], // [T, nKV * hd]
    device const float* qNorm [[buffer(3)]], // [hd]
    device const float* kNorm [[buffer(4)]], // [hd]
    device const float* bq    [[buffer(5)]],
    device const float* bk    [[buffer(6)]],
    device const float* bv    [[buffer(7)]],
    device half*        kvK   [[buffer(8)]], // [maxCtx, nKV, hd]
    device half*        kvV   [[buffer(9)]], // [maxCtx, nKV, hd]
    constant RopeP&     p     [[buffer(10)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]] // (nH + nKV, T)
) {
    uint idx = tgid.x, t = tgid.y;
    uint hd = p.hd, halfD = hd >> 1;
    uint pos = p.pos0 + t;

    if (idx < p.nH) {
        uint h = idx;
        device float* qh = Q + (uint64_t(t) * p.nH + h) * hd;
        float vals[4];
        float ss = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            float v = (d < hd) ? (qh[d] + ((p.hasBias != 0u) ? bq[h * hd + d] : 0.0f)) : 0.0f;
            vals[i] = v;
            ss += v * v;
        }
        if (p.hasNorm != 0u) {
            ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
            float inv = rsqrt(ss / float(hd) + p.eps);
            for (uint i = 0u; i < 4u; ++i) {
                uint d = lane + i * 32u;
                if (d < hd) vals[i] = vals[i] * inv * qNorm[d];
            }
        }
        for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; if (d < hd) qh[d] = vals[i]; }
        simdgroup_barrier(mem_flags::mem_device);
        for (uint d = lane; d < halfD; d += 32u) {
            float freq = float(pos) * pow(p.theta, -2.0f * float(d) / float(hd));
            float c = cos(freq), s = sin(freq);
            float x0 = qh[d], x1 = qh[d + halfD];
            qh[d]         = x0 * c - x1 * s;
            qh[d + halfD] = x1 * c + x0 * s;
        }
    } else {
        uint kh = idx - p.nH;
        device float* kk = K + (uint64_t(t) * p.nKV + kh) * hd;
        device const float* vv = V + (uint64_t(t) * p.nKV + kh) * hd;
        float vals[4];
        float ss = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            float v = (d < hd) ? (kk[d] + ((p.hasBias != 0u) ? bk[kh * hd + d] : 0.0f)) : 0.0f;
            vals[i] = v;
            ss += v * v;
        }
        if (p.hasNorm != 0u) {
            ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
            float inv = rsqrt(ss / float(hd) + p.eps);
            for (uint i = 0u; i < 4u; ++i) {
                uint d = lane + i * 32u;
                if (d < hd) vals[i] = vals[i] * inv * kNorm[d];
            }
        }
        for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; if (d < hd) kk[d] = vals[i]; }
        simdgroup_barrier(mem_flags::mem_device);
        device half* dstK = kvK + (uint64_t(pos) * p.nKV + kh) * hd;
        device half* dstV = kvV + (uint64_t(pos) * p.nKV + kh) * hd;
        for (uint d = lane; d < halfD; d += 32u) {
            float freq = float(pos) * pow(p.theta, -2.0f * float(d) / float(hd));
            float c = cos(freq), s = sin(freq);
            float x0 = kk[d], x1 = kk[d + halfD];
            dstK[d]         = half(x0 * c - x1 * s);
            dstK[d + halfD] = half(x1 * c + x0 * s);
        }
        for (uint d = lane; d < hd; d += 32u) {
            float v = vv[d] + ((p.hasBias != 0u) ? bv[kh * hd + d] : 0.0f);
            dstV[d] = half(v);
        }
    }
}

kernel void gqa_attn_f16kv(
    device const float* Q    [[buffer(0)]], // [T, nH * hd]
    device const half*  kvK  [[buffer(1)]], // [maxCtx, nKV, hd]
    device const half*  kvV  [[buffer(2)]], // [maxCtx, nKV, hd]
    device float*       O    [[buffer(3)]], // [T, nH * hd]
    constant AttnP&     p    [[buffer(4)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]] // (nH, T)
) {
    uint h = tgid.x, t = tgid.y;
    uint hd = p.hd;
    uint kh = h / (p.nH / p.nKV);
    uint seqLen = p.pos0 + t + 1u;

    device const float* qh = Q + (uint64_t(t) * p.nH + h) * hd;
    float qv[4], ov[4];
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        qv[i] = (d < hd) ? (qh[d] * p.scale) : 0.0f;
        ov[i] = 0.0f;
    }

    float m = -1e30f, l = 0.0f;
    for (uint s = 0u; s < seqLen; ++s) {
        device const half* ks = kvK + (uint64_t(s) * p.nKV + kh) * hd;
        device const half* vs = kvV + (uint64_t(s) * p.nKV + kh) * hd;
        float dot = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            if (d < hd) dot = fma(qv[i], float(ks[d]), dot);
        }
        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);
        dot += simd_shuffle_xor(dot, 4u); dot += simd_shuffle_xor(dot, 8u); dot += simd_shuffle_xor(dot, 16u);

        float mNew = max(m, dot);
        float alpha = exp(m - mNew);
        float beta  = exp(dot - mNew);
        l = l * alpha + beta;
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            if (d < hd) ov[i] = ov[i] * alpha + beta * float(vs[d]);
        }
        m = mNew;
    }
    float invL = 1.0f / max(l, 1e-12f);
    device float* oh = O + (uint64_t(t) * p.nH + h) * hd;
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        if (d < hd) oh[d] = ov[i] * invL;
    }
}

// ----------------------------------------------------------------------------
// 7. Coalesced Group-32 INT8 LM Head (16 rows/TG, 8 lanes/row, ~105 GB/s!)
// ----------------------------------------------------------------------------
kernel void lm_head_i8_g32(
    constant float4*    x4     [[buffer(0)]], // [T, d/4]
    device const char4* lmQ    [[buffer(1)]], // [V, d/4]
    device const half*  lmS    [[buffer(2)]], // [V, d/32]
    device float*       logits [[buffer(3)]], // [T, V]
    constant EmbP&      p      [[buffer(4)]], // T, d, V
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]] // ((V+15)/16, T)
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint v = tgid.x * 16u + sg_id * 4u + row_in_sg;
    uint t = tgid.y;
    if (v >= p.V || t >= p.T) return;

    uint d4 = p.d >> 2, ng = p.d >> 5;
    device const char4* wq = lmQ + uint64_t(v) * d4;
    device const half*  ws = lmS + uint64_t(v) * ng;
    constant float4* xt = x4 + uint64_t(t) * d4;

    float acc = 0.0f;
    for (uint g = lane8; g < ng; g += 8u) {
        float sc = float(ws[g]);
        uint o = g * 8u;
        float s = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) s += dot(float4(wq[o + k]), xt[o + k]);
        acc = fma(s, sc, acc);
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    if (lane8 == 0u) logits[uint64_t(t) * p.V + v] = acc;
}

kernel void lm_head_i8_g32_amx(
    constant float4*    x4     [[buffer(0)]], // [T, d/4]
    device const char4* lmQ    [[buffer(1)]], // [V, d/4]
    device const half*  lmS    [[buffer(2)]], // [V, d/32]
    device float*       logits [[buffer(3)]], // [T, V]
    constant EmbP&      p      [[buffer(4)]], // T, d, V
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]] // (V+31)/32
) {
    uint v0 = tgid * 32u;
    if (v0 >= p.V) return;
    uint tid = sg_id * 32u + lane;
    uint rl = tid >> 2, sub = tid & 3u;
    uint v = v0 + rl;
    bool valid_v = (v < p.V);
    uint d4 = p.d >> 2, ng = p.d >> 5, nt = p.T;

    threadgroup half  W_sh[32 * 64]; // 4 KB
    threadgroup half  X_sh[8 * 64];  // 1 KB
    threadgroup float O_sh[32 * 8];  // 1 KB
    threadgroup half4* W4 = (threadgroup half4*)W_sh;
    threadgroup half4* X4 = (threadgroup half4*)X_sh;

    uint x_ti = tid >> 4, x_v = tid & 15u;
    uint wd = rl * 16u + sub * 4u;
    simdgroup_float8x8 acc(0.0f);

    for (uint k0 = 0u; k0 < p.d; k0 += 64u) {
        X4[tid] = (x_ti < nt) ? half4(x4[uint64_t(x_ti) * d4 + (k0 >> 2) + x_v]) : half4(0.0h);
        if (valid_v) {
            uint g = (k0 >> 5) + (sub >> 1);
            half sc = lmS[uint64_t(v) * ng + g];
            device const char4* wq = lmQ + uint64_t(v) * d4 + (k0 >> 2) + sub * 4u;
            W4[wd + 0u] = half4(wq[0]) * sc;
            W4[wd + 1u] = half4(wq[1]) * sc;
            W4[wd + 2u] = half4(wq[2]) * sc;
            W4[wd + 3u] = half4(wq[3]) * sc;
        } else {
            W4[wd + 0u] = 0; W4[wd + 1u] = 0; W4[wd + 2u] = 0; W4[wd + 3u] = 0;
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
        uint gv = v0 + loc;
        if (gv < p.V) logits[uint64_t(t) * p.V + gv] = O_sh[loc * 8u + t];
    }
}
"""

// ============================================================================
// Header JSON Model & Zero-Copy mmap Loader
// ============================================================================
struct LayerMeta: Codable {
    let in_norm: Int; let post_norm: Int
    let s_attn_in: Int; let s_o_in: Int; let s_mlp_in: Int; let s_down_out: Int
    let q_norm: Int?; let k_norm: Int?
    let bq: Int?; let bk: Int?; let bv: Int?
    let ch_imp: Int
    let wq_w: Int; let wq_s: Int; let wk_w: Int; let wk_s: Int; let wv_w: Int; let wv_s: Int; let wo_w: Int; let wo_s: Int
    let wgate_w: Int; let wgate_s: Int; let wup_w: Int; let wup_s: Int
    let wdownT_w: Int; let wdownT_s: Int
}

struct GlobalMeta: Codable {
    let embed_q: Int; let embed_s: Int; let final_norm: Int
    let lm_q: Int?; let lm_s: Int?
}

struct FQTSHeader: Codable {
    let model_id: String
    let n_layers: Int; let d: Int; let inter: Int; let n_heads: Int; let n_kv: Int; let head_dim: Int
    let vocab_size: Int; let rms_eps: Float; let rope_theta: Float
    let tie_word_embeddings: Bool; let has_qk_norm: Bool; let has_qkv_bias: Bool
    let attn_kbits: Int; let mlp_kbits: Int; let qtip_L: Int
    let global: GlobalMeta
    let layers: [LayerMeta]
}

// ============================================================================
// CLI Arguments
// ============================================================================
let args = CommandLine.arguments
if args.count < 2 {
    fputs("Usage: flash_qtip_sparse <model.fqts> [--ctx 2048] [--tau 0.0] [--bench_tokens 128] [--verify_ids \"1,2,3\"] [--dump_logits out.bin]\n", stderr)
    exit(1)
}
let modelPath = args[1]
var maxCtx = 2048
var tau: Float = 0.0
var benchToks = 0
var benchT8Steps = 0
var verifyIds: [UInt32] = []
var dumpLogitsPath: String? = nil
var doProfile = false

var ai = 2
while ai < args.count {
    switch args[ai] {
    case "--ctx":          maxCtx = Int(args[ai + 1])!; ai += 2
    case "--tau":          tau = Float(args[ai + 1])!; ai += 2
    case "--bench_tokens": benchToks = Int(args[ai + 1])!; ai += 2
    case "--bench_t8":     benchT8Steps = Int(args[ai + 1])!; ai += 2
    case "--verify_ids":   verifyIds = args[ai + 1].split(separator: ",").map { UInt32($0.trimmingCharacters(in: .whitespaces))! }; ai += 2
    case "--dump_logits":  dumpLogitsPath = args[ai + 1]; ai += 2
    case "--profile":      doProfile = true; ai += 1
    default: ai += 1
    }
}

let tLoad0 = CFAbsoluteTimeGetCurrent()
guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }

// Page-aligned mmap of .fqts
let fd = open(modelPath, O_RDONLY)
guard fd >= 0 else { fatalError("Cannot open \(modelPath)") }
var stStat = stat(); fstat(fd, &stStat)
let fileSize = Int(stStat.st_size)
let rawMap = mmap(nil, fileSize, PROT_READ, MAP_PRIVATE, fd, 0)
guard rawMap != MAP_FAILED, let basePtr = rawMap else { fatalError("mmap failed") }

let magic = String(decoding: UnsafeRawBufferPointer(start: basePtr, count: 4), as: UTF8.self)
precondition(magic == "FQTS", "Invalid magic: \(magic)")
let hdrLen = Int(basePtr.load(fromByteOffset: 8, as: UInt32.self))
let hdrData = Data(bytesNoCopy: basePtr.advanced(by: 16), count: hdrLen, deallocator: .none)
let hdr = try JSONDecoder().decode(FQTSHeader.self, from: hdrData)
let dataStart = ((16 + hdrLen + 4095) / 4096) * 4096
let payloadSize = fileSize - dataStart
guard let wBuf = dev.makeBuffer(bytesNoCopy: basePtr.advanced(by: dataStart), length: payloadSize, options: .storageModeShared, deallocator: nil) else {
    fatalError("makeBuffer(bytesNoCopy:) failed")
}

let lib = try dev.makeLibrary(source: mslSource, options: nil)
func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func mkB(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }

let pEmb       = mkP("embed_lookup_i8")
let pNorm      = mkP("rmsnorm_f32")
let pAdd       = mkP("add_resid_f32")
let pFwhtIn    = mkP("fwht_sign_to_h")
let pFwhtOut   = mkP("fwht_inv_sign_add")
let pQ1_k4     = mkP("qtip_t1_k4")
let pQ1_k3     = mkP("qtip_t1_k3")
let pQA_k4     = mkP("qtip_amx_k4")
let pQA_k3     = mkP("qtip_amx_k3")
let pTeal      = mkP("silu_teal_compact")
let pDn1_k4    = mkP("qtip_down_t1_k4")
let pDn1_k3    = mkP("qtip_down_t1_k3")
let pDnA_k4    = mkP("qtip_down_amx_k4")
let pDnA_k3    = mkP("qtip_down_amx_k3")
let pRedDn     = mkP("reduce_split_down")
let pRopeKV    = mkP("qk_norm_rope_kv")
let pGQA       = mkP("gqa_attn_f16kv")
let pLM        = mkP("lm_head_i8_g32")
let pLM_amx    = mkP("lm_head_i8_g32_amx")

let nL = hdr.n_layers, d = hdr.d, inter = hdr.inter, nH = hdr.n_heads, nKV = hdr.n_kv, hd = hdr.head_dim, V = hdr.vocab_size
let qOut = nH * hd, kvOut = nKV * hd
let maxT = 8
let splitN = 8

let tokBuf     = mkB(maxT * 4)
let xBuf       = mkB(maxT * d * 4)
let normBuf    = mkB(maxT * d * 4)
let rotHalfBuf = mkB(maxT * max(d, qOut) * 2)
let qBuf       = mkB(maxT * qOut * 4)
let kBuf       = mkB(maxT * kvOut * 4)
let vBuf       = mkB(maxT * kvOut * 4)
let oBuf       = mkB(maxT * qOut * 4)
let yBuf       = mkB(maxT * d * 4)
let gateRawBuf = mkB(maxT * inter * 4)
let gateActBuf = mkB(maxT * inter * 4)
let actMetaBuf = mkB(64)
let actChBuf   = mkB(inter * 4)
let partDnBuf  = mkB(splitN * maxT * d * 4)
let logitsBuf  = mkB(maxT * V * 4)
let dummyBuf   = mkB(64)

let kvBytesPerLayer = maxCtx * nKV * hd * 2
let kvK = (0..<nL).map { _ in mkB(kvBytesPerLayer) }
let kvV = (0..<nL).map { _ in mkB(kvBytesPerLayer) }

let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
print(String(format: "FlashQTIP-Sparse v1.1 | %@ | GPU: %@ | %.1f MB mmap in %.1f ms",
             hdr.model_id, dev.name, Double(fileSize)/(1024*1024), loadMs))
print(String(format: "  Arch: L=%d d=%d inter=%d H=%d KV=%d hd=%d V=%d | Attn=%.1fb/w MLP=%.1fb/w | tau=%.3f",
             nL, d, inter, nH, nKV, hd, V, Double(hdr.attn_kbits)*0.5, Double(hdr.mlp_kbits)*0.5, tau))

func encQtipProj(_ enc: MTLComputeCommandEncoder, _ T: Int, _ M: Int, _ K: Int, _ kbits: Int,
                 _ wOff: Int, _ sOff: Int, _ outBuf: MTLBuffer, _ useAct: Bool, _ fuseGate: Bool) {
    var qp = QtipP(M: UInt32(M), K: UInt32(K), T: UInt32(T), useAct: useAct ? 1 : 0,
                   splitN: UInt32(splitN), d: UInt32(d), inter: UInt32(inter), fuseGate: fuseGate ? 1 : 0)
    if T == 1 {
        enc.setComputePipelineState(kbits == 4 ? pQ1_k4 : pQ1_k3)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: wOff, index: 1)
        enc.setBuffer(wBuf, offset: sOff, index: 2)
        enc.setBuffer(actMetaBuf, offset: 0, index: 3)
        enc.setBuffer(actChBuf, offset: 0, index: 4)
        enc.setBuffer(outBuf, offset: 0, index: 5)
        enc.setBytes(&qp, length: MemoryLayout<QtipP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (M + 15) / 16, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
        enc.setComputePipelineState(kbits == 4 ? pQA_k4 : pQA_k3)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: wOff, index: 1)
        enc.setBuffer(wBuf, offset: sOff, index: 2)
        enc.setBuffer(actMetaBuf, offset: 0, index: 3)
        enc.setBuffer(actChBuf, offset: 0, index: 4)
        enc.setBuffer(outBuf, offset: 0, index: 5)
        enc.setBytes(&qp, length: MemoryLayout<QtipP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

func forwardBatch(_ toks: [UInt32], pos0: Int, curTau: Float, runLM: Bool = true) -> (gpuMs: Double, avgActPct: Double) {
    let T = toks.count
    precondition(T >= 1 && T <= maxT)
    let tp = tokBuf.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<T { tp[i] = toks[i] }
    let am = actMetaBuf.contents().assumingMemoryBound(to: UInt32.self)
    am[0] = 0; am[1] = 0

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    // 1. Embedding lookup
    var ep = EmbP(T: UInt32(T), d: UInt32(d), V: UInt32(V), pad: 0)
    enc.setComputePipelineState(pEmb)
    enc.setBuffer(tokBuf, offset: 0, index: 0)
    enc.setBuffer(wBuf, offset: hdr.global.embed_q, index: 1)
    enc.setBuffer(wBuf, offset: hdr.global.embed_s, index: 2)
    enc.setBuffer(xBuf, offset: 0, index: 3)
    enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 4)
    enc.dispatchThreads(MTLSize(width: d, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

    var np = NormP(T: UInt32(T), d: UInt32(d), eps: hdr.rms_eps, pad: 0)
    var fpD = FwhtP(T: UInt32(T), N: UInt32(d), invSqrtN: 1.0 / sqrt(Float(d)), pad: 0)
    var fpQ = FwhtP(T: UInt32(T), N: UInt32(qOut), invSqrtN: 1.0 / sqrt(Float(qOut)), pad: 0)
    var rp = RopeP(T: UInt32(T), pos0: UInt32(pos0), nH: UInt32(nH), nKV: UInt32(nKV), hd: UInt32(hd),
                   hasNorm: hdr.has_qk_norm ? 1 : 0, hasBias: hdr.has_qkv_bias ? 1 : 0,
                   eps: hdr.rms_eps, theta: hdr.rope_theta, maxCtx: UInt32(maxCtx), pad0: 0, pad1: 0)
    var ap = AttnP(T: UInt32(T), pos0: UInt32(pos0), nH: UInt32(nH), nKV: UInt32(nKV), hd: UInt32(hd),
                   maxCtx: UInt32(maxCtx), scale: 1.0 / sqrt(Float(hd)), pad: 0)
    var addP = EmbP(T: UInt32(T * d), d: 0, V: 0, pad: 0)

    for l in 0..<nL {
        let lm = hdr.layers[l]

        // --- Attention Sub-block ---
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.in_norm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pFwhtIn)
        enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.s_attn_in, index: 1)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 2); enc.setBytes(&fpD, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encQtipProj(enc, T, qOut,  d, hdr.attn_kbits, lm.wq_w, lm.wq_s, qBuf, false, false)
        encQtipProj(enc, T, kvOut, d, hdr.attn_kbits, lm.wk_w, lm.wk_s, kBuf, false, false)
        encQtipProj(enc, T, kvOut, d, hdr.attn_kbits, lm.wv_w, lm.wv_s, vBuf, false, false)

        enc.setComputePipelineState(pRopeKV)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1); enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(hdr.has_qk_norm ? wBuf : dummyBuf, offset: lm.q_norm ?? 0, index: 3)
        enc.setBuffer(hdr.has_qk_norm ? wBuf : dummyBuf, offset: lm.k_norm ?? 0, index: 4)
        enc.setBuffer(hdr.has_qkv_bias ? wBuf : dummyBuf, offset: lm.bq ?? 0, index: 5)
        enc.setBuffer(hdr.has_qkv_bias ? wBuf : dummyBuf, offset: lm.bk ?? 0, index: 6)
        enc.setBuffer(hdr.has_qkv_bias ? wBuf : dummyBuf, offset: lm.bv ?? 0, index: 7)
        enc.setBuffer(kvK[l], offset: 0, index: 8); enc.setBuffer(kvV[l], offset: 0, index: 9)
        enc.setBytes(&rp, length: MemoryLayout<RopeP>.stride, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: nH + nKV, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        enc.setComputePipelineState(pGQA)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kvK[l], offset: 0, index: 1); enc.setBuffer(kvV[l], offset: 0, index: 2)
        enc.setBuffer(oBuf, offset: 0, index: 3); enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        enc.setComputePipelineState(pFwhtIn)
        enc.setBuffer(oBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.s_o_in, index: 1)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 2); enc.setBytes(&fpQ, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encQtipProj(enc, T, d, qOut, hdr.attn_kbits, lm.wo_w, lm.wo_s, yBuf, false, false)

        enc.setComputePipelineState(pAdd)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1)
        enc.setBytes(&addP, length: MemoryLayout<EmbP>.stride, index: 2)
        enc.dispatchThreads(MTLSize(width: T * d, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // --- Sparse SwiGLU MLP Sub-block ---
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.post_norm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pFwhtIn)
        enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.s_mlp_in, index: 1)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 2); enc.setBytes(&fpD, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 1) Gate projection (full)
        encQtipProj(enc, T, inter, d, hdr.mlp_kbits, lm.wgate_w, lm.wgate_s, gateRawBuf, false, false)

        // 2) Weighted TEAL SiLU + GPU Dynamic Neuron Compaction (keep L0, L1, L_{nL-1} dense when tau > 0)
        let isEdge = (l < 2 || l == nL - 1)
        var tpP = TealP(T: UInt32(T), inter: UInt32(inter), tau: curTau, forceDense: (isEdge || curTau <= 0.0) ? 1 : 0)
        enc.setComputePipelineState(pTeal)
        enc.setBuffer(gateRawBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.ch_imp, index: 1)
        enc.setBuffer(actMetaBuf, offset: 0, index: 2); enc.setBuffer(actChBuf, offset: 0, index: 3)
        enc.setBuffer(gateActBuf, offset: 0, index: 4); enc.setBytes(&tpP, length: MemoryLayout<TealP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 3) Sparse W_up (reads ONLY active neurons, multiplies in-place into gateActBuf!)
        encQtipProj(enc, T, inter, d, hdr.mlp_kbits, lm.wup_w, lm.wup_s, gateActBuf, true, true)

        // 4) Neuron-Contiguous Sparse W_down^T (output-axis RHT) -> Split Reduce -> Inverse FWHT + Resid Add
        var dp = QtipP(M: UInt32(d), K: UInt32(inter), T: UInt32(T), useAct: 1,
                       splitN: UInt32(splitN), d: UInt32(d), inter: UInt32(inter), fuseGate: 0)
        if T == 1 {
            enc.setComputePipelineState(hdr.mlp_kbits == 4 ? pDn1_k4 : pDn1_k3)
        } else {
            enc.setComputePipelineState(hdr.mlp_kbits == 4 ? pDnA_k4 : pDnA_k3)
        }
        enc.setBuffer(gateActBuf, offset: 0, index: 0); enc.setBuffer(actMetaBuf, offset: 0, index: 1)
        enc.setBuffer(actChBuf, offset: 0, index: 2); enc.setBuffer(wBuf, offset: lm.wdownT_w, index: 3)
        enc.setBuffer(wBuf, offset: lm.wdownT_s, index: 4); enc.setBuffer(partDnBuf, offset: 0, index: 5)
        enc.setBytes(&dp, length: MemoryLayout<QtipP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: d / 64, height: splitN, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pRedDn)
        enc.setBuffer(partDnBuf, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1)
        enc.setBytes(&dp, length: MemoryLayout<QtipP>.stride, index: 2)
        enc.dispatchThreads(MTLSize(width: d, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pFwhtOut)
        enc.setBuffer(yBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.s_down_out, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2); enc.setBytes(&fpD, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    if runLM {
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: hdr.global.final_norm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let lmQOff = hdr.tie_word_embeddings ? hdr.global.embed_q : hdr.global.lm_q!
        let lmSOff = hdr.tie_word_embeddings ? hdr.global.embed_s : hdr.global.lm_s!
        if T == 1 {
            enc.setComputePipelineState(pLM)
            enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lmQOff, index: 1)
            enc.setBuffer(wBuf, offset: lmSOff, index: 2); enc.setBuffer(logitsBuf, offset: 0, index: 3)
            enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (V + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pLM_amx)
            enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lmQOff, index: 1)
            enc.setBuffer(wBuf, offset: lmSOff, index: 2); enc.setBuffer(logitsBuf, offset: 0, index: 3)
            enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (V + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()

    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    let avgAct = Double(am[1]) / Double(nL * inter) * 100.0
    return (ms, avgAct)
}

func top5Logits(_ rowOffset: Int = 0) -> [(Int, Float)] {
    let p = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: rowOffset * V)
    var best = [(Int, Float)](repeating: (-1, -1e30), count: 5)
    for i in 0..<V {
        let v = p[i]
        if v > best[4].1 {
            best[4] = (i, v)
            var j = 4
            while j > 0 && best[j].1 > best[j - 1].1 { best.swapAt(j, j - 1); j -= 1 }
        }
    }
    return best
}

// 1) Parity Verification Mode (--verify_ids)
if !verifyIds.isEmpty {
    var pos = 0
    while pos < verifyIds.count {
        let end = min(pos + 1, verifyIds.count)
        let isLast = (end == verifyIds.count)
        _ = forwardBatch([verifyIds[pos]], pos0: pos, curTau: tau, runLM: isLast)
        pos = end
    }
    let t1Logits = Array(UnsafeBufferPointer(start: logitsBuf.contents().assumingMemoryBound(to: Float.self), count: V))
    let t1Top5 = top5Logits(0).map { $0.0 }
    print("  [Parity T=1]  Top-5 = \(t1Top5)")

    // Also run batched T=8 verification on the same sequence to verify T=1 vs T=8 AMX parity!
    var pos8 = 0
    var lastT = 1
    while pos8 < verifyIds.count {
        let chunk = Array(verifyIds[pos8..<min(pos8 + 8, verifyIds.count)])
        lastT = chunk.count
        let isLast = (pos8 + chunk.count == verifyIds.count)
        _ = forwardBatch(chunk, pos0: pos8, curTau: tau, runLM: isLast)
        pos8 += chunk.count
    }
    let t8Ptr = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: (lastT - 1) * V)
    var dot: Double = 0, n1: Double = 0, n2: Double = 0, maxD: Float = 0
    for i in 0..<V {
        let a = t1Logits[i], b = t8Ptr[i]
        dot += Double(a) * Double(b); n1 += Double(a) * Double(a); n2 += Double(b) * Double(b)
        maxD = max(maxD, abs(a - b))
    }
    let cos18 = dot / (sqrt(n1) * sqrt(n2) + 1e-12)
    let t8Top5 = top5Logits(lastT - 1).map { $0.0 }
    print(String(format: "  [Parity T=8]  Top-5 = %@ | T=1 vs T=8 cos = %.6f | MaxDiff = %.4f", "\(t8Top5)", cos18, maxD))

    if let dp = dumpLogitsPath {
        try Data(bytes: t1Logits, count: V * 4).write(to: URL(fileURLWithPath: dp))
    }
}

// 2) T=1 Decode Benchmark (--bench_tokens)
if benchToks > 0 {
    // Warmup
    for i in 0..<4 { _ = forwardBatch([UInt32(100 + i)], pos0: i, curTau: tau, runLM: true) }
    var gpuSum = 0.0, actSum = 0.0
    var tok: UInt32 = 128
    let wall0 = CFAbsoluteTimeGetCurrent()
    for i in 0..<benchToks {
        let (ms, act) = forwardBatch([tok], pos0: 4 + i, curTau: tau, runLM: true)
        gpuSum += ms; actSum += act
        tok = UInt32(top5Logits(0)[0].0)
    }
    let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1000.0
    print(String(format: "  [Bench T=1 | tau=%.2f] %d tok | Avg Active=%5.1f%% | Wall: %6.1f tok/s (%.2f ms/tok) | GPU: %6.1f tok/s (%.2f ms/tok)",
                 tau, benchToks, actSum/Double(benchToks), Double(benchToks)*1000.0/wallMs, wallMs/Double(benchToks),
                 Double(benchToks)*1000.0/gpuSum, gpuSum/Double(benchToks)))
}

// 3) T=8 Speculative Verify Benchmark (--bench_t8)
if benchT8Steps > 0 {
    let dummy8: [UInt32] = [120, 450, 892, 1300, 2104, 3310, 4501, 5120]
    _ = forwardBatch(dummy8, pos0: 0, curTau: tau, runLM: true)
    _ = forwardBatch(dummy8, pos0: 8, curTau: tau, runLM: true)
    var gpuSum = 0.0, actSum = 0.0
    let wall0 = CFAbsoluteTimeGetCurrent()
    for s in 0..<benchT8Steps {
        let (ms, act) = forwardBatch(dummy8, pos0: 16 + s * 8, curTau: tau, runLM: true)
        gpuSum += ms; actSum += act
    }
    let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1000.0
    let msStep = gpuSum / Double(benchT8Steps)
    let wStep  = wallMs / Double(benchT8Steps)
    print(String(format: "  [Bench T=8 | tau=%.2f] %d steps | Avg Active=%5.1f%% | Step: %.2f ms wall (%.2f ms GPU) | Raw8: %5.1f t/s | Spec(4t/step): %5.1f t/s",
                 tau, benchT8Steps, actSum/Double(benchT8Steps), wStep, msStep, 8000.0/wStep, 4000.0/wStep))
}


// 4) Trunk vs LM Head Profile (--profile)
if doProfile {
    let dummy8: [UInt32] = [120, 450, 892, 1300, 2104, 3310, 4501, 5120]
    _ = forwardBatch([120], pos0: 0, curTau: tau, runLM: true)
    _ = forwardBatch(dummy8, pos0: 0, curTau: tau, runLM: true)
    var t1Full = 0.0, t1Trunk = 0.0, t8Full = 0.0, t8Trunk = 0.0
    for r in 0..<12 {
        t1Full  += forwardBatch([120], pos0: 16 + r, curTau: tau, runLM: true).gpuMs
        t1Trunk += forwardBatch([120], pos0: 16 + r, curTau: tau, runLM: false).gpuMs
        t8Full  += forwardBatch(dummy8, pos0: 32 + r*8, curTau: tau, runLM: true).gpuMs
        t8Trunk += forwardBatch(dummy8, pos0: 32 + r*8, curTau: tau, runLM: false).gpuMs
    }
    t1Full /= 12; t1Trunk /= 12; t8Full /= 12; t8Trunk /= 12
    print(String(format: "  [Profile tau=%.2f] T=1: Trunk %.2f ms + LM %.2f ms = %.2f ms (%.1f t/s | Trunk-only %.1f t/s)",
                 tau, t1Trunk, t1Full - t1Trunk, t1Full, 1000.0/t1Full, 1000.0/t1Trunk))
    print(String(format: "  [Profile tau=%.2f] T=8: Trunk %.2f ms + LM %.2f ms = %.2f ms (Raw8 %.1f t/s | Spec4 %.1f t/s)",
                 tau, t8Trunk, t8Full - t8Trunk, t8Full, 8000.0/t8Full, 4000.0/t8Full))
}
