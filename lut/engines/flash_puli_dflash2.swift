import Foundation
import Metal
import Accelerate

// ============================================================================
// FlashPuli v3.0 + Native Metal DFlash-2 (INT8-KV 32K + 64x8 LM + Fused KV/Rot) Speculative Engine
// Target : Loyal-Puli-1.5-30B (Tile-Major 2-bit as_type<half4> + 2x2 AMX)
// Drafter: Muse-Glimmer-1.5 DFlash-2 (Tile-Major 4-bit AMX + Dynamic Causal Conv + CandidateSelector)
// ============================================================================

let mslSource = """
#include <metal_stdlib>
using namespace metal;

struct NormP     { uint d; uint T; float eps; uint has_w; };
struct RotP      { uint K; uint T; uint n_proj; uint pad; };
struct EmbP      { uint d; uint T; uint pad0; uint pad1; };
struct TernP     { uint M; uint K; uint T; uint pad; };
struct Q4P       { uint M; uint K; uint T; uint pad; };
struct QkP       { uint nH; uint nKv; uint hd; uint startPos; float ropeTheta; float eps; float qkScale; uint kvCap; uint isSwa; uint T; };
struct AttnP     { uint nH; uint nKv; uint hd; uint startPos; float scale; uint kvCap; uint isSwa; uint swaWin; uint T; uint pad; };
struct GateP     { uint N; uint pad0; uint pad1; uint pad2; };
struct PostNormP { uint d; uint T; float eps; uint pad; };

// DFlash-2 specific structs
struct TapP      { uint d; uint T; uint tapIdx; uint nTaps; uint dstRow; uint pad; };
struct ConvP     { uint d; uint L; uint isFinish; uint addRes; };
struct DfQkP     { uint nH; uint nKv; uint hd; uint startPos; float ropeTheta; float eps; uint kvCap; uint T; uint isCtx; uint pad; };
struct DfAttnP   { uint nH; uint nKv; uint hd; uint totalCtx; uint L; float scale; uint kvCap; uint swaWin; };
struct TopKP     { uint V; uint rows; uint pad0; uint pad1; };

// ============================================================================
// Shared Target + Drafter Kernels
// ============================================================================

kernel void embed_3bit_raw(
    device const uchar*  emb_q [[buffer(0)]],
    device const half*   emb_s [[buffer(1)]],
    device const uint*   ids   [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant EmbP&       p     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x, t = gid.y;
    if (j >= p.d || t >= p.T) return;
    uint tok = ids[t];
    uint g8 = j >> 3, sub = j & 7u, g64 = j >> 6;
    uint64_t row_q = uint64_t(tok) * (p.d * 3u / 8u) + g8 * 3u;
    uint y = uint(emb_q[row_q]) | (uint(emb_q[row_q + 1u]) << 8) | (uint(emb_q[row_q + 2u]) << 16);
    float a = float((y >> (3u * sub)) & 7u) - 3.5f;
    float sc = float(emb_s[uint64_t(tok) * (p.d >> 6) + g64]);
    out[uint64_t(t) * p.d + j] = a * sc;
}

kernel void rot512_post_f32(
    device const float* x   [[buffer(0)]],
    device const float* d_v [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant RotP&      p   [[buffer(3)]],
    uint i   [[thread_position_in_threadgroup]],
    uint blk [[threadgroup_position_in_grid]]
) {
    uint nb = p.K / 512u, tok = blk / nb, b = blk % nb;
    if (tok >= p.T) return;
    threadgroup float z[512];
    float v[8];
    device const float* px = x + uint64_t(tok) * p.K + b * 512u;
    device const float* pd = d_v + b * 512u;
    #define R8 for (uint h = 4u; h; h >>= 1u) for (uint k = 0u; k < 8u; ++k) if (!(k & h)) { float a = v[k], c = v[k+h]; v[k] = a + c; v[k+h] = a - c; }
    for (uint k = 0u; k < 8u; ++k) v[k] = px[i + 64u * k];
    R8
    for (uint k = 0u; k < 8u; ++k) z[i + 64u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint o = (i >> 3) * 64u + (i & 7u);
    for (uint k = 0u; k < 8u; ++k) v[k] = z[o + 8u * k];
    R8
    for (uint k = 0u; k < 8u; ++k) z[o + 8u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 8u; ++k) v[k] = z[i * 8u + k];
    R8
    device float* po = out + uint64_t(tok) * p.K + b * 512u;
    for (uint k = 0u; k < 8u; ++k) {
        uint j = i * 8u + k;
        po[j] = (v[k] * 0.044194173824159216f) * pd[j];
    }
    #undef R8
}

kernel void fused_gate_rot512(
    device const float* ga  [[buffer(0)]],
    device const float* gb  [[buffer(1)]],
    device const float* d0  [[buffer(2)]],
    device half*        po  [[buffer(3)]],
    constant RotP&      p   [[buffer(4)]],
    uint2 i2   [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint i = i2.x, blk = tgid.x;
    uint nb = p.K / 512u, tok = blk / nb, b = blk % nb;
    if (tok >= p.T) return;
    threadgroup float z[512];
    float v[8];
    uint64_t base = uint64_t(tok) * p.K + b * 512u;
    device const float* pa = ga + base;
    device const float* pb = gb + base;
    device const float* pd = d0 + b * 512u;
    #define R8 for (uint h = 4u; h; h >>= 1u) for (uint k = 0u; k < 8u; ++k) if (!(k & h)) { float a = v[k], c = v[k+h]; v[k] = a + c; v[k+h] = a - c; }
    if (p.pad == 0u) {
        for (uint k = 0u; k < 8u; ++k) {
            uint idx = i + 64u * k;
            v[k] = (pa[idx] / (1.0f + exp(-pb[idx]))) * pd[idx];
        }
    } else {
        for (uint k = 0u; k < 8u; ++k) {
            uint idx = i + 64u * k;
            float gv = pa[idx];
            v[k] = ((gv / (1.0f + exp(-gv))) * pb[idx]) * pd[idx];
        }
    }
    R8
    for (uint k = 0u; k < 8u; ++k) z[i + 64u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint o = (i >> 3) * 64u + (i & 7u);
    for (uint k = 0u; k < 8u; ++k) v[k] = z[o + 8u * k];
    R8
    for (uint k = 0u; k < 8u; ++k) z[o + 8u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 8u; ++k) v[k] = z[i * 8u + k];
    R8
    device half* dst = po + base;
    for (uint k = 0u; k < 8u; ++k) dst[i * 8u + k] = half(v[k] * 0.044194173824159216f);
    #undef R8
}

kernel void rot512_pre_multi(
    device const float* x    [[buffer(0)]],
    device const float* d0   [[buffer(1)]],
    device const float* d1   [[buffer(2)]],
    device const float* d2   [[buffer(3)]],
    device const float* d3   [[buffer(4)]],
    device half*        out0 [[buffer(5)]],
    device half*        out1 [[buffer(6)]],
    device half*        out2 [[buffer(7)]],
    device half*        out3 [[buffer(8)]],
    constant RotP&      p    [[buffer(9)]],
    uint2 i2   [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint i = i2.x, blk = tgid.x, proj = tgid.y;
    uint nb = p.K / 512u, tok = blk / nb, b = blk % nb;
    if (tok >= p.T || proj >= p.n_proj) return;
    device const float* pd = (proj == 0u) ? d0 : (proj == 1u) ? d1 : (proj == 2u) ? d2 : d3;
    device half*        po = (proj == 0u) ? out0 : (proj == 1u) ? out1 : (proj == 2u) ? out2 : out3;
    threadgroup float z[512];
    float v[8];
    device const float* px = x + uint64_t(tok) * p.K + b * 512u;
    pd += b * 512u;
    #define R8 for (uint h = 4u; h; h >>= 1u) for (uint k = 0u; k < 8u; ++k) if (!(k & h)) { float a = v[k], c = v[k+h]; v[k] = a + c; v[k+h] = a - c; }
    for (uint k = 0u; k < 8u; ++k) v[k] = px[i + 64u * k] * pd[i + 64u * k];
    R8
    for (uint k = 0u; k < 8u; ++k) z[i + 64u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint o = (i >> 3) * 64u + (i & 7u);
    for (uint k = 0u; k < 8u; ++k) v[k] = z[o + 8u * k];
    R8
    for (uint k = 0u; k < 8u; ++k) z[o + 8u * k] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 8u; ++k) v[k] = z[i * 8u + k];
    R8
    device half* dst = po + uint64_t(tok) * p.K + b * 512u;
    for (uint k = 0u; k < 8u; ++k) dst[i * 8u + k] = half(v[k] * 0.044194173824159216f);
    #undef R8
}

kernel void rms_norm_f32(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant NormP&     p   [[buffer(3)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.T) return;
    device const float* xt = x + uint64_t(t) * p.d;
    device float* ot = out + uint64_t(t) * p.d;
    float ss = 0.0f;
    for (uint j = tid; j < p.d; j += 256u) { float v = xt[j]; ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
    float inv = rsqrt(tot / float(p.d) + p.eps);
    if (p.has_w != 0u) {
        for (uint j = tid; j < p.d; j += 256u) ot[j] = xt[j] * inv * w[j];
    } else {
        for (uint j = tid; j < p.d; j += 256u) ot[j] = xt[j] * inv;
    }
}

kernel void post_rms_add_f32(
    device const float* y   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float*       x   [[buffer(2)]],
    constant PostNormP& p   [[buffer(3)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.T) return;
    device const float* yt = y + uint64_t(t) * p.d;
    device float* xt = x + uint64_t(t) * p.d;
    float ss = 0.0f;
    for (uint j = tid; j < p.d; j += 256u) { float v = yt[j]; ss += v * v; }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
    float inv = rsqrt(tot / float(p.d) + p.eps);
    for (uint j = tid; j < p.d; j += 256u) xt[j] += yt[j] * inv * w[j];
}

kernel void copy_tap_f32(
    device const float* x    [[buffer(0)]],
    device float*       taps [[buffer(1)]],
    constant TapP&      p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x, t = gid.y;
    if (j >= p.d || t >= p.T) return;
    taps[uint64_t(p.dstRow + t) * (p.nTaps * p.d) + uint64_t(p.tapIdx) * p.d + j] = x[uint64_t(t) * p.d + j];
}

// ============================================================================
// Target Puli-1.5 Tile-Major 2-Bit Ternary + 4-Bit Kernels
// ============================================================================

kernel void t2_tm_w1_u2(
    device const half4*  x4    [[buffer(0)]],
    device const uint*   q_tm  [[buffer(1)]],
    device const uint*   gs_tm [[buffer(2)]],
    device const float*  rv    [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant TernP&      p     [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    constexpr half G[4] = {0.31h, 0.43h, 0.56h, 0.74h};
    constexpr uint2 M2 = uint2(0xC000C000u);
    uint m_tile = tgid, m0 = m_tile * 32u;
    if (m0 >= p.M) return;
    uint ng = p.K >> 6, nb = p.K >> 7;
    uint rl = tid >> 2, chunk = tid & 3u;
    device const uint* qb = q_tm  + uint64_t(m_tile) * ng * 128u;
    device const uint* gb = gs_tm + uint64_t(m_tile) * nb * 32u;

    float acc = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint m = gb[b * 32u + rl];
        half sc = as_type<half>(ushort(m >> 16));
        uint g0 = b * 2u;
        {
            uint w = qb[g0 * 128u + tid];
            half f = G[(m >> (chunk * 2u)) & 3u] * sc;
            uint xo = g0 * 16u + chunk * 4u;
            acc += float((dot(as_type<half4>(uint2(w, w<<2)&M2), x4[xo]) +
                          dot(as_type<half4>(uint2(w<<4, w<<6)&M2), x4[xo+1u]) +
                          dot(as_type<half4>(uint2(w<<8, w<<10)&M2), x4[xo+2u]) +
                          dot(as_type<half4>(uint2(w<<12, w<<14)&M2), x4[xo+3u])) * f);
        }
        {
            uint w = qb[(g0 + 1u) * 128u + tid];
            half f = G[(m >> ((4u + chunk) * 2u)) & 3u] * sc;
            uint xo = (g0 + 1u) * 16u + chunk * 4u;
            acc += float((dot(as_type<half4>(uint2(w, w<<2)&M2), x4[xo]) +
                          dot(as_type<half4>(uint2(w<<4, w<<6)&M2), x4[xo+1u]) +
                          dot(as_type<half4>(uint2(w<<8, w<<10)&M2), x4[xo+2u]) +
                          dot(as_type<half4>(uint2(w<<12, w<<14)&M2), x4[xo+3u])) * f);
        }
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (chunk == 0u && m0 + rl < p.M) out[m0 + rl] = acc * rv[m0 + rl];
}

kernel void t2_amx_64x8_tm2(
    device const half4*  x4    [[buffer(0)]],
    device const uint*   q_tm  [[buffer(1)]],
    device const uint*   gs_tm [[buffer(2)]],
    device const float*  rv    [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant TernP&      p     [[buffer(5)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr half G[4] = {0.31h, 0.43h, 0.56h, 0.74h};
    constexpr uint2 M2 = uint2(0xC000C000u);
    uint m_tile0 = tgid * 2u, m0 = m_tile0 * 32u;
    if (m0 >= p.M) return;
    uint nt = p.T, k4 = p.K >> 2, ng = p.K >> 6, nb = p.K >> 7;
    threadgroup half W_sh[64 * 64], X_sh[8 * 64];
    threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh, *X_sh4 = (threadgroup half4*)X_sh;
    device const uint* qb0 = q_tm + uint64_t(m_tile0)*ng*128u, *qb1 = q_tm + uint64_t(m_tile0+1u)*ng*128u;
    device const uint* gb0 = gs_tm + uint64_t(m_tile0)*nb*32u, *gb1 = gs_tm + uint64_t(m_tile0+1u)*nb*32u;
    simdgroup_float8x8 a0(0.0f), a1(0.0f);
    uint rl = tid >> 2, chunk = tid & 3u;
    uint wd0 = rl * 16u + chunk * 4u, wd1 = (rl + 32u) * 16u + chunk * 4u;
    uint ti = tid >> 4, xv = tid & 15u;
    for (uint b = 0u; b < nb; ++b) {
        uint m0v = gb0[b * 32u + rl], m1v = gb1[b * 32u + rl];
        half sc0 = as_type<half>(ushort(m0v >> 16)), sc1 = as_type<half>(ushort(m1v >> 16));
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint g = b * 2u + sub;
            X_sh4[tid] = (ti < nt) ? x4[uint64_t(ti) * k4 + g * 16u + xv] : half4(0.0h);
            uint gsh = (sub * 4u + chunk) * 2u;
            uint w0 = qb0[g * 128u + tid];
            half f0 = G[(m0v >> gsh) & 3u] * sc0;
            W_sh4[wd0+0u] = as_type<half4>(uint2(w0, w0<<2)&M2)*f0; W_sh4[wd0+1u] = as_type<half4>(uint2(w0<<4, w0<<6)&M2)*f0;
            W_sh4[wd0+2u] = as_type<half4>(uint2(w0<<8, w0<<10)&M2)*f0; W_sh4[wd0+3u] = as_type<half4>(uint2(w0<<12, w0<<14)&M2)*f0;
            uint w1 = qb1[g * 128u + tid];
            half f1 = G[(m1v >> gsh) & 3u] * sc1;
            W_sh4[wd1+0u] = as_type<half4>(uint2(w1, w1<<2)&M2)*f1; W_sh4[wd1+1u] = as_type<half4>(uint2(w1<<4, w1<<6)&M2)*f1;
            W_sh4[wd1+2u] = as_type<half4>(uint2(w1<<8, w1<<10)&M2)*f1; W_sh4[wd1+3u] = as_type<half4>(uint2(w1<<12, w1<<14)&M2)*f1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 mw0, mw1, mx0;
            threadgroup const half* wp0 = W_sh + (sg_id * 16u) * 64u, *wp1 = wp0 + 8u * 64u;
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw0, wp0+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mw1, wp1+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a0, mw0, mx0, a0);
                simdgroup_multiply_accumulate(a1, mw1, mx0, a1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float* os = out_sh + sg_id * 64u;
    simdgroup_store(a0, os, 8u, ulong2(0,0), false); simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+(idx>>3), t = idx&7u; if (r<p.M && t<nt) out[uint64_t(t)*p.M+r]=os[idx]*rv[r]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(a1, os, 8u, ulong2(0,0), false); simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+8u+(idx>>3), t = idx&7u; if (r<p.M && t<nt) out[uint64_t(t)*p.M+r]=os[idx]*rv[r]; }
}

kernel void t2_amx_64x64_tm2(
    device const half4*  x4    [[buffer(0)]],
    device const uint*   q_tm  [[buffer(1)]],
    device const uint*   gs_tm [[buffer(2)]],
    device const float*  rv    [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant TernP&      p     [[buffer(5)]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr half G[4] = {0.31h, 0.43h, 0.56h, 0.74h};
    constexpr uint2 M2 = uint2(0xC000C000u);
    uint tid = tid2.x, m_tile0 = tgid.x * 2u;
    uint m0 = m_tile0 * 32u, t0 = tgid.y * 64u;
    if (m0 >= p.M || t0 >= p.T) return;
    uint nt = min(64u, p.T - t0);
    uint k4 = p.K >> 2, ng = p.K >> 6, nb = p.K >> 7;

    // 16 KB total SRAM: W_raw doubles as out_sh after the K-loop
    threadgroup float W_raw[32 * 64]; // 8 KB (aligned for float* & half*)
    threadgroup half  X_sh[64 * 64];  // 8 KB
    threadgroup half*  W_sh  = (threadgroup half*)W_raw;
    threadgroup half4* W_sh4 = (threadgroup half4*)W_raw;
    threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    device const half4* xbase = x4 + uint64_t(t0) * k4;

    uint tile_sel = tid >> 7, ltid = tid & 127u;
    uint rl = ltid >> 2, chunk = ltid & 3u;
    device const uint* qb = q_tm  + uint64_t(m_tile0 + tile_sel) * ng * 128u;
    device const uint* gb = gs_tm + uint64_t(m_tile0 + tile_sel) * nb * 32u;
    uint wd = (tile_sel * 32u + rl) * 16u + chunk * 4u;

    uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 a00(0.0f), a01(0.0f), a02(0.0f), a03(0.0f);
    simdgroup_float8x8 a10(0.0f), a11(0.0f), a12(0.0f), a13(0.0f);

    for (uint b = 0u; b < nb; ++b) {
        uint mv = gb[b * 32u + rl];
        half sc = as_type<half>(ushort(mv >> 16));
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint g = b * 2u + sub;
            uint x_blk = g * 16u;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                uint idx = tid + s * 256u;
                uint ti = idx >> 4, v = idx & 15u;
                X_sh4[idx] = (ti < nt) ? xbase[uint64_t(ti) * k4 + x_blk + v] : half4(0.0h);
            }
            uint gsh = (sub * 4u + chunk) * 2u;
            uint w = qb[g * 128u + ltid];
            half f = G[(mv >> gsh) & 3u] * sc;
            W_sh4[wd+0u] = as_type<half4>(uint2(w, w<<2)&M2)*f;
            W_sh4[wd+1u] = as_type<half4>(uint2(w<<4, w<<6)&M2)*f;
            W_sh4[wd+2u] = as_type<half4>(uint2(w<<8, w<<10)&M2)*f;
            W_sh4[wd+3u] = as_type<half4>(uint2(w<<12, w<<14)&M2)*f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_n * 32u < nt) {
                simdgroup_half8x8 mw0, mw1, mx0, mx1, mx2, mx3;
                threadgroup const half* wp0 = W_sh + (sg_m * 16u) * 64u;
                threadgroup const half* wp1 = wp0 + 8u * 64u;
                threadgroup const half* xp0 = X_sh + (sg_n * 32u) * 64u;
                #pragma unroll
                for (uint ks = 0u; ks < 64u; ks += 8u) {
                    simdgroup_load(mw0, wp0 + ks, 64u, ulong2(0,0), false);
                    simdgroup_load(mw1, wp1 + ks, 64u, ulong2(0,0), false);
                    simdgroup_load(mx0, xp0 +  0u*64u + ks, 64u, ulong2(0,0), true);
                    simdgroup_load(mx1, xp0 +  8u*64u + ks, 64u, ulong2(0,0), true);
                    simdgroup_load(mx2, xp0 + 16u*64u + ks, 64u, ulong2(0,0), true);
                    simdgroup_load(mx3, xp0 + 24u*64u + ks, 64u, ulong2(0,0), true);
                    simdgroup_multiply_accumulate(a00, mw0, mx0, a00);
                    simdgroup_multiply_accumulate(a10, mw1, mx0, a10);
                    simdgroup_multiply_accumulate(a01, mw0, mx1, a01);
                    simdgroup_multiply_accumulate(a11, mw1, mx1, a11);
                    simdgroup_multiply_accumulate(a02, mw0, mx2, a02);
                    simdgroup_multiply_accumulate(a12, mw1, mx2, a12);
                    simdgroup_multiply_accumulate(a03, mw0, mx3, a03);
                    simdgroup_multiply_accumulate(a13, mw1, mx3, a13);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_n * 32u < nt) {
        threadgroup float* os = W_raw + sg_id * 64u;
        #define FLUSH64(ACC, ROFF, TOFF) { \
            simdgroup_store(ACC, os, 8u, ulong2(0,0), false); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint idx = lane; idx < 64u; idx += 32u) { \
                uint r = m0 + sg_m*16u + ROFF + (idx>>3), t = sg_n*32u + TOFF + (idx & 7u); \
                if (r < p.M && t < nt) out[uint64_t(t0+t)*p.M + r] = os[idx] * rv[r]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        }
        FLUSH64(a00, 0u,  0u) FLUSH64(a10, 8u,  0u)
        FLUSH64(a01, 0u,  8u) FLUSH64(a11, 8u,  8u)
        FLUSH64(a02, 0u, 16u) FLUSH64(a12, 8u, 16u)
        FLUSH64(a03, 0u, 24u) FLUSH64(a13, 8u, 24u)
        #undef FLUSH64
    }
}

kernel void t2_amx_64x16_tm2(
    device const half4*  x4    [[buffer(0)]],
    device const uint*   q_tm  [[buffer(1)]],
    device const uint*   gs_tm [[buffer(2)]],
    device const float*  rv    [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant TernP&      p     [[buffer(5)]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr half G[4] = {0.31h, 0.43h, 0.56h, 0.74h};
    constexpr uint2 M2 = uint2(0xC000C000u);
    uint tid = tid2.x, m_tile0 = tgid.x * 2u;
    uint m0 = m_tile0 * 32u, t0 = tgid.y * 16u;
    if (m0 >= p.M || t0 >= p.T) return;
    uint nt = min(16u, p.T - t0);
    uint k4 = p.K >> 2, ng = p.K >> 6, nb = p.K >> 7;

    threadgroup half W_sh[64 * 64], X_sh[16 * 64];
    threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh;
    threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    device const half4* xbase = x4 + uint64_t(t0) * k4;

    device const uint* qb0 = q_tm  + uint64_t(m_tile0)      * ng * 128u;
    device const uint* qb1 = q_tm  + uint64_t(m_tile0 + 1u) * ng * 128u;
    device const uint* gb0 = gs_tm + uint64_t(m_tile0)      * nb * 32u;
    device const uint* gb1 = gs_tm + uint64_t(m_tile0 + 1u) * nb * 32u;

    simdgroup_float8x8 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
    uint rl = tid >> 2, chunk = tid & 3u;
    uint wd0 = rl * 16u + chunk * 4u, wd1 = (rl + 32u) * 16u + chunk * 4u;

    for (uint g = 0u; g < ng; ++g) {
        uint x_blk = g * 16u;
        { uint ti = tid >> 4, v = tid & 15u; X_sh4[tid] = (ti < nt) ? xbase[uint64_t(ti) * k4 + x_blk + v] : half4(0.0h); }
        if (nt > 8u) { uint idx = tid + 128u, ti = idx >> 4, v = idx & 15u; X_sh4[idx] = (ti < nt) ? xbase[uint64_t(ti) * k4 + x_blk + v] : half4(0.0h); }

        uint gsh = ((g & 1u) * 4u + chunk) * 2u;
        uint w0 = qb0[g * 128u + tid], m0v = gb0[(g >> 1) * 32u + rl];
        half f0 = G[(m0v >> gsh) & 3u] * as_type<half>(ushort(m0v >> 16));
        W_sh4[wd0+0u] = as_type<half4>(uint2(w0, w0<<2)&M2)*f0;
        W_sh4[wd0+1u] = as_type<half4>(uint2(w0<<4, w0<<6)&M2)*f0;
        W_sh4[wd0+2u] = as_type<half4>(uint2(w0<<8, w0<<10)&M2)*f0;
        W_sh4[wd0+3u] = as_type<half4>(uint2(w0<<12, w0<<14)&M2)*f0;

        uint w1 = qb1[g * 128u + tid], m1v = gb1[(g >> 1) * 32u + rl];
        half f1 = G[(m1v >> gsh) & 3u] * as_type<half>(ushort(m1v >> 16));
        W_sh4[wd1+0u] = as_type<half4>(uint2(w1, w1<<2)&M2)*f1;
        W_sh4[wd1+1u] = as_type<half4>(uint2(w1<<4, w1<<6)&M2)*f1;
        W_sh4[wd1+2u] = as_type<half4>(uint2(w1<<8, w1<<10)&M2)*f1;
        W_sh4[wd1+3u] = as_type<half4>(uint2(w1<<12, w1<<14)&M2)*f1;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mw0, mw1, mx0, mx1;
        threadgroup const half* wp0 = W_sh + (sg_id * 16u) * 64u, *wp1 = wp0 + 8u * 64u;
        if (nt <= 8u) {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw0, wp0+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mw1, wp1+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a00, mw0, mx0, a00);
                simdgroup_multiply_accumulate(a10, mw1, mx0, a10);
            }
        } else {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw0, wp0+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mw1, wp1+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
                simdgroup_load(mx1, X_sh+8u*64u+ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a00, mw0, mx0, a00);
                simdgroup_multiply_accumulate(a10, mw1, mx0, a10);
                simdgroup_multiply_accumulate(a01, mw0, mx1, a01);
                simdgroup_multiply_accumulate(a11, mw1, mx1, a11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* os = out_sh + sg_id * 64u;
    #define FLUSH(ACC, ROFF, TOFF) { \
        simdgroup_store(ACC, os, 8u, ulong2(0,0), false); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = lane; idx < 64u; idx += 32u) { \
            uint r = m0 + sg_id*16u + ROFF + (idx>>3), t = TOFF + (idx & 7u); \
            if (r < p.M && t < nt) out[uint64_t(t0+t)*p.M + r] = os[idx] * rv[r]; \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    }
    FLUSH(a00, 0u, 0u) FLUSH(a10, 8u, 0u)
    if (nt > 8u) { FLUSH(a01, 0u, 8u) FLUSH(a11, 8u, 8u) }
    #undef FLUSH
}

kernel void q4_g64_t1(
    device const half4* x4   [[buffer(0)]],
    device const uint*  w_q4 [[buffer(1)]],
    device const half*  w_s  [[buffer(2)]],
    device float*       out  [[buffer(3)]],
    constant Q4P&       p    [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 8u + sg_id;
    if (row >= p.M) return;
    uint k8 = p.K >> 3, ng = p.K >> 6;
    device const uint* rq = w_q4 + uint64_t(row) * k8;
    device const half* rs = w_s  + uint64_t(row) * ng;
    float acc = 0.0f;
    for (uint j = lane; j < k8; j += 32u) {
        uint pk = rq[j]; half sc = rs[j >> 3];
        half4 w0 = (half4(half((pk>>0)&15u), half((pk>>4)&15u), half((pk>>8)&15u), half((pk>>12)&15u)) - 7.5h) * sc;
        half4 w1 = (half4(half((pk>>16)&15u), half((pk>>20)&15u), half((pk>>24)&15u), half((pk>>28)&15u)) - 7.5h) * sc;
        acc += float(dot(w0, x4[2u * j]) + dot(w1, x4[2u * j + 1u]));
    }
    float tot = simd_sum(acc);
    if (lane == 0u) out[row] = tot;
}

kernel void q4_g64_amx_64x8(
    device const half4* x4   [[buffer(0)]],
    device const uint*  w_q4 [[buffer(1)]],
    device const half*  w_s  [[buffer(2)]],
    device float*       out  [[buffer(3)]],
    constant Q4P&       p    [[buffer(4)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid * 64u;
    if (m0 >= p.M) return;
    uint nt = p.T, k4 = p.K >> 2, k8 = p.K >> 3, ng = p.K >> 6;
    threadgroup half W_sh[64 * 64], X_sh[8 * 64];
    threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh;
    threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    simdgroup_float8x8 a0(0.0f), a1(0.0f);

    uint rl = tid >> 2, chunk = tid & 3u;
    uint r0 = min(m0 + rl, p.M - 1u);
    uint r1 = min(m0 + 32u + rl, p.M - 1u);
    device const uint* rq0 = w_q4 + uint64_t(r0) * k8;
    device const half* rs0 = w_s  + uint64_t(r0) * ng;
    device const uint* rq1 = w_q4 + uint64_t(r1) * k8;
    device const half* rs1 = w_s  + uint64_t(r1) * ng;
    uint wd0 = rl * 16u + chunk * 4u, wd1 = (rl + 32u) * 16u + chunk * 4u;
    uint ti = tid >> 4, xv = tid & 15u;

    for (uint g = 0u; g < ng; ++g) {
        X_sh4[tid] = (ti < nt) ? x4[uint64_t(ti) * k4 + g * 16u + xv] : half4(0.0h);

        half sc0 = rs0[g];
        uint pk0 = rq0[g * 8u + chunk * 2u], pk1 = rq0[g * 8u + chunk * 2u + 1u];
        W_sh4[wd0+0u] = (half4(half((pk0>>0)&15u),  half((pk0>>4)&15u),  half((pk0>>8)&15u),  half((pk0>>12)&15u)) - 7.5h) * sc0;
        W_sh4[wd0+1u] = (half4(half((pk0>>16)&15u), half((pk0>>20)&15u), half((pk0>>24)&15u), half((pk0>>28)&15u)) - 7.5h) * sc0;
        W_sh4[wd0+2u] = (half4(half((pk1>>0)&15u),  half((pk1>>4)&15u),  half((pk1>>8)&15u),  half((pk1>>12)&15u)) - 7.5h) * sc0;
        W_sh4[wd0+3u] = (half4(half((pk1>>16)&15u), half((pk1>>20)&15u), half((pk1>>24)&15u), half((pk1>>28)&15u)) - 7.5h) * sc0;

        half sc1 = rs1[g];
        uint qk0 = rq1[g * 8u + chunk * 2u], qk1 = rq1[g * 8u + chunk * 2u + 1u];
        W_sh4[wd1+0u] = (half4(half((qk0>>0)&15u),  half((qk0>>4)&15u),  half((qk0>>8)&15u),  half((qk0>>12)&15u)) - 7.5h) * sc1;
        W_sh4[wd1+1u] = (half4(half((qk0>>16)&15u), half((qk0>>20)&15u), half((qk0>>24)&15u), half((qk0>>28)&15u)) - 7.5h) * sc1;
        W_sh4[wd1+2u] = (half4(half((qk1>>0)&15u),  half((qk1>>4)&15u),  half((qk1>>8)&15u),  half((qk1>>12)&15u)) - 7.5h) * sc1;
        W_sh4[wd1+3u] = (half4(half((qk1>>16)&15u), half((qk1>>20)&15u), half((qk1>>24)&15u), half((qk1>>28)&15u)) - 7.5h) * sc1;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 mw0, mw1, mx0;
        threadgroup const half* wp0 = W_sh + (sg_id * 16u) * 64u, *wp1 = wp0 + 8u * 64u;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_load(mw0, wp0 + ks, 64u, ulong2(0,0), false);
            simdgroup_load(mw1, wp1 + ks, 64u, ulong2(0,0), false);
            simdgroup_load(mx0, X_sh + ks, 64u, ulong2(0,0), true);
            simdgroup_multiply_accumulate(a0, mw0, mx0, a0);
            simdgroup_multiply_accumulate(a1, mw1, mx0, a1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* os = out_sh + sg_id * 64u;
    simdgroup_store(a0, os, 8u, ulong2(0,0), false); simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+(idx>>3), t = idx&7u; if (r<p.M && t<nt) out[uint64_t(t)*p.M+r]=os[idx]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(a1, os, 8u, ulong2(0,0), false); simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+8u+(idx>>3), t = idx&7u; if (r<p.M && t<nt) out[uint64_t(t)*p.M+r]=os[idx]; }
}

kernel void q4_g64_kv_fused_w8(
    device const half4* xk4  [[buffer(0)]],
    device const uint*  kq4  [[buffer(1)]],
    device const half*  ks   [[buffer(2)]],
    device float*       kout [[buffer(3)]],
    device const half4* xv4  [[buffer(4)]],
    device const uint*  vq4  [[buffer(5)]],
    device const half*  vs   [[buffer(6)]],
    device float*       vout [[buffer(7)]],
    constant Q4P&       p    [[buffer(8)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint row = tgid.x * 4u + sg_id;
    if (row >= p.M) return;
    bool isV = (tgid.y != 0u);
    device const half4* x4 = isV ? xv4 : xk4;
    device const uint*  qw = isV ? vq4 : kq4;
    device const half*  sc = isV ? vs  : ks;
    device float*       out = isV ? vout : kout;

    uint k4 = p.K >> 2, k8 = p.K >> 3, ng = p.K >> 6, nt = p.T;
    device const uint* qrow = qw + uint64_t(row) * k8;
    device const half* srow = sc + uint64_t(row) * ng;

    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint u = lane; u < k8; u += 32u) {
        uint w = qrow[u];
        float s = float(srow[u >> 3]);
        half4 w0 = half4(half((w>>0)&15u),  half((w>>4)&15u),  half((w>>8)&15u),  half((w>>12)&15u)) - 7.5h;
        half4 w1 = half4(half((w>>16)&15u), half((w>>20)&15u), half((w>>24)&15u), half((w>>28)&15u)) - 7.5h;
        uint xoff = u * 2u;
        #define KVD(TIDX, ACC) if ((TIDX) < nt) { half4 d = fma(w1, x4[uint64_t(TIDX)*k4 + xoff + 1u], w0 * x4[uint64_t(TIDX)*k4 + xoff]); ACC += float((d.x + d.y) + (d.z + d.w)) * s; }
        KVD(0u, a0) KVD(1u, a1) KVD(2u, a2) KVD(3u, a3)
        KVD(4u, a4) KVD(5u, a5) KVD(6u, a6) KVD(7u, a7)
        #undef KVD
    }
    #define KVR(TIDX, ACC) if ((TIDX) < nt) { float v = simd_sum(ACC); if (lane == 0u) out[uint64_t(TIDX)*p.M + row] = v; }
    KVR(0u, a0) KVR(1u, a1) KVR(2u, a2) KVR(3u, a3)
    KVR(4u, a4) KVR(5u, a5) KVR(6u, a6) KVR(7u, a7)
    #undef KVR
}

kernel void q4_g64_amx(
    device const half4* x4   [[buffer(0)]],
    device const uint*  w_q4 [[buffer(1)]],
    device const half*  w_s  [[buffer(2)]],
    device float*       out  [[buffer(3)]],
    constant Q4P&       p    [[buffer(4)]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint tid = tid2.x, m0 = tgid.x * 32u, t0 = tgid.y * 16u;
    if (m0 >= p.M || t0 >= p.T) return;
    uint nt = min(16u, p.T - t0);
    uint k4 = p.K >> 2, k8 = p.K >> 3, ng = p.K >> 6;
    threadgroup half W_sh[32 * 64], X_sh[16 * 64];
    threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh;
    threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    device const half4* xbase = x4 + uint64_t(t0) * k4;
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
    uint rl = tid >> 2, chunk = tid & 3u;
    uint grow = min(m0 + rl, p.M - 1u);
    device const uint* rq = w_q4 + uint64_t(grow) * k8;
    device const half* rs = w_s  + uint64_t(grow) * ng;
    for (uint g = 0u; g < ng; ++g) {
        uint x_blk = g * 16u;
        { uint ti = tid >> 4, v = tid & 15u; X_sh4[tid] = (ti < nt) ? xbase[uint64_t(ti) * k4 + x_blk + v] : half4(0.0h); }
        if (nt > 8u) { uint idx = tid + 128u, ti = idx >> 4, v = idx & 15u; X_sh4[idx] = (ti < nt) ? xbase[uint64_t(ti) * k4 + x_blk + v] : half4(0.0h); }
        half sc = rs[g];
        uint pk0 = rq[g * 8u + chunk * 2u], pk1 = rq[g * 8u + chunk * 2u + 1u];
        uint wd = rl * 16u + chunk * 4u;
        W_sh4[wd+0u] = (half4(half((pk0>>0)&15u), half((pk0>>4)&15u), half((pk0>>8)&15u), half((pk0>>12)&15u)) - 7.5h) * sc;
        W_sh4[wd+1u] = (half4(half((pk0>>16)&15u), half((pk0>>20)&15u), half((pk0>>24)&15u), half((pk0>>28)&15u)) - 7.5h) * sc;
        W_sh4[wd+2u] = (half4(half((pk1>>0)&15u), half((pk1>>4)&15u), half((pk1>>8)&15u), half((pk1>>12)&15u)) - 7.5h) * sc;
        W_sh4[wd+3u] = (half4(half((pk1>>16)&15u), half((pk1>>20)&15u), half((pk1>>24)&15u), half((pk1>>28)&15u)) - 7.5h) * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 mw, mx0, mx1;
        threadgroup const half* wp = W_sh + (sg_id * 8u) * 64u;
        if (nt <= 8u) {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw, wp+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            }
        } else {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw, wp+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
                simdgroup_load(mx1, X_sh+8u*64u+ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* os = out_sh + sg_id * 64u;
    simdgroup_store(acc0, os, 8u, ulong2(0,0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint r = m0 + sg_id*8u + (idx>>3), t = idx & 7u;
        if (r < p.M && t < nt) out[uint64_t(t0+t)*p.M + r] = os[idx];
    }
    if (nt > 8u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc1, os, 8u, ulong2(0,0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint r = m0 + sg_id*8u + (idx>>3), t = 8u + (idx & 7u);
            if (r < p.M && t < nt) out[uint64_t(t0+t)*p.M + r] = os[idx];
        }
    }
}

kernel void qknorm_rope_kv_write(
    device float*       q_buf  [[buffer(0)]],
    device const float* k_buf  [[buffer(1)]],
    device const float* v_buf  [[buffer(2)]],
    device char*        k_c    [[buffer(3)]],
    device char*        v_c    [[buffer(4)]],
    device half*        k_s    [[buffer(5)]],
    device half*        v_s    [[buffer(6)]],
    constant QkP&       p      [[buffer(7)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint tid = tid2.x, h_idx = tgid.x, ti = tgid.y;
    if (ti >= p.T || tid >= p.hd) return;
    uint pos = p.startPos + ti, half_hd = p.hd >> 1;
    threadgroup float sh[128], sm[4];
    if (h_idx < p.nH) {
        device float* qh = q_buf + uint64_t(ti) * (p.nH * p.hd) + h_idx * p.hd;
        float val = qh[tid], ss = simd_sum(val * val);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(simd_sum((lane < 4u) ? sm[lane] : 0.0f) / float(p.hd) + p.eps) * p.qkScale;
        sh[tid] = val * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.ropeTheta > 0.0f) {
            uint j = (tid < half_hd) ? tid : (tid - half_hd);
            float ang = float(pos) * pow(p.ropeTheta, -float(2u * j) / float(p.hd));
            float c = cos(ang), s = sin(ang), x1 = sh[j], x2 = sh[j + half_hd];
            qh[tid] = (tid < half_hd) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        } else { qh[tid] = sh[tid]; }
    } else {
        uint kv_h = h_idx - p.nH;
        device const float* kh = k_buf + uint64_t(ti) * (p.nKv * p.hd) + kv_h * p.hd;
        device const float* vh = v_buf + uint64_t(ti) * (p.nKv * p.hd) + kv_h * p.hd;
        float val = kh[tid], ss = simd_sum(val * val);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(simd_sum((lane < 4u) ? sm[lane] : 0.0f) / float(p.hd) + p.eps);
        sh[tid] = val * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_out;
        if (p.ropeTheta > 0.0f) {
            uint j = (tid < half_hd) ? tid : (tid - half_hd);
            float ang = float(pos) * pow(p.ropeTheta, -float(2u * j) / float(p.hd));
            float c = cos(ang), s = sin(ang), x1 = sh[j], x2 = sh[j + half_hd];
            k_out = (tid < half_hd) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        } else { k_out = sh[tid]; }
        float v_out = vh[tid];

        // Group-32 INT8 symmetric quantization (1 simdgroup = 32 dims = 1 exact group)
        half ksc_h = half(max(simd_max(fabs(k_out)) / 127.0f, 1e-6f));
        half vsc_h = half(max(simd_max(fabs(v_out)) / 127.0f, 1e-6f));
        char kq = char(clamp(rint(k_out / float(ksc_h)), -127.0f, 127.0f));
        char vq = char(clamp(rint(v_out / float(vsc_h)), -127.0f, 127.0f));

        uint slot = (p.isSwa != 0u) ? (pos % p.kvCap) : pos;
        uint64_t dst = (uint64_t(kv_h) * p.kvCap + slot) * p.hd + tid;
        k_c[dst] = kq; v_c[dst] = vq;
        if (lane == 0u) {
            uint64_t sdst = (uint64_t(kv_h) * p.kvCap + slot) * 4u + sg;
            k_s[sdst] = ksc_h; v_s[sdst] = vsc_h;
        }
    }
}

kernel void gqa_hybrid_attn(
    device const float* q_buf    [[buffer(0)]],
    device const char*  k_c      [[buffer(1)]],
    device const char*  v_c      [[buffer(2)]],
    device const half*  k_s      [[buffer(3)]],
    device const half*  v_s      [[buffer(4)]],
    device float*       attn_out [[buffer(5)]],
    constant AttnP&     p        [[buffer(6)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x, ti = tgid.y;
    if (h >= p.nH || ti >= p.T) return;
    uint kv_h = h / (p.nH / p.nKv), q_pos = p.startPos + ti;
    uint k_start = (p.isSwa != 0u && q_pos + 1u > p.swaWin) ? (q_pos + 1u - p.swaWin) : 0u;
    uint k_end = q_pos + 1u;
    uint grp = lane >> 3;
    device const float4* qh = (device const float4*)(q_buf + uint64_t(ti) * (p.nH * p.hd) + h * p.hd);
    float4 qv = qh[lane];
    device const char4* kc  = (device const char4*)(k_c + uint64_t(kv_h) * p.kvCap * p.hd);
    device const char4* vc  = (device const char4*)(v_c + uint64_t(kv_h) * p.kvCap * p.hd);
    device const half*  ksb = k_s + uint64_t(kv_h) * p.kvCap * 4u;
    device const half*  vsb = v_s + uint64_t(kv_h) * p.kvCap * 4u;
    float m_max = -1e30f, l_sum = 0.0f;
    float4 o_acc = float4(0.0f);
    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.isSwa != 0u) ? (kp % p.kvCap) : kp;
        uint64_t off  = uint64_t(slot) * 32u + lane;
        uint64_t soff = uint64_t(slot) * 4u + grp;
        float4 kv = float4(kc[off]) * float(ksb[soff]);
        float score = simd_sum(dot(qv, kv)) * p.scale;
        float m_new = max(m_max, score), alpha = exp(m_max - m_new), beta = exp(score - m_new);
        l_sum = l_sum * alpha + beta;
        o_acc = o_acc * alpha + float4(vc[off]) * (float(vsb[soff]) * beta);
        m_max = m_new;
    }
    device float4* oh = (device float4*)(attn_out + uint64_t(ti) * (p.nH * p.hd) + h * p.hd);
    oh[lane] = o_acc * (1.0f / max(l_sum, 1e-30f));
}

kernel void sigmoid_mul_f32(device float* y [[buffer(0)]], device const float* g [[buffer(1)]], constant GateP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < p.N) { float gv = g[gid]; y[gid] *= (1.0f / (1.0f + exp(-gv))); }
}

kernel void swiglu_f32(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* out [[buffer(2)]], constant GateP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid < p.N) { float gv = g[gid]; out[gid] = (gv / (1.0f + exp(-gv))) * u[gid]; }
}

// ============================================================================
// Native Metal DFlash-2 Drafter Kernels
// ============================================================================

// 1) DFlash-2 Tile-Major 4-bit Affine (scale, bias) MatVec (T=1)
kernel void df_q4_t1(
    device const float4* x4    [[buffer(0)]],
    device const uint2*  q2_tm [[buffer(1)]], // [M/32, K/64, 128] uint2
    device const half2*  sb_tm [[buffer(2)]], // [M/32, K/64, 32] half2(scale, bias)
    device float*        out   [[buffer(3)]],
    constant Q4P&        p     [[buffer(4)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint m_tile = tgid, m0 = m_tile * 32u;
    if (m0 >= p.M) return;
    uint ng = p.K >> 6, rl = tid >> 2, chunk = tid & 3u;
    device const uint2* qb  = q2_tm + uint64_t(m_tile) * ng * 128u;
    device const half2* sbb = sb_tm + uint64_t(m_tile) * ng * 32u;

    float acc = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
        uint2 w2 = qb[g * 128u + tid];
        half2 sb = sbb[g * 32u + rl];
        half sc = sb.x, bi = sb.y;
        uint xo = g * 16u + chunk * 4u;
        half4 w0 = half4(half((w2.x>>0)&15u),  half((w2.x>>4)&15u),  half((w2.x>>8)&15u),  half((w2.x>>12)&15u)) * sc + bi;
        half4 w1 = half4(half((w2.x>>16)&15u), half((w2.x>>20)&15u), half((w2.x>>24)&15u), half((w2.x>>28)&15u)) * sc + bi;
        half4 w2v= half4(half((w2.y>>0)&15u),  half((w2.y>>4)&15u),  half((w2.y>>8)&15u),  half((w2.y>>12)&15u)) * sc + bi;
        half4 w3 = half4(half((w2.y>>16)&15u), half((w2.y>>20)&15u), half((w2.y>>24)&15u), half((w2.y>>28)&15u)) * sc + bi;
        acc += dot(float4(w0), x4[xo]) + dot(float4(w1), x4[xo+1u]) + dot(float4(w2v), x4[xo+2u]) + dot(float4(w3), x4[xo+3u]);
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (chunk == 0u && m0 + rl < p.M) out[m0 + rl] = acc;
}

// 2) DFlash-2 Tile-Major 4-bit Affine 2x2 AMX GEMM (M_TILE=64, N_TILE=16, K_TILE=64)
kernel void df_q4_amx_64x8(
    device const float4* x4    [[buffer(0)]],
    device const uint2*  q2_tm [[buffer(1)]],
    device const half2*  sb_tm [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant Q4P&        p     [[buffer(4)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint m_tile0 = tgid * 2u, m0 = m_tile0 * 32u;
    if (m0 >= p.M) return;
    uint nt = p.T, k4 = p.K >> 2, ng = p.K >> 6;
    threadgroup half W_sh[64 * 64], X_sh[8 * 64];
    threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh, *X_sh4 = (threadgroup half4*)X_sh;
    device const uint2* qb0  = q2_tm + uint64_t(m_tile0)      * ng * 128u;
    device const uint2* qb1  = q2_tm + uint64_t(m_tile0 + 1u) * ng * 128u;
    device const half2* sbb0 = sb_tm + uint64_t(m_tile0)      * ng * 32u;
    device const half2* sbb1 = sb_tm + uint64_t(m_tile0 + 1u) * ng * 32u;
    simdgroup_float8x8 a0(0.0f), a1(0.0f);
    uint rl = tid >> 2, chunk = tid & 3u;
    uint wd0 = rl * 16u + chunk * 4u, wd1 = (rl + 32u) * 16u + chunk * 4u;
    uint ti = tid >> 4, xv = tid & 15u;
    for (uint g = 0u; g < ng; ++g) {
        X_sh4[tid] = (ti < nt) ? half4(x4[uint64_t(ti) * k4 + g * 16u + xv]) : half4(0.0h);
        uint2 wA = qb0[g * 128u + tid]; half2 sbA = sbb0[g * 32u + rl]; half sA = sbA.x, bA = sbA.y;
        W_sh4[wd0+0u] = half4(half((wA.x>>0)&15u),  half((wA.x>>4)&15u),  half((wA.x>>8)&15u),  half((wA.x>>12)&15u)) * sA + bA;
        W_sh4[wd0+1u] = half4(half((wA.x>>16)&15u), half((wA.x>>20)&15u), half((wA.x>>24)&15u), half((wA.x>>28)&15u)) * sA + bA;
        W_sh4[wd0+2u] = half4(half((wA.y>>0)&15u),  half((wA.y>>4)&15u),  half((wA.y>>8)&15u),  half((wA.y>>12)&15u)) * sA + bA;
        W_sh4[wd0+3u] = half4(half((wA.y>>16)&15u), half((wA.y>>20)&15u), half((wA.y>>24)&15u), half((wA.y>>28)&15u)) * sA + bA;
        uint2 wB = qb1[g * 128u + tid]; half2 sbB = sbb1[g * 32u + rl]; half sB = sbB.x, bB = sbB.y;
        W_sh4[wd1+0u] = half4(half((wB.x>>0)&15u),  half((wB.x>>4)&15u),  half((wB.x>>8)&15u),  half((wB.x>>12)&15u)) * sB + bB;
        W_sh4[wd1+1u] = half4(half((wB.x>>16)&15u), half((wB.x>>20)&15u), half((wB.x>>24)&15u), half((wB.x>>28)&15u)) * sB + bB;
        W_sh4[wd1+2u] = half4(half((wB.y>>0)&15u),  half((wB.y>>4)&15u),  half((wB.y>>8)&15u),  half((wB.y>>12)&15u)) * sB + bB;
        W_sh4[wd1+3u] = half4(half((wB.y>>16)&15u), half((wB.y>>20)&15u), half((wB.y>>24)&15u), half((wB.y>>28)&15u)) * sB + bB;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 mw0, mw1, mx0;
        threadgroup const half* wp0 = W_sh + (sg_id * 16u) * 64u, *wp1 = wp0 + 8u * 64u;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_load(mw0, wp0+ks, 64u, ulong2(0,0), false);
            simdgroup_load(mw1, wp1+ks, 64u, ulong2(0,0), false);
            simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
            simdgroup_multiply_accumulate(a0, mw0, mx0, a0);
            simdgroup_multiply_accumulate(a1, mw1, mx0, a1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* os = out_sh + sg_id * 64u;
    simdgroup_store(a0, os, 8u, ulong2(0,0), false); simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+(idx>>3), t = idx&7u; if (r<p.M && t<nt) out[uint64_t(t)*p.M+r]=os[idx]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(a1, os, 8u, ulong2(0,0), false); simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+8u+(idx>>3), t = idx&7u; if (r<p.M && t<nt) out[uint64_t(t)*p.M+r]=os[idx]; }
}

kernel void df_q4_amx_64x64(
    device const float4* x4    [[buffer(0)]],
    device const uint2*  q2_tm [[buffer(1)]],
    device const half2*  sb_tm [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant Q4P&        p     [[buffer(4)]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint tid = tid2.x, m_tile0 = tgid.x * 2u;
    uint m0 = m_tile0 * 32u, t0 = tgid.y * 64u;
    if (m0 >= p.M || t0 >= p.T) return;
    uint nt = min(64u, p.T - t0);
    uint k4 = p.K >> 2, ng = p.K >> 6;

    threadgroup float W_raw[32 * 64];
    threadgroup half  X_sh[64 * 64];
    threadgroup half*  W_sh  = (threadgroup half*)W_raw;
    threadgroup half4* W_sh4 = (threadgroup half4*)W_raw;
    threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    device const float4* xbase = x4 + uint64_t(t0) * k4;

    uint tile_sel = tid >> 7, ltid = tid & 127u;
    uint rl = ltid >> 2, chunk = ltid & 3u;
    device const uint2* qb  = q2_tm + uint64_t(m_tile0 + tile_sel) * ng * 128u;
    device const half2* sbb = sb_tm + uint64_t(m_tile0 + tile_sel) * ng * 32u;
    uint wd = (tile_sel * 32u + rl) * 16u + chunk * 4u;

    uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 a00(0.0f), a01(0.0f), a02(0.0f), a03(0.0f);
    simdgroup_float8x8 a10(0.0f), a11(0.0f), a12(0.0f), a13(0.0f);

    for (uint g = 0u; g < ng; ++g) {
        uint x_blk = g * 16u;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            uint idx = tid + s * 256u;
            uint ti = idx >> 4, v = idx & 15u;
            X_sh4[idx] = (ti < nt) ? half4(xbase[uint64_t(ti) * k4 + x_blk + v]) : half4(0.0h);
        }
        uint2 w = qb[g * 128u + ltid];
        half2 sb = sbb[g * 32u + rl]; half sc = sb.x, bi = sb.y;
        W_sh4[wd+0u] = half4(half((w.x>>0)&15u),  half((w.x>>4)&15u),  half((w.x>>8)&15u),  half((w.x>>12)&15u)) * sc + bi;
        W_sh4[wd+1u] = half4(half((w.x>>16)&15u), half((w.x>>20)&15u), half((w.x>>24)&15u), half((w.x>>28)&15u)) * sc + bi;
        W_sh4[wd+2u] = half4(half((w.y>>0)&15u),  half((w.y>>4)&15u),  half((w.y>>8)&15u),  half((w.y>>12)&15u)) * sc + bi;
        W_sh4[wd+3u] = half4(half((w.y>>16)&15u), half((w.y>>20)&15u), half((w.y>>24)&15u), half((w.y>>28)&15u)) * sc + bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_n * 32u < nt) {
            simdgroup_half8x8 mw0, mw1, mx0, mx1, mx2, mx3;
            threadgroup const half* wp0 = W_sh + (sg_m * 16u) * 64u;
            threadgroup const half* wp1 = wp0 + 8u * 64u;
            threadgroup const half* xp0 = X_sh + (sg_n * 32u) * 64u;
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw0, wp0 + ks, 64u, ulong2(0,0), false);
                simdgroup_load(mw1, wp1 + ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, xp0 +  0u*64u + ks, 64u, ulong2(0,0), true);
                simdgroup_load(mx1, xp0 +  8u*64u + ks, 64u, ulong2(0,0), true);
                simdgroup_load(mx2, xp0 + 16u*64u + ks, 64u, ulong2(0,0), true);
                simdgroup_load(mx3, xp0 + 24u*64u + ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a00, mw0, mx0, a00);
                simdgroup_multiply_accumulate(a10, mw1, mx0, a10);
                simdgroup_multiply_accumulate(a01, mw0, mx1, a01);
                simdgroup_multiply_accumulate(a11, mw1, mx1, a11);
                simdgroup_multiply_accumulate(a02, mw0, mx2, a02);
                simdgroup_multiply_accumulate(a12, mw1, mx2, a12);
                simdgroup_multiply_accumulate(a03, mw0, mx3, a03);
                simdgroup_multiply_accumulate(a13, mw1, mx3, a13);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_n * 32u < nt) {
        threadgroup float* os = W_raw + sg_id * 64u;
        #define FLUSHDF64(ACC, ROFF, TOFF) { \
            simdgroup_store(ACC, os, 8u, ulong2(0,0), false); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint idx = lane; idx < 64u; idx += 32u) { \
                uint r = m0 + sg_m*16u + ROFF + (idx>>3), t = sg_n*32u + TOFF + (idx & 7u); \
                if (r < p.M && t < nt) out[uint64_t(t0+t)*p.M + r] = os[idx]; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        }
        FLUSHDF64(a00, 0u,  0u) FLUSHDF64(a10, 8u,  0u)
        FLUSHDF64(a01, 0u,  8u) FLUSHDF64(a11, 8u,  8u)
        FLUSHDF64(a02, 0u, 16u) FLUSHDF64(a12, 8u, 16u)
        FLUSHDF64(a03, 0u, 24u) FLUSHDF64(a13, 8u, 24u)
        #undef FLUSHDF64
    }
}

kernel void df_q4_amx_64x16(
    device const float4* x4    [[buffer(0)]],
    device const uint2*  q2_tm [[buffer(1)]],
    device const half2*  sb_tm [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant Q4P&        p     [[buffer(4)]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint tid = tid2.x, m_tile0 = tgid.x * 2u;
    uint m0 = m_tile0 * 32u, t0 = tgid.y * 16u;
    if (m0 >= p.M || t0 >= p.T) return;
    uint nt = min(16u, p.T - t0);
    uint k4 = p.K >> 2, ng = p.K >> 6;

    threadgroup half W_sh[64 * 64], X_sh[16 * 64];
    threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh;
    threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    device const float4* xbase = x4 + uint64_t(t0) * k4;

    device const uint2* qb0  = q2_tm + uint64_t(m_tile0)      * ng * 128u;
    device const uint2* qb1  = q2_tm + uint64_t(m_tile0 + 1u) * ng * 128u;
    device const half2* sbb0 = sb_tm + uint64_t(m_tile0)      * ng * 32u;
    device const half2* sbb1 = sb_tm + uint64_t(m_tile0 + 1u) * ng * 32u;

    simdgroup_float8x8 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
    uint rl = tid >> 2, chunk = tid & 3u;
    uint wd0 = rl * 16u + chunk * 4u, wd1 = (rl + 32u) * 16u + chunk * 4u;

    for (uint g = 0u; g < ng; ++g) {
        uint x_blk = g * 16u;
        { uint ti = tid >> 4, v = tid & 15u; X_sh4[tid] = (ti < nt) ? half4(xbase[uint64_t(ti) * k4 + x_blk + v]) : half4(0.0h); }
        if (nt > 8u) { uint idx = tid + 128u, ti = idx >> 4, v = idx & 15u; X_sh4[idx] = (ti < nt) ? half4(xbase[uint64_t(ti) * k4 + x_blk + v]) : half4(0.0h); }

        uint2 wA = qb0[g * 128u + tid]; half2 sbA = sbb0[g * 32u + rl]; half sA = sbA.x, bA = sbA.y;
        W_sh4[wd0+0u] = half4(half((wA.x>>0)&15u),  half((wA.x>>4)&15u),  half((wA.x>>8)&15u),  half((wA.x>>12)&15u)) * sA + bA;
        W_sh4[wd0+1u] = half4(half((wA.x>>16)&15u), half((wA.x>>20)&15u), half((wA.x>>24)&15u), half((wA.x>>28)&15u)) * sA + bA;
        W_sh4[wd0+2u] = half4(half((wA.y>>0)&15u),  half((wA.y>>4)&15u),  half((wA.y>>8)&15u),  half((wA.y>>12)&15u)) * sA + bA;
        W_sh4[wd0+3u] = half4(half((wA.y>>16)&15u), half((wA.y>>20)&15u), half((wA.y>>24)&15u), half((wA.y>>28)&15u)) * sA + bA;

        uint2 wB = qb1[g * 128u + tid]; half2 sbB = sbb1[g * 32u + rl]; half sB = sbB.x, bB = sbB.y;
        W_sh4[wd1+0u] = half4(half((wB.x>>0)&15u),  half((wB.x>>4)&15u),  half((wB.x>>8)&15u),  half((wB.x>>12)&15u)) * sB + bB;
        W_sh4[wd1+1u] = half4(half((wB.x>>16)&15u), half((wB.x>>20)&15u), half((wB.x>>24)&15u), half((wB.x>>28)&15u)) * sB + bB;
        W_sh4[wd1+2u] = half4(half((wB.y>>0)&15u),  half((wB.y>>4)&15u),  half((wB.y>>8)&15u),  half((wB.y>>12)&15u)) * sB + bB;
        W_sh4[wd1+3u] = half4(half((wB.y>>16)&15u), half((wB.y>>20)&15u), half((wB.y>>24)&15u), half((wB.y>>28)&15u)) * sB + bB;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mw0, mw1, mx0, mx1;
        threadgroup const half* wp0 = W_sh + (sg_id * 16u) * 64u, *wp1 = wp0 + 8u * 64u;
        if (nt <= 8u) {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw0, wp0+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mw1, wp1+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a00, mw0, mx0, a00);
                simdgroup_multiply_accumulate(a10, mw1, mx0, a10);
            }
        } else {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw0, wp0+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mw1, wp1+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
                simdgroup_load(mx1, X_sh+8u*64u+ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a00, mw0, mx0, a00);
                simdgroup_multiply_accumulate(a10, mw1, mx0, a10);
                simdgroup_multiply_accumulate(a01, mw0, mx1, a01);
                simdgroup_multiply_accumulate(a11, mw1, mx1, a11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* os = out_sh + sg_id * 64u;
    #define FLUSH(ACC, ROFF, TOFF) { \
        simdgroup_store(ACC, os, 8u, ulong2(0,0), false); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = lane; idx < 64u; idx += 32u) { \
            uint r = m0 + sg_id*16u + ROFF + (idx>>3), t = TOFF + (idx & 7u); \
            if (r < p.M && t < nt) out[uint64_t(t0+t)*p.M + r] = os[idx]; \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    }
    FLUSH(a00, 0u, 0u) FLUSH(a10, 8u, 0u)
    if (nt > 8u) { FLUSH(a01, 0u, 8u) FLUSH(a11, 8u, 8u) }
    #undef FLUSH
}

// 3) DFlash-2 FP16 Dense AMX GEMM (M_TILE=32, N_TILE=16, K_TILE=64) for conv_proj & cs_hproj
kernel void df_f16_amx_32x16(
    device const float4* x4  [[buffer(0)]],
    device const half4*  w4  [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant Q4P&        p   [[buffer(3)]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint tid = tid2.x, m0 = tgid.x * 32u, t0 = tgid.y * 16u;
    if (m0 >= p.M || t0 >= p.T) return;
    uint nt = min(16u, p.T - t0);
    uint k4 = p.K >> 2, ng = p.K >> 6;
    threadgroup half W_sh[32 * 64], X_sh[16 * 64];
    threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh;
    threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    device const float4* xbase = x4 + uint64_t(t0) * k4;

    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
    uint rl = tid >> 2, chunk = tid & 3u;
    uint grow = min(m0 + rl, p.M - 1u);
    device const half4* wr = w4 + uint64_t(grow) * k4;

    for (uint g = 0u; g < ng; ++g) {
        uint x_blk = g * 16u;
        { uint ti = tid >> 4, v = tid & 15u; X_sh4[tid] = (ti < nt) ? half4(xbase[uint64_t(ti) * k4 + x_blk + v]) : half4(0.0h); }
        if (nt > 8u) { uint idx = tid + 128u, ti = idx >> 4, v = idx & 15u; X_sh4[idx] = (ti < nt) ? half4(xbase[uint64_t(ti) * k4 + x_blk + v]) : half4(0.0h); }

        uint wo = x_blk + chunk * 4u, wd = rl * 16u + chunk * 4u;
        W_sh4[wd+0u] = wr[wo+0u]; W_sh4[wd+1u] = wr[wo+1u];
        W_sh4[wd+2u] = wr[wo+2u]; W_sh4[wd+3u] = wr[wo+3u];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mw, mx0, mx1;
        threadgroup const half* wp = W_sh + (sg_id * 8u) * 64u;
        if (nt <= 8u) {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw, wp+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            }
        } else {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw, wp+ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx0, X_sh+ks, 64u, ulong2(0,0), true);
                simdgroup_load(mx1, X_sh+8u*64u+ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* os = out_sh + sg_id * 64u;
    simdgroup_store(acc0, os, 8u, ulong2(0,0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint r = m0 + sg_id*8u + (idx>>3), t = idx & 7u;
        if (r < p.M && t < nt) out[uint64_t(t0+t)*p.M + r] = os[idx];
    }
    if (nt > 8u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc1, os, 8u, ulong2(0,0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint r = m0 + sg_id*8u + (idx>>3), t = 8u + (idx & 7u);
            if (r < p.M && t < nt) out[uint64_t(t0+t)*p.M + r] = os[idx];
        }
    }
}

// 4) GroupedDynamicCausalConv (kernel_size=2, group_size=16, groups=416)
kernel void df_conv_op(
    device const float* inp  [[buffer(0)]],
    device const float* dyn  [[buffer(1)]], // [L, 2, 2, 416]
    device const float* base [[buffer(2)]], // [2, 2, 6656]
    device const float* res  [[buffer(3)]],
    device float*       out  [[buffer(4)]],
    constant ConvP&     p    [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x, t = gid.y;
    if (j >= p.d || t >= p.L) return;
    uint groups = p.d >> 4; // 416
    uint g = j >> 4;
    uint b_off = p.isFinish * (2u * p.d);
    uint d_off = t * (4u * groups) + p.isFinish * (2u * groups);

    float k0 = base[b_off + j]       + dyn[d_off + g];
    float k1 = base[b_off + p.d + j] + dyn[d_off + groups + g];
    float v0 = inp[t * p.d + j];
    float v1 = (t > 0u) ? inp[(t - 1u) * p.d + j] : 0.0f;
    float y  = k0 * v0 + k1 * v1;
    out[t * p.d + j] = (p.addRes != 0u) ? (res[t * p.d + j] + y) : y;
}

// 5) DFlash-2 Weighted QK-Norm + Split-Half RoPE (isCtx=1 writes rotating KV cache; isCtx=0 updates prop Q & K in place)
kernel void df_qknorm_rope(
    device float*       q_buf  [[buffer(0)]],
    device float*       k_buf  [[buffer(1)]],
    device const float* v_buf  [[buffer(2)]],
    device const float* q_nw   [[buffer(3)]],
    device const float* k_nw   [[buffer(4)]],
    device half*        k_c    [[buffer(5)]],
    device half*        v_c    [[buffer(6)]],
    constant DfQkP&     p      [[buffer(7)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint tid = tid2.x, h_idx = tgid.x, ti = tgid.y;
    if (ti >= p.T || tid >= p.hd) return;
    uint pos = p.startPos + ti, half_hd = p.hd >> 1;
    threadgroup float sh[128], sm[4];

    if (p.isCtx != 0u) {
        if (h_idx >= p.nKv) return;
        device const float* kh = k_buf + uint64_t(ti) * (p.nKv * p.hd) + h_idx * p.hd;
        device const float* vh = v_buf + uint64_t(ti) * (p.nKv * p.hd) + h_idx * p.hd;
        float val = kh[tid], ss = simd_sum(val * val);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(simd_sum((lane < 4u) ? sm[lane] : 0.0f) / float(p.hd) + p.eps);
        sh[tid] = val * inv * k_nw[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint j = (tid < half_hd) ? tid : (tid - half_hd);
        float ang = float(pos) * pow(p.ropeTheta, -float(2u * j) / float(p.hd));
        float c = cos(ang), s = sin(ang), x1 = sh[j], x2 = sh[j + half_hd];
        float k_out = (tid < half_hd) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        uint slot = pos % p.kvCap;
        uint64_t dst = (uint64_t(h_idx) * p.kvCap + slot) * p.hd + tid;
        k_c[dst] = half(k_out); v_c[dst] = half(vh[tid]);
    } else {
        if (h_idx < p.nH) {
            device float* qh = q_buf + uint64_t(ti) * (p.nH * p.hd) + h_idx * p.hd;
            float val = qh[tid], ss = simd_sum(val * val);
            if (lane == 0u) sm[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = rsqrt(simd_sum((lane < 4u) ? sm[lane] : 0.0f) / float(p.hd) + p.eps);
            sh[tid] = val * inv * q_nw[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint j = (tid < half_hd) ? tid : (tid - half_hd);
            float ang = float(pos) * pow(p.ropeTheta, -float(2u * j) / float(p.hd));
            float c = cos(ang), s = sin(ang), x1 = sh[j], x2 = sh[j + half_hd];
            qh[tid] = (tid < half_hd) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        } else {
            uint kv_h = h_idx - p.nH;
            if (kv_h >= p.nKv) return;
            device float* kh = k_buf + uint64_t(ti) * (p.nKv * p.hd) + kv_h * p.hd;
            float val = kh[tid], ss = simd_sum(val * val);
            if (lane == 0u) sm[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = rsqrt(simd_sum((lane < 4u) ? sm[lane] : 0.0f) / float(p.hd) + p.eps);
            sh[tid] = val * inv * k_nw[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint j = (tid < half_hd) ? tid : (tid - half_hd);
            float ang = float(pos) * pow(p.ropeTheta, -float(2u * j) / float(p.hd));
            float c = cos(ang), s = sin(ang), x1 = sh[j], x2 = sh[j + half_hd];
            kh[tid] = (tid < half_hd) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        }
    }
}

// 6) DFlash-2 Sliding-Context + Bidirectional-Block GQA Attention (32 Q / 8 KV, hd=128)
kernel void df_gqa_attn(
    device const float* q_buf    [[buffer(0)]],
    device const half*  k_c      [[buffer(1)]],
    device const half*  v_c      [[buffer(2)]],
    device const float* prop_k   [[buffer(3)]],
    device const float* prop_v   [[buffer(4)]],
    device float*       attn_out [[buffer(5)]],
    constant DfAttnP&   p        [[buffer(6)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x, ti = tgid.y;
    if (h >= p.nH || ti >= p.L) return;
    uint kv_h = h / (p.nH / p.nKv);
    uint q_pos = p.totalCtx + ti;
    uint k_start = (q_pos + 1u > p.swaWin) ? (q_pos + 1u - p.swaWin) : 0u;

    device const float4* qh = (device const float4*)(q_buf + uint64_t(ti) * (p.nH * p.hd) + h * p.hd);
    float4 qv = qh[lane];

    device const half4* kc = (device const half4*)(k_c + uint64_t(kv_h) * p.kvCap * p.hd);
    device const half4* vc = (device const half4*)(v_c + uint64_t(kv_h) * p.kvCap * p.hd);

    float m_max = -1e30f, l_sum = 0.0f;
    float4 o_acc = float4(0.0f);

    // 1) Sliding context keys [k_start .. totalCtx)
    for (uint kp = k_start; kp < p.totalCtx; ++kp) {
        uint slot = kp % p.kvCap;
        uint64_t off = uint64_t(slot) * 32u + lane;
        float score = simd_sum(dot(qv, float4(kc[off]))) * p.scale;
        float m_new = max(m_max, score), alpha = exp(m_max - m_new), beta = exp(score - m_new);
        l_sum = l_sum * alpha + beta;
        o_acc = o_acc * alpha + float4(vc[off]) * beta;
        m_max = m_new;
    }

    // 2) Full bidirectional proposal block [0 .. L)
    for (uint pj = 0u; pj < p.L; ++pj) {
        device const float4* pk = (device const float4*)(prop_k + uint64_t(pj) * (p.nKv * p.hd) + kv_h * p.hd);
        device const float4* pv = (device const float4*)(prop_v + uint64_t(pj) * (p.nKv * p.hd) + kv_h * p.hd);
        float score = simd_sum(dot(qv, pk[lane])) * p.scale;
        float m_new = max(m_max, score), alpha = exp(m_max - m_new), beta = exp(score - m_new);
        l_sum = l_sum * alpha + beta;
        o_acc = o_acc * alpha + pv[lane] * beta;
        m_max = m_new;
    }

    device float4* oh = (device float4*)(attn_out + uint64_t(ti) * (p.nH * p.hd) + h * p.hd);
    oh[lane] = o_acc * (1.0f / max(l_sum, 1e-30f));
}

// 7) Exact 1-Pass GPU Top-16 over Vocabulary (256 threads/row, <0.1 ms for 7 x 202048!)
kernel void topk16_logits(
    device const float* logits   [[buffer(0)]],
    device uint*        top_ids  [[buffer(1)]],
    device float*       top_vals [[buffer(2)]],
    constant TopKP&     p        [[buffer(3)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float* lr = logits + uint64_t(row) * p.V;

    float vals[16];
    uint  ids[16];
    for (uint i = 0u; i < 16u; ++i) { vals[i] = -1e30f; ids[i] = 0u; }
    float min_v = -1e30f;
    uint  min_i = 0u;

    for (uint j = tid; j < p.V; j += 256u) {
        float v = lr[j];
        if (v > min_v) {
            vals[min_i] = v;
            ids[min_i] = j;
            float mv = vals[0]; uint mi = 0u;
            for (uint k = 1u; k < 16u; ++k) {
                if (vals[k] < mv) { mv = vals[k]; mi = k; }
            }
            min_v = mv; min_i = mi;
        }
    }

    threadgroup float sm_v[8];
    threadgroup uint  sm_t[8];
    threadgroup uint  win_t;

    for (uint r = 0u; r < 16u; ++r) {
        float best_v = vals[0]; uint best_slot = 0u;
        for (uint k = 1u; k < 16u; ++k) {
            if (vals[k] > best_v) { best_v = vals[k]; best_slot = k; }
        }
        // SIMD-level argmax across 32 lanes
        float sv = best_v; uint st = tid;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(sv, off);
            uint  ot = simd_shuffle_down(st, off);
            if (ov > sv || (ov == sv && ot < st)) { sv = ov; st = ot; }
        }
        if (lane == 0u) { sm_v[sg] = sv; sm_t[sg] = st; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gv = (lane < 8u) ? sm_v[lane] : -1e30f;
            uint  gt = (lane < 8u) ? sm_t[lane] : 0xFFFFFFFFu;
            for (uint off = 4u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(gv, off);
                uint  ot = simd_shuffle_down(gt, off);
                if (ov > gv || (ov == gv && ot < gt)) { gv = ov; gt = ot; }
            }
            if (lane == 0u) win_t = gt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == win_t) {
            top_vals[row * 16u + r] = best_v;
            top_ids[row * 16u + r]  = ids[best_slot];
            vals[best_slot] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

// MARK: - Swift Parameter Structs
struct NormP     { var d, T: UInt32; var eps: Float; var hasW: UInt32 }
struct RotP      { var K, T, nProj, pad: UInt32 }
struct EmbP      { var d, T, pad0, pad1: UInt32 }
struct TernP     { var M, K, T, pad: UInt32 }
struct Q4P       { var M, K, T, pad: UInt32 }
struct QkP       { var nH, nKv, hd, startPos: UInt32; var ropeTheta, eps, qkScale: Float; var kvCap, isSwa, T: UInt32 }
struct AttnP     { var nH, nKv, hd, startPos: UInt32; var scale: Float; var kvCap, isSwa, swaWin, T, pad: UInt32 }
struct GateP     { var N, pad0, pad1, pad2: UInt32 }
struct PostNormP { var d, T: UInt32; var eps: Float; var pad: UInt32 }
struct TapP      { var d, T, tapIdx, nTaps, dstRow, pad: UInt32 }
struct ConvP     { var d, L, isFinish, addRes: UInt32 }
struct DfQkP     { var nH, nKv, hd, startPos: UInt32; var ropeTheta, eps: Float; var kvCap, T, isCtx, pad: UInt32 }
struct DfAttnP   { var nH, nKv, hd, totalCtx, L: UInt32; var scale: Float; var kvCap, swaWin: UInt32 }
struct TopKP     { var V, rows, pad0, pad1: UInt32 }

// MARK: - CLI Parsing
let args = CommandLine.arguments
guard args.count >= 3 else {
    print("Usage: flash_puli_dflash2 <flash_puli15_tm2.f3gp> <dflash2_puli15.df2> [--ctx 8192] [--ref /tmp/dflash2_ref.bin] [--sweep]")
    exit(1)
}
let targetPath = args[1]
let draftPath  = args[2]
var maxSeq = 16384
var refPath = "/tmp/dflash2_ref.bin"
var runSweep = false
var maxTokens = 128
var outTokensPath = ""
var serveMode = false
var iArg = 3
while iArg < args.count {
    let f = args[iArg]
    if f == "--ctx" && iArg + 1 < args.count { maxSeq = Int(args[iArg + 1]) ?? 16384; iArg += 2 }
    else if f == "--ref" && iArg + 1 < args.count { refPath = args[iArg + 1]; iArg += 2 }
    else if f == "--max_tokens" && iArg + 1 < args.count { maxTokens = Int(args[iArg + 1]) ?? 128; iArg += 2 }
    else if f == "--out_tokens" && iArg + 1 < args.count { outTokensPath = args[iArg + 1]; iArg += 2 }
    else if f == "--sweep" { runSweep = true; iArg += 1 }
    else if f == "--serve" { serveMode = true; iArg += 1 }
    else { iArg += 1 }
}

func mmapFile(_ path: String, expectedMagic: UInt32, expectedVer: UInt32) -> (base: UnsafeMutableRawPointer, size: Int, meta: [String: Any]) {
    let fd = open(path, O_RDONLY)
    guard fd >= 0 else { fatalError("Failed to open \(path)") }
    var st = stat(); fstat(fd, &st)
    let sz = Int(st.st_size), ps = Int(getpagesize())
    let aligned = ((sz + ps - 1) / ps) * ps
    let raw = mmap(nil, aligned, PROT_READ, MAP_PRIVATE, fd, 0)
    guard raw != MAP_FAILED, let ptr = raw else { fatalError("mmap failed for \(path)") }
    madvise(ptr, aligned, MADV_WILLNEED)
    let u32 = ptr.assumingMemoryBound(to: UInt32.self)
    guard u32[0] == expectedMagic, u32[1] == expectedVer else { fatalError("Invalid magic/ver in \(path)") }
    let mLen = Int(u32[2])
    let mData = Data(bytesNoCopy: ptr.advanced(by: 16), count: mLen, deallocator: .none)
    let meta = (try! JSONSerialization.jsonObject(with: mData)) as! [String: Any]
    return (ptr, sz, meta)
}

let tLoad0 = CFAbsoluteTimeGetCurrent()
let (tBase, tFileSize, tMeta) = mmapFile(targetPath, expectedMagic: 0x50473346, expectedVer: 2)
let (dBase, dFileSize, dMeta) = mmapFile(draftPath,  expectedMagic: 0x4D324644, expectedVer: 1)

// Target metadata
let nL      = tMeta["nL"] as! Int
let d       = tMeta["d"] as! Int
let inter   = tMeta["inter"] as! Int
let nH      = tMeta["nH"] as! Int
let nKv     = tMeta["nKv"] as! Int
let hd      = tMeta["hd"] as! Int
let V       = tMeta["V"] as! Int
let qDim    = nH * hd
let kvDim   = nKv * hd
let swaWin  = tMeta["sliding_window"] as! Int
let swaCap  = swaWin + 32
let rmsEps  = Float((tMeta["rms_norm_eps"] as! NSNumber).doubleValue)
let postEps = Float((tMeta["post_norm_eps"] as! NSNumber).doubleValue)
let qkScale = Float((tMeta["qk_scale_factor"] as! NSNumber).doubleValue)
let layerRope = (tMeta["layer_rope_theta"] as! [NSNumber]).map { Float($0.doubleValue) }
let layerSwa  = (tMeta["layer_types"] as! [String]).map { $0 == "sliding_attention" }
let gOffs = tMeta["global_offs"] as! [String: Int]
let lOffs = tMeta["layer_offs"] as! [String: Int]

// DFlash-2 metadata
let dfNL     = dMeta["nL"] as! Int
let dfNKv    = dMeta["nKv"] as! Int
let dfKvDim  = dfNKv * hd
let dfEps    = Float((dMeta["rms_norm_eps"] as! NSNumber).doubleValue)
let dfSwaWin = dMeta["sliding_window"] as! Int
let dfKvCap  = dfSwaWin - 1 // 2047
let dfRope   = Float((dMeta["rope_theta"] as! NSNumber).doubleValue)
let maskTok  = dMeta["mask_token_id"] as! Int
let tapIds   = (dMeta["target_layer_ids"] as! [NSNumber]).map { $0.intValue }
let csRank   = dMeta["selector_rank"] as! Int
let dfGOffs  = dMeta["global_offs"] as! [String: Int]
let dfLOffs  = dMeta["layer_offs"] as! [String: Int]
var tapMap   = [Int: Int]()
for (k, lid) in tapIds.enumerated() { tapMap[lid] = k }

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("Metal unavailable") }
let cOpts = MTLCompileOptions(); cOpts.mathMode = .fast
let lib = try dev.makeLibrary(source: mslSource, options: cOpts)
func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }

let pEmb3      = mkP("embed_3bit_raw")
let pRotPost   = mkP("rot512_post_f32")
let pRotPre    = mkP("rot512_pre_multi")
let pNorm      = mkP("rms_norm_f32")
let pPostAdd   = mkP("post_rms_add_f32")
let pCopyTap   = mkP("copy_tap_f32")
let pTern1     = mkP("t2_tm_w1_u2")
let pTernAmx8  = mkP("t2_amx_64x8_tm2")
let pTernAmx   = mkP("t2_amx_64x16_tm2")
let pTernAmx64 = mkP("t2_amx_64x64_tm2")
let pQ4T1      = mkP("q4_g64_t1")
let pQ4Amx8    = mkP("q4_g64_amx_64x8")
let pQ4KvFused = mkP("q4_g64_kv_fused_w8")
let pQ4Amx     = mkP("q4_g64_amx")
let pFusedGateRot = mkP("fused_gate_rot512")
let pQkWrite   = mkP("qknorm_rope_kv_write")
let pAttn      = mkP("gqa_hybrid_attn")
let pSigMul    = mkP("sigmoid_mul_f32")
let pSwiGLU    = mkP("swiglu_f32")
let pDfQ4T1    = mkP("df_q4_t1")
let pDfQ4Amx8  = mkP("df_q4_amx_64x8")
let pDfQ4Amx   = mkP("df_q4_amx_64x16")
let pDfQ4Amx64 = mkP("df_q4_amx_64x64")
let pDfF16Amx  = mkP("df_f16_amx_32x16")
let pDfConv    = mkP("df_conv_op")
let pDfQkRope  = mkP("df_qknorm_rope")
let pDfAttn    = mkP("df_gqa_attn")
let pTopK16    = mkP("topk16_logits")

// Zero-copy Metal buffers (Target)
let globalBuf = dev.makeBuffer(bytesNoCopy: tBase.advanced(by: tMeta["global_off"] as! Int),
                               length: tMeta["global_size"] as! Int, options: .storageModeShared, deallocator: nil)!
let tLayersOff = tMeta["layers_off"] as! Int, tLayerStride = tMeta["layer_stride"] as! Int
let layerBufs = (0..<nL).map { l in
    dev.makeBuffer(bytesNoCopy: tBase.advanced(by: tLayersOff + l * tLayerStride),
                   length: tLayerStride, options: .storageModeShared, deallocator: nil)!
}

// Zero-copy Metal buffers (DFlash-2)
let dfGlobalOff = dMeta["global_off"] as! Int
let dfGlobalBuf = dev.makeBuffer(bytesNoCopy: dBase.advanced(by: dfGlobalOff),
                                 length: dMeta["global_size"] as! Int, options: .storageModeShared, deallocator: nil)!
let dfLayersOff = dMeta["layers_off"] as! Int, dfLayerStride = dMeta["layer_stride"] as! Int
let dfLayerBufs = (0..<dfNL).map { l in
    dev.makeBuffer(bytesNoCopy: dBase.advanced(by: dfLayersOff + l * dfLayerStride),
                   length: dfLayerStride, options: .storageModeShared, deallocator: nil)!
}
let csPredPtr = dBase.advanced(by: dfGlobalOff + dfGOffs["cs_pred"]!).assumingMemoryBound(to: Float16.self)
let csSuccPtr = dBase.advanced(by: dfGlobalOff + dfGOffs["cs_succ"]!).assumingMemoryBound(to: Float16.self)

// KV Caches (Target + DFlash-2)
var kCaches = [MTLBuffer](), vCaches = [MTLBuffer]()
var kScales = [MTLBuffer](), vScales = [MTLBuffer]()
var totalKvBytes = 0
for l in 0..<nL {
    let cap = layerSwa[l] ? swaCap : maxSeq
    let szQ = nKv * cap * hd
    let szS = nKv * cap * 4 * 2
    totalKvBytes += (szQ + szS) * 2
    kCaches.append(dev.makeBuffer(length: szQ, options: .storageModeShared)!)
    vCaches.append(dev.makeBuffer(length: szQ, options: .storageModeShared)!)
    kScales.append(dev.makeBuffer(length: szS, options: .storageModeShared)!)
    vScales.append(dev.makeBuffer(length: szS, options: .storageModeShared)!)
}
var dfKCaches = [MTLBuffer](), dfVCaches = [MTLBuffer]()
for _ in 0..<dfNL {
    let sz = dfNKv * dfKvCap * hd * 2
    totalKvBytes += sz * 2
    dfKCaches.append(dev.makeBuffer(length: sz, options: .storageModeShared)!)
    dfVCaches.append(dev.makeBuffer(length: sz, options: .storageModeShared)!)
}

// Scratch buffers
let MAX_T = 64
func mkBuf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }
let tokIdsBuf  = mkBuf(MAX_T * 4)
let xBuf       = mkBuf(MAX_T * d * 4)
let xRawBuf    = mkBuf(MAX_T * d * 4)
let hNormBuf   = mkBuf(MAX_T * d * 4)
let rotA       = mkBuf(MAX_T * inter * 2)
let rotB       = mkBuf(MAX_T * d * 2)
let rotC       = mkBuf(MAX_T * d * 2)
let rotD       = mkBuf(MAX_T * d * 2)
let qBuf       = mkBuf(MAX_T * qDim * 4)
let kBuf       = mkBuf(MAX_T * kvDim * 4)
let vBuf       = mkBuf(MAX_T * kvDim * 4)
let agBuf      = mkBuf(MAX_T * qDim * 4)
let attnOutBuf = mkBuf(MAX_T * qDim * 4)
let oOutBuf    = mkBuf(MAX_T * d * 4)
let mgBuf      = mkBuf(MAX_T * inter * 4)
let muBuf      = mkBuf(MAX_T * inter * 4)
let actBuf     = mkBuf(MAX_T * inter * 4)
let logitsBuf  = mkBuf(16 * V * 4)
let dummyBuf   = mkBuf(64)

// DFlash-2 scratch buffers
let tapsBuf      = mkBuf(MAX_T * tapIds.count * d * 4) // 64 * 33280 * 4 = 8.5 MB
let dfCtxRawBuf  = mkBuf(MAX_T * d * 4)
let dfCtxBuf     = mkBuf(MAX_T * d * 4)
let dfCtxKBuf    = mkBuf(MAX_T * dfKvDim * 4)
let dfCtxVBuf    = mkBuf(MAX_T * dfKvDim * 4)
let dfIdsBuf     = mkBuf(16 * 4)
let dfHBuf       = mkBuf(16 * d * 4)
let dfNormBuf    = mkBuf(16 * d * 4)
let dfDynBuf     = mkBuf(16 * 1664 * 4)
let dfConvBuf    = mkBuf(16 * d * 4)
let dfQBuf       = mkBuf(16 * qDim * 4)
let dfPropKBuf   = mkBuf(16 * dfKvDim * 4)
let dfPropVBuf   = mkBuf(16 * dfKvDim * 4)
let dfAttnOutBuf = mkBuf(16 * qDim * 4)
let dfTmpBuf     = mkBuf(16 * d * 4)
let dfFinalHBuf  = mkBuf(16 * d * 4)
let topIdsBuf    = mkBuf(16 * 16 * 4)
let topValsBuf   = mkBuf(16 * 16 * 4)
let csProjHBuf   = mkBuf(16 * csRank * 4)

// Target offsets
let oInNorm = lOffs["input_layernorm"]!, oPostAttn = lOffs["post_attention_layernorm"]!
let oPreFfn = lOffs["pre_feedforward_layernorm"]!, oPostFfn = lOffs["post_feedforward_layernorm"]!
let oQQ = lOffs["q_q"]!, oQGs = lOffs["q_gs"]!, oQR = lOffs["q_r"]!, oQD = lOffs["q_d"]!
let oAgQ = lOffs["ag_q"]!, oAgGs = lOffs["ag_gs"]!, oAgR = lOffs["ag_r"]!, oAgD = lOffs["ag_d"]!
let oOQ = lOffs["o_q"]!, oOGs = lOffs["o_gs"]!, oOR = lOffs["o_r"]!, oOD = lOffs["o_d"]!
let oMgQ = lOffs["mg_q"]!, oMgGs = lOffs["mg_gs"]!, oMgR = lOffs["mg_r"]!, oMgD = lOffs["mg_d"]!
let oMuQ = lOffs["mu_q"]!, oMuGs = lOffs["mu_gs"]!, oMuR = lOffs["mu_r"]!, oMuD = lOffs["mu_d"]!
let oMdQ = lOffs["md_q"]!, oMdGs = lOffs["md_gs"]!, oMdR = lOffs["md_r"]!, oMdD = lOffs["md_d"]!
let oKQ = lOffs["k_q"]!, oKS = lOffs["k_s"]!, oKD = lOffs["k_d"]!
let oVQ = lOffs["v_q"]!, oVS = lOffs["v_s"]!, oVD = lOffs["v_d"]!
let gEmbQ = gOffs["emb_q"]!, gEmbS = gOffs["emb_s"]!, gEmbD = gOffs["emb_d"]!
let gFNorm = gOffs["final_norm"]!, gLmQ = gOffs["lm_q"]!, gLmS = gOffs["lm_s"]!, gLmD = gOffs["lm_d"]!

// DFlash-2 offsets
let dFcQ = dfGOffs["fc_q"]!, dFcSb = dfGOffs["fc_sb"]!, dHNorm = dfGOffs["hidden_norm"]!
let dNorm = dfGOffs["norm"]!, dCsHProj = dfGOffs["cs_hproj"]!
let dlInNorm = dfLOffs["in_norm"]!, dlPostNorm = dfLOffs["post_norm"]!
let dlQNorm = dfLOffs["q_norm"]!, dlKNorm = dfLOffs["k_norm"]!
let dlAttnCBase = dfLOffs["attn_conv_base"]!, dlAttnCProj = dfLOffs["attn_conv_proj"]!
let dlMlpCBase = dfLOffs["mlp_conv_base"]!, dlMlpCProj = dfLOffs["mlp_conv_proj"]!
let dlQQ = dfLOffs["q_q"]!, dlQSb = dfLOffs["q_sb"]!
let dlKQ = dfLOffs["k_q"]!, dlKSb = dfLOffs["k_sb"]!
let dlVQ = dfLOffs["v_q"]!, dlVSb = dfLOffs["v_sb"]!
let dlOQ = dfLOffs["o_q"]!, dlOSb = dfLOffs["o_sb"]!
let dlMgQ = dfLOffs["mg_q"]!, dlMgSb = dfLOffs["mg_sb"]!
let dlMuQ = dfLOffs["mu_q"]!, dlMuSb = dfLOffs["mu_sb"]!
let dlMdQ = dfLOffs["md_q"]!, dlMdSb = dfLOffs["md_sb"]!

// Pin all 10.28 GB mmap weight buffers into a persistent Metal Residency Set (macOS 15+)
var residencySetObj: AnyObject? = nil
if #available(macOS 15.0, *) {
    let rDesc = MTLResidencySetDescriptor()
    rDesc.initialCapacity = layerBufs.count + dfLayerBufs.count + 4
    if let rSet = try? dev.makeResidencySet(descriptor: rDesc) {
        rSet.addAllocation(globalBuf)
        rSet.addAllocation(dfGlobalBuf)
        for b in layerBufs { rSet.addAllocation(b) }
        for b in dfLayerBufs { rSet.addAllocation(b) }
        rSet.commit()
        queue.addResidencySet(rSet)
        residencySetObj = rSet
        if serveMode {
            // Pre-wire asynchronously while user types their first prompt or server binds port
            DispatchQueue.global(qos: .userInitiated).async { rSet.requestResidency() }
        } else {
            rSet.requestResidency()
        }
    }
}

let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
if !serveMode {
print("============================================================================================")
print("FlashPuli v3.0 + Native Metal DFlash-2 (INT8-KV 32K + 64x8 LM + Fused KV/Rot) (Lossless Speculative 30B) | GPU: \(dev.name)")
print(String(format: "Target: %.2f GB | DFlash-2: %.2f GB | INT8-KV(T+D): %.1f MB | Zero-Copy Load: %.0f ms",
             Double(tFileSize)/1e9, Double(dFileSize)/1e9, Double(totalKvBytes)/1e6, loadMs))
print("============================================================================================")
}

// MARK: - Low-Level Metal Encoders
func encodeTern(_ enc: MTLComputeCommandEncoder, _ xHalf: MTLBuffer, _ lb: MTLBuffer,
                _ qOff: Int, _ gsOff: Int, _ rOff: Int, _ outBuf: MTLBuffer, _ M: Int, _ K: Int, _ T: Int) {
    var tp = TernP(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(T == 1 ? pTern1 : (T <= 8 ? pTernAmx8 : (T <= 16 ? pTernAmx : pTernAmx64)))
    enc.setBuffer(xHalf, offset: 0, index: 0); enc.setBuffer(lb, offset: qOff, index: 1)
    enc.setBuffer(lb, offset: gsOff, index: 2); enc.setBuffer(lb, offset: rOff, index: 3)
    enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBytes(&tp, length: MemoryLayout<TernP>.stride, index: 5)
    if T == 1 {
        enc.dispatchThreadgroups(MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else if T <= 8 {
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else if T <= 16 {
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: (T + 63) / 64, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}

func encodeQ4(_ enc: MTLComputeCommandEncoder, _ xHalf: MTLBuffer, _ wb: MTLBuffer,
              _ qOff: Int, _ sOff: Int, _ outBuf: MTLBuffer, _ M: Int, _ K: Int, _ T: Int) {
    var qp = Q4P(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(T == 1 ? pQ4T1 : (T <= 8 ? pQ4Amx8 : pQ4Amx))
    enc.setBuffer(xHalf, offset: 0, index: 0); enc.setBuffer(wb, offset: qOff, index: 1)
    enc.setBuffer(wb, offset: sOff, index: 2); enc.setBuffer(outBuf, offset: 0, index: 3)
    enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 4)
    if T == 1 {
        enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    } else if T <= 8 {
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
        enc.dispatchThreadgroups(MTLSize(width: (M + 31) / 32, height: (T + 15) / 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

func encodeFusedKV(_ enc: MTLComputeCommandEncoder, _ lb: MTLBuffer, _ T: Int) {
    if T >= 2 && T <= 8 {
        var qp = Q4P(M: UInt32(kvDim), K: UInt32(d), T: UInt32(T), pad: 0)
        enc.setComputePipelineState(pQ4KvFused)
        enc.setBuffer(rotB, offset: 0, index: 0); enc.setBuffer(lb, offset: oKQ, index: 1)
        enc.setBuffer(lb, offset: oKS, index: 2); enc.setBuffer(kBuf, offset: 0, index: 3)
        enc.setBuffer(rotC, offset: 0, index: 4); enc.setBuffer(lb, offset: oVQ, index: 5)
        enc.setBuffer(lb, offset: oVS, index: 6); enc.setBuffer(vBuf, offset: 0, index: 7)
        enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: (kvDim + 3) / 4, height: 2, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
        encodeFusedKV(enc, lb, T)
    }
}

func encodeDfQ4(_ enc: MTLComputeCommandEncoder, _ xF32: MTLBuffer, _ wb: MTLBuffer,
                _ qOff: Int, _ sbOff: Int, _ outBuf: MTLBuffer, _ M: Int, _ K: Int, _ T: Int) {
    var qp = Q4P(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(T == 1 ? pDfQ4T1 : (T <= 8 ? pDfQ4Amx8 : (T <= 16 ? pDfQ4Amx : pDfQ4Amx64)))
    enc.setBuffer(xF32, offset: 0, index: 0); enc.setBuffer(wb, offset: qOff, index: 1)
    enc.setBuffer(wb, offset: sbOff, index: 2); enc.setBuffer(outBuf, offset: 0, index: 3)
    enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 4)
    if T == 1 {
        enc.dispatchThreadgroups(MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else if T <= 8 {
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else if T <= 16 {
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: (T + 63) / 64, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}

func encodeDfF16(_ enc: MTLComputeCommandEncoder, _ xF32: MTLBuffer, _ wb: MTLBuffer,
                 _ wOff: Int, _ outBuf: MTLBuffer, _ M: Int, _ K: Int, _ T: Int) {
    var qp = Q4P(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(pDfF16Amx)
    enc.setBuffer(xF32, offset: 0, index: 0); enc.setBuffer(wb, offset: wOff, index: 1)
    enc.setBuffer(outBuf, offset: 0, index: 2); enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (M + 31) / 32, height: (T + 15) / 16, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func encodeSharedLMHead(_ enc: MTLComputeCommandEncoder, _ hiddenBuf: MTLBuffer, _ xByteOff: Int, _ T: Int, _ applyFinalNorm: Bool) {
    let lmInput: MTLBuffer
    if applyFinalNorm {
        var fnp = NormP(d: UInt32(d), T: UInt32(T), eps: rmsEps, hasW: 1)
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(hiddenBuf, offset: xByteOff, index: 0); enc.setBuffer(globalBuf, offset: gFNorm, index: 1)
        enc.setBuffer(hNormBuf, offset: 0, index: 2); enc.setBytes(&fnp, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        lmInput = hNormBuf
    } else {
        lmInput = hiddenBuf
    }
    var rplm = RotP(K: UInt32(d), T: UInt32(T), nProj: 1, pad: 0)
    enc.setComputePipelineState(pRotPre)
    enc.setBuffer(lmInput, offset: 0, index: 0); enc.setBuffer(globalBuf, offset: gLmD, index: 1)
    enc.setBuffer(dummyBuf, offset: 0, index: 2); enc.setBuffer(dummyBuf, offset: 0, index: 3); enc.setBuffer(dummyBuf, offset: 0, index: 4)
    enc.setBuffer(rotA, offset: 0, index: 5); enc.setBuffer(dummyBuf, offset: 0, index: 6); enc.setBuffer(dummyBuf, offset: 0, index: 7); enc.setBuffer(dummyBuf, offset: 0, index: 8)
    enc.setBytes(&rplm, length: MemoryLayout<RotP>.stride, index: 9)
    enc.dispatchThreadgroups(MTLSize(width: T * (d / 512), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    encodeQ4(enc, rotA, globalBuf, gLmQ, gLmS, logitsBuf, V, d, T)
}

// MARK: - Target Forward Pass (captures 5 tap layers into tapsBuf)
func forwardTarget(_ toks: [Int], startPos: Int, runLM: Bool, allLogits: Bool, captureTaps: Bool, tapDstRow: Int = 0) -> Double {
    let T = toks.count
    let tp = tokIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<T { tp[i] = UInt32(toks[i]) }

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    // Embed + post-FWHT + RMSNorm
    var ep = EmbP(d: UInt32(d), T: UInt32(T), pad0: 0, pad1: 0)
    enc.setComputePipelineState(pEmb3)
    enc.setBuffer(globalBuf, offset: gEmbQ, index: 0); enc.setBuffer(globalBuf, offset: gEmbS, index: 1)
    enc.setBuffer(tokIdsBuf, offset: 0, index: 2); enc.setBuffer(xBuf, offset: 0, index: 3)
    enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    var rpE = RotP(K: UInt32(d), T: UInt32(T), nProj: 1, pad: 0)
    enc.setComputePipelineState(pRotPost)
    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(globalBuf, offset: gEmbD, index: 1)
    enc.setBuffer(xRawBuf, offset: 0, index: 2); enc.setBytes(&rpE, length: MemoryLayout<RotP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: T * (d / 512), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

    var np0 = NormP(d: UInt32(d), T: UInt32(T), eps: rmsEps, hasW: 0)
    enc.setComputePipelineState(pNorm)
    enc.setBuffer(xRawBuf, offset: 0, index: 0); enc.setBuffer(dummyBuf, offset: 0, index: 1)
    enc.setBuffer(xBuf, offset: 0, index: 2); enc.setBytes(&np0, length: MemoryLayout<NormP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    var np1 = NormP(d: UInt32(d), T: UInt32(T), eps: rmsEps, hasW: 1)
    var pnp = PostNormP(d: UInt32(d), T: UInt32(T), eps: postEps, pad: 0)
    for l in 0..<nL {
        let lb = layerBufs[l]
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oInNorm, index: 1)
        enc.setBuffer(hNormBuf, offset: 0, index: 2); enc.setBytes(&np1, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var rp4 = RotP(K: UInt32(d), T: UInt32(T), nProj: 4, pad: 0)
        enc.setComputePipelineState(pRotPre)
        enc.setBuffer(hNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oQD, index: 1); enc.setBuffer(lb, offset: oKD, index: 2)
        enc.setBuffer(lb, offset: oVD, index: 3); enc.setBuffer(lb, offset: oAgD, index: 4)
        enc.setBuffer(rotA, offset: 0, index: 5); enc.setBuffer(rotB, offset: 0, index: 6)
        enc.setBuffer(rotC, offset: 0, index: 7); enc.setBuffer(rotD, offset: 0, index: 8)
        enc.setBytes(&rp4, length: MemoryLayout<RotP>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: T * (d / 512), height: 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        encodeTern(enc, rotA, lb, oQQ, oQGs, oQR, qBuf, qDim, d, T)
        encodeTern(enc, rotD, lb, oAgQ, oAgGs, oAgR, agBuf, qDim, d, T)
        encodeQ4(enc, rotB, lb, oKQ, oKS, kBuf, kvDim, d, T)
        encodeQ4(enc, rotC, lb, oVQ, oVS, vBuf, kvDim, d, T)

        let isSwa: UInt32 = layerSwa[l] ? 1 : 0
        let kvCap: UInt32 = UInt32(layerSwa[l] ? swaCap : maxSeq)
        var qkp = QkP(nH: UInt32(nH), nKv: UInt32(nKv), hd: UInt32(hd), startPos: UInt32(startPos),
                      ropeTheta: layerRope[l], eps: rmsEps, qkScale: qkScale, kvCap: kvCap, isSwa: isSwa, T: UInt32(T))
        enc.setComputePipelineState(pQkWrite)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(kCaches[l], offset: 0, index: 3)
        enc.setBuffer(vCaches[l], offset: 0, index: 4); enc.setBuffer(kScales[l], offset: 0, index: 5)
        enc.setBuffer(vScales[l], offset: 0, index: 6); enc.setBytes(&qkp, length: MemoryLayout<QkP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: nH + nKv, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))

        var ap = AttnP(nH: UInt32(nH), nKv: UInt32(nKv), hd: UInt32(hd), startPos: UInt32(startPos),
                       scale: 1.0 / sqrt(Float(hd)), kvCap: kvCap, isSwa: isSwa, swaWin: UInt32(swaWin), T: UInt32(T), pad: 0)
        enc.setComputePipelineState(pAttn)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kCaches[l], offset: 0, index: 1)
        enc.setBuffer(vCaches[l], offset: 0, index: 2); enc.setBuffer(kScales[l], offset: 0, index: 3)
        enc.setBuffer(vScales[l], offset: 0, index: 4); enc.setBuffer(attnOutBuf, offset: 0, index: 5)
        enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        var rpO = RotP(K: UInt32(qDim), T: UInt32(T), nProj: 1, pad: 0)
        enc.setComputePipelineState(pFusedGateRot)
        enc.setBuffer(attnOutBuf, offset: 0, index: 0); enc.setBuffer(agBuf, offset: 0, index: 1)
        enc.setBuffer(lb, offset: oOD, index: 2); enc.setBuffer(rotA, offset: 0, index: 3)
        enc.setBytes(&rpO, length: MemoryLayout<RotP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: T * (qDim / 512), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        encodeTern(enc, rotA, lb, oOQ, oOGs, oOR, oOutBuf, d, qDim, T)

        enc.setComputePipelineState(pPostAdd)
        enc.setBuffer(oOutBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPostAttn, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2); enc.setBytes(&pnp, length: MemoryLayout<PostNormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPreFfn, index: 1)
        enc.setBuffer(hNormBuf, offset: 0, index: 2); enc.setBytes(&np1, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var rp2 = RotP(K: UInt32(d), T: UInt32(T), nProj: 2, pad: 0)
        enc.setComputePipelineState(pRotPre)
        enc.setBuffer(hNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oMgD, index: 1); enc.setBuffer(lb, offset: oMuD, index: 2)
        enc.setBuffer(dummyBuf, offset: 0, index: 3); enc.setBuffer(dummyBuf, offset: 0, index: 4)
        enc.setBuffer(rotA, offset: 0, index: 5); enc.setBuffer(rotB, offset: 0, index: 6)
        enc.setBuffer(dummyBuf, offset: 0, index: 7); enc.setBuffer(dummyBuf, offset: 0, index: 8)
        enc.setBytes(&rp2, length: MemoryLayout<RotP>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: T * (d / 512), height: 2, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        encodeTern(enc, rotA, lb, oMgQ, oMgGs, oMgR, mgBuf, inter, d, T)
        encodeTern(enc, rotB, lb, oMuQ, oMuGs, oMuR, muBuf, inter, d, T)

        var rpMd = RotP(K: UInt32(inter), T: UInt32(T), nProj: 1, pad: 1)
        enc.setComputePipelineState(pFusedGateRot)
        enc.setBuffer(mgBuf, offset: 0, index: 0); enc.setBuffer(muBuf, offset: 0, index: 1)
        enc.setBuffer(lb, offset: oMdD, index: 2); enc.setBuffer(rotA, offset: 0, index: 3)
        enc.setBytes(&rpMd, length: MemoryLayout<RotP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: T * (inter / 512), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        encodeTern(enc, rotA, lb, oMdQ, oMdGs, oMdR, oOutBuf, d, inter, T)

        enc.setComputePipelineState(pPostAdd)
        enc.setBuffer(oOutBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPostFfn, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2); enc.setBytes(&pnp, length: MemoryLayout<PostNormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        if captureTaps, let tidx = tapMap[l] {
            var tapp = TapP(d: UInt32(d), T: UInt32(T), tapIdx: UInt32(tidx), nTaps: UInt32(tapIds.count), dstRow: UInt32(tapDstRow), pad: 0)
            enc.setComputePipelineState(pCopyTap)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(tapsBuf, offset: 0, index: 1)
            enc.setBytes(&tapp, length: MemoryLayout<TapP>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    if runLM {
        let lmT = allLogits ? T : 1
        let xOff = allLogits ? 0 : (T - 1) * d * 4
        encodeSharedLMHead(enc, xBuf, xOff, lmT, true)
    }

    let t0 = CFAbsoluteTimeGetCurrent()
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
}

// MARK: - DFlash-2 Context Ingestion (encodes fc + hidden_norm + 5L ctx K/V cache write)
func encodeDfIngest(_ enc: MTLComputeCommandEncoder, _ S: Int, _ ctxStartPos: Int) {
    // 1. fc(tapsBuf[0..<S]) -> dfCtxRawBuf, then hidden_norm -> dfCtxBuf
    encodeDfQ4(enc, tapsBuf, dfGlobalBuf, dFcQ, dFcSb, dfCtxRawBuf, d, tapIds.count * d, S)
    var np = NormP(d: UInt32(d), T: UInt32(S), eps: dfEps, hasW: 1)
    enc.setComputePipelineState(pNorm)
    enc.setBuffer(dfCtxRawBuf, offset: 0, index: 0); enc.setBuffer(dfGlobalBuf, offset: dHNorm, index: 1)
    enc.setBuffer(dfCtxBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: S, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    // 2. For each of 5 draft layers: k_proj(dfCtxBuf), v_proj(dfCtxBuf), k_norm + RoPE -> dfKCache/dfVCache
    for l in 0..<dfNL {
        let dlb = dfLayerBufs[l]
        encodeDfQ4(enc, dfCtxBuf, dlb, dlKQ, dlKSb, dfCtxKBuf, dfKvDim, d, S)
        encodeDfQ4(enc, dfCtxBuf, dlb, dlVQ, dlVSb, dfCtxVBuf, dfKvDim, d, S)
        var qkp = DfQkP(nH: UInt32(nH), nKv: UInt32(dfNKv), hd: UInt32(hd), startPos: UInt32(ctxStartPos),
                        ropeTheta: dfRope, eps: dfEps, kvCap: UInt32(dfKvCap), T: UInt32(S), isCtx: 1, pad: 0)
        enc.setComputePipelineState(pDfQkRope)
        enc.setBuffer(dummyBuf, offset: 0, index: 0); enc.setBuffer(dfCtxKBuf, offset: 0, index: 1)
        enc.setBuffer(dfCtxVBuf, offset: 0, index: 2); enc.setBuffer(dlb, offset: dlQNorm, index: 3)
        enc.setBuffer(dlb, offset: dlKNorm, index: 4); enc.setBuffer(dfKCaches[l], offset: 0, index: 5)
        enc.setBuffer(dfVCaches[l], offset: 0, index: 6); enc.setBytes(&qkp, length: MemoryLayout<DfQkP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: dfNKv, height: S, depth: 1), threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))
    }
}

func dfIngestOnly(_ S: Int, _ ctxStartPos: Int) -> Double {
    let t0 = CFAbsoluteTimeGetCurrent()
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    encodeDfIngest(enc, S, ctxStartPos)
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
}

// MARK: - DFlash-2 Full Draft Proposal (optional context ingest + 5L draft + shared LM head + Top16 + CandidateSelector)
func dfPropose(anchorTok: Int, guesses: Int, ingestS: Int, ctxStartPos: Int, totalCtxAfter: Int) -> (guesses: [Int], ms: Double) {
    let L = guesses + 1
    let ip = dfIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
    ip[0] = UInt32(anchorTok)
    for i in 1..<L { ip[i] = UInt32(maskTok) }

    let t0 = CFAbsoluteTimeGetCurrent()
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    if ingestS > 0 {
        encodeDfIngest(enc, ingestS, ctxStartPos)
    }

    // 1. Raw Target Embed (embed_3bit_raw + rot512_post_f32, NO rms_norm!) -> dfHBuf
    var ep = EmbP(d: UInt32(d), T: UInt32(L), pad0: 0, pad1: 0)
    enc.setComputePipelineState(pEmb3)
    enc.setBuffer(globalBuf, offset: gEmbQ, index: 0); enc.setBuffer(globalBuf, offset: gEmbS, index: 1)
    enc.setBuffer(dfIdsBuf, offset: 0, index: 2); enc.setBuffer(dfTmpBuf, offset: 0, index: 3)
    enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    var rpE = RotP(K: UInt32(d), T: UInt32(L), nProj: 1, pad: 0)
    enc.setComputePipelineState(pRotPost)
    enc.setBuffer(dfTmpBuf, offset: 0, index: 0); enc.setBuffer(globalBuf, offset: gEmbD, index: 1)
    enc.setBuffer(dfHBuf, offset: 0, index: 2); enc.setBytes(&rpE, length: MemoryLayout<RotP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: L * (d / 512), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

    // 2. 5 DFlash-2 Layers
    var np = NormP(d: UInt32(d), T: UInt32(L), eps: dfEps, hasW: 1)
    var cpPrep = ConvP(d: UInt32(d), L: UInt32(L), isFinish: 0, addRes: 0)
    var cpFin  = ConvP(d: UInt32(d), L: UInt32(L), isFinish: 1, addRes: 1)
    for l in 0..<dfNL {
        let dlb = dfLayerBufs[l]
        // Input RMSNorm
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(dfHBuf, offset: 0, index: 0); enc.setBuffer(dlb, offset: dlInNorm, index: 1)
        enc.setBuffer(dfNormBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: L, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // attention_conv.prepare
        encodeDfF16(enc, dfNormBuf, dlb, dlAttnCProj, dfDynBuf, 1664, d, L)
        enc.setComputePipelineState(pDfConv)
        enc.setBuffer(dfNormBuf, offset: 0, index: 0); enc.setBuffer(dfDynBuf, offset: 0, index: 1)
        enc.setBuffer(dlb, offset: dlAttnCBase, index: 2); enc.setBuffer(dfHBuf, offset: 0, index: 3)
        enc.setBuffer(dfConvBuf, offset: 0, index: 4); enc.setBytes(&cpPrep, length: MemoryLayout<ConvP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // Q, prop_K, prop_V
        encodeDfQ4(enc, dfConvBuf, dlb, dlQQ, dlQSb, dfQBuf, qDim, d, L)
        encodeDfQ4(enc, dfConvBuf, dlb, dlKQ, dlKSb, dfPropKBuf, dfKvDim, d, L)
        encodeDfQ4(enc, dfConvBuf, dlb, dlVQ, dlVSb, dfPropVBuf, dfKvDim, d, L)

        // Weighted QK-Norm + RoPE (at totalCtxAfter ..< totalCtxAfter + L)
        var qkp = DfQkP(nH: UInt32(nH), nKv: UInt32(dfNKv), hd: UInt32(hd), startPos: UInt32(totalCtxAfter),
                        ropeTheta: dfRope, eps: dfEps, kvCap: UInt32(dfKvCap), T: UInt32(L), isCtx: 0, pad: 0)
        enc.setComputePipelineState(pDfQkRope)
        enc.setBuffer(dfQBuf, offset: 0, index: 0); enc.setBuffer(dfPropKBuf, offset: 0, index: 1)
        enc.setBuffer(dummyBuf, offset: 0, index: 2); enc.setBuffer(dlb, offset: dlQNorm, index: 3)
        enc.setBuffer(dlb, offset: dlKNorm, index: 4); enc.setBuffer(dummyBuf, offset: 0, index: 5)
        enc.setBuffer(dummyBuf, offset: 0, index: 6); enc.setBytes(&qkp, length: MemoryLayout<DfQkP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: nH + dfNKv, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))

        // Sliding-context + bidirectional-block GQA
        var ap = DfAttnP(nH: UInt32(nH), nKv: UInt32(dfNKv), hd: UInt32(hd), totalCtx: UInt32(totalCtxAfter),
                         L: UInt32(L), scale: 1.0 / sqrt(Float(hd)), kvCap: UInt32(dfKvCap), swaWin: UInt32(dfSwaWin))
        enc.setComputePipelineState(pDfAttn)
        enc.setBuffer(dfQBuf, offset: 0, index: 0); enc.setBuffer(dfKCaches[l], offset: 0, index: 1)
        enc.setBuffer(dfVCaches[l], offset: 0, index: 2); enc.setBuffer(dfPropKBuf, offset: 0, index: 3)
        enc.setBuffer(dfPropVBuf, offset: 0, index: 4); enc.setBuffer(dfAttnOutBuf, offset: 0, index: 5)
        enc.setBytes(&ap, length: MemoryLayout<DfAttnP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: nH, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        // o_proj + attention_conv.finish + residual add -> dfHBuf
        encodeDfQ4(enc, dfAttnOutBuf, dlb, dlOQ, dlOSb, dfTmpBuf, d, qDim, L)
        enc.setComputePipelineState(pDfConv)
        enc.setBuffer(dfTmpBuf, offset: 0, index: 0); enc.setBuffer(dfDynBuf, offset: 0, index: 1)
        enc.setBuffer(dlb, offset: dlAttnCBase, index: 2); enc.setBuffer(dfHBuf, offset: 0, index: 3)
        enc.setBuffer(dfHBuf, offset: 0, index: 4); enc.setBytes(&cpFin, length: MemoryLayout<ConvP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // Post-Attn RMSNorm + mlp_conv.prepare
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(dfHBuf, offset: 0, index: 0); enc.setBuffer(dlb, offset: dlPostNorm, index: 1)
        enc.setBuffer(dfNormBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: L, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encodeDfF16(enc, dfNormBuf, dlb, dlMlpCProj, dfDynBuf, 1664, d, L)
        enc.setComputePipelineState(pDfConv)
        enc.setBuffer(dfNormBuf, offset: 0, index: 0); enc.setBuffer(dfDynBuf, offset: 0, index: 1)
        enc.setBuffer(dlb, offset: dlMlpCBase, index: 2); enc.setBuffer(dfHBuf, offset: 0, index: 3)
        enc.setBuffer(dfConvBuf, offset: 0, index: 4); enc.setBytes(&cpPrep, length: MemoryLayout<ConvP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // MLP SwiGLU + mlp_conv.finish + residual add -> dfHBuf
        encodeDfQ4(enc, dfConvBuf, dlb, dlMgQ, dlMgSb, mgBuf, inter, d, L)
        encodeDfQ4(enc, dfConvBuf, dlb, dlMuQ, dlMuSb, muBuf, inter, d, L)
        var gpM = GateP(N: UInt32(L * inter), pad0: 0, pad1: 0, pad2: 0)
        enc.setComputePipelineState(pSwiGLU)
        enc.setBuffer(mgBuf, offset: 0, index: 0); enc.setBuffer(muBuf, offset: 0, index: 1)
        enc.setBuffer(actBuf, offset: 0, index: 2); enc.setBytes(&gpM, length: MemoryLayout<GateP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (L * inter + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encodeDfQ4(enc, actBuf, dlb, dlMdQ, dlMdSb, dfTmpBuf, d, inter, L)
        enc.setComputePipelineState(pDfConv)
        enc.setBuffer(dfTmpBuf, offset: 0, index: 0); enc.setBuffer(dfDynBuf, offset: 0, index: 1)
        enc.setBuffer(dlb, offset: dlMlpCBase, index: 2); enc.setBuffer(dfHBuf, offset: 0, index: 3)
        enc.setBuffer(dfHBuf, offset: 0, index: 4); enc.setBytes(&cpFin, length: MemoryLayout<ConvP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    // 3. Final Norm on dfHBuf[1..<L] (guesses tokens) -> dfFinalHBuf
    var fnp = NormP(d: UInt32(d), T: UInt32(guesses), eps: dfEps, hasW: 1)
    enc.setComputePipelineState(pNorm)
    enc.setBuffer(dfHBuf, offset: d * 4, index: 0); enc.setBuffer(dfGlobalBuf, offset: dNorm, index: 1)
    enc.setBuffer(dfFinalHBuf, offset: 0, index: 2); enc.setBytes(&fnp, length: MemoryLayout<NormP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: guesses, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    // 4. Shared target lm_head (NO target final_norm, already normed by draft norm!) -> logitsBuf[guesses, V]
    encodeSharedLMHead(enc, dfFinalHBuf, 0, guesses, false)

    // 5. GPU Top-16 + CandidateSelector hidden_projection ([guesses, 256])
    var tkp = TopKP(V: UInt32(V), rows: UInt32(guesses), pad0: 0, pad1: 0)
    enc.setComputePipelineState(pTopK16)
    enc.setBuffer(logitsBuf, offset: 0, index: 0); enc.setBuffer(topIdsBuf, offset: 0, index: 1)
    enc.setBuffer(topValsBuf, offset: 0, index: 2); enc.setBytes(&tkp, length: MemoryLayout<TopKP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: guesses, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    encodeDfF16(enc, dfFinalHBuf, dfGlobalBuf, dCsHProj, csProjHBuf, csRank, d, guesses)

    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()

    // 6. Fast CPU Rank-256 CandidateSelector path (~0.02 ms; supports greedy & stochastic DFlash-2)
    let tids = topIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
    let tvals = topValsBuf.contents().assumingMemoryBound(to: Float.self)
    let ph = csProjHBuf.contents().assumingMemoryBound(to: Float.self)

    var pred = anchorTok
    var path = [Int](repeating: 0, count: guesses)
    lastDraftCands = [[Int]](repeating: [Int](repeating: 0, count: 16), count: guesses)
    lastDraftQ = [[Float]](repeating: [Float](repeating: 0, count: 16), count: guesses)
    lastDraftSelIdx = [Int](repeating: 0, count: guesses)

    for pos in 0..<guesses {
        let pRow = csPredPtr.advanced(by: pred * csRank)
        let hRow = ph.advanced(by: pos * csRank)
        var phProd = [Float](repeating: 0, count: csRank)
        for r in 0..<csRank { phProd[r] = Float(pRow[r]) * hRow[r] }

        var scores = [Float](repeating: -1e30, count: 16)
        var maxSc: Float = -1e30
        var bestK = 0
        for k in 0..<16 {
            let cid = Int(tids[pos * 16 + k])
            lastDraftCands[pos][k] = cid
            let sRow = csSuccPtr.advanced(by: cid * csRank)
            var edge: Float = 0.0
            for r in 0..<csRank { edge += phProd[r] * Float(sRow[r]) }
            let sc = tvals[pos * 16 + k] + edge
            scores[k] = sc
            if sc > maxSc { maxSc = sc; bestK = k }
        }

        if sampleTemp <= 1e-6 {
            lastDraftSelIdx[pos] = bestK
            pred = lastDraftCands[pos][bestK]
        } else {
            let invT = 1.0 / sampleTemp
            var sumQ: Float = 0.0
            for k in 0..<16 {
                let qv = expf((scores[k] - maxSc) * invT)
                lastDraftQ[pos][k] = qv
                sumQ += qv
            }
            let invSum = 1.0 / max(sumQ, 1e-12)
            for k in 0..<16 { lastDraftQ[pos][k] *= invSum }
            let u = rngUniform()
            var cum: Float = 0.0
            var sel = 15
            for k in 0..<16 {
                cum += lastDraftQ[pos][k]
                if u <= cum { sel = k; break }
            }
            lastDraftSelIdx[pos] = sel
            pred = lastDraftCands[pos][sel]
        }
        path[pos] = pred
    }

    let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    return (path, ms)
}

// MARK: - Sampling State & Lossless Speculative Rejection Sampling (Accelerate vDSP/vvexpf)
var rngState: UInt64 = 0x9E3779B97F4A7C15 ^ UInt64(CFAbsoluteTimeGetCurrent() * 1e6)
func rngUniform() -> Float {
    rngState ^= rngState >> 12
    rngState ^= rngState << 25
    rngState ^= rngState >> 27
    let v = rngState &* 2685821657736338717
    return Float(v >> 40) / Float(1 << 24)
}

var sampleTemp: Float = 0.0
var sampleTopP: Float = 0.95
var lastDraftCands = [[Int]]()
var lastDraftQ = [[Float]]()
var lastDraftSelIdx = [Int]()
var probBufA = [Float](repeating: 0, count: V)
var probBufB = [Float](repeating: 0, count: V)

// Computes sparse nucleus-filtered target distribution [(tokenId, prob)] in ~0.2 ms
func targetSparseDist(row: Int, temp: Float, topP: Float) -> [(Int, Float)] {
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: row * V)
    var maxV: Float = 0
    vDSP_maxv(lp, 1, &maxV, vDSP_Length(V))
    var negMax = -maxV
    vDSP_vsadd(lp, 1, &negMax, &probBufA, 1, vDSP_Length(V))
    var invT = 1.0 / temp
    vDSP_vsmul(probBufA, 1, &invT, &probBufB, 1, vDSP_Length(V))
    var n32 = Int32(V)
    vvexpf(&probBufA, &probBufB, &n32)
    var sumExp: Float = 0
    vDSP_sve(probBufA, 1, &sumExp, vDSP_Length(V))
    vDSP_vsdiv(probBufA, 1, &sumExp, &probBufB, 1, vDSP_Length(V))

    var sparse = [(Int, Float)]()
    sparse.reserveCapacity(256)
    var bestIdx = 0, bestP: Float = -1
    for i in 0..<V {
        let pv = probBufB[i]
        if pv > bestP { bestP = pv; bestIdx = i }
        if pv >= 1e-6 { sparse.append((i, pv)) }
    }
    if sparse.isEmpty { return [(bestIdx, 1.0)] }
    if topP < 0.9999 {
        sparse.sort { $0.1 > $1.1 }
        var cum: Float = 0.0
        var cut = sparse.count
        for i in 0..<sparse.count {
            cum += sparse[i].1
            if cum >= topP { cut = i + 1; break }
        }
        if cut < sparse.count { sparse.removeSubrange(cut..<sparse.count) }
    }
    var tot: Float = 0.0
    for item in sparse { tot += item.1 }
    let invTot = 1.0 / max(tot, 1e-12)
    for i in 0..<sparse.count { sparse[i].1 *= invTot }
    return sparse
}

func sampleFromSparse(_ dist: [(Int, Float)]) -> Int {
    let u = rngUniform()
    var cum: Float = 0.0
    for (tid, p) in dist {
        cum += p
        if u <= cum { return tid }
    }
    return dist.last!.0
}

func sampleLogits(row: Int) -> Int {
    if sampleTemp <= 1e-6 { return argmaxLogits(row: row) }
    return sampleFromSparse(targetSparseDist(row: row, temp: sampleTemp, topP: sampleTopP))
}

// Lossless speculative verification (greedy when temp==0, exact rejection + residual sampling when temp>0)
func verifyDraftTokens(guesses: [Int]) -> (good: Int, bonus: Int) {
    let G = guesses.count
    if sampleTemp <= 1e-6 {
        var good = G
        for i in 0..<G {
            if argmaxLogits(row: i) != guesses[i] { good = i; break }
        }
        return (good, argmaxLogits(row: good))
    }
    for i in 0..<G {
        let dist = targetSparseDist(row: i, temp: sampleTemp, topP: sampleTopP)
        let g = guesses[i]
        let qg = lastDraftQ[i][lastDraftSelIdx[i]]
        var pg: Float = 0.0
        for (tid, pv) in dist { if tid == g { pg = pv; break } }
        let acceptProb = min(1.0, pg / max(qg, 1e-12))
        if rngUniform() <= acceptProb {
            continue
        }
        // Rejected at i: sample bonus token from normalized max(0, p_target - q_draft)
        var resDist = [(Int, Float)]()
        resDist.reserveCapacity(dist.count)
        var resSum: Float = 0.0
        for (tid, pt) in dist {
            var qv: Float = 0.0
            for k in 0..<16 { if lastDraftCands[i][k] == tid { qv = lastDraftQ[i][k]; break } }
            let diff = pt - qv
            if diff > 0.0 { resDist.append((tid, diff)); resSum += diff }
        }
        if resSum > 1e-9 {
            let invR = 1.0 / resSum
            for j in 0..<resDist.count { resDist[j].1 *= invR }
            return (i, sampleFromSparse(resDist))
        }
        return (i, sampleFromSparse(dist))
    }
    // All G draft tokens accepted: sample bonus directly from position G
    return (G, sampleFromSparse(targetSparseDist(row: G, temp: sampleTemp, topP: sampleTopP)))
}

func argmaxLogits(row: Int) -> Int {
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: row * V)
    var best = 0, bv = lp[0]
    for i in 1..<V { if lp[i] > bv { bv = lp[i]; best = i } }
    return best
}

func cosineAndMaxErr(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>, _ n: Int) -> (cos: Double, maxErr: Float) {
    var dot = 0.0, na = 0.0, nb = 0.0
    var me: Float = 0.0
    for i in 0..<n {
        let av = Double(a[i]), bv = Double(b[i])
        dot += av * bv; na += av * av; nb += bv * bv
        let e = abs(a[i] - b[i])
        if e > me { me = e }
    }
    return (dot / (sqrt(na) * sqrt(nb) + 1e-12), me)
}

// MARK: - Persistent Interactive Streaming Daemon (--serve)
if serveMode {
    setbuf(stdout, nil)
    print(String(format: "READY %.1f %d", loadMs, maxSeq))
    var kvPos = 0
    var adaptiveMode = true
    var thinkBudget = 0
    var forceExitIds = [Int]()

    while let line = readLine() {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        if trimmed == "QUIT" { break }
        if trimmed == "RESET" {
            kvPos = 0
            print("OK")
            continue
        }
        if trimmed.hasPrefix("CONFIG ") {
            let parts = trimmed.split(separator: " ")
            for tok in parts.dropFirst() {
                let kv = tok.split(separator: "=", maxSplits: 1)
                guard kv.count == 2 else { continue }
                let k = String(kv[0]), v = String(kv[1])
                if k == "temp", let f = Float(v) { sampleTemp = f }
                else if k == "top_p", let f = Float(v) { sampleTopP = f }
                else if k == "adaptive", let b = Int(v) { adaptiveMode = (b != 0) }
                else if k == "think_budget", let n = Int(v) { thinkBudget = n }
                else if k == "seed", let u = UInt64(v), u != 0 { rngState = u }
                else if k == "force_ids" {
                    if v == "none" || v.isEmpty { forceExitIds = [] }
                    else { forceExitIds = v.split(separator: ",").compactMap { Int($0) } }
                }
            }
            print("OK")
            continue
        }
        if trimmed.hasPrefix("APPEND ") {
            let parts = trimmed.split(separator: " ")
            guard parts.count >= 4,
                  let maxNew = Int(parts[1]),
                  let guesses = Int(parts[2]) else {
                print("ERR bad_args")
                continue
            }
            var newIds = [Int]()
            newIds.reserveCapacity(parts.count - 3)
            for idx in 3..<parts.count {
                if let v = Int(parts[idx]) { newIds.append(v) }
            }
            guard !newIds.isEmpty else { print("ERR empty_prompt"); continue }

            // 1) Prefill prompt delta using 64x64 single-pass AMX
            let tPf0 = CFAbsoluteTimeGetCurrent()
            var offset = 0
            while offset < newIds.count {
                let chunk = min(8, newIds.count - offset)
                let isLast = (offset + chunk == newIds.count)
                let slice = Array(newIds[offset..<(offset + chunk)])
                _ = forwardTarget(slice, startPos: kvPos, runLM: isLast, allLogits: false, captureTaps: guesses > 0)
                if guesses > 0 { _ = dfIngestOnly(chunk, kvPos) }
                kvPos += chunk
                offset += chunk
            }
            let pfMs = (CFAbsoluteTimeGetCurrent() - tPf0) * 1000.0
            let firstTok = sampleLogits(row: 0)
            print(String(format: "PF %d %.1f", newIds.count, pfMs))
            print("TOK 0 0.0 0.0 \(firstTok)")

            var genCount = 1
            var last = firstTok
            var dfSteps = 0, t1Steps = 0
            var dfToks = 0, t1Toks = 0
            var draftMsSum = 0.0, verifyMsSum = 0.0, t1MsSum = 0.0
            var ingestS = 0, ingestStart = kvPos

            // Adaptive DF2 <-> T=1 state
            var inT1Streak = false
            var t1StreakRem = 0
            var t1TapCount = 0
            var t1TapStart = kvPos
            var emaTokPerStep = 3.6
            var lowStreak = 0

            // Think-budget tracker (detects `to=self` = 328, 19669 -> force `<|eom|>...to=user<|message|>`)
            var hdrIds = [firstTok]
            var inSelfThink = false
            var sawEom = (firstTok == 200007)
            var thinkToks = 0

            let isStop: (Int) -> Bool = { $0 == 200001 || $0 == 200008 }
            let updateThinkState: ([Int]) -> Void = { toks in
                for tid in toks {
                    if hdrIds.count < 4 {
                        hdrIds.append(tid)
                        if hdrIds.count >= 2 && hdrIds[0] == 328 && hdrIds[1] == 19669 {
                            inSelfThink = true
                        }
                    }
                    if tid == 200007 { sawEom = true }
                    if inSelfThink && !sawEom { thinkToks += 1 }
                }
            }

            let tDec0 = CFAbsoluteTimeGetCurrent()
            if !isStop(firstTok) {
                while genCount < maxNew && kvPos + max(guesses, 1) + 2 < maxSeq {
                    // Check think_budget cap before next decode step
                    if thinkBudget > 0 && inSelfThink && !sawEom && thinkToks >= thinkBudget && !forceExitIds.isEmpty {
                        if guesses > 0 {
                            if t1TapCount > 0 {
                                _ = dfIngestOnly(t1TapCount, t1TapStart)
                                t1TapCount = 0
                            }
                            if ingestS > 0 {
                                _ = dfIngestOnly(ingestS, ingestStart)
                                ingestS = 0
                            }
                        }
                        var inj = [last]
                        inj.append(contentsOf: forceExitIds)
                        _ = forwardTarget(inj, startPos: kvPos, runLM: true, allLogits: false, captureTaps: guesses > 0)
                        if guesses > 0 { _ = dfIngestOnly(inj.count, kvPos) }
                        kvPos += inj.count
                        let nxt = sampleLogits(row: 0)
                        var emitted = forceExitIds
                        emitted.append(nxt)
                        let tokStr = emitted.map(String.init).joined(separator: " ")
                        print("TOK 0 0.0 0.0 \(tokStr)")
                        genCount += emitted.count
                        last = nxt
                        sawEom = true
                        inT1Streak = false
                        lowStreak = 0
                        emaTokPerStep = 3.6
                        if isStop(nxt) { break }
                        continue
                    }

                    if guesses <= 0 || inT1Streak {
                        // Pure T=1 target decode (103.4 GB/s) — capture taps if we'll return to DFlash-2
                        let wantTaps = (guesses > 0)
                        if wantTaps && t1TapCount == 0 { t1TapStart = kvPos }
                        let vms = forwardTarget([last], startPos: kvPos, runLM: true, allLogits: false,
                                                captureTaps: wantTaps, tapDstRow: t1TapCount)
                        kvPos += 1
                        t1MsSum += vms
                        t1Steps += 1
                        let nxt = sampleLogits(row: 0)
                        genCount += 1
                        t1Toks += 1
                        last = nxt
                        if wantTaps { t1TapCount += 1 }
                        updateThinkState([nxt])
                        print(String(format: "TOK -1 0.0 %.1f %d", vms, nxt))
                        if isStop(nxt) { break }
                        if inT1Streak {
                            t1StreakRem -= 1
                            if t1StreakRem <= 0 || t1TapCount >= 48 {
                                ingestS = t1TapCount
                                ingestStart = t1TapStart
                                t1TapCount = 0
                                inT1Streak = false
                                lowStreak = 0
                                emaTokPerStep = 3.2
                            }
                        }
                    } else {
                        // Lossless DFlash-2 speculative decode (greedy or rejection-sampled)
                        let (guess, dms) = dfPropose(anchorTok: last, guesses: guesses,
                                                     ingestS: ingestS, ctxStartPos: ingestStart, totalCtxAfter: kvPos)
                        var verToks = [last]
                        verToks.append(contentsOf: guess)
                        let vms = forwardTarget(verToks, startPos: kvPos, runLM: true, allLogits: true, captureTaps: true)
                        draftMsSum += dms
                        verifyMsSum += vms
                        dfSteps += 1

                        let (good, bonus) = verifyDraftTokens(guesses: guess)
                        var emitted = [Int]()
                        emitted.reserveCapacity(good + 1)
                        var hitStop = false
                        for i in 0..<good {
                            emitted.append(guess[i])
                            if isStop(guess[i]) { hitStop = true; break }
                        }
                        if !hitStop {
                            emitted.append(bonus)
                            if isStop(bonus) { hitStop = true }
                        }

                        let acceptedPrefix = hitStop ? max(1, emitted.count - 1) : (good + 1)
                        ingestS = acceptedPrefix
                        ingestStart = kvPos
                        kvPos += acceptedPrefix
                        genCount += emitted.count
                        dfToks += emitted.count
                        last = emitted.last!
                        updateThinkState(emitted)

                        let tokStr = emitted.map(String.init).joined(separator: " ")
                        print(String(format: "TOK %d %.1f %.1f %@", good, dms, vms, tokStr))
                        if hitStop { break }

                        if adaptiveMode {
                            let stepToks = Double(good + 1)
                            emaTokPerStep = 0.65 * emaTokPerStep + 0.35 * stepToks
                            if good <= 1 { lowStreak += 1 } else { lowStreak = 0 }
                            if emaTokPerStep < 2.8 && lowStreak >= 2 {
                                // Flush accepted taps into DFlash-2 KV and switch to fast T=1 streak
                                _ = dfIngestOnly(ingestS, ingestStart)
                                ingestS = 0
                                inT1Streak = true
                                t1StreakRem = 12
                                t1TapCount = 0
                                t1TapStart = kvPos
                            }
                        }
                    }
                }
                // Keep DFlash-2 KV cache 100% synced with target kvPos for multi-turn continuation
                if guesses > 0 {
                    if t1TapCount > 0 { _ = dfIngestOnly(t1TapCount, t1TapStart) }
                    else if ingestS > 0 { _ = dfIngestOnly(ingestS, ingestStart) }
                }
            }
            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
            let avgTok = dfSteps > 0 ? Double(dfToks) / Double(dfSteps) : 1.0
            let avgD = dfSteps > 0 ? draftMsSum / Double(dfSteps) : 0.0
            let avgV = dfSteps > 0 ? verifyMsSum / Double(dfSteps) : (t1Steps > 0 ? t1MsSum / Double(t1Steps) : 0.0)
            print(String(format: "DONE %d %d %.1f %d %.2f %.1f %.1f %d", kvPos, genCount, decMs, dfSteps, avgTok, avgD, avgV, t1Steps))
        }
    }
    exit(0)
}

// MARK: - Run Full End-to-End Parity + Speculative Decoding Benchmark
let rdata = try Data(contentsOf: URL(fileURLWithPath: refPath))
rdata.withUnsafeBytes { raw in
    var off = 0
    func readI32() -> Int { let v = raw.load(fromByteOffset: off, as: Int32.self); off += 4; return Int(v) }
    let nPrompt  = readI32()
    let refG     = readI32()
    let nRefOut  = readI32()
    var promptIds = [Int](repeating: 0, count: nPrompt)
    for i in 0..<nPrompt { promptIds[i] = readI32() }
    var refStep1G = [Int](repeating: 0, count: refG)
    for i in 0..<refG { refStep1G[i] = readI32() }
    var refOut = [Int](repeating: 0, count: nRefOut)
    for i in 0..<nRefOut { refOut[i] = readI32() }
    let refHCtxLast = raw.baseAddress!.advanced(by: off).assumingMemoryBound(to: Float.self); off += d * 4
    let refDraftH   = raw.baseAddress!.advanced(by: off).assumingMemoryBound(to: Float.self); off += refG * d * 4

    func runSpeculative(guesses: Int, maxNew: Int, checkParity: Bool) {
        // 1) Prefill prompt in chunks of 64, ingesting context taps into DFlash-2 KV on the fly
        let tPf0 = CFAbsoluteTimeGetCurrent()
        var pos = 0
        var lastChunkLen = 0
        while pos < nPrompt {
            let chunk = min(8, nPrompt - pos)
            let isLast = (pos + chunk == nPrompt)
            let slice = Array(promptIds[pos..<(pos + chunk)])
            _ = forwardTarget(slice, startPos: pos, runLM: isLast, allLogits: false, captureTaps: true)
            _ = dfIngestOnly(chunk, pos)
            lastChunkLen = chunk
            pos += chunk
        }
        let pfSec = CFAbsoluteTimeGetCurrent() - tPf0
        let firstTok = argmaxLogits(row: 0)

        if checkParity {
            let hcPtr = dfCtxBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: (lastChunkLen - 1) * d)
            let (cHC, eHC) = cosineAndMaxErr(hcPtr, refHCtxLast, d)
            print(String(format: "\n=== [DFlash-2 Native Metal Parity Check (W=%d, %d prompt tok)] ===", guesses + 1, nPrompt))
            print(String(format: "  Prefill (%d tok + DF2 ingest): %.2fs (%.1f tok/s)", nPrompt, pfSec, Double(nPrompt) / pfSec))
            print(String(format: "  DFlash-2 h_ctx_last          : Cosine %.6f | MaxErr %.5f", cHC, eHC))
        }

        // 2) Speculative decoding loop
        var out = [firstTok]
        var last = firstTok
        var totalCtx = nPrompt
        var ingestS = 0
        var ingestStart = nPrompt

        var draftMsSum = 0.0, verifyMsSum = 0.0
        var steps = 0, totalAcc = 0
        var accList = [Int]()

        let tDec0 = CFAbsoluteTimeGetCurrent()
        while out.count < maxNew {
            let (guess, dms) = dfPropose(anchorTok: last, guesses: guesses,
                                         ingestS: ingestS, ctxStartPos: ingestStart, totalCtxAfter: totalCtx)
            if checkParity && steps == 0 {
                let dhPtr = dfFinalHBuf.contents().assumingMemoryBound(to: Float.self)
                let (cDH, eDH) = cosineAndMaxErr(dhPtr, refDraftH, guesses * d)
                print(String(format: "  DFlash-2 draft_h[0..%d]      : Cosine %.6f | MaxErr %.5f", guesses - 1, cDH, eDH))
                print("  Step-1 Guesses               : \(guess) (Ref: \(refStep1G)) \(guess == refStep1G ? "EXACT MATCH" : "DIFF")")
            }

            // Target batched verification of W = guesses + 1 tokens ([last] + guess)
            var verToks = [last]
            verToks.append(contentsOf: guess)
            let vms = forwardTarget(verToks, startPos: pos, runLM: true, allLogits: true, captureTaps: true)

            draftMsSum += dms
            verifyMsSum += vms

            var good = guesses
            for i in 0..<guesses {
                if argmaxLogits(row: i) != guess[i] { good = i; break }
            }
            let bonus = argmaxLogits(row: good)

            // Accept `good` draft tokens + 1 bonus token; rollback target KV pointer in O(1)!
            for i in 0..<good { out.append(guess[i]) }
            out.append(bonus)
            last = bonus

            // Next DFlash-2 step ingests the `good + 1` accepted target taps from `tapsBuf[0..good]`!
            ingestS = good + 1
            ingestStart = pos
            pos += good + 1
            totalCtx += good + 1

            steps += 1
            totalAcc += good
            accList.append(good)
            if out.contains(200001) || out.contains(200008) { break }
        }
        let decSec = CFAbsoluteTimeGetCurrent() - tDec0
        let genCount = out.count - 1
        let tps = Double(genCount) / decSec
        let avgTok = Double(genCount) / Double(steps)
        let avgD = draftMsSum / Double(steps)
        let avgV = verifyMsSum / Double(steps)

        let nCmp = min(out.count, nRefOut)
        var exact = 0, firstDiff = -1
        for i in 0..<nCmp {
            if out[i] == refOut[i] { exact += 1 }
            else if firstDiff == -1 { firstDiff = i }
        }

        print(String(format: "  [Native DFlash-2 W=%2d (G=%2d)] %3d tok in %5.2fs = %5.2f tok/s | avg=%.2f tok/step (acc=%.2f/%d) | Draft=%4.1fms Verify=%5.1fms | Lossless=%d/%d (diff=%d)",
                             guesses + 1, guesses, out.count, decSec, tps, avgTok, Double(totalAcc)/Double(steps), guesses, avgD, avgV, exact, nCmp, firstDiff))
        if checkParity {
            print("  Per-step accs: \(accList)")
            if accList.count > 40 {
                let head = accList.prefix(39)
                let tail = accList.dropFirst(39)
                let hAvg = 1.0 + Double(head.reduce(0, +)) / Double(head.count)
                let tAvg = 1.0 + Double(tail.reduce(0, +)) / Double(tail.count)
                let stepMs = avgD + avgV
                print(String(format: "  Phase Split  : Preamble(steps 0..38)=%.2f tok/step (%.1f tok/s) | Code Body(steps 39..%d)=%.2f tok/step (%.1f tok/s)",
                                     hAvg, hAvg * 1000.0 / stepMs, accList.count - 1, tAvg, tAvg * 1000.0 / stepMs))
            }
            if !outTokensPath.isEmpty {
                var i32 = out.map { Int32($0) }
                let data = Data(bytes: &i32, count: i32.count * 4)
                try? data.write(to: URL(fileURLWithPath: outTokensPath))
            }
        }
    }

    runSpeculative(guesses: refG, maxNew: maxTokens, checkParity: true)
    if runSweep {
        print("\n=== [Native Metal DFlash-2 Width Sweep (W = 4, 8, 12, 16 | 128 tok lossless)] ===")
        for g in [3, 7, 11, 15] {
            runSpeculative(guesses: g, maxNew: 128, checkParity: false)
        }
    }
}
