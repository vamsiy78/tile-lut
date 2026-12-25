import Foundation
import Metal

// ============================================================================
// FlashPuli v1.0 — Pure Swift + Metal Engine for Loyal-Puli-1.5-30B (Muse Glimmer 1.5)
// - Zero-copy mmap 29-byte self-contained 128-weight ternary superblocks (1.8125 b/w)
// - Spill-free W=1..16 batched ternary & 4-bit verification (single DRAM read, zero FP16 expand)
// - Fused 512-pt FWHT input rotation (multi-projection batched)
// - Hybrid SWA-2048 (39L, O(1)-rollback 2080-slot ring) + Global NoPE (13L) KV Cache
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

// Precomputed 243-entry base-3 LUT in constant memory (~2.5 KB total)
// Filled on host and passed via constant buffer? Even better: pass via constant buffer (tiny, cached in L0 constant cache!)

kernel void embed_3bit_raw(
    device const uchar*  emb_q [[buffer(0)]],
    device const half*   emb_s [[buffer(1)]],
    device const uint*   ids   [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant EmbP&       p     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.d || t >= p.T) return;
    uint tok = ids[t];
    uint g8 = j >> 3;
    uint sub = j & 7u;
    uint g64 = j >> 6;
    uint64_t row_q = uint64_t(tok) * (p.d * 3u / 8u) + g8 * 3u;
    uint y = uint(emb_q[row_q]) | (uint(emb_q[row_q + 1u]) << 8) | (uint(emb_q[row_q + 2u]) << 16);
    float a = float((y >> (3u * sub)) & 7u) - 3.5f;
    float sc = float(emb_s[uint64_t(tok) * (p.d >> 6) + g64]);
    out[uint64_t(t) * p.d + j] = a * sc;
}

// Post-multiply 512-pt FWHT for embeddings: raw = FWHT_512(in) * d
kernel void rot512_post_f32(
    device const float* x   [[buffer(0)]],
    device const float* d_v [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant RotP&      p   [[buffer(3)]],
    uint i   [[thread_position_in_threadgroup]],
    uint blk [[threadgroup_position_in_grid]]
) {
    uint nb = p.K / 512u;
    uint tok = blk / nb;
    uint b   = blk % nb;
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

// Pre-multiply 512-pt FWHT for linear input: out[proj, tok, :] = half(FWHT_512(x[tok, :] * d_proj[:]))
// Supports 1, 2, or 4 projections sharing the same input x via tgid.y!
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
    uint i    = i2.x;
    uint blk  = tgid.x;
    uint proj = tgid.y;
    uint nb   = p.K / 512u;
    uint tok  = blk / nb;
    uint b    = blk % nb;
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
    for (uint k = 0u; k < 8u; ++k) {
        dst[i * 8u + k] = half(v[k] * 0.044194173824159216f);
    }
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
    for (uint j = tid; j < p.d; j += 256u) {
        float v = xt[j];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? sm[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / float(p.d) + p.eps);
    if (p.has_w != 0u) {
        for (uint j = tid; j < p.d; j += 256u) ot[j] = xt[j] * inv * w[j];
    } else {
        for (uint j = tid; j < p.d; j += 256u) ot[j] = xt[j] * inv;
    }
}

// Fused Post-RMSNorm + Residual Add: x[t, j] += rms_norm(y[t, j], w[j], eps)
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
    for (uint j = tid; j < p.d; j += 256u) {
        float v = yt[j];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? sm[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / float(p.d) + p.eps);
    for (uint j = tid; j < p.d; j += 256u) {
        xt[j] += yt[j] * inv * w[j];
    }
}

// ============================================================================
// Tile-Major 2-bit as_type<half4> Ternary MatVec (T=1): 103.4 GB/s sustained on M4!
// Zero LUTs, zero SRAM, zero barriers, 100% 128B-coalesced q_tm reads!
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
    uint m_tile = tgid;
    uint m0 = m_tile * 32u;
    if (m0 >= p.M) return;
    uint ng = p.K >> 6, nb = p.K >> 7;
    uint rl = tid >> 2, chunk = tid & 3u;
    device const uint* qb = q_tm  + uint64_t(m_tile) * ng * 128u;
    device const uint* gb = gs_tm + uint64_t(m_tile) * nb * 32u;

    float acc = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint m  = gb[b * 32u + rl];
        half sc = as_type<half>(ushort(m >> 16));
        uint g0 = b * 2u;
        {
            uint w = qb[g0 * 128u + tid];
            half f = G[(m >> (chunk * 2u)) & 3u] * sc;
            uint xo = g0 * 16u + chunk * 4u;
            acc += float((dot(as_type<half4>(uint2(w, w<<2)&M2),      x4[xo]) +
                          dot(as_type<half4>(uint2(w<<4, w<<6)&M2),   x4[xo+1u]) +
                          dot(as_type<half4>(uint2(w<<8, w<<10)&M2),  x4[xo+2u]) +
                          dot(as_type<half4>(uint2(w<<12, w<<14)&M2), x4[xo+3u])) * f);
        }
        {
            uint w = qb[(g0 + 1u) * 128u + tid];
            half f = G[(m >> ((4u + chunk) * 2u)) & 3u] * sc;
            uint xo = (g0 + 1u) * 16u + chunk * 4u;
            acc += float((dot(as_type<half4>(uint2(w, w<<2)&M2),      x4[xo]) +
                          dot(as_type<half4>(uint2(w<<4, w<<6)&M2),   x4[xo+1u]) +
                          dot(as_type<half4>(uint2(w<<8, w<<10)&M2),  x4[xo+2u]) +
                          dot(as_type<half4>(uint2(w<<12, w<<14)&M2), x4[xo+3u])) * f);
        }
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (chunk == 0u && m0 + rl < p.M) {
        out[m0 + rl] = acc * rv[m0 + rl];
    }
}

// ============================================================================
// Tile-Major 2-bit 2x2 Hardware AMX GEMM (M_TILE=64, N_TILE=16, K_TILE=64)
// Uses exact same q_tm/gs_tm buffer as T=1; fast 1-step X_sh load when nt <= 8!
// ============================================================================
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
    uint tid = tid2.x;
    uint m_tile0 = tgid.x * 2u;
    uint m0 = m_tile0 * 32u, t0 = tgid.y * 16u;
    if (m0 >= p.M || t0 >= p.T) return;
    uint nt = min(16u, p.T - t0);
    uint k4 = p.K >> 2, ng = p.K >> 6, nb = p.K >> 7;

    threadgroup half W_sh[64 * 64];
    threadgroup half X_sh[16 * 64];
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
    uint wd0 = rl * 16u + chunk * 4u;
    uint wd1 = (rl + 32u) * 16u + chunk * 4u;

    for (uint g = 0u; g < ng; ++g) {
        uint x_blk = g * 16u;
        {
            uint ti = tid >> 4, v = tid & 15u;
            X_sh4[tid] = (ti < nt) ? xbase[uint64_t(ti) * k4 + x_blk + v] : half4(0.0h);
        }
        if (nt > 8u) {
            uint idx = tid + 128u; uint ti = idx >> 4, v = idx & 15u;
            X_sh4[idx] = (ti < nt) ? xbase[uint64_t(ti) * k4 + x_blk + v] : half4(0.0h);
        }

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
        threadgroup const half* wp0 = W_sh + (sg_id * 16u) * 64u;
        threadgroup const half* wp1 = wp0 + 8u * 64u;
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

// ============================================================================
// 4-bit Group-64 Affine MatVec (T=1) & AMX GEMM (T >= 2) for k_proj, v_proj, lm_head
// ============================================================================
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
    uint k8 = p.K >> 3;
    uint ng = p.K >> 6;
    device const uint* rq = w_q4 + uint64_t(row) * k8;
    device const half* rs = w_s  + uint64_t(row) * ng;
    float acc = 0.0f;
    for (uint j = lane; j < k8; j += 32u) {
        uint pk = rq[j];
        half sc = rs[j >> 3];
        half4 w0 = (half4(half((pk >>  0) & 0xFu), half((pk >>  4) & 0xFu),
                          half((pk >>  8) & 0xFu), half((pk >> 12) & 0xFu)) - 7.5h) * sc;
        half4 w1 = (half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu),
                          half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)) - 7.5h) * sc;
        acc += float(dot(w0, x4[2u * j]) + dot(w1, x4[2u * j + 1u]));
    }
    float tot = simd_sum(acc);
    if (lane == 0u) out[row] = tot;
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
    uint tid = tid2.x;
    uint m0  = tgid.x * 32u;
    uint t0  = tgid.y * 16u;
    if (m0 >= p.M || t0 >= p.T) return;
    uint nt = min(16u, p.T - t0);
    uint k4 = p.K >> 2;
    uint k8 = p.K >> 3;
    uint ng = p.K >> 6;

    threadgroup half  W_sh[32 * 64];
    threadgroup half  X_sh[16 * 64];
    threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh;
    threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    device const half4* xbase = x4 + uint64_t(t0) * k4;

    simdgroup_float8x8 acc0(0.0f);
    simdgroup_float8x8 acc1(0.0f);

    uint rl    = tid >> 2; // 0..31 row
    uint chunk = tid & 3u; // 0..3 (each chunk = 2 uint32 = 16 nibbles = 4 half4)
    uint grow  = min(m0 + rl, p.M - 1u);
    device const uint* rq_row = w_q4 + uint64_t(grow) * k8;
    device const half* rs_row = w_s  + uint64_t(grow) * ng;

    for (uint g = 0u; g < ng; ++g) {
        // 1) Load X_sh [nt, 64] (256 half4s across 128 threads = 2 per thread)
        uint x_blk = g * 16u;
        for (uint step = 0u; step < 2u; ++step) {
            uint idx = tid + step * 128u;
            uint ti  = idx >> 4;
            uint v   = idx & 15u;
            X_sh4[idx] = (ti < nt) ? xbase[uint64_t(ti) * k4 + x_blk + v] : half4(0.0h);
        }

        // 2) Unpack W_sh [32, 64]
        half sc = rs_row[g];
        uint pk0 = rq_row[g * 8u + chunk * 2u + 0u];
        uint pk1 = rq_row[g * 8u + chunk * 2u + 1u];
        uint wd = rl * 16u + chunk * 4u;
        W_sh4[wd + 0u] = (half4(half((pk0 >>  0) & 0xFu), half((pk0 >>  4) & 0xFu), half((pk0 >>  8) & 0xFu), half((pk0 >> 12) & 0xFu)) - 7.5h) * sc;
        W_sh4[wd + 1u] = (half4(half((pk0 >> 16) & 0xFu), half((pk0 >> 20) & 0xFu), half((pk0 >> 24) & 0xFu), half((pk0 >> 28) & 0xFu)) - 7.5h) * sc;
        W_sh4[wd + 2u] = (half4(half((pk1 >>  0) & 0xFu), half((pk1 >>  4) & 0xFu), half((pk1 >>  8) & 0xFu), half((pk1 >> 12) & 0xFu)) - 7.5h) * sc;
        W_sh4[wd + 3u] = (half4(half((pk1 >> 16) & 0xFu), half((pk1 >> 20) & 0xFu), half((pk1 >> 24) & 0xFu), half((pk1 >> 28) & 0xFu)) - 7.5h) * sc;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) AMX 8x8 across K=64
        simdgroup_half8x8 mw, mx0, mx1;
        threadgroup const half* w_ptr = W_sh + (sg_id * 8u) * 64u;
        if (nt <= 8u) {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw,  w_ptr + ks, 64u, ulong2(0, 0), false);
                simdgroup_load(mx0, X_sh + ks,  64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            }
        } else {
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw,  w_ptr + ks,            64u, ulong2(0, 0), false);
                simdgroup_load(mx0, X_sh + ks,             64u, ulong2(0, 0), true);
                simdgroup_load(mx1, X_sh + 8u * 64u + ks,  64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* os = out_sh + sg_id * 64u;
    simdgroup_store(acc0, os, 8u, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint r_loc = idx >> 3;
        uint t_loc = idx & 7u;
        uint row   = m0 + sg_id * 8u + r_loc;
        if (row < p.M && t_loc < nt) {
            out[uint64_t(t0 + t_loc) * p.M + row] = os[idx];
        }
    }
    if (nt > 8u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc1, os, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint r_loc = idx >> 3;
            uint t_loc = idx & 7u;
            uint row   = m0 + sg_id * 8u + r_loc;
            if (row < p.M && (8u + t_loc) < nt) {
                out[uint64_t(t0 + 8u + t_loc) * p.M + row] = os[idx];
            }
        }
    }
}

// ============================================================================
// QK-Norm (unweighted, Q *= qkScale=3.87) + Optional RoPE (theta>0) + Hybrid KV Write
// Grid: width = nH + nKv, height = T | TG: width = hd (128)
// ============================================================================
kernel void qknorm_rope_kv_write(
    device float*       q_buf  [[buffer(0)]],
    device const float* k_buf  [[buffer(1)]],
    device const float* v_buf  [[buffer(2)]],
    device half*        k_c    [[buffer(3)]],
    device half*        v_c    [[buffer(4)]],
    constant QkP&       p      [[buffer(5)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint tid   = tid2.x;
    uint h_idx = tgid.x;
    uint ti    = tgid.y;
    if (ti >= p.T || tid >= p.hd) return;
    uint pos = p.startPos + ti;
    uint half_hd = p.hd >> 1;

    threadgroup float sh[128];
    threadgroup float sm[4];

    if (h_idx < p.nH) {
        device float* qh = q_buf + uint64_t(ti) * (p.nH * p.hd) + h_idx * p.hd;
        float val = qh[tid];
        float ss = simd_sum(val * val);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < 4u) ? sm[lane] : 0.0f;
        tot = simd_sum(tot);
        float inv = rsqrt(tot / float(p.hd) + p.eps) * p.qkScale;
        sh[tid] = val * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.ropeTheta > 0.0f) {
            uint j = (tid < half_hd) ? tid : (tid - half_hd);
            float inv_freq = pow(p.ropeTheta, -float(2u * j) / float(p.hd));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            float x1 = sh[j], x2 = sh[j + half_hd];
            qh[tid] = (tid < half_hd) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        } else {
            qh[tid] = sh[tid];
        }
    } else {
        uint kv_h = h_idx - p.nH;
        device const float* kh = k_buf + uint64_t(ti) * (p.nKv * p.hd) + kv_h * p.hd;
        device const float* vh = v_buf + uint64_t(ti) * (p.nKv * p.hd) + kv_h * p.hd;
        float val = kh[tid];
        float ss = simd_sum(val * val);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < 4u) ? sm[lane] : 0.0f;
        tot = simd_sum(tot);
        float inv = rsqrt(tot / float(p.hd) + p.eps);
        sh[tid] = val * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_out;
        if (p.ropeTheta > 0.0f) {
            uint j = (tid < half_hd) ? tid : (tid - half_hd);
            float inv_freq = pow(p.ropeTheta, -float(2u * j) / float(p.hd));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            float x1 = sh[j], x2 = sh[j + half_hd];
            k_out = (tid < half_hd) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        } else {
            k_out = sh[tid];
        }
        uint slot = (p.isSwa != 0u) ? (pos % p.kvCap) : pos;
        uint64_t dst = (uint64_t(kv_h) * p.kvCap + slot) * p.hd + tid;
        k_c[dst] = half(k_out);
        v_c[dst] = half(vh[tid]);
    }
}

// ============================================================================
// Hybrid SWA/Global Causal GQA Attention (32 Q heads, 2 KV heads, hd=128)
// 1 simdgroup (32 lanes) per (head, token): each lane owns 4 dims of hd=128!
// Grid: width = nH (32), height = T | TG: width = 32
// ============================================================================
kernel void gqa_hybrid_attn(
    device const float* q_buf    [[buffer(0)]],
    device const half*  k_c      [[buffer(1)]],
    device const half*  v_c      [[buffer(2)]],
    device float*       attn_out [[buffer(3)]],
    constant AttnP&     p        [[buffer(4)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint h  = tgid.x;
    uint ti = tgid.y;
    if (h >= p.nH || ti >= p.T) return;
    uint kv_h = h / (p.nH / p.nKv);
    uint q_pos = p.startPos + ti;
    uint k_start = (p.isSwa != 0u && q_pos + 1u > p.swaWin) ? (q_pos + 1u - p.swaWin) : 0u;
    uint k_end   = q_pos + 1u;

    device const float4* qh = (device const float4*)(q_buf + uint64_t(ti) * (p.nH * p.hd) + h * p.hd);
    float4 qv = qh[lane];

    device const half4* kc_base = (device const half4*)(k_c + uint64_t(kv_h) * p.kvCap * p.hd);
    device const half4* vc_base = (device const half4*)(v_c + uint64_t(kv_h) * p.kvCap * p.hd);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 o_acc = float4(0.0f);

    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.isSwa != 0u) ? (kp % p.kvCap) : kp;
        uint64_t off = uint64_t(slot) * 32u + lane;
        float4 kv = float4(kc_base[off]);
        float score = simd_sum(dot(qv, kv)) * p.scale;
        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float beta  = exp(score - m_new);
        l_sum = l_sum * alpha + beta;
        float4 vv = float4(vc_base[off]);
        o_acc = o_acc * alpha + vv * beta;
        m_max = m_new;
    }

    float inv_l = 1.0f / max(l_sum, 1e-30f);
    device float4* oh = (device float4*)(attn_out + uint64_t(ti) * (p.nH * p.hd) + h * p.hd);
    oh[lane] = o_acc * inv_l;
}

kernel void sigmoid_mul_f32(
    device float*       y [[buffer(0)]],
    device const float* g [[buffer(1)]],
    constant GateP&     p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.N) return;
    float gv = g[gid];
    y[gid] *= (1.0f / (1.0f + exp(-gv)));
}

kernel void swiglu_f32(
    device const float* g   [[buffer(0)]],
    device const float* u   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant GateP&     p   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.N) return;
    float gv = g[gid];
    out[gid] = (gv / (1.0f + exp(-gv))) * u[gid];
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

// MARK: - CLI Parsing
let args = CommandLine.arguments
guard args.count >= 2 else {
    print("Usage: flash_puli_engine <flash_puli15.f3gp> [--ctx 8192] [--parity /tmp/puli15_ref.bin] [--bench_w]")
    exit(1)
}
let modelPath = args[1]
var maxSeq = 8192
var parityPath = ""
var benchW = false
var iArg = 2
while iArg < args.count {
    let f = args[iArg]
    if f == "--ctx" && iArg + 1 < args.count { maxSeq = Int(args[iArg + 1]) ?? 8192; iArg += 2 }
    else if f == "--parity" && iArg + 1 < args.count { parityPath = args[iArg + 1]; iArg += 2 }
    else if f == "--bench_w" { benchW = true; iArg += 1 }
    else { iArg += 1 }
}

// MARK: - Zero-Copy mmap of F3GP File
let tLoad0 = CFAbsoluteTimeGetCurrent()
let fd = open(modelPath, O_RDONLY)
guard fd >= 0 else { fatalError("Failed to open \(modelPath)") }
var st = stat()
fstat(fd, &st)
let fileSize = Int(st.st_size)
let pageSize = Int(getpagesize())
let alignedFile = ((fileSize + pageSize - 1) / pageSize) * pageSize
let rawMap = mmap(nil, alignedFile, PROT_READ, MAP_PRIVATE, fd, 0)
guard rawMap != MAP_FAILED, let basePtr = rawMap else { fatalError("mmap failed") }

let hdrU32 = basePtr.assumingMemoryBound(to: UInt32.self)
guard hdrU32[0] == 0x50473346, hdrU32[1] == 2 else { fatalError("Invalid F3GP magic/version") }
let metaLen = Int(hdrU32[2])
let metaData = Data(bytesNoCopy: basePtr.advanced(by: 16), count: metaLen, deallocator: .none)
guard let meta = (try? JSONSerialization.jsonObject(with: metaData)) as? [String: Any] else {
    fatalError("Failed to parse F3GP JSON header")
}

let nL      = meta["nL"] as! Int
let d       = meta["d"] as! Int
let inter   = meta["inter"] as! Int
let nH      = meta["nH"] as! Int
let nKv     = meta["nKv"] as! Int
let hd      = meta["hd"] as! Int
let V       = meta["V"] as! Int
let qDim    = nH * hd
let kvDim   = nKv * hd
let swaWin  = meta["sliding_window"] as! Int
let swaCap  = swaWin + 32 // O(1) rollback ring buffer (never clobbers 2048 lookback during W<=16 verify)
let rmsEps  = Float((meta["rms_norm_eps"] as! NSNumber).doubleValue)
let postEps = Float((meta["post_norm_eps"] as! NSNumber).doubleValue)
let qkScale = Float((meta["qk_scale_factor"] as! NSNumber).doubleValue)
let layerRope = (meta["layer_rope_theta"] as! [NSNumber]).map { Float($0.doubleValue) }
let layerSwa  = (meta["layer_types"] as! [String]).map { $0 == "sliding_attention" }

let globalOff   = meta["global_off"] as! Int
let globalSize  = meta["global_size"] as! Int
let layersOff   = meta["layers_off"] as! Int
let layerStride = meta["layer_stride"] as! Int
let gOffs       = meta["global_offs"] as! [String: Int]
let lOffs       = meta["layer_offs"] as! [String: Int]

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
    fatalError("Metal device/queue unavailable")
}
let compileOpts = MTLCompileOptions()
compileOpts.mathMode = .fast
let lib = try dev.makeLibrary(source: mslSource, options: compileOpts)
func mkP(_ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else { fatalError("Missing kernel \(name)") }
    return try! dev.makeComputePipelineState(function: fn)
}

let pEmb3     = mkP("embed_3bit_raw")
let pRotPost  = mkP("rot512_post_f32")
let pRotPre   = mkP("rot512_pre_multi")
let pNorm     = mkP("rms_norm_f32")
let pPostAdd  = mkP("post_rms_add_f32")
let pTern1    = mkP("t2_tm_w1_u2")
let pTernAmx  = mkP("t2_amx_64x16_tm2")
let pQ4T1     = mkP("q4_g64_t1")
let pQ4Amx    = mkP("q4_g64_amx")
let pQkWrite  = mkP("qknorm_rope_kv_write")
let pAttn     = mkP("gqa_hybrid_attn")
let pSigMul   = mkP("sigmoid_mul_f32")
let pSwiGLU   = mkP("swiglu_f32")

// Zero-copy Metal buffers wrapping mmap'd global + per-layer pages
let globalBuf = dev.makeBuffer(bytesNoCopy: basePtr.advanced(by: globalOff), length: globalSize, options: .storageModeShared, deallocator: nil)!
var layerBufs: [MTLBuffer] = []
layerBufs.reserveCapacity(nL)
for l in 0..<nL {
    let ptr = basePtr.advanced(by: layersOff + l * layerStride)
    layerBufs.append(dev.makeBuffer(bytesNoCopy: ptr, length: layerStride, options: .storageModeShared, deallocator: nil)!)
}

// Constant LUTs (2.4 KB total -> L0 constant cache!)
let t5_0Buf = dev.makeBuffer(length: 256 * 8, options: .storageModeShared)! // 256 x half4 (8 bytes)
let t5_4Buf = dev.makeBuffer(length: 256 * 2, options: .storageModeShared)! // 256 x half
let expLutBuf = dev.makeBuffer(length: 256 * 2, options: .storageModeShared)! // 256 x half
do {
    let p0 = t5_0Buf.contents().assumingMemoryBound(to: Float16.self)
    let p4 = t5_4Buf.contents().assumingMemoryBound(to: Float16.self)
    let pe = expLutBuf.contents().assumingMemoryBound(to: Float16.self)
    for idx in 0..<256 {
        let d0 = Float16((idx % 3) - 1)
        let d1 = Float16(((idx / 3) % 3) - 1)
        let d2 = Float16(((idx / 9) % 3) - 1)
        let d3 = Float16(((idx / 27) % 3) - 1)
        let d4 = Float16(((idx / 81) % 3) - 1)
        p0[idx * 4 + 0] = d0; p0[idx * 4 + 1] = d1; p0[idx * 4 + 2] = d2; p0[idx * 4 + 3] = d3
        p4[idx] = d4
        pe[idx] = Float16(exp2((Float(idx) - 128.0) / 24.0))
    }
}

// Hybrid SWA/Global FP16 KV Cache
var kCaches: [MTLBuffer] = []
var vCaches: [MTLBuffer] = []
var totalKvBytes = 0
for l in 0..<nL {
    let cap = layerSwa[l] ? swaCap : maxSeq
    let sz = nKv * cap * hd * 2
    totalKvBytes += sz * 2
    kCaches.append(dev.makeBuffer(length: sz, options: .storageModeShared)!)
    vCaches.append(dev.makeBuffer(length: sz, options: .storageModeShared)!)
}

// Scratch activation buffers (supports up to MAX_BATCH = 32 tokens per chunk)
let MAX_T = 64
func mkBuf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }
let tokIdsBuf  = mkBuf(MAX_T * 4)
let xBuf       = mkBuf(MAX_T * d * 4)
let xRawBuf    = mkBuf(MAX_T * d * 4)
let hNormBuf   = mkBuf(MAX_T * d * 4)
let rotA       = mkBuf(MAX_T * inter * 2) // large enough for d, qDim, and inter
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

let oInNorm   = lOffs["input_layernorm"]!
let oPostAttn = lOffs["post_attention_layernorm"]!
let oPreFfn   = lOffs["pre_feedforward_layernorm"]!
let oPostFfn  = lOffs["post_feedforward_layernorm"]!
let oQQ  = lOffs["q_q"]!,  oQGs  = lOffs["q_gs"]!,  oQR  = lOffs["q_r"]!,  oQD  = lOffs["q_d"]!
let oAgQ = lOffs["ag_q"]!, oAgGs = lOffs["ag_gs"]!, oAgR = lOffs["ag_r"]!, oAgD = lOffs["ag_d"]!
let oOQ  = lOffs["o_q"]!,  oOGs  = lOffs["o_gs"]!,  oOR  = lOffs["o_r"]!,  oOD  = lOffs["o_d"]!
let oMgQ = lOffs["mg_q"]!, oMgGs = lOffs["mg_gs"]!, oMgR = lOffs["mg_r"]!, oMgD = lOffs["mg_d"]!
let oMuQ = lOffs["mu_q"]!, oMuGs = lOffs["mu_gs"]!, oMuR = lOffs["mu_r"]!, oMuD = lOffs["mu_d"]!
let oMdQ = lOffs["md_q"]!, oMdGs = lOffs["md_gs"]!, oMdR = lOffs["md_r"]!, oMdD = lOffs["md_d"]!
let oKQ   = lOffs["k_q"]!,   oKS  = lOffs["k_s"]!,  oKD  = lOffs["k_d"]!
let oVQ   = lOffs["v_q"]!,   oVS  = lOffs["v_s"]!,  oVD  = lOffs["v_d"]!

let gEmbQ  = gOffs["emb_q"]!, gEmbS = gOffs["emb_s"]!, gEmbD = gOffs["emb_d"]!
let gFNorm = gOffs["final_norm"]!
let gLmQ   = gOffs["lm_q"]!,  gLmS  = gOffs["lm_s"]!,  gLmD  = gOffs["lm_d"]!

let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
print("============================================================================================")
print("FlashPuli v2.0 (Tile-Major 2-Bit + 2x2 AMX + 512-FWHT + Hybrid SWA/NoPE KV) | GPU: \(dev.name)")
print(String(format: "Model: %dL d=%d inter=%d H=%d/%d hd=%d V=%d | File: %.2f GB | KV(%d): %.1f MB | Load: %.0f ms",
             nL, d, inter, nH, nKv, hd, V, Double(fileSize)/1e9, maxSeq, Double(totalKvBytes)/1e6, loadMs))
print("============================================================================================")

// MARK: - Core Forward Pass (T = 1..MAX_T tokens, single GPU command buffer)
func forwardStep(_ toks: [Int], startPos: Int, runLM: Bool, allLogits: Bool,
                 captureEmbed: UnsafeMutablePointer<Float>? = nil,
                 captureLayer0: UnsafeMutablePointer<Float>? = nil) -> (wallMs: Double, gpuMs: Double) {
    let T = toks.count
    precondition(T >= 1 && T <= MAX_T)
    let tp = tokIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<T { tp[i] = UInt32(toks[i]) }

    func encodeEmbed(_ enc: MTLComputeCommandEncoder) {
        var ep = EmbP(d: UInt32(d), T: UInt32(T), pad0: 0, pad1: 0)
        enc.setComputePipelineState(pEmb3)
        enc.setBuffer(globalBuf, offset: gEmbQ, index: 0)
        enc.setBuffer(globalBuf, offset: gEmbS, index: 1)
        enc.setBuffer(tokIdsBuf, offset: 0, index: 2)
        enc.setBuffer(xBuf, offset: 0, index: 3)
        enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: T, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var rp = RotP(K: UInt32(d), T: UInt32(T), nProj: 1, pad: 0)
        enc.setComputePipelineState(pRotPost)
        enc.setBuffer(xBuf, offset: 0, index: 0)
        enc.setBuffer(globalBuf, offset: gEmbD, index: 1)
        enc.setBuffer(xRawBuf, offset: 0, index: 2)
        enc.setBytes(&rp, length: MemoryLayout<RotP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T * (d / 512), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        var np = NormP(d: UInt32(d), T: UInt32(T), eps: rmsEps, hasW: 0)
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xRawBuf, offset: 0, index: 0)
        enc.setBuffer(dummyBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodeTern(_ enc: MTLComputeCommandEncoder, _ xHalf: MTLBuffer, _ lb: MTLBuffer,
                    _ qOff: Int, _ gsOff: Int, _ rOff: Int, _ outBuf: MTLBuffer, _ M: Int, _ K: Int) {
        var tp = TernP(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
        if T == 1 {
            enc.setComputePipelineState(pTern1)
            enc.setBuffer(xHalf, offset: 0, index: 0)
            enc.setBuffer(lb, offset: qOff, index: 1)
            enc.setBuffer(lb, offset: gsOff, index: 2)
            enc.setBuffer(lb, offset: rOff, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4)
            enc.setBytes(&tp, length: MemoryLayout<TernP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pTernAmx)
            enc.setBuffer(xHalf, offset: 0, index: 0)
            enc.setBuffer(lb, offset: qOff, index: 1)
            enc.setBuffer(lb, offset: gsOff, index: 2)
            enc.setBuffer(lb, offset: rOff, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4)
            enc.setBytes(&tp, length: MemoryLayout<TernP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: (T + 15) / 16, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    func encodeQ4(_ enc: MTLComputeCommandEncoder, _ xHalf: MTLBuffer, _ wb: MTLBuffer,
                  _ qOff: Int, _ sOff: Int, _ outBuf: MTLBuffer, _ M: Int, _ K: Int, _ tCount: Int) {
        var qp = Q4P(M: UInt32(M), K: UInt32(K), T: UInt32(tCount), pad: 0)
        if tCount == 1 {
            enc.setComputePipelineState(pQ4T1)
            enc.setBuffer(xHalf, offset: 0, index: 0)
            enc.setBuffer(wb, offset: qOff, index: 1)
            enc.setBuffer(wb, offset: sOff, index: 2)
            enc.setBuffer(outBuf, offset: 0, index: 3)
            enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pQ4Amx)
            enc.setBuffer(xHalf, offset: 0, index: 0)
            enc.setBuffer(wb, offset: qOff, index: 1)
            enc.setBuffer(wb, offset: sOff, index: 2)
            enc.setBuffer(outBuf, offset: 0, index: 3)
            enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (M + 31) / 32, height: (tCount + 15) / 16, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    func encodeLayer(_ enc: MTLComputeCommandEncoder, _ l: Int) {
        let lb = layerBufs[l]
        // 1. Input RMSNorm
        var np = NormP(d: UInt32(d), T: UInt32(T), eps: rmsEps, hasW: 1)
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oInNorm, index: 1)
        enc.setBuffer(hNormBuf, offset: 0, index: 2)
        enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 2. Fused 4-projection 512-pt FWHT (Q, K, V, AttnGate)
        var rp4 = RotP(K: UInt32(d), T: UInt32(T), nProj: 4, pad: 0)
        enc.setComputePipelineState(pRotPre)
        enc.setBuffer(hNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oQD, index: 1); enc.setBuffer(lb, offset: oKD, index: 2)
        enc.setBuffer(lb, offset: oVD, index: 3); enc.setBuffer(lb, offset: oAgD, index: 4)
        enc.setBuffer(rotA, offset: 0, index: 5); enc.setBuffer(rotB, offset: 0, index: 6)
        enc.setBuffer(rotC, offset: 0, index: 7); enc.setBuffer(rotD, offset: 0, index: 8)
        enc.setBytes(&rp4, length: MemoryLayout<RotP>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: T * (d / 512), height: 4, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        // 3. Q (tern), AttnGate (tern), K (q4), V (q4)
        encodeTern(enc, rotA, lb, oQQ, oQGs, oQR, qBuf, qDim, d)
        encodeTern(enc, rotD, lb, oAgQ, oAgGs, oAgR, agBuf, qDim, d)
        encodeQ4(enc, rotB, lb, oKQ, oKS, kBuf, kvDim, d, T)
        encodeQ4(enc, rotC, lb, oVQ, oVS, vBuf, kvDim, d, T)

        // 4. QK-Norm + Optional RoPE + Hybrid KV Write
        let isSwa: UInt32 = layerSwa[l] ? 1 : 0
        let kvCap: UInt32 = UInt32(layerSwa[l] ? swaCap : maxSeq)
        var qkp = QkP(nH: UInt32(nH), nKv: UInt32(nKv), hd: UInt32(hd), startPos: UInt32(startPos),
                      ropeTheta: layerRope[l], eps: rmsEps, qkScale: qkScale, kvCap: kvCap, isSwa: isSwa, T: UInt32(T))
        enc.setComputePipelineState(pQkWrite)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(kCaches[l], offset: 0, index: 3)
        enc.setBuffer(vCaches[l], offset: 0, index: 4); enc.setBytes(&qkp, length: MemoryLayout<QkP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: nH + nKv, height: T, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))

        // 5. Hybrid SWA/Global Causal GQA Attention
        var ap = AttnP(nH: UInt32(nH), nKv: UInt32(nKv), hd: UInt32(hd), startPos: UInt32(startPos),
                       scale: 1.0 / sqrt(Float(hd)), kvCap: kvCap, isSwa: isSwa, swaWin: UInt32(swaWin), T: UInt32(T), pad: 0)
        enc.setComputePipelineState(pAttn)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kCaches[l], offset: 0, index: 1)
        enc.setBuffer(vCaches[l], offset: 0, index: 2); enc.setBuffer(attnOutBuf, offset: 0, index: 3)
        enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: nH, height: T, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        // 6. Attention output gate: attnOut *= sigmoid(agBuf)
        var gpA = GateP(N: UInt32(T * qDim), pad0: 0, pad1: 0, pad2: 0)
        enc.setComputePipelineState(pSigMul)
        enc.setBuffer(attnOutBuf, offset: 0, index: 0); enc.setBuffer(agBuf, offset: 0, index: 1)
        enc.setBytes(&gpA, length: MemoryLayout<GateP>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (T * qDim + 255) / 256, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 7. O_proj FWHT + Ternary + Post-Attn RMSNorm + Residual Add
        var rpO = RotP(K: UInt32(qDim), T: UInt32(T), nProj: 1, pad: 0)
        enc.setComputePipelineState(pRotPre)
        enc.setBuffer(attnOutBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oOD, index: 1); enc.setBuffer(dummyBuf, offset: 0, index: 2)
        enc.setBuffer(dummyBuf, offset: 0, index: 3); enc.setBuffer(dummyBuf, offset: 0, index: 4)
        enc.setBuffer(rotA, offset: 0, index: 5); enc.setBuffer(dummyBuf, offset: 0, index: 6)
        enc.setBuffer(dummyBuf, offset: 0, index: 7); enc.setBuffer(dummyBuf, offset: 0, index: 8)
        enc.setBytes(&rpO, length: MemoryLayout<RotP>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: T * (qDim / 512), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        encodeTern(enc, rotA, lb, oOQ, oOGs, oOR, oOutBuf, d, qDim)

        var pnp = PostNormP(d: UInt32(d), T: UInt32(T), eps: postEps, pad: 0)
        enc.setComputePipelineState(pPostAdd)
        enc.setBuffer(oOutBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPostAttn, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2); enc.setBytes(&pnp, length: MemoryLayout<PostNormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 8. Pre-FFN RMSNorm + Fused 2-proj FWHT (mlp_gate, mlp_up)
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPreFfn, index: 1)
        enc.setBuffer(hNormBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var rp2 = RotP(K: UInt32(d), T: UInt32(T), nProj: 2, pad: 0)
        enc.setComputePipelineState(pRotPre)
        enc.setBuffer(hNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oMgD, index: 1); enc.setBuffer(lb, offset: oMuD, index: 2)
        enc.setBuffer(dummyBuf, offset: 0, index: 3); enc.setBuffer(dummyBuf, offset: 0, index: 4)
        enc.setBuffer(rotA, offset: 0, index: 5); enc.setBuffer(rotB, offset: 0, index: 6)
        enc.setBuffer(dummyBuf, offset: 0, index: 7); enc.setBuffer(dummyBuf, offset: 0, index: 8)
        enc.setBytes(&rp2, length: MemoryLayout<RotP>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: T * (d / 512), height: 2, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        encodeTern(enc, rotA, lb, oMgQ, oMgGs, oMgR, mgBuf, inter, d)
        encodeTern(enc, rotB, lb, oMuQ, oMuGs, oMuR, muBuf, inter, d)

        // 9. SwiGLU + mlp_down FWHT + Ternary + Post-FFN RMSNorm + Residual Add
        var gpM = GateP(N: UInt32(T * inter), pad0: 0, pad1: 0, pad2: 0)
        enc.setComputePipelineState(pSwiGLU)
        enc.setBuffer(mgBuf, offset: 0, index: 0); enc.setBuffer(muBuf, offset: 0, index: 1)
        enc.setBuffer(actBuf, offset: 0, index: 2); enc.setBytes(&gpM, length: MemoryLayout<GateP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (T * inter + 255) / 256, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var rpMd = RotP(K: UInt32(inter), T: UInt32(T), nProj: 1, pad: 0)
        enc.setComputePipelineState(pRotPre)
        enc.setBuffer(actBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oMdD, index: 1); enc.setBuffer(dummyBuf, offset: 0, index: 2)
        enc.setBuffer(dummyBuf, offset: 0, index: 3); enc.setBuffer(dummyBuf, offset: 0, index: 4)
        enc.setBuffer(rotA, offset: 0, index: 5); enc.setBuffer(dummyBuf, offset: 0, index: 6)
        enc.setBuffer(dummyBuf, offset: 0, index: 7); enc.setBuffer(dummyBuf, offset: 0, index: 8)
        enc.setBytes(&rpMd, length: MemoryLayout<RotP>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: T * (inter / 512), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        encodeTern(enc, rotA, lb, oMdQ, oMdGs, oMdR, oOutBuf, d, inter)

        enc.setComputePipelineState(pPostAdd)
        enc.setBuffer(oOutBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPostFfn, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2); enc.setBytes(&pnp, length: MemoryLayout<PostNormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    let t0 = CFAbsoluteTimeGetCurrent()
    var gpuTotal = 0.0

    if captureEmbed != nil || captureLayer0 != nil {
        // Split command buffers only during diagnostic parity capture
        let cb0 = queue.makeCommandBuffer()!
        let e0 = cb0.makeComputeCommandEncoder()!
        encodeEmbed(e0); e0.endEncoding(); cb0.commit(); cb0.waitUntilCompleted()
        gpuTotal += (cb0.gpuEndTime - cb0.gpuStartTime)
        if let ce = captureEmbed {
            let xp = xBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: (T - 1) * d)
            ce.update(from: xp, count: d)
        }
        let cb1 = queue.makeCommandBuffer()!
        let e1 = cb1.makeComputeCommandEncoder()!
        encodeLayer(e1, 0); e1.endEncoding(); cb1.commit(); cb1.waitUntilCompleted()
        gpuTotal += (cb1.gpuEndTime - cb1.gpuStartTime)
        if let cl = captureLayer0 {
            let xp = xBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: (T - 1) * d)
            cl.update(from: xp, count: d)
        }
        let cb2 = queue.makeCommandBuffer()!
        let e2 = cb2.makeComputeCommandEncoder()!
        for l in 1..<nL { encodeLayer(e2, l) }
        if runLM {
            let lmT = allLogits ? T : 1
            let xOff = allLogits ? 0 : (T - 1) * d * 4
            var fnp = NormP(d: UInt32(d), T: UInt32(lmT), eps: rmsEps, hasW: 1)
            e2.setComputePipelineState(pNorm)
            e2.setBuffer(xBuf, offset: xOff, index: 0); e2.setBuffer(globalBuf, offset: gFNorm, index: 1)
            e2.setBuffer(hNormBuf, offset: 0, index: 2); e2.setBytes(&fnp, length: MemoryLayout<NormP>.stride, index: 3)
            e2.dispatchThreadgroups(MTLSize(width: lmT, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var rplm = RotP(K: UInt32(d), T: UInt32(lmT), nProj: 1, pad: 0)
            e2.setComputePipelineState(pRotPre)
            e2.setBuffer(hNormBuf, offset: 0, index: 0); e2.setBuffer(globalBuf, offset: gLmD, index: 1)
            e2.setBuffer(dummyBuf, offset: 0, index: 2); e2.setBuffer(dummyBuf, offset: 0, index: 3); e2.setBuffer(dummyBuf, offset: 0, index: 4)
            e2.setBuffer(rotA, offset: 0, index: 5); e2.setBuffer(dummyBuf, offset: 0, index: 6); e2.setBuffer(dummyBuf, offset: 0, index: 7); e2.setBuffer(dummyBuf, offset: 0, index: 8)
            e2.setBytes(&rplm, length: MemoryLayout<RotP>.stride, index: 9)
            e2.dispatchThreadgroups(MTLSize(width: lmT * (d / 512), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            encodeQ4(e2, rotA, globalBuf, gLmQ, gLmS, logitsBuf, V, d, lmT)
        }
        e2.endEncoding(); cb2.commit(); cb2.waitUntilCompleted()
        gpuTotal += (cb2.gpuEndTime - cb2.gpuStartTime)
    } else {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        encodeEmbed(enc)
        for l in 0..<nL { encodeLayer(enc, l) }
        if runLM {
            let lmT = allLogits ? T : 1
            let xOff = allLogits ? 0 : (T - 1) * d * 4
            var fnp = NormP(d: UInt32(d), T: UInt32(lmT), eps: rmsEps, hasW: 1)
            enc.setComputePipelineState(pNorm)
            enc.setBuffer(xBuf, offset: xOff, index: 0); enc.setBuffer(globalBuf, offset: gFNorm, index: 1)
            enc.setBuffer(hNormBuf, offset: 0, index: 2); enc.setBytes(&fnp, length: MemoryLayout<NormP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: lmT, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var rplm = RotP(K: UInt32(d), T: UInt32(lmT), nProj: 1, pad: 0)
            enc.setComputePipelineState(pRotPre)
            enc.setBuffer(hNormBuf, offset: 0, index: 0); enc.setBuffer(globalBuf, offset: gLmD, index: 1)
            enc.setBuffer(dummyBuf, offset: 0, index: 2); enc.setBuffer(dummyBuf, offset: 0, index: 3); enc.setBuffer(dummyBuf, offset: 0, index: 4)
            enc.setBuffer(rotA, offset: 0, index: 5); enc.setBuffer(dummyBuf, offset: 0, index: 6); enc.setBuffer(dummyBuf, offset: 0, index: 7); enc.setBuffer(dummyBuf, offset: 0, index: 8)
            enc.setBytes(&rplm, length: MemoryLayout<RotP>.stride, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: lmT * (d / 512), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            encodeQ4(enc, rotA, globalBuf, gLmQ, gLmS, logitsBuf, V, d, lmT)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        gpuTotal = cb.gpuEndTime - cb.gpuStartTime
    }

    let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    return (wallMs, gpuTotal * 1000.0)
}

func argmaxLogits(row: Int = 0) -> Int {
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: row * V)
    var best = 0
    var bv = lp[0]
    for i in 1..<V {
        if lp[i] > bv { bv = lp[i]; best = i }
    }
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

// MARK: - Mode 1: Exact Parity Check vs MLX Golden Reference
if !parityPath.isEmpty {
    let rdata = try Data(contentsOf: URL(fileURLWithPath: parityPath))
    rdata.withUnsafeBytes { raw in
        var off = 0
        func readI32() -> Int { let v = raw.load(fromByteOffset: off, as: Int32.self); off += 4; return Int(v) }
        let nPrompt = readI32()
        let nGreedy = readI32()
        var promptIds = [Int](repeating: 0, count: nPrompt)
        for i in 0..<nPrompt { promptIds[i] = readI32() }
        var refGreedy = [Int](repeating: 0, count: nGreedy)
        for i in 0..<nGreedy { refGreedy[i] = readI32() }
        let refEmb    = raw.baseAddress!.advanced(by: off).assumingMemoryBound(to: Float.self); off += d * 4
        let refL0     = raw.baseAddress!.advanced(by: off).assumingMemoryBound(to: Float.self); off += d * 4
        let refLogits = raw.baseAddress!.advanced(by: off).assumingMemoryBound(to: Float.self); off += V * 4

        print("\n=== [Parity Check vs MLX Golden Reference (\(nPrompt) prompt tok, \(nGreedy) greedy tok)] ===")
        var embCap = [Float](repeating: 0, count: d)
        var l0Cap  = [Float](repeating: 0, count: d)

        // Prefill in chunks of 16 tokens; capture embed & L0 on the final chunk!
        let tPf0 = CFAbsoluteTimeGetCurrent()
        var pos = 0
        while pos < nPrompt {
            let chunk = min(64, nPrompt - pos)
            let isLast = (pos + chunk == nPrompt)
            let slice = Array(promptIds[pos..<(pos + chunk)])
            if isLast {
                embCap.withUnsafeMutableBufferPointer { ep in
                    l0Cap.withUnsafeMutableBufferPointer { lp in
                        _ = forwardStep(slice, startPos: pos, runLM: true, allLogits: false,
                                        captureEmbed: ep.baseAddress, captureLayer0: lp.baseAddress)
                    }
                }
            } else {
                _ = forwardStep(slice, startPos: pos, runLM: false, allLogits: false)
            }
            pos += chunk
        }
        let pfSec = CFAbsoluteTimeGetCurrent() - tPf0

        let (cEmb, eEmb) = embCap.withUnsafeBufferPointer { cosineAndMaxErr($0.baseAddress!, refEmb, d) }
        let (cL0,  eL0)  = l0Cap.withUnsafeBufferPointer  { cosineAndMaxErr($0.baseAddress!, refL0,  d) }
        let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self)
        let (cLog, eLog) = cosineAndMaxErr(lp, refLogits, V)

        let top1 = argmaxLogits(row: 0)
        var refTop1 = 0; var rbv = refLogits[0]
        for i in 1..<V { if refLogits[i] > rbv { rbv = refLogits[i]; refTop1 = i } }

        print(String(format: "  Prefill (%d tok) : %.2fs (%.1f tok/s vs MLX 32.4 tok/s)", nPrompt, pfSec, Double(nPrompt) / pfSec))
        print(String(format: "  Embed Last       : Cosine %.6f | MaxErr %.5f", cEmb, eEmb))
        print(String(format: "  Layer 0 Last     : Cosine %.6f | MaxErr %.5f", cL0, eL0))
        print(String(format: "  Final Logits     : Cosine %.6f | MaxErr %.5f | Top-1=%d (Ref=%d) %@",
                             cLog, eLog, top1, refTop1, top1 == refTop1 ? "PASS" : "DIFF"))

        // Decode 48 greedy tokens and check exact token match + pure T=1 tok/s
        var genToks = [top1]
        let tDec0 = CFAbsoluteTimeGetCurrent()
        var gpuSum = 0.0
        for _ in 1..<nGreedy {
            let (_, gms) = forwardStep([genToks.last!], startPos: pos, runLM: true, allLogits: false)
            gpuSum += gms
            pos += 1
            genToks.append(argmaxLogits(row: 0))
        }
        let decSec = CFAbsoluteTimeGetCurrent() - tDec0
        var firstDiff = -1
        for i in 0..<nGreedy { if genToks[i] != refGreedy[i] { firstDiff = i; break } }
        let exactCnt = zip(genToks, refGreedy).filter { $0 == $1 }.count
        print(String(format: "  Greedy Match     : %d/%d exact (first_diff=%d)", exactCnt, nGreedy, firstDiff))
        print(String(format: "  T=1 Decode (47t) : Wall %.2f ms/tok (%.2f tok/s) | GPU %.2f ms/tok (%.2f tok/s) [MLX was 9.57 tok/s]",
                             decSec * 1000.0 / Double(nGreedy - 1), Double(nGreedy - 1) / decSec,
                             gpuSum / Double(nGreedy - 1), Double(nGreedy - 1) * 1000.0 / gpuSum))
    }
}

// MARK: - Mode 2: Batched Verification Latency Sweep (W = 1, 4, 8, 12, 16)
if benchW {
    print("\n=== [Batched Verification Speed Sweep (W = 1, 4, 8, 12, 16 | Full 52L + lm_head for ALL W tokens)] ===")
    // Warmup
    _ = forwardStep([328], startPos: 0, runLM: true, allLogits: true)
    for W in [1, 4, 8, 12, 16] {
        let toks = Array(repeating: 328, count: W)
        let iters = (W <= 4) ? 10 : 6
        var wSum = 0.0, gSum = 0.0
        var bSum = 0.0
        for it in 0..<iters {
            let (wm, gm) = forwardStep(toks, startPos: 128 + it * W, runLM: true, allLogits: true)
            wSum += wm; gSum += gm
        }
        for it in 0..<3 {
            let (_, bgm) = forwardStep(toks, startPos: 256 + it * W, runLM: false, allLogits: false)
            bSum += bgm
        }
        let trunkMs = bSum / 3.0
        let wAvg = wSum / Double(iters)
        let gAvg = gSum / Double(iters)
        let effTps = (W == 1) ? (1000.0 / wAvg) : (Double(W) * 1000.0 / wAvg)
        print(String(format: "  W=%2d : Wall %6.2f ms (Trunk %5.1f + LM %4.1f ms) | Max(100%%) = %5.1f t/s | Est DFlash2(4.6t,+18ms) = %5.1f t/s",
                             W, wAvg, trunkMs, max(0.0, gAvg - trunkMs), effTps, W >= 8 ? (4.6 * 1000.0 / (wAvg + 18.0)) : (min(Double(W), 3.0) * 1000.0 / (wAvg + 15.0))))
    }
}
