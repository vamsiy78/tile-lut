import Foundation
import Metal

struct NormP  { var T: UInt32; var d: UInt32; var eps: Float; var pad: UInt32 }
struct FwhtP  { var T: UInt32; var K: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct HoloP  { var M: UInt32; var K: UInt32; var T: UInt32; var pad0: UInt32 }
struct RopeP  { var T: UInt32; var pos0: UInt32; var nH: UInt32; var nKV: UInt32; var hd: UInt32; var hasNorm: UInt32; var hasBias: UInt32; var eps: Float; var theta: Float; var maxCtx: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct AttnP  { var T: UInt32; var pos0: UInt32; var nH: UInt32; var nKV: UInt32; var hd: UInt32; var maxCtx: UInt32; var scale: Float; var isBidir: UInt32 }
struct EmbP   { var T: UInt32; var d: UInt32; var V: UInt32; var pad: UInt32 }

let mslSource = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct NormP  { uint T; uint d; float eps; uint pad; };
struct FwhtP  { uint T; uint K; uint pad0; uint pad1; };
struct HoloP  { uint M; uint K; uint T; uint pad0; };
struct RopeP  { uint T; uint pos0; uint nH; uint nKV; uint hd; uint hasNorm; uint hasBias; float eps; float theta; uint maxCtx; uint pad0; uint pad1; };
struct AttnP  { uint T; uint pos0; uint nH; uint nKV; uint hd; uint maxCtx; float scale; uint isBidir; };
struct EmbP   { uint T; uint d; uint V; uint pad; };

kernel void embed_lookup_i8(
    device const uint* tokIds [[buffer(0)]], device const char* embQ [[buffer(1)]],
    device const half* embS   [[buffer(2)]], device float* outX      [[buffer(3)]],
    constant EmbP& p          [[buffer(4)]], uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x, t = gid.y;
    if (c >= p.d || t >= p.T) return;
    uint tok = tokIds[t], g = c >> 5, ng = p.d >> 5;
    outX[uint64_t(t) * p.d + c] = float(embQ[uint64_t(tok) * p.d + c]) * float(embS[uint64_t(tok) * ng + g]);
}

kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device float* out     [[buffer(2)]], constant NormP& p     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane, base = tgid * p.d;
    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) { float v = x[base + i]; ss += v * v; }
    ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
    threadgroup float red[8];
    if (lane == 0u) red[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = 0.0f; for (uint g = 0u; g < 8u; ++g) tot += red[g];
        invRms = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = invRms;
    for (uint i = tid; i < p.d; i += 256u) out[base + i] = x[base + i] * sc * w[i];
}

kernel void add_resid_f32(
    device float* x [[buffer(0)]], device const float* y [[buffer(1)]], constant EmbP& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.T) x[gid] += y[gid];
}

kernel void silu_mul_f32(
    device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]], constant EmbP& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.T) return;
    float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

// Block-1024 FWHT in 4 KB SRAM (T = 1..16)
kernel void fwht_b1024_sign_to_h(
    device const float* x_in  [[buffer(0)]],
    device const half*  signs [[buffer(1)]],
    device half*        x_out [[buffer(2)]],
    constant FwhtP&     p     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    uint blkOff = tgid.x * 1024u, base = tgid.y * p.K + blkOff;
    threadgroup float s[1024];
    for (uint i = tid; i < 1024u; i += 256u) s[i] = x_in[base + i] * float(signs[blkOff + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 1u; len < 1024u; len <<= 1u) {
        for (uint pair = tid; pair < 512u; pair += 256u) {
            uint i0 = ((pair & ~(len - 1u)) << 1u) | (pair & (len - 1u));
            uint i1 = i0 + len;
            float a = s[i0], b = s[i1];
            s[i0] = a + b; s[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 0.03125f;
    for (uint i = tid; i < 1024u; i += 256u) x_out[base + i] = half(s[i] * inv);
}

// ============================================================================
// TileLUT-Holo 64 KB Cross-Layer L1/L2 Shared Basis (D=8, N=4096, 2.000 b/w)
//   code = atom (bits 0..11) | (magIdx << 12) (bits 12..15 -> mag16[16])
// ============================================================================
kernel void holo_d8_t1(
    constant half4*      x4      [[buffer(0)]], // [K/4]
    device const half4*  U_basis [[buffer(1)]], // [4096, 2] = 64 KB (L1/L2 HOT!)
    constant half*       mag16   [[buffer(2)]], // [16] signed FP16 scales
    device const ushort* idxBuf  [[buffer(3)]], // [M, K/8]
    device const half*   rowSc   [[buffer(4)]], // [M]
    device float*        out     [[buffer(5)]], // [M]
    constant HoloP&      p       [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint nBlk = p.K >> 3;
    device const ushort* ir = idxBuf + uint64_t(r) * nBlk;
    half4 acc = half4(0.0h);

    for (uint b = lane8; b < nBlk; b += 8u) {
        uint code = uint(ir[b]);
        uint atom = code & 0xFFFu;
        half sc_b = mag16[code >> 12u];
        acc = fma(U_basis[atom * 2u]      * sc_b, x4[b * 2u],      acc);
        acc = fma(U_basis[atom * 2u + 1u] * sc_b, x4[b * 2u + 1u], acc);
    }
    float sum = float((acc.x + acc.y) + (acc.z + acc.w));
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}

// TileLUT-Holo 64x16 AMX Kernel (supports T=2..8 Speculative & B=16 Block-Diffusion!)
kernel void holo_d8_amx16(
    constant half4*      x4      [[buffer(0)]], // [T, K/4]
    device const half4*  U_basis [[buffer(1)]], // [4096, 2] = 64 KB
    constant half*       mag16   [[buffer(2)]], // [16]
    device const ushort* idxBuf  [[buffer(3)]], // [M, K/8]
    device const half*   rowSc   [[buffer(4)]], // [M]
    device float*        out     [[buffer(5)]], // [T, M]
    constant HoloP&      p       [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid * 64u;
    if (m0 >= p.M) return;
    uint tid = sg_id * 32u + lane;
    uint rl = tid >> 1, sub = tid & 1u;
    uint r = m0 + rl;
    bool valid = (r < p.M);

    uint nBlk = p.K >> 3, k4 = p.K >> 2, nt = p.T;
    device const ushort* ir = idxBuf + uint64_t(valid ? r : 0u) * nBlk;

    threadgroup half  W_sh[64 * 64]; // 8 KB
    threadgroup half  X_sh[16 * 64]; // 2 KB
    threadgroup float O_sh[4 * 64];  // 1 KB
    threadgroup half4* W4 = (threadgroup half4*)W_sh;
    threadgroup half4* X4 = (threadgroup half4*)X_sh;

    simdgroup_float8x8 a00(0.0f), a10(0.0f), a01(0.0f), a11(0.0f);

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        #pragma unroll
        for (uint rep = 0u; rep < 2u; ++rep) {
            uint xi = tid + rep * 128u;
            uint t = xi >> 4, v = xi & 15u;
            X4[xi] = (t < nt) ? x4[uint64_t(t) * k4 + (kb >> 2) + v] : half4(0.0h);
        }

        uint wd = rl * 16u + sub * 8u;
        if (valid) {
            uint b0 = (kb >> 3) + sub * 4u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                uint code = uint(ir[b0 + i]);
                uint atom = code & 0xFFFu;
                half sc_b = mag16[code >> 12u];
                W4[wd + i * 2u]      = U_basis[atom * 2u]      * sc_b;
                W4[wd + i * 2u + 1u] = U_basis[atom * 2u + 1u] * sc_b;
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) W4[wd + i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mw0, mw1, mx0, mx1;
        threadgroup const half* wp0 = W_sh + (sg_id * 16u) * 64u;
        threadgroup const half* wp1 = wp0 + 8u * 64u;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_load(mw0, wp0 + ks, 64u, ulong2(0,0), false);
            simdgroup_load(mw1, wp1 + ks, 64u, ulong2(0,0), false);
            simdgroup_load(mx0, X_sh + ks, 64u, ulong2(0,0), true);
            simdgroup_multiply_accumulate(a00, mw0, mx0, a00);
            simdgroup_multiply_accumulate(a10, mw1, mx0, a10);
            if (nt > 8u) {
                simdgroup_load(mx1, X_sh + 8u * 64u + ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a01, mw0, mx1, a01);
                simdgroup_multiply_accumulate(a11, mw1, mx1, a11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* os = O_sh + sg_id * 64u;
    #define FLUSH_H(ACC, ROFF, TOFF) { \\
        simdgroup_store((ACC), os, 8u, ulong2(0,0), false); \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
        for (uint idx = lane; idx < 64u; idx += 32u) { \\
            uint gr = m0 + sg_id * 16u + (ROFF) + (idx >> 3); \\
            uint t  = (TOFF) + (idx & 7u); \\
            if (gr < p.M && t < nt) out[uint64_t(t) * p.M + gr] = os[idx] * float(rowSc[gr]); \\
        } \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
    }
    FLUSH_H(a00, 0u, 0u)
    FLUSH_H(a10, 8u, 0u)
    if (nt > 8u) {
        FLUSH_H(a01, 0u, 8u)
        FLUSH_H(a11, 8u, 8u)
    }
    #undef FLUSH_H
}

kernel void qk_norm_rope_kv(
    device float* Q [[buffer(0)]], device float* K [[buffer(1)]], device const float* V [[buffer(2)]],
    device const float* qNorm [[buffer(3)]], device const float* kNorm [[buffer(4)]],
    device const float* bq [[buffer(5)]], device const float* bk [[buffer(6)]], device const float* bv [[buffer(7)]],
    device half* kvK [[buffer(8)]], device half* kvV [[buffer(9)]],
    constant RopeP& p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint idx = tgid.x, t = tgid.y, hd = p.hd, halfD = hd >> 1, pos = p.pos0 + t;
    if (idx < p.nH) {
        uint h = idx;
        device float* qh = Q + (uint64_t(t) * p.nH + h) * hd;
        float vals[4]; float ss = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            float v = (d < hd) ? (qh[d] + ((p.hasBias != 0u) ? bq[h * hd + d] : 0.0f)) : 0.0f;
            vals[i] = v; ss += v * v;
        }
        if (p.hasNorm != 0u) {
            ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
            float inv = rsqrt(ss / float(hd) + p.eps);
            for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; if (d < hd) vals[i] = vals[i] * inv * qNorm[d]; }
        }
        for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; if (d < hd) qh[d] = vals[i]; }
        simdgroup_barrier(mem_flags::mem_device);
        for (uint d = lane; d < halfD; d += 32u) {
            float freq = float(pos) * pow(p.theta, -2.0f * float(d) / float(hd));
            float c = cos(freq), s = sin(freq), x0 = qh[d], x1 = qh[d + halfD];
            qh[d] = x0 * c - x1 * s; qh[d + halfD] = x1 * c + x0 * s;
        }
    } else {
        uint kh = idx - p.nH;
        device float* kk = K + (uint64_t(t) * p.nKV + kh) * hd;
        device const float* vv = V + (uint64_t(t) * p.nKV + kh) * hd;
        float vals[4]; float ss = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            float v = (d < hd) ? (kk[d] + ((p.hasBias != 0u) ? bk[kh * hd + d] : 0.0f)) : 0.0f;
            vals[i] = v; ss += v * v;
        }
        if (p.hasNorm != 0u) {
            ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
            ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
            float inv = rsqrt(ss / float(hd) + p.eps);
            for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; if (d < hd) vals[i] = vals[i] * inv * kNorm[d]; }
        }
        for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; if (d < hd) kk[d] = vals[i]; }
        simdgroup_barrier(mem_flags::mem_device);
        device half* dstK = kvK + (uint64_t(pos) * p.nKV + kh) * hd;
        device half* dstV = kvV + (uint64_t(pos) * p.nKV + kh) * hd;
        for (uint d = lane; d < halfD; d += 32u) {
            float freq = float(pos) * pow(p.theta, -2.0f * float(d) / float(hd));
            float c = cos(freq), s = sin(freq), x0 = kk[d], x1 = kk[d + halfD];
            dstK[d] = half(x0 * c - x1 * s); dstK[d + halfD] = half(x1 * c + x0 * s);
        }
        for (uint d = lane; d < hd; d += 32u) dstV[d] = half(vv[d] + ((p.hasBias != 0u) ? bv[kh * hd + d] : 0.0f));
    }
}

// Causal (isBidir=0) OR Block-Diffusion Bidirectional-Within-Block (isBidir=1) GQA Attention!
kernel void gqa_attn_f16kv(
    device const float* Q [[buffer(0)]], device const half* kvK [[buffer(1)]], device const half* kvV [[buffer(2)]],
    device float* O [[buffer(3)]], constant AttnP& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x, t = tgid.y, hd = p.hd, kh = h / (p.nH / p.nKV);
    uint seqLen = (p.isBidir != 0u) ? (p.pos0 + p.T) : (p.pos0 + t + 1u);
    device const float* qh = Q + (uint64_t(t) * p.nH + h) * hd;
    float qv[4], ov[4];
    for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; qv[i] = (d < hd) ? (qh[d] * p.scale) : 0.0f; ov[i] = 0.0f; }
    float m = -1e30f, l = 0.0f;
    for (uint s = 0u; s < seqLen; ++s) {
        device const half* ks = kvK + (uint64_t(s) * p.nKV + kh) * hd;
        device const half* vs = kvV + (uint64_t(s) * p.nKV + kh) * hd;
        float dot = 0.0f;
        for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; if (d < hd) dot = fma(qv[i], float(ks[d]), dot); }
        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);
        dot += simd_shuffle_xor(dot, 4u); dot += simd_shuffle_xor(dot, 8u); dot += simd_shuffle_xor(dot, 16u);
        float mNew = max(m, dot), alpha = exp(m - mNew), beta = exp(dot - mNew);
        l = l * alpha + beta;
        for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; if (d < hd) ov[i] = ov[i] * alpha + beta * float(vs[d]); }
        m = mNew;
    }
    float invL = 1.0f / max(l, 1e-12f);
    device float* oh = O + (uint64_t(t) * p.nH + h) * hd;
    for (uint i = 0u; i < 4u; ++i) { uint d = lane + i * 32u; if (d < hd) oh[d] = ov[i] * invL; }
}

kernel void lm_head_i8_g32(
    constant float4* x4 [[buffer(0)]], device const char4* lmQ [[buffer(1)]], device const half* lmS [[buffer(2)]],
    device float* logits [[buffer(3)]], constant EmbP& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u, v = tgid.x * 16u + sg_id * 4u + row_in_sg, t = tgid.y;
    if (v >= p.V || t >= p.T) return;
    uint d4 = p.d >> 2, ng = p.d >> 5;
    device const char4* wq = lmQ + uint64_t(v) * d4;
    device const half*  ws = lmS + uint64_t(v) * ng;
    constant float4* xt = x4 + uint64_t(t) * d4;
    float acc = 0.0f;
    for (uint g = lane8; g < ng; g += 8u) {
        float sc = float(ws[g]); uint o = g * 8u; float s = 0.0f;
        for (uint k = 0u; k < 8u; ++k) s += dot(float4(wq[o + k]), xt[o + k]);
        acc = fma(s, sc, acc);
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    if (lane8 == 0u) logits[uint64_t(t) * p.V + v] = acc;
}

// Single-Read 32x16 AMX INT8 LM Head (reads 165 MB LM Head ONCE for all B=16 tokens!)
kernel void lm_head_i8_g32_amx16(
    constant float4* x4 [[buffer(0)]], device const char4* lmQ [[buffer(1)]], device const half* lmS [[buffer(2)]],
    device float* logits [[buffer(3)]], constant EmbP& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint v0 = tgid * 32u; if (v0 >= p.V) return;
    uint tid = sg_id * 32u + lane, rl = tid >> 2, sub = tid & 3u, v = v0 + rl;
    bool valid_v = (v < p.V);
    uint d4 = p.d >> 2, ng = p.d >> 5, nt = p.T;

    threadgroup half  W_sh[32 * 64]; // 4 KB
    threadgroup half  X_sh[16 * 64]; // 2 KB
    threadgroup float O_sh[4 * 64];  // 1 KB
    threadgroup half4* W4 = (threadgroup half4*)W_sh;
    threadgroup half4* X4 = (threadgroup half4*)X_sh;
    uint wd = rl * 16u + sub * 4u;
    simdgroup_float8x8 acc0(0.0f), acc1(0.0f);

    for (uint k0 = 0u; k0 < p.d; k0 += 64u) {
        #pragma unroll
        for (uint rep = 0u; rep < 2u; ++rep) {
            uint xi = tid + rep * 128u;
            uint t = xi >> 4, vv = xi & 15u;
            X4[xi] = (t < nt) ? half4(x4[uint64_t(t) * d4 + (k0 >> 2) + vv]) : half4(0.0h);
        }
        if (valid_v) {
            uint g = (k0 >> 5) + (sub >> 1);
            half sc = lmS[uint64_t(v) * ng + g];
            device const char4* wq = lmQ + uint64_t(v) * d4 + (k0 >> 2) + sub * 4u;
            W4[wd+0u] = half4(wq[0])*sc; W4[wd+1u] = half4(wq[1])*sc;
            W4[wd+2u] = half4(wq[2])*sc; W4[wd+3u] = half4(wq[3])*sc;
        } else { W4[wd+0u]=0; W4[wd+1u]=0; W4[wd+2u]=0; W4[wd+3u]=0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mw, mx0, mx1;
        threadgroup const half* wp = W_sh + (sg_id * 8u) * 64u;
        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_load(mw,  wp + ks, 64u, ulong2(0,0), false);
            simdgroup_load(mx0, X_sh + ks, 64u, ulong2(0,0), true);
            simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            if (nt > 8u) {
                simdgroup_load(mx1, X_sh + 8u * 64u + ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* os = O_sh + sg_id * 64u;
    simdgroup_store(acc0, os, 8u, ulong2(0,0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint gv = v0 + sg_id * 8u + (idx >> 3), t = idx & 7u;
        if (gv < p.V && t < nt) logits[uint64_t(t) * p.V + gv] = os[idx];
    }
    if (nt > 8u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc1, os, 8u, ulong2(0,0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint gv = v0 + sg_id * 8u + (idx >> 3), t = 8u + (idx & 7u);
            if (gv < p.V && t < nt) logits[uint64_t(t) * p.V + gv] = os[idx];
        }
    }
}
"""

// ============================================================================
// .holo v1 Header & Zero-Copy mmap Loader
// ============================================================================
struct LayerMeta: Codable {
    let in_norm: Int; let post_norm: Int
    let s_attn: Int; let s_o: Int; let s_mlp: Int; let s_down: Int
    let q_norm: Int?; let k_norm: Int?
    let bq: Int?; let bk: Int?; let bv: Int?
    let wq_idx: Int; let wq_sc: Int; let wk_idx: Int; let wk_sc: Int; let wv_idx: Int; let wv_sc: Int; let wo_idx: Int; let wo_sc: Int
    let wgate_idx: Int; let wgate_sc: Int; let wup_idx: Int; let wup_sc: Int; let wdown_idx: Int; let wdown_sc: Int
}
struct GlobalMeta: Codable {
    let u_global: Int; let mag16: Int; let embed_q: Int; let embed_s: Int; let final_norm: Int
    let lm_q: Int?; let lm_s: Int?
}
struct HOLOHeader: Codable {
    let model_id: String
    let n_layers: Int; let d: Int; let inter: Int; let n_heads: Int; let n_kv: Int; let head_dim: Int
    let vocab_size: Int; let rms_eps: Float; let rope_theta: Float
    let tie_word_embeddings: Bool; let has_qk_norm: Bool; let has_qkv_bias: Bool
    let n_atoms: Int; let atom_dim: Int; let bits_per_weight: Double
    let global: GlobalMeta; let layers: [LayerMeta]
}

// ============================================================================
// CLI Arguments
// ============================================================================
let args = CommandLine.arguments
if args.count < 2 {
    fputs("Usage: flash_holo_diff <model.holo> [--ctx 2048] [--verify_ids \"1,2,...\"] [--dump_logits out.bin] [--bench_tokens 128] [--bench_t8 16] [--bench_b16 16] [--jacobi_b16 64]\n", stderr)
    exit(1)
}
let modelPath = args[1]
var maxCtx = 2048, benchToks = 0, benchT8 = 0, benchB16 = 0, jacobiToks = 0
var verifyIds: [UInt32] = []
var dumpLogitsPath: String? = nil

var ai = 2
while ai < args.count {
    switch args[ai] {
    case "--ctx":          maxCtx = Int(args[ai + 1])!; ai += 2
    case "--verify_ids":   verifyIds = args[ai + 1].split(separator: ",").map { UInt32($0.trimmingCharacters(in: .whitespaces))! }; ai += 2
    case "--dump_logits":  dumpLogitsPath = args[ai + 1]; ai += 2
    case "--bench_tokens": benchToks = Int(args[ai + 1])!; ai += 2
    case "--bench_t8":     benchT8 = Int(args[ai + 1])!; ai += 2
    case "--bench_b16":    benchB16 = Int(args[ai + 1])!; ai += 2
    case "--jacobi_b16":   jacobiToks = Int(args[ai + 1])!; ai += 2
    default: ai += 1
    }
}

let tLoad0 = CFAbsoluteTimeGetCurrent()
guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }

let fd = open(modelPath, O_RDONLY)
guard fd >= 0 else { fatalError("Cannot open \(modelPath)") }
var stStat = stat(); fstat(fd, &stStat)
let fileSize = Int(stStat.st_size)
let rawMap = mmap(nil, fileSize, PROT_READ, MAP_PRIVATE, fd, 0)
guard rawMap != MAP_FAILED, let basePtr = rawMap else { fatalError("mmap failed") }

let magic = String(decoding: UnsafeRawBufferPointer(start: basePtr, count: 4), as: UTF8.self)
precondition(magic == "HOLO", "Invalid magic: \(magic)")
let hdrLen = Int(basePtr.load(fromByteOffset: 8, as: UInt32.self))
let hdrData = Data(bytesNoCopy: basePtr.advanced(by: 16), count: hdrLen, deallocator: .none)
let hdr = try JSONDecoder().decode(HOLOHeader.self, from: hdrData)
let dataStart = ((16 + hdrLen + 4095) / 4096) * 4096
guard let wBuf = dev.makeBuffer(bytesNoCopy: basePtr.advanced(by: dataStart), length: fileSize - dataStart, options: .storageModeShared, deallocator: nil) else {
    fatalError("makeBuffer failed")
}

let lib = try dev.makeLibrary(source: mslSource, options: nil)
func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func mkB(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }

let pEmb = mkP("embed_lookup_i8"), pNorm = mkP("rmsnorm_f32"), pAdd = mkP("add_resid_f32")
let pSilu = mkP("silu_mul_f32"), pFwht = mkP("fwht_b1024_sign_to_h")
let pH1 = mkP("holo_d8_t1"), pHA = mkP("holo_d8_amx16")
let pRopeKV = mkP("qk_norm_rope_kv"), pGQA = mkP("gqa_attn_f16kv")
let pLM1 = mkP("lm_head_i8_g32"), pLMA = mkP("lm_head_i8_g32_amx16")

let nL = hdr.n_layers, d = hdr.d, inter = hdr.inter, nH = hdr.n_heads, nKV = hdr.n_kv, hd = hdr.head_dim, V = hdr.vocab_size
let qOut = nH * hd, kvOut = nKV * hd, maxT = 16

let tokBuf     = mkB(maxT * 4)
let xBuf       = mkB(maxT * d * 4)
let normBuf    = mkB(maxT * d * 4)
let rotHalfBuf = mkB(maxT * max(d, max(qOut, inter)) * 2)
let qBuf       = mkB(maxT * qOut * 4)
let kBuf       = mkB(maxT * kvOut * 4)
let vBuf       = mkB(maxT * kvOut * 4)
let oBuf       = mkB(maxT * qOut * 4)
let yBuf       = mkB(maxT * d * 4)
let gateBuf    = mkB(maxT * inter * 4)
let upBuf      = mkB(maxT * inter * 4)
let mlpActBuf  = mkB(maxT * inter * 4)
let logitsBuf  = mkB(maxT * V * 4)
let dummyBuf   = mkB(64)

let kvBytes = maxCtx * nKV * hd * 2
let kvK = (0..<nL).map { _ in mkB(kvBytes) }
let kvV = (0..<nL).map { _ in mkB(kvBytes) }

let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
print(String(format: "FlashHolo-Diff v1.0 | %@ | GPU: %@ | %.1f MB mmap in %.1f ms",
             hdr.model_id, dev.name, Double(fileSize)/(1024*1024), loadMs))
print(String(format: "  Arch: L=%d d=%d inter=%d H=%d KV=%d hd=%d V=%d | Shared L2 Basis: %d KB (%dx%d, %.2f b/w) | Max Block B=%d",
             nL, d, inter, nH, nKV, hd, V, hdr.n_atoms * hdr.atom_dim * 2 / 1024, hdr.n_atoms, hdr.atom_dim, hdr.bits_per_weight, maxT))

func encHolo(_ enc: MTLComputeCommandEncoder, _ T: Int, _ M: Int, _ K: Int, _ idxOff: Int, _ scOff: Int, _ outBuf: MTLBuffer) {
    var hp = HoloP(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad0: 0)
    enc.setComputePipelineState(T == 1 ? pH1 : pHA)
    enc.setBuffer(rotHalfBuf, offset: 0, index: 0)
    enc.setBuffer(wBuf, offset: hdr.global.u_global, index: 1)
    enc.setBuffer(wBuf, offset: hdr.global.mag16, index: 2)
    enc.setBuffer(wBuf, offset: idxOff, index: 3)
    enc.setBuffer(wBuf, offset: scOff, index: 4)
    enc.setBuffer(outBuf, offset: 0, index: 5)
    enc.setBytes(&hp, length: MemoryLayout<HoloP>.stride, index: 6)
    let tgW = (T == 1) ? ((M + 15) / 16) : ((M + 63) / 64)
    enc.dispatchThreadgroups(MTLSize(width: tgW, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func forwardBatch(_ toks: [UInt32], pos0: Int, isBidir: Bool = false, runLM: Bool = true) -> Double {
    let T = toks.count
    precondition(T >= 1 && T <= maxT)
    let tp = tokBuf.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<T { tp[i] = toks[i] }

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    var ep = EmbP(T: UInt32(T), d: UInt32(d), V: UInt32(V), pad: 0)
    enc.setComputePipelineState(pEmb)
    enc.setBuffer(tokBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: hdr.global.embed_q, index: 1)
    enc.setBuffer(wBuf, offset: hdr.global.embed_s, index: 2); enc.setBuffer(xBuf, offset: 0, index: 3)
    enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 4)
    enc.dispatchThreads(MTLSize(width: d, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

    var np   = NormP(T: UInt32(T), d: UInt32(d), eps: hdr.rms_eps, pad: 0)
    var fpD  = FwhtP(T: UInt32(T), K: UInt32(d), pad0: 0, pad1: 0)
    var fpQ  = FwhtP(T: UInt32(T), K: UInt32(qOut), pad0: 0, pad1: 0)
    var fpI  = FwhtP(T: UInt32(T), K: UInt32(inter), pad0: 0, pad1: 0)
    var rp   = RopeP(T: UInt32(T), pos0: UInt32(pos0), nH: UInt32(nH), nKV: UInt32(nKV), hd: UInt32(hd),
                     hasNorm: hdr.has_qk_norm ? 1 : 0, hasBias: hdr.has_qkv_bias ? 1 : 0,
                     eps: hdr.rms_eps, theta: hdr.rope_theta, maxCtx: UInt32(maxCtx), pad0: 0, pad1: 0)
    var ap   = AttnP(T: UInt32(T), pos0: UInt32(pos0), nH: UInt32(nH), nKV: UInt32(nKV), hd: UInt32(hd),
                     maxCtx: UInt32(maxCtx), scale: 1.0 / sqrt(Float(hd)), isBidir: isBidir ? 1 : 0)
    var addP = EmbP(T: UInt32(T * d), d: 0, V: 0, pad: 0)
    var silP = EmbP(T: UInt32(T * inter), d: 0, V: 0, pad: 0)

    for l in 0..<nL {
        let lm = hdr.layers[l]

        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.in_norm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pFwht)
        enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.s_attn, index: 1)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 2); enc.setBytes(&fpD, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: d / 1024, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encHolo(enc, T, qOut,  d, lm.wq_idx, lm.wq_sc, qBuf)
        encHolo(enc, T, kvOut, d, lm.wk_idx, lm.wk_sc, kBuf)
        encHolo(enc, T, kvOut, d, lm.wv_idx, lm.wv_sc, vBuf)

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

        enc.setComputePipelineState(pFwht)
        enc.setBuffer(oBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.s_o, index: 1)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 2); enc.setBytes(&fpQ, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: qOut / 1024, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encHolo(enc, T, d, qOut, lm.wo_idx, lm.wo_sc, yBuf)

        enc.setComputePipelineState(pAdd)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1)
        enc.setBytes(&addP, length: MemoryLayout<EmbP>.stride, index: 2)
        enc.dispatchThreads(MTLSize(width: T * d, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // MLP
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.post_norm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pFwht)
        enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.s_mlp, index: 1)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 2); enc.setBytes(&fpD, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: d / 1024, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encHolo(enc, T, inter, d, lm.wgate_idx, lm.wgate_sc, gateBuf)
        encHolo(enc, T, inter, d, lm.wup_idx,   lm.wup_sc,   upBuf)

        enc.setComputePipelineState(pSilu)
        enc.setBuffer(gateBuf, offset: 0, index: 0); enc.setBuffer(upBuf, offset: 0, index: 1)
        enc.setBuffer(mlpActBuf, offset: 0, index: 2); enc.setBytes(&silP, length: MemoryLayout<EmbP>.stride, index: 3)
        enc.dispatchThreads(MTLSize(width: T * inter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pFwht)
        enc.setBuffer(mlpActBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.s_down, index: 1)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 2); enc.setBytes(&fpI, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: inter / 1024, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encHolo(enc, T, d, inter, lm.wdown_idx, lm.wdown_sc, yBuf)

        enc.setComputePipelineState(pAdd)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(yBuf, offset: 0, index: 1)
        enc.setBytes(&addP, length: MemoryLayout<EmbP>.stride, index: 2)
        enc.dispatchThreads(MTLSize(width: T * d, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    if runLM {
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: hdr.global.final_norm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let lmQOff = hdr.tie_word_embeddings ? hdr.global.embed_q : hdr.global.lm_q!
        let lmSOff = hdr.tie_word_embeddings ? hdr.global.embed_s : hdr.global.lm_s!
        if T == 1 {
            enc.setComputePipelineState(pLM1)
            enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lmQOff, index: 1)
            enc.setBuffer(wBuf, offset: lmSOff, index: 2); enc.setBuffer(logitsBuf, offset: 0, index: 3)
            enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (V + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pLMA)
            enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lmQOff, index: 1)
            enc.setBuffer(wBuf, offset: lmSOff, index: 2); enc.setBuffer(logitsBuf, offset: 0, index: 3)
            enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (V + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
}

func argmaxLogits(_ row: Int) -> UInt32 {
    let p = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: row * V)
    var bestI = 0; var bestV = p[0]
    for i in 1..<V { if p[i] > bestV { bestV = p[i]; bestI = i } }
    return UInt32(bestI)
}

func top5Logits(_ row: Int) -> [Int] {
    let p = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: row * V)
    var best = [(Int, Float)](repeating: (-1, -1e30), count: 5)
    for i in 0..<V {
        let v = p[i]
        if v > best[4].1 {
            best[4] = (i, v)
            var j = 4
            while j > 0 && best[j].1 > best[j - 1].1 { best.swapAt(j, j - 1); j -= 1 }
        }
    }
    return best.map { $0.0 }
}

func cosineDiff(_ a: [Float], _ bPtr: UnsafePointer<Float>) -> (Double, Float) {
    var dot = 0.0, n1 = 0.0, n2 = 0.0, mx: Float = 0
    for i in 0..<V {
        let x = a[i], y = bPtr[i]
        dot += Double(x) * Double(y); n1 += Double(x) * Double(x); n2 += Double(y) * Double(y)
        mx = max(mx, abs(x - y))
    }
    return (dot / (sqrt(n1) * sqrt(n2) + 1e-12), mx)
}

// 1) Exact Parity Check across T=1, T=8 AMX, AND B=16 AMX!
if !verifyIds.isEmpty {
    for (i, tok) in verifyIds.enumerated() { _ = forwardBatch([tok], pos0: i, isBidir: false, runLM: (i == verifyIds.count - 1)) }
    let t1Logits = Array(UnsafeBufferPointer(start: logitsBuf.contents().assumingMemoryBound(to: Float.self), count: V))
    print("  [Parity T=1]  Top-5 = \(top5Logits(0))")

    var pos = 0, lastT = 1
    while pos < verifyIds.count {
        let chunk = Array(verifyIds[pos..<min(pos + 8, verifyIds.count)])
        lastT = chunk.count
        _ = forwardBatch(chunk, pos0: pos, isBidir: false, runLM: (pos + chunk.count == verifyIds.count))
        pos += chunk.count
    }
    let (cos8, md8) = cosineDiff(t1Logits, logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: (lastT - 1) * V))
    print(String(format: "  [Parity T=8]  Top-5 = %@ | T=1 vs T=8  cos = %.6f | MaxDiff = %.4f", "\(top5Logits(lastT - 1))", cos8, md8))

    pos = 0; lastT = 1
    while pos < verifyIds.count {
        let chunk = Array(verifyIds[pos..<min(pos + 16, verifyIds.count)])
        lastT = chunk.count
        _ = forwardBatch(chunk, pos0: pos, isBidir: false, runLM: (pos + chunk.count == verifyIds.count))
        pos += chunk.count
    }
    let (cos16, md16) = cosineDiff(t1Logits, logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: (lastT - 1) * V))
    print(String(format: "  [Parity B=16] Top-5 = %@ | T=1 vs B=16 cos = %.6f | MaxDiff = %.4f", "\(top5Logits(lastT - 1))", cos16, md16))

    if let dp = dumpLogitsPath {
        try Data(bytes: t1Logits, count: V * 4).write(to: URL(fileURLWithPath: dp))
    }
}

// 2) T=1, T=8, and B=16 Block-Diffusion Speed & Trunk/LM Profile
if benchToks > 0 {
    for i in 0..<4 { _ = forwardBatch([UInt32(100 + i)], pos0: i, isBidir: false, runLM: true) }
    var gpuSum = 0.0, trunkSum = 0.0, tok: UInt32 = 128
    let wall0 = CFAbsoluteTimeGetCurrent()
    for i in 0..<benchToks {
        gpuSum += forwardBatch([tok], pos0: 4 + i, isBidir: false, runLM: true)
        tok = argmaxLogits(0)
    }
    let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1000.0
    for i in 0..<16 { trunkSum += forwardBatch([tok], pos0: 4 + i, isBidir: false, runLM: false) }
    trunkSum /= 16.0
    print(String(format: "  [Bench T=1]  %d tok | Wall: %5.1f tok/s (%.2f ms) | GPU: %5.1f tok/s (Trunk %.2f + LM %.2f = %.2f ms)",
                 benchToks, Double(benchToks)*1000.0/wallMs, wallMs/Double(benchToks),
                 Double(benchToks)*1000.0/gpuSum, trunkSum, gpuSum/Double(benchToks) - trunkSum, gpuSum/Double(benchToks)))
}

if benchT8 > 0 {
    let d8: [UInt32] = [120, 450, 892, 1300, 2104, 3310, 4501, 5120]
    _ = forwardBatch(d8, pos0: 0, isBidir: false, runLM: true)
    var gpuSum = 0.0, trunkSum = 0.0
    let wall0 = CFAbsoluteTimeGetCurrent()
    for s in 0..<benchT8 { gpuSum += forwardBatch(d8, pos0: 8 + s * 8, isBidir: false, runLM: true) }
    let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1000.0
    for s in 0..<8 { trunkSum += forwardBatch(d8, pos0: 8 + s * 8, isBidir: false, runLM: false) }
    let wStep = wallMs / Double(benchT8), gStep = gpuSum / Double(benchT8), tStep = trunkSum / 8.0
    print(String(format: "  [Bench T=8]  %d steps | Wall: %.2f ms (GPU: Trunk %.2f + LM %.2f = %.2f ms) | Raw8: %5.1f t/s | Spec(4t): %5.1f t/s",
                 benchT8, wStep, tStep, gStep - tStep, gStep, 8000.0/wStep, 4000.0/wStep))
}

if benchB16 > 0 {
    let d16: [UInt32] = [120, 450, 892, 1300, 2104, 3310, 4501, 5120, 200, 610, 994, 1502, 2280, 3490, 4612, 5288]
    _ = forwardBatch(d16, pos0: 0, isBidir: true, runLM: true)
    var gpuSum = 0.0, trunkSum = 0.0
    let wall0 = CFAbsoluteTimeGetCurrent()
    for s in 0..<benchB16 {
        // Bidirectional-within-block KV-cached Block-Diffusion pass (4 steps per 16-token block)
        let blkPos = 16 + (s / 4) * 16
        gpuSum += forwardBatch(d16, pos0: blkPos, isBidir: true, runLM: true)
    }
    let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1000.0
    for s in 0..<8 { trunkSum += forwardBatch(d16, pos0: 16 + s * 16, isBidir: true, runLM: false) }
    let wStep = wallMs / Double(benchB16), gStep = gpuSum / Double(benchB16), tStep = trunkSum / 8.0
    print(String(format: "  [Bench B=16] %d steps (Bidir Block-Diff) | Wall: %.2f ms (GPU: Trunk %.2f + LM %.2f = %.2f ms)",
                 benchB16, wStep, tStep, gStep - tStep, gStep))
    print(String(format: "    -> Raw16 Prefill/Parallel: %5.1f tok/s | 4-Step Block-Diff (ZERO drafter): %5.1f tok/s | 3-Step: %5.1f tok/s!",
                 16000.0/wStep, 16000.0/(4.0*wStep), 16000.0/(3.0*wStep)))
}

// 3) Live Zero-Drafter B=16 Parallel Jacobi Block-Refinement + Exact Greedy Parity Check!
if jacobiToks > 0 {
    let prompt: [UInt32] = verifyIds.isEmpty ? [467, 13849, 80, 198, 1277, 13442, 1380, 19412, 11, 7960, 11, 20030] : verifyIds
    // Reference T=1 greedy
    var refOut = [UInt32](); var pos = 0
    for (i, t) in prompt.enumerated() { _ = forwardBatch([t], pos0: i, isBidir: false, runLM: (i == prompt.count - 1)); pos = i + 1 }
    var cur = argmaxLogits(0); refOut.append(cur)
    let t1_0 = CFAbsoluteTimeGetCurrent()
    for _ in 1..<jacobiToks { _ = forwardBatch([cur], pos0: pos, isBidir: false, runLM: true); pos += 1; cur = argmaxLogits(0); refOut.append(cur) }
    let t1Ms = (CFAbsoluteTimeGetCurrent() - t1_0) * 1000.0

    // Zero-Drafter B=16 Jacobi Fixed-Point Block Refinement (exact causal greedy parity!)
    var jacOut = [UInt32](); pos = 0
    for (i, t) in prompt.enumerated() { _ = forwardBatch([t], pos0: i, isBidir: false, runLM: (i == prompt.count - 1)); pos = i + 1 }
    cur = argmaxLogits(0); jacOut.append(cur)
    var block = [UInt32](repeating: cur, count: 16)
    var steps = 0
    let j0 = CFAbsoluteTimeGetCurrent()
    while jacOut.count < jacobiToks {
        _ = forwardBatch(block, pos0: pos, isBidir: false, runLM: true)
        steps += 1
        var preds = [UInt32](repeating: 0, count: 16)
        for k in 0..<16 { preds[k] = argmaxLogits(k) }

        // Advance contiguous verified fixed-point prefix!
        var adv = 0
        for k in 0..<15 {
            if preds[k] == block[k + 1] {
                adv += 1
                if jacOut.count < jacobiToks { jacOut.append(preds[k]) }
            } else {
                // Mismatch at k: accept true preds[k], shift remaining parallel guesses!
                let nextTok = preds[k]
                if jacOut.count < jacobiToks { jacOut.append(nextTok) }
                pos += adv + 1
                var nextBlk = [UInt32](repeating: nextTok, count: 16)
                nextBlk[0] = nextTok
                for m in 1..<16 {
                    let src = k + m
                    nextBlk[m] = (src < 16) ? preds[src] : preds[15]
                }
                block = nextBlk
                adv = -1
                break
            }
        }
        if adv == 15 {
            // Entire 16-token block converged! Take bonus token preds[15] too!
            let bonus = preds[15]
            if jacOut.count < jacobiToks { jacOut.append(bonus) }
            pos += 16
            block = [UInt32](repeating: bonus, count: 16)
        }
    }
    let jMs = (CFAbsoluteTimeGetCurrent() - j0) * 1000.0
    var match = 0
    for i in 0..<min(refOut.count, jacOut.count) { if refOut[i] == jacOut[i] { match += 1 } }
    print(String(format: "  [Zero-Drafter B=16 Jacobi] %d tok | Exact Greedy Parity: %d/%d | Avg %.2f tok/step (%d steps)",
                 jacobiToks, match, jacobiToks, Double(jacobiToks - 1)/Double(steps), steps))
    print(String(format: "    T=1: %5.1f tok/s (%.1f ms) | B=16 Jacobi: %5.1f tok/s (%.1f ms)",
                 Double(jacobiToks - 1)*1000.0/t1Ms, t1Ms, Double(jacobiToks - 1)*1000.0/jMs, jMs))
}
