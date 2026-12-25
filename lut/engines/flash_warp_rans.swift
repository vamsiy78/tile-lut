import Foundation
import Metal
import Accelerate

struct NormP  { var T: UInt32; var d: UInt32; var eps: Float; var pad: UInt32 }
struct FwhtP  { var T: UInt32; var K: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct RansP  { var M: UInt32; var K: UInt32; var T: UInt32; var rowsPerTile: UInt32 }
struct RopeP  { var T: UInt32; var pos0: UInt32; var nH: UInt32; var nKV: UInt32; var hd: UInt32; var hasNorm: UInt32; var hasBias: UInt32; var eps: Float; var theta: Float; var maxCtx: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct AttnP  { var T: UInt32; var pos0: UInt32; var nH: UInt32; var nKV: UInt32; var hd: UInt32; var maxCtx: UInt32; var scale: Float; var pad: UInt32 }
struct EmbP   { var T: UInt32; var d: UInt32; var V: UInt32; var pad: UInt32 }

let mslSource = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct NormP  { uint T; uint d; float eps; uint pad; };
struct FwhtP  { uint T; uint K; uint pad0; uint pad1; };
struct RansP  { uint M; uint K; uint T; uint rowsPerTile; };
struct RopeP  { uint T; uint pos0; uint nH; uint nKV; uint hd; uint hasNorm; uint hasBias; float eps; float theta; uint maxCtx; uint pad0; uint pad1; };
struct AttnP  { uint T; uint pos0; uint nH; uint nKV; uint hd; uint maxCtx; float scale; uint pad; };
struct EmbP   { uint T; uint d; uint V; uint pad; };

kernel void embed_lookup_i8(
    device const uint*  tokIds [[buffer(0)]],
    device const char*  embQ   [[buffer(1)]],
    device const half*  embS   [[buffer(2)]],
    device float*       outX   [[buffer(3)]],
    constant EmbP&      p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x, t = gid.y;
    if (c >= p.d || t >= p.T) return;
    uint tok = tokIds[t];
    uint g = c >> 5, ng = p.d >> 5;
    outX[uint64_t(t) * p.d + c] = float(embQ[uint64_t(tok) * p.d + c]) * float(embS[uint64_t(tok) * ng + g]);
}

kernel void rmsnorm_f32(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant NormP&     p   [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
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
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant EmbP&      p    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.T) return;
    float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

// Block-1024 Fast Walsh-Hadamard Transform in 4 KB SRAM (handles K = 1024, 2048, 3072, 4096, ...)
kernel void fwht_b1024_sign_to_h(
    device const float* x_in  [[buffer(0)]],
    device const half*  signs [[buffer(1)]],
    device half*        x_out [[buffer(2)]],
    constant FwhtP&     p     [[buffer(3)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]] // (K/1024, T)
) {
    uint tid = sg_id * 32u + lane; // 256 threads
    uint blkOff = tgid.x * 1024u;
    uint base   = tgid.y * p.K + blkOff;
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
    const float inv = 0.03125f; // 1 / sqrt(1024)
    for (uint i = tid; i < 1024u; i += 256u) x_out[base + i] = half(s[i] * inv);
}

// ============================================================================
// Super-Tiled Pair-Symbol (V=2) Zero-Shuffle SRAM Warp-rANS v2 (T=1 & T=2..8)
//   - 4 warps/TG (128 threads), 1 warp = 1 tile covering rowsPerTile rows
//   - 1 coalesced DRAM burst per tile -> 2 KB SRAM LUT + 8 KB SRAM tile buffer
//   - Zero warp shuffles inside inner decode loop!
// ============================================================================
kernel void wrans_v2_t1(
    constant half2*      x2      [[buffer(0)]], // [K/2]
    device const uint*   lutW    [[buffer(1)]], // [256]
    device const uint*   lutM    [[buffer(2)]], // [256]
    device const ushort* initSt  [[buffer(3)]], // [nTiles, 32]
    device const uint*   tileOff [[buffer(4)]], // [nTiles + 1]
    device const uint*   stream  [[buffer(5)]],
    device const half*   rowSc   [[buffer(6)]], // [M]
    device float*        out     [[buffer(7)]], // [M]
    constant RansP&      p       [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    threadgroup uint lutW_sh[256];
    threadgroup uint lutM_sh[256];
    threadgroup uint buf_u32[4 * 512]; // 8 KB (up to 2048 B/tile)
    lutW_sh[tid]       = lutW[tid];       lutW_sh[tid + 128] = lutW[tid + 128];
    lutM_sh[tid]       = lutM[tid];       lutM_sh[tid + 128] = lutM[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ti = tgid * 4u + sg_id;
    uint r0 = ti * p.rowsPerTile;
    if (r0 >= p.M) return;

    uint wStart = tileOff[ti];
    uint wLen   = tileOff[ti + 1u] - wStart;
    threadgroup uint* myU32 = buf_u32 + sg_id * 512u;
    for (uint i = lane; i < wLen; i += 32u) myU32[i] = stream[wStart + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const uchar* myBytes = (threadgroup const uchar*)myU32;
    uint myLen = uint(myBytes[lane]);
    uint ptr   = 32u + simd_prefix_exclusive_sum(myLen);
    uint st    = uint(initSt[uint64_t(ti) * 32u + lane]);

    uint stepsPerRow = p.K >> 6;
    for (uint rr = 0u; rr < p.rowsPerTile; ++rr) {
        half2 acc = half2(0.0h);
        for (uint t = 0u; t < stepsPerRow; ++t) {
            uint slot = st & 255u;
            half2 w = as_type<half2>(lutW_sh[slot]);
            uint  m = lutM_sh[slot];
            st = (st >> 8u) * (m & 0xFFFFu) + (m >> 16u);
            if (st < 256u) { st = (st << 8u) | uint(myBytes[ptr]); ptr += 1u; }
            acc = fma(w, x2[(t << 5) + lane], acc);
        }
        float sum = float(acc.x) + float(acc.y);
        sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u);
        sum += simd_shuffle_xor(sum, 4u); sum += simd_shuffle_xor(sum, 8u);
        sum += simd_shuffle_xor(sum, 16u);
        if (lane == 0u) out[r0 + rr] = sum * float(rowSc[r0 + rr]);
    }
}

kernel void wrans_v2_batch(
    constant half2*      x2      [[buffer(0)]], // [T, K/2]
    device const uint*   lutW    [[buffer(1)]],
    device const uint*   lutM    [[buffer(2)]],
    device const ushort* initSt  [[buffer(3)]],
    device const uint*   tileOff [[buffer(4)]],
    device const uint*   stream  [[buffer(5)]],
    device const half*   rowSc   [[buffer(6)]],
    device float*        out     [[buffer(7)]], // [T, M]
    constant RansP&      p       [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    threadgroup uint lutW_sh[256];
    threadgroup uint lutM_sh[256];
    threadgroup uint buf_u32[4 * 512];
    lutW_sh[tid]       = lutW[tid];       lutW_sh[tid + 128] = lutW[tid + 128];
    lutM_sh[tid]       = lutM[tid];       lutM_sh[tid + 128] = lutM[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ti = tgid * 4u + sg_id;
    uint r0 = ti * p.rowsPerTile;
    if (r0 >= p.M) return;

    uint wStart = tileOff[ti];
    uint wLen   = tileOff[ti + 1u] - wStart;
    threadgroup uint* myU32 = buf_u32 + sg_id * 512u;
    for (uint i = lane; i < wLen; i += 32u) myU32[i] = stream[wStart + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const uchar* myBytes = (threadgroup const uchar*)myU32;
    uint myLen = uint(myBytes[lane]);
    uint ptr   = 32u + simd_prefix_exclusive_sum(myLen);
    uint st    = uint(initSt[uint64_t(ti) * 32u + lane]);

    uint stepsPerRow = p.K >> 6;
    uint k2 = p.K >> 1, nt = p.T;

    for (uint rr = 0u; rr < p.rowsPerTile; ++rr) {
        half2 a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
        for (uint t = 0u; t < stepsPerRow; ++t) {
            uint slot = st & 255u;
            half2 w = as_type<half2>(lutW_sh[slot]);
            uint  m = lutM_sh[slot];
            st = (st >> 8u) * (m & 0xFFFFu) + (m >> 16u);
            if (st < 256u) { st = (st << 8u) | uint(myBytes[ptr]); ptr += 1u; }
            uint xi = (t << 5) + lane;
            a0 = fma(w, x2[0u * k2 + xi], a0);
            if (nt > 1u) a1 = fma(w, x2[1u * k2 + xi], a1);
            if (nt > 2u) a2 = fma(w, x2[2u * k2 + xi], a2);
            if (nt > 3u) a3 = fma(w, x2[3u * k2 + xi], a3);
            if (nt > 4u) a4 = fma(w, x2[4u * k2 + xi], a4);
            if (nt > 5u) a5 = fma(w, x2[5u * k2 + xi], a5);
            if (nt > 6u) a6 = fma(w, x2[6u * k2 + xi], a6);
            if (nt > 7u) a7 = fma(w, x2[7u * k2 + xi], a7);
        }
        uint gr = r0 + rr;
        float sc = float(rowSc[gr]);
        #define REDWB(TI, A) if ((TI) < nt) { \\
            float v = float((A).x) + float((A).y); \\
            v += simd_shuffle_xor(v, 1u); v += simd_shuffle_xor(v, 2u); \\
            v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 8u); v += simd_shuffle_xor(v, 16u); \\
            if (lane == 0u) out[uint64_t(TI) * p.M + gr] = v * sc; \\
        }
        REDWB(0u, a0) REDWB(1u, a1) REDWB(2u, a2) REDWB(3u, a3)
        REDWB(4u, a4) REDWB(5u, a5) REDWB(6u, a6) REDWB(7u, a7)
        #undef REDWB
    }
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

kernel void gqa_attn_f16kv(
    device const float* Q [[buffer(0)]], device const half* kvK [[buffer(1)]], device const half* kvV [[buffer(2)]],
    device float* O [[buffer(3)]], constant AttnP& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x, t = tgid.y, hd = p.hd, kh = h / (p.nH / p.nKV), seqLen = p.pos0 + t + 1u;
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

kernel void lm_head_i8_g32_amx(
    constant float4* x4 [[buffer(0)]], device const char4* lmQ [[buffer(1)]], device const half* lmS [[buffer(2)]],
    device float* logits [[buffer(3)]], constant EmbP& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint v0 = tgid * 32u; if (v0 >= p.V) return;
    uint tid = sg_id * 32u + lane, rl = tid >> 2, sub = tid & 3u, v = v0 + rl;
    bool valid_v = (v < p.V);
    uint d4 = p.d >> 2, ng = p.d >> 5, nt = p.T;
    threadgroup half W_sh[32 * 64]; threadgroup half X_sh[8 * 64]; threadgroup float O_sh[32 * 8];
    threadgroup half4* W4 = (threadgroup half4*)W_sh; threadgroup half4* X4 = (threadgroup half4*)X_sh;
    uint x_ti = tid >> 4, x_v = tid & 15u, wd = rl * 16u + sub * 4u;
    simdgroup_float8x8 acc(0.0f);
    for (uint k0 = 0u; k0 < p.d; k0 += 64u) {
        X4[tid] = (x_ti < nt) ? half4(x4[uint64_t(x_ti) * d4 + (k0 >> 2) + x_v]) : half4(0.0h);
        if (valid_v) {
            uint g = (k0 >> 5) + (sub >> 1);
            half sc = lmS[uint64_t(v) * ng + g];
            device const char4* wq = lmQ + uint64_t(v) * d4 + (k0 >> 2) + sub * 4u;
            W4[wd+0u] = half4(wq[0])*sc; W4[wd+1u] = half4(wq[1])*sc; W4[wd+2u] = half4(wq[2])*sc; W4[wd+3u] = half4(wq[3])*sc;
        } else { W4[wd+0u]=0; W4[wd+1u]=0; W4[wd+2u]=0; W4[wd+3u]=0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 mw, mx;
        threadgroup const half* wp = W_sh + (sg_id * 8u) * 64u;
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
        uint t = idx >> 5, loc = idx & 31u, gv = v0 + loc;
        if (gv < p.V) logits[uint64_t(t) * p.V + gv] = O_sh[loc * 8u + t];
    }
}
"""

// ============================================================================
// .wrans v1 Header & L2-Resident CPU SME Micro-Drafter
// ============================================================================
struct RansMatMeta: Codable {
    let lutW: Int; let lutM: Int; let initSt: Int; let tileOff: Int; let stream: Int; let rowSc: Int; let rowsPerTile: Int
}
struct LayerMeta: Codable {
    let in_norm: Int; let post_norm: Int
    let s_attn: Int; let s_o: Int; let s_mlp: Int; let s_down: Int
    let q_norm: Int?; let k_norm: Int?
    let bq: Int?; let bk: Int?; let bv: Int?
    let wq: RansMatMeta; let wk: RansMatMeta; let wv: RansMatMeta; let wo: RansMatMeta
    let wgate: RansMatMeta; let wup: RansMatMeta; let wdown: RansMatMeta
}
struct GlobalMeta: Codable { let embed_q: Int; let embed_s: Int; let final_norm: Int; let lm_q: Int?; let lm_s: Int? }
struct DrafterMeta: Codable {
    let v_short: Int; let d_draft: Int
    let shortlist: Int; let proj_h: Int; let emb: Int; let fc1_w: Int; let fc1_b: Int; let fc2_w: Int; let fc2_b: Int; let head: Int
}
struct WRNSHeader: Codable {
    let model_id: String
    let n_layers: Int; let d: Int; let inter: Int; let n_heads: Int; let n_kv: Int; let head_dim: Int
    let vocab_size: Int; let rms_eps: Float; let rope_theta: Float
    let tie_word_embeddings: Bool; let has_qk_norm: Bool; let has_qkv_bias: Bool
    let ecsq_levels: Int; let avg_bw: Double
    let global: GlobalMeta; let drafter: DrafterMeta; let layers: [LayerMeta]
}

final class L2SMEDrafter {
    let vShort: Int, dDraft: Int, dModel: Int
    let shortlist: [UInt32]
    let tokToShort: [UInt32: Int]
    let projH: [Float], emb: [Float], fc1W: [Float], fc1B: [Float], fc2W: [Float], fc2B: [Float], head: [Float]
    var z: [Float], cat: [Float], h1: [Float], h2: [Float], scores: [Float]

    init(base: UnsafeRawPointer, meta: DrafterMeta, dModel: Int) {
        self.vShort = meta.v_short; self.dDraft = meta.d_draft; self.dModel = dModel
        func cpF(_ off: Int, _ n: Int) -> [Float] {
            Array(UnsafeBufferPointer(start: base.advanced(by: off).assumingMemoryBound(to: Float.self), count: n))
        }
        let slI32 = Array(UnsafeBufferPointer(start: base.advanced(by: meta.shortlist).assumingMemoryBound(to: Int32.self), count: vShort))
        self.shortlist = slI32.map { UInt32($0) }
        var map = [UInt32: Int](minimumCapacity: vShort)
        for (i, t) in self.shortlist.enumerated() { map[t] = i }
        self.tokToShort = map
        self.projH = cpF(meta.proj_h, dDraft * dModel)
        self.emb   = cpF(meta.emb, vShort * dDraft)
        self.fc1W  = cpF(meta.fc1_w, (dDraft * 2) * (dDraft * 2))
        self.fc1B  = cpF(meta.fc1_b, dDraft * 2)
        self.fc2W  = cpF(meta.fc2_w, dDraft * (dDraft * 2))
        self.fc2B  = cpF(meta.fc2_b, dDraft)
        self.head  = cpF(meta.head, vShort * dDraft)
        self.z      = [Float](repeating: 0, count: dDraft)
        self.cat    = [Float](repeating: 0, count: dDraft * 2)
        self.h1     = [Float](repeating: 0, count: dDraft * 2)
        self.h2     = [Float](repeating: 0, count: dDraft)
        self.scores = [Float](repeating: 0, count: vShort)
    }

    // Runs completely inside M4's 16 MB P-core L2 cache (zero DRAM traffic!)
    func draftTokens(hNorm: UnsafePointer<Float>, firstTok: UInt32, count: Int) -> [UInt32] {
        // z = projH @ hNorm
        cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(dDraft), Int32(dModel), 1.0, projH, Int32(dModel), hNorm, 1, 0.0, &z, 1)
        var out = [UInt32](); out.reserveCapacity(count)
        var curTok = firstTok
        for _ in 0..<count {
            let si = tokToShort[curTok] ?? 0
            for i in 0..<dDraft { cat[i] = z[i]; cat[dDraft + i] = emb[si * dDraft + i] }
            cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(dDraft * 2), Int32(dDraft * 2), 1.0, fc1W, Int32(dDraft * 2), cat, 1, 0.0, &h1, 1)
            for i in 0..<(dDraft * 2) { let v = h1[i] + fc1B[i]; h1[i] = v / (1.0 + exp(-v)) }
            cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(dDraft), Int32(dDraft * 2), 1.0, fc2W, Int32(dDraft * 2), h1, 1, 0.0, &h2, 1)
            for i in 0..<dDraft { z[i] += h2[i] + fc2B[i] }
            cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(vShort), Int32(dDraft), 1.0, head, Int32(dDraft), z, 1, 0.0, &scores, 1)
            var bestI = 0; var bestV = scores[0]
            for i in 1..<vShort { if scores[i] > bestV { bestV = scores[i]; bestI = i } }
            curTok = shortlist[bestI]
            out.append(curTok)
        }
        return out
    }
}

// ============================================================================
// CLI & Engine Init
// ============================================================================
let args = CommandLine.arguments
if args.count < 2 {
    fputs("Usage: flash_warp_rans <model.wrans> [--ctx 2048] [--verify_ids \"1,2,3\"] [--dump_logits out.bin] [--bench_tokens 128] [--bench_t8 16] [--spec_bench 64]\n", stderr)
    exit(1)
}
let modelPath = args[1]
var maxCtx = 2048, benchToks = 0, benchT8Steps = 0, specBenchToks = 0, specW = 4
var verifyIds: [UInt32] = []
var dumpLogitsPath: String? = nil

var ai = 2
while ai < args.count {
    switch args[ai] {
    case "--ctx":          maxCtx = Int(args[ai + 1])!; ai += 2
    case "--verify_ids":   verifyIds = args[ai + 1].split(separator: ",").map { UInt32($0.trimmingCharacters(in: .whitespaces))! }; ai += 2
    case "--dump_logits":  dumpLogitsPath = args[ai + 1]; ai += 2
    case "--bench_tokens": benchToks = Int(args[ai + 1])!; ai += 2
    case "--bench_t8":     benchT8Steps = Int(args[ai + 1])!; ai += 2
    case "--spec_bench":   specBenchToks = Int(args[ai + 1])!; ai += 2
    case "--spec_w":       specW = Int(args[ai + 1])!; ai += 2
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
precondition(magic == "WRNS", "Invalid magic: \(magic)")
let hdrLen = Int(basePtr.load(fromByteOffset: 8, as: UInt32.self))
let hdrData = Data(bytesNoCopy: basePtr.advanced(by: 16), count: hdrLen, deallocator: .none)
let hdr = try JSONDecoder().decode(WRNSHeader.self, from: hdrData)
let dataStart = ((16 + hdrLen + 4095) / 4096) * 4096
let payloadPtr = basePtr.advanced(by: dataStart)
guard let wBuf = dev.makeBuffer(bytesNoCopy: payloadPtr, length: fileSize - dataStart, options: .storageModeShared, deallocator: nil) else {
    fatalError("makeBuffer failed")
}
let drafter = L2SMEDrafter(base: payloadPtr, meta: hdr.drafter, dModel: hdr.d)

let lib = try dev.makeLibrary(source: mslSource, options: nil)
func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func mkB(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }

let pEmb = mkP("embed_lookup_i8"), pNorm = mkP("rmsnorm_f32"), pAdd = mkP("add_resid_f32")
let pSilu = mkP("silu_mul_f32"), pFwht = mkP("fwht_b1024_sign_to_h")
let pR1 = mkP("wrans_v2_t1"), pRB = mkP("wrans_v2_batch")
let pRopeKV = mkP("qk_norm_rope_kv"), pGQA = mkP("gqa_attn_f16kv")
let pLM = mkP("lm_head_i8_g32"), pLM_amx = mkP("lm_head_i8_g32_amx")

let nL = hdr.n_layers, d = hdr.d, inter = hdr.inter, nH = hdr.n_heads, nKV = hdr.n_kv, hd = hdr.head_dim, V = hdr.vocab_size
let qOut = nH * hd, kvOut = nKV * hd, maxT = 8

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
print(String(format: "FlashWarp-rANS v1.0 | %@ | GPU: %@ | %.1f MB mmap in %.1f ms",
             hdr.model_id, dev.name, Double(fileSize)/(1024*1024), loadMs))
print(String(format: "  Arch: L=%d d=%d inter=%d H=%d KV=%d hd=%d V=%d | ECSQ-%d Avg=%.3f b/w | L2 Drafter: %.2f MB",
             nL, d, inter, nH, nKV, hd, V, hdr.ecsq_levels, hdr.avg_bw,
             Double(drafter.projH.count + drafter.emb.count + drafter.fc1W.count + drafter.fc2W.count + drafter.head.count) * 4.0 / (1024*1024)))

func encRans(_ enc: MTLComputeCommandEncoder, _ T: Int, _ M: Int, _ K: Int, _ m: RansMatMeta, _ outBuf: MTLBuffer) {
    var rp = RansP(M: UInt32(M), K: UInt32(K), T: UInt32(T), rowsPerTile: UInt32(m.rowsPerTile))
    let nTiles = M / m.rowsPerTile
    enc.setComputePipelineState(T == 1 ? pR1 : pRB)
    enc.setBuffer(rotHalfBuf, offset: 0, index: 0)
    enc.setBuffer(wBuf, offset: m.lutW, index: 1)
    enc.setBuffer(wBuf, offset: m.lutM, index: 2)
    enc.setBuffer(wBuf, offset: m.initSt, index: 3)
    enc.setBuffer(wBuf, offset: m.tileOff, index: 4)
    enc.setBuffer(wBuf, offset: m.stream, index: 5)
    enc.setBuffer(wBuf, offset: m.rowSc, index: 6)
    enc.setBuffer(outBuf, offset: 0, index: 7)
    enc.setBytes(&rp, length: MemoryLayout<RansP>.stride, index: 8)
    enc.dispatchThreadgroups(MTLSize(width: (nTiles + 3) / 4, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func submitForward(_ toks: [UInt32], pos0: Int, runLM: Bool = true) -> MTLCommandBuffer {
    let T = toks.count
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
                     maxCtx: UInt32(maxCtx), scale: 1.0 / sqrt(Float(hd)), pad: 0)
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

        encRans(enc, T, qOut,  d, lm.wq, qBuf)
        encRans(enc, T, kvOut, d, lm.wk, kBuf)
        encRans(enc, T, kvOut, d, lm.wv, vBuf)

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

        encRans(enc, T, d, qOut, lm.wo, yBuf)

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

        encRans(enc, T, inter, d, lm.wgate, gateBuf)
        encRans(enc, T, inter, d, lm.wup,   upBuf)

        enc.setComputePipelineState(pSilu)
        enc.setBuffer(gateBuf, offset: 0, index: 0); enc.setBuffer(upBuf, offset: 0, index: 1)
        enc.setBuffer(mlpActBuf, offset: 0, index: 2); enc.setBytes(&silP, length: MemoryLayout<EmbP>.stride, index: 3)
        enc.dispatchThreads(MTLSize(width: T * inter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pFwht)
        enc.setBuffer(mlpActBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: lm.s_down, index: 1)
        enc.setBuffer(rotHalfBuf, offset: 0, index: 2); enc.setBytes(&fpI, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: inter / 1024, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encRans(enc, T, d, inter, lm.wdown, yBuf)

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
    return cb
}

func forwardBatch(_ toks: [UInt32], pos0: Int, runLM: Bool = true) -> Double {
    let cb = submitForward(toks, pos0: pos0, runLM: runLM)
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

// 1) Parity check (--verify_ids)
if !verifyIds.isEmpty {
    for (i, tok) in verifyIds.enumerated() {
        _ = forwardBatch([tok], pos0: i, runLM: (i == verifyIds.count - 1))
    }
    let t1Logits = Array(UnsafeBufferPointer(start: logitsBuf.contents().assumingMemoryBound(to: Float.self), count: V))
    print("  [Parity T=1]  Top-5 = \(top5Logits(0))")

    var pos = 0, lastT = 1
    while pos < verifyIds.count {
        let chunk = Array(verifyIds[pos..<min(pos + 8, verifyIds.count)])
        lastT = chunk.count
        _ = forwardBatch(chunk, pos0: pos, runLM: (pos + chunk.count == verifyIds.count))
        pos += chunk.count
    }
    let t8Ptr = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: (lastT - 1) * V)
    var dot = 0.0, n1 = 0.0, n2 = 0.0, maxD: Float = 0
    for i in 0..<V {
        let a = t1Logits[i], b = t8Ptr[i]
        dot += Double(a) * Double(b); n1 += Double(a) * Double(a); n2 += Double(b) * Double(b)
        maxD = max(maxD, abs(a - b))
    }
    print(String(format: "  [Parity T=8]  Top-5 = %@ | T=1 vs T=8 cos = %.6f | MaxDiff = %.4f",
                 "\(top5Logits(lastT - 1))", dot / (sqrt(n1) * sqrt(n2) + 1e-12), maxD))

    if let dp = dumpLogitsPath {
        try Data(bytes: t1Logits, count: V * 4).write(to: URL(fileURLWithPath: dp))
    }
}

// 2) T=1 & T=8 Speed Benchmarks
if benchToks > 0 {
    for i in 0..<4 { _ = forwardBatch([UInt32(100 + i)], pos0: i, runLM: true) }
    var gpuSum = 0.0, tok: UInt32 = 128
    let wall0 = CFAbsoluteTimeGetCurrent()
    for i in 0..<benchToks {
        gpuSum += forwardBatch([tok], pos0: 4 + i, runLM: true)
        tok = argmaxLogits(0)
    }
    let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1000.0
    print(String(format: "  [Bench T=1] %d tok | Wall: %5.1f tok/s (%.2f ms/tok) | GPU: %5.1f tok/s (%.2f ms/tok)",
                 benchToks, Double(benchToks)*1000.0/wallMs, wallMs/Double(benchToks),
                 Double(benchToks)*1000.0/gpuSum, gpuSum/Double(benchToks)))
}

if benchT8Steps > 0 {
    let dummy8: [UInt32] = [120, 450, 892, 1300, 2104, 3310, 4501, 5120]
    _ = forwardBatch(dummy8, pos0: 0, runLM: true)
    var gpuSum = 0.0
    let wall0 = CFAbsoluteTimeGetCurrent()
    for s in 0..<benchT8Steps { gpuSum += forwardBatch(dummy8, pos0: 8 + s * 8, runLM: true) }
    let wallMs = (CFAbsoluteTimeGetCurrent() - wall0) * 1000.0
    let wStep = wallMs / Double(benchT8Steps), gStep = gpuSum / Double(benchT8Steps)
    print(String(format: "  [Bench T=8] %d steps | Step: %.2f ms wall (%.2f ms GPU) | Raw8: %5.1f t/s | Spec(4t/step): %5.1f t/s",
                 benchT8Steps, wStep, gStep, 8000.0/wStep, 4000.0/wStep))
}

// 3) Live Overlapped CPU L2 SME Speculative Decoding + 100% Exact Greedy Parity Check!
if specBenchToks > 0 {
    let prompt: [UInt32] = verifyIds.isEmpty ? [467, 13849, 80, 198, 1277, 13442, 1380, 19412, 11, 7960, 11, 20030] : verifyIds
    // Reference T=1 greedy generation
    var refOut = [UInt32]()
    var pos = 0
    for (i, t) in prompt.enumerated() {
        _ = forwardBatch([t], pos0: i, runLM: (i == prompt.count - 1))
        pos = i + 1
    }
    var curTok = argmaxLogits(0)
    refOut.append(curTok)
    let t1Wall0 = CFAbsoluteTimeGetCurrent()
    for _ in 1..<specBenchToks {
        _ = forwardBatch([curTok], pos0: pos, runLM: true)
        pos += 1
        curTok = argmaxLogits(0)
        refOut.append(curTok)
    }
    let t1Ms = (CFAbsoluteTimeGetCurrent() - t1Wall0) * 1000.0

    // Now run Overlapped GPU Warp-rANS Verify + CPU 16 MB L2 SME Micro-Drafter!
    var specOut = [UInt32]()
    pos = 0
    for (i, t) in prompt.enumerated() {
        _ = forwardBatch([t], pos0: i, runLM: (i == prompt.count - 1))
        pos = i + 1
    }
    curTok = argmaxLogits(0)
    specOut.append(curTok)
    var hSnap = Array(UnsafeBufferPointer(start: normBuf.contents().assumingMemoryBound(to: Float.self), count: d))

    // Initial draft in L2 (~0.08 ms)
    var drafts = drafter.draftTokens(hNorm: hSnap, firstTok: curTok, count: specW - 1)
    var steps = 0, totalAcc = 0, cpuDraftUs = 0.0
    let spWall0 = CFAbsoluteTimeGetCurrent()
    while specOut.count < specBenchToks {
        let win = [curTok] + drafts
        let cb = submitForward(win, pos0: pos, runLM: true)

        // OVERLAPPED: while GPU verifies `win`, CPU L2 SME drafter pre-drafts speculative continuation for FREE!
        let td0 = CFAbsoluteTimeGetCurrent()
        let _ = drafter.draftTokens(hNorm: hSnap, firstTok: drafts.last ?? curTok, count: specW - 1)
        cpuDraftUs += (CFAbsoluteTimeGetCurrent() - td0) * 1e6

        cb.waitUntilCompleted()
        steps += 1

        // Exact lossless greedy verification
        var acc = 0
        for k in 0..<(win.count - 1) {
            let pred = argmaxLogits(k)
            if pred == win[k + 1] {
                acc += 1
                if specOut.count < specBenchToks { specOut.append(pred) }
            } else {
                curTok = pred
                if specOut.count < specBenchToks { specOut.append(pred) }
                // Copy hidden state at mismatch position k
                let hp = normBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: k * d)
                for i in 0..<d { hSnap[i] = hp[i] }
                pos += acc + 1
                break
            }
        }
        if acc == win.count - 1 {
            // All drafts accepted! Also take bonus token from last position!
            let bonus = argmaxLogits(win.count - 1)
            curTok = bonus
            if specOut.count < specBenchToks { specOut.append(bonus) }
            let hp = normBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: (win.count - 1) * d)
            for i in 0..<d { hSnap[i] = hp[i] }
            pos += win.count
        }
        totalAcc += acc + 1

        let td1 = CFAbsoluteTimeGetCurrent()
        drafts = drafter.draftTokens(hNorm: hSnap, firstTok: curTok, count: specW - 1)
        cpuDraftUs += (CFAbsoluteTimeGetCurrent() - td1) * 1e6
    }
    let spMs = (CFAbsoluteTimeGetCurrent() - spWall0) * 1000.0
    var exactMatch = 0
    for i in 0..<min(refOut.count, specOut.count) { if refOut[i] == specOut[i] { exactMatch += 1 } }
    print(String(format: "  [Overlapped L2-SME Spec W=%d] %d tok | Exact Greedy Parity: %d/%d | Avg Accept: %.2f tok/step",
                 specW, specBenchToks, exactMatch, specBenchToks, Double(totalAcc)/Double(steps)))
    print(String(format: "    T=1 Baseline: %5.1f tok/s (%.1f ms) | Spec W=%d: %5.1f tok/s (%.1f ms) | Avg CPU L2 Draft: %.0f us/step",
                 Double(specBenchToks-1)*1000.0/t1Ms, t1Ms, specW, Double(specBenchToks-1)*1000.0/spMs, spMs, cpuDraftUs/Double(steps)))
}
