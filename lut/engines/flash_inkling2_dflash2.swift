import Foundation
import Metal
import Accelerate

// ============================================================================
// FlashInkling v2.4 + Native Metal DFlash-2 (Apache-2.0)
// Target : thinkingmachines/Inkling-2-Mini (24L -> 48 visits, NF3+NF2, INT8-KV)
// Drafter: incoai/Inkling-2-Mini-DFlash2   (5L Qwen3 + 2-tap DynConv + Rank-256)
// ============================================================================

struct InkConfig: Decodable {
    let d, nL, nH, nKv, hd, qDim, kvDim, dRel, relExt: Int
    let V_emb, V_lm, nExp, topK, inter, kConv, swaWin: Int
    let nLayersPerBlock, coreStart, coreEnd, numPasses, gateRank: Int
    let rmsEps, qkClip, relClip, logAlpha, logFloor: Float
    let gateSoftcap, upSoftcap, finalSoftcap, routeScale: Float
}
struct LayerMeta: Decodable {
    let layer: Int
    let is_full: Bool
    let is_loop: Bool
    let exp_bits: Int
    let file_off: Int
    let size: Int
    let tensors: [String: [Int]]
}
struct InkLayout: Decodable {
    let magic: String
    let version: Int
    let header_bytes: Int
    let total_bytes: Int
    let config: InkConfig
    let global_off: Int
    let global_size: Int
    let global_tensors: [String: [Int]]
    let layers: [LayerMeta]
}
struct DfConfig: Decodable {
    let d, nL, nH, nKv, hd, inter: Int
    let rmsEps, ropeTheta: Float
    let swaWin, blockSize, convGroup, convK, maskId, selRank, selTopK: Int
    let softcap: Float
    let tapIds: [Int]
    let V_lm: Int
}
struct DfLayout: Decodable {
    let magic: String
    let version: Int
    let total_bytes: Int
    let config: DfConfig
    let tensors: [String: [Int]]
}

// GPU Parameter Structs
struct NormP    { var d, T: UInt32; var eps: Float; var hasW: UInt32 }
struct Q4P      { var M, K, T, pad: UInt32 }
struct AttnResP { var d, T, nBlocks, nQ: UInt32; var eps: Float; var pad: UInt32 }
struct GateP    { var d, rank, T, ctrlIdx: UInt32; var eps: Float; var pad: UInt32 }
struct SConvP   { var C, T, kConv, isDyn: UInt32; var nH, hd, saveHist, pad0: UInt32; var invScale, pad1: Float }
struct QClipP   { var nH, dim, T, startPos: UInt32; var thresh, logAlpha, logFloor: Float; var useLog: UInt32 }
struct KNormP   { var nKv, hd, T, startPos: UInt32; var kvCap, isSwa: UInt32; var thresh, eps: Float }
struct RelP     { var nH, dRel, relExt, T: UInt32 }
struct AttnP    { var nH, nKv, hd, startPos: UInt32; var kvCap, isSwa, swaWin, relExt: UInt32; var T: UInt32; var scale: Float; var p0, p1: UInt32 }
struct RouteP   { var d, nExp, topK, T: UInt32; var scale: Float; var p0, p1, p2: UInt32 }
struct MoeP     { var M, K, T, topK: UInt32; var inter: UInt32; var gateCap, upCap, pad: Float }
struct SoftP    { var N: UInt32; var beta, p0, p1: Float }
struct AddP     { var N, pad0, pad1, pad2: UInt32 }
struct TapP     { var d, T, tapIdx, nTaps: UInt32; var dstRow, pad0, pad1, pad2: UInt32 }
struct ConvP    { var d, L, isFinish, addRes: UInt32 }
struct DfQkP    { var nH, nKv, hd, startPos: UInt32; var ropeTheta, eps: Float; var kvCap, T, isCtx, pad: UInt32 }
struct DfAttnP  { var nH, nKv, hd, totalCtx: UInt32; var L: UInt32; var scale: Float; var kvCap, swaWin: UInt32 }
struct TopKP    { var V, rows, pad0, pad1: UInt32 }
struct SwiP     { var N, pad0, pad1, pad2: UInt32 }

let mslSource = """
#include <metal_stdlib>
using namespace metal;

struct NormP    { uint d; uint T; float eps; uint hasW; };
struct Q4P      { uint M; uint K; uint T; uint pad; };
struct AttnResP { uint d; uint T; uint nBlocks; uint nQ; float eps; uint pad; };
struct GateP    { uint d; uint rank; uint T; uint ctrlIdx; float eps; uint pad; };
struct SConvP   { uint C; uint T; uint kConv; uint isDyn; uint nH; uint hd; uint saveHist; uint pad0; float invScale; float pad1; };
struct QClipP   { uint nH; uint dim; uint T; uint startPos; float thresh; float logAlpha; float logFloor; uint useLog; };
struct KNormP   { uint nKv; uint hd; uint T; uint startPos; uint kvCap; uint isSwa; float thresh; float eps; };
struct RelP     { uint nH; uint dRel; uint relExt; uint T; };
struct AttnP    { uint nH; uint nKv; uint hd; uint startPos; uint kvCap; uint isSwa; uint swaWin; uint relExt; uint T; float scale; uint p0; uint p1; };
struct RouteP   { uint d; uint nExp; uint topK; uint T; float scale; uint p0; uint p1; uint p2; };
struct MoeP     { uint M; uint K; uint T; uint topK; uint inter; float gateCap; float upCap; float pad; };
struct SoftP    { uint N; float beta; float p0; float p1; };
struct AddP     { uint N; uint pad0; uint pad1; uint pad2; };
struct TapP     { uint d; uint T; uint tapIdx; uint nTaps; uint dstRow; uint pad0; uint pad1; uint pad2; };
struct ConvP    { uint d; uint L; uint isFinish; uint addRes; };
struct DfQkP    { uint nH; uint nKv; uint hd; uint startPos; float ropeTheta; float eps; uint kvCap; uint T; uint isCtx; uint pad; };
struct DfAttnP  { uint nH; uint nKv; uint hd; uint totalCtx; uint L; float scale; uint kvCap; uint swaWin; };
struct TopKP    { uint V; uint rows; uint pad0; uint pad1; };
struct SwiP     { uint N; uint pad0; uint pad1; uint pad2; };

// ----------------------------------------------------------------------------
// 1. Q4_G64 Asymmetric Embedding Lookup (+ optional RMSNorm)
// ----------------------------------------------------------------------------
kernel void emb_q4_g64_norm(
    device const uint*  emb_q [[buffer(0)]],
    device const half*  emb_s [[buffer(1)]],
    device const half*  emb_b [[buffer(2)]],
    device const float* norm_w [[buffer(3)]],
    device const uint*  toks  [[buffer(4)]],
    device float*       out   [[buffer(5)]],
    constant NormP&     p     [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.T) return;
    uint tok = toks[t];
    uint k8 = p.d >> 3, ng = p.d >> 6;
    device const uint* rq = emb_q + uint64_t(tok) * k8;
    device const half* rs = emb_s + uint64_t(tok) * ng;
    device const half* rb = emb_b + uint64_t(tok) * ng;
    device float* dst = out + uint64_t(t) * p.d;

    threadgroup float sm[8];
    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        uint pk = rq[i >> 3];
        uint nib = (pk >> ((i & 7u) * 4u)) & 15u;
        uint g = i >> 6;
        float v = float(nib) * float(rs[g]) + float(rb[g]);
        dst[i] = v;
        ss += v * v;
    }
    if (p.hasW != 0u) {
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(p.d) + p.eps);
        for (uint i = tid; i < p.d; i += 256u) dst[i] = dst[i] * inv * norm_w[i];
    }
}

// ----------------------------------------------------------------------------
// 2. RMSNorm (FP32)
// ----------------------------------------------------------------------------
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
    device const float* src = x + uint64_t(t) * p.d;
    device float*       dst = out + uint64_t(t) * p.d;
    threadgroup float sm[8];
    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) { float v = src[i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(p.d) + p.eps);
    if (p.hasW != 0u) {
        for (uint i = tid; i < p.d; i += 256u) dst[i] = src[i] * inv * w[i];
    } else {
        for (uint i = tid; i < p.d; i += 256u) dst[i] = src[i] * inv;
    }
}

// ----------------------------------------------------------------------------
// 3. Block Attention Residual & Cross-Pass Message Attention Residual
// ----------------------------------------------------------------------------
kernel void block_attn_res_f32(
    device const float* blocks  [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* queries [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant AttnResP&  p       [[buffer(4)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.T) return;
    uint S = p.nBlocks + 1u;
    uint d = p.d;
    float inv_sqrt_d = rsqrt(float(d));

    threadgroup float sm[8], inv_rms[8], scores[4][8];
    for (uint s = 0u; s < S; ++s) {
        device const float* src = (s < p.nBlocks) ? (blocks + (uint64_t(s) * p.T + t) * d) : (partial + uint64_t(t) * d);
        float ss = 0.0f;
        for (uint i = tid; i < d; i += 256u) { float v = src[i]; ss += v * v; }
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (tid == 0u) inv_rms[s] = rsqrt(tot / float(d) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint q = 0u; q < p.nQ; ++q) {
        device const float* qv = queries + uint64_t(q) * d;
        for (uint s = 0u; s < S; ++s) {
            device const float* src = (s < p.nBlocks) ? (blocks + (uint64_t(s) * p.T + t) * d) : (partial + uint64_t(t) * d);
            float ir = inv_rms[s], dp = 0.0f;
            for (uint i = tid; i < d; i += 256u) dp += qv[i] * (src[i] * ir);
            dp = simd_sum(dp);
            if (lane == 0u) sm[sg] = dp;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
            if (tid == 0u) scores[q][s] = tot * inv_sqrt_d;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            float mx = -1e30f;
            for (uint s = 0u; s < S; ++s) mx = max(mx, scores[q][s]);
            float ls = 0.0f;
            for (uint s = 0u; s < S; ++s) { scores[q][s] = exp(scores[q][s] - mx); ls += scores[q][s]; }
            float il = 1.0f / max(ls, 1e-30f);
            for (uint s = 0u; s < S; ++s) scores[q][s] *= il;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* dst = out + (uint64_t(q) * p.T + t) * d;
        for (uint i = tid; i < d; i += 256u) {
            float acc = 0.0f;
            for (uint s = 0u; s < S; ++s) {
                device const float* src = (s < p.nBlocks) ? (blocks + (uint64_t(s) * p.T + t) * d) : (partial + uint64_t(t) * d);
                acc += scores[q][s] * (src[i] * inv_rms[s]);
            }
            dst[i] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 4. Multi-TG Loop Inter-Pass Message Gate (Batched W<=8 reads weights ONCE!)
// ----------------------------------------------------------------------------
kernel void msg_gate_prep(
    device const float* h_in [[buffer(0)]],
    device const float* m_in [[buffer(1)]],
    device float*       cat  [[buffer(2)]],
    constant GateP&     p    [[buffer(3)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.T) return;
    uint d = p.d;
    device const float* hv = h_in + uint64_t(t) * d;
    device const float* mv = m_in + uint64_t(t) * d;
    device float*       cv = cat  + uint64_t(t) * (2u * d);
    threadgroup float sm[8];
    float ssh = 0.0f, ssm = 0.0f;
    for (uint i = tid; i < d; i += 256u) { float a = hv[i], b = mv[i]; ssh += a * a; ssm += b * b; }
    ssh = simd_sum(ssh); ssm = simd_sum(ssm);
    if (lane == 0u) sm[sg] = ssh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ih = rsqrt(simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(d) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sm[sg] = ssm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float im = rsqrt(simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(d) + p.eps);
    for (uint i = tid; i < d; i += 256u) { cv[i] = hv[i] * ih; cv[d + i] = mv[i] * im; }
}

kernel void msg_gate_down_w8(
    device const float4* cat4  [[buffer(0)]],
    device const half4*  wd4   [[buffer(1)]],
    device float*        z_out [[buffer(2)]],
    constant GateP&      p     [[buffer(3)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint k = tgid.x * 4u + sg_id;
    uint t0 = tgid.y * 8u;
    if (k >= p.rank || t0 >= p.T) return;
    uint nt = min(8u, p.T - t0);
    uint k2_4 = (2u * p.d) >> 2;
    device const half4* wp = wd4 + (uint64_t(p.ctrlIdx) * p.rank + k) * k2_4;
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint i = lane; i < k2_4; i += 32u) {
        float4 wv = float4(wp[i]);
        if (0u < nt) a0 += dot(cat4[uint64_t(t0+0u)*k2_4+i], wv);
        if (1u < nt) a1 += dot(cat4[uint64_t(t0+1u)*k2_4+i], wv);
        if (2u < nt) a2 += dot(cat4[uint64_t(t0+2u)*k2_4+i], wv);
        if (3u < nt) a3 += dot(cat4[uint64_t(t0+3u)*k2_4+i], wv);
        if (4u < nt) a4 += dot(cat4[uint64_t(t0+4u)*k2_4+i], wv);
        if (5u < nt) a5 += dot(cat4[uint64_t(t0+5u)*k2_4+i], wv);
        if (6u < nt) a6 += dot(cat4[uint64_t(t0+6u)*k2_4+i], wv);
        if (7u < nt) a7 += dot(cat4[uint64_t(t0+7u)*k2_4+i], wv);
    }
    #define MGR(TI, ACC) if ((TI) < nt) { float v = simd_sum(ACC); if (lane == 0u) z_out[uint64_t(t0+(TI))*p.rank+k] = v; }
    MGR(0u,a0) MGR(1u,a1) MGR(2u,a2) MGR(3u,a3) MGR(4u,a4) MGR(5u,a5) MGR(6u,a6) MGR(7u,a7)
    #undef MGR
}

kernel void msg_gate_up_mix_w8(
    device const float* h_in [[buffer(0)]],
    device const float* m_in [[buffer(1)]],
    device const float* z_in [[buffer(2)]],
    device const half2* wf2  [[buffer(3)]],
    device const half2* wg2  [[buffer(4)]],
    device float*       out  [[buffer(5)]],
    constant GateP&     p    [[buffer(6)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint row = tgid.x * 4u + sg_id;
    uint t0 = tgid.y * 8u;
    if (row >= p.d || t0 >= p.T) return;
    uint nt = min(8u, p.T - t0);
    uint64_t woff = (uint64_t(p.ctrlIdx) * p.d + row) * 32u + lane;
    float2 wf = float2(wf2[woff]);
    float2 wg = float2(wg2[woff]);
    for (uint ti = 0u; ti < nt; ++ti) {
        device const float2* zp = (device const float2*)(z_in + uint64_t(t0 + ti) * p.rank);
        float2 zv = zp[lane];
        float df = simd_sum(dot(wf, zv));
        float dg = simd_sum(dot(wg, zv));
        if (lane == 0u) {
            uint64_t idx = uint64_t(t0 + ti) * p.d + row;
            out[idx] = (1.0f - tanh(df)) * h_in[idx] + tanh(dg) * m_in[idx];
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Single-Pass W<=8 Q4_G64 Asymmetric MatMul (Reads weights ONCE for all T<=8!)
// ----------------------------------------------------------------------------
kernel void q4_g64_asym_w8(
    device const float4* x4  [[buffer(0)]],
    device const uint*   qw  [[buffer(1)]],
    device const half*   sc  [[buffer(2)]],
    device const half*   bi  [[buffer(3)]],
    device float*        out [[buffer(4)]],
    constant Q4P&        p   [[buffer(5)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint row = tgid.x * 4u + sg_id;
    uint t0 = tgid.y * 8u;
    if (row >= p.M || t0 >= p.T) return;
    uint nt = min(8u, p.T - t0);
    uint k4 = p.K >> 2, k8 = p.K >> 3, ng = p.K >> 6;
    device const uint* qrow = qw + uint64_t(row) * k8;
    device const half* srow = sc + uint64_t(row) * ng;
    device const half* brow = bi + uint64_t(row) * ng;

    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint u = lane; u < k8; u += 32u) {
        uint w = qrow[u];
        uint g = u >> 3;
        float s = float(srow[g]), b = float(brow[g]);
        float4 w0 = float4(float((w>>0)&15u),  float((w>>4)&15u),  float((w>>8)&15u),  float((w>>12)&15u)) * s + b;
        float4 w1 = float4(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u)) * s + b;
        uint xo = u * 2u;
        #define Q4A(TI, ACC) if ((TI) < nt) { device const float4* xp = x4 + uint64_t(t0 + (TI)) * k4 + xo; ACC += dot(w0, xp[0]) + dot(w1, xp[1]); }
        Q4A(0u, a0) Q4A(1u, a1) Q4A(2u, a2) Q4A(3u, a3)
        Q4A(4u, a4) Q4A(5u, a5) Q4A(6u, a6) Q4A(7u, a7)
        #undef Q4A
    }
    #define Q4R(TI, ACC) if ((TI) < nt) { float v = simd_sum(ACC); if (lane == 0u) out[uint64_t(t0 + (TI)) * p.M + row] = v; }
    Q4R(0u, a0) Q4R(1u, a1) Q4R(2u, a2) Q4R(3u, a3)
    Q4R(4u, a4) Q4R(5u, a5) Q4R(6u, a6) Q4R(7u, a7)
    #undef Q4R
}

// 5b. Fused 3-Proj Q4_G64 (wq + gate_attn + wr, single pass W<=8!)
kernel void q4_g64_fused3_w8(
    device const float4* x4   [[buffer(0)]],
    device const uint*   qw0  [[buffer(1)]], device const half* sc0 [[buffer(2)]], device const half* bi0 [[buffer(3)]], device float* out0 [[buffer(4)]],
    device const uint*   qw1  [[buffer(5)]], device const half* sc1 [[buffer(6)]], device const half* bi1 [[buffer(7)]], device float* out1 [[buffer(8)]],
    device const uint*   qw2  [[buffer(9)]], device const half* sc2 [[buffer(10)]], device const half* bi2 [[buffer(11)]], device float* out2 [[buffer(12)]],
    constant Q4P&        p0   [[buffer(13)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint gr = tgid.x * 4u + sg_id;
    uint t0 = tgid.y * 8u;
    uint M0 = p0.M, M2 = p0.pad, totM = M0 + M0 + M2;
    if (gr >= totM || t0 >= p0.T) return;
    uint nt = min(8u, p0.T - t0);
    uint k4 = p0.K >> 2, k8 = p0.K >> 3, ng = p0.K >> 6;

    device const uint* qw; device const half* sc; device const half* bi; device float* out;
    uint row, Mloc;
    if (gr < M0)           { row = gr;         Mloc = M0; qw = qw0; sc = sc0; bi = bi0; out = out0; }
    else if (gr < 2u * M0) { row = gr - M0;    Mloc = M0; qw = qw1; sc = sc1; bi = bi1; out = out1; }
    else                   { row = gr - 2u*M0; Mloc = M2; qw = qw2; sc = sc2; bi = bi2; out = out2; }

    device const uint* qrow = qw + uint64_t(row) * k8;
    device const half* srow = sc + uint64_t(row) * ng;
    device const half* brow = bi + uint64_t(row) * ng;
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint u = lane; u < k8; u += 32u) {
        uint w = qrow[u];
        uint g = u >> 3;
        float s = float(srow[g]), b = float(brow[g]);
        float4 w0 = float4(float((w>>0)&15u),  float((w>>4)&15u),  float((w>>8)&15u),  float((w>>12)&15u)) * s + b;
        float4 w1 = float4(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u)) * s + b;
        uint xo = u * 2u;
        #define Q3A(TI, ACC) if ((TI) < nt) { device const float4* xp = x4 + uint64_t(t0 + (TI)) * k4 + xo; ACC += dot(w0, xp[0]) + dot(w1, xp[1]); }
        Q3A(0u, a0) Q3A(1u, a1) Q3A(2u, a2) Q3A(3u, a3)
        Q3A(4u, a4) Q3A(5u, a5) Q3A(6u, a6) Q3A(7u, a7)
        #undef Q3A
    }
    #define Q3R(TI, ACC) if ((TI) < nt) { float v = simd_sum(ACC); if (lane == 0u) out[uint64_t(t0 + (TI)) * Mloc + row] = v; }
    Q3R(0u, a0) Q3R(1u, a1) Q3R(2u, a2) Q3R(3u, a3)
    Q3R(4u, a4) Q3R(5u, a5) Q3R(6u, a6) Q3R(7u, a7)
    #undef Q3R
}

// 5c. Fused 2-Proj Q4_G64 (wk + wv, single pass W<=8!)
kernel void q4_g64_fused2_w8(
    device const float4* x0  [[buffer(0)]],
    device const uint*   qw0 [[buffer(1)]], device const half* sc0 [[buffer(2)]], device const half* bi0 [[buffer(3)]], device float* out0 [[buffer(4)]],
    device const float4* x1  [[buffer(5)]],
    device const uint*   qw1 [[buffer(6)]], device const half* sc1 [[buffer(7)]], device const half* bi1 [[buffer(8)]], device float* out1 [[buffer(9)]],
    constant Q4P&        p   [[buffer(10)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint gr = tgid.x * 4u + sg_id;
    uint t0 = tgid.y * 8u;
    if (gr >= 2u * p.M || t0 >= p.T) return;
    bool isV = (gr >= p.M);
    uint row = isV ? (gr - p.M) : gr;
    uint nt = min(8u, p.T - t0);
    uint k4 = p.K >> 2, k8 = p.K >> 3, ng = p.K >> 6;
    device const float4* x4 = isV ? x1 : x0;
    device const uint* qrow = (isV ? qw1 : qw0) + uint64_t(row) * k8;
    device const half* srow = (isV ? sc1 : sc0) + uint64_t(row) * ng;
    device const half* brow = (isV ? bi1 : bi0) + uint64_t(row) * ng;
    device float* out = isV ? out1 : out0;

    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint u = lane; u < k8; u += 32u) {
        uint w = qrow[u];
        uint g = u >> 3;
        float s = float(srow[g]), b = float(brow[g]);
        float4 w0 = float4(float((w>>0)&15u),  float((w>>4)&15u),  float((w>>8)&15u),  float((w>>12)&15u)) * s + b;
        float4 w1 = float4(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u)) * s + b;
        uint xo = u * 2u;
        #define Q2A(TI, ACC) if ((TI) < nt) { device const float4* xp = x4 + uint64_t(t0 + (TI)) * k4 + xo; ACC += dot(w0, xp[0]) + dot(w1, xp[1]); }
        Q2A(0u, a0) Q2A(1u, a1) Q2A(2u, a2) Q2A(3u, a3)
        Q2A(4u, a4) Q2A(5u, a5) Q2A(6u, a6) Q2A(7u, a7)
        #undef Q2A
    }
    #define Q2R(TI, ACC) if ((TI) < nt) { float v = simd_sum(ACC); if (lane == 0u) out[uint64_t(t0 + (TI)) * p.M + row] = v; }
    Q2R(0u, a0) Q2R(1u, a1) Q2R(2u, a2) Q2R(3u, a3)
    Q2R(4u, a4) Q2R(5u, a5) Q2R(6u, a6) Q2R(7u, a7)
    #undef Q2R
}

// 5d. Fast AMX 64x8 Q4_G64 Asymmetric MatMul (for LM Head, Draft MLP, Attn W=2..8!)
kernel void q4_g64_asym_amx_64x8(
    device const float4* x4  [[buffer(0)]],
    device const uint*   qw  [[buffer(1)]],
    device const half*   sc  [[buffer(2)]],
    device const half*   bi  [[buffer(3)]],
    device float*        out [[buffer(4)]],
    constant Q4P&        p   [[buffer(5)]],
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
    device const uint* rq0 = qw + uint64_t(r0) * k8;
    device const half* rs0 = sc + uint64_t(r0) * ng;
    device const half* rb0 = bi + uint64_t(r0) * ng;
    device const uint* rq1 = qw + uint64_t(r1) * k8;
    device const half* rs1 = sc + uint64_t(r1) * ng;
    device const half* rb1 = bi + uint64_t(r1) * ng;
    uint wd0 = rl * 16u + chunk * 4u, wd1 = (rl + 32u) * 16u + chunk * 4u;
    uint ti = tid >> 4, xv = tid & 15u;

    for (uint g = 0u; g < ng; ++g) {
        X_sh4[tid] = (ti < nt) ? half4(x4[uint64_t(ti) * k4 + g * 16u + xv]) : half4(0.0h);

        half sc0 = rs0[g], b0 = rb0[g];
        uint pk0 = rq0[g * 8u + chunk * 2u], pk1 = rq0[g * 8u + chunk * 2u + 1u];
        W_sh4[wd0+0u] = half4(half((pk0>>0)&15u),  half((pk0>>4)&15u),  half((pk0>>8)&15u),  half((pk0>>12)&15u)) * sc0 + b0;
        W_sh4[wd0+1u] = half4(half((pk0>>16)&15u), half((pk0>>20)&15u), half((pk0>>24)&15u), half((pk0>>28)&15u)) * sc0 + b0;
        W_sh4[wd0+2u] = half4(half((pk1>>0)&15u),  half((pk1>>4)&15u),  half((pk1>>8)&15u),  half((pk1>>12)&15u)) * sc0 + b0;
        W_sh4[wd0+3u] = half4(half((pk1>>16)&15u), half((pk1>>20)&15u), half((pk1>>24)&15u), half((pk1>>28)&15u)) * sc0 + b0;

        half sc1 = rs1[g], b1 = rb1[g];
        uint qk0 = rq1[g * 8u + chunk * 2u], qk1 = rq1[g * 8u + chunk * 2u + 1u];
        W_sh4[wd1+0u] = half4(half((qk0>>0)&15u),  half((qk0>>4)&15u),  half((qk0>>8)&15u),  half((qk0>>12)&15u)) * sc1 + b1;
        W_sh4[wd1+1u] = half4(half((qk0>>16)&15u), half((qk0>>20)&15u), half((qk0>>24)&15u), half((qk0>>28)&15u)) * sc1 + b1;
        W_sh4[wd1+2u] = half4(half((qk1>>0)&15u),  half((qk1>>4)&15u),  half((qk1>>8)&15u),  half((qk1>>12)&15u)) * sc1 + b1;
        W_sh4[wd1+3u] = half4(half((qk1>>16)&15u), half((qk1>>20)&15u), half((qk1>>24)&15u), half((qk1>>28)&15u)) * sc1 + b1;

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

// Small F16 MatMul (single pass W<=8)
kernel void f16_mat_w8(
    device const float4* x4  [[buffer(0)]],
    device const half4*  w4  [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant Q4P&        p   [[buffer(3)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint row = tgid.x * 4u + sg_id;
    uint t0 = tgid.y * 8u;
    if (row >= p.M || t0 >= p.T) return;
    uint nt = min(8u, p.T - t0);
    uint k4 = p.K >> 2;
    device const half4* wp = w4 + uint64_t(row) * k4;
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = float4(wp[i]);
        if (0u < nt) a0 += dot(x4[uint64_t(t0+0u)*k4+i], wv);
        if (1u < nt) a1 += dot(x4[uint64_t(t0+1u)*k4+i], wv);
        if (2u < nt) a2 += dot(x4[uint64_t(t0+2u)*k4+i], wv);
        if (3u < nt) a3 += dot(x4[uint64_t(t0+3u)*k4+i], wv);
        if (4u < nt) a4 += dot(x4[uint64_t(t0+4u)*k4+i], wv);
        if (5u < nt) a5 += dot(x4[uint64_t(t0+5u)*k4+i], wv);
        if (6u < nt) a6 += dot(x4[uint64_t(t0+6u)*k4+i], wv);
        if (7u < nt) a7 += dot(x4[uint64_t(t0+7u)*k4+i], wv);
    }
    #define F16R(TI, ACC) if ((TI) < nt) { float v = simd_sum(ACC); if (lane == 0u) out[uint64_t(t0+(TI))*p.M+row] = v; }
    F16R(0u,a0) F16R(1u,a1) F16R(2u,a2) F16R(3u,a3) F16R(4u,a4) F16R(5u,a5) F16R(6u,a6) F16R(7u,a7)
    #undef F16R
}

// ----------------------------------------------------------------------------
// 6. Causal 4-Tap Short Convolution (with exact [T+3, C] rollback trail!)
// ----------------------------------------------------------------------------
kernel void short_conv4_f32(
    device const float* x_in   [[buffer(0)]],
    device const float* sw     [[buffer(1)]],
    device const float* dyn_w  [[buffer(2)]],
    device float*       state  [[buffer(3)]], // [3, C]: [0]=lag1, [1]=lag2, [2]=lag3
    device float*       hist   [[buffer(4)]], // [MAX_T+3, C]: [0]=s3, [1]=s2, [2]=s1, [3+t]=x[t]
    device float*       out    [[buffer(5)]],
    constant SConvP&    p      [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= p.C) return;
    float w0 = sw[0u * p.C + c], w1 = sw[1u * p.C + c], w2 = sw[2u * p.C + c], w3 = sw[3u * p.C + c];
    float s1 = state[0u * p.C + c], s2 = state[1u * p.C + c], s3 = state[2u * p.C + c];
    if (p.saveHist != 0u) {
        hist[0u * p.C + c] = s3;
        hist[1u * p.C + c] = s2;
        hist[2u * p.C + c] = s1;
    }
    uint h = (p.isDyn != 0u) ? (c / p.hd) : 0u;
    for (uint t = 0u; t < p.T; ++t) {
        float x0 = x_in[uint64_t(t) * p.C + c];
        if (p.saveHist != 0u) hist[(3u + t) * p.C + c] = x0;
        float y;
        if (p.isDyn != 0u) {
            device const float* dw = dyn_w + (uint64_t(t) * p.nH + h) * 4u;
            y = (w0 + dw[0]) * x0 + (w1 + dw[1]) * s1 + (w2 + dw[2]) * s2 + (w3 + dw[3]) * s3;
        } else {
            y = w0 * x0 + w1 * s1 + w2 * s2 + w3 * s3;
        }
        out[uint64_t(t) * p.C + c] = (y + x0) * p.invScale;
        s3 = s2; s2 = s1; s1 = x0;
    }
    state[0u * p.C + c] = s1;
    state[1u * p.C + c] = s2;
    state[2u * p.C + c] = s3;
}

// ----------------------------------------------------------------------------
// 7-10. Q/Rel Clip, INT8-KV Write, Rel Logits, Inkling GQA Attention
// ----------------------------------------------------------------------------
kernel void scaled_l2_clip_f32(
    device float*       buf   [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    constant QClipP&    p     [[buffer(2)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint tid = tid2.x, h = tgid.x, t = tgid.y;
    if (h >= p.nH || t >= p.T || tid >= p.dim) return;
    device float* x = buf + (uint64_t(t) * p.nH + h) * p.dim;
    device const float* sc = scale + uint64_t(h) * p.dim;
    float v = x[tid] * sc[tid];
    threadgroup float sm[4];
    float ss = simd_sum(v * v);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = (p.dim + 31u) >> 5;
    float norm = sqrt(simd_sum((lane < nsg) ? sm[lane] : 0.0f));
    float mult = min(p.thresh / (norm + 1e-6f), 1.0f);
    if (p.useLog != 0u) {
        float pos = float(p.startPos + t + 1u);
        mult *= (1.0f + p.logAlpha * log(max(pos / p.logFloor, 1.0f)));
    }
    x[tid] = v * mult;
}

kernel void kv_norm_int8_write(
    device const float* k_in  [[buffer(0)]],
    device const float* v_in  [[buffer(1)]],
    device char*        k_c   [[buffer(2)]],
    device char*        v_c   [[buffer(3)]],
    device half*        k_s   [[buffer(4)]],
    device half*        v_s   [[buffer(5)]],
    constant KNormP&    p     [[buffer(6)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint tid = tid2.x, h = tgid.x, t = tgid.y;
    if (h >= p.nKv || t >= p.T || tid >= p.hd) return;
    device const float* kh = k_in + (uint64_t(t) * p.nKv + h) * p.hd;
    device const float* vh = v_in + (uint64_t(t) * p.nKv + h) * p.hd;
    threadgroup float smK[4], smV[4];
    float kv = kh[tid], vv = vh[tid];
    float ssk = simd_sum(kv * kv), ssv = simd_sum(vv * vv);
    if (lane == 0u) { smK[sg] = ssk; smV[sg] = ssv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float knorm = sqrt(simd_sum((lane < 4u) ? smK[lane] : 0.0f));
    float vinv  = rsqrt(simd_sum((lane < 4u) ? smV[lane] : 0.0f) / float(p.hd) + p.eps);
    float k_out = kv * min(p.thresh / (knorm + 1e-6f), 1.0f);
    float v_out = vv * vinv;
    half ksc = half(max(simd_max(fabs(k_out)) / 127.0f, 1e-6f));
    half vsc = half(max(simd_max(fabs(v_out)) / 127.0f, 1e-6f));
    char kq = char(clamp(rint(k_out / float(ksc)), -127.0f, 127.0f));
    char vq = char(clamp(rint(v_out / float(vsc)), -127.0f, 127.0f));
    uint pos = p.startPos + t;
    uint slot = (p.isSwa != 0u) ? (pos % p.kvCap) : pos;
    uint64_t dst = (uint64_t(h) * p.kvCap + slot) * p.hd + tid;
    k_c[dst] = kq; v_c[dst] = vq;
    if (lane == 0u) {
        uint64_t sdst = (uint64_t(h) * p.kvCap + slot) * 4u + sg;
        k_s[sdst] = ksc; v_s[sdst] = vsc;
    }
}

kernel void rel_logits_f32(
    device const float* r_in     [[buffer(0)]],
    device const float* rel_proj [[buffer(1)]],
    device float*       rel_out  [[buffer(2)]],
    constant RelP&      p        [[buffer(3)]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint tid = tid2.x, h = tgid.x, t = tgid.y;
    if (h >= p.nH || t >= p.T) return;
    device const float* rv = r_in + (uint64_t(t) * p.nH + h) * p.dRel;
    device float* dst = rel_out + (uint64_t(t) * p.nH + h) * p.relExt;
    float rloc[16];
    for (uint k = 0u; k < 16u; ++k) rloc[k] = rv[k];
    for (uint d = tid; d < p.relExt; d += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < 16u; ++k) acc += rloc[k] * rel_proj[k * p.relExt + d];
        dst[d] = acc;
    }
}

kernel void inkling_gqa_attn(
    device const float* q_buf    [[buffer(0)]],
    device const char*  k_c      [[buffer(1)]],
    device const char*  v_c      [[buffer(2)]],
    device const half*  k_s      [[buffer(3)]],
    device const half*  v_s      [[buffer(4)]],
    device const float* rel_buf  [[buffer(5)]],
    device const float* sink_buf [[buffer(6)]],
    device const float* gate_buf [[buffer(7)]],
    device float*       attn_out [[buffer(8)]],
    constant AttnP&     p        [[buffer(9)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x, ti = tgid.y;
    if (h >= p.nH || ti >= p.T) return;
    uint kv_h = h / (p.nH / p.nKv);
    uint q_pos = p.startPos + ti;
    uint k_start = (p.isSwa != 0u && q_pos + 1u > p.swaWin) ? (q_pos + 1u - p.swaWin) : 0u;
    uint k_end = q_pos + 1u;
    uint grp = lane >> 3;
    device const float4* qh = (device const float4*)(q_buf + (uint64_t(ti) * p.nH + h) * p.hd);
    float4 qv = qh[lane];
    device const char4* kc  = (device const char4*)(k_c + uint64_t(kv_h) * p.kvCap * p.hd);
    device const char4* vc  = (device const char4*)(v_c + uint64_t(kv_h) * p.kvCap * p.hd);
    device const half*  ksb = k_s + uint64_t(kv_h) * p.kvCap * 4u;
    device const half*  vsb = v_s + uint64_t(kv_h) * p.kvCap * 4u;
    device const float* rbias = rel_buf + (uint64_t(ti) * p.nH + h) * p.relExt;
    float m_max = sink_buf[uint64_t(ti) * p.nH + h], l_sum = 1.0f;
    float4 o_acc = float4(0.0f);
    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.isSwa != 0u) ? (kp % p.kvCap) : kp;
        uint dist = q_pos - kp;
        float rb = (dist < p.relExt) ? rbias[dist] : 0.0f;
        uint64_t off  = uint64_t(slot) * 32u + lane;
        uint64_t soff = uint64_t(slot) * 4u + grp;
        float4 kv = float4(kc[off]) * float(ksb[soff]);
        float score = simd_sum(dot(qv, kv)) * p.scale + rb;
        float m_new = max(m_max, score), alpha = exp(m_max - m_new), beta = exp(score - m_new);
        l_sum = l_sum * alpha + beta;
        o_acc = o_acc * alpha + float4(vc[off]) * (float(vsb[soff]) * beta);
        m_max = m_new;
    }
    float4 out_v = o_acc * (1.0f / max(l_sum, 1e-30f));
    device const float4* gh = (device const float4*)(gate_buf + (uint64_t(ti) * p.nH + h) * p.hd);
    float4 g = 1.0f / (1.0f + exp(-gh[lane]));
    device float4* oh = (device float4*)(attn_out + (uint64_t(ti) * p.nH + h) * p.hd);
    oh[lane] = out_v * g;
}

// ----------------------------------------------------------------------------
// 11. Multi-TG Router (Single-Pass W<=8) + Warp-Register Top-8 + Expert Dedup Plan
// ----------------------------------------------------------------------------
kernel void moe_route_logits_w8(
    device const float4* x4     [[buffer(0)]],
    device const float4* w4     [[buffer(1)]],
    device float*        scores [[buffer(2)]],
    constant RouteP&     p      [[buffer(3)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint e = tgid.x * 4u + sg_id;
    uint t0 = tgid.y * 8u;
    if (e >= p.nExp || t0 >= p.T) return;
    uint nt = min(8u, p.T - t0);
    uint k4 = p.d >> 2;
    device const float4* wp = w4 + uint64_t(e) * k4;
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = wp[i];
        if (0u < nt) a0 += dot(x4[uint64_t(t0+0u)*k4+i], wv);
        if (1u < nt) a1 += dot(x4[uint64_t(t0+1u)*k4+i], wv);
        if (2u < nt) a2 += dot(x4[uint64_t(t0+2u)*k4+i], wv);
        if (3u < nt) a3 += dot(x4[uint64_t(t0+3u)*k4+i], wv);
        if (4u < nt) a4 += dot(x4[uint64_t(t0+4u)*k4+i], wv);
        if (5u < nt) a5 += dot(x4[uint64_t(t0+5u)*k4+i], wv);
        if (6u < nt) a6 += dot(x4[uint64_t(t0+6u)*k4+i], wv);
        if (7u < nt) a7 += dot(x4[uint64_t(t0+7u)*k4+i], wv);
    }
    #define RLR(TI, ACC) if ((TI) < nt) { float v = simd_sum(ACC); if (lane == 0u) scores[uint64_t(t0+(TI))*p.nExp+e] = 1.0f / (1.0f + exp(-v)); }
    RLR(0u,a0) RLR(1u,a1) RLR(2u,a2) RLR(3u,a3) RLR(4u,a4) RLR(5u,a5) RLR(6u,a6) RLR(7u,a7)
    #undef RLR
}

kernel void moe_route_topk(
    device const float* scores  [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    device uint*        top_idx [[buffer(2)]],
    device float*       top_w   [[buffer(3)]],
    constant RouteP&    p       [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint t = tgid;
    if (t >= p.T) return;
    device const float* sc = scores + uint64_t(t) * p.nExp;
    float s0 = sc[lane],       b0 = s0 + bias[lane];
    float s1 = sc[lane + 32u], b1 = s1 + bias[lane + 32u];
    float s2 = sc[lane + 64u], b2 = s2 + bias[lane + 64u];
    float s3 = sc[lane + 96u], b3 = s3 + bias[lane + 96u];
    float wsum = 0.0f;
    uint out_i[8]; float out_w[8];
    for (uint k = 0u; k < p.topK; ++k) {
        float bv = b0; uint bi = lane; float sv = s0;
        if (b1 > bv) { bv = b1; bi = lane + 32u; sv = s1; }
        if (b2 > bv) { bv = b2; bi = lane + 64u; sv = s2; }
        if (b3 > bv) { bv = b3; bi = lane + 96u; sv = s3; }
        float gmax = simd_max(bv);
        uint winner = simd_min((bv == gmax) ? bi : 999u);
        float wval  = simd_max((bi == winner) ? sv : -1.0f);
        if (winner == lane)       b0 = -1e30f;
        if (winner == lane + 32u) b1 = -1e30f;
        if (winner == lane + 64u) b2 = -1e30f;
        if (winner == lane + 96u) b3 = -1e30f;
        out_i[k] = winner; out_w[k] = wval; wsum += wval;
    }
    if (lane == 0u) {
        float inv = p.scale / (wsum + 1e-20f);
        for (uint k = 0u; k < p.topK; ++k) {
            top_idx[uint64_t(t) * p.topK + k] = out_i[k];
            top_w[uint64_t(t) * p.topK + k]   = out_w[k] * inv;
        }
    }
}

// 11c. Zero-Sync GPU Unique-Expert Plan for Batched Verify (T <= 8, 1 threadgroup of 1 thread? No: 1 warp!)
//      Outputs: activeMeta[0] = nActive, activeExp[u] = e, activeMask[u] = bitmask of tokens t, activeSlot[u*8+t] = k
kernel void moe_dedup_plan(
    device const uint* top_idx    [[buffer(0)]], // [T, 8]
    device uint*       activeMeta [[buffer(1)]], // [1] = nActive
    device uint*       activeExp  [[buffer(2)]], // [64]
    device uint*       activeMask [[buffer(3)]], // [64]
    device uchar*      activeSlot [[buffer(4)]], // [64 * 8]
    constant RouteP&   p          [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 1 warp checks 128 experts (4 per lane), builds compact list in threadgroup memory
    threadgroup uint  t_idx[64];
    threadgroup uint  u_cnt;
    uint tot = p.T * p.topK;
    for (uint i = lane; i < tot; i += 32u) t_idx[i] = top_idx[i];
    if (lane == 0u) u_cnt = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint e = pass * 32u + lane;
        uint mask = 0u;
        uchar slots[8] = {0,0,0,0,0,0,0,0};
        for (uint t = 0u; t < p.T; ++t) {
            for (uint k = 0u; k < p.topK; ++k) {
                if (t_idx[t * p.topK + k] == e) {
                    mask |= (1u << t);
                    slots[t] = uchar(k);
                    break;
                }
            }
        }
        uint hit = (mask != 0u) ? 1u : 0u;
        uint pref = simd_prefix_exclusive_sum(hit);
        uint base = u_cnt;
        if (hit != 0u) {
            uint u = base + pref;
            activeExp[u]  = e;
            activeMask[u] = mask;
            for (uint t = 0u; t < 8u; ++t) activeSlot[u * 8u + t] = slots[t];
        }
        uint sum = simd_sum(hit);
        if (lane == 0u) u_cnt = base + sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) activeMeta[0] = u_cnt;
}

// ----------------------------------------------------------------------------
// 12. Pure-ALU Branchless NF3_G64 / NF2_G64 Decoders
// ----------------------------------------------------------------------------
inline half nf3_alu_h(uint lo2, uint hi1) {
    uint m = (hi1 != 0u) ? lo2 : (3u - lo2);
    half a = (m & 1u) ? ((m & 2u) ? 2.1519456h : 0.7560053h)
                      : ((m & 2u) ? 1.3439093h : 0.2450942h);
    return (hi1 != 0u) ? a : -a;
}
inline half4 decode_nf3_h4(uint lw, uint hw) {
    return half4(
        nf3_alu_h((lw >> 0u) & 3u, (hw >> 0u) & 1u), nf3_alu_h((lw >> 2u) & 3u, (hw >> 1u) & 1u),
        nf3_alu_h((lw >> 4u) & 3u, (hw >> 2u) & 1u), nf3_alu_h((lw >> 6u) & 3u, (hw >> 3u) & 1u)
    );
}
inline half nf2_alu_h(uint lo2) {
    half a = (((lo2 ^ (lo2 >> 1u)) & 1u) != 0u) ? 0.4527800h : 1.5104176h;
    return ((lo2 & 2u) != 0u) ? a : -a;
}
inline half4 decode_nf2_h4(uint lw) {
    return half4(
        nf2_alu_h((lw >> 0u) & 3u), nf2_alu_h((lw >> 2u) & 3u),
        nf2_alu_h((lw >> 4u) & 3u), nf2_alu_h((lw >> 6u) & 3u)
    );
}

// T=1 MoE w13 & w2 (v1.2 champions!)
inline float dot_nf3_u2_8lane(threadgroup const half4* x4, device const uint2* lo2, device const uint* hi, device const half* s, uint ng, uint lane8) {
    uint g_in = lane8 >> 1, half_g = lane8 & 1u;
    float acc = 0.0f;
    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint g = g0 + g_in;
        uint2 lw = lo2[g * 2u + half_g]; uint hw = hi[g * 2u + half_g];
        float sc = float(s[g]); uint xo = g * 16u + half_g * 8u;
        half4 d = decode_nf3_h4(lw.x, hw) * x4[xo + 0u];
        d = fma(decode_nf3_h4(lw.x >>  8u, hw >>  4u), x4[xo + 1u], d);
        d = fma(decode_nf3_h4(lw.x >> 16u, hw >>  8u), x4[xo + 2u], d);
        d = fma(decode_nf3_h4(lw.x >> 24u, hw >> 12u), x4[xo + 3u], d);
        d = fma(decode_nf3_h4(lw.y,        hw >> 16u), x4[xo + 4u], d);
        d = fma(decode_nf3_h4(lw.y >>  8u, hw >> 20u), x4[xo + 5u], d);
        d = fma(decode_nf3_h4(lw.y >> 16u, hw >> 24u), x4[xo + 6u], d);
        d = fma(decode_nf3_h4(lw.y >> 24u, hw >> 28u), x4[xo + 7u], d);
        acc += float((d.x + d.y) + (d.z + d.w)) * sc;
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    return acc;
}
inline float dot_nf2_u2_8lane(threadgroup const half4* x4, device const uint2* lo2, device const half* s, uint ng, uint lane8) {
    uint g_in = lane8 >> 1, half_g = lane8 & 1u;
    float acc = 0.0f;
    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint g = g0 + g_in;
        uint2 lw = lo2[g * 2u + half_g];
        float sc = float(s[g]); uint xo = g * 16u + half_g * 8u;
        half4 d = decode_nf2_h4(lw.x) * x4[xo + 0u];
        d = fma(decode_nf2_h4(lw.x >>  8u), x4[xo + 1u], d);
        d = fma(decode_nf2_h4(lw.x >> 16u), x4[xo + 2u], d);
        d = fma(decode_nf2_h4(lw.x >> 24u), x4[xo + 3u], d);
        d = fma(decode_nf2_h4(lw.y),        x4[xo + 4u], d);
        d = fma(decode_nf2_h4(lw.y >>  8u), x4[xo + 5u], d);
        d = fma(decode_nf2_h4(lw.y >> 16u), x4[xo + 6u], d);
        d = fma(decode_nf2_h4(lw.y >> 24u), x4[xo + 7u], d);
        acc += float((d.x + d.y) + (d.z + d.w)) * sc;
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    return acc;
}
inline float dot_nf3_alu8_h4(constant half4* x4, device const uint* lo, device const uint* hi, device const half* s, uint ng, uint lane8) {
    uint g_in = lane8 >> 2, sub = lane8 & 3u, hi_sh = (sub & 1u) * 16u;
    float acc = 0.0f;
    for (uint g0 = 0u; g0 < ng; g0 += 2u) {
        uint g = g0 + g_in;
        uint lw = lo[g0 * 4u + lane8]; uint hw = hi[g0 * 2u + (lane8 >> 1)] >> hi_sh;
        float sc = float(s[g]); uint xo = g * 16u + sub * 4u;
        half4 d = decode_nf3_h4(lw, hw) * x4[xo + 0u];
        d = fma(decode_nf3_h4(lw >>  8u, hw >>  4u), x4[xo + 1u], d);
        d = fma(decode_nf3_h4(lw >> 16u, hw >>  8u), x4[xo + 2u], d);
        d = fma(decode_nf3_h4(lw >> 24u, hw >> 12u), x4[xo + 3u], d);
        acc += float((d.x + d.y) + (d.z + d.w)) * sc;
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    return acc;
}
inline float dot_nf2_alu8_h4(constant half4* x4, device const uint* lo, device const half* s, uint ng, uint lane8) {
    uint g_in = lane8 >> 2, sub = lane8 & 3u;
    float acc = 0.0f;
    for (uint g0 = 0u; g0 < ng; g0 += 2u) {
        uint g = g0 + g_in;
        uint lw = lo[g0 * 4u + lane8];
        float sc = float(s[g]); uint xo = g * 16u + sub * 4u;
        half4 d = decode_nf2_h4(lw) * x4[xo + 0u];
        d = fma(decode_nf2_h4(lw >>  8u), x4[xo + 1u], d);
        d = fma(decode_nf2_h4(lw >> 16u), x4[xo + 2u], d);
        d = fma(decode_nf2_h4(lw >> 24u), x4[xo + 3u], d);
        acc += float((d.x + d.y) + (d.z + d.w)) * sc;
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    return acc;
}

kernel void moe_w13_situ_nf3(
    device const float4* x4 [[buffer(0)]], device const uint* w_lo [[buffer(1)]], device const uint* w_hi [[buffer(2)]],
    device const half* w_s [[buffer(3)]], device const uint* top_idx [[buffer(4)]], device half* act_out [[buffer(5)]],
    constant MoeP& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint t = tgid.z, k = tgid.y;
    if (k >= p.topK || t >= p.T) return;
    uint tid = sg_id * 32u + lane, k4 = p.K >> 2;
    threadgroup half4 X_sh[576];
    device const float4* xp = x4 + uint64_t(t) * k4;
    for (uint i = tid; i < k4; i += 128u) X_sh[i] = half4(xp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.inter) return;
    uint e = top_idx[uint64_t(t) * p.topK + k], ng = p.K >> 6;
    uint64_t rg = uint64_t(e) * (2u * p.inter) + r, ru = rg + p.inter;
    device const uint2* lo2 = (device const uint2*)w_lo;
    float gv = dot_nf3_u2_8lane(X_sh, lo2 + rg * ng * 2u, w_hi + rg * ng * 2u, w_s + rg * ng, ng, lane8);
    float uv = dot_nf3_u2_8lane(X_sh, lo2 + ru * ng * 2u, w_hi + ru * ng * 2u, w_s + ru * ng, ng, lane8);
    if (lane8 == 0u) act_out[(uint64_t(t) * p.topK + k) * p.inter + r] = half(((p.gateCap * tanh(gv / p.gateCap)) / (1.0f + exp(-gv))) * (p.upCap * tanh(uv / p.upCap)));
}

kernel void moe_w13_situ_nf2(
    device const float4* x4 [[buffer(0)]], device const uint* w_lo [[buffer(1)]], device const half* w_s [[buffer(2)]],
    device const uint* top_idx [[buffer(3)]], device half* act_out [[buffer(4)]], constant MoeP& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint t = tgid.z, k = tgid.y;
    if (k >= p.topK || t >= p.T) return;
    uint tid = sg_id * 32u + lane, k4 = p.K >> 2;
    threadgroup half4 X_sh[576];
    device const float4* xp = x4 + uint64_t(t) * k4;
    for (uint i = tid; i < k4; i += 128u) X_sh[i] = half4(xp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.inter) return;
    uint e = top_idx[uint64_t(t) * p.topK + k], ng = p.K >> 6;
    uint64_t rg = uint64_t(e) * (2u * p.inter) + r, ru = rg + p.inter;
    device const uint2* lo2 = (device const uint2*)w_lo;
    float gv = dot_nf2_u2_8lane(X_sh, lo2 + rg * ng * 2u, w_s + rg * ng, ng, lane8);
    float uv = dot_nf2_u2_8lane(X_sh, lo2 + ru * ng * 2u, w_s + ru * ng, ng, lane8);
    if (lane8 == 0u) act_out[(uint64_t(t) * p.topK + k) * p.inter + r] = half(((p.gateCap * tanh(gv / p.gateCap)) / (1.0f + exp(-gv))) * (p.upCap * tanh(uv / p.upCap)));
}

kernel void moe_w2_accum_nf3(
    constant half4* act4 [[buffer(0)]], device const uint* w_lo [[buffer(1)]], device const uint* w_hi [[buffer(2)]],
    device const half* w_s [[buffer(3)]], device const uint* top_idx [[buffer(4)]], device const float* top_w [[buffer(5)]],
    device float* out [[buffer(6)]], constant MoeP& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg, t = tgid.y;
    if (r >= p.M || t >= p.T) return;
    uint ng = p.K >> 6, k4 = p.K >> 2;
    float total = 0.0f;
    for (uint k = 0u; k < p.topK; ++k) {
        uint e = top_idx[uint64_t(t) * p.topK + k];
        uint64_t row = uint64_t(e) * p.M + r;
        float v = dot_nf3_alu8_h4(act4 + (uint64_t(t) * p.topK + k) * k4, w_lo + row * ng * 4u, w_hi + row * ng * 2u, w_s + row * ng, ng, lane8);
        total += top_w[uint64_t(t) * p.topK + k] * v;
    }
    if (lane8 == 0u) out[uint64_t(t) * p.M + r] = total;
}

kernel void moe_w2_accum_nf2(
    constant half4* act4 [[buffer(0)]], device const uint* w_lo [[buffer(1)]], device const half* w_s [[buffer(2)]],
    device const uint* top_idx [[buffer(3)]], device const float* top_w [[buffer(4)]], device float* out [[buffer(5)]],
    constant MoeP& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg, t = tgid.y;
    if (r >= p.M || t >= p.T) return;
    uint ng = p.K >> 6, k4 = p.K >> 2;
    float total = 0.0f;
    for (uint k = 0u; k < p.topK; ++k) {
        uint e = top_idx[uint64_t(t) * p.topK + k];
        uint64_t row = uint64_t(e) * p.M + r;
        float v = dot_nf2_alu8_h4(act4 + (uint64_t(t) * p.topK + k) * k4, w_lo + row * ng * 4u, w_s + row * ng, ng, lane8);
        total += top_w[uint64_t(t) * p.topK + k] * v;
    }
    if (lane8 == 0u) out[uint64_t(t) * p.M + r] = total;
}

// ----------------------------------------------------------------------------
// 12b. Zero-Barrier L1-Cached Split-Register Deduplicated MoE Kernels (T=2..8, MaxErr=0.00000!)
kernel void cast_f32_to_f16(
    device const float4* src [[buffer(0)]],
    device half4*        dst [[buffer(1)]],
    constant AddP&       p   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.N) dst[gid] = half4(src[gid]);
}

#define L1_DOT8(TIDX, ACC) { \
    constant half4* xp = x4h + uint64_t(TIDX) * k4 + xo; \
    half4 d = w0 * xp[0]; \
    d = fma(w1, xp[1], d); d = fma(w2, xp[2], d); d = fma(w3, xp[3], d); \
    d = fma(w4, xp[4], d); d = fma(w5, xp[5], d); d = fma(w6, xp[6], d); d = fma(w7, xp[7], d); \
    ACC += float((d.x + d.y) + (d.z + d.w)) * sc; \
}
#define SG1(J, A) if ((J) < ntok) { float v = (A); v += simd_shuffle_xor(v,1u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,4u); if (lane8 == 0u) G_sh[row_loc*8u+(J)] = v; }
#define SU1(J, TIDX, A) if ((J) < ntok) { \
    float uv = (A); uv += simd_shuffle_xor(uv,1u); uv += simd_shuffle_xor(uv,2u); uv += simd_shuffle_xor(uv,4u); \
    if (lane8 == 0u) { \
        float gv = G_sh[row_loc*8u+(J)]; \
        uint kk = uint(activeSlot[u * 8u + (TIDX)]); \
        act_out[(uint64_t(TIDX) * p.topK + kk) * p.inter + r] = half(((p.gateCap * tanh(gv / p.gateCap)) / (1.0f + exp(-gv))) * (p.upCap * tanh(uv / p.upCap))); \
    } \
}

kernel void moe_w13_dedup_nf3(
    constant half4*      x4h        [[buffer(0)]],
    device const uint*   w_lo       [[buffer(1)]],
    device const uint*   w_hi       [[buffer(2)]],
    device const half*   w_s        [[buffer(3)]],
    device const uint*   activeMeta [[buffer(4)]],
    device const uint*   activeExp  [[buffer(5)]],
    device const uint*   activeMask [[buffer(6)]],
    device const uchar*  activeSlot [[buffer(7)]],
    device half*         act_out    [[buffer(8)]],
    constant MoeP&       p          [[buffer(9)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint u = tgid.y;
    if (u >= activeMeta[0]) return;
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint row_loc = sg_id * 4u + row_in_sg;
    uint r = tgid.x * 16u + row_loc;
    if (r >= p.inter) return;

    uint e = activeExp[u], mask = activeMask[u];
    uint k4 = p.K >> 2, ng = p.K >> 6;
    uint64_t rg = uint64_t(e) * (2u * p.inter) + r, ru = rg + p.inter;
    device const uint2* lo2 = (device const uint2*)w_lo;
    uint g_in = lane8 >> 1, half_g = lane8 & 1u;

    uint ntok = popcount(mask);
    if (ntok == 1u) {
        uint t0 = ctz(mask);
        constant half4* xp0 = x4h + uint64_t(t0) * k4;
        float gv = 0.0f, uv = 0.0f;
        device const uint2* glo = lo2 + rg * ng * 2u; device const uint* ghi = w_hi + rg * ng * 2u; device const half* gs = w_s + rg * ng;
        for (uint g0 = 0u; g0 < ng; g0 += 4u) {
            uint g = g0 + g_in; uint2 lw = glo[g * 2u + half_g]; uint hw = ghi[g * 2u + half_g];
            float sc = float(gs[g]); uint xo = g * 16u + half_g * 8u;
            half4 d = decode_nf3_h4(lw.x, hw) * xp0[xo];
            d = fma(decode_nf3_h4(lw.x >>  8u, hw >>  4u), xp0[xo+1u], d);
            d = fma(decode_nf3_h4(lw.x >> 16u, hw >>  8u), xp0[xo+2u], d);
            d = fma(decode_nf3_h4(lw.x >> 24u, hw >> 12u), xp0[xo+3u], d);
            d = fma(decode_nf3_h4(lw.y,        hw >> 16u), xp0[xo+4u], d);
            d = fma(decode_nf3_h4(lw.y >>  8u, hw >> 20u), xp0[xo+5u], d);
            d = fma(decode_nf3_h4(lw.y >> 16u, hw >> 24u), xp0[xo+6u], d);
            d = fma(decode_nf3_h4(lw.y >> 24u, hw >> 28u), xp0[xo+7u], d);
            gv += float((d.x + d.y) + (d.z + d.w)) * sc;
        }
        device const uint2* ulo = lo2 + ru * ng * 2u; device const uint* uhi = w_hi + ru * ng * 2u; device const half* us = w_s + ru * ng;
        for (uint g0 = 0u; g0 < ng; g0 += 4u) {
            uint g = g0 + g_in; uint2 lw = ulo[g * 2u + half_g]; uint hw = uhi[g * 2u + half_g];
            float sc = float(us[g]); uint xo = g * 16u + half_g * 8u;
            half4 d = decode_nf3_h4(lw.x, hw) * xp0[xo];
            d = fma(decode_nf3_h4(lw.x >>  8u, hw >>  4u), xp0[xo+1u], d);
            d = fma(decode_nf3_h4(lw.x >> 16u, hw >>  8u), xp0[xo+2u], d);
            d = fma(decode_nf3_h4(lw.x >> 24u, hw >> 12u), xp0[xo+3u], d);
            d = fma(decode_nf3_h4(lw.y,        hw >> 16u), xp0[xo+4u], d);
            d = fma(decode_nf3_h4(lw.y >>  8u, hw >> 20u), xp0[xo+5u], d);
            d = fma(decode_nf3_h4(lw.y >> 16u, hw >> 24u), xp0[xo+6u], d);
            d = fma(decode_nf3_h4(lw.y >> 24u, hw >> 28u), xp0[xo+7u], d);
            uv += float((d.x + d.y) + (d.z + d.w)) * sc;
        }
        gv += simd_shuffle_xor(gv, 1u); gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 4u);
        uv += simd_shuffle_xor(uv, 1u); uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 4u);
        if (lane8 == 0u) {
            uint kk = uint(activeSlot[u * 8u + t0]);
            act_out[(uint64_t(t0) * p.topK + kk) * p.inter + r] = half(((p.gateCap * tanh(gv / p.gateCap)) / (1.0f + exp(-gv))) * (p.upCap * tanh(uv / p.upCap)));
        }
        return;
    }

    uint m = mask;
    uint t0 = ctz(m); m &= (m - 1u);
    uint t1 = ctz(m); m &= (m - 1u);
    uint t2 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t3 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t4 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t5 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t6 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t7 = (m != 0u) ? ctz(m) : 0u;

    threadgroup float G_sh[16 * 8];
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    device const uint2* glo = lo2 + rg * ng * 2u; device const uint* ghi = w_hi + rg * ng * 2u; device const half* gs = w_s + rg * ng;
    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint g = g0 + g_in; uint2 lw = glo[g * 2u + half_g]; uint hw = ghi[g * 2u + half_g];
        float sc = float(gs[g]); uint xo = g * 16u + half_g * 8u;
        half4 w0 = decode_nf3_h4(lw.x, hw),       w1 = decode_nf3_h4(lw.x >>  8u, hw >>  4u);
        half4 w2 = decode_nf3_h4(lw.x >> 16u, hw >>  8u), w3 = decode_nf3_h4(lw.x >> 24u, hw >> 12u);
        half4 w4 = decode_nf3_h4(lw.y, hw >> 16u), w5 = decode_nf3_h4(lw.y >>  8u, hw >> 20u);
        half4 w6 = decode_nf3_h4(lw.y >> 16u, hw >> 24u), w7 = decode_nf3_h4(lw.y >> 24u, hw >> 28u);
        L1_DOT8(t0, a0) L1_DOT8(t1, a1)
        if (ntok > 2u) L1_DOT8(t2, a2) if (ntok > 3u) L1_DOT8(t3, a3)
        if (ntok > 4u) L1_DOT8(t4, a4) if (ntok > 5u) L1_DOT8(t5, a5)
        if (ntok > 6u) L1_DOT8(t6, a6) if (ntok > 7u) L1_DOT8(t7, a7)
    }
    SG1(0u,a0) SG1(1u,a1) SG1(2u,a2) SG1(3u,a3) SG1(4u,a4) SG1(5u,a5) SG1(6u,a6) SG1(7u,a7)

    a0=0;a1=0;a2=0;a3=0;a4=0;a5=0;a6=0;a7=0;
    device const uint2* ulo = lo2 + ru * ng * 2u; device const uint* uhi = w_hi + ru * ng * 2u; device const half* us = w_s + ru * ng;
    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint g = g0 + g_in; uint2 lw = ulo[g * 2u + half_g]; uint hw = uhi[g * 2u + half_g];
        float sc = float(us[g]); uint xo = g * 16u + half_g * 8u;
        half4 w0 = decode_nf3_h4(lw.x, hw),       w1 = decode_nf3_h4(lw.x >>  8u, hw >>  4u);
        half4 w2 = decode_nf3_h4(lw.x >> 16u, hw >>  8u), w3 = decode_nf3_h4(lw.x >> 24u, hw >> 12u);
        half4 w4 = decode_nf3_h4(lw.y, hw >> 16u), w5 = decode_nf3_h4(lw.y >>  8u, hw >> 20u);
        half4 w6 = decode_nf3_h4(lw.y >> 16u, hw >> 24u), w7 = decode_nf3_h4(lw.y >> 24u, hw >> 28u);
        L1_DOT8(t0, a0) L1_DOT8(t1, a1)
        if (ntok > 2u) L1_DOT8(t2, a2) if (ntok > 3u) L1_DOT8(t3, a3)
        if (ntok > 4u) L1_DOT8(t4, a4) if (ntok > 5u) L1_DOT8(t5, a5)
        if (ntok > 6u) L1_DOT8(t6, a6) if (ntok > 7u) L1_DOT8(t7, a7)
    }
    SU1(0u,t0,a0) SU1(1u,t1,a1) SU1(2u,t2,a2) SU1(3u,t3,a3) SU1(4u,t4,a4) SU1(5u,t5,a5) SU1(6u,t6,a6) SU1(7u,t7,a7)
}

kernel void moe_w13_dedup_nf2(
    constant half4*      x4h        [[buffer(0)]],
    device const uint*   w_lo       [[buffer(1)]],
    device const half*   w_s        [[buffer(2)]],
    device const uint*   activeMeta [[buffer(3)]],
    device const uint*   activeExp  [[buffer(4)]],
    device const uint*   activeMask [[buffer(5)]],
    device const uchar*  activeSlot [[buffer(6)]],
    device half*         act_out    [[buffer(7)]],
    constant MoeP&       p          [[buffer(8)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint u = tgid.y;
    if (u >= activeMeta[0]) return;
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint row_loc = sg_id * 4u + row_in_sg;
    uint r = tgid.x * 16u + row_loc;
    if (r >= p.inter) return;

    uint e = activeExp[u], mask = activeMask[u];
    uint k4 = p.K >> 2, ng = p.K >> 6;
    uint64_t rg = uint64_t(e) * (2u * p.inter) + r, ru = rg + p.inter;
    device const uint2* lo2 = (device const uint2*)w_lo;
    uint g_in = lane8 >> 1, half_g = lane8 & 1u;

    uint ntok = popcount(mask);
    if (ntok == 1u) {
        uint t0 = ctz(mask);
        constant half4* xp0 = x4h + uint64_t(t0) * k4;
        float gv = 0.0f, uv = 0.0f;
        device const uint2* glo = lo2 + rg * ng * 2u; device const half* gs = w_s + rg * ng;
        for (uint g0 = 0u; g0 < ng; g0 += 4u) {
            uint g = g0 + g_in; uint2 lw = glo[g * 2u + half_g]; float sc = float(gs[g]); uint xo = g * 16u + half_g * 8u;
            half4 d = decode_nf2_h4(lw.x) * xp0[xo];
            d = fma(decode_nf2_h4(lw.x >>  8u), xp0[xo+1u], d); d = fma(decode_nf2_h4(lw.x >> 16u), xp0[xo+2u], d); d = fma(decode_nf2_h4(lw.x >> 24u), xp0[xo+3u], d);
            d = fma(decode_nf2_h4(lw.y),        xp0[xo+4u], d); d = fma(decode_nf2_h4(lw.y >>  8u), xp0[xo+5u], d);
            d = fma(decode_nf2_h4(lw.y >> 16u), xp0[xo+6u], d); d = fma(decode_nf2_h4(lw.y >> 24u), xp0[xo+7u], d);
            gv += float((d.x + d.y) + (d.z + d.w)) * sc;
        }
        device const uint2* ulo = lo2 + ru * ng * 2u; device const half* us = w_s + ru * ng;
        for (uint g0 = 0u; g0 < ng; g0 += 4u) {
            uint g = g0 + g_in; uint2 lw = ulo[g * 2u + half_g]; float sc = float(us[g]); uint xo = g * 16u + half_g * 8u;
            half4 d = decode_nf2_h4(lw.x) * xp0[xo];
            d = fma(decode_nf2_h4(lw.x >>  8u), xp0[xo+1u], d); d = fma(decode_nf2_h4(lw.x >> 16u), xp0[xo+2u], d); d = fma(decode_nf2_h4(lw.x >> 24u), xp0[xo+3u], d);
            d = fma(decode_nf2_h4(lw.y),        xp0[xo+4u], d); d = fma(decode_nf2_h4(lw.y >>  8u), xp0[xo+5u], d);
            d = fma(decode_nf2_h4(lw.y >> 16u), xp0[xo+6u], d); d = fma(decode_nf2_h4(lw.y >> 24u), xp0[xo+7u], d);
            uv += float((d.x + d.y) + (d.z + d.w)) * sc;
        }
        gv += simd_shuffle_xor(gv, 1u); gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 4u);
        uv += simd_shuffle_xor(uv, 1u); uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 4u);
        if (lane8 == 0u) {
            uint kk = uint(activeSlot[u * 8u + t0]);
            act_out[(uint64_t(t0) * p.topK + kk) * p.inter + r] = half(((p.gateCap * tanh(gv / p.gateCap)) / (1.0f + exp(-gv))) * (p.upCap * tanh(uv / p.upCap)));
        }
        return;
    }

    uint m = mask;
    uint t0 = ctz(m); m &= (m - 1u);
    uint t1 = ctz(m); m &= (m - 1u);
    uint t2 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t3 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t4 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t5 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t6 = (m != 0u) ? ctz(m) : 0u; m &= (m - 1u);
    uint t7 = (m != 0u) ? ctz(m) : 0u;

    threadgroup float G_sh[16 * 8];
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    device const uint2* glo = lo2 + rg * ng * 2u; device const half* gs = w_s + rg * ng;
    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint g = g0 + g_in; uint2 lw = glo[g * 2u + half_g]; float sc = float(gs[g]); uint xo = g * 16u + half_g * 8u;
        half4 w0 = decode_nf2_h4(lw.x), w1 = decode_nf2_h4(lw.x >> 8u), w2 = decode_nf2_h4(lw.x >> 16u), w3 = decode_nf2_h4(lw.x >> 24u);
        half4 w4 = decode_nf2_h4(lw.y), w5 = decode_nf2_h4(lw.y >> 8u), w6 = decode_nf2_h4(lw.y >> 16u), w7 = decode_nf2_h4(lw.y >> 24u);
        L1_DOT8(t0, a0) L1_DOT8(t1, a1)
        if (ntok > 2u) L1_DOT8(t2, a2) if (ntok > 3u) L1_DOT8(t3, a3)
        if (ntok > 4u) L1_DOT8(t4, a4) if (ntok > 5u) L1_DOT8(t5, a5)
        if (ntok > 6u) L1_DOT8(t6, a6) if (ntok > 7u) L1_DOT8(t7, a7)
    }
    SG1(0u,a0) SG1(1u,a1) SG1(2u,a2) SG1(3u,a3) SG1(4u,a4) SG1(5u,a5) SG1(6u,a6) SG1(7u,a7)

    a0=0;a1=0;a2=0;a3=0;a4=0;a5=0;a6=0;a7=0;
    device const uint2* ulo = lo2 + ru * ng * 2u; device const half* us = w_s + ru * ng;
    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint g = g0 + g_in; uint2 lw = ulo[g * 2u + half_g]; float sc = float(us[g]); uint xo = g * 16u + half_g * 8u;
        half4 w0 = decode_nf2_h4(lw.x), w1 = decode_nf2_h4(lw.x >> 8u), w2 = decode_nf2_h4(lw.x >> 16u), w3 = decode_nf2_h4(lw.x >> 24u);
        half4 w4 = decode_nf2_h4(lw.y), w5 = decode_nf2_h4(lw.y >> 8u), w6 = decode_nf2_h4(lw.y >> 16u), w7 = decode_nf2_h4(lw.y >> 24u);
        L1_DOT8(t0, a0) L1_DOT8(t1, a1)
        if (ntok > 2u) L1_DOT8(t2, a2) if (ntok > 3u) L1_DOT8(t3, a3)
        if (ntok > 4u) L1_DOT8(t4, a4) if (ntok > 5u) L1_DOT8(t5, a5)
        if (ntok > 6u) L1_DOT8(t6, a6) if (ntok > 7u) L1_DOT8(t7, a7)
    }
    SU1(0u,t0,a0) SU1(1u,t1,a1) SU1(2u,t2,a2) SU1(3u,t3,a3) SU1(4u,t4,a4) SU1(5u,t5,a5) SU1(6u,t6,a6) SU1(7u,t7,a7)
}

#define L1_DOT4_W2(TIDX, SL, ACC) { \
    constant half4* ap = act4 + (uint64_t(TIDX) * p.topK + (SL)) * k4 + xo; \
    half4 d = w0 * ap[0]; d = fma(w1, ap[1], d); d = fma(w2, ap[2], d); d = fma(w3, ap[3], d); \
    ACC += float((d.x + d.y) + (d.z + d.w)) * sc; \
}
#define L1_ST_W2(J, TIDX, SL, ACC) if ((J) < ntok) { \
    float v = (ACC); v += simd_shuffle_xor(v,1u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,4u); \
    if (lane8 == 0u) part_out[(uint64_t(TIDX) * p.topK + (SL)) * p.M + r] = v * top_w[uint64_t(TIDX) * p.topK + (SL)]; \
}

kernel void moe_w2_dedup_nf3(
    constant half4*      act4       [[buffer(0)]],
    device const uint*   w_lo       [[buffer(1)]],
    device const uint*   w_hi       [[buffer(2)]],
    device const half*   w_s        [[buffer(3)]],
    device const uint*   activeMeta [[buffer(4)]],
    device const uint*   activeExp  [[buffer(5)]],
    device const uint*   activeMask [[buffer(6)]],
    device const uchar*  activeSlot [[buffer(7)]],
    device const float*  top_w      [[buffer(8)]],
    device float*        part_out   [[buffer(9)]],
    constant MoeP&       p          [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint u = tgid.y;
    if (u >= activeMeta[0]) return;
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;
    uint e = activeExp[u], mask = activeMask[u], ng = p.K >> 6, k4 = p.K >> 2;
    uint64_t row = uint64_t(e) * p.M + r;
    device const uint* lo = w_lo + row * ng * 4u;
    device const uint* hi = w_hi + row * ng * 2u;
    device const half* s  = w_s  + row * ng;

    uint ntok = popcount(mask);
    if (ntok == 1u) {
        uint t0 = ctz(mask), sl0 = uint(activeSlot[u * 8u + t0]);
        float v = dot_nf3_alu8_h4(act4 + (uint64_t(t0) * p.topK + sl0) * k4, lo, hi, s, ng, lane8);
        if (lane8 == 0u) part_out[(uint64_t(t0) * p.topK + sl0) * p.M + r] = v * top_w[uint64_t(t0) * p.topK + sl0];
        return;
    }

    uint m = mask;
    uint t0 = ctz(m); m &= (m - 1u); uint s0 = uint(activeSlot[u*8u+t0]);
    uint t1 = ctz(m); m &= (m - 1u); uint s1 = uint(activeSlot[u*8u+t1]);
    uint t2 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s2 = uint(activeSlot[u*8u+t2]);
    uint t3 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s3 = uint(activeSlot[u*8u+t3]);
    uint t4 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s4 = uint(activeSlot[u*8u+t4]);
    uint t5 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s5 = uint(activeSlot[u*8u+t5]);
    uint t6 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s6 = uint(activeSlot[u*8u+t6]);
    uint t7 = (m!=0u)?ctz(m):0u;               uint s7 = uint(activeSlot[u*8u+t7]);

    uint g_in = lane8 >> 2, sub = lane8 & 3u, hi_sh = (sub & 1u) * 16u;
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    for (uint g0 = 0u; g0 < ng; g0 += 2u) {
        uint g = g0 + g_in; uint lw = lo[g0 * 4u + lane8]; uint hw = hi[g0 * 2u + (lane8 >> 1)] >> hi_sh;
        float sc = float(s[g]); uint xo = g * 16u + sub * 4u;
        half4 w0 = decode_nf3_h4(lw, hw), w1 = decode_nf3_h4(lw >> 8u, hw >> 4u);
        half4 w2 = decode_nf3_h4(lw >> 16u, hw >> 8u), w3 = decode_nf3_h4(lw >> 24u, hw >> 12u);
        L1_DOT4_W2(t0, s0, a0) L1_DOT4_W2(t1, s1, a1)
        if (ntok > 2u) L1_DOT4_W2(t2, s2, a2) if (ntok > 3u) L1_DOT4_W2(t3, s3, a3)
        if (ntok > 4u) L1_DOT4_W2(t4, s4, a4) if (ntok > 5u) L1_DOT4_W2(t5, s5, a5)
        if (ntok > 6u) L1_DOT4_W2(t6, s6, a6) if (ntok > 7u) L1_DOT4_W2(t7, s7, a7)
    }
    L1_ST_W2(0u,t0,s0,a0) L1_ST_W2(1u,t1,s1,a1) L1_ST_W2(2u,t2,s2,a2) L1_ST_W2(3u,t3,s3,a3)
    L1_ST_W2(4u,t4,s4,a4) L1_ST_W2(5u,t5,s5,a5) L1_ST_W2(6u,t6,s6,a6) L1_ST_W2(7u,t7,s7,a7)
}

kernel void moe_w2_dedup_nf2(
    constant half4*      act4 [[buffer(0)]], device const uint* w_lo [[buffer(1)]], device const half* w_s [[buffer(2)]],
    device const uint* activeMeta [[buffer(3)]], device const uint* activeExp [[buffer(4)]],
    device const uint* activeMask [[buffer(5)]], device const uchar* activeSlot [[buffer(6)]],
    device const float* top_w [[buffer(7)]], device float* part_out [[buffer(8)]], constant MoeP& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint u = tgid.y;
    if (u >= activeMeta[0]) return;
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;
    uint e = activeExp[u], mask = activeMask[u], ng = p.K >> 6, k4 = p.K >> 2;
    uint64_t row = uint64_t(e) * p.M + r;
    device const uint* lo = w_lo + row * ng * 4u; device const half* s = w_s + row * ng;

    uint ntok = popcount(mask);
    if (ntok == 1u) {
        uint t0 = ctz(mask), sl0 = uint(activeSlot[u * 8u + t0]);
        float v = dot_nf2_alu8_h4(act4 + (uint64_t(t0) * p.topK + sl0) * k4, lo, s, ng, lane8);
        if (lane8 == 0u) part_out[(uint64_t(t0) * p.topK + sl0) * p.M + r] = v * top_w[uint64_t(t0) * p.topK + sl0];
        return;
    }

    uint m = mask;
    uint t0 = ctz(m); m &= (m - 1u); uint s0 = uint(activeSlot[u*8u+t0]);
    uint t1 = ctz(m); m &= (m - 1u); uint s1 = uint(activeSlot[u*8u+t1]);
    uint t2 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s2 = uint(activeSlot[u*8u+t2]);
    uint t3 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s3 = uint(activeSlot[u*8u+t3]);
    uint t4 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s4 = uint(activeSlot[u*8u+t4]);
    uint t5 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s5 = uint(activeSlot[u*8u+t5]);
    uint t6 = (m!=0u)?ctz(m):0u; m &= (m - 1u); uint s6 = uint(activeSlot[u*8u+t6]);
    uint t7 = (m!=0u)?ctz(m):0u;               uint s7 = uint(activeSlot[u*8u+t7]);

    uint g_in = lane8 >> 2, sub = lane8 & 3u;
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    for (uint g0 = 0u; g0 < ng; g0 += 2u) {
        uint g = g0 + g_in; uint lw = lo[g0 * 4u + lane8]; float sc = float(s[g]); uint xo = g * 16u + sub * 4u;
        half4 w0 = decode_nf2_h4(lw), w1 = decode_nf2_h4(lw >> 8u), w2 = decode_nf2_h4(lw >> 16u), w3 = decode_nf2_h4(lw >> 24u);
        L1_DOT4_W2(t0, s0, a0) L1_DOT4_W2(t1, s1, a1)
        if (ntok > 2u) L1_DOT4_W2(t2, s2, a2) if (ntok > 3u) L1_DOT4_W2(t3, s3, a3)
        if (ntok > 4u) L1_DOT4_W2(t4, s4, a4) if (ntok > 5u) L1_DOT4_W2(t5, s5, a5)
        if (ntok > 6u) L1_DOT4_W2(t6, s6, a6) if (ntok > 7u) L1_DOT4_W2(t7, s7, a7)
    }
    L1_ST_W2(0u,t0,s0,a0) L1_ST_W2(1u,t1,s1,a1) L1_ST_W2(2u,t2,s2,a2) L1_ST_W2(3u,t3,s3,a3)
    L1_ST_W2(4u,t4,s4,a4) L1_ST_W2(5u,t5,s5,a5) L1_ST_W2(6u,t6,s6,a6) L1_ST_W2(7u,t7,s7,a7)
}
#undef L1_DOT8
#undef SG1
#undef SU1
#undef L1_DOT4_W2
#undef L1_ST_W2

kernel void moe_sum_8k(
    device const float* part [[buffer(0)]], // [T, 8, d]
    device float*       out  [[buffer(1)]], // [T, d]
    constant MoeP&      p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint r = gid.x, t = gid.y;
    if (r >= p.M || t >= p.T) return;
    float s = 0.0f;
    for (uint k = 0u; k < p.topK; ++k) s += part[(uint64_t(t) * p.topK + k) * p.M + r];
    out[uint64_t(t) * p.M + r] = s;
}

// ----------------------------------------------------------------------------
// 13. DFlash-2 Kernels (Tap Capture, 2-Tap DynConv, QK-Norm+RoPE, Bidir GQA, SwiGLU, Top-16)
// ----------------------------------------------------------------------------
kernel void copy_tap_f32(
    device const float* src  [[buffer(0)]], // [T, d]
    device float*       taps [[buffer(1)]], // [MAX_TAPS, nTaps * d]
    constant TapP&      p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x, t = gid.y;
    if (j >= p.d || t >= p.T) return;
    taps[uint64_t(p.dstRow + t) * (p.nTaps * p.d) + p.tapIdx * p.d + j] = src[uint64_t(t) * p.d + j];
}

kernel void df_conv_op(
    device const float* inp  [[buffer(0)]],
    device const float* dyn  [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device const float* res  [[buffer(3)]],
    device float*       out  [[buffer(4)]],
    constant ConvP&     p    [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x, t = gid.y;
    if (j >= p.d || t >= p.L) return;
    uint groups = p.d >> 4;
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
    for (uint kp = k_start; kp < p.totalCtx; ++kp) {
        uint slot = kp % p.kvCap;
        uint64_t off = uint64_t(slot) * 32u + lane;
        float score = simd_sum(dot(qv, float4(kc[off]))) * p.scale;
        float m_new = max(m_max, score), alpha = exp(m_max - m_new), beta = exp(score - m_new);
        l_sum = l_sum * alpha + beta; o_acc = o_acc * alpha + float4(vc[off]) * beta; m_max = m_new;
    }
    for (uint pj = 0u; pj < p.L; ++pj) {
        device const float4* pk = (device const float4*)(prop_k + uint64_t(pj) * (p.nKv * p.hd) + kv_h * p.hd);
        device const float4* pv = (device const float4*)(prop_v + uint64_t(pj) * (p.nKv * p.hd) + kv_h * p.hd);
        float score = simd_sum(dot(qv, pk[lane])) * p.scale;
        float m_new = max(m_max, score), alpha = exp(m_max - m_new), beta = exp(score - m_new);
        l_sum = l_sum * alpha + beta; o_acc = o_acc * alpha + pv[lane] * beta; m_max = m_new;
    }
    device float4* oh = (device float4*)(attn_out + uint64_t(ti) * (p.nH * p.hd) + h * p.hd);
    oh[lane] = o_acc * (1.0f / max(l_sum, 1e-30f));
}

kernel void swiglu_f32(
    device const float* g   [[buffer(0)]],
    device const float* u   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant SwiP&      p   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.N) { float gv = g[gid]; out[gid] = (gv / (1.0f + exp(-gv))) * u[gid]; }
}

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
    float vals[16]; uint ids[16];
    for (uint i = 0u; i < 16u; ++i) { vals[i] = -1e30f; ids[i] = 0u; }
    float min_v = -1e30f; uint min_i = 0u;
    for (uint j = tid; j < p.V; j += 256u) {
        float v = lr[j];
        if (v > min_v) {
            vals[min_i] = v; ids[min_i] = j;
            float mv = vals[0]; uint mi = 0u;
            for (uint k = 1u; k < 16u; ++k) if (vals[k] < mv) { mv = vals[k]; mi = k; }
            min_v = mv; min_i = mi;
        }
    }
    threadgroup float sm_v[8];
    threadgroup uint  sm_t[8], sm_id[256];
    for (uint k = 0u; k < 16u; ++k) {
        float best_v = -1e30f; uint best_i = 0u;
        for (uint i = 0u; i < 16u; ++i) if (vals[i] > best_v) { best_v = vals[i]; best_i = i; }
        sm_id[tid] = ids[best_i];
        float sg_max = simd_max(best_v);
        uint  sg_win = simd_min((best_v == sg_max) ? tid : 999u);
        if (lane == 0u) { sm_v[sg] = sg_max; sm_t[sg] = sg_win; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float blk_max = simd_max((lane < 8u) ? sm_v[lane] : -1e30f);
        uint  blk_win = simd_min((lane < 8u && sm_v[lane] == blk_max) ? sm_t[lane] : 999u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            top_ids[row * 16u + k]  = sm_id[blk_win];
            top_vals[row * 16u + k] = blk_max;
        }
        if (tid == blk_win) vals[best_i] = -1e30f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// ----------------------------------------------------------------------------
// 13b. v2.3 Fused AMX Attn/Draft Projections + AMX Loop Control Gates (T=2..8)
// ----------------------------------------------------------------------------
kernel void q4_amx_fused3(
    device const float4* x4 [[buffer(0)]],
    device const uint* qw0 [[buffer(1)]], device const half* sc0 [[buffer(2)]], device const half* bi0 [[buffer(3)]], device float* out0 [[buffer(4)]],
    device const uint* qw1 [[buffer(5)]], device const half* sc1 [[buffer(6)]], device const half* bi1 [[buffer(7)]], device float* out1 [[buffer(8)]],
    device const uint* qw2 [[buffer(9)]], device const half* sc2 [[buffer(10)]], device const half* bi2 [[buffer(11)]], device float* out2 [[buffer(12)]],
    constant Q4P& p0 [[buffer(13)]],
    uint tid [[thread_position_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint gm0 = tgid * 64u, M0 = p0.M, M2 = p0.pad;
    device const uint* qw; device const half* sc; device const half* bi; device float* out;
    uint m0, Mloc;
    if (gm0 < M0)           { m0 = gm0;         Mloc = M0; qw = qw0; sc = sc0; bi = bi0; out = out0; }
    else if (gm0 < 2u * M0) { m0 = gm0 - M0;    Mloc = M0; qw = qw1; sc = sc1; bi = bi1; out = out1; }
    else                    { m0 = gm0 - 2u*M0; Mloc = M2; qw = qw2; sc = sc2; bi = bi2; out = out2; }
    if (m0 >= Mloc) return;
    uint nt = p0.T, k4 = p0.K >> 2, k8 = p0.K >> 3, ng = p0.K >> 6;
    threadgroup half W_sh[64 * 64], X_sh[8 * 64]; threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh; threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    simdgroup_float8x8 a0(0.0f), a1(0.0f);
    uint rl = tid >> 2, chunk = tid & 3u, r0 = m0 + rl, r1 = m0 + 32u + rl;
    device const uint* rq0 = qw + uint64_t(r0)*k8; device const half* rs0 = sc + uint64_t(r0)*ng; device const half* rb0 = bi + uint64_t(r0)*ng;
    device const uint* rq1 = qw + uint64_t(r1)*k8; device const half* rs1 = sc + uint64_t(r1)*ng; device const half* rb1 = bi + uint64_t(r1)*ng;
    uint wd0 = rl * 16u + chunk * 4u, wd1 = (rl + 32u) * 16u + chunk * 4u, ti = tid >> 4, xv = tid & 15u;
    for (uint g = 0u; g < ng; ++g) {
        X_sh4[tid] = (ti < nt) ? half4(x4[uint64_t(ti) * k4 + g * 16u + xv]) : half4(0.0h);
        half sc0v = rs0[g], b0v = rb0[g]; uint pk0 = rq0[g*8u+chunk*2u], pk1 = rq0[g*8u+chunk*2u+1u];
        W_sh4[wd0+0u] = half4(half((pk0>>0)&15u), half((pk0>>4)&15u), half((pk0>>8)&15u), half((pk0>>12)&15u))*sc0v+b0v;
        W_sh4[wd0+1u] = half4(half((pk0>>16)&15u), half((pk0>>20)&15u), half((pk0>>24)&15u), half((pk0>>28)&15u))*sc0v+b0v;
        W_sh4[wd0+2u] = half4(half((pk1>>0)&15u), half((pk1>>4)&15u), half((pk1>>8)&15u), half((pk1>>12)&15u))*sc0v+b0v;
        W_sh4[wd0+3u] = half4(half((pk1>>16)&15u), half((pk1>>20)&15u), half((pk1>>24)&15u), half((pk1>>28)&15u))*sc0v+b0v;
        half sc1v = rs1[g], b1v = rb1[g]; uint qk0 = rq1[g*8u+chunk*2u], qk1 = rq1[g*8u+chunk*2u+1u];
        W_sh4[wd1+0u] = half4(half((qk0>>0)&15u), half((qk0>>4)&15u), half((qk0>>8)&15u), half((qk0>>12)&15u))*sc1v+b1v;
        W_sh4[wd1+1u] = half4(half((qk0>>16)&15u), half((qk0>>20)&15u), half((qk0>>24)&15u), half((qk0>>28)&15u))*sc1v+b1v;
        W_sh4[wd1+2u] = half4(half((qk1>>0)&15u), half((qk1>>4)&15u), half((qk1>>8)&15u), half((qk1>>12)&15u))*sc1v+b1v;
        W_sh4[wd1+3u] = half4(half((qk1>>16)&15u), half((qk1>>20)&15u), half((qk1>>24)&15u), half((qk1>>28)&15u))*sc1v+b1v;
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
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+(idx>>3), t = idx&7u; if (t<nt) out[uint64_t(t)*Mloc+r]=os[idx]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(a1, os, 8u, ulong2(0,0), false); simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+8u+(idx>>3), t = idx&7u; if (t<nt) out[uint64_t(t)*Mloc+r]=os[idx]; }
}

kernel void q4_amx_fused2(
    device const float4* x0 [[buffer(0)]], device const uint* qw0 [[buffer(1)]], device const half* sc0 [[buffer(2)]], device const half* bi0 [[buffer(3)]], device float* out0 [[buffer(4)]],
    device const float4* x1 [[buffer(5)]], device const uint* qw1 [[buffer(6)]], device const half* sc1 [[buffer(7)]], device const half* bi1 [[buffer(8)]], device float* out1 [[buffer(9)]],
    constant Q4P& p [[buffer(10)]],
    uint tid [[thread_position_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint gm0 = tgid * 64u; bool isV = (gm0 >= p.M);
    uint m0 = isV ? (gm0 - p.M) : gm0;
    if (m0 >= p.M) return;
    device const float4* x4 = isV ? x1 : x0;
    device const uint* qw = isV ? qw1 : qw0; device const half* sc = isV ? sc1 : sc0; device const half* bi = isV ? bi1 : bi0; device float* out = isV ? out1 : out0;
    uint nt = p.T, k4 = p.K >> 2, k8 = p.K >> 3, ng = p.K >> 6;
    threadgroup half W_sh[64 * 64], X_sh[8 * 64]; threadgroup float out_sh[4 * 64];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh; threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    simdgroup_float8x8 a0(0.0f), a1(0.0f);
    uint rl = tid >> 2, chunk = tid & 3u, r0 = m0 + rl, r1 = m0 + 32u + rl;
    device const uint* rq0 = qw + uint64_t(r0)*k8; device const half* rs0 = sc + uint64_t(r0)*ng; device const half* rb0 = bi + uint64_t(r0)*ng;
    device const uint* rq1 = qw + uint64_t(r1)*k8; device const half* rs1 = sc + uint64_t(r1)*ng; device const half* rb1 = bi + uint64_t(r1)*ng;
    uint wd0 = rl*16u+chunk*4u, wd1 = (rl+32u)*16u+chunk*4u, ti = tid >> 4, xv = tid & 15u;
    for (uint g = 0u; g < ng; ++g) {
        X_sh4[tid] = (ti < nt) ? half4(x4[uint64_t(ti)*k4 + g*16u + xv]) : half4(0.0h);
        half sc0v = rs0[g], b0v = rb0[g]; uint pk0 = rq0[g*8u+chunk*2u], pk1 = rq0[g*8u+chunk*2u+1u];
        W_sh4[wd0+0u] = half4(half((pk0>>0)&15u), half((pk0>>4)&15u), half((pk0>>8)&15u), half((pk0>>12)&15u))*sc0v+b0v;
        W_sh4[wd0+1u] = half4(half((pk0>>16)&15u), half((pk0>>20)&15u), half((pk0>>24)&15u), half((pk0>>28)&15u))*sc0v+b0v;
        W_sh4[wd0+2u] = half4(half((pk1>>0)&15u), half((pk1>>4)&15u), half((pk1>>8)&15u), half((pk1>>12)&15u))*sc0v+b0v;
        W_sh4[wd0+3u] = half4(half((pk1>>16)&15u), half((pk1>>20)&15u), half((pk1>>24)&15u), half((pk1>>28)&15u))*sc0v+b0v;
        half sc1v = rs1[g], b1v = rb1[g]; uint qk0 = rq1[g*8u+chunk*2u], qk1 = rq1[g*8u+chunk*2u+1u];
        W_sh4[wd1+0u] = half4(half((qk0>>0)&15u), half((qk0>>4)&15u), half((qk0>>8)&15u), half((qk0>>12)&15u))*sc1v+b1v;
        W_sh4[wd1+1u] = half4(half((qk0>>16)&15u), half((qk0>>20)&15u), half((qk0>>24)&15u), half((qk0>>28)&15u))*sc1v+b1v;
        W_sh4[wd1+2u] = half4(half((qk1>>0)&15u), half((qk1>>4)&15u), half((qk1>>8)&15u), half((qk1>>12)&15u))*sc1v+b1v;
        W_sh4[wd1+3u] = half4(half((qk1>>16)&15u), half((qk1>>20)&15u), half((qk1>>24)&15u), half((qk1>>28)&15u))*sc1v+b1v;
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
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+(idx>>3), t = idx&7u; if (t<nt) out[uint64_t(t)*p.M+r]=os[idx]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(a1, os, 8u, ulong2(0,0), false); simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64u; idx += 32u) { uint r = m0+sg_id*16u+8u+(idx>>3), t = idx&7u; if (t<nt) out[uint64_t(t)*p.M+r]=os[idx]; }
}

// Generic AMX Loop Control Gates (handles nGates=3 for q/k/v AND nGates=1 for mlp!)
kernel void msg_gate_n_prep(
    device const float* h_in [[buffer(0)]],
    device const float* m_in [[buffer(1)]],
    device float*       cat  [[buffer(2)]],
    constant GateP&     p    [[buffer(3)]], // ctrlIdx = sharedH (0 or 1)
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint tid = sg * 32u + lane;
    uint t = tgid.x, g = tgid.y;
    if (t >= p.T) return;
    uint d = p.d;
    uint h_g = (p.ctrlIdx != 0u) ? 0u : g;
    device const float* hv = h_in + (uint64_t(h_g) * p.T + t) * d;
    device const float* mv = m_in + (uint64_t(g) * p.T + t) * d;
    device float*       cv = cat  + (uint64_t(g) * p.T + t) * (2u * d);
    threadgroup float sm[8];
    float ssh = 0.0f, ssm = 0.0f;
    for (uint i = tid; i < d; i += 256u) { float a = hv[i], b = mv[i]; ssh += a * a; ssm += b * b; }
    ssh = simd_sum(ssh); ssm = simd_sum(ssm);
    if (lane == 0u) sm[sg] = ssh; threadgroup_barrier(mem_flags::mem_threadgroup);
    float ih = rsqrt(simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(d) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sm[sg] = ssm; threadgroup_barrier(mem_flags::mem_threadgroup);
    float im = rsqrt(simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(d) + p.eps);
    for (uint i = tid; i < d; i += 256u) { cv[i] = hv[i] * ih; cv[d + i] = mv[i] * im; }
}

kernel void msg_gate_n_down_amx(
    device const float4* cat4  [[buffer(0)]],
    device const half4*  wd4   [[buffer(1)]],
    device float*        z_out [[buffer(2)]],
    constant GateP&      p     [[buffer(3)]], // pad = gateStart (0 or 3)
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint tid = sg_id * 32u + lane;
    uint g_loc = tgid >> 2, tile = tgid & 3u, g_abs = p.pad + g_loc;
    uint m0 = tile * 16u, nt = p.T, k4 = (2u * p.d) >> 2;
    threadgroup half W_sh[16 * 64], X_sh[8 * 64]; threadgroup float O_sh[16 * 8];
    threadgroup half4* W_sh4 = (threadgroup half4*)W_sh; threadgroup half4* X_sh4 = (threadgroup half4*)X_sh;
    device const float4* cbase = cat4 + uint64_t(g_loc) * nt * k4;
    device const half4*  wbase = wd4  + (uint64_t(g_abs) * 64u + m0) * k4;
    uint wr = tid >> 3, wv = tid & 7u, x_ti = tid >> 4, x_v = tid & 15u;
    simdgroup_float8x8 acc(0.0f);
    for (uint kb = 0u; kb < k4; kb += 16u) {
        X_sh4[tid] = (x_ti < nt) ? half4(cbase[uint64_t(x_ti) * k4 + kb + x_v]) : half4(0.0h);
        W_sh4[wr * 16u + wv * 2u + 0u] = wbase[uint64_t(wr) * k4 + kb + wv * 2u + 0u];
        W_sh4[wr * 16u + wv * 2u + 1u] = wbase[uint64_t(wr) * k4 + kb + wv * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id < 2u) {
            simdgroup_half8x8 mw, mx;
            threadgroup const half* wp = W_sh + (sg_id * 8u) * 64u;
            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_load(mw, wp + ks, 64u, ulong2(0,0), false);
                simdgroup_load(mx, X_sh + ks, 64u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(acc, mw, mx, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_id < 2u) simdgroup_store(acc, O_sh + (sg_id * 8u) * 8u, 8u, ulong2(0,0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * nt; idx += 128u) {
        uint t = idx >> 4, r = idx & 15u;
        z_out[(uint64_t(g_loc) * nt + t) * 64u + (m0 + r)] = O_sh[r * 8u + t];
    }
}

kernel void msg_gate_n_up_amx(
    device const float* h_in [[buffer(0)]],
    device const float* m_in [[buffer(1)]],
    device const float* z_in [[buffer(2)]],
    device const half4* wf4  [[buffer(3)]],
    device const half4* wg4  [[buffer(4)]],
    device float*       qh   [[buffer(5)]],
    device float*       kh   [[buffer(6)]],
    device float*       vh   [[buffer(7)]],
    constant GateP&     p    [[buffer(8)]], // ctrlIdx = sharedH, pad = gateStart
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint tid = sg_id * 32u + lane;
    uint m0 = tgid.x * 32u, g_loc = tgid.y, g_abs = p.pad + g_loc;
    if (m0 >= p.d) return;
    uint nt = p.T, h_g = (p.ctrlIdx != 0u) ? 0u : g_loc;
    threadgroup half F_sh[32 * 64], G_sh[32 * 64], Z_sh[8 * 64];
    threadgroup float OF[32 * 8], OG[32 * 8];
    threadgroup half4* F4 = (threadgroup half4*)F_sh;
    threadgroup half4* G4 = (threadgroup half4*)G_sh;
    threadgroup half4* Z4 = (threadgroup half4*)Z_sh;

    uint x_ti = tid >> 4, x_v = tid & 15u;
    Z4[tid] = (x_ti < nt) ? half4(((device const float4*)(z_in + (uint64_t(g_loc)*nt + x_ti)*64u))[x_v]) : half4(0.0h);

    uint rl = tid >> 2, sub = tid & 3u;
    uint64_t woff = (uint64_t(g_abs) * p.d + (m0 + rl)) * 16u + sub * 4u;
    uint dst4 = rl * 16u + sub * 4u;
    F4[dst4+0u] = wf4[woff+0u]; F4[dst4+1u] = wf4[woff+1u]; F4[dst4+2u] = wf4[woff+2u]; F4[dst4+3u] = wf4[woff+3u];
    G4[dst4+0u] = wg4[woff+0u]; G4[dst4+1u] = wg4[woff+1u]; G4[dst4+2u] = wg4[woff+2u]; G4[dst4+3u] = wg4[woff+3u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 af(0.0f), ag(0.0f);
    simdgroup_half8x8 mf, mg, mz;
    threadgroup const half* fp = F_sh + (sg_id * 8u) * 64u;
    threadgroup const half* gp = G_sh + (sg_id * 8u) * 64u;
    #pragma unroll
    for (uint ks = 0u; ks < 64u; ks += 8u) {
        simdgroup_load(mf, fp + ks, 64u, ulong2(0,0), false);
        simdgroup_load(mg, gp + ks, 64u, ulong2(0,0), false);
        simdgroup_load(mz, Z_sh + ks, 64u, ulong2(0,0), true);
        simdgroup_multiply_accumulate(af, mf, mz, af);
        simdgroup_multiply_accumulate(ag, mg, mz, ag);
    }
    simdgroup_store(af, OF + (sg_id * 8u) * 8u, 8u, ulong2(0,0), false);
    simdgroup_store(ag, OG + (sg_id * 8u) * 8u, 8u, ulong2(0,0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out = (g_loc == 0u) ? qh : ((g_loc == 1u) ? kh : vh);
    for (uint idx = tid; idx < 32u * nt; idx += 128u) {
        uint t = idx >> 5, r = idx & 31u;
        float df = OF[r * 8u + t], dg = OG[r * 8u + t];
        uint64_t hi = (uint64_t(h_g) * nt + t) * p.d + (m0 + r);
        uint64_t mi = (uint64_t(g_loc) * nt + t) * p.d + (m0 + r);
        out[uint64_t(t) * p.d + (m0 + r)] = (1.0f - tanh(df)) * h_in[hi] + tanh(dg) * m_in[mi];
    }
}

// 14. Utilities
kernel void add_f32(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]], constant AddP& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid < p.N) out[gid] = a[gid] + b[gid];
}
kernel void copy_f32(device const float* a [[buffer(0)]], device float* out [[buffer(1)]], constant AddP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < p.N) out[gid] = a[gid];
}
kernel void softcap_f32(device float* x [[buffer(0)]], constant SoftP& p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    if (gid < p.N) x[gid] = p.beta * tanh(x[gid] / p.beta);
}
"""

// ============================================================================
// Host Engine Setup & Zero-Copy mmap Loaders (.ink2 + .df2)
// ============================================================================

let args = CommandLine.arguments
if args.count < 3 {
    print("Usage: flash_inkling2_dflash2 <model.ink2> <dflash2.df2> [--ctx 16384] [--serve] [--raw_draft_emb]")
    exit(1)
}
let modelPath = args[1]
let dfPath    = args[2]
var maxSeq = 16384
var serveMode = false
var rawDraftEmb = false
var fp32Attn = false

var ai = 3
while ai < args.count {
    switch args[ai] {
    case "--ctx":           maxSeq = Int(args[ai + 1]) ?? 16384; ai += 2
    case "--serve":         serveMode = true; ai += 1
    case "--raw_draft_emb": rawDraftEmb = true; ai += 1
    case "--fp32_attn":     fp32Attn = true; ai += 1
    default: ai += 1
    }
}

func mmapFile(_ path: String) -> (ptr: UnsafeMutableRawPointer, size: Int) {
    let fd = open(path, O_RDONLY)
    guard fd >= 0 else { fatalError("Failed to open \(path)") }
    var st = stat(); fstat(fd, &st)
    let fsz = Int(st.st_size)
    let ps = Int(getpagesize())
    let msz = ((fsz + ps - 1) / ps) * ps
    let ptr = mmap(nil, msz, PROT_READ, MAP_PRIVATE, fd, 0)
    guard ptr != MAP_FAILED, let p = ptr else { fatalError("mmap failed \(path)") }
    madvise(p, msz, MADV_WILLNEED)
    return (p, msz)
}

let tLoad0 = CFAbsoluteTimeGetCurrent()
let (basePtr, _) = mmapFile(modelPath)
let magic = String(decoding: Data(bytes: basePtr, count: 4), as: UTF8.self)
guard magic == "FLIK" else { fatalError("Bad target magic: \(magic)") }
let jsonLen = Int(basePtr.load(fromByteOffset: 8, as: UInt32.self))
let layout = try JSONDecoder().decode(InkLayout.self, from: Data(bytes: basePtr.advanced(by: 16), count: jsonLen))
let cfg = layout.config

let (dfPtr, _) = mmapFile(dfPath)
let dfMagic = String(decoding: Data(bytes: dfPtr, count: 4), as: UTF8.self)
guard dfMagic == "DF2I" else { fatalError("Bad draft magic: \(dfMagic)") }
let dfJLen = Int(dfPtr.load(fromByteOffset: 8, as: UInt32.self))
let dfLayout = try JSONDecoder().decode(DfLayout.self, from: Data(bytes: dfPtr.advanced(by: 16), count: dfJLen))
let dcfg = dfLayout.config

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("Metal unavailable") }
let opts = MTLCompileOptions(); opts.mathMode = .fast
let lib = try dev.makeLibrary(source: mslSource, options: opts)
func mkP(_ n: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: n) else { fatalError("Missing kernel \(n)") }
    return try! dev.makeComputePipelineState(function: fn)
}

let pEmbNorm     = mkP("emb_q4_g64_norm")
let pNorm        = mkP("rms_norm_f32")
let pAttnRes     = mkP("block_attn_res_f32")
let pMsgPrep     = mkP("msg_gate_prep")
let pMsgDown     = mkP("msg_gate_down_w8")
let pMsgUpMix    = mkP("msg_gate_up_mix_w8")
let pQ4W8        = mkP("q4_g64_asym_w8")
let pQ4Fused3    = mkP("q4_g64_fused3_w8")
let pQ4Fused2    = mkP("q4_g64_fused2_w8")
let pQ4Amx8      = mkP("q4_g64_asym_amx_64x8")
let pF16W8       = mkP("f16_mat_w8")
let pSConv       = mkP("short_conv4_f32")
let pQClip       = mkP("scaled_l2_clip_f32")
let pKvWrite     = mkP("kv_norm_int8_write")
let pRelLogits   = mkP("rel_logits_f32")
let pAttn        = mkP("inkling_gqa_attn")
let pRouteLog    = mkP("moe_route_logits_w8")
let pRouteTopk   = mkP("moe_route_topk")
let pDedupPlan   = mkP("moe_dedup_plan")
let pMoeW13_3    = mkP("moe_w13_situ_nf3")
let pMoeW13_2    = mkP("moe_w13_situ_nf2")
let pMoeW2_3     = mkP("moe_w2_accum_nf3")
let pMoeW2_2     = mkP("moe_w2_accum_nf2")
let pMoeW13D_3   = mkP("moe_w13_dedup_nf3")
let pMoeW13D_2   = mkP("moe_w13_dedup_nf2")
let pMoeW2D_3    = mkP("moe_w2_dedup_nf3")
let pMoeW2D_2    = mkP("moe_w2_dedup_nf2")
let pMoeSum8     = mkP("moe_sum_8k")
let pCastF16     = mkP("cast_f32_to_f16")
let pQ4AmxF3     = mkP("q4_amx_fused3")
let pQ4AmxF2     = mkP("q4_amx_fused2")
let pMsgNPrep    = mkP("msg_gate_n_prep")
let pMsgNDownAmx = mkP("msg_gate_n_down_amx")
let pMsgNUpAmx   = mkP("msg_gate_n_up_amx")
let pCopyTap     = mkP("copy_tap_f32")
let pDfConv      = mkP("df_conv_op")
let pDfQkRope    = mkP("df_qknorm_rope")
let pDfAttn      = mkP("df_gqa_attn")
let pSwiGLU      = mkP("swiglu_f32")
let pTopK16      = mkP("topk16_logits")
let pAdd         = mkP("add_f32")
let pCopy        = mkP("copy_f32")
let pSoftcap     = mkP("softcap_f32")

let globalBuf = dev.makeBuffer(bytesNoCopy: basePtr.advanced(by: layout.global_off), length: layout.global_size, options: .storageModeShared, deallocator: nil)!
var layerBufs = layout.layers.map { dev.makeBuffer(bytesNoCopy: basePtr.advanced(by: $0.file_off), length: $0.size, options: .storageModeShared, deallocator: nil)! }
let dfBuf     = dev.makeBuffer(bytesNoCopy: dfPtr, length: dfLayout.total_bytes, options: .storageModeShared, deallocator: nil)!

func gOff(_ name: String) -> Int { layout.global_tensors[name]![0] }
func lOff(_ l: Int, _ name: String) -> Int { layout.layers[l].tensors[name]![0] }
func dOff(_ name: String) -> Int { dfLayout.tensors[name]![0] }

// CPU pointers into CandidateSelector FP16 codebooks (zero-copy mmap!)
let csPredPtr = dfPtr.advanced(by: dOff("sel_pred")).assumingMemoryBound(to: Float16.self)
let csSuccPtr = dfPtr.advanced(by: dOff("sel_succ")).assumingMemoryBound(to: Float16.self)
let csRank = dcfg.selRank

var residencySetObj: AnyObject? = nil
if #available(macOS 15.0, *) {
    let rDesc = MTLResidencySetDescriptor(); rDesc.initialCapacity = layerBufs.count + 8
    if let rSet = try? dev.makeResidencySet(descriptor: rDesc) {
        rSet.addAllocation(globalBuf); rSet.addAllocation(dfBuf)
        for b in layerBufs { rSet.addAllocation(b) }
        rSet.commit(); queue.addResidencySet(rSet); residencySetObj = rSet
        if serveMode { DispatchQueue.global(qos: .userInitiated).async { rSet.requestResidency() } }
        else { rSet.requestResidency() }
    }
}

func mkBuf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }

// Target 48 Cache Layers: Group-32 INT8 KV + 4 Short-Conv States + 4 Short-Conv Rollback Histories
let nCacheLayers = cfg.nL + (cfg.numPasses - 1) * (cfg.coreEnd - cfg.coreStart) // 48
let swaCap = cfg.swaWin + 32
let MAX_T = 8
let HIST_ROWS = MAX_T + 3

func cacheIsFull(_ cIdx: Int) -> Bool {
    if cIdx < cfg.nL { return layout.layers[cIdx].is_full }
    let coreLen = cfg.coreEnd - cfg.coreStart
    return layout.layers[cfg.coreStart + ((cIdx - cfg.nL) % coreLen)].is_full
}

var kCaches = [MTLBuffer](), vCaches = [MTLBuffer](), kScales = [MTLBuffer](), vScales = [MTLBuffer]()
var convK = [MTLBuffer](), convV = [MTLBuffer](), convAttn = [MTLBuffer](), convMlp = [MTLBuffer]()
var histK = [MTLBuffer](), histV = [MTLBuffer](), histAttn = [MTLBuffer](), histMlp = [MTLBuffer]()
var totalKvBytes = 0

for c in 0..<nCacheLayers {
    let cap = cacheIsFull(c) ? maxSeq : swaCap
    let szQ = cfg.nKv * cap * cfg.hd, szS = cfg.nKv * cap * 4 * 2
    totalKvBytes += (szQ + szS) * 2
    kCaches.append(mkBuf(szQ)); vCaches.append(mkBuf(szQ)); kScales.append(mkBuf(szS)); vScales.append(mkBuf(szS))
    convK.append(mkBuf(3 * cfg.kvDim * 4)); convV.append(mkBuf(3 * cfg.kvDim * 4))
    convAttn.append(mkBuf(3 * cfg.d * 4));  convMlp.append(mkBuf(3 * cfg.d * 4))
    histK.append(mkBuf(HIST_ROWS * cfg.kvDim * 4)); histV.append(mkBuf(HIST_ROWS * cfg.kvDim * 4))
    histAttn.append(mkBuf(HIST_ROWS * cfg.d * 4));  histMlp.append(mkBuf(HIST_ROWS * cfg.d * 4))
}

// DFlash-2 Rotating FP16 KV Cache (5 layers x 2048+32 slots x 8 KV heads x 128) = ~42 MB
let dfKvCap = dcfg.swaWin + 32
var dfKCaches = [MTLBuffer](), dfVCaches = [MTLBuffer]()
for _ in 0..<dcfg.nL {
    let sz = dcfg.nKv * dfKvCap * dcfg.hd * 2
    totalKvBytes += sz * 2
    dfKCaches.append(mkBuf(sz)); dfVCaches.append(mkBuf(sz))
}

func resetCaches() {
    for c in 0..<nCacheLayers {
        memset(convK[c].contents(), 0, convK[c].length); memset(convV[c].contents(), 0, convV[c].length)
        memset(convAttn[c].contents(), 0, convAttn[c].length); memset(convMlp[c].contents(), 0, convMlp[c].length)
    }
}
resetCaches()

// Exact CPU Rollback of all 192 short-conv states after Verify accepts nAcc < T tokens (~0.08 ms on unified RAM!)
func rollbackSConvStates(nAcc: Int) {
    let kvBytes = cfg.kvDim * 4
    let dBytes  = cfg.d * 4
    for c in 0..<nCacheLayers {
        let pairs: [(MTLBuffer, MTLBuffer, Int)] = [
            (histK[c], convK[c], kvBytes), (histV[c], convV[c], kvBytes),
            (histAttn[c], convAttn[c], dBytes), (histMlp[c], convMlp[c], dBytes),
        ]
        for (hBuf, sBuf, rowB) in pairs {
            let hp = hBuf.contents(), sp = sBuf.contents()
            memcpy(sp.advanced(by: 0 * rowB), hp.advanced(by: (nAcc + 2) * rowB), rowB) // lag1
            memcpy(sp.advanced(by: 1 * rowB), hp.advanced(by: (nAcc + 1) * rowB), rowB) // lag2
            memcpy(sp.advanced(by: 2 * rowB), hp.advanced(by: (nAcc + 0) * rowB), rowB) // lag3
        }
    }
}

// Target Scratch Buffers
let d = cfg.d, qDim = cfg.qDim, kvDim = cfg.kvDim, inter = cfg.inter, topK = cfg.topK
let tokIdsBuf     = mkBuf(MAX_T * 4)
let xBuf          = mkBuf(MAX_T * d * 4)
let blockBuf      = mkBuf(6 * MAX_T * d * 4)
let preLoopHBuf   = mkBuf(MAX_T * d * 4)
let preLoopBBuf   = mkBuf(4 * MAX_T * d * 4)
let prevLoopHBuf  = mkBuf(MAX_T * d * 4)
let prevLoopBBuf  = mkBuf(4 * MAX_T * d * 4)
let msgBuf        = mkBuf(4 * MAX_T * d * 4)
let arOutBuf      = mkBuf(3 * MAX_T * d * 4)
let qhBuf         = mkBuf(MAX_T * d * 4); let khBuf = mkBuf(MAX_T * d * 4)
let vhBuf         = mkBuf(MAX_T * d * 4); let mhBuf = mkBuf(MAX_T * d * 4)
let qNormBuf      = mkBuf(MAX_T * d * 4); let kNormBuf = mkBuf(MAX_T * d * 4)
let vNormBuf      = mkBuf(MAX_T * d * 4); let mNormBuf = mkBuf(MAX_T * d * 4); let mNormHalfBuf = mkBuf(MAX_T * d * 2)
let ctrlCatBuf    = mkBuf(3 * MAX_T * 2 * d * 4); let ctrlZBuf = mkBuf(3 * MAX_T * cfg.gateRank * 4)
let qProjBuf      = mkBuf(MAX_T * qDim * 4); let gateAttnBuf = mkBuf(MAX_T * qDim * 4)
let kProjBuf      = mkBuf(MAX_T * kvDim * 4); let vProjBuf = mkBuf(MAX_T * kvDim * 4)
let kConvBuf      = mkBuf(MAX_T * kvDim * 4); let vConvBuf = mkBuf(MAX_T * kvDim * 4)
let dynWBuf       = mkBuf(MAX_T * cfg.nKv * 4 * 4)
let relStateBuf   = mkBuf(MAX_T * cfg.nH * cfg.dRel * 4)
let relLogitsBuf  = mkBuf(MAX_T * cfg.nH * cfg.relExt * 4)
let sinkBuf       = mkBuf(MAX_T * cfg.nH * 4)
let attnOutBuf    = mkBuf(MAX_T * qDim * 4); let oProjBuf = mkBuf(MAX_T * d * 4)
let postConvBuf   = mkBuf(MAX_T * d * 4); let resBuf = mkBuf(MAX_T * d * 4)
let routeScoreBuf = mkBuf(MAX_T * cfg.nExp * 4)
let topIdxBuf     = mkBuf(MAX_T * topK * 4); let topWBuf = mkBuf(MAX_T * topK * 4)
let activeMetaBuf = mkBuf(16); let activeExpBuf = mkBuf(64 * 4)
let activeMaskBuf = mkBuf(64 * 4); let activeSlotBuf = mkBuf(64 * 8)
let expActBuf     = mkBuf(MAX_T * topK * inter * 2) // half!
let moePartBuf    = mkBuf(MAX_T * topK * d * 4)
let mlpOutBuf     = mkBuf(MAX_T * d * 4)
let logitsBuf     = mkBuf(MAX_T * cfg.V_lm * 4)
let dummyBuf      = mkBuf(64)

// DFlash-2 Scratch Buffers
let MAX_TAPS = 256
let tapsBuf       = mkBuf(MAX_TAPS * 4 * d * 4) // [MAX_TAPS, 9216]
let dfCtxRawBuf   = mkBuf(MAX_TAPS * d * 4)
let dfCtxBuf      = mkBuf(MAX_TAPS * d * 4)
let dfCtxKBuf     = mkBuf(MAX_TAPS * dcfg.nKv * dcfg.hd * 4)
let dfCtxVBuf     = mkBuf(MAX_TAPS * dcfg.nKv * dcfg.hd * 4)
let dfIdsBuf      = mkBuf(MAX_T * 4)
let dfHBuf        = mkBuf(MAX_T * d * 4)
let dfNormBuf     = mkBuf(MAX_T * d * 4)
let dfDynBuf      = mkBuf(MAX_T * (4 * (d / 16)) * 4) // [8, 576]
let dfConvBuf     = mkBuf(MAX_T * d * 4)
let dfQBuf        = mkBuf(MAX_T * dcfg.nH * dcfg.hd * 4)
let dfPropKBuf    = mkBuf(MAX_T * dcfg.nKv * dcfg.hd * 4)
let dfPropVBuf    = mkBuf(MAX_T * dcfg.nKv * dcfg.hd * 4)
let dfAttnOutBuf  = mkBuf(MAX_T * dcfg.nH * dcfg.hd * 4)
let dfTmpBuf      = mkBuf(MAX_T * d * 4)
let dfMgBuf       = mkBuf(MAX_T * dcfg.inter * 4)
let dfMuBuf       = mkBuf(MAX_T * dcfg.inter * 4)
let dfActBuf      = mkBuf(MAX_T * dcfg.inter * 4)
let dfFinalHBuf   = mkBuf(MAX_T * d * 4)
let topIdsBuf     = mkBuf(MAX_T * 16 * 4)
let topValsBuf    = mkBuf(MAX_T * 16 * 4)
let csProjHBuf    = mkBuf(MAX_T * csRank * 4)

let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
if !serveMode {
    print(String(repeating: "=", count: 94))
    print(String(format: "FlashInkling v2.4 + Native Metal DFlash-2 | GPU: %@", dev.name))
    print(String(format: "Target: %.2f GB | Draft: %.1f MB | KV(T+D @ %d): %.1f MB | Load: %.0f ms",
                 Double(layout.total_bytes) / 1e9, Double(dfLayout.total_bytes) / 1e6, maxSeq, Double(totalKvBytes) / 1e6, loadMs))
    print(String(repeating: "=", count: 94))
}

// ============================================================================
// Encoder Helpers
// ============================================================================

func encNorm(_ enc: MTLComputeCommandEncoder, _ x: MTLBuffer, _ xOff: Int, _ wBuf: MTLBuffer, _ wOff: Int, _ out: MTLBuffer, _ outOff: Int, _ T: Int, _ eps: Float = cfg.rmsEps) {
    var np = NormP(d: UInt32(d), T: UInt32(T), eps: eps, hasW: 1)
    enc.setComputePipelineState(pNorm)
    enc.setBuffer(x, offset: xOff, index: 0); enc.setBuffer(wBuf, offset: wOff, index: 1)
    enc.setBuffer(out, offset: outOff, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encQ4(_ enc: MTLComputeCommandEncoder, _ x: MTLBuffer, _ xOff: Int, _ wb: MTLBuffer, _ qOff: Int, _ sOff: Int, _ bOff: Int, _ out: MTLBuffer, _ M: Int, _ K: Int, _ T: Int) {
    var qp = Q4P(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
    if !fp32Attn && T >= 2 && T <= 8 && M >= 2048 {
        enc.setComputePipelineState(pQ4Amx8)
        enc.setBuffer(x, offset: xOff, index: 0); enc.setBuffer(wb, offset: qOff, index: 1)
        enc.setBuffer(wb, offset: sOff, index: 2); enc.setBuffer(wb, offset: bOff, index: 3)
        enc.setBuffer(out, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
        enc.setComputePipelineState(pQ4W8)
        enc.setBuffer(x, offset: xOff, index: 0); enc.setBuffer(wb, offset: qOff, index: 1)
        enc.setBuffer(wb, offset: sOff, index: 2); enc.setBuffer(wb, offset: bOff, index: 3)
        enc.setBuffer(out, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: (T + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

func encF16(_ enc: MTLComputeCommandEncoder, _ x: MTLBuffer, _ wb: MTLBuffer, _ wOff: Int, _ out: MTLBuffer, _ M: Int, _ K: Int, _ T: Int) {
    var qp = Q4P(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(pF16W8)
    enc.setBuffer(x, offset: 0, index: 0); enc.setBuffer(wb, offset: wOff, index: 1)
    enc.setBuffer(out, offset: 0, index: 2); enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: (T + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func encCopy(_ enc: MTLComputeCommandEncoder, _ src: MTLBuffer, _ sOff: Int, _ dst: MTLBuffer, _ dOff: Int, _ count: Int) {
    var ap = AddP(N: UInt32(count), pad0: 0, pad1: 0, pad2: 0)
    enc.setComputePipelineState(pCopy)
    enc.setBuffer(src, offset: sOff, index: 0); enc.setBuffer(dst, offset: dOff, index: 1)
    enc.setBytes(&ap, length: MemoryLayout<AddP>.stride, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: (count + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encAdd(_ enc: MTLComputeCommandEncoder, _ a: MTLBuffer, _ b: MTLBuffer, _ dst: MTLBuffer, _ count: Int) {
    var ap = AddP(N: UInt32(count), pad0: 0, pad1: 0, pad2: 0)
    enc.setComputePipelineState(pAdd)
    enc.setBuffer(a, offset: 0, index: 0); enc.setBuffer(b, offset: 0, index: 1); enc.setBuffer(dst, offset: 0, index: 2)
    enc.setBytes(&ap, length: MemoryLayout<AddP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (count + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encTap(_ enc: MTLComputeCommandEncoder, _ src: MTLBuffer, _ T: Int, _ tapIdx: Int, _ dstRow: Int) {
    var tp = TapP(d: UInt32(d), T: UInt32(T), tapIdx: UInt32(tapIdx), nTaps: 4, dstRow: UInt32(dstRow), pad0: 0, pad1: 0, pad2: 0)
    enc.setComputePipelineState(pCopyTap)
    enc.setBuffer(src, offset: 0, index: 0); enc.setBuffer(tapsBuf, offset: 0, index: 1)
    enc.setBytes(&tp, length: MemoryLayout<TapP>.stride, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encAttnRes(_ enc: MTLComputeCommandEncoder, _ blocks: MTLBuffer, _ bOff: Int, _ partial: MTLBuffer, _ qBuf: MTLBuffer, _ qOff: Int, _ out: MTLBuffer, _ nBlocks: Int, _ nQ: Int, _ T: Int) {
    var arp = AttnResP(d: UInt32(d), T: UInt32(T), nBlocks: UInt32(nBlocks), nQ: UInt32(nQ), eps: cfg.rmsEps, pad: 0)
    enc.setComputePipelineState(pAttnRes)
    enc.setBuffer(blocks, offset: bOff, index: 0); enc.setBuffer(partial, offset: 0, index: 1)
    enc.setBuffer(qBuf, offset: qOff, index: 2); enc.setBuffer(out, offset: 0, index: 3)
    enc.setBytes(&arp, length: MemoryLayout<AttnResP>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encQ4Fused2Amx(_ enc: MTLComputeCommandEncoder,
                    _ x0: MTLBuffer, _ wb: MTLBuffer, _ q0: Int, _ s0: Int, _ b0: Int, _ o0: MTLBuffer,
                    _ x1: MTLBuffer, _ q1: Int, _ s1: Int, _ b1: Int, _ o1: MTLBuffer,
                    _ M: Int, _ K: Int, _ T: Int) {
    var p2 = Q4P(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(pQ4AmxF2)
    enc.setBuffer(x0, offset: 0, index: 0)
    enc.setBuffer(wb, offset: q0, index: 1); enc.setBuffer(wb, offset: s0, index: 2)
    enc.setBuffer(wb, offset: b0, index: 3); enc.setBuffer(o0, offset: 0, index: 4)
    enc.setBuffer(x1, offset: 0, index: 5)
    enc.setBuffer(wb, offset: q1, index: 6); enc.setBuffer(wb, offset: s1, index: 7)
    enc.setBuffer(wb, offset: b1, index: 8); enc.setBuffer(o1, offset: 0, index: 9)
    enc.setBytes(&p2, length: MemoryLayout<Q4P>.stride, index: 10)
    enc.dispatchThreadgroups(MTLSize(width: (2 * M) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func encMsgGate3Amx(_ enc: MTLComputeCommandEncoder, _ h: MTLBuffer, _ m: MTLBuffer, _ lb: MTLBuffer, _ l: Int, _ sharedH: Bool, _ T: Int) {
    var gp = GateP(d: UInt32(d), rank: UInt32(cfg.gateRank), T: UInt32(T), ctrlIdx: sharedH ? 1 : 0, eps: cfg.rmsEps, pad: 0)
    enc.setComputePipelineState(pMsgNPrep)
    enc.setBuffer(h, offset: 0, index: 0); enc.setBuffer(m, offset: 0, index: 1)
    enc.setBuffer(ctrlCatBuf, offset: 0, index: 2); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 3, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    enc.setComputePipelineState(pMsgNDownAmx)
    enc.setBuffer(ctrlCatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "ctrl_down"), index: 1)
    enc.setBuffer(ctrlZBuf, offset: 0, index: 2); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: 12, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    enc.setComputePipelineState(pMsgNUpAmx)
    enc.setBuffer(h, offset: 0, index: 0); enc.setBuffer(m, offset: 0, index: 1)
    enc.setBuffer(ctrlZBuf, offset: 0, index: 2)
    enc.setBuffer(lb, offset: lOff(l, "ctrl_forget"), index: 3); enc.setBuffer(lb, offset: lOff(l, "ctrl_gain"), index: 4)
    enc.setBuffer(qhBuf, offset: 0, index: 5); enc.setBuffer(khBuf, offset: 0, index: 6); enc.setBuffer(vhBuf, offset: 0, index: 7)
    enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 8)
    enc.dispatchThreadgroups(MTLSize(width: d / 32, height: 3, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func encMsgGate(_ enc: MTLComputeCommandEncoder, _ h: MTLBuffer, _ hOff: Int, _ m: MTLBuffer, _ mOff: Int, _ lb: MTLBuffer, _ l: Int, _ ctrlIdx: Int, _ out: MTLBuffer, _ T: Int) {
    if !fp32Attn && T >= 2 && T <= 8 {
        var gp = GateP(d: UInt32(d), rank: UInt32(cfg.gateRank), T: UInt32(T), ctrlIdx: 0, eps: cfg.rmsEps, pad: UInt32(ctrlIdx))
        enc.setComputePipelineState(pMsgNPrep)
        enc.setBuffer(h, offset: hOff, index: 0); enc.setBuffer(m, offset: mOff, index: 1)
        enc.setBuffer(ctrlCatBuf, offset: 0, index: 2); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pMsgNDownAmx)
        enc.setBuffer(ctrlCatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "ctrl_down"), index: 1)
        enc.setBuffer(ctrlZBuf, offset: 0, index: 2); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pMsgNUpAmx)
        enc.setBuffer(h, offset: hOff, index: 0); enc.setBuffer(m, offset: mOff, index: 1)
        enc.setBuffer(ctrlZBuf, offset: 0, index: 2)
        enc.setBuffer(lb, offset: lOff(l, "ctrl_forget"), index: 3); enc.setBuffer(lb, offset: lOff(l, "ctrl_gain"), index: 4)
        enc.setBuffer(out, offset: 0, index: 5); enc.setBuffer(out, offset: 0, index: 6); enc.setBuffer(out, offset: 0, index: 7)
        enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: d / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        return
    }
    var gp = GateP(d: UInt32(d), rank: UInt32(cfg.gateRank), T: UInt32(T), ctrlIdx: UInt32(ctrlIdx), eps: cfg.rmsEps, pad: 0)
    enc.setComputePipelineState(pMsgPrep)
    enc.setBuffer(h, offset: hOff, index: 0); enc.setBuffer(m, offset: mOff, index: 1)
    enc.setBuffer(ctrlCatBuf, offset: 0, index: 2); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    enc.setComputePipelineState(pMsgDown)
    enc.setBuffer(ctrlCatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "ctrl_down"), index: 1)
    enc.setBuffer(ctrlZBuf, offset: 0, index: 2); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (cfg.gateRank + 3) / 4, height: (T + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    enc.setComputePipelineState(pMsgUpMix)
    enc.setBuffer(h, offset: hOff, index: 0); enc.setBuffer(m, offset: mOff, index: 1)
    enc.setBuffer(ctrlZBuf, offset: 0, index: 2)
    enc.setBuffer(lb, offset: lOff(l, "ctrl_forget"), index: 3); enc.setBuffer(lb, offset: lOff(l, "ctrl_gain"), index: 4)
    enc.setBuffer(out, offset: 0, index: 5); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 6)
    enc.dispatchThreadgroups(MTLSize(width: (d + 3) / 4, height: (T + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func encSConv(_ enc: MTLComputeCommandEncoder, _ xIn: MTLBuffer, _ lb: MTLBuffer, _ swOff: Int, _ dynW: MTLBuffer, _ state: MTLBuffer, _ hist: MTLBuffer, _ out: MTLBuffer, _ C: Int, _ T: Int, _ isDyn: Bool, _ saveHist: Bool) {
    let invSc: Float = isDyn ? (1.0 / sqrt(Float(2 * cfg.kConv + 1))) : (1.0 / sqrt(Float(cfg.kConv + 1)))
    var sp = SConvP(C: UInt32(C), T: UInt32(T), kConv: UInt32(cfg.kConv), isDyn: isDyn ? 1 : 0, nH: UInt32(cfg.nKv), hd: UInt32(cfg.hd), saveHist: saveHist ? 1 : 0, pad0: 0, invScale: invSc, pad1: 0)
    enc.setComputePipelineState(pSConv)
    enc.setBuffer(xIn, offset: 0, index: 0); enc.setBuffer(lb, offset: swOff, index: 1)
    enc.setBuffer(dynW, offset: 0, index: 2); enc.setBuffer(state, offset: 0, index: 3)
    enc.setBuffer(hist, offset: 0, index: 4); enc.setBuffer(out, offset: 0, index: 5)
    enc.setBytes(&sp, length: MemoryLayout<SConvP>.stride, index: 6)
    enc.dispatchThreadgroups(MTLSize(width: (C + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encAttnQ4Fused(_ enc: MTLComputeCommandEncoder, _ lb: MTLBuffer, _ l: Int, _ kInBuf: MTLBuffer, _ vInBuf: MTLBuffer, _ T: Int) {
    let wrDim = cfg.nH * cfg.dRel
    if !fp32Attn && T >= 2 && T <= 8 {
        var p3 = Q4P(M: UInt32(qDim), K: UInt32(d), T: UInt32(T), pad: UInt32(wrDim))
        enc.setComputePipelineState(pQ4AmxF3)
        enc.setBuffer(qNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: lOff(l, "wq_q"), index: 1); enc.setBuffer(lb, offset: lOff(l, "wq_s"), index: 2)
        enc.setBuffer(lb, offset: lOff(l, "wq_b"), index: 3); enc.setBuffer(qProjBuf, offset: 0, index: 4)
        enc.setBuffer(lb, offset: lOff(l, "gate_attn_q"), index: 5); enc.setBuffer(lb, offset: lOff(l, "gate_attn_s"), index: 6)
        enc.setBuffer(lb, offset: lOff(l, "gate_attn_b"), index: 7); enc.setBuffer(gateAttnBuf, offset: 0, index: 8)
        enc.setBuffer(lb, offset: lOff(l, "wr_q"), index: 9); enc.setBuffer(lb, offset: lOff(l, "wr_s"), index: 10)
        enc.setBuffer(lb, offset: lOff(l, "wr_b"), index: 11); enc.setBuffer(relStateBuf, offset: 0, index: 12)
        enc.setBytes(&p3, length: MemoryLayout<Q4P>.stride, index: 13)
        enc.dispatchThreadgroups(MTLSize(width: (2 * qDim + wrDim) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        encQ4Fused2Amx(enc, kInBuf, lb, lOff(l, "wk_q"), lOff(l, "wk_s"), lOff(l, "wk_b"), kProjBuf,
                       vInBuf, lOff(l, "wv_q"), lOff(l, "wv_s"), lOff(l, "wv_b"), vProjBuf, kvDim, d, T)
        return
    } else {
        var p3 = Q4P(M: UInt32(qDim), K: UInt32(d), T: UInt32(T), pad: UInt32(wrDim))
        enc.setComputePipelineState(pQ4Fused3)
        enc.setBuffer(qNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: lOff(l, "wq_q"), index: 1); enc.setBuffer(lb, offset: lOff(l, "wq_s"), index: 2)
        enc.setBuffer(lb, offset: lOff(l, "wq_b"), index: 3); enc.setBuffer(qProjBuf, offset: 0, index: 4)
        enc.setBuffer(lb, offset: lOff(l, "gate_attn_q"), index: 5); enc.setBuffer(lb, offset: lOff(l, "gate_attn_s"), index: 6)
        enc.setBuffer(lb, offset: lOff(l, "gate_attn_b"), index: 7); enc.setBuffer(gateAttnBuf, offset: 0, index: 8)
        enc.setBuffer(lb, offset: lOff(l, "wr_q"), index: 9); enc.setBuffer(lb, offset: lOff(l, "wr_s"), index: 10)
        enc.setBuffer(lb, offset: lOff(l, "wr_b"), index: 11); enc.setBuffer(relStateBuf, offset: 0, index: 12)
        enc.setBytes(&p3, length: MemoryLayout<Q4P>.stride, index: 13)
        enc.dispatchThreadgroups(MTLSize(width: (2 * qDim + wrDim + 3) / 4, height: (T + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    var p2 = Q4P(M: UInt32(kvDim), K: UInt32(d), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(pQ4Fused2)
    enc.setBuffer(kInBuf, offset: 0, index: 0)
    enc.setBuffer(lb, offset: lOff(l, "wk_q"), index: 1); enc.setBuffer(lb, offset: lOff(l, "wk_s"), index: 2)
    enc.setBuffer(lb, offset: lOff(l, "wk_b"), index: 3); enc.setBuffer(kProjBuf, offset: 0, index: 4)
    enc.setBuffer(vInBuf, offset: 0, index: 5)
    enc.setBuffer(lb, offset: lOff(l, "wv_q"), index: 6); enc.setBuffer(lb, offset: lOff(l, "wv_s"), index: 7)
    enc.setBuffer(lb, offset: lOff(l, "wv_b"), index: 8); enc.setBuffer(vProjBuf, offset: 0, index: 9)
    enc.setBytes(&p2, length: MemoryLayout<Q4P>.stride, index: 10)
    enc.dispatchThreadgroups(MTLSize(width: (2 * kvDim + 3) / 4, height: (T + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func encodeLayerVisit(_ enc: MTLComputeCommandEncoder, l: Int, cacheIdx: Int, hasMsg: Bool, nBlocks: inout Int, T: Int, startPos: Int, saveHist: Bool) {
    let lm = layout.layers[l]
    let lb = layerBufs[l]
    let isFull = lm.is_full
    let isBoundary = (l % cfg.nLayersPerBlock) == 0
    let tdBytes = T * d * 4

    // 1. Attention Input
    if isFull {
        encAttnRes(enc, blockBuf, 0, xBuf, globalBuf, gOff("ar_attn_q") + l * 3 * d * 4, arOutBuf, nBlocks, 3, T)
        if hasMsg {
            if !fp32Attn && T >= 2 && T <= 8 {
                encMsgGate3Amx(enc, arOutBuf, msgBuf, lb, l, false, T)
            } else {
                encMsgGate(enc, arOutBuf, 0 * tdBytes, msgBuf, 0 * tdBytes, lb, l, 0, qhBuf, T)
                encMsgGate(enc, arOutBuf, 1 * tdBytes, msgBuf, 1 * tdBytes, lb, l, 1, khBuf, T)
                encMsgGate(enc, arOutBuf, 2 * tdBytes, msgBuf, 2 * tdBytes, lb, l, 2, vhBuf, T)
            }
            encNorm(enc, qhBuf, 0, lb, lOff(l, "q_norm"), qNormBuf, 0, T)
            encNorm(enc, khBuf, 0, lb, lOff(l, "k_norm"), kNormBuf, 0, T)
            encNorm(enc, vhBuf, 0, lb, lOff(l, "v_norm"), vNormBuf, 0, T)
        } else {
            encNorm(enc, arOutBuf, 0 * tdBytes, lb, lOff(l, "q_norm"), qNormBuf, 0, T)
            encNorm(enc, arOutBuf, 1 * tdBytes, lb, lOff(l, "k_norm"), kNormBuf, 0, T)
            encNorm(enc, arOutBuf, 2 * tdBytes, lb, lOff(l, "v_norm"), vNormBuf, 0, T)
        }
    } else {
        let attnSrcBuf: MTLBuffer
        if l == 0 { attnSrcBuf = xBuf }
        else { encAttnRes(enc, blockBuf, 0, xBuf, globalBuf, gOff("ar_attn_q") + l * 3 * d * 4, arOutBuf, nBlocks, 1, T); attnSrcBuf = arOutBuf }
        if hasMsg {
            if !fp32Attn && T >= 2 && T <= 8 {
                encMsgGate3Amx(enc, attnSrcBuf, msgBuf, lb, l, true, T)
            } else {
                encMsgGate(enc, attnSrcBuf, 0, msgBuf, 0 * tdBytes, lb, l, 0, qhBuf, T)
                encMsgGate(enc, attnSrcBuf, 0, msgBuf, 1 * tdBytes, lb, l, 1, khBuf, T)
                encMsgGate(enc, attnSrcBuf, 0, msgBuf, 2 * tdBytes, lb, l, 2, vhBuf, T)
            }
            encNorm(enc, qhBuf, 0, lb, lOff(l, "q_norm"), qNormBuf, 0, T)
            encNorm(enc, khBuf, 0, lb, lOff(l, "k_norm"), kNormBuf, 0, T)
            encNorm(enc, vhBuf, 0, lb, lOff(l, "v_norm"), vNormBuf, 0, T)
        } else {
            encNorm(enc, attnSrcBuf, 0, lb, lOff(l, "q_norm"), qNormBuf, 0, T)
        }
    }
    let kInBuf = (isFull || hasMsg) ? kNormBuf : qNormBuf
    let vInBuf = (isFull || hasMsg) ? vNormBuf : qNormBuf

    // 2. Q/Gate/Rel/K/V/Sink
    encAttnQ4Fused(enc, lb, l, kInBuf, vInBuf, T)
    encF16(enc, qNormBuf, lb, lOff(l, "sink_w"), sinkBuf, cfg.nH, d, T)

    // 3. Q/Rel Clip + Rel Logits
    var qcp = QClipP(nH: UInt32(cfg.nH), dim: UInt32(cfg.hd), T: UInt32(T), startPos: UInt32(startPos), thresh: cfg.qkClip, logAlpha: cfg.logAlpha, logFloor: cfg.logFloor, useLog: isFull ? 1 : 0)
    enc.setComputePipelineState(pQClip); enc.setBuffer(qProjBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "q_clip_s"), index: 1); enc.setBytes(&qcp, length: MemoryLayout<QClipP>.stride, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: cfg.hd, height: 1, depth: 1))

    var rcp = QClipP(nH: UInt32(cfg.nH), dim: UInt32(cfg.dRel), T: UInt32(T), startPos: UInt32(startPos), thresh: cfg.relClip, logAlpha: cfg.logAlpha, logFloor: cfg.logFloor, useLog: isFull ? 1 : 0)
    enc.setComputePipelineState(pQClip); enc.setBuffer(relStateBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "rel_clip_s"), index: 1); enc.setBytes(&rcp, length: MemoryLayout<QClipP>.stride, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

    var rlp = RelP(nH: UInt32(cfg.nH), dRel: UInt32(cfg.dRel), relExt: UInt32(cfg.relExt), T: UInt32(T))
    enc.setComputePipelineState(pRelLogits); enc.setBuffer(relStateBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "rel_proj"), index: 1); enc.setBuffer(relLogitsBuf, offset: 0, index: 2); enc.setBytes(&rlp, length: MemoryLayout<RelP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    // 4. K/V SConv + INT8 KV Write
    if isFull {
        encF16(enc, kInBuf, lb, lOff(l, "k_sconv_wp"), dynWBuf, cfg.nKv * cfg.kConv, d, T)
        encSConv(enc, kProjBuf, lb, lOff(l, "k_sconv_w"), dynWBuf, convK[cacheIdx], histK[cacheIdx], kConvBuf, kvDim, T, true, saveHist)
        encF16(enc, vInBuf, lb, lOff(l, "v_sconv_wp"), dynWBuf, cfg.nKv * cfg.kConv, d, T)
        encSConv(enc, vProjBuf, lb, lOff(l, "v_sconv_w"), dynWBuf, convV[cacheIdx], histV[cacheIdx], vConvBuf, kvDim, T, true, saveHist)
    } else {
        encSConv(enc, kProjBuf, lb, lOff(l, "k_sconv_w"), dummyBuf, convK[cacheIdx], histK[cacheIdx], kConvBuf, kvDim, T, false, saveHist)
        encSConv(enc, vProjBuf, lb, lOff(l, "v_sconv_w"), dummyBuf, convV[cacheIdx], histV[cacheIdx], vConvBuf, kvDim, T, false, saveHist)
    }

    let kvCap = UInt32(isFull ? maxSeq : swaCap), isSwa: UInt32 = isFull ? 0 : 1
    var knp = KNormP(nKv: UInt32(cfg.nKv), hd: UInt32(cfg.hd), T: UInt32(T), startPos: UInt32(startPos), kvCap: kvCap, isSwa: isSwa, thresh: cfg.qkClip, eps: cfg.rmsEps)
    enc.setComputePipelineState(pKvWrite)
    enc.setBuffer(kConvBuf, offset: 0, index: 0); enc.setBuffer(vConvBuf, offset: 0, index: 1)
    enc.setBuffer(kCaches[cacheIdx], offset: 0, index: 2); enc.setBuffer(vCaches[cacheIdx], offset: 0, index: 3)
    enc.setBuffer(kScales[cacheIdx], offset: 0, index: 4); enc.setBuffer(vScales[cacheIdx], offset: 0, index: 5)
    enc.setBytes(&knp, length: MemoryLayout<KNormP>.stride, index: 6)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nKv, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: cfg.hd, height: 1, depth: 1))

    // 5. GQA + O Proj + Post-Attn SConv
    var ap = AttnP(nH: UInt32(cfg.nH), nKv: UInt32(cfg.nKv), hd: UInt32(cfg.hd), startPos: UInt32(startPos), kvCap: kvCap, isSwa: isSwa, swaWin: UInt32(cfg.swaWin), relExt: UInt32(cfg.relExt), T: UInt32(T), scale: 1.0 / sqrt(Float(cfg.hd)), p0: 0, p1: 0)
    enc.setComputePipelineState(pAttn)
    enc.setBuffer(qProjBuf, offset: 0, index: 0)
    enc.setBuffer(kCaches[cacheIdx], offset: 0, index: 1); enc.setBuffer(vCaches[cacheIdx], offset: 0, index: 2)
    enc.setBuffer(kScales[cacheIdx], offset: 0, index: 3); enc.setBuffer(vScales[cacheIdx], offset: 0, index: 4)
    enc.setBuffer(relLogitsBuf, offset: 0, index: 5); enc.setBuffer(sinkBuf, offset: 0, index: 6)
    enc.setBuffer(gateAttnBuf, offset: 0, index: 7); enc.setBuffer(attnOutBuf, offset: 0, index: 8)
    enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 9)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

    encQ4(enc, attnOutBuf, 0, lb, lOff(l, "wo_q"), lOff(l, "wo_s"), lOff(l, "wo_b"), oProjBuf, d, qDim, T)
    encSConv(enc, oProjBuf, lb, lOff(l, "attn_sconv_w"), dummyBuf, convAttn[cacheIdx], histAttn[cacheIdx], postConvBuf, d, T, false, saveHist)

    // 6. Block Boundary vs Residual Add
    if isBoundary {
        encCopy(enc, xBuf, 0, blockBuf, nBlocks * tdBytes, T * d)
        nBlocks += 1
        encCopy(enc, postConvBuf, 0, resBuf, 0, T * d)
    } else {
        encAdd(enc, xBuf, postConvBuf, resBuf, T * d)
    }

    // 7. MLP Input
    encAttnRes(enc, blockBuf, 0, resBuf, globalBuf, gOff("ar_mlp_q") + l * d * 4, arOutBuf, nBlocks, 1, T)
    if hasMsg {
        encMsgGate(enc, arOutBuf, 0, msgBuf, 3 * tdBytes, lb, l, 3, mhBuf, T)
        encNorm(enc, mhBuf, 0, lb, lOff(l, "mlp_norm"), mNormBuf, 0, T)
    } else {
        encNorm(enc, arOutBuf, 0, lb, lOff(l, "mlp_norm"), mNormBuf, 0, T)
    }

    // 8. Router + MoE (T==1 fast path vs T>1 Deduplicated Batched path!)
    var rtp = RouteP(d: UInt32(d), nExp: UInt32(cfg.nExp), topK: UInt32(topK), T: UInt32(T), scale: cfg.routeScale, p0: 0, p1: 0, p2: 0)
    enc.setComputePipelineState(pRouteLog)
    enc.setBuffer(mNormBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "router_w"), index: 1)
    enc.setBuffer(routeScoreBuf, offset: 0, index: 2); enc.setBytes(&rtp, length: MemoryLayout<RouteP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (cfg.nExp + 3) / 4, height: (T + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    enc.setComputePipelineState(pRouteTopk)
    enc.setBuffer(routeScoreBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "router_b"), index: 1)
    enc.setBuffer(topIdxBuf, offset: 0, index: 2); enc.setBuffer(topWBuf, offset: 0, index: 3)
    enc.setBytes(&rtp, length: MemoryLayout<RouteP>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

    var mp13 = MoeP(M: UInt32(2 * inter), K: UInt32(d), T: UInt32(T), topK: UInt32(topK), inter: UInt32(inter), gateCap: cfg.gateSoftcap, upCap: cfg.upSoftcap, pad: 0)
    var mp2  = MoeP(M: UInt32(d), K: UInt32(inter), T: UInt32(T), topK: UInt32(topK), inter: UInt32(inter), gateCap: cfg.gateSoftcap, upCap: cfg.upSoftcap, pad: 0)

    if T == 1 {
        if lm.exp_bits == 3 {
            enc.setComputePipelineState(pMoeW13_3)
            enc.setBuffer(mNormBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "w13_lo"), index: 1)
            enc.setBuffer(lb, offset: lOff(l, "w13_hi"), index: 2); enc.setBuffer(lb, offset: lOff(l, "w13_s"), index: 3)
            enc.setBuffer(topIdxBuf, offset: 0, index: 4); enc.setBuffer(expActBuf, offset: 0, index: 5); enc.setBytes(&mp13, length: MemoryLayout<MoeP>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pMoeW2_3)
            enc.setBuffer(expActBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "w2_lo"), index: 1)
            enc.setBuffer(lb, offset: lOff(l, "w2_hi"), index: 2); enc.setBuffer(lb, offset: lOff(l, "w2_s"), index: 3)
            enc.setBuffer(topIdxBuf, offset: 0, index: 4); enc.setBuffer(topWBuf, offset: 0, index: 5)
            enc.setBuffer(mlpOutBuf, offset: 0, index: 6); enc.setBytes(&mp2, length: MemoryLayout<MoeP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pMoeW13_2)
            enc.setBuffer(mNormBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "w13_lo"), index: 1)
            enc.setBuffer(lb, offset: lOff(l, "w13_s"), index: 2); enc.setBuffer(topIdxBuf, offset: 0, index: 3)
            enc.setBuffer(expActBuf, offset: 0, index: 4); enc.setBytes(&mp13, length: MemoryLayout<MoeP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pMoeW2_2)
            enc.setBuffer(expActBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "w2_lo"), index: 1)
            enc.setBuffer(lb, offset: lOff(l, "w2_s"), index: 2); enc.setBuffer(topIdxBuf, offset: 0, index: 3)
            enc.setBuffer(topWBuf, offset: 0, index: 4); enc.setBuffer(mlpOutBuf, offset: 0, index: 5); enc.setBytes(&mp2, length: MemoryLayout<MoeP>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    } else {
        // Deduplicate active experts across T<=8 tokens on GPU (reads shared experts ONCE!)
        let maxUnique = min(cfg.nExp, T * topK)
        enc.setComputePipelineState(pDedupPlan)
        enc.setBuffer(topIdxBuf, offset: 0, index: 0); enc.setBuffer(activeMetaBuf, offset: 0, index: 1)
        enc.setBuffer(activeExpBuf, offset: 0, index: 2); enc.setBuffer(activeMaskBuf, offset: 0, index: 3)
        enc.setBuffer(activeSlotBuf, offset: 0, index: 4); enc.setBytes(&rtp, length: MemoryLayout<RouteP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        var cpH = AddP(N: UInt32(T * (d / 4)), pad0: 0, pad1: 0, pad2: 0)
        enc.setComputePipelineState(pCastF16)
        enc.setBuffer(mNormBuf, offset: 0, index: 0); enc.setBuffer(mNormHalfBuf, offset: 0, index: 1)
        enc.setBytes(&cpH, length: MemoryLayout<AddP>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (T * (d / 4) + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        if lm.exp_bits == 3 {
            enc.setComputePipelineState(pMoeW13D_3)
            enc.setBuffer(mNormHalfBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "w13_lo"), index: 1)
            enc.setBuffer(lb, offset: lOff(l, "w13_hi"), index: 2); enc.setBuffer(lb, offset: lOff(l, "w13_s"), index: 3)
            enc.setBuffer(activeMetaBuf, offset: 0, index: 4); enc.setBuffer(activeExpBuf, offset: 0, index: 5)
            enc.setBuffer(activeMaskBuf, offset: 0, index: 6); enc.setBuffer(activeSlotBuf, offset: 0, index: 7)
            enc.setBuffer(expActBuf, offset: 0, index: 8); enc.setBytes(&mp13, length: MemoryLayout<MoeP>.stride, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: maxUnique, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pMoeW2D_3)
            enc.setBuffer(expActBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "w2_lo"), index: 1)
            enc.setBuffer(lb, offset: lOff(l, "w2_hi"), index: 2); enc.setBuffer(lb, offset: lOff(l, "w2_s"), index: 3)
            enc.setBuffer(activeMetaBuf, offset: 0, index: 4); enc.setBuffer(activeExpBuf, offset: 0, index: 5)
            enc.setBuffer(activeMaskBuf, offset: 0, index: 6); enc.setBuffer(activeSlotBuf, offset: 0, index: 7)
            enc.setBuffer(topWBuf, offset: 0, index: 8); enc.setBuffer(moePartBuf, offset: 0, index: 9)
            enc.setBytes(&mp2, length: MemoryLayout<MoeP>.stride, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: maxUnique, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pMoeW13D_2)
            enc.setBuffer(mNormHalfBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "w13_lo"), index: 1)
            enc.setBuffer(lb, offset: lOff(l, "w13_s"), index: 2); enc.setBuffer(activeMetaBuf, offset: 0, index: 3)
            enc.setBuffer(activeExpBuf, offset: 0, index: 4); enc.setBuffer(activeMaskBuf, offset: 0, index: 5)
            enc.setBuffer(activeSlotBuf, offset: 0, index: 6); enc.setBuffer(expActBuf, offset: 0, index: 7)
            enc.setBytes(&mp13, length: MemoryLayout<MoeP>.stride, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: maxUnique, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pMoeW2D_2)
            enc.setBuffer(expActBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "w2_lo"), index: 1)
            enc.setBuffer(lb, offset: lOff(l, "w2_s"), index: 2); enc.setBuffer(activeMetaBuf, offset: 0, index: 3)
            enc.setBuffer(activeExpBuf, offset: 0, index: 4); enc.setBuffer(activeMaskBuf, offset: 0, index: 5)
            enc.setBuffer(activeSlotBuf, offset: 0, index: 6); enc.setBuffer(topWBuf, offset: 0, index: 7)
            enc.setBuffer(moePartBuf, offset: 0, index: 8); enc.setBytes(&mp2, length: MemoryLayout<MoeP>.stride, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: maxUnique, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        enc.setComputePipelineState(pMoeSum8)
        enc.setBuffer(moePartBuf, offset: 0, index: 0); enc.setBuffer(mlpOutBuf, offset: 0, index: 1)
        enc.setBytes(&mp2, length: MemoryLayout<MoeP>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    encSConv(enc, mlpOutBuf, lb, lOff(l, "mlp_sconv_w"), dummyBuf, convMlp[cacheIdx], histMlp[cacheIdx], postConvBuf, d, T, false, saveHist)
    encAdd(enc, resBuf, postConvBuf, xBuf, T * d)
}

// ============================================================================
// Target Forward Pass (with Tap Capture at visits [5, 23, 41, 48] + SConv Hist)
// ============================================================================
func forwardTarget(_ toks: [Int], startPos: Int, runLM: Bool, allLogits: Bool, captureTaps: Bool, tapDstRow: Int = 0, saveHist: Bool = false) -> Double {
    let T = toks.count
    let tp = tokIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<T { tp[i] = UInt32(toks[i]) }
    let tdBytes = T * d * 4

    let t0 = CFAbsoluteTimeGetCurrent()
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    var enp = NormP(d: UInt32(d), T: UInt32(T), eps: cfg.rmsEps, hasW: 1)
    enc.setComputePipelineState(pEmbNorm)
    enc.setBuffer(globalBuf, offset: gOff("emb_q"), index: 0); enc.setBuffer(globalBuf, offset: gOff("emb_s"), index: 1)
    enc.setBuffer(globalBuf, offset: gOff("emb_b"), index: 2); enc.setBuffer(globalBuf, offset: gOff("emb_norm"), index: 3)
    enc.setBuffer(tokIdsBuf, offset: 0, index: 4); enc.setBuffer(xBuf, offset: 0, index: 5)
    enc.setBytes(&enp, length: MemoryLayout<NormP>.stride, index: 6)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    var nBlocks = 0
    var visitIdx = 0

    // 1. Prelude L0..5 (visits 0..5 -> tap 0 at visit 5!)
    for l in 0..<cfg.coreStart {
        encodeLayerVisit(enc, l: l, cacheIdx: l, hasMsg: false, nBlocks: &nBlocks, T: T, startPos: startPos, saveHist: saveHist)
        if captureTaps && visitIdx == dcfg.tapIds[0] { encTap(enc, xBuf, T, 0, tapDstRow) }
        visitIdx += 1
    }

    let nPreBlocks = nBlocks
    encCopy(enc, xBuf, 0, preLoopHBuf, 0, T * d)
    encCopy(enc, blockBuf, 0, preLoopBBuf, 0, nPreBlocks * T * d)

    // 2. Loop Pass 0: L6..17 (visits 6..17)
    for l in cfg.coreStart..<cfg.coreEnd {
        encodeLayerVisit(enc, l: l, cacheIdx: l, hasMsg: false, nBlocks: &nBlocks, T: T, startPos: startPos, saveHist: saveHist)
        visitIdx += 1
    }

    // 3. Loop Passes 1..2 (visits 18..41 -> tap 1 at visit 23, tap 2 at visit 41!)
    let nCore = cfg.coreEnd - cfg.coreStart
    for passIdx in 1..<cfg.numPasses {
        let nPrevB = nBlocks - (nPreBlocks + 1)
        if nPrevB > 0 { encCopy(enc, blockBuf, (nPreBlocks + 1) * tdBytes, prevLoopBBuf, 0, nPrevB * T * d) }
        encCopy(enc, xBuf, 0, prevLoopHBuf, 0, T * d)
        encCopy(enc, preLoopHBuf, 0, xBuf, 0, T * d)
        encCopy(enc, preLoopBBuf, 0, blockBuf, 0, nPreBlocks * T * d)
        nBlocks = nPreBlocks

        let cacheBase = cfg.nL + (passIdx - 1) * nCore
        for loopLayerIdx in 0..<nCore {
            let l = cfg.coreStart + loopLayerIdx
            encAttnRes(enc, prevLoopBBuf, 0, prevLoopHBuf, globalBuf, gOff("msg_q") + loopLayerIdx * 4 * d * 4, msgBuf, nPrevB, 4, T)
            encodeLayerVisit(enc, l: l, cacheIdx: cacheBase + loopLayerIdx, hasMsg: true, nBlocks: &nBlocks, T: T, startPos: startPos, saveHist: saveHist)
            if captureTaps {
                if visitIdx == dcfg.tapIds[1] { encTap(enc, xBuf, T, 1, tapDstRow) }
                if visitIdx == dcfg.tapIds[2] { encTap(enc, xBuf, T, 2, tapDstRow) }
            }
            visitIdx += 1
        }
    }

    // 4. Coda L18..23 (visits 42..47)
    for l in cfg.coreEnd..<cfg.nL {
        encodeLayerVisit(enc, l: l, cacheIdx: l, hasMsg: false, nBlocks: &nBlocks, T: T, startPos: startPos, saveHist: saveHist)
        visitIdx += 1
    }

    // 5. Final Output Attention Residual + Final Norm (visit 48 = tap 3!) + LM Head + Softcap(30.0)
    if runLM || captureTaps {
        encAttnRes(enc, blockBuf, 0, xBuf, globalBuf, gOff("ar_out_q"), arOutBuf, nBlocks, 1, T)
        if captureTaps || allLogits {
            encNorm(enc, arOutBuf, 0, globalBuf, gOff("final_norm"), qNormBuf, 0, T)
            if captureTaps { encTap(enc, qNormBuf, T, 3, tapDstRow) }
        } else {
            encNorm(enc, arOutBuf, (T - 1) * d * 4, globalBuf, gOff("final_norm"), qNormBuf, 0, 1)
        }
        if runLM {
            let nLog = allLogits ? T : 1
            let xOff = (allLogits || !captureTaps) ? 0 : ((T - 1) * d * 4)
            encQ4(enc, qNormBuf, xOff, globalBuf, gOff("lm_q"), gOff("lm_s"), gOff("lm_b"), logitsBuf, cfg.V_lm, d, nLog)
            var sp = SoftP(N: UInt32(nLog * cfg.V_lm), beta: cfg.finalSoftcap, p0: 0, p1: 0)
            enc.setComputePipelineState(pSoftcap)
            enc.setBuffer(logitsBuf, offset: 0, index: 0); enc.setBytes(&sp, length: MemoryLayout<SoftP>.stride, index: 1)
            enc.dispatchThreadgroups(MTLSize(width: (nLog * cfg.V_lm + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
}

// ============================================================================
// DFlash-2 Context Ingest + 5L Draft + Shared LM Head + After-Correction Selector
// ============================================================================
func encodeDfIngest(_ enc: MTLComputeCommandEncoder, _ S: Int, _ ctxStartPos: Int) {
    encQ4(enc, tapsBuf, 0, dfBuf, dOff("fc_q"), dOff("fc_s"), dOff("fc_b"), dfCtxRawBuf, d, 4 * d, S)
    encNorm(enc, dfCtxRawBuf, 0, dfBuf, dOff("hidden_norm"), dfCtxBuf, 0, S, dcfg.rmsEps)
    let dfKvDim = dcfg.nKv * dcfg.hd
    for l in 0..<dcfg.nL {
        if !fp32Attn && S >= 2 && S <= 8 {
            encQ4Fused2Amx(enc, dfCtxBuf, dfBuf, dOff("L\(l)_k_q"), dOff("L\(l)_k_s"), dOff("L\(l)_k_b"), dfCtxKBuf,
                           dfCtxBuf, dOff("L\(l)_v_q"), dOff("L\(l)_v_s"), dOff("L\(l)_v_b"), dfCtxVBuf, dfKvDim, d, S)
        } else {
            encQ4(enc, dfCtxBuf, 0, dfBuf, dOff("L\(l)_k_q"), dOff("L\(l)_k_s"), dOff("L\(l)_k_b"), dfCtxKBuf, dfKvDim, d, S)
            encQ4(enc, dfCtxBuf, 0, dfBuf, dOff("L\(l)_v_q"), dOff("L\(l)_v_s"), dOff("L\(l)_v_b"), dfCtxVBuf, dfKvDim, d, S)
        }
        var qkp = DfQkP(nH: UInt32(dcfg.nH), nKv: UInt32(dcfg.nKv), hd: UInt32(dcfg.hd), startPos: UInt32(ctxStartPos),
                        ropeTheta: dcfg.ropeTheta, eps: dcfg.rmsEps, kvCap: UInt32(dfKvCap), T: UInt32(S), isCtx: 1, pad: 0)
        enc.setComputePipelineState(pDfQkRope)
        enc.setBuffer(dummyBuf, offset: 0, index: 0); enc.setBuffer(dfCtxKBuf, offset: 0, index: 1)
        enc.setBuffer(dfCtxVBuf, offset: 0, index: 2); enc.setBuffer(dfBuf, offset: dOff("L\(l)_q_norm"), index: 3)
        enc.setBuffer(dfBuf, offset: dOff("L\(l)_k_norm"), index: 4); enc.setBuffer(dfKCaches[l], offset: 0, index: 5)
        enc.setBuffer(dfVCaches[l], offset: 0, index: 6); enc.setBytes(&qkp, length: MemoryLayout<DfQkP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: dcfg.nKv, height: S, depth: 1), threadsPerThreadgroup: MTLSize(width: dcfg.hd, height: 1, depth: 1))
    }
}

func dfIngestOnly(_ S: Int, _ ctxStartPos: Int) -> Double {
    let t0 = CFAbsoluteTimeGetCurrent()
    let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    encodeDfIngest(enc, S, ctxStartPos)
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
}

// Sampling + Rejection Sampling State
var sampleTemp: Float = 0.0
var sampleTopP: Float = 0.95
var rngState: UInt64 = 0x9E3779B97F4A7C15 ^ UInt64(CFAbsoluteTimeGetCurrent() * 1e6)
func rngUniform() -> Float {
    rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27
    let v = rngState &* 2685821657736338717
    return Float(v >> 40) * (1.0 / 16777216.0)
}
var lastDraftCands = [[Int]]()
var lastDraftQ     = [[Float]]()
var lastDraftSelIdx = [Int]()

func dfPropose(anchorTok: Int, guesses: Int, ingestS: Int, ctxStartPos: Int, totalCtxAfter: Int) -> (guesses: [Int], ms: Double) {
    let L = guesses + 1
    let ip = dfIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
    ip[0] = UInt32(anchorTok)
    for i in 1..<L { ip[i] = UInt32(dcfg.maskId) }

    let t0 = CFAbsoluteTimeGetCurrent()
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    if ingestS > 0 { encodeDfIngest(enc, ingestS, ctxStartPos) }

    // 1. Target Embedding (Inkling2LoopNormedEmbedding unless --raw_draft_emb)
    var enp = NormP(d: UInt32(d), T: UInt32(L), eps: cfg.rmsEps, hasW: rawDraftEmb ? 0 : 1)
    enc.setComputePipelineState(pEmbNorm)
    enc.setBuffer(globalBuf, offset: gOff("emb_q"), index: 0); enc.setBuffer(globalBuf, offset: gOff("emb_s"), index: 1)
    enc.setBuffer(globalBuf, offset: gOff("emb_b"), index: 2); enc.setBuffer(globalBuf, offset: gOff("emb_norm"), index: 3)
    enc.setBuffer(dfIdsBuf, offset: 0, index: 4); enc.setBuffer(dfHBuf, offset: 0, index: 5)
    enc.setBytes(&enp, length: MemoryLayout<NormP>.stride, index: 6)
    enc.dispatchThreadgroups(MTLSize(width: L, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    // 2. 5 DFlash-2 Layers
    let dfQDim = dcfg.nH * dcfg.hd, dfKvDim = dcfg.nKv * dcfg.hd, dfDynM = 4 * (d / 16)
    var cpPrep = ConvP(d: UInt32(d), L: UInt32(L), isFinish: 0, addRes: 0)
    var cpFin  = ConvP(d: UInt32(d), L: UInt32(L), isFinish: 1, addRes: 1)
    for l in 0..<dcfg.nL {
        encNorm(enc, dfHBuf, 0, dfBuf, dOff("L\(l)_in_norm"), dfNormBuf, 0, L, dcfg.rmsEps)
        encF16(enc, dfNormBuf, dfBuf, dOff("L\(l)_aconv_proj"), dfDynBuf, dfDynM, d, L)
        enc.setComputePipelineState(pDfConv)
        enc.setBuffer(dfNormBuf, offset: 0, index: 0); enc.setBuffer(dfDynBuf, offset: 0, index: 1)
        enc.setBuffer(dfBuf, offset: dOff("L\(l)_aconv_base"), index: 2); enc.setBuffer(dfHBuf, offset: 0, index: 3)
        enc.setBuffer(dfConvBuf, offset: 0, index: 4); enc.setBytes(&cpPrep, length: MemoryLayout<ConvP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encQ4(enc, dfConvBuf, 0, dfBuf, dOff("L\(l)_q_q"), dOff("L\(l)_q_s"), dOff("L\(l)_q_b"), dfQBuf, dfQDim, d, L)
        if !fp32Attn && L >= 2 && L <= 8 {
            encQ4Fused2Amx(enc, dfConvBuf, dfBuf, dOff("L\(l)_k_q"), dOff("L\(l)_k_s"), dOff("L\(l)_k_b"), dfPropKBuf,
                           dfConvBuf, dOff("L\(l)_v_q"), dOff("L\(l)_v_s"), dOff("L\(l)_v_b"), dfPropVBuf, dfKvDim, d, L)
        } else {
            encQ4(enc, dfConvBuf, 0, dfBuf, dOff("L\(l)_k_q"), dOff("L\(l)_k_s"), dOff("L\(l)_k_b"), dfPropKBuf, dfKvDim, d, L)
            encQ4(enc, dfConvBuf, 0, dfBuf, dOff("L\(l)_v_q"), dOff("L\(l)_v_s"), dOff("L\(l)_v_b"), dfPropVBuf, dfKvDim, d, L)
        }

        var qkp = DfQkP(nH: UInt32(dcfg.nH), nKv: UInt32(dcfg.nKv), hd: UInt32(dcfg.hd), startPos: UInt32(totalCtxAfter),
                        ropeTheta: dcfg.ropeTheta, eps: dcfg.rmsEps, kvCap: UInt32(dfKvCap), T: UInt32(L), isCtx: 0, pad: 0)
        enc.setComputePipelineState(pDfQkRope)
        enc.setBuffer(dfQBuf, offset: 0, index: 0); enc.setBuffer(dfPropKBuf, offset: 0, index: 1)
        enc.setBuffer(dummyBuf, offset: 0, index: 2); enc.setBuffer(dfBuf, offset: dOff("L\(l)_q_norm"), index: 3)
        enc.setBuffer(dfBuf, offset: dOff("L\(l)_k_norm"), index: 4); enc.setBuffer(dummyBuf, offset: 0, index: 5)
        enc.setBuffer(dummyBuf, offset: 0, index: 6); enc.setBytes(&qkp, length: MemoryLayout<DfQkP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: dcfg.nH + dcfg.nKv, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: dcfg.hd, height: 1, depth: 1))

        var ap = DfAttnP(nH: UInt32(dcfg.nH), nKv: UInt32(dcfg.nKv), hd: UInt32(dcfg.hd), totalCtx: UInt32(totalCtxAfter),
                         L: UInt32(L), scale: 1.0 / sqrt(Float(dcfg.hd)), kvCap: UInt32(dfKvCap), swaWin: UInt32(dcfg.swaWin))
        enc.setComputePipelineState(pDfAttn)
        enc.setBuffer(dfQBuf, offset: 0, index: 0); enc.setBuffer(dfKCaches[l], offset: 0, index: 1)
        enc.setBuffer(dfVCaches[l], offset: 0, index: 2); enc.setBuffer(dfPropKBuf, offset: 0, index: 3)
        enc.setBuffer(dfPropVBuf, offset: 0, index: 4); enc.setBuffer(dfAttnOutBuf, offset: 0, index: 5)
        enc.setBytes(&ap, length: MemoryLayout<DfAttnP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: dcfg.nH, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        encQ4(enc, dfAttnOutBuf, 0, dfBuf, dOff("L\(l)_o_q"), dOff("L\(l)_o_s"), dOff("L\(l)_o_b"), dfTmpBuf, d, dfQDim, L)
        enc.setComputePipelineState(pDfConv)
        enc.setBuffer(dfTmpBuf, offset: 0, index: 0); enc.setBuffer(dfDynBuf, offset: 0, index: 1)
        enc.setBuffer(dfBuf, offset: dOff("L\(l)_aconv_base"), index: 2); enc.setBuffer(dfHBuf, offset: 0, index: 3)
        enc.setBuffer(dfHBuf, offset: 0, index: 4); enc.setBytes(&cpFin, length: MemoryLayout<ConvP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // Post-Attn Norm + MLP Conv + SwiGLU
        encNorm(enc, dfHBuf, 0, dfBuf, dOff("L\(l)_post_norm"), dfNormBuf, 0, L, dcfg.rmsEps)
        encF16(enc, dfNormBuf, dfBuf, dOff("L\(l)_mconv_proj"), dfDynBuf, dfDynM, d, L)
        enc.setComputePipelineState(pDfConv)
        enc.setBuffer(dfNormBuf, offset: 0, index: 0); enc.setBuffer(dfDynBuf, offset: 0, index: 1)
        enc.setBuffer(dfBuf, offset: dOff("L\(l)_mconv_base"), index: 2); enc.setBuffer(dfHBuf, offset: 0, index: 3)
        enc.setBuffer(dfConvBuf, offset: 0, index: 4); enc.setBytes(&cpPrep, length: MemoryLayout<ConvP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        if !fp32Attn && L >= 2 && L <= 8 {
            encQ4Fused2Amx(enc, dfConvBuf, dfBuf, dOff("L\(l)_gate_q"), dOff("L\(l)_gate_s"), dOff("L\(l)_gate_b"), dfMgBuf,
                           dfConvBuf, dOff("L\(l)_up_q"), dOff("L\(l)_up_s"), dOff("L\(l)_up_b"), dfMuBuf, dcfg.inter, d, L)
        } else {
            encQ4(enc, dfConvBuf, 0, dfBuf, dOff("L\(l)_gate_q"), dOff("L\(l)_gate_s"), dOff("L\(l)_gate_b"), dfMgBuf, dcfg.inter, d, L)
            encQ4(enc, dfConvBuf, 0, dfBuf, dOff("L\(l)_up_q"), dOff("L\(l)_up_s"), dOff("L\(l)_up_b"), dfMuBuf, dcfg.inter, d, L)
        }
        var swp = SwiP(N: UInt32(L * dcfg.inter), pad0: 0, pad1: 0, pad2: 0)
        enc.setComputePipelineState(pSwiGLU)
        enc.setBuffer(dfMgBuf, offset: 0, index: 0); enc.setBuffer(dfMuBuf, offset: 0, index: 1)
        enc.setBuffer(dfActBuf, offset: 0, index: 2); enc.setBytes(&swp, length: MemoryLayout<SwiP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (L * dcfg.inter + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encQ4(enc, dfActBuf, 0, dfBuf, dOff("L\(l)_down_q"), dOff("L\(l)_down_s"), dOff("L\(l)_down_b"), dfTmpBuf, d, dcfg.inter, L)
        enc.setComputePipelineState(pDfConv)
        enc.setBuffer(dfTmpBuf, offset: 0, index: 0); enc.setBuffer(dfDynBuf, offset: 0, index: 1)
        enc.setBuffer(dfBuf, offset: dOff("L\(l)_mconv_base"), index: 2); enc.setBuffer(dfHBuf, offset: 0, index: 3)
        enc.setBuffer(dfHBuf, offset: 0, index: 4); enc.setBytes(&cpFin, length: MemoryLayout<ConvP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: L, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    // 3. Draft Final Norm on dfHBuf[1..<L] + Shared Target LM Head (UNCAPPED for after_correction!)
    encNorm(enc, dfHBuf, d * 4, dfBuf, dOff("norm"), dfFinalHBuf, 0, guesses, dcfg.rmsEps)
    encQ4(enc, dfFinalHBuf, 0, globalBuf, gOff("lm_q"), gOff("lm_s"), gOff("lm_b"), logitsBuf, cfg.V_lm, d, guesses)

    // 4. GPU Top-16 + CandidateSelector hidden_projection
    var tkp = TopKP(V: UInt32(cfg.V_lm), rows: UInt32(guesses), pad0: 0, pad1: 0)
    enc.setComputePipelineState(pTopK16)
    enc.setBuffer(logitsBuf, offset: 0, index: 0); enc.setBuffer(topIdsBuf, offset: 0, index: 1)
    enc.setBuffer(topValsBuf, offset: 0, index: 2); enc.setBytes(&tkp, length: MemoryLayout<TopKP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: guesses, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encF16(enc, dfFinalHBuf, dfBuf, dOff("sel_hproj"), csProjHBuf, csRank, d, guesses)

    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

    // 5. Rank-256 CandidateSelector with EXACT selector_softcap_mode="after_correction"!
    let tids = topIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
    let tvals = topValsBuf.contents().assumingMemoryBound(to: Float.self)
    let ph = csProjHBuf.contents().assumingMemoryBound(to: Float.self)
    let cap = dcfg.softcap

    var pred = anchorTok
    var path = [Int](repeating: 0, count: guesses)
    lastDraftCands = [[Int]](repeating: [Int](repeating: 0, count: 16), count: guesses)
    lastDraftQ = [[Float]](repeating: [Float](repeating: 0, count: 16), count: guesses)
    lastDraftSelIdx = [Int](repeating: 0, count: guesses)

    for pos in 0..<guesses {
        let pRow = csPredPtr.advanced(by: min(pred, cfg.V_lm - 1) * csRank)
        let hRow = ph.advanced(by: pos * csRank)
        var phProd = [Float](repeating: 0, count: csRank)
        for r in 0..<csRank { phProd[r] = Float(pRow[r]) * hRow[r] }

        var scores = [Float](repeating: -1e30, count: 16)
        var maxSc: Float = -1e30; var bestK = 0
        for k in 0..<16 {
            let cid = Int(tids[pos * 16 + k])
            lastDraftCands[pos][k] = cid
            let sRow = csSuccPtr.advanced(by: cid * csRank)
            var edge: Float = 0.0
            for r in 0..<csRank { edge += phProd[r] * Float(sRow[r]) }
            // selector_softcap_mode == "after_correction"
            let rawSc = tvals[pos * 16 + k] + edge
            let sc = cap * tanhf(rawSc / cap)
            scores[k] = sc
            if sc > maxSc { maxSc = sc; bestK = k }
        }
        if sampleTemp <= 1e-6 {
            lastDraftSelIdx[pos] = bestK
            pred = lastDraftCands[pos][bestK]
        } else {
            let invT = 1.0 / sampleTemp
            var sumQ: Float = 0.0
            for k in 0..<16 { let qv = expf((scores[k] - maxSc) * invT); lastDraftQ[pos][k] = qv; sumQ += qv }
            let invSum = 1.0 / max(sumQ, 1e-12)
            for k in 0..<16 { lastDraftQ[pos][k] *= invSum }
            let u = rngUniform(); var cum: Float = 0.0; var sel = 15
            for k in 0..<16 { cum += lastDraftQ[pos][k]; if u <= cum { sel = k; break } }
            lastDraftSelIdx[pos] = sel
            pred = lastDraftCands[pos][sel]
        }
        path[pos] = pred
    }
    return (path, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
}

func argmaxLogits(row: Int) -> Int {
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: row * cfg.V_lm)
    var bestI = 0, bestV = lp[0]
    for i in 1..<cfg.V_lm { if lp[i] > bestV { bestV = lp[i]; bestI = i } }
    return bestI
}

func targetSparseDist(row: Int, temp: Float, topP: Float) -> [(Int, Float)] {
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: row * cfg.V_lm)
    var mx: Float = -1e30
    vDSP_maxv(lp, 1, &mx, vDSP_Length(cfg.V_lm))
    let invT = 1.0 / temp
    let cutoff = mx - 12.0 * temp
    var cands = [(Int, Float)](); cands.reserveCapacity(128)
    for i in 0..<cfg.V_lm {
        let v = lp[i]
        if v >= cutoff { cands.append((i, expf((v - mx) * invT))) }
    }
    if cands.isEmpty { return [(argmaxLogits(row: row), 1.0)] }
    cands.sort { $0.1 > $1.1 }
    var total: Float = 0; for c in cands { total += c.1 }
    let thresh = topP * total
    var cum: Float = 0; var kept = 0
    for c in cands { cum += c.1; kept += 1; if cum >= thresh { break } }
    let invC = 1.0 / max(cum, 1e-12)
    return (0..<kept).map { (cands[$0].0, cands[$0].1 * invC) }
}

func sampleFromSparse(_ dist: [(Int, Float)]) -> Int {
    let u = rngUniform(); var acc: Float = 0
    for (id, p) in dist { acc += p; if u <= acc { return id } }
    return dist[0].0
}

func sampleLogits(row: Int) -> Int {
    if sampleTemp <= 1e-6 { return argmaxLogits(row: row) }
    return sampleFromSparse(targetSparseDist(row: row, temp: sampleTemp, topP: sampleTopP))
}

func verifyDraftTokens(guesses: [Int]) -> (good: Int, bonus: Int) {
    if sampleTemp <= 1e-6 {
        var good = 0
        for i in 0..<guesses.count {
            let tgt = argmaxLogits(row: i)
            if tgt == guesses[i] { good += 1 }
            else { return (good, tgt) }
        }
        return (good, argmaxLogits(row: guesses.count))
    }
    var good = 0
    for i in 0..<guesses.count {
        let g = guesses[i]
        let pDist = targetSparseDist(row: i, temp: sampleTemp, topP: sampleTopP)
        var pG: Float = 0.0
        for (id, p) in pDist { if id == g { pG = p; break } }
        let qG = max(lastDraftQ[i][lastDraftSelIdx[i]], 1e-12)
        if pG >= qG || rngUniform() < (pG / qG) {
            good += 1
        } else {
            var qMap = [Int: Float]()
            for k in 0..<16 { qMap[lastDraftCands[i][k]] = lastDraftQ[i][k] }
            var res = [(Int, Float)](); var sumR: Float = 0.0
            for (id, p) in pDist {
                let r = max(0.0, p - (qMap[id] ?? 0.0))
                if r > 0.0 { res.append((id, r)); sumR += r }
            }
            if sumR > 1e-9 {
                let invR = 1.0 / sumR
                return (good, sampleFromSparse(res.map { ($0.0, $0.1 * invR) }))
            }
            return (good, sampleFromSparse(pDist))
        }
    }
    return (good, sampleLogits(row: guesses.count))
}

// ============================================================================
// Persistent Interactive Daemon (--serve)
// Protocol:
//   CONFIG temp=0.0 top_p=0.95
//   RESET
//   APPEND <maxGen> <guesses: 0..7> <tok0> <tok1> ...
// ============================================================================
if serveMode {
    print(String(format: "READY %.1f %d", loadMs, maxSeq))
    fflush(stdout)
    var kvPos = 0
    var dfCtxPos = 0
    var pendingIngestS = 0
    var pendingCtxStart = 0

    while let line = readLine() {
        let parts = line.split(separator: " ")
        guard let cmd = parts.first else { continue }
        if cmd == "QUIT" { break }
        if cmd == "RESET" {
            kvPos = 0; dfCtxPos = 0; pendingIngestS = 0; pendingCtxStart = 0
            resetCaches()
            print("OK"); fflush(stdout); continue
        }
        if cmd == "CONFIG" {
            for kv in parts.dropFirst() {
                let pair = kv.split(separator: "=")
                if pair.count == 2 {
                    if pair[0] == "temp" { sampleTemp = Float(pair[1]) ?? 0.0 }
                    if pair[0] == "top_p" { sampleTopP = Float(pair[1]) ?? 0.95 }
                }
            }
            print("OK"); fflush(stdout); continue
        }
        if cmd == "APPEND" && parts.count >= 4 {
            let maxGen  = Int(parts[1]) ?? 256
            let guesses = max(0, min(7, Int(parts[2]) ?? 7))
            let ids = parts.dropFirst(3).compactMap { Int($0) }

            let tPf0 = CFAbsoluteTimeGetCurrent()
            var p = 0
            var tapFill = 0
            var tapBatchStart = kvPos
            while p < ids.count {
                let chunk = min(8, ids.count - p)
                let isLast = (p + chunk == ids.count)
                let needTaps = (guesses > 0)
                _ = forwardTarget(Array(ids[p..<(p + chunk)]), startPos: kvPos, runLM: isLast, allLogits: false, captureTaps: needTaps, tapDstRow: tapFill, saveHist: false)
                kvPos += chunk
                p += chunk
                if needTaps {
                    tapFill += chunk
                    if tapFill + 8 > MAX_TAPS || isLast {
                        if !isLast {
                            _ = dfIngestOnly(tapFill, tapBatchStart)
                            dfCtxPos = tapBatchStart + tapFill
                            tapFill = 0
                            tapBatchStart = kvPos
                        }
                    }
                }
            }
            if guesses > 0 && tapFill > 0 {
                // Keep final prompt taps ready to fuse into first dfPropose!
                pendingIngestS = tapFill
                pendingCtxStart = tapBatchStart
                dfCtxPos = tapBatchStart + tapFill
            }
            let pfMs = (CFAbsoluteTimeGetCurrent() - tPf0) * 1000.0
            print(String(format: "PF %d %.1f", ids.count, pfMs)); fflush(stdout)

            let tDec0 = CFAbsoluteTimeGetCurrent()
            var anchor = sampleLogits(row: 0)
            print("TOK 0 1 0.0 \(anchor)"); fflush(stdout)
            var nGen = 1
            var nSteps = 0
            var sumDraftMs = 0.0, sumVerifyMs = 0.0

            if guesses == 0 {
                // Raw T=1 autoregressive mode (for exact parity comparison!)
                while nGen < maxGen && kvPos + 1 < maxSeq {
                    let vms = forwardTarget([anchor], startPos: kvPos, runLM: true, allLogits: false, captureTaps: false)
                    kvPos += 1; nSteps += 1; sumVerifyMs += vms
                    anchor = sampleLogits(row: 0)
                    nGen += 1
                    print(String(format: "TOK %d 1 %.1f %d", nSteps, vms, anchor)); fflush(stdout)
                }
            } else {
                while nGen < maxGen && kvPos + guesses + 2 < maxSeq {
                    let curG = min(guesses, maxGen - nGen)
                    let (prop, dms) = dfPropose(anchorTok: anchor, guesses: curG, ingestS: pendingIngestS, ctxStartPos: pendingCtxStart, totalCtxAfter: dfCtxPos)
                    sumDraftMs += dms
                    pendingIngestS = 0

                    let verifyToks = [anchor] + prop
                    let vms = forwardTarget(verifyToks, startPos: kvPos, runLM: true, allLogits: true, captureTaps: true, tapDstRow: 0, saveHist: true)
                    sumVerifyMs += vms
                    nSteps += 1

                    let (good, bonus) = verifyDraftTokens(guesses: prop)
                    let nAcc = good + 1
                    if nAcc < verifyToks.count {
                        rollbackSConvStates(nAcc: nAcc)
                    }
                    // Queue accepted taps [0..<nAcc] to be ingested into DFlash-2 KV on next propose!
                    pendingIngestS = nAcc
                    pendingCtxStart = kvPos
                    kvPos += nAcc
                    dfCtxPos = kvPos

                    var emitted = [Int]()
                    for i in 0..<good { emitted.append(prop[i]) }
                    emitted.append(bonus)
                    nGen += emitted.count
                    anchor = bonus
                    print(String(format: "TOK %d %d %.1f %@", nSteps, nAcc, dms + vms, emitted.map(String.init).joined(separator: " ")))
                    fflush(stdout)
                }
            }

            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
            let avgT = Double(max(0, nGen - 1)) / Double(max(1, nSteps))
            let avgD = sumDraftMs / Double(max(1, nSteps))
            let avgV = sumVerifyMs / Double(max(1, nSteps))
            print(String(format: "DONE %d %d %.1f %d %.2f %.1f %.1f", kvPos, nGen, decMs, nSteps, avgT, avgD, avgV))
            fflush(stdout)
        }
    }
    exit(0)
}
