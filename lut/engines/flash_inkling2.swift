import Foundation
import Metal

// ============================================================================
// FlashInkling v1.2 — Native Metal 3/4 Looped Sparse MoE Engine (Apache-2.0)
// Target: thinkingmachines/Inkling-2-Mini (26.4B total, 24L -> 48 visits, 8/128)
// Quant : NF3_G64 Bitplane 2+1 (Core+Coda) + NF2_G64 (Outer) + Q4_G64 + INT8-KV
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

// GPU Parameter Structs
struct EmbP     { var d, T, pad0, pad1: UInt32 }
struct NormP    { var d, T: UInt32; var eps: Float; var hasW: UInt32 }
struct Q4P      { var M, K, T, pad: UInt32 }
struct AttnResP { var d, T, nBlocks, nQ: UInt32; var eps: Float; var pad: UInt32 }
struct GateP    { var d, rank, T, ctrlIdx: UInt32; var eps: Float; var pad: UInt32 }
struct SConvP   { var C, T, kConv, isDyn: UInt32; var nH, hd: UInt32; var invScale, pad: Float }
struct QClipP   { var nH, dim, T, startPos: UInt32; var thresh, logAlpha, logFloor: Float; var useLog: UInt32 }
struct KNormP   { var nKv, hd, T, startPos: UInt32; var kvCap, isSwa: UInt32; var thresh, eps: Float }
struct RelP     { var nH, dRel, relExt, T: UInt32 }
struct AttnP    { var nH, nKv, hd, startPos: UInt32; var kvCap, isSwa, swaWin, relExt: UInt32; var T: UInt32; var scale: Float; var p0, p1: UInt32 }
struct SigMulP  { var N, pad0, pad1, pad2: UInt32 }
struct RouteP   { var d, nExp, topK, T: UInt32; var scale: Float; var p0, p1, p2: UInt32 }
struct MoeP     { var M, K, T, topK: UInt32; var inter: UInt32; var gateCap, upCap, pad: Float }
struct SoftP    { var N: UInt32; var beta, p0, p1: Float }
struct AddP     { var N, pad0, pad1, pad2: UInt32 }

let mslSource = """
#include <metal_stdlib>
using namespace metal;

struct EmbP     { uint d; uint T; uint pad0; uint pad1; };
struct NormP    { uint d; uint T; float eps; uint hasW; };
struct Q4P      { uint M; uint K; uint T; uint pad; };
struct AttnResP { uint d; uint T; uint nBlocks; uint nQ; float eps; uint pad; };
struct GateP    { uint d; uint rank; uint T; uint ctrlIdx; float eps; uint pad; };
struct SConvP   { uint C; uint T; uint kConv; uint isDyn; uint nH; uint hd; float invScale; float pad; };
struct QClipP   { uint nH; uint dim; uint T; uint startPos; float thresh; float logAlpha; float logFloor; uint useLog; };
struct KNormP   { uint nKv; uint hd; uint T; uint startPos; uint kvCap; uint isSwa; float thresh; float eps; };
struct RelP     { uint nH; uint dRel; uint relExt; uint T; };
struct AttnP    { uint nH; uint nKv; uint hd; uint startPos; uint kvCap; uint isSwa; uint swaWin; uint relExt; uint T; float scale; uint p0; uint p1; };
struct SigMulP  { uint N; uint pad0; uint pad1; uint pad2; };
struct RouteP   { uint d; uint nExp; uint topK; uint T; float scale; uint p0; uint p1; uint p2; };
struct MoeP     { uint M; uint K; uint T; uint topK; uint inter; float gateCap; float upCap; float pad; };
struct SoftP    { uint N; float beta; float p0; float p1; };
struct AddP     { uint N; uint pad0; uint pad1; uint pad2; };

constant float NF2_LUT[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };
constant float NF3_LUT[8] = {
    -2.1519456f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519456f
};

// ----------------------------------------------------------------------------
// 1. Q4_G64 Asymmetric Embedding Lookup + RMSNorm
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
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(p.d) + p.eps);
    for (uint i = tid; i < p.d; i += 256u) {
        dst[i] = dst[i] * inv * norm_w[i];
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
//    block_states: [MAX_B, T, d] (only first nBlocks valid), partial: [T, d]
//    queries: [nQ, d] -> out: [nQ, T, d] (if nQ==1 -> [T, d])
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
    uint S = p.nBlocks + 1u; // <= 6
    uint d = p.d;
    float inv_sqrt_d = rsqrt(float(d));

    threadgroup float sm[8];
    threadgroup float inv_rms[8];
    threadgroup float scores[4][8]; // up to 4 queries x 8 states

    // 1) Compute 1/rms for each state s in 0..S-1
    for (uint s = 0u; s < S; ++s) {
        device const float* src = (s < p.nBlocks)
            ? (blocks + (uint64_t(s) * p.T + t) * d)
            : (partial + uint64_t(t) * d);
        float ss = 0.0f;
        for (uint i = tid; i < d; i += 256u) { float v = src[i]; ss += v * v; }
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (tid == 0u) inv_rms[s] = rsqrt(tot / float(d) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2) For each query q in 0..nQ-1, dot with normalized state s, softmax, weighted sum
    for (uint q = 0u; q < p.nQ; ++q) {
        device const float* qv = queries + uint64_t(q) * d;
        for (uint s = 0u; s < S; ++s) {
            device const float* src = (s < p.nBlocks)
                ? (blocks + (uint64_t(s) * p.T + t) * d)
                : (partial + uint64_t(t) * d);
            float ir = inv_rms[s];
            float dp = 0.0f;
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
                device const float* src = (s < p.nBlocks)
                    ? (blocks + (uint64_t(s) * p.T + t) * d)
                    : (partial + uint64_t(t) * d);
                acc += scores[q][s] * (src[i] * inv_rms[s]);
            }
            dst[i] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 4. Loop Inter-Pass Message Gate (rank-64 bottleneck, F16 weights)
//    out = (1 - tanh(W_f * z)) * h + tanh(W_g * z) * m
// ----------------------------------------------------------------------------
// 4a. Prep: unweighted RMSNorm of h & m -> cat_buf [T, 2*d]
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
    for (uint i = tid; i < d; i += 256u) {
        cv[i]     = hv[i] * ih;
        cv[d + i] = mv[i] * im;
    }
}

// 4b. Multi-TG Down-Proj: Grid(16, T), 4 SGs/TG (1 rank row/SG), coalesced half4 reads!
kernel void msg_gate_down(
    device const float4* cat4   [[buffer(0)]],
    device const half4*  wd4    [[buffer(1)]],
    device float*        z_out  [[buffer(2)]],
    constant GateP&      p      [[buffer(3)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint k = tgid.x * 4u + sg_id;
    uint t = tgid.y;
    if (k >= p.rank || t >= p.T) return;
    uint k2_4 = (2u * p.d) >> 2;
    device const float4* xp = cat4 + uint64_t(t) * k2_4;
    device const half4*  wp = wd4  + (uint64_t(p.ctrlIdx) * p.rank + k) * k2_4;
    float acc = 0.0f;
    for (uint i = lane; i < k2_4; i += 32u) acc += dot(xp[i], float4(wp[i]));
    acc = simd_sum(acc);
    if (lane == 0u) z_out[uint64_t(t) * p.rank + k] = acc;
}

// 4c. Multi-TG Zero-Loop Up-Proj + Mix: Grid(d/4 = 576, T), 4 SGs/TG, 128-byte coalesced half2!
kernel void msg_gate_up_mix(
    device const float* h_in   [[buffer(0)]],
    device const float* m_in   [[buffer(1)]],
    device const float* z_in   [[buffer(2)]],
    device const half2* wf2    [[buffer(3)]],
    device const half2* wg2    [[buffer(4)]],
    device float*       out    [[buffer(5)]],
    constant GateP&     p      [[buffer(6)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint row = tgid.x * 4u + sg_id;
    uint t = tgid.y;
    if (row >= p.d || t >= p.T) return;
    // rank == 64 -> 32 lanes x 2 elements = ZERO loops, 1 exact 128-byte burst per row!
    device const float2* zp = (device const float2*)(z_in + uint64_t(t) * p.rank);
    float2 zv = zp[lane];
    uint64_t woff = (uint64_t(p.ctrlIdx) * p.d + row) * 32u + lane;
    float df = simd_sum(dot(float2(wf2[woff]), zv));
    float dg = simd_sum(dot(float2(wg2[woff]), zv));
    if (lane == 0u) {
        uint64_t idx = uint64_t(t) * p.d + row;
        out[idx] = (1.0f - tanh(df)) * h_in[idx] + tanh(dg) * m_in[idx];
    }
}

// ----------------------------------------------------------------------------
// 5. Fast Q4_G64 Asymmetric MatMul (Handles T=1..4 per TG row-coalesced)
//    4 SGs / TG = 4 rows / TG, 32 lanes stride 256 weights/iter across K
// ----------------------------------------------------------------------------
kernel void q4_g64_asym_mat(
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
    uint t0 = tgid.y * 4u;
    if (row >= p.M || t0 >= p.T) return;
    uint nt = min(4u, p.T - t0);
    uint k4 = p.K >> 2, k8 = p.K >> 3, ng = p.K >> 6;
    device const uint* qrow = qw + uint64_t(row) * k8;
    device const half* srow = sc + uint64_t(row) * ng;
    device const half* brow = bi + uint64_t(row) * ng;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint u = lane; u < k8; u += 32u) {
        uint w = qrow[u];
        uint g = u >> 3;
        float s = float(srow[g]);
        float b = float(brow[g]);
        float4 w0 = float4(float((w>>0)&15u),  float((w>>4)&15u),  float((w>>8)&15u),  float((w>>12)&15u)) * s + b;
        float4 w1 = float4(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u)) * s + b;
        uint xo = u * 2u;
        device const float4* xp0 = x4 + uint64_t(t0 + 0u) * k4 + xo;
        a0 += dot(w0, xp0[0]) + dot(w1, xp0[1]);
        if (nt > 1u) { device const float4* xp1 = x4 + uint64_t(t0 + 1u) * k4 + xo; a1 += dot(w0, xp1[0]) + dot(w1, xp1[1]); }
        if (nt > 2u) { device const float4* xp2 = x4 + uint64_t(t0 + 2u) * k4 + xo; a2 += dot(w0, xp2[0]) + dot(w1, xp2[1]); }
        if (nt > 3u) { device const float4* xp3 = x4 + uint64_t(t0 + 3u) * k4 + xo; a3 += dot(w0, xp3[0]) + dot(w1, xp3[1]); }
    }
    a0 = simd_sum(a0); if (lane == 0u) out[uint64_t(t0 + 0u) * p.M + row] = a0;
    if (nt > 1u) { a1 = simd_sum(a1); if (lane == 0u) out[uint64_t(t0 + 1u) * p.M + row] = a1; }
    if (nt > 2u) { a2 = simd_sum(a2); if (lane == 0u) out[uint64_t(t0 + 2u) * p.M + row] = a2; }
    if (nt > 3u) { a3 = simd_sum(a3); if (lane == 0u) out[uint64_t(t0 + 3u) * p.M + row] = a3; }
}

// Small F16 MatMul (sink_proj [24,2304] & dyn_sconv weight_proj [32,2304])

// 5b. Fused 3-Proj Q4_G64 (wq + gate_attn + wr sharing qNormBuf in L1!)
kernel void q4_g64_fused3(
    device const float4* x4   [[buffer(0)]],
    device const uint*   qw0  [[buffer(1)]], device const half* sc0 [[buffer(2)]], device const half* bi0 [[buffer(3)]], device float* out0 [[buffer(4)]],
    device const uint*   qw1  [[buffer(5)]], device const half* sc1 [[buffer(6)]], device const half* bi1 [[buffer(7)]], device float* out1 [[buffer(8)]],
    device const uint*   qw2  [[buffer(9)]], device const half* sc2 [[buffer(10)]], device const half* bi2 [[buffer(11)]], device float* out2 [[buffer(12)]],
    constant Q4P&        p0   [[buffer(13)]], // M=qDim, K=d, T=T, pad=wrDim
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint gr = tgid.x * 4u + sg_id;
    uint t0 = tgid.y * 4u;
    uint M0 = p0.M, M2 = p0.pad, totM = M0 + M0 + M2;
    if (gr >= totM || t0 >= p0.T) return;
    uint nt = min(4u, p0.T - t0);
    uint k4 = p0.K >> 2, k8 = p0.K >> 3, ng = p0.K >> 6;

    device const uint* qw; device const half* sc; device const half* bi; device float* out;
    uint row, Mloc;
    if (gr < M0) {
        row = gr; Mloc = M0; qw = qw0; sc = sc0; bi = bi0; out = out0;
    } else if (gr < 2u * M0) {
        row = gr - M0; Mloc = M0; qw = qw1; sc = sc1; bi = bi1; out = out1;
    } else {
        row = gr - 2u * M0; Mloc = M2; qw = qw2; sc = sc2; bi = bi2; out = out2;
    }

    device const uint* qrow = qw + uint64_t(row) * k8;
    device const half* srow = sc + uint64_t(row) * ng;
    device const half* brow = bi + uint64_t(row) * ng;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint u = lane; u < k8; u += 32u) {
        uint w = qrow[u];
        uint g = u >> 3;
        float s = float(srow[g]), b = float(brow[g]);
        float4 w0 = float4(float((w>>0)&15u),  float((w>>4)&15u),  float((w>>8)&15u),  float((w>>12)&15u)) * s + b;
        float4 w1 = float4(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u)) * s + b;
        uint xo = u * 2u;
        device const float4* xp0 = x4 + uint64_t(t0 + 0u) * k4 + xo;
        a0 += dot(w0, xp0[0]) + dot(w1, xp0[1]);
        if (nt > 1u) { device const float4* xp1 = x4 + uint64_t(t0 + 1u) * k4 + xo; a1 += dot(w0, xp1[0]) + dot(w1, xp1[1]); }
        if (nt > 2u) { device const float4* xp2 = x4 + uint64_t(t0 + 2u) * k4 + xo; a2 += dot(w0, xp2[0]) + dot(w1, xp2[1]); }
        if (nt > 3u) { device const float4* xp3 = x4 + uint64_t(t0 + 3u) * k4 + xo; a3 += dot(w0, xp3[0]) + dot(w1, xp3[1]); }
    }
    a0 = simd_sum(a0); if (lane == 0u) out[uint64_t(t0 + 0u) * Mloc + row] = a0;
    if (nt > 1u) { a1 = simd_sum(a1); if (lane == 0u) out[uint64_t(t0 + 1u) * Mloc + row] = a1; }
    if (nt > 2u) { a2 = simd_sum(a2); if (lane == 0u) out[uint64_t(t0 + 2u) * Mloc + row] = a2; }
    if (nt > 3u) { a3 = simd_sum(a3); if (lane == 0u) out[uint64_t(t0 + 3u) * Mloc + row] = a3; }
}

// 5c. Fused 2-Proj Q4_G64 (wk + wv in 1 dispatch!)
kernel void q4_g64_fused2(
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
    uint t0 = tgid.y * 4u;
    if (gr >= 2u * p.M || t0 >= p.T) return;
    bool isV = (gr >= p.M);
    uint row = isV ? (gr - p.M) : gr;
    uint nt = min(4u, p.T - t0);
    uint k4 = p.K >> 2, k8 = p.K >> 3, ng = p.K >> 6;
    device const float4* x4 = isV ? x1 : x0;
    device const uint* qrow = (isV ? qw1 : qw0) + uint64_t(row) * k8;
    device const half* srow = (isV ? sc1 : sc0) + uint64_t(row) * ng;
    device const half* brow = (isV ? bi1 : bi0) + uint64_t(row) * ng;
    device float* out = isV ? out1 : out0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint u = lane; u < k8; u += 32u) {
        uint w = qrow[u];
        uint g = u >> 3;
        float s = float(srow[g]), b = float(brow[g]);
        float4 w0 = float4(float((w>>0)&15u),  float((w>>4)&15u),  float((w>>8)&15u),  float((w>>12)&15u)) * s + b;
        float4 w1 = float4(float((w>>16)&15u), float((w>>20)&15u), float((w>>24)&15u), float((w>>28)&15u)) * s + b;
        uint xo = u * 2u;
        device const float4* xp0 = x4 + uint64_t(t0 + 0u) * k4 + xo;
        a0 += dot(w0, xp0[0]) + dot(w1, xp0[1]);
        if (nt > 1u) { device const float4* xp1 = x4 + uint64_t(t0 + 1u) * k4 + xo; a1 += dot(w0, xp1[0]) + dot(w1, xp1[1]); }
        if (nt > 2u) { device const float4* xp2 = x4 + uint64_t(t0 + 2u) * k4 + xo; a2 += dot(w0, xp2[0]) + dot(w1, xp2[1]); }
        if (nt > 3u) { device const float4* xp3 = x4 + uint64_t(t0 + 3u) * k4 + xo; a3 += dot(w0, xp3[0]) + dot(w1, xp3[1]); }
    }
    a0 = simd_sum(a0); if (lane == 0u) out[uint64_t(t0 + 0u) * p.M + row] = a0;
    if (nt > 1u) { a1 = simd_sum(a1); if (lane == 0u) out[uint64_t(t0 + 1u) * p.M + row] = a1; }
    if (nt > 2u) { a2 = simd_sum(a2); if (lane == 0u) out[uint64_t(t0 + 2u) * p.M + row] = a2; }
    if (nt > 3u) { a3 = simd_sum(a3); if (lane == 0u) out[uint64_t(t0 + 3u) * p.M + row] = a3; }
}

kernel void f16_mat_f32(
    device const float4* x4  [[buffer(0)]],
    device const half4*  w4  [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant Q4P&        p   [[buffer(3)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint row = tgid.x * 4u + sg_id;
    uint t = tgid.y;
    if (row >= p.M || t >= p.T) return;
    uint k4 = p.K >> 2;
    device const float4* xp = x4 + uint64_t(t) * k4;
    device const half4*  wp = w4 + uint64_t(row) * k4;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) acc += dot(xp[i], float4(wp[i]));
    acc = simd_sum(acc);
    if (lane == 0u) out[uint64_t(t) * p.M + row] = acc;
}

// ----------------------------------------------------------------------------
// 6. Causal 4-Tap Short Convolution (Static & Dynamic, Unified Lag-0-First)
//    Updates conv_state [3, C] in-place across all T tokens sequentially per channel!
// ----------------------------------------------------------------------------
kernel void short_conv4_f32(
    device const float* x_in   [[buffer(0)]], // [T, C]
    device const float* sw     [[buffer(1)]], // [4, C] (lag 0..3)
    device const float* dyn_w  [[buffer(2)]], // [T, nH, 4] (unused if isDyn==0)
    device float*       state  [[buffer(3)]], // [3, C] (state[0]=lag1, state[1]=lag2, state[2]=lag3)
    device float*       out    [[buffer(4)]], // [T, C] (may alias x_in? No, separate buffer!)
    constant SConvP&    p      [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= p.C) return;
    float w0 = sw[0u * p.C + c];
    float w1 = sw[1u * p.C + c];
    float w2 = sw[2u * p.C + c];
    float w3 = sw[3u * p.C + c];
    float s1 = state[0u * p.C + c];
    float s2 = state[1u * p.C + c];
    float s3 = state[2u * p.C + c];
    uint h = (p.isDyn != 0u) ? (c / p.hd) : 0u;

    for (uint t = 0u; t < p.T; ++t) {
        float x0 = x_in[uint64_t(t) * p.C + c];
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
// 7. Scaled + (Log-Scaled) L2 Clip for Q [T, 24, 128] and Rel [T, 24, 16]
// ----------------------------------------------------------------------------
kernel void scaled_l2_clip_f32(
    device float*       buf   [[buffer(0)]],
    device const float* scale [[buffer(1)]], // [nH, dim]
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
        float ratio = max(pos / p.logFloor, 1.0f);
        mult *= (1.0f + p.logAlpha * log(ratio));
    }
    x[tid] = v * mult;
}

// ----------------------------------------------------------------------------
// 8. K L2-Clip + V Unweighted RMSNorm + Group-32 INT8 KV Cache Write
// ----------------------------------------------------------------------------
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

    // Group-32 INT8 symmetric quantization (1 simdgroup = 32 dims)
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

// ----------------------------------------------------------------------------
// 9. Relative Position Logits: [T, nH, dRel=16] @ [16, relExt=1024] -> [T, nH, 1024]
// ----------------------------------------------------------------------------
kernel void rel_logits_f32(
    device const float* r_in     [[buffer(0)]],
    device const float* rel_proj [[buffer(1)]], // [16, 1024]
    device float*       rel_out  [[buffer(2)]], // [T, 24, 1024]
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

// ----------------------------------------------------------------------------
// 10. Inkling-2 GQA Attention: Group-32 INT8 KV + RelPosBias + Sink + Sigmoid Gate
// ----------------------------------------------------------------------------
kernel void inkling_gqa_attn(
    device const float* q_buf    [[buffer(0)]],
    device const char*  k_c      [[buffer(1)]],
    device const char*  v_c      [[buffer(2)]],
    device const half*  k_s      [[buffer(3)]],
    device const half*  v_s      [[buffer(4)]],
    device const float* rel_buf  [[buffer(5)]], // [T, nH, relExt]
    device const float* sink_buf [[buffer(6)]], // [T, nH]
    device const float* gate_buf [[buffer(7)]], // [T, nH * hd]
    device float*       attn_out [[buffer(8)]], // [T, nH * hd]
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

    // Exact attention sink: 1 extra logit with zero value -> init m_max = sink, l_sum = 1.0, o_acc = 0
    float m_max = sink_buf[uint64_t(ti) * p.nH + h];
    float l_sum = 1.0f;
    float4 o_acc = float4(0.0f);

    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.isSwa != 0u) ? (kp % p.kvCap) : kp;
        uint dist = q_pos - kp;
        float rb = (dist < p.relExt) ? rbias[dist] : 0.0f;
        uint64_t off  = uint64_t(slot) * 32u + lane;
        uint64_t soff = uint64_t(slot) * 4u + grp;
        float4 kv = float4(kc[off]) * float(ksb[soff]);
        float score = simd_sum(dot(qv, kv)) * p.scale + rb;
        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float beta  = exp(score - m_new);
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
// 11. Top-8 Sigmoid + Bias Router (FP32 Exact)
// ----------------------------------------------------------------------------
// 11a. Multi-TG Router Logits: Grid(32, T), 4 SGs/TG (1 expert/SG across all 10 cores!)
kernel void moe_route_logits(
    device const float4* x4     [[buffer(0)]],
    device const float4* w4     [[buffer(1)]],
    device float*        scores [[buffer(2)]], // [T, 128]
    constant RouteP&     p      [[buffer(3)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint e = tgid.x * 4u + sg_id;
    uint t = tgid.y;
    if (e >= p.nExp || t >= p.T) return;
    uint k4 = p.d >> 2;
    device const float4* xp = x4 + uint64_t(t) * k4;
    device const float4* wp = w4 + uint64_t(e) * k4;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) acc += dot(xp[i], wp[i]);
    acc = simd_sum(acc);
    if (lane == 0u) scores[uint64_t(t) * p.nExp + e] = 1.0f / (1.0f + exp(-acc));
}

// 11b. Warp-Register Top-8 Selection (ZERO stack spill, 0.06 ms across 48 layers!)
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
    uint  out_i[8];
    float out_w[8];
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

// ----------------------------------------------------------------------------
// 12. Pure-ALU Branchless NF3_G64 / NF2_G64 Decoders + 8-Lane/Row SRAM Champions
inline half nf3_alu_h(uint lo2, uint hi1) {
    uint m = (hi1 != 0u) ? lo2 : (3u - lo2);
    half a = (m & 1u) ? ((m & 2u) ? 2.1519456h : 0.7560053h)
                      : ((m & 2u) ? 1.3439093h : 0.2450942h);
    return (hi1 != 0u) ? a : -a;
}

inline half4 decode_nf3_h4(uint lw, uint hw) {
    return half4(
        nf3_alu_h((lw >> 0u) & 3u, (hw >> 0u) & 1u),
        nf3_alu_h((lw >> 2u) & 3u, (hw >> 1u) & 1u),
        nf3_alu_h((lw >> 4u) & 3u, (hw >> 2u) & 1u),
        nf3_alu_h((lw >> 6u) & 3u, (hw >> 3u) & 1u)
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

// 8-lane/row uint2 NF3 dot (for w13: ng=36 -> 9 exact iterations, 0% tail waste!)
inline float dot_nf3_u2_8lane(
    threadgroup const half4* x4,
    device const uint2* lo2, device const uint* hi, device const half* s,
    uint ng, uint lane8
) {
    uint g_in = lane8 >> 1, half_g = lane8 & 1u;
    float acc = 0.0f;
    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint g = g0 + g_in;
        uint2 lw = lo2[g * 2u + half_g];
        uint  hw = hi[g * 2u + half_g];
        float sc = float(s[g]);
        uint xo = g * 16u + half_g * 8u;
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
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    return acc;
}

// 8-lane/row uint2 NF2 dot (for w13: ng=36 -> 9 exact iterations!)
inline float dot_nf2_u2_8lane(
    threadgroup const half4* x4,
    device const uint2* lo2, device const half* s,
    uint ng, uint lane8
) {
    uint g_in = lane8 >> 1, half_g = lane8 & 1u;
    float acc = 0.0f;
    for (uint g0 = 0u; g0 < ng; g0 += 4u) {
        uint g = g0 + g_in;
        uint2 lw = lo2[g * 2u + half_g];
        float sc = float(s[g]);
        uint xo = g * 16u + half_g * 8u;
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
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    return acc;
}

// 8-lane/row NF3 dot (for w2: ng=18 -> 9 exact iterations!)
inline float dot_nf3_alu8_h4(
    device const half4* x4,
    device const uint* lo, device const uint* hi, device const half* s,
    uint ng, uint lane8
) {
    uint g_in = lane8 >> 2, sub = lane8 & 3u, hi_sh = (sub & 1u) * 16u;
    float acc = 0.0f;
    for (uint g0 = 0u; g0 < ng; g0 += 2u) {
        uint g = g0 + g_in;
        uint lw = lo[g0 * 4u + lane8];
        uint hw = hi[g0 * 2u + (lane8 >> 1)] >> hi_sh;
        float sc = float(s[g]);
        uint xo = g * 16u + sub * 4u;
        half4 d = decode_nf3_h4(lw, hw) * x4[xo + 0u];
        d = fma(decode_nf3_h4(lw >>  8u, hw >>  4u), x4[xo + 1u], d);
        d = fma(decode_nf3_h4(lw >> 16u, hw >>  8u), x4[xo + 2u], d);
        d = fma(decode_nf3_h4(lw >> 24u, hw >> 12u), x4[xo + 3u], d);
        acc += float((d.x + d.y) + (d.z + d.w)) * sc;
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    return acc;
}

// 8-lane/row NF2 dot (for w2: ng=18 -> 9 exact iterations!)
inline float dot_nf2_alu8_h4(
    device const half4* x4,
    device const uint* lo, device const half* s,
    uint ng, uint lane8
) {
    uint g_in = lane8 >> 2, sub = lane8 & 3u;
    float acc = 0.0f;
    for (uint g0 = 0u; g0 < ng; g0 += 2u) {
        uint g = g0 + g_in;
        uint lw = lo[g0 * 4u + lane8];
        float sc = float(s[g]);
        uint xo = g * 16u + sub * 4u;
        half4 d = decode_nf2_h4(lw) * x4[xo + 0u];
        d = fma(decode_nf2_h4(lw >>  8u), x4[xo + 1u], d);
        d = fma(decode_nf2_h4(lw >> 16u), x4[xo + 2u], d);
        d = fma(decode_nf2_h4(lw >> 24u), x4[xo + 3u], d);
        acc += float((d.x + d.y) + (d.z + d.w)) * sc;
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    return acc;
}

// Fused MoE w13 + SiTU-GLU -> writes half directly to expActBuf! Grid: (inter/16, topK, T), TG: 128
kernel void moe_w13_situ_nf3(
    device const float4* x4      [[buffer(0)]],
    device const uint*   w_lo    [[buffer(1)]],
    device const uint*   w_hi    [[buffer(2)]],
    device const half*   w_s     [[buffer(3)]],
    device const uint*   top_idx [[buffer(4)]],
    device half*         act_out [[buffer(5)]],
    constant MoeP&       p       [[buffer(6)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid  [[threadgroup_position_in_grid]]
) {
    uint t = tgid.z, k = tgid.y;
    if (k >= p.topK || t >= p.T) return;
    uint tid = sg_id * 32u + lane;
    uint k4 = p.K >> 2;
    threadgroup half4 X_sh[576];
    device const float4* xp = x4 + uint64_t(t) * k4;
    for (uint i = tid; i < k4; i += 128u) X_sh[i] = half4(xp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.inter) return;
    uint e = top_idx[uint64_t(t) * p.topK + k];
    uint ng = p.K >> 6;
    uint64_t rg = uint64_t(e) * (2u * p.inter) + r, ru = rg + p.inter;
    device const uint2* lo2 = (device const uint2*)w_lo;

    float gv = dot_nf3_u2_8lane(X_sh, lo2 + rg * ng * 2u, w_hi + rg * ng * 2u, w_s + rg * ng, ng, lane8);
    float uv = dot_nf3_u2_8lane(X_sh, lo2 + ru * ng * 2u, w_hi + ru * ng * 2u, w_s + ru * ng, ng, lane8);
    if (lane8 == 0u) {
        float situ = (p.gateCap * tanh(gv / p.gateCap)) / (1.0f + exp(-gv));
        float upc  = p.upCap * tanh(uv / p.upCap);
        act_out[(uint64_t(t) * p.topK + k) * p.inter + r] = half(situ * upc);
    }
}

kernel void moe_w13_situ_nf2(
    device const float4* x4      [[buffer(0)]],
    device const uint*   w_lo    [[buffer(1)]],
    device const half*   w_s     [[buffer(2)]],
    device const uint*   top_idx [[buffer(3)]],
    device half*         act_out [[buffer(4)]],
    constant MoeP&       p       [[buffer(5)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid  [[threadgroup_position_in_grid]]
) {
    uint t = tgid.z, k = tgid.y;
    if (k >= p.topK || t >= p.T) return;
    uint tid = sg_id * 32u + lane;
    uint k4 = p.K >> 2;
    threadgroup half4 X_sh[576];
    device const float4* xp = x4 + uint64_t(t) * k4;
    for (uint i = tid; i < k4; i += 128u) X_sh[i] = half4(xp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.inter) return;
    uint e = top_idx[uint64_t(t) * p.topK + k];
    uint ng = p.K >> 6;
    uint64_t rg = uint64_t(e) * (2u * p.inter) + r, ru = rg + p.inter;
    device const uint2* lo2 = (device const uint2*)w_lo;

    float gv = dot_nf2_u2_8lane(X_sh, lo2 + rg * ng * 2u, w_s + rg * ng, ng, lane8);
    float uv = dot_nf2_u2_8lane(X_sh, lo2 + ru * ng * 2u, w_s + ru * ng, ng, lane8);
    if (lane8 == 0u) {
        float situ = (p.gateCap * tanh(gv / p.gateCap)) / (1.0f + exp(-gv));
        float upc  = p.upCap * tanh(uv / p.upCap);
        act_out[(uint64_t(t) * p.topK + k) * p.inter + r] = half(situ * upc);
    }
}

// 13. Zero-Atomic Fused MoE w2 + Top-8 Weighted Sum (reads half4 directly!) Grid: (d/16, T), TG: 128
kernel void moe_w2_accum_nf3(
    device const half4*  act4    [[buffer(0)]],
    device const uint*   w_lo    [[buffer(1)]],
    device const uint*   w_hi    [[buffer(2)]],
    device const half*   w_s     [[buffer(3)]],
    device const uint*   top_idx [[buffer(4)]],
    device const float*  top_w   [[buffer(5)]],
    device float*        out     [[buffer(6)]],
    constant MoeP&       p       [[buffer(7)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    uint t = tgid.y;
    if (r >= p.M || t >= p.T) return;
    uint ng = p.K >> 6, k4 = p.K >> 2;
    float total = 0.0f;
    for (uint k = 0u; k < p.topK; ++k) {
        uint e = top_idx[uint64_t(t) * p.topK + k];
        float w = top_w[uint64_t(t) * p.topK + k];
        uint64_t row = uint64_t(e) * p.M + r;
        device const half4* ap = act4 + (uint64_t(t) * p.topK + k) * k4;
        float v = dot_nf3_alu8_h4(ap, w_lo + row * ng * 4u, w_hi + row * ng * 2u, w_s + row * ng, ng, lane8);
        total += w * v;
    }
    if (lane8 == 0u) out[uint64_t(t) * p.M + r] = total;
}

kernel void moe_w2_accum_nf2(
    device const half4*  act4    [[buffer(0)]],
    device const uint*   w_lo    [[buffer(1)]],
    device const half*   w_s     [[buffer(2)]],
    device const uint*   top_idx [[buffer(3)]],
    device const float*  top_w   [[buffer(4)]],
    device float*        out     [[buffer(5)]],
    constant MoeP&       p       [[buffer(6)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    uint t = tgid.y;
    if (r >= p.M || t >= p.T) return;
    uint ng = p.K >> 6, k4 = p.K >> 2;
    float total = 0.0f;
    for (uint k = 0u; k < p.topK; ++k) {
        uint e = top_idx[uint64_t(t) * p.topK + k];
        float w = top_w[uint64_t(t) * p.topK + k];
        uint64_t row = uint64_t(e) * p.M + r;
        device const half4* ap = act4 + (uint64_t(t) * p.topK + k) * k4;
        float v = dot_nf2_alu8_h4(ap, w_lo + row * ng * 4u, w_s + row * ng, ng, lane8);
        total += w * v;
    }
    if (lane8 == 0u) out[uint64_t(t) * p.M + r] = total;
}

// ----------------------------------------------------------------------------
// 14. Utility Kernels: Vector Add, Copy, Logit Softcap
// ----------------------------------------------------------------------------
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
// Host Engine Setup & Zero-Copy mmap Loader
// ============================================================================

let args = CommandLine.arguments
if args.count < 2 {
    print("Usage: flash_inkling2 <model.ink2> [--ctx 32768] [--serve | --prompt_ids 1,2,3 --max_tokens 64]")
    exit(1)
}
let modelPath = args[1]
var maxSeq = 32768
var serveMode = false
var maxTokens = 64
var promptIdsArg: [Int] = []
var profileMode = false

var ai = 2
while ai < args.count {
    switch args[ai] {
    case "--ctx":        maxSeq = Int(args[ai + 1]) ?? 32768; ai += 2
    case "--serve":      serveMode = true; ai += 1
    case "--profile":    profileMode = true; ai += 1
    case "--max_tokens": maxTokens = Int(args[ai + 1]) ?? 64; ai += 2
    case "--prompt_ids":
        promptIdsArg = args[ai + 1].split(separator: ",").compactMap { Int($0) }
        ai += 2
    default: ai += 1
    }
}

let tLoad0 = CFAbsoluteTimeGetCurrent()
let fd = open(modelPath, O_RDONLY)
guard fd >= 0 else { fatalError("Failed to open \(modelPath)") }
var st = stat(); fstat(fd, &st)
let fileSize = Int(st.st_size)
let pageSize = Int(getpagesize())
let mappedSize = ((fileSize + pageSize - 1) / pageSize) * pageSize
let rawPtr = mmap(nil, mappedSize, PROT_READ, MAP_PRIVATE, fd, 0)
guard rawPtr != MAP_FAILED, let basePtr = rawPtr else { fatalError("mmap failed") }
madvise(basePtr, mappedSize, MADV_WILLNEED)

// Parse FLIK v1 JSON header
let magic = String(decoding: Data(bytes: basePtr, count: 4), as: UTF8.self)
guard magic == "FLIK" else { fatalError("Bad magic: \(magic)") }
let jsonLen = Int(basePtr.load(fromByteOffset: 8, as: UInt32.self))
let jsonData = Data(bytes: basePtr.advanced(by: 16), count: jsonLen)
let layout = try JSONDecoder().decode(InkLayout.self, from: jsonData)
let cfg = layout.config

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
    fatalError("Metal unavailable")
}
let opts = MTLCompileOptions(); opts.mathMode = .fast
let lib = try dev.makeLibrary(source: mslSource, options: opts)
func mkP(_ n: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: n) else { fatalError("Missing kernel \(n)") }
    return try! dev.makeComputePipelineState(function: fn)
}

let pEmbNorm   = mkP("emb_q4_g64_norm")
let pNorm      = mkP("rms_norm_f32")
let pAttnRes   = mkP("block_attn_res_f32")
let pMsgPrep   = mkP("msg_gate_prep")
let pMsgDown   = mkP("msg_gate_down")
let pMsgUpMix  = mkP("msg_gate_up_mix")
let pQ4Mat     = mkP("q4_g64_asym_mat")
let pQ4Fused3  = mkP("q4_g64_fused3")
let pQ4Fused2  = mkP("q4_g64_fused2")
let pF16Mat    = mkP("f16_mat_f32")
let pSConv     = mkP("short_conv4_f32")
let pQClip     = mkP("scaled_l2_clip_f32")
let pKvWrite   = mkP("kv_norm_int8_write")
let pRelLogits = mkP("rel_logits_f32")
let pAttn      = mkP("inkling_gqa_attn")
let pRouteLog  = mkP("moe_route_logits")
let pRouteTopk = mkP("moe_route_topk")
let pMoeW13_3  = mkP("moe_w13_situ_nf3")
let pMoeW13_2  = mkP("moe_w13_situ_nf2")
let pMoeW2_3   = mkP("moe_w2_accum_nf3")
let pMoeW2_2   = mkP("moe_w2_accum_nf2")
let pAdd       = mkP("add_f32")
let pCopy      = mkP("copy_f32")
let pSoftcap   = mkP("softcap_f32")

// Zero-copy Metal buffers over mmap
let globalBuf = dev.makeBuffer(bytesNoCopy: basePtr.advanced(by: layout.global_off),
                               length: layout.global_size, options: .storageModeShared, deallocator: nil)!
var layerBufs = [MTLBuffer]()
for lm in layout.layers {
    let lb = dev.makeBuffer(bytesNoCopy: basePtr.advanced(by: lm.file_off),
                            length: lm.size, options: .storageModeShared, deallocator: nil)!
    layerBufs.append(lb)
}

// Persistent macOS 15+ Metal Residency Set
var residencySetObj: AnyObject? = nil
if #available(macOS 15.0, *) {
    let rDesc = MTLResidencySetDescriptor()
    rDesc.initialCapacity = layerBufs.count + 4
    if let rSet = try? dev.makeResidencySet(descriptor: rDesc) {
        rSet.addAllocation(globalBuf)
        for b in layerBufs { rSet.addAllocation(b) }
        rSet.commit()
        queue.addResidencySet(rSet)
        residencySetObj = rSet
        if serveMode {
            DispatchQueue.global(qos: .userInitiated).async { rSet.requestResidency() }
        } else {
            rSet.requestResidency()
        }
    }
}

// Allocate 48 Cache Layers: Group-32 INT8 KV + 4 Short-Conv States per Cache Layer
let nCacheLayers = cfg.nL + (cfg.numPasses - 1) * (cfg.coreEnd - cfg.coreStart) // 48
let swaCap = cfg.swaWin + 32 // 1056
func cacheIsFull(_ cIdx: Int) -> Bool {
    if cIdx < cfg.nL { return layout.layers[cIdx].is_full }
    let coreLen = cfg.coreEnd - cfg.coreStart
    let l = cfg.coreStart + ((cIdx - cfg.nL) % coreLen)
    return layout.layers[l].is_full
}

var kCaches = [MTLBuffer](), vCaches = [MTLBuffer]()
var kScales = [MTLBuffer](), vScales = [MTLBuffer]()
var convK = [MTLBuffer](), convV = [MTLBuffer](), convAttn = [MTLBuffer](), convMlp = [MTLBuffer]()
var totalKvBytes = 0

func mkBuf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }

for c in 0..<nCacheLayers {
    let cap = cacheIsFull(c) ? maxSeq : swaCap
    let szQ = cfg.nKv * cap * cfg.hd
    let szS = cfg.nKv * cap * 4 * 2
    totalKvBytes += (szQ + szS) * 2
    kCaches.append(mkBuf(szQ)); vCaches.append(mkBuf(szQ))
    kScales.append(mkBuf(szS)); vScales.append(mkBuf(szS))
    // 4 short-conv state buffers ([3, C] FP32)
    convK.append(mkBuf(3 * cfg.kvDim * 4))
    convV.append(mkBuf(3 * cfg.kvDim * 4))
    convAttn.append(mkBuf(3 * cfg.d * 4))
    convMlp.append(mkBuf(3 * cfg.d * 4))
}

func resetCaches() {
    for c in 0..<nCacheLayers {
        memset(convK[c].contents(), 0, convK[c].length)
        memset(convV[c].contents(), 0, convV[c].length)
        memset(convAttn[c].contents(), 0, convAttn[c].length)
        memset(convMlp[c].contents(), 0, convMlp[c].length)
    }
}
resetCaches()

// Scratch Buffers (supports chunks up to MAX_T = 16 tokens)
let MAX_T = 16
let d = cfg.d, qDim = cfg.qDim, kvDim = cfg.kvDim, inter = cfg.inter, topK = cfg.topK
let tokIdsBuf     = mkBuf(MAX_T * 4)
let xBuf          = mkBuf(MAX_T * d * 4)        // current hidden_states
let blockBuf      = mkBuf(6 * MAX_T * d * 4)    // up to 6 block_states: [slot][T][d]
let preLoopHBuf   = mkBuf(MAX_T * d * 4)
let preLoopBBuf   = mkBuf(4 * MAX_T * d * 4)
let prevLoopHBuf  = mkBuf(MAX_T * d * 4)
let prevLoopBBuf  = mkBuf(4 * MAX_T * d * 4)
let msgBuf        = mkBuf(4 * MAX_T * d * 4)    // [4, T, d]: q, k, v, mlp messages
let arOutBuf      = mkBuf(3 * MAX_T * d * 4)    // [3, T, d]: q/k/v attn_res outputs
let qhBuf         = mkBuf(MAX_T * d * 4)
let khBuf         = mkBuf(MAX_T * d * 4)
let vhBuf         = mkBuf(MAX_T * d * 4)
let mhBuf         = mkBuf(MAX_T * d * 4)
let qNormBuf      = mkBuf(MAX_T * d * 4)
let kNormBuf      = mkBuf(MAX_T * d * 4)
let vNormBuf      = mkBuf(MAX_T * d * 4)
let mNormBuf      = mkBuf(MAX_T * d * 4)
let qProjBuf      = mkBuf(MAX_T * qDim * 4)
let gateAttnBuf   = mkBuf(MAX_T * qDim * 4)
let kProjBuf      = mkBuf(MAX_T * kvDim * 4)
let vProjBuf      = mkBuf(MAX_T * kvDim * 4)
let kConvBuf      = mkBuf(MAX_T * kvDim * 4)
let vConvBuf      = mkBuf(MAX_T * kvDim * 4)
let dynWBuf       = mkBuf(MAX_T * cfg.nKv * 4 * 4)
let relStateBuf   = mkBuf(MAX_T * cfg.nH * cfg.dRel * 4)
let relLogitsBuf  = mkBuf(MAX_T * cfg.nH * cfg.relExt * 4)
let sinkBuf       = mkBuf(MAX_T * cfg.nH * 4)
let attnOutBuf    = mkBuf(MAX_T * qDim * 4)
let oProjBuf      = mkBuf(MAX_T * d * 4)
let postConvBuf   = mkBuf(MAX_T * d * 4)
let resBuf        = mkBuf(MAX_T * d * 4)
let topIdxBuf     = mkBuf(MAX_T * topK * 4)
let topWBuf       = mkBuf(MAX_T * topK * 4)
let expActBuf     = mkBuf(MAX_T * topK * inter * 4)
let mlpOutBuf     = mkBuf(MAX_T * d * 4)
let logitsBuf     = mkBuf(cfg.V_lm * 4)
let ctrlCatBuf    = mkBuf(MAX_T * 2 * d * 4)
let ctrlZBuf      = mkBuf(MAX_T * cfg.gateRank * 4)
let routeScoreBuf = mkBuf(MAX_T * cfg.nExp * 4)
let dummyBuf      = mkBuf(64)

func gOff(_ name: String) -> Int { layout.global_tensors[name]![0] }
func lOff(_ l: Int, _ name: String) -> Int { layout.layers[l].tensors[name]![0] }

let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
if !serveMode {
    print(String(repeating: "=", count: 90))
    print(String(format: "FlashInkling v1.2 (NF3+NF2 Bitplane + INT8-KV 32K) | GPU: %@", dev.name))
    print(String(format: "Target (.ink2): %.2f GB | INT8-KV (48L @ %d): %.1f MB | Zero-Copy Load: %.0f ms",
                 Double(layout.total_bytes) / 1e9, maxSeq, Double(totalKvBytes) / 1e6, loadMs))
    print(String(repeating: "=", count: 90))
}

// ============================================================================
// Encoder Helpers
// ============================================================================

func encNorm(_ enc: MTLComputeCommandEncoder, _ x: MTLBuffer, _ xOff: Int, _ wBuf: MTLBuffer, _ wOff: Int, _ out: MTLBuffer, _ outOff: Int, _ T: Int) {
    var np = NormP(d: UInt32(d), T: UInt32(T), eps: cfg.rmsEps, hasW: 1)
    enc.setComputePipelineState(pNorm)
    enc.setBuffer(x, offset: xOff, index: 0); enc.setBuffer(wBuf, offset: wOff, index: 1)
    enc.setBuffer(out, offset: outOff, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encQ4(_ enc: MTLComputeCommandEncoder, _ x: MTLBuffer, _ xOff: Int, _ wb: MTLBuffer, _ qOff: Int, _ sOff: Int, _ bOff: Int, _ out: MTLBuffer, _ M: Int, _ K: Int, _ T: Int) {
    var qp = Q4P(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(pQ4Mat)
    enc.setBuffer(x, offset: xOff, index: 0); enc.setBuffer(wb, offset: qOff, index: 1)
    enc.setBuffer(wb, offset: sOff, index: 2); enc.setBuffer(wb, offset: bOff, index: 3)
    enc.setBuffer(out, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 5)
    enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: (T + 3) / 4, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func encF16(_ enc: MTLComputeCommandEncoder, _ x: MTLBuffer, _ wb: MTLBuffer, _ wOff: Int, _ out: MTLBuffer, _ M: Int, _ K: Int, _ T: Int) {
    var qp = Q4P(M: UInt32(M), K: UInt32(K), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(pF16Mat)
    enc.setBuffer(x, offset: 0, index: 0); enc.setBuffer(wb, offset: wOff, index: 1)
    enc.setBuffer(out, offset: 0, index: 2); enc.setBytes(&qp, length: MemoryLayout<Q4P>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: T, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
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

func encAttnRes(_ enc: MTLComputeCommandEncoder, _ blocks: MTLBuffer, _ bOff: Int, _ partial: MTLBuffer, _ qBuf: MTLBuffer, _ qOff: Int, _ out: MTLBuffer, _ nBlocks: Int, _ nQ: Int, _ T: Int) {
    var arp = AttnResP(d: UInt32(d), T: UInt32(T), nBlocks: UInt32(nBlocks), nQ: UInt32(nQ), eps: cfg.rmsEps, pad: 0)
    enc.setComputePipelineState(pAttnRes)
    enc.setBuffer(blocks, offset: bOff, index: 0); enc.setBuffer(partial, offset: 0, index: 1)
    enc.setBuffer(qBuf, offset: qOff, index: 2); enc.setBuffer(out, offset: 0, index: 3)
    enc.setBytes(&arp, length: MemoryLayout<AttnResP>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encMsgGate(_ enc: MTLComputeCommandEncoder, _ h: MTLBuffer, _ hOff: Int, _ m: MTLBuffer, _ mOff: Int, _ lb: MTLBuffer, _ l: Int, _ ctrlIdx: Int, _ out: MTLBuffer, _ T: Int) {
    var gp = GateP(d: UInt32(d), rank: UInt32(cfg.gateRank), T: UInt32(T), ctrlIdx: UInt32(ctrlIdx), eps: cfg.rmsEps, pad: 0)
    enc.setComputePipelineState(pMsgPrep)
    enc.setBuffer(h, offset: hOff, index: 0); enc.setBuffer(m, offset: mOff, index: 1)
    enc.setBuffer(ctrlCatBuf, offset: 0, index: 2); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    enc.setComputePipelineState(pMsgDown)
    enc.setBuffer(ctrlCatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "ctrl_down"), index: 1)
    enc.setBuffer(ctrlZBuf, offset: 0, index: 2); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (cfg.gateRank + 3) / 4, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    enc.setComputePipelineState(pMsgUpMix)
    enc.setBuffer(h, offset: hOff, index: 0); enc.setBuffer(m, offset: mOff, index: 1)
    enc.setBuffer(ctrlZBuf, offset: 0, index: 2)
    enc.setBuffer(lb, offset: lOff(l, "ctrl_forget"), index: 3); enc.setBuffer(lb, offset: lOff(l, "ctrl_gain"), index: 4)
    enc.setBuffer(out, offset: 0, index: 5); enc.setBytes(&gp, length: MemoryLayout<GateP>.stride, index: 6)
    enc.dispatchThreadgroups(MTLSize(width: (d + 3) / 4, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func encRoute(_ enc: MTLComputeCommandEncoder, _ lb: MTLBuffer, _ l: Int, _ T: Int) {
    var rtp = RouteP(d: UInt32(d), nExp: UInt32(cfg.nExp), topK: UInt32(topK), T: UInt32(T), scale: cfg.routeScale, p0: 0, p1: 0, p2: 0)
    enc.setComputePipelineState(pRouteLog)
    enc.setBuffer(mNormBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "router_w"), index: 1)
    enc.setBuffer(routeScoreBuf, offset: 0, index: 2); enc.setBytes(&rtp, length: MemoryLayout<RouteP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (cfg.nExp + 3) / 4, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    enc.setComputePipelineState(pRouteTopk)
    enc.setBuffer(routeScoreBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "router_b"), index: 1)
    enc.setBuffer(topIdxBuf, offset: 0, index: 2); enc.setBuffer(topWBuf, offset: 0, index: 3)
    enc.setBytes(&rtp, length: MemoryLayout<RouteP>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
}

func encAttnQ4Fused(_ enc: MTLComputeCommandEncoder, _ lb: MTLBuffer, _ l: Int, _ kInBuf: MTLBuffer, _ vInBuf: MTLBuffer, _ T: Int) {
    let wrDim = cfg.nH * cfg.dRel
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
    enc.dispatchThreadgroups(MTLSize(width: (2 * qDim + wrDim + 3) / 4, height: (T + 3) / 4, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    var p2 = Q4P(M: UInt32(kvDim), K: UInt32(d), T: UInt32(T), pad: 0)
    enc.setComputePipelineState(pQ4Fused2)
    enc.setBuffer(kInBuf, offset: 0, index: 0)
    enc.setBuffer(lb, offset: lOff(l, "wk_q"), index: 1); enc.setBuffer(lb, offset: lOff(l, "wk_s"), index: 2)
    enc.setBuffer(lb, offset: lOff(l, "wk_b"), index: 3); enc.setBuffer(kProjBuf, offset: 0, index: 4)
    enc.setBuffer(vInBuf, offset: 0, index: 5)
    enc.setBuffer(lb, offset: lOff(l, "wv_q"), index: 6); enc.setBuffer(lb, offset: lOff(l, "wv_s"), index: 7)
    enc.setBuffer(lb, offset: lOff(l, "wv_b"), index: 8); enc.setBuffer(vProjBuf, offset: 0, index: 9)
    enc.setBytes(&p2, length: MemoryLayout<Q4P>.stride, index: 10)
    enc.dispatchThreadgroups(MTLSize(width: (2 * kvDim + 3) / 4, height: (T + 3) / 4, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func encSConv(_ enc: MTLComputeCommandEncoder, _ xIn: MTLBuffer, _ lb: MTLBuffer, _ swOff: Int, _ dynW: MTLBuffer, _ state: MTLBuffer, _ out: MTLBuffer, _ C: Int, _ T: Int, _ isDyn: Bool) {
    let invSc: Float = isDyn ? (1.0 / sqrt(Float(2 * cfg.kConv + 1))) : (1.0 / sqrt(Float(cfg.kConv + 1)))
    var sp = SConvP(C: UInt32(C), T: UInt32(T), kConv: UInt32(cfg.kConv), isDyn: isDyn ? 1 : 0, nH: UInt32(cfg.nKv), hd: UInt32(cfg.hd), invScale: invSc, pad: 0)
    enc.setComputePipelineState(pSConv)
    enc.setBuffer(xIn, offset: 0, index: 0); enc.setBuffer(lb, offset: swOff, index: 1)
    enc.setBuffer(dynW, offset: 0, index: 2); enc.setBuffer(state, offset: 0, index: 3)
    enc.setBuffer(out, offset: 0, index: 4); enc.setBytes(&sp, length: MemoryLayout<SConvP>.stride, index: 5)
    enc.dispatchThreadgroups(MTLSize(width: (C + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

// Execute one decoder layer visit (updates xBuf and blockBuf/nBlocks)
func encodeLayerVisit(_ enc: MTLComputeCommandEncoder, l: Int, cacheIdx: Int, hasMsg: Bool, nBlocks: inout Int, T: Int, startPos: Int) {
    let lm = layout.layers[l]
    let lb = layerBufs[l]
    let isFull = lm.is_full
    let isBoundary = (l % cfg.nLayersPerBlock) == 0
    let tdBytes = T * d * 4

    // 1. Attention Input (Block Attention Residual + optional Inter-Pass Message Gate + LayerNorm)
    if isFull {
        // Full attention layer (L5, L11, L17, L23): 3 separate queries -> qh, kh, vh
        encAttnRes(enc, blockBuf, 0, xBuf, globalBuf, gOff("ar_attn_q") + l * 3 * d * 4, arOutBuf, nBlocks, 3, T)
        if hasMsg {
            encMsgGate(enc, arOutBuf, 0 * tdBytes, msgBuf, 0 * tdBytes, lb, l, 0, qhBuf, T)
            encMsgGate(enc, arOutBuf, 1 * tdBytes, msgBuf, 1 * tdBytes, lb, l, 1, khBuf, T)
            encMsgGate(enc, arOutBuf, 2 * tdBytes, msgBuf, 2 * tdBytes, lb, l, 2, vhBuf, T)
            encNorm(enc, qhBuf, 0, lb, lOff(l, "q_norm"), qNormBuf, 0, T)
            encNorm(enc, khBuf, 0, lb, lOff(l, "k_norm"), kNormBuf, 0, T)
            encNorm(enc, vhBuf, 0, lb, lOff(l, "v_norm"), vNormBuf, 0, T)
        } else {
            encNorm(enc, arOutBuf, 0 * tdBytes, lb, lOff(l, "q_norm"), qNormBuf, 0, T)
            encNorm(enc, arOutBuf, 1 * tdBytes, lb, lOff(l, "k_norm"), kNormBuf, 0, T)
            encNorm(enc, arOutBuf, 2 * tdBytes, lb, lOff(l, "v_norm"), vNormBuf, 0, T)
        }
    } else {
        // Sliding attention layer: 1 query (none for L0)
        let attnSrcBuf: MTLBuffer
        if l == 0 {
            attnSrcBuf = xBuf
        } else {
            encAttnRes(enc, blockBuf, 0, xBuf, globalBuf, gOff("ar_attn_q") + l * 3 * d * 4, arOutBuf, nBlocks, 1, T)
            attnSrcBuf = arOutBuf
        }
        if hasMsg {
            encMsgGate(enc, attnSrcBuf, 0, msgBuf, 0 * tdBytes, lb, l, 0, qhBuf, T)
            encMsgGate(enc, attnSrcBuf, 0, msgBuf, 1 * tdBytes, lb, l, 1, khBuf, T)
            encMsgGate(enc, attnSrcBuf, 0, msgBuf, 2 * tdBytes, lb, l, 2, vhBuf, T)
            encNorm(enc, qhBuf, 0, lb, lOff(l, "q_norm"), qNormBuf, 0, T)
            encNorm(enc, khBuf, 0, lb, lOff(l, "k_norm"), kNormBuf, 0, T)
            encNorm(enc, vhBuf, 0, lb, lOff(l, "v_norm"), vNormBuf, 0, T)
        } else {
            encNorm(enc, attnSrcBuf, 0, lb, lOff(l, "q_norm"), qNormBuf, 0, T)
            // kNormBuf & vNormBuf share qNormBuf when !isFull && !hasMsg!
        }
    }

    let kInBuf = (isFull || hasMsg) ? kNormBuf : qNormBuf
    let vInBuf = (isFull || hasMsg) ? vNormBuf : qNormBuf

    // 2. Fused Q+Gate+Rel and K+V Q4 Projections + Sink
    encAttnQ4Fused(enc, lb, l, kInBuf, vInBuf, T)
    encF16(enc, qNormBuf, lb, lOff(l, "sink_w"), sinkBuf, cfg.nH, d, T)

    // 3. Q & Rel Scaled (Log-)L2 Clip + Rel Position Logits
    var qcp = QClipP(nH: UInt32(cfg.nH), dim: UInt32(cfg.hd), T: UInt32(T), startPos: UInt32(startPos),
                     thresh: cfg.qkClip, logAlpha: cfg.logAlpha, logFloor: cfg.logFloor, useLog: isFull ? 1 : 0)
    enc.setComputePipelineState(pQClip)
    enc.setBuffer(qProjBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "q_clip_s"), index: 1)
    enc.setBytes(&qcp, length: MemoryLayout<QClipP>.stride, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: cfg.hd, height: 1, depth: 1))

    var rcp = QClipP(nH: UInt32(cfg.nH), dim: UInt32(cfg.dRel), T: UInt32(T), startPos: UInt32(startPos),
                     thresh: cfg.relClip, logAlpha: cfg.logAlpha, logFloor: cfg.logFloor, useLog: isFull ? 1 : 0)
    enc.setComputePipelineState(pQClip)
    enc.setBuffer(relStateBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "rel_clip_s"), index: 1)
    enc.setBytes(&rcp, length: MemoryLayout<QClipP>.stride, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

    var rlp = RelP(nH: UInt32(cfg.nH), dRel: UInt32(cfg.dRel), relExt: UInt32(cfg.relExt), T: UInt32(T))
    enc.setComputePipelineState(pRelLogits)
    enc.setBuffer(relStateBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: lOff(l, "rel_proj"), index: 1)
    enc.setBuffer(relLogitsBuf, offset: 0, index: 2); enc.setBytes(&rlp, length: MemoryLayout<RelP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    // 4. K & V Short Convolutions (Dynamic for Full, Static for Sliding) + INT8 KV Cache Write
    if isFull {
        encF16(enc, kInBuf, lb, lOff(l, "k_sconv_wp"), dynWBuf, cfg.nKv * cfg.kConv, d, T)
        encSConv(enc, kProjBuf, lb, lOff(l, "k_sconv_w"), dynWBuf, convK[cacheIdx], kConvBuf, kvDim, T, true)
        encF16(enc, vInBuf, lb, lOff(l, "v_sconv_wp"), dynWBuf, cfg.nKv * cfg.kConv, d, T)
        encSConv(enc, vProjBuf, lb, lOff(l, "v_sconv_w"), dynWBuf, convV[cacheIdx], vConvBuf, kvDim, T, true)
    } else {
        encSConv(enc, kProjBuf, lb, lOff(l, "k_sconv_w"), dummyBuf, convK[cacheIdx], kConvBuf, kvDim, T, false)
        encSConv(enc, vProjBuf, lb, lOff(l, "v_sconv_w"), dummyBuf, convV[cacheIdx], vConvBuf, kvDim, T, false)
    }

    let kvCap = UInt32(isFull ? maxSeq : swaCap)
    let isSwa: UInt32 = isFull ? 0 : 1
    var knp = KNormP(nKv: UInt32(cfg.nKv), hd: UInt32(cfg.hd), T: UInt32(T), startPos: UInt32(startPos),
                     kvCap: kvCap, isSwa: isSwa, thresh: cfg.qkClip, eps: cfg.rmsEps)
    enc.setComputePipelineState(pKvWrite)
    enc.setBuffer(kConvBuf, offset: 0, index: 0); enc.setBuffer(vConvBuf, offset: 0, index: 1)
    enc.setBuffer(kCaches[cacheIdx], offset: 0, index: 2); enc.setBuffer(vCaches[cacheIdx], offset: 0, index: 3)
    enc.setBuffer(kScales[cacheIdx], offset: 0, index: 4); enc.setBuffer(vScales[cacheIdx], offset: 0, index: 5)
    enc.setBytes(&knp, length: MemoryLayout<KNormP>.stride, index: 6)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nKv, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: cfg.hd, height: 1, depth: 1))

    // 5. GQA Attention (INT8 KV + RelPosBias + Sink + Sigmoid Gate) + O Proj + Post-Attn SConv
    var ap = AttnP(nH: UInt32(cfg.nH), nKv: UInt32(cfg.nKv), hd: UInt32(cfg.hd), startPos: UInt32(startPos),
                   kvCap: kvCap, isSwa: isSwa, swaWin: UInt32(cfg.swaWin), relExt: UInt32(cfg.relExt),
                   T: UInt32(T), scale: 1.0 / sqrt(Float(cfg.hd)), p0: 0, p1: 0)
    enc.setComputePipelineState(pAttn)
    enc.setBuffer(qProjBuf, offset: 0, index: 0)
    enc.setBuffer(kCaches[cacheIdx], offset: 0, index: 1); enc.setBuffer(vCaches[cacheIdx], offset: 0, index: 2)
    enc.setBuffer(kScales[cacheIdx], offset: 0, index: 3); enc.setBuffer(vScales[cacheIdx], offset: 0, index: 4)
    enc.setBuffer(relLogitsBuf, offset: 0, index: 5); enc.setBuffer(sinkBuf, offset: 0, index: 6)
    enc.setBuffer(gateAttnBuf, offset: 0, index: 7); enc.setBuffer(attnOutBuf, offset: 0, index: 8)
    enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 9)
    enc.dispatchThreadgroups(MTLSize(width: cfg.nH, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

    encQ4(enc, attnOutBuf, 0, lb, lOff(l, "wo_q"), lOff(l, "wo_s"), lOff(l, "wo_b"), oProjBuf, d, qDim, T)
    encSConv(enc, oProjBuf, lb, lOff(l, "attn_sconv_w"), dummyBuf, convAttn[cacheIdx], postConvBuf, d, T, false)

    // 6. Block Boundary Update vs Residual Add
    if isBoundary {
        // Append pre-layer hidden_states (xBuf) into blockBuf[nBlocks]; fresh residual = postConvBuf!
        encCopy(enc, xBuf, 0, blockBuf, nBlocks * tdBytes, T * d)
        nBlocks += 1
        encCopy(enc, postConvBuf, 0, resBuf, 0, T * d)
    } else {
        encAdd(enc, xBuf, postConvBuf, resBuf, T * d)
    }

    // 7. MLP Input (Block Attention Residual + optional Message Gate + MLP RMSNorm)
    encAttnRes(enc, blockBuf, 0, resBuf, globalBuf, gOff("ar_mlp_q") + l * d * 4, arOutBuf, nBlocks, 1, T)
    if hasMsg {
        encMsgGate(enc, arOutBuf, 0, msgBuf, 3 * tdBytes, lb, l, 3, mhBuf, T)
        encNorm(enc, mhBuf, 0, lb, lOff(l, "mlp_norm"), mNormBuf, 0, T)
    } else {
        encNorm(enc, arOutBuf, 0, lb, lOff(l, "mlp_norm"), mNormBuf, 0, T)
    }

    // 8. Multi-TG Top-8 Router + Coalesced MoE Experts (NF3_G64 or NF2_G64) + Post-MLP SConv + Residual Add
    encRoute(enc, lb, l, T)

    var mp13 = MoeP(M: UInt32(2 * inter), K: UInt32(d), T: UInt32(T), topK: UInt32(topK), inter: UInt32(inter),
                    gateCap: cfg.gateSoftcap, upCap: cfg.upSoftcap, pad: 0)
    var mp2  = MoeP(M: UInt32(d), K: UInt32(inter), T: UInt32(T), topK: UInt32(topK), inter: UInt32(inter),
                    gateCap: cfg.gateSoftcap, upCap: cfg.upSoftcap, pad: 0)

    if lm.exp_bits == 3 {
        enc.setComputePipelineState(pMoeW13_3)
        enc.setBuffer(mNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: lOff(l, "w13_lo"), index: 1); enc.setBuffer(lb, offset: lOff(l, "w13_hi"), index: 2)
        enc.setBuffer(lb, offset: lOff(l, "w13_s"), index: 3); enc.setBuffer(topIdxBuf, offset: 0, index: 4)
        enc.setBuffer(expActBuf, offset: 0, index: 5); enc.setBytes(&mp13, length: MemoryLayout<MoeP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: topK, depth: T), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pMoeW2_3)
        enc.setBuffer(expActBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: lOff(l, "w2_lo"), index: 1); enc.setBuffer(lb, offset: lOff(l, "w2_hi"), index: 2)
        enc.setBuffer(lb, offset: lOff(l, "w2_s"), index: 3); enc.setBuffer(topIdxBuf, offset: 0, index: 4)
        enc.setBuffer(topWBuf, offset: 0, index: 5); enc.setBuffer(mlpOutBuf, offset: 0, index: 6)
        enc.setBytes(&mp2, length: MemoryLayout<MoeP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } else {
        enc.setComputePipelineState(pMoeW13_2)
        enc.setBuffer(mNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: lOff(l, "w13_lo"), index: 1); enc.setBuffer(lb, offset: lOff(l, "w13_s"), index: 2)
        enc.setBuffer(topIdxBuf, offset: 0, index: 3); enc.setBuffer(expActBuf, offset: 0, index: 4)
        enc.setBytes(&mp13, length: MemoryLayout<MoeP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: topK, depth: T), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pMoeW2_2)
        enc.setBuffer(expActBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: lOff(l, "w2_lo"), index: 1); enc.setBuffer(lb, offset: lOff(l, "w2_s"), index: 2)
        enc.setBuffer(topIdxBuf, offset: 0, index: 3); enc.setBuffer(topWBuf, offset: 0, index: 4)
        enc.setBuffer(mlpOutBuf, offset: 0, index: 5); enc.setBytes(&mp2, length: MemoryLayout<MoeP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    encSConv(enc, mlpOutBuf, lb, lOff(l, "mlp_sconv_w"), dummyBuf, convMlp[cacheIdx], postConvBuf, d, T, false)
    encAdd(enc, resBuf, postConvBuf, xBuf, T * d)
}

// ============================================================================
// Full 48-Visit Forward Pass (L0..5 -> 3x L6..17 -> L18..23 -> LM Head)
// ============================================================================
func forward(_ toks: [Int], startPos: Int, runLM: Bool) -> Double {
    let T = toks.count
    let tp = tokIdsBuf.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<T { tp[i] = UInt32(toks[i]) }
    let tdBytes = T * d * 4

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    // Embed + EmbedNorm
    var enp = NormP(d: UInt32(d), T: UInt32(T), eps: cfg.rmsEps, hasW: 1)
    enc.setComputePipelineState(pEmbNorm)
    enc.setBuffer(globalBuf, offset: gOff("emb_q"), index: 0)
    enc.setBuffer(globalBuf, offset: gOff("emb_s"), index: 1)
    enc.setBuffer(globalBuf, offset: gOff("emb_b"), index: 2)
    enc.setBuffer(globalBuf, offset: gOff("emb_norm"), index: 3)
    enc.setBuffer(tokIdsBuf, offset: 0, index: 4)
    enc.setBuffer(xBuf, offset: 0, index: 5)
    enc.setBytes(&enp, length: MemoryLayout<NormP>.stride, index: 6)
    enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    var nBlocks = 0

    // 1. Prelude: L0..5
    for l in 0..<cfg.coreStart {
        encodeLayerVisit(enc, l: l, cacheIdx: l, hasMsg: false, nBlocks: &nBlocks, T: T, startPos: startPos)
    }

    // Save pre-loop hidden_states & pre-loop block_states (nPreBlocks == 1)
    let nPreBlocks = nBlocks
    encCopy(enc, xBuf, 0, preLoopHBuf, 0, T * d)
    encCopy(enc, blockBuf, 0, preLoopBBuf, 0, nPreBlocks * T * d)

    // 2. Loop Pass 0: L6..17 (cacheIdx = 6..17, no messages)
    for l in cfg.coreStart..<cfg.coreEnd {
        encodeLayerVisit(enc, l: l, cacheIdx: l, hasMsg: false, nBlocks: &nBlocks, T: T, startPos: startPos)
    }

    // 3. Loop Passes 1..numPasses-1 (Pass 1 -> cache 24..35, Pass 2 -> cache 36..47)
    let nCore = cfg.coreEnd - cfg.coreStart
    for passIdx in 1..<cfg.numPasses {
        // previous_block_states = block_states[nPreBlocks + 1 ..< nBlocks], previous_hidden_states = xBuf
        let nPrevB = nBlocks - (nPreBlocks + 1)
        if nPrevB > 0 {
            encCopy(enc, blockBuf, (nPreBlocks + 1) * tdBytes, prevLoopBBuf, 0, nPrevB * T * d)
        }
        encCopy(enc, xBuf, 0, prevLoopHBuf, 0, T * d)
        // Reset hidden_states & block_states to pre-loop snapshot
        encCopy(enc, preLoopHBuf, 0, xBuf, 0, T * d)
        encCopy(enc, preLoopBBuf, 0, blockBuf, 0, nPreBlocks * T * d)
        nBlocks = nPreBlocks

        let cacheBase = cfg.nL + (passIdx - 1) * nCore
        for loopLayerIdx in 0..<nCore {
            let l = cfg.coreStart + loopLayerIdx
            // Cross-pass message residual: queries[loopLayerIdx, 0..3] over [prevLoopBBuf (nPrevB), prevLoopHBuf]
            encAttnRes(enc, prevLoopBBuf, 0, prevLoopHBuf,
                       globalBuf, gOff("msg_q") + loopLayerIdx * 4 * d * 4,
                       msgBuf, nPrevB, 4, T)
            encodeLayerVisit(enc, l: l, cacheIdx: cacheBase + loopLayerIdx, hasMsg: true, nBlocks: &nBlocks, T: T, startPos: startPos)
        }
    }

    // 4. Coda: L18..23 (cacheIdx = 18..23)
    for l in cfg.coreEnd..<cfg.nL {
        encodeLayerVisit(enc, l: l, cacheIdx: l, hasMsg: false, nBlocks: &nBlocks, T: T, startPos: startPos)
    }

    // 5. Final Output Attention Residual + Final Norm + LM Head + Softcap(30.0)
    if runLM {
        encAttnRes(enc, blockBuf, 0, xBuf, globalBuf, gOff("ar_out_q"), arOutBuf, nBlocks, 1, T)
        encNorm(enc, arOutBuf, (T - 1) * d * 4, globalBuf, gOff("final_norm"), qNormBuf, 0, 1)
        encQ4(enc, qNormBuf, 0, globalBuf, gOff("lm_q"), gOff("lm_s"), gOff("lm_b"), logitsBuf, cfg.V_lm, d, 1)
        var sp = SoftP(N: UInt32(cfg.V_lm), beta: cfg.finalSoftcap, p0: 0, p1: 0)
        enc.setComputePipelineState(pSoftcap)
        enc.setBuffer(logitsBuf, offset: 0, index: 0); enc.setBytes(&sp, length: MemoryLayout<SoftP>.stride, index: 1)
        enc.dispatchThreadgroups(MTLSize(width: (cfg.V_lm + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
}

func argmaxLogits() -> (Int, Float) {
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self)
    var bestI = 0, bestV = lp[0]
    for i in 1..<cfg.V_lm { if lp[i] > bestV { bestV = lp[i]; bestI = i } }
    return (bestI, bestV)
}

func sampleLogits(temp: Float, topP: Float) -> Int {
    if temp <= 1e-5 { return argmaxLogits().0 }
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self)
    var mx: Float = -1e30
    for i in 0..<cfg.V_lm { if lp[i] > mx { mx = lp[i] } }
    let invT = 1.0 / temp
    // Fast top-128 shortlist
    var top = [(Int, Float)](); top.reserveCapacity(128)
    let cutoff = mx - 12.0 * temp
    for i in 0..<cfg.V_lm {
        let v = lp[i]
        if v >= cutoff { top.append((i, exp((v - mx) * invT))) }
    }
    if top.isEmpty { return argmaxLogits().0 }
    top.sort { $0.1 > $1.1 }
    var total: Float = 0
    for item in top { total += item.1 }
    let thresh = topP * total
    var cum: Float = 0; var kept = 0
    for item in top { cum += item.1; kept += 1; if cum >= thresh { break } }
    let r = Float.random(in: 0..<cum)
    var acc: Float = 0
    for i in 0..<kept { acc += top[i].1; if acc >= r { return top[i].0 } }
    return top[0].0
}

// ============================================================================

if profileMode {
    func bench(_ reps: Int, _ fn: (MTLComputeCommandEncoder) -> Void) -> Double {
        for _ in 0..<2 {
            let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
            fn(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        }
        var sum = 0.0
        for _ in 0..<reps {
            let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
            fn(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            sum += (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
        }
        return sum / Double(reps)
    }
    // Warm up full forward once
    _ = forward([1, 2, 3, 4], startPos: 0, runLM: true)
    let fullMs = (0..<8).map { forward([100 + $0], startPos: 4 + $0, runLM: true) }.reduce(0, +) / 8.0

    let lb6 = layerBufs[6]   // NF3_G64 looped core
    let lb0 = layerBufs[0]   // NF2_G64 outer
    let T = 1
    let msAttnQ4 = bench(16) { enc in
        encAttnQ4Fused(enc, lb6, 6, qNormBuf, qNormBuf, T)
        encQ4(enc, attnOutBuf, 0, lb6, lOff(6, "wo_q"), lOff(6, "wo_s"), lOff(6, "wo_b"), oProjBuf, d, qDim, T)
    } * 48.0
    var mp13 = MoeP(M: UInt32(2 * inter), K: UInt32(d), T: 1, topK: UInt32(topK), inter: UInt32(inter), gateCap: cfg.gateSoftcap, upCap: cfg.upSoftcap, pad: 0)
    var mp2  = MoeP(M: UInt32(d), K: UInt32(inter), T: 1, topK: UInt32(topK), inter: UInt32(inter), gateCap: cfg.gateSoftcap, upCap: cfg.upSoftcap, pad: 0)
    let msW13_3 = bench(16) { enc in
        enc.setComputePipelineState(pMoeW13_3)
        enc.setBuffer(mNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb6, offset: lOff(6, "w13_lo"), index: 1); enc.setBuffer(lb6, offset: lOff(6, "w13_hi"), index: 2)
        enc.setBuffer(lb6, offset: lOff(6, "w13_s"), index: 3); enc.setBuffer(topIdxBuf, offset: 0, index: 4)
        enc.setBuffer(expActBuf, offset: 0, index: 5); enc.setBytes(&mp13, length: MemoryLayout<MoeP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } * 40.0
    let msW2_3 = bench(16) { enc in
        enc.setComputePipelineState(pMoeW2_3)
        enc.setBuffer(expActBuf, offset: 0, index: 0)
        enc.setBuffer(lb6, offset: lOff(6, "w2_lo"), index: 1); enc.setBuffer(lb6, offset: lOff(6, "w2_hi"), index: 2)
        enc.setBuffer(lb6, offset: lOff(6, "w2_s"), index: 3); enc.setBuffer(topIdxBuf, offset: 0, index: 4)
        enc.setBuffer(topWBuf, offset: 0, index: 5); enc.setBuffer(mlpOutBuf, offset: 0, index: 6)
        enc.setBytes(&mp2, length: MemoryLayout<MoeP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } * 40.0
    let msW13_2 = bench(16) { enc in
        enc.setComputePipelineState(pMoeW13_2)
        enc.setBuffer(mNormBuf, offset: 0, index: 0)
        enc.setBuffer(lb0, offset: lOff(0, "w13_lo"), index: 1); enc.setBuffer(lb0, offset: lOff(0, "w13_s"), index: 2)
        enc.setBuffer(topIdxBuf, offset: 0, index: 3); enc.setBuffer(expActBuf, offset: 0, index: 4)
        enc.setBytes(&mp13, length: MemoryLayout<MoeP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } * 8.0
    let msW2_2 = bench(16) { enc in
        enc.setComputePipelineState(pMoeW2_2)
        enc.setBuffer(expActBuf, offset: 0, index: 0)
        enc.setBuffer(lb0, offset: lOff(0, "w2_lo"), index: 1); enc.setBuffer(lb0, offset: lOff(0, "w2_s"), index: 2)
        enc.setBuffer(topIdxBuf, offset: 0, index: 3); enc.setBuffer(topWBuf, offset: 0, index: 4)
        enc.setBuffer(mlpOutBuf, offset: 0, index: 5); enc.setBytes(&mp2, length: MemoryLayout<MoeP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    } * 8.0
    let msCtrl = bench(16) { enc in
        encMsgGate(enc, arOutBuf, 0, msgBuf, 0, lb6, 6, 0, qhBuf, 1)
        encMsgGate(enc, arOutBuf, 0, msgBuf, 0, lb6, 6, 1, khBuf, 1)
        encMsgGate(enc, arOutBuf, 0, msgBuf, 0, lb6, 6, 2, vhBuf, 1)
        encMsgGate(enc, arOutBuf, 0, msgBuf, 0, lb6, 6, 3, mhBuf, 1)
    } * 24.0
    let msLM = bench(16) { enc in
        encQ4(enc, qNormBuf, 0, globalBuf, gOff("lm_q"), gOff("lm_s"), gOff("lm_b"), logitsBuf, cfg.V_lm, d, 1)
    }
    let msRoute = bench(16) { enc in encRoute(enc, lb6, 6, 1) } * 48.0
    let sumC = msAttnQ4 + msW13_3 + msW2_3 + msW13_2 + msW2_2 + msCtrl + msLM + msRoute
    print("\n=== FlashInkling v1.2 T=1 GPU Millisecond Breakdown ===")
    print(String(format: "  Full T=1 Decode          : %6.2f ms (%.1f tok/s)", fullMs, 1000.0 / fullMs))
    print(String(format: "    40x NF3 w13 (8 exp)    : %6.2f ms (%4.1f%%)", msW13_3, 100*msW13_3/fullMs))
    print(String(format: "    40x NF3 w2  (8 exp)    : %6.2f ms (%4.1f%%)", msW2_3,  100*msW2_3/fullMs))
    print(String(format: "     8x NF2 w13+w2 (8 exp) : %6.2f ms (%4.1f%%)", msW13_2+msW2_2, 100*(msW13_2+msW2_2)/fullMs))
    print(String(format: "    48x Attn Q4 (q/g/k/v/r/o): %5.2f ms (%4.1f%%)", msAttnQ4, 100*msAttnQ4/fullMs))
    print(String(format: "    24x Loop Ctrl (4x F16) : %6.2f ms (%4.1f%%)", msCtrl, 100*msCtrl/fullMs))
    print(String(format: "    48x Router (128x2304)  : %6.2f ms (%4.1f%%)", msRoute, 100*msRoute/fullMs))
    print(String(format: "     1x LM Head Q4 (200K)  : %6.2f ms (%4.1f%%)", msLM, 100*msLM/fullMs))
    print(String(format: "    Rest (Attn+Norm+AR+SConv): %5.2f ms (%4.1f%%)", max(0, fullMs - sumC), 100*max(0, fullMs - sumC)/fullMs))
    exit(0)
}

// Mode 1: Persistent Interactive Daemon (--serve)
// ============================================================================
if serveMode {
    print(String(format: "READY %.1f %d", loadMs, maxSeq))
    fflush(stdout)
    var kvPos = 0
    var temp: Float = 0.0
    var topP: Float = 0.95

    while let line = readLine() {
        let parts = line.split(separator: " ")
        guard let cmd = parts.first else { continue }
        if cmd == "QUIT" { break }
        if cmd == "RESET" {
            kvPos = 0; resetCaches()
            print("OK"); fflush(stdout); continue
        }
        if cmd == "CONFIG" {
            for kv in parts.dropFirst() {
                let pair = kv.split(separator: "=")
                if pair.count == 2 {
                    if pair[0] == "temp" { temp = Float(pair[1]) ?? 0.0 }
                    if pair[0] == "top_p" { topP = Float(pair[1]) ?? 0.95 }
                }
            }
            print("OK"); fflush(stdout); continue
        }
        if cmd == "APPEND" && parts.count >= 3 {
            let maxGen = Int(parts[1]) ?? 256
            let ids = parts.dropFirst(2).compactMap { Int($0) }
            let tPf0 = CFAbsoluteTimeGetCurrent()
            var p = 0
            while p < ids.count {
                let chunk = min(8, ids.count - p)
                let isLast = (p + chunk == ids.count)
                _ = forward(Array(ids[p..<(p + chunk)]), startPos: kvPos, runLM: isLast)
                kvPos += chunk
                p += chunk
            }
            let pfMs = (CFAbsoluteTimeGetCurrent() - tPf0) * 1000.0
            print(String(format: "PF %d %.1f", ids.count, pfMs)); fflush(stdout)

            let tDec0 = CFAbsoluteTimeGetCurrent()
            var cur = sampleLogits(temp: temp, topP: topP)
            print("TOK \(cur)"); fflush(stdout)
            var nGen = 1
            while nGen < maxGen && kvPos + 1 < maxSeq {
                _ = forward([cur], startPos: kvPos, runLM: true)
                kvPos += 1
                cur = sampleLogits(temp: temp, topP: topP)
                nGen += 1
                print("TOK \(cur)"); fflush(stdout)
            }
            let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
            print(String(format: "DONE %d %d %.1f", kvPos, nGen, decMs)); fflush(stdout)
        }
    }
    exit(0)
}

// ============================================================================
// Mode 2: Standalone Benchmark (--prompt_ids ...)
// ============================================================================
let promptIds = promptIdsArg.isEmpty ? [1, 2, 3, 4] : promptIdsArg
var pos = 0
let tPf0 = CFAbsoluteTimeGetCurrent()
while pos < promptIds.count {
    let chunk = min(8, promptIds.count - pos)
    let isLast = (pos + chunk == promptIds.count)
    _ = forward(Array(promptIds[pos..<(pos + chunk)]), startPos: pos, runLM: isLast)
    pos += chunk
}
let pfMs = (CFAbsoluteTimeGetCurrent() - tPf0) * 1000.0
print(String(format: "Prefill (%d tok): %.2fs (%.1f tok/s)", promptIds.count, pfMs / 1000.0, Double(promptIds.count) * 1000.0 / pfMs))

var gen = [Int]()
let (firstTok, firstLogit) = argmaxLogits()
gen.append(firstTok)
var cur = firstTok
var gpuSumMs = 0.0
let tDec0 = CFAbsoluteTimeGetCurrent()
for _ in 1..<maxTokens {
    let ms = forward([cur], startPos: pos, runLM: true)
    gpuSumMs += ms
    pos += 1
    let (nxt, _) = argmaxLogits()
    gen.append(nxt)
    cur = nxt
}
let decMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
let nDec = max(1, gen.count - 1)
print(String(format: "Decode  (%d tok): %.2fs = %.2f tok/s (avg GPU %.2f ms/tok) | first=%d (logit=%.2f)",
             gen.count, decMs / 1000.0, Double(nDec) * 1000.0 / decMs, gpuSumMs / Double(nDec), firstTok, firstLogit))
print("Generated IDs:", gen.map(String.init).joined(separator: ","))
