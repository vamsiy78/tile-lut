import Foundation
import Metal

// ============================================================================
// FlashTitan-320B v1.0 — Full 45-Layer GLM-5.3-Flash Native Metal Engine
//   - Zero-copy mmap globals.titan (INT4 g32 embed + lm_head, final_norm)
//   - Zero-copy mmap core/layer_00..44.core (34 KDA + 11 KPool-DSA MLA + 3 Dense + 42 Shared)
//   - Unified Global F_NOCACHE NVMe LRU Ring across all 42 MoE expert files
//   - Modes:
//       --verify_layer <L> --ref_in <H_in.bin> --ref_out <H_out.bin>
//       --prompt_ids "1,2,3" --max_new 128 [--temp 0.0] [--top_p 1.0] [--ram_slots 1150] [--ctx 8192]
//       --bench_decode 32 [--ram_slots 1150]
// ============================================================================

struct MhcP     { var T: UInt32; var D: UInt32; var sinkhornIters: UInt32; var rmsEps: Float; var hcEps: Float; var pad0: UInt32 }
struct NormP    { var T: UInt32; var d: UInt32; var eps: Float; var pad: UInt32 }
struct FwhtP    { var T: UInt32; var K: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct Q3P      { var M: UInt32; var K: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct Q2SlotP  { var M: UInt32; var K: UInt32; var sharedX: UInt32; var expertStride: UInt32; var codeOff: UInt32; var scOff: UInt32 }
struct Gemv16P  { var M: UInt32; var K: UInt32; var applySigmoid: UInt32; var pad0: UInt32 }
struct KdaConvP { var T: UInt32; var C: UInt32; var Ksz: UInt32; var pad0: UInt32 }
struct KdaGateP { var T: UInt32; var H: UInt32; var Dh: UInt32; var lowerBound: Float }
struct KdaRecP  { var T: UInt32; var H: UInt32; var Dh: UInt32; var scale: Float }
struct KdaNormP { var T: UInt32; var H: UInt32; var Dh: UInt32; var eps: Float }
struct MlaAbsP  { var T: UInt32; var H: UInt32; var dHead: UInt32; var rKV: UInt32; var maxSeq: UInt32; var nSel: UInt32; var useIdx: UInt32; var scale: Float }
struct KPoolP   { var nGroups: UInt32; var nHeads: UInt32; var hd: UInt32; var kpool: UInt32; var qScale: Float; var wScale: Float; var pad0: UInt32; var pad1: UInt32 }
struct RouterP  { var T: UInt32; var D: UInt32; var nExp: UInt32; var topK: UInt32; var scale: Float; var pad0: UInt32 }
struct Emb4P    { var tokId: UInt32; var D: UInt32; var V: UInt32; var pad0: UInt32 }
struct LnP      { var D: UInt32; var eps: Float; var pad0: UInt32; var pad1: UInt32 }

let mslEngineExtra = """
#include <metal_stdlib>
using namespace metal;

struct NormP   { uint T; uint d; float eps; uint pad; };
struct FwhtP   { uint T; uint K; uint pad0; uint pad1; };
struct Q3P     { uint M; uint K; uint pad0; uint pad1; };
struct Q2SlotP { uint M; uint K; uint sharedX; uint expertStride; uint codeOff; uint scOff; };
struct Gemv16P { uint M; uint K; uint applySigmoid; uint pad0; };
struct MlaAbsP { uint T; uint H; uint dHead; uint rKV; uint maxSeq; uint nSel; uint useIdx; float scale; };
struct Emb4P   { uint tokId; uint D; uint V; uint pad0; };
struct LnP     { uint D; float eps; uint pad0; uint pad1; };

// 1. Group-32 INT4 Embed Lookup + Broadcast into 4 mHC Streams [4, D]
kernel void embed_i4_g32_to_mhc4(
    device const uchar* embQ4 [[buffer(0)]], // [V, D/2]
    device const half*  embSc [[buffer(1)]], // [V, D/32]
    device float*       H4    [[buffer(2)]], // [4, D]
    constant Emb4P&     p     [[buffer(3)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.D) return;
    uint bIdx = c >> 1;
    uint gIdx = c >> 5;
    uchar byteVal = embQ4[uint64_t(p.tokId) * (p.D >> 1) + bIdx];
    int q = ((c & 1u) == 0u) ? int(byteVal & 0xFu) : int(byteVal >> 4u);
    float v = float(q - 8) * float(embSc[uint64_t(p.tokId) * (p.D >> 5) + gIdx]);
    H4[0u * p.D + c] = v;
    H4[1u * p.D + c] = v;
    H4[2u * p.D + c] = v;
    H4[3u * p.D + c] = v;
}

// 2. Fused HyperHead (Unweighted Mean across 4 Streams) + Final RMSNorm
kernel void hyperhead_mean_rmsnorm(
    device const float* H4    [[buffer(0)]], // [4, D]
    device const float* normW [[buffer(1)]], // [D]
    device float*       outX  [[buffer(2)]], // [D]
    constant NormP&     p     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint tid = sg_id * 32u + lane;
    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float m = 0.25f * (H4[i] + H4[p.d + i] + H4[2u * p.d + i] + H4[3u * p.d + i]);
        outX[i] = m;
        ss = fma(m, m, ss);
    }
    ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
    threadgroup float red[8];
    if (lane == 0u) red[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        invRms = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = invRms;
    for (uint i = tid; i < p.d; i += 256u) outX[i] = outX[i] * sc * normW[i];
}

// 3. Coalesced uint4 Group-32 INT4 LM Head (154,880 x 4096 -> ~3.5 ms on M4!)
inline float dot_u32_i4_8(uint w, device const float4* x4) {
    float4 q0 = float4(
        float(int( w        & 0xFu) - 8), float(int((w >>  4u) & 0xFu) - 8),
        float(int((w >>  8u) & 0xFu) - 8), float(int((w >> 12u) & 0xFu) - 8)
    );
    float4 q1 = float4(
        float(int((w >> 16u) & 0xFu) - 8), float(int((w >> 20u) & 0xFu) - 8),
        float(int((w >> 24u) & 0xFu) - 8), float(int((w >> 28u) & 0xFu) - 8)
    );
    return dot(q0, x4[0]) + dot(q1, x4[1]);
}

kernel void lm_head_i4_g32(
    device const float4* x4     [[buffer(0)]], // [D/4]
    device const uint4*  lmQ4   [[buffer(1)]], // [V, D/32] (each uint4 = 16 B = 32 INT4 weights!)
    device const half*   lmSc   [[buffer(2)]], // [V, D/32]
    device float*        logits [[buffer(3)]], // [V]
    constant Emb4P&      p      [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint v = tgid * 16u + sg_id * 4u + row_in_sg;
    if (v >= p.V) return;
    uint nGrp = p.D >> 5;
    device const uint4* qw = lmQ4 + uint64_t(v) * nGrp;
    device const half*  qs = lmSc + uint64_t(v) * nGrp;
    float acc = 0.0f;
    for (uint g = lane8; g < nGrp; g += 8u) {
        uint4 blk = qw[g];
        device const float4* xg = x4 + g * 8u;
        float s = dot_u32_i4_8(blk.x, xg + 0u) + dot_u32_i4_8(blk.y, xg + 2u)
                + dot_u32_i4_8(blk.z, xg + 4u) + dot_u32_i4_8(blk.w, xg + 6u);
        acc = fma(s, float(qs[g]), acc);
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 4u);
    if (lane8 == 0u) logits[v] = acc;
}

// 4. General Multi-TG FP16 GEMV (handles KDA f_a/f_b/g_a/g_b/b_proj & KPool Indexer projections)
kernel void gemv_f16_t1(
    device const float4* x4  [[buffer(0)]],
    device const half4*  W4  [[buffer(1)]], // [M, K/4]
    device float*        out [[buffer(2)]], // [M]
    constant Gemv16P&    p   [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint r = tgid * 4u + sg_id;
    if (r >= p.M) return;
    uint k4 = p.K >> 2;
    device const half4* wr = W4 + uint64_t(r) * k4;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) acc += dot(x4[i], float4(wr[i]));
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 8u); acc += simd_shuffle_xor(acc, 16u);
    if (lane == 0u) out[r] = (p.applySigmoid != 0u) ? (1.0f / (1.0f + exp(-acc))) : acc;
}

kernel void layernorm_128_f32(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device const float* b   [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant LnP&       p   [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float v[4];
    float sum = 0.0f;
    for (uint i = 0u; i < 4u; ++i) { v[i] = x[lane + i * 32u]; sum += v[i]; }
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u);
    sum += simd_shuffle_xor(sum, 4u); sum += simd_shuffle_xor(sum, 8u); sum += simd_shuffle_xor(sum, 16u);
    float mean = sum / float(p.D);
    float var = 0.0f;
    for (uint i = 0u; i < 4u; ++i) { float d = v[i] - mean; var = fma(d, d, var); }
    var += simd_shuffle_xor(var, 1u); var += simd_shuffle_xor(var, 2u);
    var += simd_shuffle_xor(var, 4u); var += simd_shuffle_xor(var, 8u); var += simd_shuffle_xor(var, 16u);
    float inv = rsqrt(var / float(p.D) + p.eps);
    for (uint i = 0u; i < 4u; ++i) {
        uint idx = lane + i * 32u;
        out[idx] = (v[i] - mean) * inv * w[idx] + b[idx];
    }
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
    for (uint i = tid; i < p.d; i += 256u) { float v = x[base + i]; ss = fma(v, v, ss); }
    ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
    threadgroup float red[8];
    if (lane == 0u) red[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        invRms = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = invRms;
    for (uint i = tid; i < p.d; i += 256u) out[base + i] = x[base + i] * sc * w[i];
}

kernel void fwht_b512_sign_to_h(
    device const float* x_in  [[buffer(0)]],
    device const half*  signs [[buffer(1)]],
    device half*        x_out [[buffer(2)]],
    constant FwhtP&     p     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    uint blkOff = tgid.x * 512u, base = tgid.y * p.K + blkOff;
    threadgroup float s[512];
    s[tid]        = x_in[base + tid]        * float(signs[blkOff + tid]);
    s[tid + 256u] = x_in[base + tid + 256u] * float(signs[blkOff + tid + 256u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 1u; len < 512u; len <<= 1u) {
        uint i0 = ((tid & ~(len - 1u)) << 1u) | (tid & (len - 1u));
        uint i1 = i0 + len;
        float a = s[i0], b = s[i1];
        s[i0] = a + b; s[i1] = a - b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 0.04419417382415922f;
    x_out[base + tid]        = half(s[tid]        * inv);
    x_out[base + tid + 256u] = half(s[tid + 256u] * inv);
}

kernel void q3u_t1_fp32acc(
    device const half4* x4    [[buffer(0)]],
    device const uint*  wBuf  [[buffer(1)]],
    device const half*  rowSc [[buffer(2)]],
    device float*       out   [[buffer(3)]],
    constant Q3P&       p     [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;
    uint n32 = p.K >> 5;
    device const uint* wr = wBuf + uint64_t(r) * (n32 * 3u);
    float4 accLo = 0.0f, accHi = 0.0f, xsum = 0.0f;
    for (uint b = lane8; b < n32; b += 8u) {
        uint o = b * 3u;
        uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
        device const half4* xb = x4 + b * 8u;
        float4 x0 = float4(xb[0]), x1 = float4(xb[1]), x2 = float4(xb[2]), x3 = float4(xb[3]);
        float4 x4v = float4(xb[4]), x5 = float4(xb[5]), x6 = float4(xb[6]), x7 = float4(xb[7]);
        xsum += ((x0 + x1) + (x2 + x3)) + ((x4v + x5) + (x6 + x7));
        accLo = fma(float4(as_type<uchar4>( w0        & 0x03030303u)), x0,  accLo);
        accLo = fma(float4(as_type<uchar4>((w0 >> 2u) & 0x03030303u)), x1,  accLo);
        accLo = fma(float4(as_type<uchar4>((w0 >> 4u) & 0x03030303u)), x2,  accLo);
        accLo = fma(float4(as_type<uchar4>((w0 >> 6u) & 0x03030303u)), x3,  accLo);
        accLo = fma(float4(as_type<uchar4>( w1        & 0x03030303u)), x4v, accLo);
        accLo = fma(float4(as_type<uchar4>((w1 >> 2u) & 0x03030303u)), x5,  accLo);
        accLo = fma(float4(as_type<uchar4>((w1 >> 4u) & 0x03030303u)), x6,  accLo);
        accLo = fma(float4(as_type<uchar4>((w1 >> 6u) & 0x03030303u)), x7,  accLo);
        accHi = fma(float4(as_type<uchar4>( w2        & 0x01010101u)), x0,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 1u) & 0x01010101u)), x1,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 2u) & 0x01010101u)), x2,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 3u) & 0x01010101u)), x3,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 4u) & 0x01010101u)), x4v, accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 5u) & 0x01010101u)), x5,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 6u) & 0x01010101u)), x6,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 7u) & 0x01010101u)), x7,  accHi);
    }
    float sLo = (accLo.x + accLo.y) + (accLo.z + accLo.w);
    float sHi = (accHi.x + accHi.y) + (accHi.z + accHi.w);
    float sX  = (xsum.x  + xsum.y)  + (xsum.z  + xsum.w);
    float sum = sLo + 4.0f * sHi - 3.5f * sX;
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}

inline void acc_q2_16_f32(uint w, device const half4* x, thread float4& acc, thread float4& xsum) {
    float4 x0 = float4(x[0]), x1 = float4(x[1]), x2 = float4(x[2]), x3 = float4(x[3]);
    xsum += (x0 + x1) + (x2 + x3);
    acc = fma(float4(as_type<uchar4>( w        & 0x03030303u)), x0, acc);
    acc = fma(float4(as_type<uchar4>((w >> 2u) & 0x03030303u)), x1, acc);
    acc = fma(float4(as_type<uchar4>((w >> 4u) & 0x03030303u)), x2, acc);
    acc = fma(float4(as_type<uchar4>((w >> 6u) & 0x03030303u)), x3, acc);
}

kernel void q2u_expert_slot_t1(
    device const half4*  x4          [[buffer(0)]],
    device const uchar*  expertPool  [[buffer(1)]],
    device const int*    activeSlots [[buffer(2)]],
    device float*        out         [[buffer(3)]],
    constant Q2SlotP&    p           [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;
    uint eIdx = tgid.y;
    uint slot = uint(activeSlots[eIdx]);
    device const uchar* sBase = expertPool + uint64_t(slot) * uint64_t(p.expertStride);
    uint nU4 = p.K >> 6;
    device const uint4* wr  = ((device const uint4*)(sBase + p.codeOff)) + uint64_t(r) * nU4;
    device const half*  sc  = (device const half*)(sBase + p.scOff);
    device const half4* xe4 = x4 + ((p.sharedX != 0u) ? 0u : (uint64_t(eIdx) * (p.K >> 2)));
    float4 acc = 0.0f, xsum = 0.0f;
    for (uint q = lane8; q < nU4; q += 8u) {
        uint4 v = wr[q];
        device const half4* xq = xe4 + q * 16u;
        acc_q2_16_f32(v.x, xq +  0u, acc, xsum);
        acc_q2_16_f32(v.y, xq +  4u, acc, xsum);
        acc_q2_16_f32(v.z, xq +  8u, acc, xsum);
        acc_q2_16_f32(v.w, xq + 12u, acc, xsum);
    }
    float sQ = (acc.x + acc.y) + (acc.z + acc.w);
    float sX = (xsum.x + xsum.y) + (xsum.z + xsum.w);
    float sum = fma(-1.5f, sX, sQ);
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[uint64_t(eIdx) * p.M + r] = sum * float(sc[r]);
}

kernel void mla_absorb_q_f16(
    device const float* Q   [[buffer(0)]],
    device const half*  WK  [[buffer(1)]],
    device float*       Qa  [[buffer(2)]],
    constant MlaAbsP&   p   [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint r = gid.x, h = gid.y, t = gid.z;
    if (r >= p.rKV || h >= p.H || t >= p.T) return;
    device const float* qh = Q  + (uint64_t(t) * p.H + h) * p.dHead;
    device const half*  wk = WK + uint64_t(h) * (p.dHead * p.rKV) + r;
    float acc = 0.0f;
    for (uint d = 0u; d < p.dHead; ++d) acc = fma(qh[d], float(wk[d * p.rKV]), acc);
    Qa[(uint64_t(t) * p.H + h) * p.rKV + r] = acc;
}

kernel void mla_expand_v_f16(
    device const float4* oLat4 [[buffer(0)]],
    device const half4*  WV4   [[buffer(1)]],
    device float*        O     [[buffer(2)]],
    constant MlaAbsP&    p     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint d = tgid.x * 4u + sg_id, h = tgid.y, t = tgid.z;
    if (d >= p.dHead || h >= p.H || t >= p.T) return;
    uint r4 = p.rKV >> 2;
    device const float4* ol = oLat4 + (uint64_t(t) * p.H + h) * r4;
    device const half4*  wv = WV4   + (uint64_t(h) * p.dHead + d) * r4;
    float acc = 0.0f;
    for (uint i = lane; i < r4; i += 32u) acc += dot(ol[i], float4(wv[i]));
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 8u); acc += simd_shuffle_xor(acc, 16u);
    if (lane == 0u) O[(uint64_t(t) * p.H + h) * p.dHead + d] = acc;
}

kernel void moe_add_weighted_n(
    device float*       sharedY [[buffer(0)]],
    device const float* expertY [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    constant uint2&     dn      [[buffer(3)]], // (D, nActive)
    uint d [[thread_position_in_grid]]
) {
    if (d >= dn.x) return;
    float acc = sharedY[d];
    for (uint k = 0u; k < dn.y; ++k) acc = fma(weights[k], expertY[uint64_t(k) * dn.x + d], acc);
    sharedY[d] = acc;
}
"""

// ============================================================================
// Binary Headers & Zero-Copy mmap Helpers
// ============================================================================
struct GlobalHeader: Codable {
    let vocab_size: Int
    let d: Int
    let offsets: [String: Int]
}

struct CoreHeader: Codable {
    let layer_idx: Int; let is_kda: Bool; let is_moe: Bool
    let d: Int; let moe_inter: Int; let dense_inter: Int; let n_experts: Int; let top_k: Int
    let expert_stride: Int; let swiglu_limit: Float; let routed_scale: Float
    let rms_eps: Float; let hc_eps: Float; let sinkhorn_iters: Int
    let offsets: [String: Int]
}

struct MappedTITC<H: Codable> {
    let fd: Int32
    let mapPtr: UnsafeMutableRawPointer
    let mapSize: Int
    let header: H
    let buf: MTLBuffer

    init(device: MTLDevice, path: String) {
        let f = open(path, O_RDONLY)
        precondition(f >= 0, "Cannot open \(path)")
        var st = stat(); fstat(f, &st)
        let sz = Int(st.st_size)
        let mp = mmap(nil, sz, PROT_READ, MAP_PRIVATE, f, 0)!
        precondition(mp != MAP_FAILED, "mmap failed on \(path)")
        let magic = String(decoding: UnsafeRawBufferPointer(start: mp, count: 4), as: UTF8.self)
        precondition(magic == "TITC", "Bad TITC magic in \(path): \(magic)")
        let hdrLen = Int(mp.load(fromByteOffset: 8, as: UInt32.self))
        let h = try! JSONDecoder().decode(H.self, from: Data(bytesNoCopy: mp.advanced(by: 16), count: hdrLen, deallocator: .none))
        let dStart = ((16 + hdrLen + 4095) / 4096) * 4096
        let b = device.makeBuffer(bytesNoCopy: mp.advanced(by: dStart), length: sz - dStart, options: .storageModeShared, deallocator: nil)!
        self.fd = f; self.mapPtr = mp; self.mapSize = sz; self.header = h; self.buf = b
    }
}

// ============================================================================
// Unified Global F_NOCACHE NVMe -> Metal RAM LRU Ring Cache across ALL 42 MoE Layers
// ============================================================================
final class GlobalNVMeExpertCache {
    private var fds: [Int: Int32] = [:]
    let stride: Int
    let capacity: Int
    let poolPtr: UnsafeMutableRawPointer
    let poolBuf: MTLBuffer
    private var keyToSlot: [UInt64: Int] = [:]
    private var slotToKey: [UInt64]
    private var slotStamp: [UInt64]
    private var tick: UInt64 = 0
    var totalHits: Int = 0
    var totalMisses: Int = 0
    var totalIoMs: Double = 0.0

    init(device: MTLDevice, capacity: Int, stride: Int) {
        self.stride = stride
        self.capacity = capacity
        var ptr: UnsafeMutableRawPointer? = nil
        let totalBytes = capacity * stride
        precondition(posix_memalign(&ptr, 4096, totalBytes) == 0 && ptr != nil, "posix_memalign failed for \(totalBytes) B")
        self.poolPtr = ptr!
        self.poolBuf = device.makeBuffer(bytesNoCopy: ptr!, length: totalBytes, options: .storageModeShared, deallocator: nil)!
        self.slotToKey = [UInt64](repeating: UInt64.max, count: capacity)
        self.slotStamp = [UInt64](repeating: 0, count: capacity)
    }

    deinit {
        for (_, f) in fds { close(f) }
        free(poolPtr)
    }

    func registerLayer(_ layerIdx: Int, path: String) {
        let f = open(path, O_RDONLY)
        precondition(f >= 0, "Cannot open expert file \(path)")
        _ = fcntl(f, F_NOCACHE, 1)
        _ = fcntl(f, F_RDAHEAD, 0)
        fds[layerIdx] = f
    }

    func fetchBatch(layer: Int, expertIds: [Int]) -> (slots: [Int32], misses: Int, ioMs: Double) {
        tick += 1
        let localFD = fds[layer]!
        var outSlots = [Int32](repeating: 0, count: expertIds.count)
        var jobs: [(exp: Int, slot: Int)] = []
        let keys = expertIds.map { (UInt64(layer) << 16) | UInt64($0) }
        let pinned = Set(keys)

        for (i, key) in keys.enumerated() {
            if let s = keyToSlot[key] {
                slotStamp[s] = tick
                outSlots[i] = Int32(s)
                totalHits += 1
            } else {
                var victim = -1
                var bestStamp = UInt64.max
                for s in 0..<capacity {
                    let curK = slotToKey[s]
                    if curK == UInt64.max { victim = s; break }
                    if !pinned.contains(curK) && slotStamp[s] < bestStamp {
                        bestStamp = slotStamp[s]; victim = s
                    }
                }
                precondition(victim >= 0, "Global cache capacity too small")
                if slotToKey[victim] != UInt64.max { keyToSlot.removeValue(forKey: slotToKey[victim]) }
                slotToKey[victim] = key
                slotStamp[victim] = tick
                keyToSlot[key] = victim
                outSlots[i] = Int32(victim)
                jobs.append((expertIds[i], victim))
                totalMisses += 1
            }
        }
        if jobs.isEmpty { return (outSlots, 0, 0.0) }

        let t0 = CFAbsoluteTimeGetCurrent()
        let grp = DispatchGroup()
        let q = DispatchQueue.global(qos: .userInteractive)
        let localStride = self.stride
        let localBase = self.poolPtr
        let immutableJobs = jobs
        let nWorkers = min(4, immutableJobs.count)

        for w in 0..<nWorkers {
            grp.enter()
            q.async {
                var idx = w
                while idx < immutableJobs.count {
                    let j = immutableJobs[idx]
                    let dst = localBase.advanced(by: j.slot * localStride)
                    let off = off_t(j.exp) * off_t(localStride)
                    var done = 0
                    while done < localStride {
                        let got = pread(localFD, dst.advanced(by: done), localStride - done, off + off_t(done))
                        precondition(got > 0, "pread failed on layer \(layer) expert \(j.exp)")
                        done += got
                    }
                    idx += nWorkers
                }
                grp.leave()
            }
        }
        grp.wait()
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        totalIoMs += ms
        return (outSlots, jobs.count, ms)
    }
}

// ============================================================================
// Per-Layer State Containers
// ============================================================================
final class KdaLayerState {
    let qConv: MTLBuffer; let kConv: MTLBuffer; let vConv: MTLBuffer
    let recS: MTLBuffer // [64, 128, 128] FP32 = 4 MB
    init(_ dev: MTLDevice) {
        let c3 = 8192 * 3 * 4
        qConv = dev.makeBuffer(length: c3, options: .storageModeShared)!
        kConv = dev.makeBuffer(length: c3, options: .storageModeShared)!
        vConv = dev.makeBuffer(length: c3, options: .storageModeShared)!
        recS  = dev.makeBuffer(length: 64 * 128 * 128 * 4, options: .storageModeShared)!
        reset()
    }
    func reset() {
        memset(qConv.contents(), 0, qConv.length)
        memset(kConv.contents(), 0, kConv.length)
        memset(vConv.contents(), 0, vConv.length)
        memset(recS.contents(),  0, recS.length)
    }
}

final class MlaLayerState {
    let ckvCache: MTLBuffer     // [maxCtx, 512] FP32
    let kPoolCache: MTLBuffer   // [maxCtx/4, 128] FP32
    let tailK: MTLBuffer        // [4, 128] FP32
    let tailG: MTLBuffer        // [4, 128] FP32
    init(_ dev: MTLDevice, maxCtx: Int) {
        ckvCache   = dev.makeBuffer(length: maxCtx * 512 * 4, options: .storageModeShared)!
        kPoolCache = dev.makeBuffer(length: max(1, maxCtx / 4) * 128 * 4, options: .storageModeShared)!
        tailK      = dev.makeBuffer(length: 4 * 128 * 4, options: .storageModeShared)!
        tailG      = dev.makeBuffer(length: 4 * 128 * 4, options: .storageModeShared)!
    }
}

// ============================================================================
// Main FlashTitan-320B Engine
// ============================================================================
final class FlashTitan320B {
    let dev: MTLDevice
    let queue: MTLCommandQueue
    let modelDir: String
    let maxCtx: Int
    let topP: Float
    let nLayers: Int = 45

    var globals: MappedTITC<GlobalHeader>? = nil
    var layers: [Int: MappedTITC<CoreHeader>] = [:]
    var kdaStates: [Int: KdaLayerState] = [:]
    var mlaStates: [Int: MlaLayerState] = [:]
    let expCache: GlobalNVMeExpertCache

    // Pipelines
    let pInv, pMhcP, pSink, pPost: MTLComputePipelineState
    let pConv, pFGate, pKdaRec, pKdaNorm: MTLComputePipelineState
    let pKPComp, pKPScore, pLatAttn, pRtP, pRtK, pSwiglu: MTLComputePipelineState
    let pEmb4, pHyperNorm, pLM4, pGemv16, pLn128, pNorm, pFwht512, pQ3, pQ2Slot, pAbsQ, pExpV, pAddWN: MTLComputePipelineState

    // Reusable Scratch Buffers
    let D = 4096, moeInter = 2048, denseInter = 12288, qRank = 1536, rKV = 512, mlaH = 64, mlaDh = 256, kdaC = 8192
    let hBuf, invBuf, projBuf, postBuf, combBuf, xColBuf, xnBuf, rotBuf: MTLBuffer
    let kdaQ, kdaK, kdaV, kdaQC, kdaKC, kdaVC, kdaFa, kdaFb, kdaG, kdaBeta, kdaGa, kdaGb, kdaCore, kdaNormOut: MTLBuffer
    let qrRawBuf, qrBuf, qBuf, ckvRawBuf, qaBuf, oLatBuf, aoBuf, yAttnBuf: MTLBuffer
    let idxQBuf, idxKRaw, idxWBuf, kpScoresBuf, topkIdxBuf: MTLBuffer
    let sigBuf, chBuf, topIdxBuf, topWBuf, activeSlotBuf, activeWBuf: MTLBuffer
    let shGateBuf, shUpBuf, shActBuf, yMlpBuf, expGateBuf, expUpBuf, expActBuf, rotI8Buf, expDnBuf: MTLBuffer
    var logitsBuf: MTLBuffer? = nil

    init(modelDir: String, layerList: [Int], loadGlobals: Bool, ramSlots: Int, maxCtx: Int, topP: Float) {
        self.modelDir = modelDir
        self.maxCtx = maxCtx
        self.topP = topP
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { fatalError("No Metal") }
        self.dev = d; self.queue = q

        let kSrcBase = try! String(contentsOfFile: "lut/kernels/glm5_next_kernels.metal", encoding: .utf8)
        let libBase  = try! d.makeLibrary(source: kSrcBase, options: nil)
        let libExtra = try! d.makeLibrary(source: mslEngineExtra, options: nil)
        func mkPB(_ n: String) -> MTLComputePipelineState { try! d.makeComputePipelineState(function: libBase.makeFunction(name: n)!) }
        func mkPE(_ n: String) -> MTLComputePipelineState { try! d.makeComputePipelineState(function: libExtra.makeFunction(name: n)!) }
        func mkB(_ n: Int) -> MTLBuffer { d.makeBuffer(length: max(n, 64), options: .storageModeShared)! }

        pInv = mkPB("mhc_rmsnorm_inv"); pMhcP = mkPB("mhc_proj_f16"); pSink = mkPB("mhc_sinkhorn_collapse"); pPost = mkPB("mhc_post_mix")
        pConv = mkPB("kda_causal_conv1d_silu"); pFGate = mkPB("kda_forget_gate"); pKdaRec = mkPB("kda_recurrent_sram"); pKdaNorm = mkPB("kda_rmsnorm_gated")
        pKPComp = mkPB("kpool_compress_groups"); pKPScore = mkPB("kpool_index_score")
        pLatAttn = mkPB("mla_latent_attn"); pRtP = mkPB("moe_router_proj_f16"); pRtK = mkPB("moe_router_topk8_reduce"); pSwiglu = mkPB("swiglu_clamped_mul")

        pEmb4 = mkPE("embed_i4_g32_to_mhc4"); pHyperNorm = mkPE("hyperhead_mean_rmsnorm"); pLM4 = mkPE("lm_head_i4_g32")
        pGemv16 = mkPE("gemv_f16_t1"); pLn128 = mkPE("layernorm_128_f32"); pNorm = mkPE("rmsnorm_f32")
        pFwht512 = mkPE("fwht_b512_sign_to_h"); pQ3 = mkPE("q3u_t1_fp32acc"); pQ2Slot = mkPE("q2u_expert_slot_t1")
        pAbsQ = mkPE("mla_absorb_q_f16"); pExpV = mkPE("mla_expand_v_f16"); pAddWN = mkPE("moe_add_weighted_n")

        expCache = GlobalNVMeExpertCache(device: d, capacity: ramSlots, stride: 6_307_840)

        hBuf = mkB(4 * D * 4); invBuf = mkB(64); projBuf = mkB(24 * 4); postBuf = mkB(16); combBuf = mkB(64)
        xColBuf = mkB(D * 4); xnBuf = mkB(D * 4); rotBuf = mkB(16384 * 2)

        kdaQ = mkB(kdaC * 4); kdaK = mkB(kdaC * 4); kdaV = mkB(kdaC * 4)
        kdaQC = mkB(kdaC * 4); kdaKC = mkB(kdaC * 4); kdaVC = mkB(kdaC * 4)
        kdaFa = mkB(128 * 4); kdaFb = mkB(kdaC * 4); kdaG = mkB(kdaC * 4); kdaBeta = mkB(64 * 4)
        kdaGa = mkB(128 * 4); kdaGb = mkB(kdaC * 4); kdaCore = mkB(kdaC * 4); kdaNormOut = mkB(kdaC * 4)

        qrRawBuf = mkB(qRank * 4); qrBuf = mkB(qRank * 4); qBuf = mkB(mlaH * mlaDh * 4)
        ckvRawBuf = mkB(rKV * 4); qaBuf = mkB(mlaH * rKV * 4); oLatBuf = mkB(mlaH * rKV * 4)
        aoBuf = mkB(mlaH * mlaDh * 4); yAttnBuf = mkB(D * 4)

        idxQBuf = mkB(32 * 128 * 4); idxKRaw = mkB(128 * 4); idxWBuf = mkB(32 * 4)
        kpScoresBuf = mkB(max(1, maxCtx / 4) * 4); topkIdxBuf = mkB(2052 * 4)

        sigBuf = mkB(288 * 4); chBuf = mkB(288 * 4); topIdxBuf = mkB(8 * 4); topWBuf = mkB(8 * 4)
        activeSlotBuf = mkB(8 * 4); activeWBuf = mkB(8 * 4)
        shGateBuf = mkB(denseInter * 4); shUpBuf = mkB(denseInter * 4); shActBuf = mkB(denseInter * 4); yMlpBuf = mkB(D * 4)
        expGateBuf = mkB(8 * moeInter * 4); expUpBuf = mkB(8 * moeInter * 4); expActBuf = mkB(8 * moeInter * 4)
        rotI8Buf = mkB(8 * moeInter * 2); expDnBuf = mkB(8 * D * 4)

        if loadGlobals {
            let gp = "\(modelDir)/globals.titan"
            let g = MappedTITC<GlobalHeader>(device: d, path: gp)
            globals = g
            logitsBuf = mkB(g.header.vocab_size * 4)
        }
        for l in layerList {
            let cp = String(format: "%@/core/layer_%02d.core", modelDir, l)
            let m = MappedTITC<CoreHeader>(device: d, path: cp)
            layers[l] = m
            if m.header.is_kda { kdaStates[l] = KdaLayerState(d) }
            else               { mlaStates[l] = MlaLayerState(d, maxCtx: maxCtx) }
            if m.header.is_moe {
                let ep = String(format: "%@/experts/layer_%02d.experts", modelDir, l)
                expCache.registerLayer(l, path: ep)
            }
        }
    }

    func encFwht(_ enc: MTLComputeCommandEncoder, _ cb: MTLBuffer, _ xIn: MTLBuffer, _ sOff: Int, _ xOut: MTLBuffer, _ K: Int, _ T: Int = 1) {
        var fp = FwhtP(T: UInt32(T), K: UInt32(K), pad0: 0, pad1: 0)
        enc.setComputePipelineState(pFwht512)
        enc.setBuffer(xIn, offset: 0, index: 0); enc.setBuffer(cb, offset: sOff, index: 1)
        enc.setBuffer(xOut, offset: 0, index: 2); enc.setBytes(&fp, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: K / 512, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encQ3(_ enc: MTLComputeCommandEncoder, _ cb: MTLBuffer, _ xRot: MTLBuffer, _ qOff: Int, _ scOff: Int, _ outB: MTLBuffer, _ M: Int, _ K: Int) {
        var qp = Q3P(M: UInt32(M), K: UInt32(K), pad0: 0, pad1: 0)
        enc.setComputePipelineState(pQ3)
        enc.setBuffer(xRot, offset: 0, index: 0); enc.setBuffer(cb, offset: qOff, index: 1)
        enc.setBuffer(cb, offset: scOff, index: 2); enc.setBuffer(outB, offset: 0, index: 3)
        enc.setBytes(&qp, length: MemoryLayout<Q3P>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (M + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    func encGemv16(_ enc: MTLComputeCommandEncoder, _ xIn: MTLBuffer, _ wBuf: MTLBuffer, _ wOff: Int, _ outB: MTLBuffer, _ outOff: Int, _ M: Int, _ K: Int, sigmoid: Bool = false) {
        var gp = Gemv16P(M: UInt32(M), K: UInt32(K), applySigmoid: sigmoid ? 1 : 0, pad0: 0)
        enc.setComputePipelineState(pGemv16)
        enc.setBuffer(xIn, offset: 0, index: 0); enc.setBuffer(wBuf, offset: wOff, index: 1)
        enc.setBuffer(outB, offset: outOff, index: 2); enc.setBytes(&gp, length: MemoryLayout<Gemv16P>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    func encMhcPre(_ enc: MTLComputeCommandEncoder, _ cb: MTLBuffer, _ h: CoreHeader, _ tag: String) {
        var mp = MhcP(T: 1, D: UInt32(D), sinkhornIters: UInt32(h.sinkhorn_iters), rmsEps: h.rms_eps, hcEps: h.hc_eps, pad0: 0)
        enc.setComputePipelineState(pInv)
        enc.setBuffer(hBuf, offset: 0, index: 0); enc.setBuffer(invBuf, offset: 0, index: 1); enc.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(pMhcP)
        enc.setBuffer(hBuf, offset: 0, index: 0); enc.setBuffer(cb, offset: h.offsets["hc_\(tag)_fn"]!, index: 1); enc.setBuffer(invBuf, offset: 0, index: 2)
        enc.setBuffer(projBuf, offset: 0, index: 3); enc.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(pSink)
        enc.setBuffer(hBuf, offset: 0, index: 0); enc.setBuffer(projBuf, offset: 0, index: 1)
        enc.setBuffer(cb, offset: h.offsets["hc_\(tag)_base"]!, index: 2); enc.setBuffer(cb, offset: h.offsets["hc_\(tag)_scale"]!, index: 3)
        enc.setBuffer(xColBuf, offset: 0, index: 4); enc.setBuffer(postBuf, offset: 0, index: 5); enc.setBuffer(combBuf, offset: 0, index: 6)
        enc.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encMhcPost(_ enc: MTLComputeCommandEncoder, _ h: CoreHeader, _ blockY: MTLBuffer) {
        var mp = MhcP(T: 1, D: UInt32(D), sinkhornIters: UInt32(h.sinkhorn_iters), rmsEps: h.rms_eps, hcEps: h.hc_eps, pad0: 0)
        enc.setComputePipelineState(pPost)
        enc.setBuffer(hBuf, offset: 0, index: 0); enc.setBuffer(blockY, offset: 0, index: 1)
        enc.setBuffer(postBuf, offset: 0, index: 2); enc.setBuffer(combBuf, offset: 0, index: 3)
        enc.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 4)
        enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func runLayer(_ l: Int, pos: Int) -> (gpuMs: Double, ioMs: Double, misses: Int) {
        let m = layers[l]!
        let h = m.header
        let cb = m.buf
        func off(_ k: String) -> Int { h.offsets[k]! }

        var npD = NormP(T: 1, d: UInt32(D), eps: h.rms_eps, pad: 0)
        var gpuTot = 0.0

        // ---- Attention Block (KDA or KPool-DSA Absorbed MLA) ----
        let cmdA = queue.makeCommandBuffer()!
        let encA = cmdA.makeComputeCommandEncoder()!

        encMhcPre(encA, cb, h, "attn")
        encA.setComputePipelineState(pNorm)
        encA.setBuffer(xColBuf, offset: 0, index: 0); encA.setBuffer(cb, offset: off("in_norm"), index: 1)
        encA.setBuffer(xnBuf, offset: 0, index: 2); encA.setBytes(&npD, length: MemoryLayout<NormP>.stride, index: 3)
        encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var needSparseKPool = false
        if h.is_kda {
            let st = kdaStates[l]!
            encFwht(encA, cb, xnBuf, off("s_attn_4096"), rotBuf, D)
            encQ3(encA, cb, rotBuf, off("attn_q_proj_q3"), off("attn_q_proj_sc"), kdaQ, kdaC, D)
            encQ3(encA, cb, rotBuf, off("attn_k_proj_q3"), off("attn_k_proj_sc"), kdaK, kdaC, D)
            encQ3(encA, cb, rotBuf, off("attn_v_proj_q3"), off("attn_v_proj_sc"), kdaV, kdaC, D)

            var cp = KdaConvP(T: 1, C: UInt32(kdaC), Ksz: 4, pad0: 0)
            for (inp, wKey, cSt, outB) in [(kdaQ, "attn_q_conv1d_weight", st.qConv, kdaQC),
                                           (kdaK, "attn_k_conv1d_weight", st.kConv, kdaKC),
                                           (kdaV, "attn_v_conv1d_weight", st.vConv, kdaVC)] {
                encA.setComputePipelineState(pConv)
                encA.setBuffer(inp, offset: 0, index: 0); encA.setBuffer(cb, offset: off(wKey), index: 1)
                encA.setBuffer(cSt, offset: 0, index: 2); encA.setBuffer(outB, offset: 0, index: 3)
                encA.setBytes(&cp, length: MemoryLayout<KdaConvP>.stride, index: 4)
                encA.dispatchThreads(MTLSize(width: kdaC, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            encGemv16(encA, xnBuf, cb, off("attn_f_a_proj_weight"), kdaFa, 0, 128, D)
            encGemv16(encA, kdaFa, cb, off("attn_f_b_proj_weight"), kdaFb, 0, kdaC, 128)
            var gp = KdaGateP(T: 1, H: 64, Dh: 128, lowerBound: -5.0)
            encA.setComputePipelineState(pFGate)
            encA.setBuffer(kdaFb, offset: 0, index: 0); encA.setBuffer(cb, offset: off("attn_dt_bias"), index: 1)
            encA.setBuffer(cb, offset: off("attn_A_log"), index: 2); encA.setBuffer(kdaG, offset: 0, index: 3)
            encA.setBytes(&gp, length: MemoryLayout<KdaGateP>.stride, index: 4)
            encA.dispatchThreads(MTLSize(width: kdaC, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            encGemv16(encA, xnBuf, cb, off("attn_b_proj_weight"), kdaBeta, 0, 64, D, sigmoid: true)

            var rp = KdaRecP(T: 1, H: 64, Dh: 128, scale: 1.0 / sqrt(128.0))
            encA.setComputePipelineState(pKdaRec)
            encA.setBuffer(kdaQC, offset: 0, index: 0); encA.setBuffer(kdaKC, offset: 0, index: 1); encA.setBuffer(kdaVC, offset: 0, index: 2)
            encA.setBuffer(kdaG, offset: 0, index: 3); encA.setBuffer(kdaBeta, offset: 0, index: 4)
            encA.setBuffer(st.recS, offset: 0, index: 5); encA.setBuffer(kdaCore, offset: 0, index: 6)
            encA.setBytes(&rp, length: MemoryLayout<KdaRecP>.stride, index: 7)
            encA.dispatchThreadgroups(MTLSize(width: 4, height: 64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            encGemv16(encA, xnBuf, cb, off("attn_g_a_proj_weight"), kdaGa, 0, 128, D)
            encGemv16(encA, kdaGa, cb, off("attn_g_b_proj_weight"), kdaGb, 0, kdaC, 128)
            var knp = KdaNormP(T: 1, H: 64, Dh: 128, eps: h.rms_eps)
            encA.setComputePipelineState(pKdaNorm)
            encA.setBuffer(kdaCore, offset: 0, index: 0); encA.setBuffer(kdaGb, offset: 0, index: 1)
            encA.setBuffer(cb, offset: off("attn_o_norm_weight"), index: 2); encA.setBuffer(kdaNormOut, offset: 0, index: 3)
            encA.setBytes(&knp, length: MemoryLayout<KdaNormP>.stride, index: 4)
            encA.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            encFwht(encA, cb, kdaNormOut, off("s_attn_8192"), rotBuf, kdaC)
            encQ3(encA, cb, rotBuf, off("attn_o_proj_q3"), off("attn_o_proj_sc"), yAttnBuf, D, kdaC)
            encMhcPost(encA, h, yAttnBuf)
        } else {
            let st = mlaStates[l]!
            var npQ = NormP(T: 1, d: UInt32(qRank), eps: h.rms_eps, pad: 0)
            var npK = NormP(T: 1, d: UInt32(rKV), eps: h.rms_eps, pad: 0)

            encFwht(encA, cb, xnBuf, off("s_mla_4096"), rotBuf, D)
            encQ3(encA, cb, rotBuf, off("mla_q_a_proj_q3"),  off("mla_q_a_proj_sc"),  qrRawBuf,  qRank, D)
            encQ3(encA, cb, rotBuf, off("mla_kv_a_proj_q3"), off("mla_kv_a_proj_sc"), ckvRawBuf, rKV,   D)

            encA.setComputePipelineState(pNorm)
            encA.setBuffer(qrRawBuf, offset: 0, index: 0); encA.setBuffer(cb, offset: off("mla_q_a_norm"), index: 1)
            encA.setBuffer(qrBuf, offset: 0, index: 2); encA.setBytes(&npQ, length: MemoryLayout<NormP>.stride, index: 3)
            encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            encA.setBuffer(ckvRawBuf, offset: 0, index: 0); encA.setBuffer(cb, offset: off("mla_kv_a_norm"), index: 1)
            encA.setBuffer(st.ckvCache, offset: pos * rKV * 4, index: 2); encA.setBytes(&npK, length: MemoryLayout<NormP>.stride, index: 3)
            encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            encFwht(encA, cb, qrBuf, off("s_mla_1536"), rotBuf, qRank)
            encQ3(encA, cb, rotBuf, off("mla_q_b_proj_q3"), off("mla_q_b_proj_sc"), qBuf, mlaH * mlaDh, qRank)

            var mlaP = MlaAbsP(T: 1, H: UInt32(mlaH), dHead: UInt32(mlaDh), rKV: UInt32(rKV),
                               maxSeq: UInt32(pos + 1), nSel: UInt32(pos + 1), useIdx: 0, scale: 1.0 / sqrt(Float(mlaDh)))
            encA.setComputePipelineState(pAbsQ)
            encA.setBuffer(qBuf, offset: 0, index: 0); encA.setBuffer(cb, offset: off("mla_WK_f16"), index: 1); encA.setBuffer(qaBuf, offset: 0, index: 2)
            encA.setBytes(&mlaP, length: MemoryLayout<MlaAbsP>.stride, index: 3)
            encA.dispatchThreads(MTLSize(width: rKV, height: mlaH, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            // Incremental KPool-4 cache update (always maintains compressed groups so ctx > 2048 switches seamlessly!)
            let tailSlot = pos & 3
            encGemv16(encA, xnBuf, cb, off("idx_wk_weight"), idxKRaw, 0, 128, D)
            var lnp = LnP(D: 128, eps: 1e-6, pad0: 0, pad1: 0)
            encA.setComputePipelineState(pLn128)
            encA.setBuffer(idxKRaw, offset: 0, index: 0); encA.setBuffer(cb, offset: off("idx_k_norm_weight"), index: 1)
            encA.setBuffer(cb, offset: off("idx_k_norm_bias"), index: 2); encA.setBuffer(st.tailK, offset: tailSlot * 128 * 4, index: 3)
            encA.setBytes(&lnp, length: MemoryLayout<LnP>.stride, index: 4)
            encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encGemv16(encA, xnBuf, cb, off("idx_index_kpool_compress_gate"), st.tailG, tailSlot * 128 * 4, 128, D)

            if tailSlot == 3 {
                let gIdx = pos >> 2
                var kpp1 = KPoolP(nGroups: 1, nHeads: 32, hd: 128, kpool: 4, qScale: 1.0/sqrt(128.0), wScale: 1.0/sqrt(32.0), pad0: 0, pad1: 0)
                encA.setComputePipelineState(pKPComp)
                encA.setBuffer(st.tailK, offset: 0, index: 0); encA.setBuffer(st.tailG, offset: 0, index: 1)
                encA.setBuffer(cb, offset: off("idx_index_kpool_compress_ape"), index: 2)
                encA.setBuffer(st.kPoolCache, offset: gIdx * 128 * 4, index: 3)
                encA.setBytes(&kpp1, length: MemoryLayout<KPoolP>.stride, index: 4)
                encA.dispatchThreads(MTLSize(width: 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }

            if pos < 2048 {
                encA.setComputePipelineState(pLatAttn)
                encA.setBuffer(qaBuf, offset: 0, index: 0); encA.setBuffer(st.ckvCache, offset: 0, index: 1)
                encA.setBuffer(topkIdxBuf, offset: 0, index: 2); encA.setBuffer(oLatBuf, offset: 0, index: 3)
                encA.setBytes(&mlaP, length: MemoryLayout<MlaAbsP>.stride, index: 4)
                encA.dispatchThreadgroups(MTLSize(width: mlaH, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                encA.setComputePipelineState(pExpV)
                encA.setBuffer(oLatBuf, offset: 0, index: 0); encA.setBuffer(cb, offset: off("mla_WV_f16"), index: 1); encA.setBuffer(aoBuf, offset: 0, index: 2)
                encA.setBytes(&mlaP, length: MemoryLayout<MlaAbsP>.stride, index: 3)
                encA.dispatchThreadgroups(MTLSize(width: mlaDh / 4, height: mlaH, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                encFwht(encA, cb, aoBuf, off("s_mla_16384"), rotBuf, mlaH * mlaDh)
                encQ3(encA, cb, rotBuf, off("mla_o_proj_q3"), off("mla_o_proj_sc"), yAttnBuf, D, mlaH * mlaDh)
                encMhcPost(encA, h, yAttnBuf)
            } else {
                needSparseKPool = true
                let completeG = (pos + 1) >> 2
                encGemv16(encA, qrBuf, cb, off("idx_wq_b_weight"), idxQBuf, 0, 4096, qRank)
                encGemv16(encA, xnBuf, cb, off("idx_weights_proj_weight"), idxWBuf, 0, 32, D)
                var kpp = KPoolP(nGroups: UInt32(completeG), nHeads: 32, hd: 128, kpool: 4, qScale: 1.0/sqrt(128.0), wScale: 1.0/sqrt(32.0), pad0: 0, pad1: 0)
                encA.setComputePipelineState(pKPScore)
                encA.setBuffer(idxQBuf, offset: 0, index: 0); encA.setBuffer(idxWBuf, offset: 0, index: 1)
                encA.setBuffer(st.kPoolCache, offset: 0, index: 2); encA.setBuffer(kpScoresBuf, offset: 0, index: 3)
                encA.setBytes(&kpp, length: MemoryLayout<KPoolP>.stride, index: 4)
                encA.dispatchThreadgroups(MTLSize(width: completeG, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }

        // If sparse KPool needed (ctx > 2048), flush score, select top-512 groups + tail on CPU, then finish MLA!
        if needSparseKPool {
            encA.endEncoding(); cmdA.commit(); cmdA.waitUntilCompleted()
            gpuTot += (cmdA.gpuEndTime - cmdA.gpuStartTime) * 1000.0

            let completeG = (pos + 1) >> 2
            let scP = kpScoresBuf.contents().assumingMemoryBound(to: Float.self)
            var pairs = (0..<completeG).map { ($0, scP[$0]) }
            pairs.sort { $0.1 > $1.1 }
            let idxP = topkIdxBuf.contents().assumingMemoryBound(to: Int32.self)
            var nSel = 0
            for k in 0..<512 {
                let g = pairs[k].0
                idxP[nSel] = Int32(g * 4); idxP[nSel + 1] = Int32(g * 4 + 1)
                idxP[nSel + 2] = Int32(g * 4 + 2); idxP[nSel + 3] = Int32(g * 4 + 3)
                nSel += 4
            }
            for tTail in (completeG * 4)...pos { idxP[nSel] = Int32(tTail); nSel += 1 }

            let st = mlaStates[l]!
            var mlaP = MlaAbsP(T: 1, H: UInt32(mlaH), dHead: UInt32(mlaDh), rKV: UInt32(rKV),
                               maxSeq: UInt32(pos + 1), nSel: UInt32(nSel), useIdx: 1, scale: 1.0 / sqrt(Float(mlaDh)))
            let cmdM = queue.makeCommandBuffer()!; let encM = cmdM.makeComputeCommandEncoder()!
            encM.setComputePipelineState(pLatAttn)
            encM.setBuffer(qaBuf, offset: 0, index: 0); encM.setBuffer(st.ckvCache, offset: 0, index: 1)
            encM.setBuffer(topkIdxBuf, offset: 0, index: 2); encM.setBuffer(oLatBuf, offset: 0, index: 3)
            encM.setBytes(&mlaP, length: MemoryLayout<MlaAbsP>.stride, index: 4)
            encM.dispatchThreadgroups(MTLSize(width: mlaH, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encM.setComputePipelineState(pExpV)
            encM.setBuffer(oLatBuf, offset: 0, index: 0); encM.setBuffer(cb, offset: off("mla_WV_f16"), index: 1); encM.setBuffer(aoBuf, offset: 0, index: 2)
            encM.setBytes(&mlaP, length: MemoryLayout<MlaAbsP>.stride, index: 3)
            encM.dispatchThreadgroups(MTLSize(width: mlaDh / 4, height: mlaH, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encFwht(encM, cb, aoBuf, off("s_mla_16384"), rotBuf, mlaH * mlaDh)
            encQ3(encM, cb, rotBuf, off("mla_o_proj_q3"), off("mla_o_proj_sc"), yAttnBuf, D, mlaH * mlaDh)
            encMhcPost(encM, h, yAttnBuf)
            encM.endEncoding(); cmdM.commit(); cmdM.waitUntilCompleted()
            gpuTot += (cmdM.gpuEndTime - cmdM.gpuStartTime) * 1000.0
        }

        // ---- FFN / MoE Block ----
        let cmdF: MTLCommandBuffer
        let encF: MTLComputeCommandEncoder
        if !needSparseKPool {
            cmdF = cmdA; encF = encA
        } else {
            cmdF = queue.makeCommandBuffer()!; encF = cmdF.makeComputeCommandEncoder()!
        }

        encMhcPre(encF, cb, h, "ffn")
        encF.setComputePipelineState(pNorm)
        encF.setBuffer(xColBuf, offset: 0, index: 0); encF.setBuffer(cb, offset: off("post_norm"), index: 1)
        encF.setBuffer(xnBuf, offset: 0, index: 2); encF.setBytes(&npD, length: MemoryLayout<NormP>.stride, index: 3)
        encF.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encFwht(encF, cb, xnBuf, off("s_mlp_4096"), rotBuf, D)
        var lim = h.swiglu_limit

        if !h.is_moe {
            encQ3(encF, cb, rotBuf, off("dense_gate_proj_q3"), off("dense_gate_proj_sc"), shGateBuf, denseInter, D)
            encQ3(encF, cb, rotBuf, off("dense_up_proj_q3"),   off("dense_up_proj_sc"),   shUpBuf,   denseInter, D)
            var nD = UInt32(denseInter)
            encF.setComputePipelineState(pSwiglu)
            encF.setBuffer(shGateBuf, offset: 0, index: 0); encF.setBuffer(shUpBuf, offset: 0, index: 1); encF.setBuffer(shActBuf, offset: 0, index: 2)
            encF.setBytes(&lim, length: 4, index: 3); encF.setBytes(&nD, length: 4, index: 4)
            encF.dispatchThreads(MTLSize(width: denseInter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encFwht(encF, cb, shActBuf, off("s_mlp_12288"), rotBuf, denseInter)
            encQ3(encF, cb, rotBuf, off("dense_down_proj_q3"), off("dense_down_proj_sc"), yMlpBuf, D, denseInter)
            encMhcPost(encF, h, yMlpBuf)
            encF.endEncoding(); cmdF.commit(); cmdF.waitUntilCompleted()
            gpuTot += (cmdF.gpuEndTime - cmdF.gpuStartTime) * 1000.0
            return (gpuTot, 0.0, 0)
        } else {
            var rtp = RouterP(T: 1, D: UInt32(D), nExp: 288, topK: 8, scale: h.routed_scale, pad0: 0)
            encF.setComputePipelineState(pRtP)
            encF.setBuffer(xnBuf, offset: 0, index: 0); encF.setBuffer(cb, offset: off("router_W_f16"), index: 1)
            encF.setBuffer(cb, offset: off("router_bias"), index: 2); encF.setBuffer(sigBuf, offset: 0, index: 3); encF.setBuffer(chBuf, offset: 0, index: 4)
            encF.setBytes(&rtp, length: MemoryLayout<RouterP>.stride, index: 5)
            encF.dispatchThreadgroups(MTLSize(width: 72, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encF.setComputePipelineState(pRtK)
            encF.setBuffer(sigBuf, offset: 0, index: 0); encF.setBuffer(chBuf, offset: 0, index: 1)
            encF.setBuffer(topIdxBuf, offset: 0, index: 2); encF.setBuffer(topWBuf, offset: 0, index: 3)
            encF.setBytes(&rtp, length: MemoryLayout<RouterP>.stride, index: 4)
            encF.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            encQ3(encF, cb, rotBuf, off("shared_gate_proj_q3"), off("shared_gate_proj_sc"), shGateBuf, moeInter, D)
            encQ3(encF, cb, rotBuf, off("shared_up_proj_q3"),   off("shared_up_proj_sc"),   shUpBuf,   moeInter, D)
            var nSh = UInt32(moeInter)
            encF.setComputePipelineState(pSwiglu)
            encF.setBuffer(shGateBuf, offset: 0, index: 0); encF.setBuffer(shUpBuf, offset: 0, index: 1); encF.setBuffer(shActBuf, offset: 0, index: 2)
            encF.setBytes(&lim, length: 4, index: 3); encF.setBytes(&nSh, length: 4, index: 4)
            encF.dispatchThreads(MTLSize(width: moeInter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encFwht(encF, cb, shActBuf, off("s_mlp_2048"), rotI8Buf, moeInter)
            encQ3(encF, cb, rotI8Buf, off("shared_down_proj_q3"), off("shared_down_proj_sc"), yMlpBuf, D, moeInter)

            encF.endEncoding(); cmdF.commit(); cmdF.waitUntilCompleted()
            gpuTot += (cmdF.gpuEndTime - cmdF.gpuStartTime) * 1000.0

            // Optional dynamic top-P expert pruning (topP == 1.0 keeps all exact 8 experts)
            let idxP = topIdxBuf.contents().assumingMemoryBound(to: Int32.self)
            let wP   = topWBuf.contents().assumingMemoryBound(to: Float.self)
            var activeExp = [Int]()
            var activeW   = [Float]()
            if topP >= 0.999 {
                for k in 0..<8 { activeExp.append(Int(idxP[k])); activeW.append(wP[k]) }
            } else {
                var pairs = (0..<8).map { (Int(idxP[$0]), wP[$0]) }
                pairs.sort { $0.1 > $1.1 }
                var cum: Float = 0
                let thresh = h.routed_scale * topP
                for (e, w) in pairs {
                    activeExp.append(e); activeW.append(w); cum += w
                    if activeExp.count >= 4 && cum >= thresh { break }
                }
                let renorm = h.routed_scale / max(cum, 1e-6)
                for i in 0..<activeW.count { activeW[i] *= renorm }
            }
            let nAct = activeExp.count
            let (slots, misses, ioMs) = expCache.fetchBatch(layer: l, expertIds: activeExp)
            let slP = activeSlotBuf.contents().assumingMemoryBound(to: Int32.self)
            let awP = activeWBuf.contents().assumingMemoryBound(to: Float.self)
            for k in 0..<nAct { slP[k] = slots[k]; awP[k] = activeW[k] }

            // Phase B: Batched active routed experts + weighted sum + FFN mHC post-mix
            let cmdB = queue.makeCommandBuffer()!; let encB = cmdB.makeComputeCommandEncoder()!
            var pGate = Q2SlotP(M: UInt32(moeInter), K: UInt32(D), sharedX: 1, expertStride: UInt32(h.expert_stride), codeOff: 0,       scOff: 6291456)
            var pUp   = Q2SlotP(M: UInt32(moeInter), K: UInt32(D), sharedX: 1, expertStride: UInt32(h.expert_stride), codeOff: 2097152, scOff: 6295552)
            var pDown = Q2SlotP(M: UInt32(D), K: UInt32(moeInter), sharedX: 0, expertStride: UInt32(h.expert_stride), codeOff: 4194304, scOff: 6299648)

            encB.setComputePipelineState(pQ2Slot)
            encB.setBuffer(rotBuf, offset: 0, index: 0); encB.setBuffer(expCache.poolBuf, offset: 0, index: 1)
            encB.setBuffer(activeSlotBuf, offset: 0, index: 2); encB.setBuffer(expGateBuf, offset: 0, index: 3)
            encB.setBytes(&pGate, length: MemoryLayout<Q2SlotP>.stride, index: 4)
            encB.dispatchThreadgroups(MTLSize(width: (moeInter + 15) / 16, height: nAct, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            encB.setBuffer(expUpBuf, offset: 0, index: 3); encB.setBytes(&pUp, length: MemoryLayout<Q2SlotP>.stride, index: 4)
            encB.dispatchThreadgroups(MTLSize(width: (moeInter + 15) / 16, height: nAct, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            var nActInter = UInt32(nAct * moeInter)
            encB.setComputePipelineState(pSwiglu)
            encB.setBuffer(expGateBuf, offset: 0, index: 0); encB.setBuffer(expUpBuf, offset: 0, index: 1); encB.setBuffer(expActBuf, offset: 0, index: 2)
            encB.setBytes(&lim, length: 4, index: 3); encB.setBytes(&nActInter, length: 4, index: 4)
            encB.dispatchThreads(MTLSize(width: nAct * moeInter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            encFwht(encB, cb, expActBuf, off("s_mlp_2048"), rotI8Buf, moeInter, nAct)

            encB.setComputePipelineState(pQ2Slot)
            encB.setBuffer(rotI8Buf, offset: 0, index: 0); encB.setBuffer(expCache.poolBuf, offset: 0, index: 1)
            encB.setBuffer(activeSlotBuf, offset: 0, index: 2); encB.setBuffer(expDnBuf, offset: 0, index: 3)
            encB.setBytes(&pDown, length: MemoryLayout<Q2SlotP>.stride, index: 4)
            encB.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: nAct, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            var dn = SIMD2<UInt32>(UInt32(D), UInt32(nAct))
            encB.setComputePipelineState(pAddWN)
            encB.setBuffer(yMlpBuf, offset: 0, index: 0); encB.setBuffer(expDnBuf, offset: 0, index: 1)
            encB.setBuffer(activeWBuf, offset: 0, index: 2); encB.setBytes(&dn, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 3)
            encB.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            encMhcPost(encB, h, yMlpBuf)
            encB.endEncoding(); cmdB.commit(); cmdB.waitUntilCompleted()
            gpuTot += (cmdB.gpuEndTime - cmdB.gpuStartTime) * 1000.0
            return (gpuTot, ioMs, misses)
        }
    }

    func forwardToken(_ tokId: UInt32, pos: Int, runLM: Bool) -> (gpuMs: Double, ioMs: Double, misses: Int) {
        let g = globals!
        var ep = Emb4P(tokId: tokId, D: UInt32(D), V: UInt32(g.header.vocab_size), pad0: 0)
        let cmdE = queue.makeCommandBuffer()!; let encE = cmdE.makeComputeCommandEncoder()!
        encE.setComputePipelineState(pEmb4)
        encE.setBuffer(g.buf, offset: g.header.offsets["embed_q4"]!, index: 0)
        encE.setBuffer(g.buf, offset: g.header.offsets["embed_sc"]!, index: 1)
        encE.setBuffer(hBuf, offset: 0, index: 2); encE.setBytes(&ep, length: MemoryLayout<Emb4P>.stride, index: 3)
        encE.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encE.endEncoding(); cmdE.commit(); cmdE.waitUntilCompleted()
        var gpuTot = (cmdE.gpuEndTime - cmdE.gpuStartTime) * 1000.0
        var ioTot = 0.0, missTot = 0

        for l in 0..<nLayers {
            let r = runLayer(l, pos: pos)
            gpuTot += r.gpuMs; ioTot += r.ioMs; missTot += r.misses
        }

        if runLM {
            let cmdL = queue.makeCommandBuffer()!; let encL = cmdL.makeComputeCommandEncoder()!
            var np = NormP(T: 1, d: UInt32(D), eps: 1e-5, pad: 0)
            encL.setComputePipelineState(pHyperNorm)
            encL.setBuffer(hBuf, offset: 0, index: 0); encL.setBuffer(g.buf, offset: g.header.offsets["final_norm"]!, index: 1)
            encL.setBuffer(xnBuf, offset: 0, index: 2); encL.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
            encL.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            encL.setComputePipelineState(pLM4)
            encL.setBuffer(xnBuf, offset: 0, index: 0)
            encL.setBuffer(g.buf, offset: g.header.offsets["lm_q4"]!, index: 1)
            encL.setBuffer(g.buf, offset: g.header.offsets["lm_sc"]!, index: 2)
            encL.setBuffer(logitsBuf!, offset: 0, index: 3)
            encL.setBytes(&ep, length: MemoryLayout<Emb4P>.stride, index: 4)
            encL.dispatchThreadgroups(MTLSize(width: (g.header.vocab_size + 15) / 16, height: 1, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encL.endEncoding(); cmdL.commit(); cmdL.waitUntilCompleted()
            gpuTot += (cmdL.gpuEndTime - cmdL.gpuStartTime) * 1000.0
        }
        return (gpuTot, ioTot, missTot)
    }

    func sampleNext(temp: Float) -> UInt32 {
        let V = globals!.header.vocab_size
        let p = logitsBuf!.contents().assumingMemoryBound(to: Float.self)
        if temp <= 1e-5 {
            var bestI = 0; var bestV = p[0]
            for i in 1..<V { if p[i] > bestV { bestV = p[i]; bestI = i } }
            return UInt32(bestI)
        }
        // Top-40 temperature sampling
        var top = [(Int, Float)](repeating: (-1, -1e30), count: 40)
        for i in 0..<V {
            let v = p[i]
            if v > top[39].1 {
                top[39] = (i, v)
                var j = 39
                while j > 0 && top[j].1 > top[j - 1].1 { top.swapAt(j, j - 1); j -= 1 }
            }
        }
        let mx = top[0].1
        var probs = [Float](repeating: 0, count: 40)
        var s: Float = 0
        for i in 0..<40 { let e = exp((top[i].1 - mx) / temp); probs[i] = e; s += e }
        let r = Float.random(in: 0..<s)
        var acc: Float = 0
        for i in 0..<40 { acc += probs[i]; if acc >= r { return UInt32(top[i].0) } }
        return UInt32(top[0].0)
    }
}

// ============================================================================
// CLI Entry Point
// ============================================================================
let args = CommandLine.arguments
if args.count < 2 {
    fputs("Usage: flash_titan_320b <model_dir> [--verify_layer L --ref_in H_in.bin --ref_out H_out.bin] [--prompt_ids \"1,2\"] [--max_new 128] [--temp 0.0] [--top_p 1.0] [--ram_slots 1150] [--ctx 8192] [--stream_ids]\n", stderr)
    exit(1)
}
let modelDir = args[1]
var verifyLayer = -1, refIn = "", refOut = ""
var promptIds = [UInt32](), maxNew = 64, ramSlots = 1150, maxCtx = 8192
var temp: Float = 0.0, topP: Float = 1.0, streamIds = false

var ai = 2
while ai < args.count {
    switch args[ai] {
    case "--verify_layer": verifyLayer = Int(args[ai + 1])!; ai += 2
    case "--ref_in":       refIn = args[ai + 1]; ai += 2
    case "--ref_out":      refOut = args[ai + 1]; ai += 2
    case "--prompt_ids":   promptIds = args[ai + 1].split(separator: ",").compactMap { UInt32($0.trimmingCharacters(in: .whitespaces)) }; ai += 2
    case "--max_new":      maxNew = Int(args[ai + 1])!; ai += 2
    case "--temp":         temp = Float(args[ai + 1])!; ai += 2
    case "--top_p":        topP = Float(args[ai + 1])!; ai += 2
    case "--ram_slots":    ramSlots = Int(args[ai + 1])!; ai += 2
    case "--ctx":          maxCtx = Int(args[ai + 1])!; ai += 2
    case "--stream_ids":   streamIds = true; ai += 1
    default: ai += 1
    }
}

if verifyLayer >= 0 {
    let eng = FlashTitan320B(modelDir: modelDir, layerList: [verifyLayer], loadGlobals: false, ramSlots: min(ramSlots, 64), maxCtx: 128, topP: topP)
    let hData = try Data(contentsOf: URL(fileURLWithPath: refIn))
    let tokBytes = 4 * eng.D * 4
    let nToks = hData.count / tokBytes
    var outAll = Data(capacity: hData.count)
    for t in 0..<nToks {
        _ = hData.withUnsafeBytes { memcpy(eng.hBuf.contents(), $0.baseAddress!.advanced(by: t * tokBytes), tokBytes) }
        let r = eng.runLayer(verifyLayer, pos: t)
        outAll.append(Data(bytes: eng.hBuf.contents(), count: tokBytes))
        print(String(format: "  [Verify L%02d tok %d] GPU=%.2f ms | NVMe=%.2f ms (%d misses)", verifyLayer, t, r.gpuMs, r.ioMs, r.misses))
    }
    try outAll.write(to: URL(fileURLWithPath: refOut))
    exit(0)
}

// Full 45-Layer Inference Mode
let tLoad = CFAbsoluteTimeGetCurrent()
let eng = FlashTitan320B(modelDir: modelDir, layerList: Array(0..<45), loadGlobals: true, ramSlots: ramSlots, maxCtx: maxCtx, topP: topP)
fputs(String(format: "FlashTitan-320B loaded 45L on %@ in %.1f ms | Global NVMe Ring: %d slots (%.2f GB) | top_p=%.2f\n",
             eng.dev.name, (CFAbsoluteTimeGetCurrent() - tLoad) * 1000.0, ramSlots, Double(ramSlots * 6_307_840) / 1e9, topP), stderr)

if promptIds.isEmpty { promptIds = [154820] }
let eosSet: Set<UInt32> = [154820, 154827, 154829]
var pos = 0

let tPre = CFAbsoluteTimeGetCurrent()
for (i, tok) in promptIds.enumerated() {
    _ = eng.forwardToken(tok, pos: pos, runLM: (i == promptIds.count - 1))
    pos += 1
}
let preMs = (CFAbsoluteTimeGetCurrent() - tPre) * 1000.0
fputs(String(format: "Prefill: %d tok in %.1f ms (%.1f tok/s)\n", promptIds.count, preMs, Double(promptIds.count) * 1000.0 / preMs), stderr)

var nextTok = eng.sampleNext(temp: temp)
var genCount = 0, gpuSum = 0.0, ioSum = 0.0, missSum = 0
let tGen = CFAbsoluteTimeGetCurrent()

for _ in 0..<maxNew {
    if streamIds { print(nextTok); fflush(stdout) }
    genCount += 1
    if eosSet.contains(nextTok) || pos >= maxCtx - 1 { break }
    let r = eng.forwardToken(nextTok, pos: pos, runLM: true)
    gpuSum += r.gpuMs; ioSum += r.ioMs; missSum += r.misses
    pos += 1
    nextTok = eng.sampleNext(temp: temp)
}
let genMs = (CFAbsoluteTimeGetCurrent() - tGen) * 1000.0
let hitRate = 100.0 * Double(eng.expCache.totalHits) / Double(max(1, eng.expCache.totalHits + eng.expCache.totalMisses))
fputs(String(format: "Decode: %d tok | Wall: %.2f tok/s (%.1f ms/tok) | Avg GPU: %.1f ms | Avg NVMe: %.1f ms | Cache Hit: %.1f%%\n",
             genCount, Double(genCount)*1000.0/max(genMs, 0.1), genMs/Double(max(1, genCount)),
             gpuSum/Double(max(1, genCount)), ioSum/Double(max(1, genCount)), hitRate), stderr)
