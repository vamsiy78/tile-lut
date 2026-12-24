import Darwin
import Foundation
import Metal

let metalSrc = #"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct EmbP     { uint tok_id; uint d; uint pad0; uint pad1; };
struct EmbBatP  { uint d; uint T; uint pad0; uint pad1; };
struct NormP    { uint d; float eps; uint pad0; uint pad1; };
struct BuildP   { uint in_f; uint nc; uint pad0; uint pad1; };
struct BuildBatP { uint in_f; uint nc; uint T; uint pad; };
struct MvBatP   { uint out_f; uint nc4; uint split_k; uint T; };
struct MvP      { uint out_f; uint nc4; uint split_k; uint pad; };
struct QkvP     { uint q_out; uint kv_out; uint nc4; uint split_k; };
struct RedP     { uint out_f; uint split_k; uint add_res; uint pad; };
struct QkP      { uint n_heads; uint n_kv; uint hd; uint pos; float rope_theta; float eps; uint kv_layer_off; uint kv_max_seq; };
struct AttnP    { uint n_heads; uint n_kv; uint hd; uint seq_len; uint kv_layer_off; uint kv_max_seq; float scale; uint pad; };
struct RoutP    { uint n_exp; uint d; uint top_k; uint norm_topk; float route_p; uint min_k; uint pad0; uint pad1; };
struct MoeGUP   { uint inter; uint nc4; uint exp_stride_u2; uint pad; };
struct MoeDnP   { uint out_f; uint nc4; uint exp_stride_u2; uint pad; };
struct LmP      { uint vocab; uint d; uint pad0; uint pad1; };
struct LmBatP   { uint vocab; uint d; uint T; uint pad; };

// Batched Prefill Parameter Structs
struct PrepXP   { uint in_f; uint T; uint pad0; uint pad1; };
struct GemmP    { uint out_f; uint in_f; uint nc4; uint T; uint add_res; uint pad0; uint pad1; uint pad2; };
struct BuckP    { uint T; uint top_k; uint n_exp; uint pad; };
struct MoeBmP   { uint out_f; uint in_f; uint nc4; uint exp_stride_u2; uint T; uint top_k; uint mode; uint pad1; };

// ============================================================================
// T=1 Decode Kernels (Unchanged v4 — 45.5 tok/s)
// ============================================================================

kernel void embed_int8(
    device const char* emb_q  [[buffer(0)]],
    device const half* emb_sc [[buffer(1)]],
    device float*      out    [[buffer(2)]],
    constant EmbP& p          [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.d) return;
    uint64_t row = uint64_t(p.tok_id);
    out[i] = float(emb_q[row * p.d + i]) * float(emb_sc[row * (p.d >> 5) + (i >> 5)]);
}

kernel void rms_norm(
    device const float4* x4 [[buffer(0)]],
    device const float4* w4 [[buffer(1)]],
    device float4*       y4 [[buffer(2)]],
    constant NormP& p       [[buffer(3)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sum[8];
    uint d4 = p.d >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < d4; i += 256) { float4 v = x4[i]; ss += dot(v, v); }
    ss = simd_sum(ss);
    if (lane == 0) sg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < 8; ++s) tot += sg_sum[s];
        sg_sum[0] = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_sum[0];
    for (uint i = tid; i < d4; i += 256) y4[i] = x4[i] * inv * w4[i];
}

kernel void build_lut(
    device const float4* x4  [[buffer(0)]],
    device const half4*  ix4 [[buffer(1)]],
    device const half4*  cb4 [[buffer(2)]],
    device half*         lut [[buffer(3)]],
    constant BuildP& p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, cb_i = tgid.y;
    if (tid < 8u) { uint i4 = c4 * 8u + tid; xs[tid] = half4(x4[i4] * float4(ix4[i4])); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ci = (cb_i * 256u + tid) * 2u;
    half4 k0 = cb4[ci], k1 = cb4[ci + 1u];
    uint base = c4 * 2048u + cb_i * 256u + tid;
    lut[base +    0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut[base +  512u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut[base + 1024u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut[base + 1536u] = dot(xs[6], k0) + dot(xs[7], k1);
}

kernel void build_lut_3(
    device const float4* x4   [[buffer(0)]],
    device const half4*  ix0  [[buffer(1)]], device const half4* cb0 [[buffer(2)]], device half* lut0 [[buffer(3)]],
    device const half4*  ix1  [[buffer(4)]], device const half4* cb1 [[buffer(5)]], device half* lut1 [[buffer(6)]],
    device const half4*  ix2  [[buffer(7)]], device const half4* cb2 [[buffer(8)]], device half* lut2 [[buffer(9)]],
    constant BuildP& p        [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, cb_i = tgid.y, which = tgid.z;
    device const half4* ix  = (which == 0u) ? ix0  : ((which == 1u) ? ix1  : ix2);
    device const half4* cb  = (which == 0u) ? cb0  : ((which == 1u) ? cb1  : cb2);
    device half*        lut = (which == 0u) ? lut0 : ((which == 1u) ? lut1 : lut2);
    if (tid < 8u) { uint i4 = c4 * 8u + tid; xs[tid] = half4(x4[i4] * float4(ix[i4])); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ci = (cb_i * 256u + tid) * 2u;
    half4 k0 = cb[ci], k1 = cb[ci + 1u];
    uint base = c4 * 2048u + cb_i * 256u + tid;
    lut[base +    0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut[base +  512u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut[base + 1024u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut[base + 1536u] = dot(xs[6], k0) + dot(xs[7], k1);
}

kernel void build_lut_2(
    device const float4* x4   [[buffer(0)]],
    device const half4*  ix0  [[buffer(1)]], device const half4* cb0 [[buffer(2)]], device half* lut0 [[buffer(3)]],
    device const half4*  ix1  [[buffer(4)]], device const half4* cb1 [[buffer(5)]], device half* lut1 [[buffer(6)]],
    constant BuildP& p        [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, cb_i = tgid.y, which = tgid.z;
    device const half4* ix  = (which == 0u) ? ix0  : ix1;
    device const half4* cb  = (which == 0u) ? cb0  : cb1;
    device half*        lut = (which == 0u) ? lut0 : lut1;
    if (tid < 8u) { uint i4 = c4 * 8u + tid; xs[tid] = half4(x4[i4] * float4(ix[i4])); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ci = (cb_i * 256u + tid) * 2u;
    half4 k0 = cb[ci], k1 = cb[ci + 1u];
    uint base = c4 * 2048u + cb_i * 256u + tid;
    lut[base +    0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut[base +  512u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut[base + 1024u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut[base + 1536u] = dot(xs[6], k0) + dot(xs[7], k1);
}

kernel void build_lut_moe_down(
    device const float4* x8   [[buffer(0)]],
    device const half4*  ix4  [[buffer(1)]],
    device const half4*  cb4  [[buffer(2)]],
    device const uint*   eids [[buffer(3)]],
    device half*         lut8 [[buffer(4)]],
    constant BuildP& p        [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, cb_i = tgid.y, slot = tgid.z;
    uint eid = eids[slot];
    if (eid == 0xFFFFFFFFu) return;
    uint in_f4 = p.in_f >> 2;
    if (tid < 8u) {
        uint i4 = c4 * 8u + tid;
        xs[tid] = half4(x8[slot * in_f4 + i4] * float4(ix4[eid * in_f4 + i4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint64_t ci = (uint64_t(eid) * 512u + cb_i * 256u + tid) * 2u;
    half4 k0 = cb4[ci], k1 = cb4[ci + 1u];
    uint base = (slot * p.nc + c4 * 4u) * 512u + cb_i * 256u + tid;
    lut8[base +    0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut8[base +  512u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut8[base + 1024u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut8[base + 1536u] = dot(xs[6], k0) + dot(xs[7], k1);
}

inline float lut4_sram(threadgroup const half* l, uint2 pk) {
    return ((float(l[       pk.x        & 0xFFu]) + float(l[256  + ((pk.x >>  8) & 0xFFu)]))
          + (float(l[512  + ((pk.x >> 16) & 0xFFu)]) + float(l[768  + ((pk.x >> 24) & 0xFFu)])))
         + ((float(l[1024 + ( pk.y        & 0xFFu)]) + float(l[1280 + ((pk.y >>  8) & 0xFFu)]))
          + (float(l[1536 + ((pk.y >> 16) & 0xFFu)]) + float(l[1792 + ((pk.y >> 24) & 0xFFu)])));
}

// Double-buffered 8KB SRAM QKV MatVec (128 thr/TG, 1 barrier/g, zero L2 random gathers)
kernel void mv_qkv_fused(
    device const uint2* q_c  [[buffer(0)]], device const half4* q_lut [[buffer(1)]], device const half* q_ao [[buffer(2)]], device float* q_out [[buffer(3)]],
    device const uint2* k_c  [[buffer(4)]], device const half4* k_lut [[buffer(5)]], device const half* k_ao [[buffer(6)]], device float* k_out [[buffer(7)]],
    device const uint2* v_c  [[buffer(8)]], device const half4* v_lut [[buffer(9)]], device const half* v_ao [[buffer(10)]], device float* v_out [[buffer(11)]],
    constant QkvP& p         [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half s_lut[2][2048];
    uint gQ = (p.q_out + 127u) >> 7;
    uint gKV = (p.kv_out + 127u) >> 7;
    device const uint2* codes4;
    device const half4* lut4;
    device const half*  ao;
    device float*       out;
    uint r, out_f;
    if (tgid < gQ) {
        r = tgid * 128u + tid; out_f = p.q_out; codes4 = q_c; lut4 = q_lut; ao = q_ao; out = q_out;
    } else if (tgid < gQ + gKV) {
        r = (tgid - gQ) * 128u + tid; out_f = p.kv_out; codes4 = k_c; lut4 = k_lut; ao = k_ao; out = k_out;
    } else {
        r = (tgid - gQ - gKV) * 128u + tid; out_f = p.kv_out; codes4 = v_c; lut4 = v_lut; ao = v_ao; out = v_out;
    }
    bool active = (r < out_f);
    float acc = 0.0f;
    for (uint g = 0; g < p.nc4; ++g) {
        uint2 pk = active ? codes4[uint64_t(g) * out_f + r] : uint2(0u);
        uint buf = g & 1u;
        device const half4* src = lut4 + g * 512u;
        threadgroup half4* dst = (threadgroup half4*)s_lut[buf];
        dst[tid]        = src[tid];
        dst[tid + 128u] = src[tid + 128u];
        dst[tid + 256u] = src[tid + 256u];
        dst[tid + 384u] = src[tid + 384u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) acc += lut4_sram(s_lut[buf], pk);
    }
    if (active) out[r] = acc * float(ao[r]);
}

inline half lut4_h(device const half* l, uint2 pk) {
    return ((l[       pk.x        & 0xFFu] + l[256  + ((pk.x >>  8) & 0xFFu)])
          + (l[512  + ((pk.x >> 16) & 0xFFu)] + l[768  + ((pk.x >> 24) & 0xFFu)]))
         + ((l[1024 + ( pk.y        & 0xFFu)] + l[1280 + ((pk.y >>  8) & 0xFFu)])
          + (l[1536 + ((pk.y >> 16) & 0xFFu)] + l[1792 + ((pk.y >> 24) & 0xFFu)]));
}

// Direct L1/L2 ILP=4 Split-K MatVec (O_proj: 128 thr/TG, zero barriers)
kernel void mv_l1_sk(
    device const uint2* codes4 [[buffer(0)]],
    device const half*  lut    [[buffer(1)]],
    device float*       parts  [[buffer(2)]],
    constant MvP& p            [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 128u + tid;
    if (r >= p.out_f) return;
    uint gc = (p.nc4 + p.split_k - 1u) / p.split_k;
    uint gs = tgid.y * gc, ge = min(gs + gc, p.nc4);
    float acc = 0.0f;
    uint g = gs;
    for (; g + 3u < ge; g += 4u) {
        uint2 p0 = codes4[uint64_t(g + 0u) * p.out_f + r];
        uint2 p1 = codes4[uint64_t(g + 1u) * p.out_f + r];
        uint2 p2 = codes4[uint64_t(g + 2u) * p.out_f + r];
        uint2 p3 = codes4[uint64_t(g + 3u) * p.out_f + r];
        device const half* l0 = lut + g * 2048u;
        acc += float((lut4_h(l0, p0) + lut4_h(l0 + 2048u, p1)) + (lut4_h(l0 + 4096u, p2) + lut4_h(l0 + 6144u, p3)));
    }
    for (; g < ge; ++g) acc += float(lut4_h(lut + g * 2048u, codes4[uint64_t(g) * p.out_f + r]));
    parts[tgid.y * p.out_f + r] = acc;
}

kernel void reduce_sk(
    device const float* parts [[buffer(0)]],
    device const half*  ao    [[buffer(1)]],
    device float*       out   [[buffer(2)]],
    constant RedP& p          [[buffer(3)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= p.out_f) return;
    float s = 0.0f;
    for (uint k = 0; k < p.split_k; ++k) s += parts[k * p.out_f + r];
    float v = s * float(ao[r]);
    if (p.add_res != 0) out[r] += v; else out[r] = v;
}

kernel void qknorm_rope_kv(
    device float*       q_buf   [[buffer(0)]],
    device float*       k_buf   [[buffer(1)]],
    device const float* v_buf   [[buffer(2)]],
    device const float* q_norm  [[buffer(3)]],
    device const float* k_norm  [[buffer(4)]],
    device half*        k_cache [[buffer(5)]],
    device half*        v_cache [[buffer(6)]],
    constant QkP& p             [[buffer(7)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sum[4];
    threadgroup float tmp[128];
    bool is_q = tgid < p.n_heads;
    uint h = is_q ? tgid : (tgid - p.n_heads);
    float val = is_q ? q_buf[h * p.hd + tid] : k_buf[h * p.hd + tid];
    float ss = simd_sum(val * val);
    if (lane == 0) sg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sg_sum[0] = rsqrt((sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]) / float(p.hd) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp[tid] = val * sg_sum[0] * (is_q ? q_norm[tid] : k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_hd = p.hd >> 1;
    uint i = (tid < half_hd) ? tid : (tid - half_hd);
    float inv_freq = exp(-float(2 * i) / float(p.hd) * log(p.rope_theta));
    float ang = float(p.pos) * inv_freq;
    float c = cos(ang), s = sin(ang);
    float rot = (tid < half_hd) ? (tmp[i] * c - tmp[i + half_hd] * s) : (tmp[i + half_hd] * c + tmp[i] * s);

    if (is_q) {
        q_buf[h * p.hd + tid] = rot;
    } else {
        uint64_t kv_stride = uint64_t(p.n_kv) * p.hd;
        uint64_t dst = (uint64_t(p.kv_layer_off) + uint64_t(p.pos)) * kv_stride + uint64_t(h) * p.hd + tid;
        k_cache[dst] = half(rot);
        v_cache[dst] = half(v_buf[h * p.hd + tid]);
    }
}

kernel void gqa_attn_simd(
    device const float4* q_buf4   [[buffer(0)]],
    device const half4*  k_cache4 [[buffer(1)]],
    device const half4*  v_cache4 [[buffer(2)]],
    device float4*       a_out4   [[buffer(3)]],
    constant AttnP& p             [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid;
    uint kv_h = h / (p.n_heads / p.n_kv);
    uint hd4 = p.hd >> 2;
    float4 qv = q_buf4[h * hd4 + lane];
    uint64_t kv_stride4 = uint64_t(p.n_kv) * hd4;
    uint64_t base4 = uint64_t(p.kv_layer_off) * kv_stride4 + uint64_t(kv_h) * hd4 + lane;

    float m = -1e30f, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint t = 0; t < p.seq_len; ++t) {
        uint64_t off = base4 + uint64_t(t) * kv_stride4;
        float score = simd_sum(dot(qv, float4(k_cache4[off]))) * p.scale;
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float w = exp(score - m_new);
        acc = acc * alpha + w * float4(v_cache4[off]);
        l = l * alpha + w;
        m = m_new;
    }
    a_out4[h * hd4 + lane] = acc / max(l, 1e-12f);
}

// v11: 8-Q-Grouped Split-KV GQA Attention (8x less KV DRAM traffic, 100% exact FP32 online softmax)
kernel void gqa_attn_grouped_sk(
    device const float4* q_buf4    [[buffer(0)]],
    device const half4*  k_cache4  [[buffer(1)]],
    device const half4*  v_cache4  [[buffer(2)]],
    device float4*       a_out4    [[buffer(3)]],
    device float4*       part_out4 [[buffer(4)]],
    device float*        part_ml   [[buffer(5)]],
    constant AttnP& p              [[buffer(6)]], // p.pad holds n_splits (1..16)
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    threadgroup half4 s_K[16][32]; // 4 KB
    threadgroup half4 s_V[16][32]; // 4 KB

    uint kv_h = tgid.x;
    uint sp   = tgid.y;
    uint n_splits = max(p.pad, 1u);
    uint g_size   = p.n_heads / p.n_kv;
    uint h        = kv_h * g_size + sg_id;
    uint hd4      = p.hd >> 2;

    uint chunk   = (p.seq_len + n_splits - 1u) / n_splits;
    uint t_start = sp * chunk;
    uint t_end   = min(t_start + chunk, p.seq_len);

    if (t_start >= t_end) {
        if (n_splits > 1u && sg_id < g_size) {
            uint slot = h * n_splits + sp;
            part_out4[slot * hd4 + lane] = float4(0.0f);
            if (lane == 0u) { part_ml[slot * 2u] = -1e30f; part_ml[slot * 2u + 1u] = 0.0f; }
        }
        return;
    }

    float4 qv = (sg_id < g_size) ? (q_buf4[h * hd4 + lane] * (p.scale * LOG2E)) : float4(0.0f);
    uint64_t kv_stride4 = uint64_t(p.n_kv) * hd4;
    uint64_t kv_base4   = uint64_t(p.kv_layer_off) * kv_stride4 + uint64_t(kv_h) * hd4;

    float m = -1e30f, l = 0.0f;
    float4 acc = float4(0.0f);

    uint k_idx = tid >> 5;
    uint d_idx = tid & 31u;

    for (uint tb = t_start; tb < t_end; tb += 16u) {
        uint t0 = tb + k_idx;
        uint t1 = t0 + 8u;
        if (t0 < t_end) {
            uint64_t off0 = kv_base4 + uint64_t(t0) * kv_stride4 + d_idx;
            s_K[k_idx][d_idx] = k_cache4[off0];
            s_V[k_idx][d_idx] = v_cache4[off0];
        }
        if (t1 < t_end) {
            uint64_t off1 = kv_base4 + uint64_t(t1) * kv_stride4 + d_idx;
            s_K[k_idx + 8u][d_idx] = k_cache4[off1];
            s_V[k_idx + 8u][d_idx] = v_cache4[off1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lim = min(16u, t_end - tb);
        uint k = 0u;
        for (; k + 8u <= lim; k += 8u) {
            float s0 = simd_sum(dot(qv, float4(s_K[k + 0u][lane])));
            float s1 = simd_sum(dot(qv, float4(s_K[k + 1u][lane])));
            float s2 = simd_sum(dot(qv, float4(s_K[k + 2u][lane])));
            float s3 = simd_sum(dot(qv, float4(s_K[k + 3u][lane])));
            float s4 = simd_sum(dot(qv, float4(s_K[k + 4u][lane])));
            float s5 = simd_sum(dot(qv, float4(s_K[k + 5u][lane])));
            float s6 = simd_sum(dot(qv, float4(s_K[k + 6u][lane])));
            float s7 = simd_sum(dot(qv, float4(s_K[k + 7u][lane])));

            float tm = max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(s6, s7)));
            float mn = max(m, tm);
            float alpha = (l > 0.0f) ? fast::exp2(m - mn) : 0.0f;

            float w0 = fast::exp2(s0 - mn), w1 = fast::exp2(s1 - mn);
            float w2 = fast::exp2(s2 - mn), w3 = fast::exp2(s3 - mn);
            float w4 = fast::exp2(s4 - mn), w5 = fast::exp2(s5 - mn);
            float w6 = fast::exp2(s6 - mn), w7 = fast::exp2(s7 - mn);

            acc = acc * alpha
                + w0 * float4(s_V[k + 0u][lane])
                + w1 * float4(s_V[k + 1u][lane])
                + w2 * float4(s_V[k + 2u][lane])
                + w3 * float4(s_V[k + 3u][lane])
                + w4 * float4(s_V[k + 4u][lane])
                + w5 * float4(s_V[k + 5u][lane])
                + w6 * float4(s_V[k + 6u][lane])
                + w7 * float4(s_V[k + 7u][lane]);
            l = l * alpha + (((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7)));
            m = mn;
        }
        for (; k < lim; ++k) {
            float sc = simd_sum(dot(qv, float4(s_K[k][lane])));
            float mn = max(m, sc);
            float alpha = (l > 0.0f) ? fast::exp2(m - mn) : 0.0f;
            float w = fast::exp2(sc - mn);
            acc = acc * alpha + w * float4(s_V[k][lane]);
            l = l * alpha + w;
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_id >= g_size) return;
    if (n_splits == 1u) {
        a_out4[h * hd4 + lane] = acc / max(l, 1e-12f);
    } else {
        uint slot = h * n_splits + sp;
        part_out4[slot * hd4 + lane] = acc;
        if (lane == 0u) {
            part_ml[slot * 2u]      = m * LN2;
            part_ml[slot * 2u + 1u] = l;
        }
    }
}

kernel void gqa_attn_grouped_reduce(
    device const float4* part_out4 [[buffer(0)]],
    device const float*  part_ml   [[buffer(1)]],
    device float4*       a_out4    [[buffer(2)]],
    constant AttnP& p              [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid;
    uint n_splits = max(p.pad, 1u);
    uint hd4 = p.hd >> 2;
    uint base_slot = h * n_splits;

    float m_max = -1e30f;
    for (uint sp = 0u; sp < n_splits; ++sp) {
        float ms = part_ml[(base_slot + sp) * 2u];
        m_max = max(m_max, ms);
    }
    float l_tot = 0.0f;
    float4 acc = float4(0.0f);
    for (uint sp = 0u; sp < n_splits; ++sp) {
        float ms = part_ml[(base_slot + sp) * 2u];
        float ls = part_ml[(base_slot + sp) * 2u + 1u];
        if (ls > 0.0f) {
            float w = exp(ms - m_max);
            l_tot += w * ls;
            acc   += w * part_out4[(base_slot + sp) * hd4 + lane];
        }
    }
    a_out4[h * hd4 + lane] = acc / max(l_tot, 1e-12f);
}


// v12: Fused QK-Norm + RoPE + Per-Head Symmetric INT8 KV Quantization (T=1)
kernel void qknorm_rope_kv_i8(
    device float*       q_buf   [[buffer(0)]],
    device float*       k_buf   [[buffer(1)]],
    device const float* v_buf   [[buffer(2)]],
    device const float* q_norm  [[buffer(3)]],
    device const float* k_norm  [[buffer(4)]],
    device char*        k_cache [[buffer(5)]],
    device char*        v_cache [[buffer(6)]],
    device half*        k_scale [[buffer(7)]],
    device half*        v_scale [[buffer(8)]],
    constant QkP& p             [[buffer(9)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sum[4];
    threadgroup float sg_v[4];
    threadgroup float tmp[128];
    bool is_q = tgid < p.n_heads;
    uint h = is_q ? tgid : (tgid - p.n_heads);
    float val = is_q ? q_buf[h * p.hd + tid] : k_buf[h * p.hd + tid];
    float ss = simd_sum(val * val);
    if (lane == 0u) sg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sg_sum[0] = rsqrt((sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]) / float(p.hd) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp[tid] = val * sg_sum[0] * (is_q ? q_norm[tid] : k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_hd = p.hd >> 1;
    uint i = (tid < half_hd) ? tid : (tid - half_hd);
    float inv_freq = exp(-float(2 * i) / float(p.hd) * log(p.rope_theta));
    float ang = float(p.pos) * inv_freq;
    float c = cos(ang), s = sin(ang);
    float rot = (tid < half_hd) ? (tmp[i] * c - tmp[i + half_hd] * s) : (tmp[i + half_hd] * c + tmp[i] * s);

    if (is_q) {
        q_buf[h * p.hd + tid] = rot;
    } else {
        float vval = v_buf[h * p.hd + tid];
        float ka = simd_max(abs(rot));
        float va = simd_max(abs(vval));
        if (lane == 0u) { sg_sum[sg_id] = ka; sg_v[sg_id] = va; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_sc = max(max(max(sg_sum[0], sg_sum[1]), max(sg_sum[2], sg_sum[3])) / 127.0f, 1e-8f);
        float v_sc = max(max(max(sg_v[0], sg_v[1]), max(sg_v[2], sg_v[3])) / 127.0f, 1e-8f);
        uint64_t kv_stride = uint64_t(p.n_kv) * p.hd;
        uint64_t dst = (uint64_t(p.kv_layer_off) + uint64_t(p.pos)) * kv_stride + uint64_t(h) * p.hd + tid;
        k_cache[dst] = char(clamp(rint(rot / k_sc), -127.0f, 127.0f));
        v_cache[dst] = char(clamp(rint(vval / v_sc), -127.0f, 127.0f));
        if (tid == 0u) {
            uint64_t sc_dst = (uint64_t(p.kv_layer_off) + uint64_t(p.pos)) * uint64_t(p.n_kv) + uint64_t(h);
            k_scale[sc_dst] = half(k_sc);
            v_scale[sc_dst] = half(v_sc);
        }
    }
}

// v12: 8-Q-Grouped Split-KV INT8 GQA Attention (16x less KV DRAM traffic vs naive FP16!)
kernel void gqa_attn_grouped_sk_i8(
    device const float4* q_buf4    [[buffer(0)]],
    device const char4*  k_cache4  [[buffer(1)]],
    device const char4*  v_cache4  [[buffer(2)]],
    device const half*   k_scale   [[buffer(3)]],
    device const half*   v_scale   [[buffer(4)]],
    device float4*       a_out4    [[buffer(5)]],
    device float4*       part_out4 [[buffer(6)]],
    device float*        part_ml   [[buffer(7)]],
    constant AttnP& p              [[buffer(8)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    threadgroup char4 s_K[16][32]; // 2 KB
    threadgroup char4 s_V[16][32]; // 2 KB
    threadgroup float s_Ks[16];
    threadgroup float s_Vs[16];

    uint kv_h = tgid.x;
    uint sp   = tgid.y;
    uint n_splits = max(p.pad, 1u);
    uint g_size   = p.n_heads / p.n_kv;
    uint h        = kv_h * g_size + sg_id;
    uint hd4      = p.hd >> 2;

    uint chunk   = (p.seq_len + n_splits - 1u) / n_splits;
    uint t_start = sp * chunk;
    uint t_end   = min(t_start + chunk, p.seq_len);

    if (t_start >= t_end) {
        if (n_splits > 1u && sg_id < g_size) {
            uint slot = h * n_splits + sp;
            part_out4[slot * hd4 + lane] = float4(0.0f);
            if (lane == 0u) { part_ml[slot * 2u] = -1e30f; part_ml[slot * 2u + 1u] = 0.0f; }
        }
        return;
    }

    float4 qv = (sg_id < g_size) ? (q_buf4[h * hd4 + lane] * (p.scale * LOG2E)) : float4(0.0f);
    uint64_t kv_stride4 = uint64_t(p.n_kv) * hd4;
    uint64_t kv_base4   = uint64_t(p.kv_layer_off) * kv_stride4 + uint64_t(kv_h) * hd4;
    uint64_t sc_base    = uint64_t(p.kv_layer_off) * uint64_t(p.n_kv) + uint64_t(kv_h);

    float m = -1e30f, l = 0.0f;
    float4 acc = float4(0.0f);

    uint k_idx = tid >> 5;
    uint d_idx = tid & 31u;

    for (uint tb = t_start; tb < t_end; tb += 16u) {
        uint t0 = tb + k_idx;
        uint t1 = t0 + 8u;
        if (t0 < t_end) {
            uint64_t off0 = kv_base4 + uint64_t(t0) * kv_stride4 + d_idx;
            s_K[k_idx][d_idx] = k_cache4[off0];
            s_V[k_idx][d_idx] = v_cache4[off0];
            if (d_idx == 0u) {
                uint64_t sc_off0 = sc_base + uint64_t(t0) * uint64_t(p.n_kv);
                s_Ks[k_idx] = float(k_scale[sc_off0]);
                s_Vs[k_idx] = float(v_scale[sc_off0]);
            }
        }
        if (t1 < t_end) {
            uint64_t off1 = kv_base4 + uint64_t(t1) * kv_stride4 + d_idx;
            s_K[k_idx + 8u][d_idx] = k_cache4[off1];
            s_V[k_idx + 8u][d_idx] = v_cache4[off1];
            if (d_idx == 0u) {
                uint64_t sc_off1 = sc_base + uint64_t(t1) * uint64_t(p.n_kv);
                s_Ks[k_idx + 8u] = float(k_scale[sc_off1]);
                s_Vs[k_idx + 8u] = float(v_scale[sc_off1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lim = min(16u, t_end - tb);
        uint k = 0u;
        for (; k + 8u <= lim; k += 8u) {
            float s0 = simd_sum(dot(qv, float4(s_K[k + 0u][lane]))) * s_Ks[k + 0u];
            float s1 = simd_sum(dot(qv, float4(s_K[k + 1u][lane]))) * s_Ks[k + 1u];
            float s2 = simd_sum(dot(qv, float4(s_K[k + 2u][lane]))) * s_Ks[k + 2u];
            float s3 = simd_sum(dot(qv, float4(s_K[k + 3u][lane]))) * s_Ks[k + 3u];
            float s4 = simd_sum(dot(qv, float4(s_K[k + 4u][lane]))) * s_Ks[k + 4u];
            float s5 = simd_sum(dot(qv, float4(s_K[k + 5u][lane]))) * s_Ks[k + 5u];
            float s6 = simd_sum(dot(qv, float4(s_K[k + 6u][lane]))) * s_Ks[k + 6u];
            float s7 = simd_sum(dot(qv, float4(s_K[k + 7u][lane]))) * s_Ks[k + 7u];

            float tm = max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(s6, s7)));
            float mn = max(m, tm);
            float alpha = (l > 0.0f) ? fast::exp2(m - mn) : 0.0f;

            float w0 = fast::exp2(s0 - mn), w1 = fast::exp2(s1 - mn);
            float w2 = fast::exp2(s2 - mn), w3 = fast::exp2(s3 - mn);
            float w4 = fast::exp2(s4 - mn), w5 = fast::exp2(s5 - mn);
            float w6 = fast::exp2(s6 - mn), w7 = fast::exp2(s7 - mn);

            acc = acc * alpha
                + (w0 * s_Vs[k + 0u]) * float4(s_V[k + 0u][lane])
                + (w1 * s_Vs[k + 1u]) * float4(s_V[k + 1u][lane])
                + (w2 * s_Vs[k + 2u]) * float4(s_V[k + 2u][lane])
                + (w3 * s_Vs[k + 3u]) * float4(s_V[k + 3u][lane])
                + (w4 * s_Vs[k + 4u]) * float4(s_V[k + 4u][lane])
                + (w5 * s_Vs[k + 5u]) * float4(s_V[k + 5u][lane])
                + (w6 * s_Vs[k + 6u]) * float4(s_V[k + 6u][lane])
                + (w7 * s_Vs[k + 7u]) * float4(s_V[k + 7u][lane]);
            l = l * alpha + (((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7)));
            m = mn;
        }
        for (; k < lim; ++k) {
            float sc = simd_sum(dot(qv, float4(s_K[k][lane]))) * s_Ks[k];
            float mn = max(m, sc);
            float alpha = (l > 0.0f) ? fast::exp2(m - mn) : 0.0f;
            float w = fast::exp2(sc - mn);
            acc = acc * alpha + (w * s_Vs[k]) * float4(s_V[k][lane]);
            l = l * alpha + w;
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_id >= g_size) return;
    if (n_splits == 1u) {
        a_out4[h * hd4 + lane] = acc / max(l, 1e-12f);
    } else {
        uint slot = h * n_splits + sp;
        part_out4[slot * hd4 + lane] = acc;
        if (lane == 0u) {
            part_ml[slot * 2u]      = m * LN2;
            part_ml[slot * 2u + 1u] = l;
        }
    }
}

kernel void moe_router_logits(
    device const float4* x4     [[buffer(0)]],
    device const half4*  rw4    [[buffer(1)]],
    device float*        logits [[buffer(2)]],
    constant RoutP& p           [[buffer(3)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint e = tgid * 4u + sg_id;
    if (e >= p.n_exp) return;
    uint d4 = p.d >> 2;
    device const half4* row = rw4 + uint64_t(e) * d4;
    float s = 0.0f;
    for (uint j = lane; j < d4; j += 32u) s += dot(x4[j], float4(row[j]));
    float tot = simd_sum(s);
    if (lane == 0u) logits[e] = tot;
}

// 100% SIMD-parallel Top-K Softmax Router (128 threads = 4 simdgroups, zero serial loop!)
kernel void moe_router_select(
    device const float* logits     [[buffer(0)]],
    device uint*        eids       [[buffer(1)]],
    device float*       ewts       [[buffer(2)]],
    constant RoutP& p              [[buffer(3)]],
    device atomic_uint* active_cnt [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_f[4];
    threadgroup uint  sg_u[4];
    threadgroup float s_w[16];
    float v = (tid < p.n_exp) ? logits[tid] : -1e30f;

    float sm = simd_max(v);
    if (lane == 0u) sg_f[sg_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = max(max(sg_f[0], sg_f[1]), max(sg_f[2], sg_f[3]));

    float ev = (tid < p.n_exp) ? exp(v - mx) : 0.0f;
    float ss = simd_sum(ev);
    if (lane == 0u) sg_f[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_e = (sg_f[0] + sg_f[1]) + (sg_f[2] + sg_f[3]);
    float prob = ev / max(sum_e, 1e-12f);
    if (tid >= p.n_exp) prob = -2.0f;

    float top_sum = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        float bm = simd_max(prob);
        if (lane == 0u) sg_f[sg_id] = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float best_v = max(max(sg_f[0], sg_f[1]), max(sg_f[2], sg_f[3]));

        uint cand = (prob == best_v) ? tid : 0xFFFFu;
        uint cm = simd_min(cand);
        if (lane == 0u) sg_u[sg_id] = cm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint best_e = min(min(sg_u[0], sg_u[1]), min(sg_u[2], sg_u[3]));

        if (tid == best_e) {
            eids[k] = best_e;
            s_w[k]  = best_v;
            prob = -2.0f;
        }
        top_sum += best_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Dynamic Top-P truncation (relative mass within top_k, 100% no-op when route_p >= 0.9999)
    if (tid == 0u) {
        uint keep = p.top_k;
        float keep_sum = top_sum;
        if (p.route_p < 0.9999f && top_sum > 1e-12f) {
            uint mk = max(1u, min(p.min_k, p.top_k));
            float thresh = p.route_p * top_sum;
            float cum = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) {
                cum += s_w[k];
                if (k + 1u >= mk && cum >= thresh) {
                    keep = k + 1u;
                    keep_sum = cum;
                    break;
                }
            }
        }
        float inv_sum = (p.norm_topk != 0u && keep_sum > 1e-12f) ? (1.0f / keep_sum) : 1.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            if (k < keep) {
                ewts[k] = s_w[k] * inv_sum;
            } else {
                eids[k] = 0xFFFFFFFFu;
                ewts[k] = 0.0f;
            }
        }
        atomic_fetch_add_explicit(active_cnt, keep, memory_order_relaxed);
    }
}

// Split-Loop Direct L1/L2 Gate+Up+SwiGLU (g loop then u loop -> 2x smaller L1 working set!)
kernel void moe_gate_up_swiglu_fused(
    device const uint2* g_codes [[buffer(0)]],
    device const uint2* u_codes [[buffer(1)]],
    device const half*  g_lut   [[buffer(2)]],
    device const half*  u_lut   [[buffer(3)]],
    device const half*  g_ao    [[buffer(4)]],
    device const half*  u_ao    [[buffer(5)]],
    device const uint*  eids    [[buffer(6)]],
    device float*       h_mid   [[buffer(7)]],
    constant MoeGUP& p          [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 64u + tid;
    if (r >= p.inter) return;
    uint slot = tgid.y;
    uint eid = eids[slot];
    if (eid == 0xFFFFFFFFu) return;
    device const uint2* gc = g_codes + uint64_t(eid) * p.exp_stride_u2;
    float ga = 0.0f;
    uint g = 0;
    for (; g + 3u < p.nc4; g += 4u) {
        uint2 p0 = gc[uint64_t(g + 0u) * p.inter + r];
        uint2 p1 = gc[uint64_t(g + 1u) * p.inter + r];
        uint2 p2 = gc[uint64_t(g + 2u) * p.inter + r];
        uint2 p3 = gc[uint64_t(g + 3u) * p.inter + r];
        device const half* l0 = g_lut + g * 2048u;
        ga += float((lut4_h(l0, p0) + lut4_h(l0 + 2048u, p1)) + (lut4_h(l0 + 4096u, p2) + lut4_h(l0 + 6144u, p3)));
    }
    for (; g < p.nc4; ++g) ga += float(lut4_h(g_lut + g * 2048u, gc[uint64_t(g) * p.inter + r]));

    device const uint2* uc = u_codes + uint64_t(eid) * p.exp_stride_u2;
    float ua = 0.0f;
    g = 0;
    for (; g + 3u < p.nc4; g += 4u) {
        uint2 p0 = uc[uint64_t(g + 0u) * p.inter + r];
        uint2 p1 = uc[uint64_t(g + 1u) * p.inter + r];
        uint2 p2 = uc[uint64_t(g + 2u) * p.inter + r];
        uint2 p3 = uc[uint64_t(g + 3u) * p.inter + r];
        device const half* l0 = u_lut + g * 2048u;
        ua += float((lut4_h(l0, p0) + lut4_h(l0 + 2048u, p1)) + (lut4_h(l0 + 4096u, p2) + lut4_h(l0 + 6144u, p3)));
    }
    for (; g < p.nc4; ++g) ua += float(lut4_h(u_lut + g * 2048u, uc[uint64_t(g) * p.inter + r]));

    ga *= float(g_ao[uint64_t(eid) * p.inter + r]);
    ua *= float(u_ao[uint64_t(eid) * p.inter + r]);
    h_mid[slot * p.inter + r] = (ga / (1.0f + exp(-ga))) * ua;
}

// 128 thr/TG Direct L1/L2 ILP=4 MoE Down (zero barriers, coalesced 1024B/g reads)
kernel void moe_down_l1(
    device const uint2* d_codes [[buffer(0)]],
    device const half*  d_lut8  [[buffer(1)]],
    device const half*  d_ao    [[buffer(2)]],
    device const uint*  eids    [[buffer(3)]],
    device const float* ewts    [[buffer(4)]],
    device float*       parts8  [[buffer(5)]],
    constant MoeDnP& p          [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 128u + tid;
    if (r >= p.out_f) return;
    uint slot = tgid.y;
    uint eid = eids[slot];
    if (eid == 0xFFFFFFFFu) return;
    device const uint2* dc = d_codes + uint64_t(eid) * p.exp_stride_u2;
    device const half*  dl = d_lut8 + slot * (p.nc4 * 2048u);
    float acc = 0.0f;
    uint g = 0;
    for (; g + 3u < p.nc4; g += 4u) {
        uint2 p0 = dc[uint64_t(g + 0u) * p.out_f + r];
        uint2 p1 = dc[uint64_t(g + 1u) * p.out_f + r];
        uint2 p2 = dc[uint64_t(g + 2u) * p.out_f + r];
        uint2 p3 = dc[uint64_t(g + 3u) * p.out_f + r];
        device const half* l0 = dl + g * 2048u;
        acc += float((lut4_h(l0, p0) + lut4_h(l0 + 2048u, p1)) + (lut4_h(l0 + 4096u, p2) + lut4_h(l0 + 6144u, p3)));
    }
    for (; g < p.nc4; ++g) acc += float(lut4_h(dl + g * 2048u, dc[uint64_t(g) * p.out_f + r]));
    parts8[slot * p.out_f + r] = acc * float(d_ao[uint64_t(eid) * p.out_f + r]) * ewts[slot];
}

// ============================================================================
// F3BM v2: 1-Codebook (1.01 b/w) MoE Decode Kernels (Half Bytes, Half Gathers)
// ============================================================================

inline half lut4_1cb_h(device const half* l, uint pk) {
    return (l[         pk        & 0xFFu] + l[256u + ((pk >>  8) & 0xFFu)])
         + (l[512u + ((pk >> 16) & 0xFFu)] + l[768u + ((pk >> 24) & 0xFFu)]);
}

kernel void build_lut_2_1cb(
    device const float4* x4   [[buffer(0)]],
    device const half4*  ix0  [[buffer(1)]], device const half4* cb0 [[buffer(2)]], device half* lut0 [[buffer(3)]],
    device const half4*  ix1  [[buffer(4)]], device const half4* cb1 [[buffer(5)]], device half* lut1 [[buffer(6)]],
    constant BuildP& p        [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, which = tgid.z;
    device const half4* ix  = (which == 0u) ? ix0  : ix1;
    device const half4* cb  = (which == 0u) ? cb0  : cb1;
    device half*        lut = (which == 0u) ? lut0 : lut1;
    if (tid < 8u) { uint i4 = c4 * 8u + tid; xs[tid] = half4(x4[i4] * float4(ix[i4])); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ci = tid * 2u;
    half4 k0 = cb[ci], k1 = cb[ci + 1u];
    uint base = c4 * 1024u + tid;
    lut[base +   0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut[base + 256u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut[base + 512u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut[base + 768u] = dot(xs[6], k0) + dot(xs[7], k1);
}

kernel void build_lut_moe_down_1cb(
    device const float4* x8   [[buffer(0)]],
    device const half4*  ix4  [[buffer(1)]],
    device const half4*  cb4  [[buffer(2)]],
    device const uint*   eids [[buffer(3)]],
    device half*         lut8 [[buffer(4)]],
    constant BuildP& p        [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, slot = tgid.z;
    uint eid = eids[slot];
    uint in_f4 = p.in_f >> 2;
    if (tid < 8u) {
        uint i4 = c4 * 8u + tid;
        xs[tid] = half4(x8[slot * in_f4 + i4] * float4(ix4[eid * in_f4 + i4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint64_t ci = (uint64_t(eid) * 256u + tid) * 2u;
    half4 k0 = cb4[ci], k1 = cb4[ci + 1u];
    uint base = (slot * p.nc + c4 * 4u) * 256u + tid;
    lut8[base +   0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut8[base + 256u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut8[base + 512u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut8[base + 768u] = dot(xs[6], k0) + dot(xs[7], k1);
}

// 1-Codebook Split-Loop Direct L1/L2 Gate+Up+SwiGLU (128 KB LUT fits in L1!)
kernel void moe_gate_up_swiglu_1cb(
    device const uint*  g_codes [[buffer(0)]],
    device const uint*  u_codes [[buffer(1)]],
    device const half*  g_lut   [[buffer(2)]],
    device const half*  u_lut   [[buffer(3)]],
    device const half*  g_ao    [[buffer(4)]],
    device const half*  u_ao    [[buffer(5)]],
    device const uint*  eids    [[buffer(6)]],
    device float*       h_mid   [[buffer(7)]],
    constant MoeGUP& p          [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 64u + tid;
    if (r >= p.inter) return;
    uint slot = tgid.y;
    uint eid = eids[slot];
    device const uint* gc = g_codes + uint64_t(eid) * p.exp_stride_u2;
    float ga = 0.0f;
    uint g = 0;
    for (; g + 3u < p.nc4; g += 4u) {
        uint p0 = gc[uint64_t(g + 0u) * p.inter + r];
        uint p1 = gc[uint64_t(g + 1u) * p.inter + r];
        uint p2 = gc[uint64_t(g + 2u) * p.inter + r];
        uint p3 = gc[uint64_t(g + 3u) * p.inter + r];
        device const half* l0 = g_lut + g * 1024u;
        ga += float((lut4_1cb_h(l0, p0) + lut4_1cb_h(l0 + 1024u, p1)) + (lut4_1cb_h(l0 + 2048u, p2) + lut4_1cb_h(l0 + 3072u, p3)));
    }
    for (; g < p.nc4; ++g) ga += float(lut4_1cb_h(g_lut + g * 1024u, gc[uint64_t(g) * p.inter + r]));

    device const uint* uc = u_codes + uint64_t(eid) * p.exp_stride_u2;
    float ua = 0.0f;
    g = 0;
    for (; g + 3u < p.nc4; g += 4u) {
        uint p0 = uc[uint64_t(g + 0u) * p.inter + r];
        uint p1 = uc[uint64_t(g + 1u) * p.inter + r];
        uint p2 = uc[uint64_t(g + 2u) * p.inter + r];
        uint p3 = uc[uint64_t(g + 3u) * p.inter + r];
        device const half* l0 = u_lut + g * 1024u;
        ua += float((lut4_1cb_h(l0, p0) + lut4_1cb_h(l0 + 1024u, p1)) + (lut4_1cb_h(l0 + 2048u, p2) + lut4_1cb_h(l0 + 3072u, p3)));
    }
    for (; g < p.nc4; ++g) ua += float(lut4_1cb_h(u_lut + g * 1024u, uc[uint64_t(g) * p.inter + r]));

    ga *= float(g_ao[uint64_t(eid) * p.inter + r]);
    ua *= float(u_ao[uint64_t(eid) * p.inter + r]);
    h_mid[slot * p.inter + r] = (ga / (1.0f + exp(-ga))) * ua;
}

// 1-Codebook Direct L1/L2 MoE Down (48 KB LUT per expert fits in L1!)
kernel void moe_down_l1_1cb(
    device const uint*  d_codes [[buffer(0)]],
    device const half*  d_lut8  [[buffer(1)]],
    device const half*  d_ao    [[buffer(2)]],
    device const uint*  eids    [[buffer(3)]],
    device const float* ewts    [[buffer(4)]],
    device float*       parts8  [[buffer(5)]],
    constant MoeDnP& p          [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 128u + tid;
    if (r >= p.out_f) return;
    uint slot = tgid.y;
    uint eid = eids[slot];
    device const uint* dc = d_codes + uint64_t(eid) * p.exp_stride_u2;
    device const half* dl = d_lut8 + slot * (p.nc4 * 1024u);
    float acc = 0.0f;
    uint g = 0;
    for (; g + 3u < p.nc4; g += 4u) {
        uint p0 = dc[uint64_t(g + 0u) * p.out_f + r];
        uint p1 = dc[uint64_t(g + 1u) * p.out_f + r];
        uint p2 = dc[uint64_t(g + 2u) * p.out_f + r];
        uint p3 = dc[uint64_t(g + 3u) * p.out_f + r];
        device const half* l0 = dl + g * 1024u;
        acc += float((lut4_1cb_h(l0, p0) + lut4_1cb_h(l0 + 1024u, p1)) + (lut4_1cb_h(l0 + 2048u, p2) + lut4_1cb_h(l0 + 3072u, p3)));
    }
    for (; g < p.nc4; ++g) acc += float(lut4_1cb_h(dl + g * 1024u, dc[uint64_t(g) * p.out_f + r]));
    parts8[slot * p.out_f + r] = acc * float(d_ao[uint64_t(eid) * p.out_f + r]) * ewts[slot];
}

// ============================================================================
// F3BM v3: 1.50 b/w (8+4-bit Asymmetric Split-Codebook) MoE Decode Kernels
// ============================================================================

inline half lut4_15b_h(device const half* l0, threadgroup const half* l1, uint pk0, uint pk1) {
    return ((l0[         pk0        & 0xFFu] + l1[        pk1        & 0xFu])
          + (l0[256u + ((pk0 >>  8) & 0xFFu)] + l1[16u + ((pk1 >>  4) & 0xFu)]))
         + ((l0[512u + ((pk0 >> 16) & 0xFFu)] + l1[32u + ((pk1 >>  8) & 0xFu)])
          + (l0[768u + ((pk0 >> 24) & 0xFFu)] + l1[48u + ((pk1 >> 12) & 0xFu)]));
}

kernel void build_lut_2_15b(
    device const float4* x4   [[buffer(0)]],
    device const half4*  ix0  [[buffer(1)]], device const half4* cb0 [[buffer(2)]], device half* lut0 [[buffer(3)]],
    device const half4*  ix1  [[buffer(4)]], device const half4* cb1 [[buffer(5)]], device half* lut1 [[buffer(6)]],
    constant BuildP& p        [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, which = tgid.z;
    device const half4* ix  = (which == 0u) ? ix0  : ix1;
    device const half4* cb  = (which == 0u) ? cb0  : cb1;
    device half*        lut = (which == 0u) ? lut0 : lut1;
    if (tid < 8u) { uint i4 = c4 * 8u + tid; xs[tid] = half4(x4[i4] * float4(ix[i4])); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ci = tid * 2u;
    half4 k0 = cb[ci], k1 = cb[ci + 1u];
    uint base0 = c4 * 1024u + tid;
    lut[base0 +   0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut[base0 + 256u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut[base0 + 512u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut[base0 + 768u] = dot(xs[6], k0) + dot(xs[7], k1);
    if (tid < 16u) {
        uint ci1 = (256u + tid) * 2u;
        half4 r0 = cb[ci1], r1 = cb[ci1 + 1u];
        uint base1 = p.nc * 256u + c4 * 64u + tid;
        lut[base1 +  0u] = dot(xs[0], r0) + dot(xs[1], r1);
        lut[base1 + 16u] = dot(xs[2], r0) + dot(xs[3], r1);
        lut[base1 + 32u] = dot(xs[4], r0) + dot(xs[5], r1);
        lut[base1 + 48u] = dot(xs[6], r0) + dot(xs[7], r1);
    }
}

kernel void build_lut_moe_down_15b(
    device const float4* x8   [[buffer(0)]],
    device const half4*  ix4  [[buffer(1)]],
    device const half4*  cb4  [[buffer(2)]],
    device const uint*   eids [[buffer(3)]],
    device half*         lut8 [[buffer(4)]],
    constant BuildP& p        [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, slot = tgid.z;
    uint eid = eids[slot];
    uint in_f4 = p.in_f >> 2;
    if (tid < 8u) {
        uint i4 = c4 * 8u + tid;
        xs[tid] = half4(x8[slot * in_f4 + i4] * float4(ix4[eid * in_f4 + i4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint64_t e_cb_base = uint64_t(eid) * 544u; // 272 centroids x 2 half4
    uint64_t ci = e_cb_base + tid * 2u;
    half4 k0 = cb4[ci], k1 = cb4[ci + 1u];
    uint slot_base = slot * 32768u;
    uint base0 = slot_base + c4 * 1024u + tid;
    lut8[base0 +   0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut8[base0 + 256u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut8[base0 + 512u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut8[base0 + 768u] = dot(xs[6], k0) + dot(xs[7], k1);
    if (tid < 16u) {
        uint64_t ci1 = e_cb_base + (256u + tid) * 2u;
        half4 r0 = cb4[ci1], r1 = cb4[ci1 + 1u];
        uint base1 = slot_base + p.nc * 256u + c4 * 64u + tid;
        lut8[base1 +  0u] = dot(xs[0], r0) + dot(xs[1], r1);
        lut8[base1 + 16u] = dot(xs[2], r0) + dot(xs[3], r1);
        lut8[base1 + 32u] = dot(xs[4], r0) + dot(xs[5], r1);
        lut8[base1 + 48u] = dot(xs[6], r0) + dot(xs[7], r1);
    }
}

// 1.50 b/w Split-Loop Gate+Up+SwiGLU: 128 KB lut0 in L1 + 8 KB lut1 pinned in SRAM!
kernel void moe_gate_up_swiglu_15b(
    device const uint*   g_c0    [[buffer(0)]],
    device const uint*   u_c0    [[buffer(1)]],
    device const half*   g_lut   [[buffer(2)]],
    device const half*   u_lut   [[buffer(3)]],
    device const half*   g_ao    [[buffer(4)]],
    device const half*   u_ao    [[buffer(5)]],
    device const uint*   eids    [[buffer(6)]],
    device float*        h_mid   [[buffer(7)]],
    constant MoeGUP& p           [[buffer(8)]],
    device const ushort* g_c1    [[buffer(9)]],
    device const ushort* u_c1    [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half s_lut1[4096]; // 8 KB for 256 chunks x 16 entries
    uint r = tgid.x * 64u + tid;
    bool active = (r < p.inter);
    uint slot = tgid.y;
    uint eid = eids[slot];
    uint n1_h4 = p.nc4 * 16u;

    // Load Gate 8 KB lut1 into SRAM
    device const half4* gl1_src = (device const half4*)(g_lut + p.nc4 * 1024u);
    threadgroup half4*  sl1_dst = (threadgroup half4*)s_lut1;
    for (uint i = tid; i < n1_h4; i += 64u) sl1_dst[i] = gl1_src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ga = 0.0f;
    if (active) {
        device const uint*   gc0 = g_c0 + uint64_t(eid) * p.exp_stride_u2;
        device const ushort* gc1 = g_c1 + uint64_t(eid) * p.exp_stride_u2;
        uint g = 0;
        for (; g + 3u < p.nc4; g += 4u) {
            uint64_t o0 = uint64_t(g + 0u) * p.inter + r;
            uint64_t o1 = uint64_t(g + 1u) * p.inter + r;
            uint64_t o2 = uint64_t(g + 2u) * p.inter + r;
            uint64_t o3 = uint64_t(g + 3u) * p.inter + r;
            uint p0 = gc0[o0], p1 = gc0[o1], p2 = gc0[o2], p3 = gc0[o3];
            uint q0 = uint(gc1[o0]), q1 = uint(gc1[o1]), q2 = uint(gc1[o2]), q3 = uint(gc1[o3]);
            device const half*      l0 = g_lut  + g * 1024u;
            threadgroup const half* l1 = s_lut1 + g * 64u;
            ga += float((lut4_15b_h(l0, l1, p0, q0) + lut4_15b_h(l0 + 1024u, l1 + 64u, p1, q1))
                      + (lut4_15b_h(l0 + 2048u, l1 + 128u, p2, q2) + lut4_15b_h(l0 + 3072u, l1 + 192u, p3, q3)));
        }
        for (; g < p.nc4; ++g) {
            uint64_t og = uint64_t(g) * p.inter + r;
            ga += float(lut4_15b_h(g_lut + g * 1024u, s_lut1 + g * 64u, gc0[og], uint(gc1[og])));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Load Up 8 KB lut1 into the same SRAM buffer
    device const half4* ul1_src = (device const half4*)(u_lut + p.nc4 * 1024u);
    for (uint i = tid; i < n1_h4; i += 64u) sl1_dst[i] = ul1_src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        device const uint*   uc0 = u_c0 + uint64_t(eid) * p.exp_stride_u2;
        device const ushort* uc1 = u_c1 + uint64_t(eid) * p.exp_stride_u2;
        float ua = 0.0f;
        uint g = 0;
        for (; g + 3u < p.nc4; g += 4u) {
            uint64_t o0 = uint64_t(g + 0u) * p.inter + r;
            uint64_t o1 = uint64_t(g + 1u) * p.inter + r;
            uint64_t o2 = uint64_t(g + 2u) * p.inter + r;
            uint64_t o3 = uint64_t(g + 3u) * p.inter + r;
            uint p0 = uc0[o0], p1 = uc0[o1], p2 = uc0[o2], p3 = uc0[o3];
            uint q0 = uint(uc1[o0]), q1 = uint(uc1[o1]), q2 = uint(uc1[o2]), q3 = uint(uc1[o3]);
            device const half*      l0 = u_lut  + g * 1024u;
            threadgroup const half* l1 = s_lut1 + g * 64u;
            ua += float((lut4_15b_h(l0, l1, p0, q0) + lut4_15b_h(l0 + 1024u, l1 + 64u, p1, q1))
                      + (lut4_15b_h(l0 + 2048u, l1 + 128u, p2, q2) + lut4_15b_h(l0 + 3072u, l1 + 192u, p3, q3)));
        }
        for (; g < p.nc4; ++g) {
            uint64_t og = uint64_t(g) * p.inter + r;
            ua += float(lut4_15b_h(u_lut + g * 1024u, s_lut1 + g * 64u, uc0[og], uint(uc1[og])));
        }
        ga *= float(g_ao[uint64_t(eid) * p.inter + r]);
        ua *= float(u_ao[uint64_t(eid) * p.inter + r]);
        h_mid[slot * p.inter + r] = (ga / (1.0f + exp(-ga))) * ua;
    }
}

// 1.50 b/w MoE Down: 48 KB lut0 in L1 + 3 KB lut1 pinned in SRAM!
kernel void moe_down_l1_15b(
    device const uint*   d_c0    [[buffer(0)]],
    device const half*   d_lut8  [[buffer(1)]],
    device const half*   d_ao    [[buffer(2)]],
    device const uint*   eids    [[buffer(3)]],
    device const float*  ewts    [[buffer(4)]],
    device float*        parts8  [[buffer(5)]],
    constant MoeDnP& p           [[buffer(6)]],
    device const ushort* d_c1    [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half s_lut1[1536]; // 3 KB for 96 chunks x 16 entries
    uint r = tgid.x * 128u + tid;
    bool active = (r < p.out_f);
    uint slot = tgid.y;
    uint eid = eids[slot];
    device const half* dl0 = d_lut8 + slot * 32768u;
    device const half4* dl1_src = (device const half4*)(dl0 + p.nc4 * 1024u);
    threadgroup half4*  sl1_dst = (threadgroup half4*)s_lut1;
    uint n1_h4 = p.nc4 * 16u; // 24 * 16 = 384 half4s
    for (uint i = tid; i < n1_h4; i += 128u) sl1_dst[i] = dl1_src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!active) return;
    device const uint*   dc0 = d_c0 + uint64_t(eid) * p.exp_stride_u2;
    device const ushort* dc1 = d_c1 + uint64_t(eid) * p.exp_stride_u2;
    float acc = 0.0f;
    uint g = 0;
    for (; g + 3u < p.nc4; g += 4u) {
        uint64_t o0 = uint64_t(g + 0u) * p.out_f + r;
        uint64_t o1 = uint64_t(g + 1u) * p.out_f + r;
        uint64_t o2 = uint64_t(g + 2u) * p.out_f + r;
        uint64_t o3 = uint64_t(g + 3u) * p.out_f + r;
        uint p0 = dc0[o0], p1 = dc0[o1], p2 = dc0[o2], p3 = dc0[o3];
        uint q0 = uint(dc1[o0]), q1 = uint(dc1[o1]), q2 = uint(dc1[o2]), q3 = uint(dc1[o3]);
        device const half*      l0 = dl0    + g * 1024u;
        threadgroup const half* l1 = s_lut1 + g * 64u;
        acc += float((lut4_15b_h(l0, l1, p0, q0) + lut4_15b_h(l0 + 1024u, l1 + 64u, p1, q1))
                   + (lut4_15b_h(l0 + 2048u, l1 + 128u, p2, q2) + lut4_15b_h(l0 + 3072u, l1 + 192u, p3, q3)));
    }
    for (; g < p.nc4; ++g) {
        uint64_t og = uint64_t(g) * p.out_f + r;
        acc += float(lut4_15b_h(dl0 + g * 1024u, s_lut1 + g * 64u, dc0[og], uint(dc1[og])));
    }
    parts8[slot * p.out_f + r] = acc * float(d_ao[uint64_t(eid) * p.out_f + r]) * ewts[slot];
}



kernel void moe_sum8_residual(
    device const float* parts8 [[buffer(0)]],
    device float*       hidden [[buffer(1)]],
    constant RedP& p           [[buffer(2)]],
    device const uint*  eids   [[buffer(3)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= p.out_f) return;
    float s = 0.0f;
    #pragma unroll
    for (uint e = 0; e < p.split_k; ++e) {
        if (eids[e] != 0xFFFFFFFFu) s += parts8[e * p.out_f + r];
    }
    hidden[r] += s;
}

kernel void lm_head_int8(
    device const float4* x4   [[buffer(0)]],
    device const char4*  w_q4 [[buffer(1)]],
    device const half*   w_sc [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant LmP& p           [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 8 + sg_id;
    if (row >= p.vocab) return;
    uint d4 = p.d >> 2, ng = p.d >> 5;
    device const char4* rq = w_q4 + uint64_t(row) * d4;
    device const half*  rs = w_sc + uint64_t(row) * ng;
    float acc = 0.0f;
    for (uint j = lane; j < d4; j += 32) acc += dot(float4(rq[j]) * float(rs[j >> 3]), x4[j]);
    float tot = simd_sum(acc);
    if (lane == 0) out[row] = tot;
}

// One-time startup GPU repack: group-32 INT8 lm_head (330.6 MB) -> group-32 symmetric INT4 (175.0 MB)
kernel void repack_lm_int8_to_int4(
    device const char* in_q   [[buffer(0)]],
    device const half* in_sc  [[buffer(1)]],
    device uchar*      out_q4 [[buffer(2)]],
    device half*       out_sc [[buffer(3)]],
    constant LmP& p           [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint g = gid.x, row = gid.y;
    uint ng = p.d >> 5;
    if (g >= ng || row >= p.vocab) return;
    uint64_t base32 = uint64_t(row) * p.d + g * 32u;
    uint64_t sc_idx = uint64_t(row) * ng + g;
    float sc8 = float(in_sc[sc_idx]);
    float mx = 0.0f;
    for (uint k = 0; k < 32u; ++k) mx = max(mx, abs(float(in_q[base32 + k]) * sc8));
    float sc4 = max(mx / 7.0f, 1e-6f);
    out_sc[sc_idx] = half(sc4);
    float inv4 = 1.0f / sc4;
    uint64_t out_base = uint64_t(row) * (p.d >> 1) + g * 16u;
    for (uint k = 0; k < 16u; ++k) {
        int q0 = clamp(int(rint(float(in_q[base32 + 2u * k     ]) * sc8 * inv4)), -8, 7) + 8;
        int q1 = clamp(int(rint(float(in_q[base32 + 2u * k + 1u]) * sc8 * inv4)), -8, 7) + 8;
        out_q4[out_base + k] = uchar((q0 & 0xFu) | ((q1 & 0xFu) << 4));
    }
}


struct Q4MatP { uint out_f; uint in_f; uint T; uint add_res; };
struct Q4QkvP { uint q_out; uint kv_out; uint in_f; uint pad; };

kernel void q4_qkv_matvec(
    device const float4* x4    [[buffer(0)]],
    device const uint*   q_q4  [[buffer(1)]],
    device const half*   q_sc  [[buffer(2)]],
    device float*        out_q [[buffer(3)]],
    device const uint*   k_q4  [[buffer(4)]],
    device const half*   k_sc  [[buffer(5)]],
    device float*        out_k [[buffer(6)]],
    device const uint*   v_q4  [[buffer(7)]],
    device const half*   v_sc  [[buffer(8)]],
    device float*        out_v [[buffer(9)]],
    constant Q4QkvP& p         [[buffer(10)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint q_tgs  = (p.q_out + 7u) >> 3;
    uint kv_tgs = (p.kv_out + 7u) >> 3;
    device const uint* w_q4;
    device const half* w_sc;
    device float* out_buf;
    uint row, max_row;
    if (tgid < q_tgs) {
        w_q4 = q_q4; w_sc = q_sc; out_buf = out_q;
        row = tgid * 8u + sg_id; max_row = p.q_out;
    } else if (tgid < q_tgs + kv_tgs) {
        w_q4 = k_q4; w_sc = k_sc; out_buf = out_k;
        row = (tgid - q_tgs) * 8u + sg_id; max_row = p.kv_out;
    } else {
        w_q4 = v_q4; w_sc = v_sc; out_buf = out_v;
        row = (tgid - q_tgs - kv_tgs) * 8u + sg_id; max_row = p.kv_out;
    }
    if (row >= max_row) return;
    uint d8 = p.in_f >> 3, ng = p.in_f >> 5;
    device const uint* rq = w_q4 + uint64_t(row) * d8;
    device const half* rs = w_sc + uint64_t(row) * ng;
    float acc = 0.0f;
    for (uint j = lane; j < d8; j += 32u) {
        uint pk = rq[j];
        float sc = float(rs[j >> 2]);
        float4 w0 = float4(float(int((pk >>  0) & 0xFu) - 8), float(int((pk >>  4) & 0xFu) - 8),
                           float(int((pk >>  8) & 0xFu) - 8), float(int((pk >> 12) & 0xFu) - 8));
        float4 w1 = float4(float(int((pk >> 16) & 0xFu) - 8), float(int((pk >> 20) & 0xFu) - 8),
                           float(int((pk >> 24) & 0xFu) - 8), float(int((pk >> 28) & 0xFu) - 8));
        acc += (dot(w0, x4[2u * j]) + dot(w1, x4[2u * j + 1u])) * sc;
    }
    float tot = simd_sum(acc);
    if (lane == 0u) out_buf[row] = tot;
}

kernel void q4_matvec(
    device const float4* x4   [[buffer(0)]],
    device const uint*   w_q4 [[buffer(1)]],
    device const half*   w_sc [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant Q4MatP& p        [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 8u + sg_id;
    if (row >= p.out_f) return;
    uint d8 = p.in_f >> 3, ng = p.in_f >> 5;
    device const uint* rq = w_q4 + uint64_t(row) * d8;
    device const half* rs = w_sc + uint64_t(row) * ng;
    float acc = 0.0f;
    for (uint j = lane; j < d8; j += 32u) {
        uint pk = rq[j];
        float sc = float(rs[j >> 2]);
        float4 w0 = float4(float(int((pk >>  0) & 0xFu) - 8), float(int((pk >>  4) & 0xFu) - 8),
                           float(int((pk >>  8) & 0xFu) - 8), float(int((pk >> 12) & 0xFu) - 8));
        float4 w1 = float4(float(int((pk >> 16) & 0xFu) - 8), float(int((pk >> 20) & 0xFu) - 8),
                           float(int((pk >> 24) & 0xFu) - 8), float(int((pk >> 28) & 0xFu) - 8));
        acc += (dot(w0, x4[2u * j]) + dot(w1, x4[2u * j + 1u])) * sc;
    }
    float tot = simd_sum(acc);
    if (lane == 0u) {
        if (p.add_res != 0u) out[row] += tot;
        else out[row] = tot;
    }
}

kernel void q4_gemm_batched(
    device const float4* x4   [[buffer(0)]],
    device const uint*   w_q4 [[buffer(1)]],
    device const half*   w_sc [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant Q4MatP& p        [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid.x * 8u + sg_id;
    uint t0  = tgid.y * 8u;
    if (row >= p.out_f || t0 >= p.T) return;
    uint nt = min(8u, p.T - t0);
    uint d4 = p.in_f >> 2, d8 = p.in_f >> 3, ng = p.in_f >> 5;
    device const uint* rq = w_q4 + uint64_t(row) * d8;
    device const half* rs = w_sc + uint64_t(row) * ng;

    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (nt == 8u) {
        device const float4* x0 = x4 + uint64_t(t0 + 0u) * d4;
        device const float4* x1 = x4 + uint64_t(t0 + 1u) * d4;
        device const float4* x2 = x4 + uint64_t(t0 + 2u) * d4;
        device const float4* x3 = x4 + uint64_t(t0 + 3u) * d4;
        device const float4* x4p = x4 + uint64_t(t0 + 4u) * d4;
        device const float4* x5 = x4 + uint64_t(t0 + 5u) * d4;
        device const float4* x6 = x4 + uint64_t(t0 + 6u) * d4;
        device const float4* x7 = x4 + uint64_t(t0 + 7u) * d4;
        for (uint j = lane; j < d8; j += 32u) {
            uint pk = rq[j];
            float sc = float(rs[j >> 2]);
            float4 w0 = float4(float(int((pk >>  0) & 0xFu) - 8), float(int((pk >>  4) & 0xFu) - 8),
                               float(int((pk >>  8) & 0xFu) - 8), float(int((pk >> 12) & 0xFu) - 8)) * sc;
            float4 w1 = float4(float(int((pk >> 16) & 0xFu) - 8), float(int((pk >> 20) & 0xFu) - 8),
                               float(int((pk >> 24) & 0xFu) - 8), float(int((pk >> 28) & 0xFu) - 8)) * sc;
            uint j0 = 2u * j, j1 = j0 + 1u;
            a[0] += dot(w0, x0[j0])  + dot(w1, x0[j1]);
            a[1] += dot(w0, x1[j0])  + dot(w1, x1[j1]);
            a[2] += dot(w0, x2[j0])  + dot(w1, x2[j1]);
            a[3] += dot(w0, x3[j0])  + dot(w1, x3[j1]);
            a[4] += dot(w0, x4p[j0]) + dot(w1, x4p[j1]);
            a[5] += dot(w0, x5[j0])  + dot(w1, x5[j1]);
            a[6] += dot(w0, x6[j0])  + dot(w1, x6[j1]);
            a[7] += dot(w0, x7[j0])  + dot(w1, x7[j1]);
        }
    } else {
        for (uint j = lane; j < d8; j += 32u) {
            uint pk = rq[j];
            float sc = float(rs[j >> 2]);
            float4 w0 = float4(float(int((pk >>  0) & 0xFu) - 8), float(int((pk >>  4) & 0xFu) - 8),
                               float(int((pk >>  8) & 0xFu) - 8), float(int((pk >> 12) & 0xFu) - 8)) * sc;
            float4 w1 = float4(float(int((pk >> 16) & 0xFu) - 8), float(int((pk >> 20) & 0xFu) - 8),
                               float(int((pk >> 24) & 0xFu) - 8), float(int((pk >> 28) & 0xFu) - 8)) * sc;
            uint j0 = 2u * j, j1 = j0 + 1u;
            for (uint ti = 0u; ti < nt; ++ti) {
                device const float4* xt = x4 + uint64_t(t0 + ti) * d4;
                a[ti] += dot(w0, xt[j0]) + dot(w1, xt[j1]);
            }
        }
    }
    for (uint ti = 0u; ti < nt; ++ti) {
        float tot = simd_sum(a[ti]);
        if (lane == 0u) {
            uint64_t dst = uint64_t(t0 + ti) * p.out_f + row;
            if (p.add_res != 0u) out[dst] += tot;
            else out[dst] = tot;
        }
    }
}

kernel void lm_head_int4(
    device const float4* x4    [[buffer(0)]],
    device const uint*   w_q4  [[buffer(1)]], // 8 int4 nibbles per uint32
    device const half*   w_sc  [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant LmP& p            [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 8u + sg_id;
    if (row >= p.vocab) return;
    uint d8 = p.d >> 3, ng = p.d >> 5;
    device const uint* rq = w_q4 + uint64_t(row) * d8;
    device const half* rs = w_sc + uint64_t(row) * ng;
    float acc = 0.0f;
    for (uint j = lane; j < d8; j += 32u) {
        uint pk = rq[j];
        float sc = float(rs[j >> 2]);
        float4 w0 = float4(float(int((pk >>  0) & 0xFu) - 8), float(int((pk >>  4) & 0xFu) - 8),
                           float(int((pk >>  8) & 0xFu) - 8), float(int((pk >> 12) & 0xFu) - 8));
        float4 w1 = float4(float(int((pk >> 16) & 0xFu) - 8), float(int((pk >> 20) & 0xFu) - 8),
                           float(int((pk >> 24) & 0xFu) - 8), float(int((pk >> 28) & 0xFu) - 8));
        acc += (dot(w0, x4[2u * j]) + dot(w1, x4[2u * j + 1u])) * sc;
    }
    float tot = simd_sum(acc);
    if (lane == 0u) out[row] = tot;
}

kernel void lm_head_int4_batched(
    device const float4* x4    [[buffer(0)]],
    device const uint*   w_q4  [[buffer(1)]],
    device const half*   w_sc  [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant LmBatP& p         [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 8u + sg_id;
    if (row >= p.vocab) return;
    uint d4 = p.d >> 2, d8 = p.d >> 3, ng = p.d >> 5;
    device const uint* rq = w_q4 + uint64_t(row) * d8;
    device const half* rs = w_sc + uint64_t(row) * ng;
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;
    uint T = min(p.T, 8u);
    for (uint j = lane; j < d8; j += 32u) {
        uint pk = rq[j];
        float sc = float(rs[j >> 2]);
        float4 w0 = float4(float(int((pk >>  0) & 0xFu) - 8), float(int((pk >>  4) & 0xFu) - 8),
                           float(int((pk >>  8) & 0xFu) - 8), float(int((pk >> 12) & 0xFu) - 8)) * sc;
        float4 w1 = float4(float(int((pk >> 16) & 0xFu) - 8), float(int((pk >> 20) & 0xFu) - 8),
                           float(int((pk >> 24) & 0xFu) - 8), float(int((pk >> 28) & 0xFu) - 8)) * sc;
        uint j2 = 2u * j;
        a0 += dot(w0, x4[j2]) + dot(w1, x4[j2 + 1u]);
        if (T > 1u) a1 += dot(w0, x4[1u * d4 + j2]) + dot(w1, x4[1u * d4 + j2 + 1u]);
        if (T > 2u) a2 += dot(w0, x4[2u * d4 + j2]) + dot(w1, x4[2u * d4 + j2 + 1u]);
        if (T > 3u) a3 += dot(w0, x4[3u * d4 + j2]) + dot(w1, x4[3u * d4 + j2 + 1u]);
        if (T > 4u) a4 += dot(w0, x4[4u * d4 + j2]) + dot(w1, x4[4u * d4 + j2 + 1u]);
        if (T > 5u) a5 += dot(w0, x4[5u * d4 + j2]) + dot(w1, x4[5u * d4 + j2 + 1u]);
        if (T > 6u) a6 += dot(w0, x4[6u * d4 + j2]) + dot(w1, x4[6u * d4 + j2 + 1u]);
        if (T > 7u) a7 += dot(w0, x4[7u * d4 + j2]) + dot(w1, x4[7u * d4 + j2 + 1u]);
    }
    float s0 = simd_sum(a0); if (lane == 0u) out[row] = s0;
    if (T > 1u) { float s = simd_sum(a1); if (lane == 0u) out[1u * p.vocab + row] = s; }
    if (T > 2u) { float s = simd_sum(a2); if (lane == 0u) out[2u * p.vocab + row] = s; }
    if (T > 3u) { float s = simd_sum(a3); if (lane == 0u) out[3u * p.vocab + row] = s; }
    if (T > 4u) { float s = simd_sum(a4); if (lane == 0u) out[4u * p.vocab + row] = s; }
    if (T > 5u) { float s = simd_sum(a5); if (lane == 0u) out[5u * p.vocab + row] = s; }
    if (T > 6u) { float s = simd_sum(a6); if (lane == 0u) out[6u * p.vocab + row] = s; }
    if (T > 7u) { float s = simd_sum(a7); if (lane == 0u) out[7u * p.vocab + row] = s; }
}

kernel void lm_head_int8_batched(
    device const float4* x4   [[buffer(0)]],
    device const char4*  w_q4 [[buffer(1)]],
    device const half*   w_sc [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant LmBatP& p        [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 8u + sg_id;
    if (row >= p.vocab) return;
    uint d4 = p.d >> 2, ng = p.d >> 5;
    device const char4* rq = w_q4 + uint64_t(row) * d4;
    device const half*  rs = w_sc + uint64_t(row) * ng;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint T = min(p.T, 8u);
    for (uint j = lane; j < d4; j += 32u) {
        float4 w = float4(rq[j]) * float(rs[j >> 3]);
        for (uint t = 0u; t < T; ++t) {
            acc[t] += dot(w, x4[uint64_t(t) * d4 + j]);
        }
    }
    for (uint t = 0u; t < T; ++t) {
        float tot = simd_sum(acc[t]);
        if (lane == 0u) out[uint64_t(t) * p.vocab + row] = tot;
    }
}


// v11: 2-Stage In-Command-Buffer GPU Argmax (eliminates 608 KB CPU logit scan!)
kernel void argmax_f32_stage1(
    device const float* logits   [[buffer(0)]],
    device float*       part_val [[buffer(1)]],
    device uint*        part_idx [[buffer(2)]],
    constant LmP& p              [[buffer(3)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    float bv = -1e38f;
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tgid * 256u + tid; i < p.vocab; i += 128u * 256u) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    float sm = simd_max(bv);
    uint  ci = (bv == sm) ? bi : 0xFFFFFFFFu;
    uint  si = simd_min(ci);
    if (lane == 0u) { sg_v[sg_id] = sm; sg_i[sg_id] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = sg_v[0]; uint gi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) { gv = sg_v[s]; gi = sg_i[s]; }
        }
        part_val[tgid] = gv;
        part_idx[tgid] = gi;
    }
}

kernel void argmax_f32_stage2(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device uint*        out_id   [[buffer(2)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_v[4];
    threadgroup uint  sg_i[4];
    float bv = part_val[tid];
    uint  bi = part_idx[tid];
    float sm = simd_max(bv);
    uint  ci = (bv == sm) ? bi : 0xFFFFFFFFu;
    uint  si = simd_min(ci);
    if (lane == 0u) { sg_v[sg_id] = sm; sg_i[sg_id] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = sg_v[0]; uint gi = sg_i[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) { gv = sg_v[s]; gi = sg_i[s]; }
        }
        out_id[0] = gi;
    }
}

// ============================================================================
// Batched Prefill Kernels (T <= 64, 8 KB SRAM Codebook + Apple M4 AMX)
// ============================================================================

kernel void embed_int8_batched(
    device const char* emb_q   [[buffer(0)]],
    device const half* emb_sc  [[buffer(1)]],
    device const uint* tok_ids [[buffer(2)]],
    device float*      out     [[buffer(3)]],
    constant EmbBatP& p        [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x, t = gid.y;
    if (i >= p.d || t >= p.T) return;
    uint64_t row = uint64_t(tok_ids[t]);
    out[uint64_t(t) * p.d + i] = float(emb_q[row * p.d + i]) * float(emb_sc[row * (p.d >> 5) + (i >> 5)]);
}

kernel void rms_norm_batched(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant NormP& p     [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sum[8];
    uint t = tgid.y;
    device const float* xt = x + uint64_t(t) * p.d;
    device float*       yt = y + uint64_t(t) * p.d;
    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256) { float v = xt[i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) sg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < 8; ++s) tot += sg_sum[s];
        sg_sum[0] = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_sum[0];
    for (uint i = tid; i < p.d; i += 256) yt[i] = xt[i] * inv * w[i];
}

// Overflow-proof per-token dynamic FP16 prescaler: x_half[t, i] = half(x[t, i] * ix[i] / sc[t])
kernel void prep_x_fp16(
    device const float* x   [[buffer(0)]],
    device const half*  ix  [[buffer(1)]],
    device half*        xh  [[buffer(2)]],
    device float*       xsc [[buffer(3)]],
    constant PrepXP& p      [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_mx[8];
    uint t = tgid;
    device const float* xt = x + uint64_t(t) * p.in_f;
    device half*        yh = xh + uint64_t(t) * p.in_f;
    float mx = 0.0f;
    for (uint i = tid; i < p.in_f; i += 256) {
        mx = max(mx, abs(xt[i] * float(ix[i])));
    }
    mx = simd_max(mx);
    if (lane == 0) sg_mx[sg_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = 0.0f;
        for (uint s = 0; s < 8; ++s) m = max(m, sg_mx[s]);
        float sc = (m > 4096.0f) ? (m / 4096.0f) : 1.0f;
        sg_mx[0] = sc;
        xsc[t] = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = 1.0f / sg_mx[0];
    for (uint i = tid; i < p.in_f; i += 256) {
        yh[i] = half(xt[i] * float(ix[i]) * inv_sc);
    }
}

// Per-slot MoE down_proj prescaler using each slot's assigned expert's dn_ix
kernel void prep_x_fp16_moe_down(
    device const float* h_mid      [[buffer(0)]],
    device const half*  dn_ix      [[buffer(1)]],
    device const uint*  sorted_exp [[buffer(2)]],
    device half*        xh         [[buffer(3)]],
    device float*       xsc        [[buffer(4)]],
    constant PrepXP& p             [[buffer(5)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_mx[8];
    uint slot = tgid;
    uint eid = sorted_exp[slot];
    device const float* xt = h_mid + uint64_t(slot) * p.in_f;
    device const half*  ix = dn_ix + uint64_t(eid) * p.in_f;
    device half*        yh = xh + uint64_t(slot) * p.in_f;
    float mx = 0.0f;
    for (uint i = tid; i < p.in_f; i += 256) {
        mx = max(mx, abs(xt[i] * float(ix[i])));
    }
    mx = simd_max(mx);
    if (lane == 0) sg_mx[sg_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = 0.0f;
        for (uint s = 0; s < 8; ++s) m = max(m, sg_mx[s]);
        float sc = (m > 4096.0f) ? (m / 4096.0f) : 1.0f;
        sg_mx[0] = sc;
        xsc[slot] = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = 1.0f / sg_mx[0];
    for (uint i = tid; i < p.in_f; i += 256) {
        yh[i] = half(xt[i] * float(ix[i]) * inv_sc);
    }
}

// Dense Attention AMX GEMM: Y[T, out_f] = X[T, in_f] @ W[out_f, in_f]^T
// BM=32, BN=32, BK=32 | 128 threads (4 SGs) | 12.5 KB SRAM
kernel void lut_amx_gemm(
    device const uint2* codes4 [[buffer(0)]],
    device const half4* cb4    [[buffer(1)]],
    device const half*  ao     [[buffer(2)]],
    device const half4* xh4    [[buffer(3)]],
    device const float* xsc    [[buffer(4)]],
    device float*       out    [[buffer(5)]],
    constant GemmP& p          [[buffer(6)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_shared[1024]; // 4 KB s_out only (cb4 read straight from M4 L1 cache!)
    threadgroup half s_W[32 * 36];    // 2.25 KB
    threadgroup half s_X[32 * 36];    // 2.25 KB

    uint row_base = tgid.x * 32u;
    uint t_base   = tgid.y * 32u;
    uint in_f4    = p.in_f >> 2;
    uint sg_r     = sg_id >> 1; // 0..1 (16 rows each)
    uint sg_c     = sg_id & 1u; // 0..1 (16 cols each)

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_load = row_base + lane;
    uint k4 = tid & 7u;
    uint t0 = tid >> 3; // 0..15

    for (uint g = 0; g < p.nc4; ++g) {
        // 1. Dequantize 32x32 weight tile from 8 KB SRAM codebook
        uint2 pk = (r_load < p.out_f) ? codes4[uint64_t(g) * p.out_f + r_load] : uint2(0u);
        uint word = (sg_id < 2u) ? pk.x : pk.y;
        uint sh   = (sg_id & 1u) * 16u;
        uint c0   = (word >> sh) & 0xFFu;
        uint c1   = (word >> (sh + 8u)) & 0xFFu;
        half4 v0  = cb4[c0 * 2u]      + cb4[(256u + c1) * 2u];
        half4 v1  = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];
        threadgroup half4* wdst = (threadgroup half4*)(s_W + lane * 36u + sg_id * 8u);
        wdst[0] = v0; wdst[1] = v1;

        // 2. Load 32x32 prescaled FP16 activation tile
        uint tg0 = t_base + t0;
        uint tg1 = t_base + t0 + 16u;
        ((threadgroup half4*)(s_X + t0 * 36u))[k4]         = (tg0 < p.T) ? xh4[uint64_t(tg0) * in_f4 + g * 8u + k4] : half4(0.0h);
        ((threadgroup half4*)(s_X + (t0 + 16u) * 36u))[k4] = (tg1 < p.T) ? xh4[uint64_t(tg1) * in_f4 + g * 8u + k4] : half4(0.0h);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. AMX 4-step K=32 accumulation
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, s_W + (sg_r * 16u + 0u) * 36u + kk, 36);
            simdgroup_load(a1, s_W + (sg_r * 16u + 8u) * 36u + kk, 36);
            simdgroup_load(b0, s_X + (sg_c * 16u + 0u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b1, s_X + (sg_c * 16u + 8u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators into aliased s_shared (32x32 float = 4 KB)
    threadgroup float* s_out = (threadgroup float*)s_shared;
    simdgroup_store(acc00, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 0u), 32);
    simdgroup_store(acc01, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 8u), 32);
    simdgroup_store(acc10, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 0u), 32);
    simdgroup_store(acc11, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced write along out_f (32 lanes = 32 consecutive rows!)
    if (r_load < p.out_f) {
        float ao_v = float(ao[r_load]);
        for (uint n_loc = sg_id; n_loc < 32u; n_loc += 4u) {
            uint t_glob = t_base + n_loc;
            if (t_glob < p.T) {
                float val = s_out[lane * 32u + n_loc] * ao_v * xsc[t_glob];
                uint64_t idx = uint64_t(t_glob) * p.out_f + r_load;
                if (p.add_res != 0u) out[idx] += val; else out[idx] = val;
            }
        }
    }
}


// ============================================================================
// Small-T (T <= 8) Zero-Padding Direct Register-Dot Kernels (Speculative Verify)
// Eliminates BN=32 AMX padding (16x fewer FLOPs), 4x redundant code loads, & s_W!
// ============================================================================

inline void accum_chunk_smallT(
    half4 w0, half4 w1, threadgroup const half4* sX, uint k2, uint T,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3,
    thread float& a4, thread float& a5, thread float& a6, thread float& a7
) {
    a0 += float(dot(w0, sX[0u * 8u + k2]) + dot(w1, sX[0u * 8u + k2 + 1u]));
    if (T > 1u) a1 += float(dot(w0, sX[1u * 8u + k2]) + dot(w1, sX[1u * 8u + k2 + 1u]));
    if (T > 2u) a2 += float(dot(w0, sX[2u * 8u + k2]) + dot(w1, sX[2u * 8u + k2 + 1u]));
    if (T > 3u) a3 += float(dot(w0, sX[3u * 8u + k2]) + dot(w1, sX[3u * 8u + k2 + 1u]));
    if (T > 4u) a4 += float(dot(w0, sX[4u * 8u + k2]) + dot(w1, sX[4u * 8u + k2 + 1u]));
    if (T > 5u) a5 += float(dot(w0, sX[5u * 8u + k2]) + dot(w1, sX[5u * 8u + k2 + 1u]));
    if (T > 6u) a6 += float(dot(w0, sX[6u * 8u + k2]) + dot(w1, sX[6u * 8u + k2 + 1u]));
    if (T > 7u) a7 += float(dot(w0, sX[7u * 8u + k2]) + dot(w1, sX[7u * 8u + k2 + 1u]));
}

inline void write_dense_out(device float* out, uint64_t dst, float v, uint add_res) {
    if (add_res) out[dst] += v; else out[dst] = v;
}

kernel void lut_smallT_gemm(
    device const uint2* codes4 [[buffer(0)]],
    device const half4* cb4    [[buffer(1)]],
    device const half*  ao     [[buffer(2)]],
    device const half4* xh4    [[buffer(3)]],
    device const float* xsc    [[buffer(4)]],
    device float*       out    [[buffer(5)]],
    constant GemmP& p          [[buffer(6)]],
    uint  tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    // ZERO s_cb! Read 8 KB cb4 directly from M4 L1 cache (zero bank conflicts + 1 KB SRAM = max occupancy!)
    threadgroup half4 s_X[2][64];
    uint r = tgid * 128u + tid;
    bool active = (r < p.out_f);
    uint T = min(p.T, 8u);
    uint in_f4 = p.in_f >> 2;
    uint load_lim = T * 8u;
    uint lt = tid >> 3, lk = tid & 7u;

    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint g = 0u; g < p.nc4; ++g) {
        uint buf = g & 1u;
        if (tid < load_lim) s_X[buf][tid] = xh4[uint64_t(lt) * in_f4 + g * 8u + lk];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint2 pk = codes4[uint64_t(g) * p.out_f + r];
            threadgroup const half4* sX = s_X[buf];
            uint c0, c1; half4 w0, w1;

            c0 = pk.x & 0xFFu; c1 = (pk.x >> 8) & 0xFFu;
            w0 = cb4[c0 * 2u] + cb4[(256u + c1) * 2u];
            w1 = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 0u, T, a0, a1, a2, a3, a4, a5, a6, a7);

            c0 = (pk.x >> 16) & 0xFFu; c1 = (pk.x >> 24) & 0xFFu;
            w0 = cb4[c0 * 2u] + cb4[(256u + c1) * 2u];
            w1 = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 2u, T, a0, a1, a2, a3, a4, a5, a6, a7);

            c0 = pk.y & 0xFFu; c1 = (pk.y >> 8) & 0xFFu;
            w0 = cb4[c0 * 2u] + cb4[(256u + c1) * 2u];
            w1 = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 4u, T, a0, a1, a2, a3, a4, a5, a6, a7);

            c0 = (pk.y >> 16) & 0xFFu; c1 = (pk.y >> 24) & 0xFFu;
            w0 = cb4[c0 * 2u] + cb4[(256u + c1) * 2u];
            w1 = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 6u, T, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    }

    if (!active) return;
    float ao_v = float(ao[r]);
    write_dense_out(out, 0u * p.out_f + r, a0 * ao_v * xsc[0], p.add_res);
    if (T > 1u) write_dense_out(out, 1u * p.out_f + r, a1 * ao_v * xsc[1], p.add_res);
    if (T > 2u) write_dense_out(out, 2u * p.out_f + r, a2 * ao_v * xsc[2], p.add_res);
    if (T > 3u) write_dense_out(out, 3u * p.out_f + r, a3 * ao_v * xsc[3], p.add_res);
    if (T > 4u) write_dense_out(out, 4u * p.out_f + r, a4 * ao_v * xsc[4], p.add_res);
    if (T > 5u) write_dense_out(out, 5u * p.out_f + r, a5 * ao_v * xsc[5], p.add_res);
    if (T > 6u) write_dense_out(out, 6u * p.out_f + r, a6 * ao_v * xsc[6], p.add_res);
    if (T > 7u) write_dense_out(out, 7u * p.out_f + r, a7 * ao_v * xsc[7], p.add_res);
}

inline void write_gu_out(device float* h_mid, uint64_t dst, float v, uint mode) {
    if (mode == 0u) h_mid[dst] = v;
    else { float gv = h_mid[dst]; h_mid[dst] = (gv / (1.0f + exp(-gv))) * v; }
}

kernel void moe_gu_smallT(
    device const uint2* codes4     [[buffer(0)]],
    device const half4* cb4        [[buffer(1)]],
    device const half*  ao         [[buffer(2)]],
    device const half4* xh4        [[buffer(3)]],
    device const float* xsc        [[buffer(4)]],
    device const uint*  exp_count  [[buffer(5)]],
    device const uint*  exp_offset [[buffer(6)]],
    device const uint*  sorted_tok [[buffer(7)]],
    device float*       h_mid      [[buffer(8)]],
    constant MoeBmP& p             [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;

    threadgroup half4 s_X[2][64];
    threadgroup uint  s_tok[8];
    uint exp_off = exp_offset[eid];
    if (tid < cnt) s_tok[tid] = sorted_tok[exp_off + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = tgid.x * 128u + tid;
    bool active = (r < p.out_f);
    uint in_f4 = p.in_f >> 2;
    uint load_lim = cnt * 8u;
    uint lt = tid >> 3, lk = tid & 7u;
    uint my_tok = (tid < load_lim) ? s_tok[lt] : 0u;
    device const uint2* ec = codes4 + uint64_t(eid) * p.exp_stride_u2;

    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint g = 0u; g < p.nc4; ++g) {
        uint buf = g & 1u;
        if (tid < load_lim) s_X[buf][tid] = xh4[uint64_t(my_tok) * in_f4 + g * 8u + lk];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint2 pk = ec[uint64_t(g) * p.out_f + r];
            threadgroup const half4* sX = s_X[buf];
            uint c0, c1; half4 w0, w1;

            c0 = pk.x & 0xFFu; c1 = (pk.x >> 8) & 0xFFu;
            w0 = cb4[c0 * 2u] + cb4[(256u + c1) * 2u];
            w1 = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 0u, cnt, a0, a1, a2, a3, a4, a5, a6, a7);

            c0 = (pk.x >> 16) & 0xFFu; c1 = (pk.x >> 24) & 0xFFu;
            w0 = cb4[c0 * 2u] + cb4[(256u + c1) * 2u];
            w1 = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 2u, cnt, a0, a1, a2, a3, a4, a5, a6, a7);

            c0 = pk.y & 0xFFu; c1 = (pk.y >> 8) & 0xFFu;
            w0 = cb4[c0 * 2u] + cb4[(256u + c1) * 2u];
            w1 = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 4u, cnt, a0, a1, a2, a3, a4, a5, a6, a7);

            c0 = (pk.y >> 16) & 0xFFu; c1 = (pk.y >> 24) & 0xFFu;
            w0 = cb4[c0 * 2u] + cb4[(256u + c1) * 2u];
            w1 = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 6u, cnt, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    }

    if (!active) return;
    float ao_v = float(ao[uint64_t(eid) * p.out_f + r]);
    write_gu_out(h_mid, uint64_t(exp_off + 0u) * p.out_f + r, a0 * ao_v * xsc[s_tok[0]], p.mode);
    if (cnt > 1u) write_gu_out(h_mid, uint64_t(exp_off + 1u) * p.out_f + r, a1 * ao_v * xsc[s_tok[1]], p.mode);
    if (cnt > 2u) write_gu_out(h_mid, uint64_t(exp_off + 2u) * p.out_f + r, a2 * ao_v * xsc[s_tok[2]], p.mode);
    if (cnt > 3u) write_gu_out(h_mid, uint64_t(exp_off + 3u) * p.out_f + r, a3 * ao_v * xsc[s_tok[3]], p.mode);
    if (cnt > 4u) write_gu_out(h_mid, uint64_t(exp_off + 4u) * p.out_f + r, a4 * ao_v * xsc[s_tok[4]], p.mode);
    if (cnt > 5u) write_gu_out(h_mid, uint64_t(exp_off + 5u) * p.out_f + r, a5 * ao_v * xsc[s_tok[5]], p.mode);
    if (cnt > 6u) write_gu_out(h_mid, uint64_t(exp_off + 6u) * p.out_f + r, a6 * ao_v * xsc[s_tok[6]], p.mode);
    if (cnt > 7u) write_gu_out(h_mid, uint64_t(exp_off + 7u) * p.out_f + r, a7 * ao_v * xsc[s_tok[7]], p.mode);
}

kernel void moe_down_smallT(
    device const uint2* d_codes    [[buffer(0)]],
    device const half4* d_cb4      [[buffer(1)]],
    device const half*  d_ao       [[buffer(2)]],
    device const half4* hm_h4      [[buffer(3)]],
    device const float* hm_sc      [[buffer(4)]],
    device const uint*  exp_count  [[buffer(5)]],
    device const uint*  exp_offset [[buffer(6)]],
    device const float* sorted_wt  [[buffer(7)]],
    device float*       dn_out     [[buffer(8)]],
    constant MoeBmP& p             [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;

    threadgroup half4 s_X[2][64];
    device const half4* e_cb4 = d_cb4 + uint64_t(eid) * 1024u;
    uint r = tgid.x * 128u + tid;
    bool active = (r < p.out_f);
    uint exp_off = exp_offset[eid];
    uint in_f4 = p.in_f >> 2;
    uint load_lim = cnt * 8u;
    uint lt = tid >> 3, lk = tid & 7u;
    device const uint2* dc = d_codes + uint64_t(eid) * p.exp_stride_u2;

    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;

    for (uint g = 0u; g < p.nc4; ++g) {
        uint buf = g & 1u;
        if (tid < load_lim) s_X[buf][tid] = hm_h4[uint64_t(exp_off + lt) * in_f4 + g * 8u + lk];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint2 pk = dc[uint64_t(g) * p.out_f + r];
            threadgroup const half4* sX = s_X[buf];
            uint c0, c1; half4 w0, w1;

            c0 = pk.x & 0xFFu; c1 = (pk.x >> 8) & 0xFFu;
            w0 = e_cb4[c0 * 2u] + e_cb4[(256u + c1) * 2u];
            w1 = e_cb4[c0 * 2u + 1u] + e_cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 0u, cnt, a0, a1, a2, a3, a4, a5, a6, a7);

            c0 = (pk.x >> 16) & 0xFFu; c1 = (pk.x >> 24) & 0xFFu;
            w0 = e_cb4[c0 * 2u] + e_cb4[(256u + c1) * 2u];
            w1 = e_cb4[c0 * 2u + 1u] + e_cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 2u, cnt, a0, a1, a2, a3, a4, a5, a6, a7);

            c0 = pk.y & 0xFFu; c1 = (pk.y >> 8) & 0xFFu;
            w0 = e_cb4[c0 * 2u] + e_cb4[(256u + c1) * 2u];
            w1 = e_cb4[c0 * 2u + 1u] + e_cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 4u, cnt, a0, a1, a2, a3, a4, a5, a6, a7);

            c0 = (pk.y >> 16) & 0xFFu; c1 = (pk.y >> 24) & 0xFFu;
            w0 = e_cb4[c0 * 2u] + e_cb4[(256u + c1) * 2u];
            w1 = e_cb4[c0 * 2u + 1u] + e_cb4[(256u + c1) * 2u + 1u];
            accum_chunk_smallT(w0, w1, sX, 6u, cnt, a0, a1, a2, a3, a4, a5, a6, a7);
        }
    }

    if (!active) return;
    float ao_v = float(d_ao[uint64_t(eid) * p.out_f + r]);
    dn_out[uint64_t(exp_off + 0u) * p.out_f + r] = a0 * ao_v * hm_sc[exp_off + 0u] * sorted_wt[exp_off + 0u];
    if (cnt > 1u) dn_out[uint64_t(exp_off + 1u) * p.out_f + r] = a1 * ao_v * hm_sc[exp_off + 1u] * sorted_wt[exp_off + 1u];
    if (cnt > 2u) dn_out[uint64_t(exp_off + 2u) * p.out_f + r] = a2 * ao_v * hm_sc[exp_off + 2u] * sorted_wt[exp_off + 2u];
    if (cnt > 3u) dn_out[uint64_t(exp_off + 3u) * p.out_f + r] = a3 * ao_v * hm_sc[exp_off + 3u] * sorted_wt[exp_off + 3u];
    if (cnt > 4u) dn_out[uint64_t(exp_off + 4u) * p.out_f + r] = a4 * ao_v * hm_sc[exp_off + 4u] * sorted_wt[exp_off + 4u];
    if (cnt > 5u) dn_out[uint64_t(exp_off + 5u) * p.out_f + r] = a5 * ao_v * hm_sc[exp_off + 5u] * sorted_wt[exp_off + 5u];
    if (cnt > 6u) dn_out[uint64_t(exp_off + 6u) * p.out_f + r] = a6 * ao_v * hm_sc[exp_off + 6u] * sorted_wt[exp_off + 6u];
    if (cnt > 7u) dn_out[uint64_t(exp_off + 7u) * p.out_f + r] = a7 * ao_v * hm_sc[exp_off + 7u] * sorted_wt[exp_off + 7u];
}


// ============================================================================
// v10: Multi-Token LUT Speculative Verification Kernels (T <= 8, F3BM v1 2-cb)
// Contiguous [g, t, 2048] L1 layout + zero-barrier ILP=4 uniform-cnt fast paths
// ============================================================================

kernel void build_lut_bat(
    device const float4* x4  [[buffer(0)]],
    device const half4*  ix4 [[buffer(1)]],
    device const half4*  cb4 [[buffer(2)]],
    device half*         lut [[buffer(3)]],
    constant BuildBatP& p    [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, cb_i = tgid.y, t = tgid.z;
    uint in_f4 = p.in_f >> 2;
    if (tid < 8u) {
        uint i4 = c4 * 8u + tid;
        xs[tid] = half4(x4[uint64_t(t) * in_f4 + i4] * float4(ix4[i4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ci = (cb_i * 256u + tid) * 2u;
    half4 k0 = cb4[ci], k1 = cb4[ci + 1u];
    uint64_t base = uint64_t(c4 * p.T + t) * 2048u + cb_i * 256u + tid;
    lut[base +    0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut[base +  512u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut[base + 1024u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut[base + 1536u] = dot(xs[6], k0) + dot(xs[7], k1);
}

kernel void build_lut_3_bat(
    device const float4* x4   [[buffer(0)]],
    device const half4*  ix0  [[buffer(1)]], device const half4* cb0 [[buffer(2)]], device half* lut0 [[buffer(3)]],
    device const half4*  ix1  [[buffer(4)]], device const half4* cb1 [[buffer(5)]], device half* lut1 [[buffer(6)]],
    device const half4*  ix2  [[buffer(7)]], device const half4* cb2 [[buffer(8)]], device half* lut2 [[buffer(9)]],
    constant BuildBatP& p     [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, cb_i = tgid.y;
    uint t = tgid.z / 3u, which = tgid.z % 3u;
    device const half4* ix  = (which == 0u) ? ix0  : ((which == 1u) ? ix1  : ix2);
    device const half4* cb  = (which == 0u) ? cb0  : ((which == 1u) ? cb1  : cb2);
    device half*        lut = (which == 0u) ? lut0 : ((which == 1u) ? lut1 : lut2);
    uint in_f4 = p.in_f >> 2;
    if (tid < 8u) {
        uint i4 = c4 * 8u + tid;
        xs[tid] = half4(x4[uint64_t(t) * in_f4 + i4] * float4(ix[i4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ci = (cb_i * 256u + tid) * 2u;
    half4 k0 = cb[ci], k1 = cb[ci + 1u];
    uint64_t base = uint64_t(c4 * p.T + t) * 2048u + cb_i * 256u + tid;
    lut[base +    0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut[base +  512u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut[base + 1024u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut[base + 1536u] = dot(xs[6], k0) + dot(xs[7], k1);
}

kernel void build_lut_2_bat(
    device const float4* x4   [[buffer(0)]],
    device const half4*  ix0  [[buffer(1)]], device const half4* cb0 [[buffer(2)]], device half* lut0 [[buffer(3)]],
    device const half4*  ix1  [[buffer(4)]], device const half4* cb1 [[buffer(5)]], device half* lut1 [[buffer(6)]],
    constant BuildBatP& p     [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, cb_i = tgid.y;
    uint t = tgid.z >> 1, which = tgid.z & 1u;
    device const half4* ix  = (which == 0u) ? ix0  : ix1;
    device const half4* cb  = (which == 0u) ? cb0  : cb1;
    device half*        lut = (which == 0u) ? lut0 : lut1;
    uint in_f4 = p.in_f >> 2;
    if (tid < 8u) {
        uint i4 = c4 * 8u + tid;
        xs[tid] = half4(x4[uint64_t(t) * in_f4 + i4] * float4(ix[i4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ci = (cb_i * 256u + tid) * 2u;
    half4 k0 = cb[ci], k1 = cb[ci + 1u];
    uint64_t base = uint64_t(c4 * p.T + t) * 2048u + cb_i * 256u + tid;
    lut[base +    0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut[base +  512u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut[base + 1024u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut[base + 1536u] = dot(xs[6], k0) + dot(xs[7], k1);
}

kernel void build_lut_moe_down_bat(
    device const float4* h_mid    [[buffer(0)]],
    device const half4*  d_ix4    [[buffer(1)]],
    device const half4*  d_cb4    [[buffer(2)]],
    device const uint*   sort_exp [[buffer(3)]],
    device half*         lut_dn   [[buffer(4)]],
    constant BuildBatP& p         [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half4 xs[8];
    uint c4 = tgid.x, cb_i = tgid.y, slot = tgid.z;
    uint eid = sort_exp[slot];
    uint in_f4 = p.in_f >> 2;
    if (tid < 8u) {
        uint i4 = c4 * 8u + tid;
        xs[tid] = half4(h_mid[uint64_t(slot) * in_f4 + i4] * float4(d_ix4[uint64_t(eid) * in_f4 + i4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint64_t ci = uint64_t(eid) * 1024u + (cb_i * 256u + tid) * 2u;
    half4 k0 = d_cb4[ci], k1 = d_cb4[ci + 1u];
    uint64_t base = uint64_t(c4 * p.T + slot) * 2048u + cb_i * 256u + tid;
    lut_dn[base +    0u] = dot(xs[0], k0) + dot(xs[1], k1);
    lut_dn[base +  512u] = dot(xs[2], k0) + dot(xs[3], k1);
    lut_dn[base + 1024u] = dot(xs[4], k0) + dot(xs[5], k1);
    lut_dn[base + 1536u] = dot(xs[6], k0) + dot(xs[7], k1);
}

kernel void mv_qkv_lut_smallT(
    device const uint2* q_c  [[buffer(0)]], device const half* q_lut [[buffer(1)]], device const half* q_ao [[buffer(2)]], device float* q_out [[buffer(3)]],
    device const uint2* k_c  [[buffer(4)]], device const half* k_lut [[buffer(5)]], device const half* k_ao [[buffer(6)]], device float* k_out [[buffer(7)]],
    device const uint2* v_c  [[buffer(8)]], device const half* v_lut [[buffer(9)]], device const half* v_ao [[buffer(10)]], device float* v_out [[buffer(11)]],
    constant QkvP& p         [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint gr = tgid * 64u + tid;
    uint T = min(p.split_k, 8u);
    device const uint2* codes;
    device const half*  lut;
    device const half*  ao;
    device float*       out;
    uint r, out_f;
    if (gr < p.q_out) {
        r = gr; out_f = p.q_out; codes = q_c; lut = q_lut; ao = q_ao; out = q_out;
    } else if (gr < p.q_out + p.kv_out) {
        r = gr - p.q_out; out_f = p.kv_out; codes = k_c; lut = k_lut; ao = k_ao; out = k_out;
    } else if (gr < p.q_out + 2u * p.kv_out) {
        r = gr - p.q_out - p.kv_out; out_f = p.kv_out; codes = v_c; lut = v_lut; ao = v_ao; out = v_out;
    } else {
        return;
    }
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;
    uint g_stride = T * 2048u;
    for (uint g = 0u; g < p.nc4; ++g) {
        uint2 pk = codes[uint64_t(g) * out_f + r];
        device const half* lg = lut + uint64_t(g) * g_stride;
        a0 += float(lut4_h(lg, pk));
        if (T > 1u) a1 += float(lut4_h(lg +  2048u, pk));
        if (T > 2u) a2 += float(lut4_h(lg +  4096u, pk));
        if (T > 3u) a3 += float(lut4_h(lg +  6144u, pk));
        if (T > 4u) a4 += float(lut4_h(lg +  8192u, pk));
        if (T > 5u) a5 += float(lut4_h(lg + 10240u, pk));
        if (T > 6u) a6 += float(lut4_h(lg + 12288u, pk));
        if (T > 7u) a7 += float(lut4_h(lg + 14336u, pk));
    }
    float ao_v = float(ao[r]);
    out[r] = a0 * ao_v;
    if (T > 1u) out[1u * out_f + r] = a1 * ao_v;
    if (T > 2u) out[2u * out_f + r] = a2 * ao_v;
    if (T > 3u) out[3u * out_f + r] = a3 * ao_v;
    if (T > 4u) out[4u * out_f + r] = a4 * ao_v;
    if (T > 5u) out[5u * out_f + r] = a5 * ao_v;
    if (T > 6u) out[6u * out_f + r] = a6 * ao_v;
    if (T > 7u) out[7u * out_f + r] = a7 * ao_v;
}

kernel void mv_l1_sk_smallT(
    device const uint2* codes4 [[buffer(0)]],
    device const half*  lut    [[buffer(1)]],
    device float*       parts  [[buffer(2)]],
    constant MvBatP& p         [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 64u + tid;
    if (r >= p.out_f) return;
    uint T = min(p.T, 8u);
    uint gc = (p.nc4 + p.split_k - 1u) / p.split_k;
    uint gs = tgid.y * gc, ge = min(gs + gc, p.nc4);
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f, a4=0.0f, a5=0.0f, a6=0.0f, a7=0.0f;
    uint g_stride = T * 2048u;
    for (uint g = gs; g < ge; ++g) {
        uint2 pk = codes4[uint64_t(g) * p.out_f + r];
        device const half* lg = lut + uint64_t(g) * g_stride;
        a0 += float(lut4_h(lg, pk));
        if (T > 1u) a1 += float(lut4_h(lg +  2048u, pk));
        if (T > 2u) a2 += float(lut4_h(lg +  4096u, pk));
        if (T > 3u) a3 += float(lut4_h(lg +  6144u, pk));
        if (T > 4u) a4 += float(lut4_h(lg +  8192u, pk));
        if (T > 5u) a5 += float(lut4_h(lg + 10240u, pk));
        if (T > 6u) a6 += float(lut4_h(lg + 12288u, pk));
        if (T > 7u) a7 += float(lut4_h(lg + 14336u, pk));
    }
    uint sk = tgid.y;
    parts[(0u * p.split_k + sk) * p.out_f + r] = a0;
    if (T > 1u) parts[(1u * p.split_k + sk) * p.out_f + r] = a1;
    if (T > 2u) parts[(2u * p.split_k + sk) * p.out_f + r] = a2;
    if (T > 3u) parts[(3u * p.split_k + sk) * p.out_f + r] = a3;
    if (T > 4u) parts[(4u * p.split_k + sk) * p.out_f + r] = a4;
    if (T > 5u) parts[(5u * p.split_k + sk) * p.out_f + r] = a5;
    if (T > 6u) parts[(6u * p.split_k + sk) * p.out_f + r] = a6;
    if (T > 7u) parts[(7u * p.split_k + sk) * p.out_f + r] = a7;
}

kernel void reduce_sk_smallT(
    device const float* parts [[buffer(0)]],
    device const half*  ao    [[buffer(1)]],
    device float*       out   [[buffer(2)]],
    constant MvBatP& p        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 256u + tid;
    uint t = tgid.y;
    if (r >= p.out_f) return;
    float s = 0.0f;
    for (uint k = 0u; k < p.split_k; ++k) s += parts[(t * p.split_k + k) * p.out_f + r];
    out[uint64_t(t) * p.out_f + r] += s * float(ao[r]);
}

kernel void moe_gu_lut_smallT(
    device const uint2* g_codes    [[buffer(0)]],
    device const uint2* u_codes    [[buffer(1)]],
    device const half*  g_lut      [[buffer(2)]],
    device const half*  u_lut      [[buffer(3)]],
    device const half*  g_ao       [[buffer(4)]],
    device const half*  u_ao       [[buffer(5)]],
    device const uint*  exp_count  [[buffer(6)]],
    device const uint*  exp_offset [[buffer(7)]],
    device const uint*  sorted_tok [[buffer(8)]],
    device float*       h_mid      [[buffer(9)]],
    constant MoeBmP& p             [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;
    uint r = tgid.x * 64u + tid;
    if (r >= p.out_f) return;

    uint exp_off = exp_offset[eid];
    uint T = p.T;
    uint g_stride = T * 2048u;
    device const uint2* gc = g_codes + uint64_t(eid) * p.exp_stride_u2;
    device const uint2* uc = u_codes + uint64_t(eid) * p.exp_stride_u2;
    float gao_v = float(g_ao[uint64_t(eid) * p.out_f + r]);
    float uao_v = float(u_ao[uint64_t(eid) * p.out_f + r]);

    if (cnt == 1u) {
        uint t0 = sorted_tok[exp_off];
        device const half* gl0 = g_lut + uint64_t(t0) * 2048u;
        device const half* ul0 = u_lut + uint64_t(t0) * 2048u;
        float ga = 0.0f;
        uint g = 0u;
        for (; g + 3u < p.nc4; g += 4u) {
            uint2 p0 = gc[uint64_t(g + 0u) * p.out_f + r];
            uint2 p1 = gc[uint64_t(g + 1u) * p.out_f + r];
            uint2 p2 = gc[uint64_t(g + 2u) * p.out_f + r];
            uint2 p3 = gc[uint64_t(g + 3u) * p.out_f + r];
            device const half* l0 = gl0 + uint64_t(g) * g_stride;
            ga += float((lut4_h(l0, p0) + lut4_h(l0 + g_stride, p1))
                      + (lut4_h(l0 + 2u * g_stride, p2) + lut4_h(l0 + 3u * g_stride, p3)));
        }
        for (; g < p.nc4; ++g) ga += float(lut4_h(gl0 + uint64_t(g) * g_stride, gc[uint64_t(g) * p.out_f + r]));

        float ua = 0.0f;
        g = 0u;
        for (; g + 3u < p.nc4; g += 4u) {
            uint2 p0 = uc[uint64_t(g + 0u) * p.out_f + r];
            uint2 p1 = uc[uint64_t(g + 1u) * p.out_f + r];
            uint2 p2 = uc[uint64_t(g + 2u) * p.out_f + r];
            uint2 p3 = uc[uint64_t(g + 3u) * p.out_f + r];
            device const half* l0 = ul0 + uint64_t(g) * g_stride;
            ua += float((lut4_h(l0, p0) + lut4_h(l0 + g_stride, p1))
                      + (lut4_h(l0 + 2u * g_stride, p2) + lut4_h(l0 + 3u * g_stride, p3)));
        }
        for (; g < p.nc4; ++g) ua += float(lut4_h(ul0 + uint64_t(g) * g_stride, uc[uint64_t(g) * p.out_f + r]));
        ga *= gao_v; ua *= uao_v;
        h_mid[uint64_t(exp_off) * p.out_f + r] = (ga / (1.0f + exp(-ga))) * ua;
        return;
    }

    if (cnt == 2u) {
        uint o0 = sorted_tok[exp_off] * 2048u;
        uint o1 = sorted_tok[exp_off + 1u] * 2048u;
        float ga0 = 0.0f, ga1 = 0.0f;
        for (uint g = 0u; g < p.nc4; ++g) {
            uint2 pk = gc[uint64_t(g) * p.out_f + r];
            device const half* lg = g_lut + uint64_t(g) * g_stride;
            ga0 += float(lut4_h(lg + o0, pk));
            ga1 += float(lut4_h(lg + o1, pk));
        }
        float ua0 = 0.0f, ua1 = 0.0f;
        for (uint g = 0u; g < p.nc4; ++g) {
            uint2 pk = uc[uint64_t(g) * p.out_f + r];
            device const half* lg = u_lut + uint64_t(g) * g_stride;
            ua0 += float(lut4_h(lg + o0, pk));
            ua1 += float(lut4_h(lg + o1, pk));
        }
        ga0 *= gao_v; ua0 *= uao_v; ga1 *= gao_v; ua1 *= uao_v;
        h_mid[uint64_t(exp_off) * p.out_f + r]      = (ga0 / (1.0f + exp(-ga0))) * ua0;
        h_mid[uint64_t(exp_off + 1u) * p.out_f + r] = (ga1 / (1.0f + exp(-ga1))) * ua1;
        return;
    }

    uint o0 = sorted_tok[exp_off + 0u] * 2048u;
    uint o1 = sorted_tok[exp_off + 1u] * 2048u;
    uint o2 = sorted_tok[exp_off + 2u] * 2048u;
    uint o3 = (cnt > 3u) ? sorted_tok[exp_off + 3u] * 2048u : 0u;
    uint o4 = (cnt > 4u) ? sorted_tok[exp_off + 4u] * 2048u : 0u;
    uint o5 = (cnt > 5u) ? sorted_tok[exp_off + 5u] * 2048u : 0u;
    uint o6 = (cnt > 6u) ? sorted_tok[exp_off + 6u] * 2048u : 0u;
    uint o7 = (cnt > 7u) ? sorted_tok[exp_off + 7u] * 2048u : 0u;

    float ga0=0, ga1=0, ga2=0, ga3=0, ga4=0, ga5=0, ga6=0, ga7=0;
    for (uint g = 0u; g < p.nc4; ++g) {
        uint2 pk = gc[uint64_t(g) * p.out_f + r];
        device const half* lg = g_lut + uint64_t(g) * g_stride;
        ga0 += float(lut4_h(lg + o0, pk));
        ga1 += float(lut4_h(lg + o1, pk));
        ga2 += float(lut4_h(lg + o2, pk));
        if (cnt > 3u) ga3 += float(lut4_h(lg + o3, pk));
        if (cnt > 4u) ga4 += float(lut4_h(lg + o4, pk));
        if (cnt > 5u) ga5 += float(lut4_h(lg + o5, pk));
        if (cnt > 6u) ga6 += float(lut4_h(lg + o6, pk));
        if (cnt > 7u) ga7 += float(lut4_h(lg + o7, pk));
    }
    float ua0=0, ua1=0, ua2=0, ua3=0, ua4=0, ua5=0, ua6=0, ua7=0;
    for (uint g = 0u; g < p.nc4; ++g) {
        uint2 pk = uc[uint64_t(g) * p.out_f + r];
        device const half* lg = u_lut + uint64_t(g) * g_stride;
        ua0 += float(lut4_h(lg + o0, pk));
        ua1 += float(lut4_h(lg + o1, pk));
        ua2 += float(lut4_h(lg + o2, pk));
        if (cnt > 3u) ua3 += float(lut4_h(lg + o3, pk));
        if (cnt > 4u) ua4 += float(lut4_h(lg + o4, pk));
        if (cnt > 5u) ua5 += float(lut4_h(lg + o5, pk));
        if (cnt > 6u) ua6 += float(lut4_h(lg + o6, pk));
        if (cnt > 7u) ua7 += float(lut4_h(lg + o7, pk));
    }
    float gv[8] = {ga0, ga1, ga2, ga3, ga4, ga5, ga6, ga7};
    float uv[8] = {ua0, ua1, ua2, ua3, ua4, ua5, ua6, ua7};
    for (uint s = 0u; s < cnt; ++s) {
        float g_val = gv[s] * gao_v;
        float u_val = uv[s] * uao_v;
        h_mid[uint64_t(exp_off + s) * p.out_f + r] = (g_val / (1.0f + exp(-g_val))) * u_val;
    }
}

kernel void moe_down_lut_smallT(
    device const uint2* d_codes    [[buffer(0)]],
    device const half*  d_lut_bat  [[buffer(1)]],
    device const half*  d_ao       [[buffer(2)]],
    device const uint*  exp_count  [[buffer(3)]],
    device const uint*  exp_offset [[buffer(4)]],
    device const float* sorted_wt  [[buffer(5)]],
    device float*       dn_out     [[buffer(6)]],
    constant MoeBmP& p             [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;
    uint r = tgid.x * 128u + tid;
    if (r >= p.out_f) return;

    uint exp_off = exp_offset[eid];
    uint tot_slots = p.T * p.top_k;
    uint g_stride = tot_slots * 2048u;
    device const uint2* dc = d_codes + uint64_t(eid) * p.exp_stride_u2;
    float ao_v = float(d_ao[uint64_t(eid) * p.out_f + r]);

    if (cnt == 1u) {
        device const half* dl0 = d_lut_bat + uint64_t(exp_off) * 2048u;
        float acc = 0.0f;
        uint g = 0u;
        for (; g + 3u < p.nc4; g += 4u) {
            uint2 p0 = dc[uint64_t(g + 0u) * p.out_f + r];
            uint2 p1 = dc[uint64_t(g + 1u) * p.out_f + r];
            uint2 p2 = dc[uint64_t(g + 2u) * p.out_f + r];
            uint2 p3 = dc[uint64_t(g + 3u) * p.out_f + r];
            device const half* l0 = dl0 + uint64_t(g) * g_stride;
            acc += float((lut4_h(l0, p0) + lut4_h(l0 + g_stride, p1))
                       + (lut4_h(l0 + 2u * g_stride, p2) + lut4_h(l0 + 3u * g_stride, p3)));
        }
        for (; g < p.nc4; ++g) acc += float(lut4_h(dl0 + uint64_t(g) * g_stride, dc[uint64_t(g) * p.out_f + r]));
        dn_out[uint64_t(exp_off) * p.out_f + r] = acc * ao_v * sorted_wt[exp_off];
        return;
    }

    if (cnt == 2u) {
        device const half* dl0 = d_lut_bat + uint64_t(exp_off) * 2048u;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint g = 0u; g < p.nc4; ++g) {
            uint2 pk = dc[uint64_t(g) * p.out_f + r];
            device const half* lg = dl0 + uint64_t(g) * g_stride;
            a0 += float(lut4_h(lg, pk));
            a1 += float(lut4_h(lg + 2048u, pk));
        }
        dn_out[uint64_t(exp_off) * p.out_f + r]      = a0 * ao_v * sorted_wt[exp_off];
        dn_out[uint64_t(exp_off + 1u) * p.out_f + r] = a1 * ao_v * sorted_wt[exp_off + 1u];
        return;
    }

    device const half* dl0 = d_lut_bat + uint64_t(exp_off) * 2048u;
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint g = 0u; g < p.nc4; ++g) {
        uint2 pk = dc[uint64_t(g) * p.out_f + r];
        device const half* lg = dl0 + uint64_t(g) * g_stride;
        a0 += float(lut4_h(lg +     0u, pk));
        a1 += float(lut4_h(lg +  2048u, pk));
        a2 += float(lut4_h(lg +  4096u, pk));
        if (cnt > 3u) a3 += float(lut4_h(lg +  6144u, pk));
        if (cnt > 4u) a4 += float(lut4_h(lg +  8192u, pk));
        if (cnt > 5u) a5 += float(lut4_h(lg + 10240u, pk));
        if (cnt > 6u) a6 += float(lut4_h(lg + 12288u, pk));
        if (cnt > 7u) a7 += float(lut4_h(lg + 14336u, pk));
    }
    float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    for (uint s = 0u; s < cnt; ++s) {
        uint slot = exp_off + s;
        dn_out[uint64_t(slot) * p.out_f + r] = vals[s] * ao_v * sorted_wt[slot];
    }
}

kernel void qknorm_rope_kv_batched(
    device float*       q_buf   [[buffer(0)]],
    device float*       k_buf   [[buffer(1)]],
    device const float* v_buf   [[buffer(2)]],
    device const float* q_norm  [[buffer(3)]],
    device const float* k_norm  [[buffer(4)]],
    device half*        k_cache [[buffer(5)]],
    device half*        v_cache [[buffer(6)]],
    constant QkP& p             [[buffer(7)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sum[4];
    threadgroup float tmp[128];
    uint t = tgid.y;
    uint pos = p.pos + t;
    bool is_q = tgid.x < p.n_heads;
    uint h = is_q ? tgid.x : (tgid.x - p.n_heads);
    uint q_off = (t * p.n_heads + h) * p.hd + tid;
    uint kv_off = (t * p.n_kv + h) * p.hd + tid;

    float val = is_q ? q_buf[q_off] : k_buf[kv_off];
    float ss = simd_sum(val * val);
    if (lane == 0) sg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sg_sum[0] = rsqrt((sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]) / float(p.hd) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp[tid] = val * sg_sum[0] * (is_q ? q_norm[tid] : k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_hd = p.hd >> 1;
    uint i = (tid < half_hd) ? tid : (tid - half_hd);
    float inv_freq = exp(-float(2 * i) / float(p.hd) * log(p.rope_theta));
    float ang = float(pos) * inv_freq;
    float c = cos(ang), s = sin(ang);
    float rot = (tid < half_hd) ? (tmp[i] * c - tmp[i + half_hd] * s) : (tmp[i + half_hd] * c + tmp[i] * s);

    if (is_q) {
        q_buf[q_off] = rot;
    } else {
        uint64_t kv_stride = uint64_t(p.n_kv) * p.hd;
        uint64_t dst = (uint64_t(p.kv_layer_off) + uint64_t(pos)) * kv_stride + uint64_t(h) * p.hd + tid;
        k_cache[dst] = half(rot);
        v_cache[dst] = half(v_buf[kv_off]);
    }
}

kernel void gqa_attn_simd_batched(
    device const float4* q_buf4   [[buffer(0)]],
    device const half4*  k_cache4 [[buffer(1)]],
    device const half4*  v_cache4 [[buffer(2)]],
    device float4*       a_out4   [[buffer(3)]],
    constant AttnP& p             [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint seq_len_t = p.seq_len + t + 1u; // p.seq_len holds pos0
    uint kv_h = h / (p.n_heads / p.n_kv);
    uint hd4 = p.hd >> 2;
    uint q_idx = (t * p.n_heads + h) * hd4 + lane;
    float4 qv = q_buf4[q_idx];
    uint64_t kv_stride4 = uint64_t(p.n_kv) * hd4;
    uint64_t base4 = uint64_t(p.kv_layer_off) * kv_stride4 + uint64_t(kv_h) * hd4 + lane;

    float m = -1e30f, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0; s < seq_len_t; ++s) {
        uint64_t off = base4 + uint64_t(s) * kv_stride4;
        float score = simd_sum(dot(qv, float4(k_cache4[off]))) * p.scale;
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float w = exp(score - m_new);
        acc = acc * alpha + w * float4(v_cache4[off]);
        l = l * alpha + w;
        m = m_new;
    }
    a_out4[q_idx] = acc / max(l, 1e-12f);
}


kernel void qknorm_rope_kv_batched_i8(
    device float*       q_buf   [[buffer(0)]],
    device float*       k_buf   [[buffer(1)]],
    device const float* v_buf   [[buffer(2)]],
    device const float* q_norm  [[buffer(3)]],
    device const float* k_norm  [[buffer(4)]],
    device char*        k_cache [[buffer(5)]],
    device char*        v_cache [[buffer(6)]],
    device half*        k_scale [[buffer(7)]],
    device half*        v_scale [[buffer(8)]],
    constant QkP& p             [[buffer(9)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sum[4];
    threadgroup float sg_v[4];
    threadgroup float tmp[128];
    uint t = tgid.y;
    uint pos = p.pos + t;
    bool is_q = tgid.x < p.n_heads;
    uint h = is_q ? tgid.x : (tgid.x - p.n_heads);
    uint q_off = (t * p.n_heads + h) * p.hd + tid;
    uint kv_off = (t * p.n_kv + h) * p.hd + tid;

    float val = is_q ? q_buf[q_off] : k_buf[kv_off];
    float ss = simd_sum(val * val);
    if (lane == 0u) sg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sg_sum[0] = rsqrt((sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]) / float(p.hd) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp[tid] = val * sg_sum[0] * (is_q ? q_norm[tid] : k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_hd = p.hd >> 1;
    uint i = (tid < half_hd) ? tid : (tid - half_hd);
    float inv_freq = exp(-float(2 * i) / float(p.hd) * log(p.rope_theta));
    float ang = float(pos) * inv_freq;
    float c = cos(ang), s = sin(ang);
    float rot = (tid < half_hd) ? (tmp[i] * c - tmp[i + half_hd] * s) : (tmp[i + half_hd] * c + tmp[i] * s);

    if (is_q) {
        q_buf[q_off] = rot;
    } else {
        float vval = v_buf[kv_off];
        float ka = simd_max(abs(rot));
        float va = simd_max(abs(vval));
        if (lane == 0u) { sg_sum[sg_id] = ka; sg_v[sg_id] = va; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_sc = max(max(max(sg_sum[0], sg_sum[1]), max(sg_sum[2], sg_sum[3])) / 127.0f, 1e-8f);
        float v_sc = max(max(max(sg_v[0], sg_v[1]), max(sg_v[2], sg_v[3])) / 127.0f, 1e-8f);
        uint64_t kv_stride = uint64_t(p.n_kv) * p.hd;
        uint64_t dst = (uint64_t(p.kv_layer_off) + uint64_t(pos)) * kv_stride + uint64_t(h) * p.hd + tid;
        k_cache[dst] = char(clamp(rint(rot / k_sc), -127.0f, 127.0f));
        v_cache[dst] = char(clamp(rint(vval / v_sc), -127.0f, 127.0f));
        if (tid == 0u) {
            uint64_t sc_dst = (uint64_t(p.kv_layer_off) + uint64_t(pos)) * uint64_t(p.n_kv) + uint64_t(h);
            k_scale[sc_dst] = half(k_sc);
            v_scale[sc_dst] = half(v_sc);
        }
    }
}

kernel void gqa_attn_simd_batched_i8(
    device const float4* q_buf4   [[buffer(0)]],
    device const char4*  k_cache4 [[buffer(1)]],
    device const char4*  v_cache4 [[buffer(2)]],
    device const half*   k_scale  [[buffer(3)]],
    device const half*   v_scale  [[buffer(4)]],
    device float4*       a_out4   [[buffer(5)]],
    constant AttnP& p             [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint seq_len_t = p.seq_len + t + 1u;
    uint kv_h = h / (p.n_heads / p.n_kv);
    uint hd4 = p.hd >> 2;
    uint q_idx = (t * p.n_heads + h) * hd4 + lane;
    float4 qv = q_buf4[q_idx];
    uint64_t kv_stride4 = uint64_t(p.n_kv) * hd4;
    uint64_t base4 = uint64_t(p.kv_layer_off) * kv_stride4 + uint64_t(kv_h) * hd4 + lane;
    uint64_t sc_base = uint64_t(p.kv_layer_off) * uint64_t(p.n_kv) + uint64_t(kv_h);

    float m = -1e30f, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0; s < seq_len_t; ++s) {
        uint64_t off = base4 + uint64_t(s) * kv_stride4;
        uint64_t sc_off = sc_base + uint64_t(s) * uint64_t(p.n_kv);
        float score = simd_sum(dot(qv, float4(k_cache4[off]))) * (p.scale * float(k_scale[sc_off]));
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float w = exp(score - m_new);
        acc = acc * alpha + (w * float(v_scale[sc_off])) * float4(v_cache4[off]);
        l = l * alpha + w;
        m = m_new;
    }
    a_out4[q_idx] = acc / max(l, 1e-12f);
}

kernel void moe_router_logits_batched(
    device const float4* x4     [[buffer(0)]],
    device const half4*  rw4    [[buffer(1)]],
    device float*        logits [[buffer(2)]],
    constant RoutP& p           [[buffer(3)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint e = tgid.x * 8u + sg_id;
    uint t = tgid.y;
    if (e >= p.n_exp) return;
    uint d4 = p.d >> 2;
    device const float4* xt  = x4  + uint64_t(t) * d4;
    device const half4*  row = rw4 + uint64_t(e) * d4;
    float s = 0.0f;
    for (uint j = lane; j < d4; j += 32) s += dot(xt[j], float4(row[j]));
    float tot = simd_sum(s);
    if (lane == 0) logits[uint64_t(t) * p.n_exp + e] = tot;
}

kernel void moe_router_select_batched(
    device const float* logits [[buffer(0)]],
    device uint*        eids   [[buffer(1)]],
    device float*       ewts   [[buffer(2)]],
    constant RoutP& p          [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup float probs[128];
    uint t = tgid.y;
    if (tid < p.n_exp) probs[tid] = logits[uint64_t(t) * p.n_exp + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = -1e30f;
        for (uint e = 0; e < p.n_exp; ++e) mx = max(mx, probs[e]);
        float sum_e = 0.0f;
        for (uint e = 0; e < p.n_exp; ++e) { float v = exp(probs[e] - mx); probs[e] = v; sum_e += v; }
        float inv_s = 1.0f / max(sum_e, 1e-12f);
        for (uint e = 0; e < p.n_exp; ++e) probs[e] *= inv_s;
        float top_sum = 0.0f;
        uint base = t * p.top_k;
        for (uint k = 0; k < p.top_k; ++k) {
            uint best_e = 0; float best_v = -1.0f;
            for (uint e = 0; e < p.n_exp; ++e) { if (probs[e] > best_v) { best_v = probs[e]; best_e = e; } }
            eids[base + k] = best_e; ewts[base + k] = best_v; top_sum += best_v; probs[best_e] = -2.0f;
        }
        if (p.norm_topk != 0 && top_sum > 1e-12f) {
            float inv_t = 1.0f / top_sum;
            for (uint k = 0; k < p.top_k; ++k) ewts[base + k] *= inv_t;
        }
    }
}

// Zero-atomic GPU bucketing of T*8 token-expert pairs across 128 experts (1 TG x 128 threads)
kernel void moe_bucket_experts(
    device const uint*  eids        [[buffer(0)]],
    device const float* ewts        [[buffer(1)]],
    device uint*        exp_count   [[buffer(2)]],
    device uint*        exp_offset  [[buffer(3)]],
    device uint*        sorted_tok  [[buffer(4)]],
    device uint*        sorted_exp  [[buffer(5)]],
    device float*       sorted_wt   [[buffer(6)]],
    device uint*        tok_to_slot [[buffer(7)]],
    constant BuckP& p               [[buffer(8)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint sg_tot[4];
    uint e = tid;
    uint n_pairs = p.T * p.top_k;
    uint cnt = 0;
    if (e < p.n_exp) {
        for (uint i = 0; i < n_pairs; ++i) {
            if (eids[i] == e) cnt++;
        }
        exp_count[e] = cnt;
    }
    uint sg_off = simd_prefix_exclusive_sum(cnt);
    uint sg_sum = simd_sum(cnt);
    if (lane == 0) sg_tot[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint s = 0; s < sg_id; ++s) base += sg_tot[s];
    uint my_off = base + sg_off;
    if (e < p.n_exp) {
        exp_offset[e] = my_off;
        uint cur = my_off;
        for (uint i = 0; i < n_pairs; ++i) {
            if (eids[i] == e) {
                sorted_tok[cur] = i / p.top_k;
                sorted_exp[cur] = e;
                sorted_wt[cur]  = ewts[i];
                tok_to_slot[i]  = cur;
                cur++;
            }
        }
    }
}

// Unified 12.5 KB SRAM BM=32 BN=32 depth=1 MoE Gate (mode=0) & Up+SwiGLU in-place (mode=1)
kernel void moe_gu_amx_32x32(
    device const uint2* codes4     [[buffer(0)]],
    device const half4* cb4        [[buffer(1)]],
    device const half*  ao         [[buffer(2)]],
    device const half4* xh4        [[buffer(3)]],
    device const float* xsc        [[buffer(4)]],
    device const uint*  exp_count  [[buffer(5)]],
    device const uint*  exp_offset [[buffer(6)]],
    device const uint*  sorted_tok [[buffer(7)]],
    device float*       h_mid      [[buffer(8)]],
    constant MoeBmP& p             [[buffer(9)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;

    threadgroup float s_shared[1024]; // 4 KB s_out only (cb4 read straight from M4 L1 cache!)
    threadgroup half s_W[32 * 36];    // 2.25 KB
    threadgroup half s_X[32 * 36];    // 2.25 KB

    uint row_base = tgid.x * 32u;
    uint exp_off  = exp_offset[eid];
    uint in_f4    = p.in_f >> 2;
    uint r_load   = row_base + lane;
    uint sg_r     = sg_id >> 1;
    uint sg_c     = sg_id & 1u;
    uint k4       = tid & 7u;
    uint t0       = tid >> 3;
    device const uint2* ec = codes4 + uint64_t(eid) * p.exp_stride_u2;

    for (uint t_start = 0; t_start < cnt; t_start += 32u) {

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint sl0 = t_start + t0, sl1 = t_start + t0 + 16u;
        bool v0 = (sl0 < cnt), v1 = (sl1 < cnt);
        uint tok0 = v0 ? sorted_tok[exp_off + sl0] : 0u;
        uint tok1 = v1 ? sorted_tok[exp_off + sl1] : 0u;

        for (uint g = 0; g < p.nc4; ++g) {
            uint2 pk = (r_load < p.out_f) ? ec[uint64_t(g) * p.out_f + r_load] : uint2(0u);
            uint word = (sg_id < 2u) ? pk.x : pk.y;
            uint sh = (sg_id & 1u) * 16u;
            uint c0 = (word >> sh) & 0xFFu;
            uint c1 = (word >> (sh + 8u)) & 0xFFu;
            threadgroup half4* wdst = (threadgroup half4*)(s_W + lane * 36u + sg_id * 8u);
            wdst[0] = cb4[c0 * 2u]      + cb4[(256u + c1) * 2u];
            wdst[1] = cb4[c0 * 2u + 1u] + cb4[(256u + c1) * 2u + 1u];

            ((threadgroup half4*)(s_X + t0 * 36u))[k4]         = v0 ? xh4[uint64_t(tok0) * in_f4 + g * 8u + k4] : half4(0.0h);
            ((threadgroup half4*)(s_X + (t0 + 16u) * 36u))[k4] = v1 ? xh4[uint64_t(tok1) * in_f4 + g * 8u + k4] : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, s_W + (sg_r * 16u + 0u) * 36u + kk, 36);
                simdgroup_load(a1, s_W + (sg_r * 16u + 8u) * 36u + kk, 36);
                simdgroup_load(b0, s_X + (sg_c * 16u + 0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, s_X + (sg_c * 16u + 8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* s_out = (threadgroup float*)s_shared;
        simdgroup_store(acc00, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc01, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 8u), 32);
        simdgroup_store(acc10, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc11, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 8u), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_load < p.out_f) {
            float ao_v = float(ao[uint64_t(eid) * p.out_f + r_load]);
            for (uint n_loc = sg_id; n_loc < 32u; n_loc += 4u) {
                uint sl = t_start + n_loc;
                if (sl < cnt) {
                    uint tok = sorted_tok[exp_off + sl];
                    float val = s_out[lane * 32u + n_loc] * ao_v * xsc[tok];
                    uint64_t dst = uint64_t(exp_off + sl) * p.out_f + r_load;
                    if (p.mode == 0u) {
                        h_mid[dst] = val;
                    } else {
                        float gv = h_mid[dst];
                        h_mid[dst] = (gv / (1.0f + exp(-gv))) * val;
                    }
                }
            }
        }
        if (t_start + 32u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 12.5 KB SRAM BM=32 BN=32 depth=1 MoE Down_proj (per-expert codebook)
kernel void moe_down_amx_32x32(
    device const uint2* d_codes    [[buffer(0)]],
    device const half4* d_cb4      [[buffer(1)]],
    device const half*  d_ao       [[buffer(2)]],
    device const half4* hm_h4      [[buffer(3)]],
    device const float* hm_sc      [[buffer(4)]],
    device const uint*  exp_count  [[buffer(5)]],
    device const uint*  exp_offset [[buffer(6)]],
    device const float* sorted_wt  [[buffer(7)]],
    device float*       dn_out     [[buffer(8)]],
    constant MoeBmP& p             [[buffer(9)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;

    threadgroup float s_shared[1024]; // 4 KB s_out only (e_cb4 read straight from M4 L1 cache!)
    threadgroup half s_W[32 * 36];    // 2.25 KB
    threadgroup half s_X[32 * 36];    // 2.25 KB

    uint row_base = tgid.x * 32u;
    uint exp_off  = exp_offset[eid];
    uint in_f4    = p.in_f >> 2;
    uint r_load   = row_base + lane;
    uint sg_r     = sg_id >> 1;
    uint sg_c     = sg_id & 1u;
    uint k4       = tid & 7u;
    uint t0       = tid >> 3;
    device const uint2* dc = d_codes + uint64_t(eid) * p.exp_stride_u2;
    device const half4* e_cb4 = d_cb4 + uint64_t(eid) * 1024u;

    for (uint t_start = 0; t_start < cnt; t_start += 32u) {

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint sl0 = t_start + t0, sl1 = t_start + t0 + 16u;
        bool v0 = (sl0 < cnt), v1 = (sl1 < cnt);

        for (uint g = 0; g < p.nc4; ++g) {
            uint2 pk = (r_load < p.out_f) ? dc[uint64_t(g) * p.out_f + r_load] : uint2(0u);
            uint word = (sg_id < 2u) ? pk.x : pk.y;
            uint sh = (sg_id & 1u) * 16u;
            uint c0 = (word >> sh) & 0xFFu;
            uint c1 = (word >> (sh + 8u)) & 0xFFu;
            threadgroup half4* wdst = (threadgroup half4*)(s_W + lane * 36u + sg_id * 8u);
            wdst[0] = e_cb4[c0 * 2u]      + e_cb4[(256u + c1) * 2u];
            wdst[1] = e_cb4[c0 * 2u + 1u] + e_cb4[(256u + c1) * 2u + 1u];

            ((threadgroup half4*)(s_X + t0 * 36u))[k4]         = v0 ? hm_h4[uint64_t(exp_off + sl0) * in_f4 + g * 8u + k4] : half4(0.0h);
            ((threadgroup half4*)(s_X + (t0 + 16u) * 36u))[k4] = v1 ? hm_h4[uint64_t(exp_off + sl1) * in_f4 + g * 8u + k4] : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, s_W + (sg_r * 16u + 0u) * 36u + kk, 36);
                simdgroup_load(a1, s_W + (sg_r * 16u + 8u) * 36u + kk, 36);
                simdgroup_load(b0, s_X + (sg_c * 16u + 0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, s_X + (sg_c * 16u + 8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* s_out = (threadgroup float*)s_shared;
        simdgroup_store(acc00, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc01, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 8u), 32);
        simdgroup_store(acc10, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc11, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 8u), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_load < p.out_f) {
            float ao_v = float(d_ao[uint64_t(eid) * p.out_f + r_load]);
            for (uint n_loc = sg_id; n_loc < 32u; n_loc += 4u) {
                uint sl = t_start + n_loc;
                if (sl < cnt) {
                    uint slot = exp_off + sl;
                    dn_out[uint64_t(slot) * p.out_f + r_load] = s_out[lane * 32u + n_loc] * ao_v * hm_sc[slot] * sorted_wt[slot];
                }
            }
        }
        if (t_start + 32u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// F3BM v2: 1-Codebook AMX BM=32 BN=32 MoE Gate/Up (4 KB cb4, half code bytes, zero add unpack)
kernel void moe_gu_amx_32x32_1cb(
    device const uint*  codes4     [[buffer(0)]],
    device const half4* cb4        [[buffer(1)]],
    device const half*  ao         [[buffer(2)]],
    device const half4* xh4        [[buffer(3)]],
    device const float* xsc        [[buffer(4)]],
    device const uint*  exp_count  [[buffer(5)]],
    device const uint*  exp_offset [[buffer(6)]],
    device const uint*  sorted_tok [[buffer(7)]],
    device float*       h_mid      [[buffer(8)]],
    constant MoeBmP& p             [[buffer(9)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;

    threadgroup uint s_shared[1024]; // 4 KB: 1-cb cb4 during K-loop, 32x32 float s_out after
    threadgroup half s_W[32 * 36];
    threadgroup half s_X[32 * 36];

    uint row_base = tgid.x * 32u;
    uint exp_off  = exp_offset[eid];
    uint in_f4    = p.in_f >> 2;
    uint r_load   = row_base + lane;
    uint sg_r     = sg_id >> 1;
    uint sg_c     = sg_id & 1u;
    uint k4       = tid & 7u;
    uint t0       = tid >> 3;
    device const uint* ec = codes4 + uint64_t(eid) * p.exp_stride_u2;

    for (uint t_start = 0; t_start < cnt; t_start += 32u) {
        threadgroup half4* s_cb = (threadgroup half4*)s_shared;
        for (uint i = tid; i < 512u; i += 128u) s_cb[i] = cb4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint sl0 = t_start + t0, sl1 = t_start + t0 + 16u;
        bool v0 = (sl0 < cnt), v1 = (sl1 < cnt);
        uint tok0 = v0 ? sorted_tok[exp_off + sl0] : 0u;
        uint tok1 = v1 ? sorted_tok[exp_off + sl1] : 0u;

        for (uint g = 0; g < p.nc4; ++g) {
            uint pk = (r_load < p.out_f) ? ec[uint64_t(g) * p.out_f + r_load] : 0u;
            uint c0 = (pk >> (sg_id * 8u)) & 0xFFu;
            threadgroup half4* wdst = (threadgroup half4*)(s_W + lane * 36u + sg_id * 8u);
            wdst[0] = s_cb[c0 * 2u];
            wdst[1] = s_cb[c0 * 2u + 1u];

            ((threadgroup half4*)(s_X + t0 * 36u))[k4]         = v0 ? xh4[uint64_t(tok0) * in_f4 + g * 8u + k4] : half4(0.0h);
            ((threadgroup half4*)(s_X + (t0 + 16u) * 36u))[k4] = v1 ? xh4[uint64_t(tok1) * in_f4 + g * 8u + k4] : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, s_W + (sg_r * 16u + 0u) * 36u + kk, 36);
                simdgroup_load(a1, s_W + (sg_r * 16u + 8u) * 36u + kk, 36);
                simdgroup_load(b0, s_X + (sg_c * 16u + 0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, s_X + (sg_c * 16u + 8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* s_out = (threadgroup float*)s_shared;
        simdgroup_store(acc00, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc01, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 8u), 32);
        simdgroup_store(acc10, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc11, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 8u), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_load < p.out_f) {
            float ao_v = float(ao[uint64_t(eid) * p.out_f + r_load]);
            for (uint n_loc = sg_id; n_loc < 32u; n_loc += 4u) {
                uint sl = t_start + n_loc;
                if (sl < cnt) {
                    uint tok = sorted_tok[exp_off + sl];
                    float val = s_out[lane * 32u + n_loc] * ao_v * xsc[tok];
                    uint64_t dst = uint64_t(exp_off + sl) * p.out_f + r_load;
                    if (p.mode == 0u) {
                        h_mid[dst] = val;
                    } else {
                        float gv = h_mid[dst];
                        h_mid[dst] = (gv / (1.0f + exp(-gv))) * val;
                    }
                }
            }
        }
        if (t_start + 32u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// F3BM v2: 1-Codebook AMX BM=32 BN=32 MoE Down (per-expert 4 KB cb4)
kernel void moe_down_amx_32x32_1cb(
    device const uint*  d_codes    [[buffer(0)]],
    device const half4* d_cb4      [[buffer(1)]],
    device const half*  d_ao       [[buffer(2)]],
    device const half4* hm_h4      [[buffer(3)]],
    device const float* hm_sc      [[buffer(4)]],
    device const uint*  exp_count  [[buffer(5)]],
    device const uint*  exp_offset [[buffer(6)]],
    device const float* sorted_wt  [[buffer(7)]],
    device float*       dn_out     [[buffer(8)]],
    constant MoeBmP& p             [[buffer(9)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;

    threadgroup uint s_shared[1024]; // 4 KB: 1-cb per-expert cb4, then 32x32 float s_out
    threadgroup half s_W[32 * 36];
    threadgroup half s_X[32 * 36];

    uint row_base = tgid.x * 32u;
    uint exp_off  = exp_offset[eid];
    uint in_f4    = p.in_f >> 2;
    uint r_load   = row_base + lane;
    uint sg_r     = sg_id >> 1;
    uint sg_c     = sg_id & 1u;
    uint k4       = tid & 7u;
    uint t0       = tid >> 3;
    device const uint*  dc    = d_codes + uint64_t(eid) * p.exp_stride_u2;
    device const half4* e_cb4 = d_cb4   + uint64_t(eid) * 512u;

    for (uint t_start = 0; t_start < cnt; t_start += 32u) {
        threadgroup half4* s_cb = (threadgroup half4*)s_shared;
        for (uint i = tid; i < 512u; i += 128u) s_cb[i] = e_cb4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint sl0 = t_start + t0, sl1 = t_start + t0 + 16u;
        bool v0 = (sl0 < cnt), v1 = (sl1 < cnt);

        for (uint g = 0; g < p.nc4; ++g) {
            uint pk = (r_load < p.out_f) ? dc[uint64_t(g) * p.out_f + r_load] : 0u;
            uint c0 = (pk >> (sg_id * 8u)) & 0xFFu;
            threadgroup half4* wdst = (threadgroup half4*)(s_W + lane * 36u + sg_id * 8u);
            wdst[0] = s_cb[c0 * 2u];
            wdst[1] = s_cb[c0 * 2u + 1u];

            ((threadgroup half4*)(s_X + t0 * 36u))[k4]         = v0 ? hm_h4[uint64_t(exp_off + sl0) * in_f4 + g * 8u + k4] : half4(0.0h);
            ((threadgroup half4*)(s_X + (t0 + 16u) * 36u))[k4] = v1 ? hm_h4[uint64_t(exp_off + sl1) * in_f4 + g * 8u + k4] : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, s_W + (sg_r * 16u + 0u) * 36u + kk, 36);
                simdgroup_load(a1, s_W + (sg_r * 16u + 8u) * 36u + kk, 36);
                simdgroup_load(b0, s_X + (sg_c * 16u + 0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, s_X + (sg_c * 16u + 8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* s_out = (threadgroup float*)s_shared;
        simdgroup_store(acc00, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc01, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 8u), 32);
        simdgroup_store(acc10, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc11, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 8u), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_load < p.out_f) {
            float ao_v = float(d_ao[uint64_t(eid) * p.out_f + r_load]);
            for (uint n_loc = sg_id; n_loc < 32u; n_loc += 4u) {
                uint sl = t_start + n_loc;
                if (sl < cnt) {
                    uint slot = exp_off + sl;
                    dn_out[uint64_t(slot) * p.out_f + r_load] = s_out[lane * 32u + n_loc] * ao_v * hm_sc[slot] * sorted_wt[slot];
                }
            }
        }
        if (t_start + 32u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// F3BM v3: 1.50 b/w (8+4-bit) AMX BM=32 BN=32 MoE Gate/Up (4.35 KB cb4)
kernel void moe_gu_amx_32x32_15b(
    device const uint*   codes0     [[buffer(0)]],
    device const half4*  cb4        [[buffer(1)]],
    device const half*   ao         [[buffer(2)]],
    device const half4*  xh4        [[buffer(3)]],
    device const float*  xsc        [[buffer(4)]],
    device const uint*   exp_count  [[buffer(5)]],
    device const uint*   exp_offset [[buffer(6)]],
    device const uint*   sorted_tok [[buffer(7)]],
    device float*        h_mid      [[buffer(8)]],
    constant MoeBmP& p              [[buffer(9)]],
    device const ushort* codes1     [[buffer(10)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;

    threadgroup uint s_shared[1088]; // 4.35 KB: 272 centroids (544 half4), then 32x32 float s_out
    threadgroup half s_W[32 * 36];
    threadgroup half s_X[32 * 36];

    uint row_base = tgid.x * 32u;
    uint exp_off  = exp_offset[eid];
    uint in_f4    = p.in_f >> 2;
    uint r_load   = row_base + lane;
    uint sg_r     = sg_id >> 1;
    uint sg_c     = sg_id & 1u;
    uint k4       = tid & 7u;
    uint t0       = tid >> 3;
    device const uint*   ec0 = codes0 + uint64_t(eid) * p.exp_stride_u2;
    device const ushort* ec1 = codes1 + uint64_t(eid) * p.exp_stride_u2;

    for (uint t_start = 0; t_start < cnt; t_start += 32u) {
        threadgroup half4* s_cb = (threadgroup half4*)s_shared;
        for (uint i = tid; i < 544u; i += 128u) s_cb[i] = cb4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint sl0 = t_start + t0, sl1 = t_start + t0 + 16u;
        bool v0 = (sl0 < cnt), v1 = (sl1 < cnt);
        uint tok0 = v0 ? sorted_tok[exp_off + sl0] : 0u;
        uint tok1 = v1 ? sorted_tok[exp_off + sl1] : 0u;

        for (uint g = 0; g < p.nc4; ++g) {
            uint64_t off = uint64_t(g) * p.out_f + r_load;
            uint pk0 = (r_load < p.out_f) ? ec0[off] : 0u;
            uint pk1 = (r_load < p.out_f) ? uint(ec1[off]) : 0u;
            uint c0 = (pk0 >> (sg_id * 8u)) & 0xFFu;
            uint c1 = (pk1 >> (sg_id * 4u)) & 0xFu;
            threadgroup half4* wdst = (threadgroup half4*)(s_W + lane * 36u + sg_id * 8u);
            wdst[0] = s_cb[c0 * 2u]      + s_cb[(256u + c1) * 2u];
            wdst[1] = s_cb[c0 * 2u + 1u] + s_cb[(256u + c1) * 2u + 1u];

            ((threadgroup half4*)(s_X + t0 * 36u))[k4]         = v0 ? xh4[uint64_t(tok0) * in_f4 + g * 8u + k4] : half4(0.0h);
            ((threadgroup half4*)(s_X + (t0 + 16u) * 36u))[k4] = v1 ? xh4[uint64_t(tok1) * in_f4 + g * 8u + k4] : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, s_W + (sg_r * 16u + 0u) * 36u + kk, 36);
                simdgroup_load(a1, s_W + (sg_r * 16u + 8u) * 36u + kk, 36);
                simdgroup_load(b0, s_X + (sg_c * 16u + 0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, s_X + (sg_c * 16u + 8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* s_out = (threadgroup float*)s_shared;
        simdgroup_store(acc00, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc01, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 8u), 32);
        simdgroup_store(acc10, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc11, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 8u), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_load < p.out_f) {
            float ao_v = float(ao[uint64_t(eid) * p.out_f + r_load]);
            for (uint n_loc = sg_id; n_loc < 32u; n_loc += 4u) {
                uint sl = t_start + n_loc;
                if (sl < cnt) {
                    uint tok = sorted_tok[exp_off + sl];
                    float val = s_out[lane * 32u + n_loc] * ao_v * xsc[tok];
                    uint64_t dst = uint64_t(exp_off + sl) * p.out_f + r_load;
                    if (p.mode == 0u) {
                        h_mid[dst] = val;
                    } else {
                        float gv = h_mid[dst];
                        h_mid[dst] = (gv / (1.0f + exp(-gv))) * val;
                    }
                }
            }
        }
        if (t_start + 32u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// F3BM v3: 1.50 b/w (8+4-bit) AMX BM=32 BN=32 MoE Down (per-expert 4.35 KB cb4)
kernel void moe_down_amx_32x32_15b(
    device const uint*   d_c0       [[buffer(0)]],
    device const half4*  d_cb4      [[buffer(1)]],
    device const half*   d_ao       [[buffer(2)]],
    device const half4*  hm_h4      [[buffer(3)]],
    device const float*  hm_sc      [[buffer(4)]],
    device const uint*   exp_count  [[buffer(5)]],
    device const uint*   exp_offset [[buffer(6)]],
    device const float*  sorted_wt  [[buffer(7)]],
    device float*        dn_out     [[buffer(8)]],
    constant MoeBmP& p              [[buffer(9)]],
    device const ushort* d_c1       [[buffer(10)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint eid = tgid.y;
    uint cnt = exp_count[eid];
    if (cnt == 0u) return;

    threadgroup uint s_shared[1088];
    threadgroup half s_W[32 * 36];
    threadgroup half s_X[32 * 36];

    uint row_base = tgid.x * 32u;
    uint exp_off  = exp_offset[eid];
    uint in_f4    = p.in_f >> 2;
    uint r_load   = row_base + lane;
    uint sg_r     = sg_id >> 1;
    uint sg_c     = sg_id & 1u;
    uint k4       = tid & 7u;
    uint t0       = tid >> 3;
    device const uint*   dc0   = d_c0  + uint64_t(eid) * p.exp_stride_u2;
    device const ushort* dc1   = d_c1  + uint64_t(eid) * p.exp_stride_u2;
    device const half4*  e_cb4 = d_cb4 + uint64_t(eid) * 544u;

    for (uint t_start = 0; t_start < cnt; t_start += 32u) {
        threadgroup half4* s_cb = (threadgroup half4*)s_shared;
        for (uint i = tid; i < 544u; i += 128u) s_cb[i] = e_cb4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint sl0 = t_start + t0, sl1 = t_start + t0 + 16u;
        bool v0 = (sl0 < cnt), v1 = (sl1 < cnt);

        for (uint g = 0; g < p.nc4; ++g) {
            uint64_t off = uint64_t(g) * p.out_f + r_load;
            uint pk0 = (r_load < p.out_f) ? dc0[off] : 0u;
            uint pk1 = (r_load < p.out_f) ? uint(dc1[off]) : 0u;
            uint c0 = (pk0 >> (sg_id * 8u)) & 0xFFu;
            uint c1 = (pk1 >> (sg_id * 4u)) & 0xFu;
            threadgroup half4* wdst = (threadgroup half4*)(s_W + lane * 36u + sg_id * 8u);
            wdst[0] = s_cb[c0 * 2u]      + s_cb[(256u + c1) * 2u];
            wdst[1] = s_cb[c0 * 2u + 1u] + s_cb[(256u + c1) * 2u + 1u];

            ((threadgroup half4*)(s_X + t0 * 36u))[k4]         = v0 ? hm_h4[uint64_t(exp_off + sl0) * in_f4 + g * 8u + k4] : half4(0.0h);
            ((threadgroup half4*)(s_X + (t0 + 16u) * 36u))[k4] = v1 ? hm_h4[uint64_t(exp_off + sl1) * in_f4 + g * 8u + k4] : half4(0.0h);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, s_W + (sg_r * 16u + 0u) * 36u + kk, 36);
                simdgroup_load(a1, s_W + (sg_r * 16u + 8u) * 36u + kk, 36);
                simdgroup_load(b0, s_X + (sg_c * 16u + 0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, s_X + (sg_c * 16u + 8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* s_out = (threadgroup float*)s_shared;
        simdgroup_store(acc00, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc01, s_out + (sg_r * 16u + 0u) * 32u + (sg_c * 16u + 8u), 32);
        simdgroup_store(acc10, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 0u), 32);
        simdgroup_store(acc11, s_out + (sg_r * 16u + 8u) * 32u + (sg_c * 16u + 8u), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_load < p.out_f) {
            float ao_v = float(d_ao[uint64_t(eid) * p.out_f + r_load]);
            for (uint n_loc = sg_id; n_loc < 32u; n_loc += 4u) {
                uint sl = t_start + n_loc;
                if (sl < cnt) {
                    uint slot = exp_off + sl;
                    dn_out[uint64_t(slot) * p.out_f + r_load] = s_out[lane * 32u + n_loc] * ao_v * hm_sc[slot] * sorted_wt[slot];
                }
            }
        }
        if (t_start + 32u < cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Deterministic scatter-add of top-8 expert outputs per token (zero float atomics!)
kernel void moe_scatter_add_batched(
    device const float* dn_out      [[buffer(0)]],
    device const uint*  tok_to_slot [[buffer(1)]],
    device float*       hidden      [[buffer(2)]],
    constant MoeBmP& p              [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint r = gid.x, t = gid.y;
    if (r >= p.out_f || t >= p.T) return;
    float s = 0.0f;
    uint base = t * p.top_k;
    for (uint k = 0; k < p.top_k; ++k) {
        uint slot = tok_to_slot[base + k];
        s += dn_out[uint64_t(slot) * p.out_f + r];
    }
    hidden[uint64_t(t) * p.out_f + r] += s;
}
"""#

struct EmbP    { var tokId: UInt32; var d: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct EmbBatP { var d: UInt32; var T: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct NormP   { var d: UInt32; var eps: Float; var pad0: UInt32; var pad1: UInt32 }
struct BuildP  { var inF: UInt32; var nc: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct BuildBatP { var inF: UInt32; var nc: UInt32; var T: UInt32; var pad: UInt32 }
struct MvBatP   { var outF: UInt32; var nc4: UInt32; var splitK: UInt32; var T: UInt32 }
struct MvP     { var outF: UInt32; var nc4: UInt32; var splitK: UInt32; var pad: UInt32 }
struct QkvP    { var qOut: UInt32; var kvOut: UInt32; var nc4: UInt32; var splitK: UInt32 }
struct RedP    { var outF: UInt32; var splitK: UInt32; var addRes: UInt32; var pad: UInt32 }
struct QkP     { var nHeads: UInt32; var nKv: UInt32; var hd: UInt32; var pos: UInt32; var ropeTheta: Float; var eps: Float; var kvLayerOff: UInt32; var kvMaxSeq: UInt32 }
struct AttnP   { var nHeads: UInt32; var nKv: UInt32; var hd: UInt32; var seqLen: UInt32; var kvLayerOff: UInt32; var kvMaxSeq: UInt32; var scale: Float; var pad: UInt32 }
struct RoutP   { var nExp: UInt32; var d: UInt32; var topK: UInt32; var normTopk: UInt32; var routeP: Float = 1.0; var minK: UInt32 = 8; var pad0: UInt32 = 0; var pad1: UInt32 = 0 }
struct MoeGUP  { var inter: UInt32; var nc4: UInt32; var expStrideU2: UInt32; var pad: UInt32 }
struct MoeDnP  { var outF: UInt32; var nc4: UInt32; var expStrideU2: UInt32; var pad: UInt32 }
struct LmP     { var vocab: UInt32; var d: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct LmBatP   { var vocab: UInt32; var d: UInt32; var T: UInt32; var pad: UInt32 }
struct PrepXP  { var inF: UInt32; var T: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct GemmP   { var outF: UInt32; var inF: UInt32; var nc4: UInt32; var T: UInt32; var addRes: UInt32; var pad0: UInt32; var pad1: UInt32; var pad2: UInt32 }
struct BuckP   { var T: UInt32; var topK: UInt32; var nExp: UInt32; var pad: UInt32 }
struct MoeBmP  { var outF: UInt32; var inF: UInt32; var nc4: UInt32; var expStrideU2: UInt32; var T: UInt32; var topK: UInt32; var mode: UInt32; var pad1: UInt32 }

// MARK: - Byte-Level BPE Tokenizer (Exact Hugging Face tokenizer.json)

final class BPETokenizer {
    let vocabToId: [String: Int]
    let mergeRanks: [String: Int]
    let idToBytes: [[UInt8]]
    let byteToStr: [String]
    let specialTokens: [(text: String, id: Int)]
    let regex: NSRegularExpression
    let vocabCount: Int
    let mergeCount: Int
    var pieceCache: [String: [Int]] = [:]

    static let defaultQwenPattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    init?(path: String, vocabSize: Int) {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let rawVocab = model["vocab"] as? [String: Int],
              let rawMerges = model["merges"] as? [Any] else {
            return nil
        }

        var bs: [Int] = []
        bs.append(contentsOf: 33...126)
        bs.append(contentsOf: 161...172)
        bs.append(contentsOf: 174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 {
            if !bs.contains(b) { bs.append(b); cs.append(256 + n); n += 1 }
        }
        var b2s = [String](repeating: "", count: 256)
        var s2b: [UInt32: UInt8] = [:]
        for idx in 0..<256 {
            let sc = Unicode.Scalar(cs[idx])!
            b2s[bs[idx]] = String(sc)
            s2b[sc.value] = UInt8(bs[idx])
        }
        self.byteToStr = b2s
        self.vocabToId = rawVocab
        self.vocabCount = rawVocab.count

        var ranks: [String: Int] = [:]
        ranks.reserveCapacity(rawMerges.count)
        for (idx, item) in rawMerges.enumerated() {
            if let s = item as? String { ranks[s] = idx }
            else if let pair = item as? [String], pair.count == 2 { ranks[pair[0] + " " + pair[1]] = idx }
        }
        self.mergeRanks = ranks
        self.mergeCount = ranks.count

        var idBytes = [[UInt8]](repeating: [], count: vocabSize)
        for (tokStr, id) in rawVocab where id >= 0 && id < vocabSize {
            var bytes: [UInt8] = []
            bytes.reserveCapacity(tokStr.unicodeScalars.count)
            for sc in tokStr.unicodeScalars {
                if let b = s2b[sc.value] { bytes.append(b) }
                else { bytes.append(contentsOf: String(sc).utf8) }
            }
            idBytes[id] = bytes
        }

        var specials: [(String, Int)] = []
        if let added = root["added_tokens"] as? [[String: Any]] {
            for item in added {
                if let id = item["id"] as? Int, let content = item["content"] as? String {
                    if id >= 0 && id < vocabSize { idBytes[id] = Array(content.utf8) }
                    specials.append((content, id))
                }
            }
        }
        specials.sort { $0.0.count > $1.0.count }
        self.specialTokens = specials
        self.idToBytes = idBytes

        var pattern = BPETokenizer.defaultQwenPattern
        if let pre = root["pre_tokenizer"] as? [String: Any] {
            if let list = pre["pretokenizers"] as? [[String: Any]] {
                for sub in list {
                    if (sub["type"] as? String) == "Split",
                       let patObj = sub["pattern"] as? [String: Any],
                       let rx = patObj["Regex"] as? String {
                        pattern = rx; break
                    }
                }
            } else if (pre["type"] as? String) == "Split",
                      let patObj = pre["pattern"] as? [String: Any],
                      let rx = patObj["Regex"] as? String {
                pattern = rx
            }
        }
        guard let compiled = (try? NSRegularExpression(pattern: pattern)) ??
                             (try? NSRegularExpression(pattern: BPETokenizer.defaultQwenPattern)) else {
            return nil
        }
        self.regex = compiled
    }

    private func encodePiece(_ piece: String) -> [Int] {
        if let hit = pieceCache[piece] { return hit }
        var word: [String] = []
        word.reserveCapacity(piece.utf8.count)
        for b in piece.utf8 { word.append(byteToStr[Int(b)]) }

        while word.count > 1 {
            var bestRank = Int.max
            var bestFirst = "", bestSecond = ""
            for i in 0..<(word.count - 1) {
                let key = word[i] + " " + word[i + 1]
                if let r = mergeRanks[key], r < bestRank {
                    bestRank = r; bestFirst = word[i]; bestSecond = word[i + 1]
                }
            }
            if bestRank == Int.max { break }
            var nextWord: [String] = []
            nextWord.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i + 1 < word.count && word[i] == bestFirst && word[i + 1] == bestSecond {
                    nextWord.append(bestFirst + bestSecond); i += 2
                } else {
                    nextWord.append(word[i]); i += 1
                }
            }
            word = nextWord
        }

        var ids: [Int] = []
        ids.reserveCapacity(word.count)
        for sym in word { if let id = vocabToId[sym] { ids.append(id) } }
        if pieceCache.count < 65536 { pieceCache[piece] = ids }
        return ids
    }

    private func encodePlain(_ text: String) -> [Int] {
        if text.isEmpty { return [] }
        let normalized = text.precomposedStringWithCanonicalMapping
        let ns = normalized as NSString
        let matches = regex.matches(in: normalized, range: NSRange(location: 0, length: ns.length))
        var out: [Int] = []
        for m in matches { out.append(contentsOf: encodePiece(ns.substring(with: m.range))) }
        return out
    }

    func encode(_ text: String, allowSpecial: Bool = false) -> [Int] {
        if !allowSpecial || specialTokens.isEmpty { return encodePlain(text) }
        var out: [Int] = []
        var cur = text.startIndex, bufStart = cur
        while cur < text.endIndex {
            var matched: (String, Int)? = nil
            for (st, id) in specialTokens {
                if text[cur...].hasPrefix(st) { matched = (st, id); break }
            }
            if let (st, id) = matched {
                if bufStart < cur { out.append(contentsOf: encodePlain(String(text[bufStart..<cur]))) }
                out.append(id)
                cur = text.index(cur, offsetBy: st.count)
                bufStart = cur
            } else {
                cur = text.index(after: cur)
            }
        }
        if bufStart < text.endIndex { out.append(contentsOf: encodePlain(String(text[bufStart..<text.endIndex]))) }
        return out
    }
}

func flushValidUTF8(_ buf: inout [UInt8]) -> String {
    if buf.isEmpty { return "" }
    if let s = String(bytes: buf, encoding: .utf8) { buf.removeAll(keepingCapacity: true); return s }
    for trim in 1...min(3, buf.count) {
        let cut = buf.count - trim
        if cut > 0, let s = String(bytes: buf[0..<cut], encoding: .utf8) {
            buf = Array(buf[cut...]); return s
        }
    }
    if buf.count >= 4 {
        let s = String(decoding: buf, as: UTF8.self)
        buf.removeAll(keepingCapacity: true)
        return s
    }
    return ""
}

func autoFindTokenizer(modelPath: String) -> String? {
    let fm = FileManager.default
    let sibling = (modelPath as NSString).deletingLastPathComponent + "/tokenizer.json"
    if fm.fileExists(atPath: sibling) { return sibling }
    let hfBase = (NSHomeDirectory() as NSString).appendingPathComponent(".cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots")
    if let snaps = try? fm.contentsOfDirectory(atPath: hfBase) {
        for snap in snaps.sorted().reversed() {
            let cand = (hfBase as NSString).appendingPathComponent(snap + "/tokenizer.json")
            if fm.fileExists(atPath: cand) { return cand }
        }
    }
    return nil
}

// MARK: - CLI Parsing

@inline(__always) func align64(_ x: Int) -> Int { ((x + 63) / 64) * 64 }
@inline(__always) func align16K(_ x: Int) -> Int { ((x + 16383) / 16384) * 16384 }

let args = CommandLine.arguments
if args.count < 2 {
    print("""
    Usage: flash3b_lut_moe_engine <model.f3bm> [options]
      --serve [port]            OpenAI-compatible HTTP server (default port: 8080, SSE + KV prefix cache)
      --host 127.0.0.1          Bind host for --serve
      --model_name <id>         Model ID advertised by /v1/models (default: qwen3-30b-a3b-tilelut)
      --tokenizer <path>        Path to Hugging Face tokenizer.json (auto-discovered if cached)
      --chat                    Interactive multi-turn ChatML REPL (/clear, /stats, /quit)
      --prompt "..."            Single-turn prompt
      --system "..."            Optional system prompt
      --max_tokens 512          Max tokens per turn
      --ctx 4096                KV cache capacity: 256..32768 (default: 4096)
      --prefill_chunk 512       Batched AMX prefill chunk size: 1..512 (default: 512; 1 = legacy T=1)
      --bench_prefill 1024      Run batched AMX vs T=1 prefill parity + speed benchmark
      --profile                 Run per-stage 48-layer GPU latency/bandwidth breakdown
      --lm_int4                 Repack lm_head to group-32 INT4 on GPU at startup (175 MB, faster decode)
      --topk 6                  Override active MoE experts per token (1..8, default: model header)
      --temp 0.7                Sampling temperature (Qwen3-Instruct-2507 default: 0.7; 0 = greedy)
      --top_p 0.8               Nucleus Top-P (default: 0.8)
      --top_k 20                Top-K (default: 20)
      --presence_penalty 1.0    Presence penalty (default: 1.0)
      --greedy                  Force deterministic argmax decoding
      --bench_tokens 128        Decode benchmark tokens when no mode flag is passed
      --eval_stdin              Machine mode for eval_30b_moe_metal.py (uses batched prefill!)
      --tokenize_stdin          Verify BPE token IDs line-by-line from stdin
    """)
    exit(1)
}

let modelPath = args[1]
var userPrompt: String? = nil
var systemPrompt: String? = nil
var tokenizerPathArg: String? = nil
var chatMode = false
var serveMode = false
var serveHost = "127.0.0.1"
var servePort: UInt16 = 8080
var modelName = "qwen3-30b-a3b-tilelut"
var maxTokens = -1
var benchTokens = 128
var profileMode = false
var lmInt4 = false
var overrideTopK = 0
var routeP: Float = 1.0
var minK: Int = 4
var benchCtx = false
struct Q4MatP { var outF, inF, T, addRes: UInt32 }
struct Q4QkvP { var qOut, kvOut, inF, pad: UInt32 }
var kvInt8 = false
var attnInt4Path = ""
var benchPrefill = 0
var benchVerify = false
var specK = 0
var prefillChunkSize = 512
var maxSeq = 4096
var temp: Float = 0.7
var topP: Float = 0.8
var topKVal: Int = 20
var presencePenalty: Float = 1.0
var useGreedy = false
var evalStdin = false
var tokenizeStdin = false

var iArg = 2
while iArg < args.count {
    let flag = args[iArg]
    if flag == "--prompt" && iArg + 1 < args.count { userPrompt = args[iArg + 1]; iArg += 2 }
    else if flag == "--system" && iArg + 1 < args.count { systemPrompt = args[iArg + 1]; iArg += 2 }
    else if flag == "--tokenizer" && iArg + 1 < args.count { tokenizerPathArg = args[iArg + 1]; iArg += 2 }
    else if flag == "--chat" { chatMode = true; iArg += 1 }
    else if flag == "--serve" {
        serveMode = true
        if iArg + 1 < args.count, let p = UInt16(args[iArg + 1]) { servePort = p; iArg += 2 }
        else { iArg += 1 }
    }
    else if flag == "--host" && iArg + 1 < args.count { serveHost = args[iArg + 1]; iArg += 2 }
    else if flag == "--model_name" && iArg + 1 < args.count { modelName = args[iArg + 1]; iArg += 2 }
    else if flag == "--max_tokens" && iArg + 1 < args.count { maxTokens = Int(args[iArg + 1]) ?? 512; iArg += 2 }
    else if flag == "--ctx" && iArg + 1 < args.count { maxSeq = max(256, min(32768, Int(args[iArg + 1]) ?? 4096)); iArg += 2 }
    else if flag == "--prefill_chunk" && iArg + 1 < args.count { prefillChunkSize = max(1, min(512, Int(args[iArg + 1]) ?? 512)); iArg += 2 }
    else if flag == "--bench_prefill" {
        if iArg + 1 < args.count, let n = Int(args[iArg + 1]) { benchPrefill = n; iArg += 2 }
        else { benchPrefill = 1024; iArg += 1 }
    }
    else if flag == "--temp" && iArg + 1 < args.count { temp = Float(args[iArg + 1]) ?? 0.7; iArg += 2 }
    else if flag == "--top_p" && iArg + 1 < args.count { topP = Float(args[iArg + 1]) ?? 0.8; iArg += 2 }
    else if flag == "--top_k" && iArg + 1 < args.count { topKVal = max(1, Int(args[iArg + 1]) ?? 20); iArg += 2 }
    else if flag == "--presence_penalty" && iArg + 1 < args.count { presencePenalty = Float(args[iArg + 1]) ?? 1.0; iArg += 2 }
    else if flag == "--greedy" { useGreedy = true; iArg += 1 }
    else if flag == "--profile" { profileMode = true; iArg += 1 }
    else if flag == "--bench_verify" { benchVerify = true; iArg += 1 }
    else if flag == "--spec" && iArg + 1 < args.count { specK = max(0, min(7, Int(args[iArg + 1]) ?? 0)); iArg += 2 }
    else if flag == "--lm_int4" { lmInt4 = true; iArg += 1 }
    else if flag == "--topk" && iArg + 1 < args.count { overrideTopK = Int(args[iArg + 1]) ?? 0; iArg += 2 }
    else if flag == "--route_p" && iArg + 1 < args.count { routeP = max(0.1, min(1.0, Float(args[iArg + 1]) ?? 1.0)); iArg += 2 }
    else if flag == "--min_k" && iArg + 1 < args.count { minK = max(1, min(8, Int(args[iArg + 1]) ?? 4)); iArg += 2 }
    else if flag == "--bench_ctx" { benchCtx = true; iArg += 1 }
    else if flag == "--kv_int8" { kvInt8 = true; iArg += 1 }
    else if flag == "--attn_int4" && iArg + 1 < args.count { attnInt4Path = args[iArg + 1]; iArg += 2 }
    else if flag == "--bench_tokens" && iArg + 1 < args.count { benchTokens = Int(args[iArg + 1]) ?? 128; iArg += 2 }
    else if flag == "--eval_stdin" { evalStdin = true; iArg += 1 }
    else if flag == "--tokenize_stdin" { tokenizeStdin = true; iArg += 1 }
    else { iArg += 1 }
}
if maxTokens < 0 { maxTokens = (chatMode || serveMode) ? 512 : 256 }
if evalStdin && maxSeq > 2048 { maxSeq = 2048 }
if benchPrefill > 0 && maxSeq < benchPrefill + 64 { maxSeq = benchPrefill + 64 }

if tokenizeStdin {
    let tPath = tokenizerPathArg ?? autoFindTokenizer(modelPath: modelPath)
    guard let p = tPath, let bpe = BPETokenizer(path: p, vocabSize: 151936) else {
        fputs("Error: could not load tokenizer.json\n", stderr); exit(1)
    }
    while let line = readLine() {
        let decodedLine = line.replacingOccurrences(of: "\\n", with: "\n")
        print(bpe.encode(decodedLine, allowSpecial: false).map(String.init).joined(separator: " "))
        fflush(stdout)
    }
    exit(0)
}

// MARK: - mmap & Metal Setup

let tLoad0 = CFAbsoluteTimeGetCurrent()
let fd = open(modelPath, O_RDONLY)
guard fd >= 0 else { fatalError("Cannot open \(modelPath)") }
var st = stat(); fstat(fd, &st)
let fileSize = Int(st.st_size)
let mapped = mmap(nil, fileSize, PROT_READ, MAP_PRIVATE, fd, 0)
guard mapped != MAP_FAILED, let basePtr = mapped else { fatalError("mmap failed") }

let magic = String(bytes: UnsafeBufferPointer(start: basePtr.assumingMemoryBound(to: UInt8.self), count: 4), encoding: .ascii) ?? ""
guard magic == "F3BM" else { fatalError("Invalid magic: \(magic)") }

let u32Ptr = basePtr.advanced(by: 4).assumingMemoryBound(to: UInt32.self)
let fileVer = Int(u32Ptr[0])
let is1CbMoE = (fileVer == 2)
let is15bMoE = (fileVer == 3)
let nL = Int(u32Ptr[1]), d = Int(u32Ptr[2]), qOut = Int(u32Ptr[3]), kvOut = Int(u32Ptr[4])
let nHeads = Int(u32Ptr[5]), nKv = Int(u32Ptr[6]), hd = Int(u32Ptr[7])
let nExp = Int(u32Ptr[8]), topK = (overrideTopK > 0 ? min(overrideTopK, Int(u32Ptr[9])) : Int(u32Ptr[9])), inter = Int(u32Ptr[10]), V = Int(u32Ptr[11])
let normTopk = Int(u32Ptr[12]), nRef = Int(u32Ptr[13])

let f32Ptr = basePtr.advanced(by: 68).assumingMemoryBound(to: Float.self)
let ropeTheta = f32Ptr[0], rmsEps = f32Ptr[1]

let u64Ptr = basePtr.advanced(by: 80).assumingMemoryBound(to: UInt64.self)
let offEmbQ = Int(u64Ptr[0]), offEmbSc = Int(u64Ptr[1])
let offLmQ  = Int(u64Ptr[2]), offLmSc  = Int(u64Ptr[3])
let offFnorm = Int(u64Ptr[4]), offVocab = Int(u64Ptr[5]), offRef = Int(u64Ptr[6])
let offLayers = Int(u64Ptr[7]), layerStride = Int(u64Ptr[8])

var curOff = 0
func nextOff(_ nb: Int) -> Int { let s = align64(curOff); curOff = s + nb; return s }
let oInNorm = nextOff(d * 4), oPostNorm = nextOff(d * 4), oQNorm = nextOff(hd * 4), oKNorm = nextOff(hd * 4)
let oRouter = nextOff(nExp * d * 2)
let oQCodes = nextOff((d/32)*qOut*8),  oQCb = nextOff(2*256*8*2), oQIx = nextOff(d*2),     oQAo = nextOff(qOut*2)
let oKCodes = nextOff((d/32)*kvOut*8), oKCb = nextOff(2*256*8*2), oKIx = nextOff(d*2),     oKAo = nextOff(kvOut*2)
let oVCodes = nextOff((d/32)*kvOut*8), oVCb = nextOff(2*256*8*2), oVIx = nextOff(d*2),     oVAo = nextOff(kvOut*2)
let oOCodes = nextOff((qOut/32)*d*8),  oOCb = nextOff(2*256*8*2), oOIx = nextOff(qOut*2),  oOAo = nextOff(d*2)
let gExpStrideU2 = (d / 32) * inter
let dExpStrideU2 = (inter / 32) * d
let moeCodeB = (is1CbMoE || is15bMoE) ? 4 : 8
let moeCbCnt = (is1CbMoE || is15bMoE) ? 1 : 2
let moeCbEnt = is15bMoE ? 272 : (moeCbCnt * 256)
let oGCodes = nextOff(nExp*gExpStrideU2*moeCodeB), oGC1 = is15bMoE ? nextOff(nExp*gExpStrideU2*2) : 0, oGCb = nextOff(moeCbEnt*8*2), oGIx = nextOff(d*2), oGAo = nextOff(nExp*inter*2)
let oUCodes = nextOff(nExp*gExpStrideU2*moeCodeB), oUC1 = is15bMoE ? nextOff(nExp*gExpStrideU2*2) : 0, oUCb = nextOff(moeCbEnt*8*2), oUIx = nextOff(d*2), oUAo = nextOff(nExp*inter*2)
let oDnCodes = nextOff(nExp*dExpStrideU2*moeCodeB), oDnC1 = is15bMoE ? nextOff(nExp*dExpStrideU2*2) : 0, oDnCb = nextOff(nExp*moeCbEnt*8*2), oDnIx = nextOff(nExp*inter*2), oDnAo = nextOff(nExp*d*2)

guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
func mkP(_ n: String) throws -> MTLComputePipelineState { try dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }

// T=1 Decode Pipelines
let pEmb = try mkP("embed_int8"), pNorm = try mkP("rms_norm")
let pBuild = try mkP("build_lut"), pBuild3 = try mkP("build_lut_3")
let pBuild2 = try mkP(is15bMoE ? "build_lut_2_15b" : (is1CbMoE ? "build_lut_2_1cb" : "build_lut_2")), pBuildDn = try mkP(is15bMoE ? "build_lut_moe_down_15b" : (is1CbMoE ? "build_lut_moe_down_1cb" : "build_lut_moe_down"))
let pQkv = try mkP("mv_qkv_fused"), pMv = try mkP("mv_l1_sk"), pRed = try mkP("reduce_sk")
let pQk = try mkP("qknorm_rope_kv"), pAttn = try mkP("gqa_attn_simd")
let pRoutLog = try mkP("moe_router_logits"), pRoutSel = try mkP("moe_router_select")
let pMoeGU = try mkP(is15bMoE ? "moe_gate_up_swiglu_15b" : (is1CbMoE ? "moe_gate_up_swiglu_1cb" : "moe_gate_up_swiglu_fused")), pMoeDn = try mkP(is15bMoE ? "moe_down_l1_15b" : (is1CbMoE ? "moe_down_l1_1cb" : "moe_down_l1")), pSum8 = try mkP("moe_sum8_residual")
let pLM = try mkP("lm_head_int8"), pLM4 = try mkP("lm_head_int4"), pRepackLM4 = try mkP("repack_lm_int8_to_int4")
let pAttnGrp = try mkP("gqa_attn_grouped_sk"), pAttnGrpRed = try mkP("gqa_attn_grouped_reduce")
let pQkI8 = try mkP("qknorm_rope_kv_i8"), pAttnGrpI8 = try mkP("gqa_attn_grouped_sk_i8")
let pQkBatI8 = try mkP("qknorm_rope_kv_batched_i8"), pAttnBatI8 = try mkP("gqa_attn_simd_batched_i8")
let pQ4Qkv = try mkP("q4_qkv_matvec"), pQ4Mv = try mkP("q4_matvec"), pQ4Gemm = try mkP("q4_gemm_batched")
let pArgmax1 = try mkP("argmax_f32_stage1"), pArgmax2 = try mkP("argmax_f32_stage2")
let pLMBat = try mkP("lm_head_int8_batched"), pLM4Bat = try mkP("lm_head_int4_batched")

// Batched AMX Prefill Pipelines
let pEmbBat = try mkP("embed_int8_batched"), pNormBat = try mkP("rms_norm_batched")
let pPrepX = try mkP("prep_x_fp16"), pPrepXDn = try mkP("prep_x_fp16_moe_down")
let pAmxGemm = try mkP("lut_amx_gemm")
let pQkBat = try mkP("qknorm_rope_kv_batched"), pAttnBat = try mkP("gqa_attn_simd_batched")
let pRoutLogBat = try mkP("moe_router_logits_batched"), pRoutSelBat = try mkP("moe_router_select_batched")
let pBucket = try mkP("moe_bucket_experts")
let pMoeGUBat = try mkP(is15bMoE ? "moe_gu_amx_32x32_15b" : (is1CbMoE ? "moe_gu_amx_32x32_1cb" : "moe_gu_amx_32x32")), pMoeDnBat = try mkP(is15bMoE ? "moe_down_amx_32x32_15b" : (is1CbMoE ? "moe_down_amx_32x32_1cb" : "moe_down_amx_32x32"))
let pSmallGemm = try mkP("lut_smallT_gemm"), pMoeGUSmall = try mkP("moe_gu_smallT"), pMoeDnSmall = try mkP("moe_down_smallT")
let pBuildBat = try mkP("build_lut_bat"), pBuild3Bat = try mkP("build_lut_3_bat"), pBuild2Bat = try mkP("build_lut_2_bat"), pBuildDnBat = try mkP("build_lut_moe_down_bat")
let pQkvSmall = try mkP("mv_qkv_lut_smallT"), pMvSmall = try mkP("mv_l1_sk_smallT"), pRedSmall = try mkP("reduce_sk_smallT")
let pMoeGULutS = try mkP("moe_gu_lut_smallT"), pMoeDnLutS = try mkP("moe_down_lut_smallT")
let pScatterBat = try mkP("moe_scatter_add_batched")

func makeNoCopy(offset: Int, bytes: Int) -> MTLBuffer {
    let len = min(align16K(bytes), fileSize - offset)
    guard let b = dev.makeBuffer(bytesNoCopy: UnsafeMutableRawPointer(mutating: basePtr.advanced(by: offset)),
                                 length: len, options: .storageModeShared, deallocator: nil) else {
        fatalError("makeBuffer bytesNoCopy failed at off=\(offset) len=\(len)")
    }
    return b
}

var layerBufs: [MTLBuffer] = []
for l in 0..<nL { layerBufs.append(makeNoCopy(offset: offLayers + l * layerStride, bytes: layerStride)) }
let embQBuf = makeNoCopy(offset: offEmbQ, bytes: V * d)
let embScBuf = makeNoCopy(offset: offEmbSc, bytes: V * (d / 32) * 2)
let lmQBuf = makeNoCopy(offset: offLmQ, bytes: V * d)
let lmScBuf = makeNoCopy(offset: offLmSc, bytes: V * (d / 32) * 2)
var lmQ4Buf: MTLBuffer? = nil
var lmSc4Buf: MTLBuffer? = nil
if lmInt4 {
    let q4b = dev.makeBuffer(length: V * (d / 2), options: .storageModeShared)!
    let s4b = dev.makeBuffer(length: V * (d / 32) * 2, options: .storageModeShared)!
    let cbR = q.makeCommandBuffer()!, encR = cbR.makeComputeCommandEncoder()!
    var lpR = LmP(vocab: UInt32(V), d: UInt32(d), pad0: 0, pad1: 0)
    encR.setComputePipelineState(pRepackLM4)
    encR.setBuffer(lmQBuf, offset: 0, index: 0); encR.setBuffer(lmScBuf, offset: 0, index: 1)
    encR.setBuffer(q4b, offset: 0, index: 2); encR.setBuffer(s4b, offset: 0, index: 3)
    encR.setBytes(&lpR, length: MemoryLayout<LmP>.stride, index: 4)
    encR.dispatchThreadgroups(MTLSize(width: ((d/32) + 15)/16, height: (V + 15)/16, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
    encR.endEncoding(); cbR.commit(); cbR.waitUntilCompleted()
    lmQ4Buf = q4b; lmSc4Buf = s4b
}
let fnormBuf = makeNoCopy(offset: offFnorm, bytes: d * 4)

var vocab: [String] = []
vocab.reserveCapacity(V)
do {
    var vp = basePtr.advanced(by: offVocab)
    let vc = Int(vp.load(as: UInt32.self)); vp = vp.advanced(by: 4)
    for _ in 0..<vc {
        let len = Int(vp.loadUnaligned(as: UInt16.self)); vp = vp.advanced(by: 2)
        let s = String(bytes: UnsafeBufferPointer(start: vp.assumingMemoryBound(to: UInt8.self), count: len), encoding: .utf8) ?? ""
        vocab.append(s); vp = vp.advanced(by: len)
    }
}

let bpeTokenizer: BPETokenizer? = evalStdin ? nil : {
    guard let p = tokenizerPathArg ?? autoFindTokenizer(modelPath: modelPath) else { return nil }
    return BPETokenizer(path: p, vocabSize: V)
}()
let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0

// Scratch Buffers (T=1 + Batched T<=64 = ~10.8 MB total)
let MAX_CHUNK = 512
let kvElemBytes = kvInt8 ? 1 : 2
let kvScaleBytes = kvInt8 ? (nL * maxSeq * nKv * 2) : 16
let kvBytesTotal = 2 * (nL * maxSeq * kvOut * kvElemBytes + (kvInt8 ? kvScaleBytes : 0))
let hiddenBuf = dev.makeBuffer(length: d * 4, options: .storageModeShared)!
let normBuf   = dev.makeBuffer(length: d * 4, options: .storageModeShared)!
let qBuf      = dev.makeBuffer(length: qOut * 4, options: .storageModeShared)!
let kBuf      = dev.makeBuffer(length: kvOut * 4, options: .storageModeShared)!
let vBuf      = dev.makeBuffer(length: kvOut * 4, options: .storageModeShared)!
let attnOutBuf = dev.makeBuffer(length: qOut * 4, options: .storageModeShared)!
let lutA      = dev.makeBuffer(length: 512 * 512 * 2, options: .storageModeShared)!
let lutB      = dev.makeBuffer(length: 512 * 512 * 2, options: .storageModeShared)!
let lutC      = dev.makeBuffer(length: 512 * 512 * 2, options: .storageModeShared)!
let lutDn8    = dev.makeBuffer(length: 8 * (inter / 8) * 512 * 2, options: .storageModeShared)!
let lutBatA   = dev.makeBuffer(length: 8 * (qOut / 8) * 512 * 2, options: .storageModeShared)!
let lutBatB   = dev.makeBuffer(length: 8 * (d / 8) * 512 * 2, options: .storageModeShared)!
let lutBatC   = dev.makeBuffer(length: 8 * (d / 8) * 512 * 2, options: .storageModeShared)!
let lutBatDn  = dev.makeBuffer(length: 8 * topK * (inter / 8) * 512 * 2, options: .storageModeShared)!
let partsBatBuf = dev.makeBuffer(length: 8 * 4 * d * 4, options: .storageModeShared)!
let partsBuf  = dev.makeBuffer(length: 8 * qOut * 4, options: .storageModeShared)!
let routLogBuf = dev.makeBuffer(length: nExp * 4, options: .storageModeShared)!
let eidsBuf   = dev.makeBuffer(length: topK * 4, options: .storageModeShared)!
let ewtsBuf   = dev.makeBuffer(length: topK * 4, options: .storageModeShared)!
let hMidBuf   = dev.makeBuffer(length: topK * inter * 4, options: .storageModeShared)!
let dnPartsBuf = dev.makeBuffer(length: topK * d * 4, options: .storageModeShared)!
let logitsBuf = dev.makeBuffer(length: V * 4, options: .storageModeShared)!
let logitsBatBuf    = dev.makeBuffer(length: 8 * V * 4, options: .storageModeShared)!
let attnPartBuf     = dev.makeBuffer(length: nHeads * 32 * hd * 4, options: .storageModeShared)!
let attnMlBuf       = dev.makeBuffer(length: nHeads * 32 * 2 * 4, options: .storageModeShared)!
let argmaxPartValBuf = dev.makeBuffer(length: 128 * 4, options: .storageModeShared)!
let argmaxPartIdxBuf = dev.makeBuffer(length: 128 * 4, options: .storageModeShared)!
let argmaxOutBuf    = dev.makeBuffer(length: 16, options: .storageModeShared)!
let activeExpCntBuf = dev.makeBuffer(length: 16, options: .storageModeShared)!
let kCache    = dev.makeBuffer(length: nL * maxSeq * kvOut * kvElemBytes, options: .storageModeShared)!
let vCache    = dev.makeBuffer(length: nL * maxSeq * kvOut * kvElemBytes, options: .storageModeShared)!
let kScaleBuf = dev.makeBuffer(length: kvScaleBytes, options: .storageModeShared)!
let vScaleBuf = dev.makeBuffer(length: kvScaleBytes, options: .storageModeShared)!

let attnQ4Buf: MTLBuffer?
var attnQ4LayerStride = 0
var attnQ4OffQQ = 0, attnQ4OffQS = 0, attnQ4OffKQ = 0, attnQ4OffKS = 0
var attnQ4OffVQ = 0, attnQ4OffVS = 0, attnQ4OffOQ = 0, attnQ4OffOS = 0
if !attnInt4Path.isEmpty {
    let afd = open(attnInt4Path, O_RDONLY)
    guard afd >= 0 else { fatalError("Failed to open --attn_int4 sidecar: \(attnInt4Path)") }
    var ast = stat()
    fstat(afd, &ast)
    let afSize = Int(ast.st_size)
    let aPs = Int(getpagesize())
    let aAligned = ((afSize + aPs - 1) / aPs) * aPs
    let aPtr = mmap(nil, aAligned, PROT_READ, MAP_PRIVATE, afd, 0)
    guard aPtr != MAP_FAILED, let aBase = aPtr else { fatalError("mmap failed for --attn_int4 sidecar") }
    let hdr = aBase.assumingMemoryBound(to: UInt32.self)
    // Magic "F3AQ" little-endian = 0x51413346
    guard hdr[0] == 0x51413346, hdr[1] == 1, Int(hdr[2]) == nL, Int(hdr[3]) == d, Int(hdr[4]) == qOut, Int(hdr[5]) == kvOut, Int(hdr[6]) == 32 else {
        fatalError("Invalid F3AQ sidecar header or dimension mismatch")
    }
    attnQ4LayerStride = Int(hdr[7])
    let qQ = qOut * (d / 2), qS = qOut * (d / 32) * 2
    let kQ = kvOut * (d / 2), kS = kvOut * (d / 32) * 2
    let oQ = d * (qOut / 2)
    attnQ4OffQQ = 0
    attnQ4OffQS = qQ
    attnQ4OffKQ = attnQ4OffQS + qS
    attnQ4OffKS = attnQ4OffKQ + kQ
    attnQ4OffVQ = attnQ4OffKS + kS
    attnQ4OffVS = attnQ4OffVQ + kQ
    attnQ4OffOQ = attnQ4OffVS + kS
    attnQ4OffOS = attnQ4OffOQ + oQ
    attnQ4Buf = dev.makeBuffer(bytesNoCopy: aBase, length: aAligned, options: .storageModeShared, deallocator: nil)!
} else {
    attnQ4Buf = nil
}


// Batched Prefill Scratch Buffers (MAX_CHUNK = 64)
let tokIdsBatBuf = dev.makeBuffer(length: MAX_CHUNK * 4, options: .storageModeShared)!
let hiddenBatBuf = dev.makeBuffer(length: MAX_CHUNK * d * 4, options: .storageModeShared)!
let normBatBuf   = dev.makeBuffer(length: MAX_CHUNK * d * 4, options: .storageModeShared)!
let qBatBuf      = dev.makeBuffer(length: MAX_CHUNK * qOut * 4, options: .storageModeShared)!
let kBatBuf      = dev.makeBuffer(length: MAX_CHUNK * kvOut * 4, options: .storageModeShared)!
let vBatBuf      = dev.makeBuffer(length: MAX_CHUNK * kvOut * 4, options: .storageModeShared)!
let attnBatBuf   = dev.makeBuffer(length: MAX_CHUNK * qOut * 4, options: .storageModeShared)!
let xHalfABuf    = dev.makeBuffer(length: MAX_CHUNK * qOut * 2, options: .storageModeShared)!
let xScaleABuf   = dev.makeBuffer(length: MAX_CHUNK * 4, options: .storageModeShared)!
let routLogBatBuf = dev.makeBuffer(length: MAX_CHUNK * nExp * 4, options: .storageModeShared)!
let eidsBatBuf   = dev.makeBuffer(length: MAX_CHUNK * topK * 4, options: .storageModeShared)!
let ewtsBatBuf   = dev.makeBuffer(length: MAX_CHUNK * topK * 4, options: .storageModeShared)!
let expCntBuf    = dev.makeBuffer(length: nExp * 4, options: .storageModeShared)!
let expOffBuf    = dev.makeBuffer(length: nExp * 4, options: .storageModeShared)!
let sortTokBuf   = dev.makeBuffer(length: MAX_CHUNK * topK * 4, options: .storageModeShared)!
let sortExpBuf   = dev.makeBuffer(length: MAX_CHUNK * topK * 4, options: .storageModeShared)!
let sortWtBuf    = dev.makeBuffer(length: MAX_CHUNK * topK * 4, options: .storageModeShared)!
let tok2SlotBuf  = dev.makeBuffer(length: MAX_CHUNK * topK * 4, options: .storageModeShared)!
let hMidBatBuf   = dev.makeBuffer(length: MAX_CHUNK * topK * inter * 4, options: .storageModeShared)!
let hMidHalfBuf  = dev.makeBuffer(length: MAX_CHUNK * topK * inter * 2, options: .storageModeShared)!
let hMidScaleBuf = dev.makeBuffer(length: MAX_CHUNK * topK * 4, options: .storageModeShared)!
let dnOutBatBuf  = dev.makeBuffer(length: MAX_CHUNK * topK * d * 4, options: .storageModeShared)!

// MARK: - Inference Steps (T=1 Decode + Batched AMX Prefill)

func stepToken(tokId: Int, pos: Int, runLM: Bool) -> (wallMs: Double, gpuMs: Double) {
    let t0 = CFAbsoluteTimeGetCurrent()
    let cb = q.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    var ep = EmbP(tokId: UInt32(tokId), d: UInt32(d), pad0: 0, pad1: 0)
    enc.setComputePipelineState(pEmb)
    enc.setBuffer(embQBuf, offset: 0, index: 0); enc.setBuffer(embScBuf, offset: 0, index: 1)
    enc.setBuffer(hiddenBuf, offset: 0, index: 2); enc.setBytes(&ep, length: MemoryLayout<EmbP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: (d + 255)/256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    var np = NormP(d: UInt32(d), eps: rmsEps, pad0: 0, pad1: 0)
    var bpD = BuildP(inF: UInt32(d), nc: UInt32(d/8), pad0: 0, pad1: 0)
    var bpQ = BuildP(inF: UInt32(qOut), nc: UInt32(qOut/8), pad0: 0, pad1: 0)
    var bpDn = BuildP(inF: UInt32(inter), nc: UInt32(inter/8), pad0: 0, pad1: 0)
    var qkvp = QkvP(qOut: UInt32(qOut), kvOut: UInt32(kvOut), nc4: UInt32(d/32), splitK: 1)
    var mpO = MvP(outF: UInt32(d), nc4: UInt32(qOut/32), splitK: 8, pad: 0)
    var rpO = RedP(outF: UInt32(d), splitK: 8, addRes: 1, pad: 0)
    var routP = RoutP(nExp: UInt32(nExp), d: UInt32(d), topK: UInt32(topK), normTopk: UInt32(normTopk), routeP: routeP, minK: UInt32(min(minK, topK)))
    var gup = MoeGUP(inter: UInt32(inter), nc4: UInt32(d/32), expStrideU2: UInt32(gExpStrideU2), pad: 0)
    var dnp = MoeDnP(outF: UInt32(d), nc4: UInt32(inter/32), expStrideU2: UInt32(dExpStrideU2), pad: 0)
    var rpSum = RedP(outF: UInt32(d), splitK: UInt32(topK), addRes: 1, pad: 0)
    let qkvTGs = (qOut + 127) / 128 + 2 * ((kvOut + 127) / 128)

    for l in 0..<nL {
        let lb = layerBufs[l]
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(hiddenBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oInNorm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        if let ab = attnQ4Buf {
            let lBase = 256 + l * attnQ4LayerStride
            var q4qkv = Q4QkvP(qOut: UInt32(qOut), kvOut: UInt32(kvOut), inF: UInt32(d), pad: 0)
            enc.setComputePipelineState(pQ4Qkv)
            enc.setBuffer(normBuf, offset: 0, index: 0)
            enc.setBuffer(ab, offset: lBase + attnQ4OffQQ, index: 1); enc.setBuffer(ab, offset: lBase + attnQ4OffQS, index: 2); enc.setBuffer(qBuf, offset: 0, index: 3)
            enc.setBuffer(ab, offset: lBase + attnQ4OffKQ, index: 4); enc.setBuffer(ab, offset: lBase + attnQ4OffKS, index: 5); enc.setBuffer(kBuf, offset: 0, index: 6)
            enc.setBuffer(ab, offset: lBase + attnQ4OffVQ, index: 7); enc.setBuffer(ab, offset: lBase + attnQ4OffVS, index: 8); enc.setBuffer(vBuf, offset: 0, index: 9)
            enc.setBytes(&q4qkv, length: MemoryLayout<Q4QkvP>.stride, index: 10)
            let q4QkvTGs = (qOut + 7) / 8 + 2 * ((kvOut + 7) / 8)
            enc.dispatchThreadgroups(MTLSize(width: q4QkvTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pBuild3)
            enc.setBuffer(normBuf, offset: 0, index: 0)
            enc.setBuffer(lb, offset: oQIx, index: 1); enc.setBuffer(lb, offset: oQCb, index: 2); enc.setBuffer(lutA, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oKIx, index: 4); enc.setBuffer(lb, offset: oKCb, index: 5); enc.setBuffer(lutB, offset: 0, index: 6)
            enc.setBuffer(lb, offset: oVIx, index: 7); enc.setBuffer(lb, offset: oVCb, index: 8); enc.setBuffer(lutC, offset: 0, index: 9)
            enc.setBytes(&bpD, length: MemoryLayout<BuildP>.stride, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: d/32, height: 2, depth: 3), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pQkv)
            enc.setBuffer(lb, offset: oQCodes, index: 0); enc.setBuffer(lutA, offset: 0, index: 1); enc.setBuffer(lb, offset: oQAo, index: 2); enc.setBuffer(qBuf, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oKCodes, index: 4); enc.setBuffer(lutB, offset: 0, index: 5); enc.setBuffer(lb, offset: oKAo, index: 6); enc.setBuffer(kBuf, offset: 0, index: 7)
            enc.setBuffer(lb, offset: oVCodes, index: 8); enc.setBuffer(lutC, offset: 0, index: 9); enc.setBuffer(lb, offset: oVAo, index: 10); enc.setBuffer(vBuf, offset: 0, index: 11)
            enc.setBytes(&qkvp, length: MemoryLayout<QkvP>.stride, index: 12)
            enc.dispatchThreadgroups(MTLSize(width: qkvTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        var qkp = QkP(nHeads: UInt32(nHeads), nKv: UInt32(nKv), hd: UInt32(hd), pos: UInt32(pos),
                      ropeTheta: ropeTheta, eps: rmsEps, kvLayerOff: UInt32(l * maxSeq), kvMaxSeq: UInt32(maxSeq))
        if kvInt8 {
            enc.setComputePipelineState(pQkI8)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
            enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(lb, offset: oQNorm, index: 3)
            enc.setBuffer(lb, offset: oKNorm, index: 4); enc.setBuffer(kCache, offset: 0, index: 5)
            enc.setBuffer(vCache, offset: 0, index: 6); enc.setBuffer(kScaleBuf, offset: 0, index: 7)
            enc.setBuffer(vScaleBuf, offset: 0, index: 8); enc.setBytes(&qkp, length: MemoryLayout<QkP>.stride, index: 9)
        } else {
            enc.setComputePipelineState(pQk)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
            enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(lb, offset: oQNorm, index: 3)
            enc.setBuffer(lb, offset: oKNorm, index: 4); enc.setBuffer(kCache, offset: 0, index: 5)
            enc.setBuffer(vCache, offset: 0, index: 6); enc.setBytes(&qkp, length: MemoryLayout<QkP>.stride, index: 7)
        }
        enc.dispatchThreadgroups(MTLSize(width: nHeads + nKv, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))

        let seqL = pos + 1
        let nSplits = (seqL <= 32) ? 1 : min(32, max(2, (seqL + 31) / 32))
        var ap = AttnP(nHeads: UInt32(nHeads), nKv: UInt32(nKv), hd: UInt32(hd), seqLen: UInt32(seqL),
                       kvLayerOff: UInt32(l * maxSeq), kvMaxSeq: UInt32(maxSeq), scale: 1.0 / sqrt(Float(hd)), pad: UInt32(nSplits))
        if kvInt8 {
            enc.setComputePipelineState(pAttnGrpI8)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kCache, offset: 0, index: 1)
            enc.setBuffer(vCache, offset: 0, index: 2); enc.setBuffer(kScaleBuf, offset: 0, index: 3)
            enc.setBuffer(vScaleBuf, offset: 0, index: 4); enc.setBuffer(attnOutBuf, offset: 0, index: 5)
            enc.setBuffer(attnPartBuf, offset: 0, index: 6); enc.setBuffer(attnMlBuf, offset: 0, index: 7)
            enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 8)
        } else {
            enc.setComputePipelineState(pAttnGrp)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kCache, offset: 0, index: 1)
            enc.setBuffer(vCache, offset: 0, index: 2); enc.setBuffer(attnOutBuf, offset: 0, index: 3)
            enc.setBuffer(attnPartBuf, offset: 0, index: 4); enc.setBuffer(attnMlBuf, offset: 0, index: 5)
            enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 6)
        }
        enc.dispatchThreadgroups(MTLSize(width: nKv, height: nSplits, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        if nSplits > 1 {
            enc.setComputePipelineState(pAttnGrpRed)
            enc.setBuffer(attnPartBuf, offset: 0, index: 0); enc.setBuffer(attnMlBuf, offset: 0, index: 1)
            enc.setBuffer(attnOutBuf, offset: 0, index: 2); enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }

        if let ab = attnQ4Buf {
            let lBase = 256 + l * attnQ4LayerStride
            var q4o = Q4MatP(outF: UInt32(d), inF: UInt32(qOut), T: 1, addRes: 1)
            enc.setComputePipelineState(pQ4Mv)
            enc.setBuffer(attnOutBuf, offset: 0, index: 0)
            enc.setBuffer(ab, offset: lBase + attnQ4OffOQ, index: 1); enc.setBuffer(ab, offset: lBase + attnQ4OffOS, index: 2)
            enc.setBuffer(hiddenBuf, offset: 0, index: 3)
            enc.setBytes(&q4o, length: MemoryLayout<Q4MatP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (d + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pBuild)
            enc.setBuffer(attnOutBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oOIx, index: 1)
            enc.setBuffer(lb, offset: oOCb, index: 2); enc.setBuffer(lutA, offset: 0, index: 3)
            enc.setBytes(&bpQ, length: MemoryLayout<BuildP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: qOut/32, height: 2, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pMv)
            enc.setBuffer(lb, offset: oOCodes, index: 0); enc.setBuffer(lutA, offset: 0, index: 1)
            enc.setBuffer(partsBuf, offset: 0, index: 2); enc.setBytes(&mpO, length: MemoryLayout<MvP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (d+127)/128, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.setComputePipelineState(pRed)
            enc.setBuffer(partsBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oOAo, index: 1)
            enc.setBuffer(hiddenBuf, offset: 0, index: 2); enc.setBytes(&rpO, length: MemoryLayout<RedP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (d+255)/256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        enc.setComputePipelineState(pNorm)
        enc.setBuffer(hiddenBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPostNorm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pRoutLog)
        enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oRouter, index: 1)
        enc.setBuffer(routLogBuf, offset: 0, index: 2); enc.setBytes(&routP, length: MemoryLayout<RoutP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (nExp + 3)/4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pRoutSel)
        enc.setBuffer(routLogBuf, offset: 0, index: 0); enc.setBuffer(eidsBuf, offset: 0, index: 1)
        enc.setBuffer(ewtsBuf, offset: 0, index: 2); enc.setBytes(&routP, length: MemoryLayout<RoutP>.stride, index: 3)
        enc.setBuffer(activeExpCntBuf, offset: 0, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pBuild2)
        enc.setBuffer(normBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oGIx, index: 1); enc.setBuffer(lb, offset: oGCb, index: 2); enc.setBuffer(lutA, offset: 0, index: 3)
        enc.setBuffer(lb, offset: oUIx, index: 4); enc.setBuffer(lb, offset: oUCb, index: 5); enc.setBuffer(lutB, offset: 0, index: 6)
        enc.setBytes(&bpD, length: MemoryLayout<BuildP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: d/32, height: moeCbCnt, depth: 2), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pMoeGU)
        enc.setBuffer(lb, offset: oGCodes, index: 0); enc.setBuffer(lb, offset: oUCodes, index: 1)
        enc.setBuffer(lutA, offset: 0, index: 2); enc.setBuffer(lutB, offset: 0, index: 3)
        enc.setBuffer(lb, offset: oGAo, index: 4); enc.setBuffer(lb, offset: oUAo, index: 5)
        enc.setBuffer(eidsBuf, offset: 0, index: 6); enc.setBuffer(hMidBuf, offset: 0, index: 7)
        enc.setBytes(&gup, length: MemoryLayout<MoeGUP>.stride, index: 8)
        if is15bMoE { enc.setBuffer(lb, offset: oGC1, index: 9); enc.setBuffer(lb, offset: oUC1, index: 10) }
        enc.dispatchThreadgroups(MTLSize(width: (inter+63)/64, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        enc.setComputePipelineState(pBuildDn)
        enc.setBuffer(hMidBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oDnIx, index: 1)
        enc.setBuffer(lb, offset: oDnCb, index: 2); enc.setBuffer(eidsBuf, offset: 0, index: 3)
        enc.setBuffer(lutDn8, offset: 0, index: 4); enc.setBytes(&bpDn, length: MemoryLayout<BuildP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: inter/32, height: moeCbCnt, depth: topK), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pMoeDn)
        enc.setBuffer(lb, offset: oDnCodes, index: 0); enc.setBuffer(lutDn8, offset: 0, index: 1)
        enc.setBuffer(lb, offset: oDnAo, index: 2); enc.setBuffer(eidsBuf, offset: 0, index: 3)
        enc.setBuffer(ewtsBuf, offset: 0, index: 4); enc.setBuffer(dnPartsBuf, offset: 0, index: 5)
        enc.setBytes(&dnp, length: MemoryLayout<MoeDnP>.stride, index: 6)
        if is15bMoE { enc.setBuffer(lb, offset: oDnC1, index: 7) }
        enc.dispatchThreadgroups(MTLSize(width: (d+127)/128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pSum8)
        enc.setBuffer(dnPartsBuf, offset: 0, index: 0); enc.setBuffer(hiddenBuf, offset: 0, index: 1)
        enc.setBytes(&rpSum, length: MemoryLayout<RedP>.stride, index: 2); enc.setBuffer(eidsBuf, offset: 0, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (d+255)/256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    if runLM {
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(hiddenBuf, offset: 0, index: 0); enc.setBuffer(fnormBuf, offset: 0, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var lp = LmP(vocab: UInt32(V), d: UInt32(d), pad0: 0, pad1: 0)
        enc.setComputePipelineState(lmInt4 ? pLM4 : pLM)
        enc.setBuffer(normBuf, offset: 0, index: 0)
        enc.setBuffer(lmInt4 ? lmQ4Buf! : lmQBuf, offset: 0, index: 1)
        enc.setBuffer(lmInt4 ? lmSc4Buf! : lmScBuf, offset: 0, index: 2)
        enc.setBuffer(logitsBuf, offset: 0, index: 3)
        enc.setBytes(&lp, length: MemoryLayout<LmP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (V+7)/8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(pArgmax1)
        enc.setBuffer(logitsBuf, offset: 0, index: 0); enc.setBuffer(argmaxPartValBuf, offset: 0, index: 1)
        enc.setBuffer(argmaxPartIdxBuf, offset: 0, index: 2); enc.setBytes(&lp, length: MemoryLayout<LmP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(pArgmax2)
        enc.setBuffer(argmaxPartValBuf, offset: 0, index: 0); enc.setBuffer(argmaxPartIdxBuf, offset: 0, index: 1)
        enc.setBuffer(argmaxOutBuf, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return ((CFAbsoluteTimeGetCurrent() - t0) * 1000.0, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0)
}

// Batched AMX Prefill Chunk (2 <= T <= 64)
func prefillChunk(_ toks: ArraySlice<Int>, startPos: Int, runLastLM: Bool, runAllLM: Bool = false) -> (wallMs: Double, gpuMs: Double) {
    let T = toks.count
    let tp = tokIdsBatBuf.contents().assumingMemoryBound(to: UInt32.self)
    for (idx, tok) in toks.enumerated() { tp[idx] = UInt32(tok) }

    let t0 = CFAbsoluteTimeGetCurrent()
    let cb = q.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    var ep = EmbBatP(d: UInt32(d), T: UInt32(T), pad0: 0, pad1: 0)
    enc.setComputePipelineState(pEmbBat)
    enc.setBuffer(embQBuf, offset: 0, index: 0); enc.setBuffer(embScBuf, offset: 0, index: 1)
    enc.setBuffer(tokIdsBatBuf, offset: 0, index: 2); enc.setBuffer(hiddenBatBuf, offset: 0, index: 3)
    enc.setBytes(&ep, length: MemoryLayout<EmbBatP>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: (d + 255)/256, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    var np = NormP(d: UInt32(d), eps: rmsEps, pad0: 0, pad1: 0)
    var prepD = PrepXP(inF: UInt32(d), T: UInt32(T), pad0: 0, pad1: 0)
    var prepQ = PrepXP(inF: UInt32(qOut), T: UInt32(T), pad0: 0, pad1: 0)
    var prepDn = PrepXP(inF: UInt32(inter), T: UInt32(T * topK), pad0: 0, pad1: 0)
    var gpQ  = GemmP(outF: UInt32(qOut),  inF: UInt32(d),    nc4: UInt32(d/32),    T: UInt32(T), addRes: 0, pad0: 0, pad1: 0, pad2: 0)
    var gpKV = GemmP(outF: UInt32(kvOut), inF: UInt32(d),    nc4: UInt32(d/32),    T: UInt32(T), addRes: 0, pad0: 0, pad1: 0, pad2: 0)
    var gpO  = GemmP(outF: UInt32(d),     inF: UInt32(qOut), nc4: UInt32(qOut/32), T: UInt32(T), addRes: 1, pad0: 0, pad1: 0, pad2: 0)
    var routP = RoutP(nExp: UInt32(nExp), d: UInt32(d), topK: UInt32(topK), normTopk: UInt32(normTopk))
    var buckP = BuckP(T: UInt32(T), topK: UInt32(topK), nExp: UInt32(nExp), pad: 0)
    var moeGateP = MoeBmP(outF: UInt32(inter), inF: UInt32(d),     nc4: UInt32(d/32),     expStrideU2: UInt32(gExpStrideU2), T: UInt32(T), topK: UInt32(topK), mode: 0, pad1: 0)
    var moeUpP   = MoeBmP(outF: UInt32(inter), inF: UInt32(d),     nc4: UInt32(d/32),     expStrideU2: UInt32(gExpStrideU2), T: UInt32(T), topK: UInt32(topK), mode: 1, pad1: 0)
    var moeDnP   = MoeBmP(outF: UInt32(d),     inF: UInt32(inter), nc4: UInt32(inter/32), expStrideU2: UInt32(dExpStrideU2), T: UInt32(T), topK: UInt32(topK), mode: 0, pad1: 0)

    let nTiles32 = (T + 31) / 32
    let useSmallT = (T <= 8 && !is1CbMoE && !is15bMoE)

    for l in 0..<nL {
        let lb = layerBufs[l]

        // 1) Input RMSNorm [T, d]
        enc.setComputePipelineState(pNormBat)
        enc.setBuffer(hiddenBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oInNorm, index: 1)
        enc.setBuffer(normBatBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 2) Q, K, V AMX GEMMs (each prescaled by its own inv_x_rms)
        func runDenseAmx(_ xBuf: MTLBuffer, _ ixOff: Int, _ cOff: Int, _ cbOff: Int, _ aoOff: Int,
                         _ outBuf: MTLBuffer, _ outF: Int, _ pp: inout PrepXP, _ gp: inout GemmP) {
            enc.setComputePipelineState(pPrepX)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: ixOff, index: 1)
            enc.setBuffer(xHalfABuf, offset: 0, index: 2); enc.setBuffer(xScaleABuf, offset: 0, index: 3)
            enc.setBytes(&pp, length: MemoryLayout<PrepXP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(useSmallT ? pSmallGemm : pAmxGemm)
            enc.setBuffer(lb, offset: cOff, index: 0); enc.setBuffer(lb, offset: cbOff, index: 1)
            enc.setBuffer(lb, offset: aoOff, index: 2); enc.setBuffer(xHalfABuf, offset: 0, index: 3)
            enc.setBuffer(xScaleABuf, offset: 0, index: 4); enc.setBuffer(outBuf, offset: 0, index: 5)
            enc.setBytes(&gp, length: MemoryLayout<GemmP>.stride, index: 6)
            if useSmallT {
                enc.dispatchThreadgroups(MTLSize(width: (outF + 127)/128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(MTLSize(width: (outF + 31)/32, height: nTiles32, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }
        if let ab = attnQ4Buf {
            let lBase = 256 + l * attnQ4LayerStride
            let ty = (T + 7) / 8
            func runQ4Bat(_ xBuf: MTLBuffer, _ qOff: Int, _ sOff: Int, _ outBuf: MTLBuffer, _ outF: Int, _ inF: Int, _ addRes: UInt32) {
                var mp = Q4MatP(outF: UInt32(outF), inF: UInt32(inF), T: UInt32(T), addRes: addRes)
                enc.setComputePipelineState(pQ4Gemm)
                enc.setBuffer(xBuf, offset: 0, index: 0)
                enc.setBuffer(ab, offset: lBase + qOff, index: 1); enc.setBuffer(ab, offset: lBase + sOff, index: 2)
                enc.setBuffer(outBuf, offset: 0, index: 3)
                enc.setBytes(&mp, length: MemoryLayout<Q4MatP>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (outF + 7) / 8, height: ty, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            runQ4Bat(normBatBuf, attnQ4OffQQ, attnQ4OffQS, qBatBuf, qOut, d, 0)
            runQ4Bat(normBatBuf, attnQ4OffKQ, attnQ4OffKS, kBatBuf, kvOut, d, 0)
            runQ4Bat(normBatBuf, attnQ4OffVQ, attnQ4OffVS, vBatBuf, kvOut, d, 0)
        } else if useSmallT {
            var bbpD = BuildBatP(inF: UInt32(d), nc: UInt32(d/8), T: UInt32(T), pad: 0)
            enc.setComputePipelineState(pBuild3Bat)
            enc.setBuffer(normBatBuf, offset: 0, index: 0)
            enc.setBuffer(lb, offset: oQIx, index: 1); enc.setBuffer(lb, offset: oQCb, index: 2); enc.setBuffer(lutBatA, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oKIx, index: 4); enc.setBuffer(lb, offset: oKCb, index: 5); enc.setBuffer(lutBatB, offset: 0, index: 6)
            enc.setBuffer(lb, offset: oVIx, index: 7); enc.setBuffer(lb, offset: oVCb, index: 8); enc.setBuffer(lutBatC, offset: 0, index: 9)
            enc.setBytes(&bbpD, length: MemoryLayout<BuildBatP>.stride, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: d/32, height: 2, depth: T * 3), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var qkvS = QkvP(qOut: UInt32(qOut), kvOut: UInt32(kvOut), nc4: UInt32(d/32), splitK: UInt32(T))
            enc.setComputePipelineState(pQkvSmall)
            enc.setBuffer(lb, offset: oQCodes, index: 0); enc.setBuffer(lutBatA, offset: 0, index: 1); enc.setBuffer(lb, offset: oQAo, index: 2); enc.setBuffer(qBatBuf, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oKCodes, index: 4); enc.setBuffer(lutBatB, offset: 0, index: 5); enc.setBuffer(lb, offset: oKAo, index: 6); enc.setBuffer(kBatBuf, offset: 0, index: 7)
            enc.setBuffer(lb, offset: oVCodes, index: 8); enc.setBuffer(lutBatC, offset: 0, index: 9); enc.setBuffer(lb, offset: oVAo, index: 10); enc.setBuffer(vBatBuf, offset: 0, index: 11)
            enc.setBytes(&qkvS, length: MemoryLayout<QkvP>.stride, index: 12)
            enc.dispatchThreadgroups(MTLSize(width: (qOut + 2 * kvOut + 63)/64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        } else {
            runDenseAmx(normBatBuf, oQIx, oQCodes, oQCb, oQAo, qBatBuf, qOut, &prepD, &gpQ)
            runDenseAmx(normBatBuf, oKIx, oKCodes, oKCb, oKAo, kBatBuf, kvOut, &prepD, &gpKV)
            runDenseAmx(normBatBuf, oVIx, oVCodes, oVCb, oVAo, vBatBuf, kvOut, &prepD, &gpKV)
        }

        // 3) Batched QK-Norm + RoPE + KV Write
        var qkp = QkP(nHeads: UInt32(nHeads), nKv: UInt32(nKv), hd: UInt32(hd), pos: UInt32(startPos),
                      ropeTheta: ropeTheta, eps: rmsEps, kvLayerOff: UInt32(l * maxSeq), kvMaxSeq: UInt32(maxSeq))
        if kvInt8 {
            enc.setComputePipelineState(pQkBatI8)
            enc.setBuffer(qBatBuf, offset: 0, index: 0); enc.setBuffer(kBatBuf, offset: 0, index: 1)
            enc.setBuffer(vBatBuf, offset: 0, index: 2); enc.setBuffer(lb, offset: oQNorm, index: 3)
            enc.setBuffer(lb, offset: oKNorm, index: 4); enc.setBuffer(kCache, offset: 0, index: 5)
            enc.setBuffer(vCache, offset: 0, index: 6); enc.setBuffer(kScaleBuf, offset: 0, index: 7)
            enc.setBuffer(vScaleBuf, offset: 0, index: 8); enc.setBytes(&qkp, length: MemoryLayout<QkP>.stride, index: 9)
        } else {
            enc.setComputePipelineState(pQkBat)
            enc.setBuffer(qBatBuf, offset: 0, index: 0); enc.setBuffer(kBatBuf, offset: 0, index: 1)
            enc.setBuffer(vBatBuf, offset: 0, index: 2); enc.setBuffer(lb, offset: oQNorm, index: 3)
            enc.setBuffer(lb, offset: oKNorm, index: 4); enc.setBuffer(kCache, offset: 0, index: 5)
            enc.setBuffer(vCache, offset: 0, index: 6); enc.setBytes(&qkp, length: MemoryLayout<QkP>.stride, index: 7)
        }
        enc.dispatchThreadgroups(MTLSize(width: nHeads + nKv, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))

        // 4) Batched Causal SIMD GQA Attention (32 * T simdgroups!)
        var ap = AttnP(nHeads: UInt32(nHeads), nKv: UInt32(nKv), hd: UInt32(hd), seqLen: UInt32(startPos),
                       kvLayerOff: UInt32(l * maxSeq), kvMaxSeq: UInt32(maxSeq), scale: 1.0 / sqrt(Float(hd)), pad: 0)
        if kvInt8 {
            enc.setComputePipelineState(pAttnBatI8)
            enc.setBuffer(qBatBuf, offset: 0, index: 0); enc.setBuffer(kCache, offset: 0, index: 1)
            enc.setBuffer(vCache, offset: 0, index: 2); enc.setBuffer(kScaleBuf, offset: 0, index: 3)
            enc.setBuffer(vScaleBuf, offset: 0, index: 4); enc.setBuffer(attnBatBuf, offset: 0, index: 5)
            enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 6)
        } else {
            enc.setComputePipelineState(pAttnBat)
            enc.setBuffer(qBatBuf, offset: 0, index: 0); enc.setBuffer(kCache, offset: 0, index: 1)
            enc.setBuffer(vCache, offset: 0, index: 2); enc.setBuffer(attnBatBuf, offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 4)
        }
        enc.dispatchThreadgroups(MTLSize(width: nHeads, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        // 5) O_proj GEMM + residual add into hiddenBatBuf
        if let ab = attnQ4Buf {
            let lBase = 256 + l * attnQ4LayerStride
            let ty = (T + 7) / 8
            var mpO = Q4MatP(outF: UInt32(d), inF: UInt32(qOut), T: UInt32(T), addRes: 1)
            enc.setComputePipelineState(pQ4Gemm)
            enc.setBuffer(attnBatBuf, offset: 0, index: 0)
            enc.setBuffer(ab, offset: lBase + attnQ4OffOQ, index: 1); enc.setBuffer(ab, offset: lBase + attnQ4OffOS, index: 2)
            enc.setBuffer(hiddenBatBuf, offset: 0, index: 3)
            enc.setBytes(&mpO, length: MemoryLayout<Q4MatP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (d + 7) / 8, height: ty, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else if useSmallT {
            var bbpQ = BuildBatP(inF: UInt32(qOut), nc: UInt32(qOut/8), T: UInt32(T), pad: 0)
            enc.setComputePipelineState(pBuildBat)
            enc.setBuffer(attnBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oOIx, index: 1)
            enc.setBuffer(lb, offset: oOCb, index: 2); enc.setBuffer(lutBatA, offset: 0, index: 3)
            enc.setBytes(&bbpQ, length: MemoryLayout<BuildBatP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: qOut/32, height: 2, depth: T), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var mbO = MvBatP(outF: UInt32(d), nc4: UInt32(qOut/32), splitK: 4, T: UInt32(T))
            enc.setComputePipelineState(pMvSmall)
            enc.setBuffer(lb, offset: oOCodes, index: 0); enc.setBuffer(lutBatA, offset: 0, index: 1)
            enc.setBuffer(partsBatBuf, offset: 0, index: 2); enc.setBytes(&mbO, length: MemoryLayout<MvBatP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (d + 63)/64, height: 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            enc.setComputePipelineState(pRedSmall)
            enc.setBuffer(partsBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oOAo, index: 1)
            enc.setBuffer(hiddenBatBuf, offset: 0, index: 2); enc.setBytes(&mbO, length: MemoryLayout<MvBatP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (d + 255)/256, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            runDenseAmx(attnBatBuf, oOIx, oOCodes, oOCb, oOAo, hiddenBatBuf, d, &prepQ, &gpO)
        }

        // 6) Post-Attention RMSNorm + Batched Router + GPU Expert Bucketing
        enc.setComputePipelineState(pNormBat)
        enc.setBuffer(hiddenBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPostNorm, index: 1)
        enc.setBuffer(normBatBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pRoutLogBat)
        enc.setBuffer(normBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oRouter, index: 1)
        enc.setBuffer(routLogBatBuf, offset: 0, index: 2); enc.setBytes(&routP, length: MemoryLayout<RoutP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (nExp + 7)/8, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pRoutSelBat)
        enc.setBuffer(routLogBatBuf, offset: 0, index: 0); enc.setBuffer(eidsBatBuf, offset: 0, index: 1)
        enc.setBuffer(ewtsBatBuf, offset: 0, index: 2); enc.setBytes(&routP, length: MemoryLayout<RoutP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pBucket)
        enc.setBuffer(eidsBatBuf, offset: 0, index: 0); enc.setBuffer(ewtsBatBuf, offset: 0, index: 1)
        enc.setBuffer(expCntBuf, offset: 0, index: 2); enc.setBuffer(expOffBuf, offset: 0, index: 3)
        enc.setBuffer(sortTokBuf, offset: 0, index: 4); enc.setBuffer(sortExpBuf, offset: 0, index: 5)
        enc.setBuffer(sortWtBuf, offset: 0, index: 6); enc.setBuffer(tok2SlotBuf, offset: 0, index: 7)
        enc.setBytes(&buckP, length: MemoryLayout<BuckP>.stride, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        if useSmallT {
            var bbpD = BuildBatP(inF: UInt32(d), nc: UInt32(d/8), T: UInt32(T), pad: 0)
            enc.setComputePipelineState(pBuild2Bat)
            enc.setBuffer(normBatBuf, offset: 0, index: 0)
            enc.setBuffer(lb, offset: oGIx, index: 1); enc.setBuffer(lb, offset: oGCb, index: 2); enc.setBuffer(lutBatA, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oUIx, index: 4); enc.setBuffer(lb, offset: oUCb, index: 5); enc.setBuffer(lutBatB, offset: 0, index: 6)
            enc.setBytes(&bbpD, length: MemoryLayout<BuildBatP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: d/32, height: 2, depth: T * 2), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pMoeGULutS)
            enc.setBuffer(lb, offset: oGCodes, index: 0); enc.setBuffer(lb, offset: oUCodes, index: 1)
            enc.setBuffer(lutBatA, offset: 0, index: 2); enc.setBuffer(lutBatB, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oGAo, index: 4); enc.setBuffer(lb, offset: oUAo, index: 5)
            enc.setBuffer(expCntBuf, offset: 0, index: 6); enc.setBuffer(expOffBuf, offset: 0, index: 7)
            enc.setBuffer(sortTokBuf, offset: 0, index: 8); enc.setBuffer(hMidBatBuf, offset: 0, index: 9)
            enc.setBytes(&moeGateP, length: MemoryLayout<MoeBmP>.stride, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: (inter + 63)/64, height: nExp, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            var bbpDn = BuildBatP(inF: UInt32(inter), nc: UInt32(inter/8), T: UInt32(T * topK), pad: 0)
            enc.setComputePipelineState(pBuildDnBat)
            enc.setBuffer(hMidBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oDnIx, index: 1)
            enc.setBuffer(lb, offset: oDnCb, index: 2); enc.setBuffer(sortExpBuf, offset: 0, index: 3)
            enc.setBuffer(lutBatDn, offset: 0, index: 4); enc.setBytes(&bbpDn, length: MemoryLayout<BuildBatP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: inter/32, height: 2, depth: T * topK), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pMoeDnLutS)
            enc.setBuffer(lb, offset: oDnCodes, index: 0); enc.setBuffer(lutBatDn, offset: 0, index: 1)
            enc.setBuffer(lb, offset: oDnAo, index: 2); enc.setBuffer(expCntBuf, offset: 0, index: 3)
            enc.setBuffer(expOffBuf, offset: 0, index: 4); enc.setBuffer(sortWtBuf, offset: 0, index: 5)
            enc.setBuffer(dnOutBatBuf, offset: 0, index: 6); enc.setBytes(&moeDnP, length: MemoryLayout<MoeBmP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: (d + 127)/128, height: nExp, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pPrepX)
            enc.setBuffer(normBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oGIx, index: 1)
            enc.setBuffer(xHalfABuf, offset: 0, index: 2); enc.setBuffer(xScaleABuf, offset: 0, index: 3)
            enc.setBytes(&prepD, length: MemoryLayout<PrepXP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pMoeGUBat)
            enc.setBuffer(lb, offset: oGCodes, index: 0); enc.setBuffer(lb, offset: oGCb, index: 1)
            enc.setBuffer(lb, offset: oGAo, index: 2); enc.setBuffer(xHalfABuf, offset: 0, index: 3)
            enc.setBuffer(xScaleABuf, offset: 0, index: 4); enc.setBuffer(expCntBuf, offset: 0, index: 5)
            enc.setBuffer(expOffBuf, offset: 0, index: 6); enc.setBuffer(sortTokBuf, offset: 0, index: 7)
            enc.setBuffer(hMidBatBuf, offset: 0, index: 8); enc.setBytes(&moeGateP, length: MemoryLayout<MoeBmP>.stride, index: 9)
            if is15bMoE { enc.setBuffer(lb, offset: oGC1, index: 10) }
            enc.dispatchThreadgroups(MTLSize(width: (inter + 31)/32, height: nExp, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pPrepX)
            enc.setBuffer(normBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oUIx, index: 1)
            enc.setBuffer(xHalfABuf, offset: 0, index: 2); enc.setBuffer(xScaleABuf, offset: 0, index: 3)
            enc.setBytes(&prepD, length: MemoryLayout<PrepXP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pMoeGUBat)
            enc.setBuffer(lb, offset: oUCodes, index: 0); enc.setBuffer(lb, offset: oUCb, index: 1)
            enc.setBuffer(lb, offset: oUAo, index: 2); enc.setBuffer(xHalfABuf, offset: 0, index: 3)
            enc.setBuffer(xScaleABuf, offset: 0, index: 4); enc.setBuffer(expCntBuf, offset: 0, index: 5)
            enc.setBuffer(expOffBuf, offset: 0, index: 6); enc.setBuffer(sortTokBuf, offset: 0, index: 7)
            enc.setBuffer(hMidBatBuf, offset: 0, index: 8); enc.setBytes(&moeUpP, length: MemoryLayout<MoeBmP>.stride, index: 9)
            if is15bMoE { enc.setBuffer(lb, offset: oUC1, index: 10) }
            enc.dispatchThreadgroups(MTLSize(width: (inter + 31)/32, height: nExp, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pPrepXDn)
            enc.setBuffer(hMidBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oDnIx, index: 1)
            enc.setBuffer(sortExpBuf, offset: 0, index: 2); enc.setBuffer(hMidHalfBuf, offset: 0, index: 3)
            enc.setBuffer(hMidScaleBuf, offset: 0, index: 4); enc.setBytes(&prepDn, length: MemoryLayout<PrepXP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: T * topK, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pMoeDnBat)
            enc.setBuffer(lb, offset: oDnCodes, index: 0); enc.setBuffer(lb, offset: oDnCb, index: 1)
            enc.setBuffer(lb, offset: oDnAo, index: 2); enc.setBuffer(hMidHalfBuf, offset: 0, index: 3)
            enc.setBuffer(hMidScaleBuf, offset: 0, index: 4); enc.setBuffer(expCntBuf, offset: 0, index: 5)
            enc.setBuffer(expOffBuf, offset: 0, index: 6); enc.setBuffer(sortWtBuf, offset: 0, index: 7)
            enc.setBuffer(dnOutBatBuf, offset: 0, index: 8); enc.setBytes(&moeDnP, length: MemoryLayout<MoeBmP>.stride, index: 9)
            if is15bMoE { enc.setBuffer(lb, offset: oDnC1, index: 10) }
            enc.dispatchThreadgroups(MTLSize(width: (d + 31)/32, height: nExp, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        enc.setComputePipelineState(pScatterBat)
        enc.setBuffer(dnOutBatBuf, offset: 0, index: 0); enc.setBuffer(tok2SlotBuf, offset: 0, index: 1)
        enc.setBuffer(hiddenBatBuf, offset: 0, index: 2); enc.setBytes(&moeDnP, length: MemoryLayout<MoeBmP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255)/256, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    if runAllLM {
        enc.setComputePipelineState(pNormBat)
        enc.setBuffer(hiddenBatBuf, offset: 0, index: 0); enc.setBuffer(fnormBuf, offset: 0, index: 1)
        enc.setBuffer(normBatBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var lbp = LmBatP(vocab: UInt32(V), d: UInt32(d), T: UInt32(T), pad: 0)
        enc.setComputePipelineState(lmInt4 ? pLM4Bat : pLMBat)
        enc.setBuffer(normBatBuf, offset: 0, index: 0)
        enc.setBuffer(lmInt4 ? lmQ4Buf! : lmQBuf, offset: 0, index: 1)
        enc.setBuffer(lmInt4 ? lmSc4Buf! : lmScBuf, offset: 0, index: 2)
        enc.setBuffer(logitsBatBuf, offset: 0, index: 3)
        enc.setBytes(&lbp, length: MemoryLayout<LmBatP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (V+7)/8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    } else if runLastLM {
        let lastOff = (T - 1) * d * 4
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(hiddenBatBuf, offset: lastOff, index: 0); enc.setBuffer(fnormBuf, offset: 0, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var lp = LmP(vocab: UInt32(V), d: UInt32(d), pad0: 0, pad1: 0)
        enc.setComputePipelineState(lmInt4 ? pLM4 : pLM)
        enc.setBuffer(normBuf, offset: 0, index: 0)
        enc.setBuffer(lmInt4 ? lmQ4Buf! : lmQBuf, offset: 0, index: 1)
        enc.setBuffer(lmInt4 ? lmSc4Buf! : lmScBuf, offset: 0, index: 2)
        enc.setBuffer(logitsBuf, offset: 0, index: 3)
        enc.setBytes(&lp, length: MemoryLayout<LmP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (V+7)/8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(pArgmax1)
        enc.setBuffer(logitsBuf, offset: 0, index: 0); enc.setBuffer(argmaxPartValBuf, offset: 0, index: 1)
        enc.setBuffer(argmaxPartIdxBuf, offset: 0, index: 2); enc.setBytes(&lp, length: MemoryLayout<LmP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(pArgmax2)
        enc.setBuffer(argmaxPartValBuf, offset: 0, index: 0); enc.setBuffer(argmaxPartIdxBuf, offset: 0, index: 1)
        enc.setBuffer(argmaxOutBuf, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return ((CFAbsoluteTimeGetCurrent() - t0) * 1000.0, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0)
}

func argmaxLogits() -> Int {
    return Int(argmaxOutBuf.contents().assumingMemoryBound(to: UInt32.self)[0])
}

func argmaxLogitsRow(_ row: Int) -> Int {
    let p = logitsBatBuf.contents().assumingMemoryBound(to: Float.self).advanced(by: row * V)
    var bestI = 0, bestV = p[0]
    for i in 1..<V { if p[i] > bestV { bestV = p[i]; bestI = i } }
    return bestI
}

func lookupNgramDraft(history: [Int], maxDraft: Int) -> [Int] {
    if maxDraft <= 0 || history.count < 4 { return [] }
    let n = history.count
    for patLen in stride(from: min(4, n - 1), through: 2, by: -1) {
        let startIdx = n - patLen
        let lastTok = history[n - 1]
        var i = startIdx - 1
        while i >= 0 {
            if history[i + patLen - 1] == lastTok {
                var ok = true
                for k in 0..<(patLen - 1) {
                    if history[i + k] != history[startIdx + k] { ok = false; break }
                }
                if ok {
                    let avail = min(maxDraft, startIdx - i)
                    if avail > 0 {
                        var out: [Int] = []
                        out.reserveCapacity(avail)
                        for j in 0..<avail { out.append(history[i + patLen + j]) }
                        return out
                    }
                }
            }
            i -= 1
        }
    }
    return []
}


func sampleNextToken(seen: [UInt8], t: Float, p: Float, kVal: Int, pp: Float, greedy: Bool) -> Int {
    if greedy || t <= 0.0 { return argmaxLogits() }
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self)
    let k = max(1, min(kVal, 256))
    var topIds = [Int](repeating: 0, count: k)
    var topVals = [Float](repeating: -Float.infinity, count: k)
    var minPos = 0
    var minVal = -Float.infinity
    let usePP = pp > 0.0

    for i in 0..<V {
        var v = lp[i]
        if usePP && seen[i] != 0 { v -= pp }
        if v > minVal {
            topIds[minPos] = i
            topVals[minPos] = v
            var mp = 0, mv = topVals[0]
            for j in 1..<k { if topVals[j] < mv { mv = topVals[j]; mp = j } }
            minPos = mp
            minVal = mv
        }
    }

    var pairs: [(id: Int, val: Float)] = []
    pairs.reserveCapacity(k)
    for j in 0..<k { pairs.append((topIds[j], topVals[j])) }
    pairs.sort { $0.val > $1.val }
    if k == 1 { return pairs[0].id }

    let maxL = pairs[0].val
    var probs = [Double](repeating: 0.0, count: k)
    var sumP = 0.0
    for j in 0..<k {
        let pr = exp(Double((pairs[j].val - maxL) / t))
        probs[j] = pr
        sumP += pr
    }
    guard sumP > 0.0 else { return pairs[0].id }

    var cum = 0.0
    var keep = k
    for j in 0..<k {
        probs[j] /= sumP
        cum += probs[j]
        if cum >= Double(p) { keep = j + 1; break }
    }
    var renorm = 0.0
    for j in 0..<keep { renorm += probs[j] }
    guard renorm > 0.0 else { return pairs[0].id }

    let r = Double.random(in: 0..<renorm)
    var acc = 0.0
    for j in 0..<keep {
        acc += probs[j]
        if r <= acc { return pairs[j].id }
    }
    return pairs[keep - 1].id
}

var byFirst: [UInt8: [(bytes: [UInt8], id: Int)]] = [:]
func encodeText(_ text: String) -> [Int] {
    if let bpe = bpeTokenizer { return bpe.encode(text, allowSpecial: false) }
    if byFirst.isEmpty {
        for (id, s) in vocab.enumerated() {
            let b = Array(s.utf8)
            if !b.isEmpty && id < 151643 { byFirst[b[0], default: []].append((b, id)) }
        }
        for k in byFirst.keys { byFirst[k]!.sort { $0.bytes.count > $1.bytes.count } }
    }
    let bytes = Array(text.utf8)
    var ids: [Int] = []
    var pos = 0
    while pos < bytes.count {
        var matched = false
        if let cands = byFirst[bytes[pos]] {
            for (cb, id) in cands {
                if pos + cb.count <= bytes.count && bytes[pos..<(pos + cb.count)].elementsEqual(cb) {
                    ids.append(id); pos += cb.count; matched = true; break
                }
            }
        }
        if !matched { pos += 1 }
    }
    return ids
}

func appendTokenBytes(_ id: Int, into buf: inout [UInt8]) {
    if let bpe = bpeTokenizer, id >= 0 && id < bpe.idToBytes.count {
        buf.append(contentsOf: bpe.idToBytes[id])
    } else if id >= 0 && id < vocab.count {
        buf.append(contentsOf: vocab[id].utf8)
    }
}

let IM_START = 151644
let IM_END   = 151645
let EOS_ID   = 151643
let NL_TOKS  = encodeText("\n")

func prefillTokens(_ toks: [Int], pos: inout Int, runLastLM: Bool, chunkOverride: Int? = nil) -> Double {
    let t0 = CFAbsoluteTimeGetCurrent()
    let maxAllowed = max(0, maxSeq - 2 - pos)
    let nTot = min(toks.count, maxAllowed)
    if nTot == 0 { return 0.0 }
    let chunkLim = chunkOverride ?? prefillChunkSize

    var idx = 0
    while idx < nTot {
        let rem = nTot - idx
        if chunkLim >= 4 && rem >= 4 {
            let c = min(chunkLim, rem)
            let isLast = (idx + c == nTot)
            _ = prefillChunk(toks[idx..<(idx + c)], startPos: pos, runLastLM: runLastLM && isLast)
            pos += c
            idx += c
        } else {
            let isLast = (idx + 1 == nTot)
            _ = stepToken(tokId: toks[idx], pos: pos, runLM: runLastLM && isLast)
            pos += 1
            idx += 1
        }
    }
    return CFAbsoluteTimeGetCurrent() - t0
}

// MARK: - OpenAI-Compatible Local HTTP Server (--serve)

func writeAll(_ fd: Int32, _ data: Data) -> Bool {
    return data.withUnsafeBytes { rawBuf in
        guard let base = rawBuf.baseAddress else { return true }
        var sent = 0
        while sent < data.count {
            let n = Darwin.write(fd, base.advanced(by: sent), data.count - sent)
            if n <= 0 {
                if errno == EINTR { continue }
                return false
            }
            sent += n
        }
        return true
    }
}

func writeString(_ fd: Int32, _ s: String) -> Bool { return writeAll(fd, Data(s.utf8)) }

func toJSONString(_ obj: Any) -> String {
    guard let data = try? JSONSerialization.data(withJSONObject: obj, options: [.withoutEscapingSlashes, .sortedKeys]),
          let s = String(data: data, encoding: .utf8) else { return "{}" }
    return s
}

func sendJSON(_ fd: Int32, status: String = "200 OK", obj: Any) {
    let body = Data(toJSONString(obj).utf8)
    let hdr = "HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n"
    _ = writeString(fd, hdr)
    _ = writeAll(fd, body)
}

func readHTTPRequest(_ fd: Int32) -> (method: String, path: String, body: Data)? {
    var raw = Data()
    var buf = [UInt8](repeating: 0, count: 16384)
    let sep = Data("\r\n\r\n".utf8)
    var headerEnd: Range<Data.Index>? = nil
    var contentLen = 0

    while true {
        let n = Darwin.read(fd, &buf, buf.count)
        if n <= 0 { if n < 0 && errno == EINTR { continue }; break }
        raw.append(buf, count: n)
        if headerEnd == nil, let r = raw.range(of: sep) {
            headerEnd = r
            if let hdrStr = String(data: raw[..<r.lowerBound], encoding: .utf8) {
                for line in hdrStr.components(separatedBy: "\r\n") {
                    if line.lowercased().hasPrefix("content-length:") {
                        contentLen = Int(line.dropFirst(15).trimmingCharacters(in: .whitespaces)) ?? 0
                    }
                }
            }
        }
        if let r = headerEnd, raw.count - r.upperBound >= contentLen { break }
        if raw.count > 8 * 1024 * 1024 { break }
    }

    guard let r = headerEnd,
          let hdrStr = String(data: raw[..<r.lowerBound], encoding: .utf8),
          let firstLine = hdrStr.components(separatedBy: "\r\n").first else { return nil }
    let parts = firstLine.split(separator: " ")
    guard parts.count >= 2 else { return nil }
    let bodyStart = r.upperBound
    let bodyEnd = min(raw.count, bodyStart + contentLen)
    let body = bodyEnd > bodyStart ? Data(raw[bodyStart..<bodyEnd]) : Data()
    return (String(parts[0]), String(parts[1]), body)
}

func extractMessageContent(_ raw: Any?) -> String {
    if let s = raw as? String { return s }
    if let arr = raw as? [[String: Any]] {
        return arr.compactMap { ($0["type"] as? String) == "text" ? ($0["text"] as? String) : nil }.joined()
    }
    return ""
}

struct ParsedToolCall {
    let id: String
    let name: String
    let arguments: String
}

func parseToolCallBlock(_ rawBody: String, idPrefix: String, idx: Int) -> ParsedToolCall? {
    var body = rawBody.trimmingCharacters(in: .whitespacesAndNewlines)
    if body.hasPrefix("<tool_call>") { body = String(body.dropFirst("<tool_call>".count)) }
    if body.hasSuffix("</tool_call>") { body = String(body.dropLast("</tool_call>".count)) }
    body = body.trimmingCharacters(in: .whitespacesAndNewlines)
    if body.isEmpty { return nil }

    // 1) Standard Qwen3-Instruct JSON format: {"name": "...", "arguments": {...}}
    var jsonCand = body
    if let b0 = body.firstIndex(of: "{"), let b1 = body.lastIndex(of: "}"), b0 <= b1 {
        jsonCand = String(body[b0...b1])
    }
    if let data = jsonCand.data(using: .utf8),
       let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
       let name = obj["name"] as? String, !name.isEmpty {
        let argsStr: String
        if let s = obj["arguments"] as? String {
            argsStr = s.trimmingCharacters(in: .whitespacesAndNewlines)
        } else if let aObj = obj["arguments"] {
            argsStr = toJSONString(aObj)
        } else {
            argsStr = "{}"
        }
        return ParsedToolCall(id: "\(idPrefix)\(idx)", name: name, arguments: argsStr)
    }

    // 2) Qwen3-Coder XML format: <function=name><parameter=k>v</parameter></function>
    if let fnRx = try? NSRegularExpression(pattern: #"<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)"#),
       let m = fnRx.firstMatch(in: body, range: NSRange(location: 0, length: (body as NSString).length)) {
        let ns = body as NSString
        let fnName = ns.substring(with: m.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
        let inner = ns.substring(with: m.range(at: 2))
        var argsDict: [String: Any] = [:]
        if let pRx = try? NSRegularExpression(pattern: #"<parameter=([^>\s]+)>([\s\S]*?)</parameter>"#) {
            let innerNS = inner as NSString
            for pm in pRx.matches(in: inner, range: NSRange(location: 0, length: innerNS.length)) {
                let pk = innerNS.substring(with: pm.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
                var pv = innerNS.substring(with: pm.range(at: 2))
                if pv.hasPrefix("\n") { pv.removeFirst() }
                if pv.hasSuffix("\n") { pv.removeLast() }
                let trimmed = pv.trimmingCharacters(in: .whitespacesAndNewlines)
                if let pData = trimmed.data(using: .utf8),
                   let parsed = try? JSONSerialization.jsonObject(with: pData, options: [.fragmentsAllowed]) {
                    argsDict[pk] = parsed
                } else {
                    argsDict[pk] = pv
                }
            }
        }
        if !fnName.isEmpty {
            return ParsedToolCall(id: "\(idPrefix)\(idx)", name: fnName, arguments: toJSONString(argsDict))
        }
    }
    return nil
}

func extractToolCallsFromText(_ text: String, idPrefix: String) -> (cleanText: String, calls: [ParsedToolCall]) {
    var calls: [ParsedToolCall] = []
    var clean = text
    let patterns = [
        #"<tool_call>([\s\S]*?)</tool_call>"#,
        #"<function=([^>\s]+)>([\s\S]*?)</function>"#
    ]
    for pat in patterns {
        guard let rx = try? NSRegularExpression(pattern: pat) else { continue }
        let ns = clean as NSString
        let matches = rx.matches(in: clean, range: NSRange(location: 0, length: ns.length))
        if matches.isEmpty { continue }
        var pieces: [String] = []
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                pieces.append(ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor)))
            }
            let rawBlock = ns.substring(with: m.range)
            if let parsed = parseToolCallBlock(rawBlock, idPrefix: idPrefix, idx: calls.count) {
                calls.append(parsed)
            } else {
                pieces.append(rawBlock)
            }
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length { pieces.append(ns.substring(from: cursor)) }
        clean = pieces.joined()
        if !calls.isEmpty { break }
    }
    if !calls.isEmpty { clean = clean.trimmingCharacters(in: .whitespacesAndNewlines) }
    return (clean, calls)
}

func partialTagSuffixLength(_ s: String) -> Int {
    let tags = ["<tool_call>", "<function="]
    let maxKeep = 10
    let tail = s.count > maxKeep ? String(s.suffix(maxKeep)) : s
    for len in stride(from: tail.count, through: 1, by: -1) {
        let suf = String(tail.suffix(len))
        for tag in tags {
            if tag.hasPrefix(suf) { return len }
        }
    }
    return 0
}

func buildChatMLTokens(_ messages: [[String: Any]], tools: [[String: Any]]?, toolChoice: Any?) -> [Int] {
    var activeTools = tools ?? []
    if let tcStr = toolChoice as? String, tcStr == "none" { activeTools = [] }

    var forcedFn: String? = nil
    var forceAny = false
    if let tcStr = toolChoice as? String, tcStr == "required" {
        forceAny = true
    } else if let tcObj = toolChoice as? [String: Any],
              let fnObj = tcObj["function"] as? [String: Any],
              let fnName = fnObj["name"] as? String {
        forcedFn = fnName
    }

    var toolSystemBlock = ""
    if !activeTools.isEmpty {
        let toolLines = activeTools.map { toJSONString($0) }.joined(separator: "\n")
        toolSystemBlock = """
        # Tools

        You may call one or more functions to assist with the user query.

        You are provided with function signatures within <tools></tools> XML tags:
        <tools>
        \(toolLines)
        </tools>

        For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
        <tool_call>
        {"name": <function-name>, "arguments": <args-json-object>}
        </tool_call>
        """
        if let fn = forcedFn {
            toolSystemBlock += "\n\nYou MUST call the function \"\(fn)\" now."
        } else if forceAny {
            toolSystemBlock += "\n\nYou MUST call one or more of the provided functions to answer."
        }
    }

    var ids: [Int] = []
    var startIdx = 0
    if let first = messages.first,
       let role = first["role"] as? String, (role == "system" || role == "developer") {
        var sysContent = extractMessageContent(first["content"])
        if !toolSystemBlock.isEmpty {
            sysContent = sysContent.isEmpty ? toolSystemBlock : (sysContent + "\n\n" + toolSystemBlock)
        }
        ids.append(IM_START)
        ids.append(contentsOf: encodeText("system\n" + sysContent))
        ids.append(IM_END)
        ids.append(contentsOf: NL_TOKS)
        startIdx = 1
    } else if !toolSystemBlock.isEmpty {
        ids.append(IM_START)
        ids.append(contentsOf: encodeText("system\n" + toolSystemBlock))
        ids.append(IM_END)
        ids.append(contentsOf: NL_TOKS)
    }

    var i = startIdx
    while i < messages.count {
        let msg = messages[i]
        let rawRole = (msg["role"] as? String) ?? "user"
        let role = (rawRole == "developer") ? "system" : rawRole

        if role == "tool" {
            // Official Qwen3 ChatML groups consecutive tool responses inside one user turn
            var respBlocks: [String] = []
            while i < messages.count, ((messages[i]["role"] as? String) ?? "") == "tool" {
                let c = extractMessageContent(messages[i]["content"])
                respBlocks.append("<tool_response>\n\(c)\n</tool_response>")
                i += 1
            }
            ids.append(IM_START)
            ids.append(contentsOf: encodeText("user\n" + respBlocks.joined(separator: "\n")))
            ids.append(IM_END)
            ids.append(contentsOf: NL_TOKS)
            continue
        }

        if role == "assistant" {
            var body = extractMessageContent(msg["content"])
            if let tcs = msg["tool_calls"] as? [[String: Any]], !tcs.isEmpty {
                var tcBlocks: [String] = []
                for tc in tcs {
                    guard let fn = tc["function"] as? [String: Any],
                          let name = fn["name"] as? String else { continue }
                    var argsVal: Any = [String: Any]()
                    if let argStr = fn["arguments"] as? String,
                       let aData = argStr.data(using: .utf8),
                       let parsed = try? JSONSerialization.jsonObject(with: aData) {
                        argsVal = parsed
                    } else if let aObj = fn["arguments"] {
                        argsVal = aObj
                    }
                    let callJSON = toJSONString(["name": name, "arguments": argsVal])
                    tcBlocks.append("<tool_call>\n\(callJSON)\n</tool_call>")
                }
                if !tcBlocks.isEmpty {
                    let joined = tcBlocks.joined(separator: "\n")
                    body = body.isEmpty ? joined : (body + "\n" + joined)
                }
            }
            ids.append(IM_START)
            ids.append(contentsOf: encodeText("assistant\n" + body))
            ids.append(IM_END)
            ids.append(contentsOf: NL_TOKS)
            i += 1
            continue
        }

        let content = extractMessageContent(msg["content"])
        ids.append(IM_START)
        ids.append(contentsOf: encodeText(role + "\n" + content))
        ids.append(IM_END)
        ids.append(contentsOf: NL_TOKS)
        i += 1
    }

    ids.append(IM_START)
    ids.append(contentsOf: encodeText("assistant\n"))
    return ids
}

func runServer() -> Never {
    signal(SIGPIPE, SIG_IGN)
    let sfd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
    guard sfd >= 0 else { fatalError("socket() failed") }
    var yes: Int32 = 1
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))

    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = servePort.bigEndian
    _ = serveHost.withCString { inet_pton(AF_INET, $0, &addr.sin_addr) }

    let bindRes = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            Darwin.bind(sfd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
    guard bindRes == 0 else { fatalError("bind(\(serveHost):\(servePort)) failed (errno=\(errno))") }
    guard Darwin.listen(sfd, 16) == 0 else { fatalError("listen() failed") }

    let tokStr = bpeTokenizer != nil ? "Exact BPE (\(bpeTokenizer!.vocabCount) vocab, \(bpeTokenizer!.mergeCount) merges)" : "Greedy Vocab Fallback"
    print("OpenAI Server READY -> http://\(serveHost):\(servePort)/v1/chat/completions")
    print("Model ID: \(modelName) | Tokenizer: \(tokStr) | Prefill Chunk: \(prefillChunkSize) | Tools: ON (JSON+XML) | KV Prefix Cache: ON (\(maxSeq) tok)")
    fflush(stdout)

    var cachedTokens: [Int] = []
    var reqCounter = 0

    while true {
        var caddr = sockaddr_in()
        var clen = socklen_t(MemoryLayout<sockaddr_in>.size)
        let cfd = withUnsafeMutablePointer(to: &caddr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.accept(sfd, $0, &clen)
            }
        }
        if cfd < 0 { continue }
        defer { Darwin.close(cfd) }

        guard let req = readHTTPRequest(cfd) else { continue }
        let pathNoQuery = req.path.split(separator: "?").first.map(String.init) ?? req.path

        if req.method == "OPTIONS" {
            _ = writeString(cfd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            continue
        }
        if req.method == "GET" && (pathNoQuery == "/health" || pathNoQuery == "/") {
            sendJSON(cfd, obj: ["status": "ok", "model": modelName, "ctx": maxSeq, "bpe": bpeTokenizer != nil, "prefill_chunk": prefillChunkSize, "tools": true])
            continue
        }
        if req.method == "GET" && pathNoQuery == "/v1/models" {
            sendJSON(cfd, obj: [
                "object": "list",
                "data": [[
                    "id": modelName, "object": "model",
                    "created": Int(Date().timeIntervalSince1970), "owned_by": "tilelut"
                ]]
            ])
            continue
        }
        guard req.method == "POST" && pathNoQuery == "/v1/chat/completions" else {
            sendJSON(cfd, status: "404 Not Found", obj: ["error": ["message": "Not found: \(req.method) \(pathNoQuery)", "type": "invalid_request_error"]])
            continue
        }

        guard let bodyObj = (try? JSONSerialization.jsonObject(with: req.body)) as? [String: Any],
              let messages = bodyObj["messages"] as? [[String: Any]] else {
            sendJSON(cfd, status: "400 Bad Request", obj: ["error": ["message": "Invalid JSON or missing messages array", "type": "invalid_request_error"]])
            continue
        }

        let reqModel = (bodyObj["model"] as? String) ?? modelName
        let stream = (bodyObj["stream"] as? Bool) ?? false
        let includeUsage = ((bodyObj["stream_options"] as? [String: Any])?["include_usage"] as? Bool) ?? false
        let reqMaxToks = (bodyObj["max_completion_tokens"] as? Int) ?? (bodyObj["max_tokens"] as? Int) ?? maxTokens
        let reqTemp = (bodyObj["temperature"] as? NSNumber)?.floatValue ?? temp
        let reqTopP = (bodyObj["top_p"] as? NSNumber)?.floatValue ?? topP
        let reqTopK = (bodyObj["top_k"] as? Int) ?? topKVal
        let reqPP   = (bodyObj["presence_penalty"] as? NSNumber)?.floatValue ?? presencePenalty
        let reqTools = bodyObj["tools"] as? [[String: Any]]
        let reqToolChoice = bodyObj["tool_choice"]
        let toolsActive = !(reqTools ?? []).isEmpty && ((reqToolChoice as? String) != "none")
        var stopSeqs: [String] = []
        if let s = bodyObj["stop"] as? String, !s.isEmpty { stopSeqs = [s] }
        else if let arr = bodyObj["stop"] as? [String] { stopSeqs = arr.filter { !$0.isEmpty } }

        var promptIds = buildChatMLTokens(messages, tools: reqTools, toolChoice: reqToolChoice)
        if promptIds.count > maxSeq - 8 { promptIds = Array(promptIds.suffix(maxSeq - 8)) }

        var common = 0
        let maxCommon = min(cachedTokens.count, max(0, promptIds.count - 1))
        while common < maxCommon && cachedTokens[common] == promptIds[common] { common += 1 }

        var pos = common
        let toPrefill = Array(promptIds[common...])
        let pfDt = prefillTokens(toPrefill, pos: &pos, runLastLM: true)
        cachedTokens = promptIds

        reqCounter += 1
        let created = Int(Date().timeIntervalSince1970)
        let compId = "chatcmpl-tilelut-\(created)-\(reqCounter)"
        let callIdPrefix = "call_tilelut_\(created)_\(reqCounter)_"

        var seen = [UInt8](repeating: 0, count: V)
        var pendingUTF8: [UInt8] = []
        var fullText = ""
        var genN = 0
        var finishReason = "length"
        var clientAlive = true

        // Streaming tool-call state machine
        var streamBuf = ""
        var inToolTag = false
        var expectedCloseTag = "</tool_call>"
        var toolBuf = ""
        var emittedToolCalls: [ParsedToolCall] = []

        func emitContentDelta(_ text: String) {
            guard stream && clientAlive && !text.isEmpty else { return }
            let chunk: [String: Any] = [
                "id": compId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                "choices": [["index": 0, "delta": ["content": text], "finish_reason": NSNull()]]
            ]
            clientAlive = writeString(cfd, "data: \(toJSONString(chunk))\n\n")
        }

        func emitToolCallDelta(_ tc: ParsedToolCall, idx: Int) {
            guard stream && clientAlive else { return }
            let chunk: [String: Any] = [
                "id": compId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                "choices": [[
                    "index": 0,
                    "delta": [
                        "tool_calls": [[
                            "index": idx,
                            "id": tc.id,
                            "type": "function",
                            "function": ["name": tc.name, "arguments": tc.arguments]
                        ]]
                    ],
                    "finish_reason": NSNull()
                ]]
            ]
            clientAlive = writeString(cfd, "data: \(toJSONString(chunk))\n\n")
        }

        func processStreamPiece(_ piece: String) {
            if !toolsActive {
                emitContentDelta(piece)
                return
            }
            streamBuf += piece
            while !streamBuf.isEmpty && clientAlive {
                if !inToolTag {
                    let rTC = streamBuf.range(of: "<tool_call>")
                    let rFN = streamBuf.range(of: "<function=")
                    let chosen: (Range<String.Index>, String)?
                    if let a = rTC, let b = rFN {
                        chosen = a.lowerBound <= b.lowerBound ? (a, "</tool_call>") : (b, "</function>")
                    } else if let a = rTC {
                        chosen = (a, "</tool_call>")
                    } else if let b = rFN {
                        chosen = (b, "</function>")
                    } else {
                        chosen = nil
                    }

                    if let (r, closeTag) = chosen {
                        let before = String(streamBuf[..<r.lowerBound])
                        emitContentDelta(before)
                        inToolTag = true
                        expectedCloseTag = closeTag
                        toolBuf = String(streamBuf[r.lowerBound...])
                        streamBuf = ""
                    } else {
                        let hold = partialTagSuffixLength(streamBuf)
                        let safeCount = streamBuf.count - hold
                        if safeCount > 0 {
                            let splitIdx = streamBuf.index(streamBuf.startIndex, offsetBy: safeCount)
                            emitContentDelta(String(streamBuf[..<splitIdx]))
                            streamBuf = String(streamBuf[splitIdx...])
                        }
                        break
                    }
                } else {
                    toolBuf += streamBuf
                    streamBuf = ""
                    if let rClose = toolBuf.range(of: expectedCloseTag) {
                        let fullBlock = String(toolBuf[..<rClose.upperBound])
                        let rest = String(toolBuf[rClose.upperBound...])
                        if let tc = parseToolCallBlock(fullBlock, idPrefix: callIdPrefix, idx: emittedToolCalls.count) {
                            let idx = emittedToolCalls.count
                            emittedToolCalls.append(tc)
                            emitToolCallDelta(tc, idx: idx)
                        } else {
                            emitContentDelta(fullBlock)
                        }
                        inToolTag = false
                        toolBuf = ""
                        streamBuf = rest
                    } else {
                        break
                    }
                }
            }
        }

        if stream {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
            clientAlive = writeString(cfd, hdr)
            if clientAlive {
                let roleChunk: [String: Any] = [
                    "id": compId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                    "choices": [["index": 0, "delta": ["role": "assistant", "content": ""], "finish_reason": NSNull()]]
                ]
                clientAlive = writeString(cfd, "data: \(toJSONString(roleChunk))\n\n")
            }
        }

        let tGen0 = CFAbsoluteTimeGetCurrent()
        var nextTok = sampleNextToken(seen: seen, t: reqTemp, p: reqTopP, kVal: reqTopK, pp: reqPP, greedy: useGreedy)

        for step in 0..<reqMaxToks {
            if !clientAlive { break }
            if nextTok == IM_END || nextTok == EOS_ID || nextTok == IM_START { finishReason = "stop"; break }
            seen[nextTok] = 1
            genN += 1

            appendTokenBytes(nextTok, into: &pendingUTF8)
            let piece = flushValidUTF8(&pendingUTF8)
            if !piece.isEmpty {
                fullText += piece
                if !stopSeqs.isEmpty {
                    var hitStop = false
                    for s in stopSeqs {
                        if let r = fullText.range(of: s) {
                            fullText = String(fullText[..<r.lowerBound])
                            hitStop = true; finishReason = "stop"; break
                        }
                    }
                    if hitStop { break }
                }
                if stream { processStreamPiece(piece) }
            }

            if step + 1 >= reqMaxToks || pos >= maxSeq - 1 { break }
            _ = stepToken(tokId: nextTok, pos: pos, runLM: true)
            pos += 1
            cachedTokens.append(nextTok)
            nextTok = sampleNextToken(seen: seen, t: reqTemp, p: reqTopP, kVal: reqTopK, pp: reqPP, greedy: useGreedy)
        }

        if !pendingUTF8.isEmpty {
            let tail = String(decoding: pendingUTF8, as: UTF8.self)
            fullText += tail
            if stream && clientAlive && !tail.isEmpty { processStreamPiece(tail) }
        }

        if stream && clientAlive && toolsActive {
            if inToolTag && !toolBuf.isEmpty {
                if let tc = parseToolCallBlock(toolBuf, idPrefix: callIdPrefix, idx: emittedToolCalls.count) {
                    let idx = emittedToolCalls.count
                    emittedToolCalls.append(tc)
                    emitToolCallDelta(tc, idx: idx)
                } else {
                    emitContentDelta(toolBuf)
                }
            } else if !streamBuf.isEmpty {
                emitContentDelta(streamBuf)
            }
        }

        let genDt = CFAbsoluteTimeGetCurrent() - tGen0
        let usageObj: [String: Any] = [
            "prompt_tokens": promptIds.count, "completion_tokens": genN,
            "total_tokens": promptIds.count + genN, "prompt_tokens_details": ["cached_tokens": common]
        ]

        var nToolCalls = emittedToolCalls.count
        if stream {
            if !emittedToolCalls.isEmpty { finishReason = "tool_calls" }
            if clientAlive {
                let endChunk: [String: Any] = [
                    "id": compId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                    "choices": [["index": 0, "delta": [String: Any](), "finish_reason": finishReason]]
                ]
                _ = writeString(cfd, "data: \(toJSONString(endChunk))\n\n")
                if includeUsage {
                    let uChunk: [String: Any] = [
                        "id": compId, "object": "chat.completion.chunk", "created": created, "model": reqModel,
                        "choices": [], "usage": usageObj
                    ]
                    _ = writeString(cfd, "data: \(toJSONString(uChunk))\n\n")
                }
                _ = writeString(cfd, "data: [DONE]\n\n")
            }
        } else {
            var msgObj: [String: Any] = ["role": "assistant"]
            if toolsActive {
                let extracted = extractToolCallsFromText(fullText, idPrefix: callIdPrefix)
                if !extracted.calls.isEmpty {
                    nToolCalls = extracted.calls.count
                    finishReason = "tool_calls"
                    msgObj["content"] = extracted.cleanText.isEmpty ? NSNull() : extracted.cleanText
                    msgObj["tool_calls"] = extracted.calls.map { tc -> [String: Any] in
                        [
                            "id": tc.id,
                            "type": "function",
                            "function": ["name": tc.name, "arguments": tc.arguments]
                        ]
                    }
                } else {
                    msgObj["content"] = fullText
                }
            } else {
                msgObj["content"] = fullText
            }
            sendJSON(cfd, obj: [
                "id": compId, "object": "chat.completion", "created": created, "model": reqModel,
                "choices": [["index": 0, "message": msgObj, "finish_reason": finishReason]],
                "usage": usageObj
            ])
        }

        let pfTps = Double(toPrefill.count) / max(pfDt, 1e-6)
        print(String(format: "[POST /v1/chat/completions] stream=%@ | prompt=%d (cached=%d, prefill=%d in %.2fs @ %.0f tok/s) | gen=%d tok @ %.1f tok/s | tool_calls=%d | finish=%@",
                     stream ? "true" : "false", promptIds.count, common, toPrefill.count, pfDt, pfTps, genN, Double(genN) / max(genDt, 1e-6), nToolCalls, finishReason))
        fflush(stdout)
    }
}

// MARK: - Modes Dispatch

if evalStdin {
    print("READY"); fflush(stdout)
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self)
    while let line = readLine() {
        let parts = line.split(separator: "|")
        if parts.count != 2 { continue }
        let pToks = parts[0].split(separator: " ").compactMap { Int($0) }
        let cToks = parts[1].split(separator: " ").compactMap { Int($0) }
        if pToks.isEmpty || cToks.isEmpty { continue }
        let nUse = min(pToks.count, maxSeq - 2)
        let slice = Array(pToks[(pToks.count - nUse)...])
        var pos = 0
        _ = prefillTokens(slice, pos: &pos, runLastLM: true)
        let scores = cToks.map { String(format: "%.6f", lp[$0]) }.joined(separator: " ")
        print("\(scores) \(argmaxLogits())")
        fflush(stdout)
    }
    exit(0)
}

let tokBadge = (bpeTokenizer != nil ? "Exact BPE" : "Greedy Vocab") + (attnQ4Buf != nil ? " | Attn:INT4" : "")
print("============================================================================================")
print("Flash3b-LUT MoE Engine v13 (Attn-INT4 + TileMax-INT8-KV + Grouped-GQA + Top-P MoE + Multi-Token LUT Speculative + F3BM v1/v2/v3 + Batched AMX Prefill + OpenAI Server + Exact BPE) | GPU: \(dev.name)")
print(String(format: "Model: %dL d=%d H=%d/%d hd=%d E=%d(top-%d) inter=%d V=%d | File: %.2f GB | KV: %d tok %@ (%.0f MB) | %@ | Chunk: %d | Load: %.0f ms",
             nL, d, nHeads, nKv, hd, nExp, topK, inter, V, Double(fileSize)/1e9, maxSeq, kvInt8 ? "INT8" : "FP16", Double(kvBytesTotal)/1e6, tokBadge, prefillChunkSize, loadMs))
print("============================================================================================")

func compareLogits(_ a: [Float], _ b: [Float]) -> (cos: Double, meanErr: Double, maxErr: Double, top1: Bool, top5: Int) {
    var dotP = 0.0, nA = 0.0, nB = 0.0, sumE = 0.0, maxE = 0.0
    for i in 0..<V {
        let x = Double(a[i]), y = Double(b[i])
        dotP += x * y; nA += x * x; nB += y * y
        let e = abs(x - y); sumE += e; if e > maxE { maxE = e }
    }
    func topKIdx(_ arr: [Float]) -> [Int] {
        var best: [(Int, Float)] = []
        for i in 0..<V {
            let v = arr[i]
            if best.count < 5 { best.append((i, v)); best.sort { $0.1 > $1.1 } }
            else if v > best[4].1 { best[4] = (i, v); best.sort { $0.1 > $1.1 } }
        }
        return best.map { $0.0 }
    }
    let tA = topKIdx(a), tB = topKIdx(b)
    return (dotP / (sqrt(nA) * sqrt(nB) + 1e-12), sumE / Double(V), maxE, tA[0] == tB[0], tA.filter { tB.contains($0) }.count)
}

if benchPrefill > 0 {
    let sampleText = """
    In computer architecture, mixture-of-experts (MoE) language models decouple total parameter capacity from per-token compute and memory bandwidth. On Apple Silicon unified memory, single-token decode is strictly DRAM-bandwidth bound, while multi-token prompt prefill can batch matrix multiplications onto hardware matrix units by grouping tokens routed to the same expert. Write a concise summary of why expert bucketing eliminates redundant weight reads during prompt prefill.
    """
    var testToks = encodeText(sampleText)
    while testToks.count < max(benchPrefill, 64) { testToks.append(contentsOf: testToks) }

    // 1. Exact 64-token Parity Check: Batched AMX (T=64) vs Sequential T=1 LUT
    let p64 = Array(testToks.prefix(64))
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self)

    var pos1 = 0
    let dt1_64 = prefillTokens(p64, pos: &pos1, runLastLM: true, chunkOverride: 1)
    let logSeq = Array(UnsafeBufferPointer(start: lp, count: V))

    var posB = 0
    let dtB_64 = prefillTokens(p64, pos: &posB, runLastLM: true, chunkOverride: 64)
    let logBat = Array(UnsafeBufferPointer(start: lp, count: V))

    let par = compareLogits(logBat, logSeq)
    print(String(format: "\n[Batched AMX (T=64) vs Sequential (T=1) Parity on 64 real tokens]:"))
    print(String(format: "  Cosine: %.6f | MeanErr: %.5f | MaxErr: %.5f | Top-1: %@ | Top-5: %d/5",
                 par.cos, par.meanErr, par.maxErr, par.top1 ? "PASS" : "DIFF", par.top5))
    print(String(format: "  64-tok Prefill: T=1 %.2fs (%.1f tok/s) -> T=64 %.2fs (%.1f tok/s) [%.2fx speedup]",
                 dt1_64, 64.0/dt1_64, dtB_64, 64.0/dtB_64, dt1_64/dtB_64))

    // 2. Chunk Size Sweep on benchPrefill tokens (default 1024)
    let pN = Array(testToks.prefix(benchPrefill))
    print("\n[Prefill Throughput Sweep on \(benchPrefill) tokens (48L Qwen3-30B-A3B, 8.27 GB)]:")
    var t1Sec = 0.0
    // Warmup mmap pages before timing T=1 vs batched sweep
    var pw0 = 0; _ = prefillTokens(Array(pN.prefix(64)), pos: &pw0, runLastLM: false, chunkOverride: 64)
    for ch in [1, 64, 128, 256, 512] {
        var pos = 0
        let dt = prefillTokens(pN, pos: &pos, runLastLM: true, chunkOverride: ch)
        if ch == 1 { t1Sec = dt }
        let tps = Double(benchPrefill) / dt
        print(String(format: "  chunk=%3d : %6.2fs TTFT | %6.1f tok/s | %.2fx vs T=1", ch, dt, tps, t1Sec / dt))
    }
    exit(0)
}

if benchCtx {
    print("\n[Long-Context Decode Sweep (8-Q-Grouped Split-KV GQA + GPU Argmax | routeP=\(String(format: "%.2f", routeP)) minK=\(minK))]:")
    // Warmup
    for s in 0..<16 { _ = stepToken(tokId: 100 + s, pos: s, runLM: true) }
    for ctxP in [32, 256, 512, 1024, 2048, 4096, 8192, 16384] {
        if ctxP >= maxSeq - 40 { continue }
        activeExpCntBuf.contents().assumingMemoryBound(to: UInt32.self)[0] = 0
        var w = 0.0, g = 0.0
        let reps = 32
        for k in 0..<reps {
            let r = stepToken(tokId: (k * 97 + 13) % 50000, pos: ctxP + k, runLM: true)
            w += r.wallMs; g += r.gpuMs
        }
        w /= Double(reps); g /= Double(reps)
        let avgK = Double(activeExpCntBuf.contents().assumingMemoryBound(to: UInt32.self)[0]) / Double(reps * nL)
        print(String(format: "  ctx=%4d : Wall %5.2f ms/tok (%5.1f tok/s) | GPU %5.2f ms/tok (%5.1f tok/s) | avgK=%.2f/%d",
                     ctxP, w, 1000/w, g, 1000/g, avgK, topK))
    }
    exit(0)
}

if benchVerify {
    print("\n[Batched AMX Speculative Verification Sweep (T = 1..8, 48L + \(lmInt4 ? "INT4" : "INT8") lm_head_batched)]:")
    let seedCode = "from typing import List, Tuple\ndef merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:\n    if not intervals:\n        return []\n    intervals.sort(key=lambda x: x[0])\n"
    let seedIds = encodeText(seedCode)
    let ctxLen = min(32, max(8, seedIds.count - 10))
    _ = prefillChunk(seedIds[0..<ctxLen], startPos: 0, runLastLM: false)
    _ = prefillChunk(seedIds[ctxLen..<min(seedIds.count, ctxLen + 4)], startPos: ctxLen, runLastLM: false, runAllLM: true)

    let reps = 16
    var t1Wall = 0.0, t1Gpu = 0.0
    for _ in 0..<reps {
        let r = stepToken(tokId: seedIds[ctxLen], pos: ctxLen, runLM: true)
        t1Wall += r.wallMs; t1Gpu += r.gpuMs
    }
    t1Wall /= Double(reps); t1Gpu /= Double(reps)
    print(String(format: "  T=1 (LUT stepToken)   : Wall %5.2f ms (%5.1f t/s) | GPU %5.2f ms (%5.1f t/s) | uniqE= 8.0/128 (baseline)",
                 t1Wall, 1000/t1Wall, t1Gpu, 1000/t1Gpu))

    for T in [2, 3, 4, 5, 6, 8] {
        var toks: [Int] = []
        for k in 0..<T { toks.append(seedIds[(ctxLen + k) % seedIds.count]) }
        var wAll = 0.0, gAll = 0.0, gBlk = 0.0
        for _ in 0..<reps {
            let r1 = prefillChunk(toks[0..<T], startPos: ctxLen, runLastLM: false, runAllLM: true)
            wAll += r1.wallMs; gAll += r1.gpuMs
            let r2 = prefillChunk(toks[0..<T], startPos: ctxLen, runLastLM: false, runAllLM: false)
            gBlk += r2.gpuMs
        }
        wAll /= Double(reps); gAll /= Double(reps); gBlk /= Double(reps)
        let ecPtr = expCntBuf.contents().assumingMemoryBound(to: UInt32.self)
        var uniqE = 0
        for e in 0..<nExp { if ecPtr[e] > 0 { uniqE += 1 } }
        let lmMs = max(gAll - gBlk, 0.01)
        let maxTps = 1000.0 * Double(T) / wAll
        let beTok = wAll / t1Wall
        print(String(format: "  T=%d (AMX verify K=%d) : Wall %5.2f ms (LM %4.2fms) | GPU %5.2f ms | L47 uniqE=%2d/128 | 100%%=%5.1f t/s | break-even=%.2f tok",
                     T, T - 1, wAll, lmMs, gAll, uniqE, maxTps, beTok))
    }

    let T = 4
    var bbpD  = BuildBatP(inF: UInt32(d),     nc: UInt32(d/8),     T: UInt32(T), pad: 0)
    var bbpQ  = BuildBatP(inF: UInt32(qOut),  nc: UInt32(qOut/8),  T: UInt32(T), pad: 0)
    var bbpDn = BuildBatP(inF: UInt32(inter), nc: UInt32(inter/8), T: UInt32(T * topK), pad: 0)
    var qkvS  = QkvP(qOut: UInt32(qOut), kvOut: UInt32(kvOut), nc4: UInt32(d/32), splitK: UInt32(T))
    var mbO   = MvBatP(outF: UInt32(d), nc4: UInt32(qOut/32), splitK: 4, T: UInt32(T))
    var moeGateP = MoeBmP(outF: UInt32(inter), inF: UInt32(d),     nc4: UInt32(d/32),     expStrideU2: UInt32(gExpStrideU2), T: UInt32(T), topK: UInt32(topK), mode: 0, pad1: 0)
    var moeDnP   = MoeBmP(outF: UInt32(d),     inF: UInt32(inter), nc4: UInt32(inter/32), expStrideU2: UInt32(dExpStrideU2), T: UInt32(T), topK: UInt32(topK), mode: 0, pad1: 0)
    var toks4: [Int] = []
    for k in 0..<T { toks4.append(seedIds[(ctxLen + k) % seedIds.count]) }
    _ = prefillChunk(toks4[0..<T], startPos: ctxLen, runLastLM: false, runAllLM: false)
    func timeBat(_ label: String, _ fn: (MTLComputeCommandEncoder) -> Void) {
        var g = 0.0
        for _ in 0..<8 {
            let cb = q.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
            fn(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            g += (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
        }
        print(String(format: "    %-28s : %6.2f ms (48L)", (label as NSString).utf8String!, g / 8.0))
    }
    print("\n  [T=4 Multi-Token LUT Isolated Stage Breakdown (48L)]:")
    timeBat("Build LUTs (QKV+O+GU+Dn)") { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pBuild3Bat)
            enc.setBuffer(normBatBuf, offset: 0, index: 0)
            enc.setBuffer(lb, offset: oQIx, index: 1); enc.setBuffer(lb, offset: oQCb, index: 2); enc.setBuffer(lutBatA, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oKIx, index: 4); enc.setBuffer(lb, offset: oKCb, index: 5); enc.setBuffer(lutBatB, offset: 0, index: 6)
            enc.setBuffer(lb, offset: oVIx, index: 7); enc.setBuffer(lb, offset: oVCb, index: 8); enc.setBuffer(lutBatC, offset: 0, index: 9)
            enc.setBytes(&bbpD, length: MemoryLayout<BuildBatP>.stride, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: d/32, height: 2, depth: T * 3), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pBuildBat)
            enc.setBuffer(attnBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oOIx, index: 1)
            enc.setBuffer(lb, offset: oOCb, index: 2); enc.setBuffer(lutBatA, offset: 0, index: 3)
            enc.setBytes(&bbpQ, length: MemoryLayout<BuildBatP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: qOut/32, height: 2, depth: T), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pBuild2Bat)
            enc.setBuffer(normBatBuf, offset: 0, index: 0)
            enc.setBuffer(lb, offset: oGIx, index: 1); enc.setBuffer(lb, offset: oGCb, index: 2); enc.setBuffer(lutBatA, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oUIx, index: 4); enc.setBuffer(lb, offset: oUCb, index: 5); enc.setBuffer(lutBatB, offset: 0, index: 6)
            enc.setBytes(&bbpD, length: MemoryLayout<BuildBatP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: d/32, height: 2, depth: T * 2), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pBuildDnBat)
            enc.setBuffer(hMidBatBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oDnIx, index: 1)
            enc.setBuffer(lb, offset: oDnCb, index: 2); enc.setBuffer(sortExpBuf, offset: 0, index: 3)
            enc.setBuffer(lutBatDn, offset: 0, index: 4); enc.setBytes(&bbpDn, length: MemoryLayout<BuildBatP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: inter/32, height: 2, depth: T * topK), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }
    timeBat("QKV + O Multi-Token LUT") { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pQkvSmall)
            enc.setBuffer(lb, offset: oQCodes, index: 0); enc.setBuffer(lutBatA, offset: 0, index: 1); enc.setBuffer(lb, offset: oQAo, index: 2); enc.setBuffer(qBatBuf, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oKCodes, index: 4); enc.setBuffer(lutBatB, offset: 0, index: 5); enc.setBuffer(lb, offset: oKAo, index: 6); enc.setBuffer(kBatBuf, offset: 0, index: 7)
            enc.setBuffer(lb, offset: oVCodes, index: 8); enc.setBuffer(lutBatC, offset: 0, index: 9); enc.setBuffer(lb, offset: oVAo, index: 10); enc.setBuffer(vBatBuf, offset: 0, index: 11)
            enc.setBytes(&qkvS, length: MemoryLayout<QkvP>.stride, index: 12)
            enc.dispatchThreadgroups(MTLSize(width: (qOut + 2 * kvOut + 63)/64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            enc.setComputePipelineState(pMvSmall)
            enc.setBuffer(lb, offset: oOCodes, index: 0); enc.setBuffer(lutBatA, offset: 0, index: 1)
            enc.setBuffer(partsBatBuf, offset: 0, index: 2); enc.setBytes(&mbO, length: MemoryLayout<MvBatP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (d + 63)/64, height: 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
    }
    timeBat("MoE Gate+Up Multi-Token LUT") { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pMoeGULutS)
            enc.setBuffer(lb, offset: oGCodes, index: 0); enc.setBuffer(lb, offset: oUCodes, index: 1)
            enc.setBuffer(lutBatA, offset: 0, index: 2); enc.setBuffer(lutBatB, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oGAo, index: 4); enc.setBuffer(lb, offset: oUAo, index: 5)
            enc.setBuffer(expCntBuf, offset: 0, index: 6); enc.setBuffer(expOffBuf, offset: 0, index: 7)
            enc.setBuffer(sortTokBuf, offset: 0, index: 8); enc.setBuffer(hMidBatBuf, offset: 0, index: 9)
            enc.setBytes(&moeGateP, length: MemoryLayout<MoeBmP>.stride, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: (inter + 63)/64, height: nExp, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
    }
    let gpQ4  = GemmP(outF: UInt32(qOut),  inF: UInt32(d),    nc4: UInt32(d/32),    T: UInt32(T), addRes: 0, pad0: 0, pad1: 0, pad2: 0)
    let gpKV4 = GemmP(outF: UInt32(kvOut), inF: UInt32(d),    nc4: UInt32(d/32),    T: UInt32(T), addRes: 0, pad0: 0, pad1: 0, pad2: 0)
    let gpO4  = GemmP(outF: UInt32(d),     inF: UInt32(qOut), nc4: UInt32(qOut/32), T: UInt32(T), addRes: 1, pad0: 0, pad1: 0, pad2: 0)
    timeBat("A/B: QKV+O L1-cb4 SmallT") { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            for (cO, cbO, aoO, outB, outF, gpV) in [(oQCodes, oQCb, oQAo, qBatBuf, qOut, gpQ4), (oKCodes, oKCb, oKAo, kBatBuf, kvOut, gpKV4), (oVCodes, oVCb, oVAo, vBatBuf, kvOut, gpKV4), (oOCodes, oOCb, oOAo, hiddenBatBuf, d, gpO4)] {
                var gp = gpV
                enc.setComputePipelineState(pSmallGemm)
                enc.setBuffer(lb, offset: cO, index: 0); enc.setBuffer(lb, offset: cbO, index: 1)
                enc.setBuffer(lb, offset: aoO, index: 2); enc.setBuffer(xHalfABuf, offset: 0, index: 3)
                enc.setBuffer(xScaleABuf, offset: 0, index: 4); enc.setBuffer(outB, offset: 0, index: 5)
                enc.setBytes(&gp, length: MemoryLayout<GemmP>.stride, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: (outF + 127)/128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }
    }
    timeBat("A/B: MoE GU L1-cb4 SmallT") { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            for (cO, cbO, aoO) in [(oGCodes, oGCb, oGAo), (oUCodes, oUCb, oUAo)] {
                enc.setComputePipelineState(pMoeGUSmall)
                enc.setBuffer(lb, offset: cO, index: 0); enc.setBuffer(lb, offset: cbO, index: 1)
                enc.setBuffer(lb, offset: aoO, index: 2); enc.setBuffer(xHalfABuf, offset: 0, index: 3)
                enc.setBuffer(xScaleABuf, offset: 0, index: 4); enc.setBuffer(expCntBuf, offset: 0, index: 5)
                enc.setBuffer(expOffBuf, offset: 0, index: 6); enc.setBuffer(sortTokBuf, offset: 0, index: 7)
                enc.setBuffer(hMidBatBuf, offset: 0, index: 8); enc.setBytes(&moeGateP, length: MemoryLayout<MoeBmP>.stride, index: 9)
                enc.dispatchThreadgroups(MTLSize(width: (inter + 127)/128, height: nExp, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }
    }
    timeBat("A/B: MoE Dn L1-cb4 SmallT") { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pMoeDnSmall)
            enc.setBuffer(lb, offset: oDnCodes, index: 0); enc.setBuffer(lb, offset: oDnCb, index: 1)
            enc.setBuffer(lb, offset: oDnAo, index: 2); enc.setBuffer(hMidHalfBuf, offset: 0, index: 3)
            enc.setBuffer(hMidScaleBuf, offset: 0, index: 4); enc.setBuffer(expCntBuf, offset: 0, index: 5)
            enc.setBuffer(expOffBuf, offset: 0, index: 6); enc.setBuffer(sortWtBuf, offset: 0, index: 7)
            enc.setBuffer(dnOutBatBuf, offset: 0, index: 8); enc.setBytes(&moeDnP, length: MemoryLayout<MoeBmP>.stride, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: (d + 127)/128, height: nExp, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    timeBat("MoE Down Multi-Token LUT") { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pMoeDnLutS)
            enc.setBuffer(lb, offset: oDnCodes, index: 0); enc.setBuffer(lutBatDn, offset: 0, index: 1)
            enc.setBuffer(lb, offset: oDnAo, index: 2); enc.setBuffer(expCntBuf, offset: 0, index: 3)
            enc.setBuffer(expOffBuf, offset: 0, index: 4); enc.setBuffer(sortWtBuf, offset: 0, index: 5)
            enc.setBuffer(dnOutBatBuf, offset: 0, index: 6); enc.setBytes(&moeDnP, length: MemoryLayout<MoeBmP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: (d + 127)/128, height: nExp, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    exit(0)
}

if profileMode {
    // Seed realistic routed expert IDs & warm mmap pages
    for w in 0..<8 { _ = stepToken(tokId: 100 + w * 37, pos: w, runLM: true) }

    func timeStage(_ label: String, _ bytesMB: Double, _ reps: Int = 24, _ encode48: (MTLComputeCommandEncoder) -> Void) -> Double {
        var gSum = 0.0
        for _ in 0..<reps {
            let cb = q.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            encode48(enc)
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            gSum += (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
        }
        let ms = gSum / Double(reps)
        let bwStr = bytesMB > 0 ? String(format: "%5.1f GB/s", bytesMB / ms) : "    -    "
        let padLabel = label.padding(toLength: 28, withPad: " ", startingAt: 0)
        print(String(format: "  %@ : %6.2f ms | %6.1f MB | %@", padLabel, ms, bytesMB, bwStr))
        return ms
    }

    var np = NormP(d: UInt32(d), eps: rmsEps, pad0: 0, pad1: 0)
    var bpD = BuildP(inF: UInt32(d), nc: UInt32(d/8), pad0: 0, pad1: 0)
    var bpQ = BuildP(inF: UInt32(qOut), nc: UInt32(qOut/8), pad0: 0, pad1: 0)
    var bpDn = BuildP(inF: UInt32(inter), nc: UInt32(inter/8), pad0: 0, pad1: 0)
    var qkvp = QkvP(qOut: UInt32(qOut), kvOut: UInt32(kvOut), nc4: UInt32(d/32), splitK: 1)
    var mpO = MvP(outF: UInt32(d), nc4: UInt32(qOut/32), splitK: 8, pad: 0)
    var rpO = RedP(outF: UInt32(d), splitK: 8, addRes: 1, pad: 0)
    var routP = RoutP(nExp: UInt32(nExp), d: UInt32(d), topK: UInt32(topK), normTopk: UInt32(normTopk))
    var gup = MoeGUP(inter: UInt32(inter), nc4: UInt32(d/32), expStrideU2: UInt32(gExpStrideU2), pad: 0)
    var dnp = MoeDnP(outF: UInt32(d), nc4: UInt32(inter/32), expStrideU2: UInt32(dExpStrideU2), pad: 0)
    var rpSum = RedP(outF: UInt32(d), splitK: UInt32(topK), addRes: 1, pad: 0)
    let qkvTGs = (qOut + 127) / 128 + 2 * ((kvOut + 127) / 128)

    print("\n[T=1 Per-Stage 48-Layer GPU Profile (Apple M4, 24-run avg)]:")
    var totIso = 0.0
    totIso += timeStage("1. RMSNorm + RoPE + GQA(64)", 0) { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pNorm)
            enc.setBuffer(hiddenBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oInNorm, index: 1)
            enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            var qkp = QkP(nHeads: UInt32(nHeads), nKv: UInt32(nKv), hd: UInt32(hd), pos: 63, ropeTheta: ropeTheta, eps: rmsEps, kvLayerOff: UInt32(l * maxSeq), kvMaxSeq: UInt32(maxSeq))
            enc.setComputePipelineState(pQk)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1); enc.setBuffer(vBuf, offset: 0, index: 2)
            enc.setBuffer(lb, offset: oQNorm, index: 3); enc.setBuffer(lb, offset: oKNorm, index: 4)
            enc.setBuffer(kCache, offset: 0, index: 5); enc.setBuffer(vCache, offset: 0, index: 6); enc.setBytes(&qkp, length: MemoryLayout<QkP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: nHeads + nKv, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))
            var ap = AttnP(nHeads: UInt32(nHeads), nKv: UInt32(nKv), hd: UInt32(hd), seqLen: 64, kvLayerOff: UInt32(l * maxSeq), kvMaxSeq: UInt32(maxSeq), scale: 1.0 / sqrt(Float(hd)), pad: 0)
            enc.setComputePipelineState(pAttn)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kCache, offset: 0, index: 1); enc.setBuffer(vCache, offset: 0, index: 2)
            enc.setBuffer(attnOutBuf, offset: 0, index: 3); enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.setComputePipelineState(pNorm)
            enc.setBuffer(hiddenBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPostNorm, index: 1)
            enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }
    totIso += timeStage("2. Build LUTs (QKV+O+GU+Dn)", is15bMoE ? (61.44 + 13.06 + 19.58 * Double(topK)/8.0) : (is1CbMoE ? (61.44 + 12.29 + 18.43 * Double(topK)/8.0) : (61.44 + 24.58 + 36.86 * Double(topK)/8.0))) { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pBuild3)
            enc.setBuffer(normBuf, offset: 0, index: 0)
            enc.setBuffer(lb, offset: oQIx, index: 1); enc.setBuffer(lb, offset: oQCb, index: 2); enc.setBuffer(lutA, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oKIx, index: 4); enc.setBuffer(lb, offset: oKCb, index: 5); enc.setBuffer(lutB, offset: 0, index: 6)
            enc.setBuffer(lb, offset: oVIx, index: 7); enc.setBuffer(lb, offset: oVCb, index: 8); enc.setBuffer(lutC, offset: 0, index: 9)
            enc.setBytes(&bpD, length: MemoryLayout<BuildP>.stride, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: d/32, height: 2, depth: 3), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pBuild)
            enc.setBuffer(attnOutBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oOIx, index: 1); enc.setBuffer(lb, offset: oOCb, index: 2); enc.setBuffer(lutA, offset: 0, index: 3)
            enc.setBytes(&bpQ, length: MemoryLayout<BuildP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: qOut/32, height: 2, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pBuild2)
            enc.setBuffer(normBuf, offset: 0, index: 0)
            enc.setBuffer(lb, offset: oGIx, index: 1); enc.setBuffer(lb, offset: oGCb, index: 2); enc.setBuffer(lutA, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oUIx, index: 4); enc.setBuffer(lb, offset: oUCb, index: 5); enc.setBuffer(lutB, offset: 0, index: 6)
            enc.setBytes(&bpD, length: MemoryLayout<BuildP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: d/32, height: moeCbCnt, depth: 2), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pBuildDn)
            enc.setBuffer(hMidBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oDnIx, index: 1); enc.setBuffer(lb, offset: oDnCb, index: 2); enc.setBuffer(eidsBuf, offset: 0, index: 3)
            enc.setBuffer(lutDn8, offset: 0, index: 4); enc.setBytes(&bpDn, length: MemoryLayout<BuildP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: inter/32, height: moeCbCnt, depth: topK), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }
    totIso += timeStage("3. QKV MatVec (fused)", 125.8) { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pQkv)
            enc.setBuffer(lb, offset: oQCodes, index: 0); enc.setBuffer(lutA, offset: 0, index: 1); enc.setBuffer(lb, offset: oQAo, index: 2); enc.setBuffer(qBuf, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oKCodes, index: 4); enc.setBuffer(lutB, offset: 0, index: 5); enc.setBuffer(lb, offset: oKAo, index: 6); enc.setBuffer(kBuf, offset: 0, index: 7)
            enc.setBuffer(lb, offset: oVCodes, index: 8); enc.setBuffer(lutC, offset: 0, index: 9); enc.setBuffer(lb, offset: oVAo, index: 10); enc.setBuffer(vBuf, offset: 0, index: 11)
            enc.setBytes(&qkvp, length: MemoryLayout<QkvP>.stride, index: 12)
            enc.dispatchThreadgroups(MTLSize(width: qkvTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    totIso += timeStage("4. O_proj MatVec + Reduce", 100.7) { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pMv)
            enc.setBuffer(lb, offset: oOCodes, index: 0); enc.setBuffer(lutA, offset: 0, index: 1); enc.setBuffer(partsBuf, offset: 0, index: 2)
            enc.setBytes(&mpO, length: MemoryLayout<MvP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (d+127)/128, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.setComputePipelineState(pRed)
            enc.setBuffer(partsBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oOAo, index: 1); enc.setBuffer(hiddenBuf, offset: 0, index: 2)
            enc.setBytes(&rpO, length: MemoryLayout<RedP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (d+255)/256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }
    totIso += timeStage("5. MoE Router (128E top-8)", 25.2) { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pRoutLog)
            enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oRouter, index: 1); enc.setBuffer(routLogBuf, offset: 0, index: 2)
            enc.setBytes(&routP, length: MemoryLayout<RoutP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (nExp + 3)/4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.setComputePipelineState(pRoutSel)
            enc.setBuffer(routLogBuf, offset: 0, index: 0); enc.setBuffer(eidsBuf, offset: 0, index: 1); enc.setBuffer(ewtsBuf, offset: 0, index: 2)
            enc.setBytes(&routP, length: MemoryLayout<RoutP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    totIso += timeStage("6. MoE Gate+Up+SwiGLU (\(topK)E)", (is15bMoE ? 226.5 : (is1CbMoE ? 151.0 : 302.0)) * Double(topK) / 8.0) { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pMoeGU)
            enc.setBuffer(lb, offset: oGCodes, index: 0); enc.setBuffer(lb, offset: oUCodes, index: 1)
            enc.setBuffer(lutA, offset: 0, index: 2); enc.setBuffer(lutB, offset: 0, index: 3)
            enc.setBuffer(lb, offset: oGAo, index: 4); enc.setBuffer(lb, offset: oUAo, index: 5)
            enc.setBuffer(eidsBuf, offset: 0, index: 6); enc.setBuffer(hMidBuf, offset: 0, index: 7)
            enc.setBytes(&gup, length: MemoryLayout<MoeGUP>.stride, index: 8)
        if is15bMoE { enc.setBuffer(lb, offset: oGC1, index: 9); enc.setBuffer(lb, offset: oUC1, index: 10) }
            enc.dispatchThreadgroups(MTLSize(width: (inter+63)/64, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
    }
    totIso += timeStage("7. MoE Down + Sum (\(topK)E)", (is15bMoE ? 113.2 : (is1CbMoE ? 75.5 : 151.0)) * Double(topK) / 8.0) { enc in
        for l in 0..<nL {
            let lb = layerBufs[l]
            enc.setComputePipelineState(pMoeDn)
            enc.setBuffer(lb, offset: oDnCodes, index: 0); enc.setBuffer(lutDn8, offset: 0, index: 1); enc.setBuffer(lb, offset: oDnAo, index: 2)
            enc.setBuffer(eidsBuf, offset: 0, index: 3); enc.setBuffer(ewtsBuf, offset: 0, index: 4); enc.setBuffer(dnPartsBuf, offset: 0, index: 5)
            enc.setBytes(&dnp, length: MemoryLayout<MoeDnP>.stride, index: 6)
        if is15bMoE { enc.setBuffer(lb, offset: oDnC1, index: 7) }
            enc.dispatchThreadgroups(MTLSize(width: (d+127)/128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.setComputePipelineState(pSum8)
            enc.setBuffer(dnPartsBuf, offset: 0, index: 0); enc.setBuffer(hiddenBuf, offset: 0, index: 1)
            enc.setBytes(&rpSum, length: MemoryLayout<RedP>.stride, index: 2); enc.setBuffer(eidsBuf, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (d+255)/256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }
    totIso += timeStage(lmInt4 ? "8. INT4 lm_head (151936V)" : "8. INT8 lm_head (151936V)", lmInt4 ? 175.0 : 330.6) { enc in
        var lp = LmP(vocab: UInt32(V), d: UInt32(d), pad0: 0, pad1: 0)
        enc.setComputePipelineState(lmInt4 ? pLM4 : pLM)
        enc.setBuffer(normBuf, offset: 0, index: 0)
        enc.setBuffer(lmInt4 ? lmQ4Buf! : lmQBuf, offset: 0, index: 1)
        enc.setBuffer(lmInt4 ? lmSc4Buf! : lmScBuf, offset: 0, index: 2)
        enc.setBuffer(logitsBuf, offset: 0, index: 3); enc.setBytes(&lp, length: MemoryLayout<LmP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (V+7)/8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    var fullG = 0.0
    for r in 0..<24 { fullG += stepToken(tokId: 100 + r, pos: 63, runLM: true).gpuMs }
    fullG /= 24.0
    print(String(format: "  ------------------------------------------------------------------"))
    print(String(format: "  Sum of Isolated Stages       : %6.2f ms | Full Step GPU: %6.2f ms (%.1f tok/s)", totIso, fullG, 1000.0 / fullG))
    exit(0)
}

if serveMode { runServer() }

if chatMode {
    let modeStr = useGreedy || temp <= 0 ? "greedy" : String(format: "temp=%.2f top_p=%.2f top_k=%d pp=%.2f", temp, topP, topKVal, presencePenalty)
    print("Interactive Chat READY [\(modeStr) | max_tokens=\(maxTokens)] — commands: /clear, /stats, /quit\n")
    var pos = 0
    func injectSystem() {
        if let sys = systemPrompt, !sys.isEmpty {
            _ = prefillTokens([IM_START] + encodeText("system\n" + sys) + [IM_END] + NL_TOKS, pos: &pos, runLastLM: false)
        }
    }
    injectSystem()

    while true {
        print("\nYou> ", terminator: ""); fflush(stdout)
        guard let line = readLine() else { print(""); break }
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        if trimmed == "/quit" || trimmed == "/exit" { break }
        if trimmed == "/clear" { pos = 0; injectSystem(); print("[KV cache cleared — pos=\(pos)/\(maxSeq)]"); continue }
        if trimmed == "/stats" { print("[KV: \(pos)/\(maxSeq) tokens | \(modeStr) | max_tokens=\(maxTokens)]"); continue }
        if pos >= maxSeq - 64 { print("[KV cache nearly full (\(pos)/\(maxSeq)) — run /clear to reset]"); continue }

        let turnToks = [IM_START] + encodeText("user\n" + trimmed) + [IM_END] + NL_TOKS + [IM_START] + encodeText("assistant\n")
        let pfDt = prefillTokens(turnToks, pos: &pos, runLastLM: true)

        var seen = [UInt8](repeating: 0, count: V)
        var pendingUTF8: [UInt8] = []
        var nextTok = sampleNextToken(seen: seen, t: temp, p: topP, kVal: topKVal, pp: presencePenalty, greedy: useGreedy)
        print("\nQwen3-30B> ", terminator: ""); fflush(stdout)

        let tGen0 = CFAbsoluteTimeGetCurrent()
        var genN = 0
        for _ in 0..<maxTokens {
            if nextTok == IM_END || nextTok == EOS_ID || nextTok == IM_START { break }
            appendTokenBytes(nextTok, into: &pendingUTF8)
            let piece = flushValidUTF8(&pendingUTF8)
            if !piece.isEmpty { print(piece, terminator: ""); fflush(stdout) }
            seen[nextTok] = 1
            genN += 1
            if pos >= maxSeq - 4 { print("\n[Hit --ctx \(maxSeq) limit]"); break }
            _ = stepToken(tokId: nextTok, pos: pos, runLM: true)
            pos += 1
            nextTok = sampleNextToken(seen: seen, t: temp, p: topP, kVal: topKVal, pp: presencePenalty, greedy: useGreedy)
        }
        if !pendingUTF8.isEmpty { print(String(decoding: pendingUTF8, as: UTF8.self), terminator: ""); fflush(stdout) }
        let genDt = CFAbsoluteTimeGetCurrent() - tGen0
        _ = prefillTokens([IM_END] + NL_TOKS, pos: &pos, runLastLM: false)
        print(String(format: "\n[prefill %d tok in %.2fs (%.0f tok/s) | gen %d tok @ %.1f tok/s | KV %d/%d]",
                     turnToks.count, pfDt, Double(turnToks.count)/max(pfDt, 1e-6), genN, Double(genN)/max(genDt, 1e-6), pos, maxSeq))
    }
    exit(0)
}

if let prompt = userPrompt {
    var pos = 0
    if let sys = systemPrompt, !sys.isEmpty {
        _ = prefillTokens([IM_START] + encodeText("system\n" + sys) + [IM_END] + NL_TOKS, pos: &pos, runLastLM: false)
    }
    let pIds = [IM_START] + encodeText("user\n" + prompt) + [IM_END] + NL_TOKS + [IM_START] + encodeText("assistant\n")
    let pfDt = prefillTokens(pIds, pos: &pos, runLastLM: true)

    var seen = [UInt8](repeating: 0, count: V)
    var pendingUTF8: [UInt8] = []
    var nextTok = sampleNextToken(seen: seen, t: temp, p: topP, kVal: topKVal, pp: presencePenalty, greedy: useGreedy)
    let modeStr = useGreedy || temp <= 0 ? "greedy" : String(format: "T=%.1f P=%.1f K=%d PP=%.1f", temp, topP, topKVal, presencePenalty)
    print("\n[Qwen3-30B-A3B-Instruct \(is15bMoE ? "1.50 b/w MoE" : (is1CbMoE ? "1.01 b/w MoE" : "2.01 b/w")) | \(modeStr)]: ", terminator: "")
    fflush(stdout)
    let tGen0 = CFAbsoluteTimeGetCurrent()
    activeExpCntBuf.contents().assumingMemoryBound(to: UInt32.self)[0] = 0
    var genN = 0
    var history = pIds
    var specDrafted = 0, specAccepted = 0, specRounds = 0
    let specActive = (specK > 0 && useGreedy)
    while genN < maxTokens {
        if nextTok == IM_END || nextTok == EOS_ID || nextTok == IM_START { break }
        appendTokenBytes(nextTok, into: &pendingUTF8)
        let piece = flushValidUTF8(&pendingUTF8)
        if !piece.isEmpty { print(piece, terminator: ""); fflush(stdout) }
        seen[nextTok] = 1
        history.append(nextTok)
        genN += 1
        if genN >= maxTokens || pos >= maxSeq - 1 { break }

        if specActive {
            let maxD = min(specK, min(maxTokens - genN, maxSeq - 1 - pos))
            let drafts = lookupNgramDraft(history: history, maxDraft: maxD)
            if !drafts.isEmpty {
                var batch = [nextTok]
                batch.append(contentsOf: drafts)
                _ = prefillChunk(batch[0..<batch.count], startPos: pos, runLastLM: false, runAllLM: true)
                specRounds += 1
                specDrafted += drafts.count
                var acc = 0
                var chosen = argmaxLogitsRow(0)
                var hitEOS = false
                while acc < drafts.count && chosen == drafts[acc] {
                    let tok = drafts[acc]
                    specAccepted += 1
                    if tok == IM_END || tok == EOS_ID || tok == IM_START {
                        hitEOS = true
                        nextTok = tok
                        acc += 1
                        break
                    }
                    appendTokenBytes(tok, into: &pendingUTF8)
                    let pc = flushValidUTF8(&pendingUTF8)
                    if !pc.isEmpty { print(pc, terminator: ""); fflush(stdout) }
                    seen[tok] = 1
                    history.append(tok)
                    genN += 1
                    acc += 1
                    if genN >= maxTokens { break }
                    chosen = argmaxLogitsRow(acc)
                }
                pos += 1 + acc
                if hitEOS { break }
                nextTok = chosen
                continue
            }
        }
        _ = stepToken(tokId: nextTok, pos: pos, runLM: true)
        pos += 1
        nextTok = sampleNextToken(seen: seen, t: temp, p: topP, kVal: topKVal, pp: presencePenalty, greedy: useGreedy)
    }
    if !pendingUTF8.isEmpty { print(String(decoding: pendingUTF8, as: UTF8.self), terminator: ""); fflush(stdout) }
    let dt = CFAbsoluteTimeGetCurrent() - tGen0
    if specActive && specRounds > 0 {
        let accPct = 100.0 * Double(specAccepted) / Double(max(specDrafted, 1))
        print(String(format: "\n\n[Prefill %d tok in %.2fs (%.0f tok/s) | Generated %d tokens in %.2fs = %.1f tok/s | Spec(K=%d): %d/%d accepted (%.1f%%) in %d rounds]",
                     pIds.count, pfDt, Double(pIds.count)/max(pfDt, 1e-6), genN, dt, Double(genN) / max(dt, 1e-6), specK, specAccepted, specDrafted, accPct, specRounds))
    } else {
        let avgK = Double(activeExpCntBuf.contents().assumingMemoryBound(to: UInt32.self)[0]) / Double(max(genN * nL, 1))
        print(String(format: "\n\n[Prefill %d tok in %.2fs (%.0f tok/s) | Generated %d tokens in %.2fs = %.1f tok/s | avgK=%.2f/%d]",
                     pIds.count, pfDt, Double(pIds.count)/max(pfDt, 1e-6), genN, dt, Double(genN) / max(dt, 1e-6), avgK, topK))
    }
    exit(0)
}

// Default: PyTorch Parity Check + 128-token Decode Benchmark
let refTokPtr = basePtr.advanced(by: offRef).assumingMemoryBound(to: UInt32.self)
let refLogPtr = basePtr.advanced(by: offRef + 16).assumingMemoryBound(to: Float.self)
var refToks: [Int] = []
for i in 0..<nRef { refToks.append(Int(refTokPtr[i])) }
for (p, t) in refToks.enumerated() { _ = stepToken(tokId: t, pos: p, runLM: p == refToks.count - 1) }

let gotArr = Array(UnsafeBufferPointer(start: logitsBuf.contents().assumingMemoryBound(to: Float.self), count: V))
let refArr = Array(UnsafeBufferPointer(start: refLogPtr, count: V))
let parRef = compareLogits(gotArr, refArr)
print(String(format: "Parity: Cosine %.6f | MeanErr %.5f | MaxErr %.5f | Top-1 %@ | Top-5 %d/5",
             parRef.cos, parRef.meanErr, parRef.maxErr, parRef.top1 ? "PASS" : "DIFF", parRef.top5))

activeExpCntBuf.contents().assumingMemoryBound(to: UInt32.self)[0] = 0
var wFull = 0.0, gFull = 0.0, wBlk = 0.0, gBlk = 0.0
for s in 0..<benchTokens {
    let r1 = stepToken(tokId: (s * 97 + 13) % 50000, pos: s, runLM: true)
    wFull += r1.wallMs; gFull += r1.gpuMs
}
for s in 0..<benchTokens {
    let r2 = stepToken(tokId: (s * 97 + 13) % 50000, pos: s, runLM: false)
    wBlk += r2.wallMs; gBlk += r2.gpuMs
}
wFull /= Double(benchTokens); gFull /= Double(benchTokens)
wBlk /= Double(benchTokens);  gBlk /= Double(benchTokens)
let actLinMB = Double(nL) * Double((d/32)*qOut*8 + 2*(d/32)*kvOut*8 + (qOut/32)*d*8 + 3*topK*gExpStrideU2*8) / 1e6
let lmMs = max(gFull - gBlk, 0.01)
let lmMB = Double(V * (lmInt4 ? (d / 2) : d) + V * (d / 32) * 2) / 1e6
let avgKB = Double(activeExpCntBuf.contents().assumingMemoryBound(to: UInt32.self)[0]) / Double(2 * benchTokens * nL)
print(String(format: "\nFull 30.5B Decode (48L + lm_head)      : Wall %5.2f ms/tok (%5.1f tok/s) | GPU %5.2f ms/tok (%5.1f tok/s) | avgK=%.2f/%d",
             wFull, 1000/wFull, gFull, 1000/gFull, avgKB, topK))
print(String(format: "Blocks Only (48L Shared-LUT MoE)       : Wall %5.2f ms/tok (%5.1f tok/s) | GPU %5.2f ms/tok (%5.1f tok/s) | %.1f GB/s",
             wBlk, 1000/wBlk, gBlk, 1000/gBlk, actLinMB / gBlk))
print(String(format: "%@ lm_head (151936 vocab, %.1f MB) : GPU  %5.2f ms/tok (%.1f GB/s)", lmInt4 ? "INT4" : "INT8",
             lmMB, lmMs, lmMB / lmMs))
