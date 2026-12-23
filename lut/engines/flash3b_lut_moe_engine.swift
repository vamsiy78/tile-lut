import Foundation
import Metal

let metalSrc = #"""
#include <metal_stdlib>
using namespace metal;

struct EmbP    { uint tok_id; uint d; uint pad0; uint pad1; };
struct NormP   { uint d; float eps; uint pad0; uint pad1; };
struct BuildP  { uint in_f; uint nc; uint pad0; uint pad1; };
struct MvP     { uint out_f; uint nc4; uint split_k; uint pad; };
struct QkvP    { uint q_out; uint kv_out; uint nc4; uint split_k; };
struct RedP    { uint out_f; uint split_k; uint add_res; uint pad; };
struct QkP     { uint n_heads; uint n_kv; uint hd; uint pos; float rope_theta; float eps; uint kv_layer_off; uint kv_max_seq; };
struct AttnP   { uint n_heads; uint n_kv; uint hd; uint seq_len; uint kv_layer_off; uint kv_max_seq; float scale; uint pad; };
struct RoutP   { uint n_exp; uint d; uint top_k; uint norm_topk; };
struct MoeGUP  { uint inter; uint nc4; uint exp_stride_u2; uint pad; };
struct MoeDnP  { uint out_f; uint nc4; uint exp_stride_u2; uint pad; };
struct LmP     { uint vocab; uint d; uint pad0; uint pad1; };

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
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant NormP& p     [[buffer(3)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_sum[8];
    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256) { float v = x[i]; ss += v * v; }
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
    for (uint i = tid; i < p.d; i += 256) y[i] = x[i] * inv * w[i];
}

kernel void build_lut(
    device const float* x   [[buffer(0)]],
    device const half*  ix  [[buffer(1)]],
    device const half*  cb  [[buffer(2)]],
    device half*        lut [[buffer(3)]],
    constant BuildP& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup float xs[8];
    uint c = tgid.x, cb_i = tgid.y;
    if (tid < 8) { uint i = c * 8 + tid; xs[tid] = x[i] * float(ix[i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half* cent = cb + (cb_i * 256 + tid) * 8;
    float d = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) d += xs[i] * float(cent[i]);
    lut[c * 512 + cb_i * 256 + tid] = half(d);
}

kernel void build_lut_3(
    device const float* x    [[buffer(0)]],
    device const half*  ix0  [[buffer(1)]], device const half* cb0 [[buffer(2)]], device half* lut0 [[buffer(3)]],
    device const half*  ix1  [[buffer(4)]], device const half* cb1 [[buffer(5)]], device half* lut1 [[buffer(6)]],
    device const half*  ix2  [[buffer(7)]], device const half* cb2 [[buffer(8)]], device half* lut2 [[buffer(9)]],
    constant BuildP& p       [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup float xs[8];
    uint c = tgid.x, cb_i = tgid.y, which = tgid.z;
    device const half* ix  = (which == 0) ? ix0  : ((which == 1) ? ix1  : ix2);
    device const half* cb  = (which == 0) ? cb0  : ((which == 1) ? cb1  : cb2);
    device half*       lut = (which == 0) ? lut0 : ((which == 1) ? lut1 : lut2);
    if (tid < 8) { uint i = c * 8 + tid; xs[tid] = x[i] * float(ix[i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half* cent = cb + (cb_i * 256 + tid) * 8;
    float d = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) d += xs[i] * float(cent[i]);
    lut[c * 512 + cb_i * 256 + tid] = half(d);
}

kernel void build_lut_2(
    device const float* x    [[buffer(0)]],
    device const half*  ix0  [[buffer(1)]], device const half* cb0 [[buffer(2)]], device half* lut0 [[buffer(3)]],
    device const half*  ix1  [[buffer(4)]], device const half* cb1 [[buffer(5)]], device half* lut1 [[buffer(6)]],
    constant BuildP& p       [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup float xs[8];
    uint c = tgid.x, cb_i = tgid.y, which = tgid.z;
    device const half* ix  = (which == 0) ? ix0  : ix1;
    device const half* cb  = (which == 0) ? cb0  : cb1;
    device half*       lut = (which == 0) ? lut0 : lut1;
    if (tid < 8) { uint i = c * 8 + tid; xs[tid] = x[i] * float(ix[i]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half* cent = cb + (cb_i * 256 + tid) * 8;
    float d = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) d += xs[i] * float(cent[i]);
    lut[c * 512 + cb_i * 256 + tid] = half(d);
}

kernel void build_lut_moe_down(
    device const float* x8   [[buffer(0)]],
    device const half*  ix   [[buffer(1)]],
    device const half*  cb   [[buffer(2)]],
    device const uint*  eids [[buffer(3)]],
    device half*        lut8 [[buffer(4)]],
    constant BuildP& p       [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup float xs[8];
    uint c = tgid.x, cb_i = tgid.y, slot = tgid.z;
    uint eid = eids[slot];
    if (tid < 8) {
        uint i = c * 8 + tid;
        xs[tid] = x8[slot * p.in_f + i] * float(ix[eid * p.in_f + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half* cent = cb + (uint64_t(eid) * 512 + cb_i * 256 + tid) * 8;
    float d = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) d += xs[i] * float(cent[i]);
    lut8[(slot * p.nc + c) * 512 + cb_i * 256 + tid] = half(d);
}

kernel void mv_qkv_fused(
    device const uint2* q_c  [[buffer(0)]], device const half* q_lut [[buffer(1)]], device const half* q_ao [[buffer(2)]], device float* q_out [[buffer(3)]],
    device const uint2* k_c  [[buffer(4)]], device const half* k_lut [[buffer(5)]], device const half* k_ao [[buffer(6)]], device float* k_out [[buffer(7)]],
    device const uint2* v_c  [[buffer(8)]], device const half* v_lut [[buffer(9)]], device const half* v_ao [[buffer(10)]], device float* v_out [[buffer(11)]],
    constant QkvP& p         [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    uint row = tgid * 64 + tid;
    uint tot_q = p.q_out, tot_qk = tot_q + p.kv_out;
    device const uint2* codes4;
    device const half*  lut;
    device const half*  ao;
    device float*       out;
    uint r, out_f;
    if (row < tot_q) {
        r = row; out_f = p.q_out; codes4 = q_c; lut = q_lut; ao = q_ao; out = q_out;
    } else if (row < tot_qk) {
        r = row - tot_q; out_f = p.kv_out; codes4 = k_c; lut = k_lut; ao = k_ao; out = k_out;
    } else if (row < tot_qk + p.kv_out) {
        r = row - tot_qk; out_f = p.kv_out; codes4 = v_c; lut = v_lut; ao = v_ao; out = v_out;
    } else {
        return;
    }
    float acc = 0.0f;
    for (uint g = 0; g < p.nc4; ++g) {
        uint2 pk = codes4[uint64_t(g) * out_f + r];
        device const half* l = lut + g * 2048;
        acc += (float(l[       pk.x        & 0xFFu]) + float(l[256  + ((pk.x >>  8) & 0xFFu)]))
             + (float(l[512  + ((pk.x >> 16) & 0xFFu)]) + float(l[768  + ((pk.x >> 24) & 0xFFu)]))
             + (float(l[1024 + ( pk.y        & 0xFFu)]) + float(l[1280 + ((pk.y >>  8) & 0xFFu)]))
             + (float(l[1536 + ((pk.y >> 16) & 0xFFu)]) + float(l[1792 + ((pk.y >> 24) & 0xFFu)]));
    }
    out[r] = acc * float(ao[r]);
}

kernel void mv_l1_sk(
    device const uint2* codes4 [[buffer(0)]],
    device const half*  lut    [[buffer(1)]],
    device float*       parts  [[buffer(2)]],
    constant MvP& p            [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint r = tgid.x * 128 + tid;
    if (r >= p.out_f) return;
    uint gc = (p.nc4 + p.split_k - 1) / p.split_k;
    uint gs = tgid.y * gc, ge = min(gs + gc, p.nc4);
    float acc = 0.0f;
    for (uint g = gs; g < ge; ++g) {
        uint2 pk = codes4[uint64_t(g) * p.out_f + r];
        device const half* l = lut + g * 2048;
        acc += (float(l[       pk.x        & 0xFFu]) + float(l[256  + ((pk.x >>  8) & 0xFFu)]))
             + (float(l[512  + ((pk.x >> 16) & 0xFFu)]) + float(l[768  + ((pk.x >> 24) & 0xFFu)]))
             + (float(l[1024 + ( pk.y        & 0xFFu)]) + float(l[1280 + ((pk.y >>  8) & 0xFFu)]))
             + (float(l[1536 + ((pk.y >> 16) & 0xFFu)]) + float(l[1792 + ((pk.y >> 24) & 0xFFu)]));
    }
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

kernel void moe_router_logits(
    device const float4* x4     [[buffer(0)]],
    device const half4*  rw4    [[buffer(1)]],
    device float*        logits [[buffer(2)]],
    constant RoutP& p           [[buffer(3)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint e = tgid * 8 + sg_id;
    if (e >= p.n_exp) return;
    uint d4 = p.d >> 2;
    device const half4* row = rw4 + uint64_t(e) * d4;
    float s = 0.0f;
    for (uint j = lane; j < d4; j += 32) s += dot(x4[j], float4(row[j]));
    float tot = simd_sum(s);
    if (lane == 0) logits[e] = tot;
}

kernel void moe_router_select(
    device const float* logits [[buffer(0)]],
    device uint*        eids   [[buffer(1)]],
    device float*       ewts   [[buffer(2)]],
    constant RoutP& p          [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float probs[128];
    if (tid < p.n_exp) probs[tid] = logits[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = -1e30f;
        for (uint e = 0; e < p.n_exp; ++e) mx = max(mx, probs[e]);
        float sum_e = 0.0f;
        for (uint e = 0; e < p.n_exp; ++e) { float v = exp(probs[e] - mx); probs[e] = v; sum_e += v; }
        float inv_s = 1.0f / max(sum_e, 1e-12f);
        for (uint e = 0; e < p.n_exp; ++e) probs[e] *= inv_s;
        float top_sum = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            uint best_e = 0; float best_v = -1.0f;
            for (uint e = 0; e < p.n_exp; ++e) { if (probs[e] > best_v) { best_v = probs[e]; best_e = e; } }
            eids[k] = best_e; ewts[k] = best_v; top_sum += best_v; probs[best_e] = -2.0f;
        }
        if (p.norm_topk != 0 && top_sum > 1e-12f) {
            float inv_t = 1.0f / top_sum;
            for (uint k = 0; k < p.top_k; ++k) ewts[k] *= inv_t;
        }
    }
}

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
    uint r = tgid.x * 64 + tid;
    if (r >= p.inter) return;
    uint slot = tgid.y;
    uint eid = eids[slot];
    device const uint2* gc = g_codes + uint64_t(eid) * p.exp_stride_u2;
    device const uint2* uc = u_codes + uint64_t(eid) * p.exp_stride_u2;
    float ga = 0.0f, ua = 0.0f;
    for (uint g = 0; g < p.nc4; ++g) {
        uint64_t off = uint64_t(g) * p.inter + r;
        uint2 pg = gc[off], pu = uc[off];
        device const half* lg = g_lut + g * 2048;
        device const half* lu = u_lut + g * 2048;
        ga += (float(lg[       pg.x        & 0xFFu]) + float(lg[256  + ((pg.x >>  8) & 0xFFu)]))
            + (float(lg[512  + ((pg.x >> 16) & 0xFFu)]) + float(lg[768  + ((pg.x >> 24) & 0xFFu)]))
            + (float(lg[1024 + ( pg.y        & 0xFFu)]) + float(lg[1280 + ((pg.y >>  8) & 0xFFu)]))
            + (float(lg[1536 + ((pg.y >> 16) & 0xFFu)]) + float(lg[1792 + ((pg.y >> 24) & 0xFFu)]));
        ua += (float(lu[       pu.x        & 0xFFu]) + float(lu[256  + ((pu.x >>  8) & 0xFFu)]))
            + (float(lu[512  + ((pu.x >> 16) & 0xFFu)]) + float(lu[768  + ((pu.x >> 24) & 0xFFu)]))
            + (float(lu[1024 + ( pu.y        & 0xFFu)]) + float(lu[1280 + ((pu.y >>  8) & 0xFFu)]))
            + (float(lu[1536 + ((pu.y >> 16) & 0xFFu)]) + float(lu[1792 + ((pu.y >> 24) & 0xFFu)]));
    }
    ga *= float(g_ao[eid * p.inter + r]);
    ua *= float(u_ao[eid * p.inter + r]);
    h_mid[slot * p.inter + r] = (ga / (1.0f + exp(-ga))) * ua;
}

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
    uint r = tgid.x * 128 + tid;
    if (r >= p.out_f) return;
    uint slot = tgid.y;
    uint eid = eids[slot];
    device const uint2* dc = d_codes + uint64_t(eid) * p.exp_stride_u2;
    device const half*  dl = d_lut8 + slot * (p.nc4 * 2048);
    float acc = 0.0f;
    for (uint g = 0; g < p.nc4; ++g) {
        uint2 pk = dc[uint64_t(g) * p.out_f + r];
        device const half* l = dl + g * 2048;
        acc += (float(l[       pk.x        & 0xFFu]) + float(l[256  + ((pk.x >>  8) & 0xFFu)]))
             + (float(l[512  + ((pk.x >> 16) & 0xFFu)]) + float(l[768  + ((pk.x >> 24) & 0xFFu)]))
             + (float(l[1024 + ( pk.y        & 0xFFu)]) + float(l[1280 + ((pk.y >>  8) & 0xFFu)]))
             + (float(l[1536 + ((pk.y >> 16) & 0xFFu)]) + float(l[1792 + ((pk.y >> 24) & 0xFFu)]));
    }
    parts8[slot * p.out_f + r] = acc * float(d_ao[eid * p.out_f + r]) * ewts[slot];
}

kernel void moe_sum8_residual(
    device const float* parts8 [[buffer(0)]],
    device float*       hidden [[buffer(1)]],
    constant RedP& p           [[buffer(2)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= p.out_f) return;
    float s = 0.0f;
    #pragma unroll
    for (uint e = 0; e < 8; ++e) s += parts8[e * p.out_f + r];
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
"""#

struct EmbP   { var tokId: UInt32; var d: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct NormP  { var d: UInt32; var eps: Float; var pad0: UInt32; var pad1: UInt32 }
struct BuildP { var inF: UInt32; var nc: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct MvP    { var outF: UInt32; var nc4: UInt32; var splitK: UInt32; var pad: UInt32 }
struct QkvP   { var qOut: UInt32; var kvOut: UInt32; var nc4: UInt32; var splitK: UInt32 }
struct RedP   { var outF: UInt32; var splitK: UInt32; var addRes: UInt32; var pad: UInt32 }
struct QkP    { var nHeads: UInt32; var nKv: UInt32; var hd: UInt32; var pos: UInt32; var ropeTheta: Float; var eps: Float; var kvLayerOff: UInt32; var kvMaxSeq: UInt32 }
struct AttnP  { var nHeads: UInt32; var nKv: UInt32; var hd: UInt32; var seqLen: UInt32; var kvLayerOff: UInt32; var kvMaxSeq: UInt32; var scale: Float; var pad: UInt32 }
struct RoutP  { var nExp: UInt32; var d: UInt32; var topK: UInt32; var normTopk: UInt32 }
struct MoeGUP { var inter: UInt32; var nc4: UInt32; var expStrideU2: UInt32; var pad: UInt32 }
struct MoeDnP { var outF: UInt32; var nc4: UInt32; var expStrideU2: UInt32; var pad: UInt32 }
struct LmP    { var vocab: UInt32; var d: UInt32; var pad0: UInt32; var pad1: UInt32 }

@inline(__always) func align64(_ x: Int) -> Int { ((x + 63) / 64) * 64 }
@inline(__always) func align16K(_ x: Int) -> Int { ((x + 16383) / 16384) * 16384 }

let args = CommandLine.arguments
if args.count < 2 {
    print("""
    Usage: flash3b_lut_moe_engine <model.f3bm> [options]
      --chat                    Interactive multi-turn ChatML REPL (/clear, /stats, /quit)
      --prompt "..."            Single-turn prompt
      --system "..."            Optional system prompt (used in --chat and --prompt)
      --max_tokens 512          Max tokens generated per turn (default: 512 in --chat, 256 in --prompt)
      --ctx 4096                KV cache capacity: 1024..16384 (default: 4096 = 393 MB, 8192 = 786 MB)
      --temp 0.7                Sampling temperature (Qwen3-Instruct-2507 default: 0.7; 0 = greedy)
      --top_p 0.8               Nucleus Top-P (default: 0.8)
      --top_k 20                Top-K (default: 20)
      --presence_penalty 1.0    Presence penalty for generated tokens (default: 1.0)
      --greedy                  Force deterministic argmax decoding
      --bench_tokens 128        Benchmark decode tokens when neither --chat nor --prompt is passed
      --eval_stdin              Machine mode for eval_30b_moe_metal.py
    """)
    exit(1)
}

let modelPath = args[1]
var userPrompt: String? = nil
var systemPrompt: String? = nil
var chatMode = false
var maxTokens = -1
var benchTokens = 128
var maxSeq = 4096
var temp: Float = 0.7
var topP: Float = 0.8
var topKVal: Int = 20
var presencePenalty: Float = 1.0
var useGreedy = false
var evalStdin = false

var iArg = 2
while iArg < args.count {
    let flag = args[iArg]
    if flag == "--prompt" && iArg + 1 < args.count { userPrompt = args[iArg + 1]; iArg += 2 }
    else if flag == "--system" && iArg + 1 < args.count { systemPrompt = args[iArg + 1]; iArg += 2 }
    else if flag == "--chat" { chatMode = true; iArg += 1 }
    else if flag == "--max_tokens" && iArg + 1 < args.count { maxTokens = Int(args[iArg + 1]) ?? 512; iArg += 2 }
    else if flag == "--ctx" && iArg + 1 < args.count { maxSeq = max(256, min(32768, Int(args[iArg + 1]) ?? 4096)); iArg += 2 }
    else if flag == "--temp" && iArg + 1 < args.count { temp = Float(args[iArg + 1]) ?? 0.7; iArg += 2 }
    else if flag == "--top_p" && iArg + 1 < args.count { topP = Float(args[iArg + 1]) ?? 0.8; iArg += 2 }
    else if flag == "--top_k" && iArg + 1 < args.count { topKVal = max(1, Int(args[iArg + 1]) ?? 20); iArg += 2 }
    else if flag == "--presence_penalty" && iArg + 1 < args.count { presencePenalty = Float(args[iArg + 1]) ?? 1.0; iArg += 2 }
    else if flag == "--greedy" { useGreedy = true; iArg += 1 }
    else if flag == "--bench_tokens" && iArg + 1 < args.count { benchTokens = Int(args[iArg + 1]) ?? 128; iArg += 2 }
    else if flag == "--eval_stdin" { evalStdin = true; iArg += 1 }
    else { iArg += 1 }
}
if maxTokens < 0 { maxTokens = chatMode ? 512 : 256 }
if evalStdin && maxSeq > 2048 { maxSeq = 2048 } // keep eval harness KV compact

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
let nL = Int(u32Ptr[1]), d = Int(u32Ptr[2]), qOut = Int(u32Ptr[3]), kvOut = Int(u32Ptr[4])
let nHeads = Int(u32Ptr[5]), nKv = Int(u32Ptr[6]), hd = Int(u32Ptr[7])
let nExp = Int(u32Ptr[8]), topK = Int(u32Ptr[9]), inter = Int(u32Ptr[10]), V = Int(u32Ptr[11])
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
let oGCodes = nextOff(nExp*gExpStrideU2*8), oGCb = nextOff(2*256*8*2), oGIx = nextOff(d*2), oGAo = nextOff(nExp*inter*2)
let oUCodes = nextOff(nExp*gExpStrideU2*8), oUCb = nextOff(2*256*8*2), oUIx = nextOff(d*2), oUAo = nextOff(nExp*inter*2)
let oDnCodes = nextOff(nExp*dExpStrideU2*8), oDnCb = nextOff(nExp*2*256*8*2), oDnIx = nextOff(nExp*inter*2), oDnAo = nextOff(nExp*d*2)

guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
func mkP(_ n: String) throws -> MTLComputePipelineState { try dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }

let pEmb = try mkP("embed_int8"), pNorm = try mkP("rms_norm")
let pBuild = try mkP("build_lut"), pBuild3 = try mkP("build_lut_3"), pBuild2 = try mkP("build_lut_2"), pBuildDn = try mkP("build_lut_moe_down")
let pQkv = try mkP("mv_qkv_fused"), pMv = try mkP("mv_l1_sk"), pRed = try mkP("reduce_sk")
let pQk = try mkP("qknorm_rope_kv"), pAttn = try mkP("gqa_attn_simd")
let pRoutLog = try mkP("moe_router_logits"), pRoutSel = try mkP("moe_router_select")
let pMoeGU = try mkP("moe_gate_up_swiglu_fused"), pMoeDn = try mkP("moe_down_l1"), pSum8 = try mkP("moe_sum8_residual")
let pLM = try mkP("lm_head_int8")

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
let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0

let kvBytesTotal = 2 * nL * maxSeq * kvOut * 2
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
let partsBuf  = dev.makeBuffer(length: 8 * qOut * 4, options: .storageModeShared)!
let routLogBuf = dev.makeBuffer(length: nExp * 4, options: .storageModeShared)!
let eidsBuf   = dev.makeBuffer(length: topK * 4, options: .storageModeShared)!
let ewtsBuf   = dev.makeBuffer(length: topK * 4, options: .storageModeShared)!
let hMidBuf   = dev.makeBuffer(length: topK * inter * 4, options: .storageModeShared)!
let dnPartsBuf = dev.makeBuffer(length: topK * d * 4, options: .storageModeShared)!
let logitsBuf = dev.makeBuffer(length: V * 4, options: .storageModeShared)!
let kCache    = dev.makeBuffer(length: nL * maxSeq * kvOut * 2, options: .storageModeShared)!
let vCache    = dev.makeBuffer(length: nL * maxSeq * kvOut * 2, options: .storageModeShared)!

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
    var routP = RoutP(nExp: UInt32(nExp), d: UInt32(d), topK: UInt32(topK), normTopk: UInt32(normTopk))
    var gup = MoeGUP(inter: UInt32(inter), nc4: UInt32(d/32), expStrideU2: UInt32(gExpStrideU2), pad: 0)
    var dnp = MoeDnP(outF: UInt32(d), nc4: UInt32(inter/32), expStrideU2: UInt32(dExpStrideU2), pad: 0)
    var rpSum = RedP(outF: UInt32(d), splitK: 8, addRes: 1, pad: 0)
    let qkvTGs = (qOut + 2 * kvOut + 63) / 64

    for l in 0..<nL {
        let lb = layerBufs[l]
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(hiddenBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oInNorm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pBuild3)
        enc.setBuffer(normBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oQIx, index: 1); enc.setBuffer(lb, offset: oQCb, index: 2); enc.setBuffer(lutA, offset: 0, index: 3)
        enc.setBuffer(lb, offset: oKIx, index: 4); enc.setBuffer(lb, offset: oKCb, index: 5); enc.setBuffer(lutB, offset: 0, index: 6)
        enc.setBuffer(lb, offset: oVIx, index: 7); enc.setBuffer(lb, offset: oVCb, index: 8); enc.setBuffer(lutC, offset: 0, index: 9)
        enc.setBytes(&bpD, length: MemoryLayout<BuildP>.stride, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: d/8, height: 2, depth: 3), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pQkv)
        enc.setBuffer(lb, offset: oQCodes, index: 0); enc.setBuffer(lutA, offset: 0, index: 1); enc.setBuffer(lb, offset: oQAo, index: 2); enc.setBuffer(qBuf, offset: 0, index: 3)
        enc.setBuffer(lb, offset: oKCodes, index: 4); enc.setBuffer(lutB, offset: 0, index: 5); enc.setBuffer(lb, offset: oKAo, index: 6); enc.setBuffer(kBuf, offset: 0, index: 7)
        enc.setBuffer(lb, offset: oVCodes, index: 8); enc.setBuffer(lutC, offset: 0, index: 9); enc.setBuffer(lb, offset: oVAo, index: 10); enc.setBuffer(vBuf, offset: 0, index: 11)
        enc.setBytes(&qkvp, length: MemoryLayout<QkvP>.stride, index: 12)
        enc.dispatchThreadgroups(MTLSize(width: qkvTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        var qkp = QkP(nHeads: UInt32(nHeads), nKv: UInt32(nKv), hd: UInt32(hd), pos: UInt32(pos),
                      ropeTheta: ropeTheta, eps: rmsEps, kvLayerOff: UInt32(l * maxSeq), kvMaxSeq: UInt32(maxSeq))
        enc.setComputePipelineState(pQk)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(lb, offset: oQNorm, index: 3)
        enc.setBuffer(lb, offset: oKNorm, index: 4); enc.setBuffer(kCache, offset: 0, index: 5)
        enc.setBuffer(vCache, offset: 0, index: 6); enc.setBytes(&qkp, length: MemoryLayout<QkP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: nHeads + nKv, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))

        var ap = AttnP(nHeads: UInt32(nHeads), nKv: UInt32(nKv), hd: UInt32(hd), seqLen: UInt32(pos + 1),
                       kvLayerOff: UInt32(l * maxSeq), kvMaxSeq: UInt32(maxSeq), scale: 1.0 / sqrt(Float(hd)), pad: 0)
        enc.setComputePipelineState(pAttn)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kCache, offset: 0, index: 1)
        enc.setBuffer(vCache, offset: 0, index: 2); enc.setBuffer(attnOutBuf, offset: 0, index: 3)
        enc.setBytes(&ap, length: MemoryLayout<AttnP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        enc.setComputePipelineState(pBuild)
        enc.setBuffer(attnOutBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oOIx, index: 1)
        enc.setBuffer(lb, offset: oOCb, index: 2); enc.setBuffer(lutA, offset: 0, index: 3)
        enc.setBytes(&bpQ, length: MemoryLayout<BuildP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: qOut/8, height: 2, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(pMv)
        enc.setBuffer(lb, offset: oOCodes, index: 0); enc.setBuffer(lutA, offset: 0, index: 1)
        enc.setBuffer(partsBuf, offset: 0, index: 2); enc.setBytes(&mpO, length: MemoryLayout<MvP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (d+127)/128, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(pRed)
        enc.setBuffer(partsBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oOAo, index: 1)
        enc.setBuffer(hiddenBuf, offset: 0, index: 2); enc.setBytes(&rpO, length: MemoryLayout<RedP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (d+255)/256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pNorm)
        enc.setBuffer(hiddenBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oPostNorm, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pRoutLog)
        enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oRouter, index: 1)
        enc.setBuffer(routLogBuf, offset: 0, index: 2); enc.setBytes(&routP, length: MemoryLayout<RoutP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (nExp + 7)/8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pRoutSel)
        enc.setBuffer(routLogBuf, offset: 0, index: 0); enc.setBuffer(eidsBuf, offset: 0, index: 1)
        enc.setBuffer(ewtsBuf, offset: 0, index: 2); enc.setBytes(&routP, length: MemoryLayout<RoutP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pBuild2)
        enc.setBuffer(normBuf, offset: 0, index: 0)
        enc.setBuffer(lb, offset: oGIx, index: 1); enc.setBuffer(lb, offset: oGCb, index: 2); enc.setBuffer(lutA, offset: 0, index: 3)
        enc.setBuffer(lb, offset: oUIx, index: 4); enc.setBuffer(lb, offset: oUCb, index: 5); enc.setBuffer(lutB, offset: 0, index: 6)
        enc.setBytes(&bpD, length: MemoryLayout<BuildP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: d/8, height: 2, depth: 2), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pMoeGU)
        enc.setBuffer(lb, offset: oGCodes, index: 0); enc.setBuffer(lb, offset: oUCodes, index: 1)
        enc.setBuffer(lutA, offset: 0, index: 2); enc.setBuffer(lutB, offset: 0, index: 3)
        enc.setBuffer(lb, offset: oGAo, index: 4); enc.setBuffer(lb, offset: oUAo, index: 5)
        enc.setBuffer(eidsBuf, offset: 0, index: 6); enc.setBuffer(hMidBuf, offset: 0, index: 7)
        enc.setBytes(&gup, length: MemoryLayout<MoeGUP>.stride, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: (inter+63)/64, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        enc.setComputePipelineState(pBuildDn)
        enc.setBuffer(hMidBuf, offset: 0, index: 0); enc.setBuffer(lb, offset: oDnIx, index: 1)
        enc.setBuffer(lb, offset: oDnCb, index: 2); enc.setBuffer(eidsBuf, offset: 0, index: 3)
        enc.setBuffer(lutDn8, offset: 0, index: 4); enc.setBytes(&bpDn, length: MemoryLayout<BuildP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: inter/8, height: 2, depth: topK), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pMoeDn)
        enc.setBuffer(lb, offset: oDnCodes, index: 0); enc.setBuffer(lutDn8, offset: 0, index: 1)
        enc.setBuffer(lb, offset: oDnAo, index: 2); enc.setBuffer(eidsBuf, offset: 0, index: 3)
        enc.setBuffer(ewtsBuf, offset: 0, index: 4); enc.setBuffer(dnPartsBuf, offset: 0, index: 5)
        enc.setBytes(&dnp, length: MemoryLayout<MoeDnP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (d+127)/128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pSum8)
        enc.setBuffer(dnPartsBuf, offset: 0, index: 0); enc.setBuffer(hiddenBuf, offset: 0, index: 1)
        enc.setBytes(&rpSum, length: MemoryLayout<RedP>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (d+255)/256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    if runLM {
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(hiddenBuf, offset: 0, index: 0); enc.setBuffer(fnormBuf, offset: 0, index: 1)
        enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var lp = LmP(vocab: UInt32(V), d: UInt32(d), pad0: 0, pad1: 0)
        enc.setComputePipelineState(pLM)
        enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(lmQBuf, offset: 0, index: 1)
        enc.setBuffer(lmScBuf, offset: 0, index: 2); enc.setBuffer(logitsBuf, offset: 0, index: 3)
        enc.setBytes(&lp, length: MemoryLayout<LmP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (V+7)/8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return ((CFAbsoluteTimeGetCurrent() - t0) * 1000.0, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0)
}

func argmaxLogits() -> Int {
    let p = logitsBuf.contents().assumingMemoryBound(to: Float.self)
    var bestI = 0, bestV = p[0]
    for i in 1..<V { if p[i] > bestV { bestV = p[i]; bestI = i } }
    return bestI
}

// Qwen3-Instruct-2507 Sampler: Presence Penalty + Top-K + Temperature + Top-P
func sampleNextToken(seen: [UInt8]) -> Int {
    if useGreedy || temp <= 0.0 { return argmaxLogits() }
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self)
    let k = max(1, min(topKVal, 256))
    var topIds = [Int](repeating: 0, count: k)
    var topVals = [Float](repeating: -Float.infinity, count: k)
    var minPos = 0
    var minVal = -Float.infinity
    let usePP = presencePenalty > 0.0

    for i in 0..<V {
        var v = lp[i]
        if usePP && seen[i] != 0 { v -= presencePenalty }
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
        let p = exp(Double((pairs[j].val - maxL) / temp))
        probs[j] = p
        sumP += p
    }
    guard sumP > 0.0 else { return pairs[0].id }

    var cum = 0.0
    var keep = k
    for j in 0..<k {
        probs[j] /= sumP
        cum += probs[j]
        if cum >= Double(topP) { keep = j + 1; break }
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
func encodeGreedy(_ text: String) -> [Int] {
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

let IM_START = 151644
let IM_END   = 151645
let EOS_ID   = 151643
let NL_TOKS  = encodeGreedy("\n")

func prefillTokens(_ toks: [Int], pos: inout Int, runLastLM: Bool) -> Double {
    let t0 = CFAbsoluteTimeGetCurrent()
    for (idx, t) in toks.enumerated() {
        if pos >= maxSeq - 2 { break }
        _ = stepToken(tokId: t, pos: pos, runLM: runLastLM && (idx == toks.count - 1))
        pos += 1
    }
    return CFAbsoluteTimeGetCurrent() - t0
}

// Machine-readable eval mode (100% compatible with eval_30b_moe_metal.py)
if evalStdin {
    print("READY"); fflush(stdout)
    let lp = logitsBuf.contents().assumingMemoryBound(to: Float.self)
    while let line = readLine() {
        let parts = line.split(separator: "|")
        if parts.count != 2 { continue }
        let pToks = parts[0].split(separator: " ").compactMap { Int($0) }
        let cToks = parts[1].split(separator: " ").compactMap { Int($0) }
        if pToks.isEmpty || cToks.isEmpty { continue }
        let nUse = min(pToks.count, maxSeq)
        let startIdx = pToks.count - nUse
        for i in 0..<nUse {
            _ = stepToken(tokId: pToks[startIdx + i], pos: i, runLM: i == nUse - 1)
        }
        let scores = cToks.map { String(format: "%.6f", lp[$0]) }.joined(separator: " ")
        print("\(scores) \(argmaxLogits())")
        fflush(stdout)
    }
    exit(0)
}

print("============================================================================================")
print("Flash3b-LUT MoE Engine v3 (Multi-Turn Chat + Configurable KV + Qwen3 Sampler) | GPU: \(dev.name)")
print(String(format: "Model: %dL d=%d H=%d/%d hd=%d E=%d(top-%d) inter=%d V=%d | File: %.2f GB | KV: %d tok (%.0f MB) | Load: %.0f ms",
             nL, d, nHeads, nKv, hd, nExp, topK, inter, V, Double(fileSize)/1e9, maxSeq, Double(kvBytesTotal)/1e6, loadMs))
print("============================================================================================")

// Interactive Multi-Turn ChatML REPL (--chat)
if chatMode {
    let modeStr = useGreedy || temp <= 0 ? "greedy" : String(format: "temp=%.2f top_p=%.2f top_k=%d pp=%.2f", temp, topP, topKVal, presencePenalty)
    print("Interactive Chat READY [\(modeStr) | max_tokens=\(maxTokens)] — commands: /clear, /stats, /quit\n")
    var pos = 0

    func injectSystem() {
        if let sys = systemPrompt, !sys.isEmpty {
            let sysToks = [IM_START] + encodeGreedy("system\n" + sys) + [IM_END] + NL_TOKS
            _ = prefillTokens(sysToks, pos: &pos, runLastLM: false)
        }
    }
    injectSystem()

    while true {
        print("\nYou> ", terminator: ""); fflush(stdout)
        guard let line = readLine() else { print(""); break }
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        if trimmed == "/quit" || trimmed == "/exit" { break }
        if trimmed == "/clear" {
            pos = 0
            injectSystem()
            print("[KV cache cleared — pos=\(pos)/\(maxSeq)]")
            continue
        }
        if trimmed == "/stats" {
            print("[KV: \(pos)/\(maxSeq) tokens | \(modeStr) | max_tokens=\(maxTokens)]")
            continue
        }
        if pos >= maxSeq - 64 {
            print("[KV cache nearly full (\(pos)/\(maxSeq)) — run /clear to reset]")
            continue
        }

        let turnToks = [IM_START] + encodeGreedy("user\n" + trimmed) + [IM_END] + NL_TOKS + [IM_START] + encodeGreedy("assistant\n")
        let pfDt = prefillTokens(turnToks, pos: &pos, runLastLM: true)

        var seen = [UInt8](repeating: 0, count: V)
        var nextTok = sampleNextToken(seen: seen)
        print("\nQwen3-30B> ", terminator: ""); fflush(stdout)

        let tGen0 = CFAbsoluteTimeGetCurrent()
        var genN = 0
        for _ in 0..<maxTokens {
            if nextTok == IM_END || nextTok == EOS_ID || nextTok == IM_START { break }
            print(vocab[nextTok], terminator: ""); fflush(stdout)
            seen[nextTok] = 1
            genN += 1
            if pos >= maxSeq - 4 { print("\n[Hit --ctx \(maxSeq) limit]"); break }
            _ = stepToken(tokId: nextTok, pos: pos, runLM: true)
            pos += 1
            nextTok = sampleNextToken(seen: seen)
        }
        let genDt = CFAbsoluteTimeGetCurrent() - tGen0
        // Close assistant turn in KV cache so subsequent turns stay aligned with ChatML
        _ = prefillTokens([IM_END] + NL_TOKS, pos: &pos, runLastLM: false)
        print(String(format: "\n[prefill %d tok in %.2fs | gen %d tok @ %.1f tok/s | KV %d/%d]",
                     turnToks.count, pfDt, genN, Double(genN) / max(genDt, 1e-6), pos, maxSeq))
    }
    exit(0)
}

// Single-turn --prompt mode
if let prompt = userPrompt {
    var pos = 0
    if let sys = systemPrompt, !sys.isEmpty {
        let sysToks = [IM_START] + encodeGreedy("system\n" + sys) + [IM_END] + NL_TOKS
        _ = prefillTokens(sysToks, pos: &pos, runLastLM: false)
    }
    let pIds = [IM_START] + encodeGreedy("user\n" + prompt) + [IM_END] + NL_TOKS + [IM_START] + encodeGreedy("assistant\n")
    _ = prefillTokens(pIds, pos: &pos, runLastLM: true)

    var seen = [UInt8](repeating: 0, count: V)
    var nextTok = sampleNextToken(seen: seen)
    let modeStr = useGreedy || temp <= 0 ? "greedy" : String(format: "T=%.1f P=%.1f K=%d PP=%.1f", temp, topP, topKVal, presencePenalty)
    print("\n[Qwen3-30B-A3B-Instruct 2.01 b/w | \(modeStr)]: ", terminator: "")
    fflush(stdout)
    let tGen0 = CFAbsoluteTimeGetCurrent()
    var genN = 0
    for _ in 0..<maxTokens {
        if nextTok == IM_END || nextTok == EOS_ID || nextTok == IM_START { break }
        print(vocab[nextTok], terminator: ""); fflush(stdout)
        seen[nextTok] = 1
        genN += 1
        if pos >= maxSeq - 1 { break }
        _ = stepToken(tokId: nextTok, pos: pos, runLM: true)
        pos += 1
        nextTok = sampleNextToken(seen: seen)
    }
    let dt = CFAbsoluteTimeGetCurrent() - tGen0
    print(String(format: "\n\n[Generated %d tokens in %.2fs = %.1f tok/s]", genN, dt, Double(genN) / max(dt, 1e-6)))
    exit(0)
}

// Default: PyTorch Parity Check + 128-token Benchmark
let refTokPtr = basePtr.advanced(by: offRef).assumingMemoryBound(to: UInt32.self)
let refLogPtr = basePtr.advanced(by: offRef + 16).assumingMemoryBound(to: Float.self)
var refToks: [Int] = []
for i in 0..<nRef { refToks.append(Int(refTokPtr[i])) }
for (p, t) in refToks.enumerated() { _ = stepToken(tokId: t, pos: p, runLM: p == refToks.count - 1) }

let gotPtr = logitsBuf.contents().assumingMemoryBound(to: Float.self)
var dotProd = 0.0, nA = 0.0, nB = 0.0, sumErr = 0.0, maxErr = 0.0
for i in 0..<V {
    let a = Double(gotPtr[i]), b = Double(refLogPtr[i])
    dotProd += a * b; nA += a * a; nB += b * b
    let e = abs(a - b); sumErr += e; if e > maxErr { maxErr = e }
}
let cosSim = dotProd / (sqrt(nA) * sqrt(nB) + 1e-12)
func top5(_ ptr: UnsafePointer<Float>) -> [Int] {
    var best: [(Int, Float)] = []
    for i in 0..<V {
        let v = ptr[i]
        if best.count < 5 { best.append((i, v)); best.sort { $0.1 > $1.1 } }
        else if v > best[4].1 { best[4] = (i, v); best.sort { $0.1 > $1.1 } }
    }
    return best.map { $0.0 }
}
let gTop5 = top5(gotPtr), rTop5 = top5(refLogPtr)
let top5Match = gTop5.filter { rTop5.contains($0) }.count
print(String(format: "Parity: Cosine %.6f | MeanErr %.5f | MaxErr %.5f | Top-1 %@ | Top-5 %d/5",
             cosSim, sumErr / Double(V), maxErr, gTop5[0] == rTop5[0] ? "PASS" : "DIFF", top5Match))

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
let lmMB = Double(V * d + V * (d / 32) * 2) / 1e6
print(String(format: "\nFull 30.5B Decode (48L + INT8 lm_head) : Wall %5.2f ms/tok (%5.1f tok/s) | GPU %5.2f ms/tok (%5.1f tok/s)",
             wFull, 1000/wFull, gFull, 1000/gFull))
print(String(format: "Blocks Only (48L Shared-LUT MoE)       : Wall %5.2f ms/tok (%5.1f tok/s) | GPU %5.2f ms/tok (%5.1f tok/s) | %.1f GB/s",
             wBlk, 1000/wBlk, gBlk, 1000/gBlk, actLinMB / gBlk))
print(String(format: "INT8 lm_head (151936 vocab, %.1f MB) : GPU  %5.2f ms/tok (%.1f GB/s)",
             lmMB, lmMs, lmMB / lmMs))
