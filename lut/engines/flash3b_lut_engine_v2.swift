import Foundation
import Metal
import Darwin

let metalSource = #"""
#include <metal_stdlib>
using namespace metal;

struct EmbedParams { uint token_id; uint d; };
kernel void embed_int8_g32(
    device const char* w_q   [[buffer(0)]],
    device const half* w_sc  [[buffer(1)]],
    device float*      out   [[buffer(2)]],
    constant EmbedParams& p  [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.d) {
        uint g = tid >> 5, n_grp = p.d >> 5;
        out[tid] = float(w_q[uint64_t(p.token_id) * p.d + tid]) * float(w_sc[uint64_t(p.token_id) * n_grp + g]);
    }
}

struct NormParams { uint n; float eps; };
kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg[8];
    float sq = 0.0f;
    for (uint i = tid; i < p.n; i += 256) sq += x[i] * x[i];
    sq = simd_sum(sq);
    if (lane == 0) tg[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float t = simd_sum((lane < 8) ? tg[lane] : 0.0f);
        if (lane == 0) tg[0] = rsqrt(t / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg[0];
    for (uint i = tid; i < p.n; i += 256) y[i] = x[i] * inv * w[i];
}

// Single & Fused Multi-Projection Pass 1 (Q+K+V in 1 dispatch, Gate+Up in 1 dispatch)
struct LUTBuildParams { uint in_f; uint n_chunks; uint v_dim; uint lut_stride_halfs; };
kernel void lut_build_2cb_multi(
    device const float* x    [[buffer(0)]],
    device const half*  ix0  [[buffer(1)]],
    device const half*  cb0  [[buffer(2)]],
    device const half*  ix1  [[buffer(3)]],
    device const half*  cb1  [[buffer(4)]],
    device const half*  ix2  [[buffer(5)]],
    device const half*  cb2  [[buffer(6)]],
    device half*        lut  [[buffer(7)]],
    constant LUTBuildParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x=chunk, y=cb(0/1), z=proj(0/1/2)
    uint  tid  [[thread_index_in_threadgroup]]   // 0..255
) {
    threadgroup float xs[16];
    uint chunk = tgid.x, cb = tgid.y, proj = tgid.z;
    device const half* inv_x = (proj == 0) ? ix0 : ((proj == 1) ? ix1 : ix2);
    device const half* codebooks = (proj == 0) ? cb0 : ((proj == 1) ? cb1 : cb2);
    if (tid < p.v_dim) {
        uint idx = chunk * p.v_dim + tid;
        xs[tid] = x[idx] * float(inv_x[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half* cent = codebooks + (cb * 256 + tid) * p.v_dim;
    float dot = 0.0f;
    if (p.v_dim == 8) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) dot += xs[i] * float(cent[i]);
    } else {
        #pragma unroll
        for (uint i = 0; i < 16; ++i) dot += xs[i] * float(cent[i]);
    }
    lut[proj * p.lut_stride_halfs + chunk * 512 + cb * 256 + tid] = half(dot);
}

// TILE_C = 8 chunks (8 KB SRAM -> half the barriers of v1!), 128 threads x 2 rows = 256 rows/TG (0% wasted on 256/1536)
struct LUTMatVecParams { uint out_f; uint n_c8; uint split_k; uint epilogue; };
kernel void lut_matvec_t8_r2_sk(
    device const uint2* codes4    [[buffer(0)]],
    device const half*  lut       [[buffer(1)]],
    device const half*  alpha_out [[buffer(2)]],
    device const float* bias      [[buffer(3)]],
    device float*       out_or_p  [[buffer(4)]],
    constant LUTMatVecParams& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[8][512]; // 8 KB SRAM
    uint r0 = tgid.x * 256 + tid, r1 = r0 + 128;
    bool v0 = r0 < p.out_f, v1 = r1 < p.out_f;
    uint s = tgid.y;
    uint t_chunk = (p.n_c8 + p.split_k - 1) / p.split_k;
    uint t_start = s * t_chunk, t_end = min(t_start + t_chunk, p.n_c8);
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        device const half4* src4 = (device const half4*)(lut + t * 4096);
        threadgroup half4*  dst4 = (threadgroup half4*)(&tg_lut[0][0]);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) dst4[i * 128 + tid] = src4[i * 128 + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g0 = t * 2;
        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            uint k = sub * 4;
            device const uint2* rp = codes4 + uint64_t(g0 + sub) * p.out_f;
            if (v0) {
                uint2 pk = rp[r0];
                acc0 += (float(tg_lut[k+0][ pk.x        & 0xFFu]) + float(tg_lut[k+0][256 + ((pk.x >>  8) & 0xFFu)]))
                      + (float(tg_lut[k+1][(pk.x >> 16) & 0xFFu]) + float(tg_lut[k+1][256 + ((pk.x >> 24) & 0xFFu)]))
                      + (float(tg_lut[k+2][ pk.y        & 0xFFu]) + float(tg_lut[k+2][256 + ((pk.y >>  8) & 0xFFu)]))
                      + (float(tg_lut[k+3][(pk.y >> 16) & 0xFFu]) + float(tg_lut[k+3][256 + ((pk.y >> 24) & 0xFFu)]));
            }
            if (v1) {
                uint2 pk = rp[r1];
                acc1 += (float(tg_lut[k+0][ pk.x        & 0xFFu]) + float(tg_lut[k+0][256 + ((pk.x >>  8) & 0xFFu)]))
                      + (float(tg_lut[k+1][(pk.x >> 16) & 0xFFu]) + float(tg_lut[k+1][256 + ((pk.x >> 24) & 0xFFu)]))
                      + (float(tg_lut[k+2][ pk.y        & 0xFFu]) + float(tg_lut[k+2][256 + ((pk.y >>  8) & 0xFFu)]))
                      + (float(tg_lut[k+3][(pk.y >> 16) & 0xFFu]) + float(tg_lut[k+3][256 + ((pk.y >> 24) & 0xFFu)]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.split_k == 1) {
        if (v0) { float y = acc0 * float(alpha_out[r0]) + bias[r0]; if (p.epilogue == 1) out_or_p[r0] += y; else out_or_p[r0] = y; }
        if (v1) { float y = acc1 * float(alpha_out[r1]) + bias[r1]; if (p.epilogue == 1) out_or_p[r1] += y; else out_or_p[r1] = y; }
    } else {
        uint p_off = s * p.out_f;
        if (v0) out_or_p[p_off + r0] = acc0;
        if (v1) out_or_p[p_off + r1] = acc1;
    }
}

kernel void lut_reduce_epilogue(
    device const float* partials  [[buffer(0)]],
    device const half*  alpha_out [[buffer(1)]],
    device const float* bias      [[buffer(2)]],
    device float*       out       [[buffer(3)]],
    constant LUTMatVecParams& p   [[buffer(4)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= p.out_f) return;
    float sum = 0.0f;
    for (uint s = 0; s < p.split_k; ++s) sum += partials[s * p.out_f + r];
    float y = sum * float(alpha_out[r]) + bias[r];
    if (p.epilogue == 1) out[r] += y; else out[r] = y;
}

// Fused Q+K+V Split-K (TILE_C = 8, 256 rows/TG -> 1 dispatch instead of 3!)
struct QKVLUTParams {
    uint nQ; uint nKV; uint gQ; uint gKV;
    uint n_c8; uint lut_stride_halfs; uint split_k;
};
kernel void lut_matvec_qkv_t8_sk(
    device const uint2* q_codes  [[buffer(0)]],
    device const uint2* k_codes  [[buffer(1)]],
    device const uint2* v_codes  [[buffer(2)]],
    device const half*  lut_m    [[buffer(3)]],
    device float*       partials [[buffer(4)]],
    constant QKVLUTParams& p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[8][512];
    uint gx = tgid.x, s = tgid.y;
    uint proj, nOut, outBase, localG;
    device const uint2* codes4;
    if (gx < p.gQ) {
        proj = 0; localG = gx; nOut = p.nQ; outBase = 0; codes4 = q_codes;
    } else if (gx < p.gQ + p.gKV) {
        proj = 1; localG = gx - p.gQ; nOut = p.nKV; outBase = p.nQ; codes4 = k_codes;
    } else {
        proj = 2; localG = gx - p.gQ - p.gKV; nOut = p.nKV; outBase = p.nQ + p.nKV; codes4 = v_codes;
    }
    uint totOut = p.nQ + 2 * p.nKV;
    uint r0 = localG * 256 + tid, r1 = r0 + 128;
    bool v0 = r0 < nOut, v1 = r1 < nOut;
    uint t_chunk = (p.n_c8 + p.split_k - 1) / p.split_k;
    uint t_start = s * t_chunk, t_end = min(t_start + t_chunk, p.n_c8);
    device const half* lut = lut_m + proj * p.lut_stride_halfs;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        device const half4* src4 = (device const half4*)(lut + t * 4096);
        threadgroup half4*  dst4 = (threadgroup half4*)(&tg_lut[0][0]);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) dst4[i * 128 + tid] = src4[i * 128 + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g0 = t * 2;
        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            uint k = sub * 4;
            device const uint2* rp = codes4 + uint64_t(g0 + sub) * nOut;
            if (v0) {
                uint2 pk = rp[r0];
                acc0 += (float(tg_lut[k+0][ pk.x        & 0xFFu]) + float(tg_lut[k+0][256 + ((pk.x >>  8) & 0xFFu)]))
                      + (float(tg_lut[k+1][(pk.x >> 16) & 0xFFu]) + float(tg_lut[k+1][256 + ((pk.x >> 24) & 0xFFu)]))
                      + (float(tg_lut[k+2][ pk.y        & 0xFFu]) + float(tg_lut[k+2][256 + ((pk.y >>  8) & 0xFFu)]))
                      + (float(tg_lut[k+3][(pk.y >> 16) & 0xFFu]) + float(tg_lut[k+3][256 + ((pk.y >> 24) & 0xFFu)]));
            }
            if (v1) {
                uint2 pk = rp[r1];
                acc1 += (float(tg_lut[k+0][ pk.x        & 0xFFu]) + float(tg_lut[k+0][256 + ((pk.x >>  8) & 0xFFu)]))
                      + (float(tg_lut[k+1][(pk.x >> 16) & 0xFFu]) + float(tg_lut[k+1][256 + ((pk.x >> 24) & 0xFFu)]))
                      + (float(tg_lut[k+2][ pk.y        & 0xFFu]) + float(tg_lut[k+2][256 + ((pk.y >>  8) & 0xFFu)]))
                      + (float(tg_lut[k+3][(pk.y >> 16) & 0xFFu]) + float(tg_lut[k+3][256 + ((pk.y >> 24) & 0xFFu)]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint p_off = s * totOut + outBase;
    if (v0) partials[p_off + r0] = acc0;
    if (v1) partials[p_off + r1] = acc1;
}

kernel void lut_qkv_reduce(
    device const float* partials [[buffer(0)]],
    device const half*  q_ao     [[buffer(1)]],
    device const float* q_bias   [[buffer(2)]],
    device const half*  k_ao     [[buffer(3)]],
    device const float* k_bias   [[buffer(4)]],
    device const half*  v_ao     [[buffer(5)]],
    device const float* v_bias   [[buffer(6)]],
    device float*       q_out    [[buffer(7)]],
    device float*       k_out    [[buffer(8)]],
    device float*       v_out    [[buffer(9)]],
    constant QKVLUTParams& p     [[buffer(10)]],
    uint idx [[thread_position_in_grid]]
) {
    uint totOut = p.nQ + 2 * p.nKV;
    if (idx >= totOut) return;
    float sum = 0.0f;
    for (uint s = 0; s < p.split_k; ++s) sum += partials[s * totOut + idx];
    if (idx < p.nQ) {
        q_out[idx] = sum * float(q_ao[idx]) + q_bias[idx];
    } else if (idx < p.nQ + p.nKV) {
        uint r = idx - p.nQ; k_out[r] = sum * float(k_ao[r]) + k_bias[r];
    } else {
        uint r = idx - p.nQ - p.nKV; v_out[r] = sum * float(v_ao[r]) + v_bias[r];
    }
}

// Fused Gate+Up SwiGLU (TILE_C = 8, 512 rows/TG = 128 thr x 4 rows, ZERO intermediate ffBuf, ZERO Split-K, ZERO Reduce!)
struct GULUTParams { uint out_f; uint n_c8; uint lut_stride_halfs; };
kernel void lut_matvec_gateup_swiglu_t8_r4(
    device const uint2* g_codes [[buffer(0)]],
    device const uint2* u_codes [[buffer(1)]],
    device const half*  lut_m   [[buffer(2)]],
    device const half*  g_ao    [[buffer(3)]],
    device const float* g_bias  [[buffer(4)]],
    device const half*  u_ao    [[buffer(5)]],
    device const float* u_bias  [[buffer(6)]],
    device float*       ff_out  [[buffer(7)]],
    constant GULUTParams& p     [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[8][512]; // 8 KB SRAM reused for Gate then Up -> max TG occupancy!
    uint r_base = tgid * 512 + tid;
    float g_acc[4] = {0, 0, 0, 0}, u_acc[4] = {0, 0, 0, 0};
    bool  val[4];
    #pragma unroll
    for (uint m = 0; m < 4; ++m) val[m] = (r_base + m * 128) < p.out_f;

    // Pass A: Gate
    for (uint t = 0; t < p.n_c8; ++t) {
        device const half4* src4 = (device const half4*)(lut_m + t * 4096);
        threadgroup half4*  dst4 = (threadgroup half4*)(&tg_lut[0][0]);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) dst4[i * 128 + tid] = src4[i * 128 + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g0 = t * 2;
        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            uint k = sub * 4;
            device const uint2* rp = g_codes + uint64_t(g0 + sub) * p.out_f + r_base;
            #pragma unroll
            for (uint m = 0; m < 4; ++m) {
                if (val[m]) {
                    uint2 pk = rp[m * 128];
                    g_acc[m] += (float(tg_lut[k+0][ pk.x        & 0xFFu]) + float(tg_lut[k+0][256 + ((pk.x >>  8) & 0xFFu)]))
                              + (float(tg_lut[k+1][(pk.x >> 16) & 0xFFu]) + float(tg_lut[k+1][256 + ((pk.x >> 24) & 0xFFu)]))
                              + (float(tg_lut[k+2][ pk.y        & 0xFFu]) + float(tg_lut[k+2][256 + ((pk.y >>  8) & 0xFFu)]))
                              + (float(tg_lut[k+3][(pk.y >> 16) & 0xFFu]) + float(tg_lut[k+3][256 + ((pk.y >> 24) & 0xFFu)]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass B: Up
    device const half* u_lut = lut_m + p.lut_stride_halfs;
    for (uint t = 0; t < p.n_c8; ++t) {
        device const half4* src4 = (device const half4*)(u_lut + t * 4096);
        threadgroup half4*  dst4 = (threadgroup half4*)(&tg_lut[0][0]);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) dst4[i * 128 + tid] = src4[i * 128 + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g0 = t * 2;
        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            uint k = sub * 4;
            device const uint2* rp = u_codes + uint64_t(g0 + sub) * p.out_f + r_base;
            #pragma unroll
            for (uint m = 0; m < 4; ++m) {
                if (val[m]) {
                    uint2 pk = rp[m * 128];
                    u_acc[m] += (float(tg_lut[k+0][ pk.x        & 0xFFu]) + float(tg_lut[k+0][256 + ((pk.x >>  8) & 0xFFu)]))
                              + (float(tg_lut[k+1][(pk.x >> 16) & 0xFFu]) + float(tg_lut[k+1][256 + ((pk.x >> 24) & 0xFFu)]))
                              + (float(tg_lut[k+2][ pk.y        & 0xFFu]) + float(tg_lut[k+2][256 + ((pk.y >>  8) & 0xFFu)]))
                              + (float(tg_lut[k+3][(pk.y >> 16) & 0xFFu]) + float(tg_lut[k+3][256 + ((pk.y >> 24) & 0xFFu)]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint m = 0; m < 4; ++m) {
        if (val[m]) {
            uint r = r_base + m * 128;
            float gv = g_acc[m] * float(g_ao[r]) + g_bias[r];
            float uv = u_acc[m] * float(u_ao[r]) + u_bias[r];
            ff_out[r] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

struct GQAParams { uint pos; uint d; uint kv_dim; uint n_heads; uint n_kv_heads; uint head_dim; float rope_theta; };
kernel void attention_gqa_rope_kv_decode(
    device const float* q_buf   [[buffer(0)]],
    device const float* k_buf   [[buffer(1)]],
    device const float* v_buf   [[buffer(2)]],
    device half*        k_cache [[buffer(3)]],
    device half*        v_cache [[buffer(4)]],
    device float*       out     [[buffer(5)]],
    constant GQAParams& p       [[buffer(6)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint group = p.n_heads / p.n_kv_heads, kvh = h / group;
    uint base_q = h * p.head_dim, base_kv = kvh * p.head_dim;
    uint chunks = p.head_dim / 32, half_d = p.head_dim / 2, half_chunks = half_d / 32;
    float qv[4], kv[4], vv[4], acc[4];
    for (uint c = 0; c < half_chunks; ++c) {
        uint j = lane + c * 32;
        float ang = float(p.pos) * pow(p.rope_theta, -float(2 * j) / float(p.head_dim));
        float cs = cos(ang), sn = sin(ang);
        float q0 = q_buf[base_q + j], q1 = q_buf[base_q + j + half_d];
        qv[c] = q0 * cs - q1 * sn; qv[c + half_chunks] = q0 * sn + q1 * cs;
        float k0 = k_buf[base_kv + j], k1 = k_buf[base_kv + j + half_d];
        kv[c] = k0 * cs - k1 * sn; kv[c + half_chunks] = k0 * sn + k1 * cs;
    }
    for (uint c = 0; c < chunks; ++c) { vv[c] = v_buf[base_kv + lane + c * 32]; acc[c] = 0.0f; }
    if ((h % group) == 0) {
        for (uint c = 0; c < chunks; ++c) {
            uint j = lane + c * 32;
            k_cache[uint64_t(p.pos) * p.kv_dim + base_kv + j] = half(kv[c]);
            v_cache[uint64_t(p.pos) * p.kv_dim + base_kv + j] = half(vv[c]);
        }
    }
    float inv_sqrt_d = rsqrt(float(p.head_dim)), m_max = -1e30f, l_sum = 0.0f;
    for (uint t = 0; t <= p.pos; ++t) {
        float dot = 0.0f;
        if (t < p.pos) {
            device const half* kt = k_cache + uint64_t(t) * p.kv_dim + base_kv;
            for (uint c = 0; c < chunks; ++c) dot += qv[c] * float(kt[lane + c * 32]);
        } else { for (uint c = 0; c < chunks; ++c) dot += qv[c] * kv[c]; }
        float sc = simd_sum(dot) * inv_sqrt_d, nm = max(m_max, sc);
        float alpha = exp(m_max - nm), prob = exp(sc - nm);
        l_sum = l_sum * alpha + prob; m_max = nm;
        if (t < p.pos) {
            device const half* vt = v_cache + uint64_t(t) * p.kv_dim + base_kv;
            for (uint c = 0; c < chunks; ++c) acc[c] = acc[c] * alpha + prob * float(vt[lane + c * 32]);
        } else { for (uint c = 0; c < chunks; ++c) acc[c] = acc[c] * alpha + prob * vv[c]; }
    }
    float inv_l = 1.0f / l_sum;
    for (uint c = 0; c < chunks; ++c) out[base_q + lane + c * 32] = acc[c] * inv_l;
}

struct LMHeadParams { uint vocab_size; uint d; };
kernel void lm_head_int8_g32(
    device const float* x      [[buffer(0)]],
    device const char4* w_q4   [[buffer(1)]],
    device const half*  w_sc   [[buffer(2)]],
    device float*       logits [[buffer(3)]],
    constant LMHeadParams& p   [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float4 sx4[1024];
    uint d4 = p.d >> 2, n_grp = p.d >> 5;
    device const float4* x4 = (device const float4*)x;
    for (uint i = tid; i < d4; i += 256) sx4[i] = x4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0; m < 4; ++m) {
        uint row = tgid * 32 + sg_id * 4 + m;
        if (row < p.vocab_size) {
            device const char4* rq = w_q4 + uint64_t(row) * d4;
            device const half*  rs = w_sc + uint64_t(row) * n_grp;
            float sum = 0.0f;
            for (uint i = lane; i < d4; i += 32) sum += dot(float4(rq[i]), sx4[i]) * float(rs[i >> 3]);
            float tot = simd_sum(sum);
            if (lane == 0) logits[row] = tot;
        }
    }
}
"""#

struct EmbedParams { var tokenId: UInt32; var d: UInt32 }
struct NormParams { var n: UInt32; var eps: Float }
struct LUTBuildParams { var inF: UInt32; var nChunks: UInt32; var vDim: UInt32; var lutStrideHalfs: UInt32 }
struct LUTMatVecParams { var outF: UInt32; var nC8: UInt32; var splitK: UInt32; var epilogue: UInt32 }
struct QKVLUTParams { var nQ: UInt32; var nKV: UInt32; var gQ: UInt32; var gKV: UInt32; var nC8: UInt32; var lutStrideHalfs: UInt32; var splitK: UInt32 }
struct GULUTParams { var outF: UInt32; var nC8: UInt32; var lutStrideHalfs: UInt32 }
struct GQAParams { var pos: UInt32; var d: UInt32; var kvDim: UInt32; var nHeads: UInt32; var nKvHeads: UInt32; var headDim: UInt32; var ropeTheta: Float }
struct LMHeadParams { var vocabSize: UInt32; var d: UInt32 }

struct LUTProjOff { let codes: Int; let cb: Int; let invX: Int; let aOut: Int; let bias: Int; let outF: Int; let inF: Int }
struct LayerLUT {
    let ln1: Int; let ln2: Int
    let q: LUTProjOff; let k: LUTProjOff; let v: LUTProjOff; let o: LUTProjOff
    let gate: LUTProjOff; let up: LUTProjOff; let down: LUTProjOff
}
struct LUTConfig {
    let vocabSize: Int; let maxSeq: Int; let d: Int; let nHeads: Int; let nKvHeads: Int; let headDim: Int
    let nLayers: Int; let inter: Int; let vDim: Int; let nCb: Int; let tieLM: Bool
    let rmsEps: Float; let ropeTheta: Float; let payloadBytes: Int
    let refLen: Int; let engLen: Int; let hasRefLogits: Bool
}

@inline(__always) func align64(_ n: Int) -> Int { (n + 63) & ~63 }

final class Flash3bLUTEngineV2 {
    let device: MTLDevice; let queue: MTLCommandQueue; let cfg: LUTConfig
    let mmapPtr: UnsafeMutableRawPointer; let fileSize: Int; let fileBuf: MTLBuffer
    let wteQOff: Int; let wteScOff: Int; let lnFOff: Int; let lmQOff: Int; let lmScOff: Int
    let layers: [LayerLUT]; let linParams: Int; let linBytes: Int

    let pEmbed: MTLComputePipelineState; let pRMS: MTLComputePipelineState
    let pBuildM: MTLComputePipelineState; let pMatVec: MTLComputePipelineState; let pReduce: MTLComputePipelineState
    let pQKV: MTLComputePipelineState; let pQKVRed: MTLComputePipelineState; let pGU: MTLComputePipelineState
    let pGQA: MTLComputePipelineState; let pLMHead: MTLComputePipelineState

    let xBuf: MTLBuffer; let normBuf: MTLBuffer; let qBuf: MTLBuffer; let kBuf: MTLBuffer; let vBuf: MTLBuffer
    let attnBuf: MTLBuffer; let ffBuf: MTLBuffer; let lutBuf: MTLBuffer; let partialsBuf: MTLBuffer; let logitsBuf: MTLBuffer
    let kCache: [MTLBuffer]; let vCache: [MTLBuffer]
    let refIds: [UInt32]; let engIds: [UInt32]; let refLastLogits: [Float]
    let vocabStrings: [String]; let vocabByFirstChar: [Character: [(String, UInt32)]]

    init(path: String) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { fatalError("No Metal") }
        self.device = dev; self.queue = q

        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { fatalError("Cannot open \(path)") }
        var st = stat(); fstat(fd, &st); let fSize = Int(st.st_size)
        guard let ptr = mmap(nil, fSize, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED else { close(fd); fatalError("mmap failed") }
        close(fd); madvise(ptr, fSize, MADV_WILLNEED)
        self.mmapPtr = ptr; self.fileSize = fSize
        guard let fb = dev.makeBuffer(bytesNoCopy: ptr, length: fSize, options: .storageModeShared, deallocator: nil) else { fatalError("bytesNoCopy failed") }
        self.fileBuf = fb

        func readU32(_ off: Int) -> UInt32 { ptr.loadUnaligned(fromByteOffset: off, as: UInt32.self) }
        guard readU32(0) == 0x4633424C else { fatalError("Not F3BL") }
        let pay = Int((UInt64(readU32(16 * 4)) << 32) | UInt64(readU32(15 * 4)))
        let cfg = LUTConfig(
            vocabSize: Int(readU32(2 * 4)), maxSeq: Int(readU32(3 * 4)), d: Int(readU32(4 * 4)),
            nHeads: Int(readU32(5 * 4)), nKvHeads: Int(readU32(6 * 4)), headDim: Int(readU32(7 * 4)),
            nLayers: Int(readU32(8 * 4)), inter: Int(readU32(9 * 4)), vDim: Int(readU32(10 * 4)),
            nCb: Int(readU32(11 * 4)), tieLM: readU32(12 * 4) != 0,
            rmsEps: Float(bitPattern: readU32(13 * 4)), ropeTheta: Float(bitPattern: readU32(14 * 4)),
            payloadBytes: pay, refLen: Int(readU32(17 * 4)), engLen: Int(readU32(18 * 4)),
            hasRefLogits: readU32(19 * 4) != 0
        )
        self.cfg = cfg

        let sentPos = 128 + cfg.payloadBytes
        guard readU32(sentPos) == 0x53454E54 else { fatalError("Corrupt sentinel") }

        var off = 128
        func alloc(_ bytes: Int) -> Int { let s = off; off = 128 + align64((off - 128) + bytes); return s }
        func allocProj(_ o: Int, _ i: Int, _ lp: inout Int, _ lb: inout Int) -> LUTProjOff {
            let nc = i / cfg.vDim
            let cOff = alloc((nc / 4) * o * 8), cbOff = alloc(cfg.nCb * 256 * cfg.vDim * 2)
            let ixOff = alloc(i * 2), aoOff = alloc(o * 2), bOff = alloc(o * 4)
            lp += o * i; lb += (nc / 4) * o * 8 + cfg.nCb * 256 * cfg.vDim * 2 + (i + o) * 2
            return LUTProjOff(codes: cOff, cb: cbOff, invX: ixOff, aOut: aoOff, bias: bOff, outF: o, inF: i)
        }

        self.wteQOff = alloc(cfg.vocabSize * cfg.d)
        self.wteScOff = alloc(cfg.vocabSize * (cfg.d / 32) * 2)
        self.lnFOff = alloc(cfg.d * 4)
        if cfg.tieLM { self.lmQOff = self.wteQOff; self.lmScOff = self.wteScOff }
        else { self.lmQOff = alloc(cfg.vocabSize * cfg.d); self.lmScOff = alloc(cfg.vocabSize * (cfg.d / 32) * 2) }

        let kvDim = cfg.nKvHeads * cfg.headDim
        var ls = [LayerLUT](); var lP = 0; var lB = 0
        for _ in 0..<cfg.nLayers {
            let ln1 = alloc(cfg.d * 4), ln2 = alloc(cfg.d * 4)
            ls.append(LayerLUT(
                ln1: ln1, ln2: ln2,
                q: allocProj(cfg.d, cfg.d, &lP, &lB), k: allocProj(kvDim, cfg.d, &lP, &lB),
                v: allocProj(kvDim, cfg.d, &lP, &lB), o: allocProj(cfg.d, cfg.d, &lP, &lB),
                gate: allocProj(cfg.inter, cfg.d, &lP, &lB), up: allocProj(cfg.inter, cfg.d, &lP, &lB),
                down: allocProj(cfg.d, cfg.inter, &lP, &lB)
            ))
        }
        self.layers = ls; self.linParams = lP; self.linBytes = lB

        var cur = sentPos + 4
        self.refIds = (0..<cfg.refLen).map { _ in let v = readU32(cur); cur += 4; return v }
        self.engIds = (0..<cfg.engLen).map { _ in let v = readU32(cur); cur += 4; return v }
        var rLog = [Float]()
        if cfg.hasRefLogits {
            rLog = [Float](repeating: 0, count: cfg.vocabSize)
            _ = rLog.withUnsafeMutableBytes { dst in memcpy(dst.baseAddress!, ptr.advanced(by: cur), cfg.vocabSize * 4) }
            cur += cfg.vocabSize * 4
        }
        self.refLastLogits = rLog

        var vOffs = [UInt32](repeating: 0, count: cfg.vocabSize + 1)
        _ = vOffs.withUnsafeMutableBytes { dst in memcpy(dst.baseAddress!, ptr.advanced(by: cur), (cfg.vocabSize + 1) * 4) }
        cur += (cfg.vocabSize + 1) * 4
        let vBase = ptr.advanced(by: cur).assumingMemoryBound(to: UInt8.self)
        var vStrs = [String](); vStrs.reserveCapacity(cfg.vocabSize)
        var byChar = [Character: [(String, UInt32)]]()
        for i in 0..<cfg.vocabSize {
            let s = Int(vOffs[i]), e = Int(vOffs[i + 1])
            let str = (e > s) ? String(decoding: UnsafeBufferPointer(start: vBase.advanced(by: s), count: e - s), as: UTF8.self) : ""
            vStrs.append(str)
            if let fc = str.first, str.count <= 24 { byChar[fc, default: []].append((str, UInt32(i))) }
        }
        for (ch, list) in byChar { byChar[ch] = list.sorted { $0.0.count > $1.0.count } }
        self.vocabStrings = vStrs; self.vocabByFirstChar = byChar

        let lib = try dev.makeLibrary(source: metalSource, options: nil)
        func mkP(_ n: String) throws -> MTLComputePipelineState { try dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
        self.pEmbed = try mkP("embed_int8_g32"); self.pRMS = try mkP("rmsnorm_f32")
        self.pBuildM = try mkP("lut_build_2cb_multi"); self.pMatVec = try mkP("lut_matvec_t8_r2_sk"); self.pReduce = try mkP("lut_reduce_epilogue")
        self.pQKV = try mkP("lut_matvec_qkv_t8_sk"); self.pQKVRed = try mkP("lut_qkv_reduce"); self.pGU = try mkP("lut_matvec_gateup_swiglu_t8_r4")
        self.pGQA = try mkP("attention_gqa_rope_kv_decode"); self.pLMHead = try mkP("lm_head_int8_g32")

        func mkBuf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(64, bytes), options: .storageModeShared)! }
        self.xBuf = mkBuf(cfg.d * 4); self.normBuf = mkBuf(cfg.d * 4)
        self.qBuf = mkBuf(cfg.d * 4); self.kBuf = mkBuf(kvDim * 4); self.vBuf = mkBuf(kvDim * 4)
        self.attnBuf = mkBuf(cfg.d * 4); self.ffBuf = mkBuf(cfg.inter * 4)
        let lutMaxChunks = max(3 * (cfg.d / cfg.vDim), cfg.inter / cfg.vDim)
        self.lutBuf = mkBuf(lutMaxChunks * 512 * 2)
        self.partialsBuf = mkBuf(8 * max(cfg.d + 2 * kvDim, cfg.inter) * 4)
        self.logitsBuf = mkBuf(cfg.vocabSize * 4)
        self.kCache = (0..<cfg.nLayers).map { _ in mkBuf(cfg.maxSeq * kvDim * 2) }
        self.vCache = (0..<cfg.nLayers).map { _ in mkBuf(cfg.maxSeq * kvDim * 2) }
    }

    deinit { munmap(mmapPtr, fileSize) }

    private func encodeRMS(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, wOff: Int, y: MTLBuffer) {
        var np = NormParams(n: UInt32(cfg.d), eps: cfg.rmsEps)
        enc.setComputePipelineState(pRMS)
        enc.setBuffer(x, offset: 0, index: 0); enc.setBuffer(fileBuf, offset: wOff, index: 1)
        enc.setBuffer(y, offset: 0, index: 2); enc.setBytes(&np, length: MemoryLayout<NormParams>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeBuildMulti(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, p0: LUTProjOff, p1: LUTProjOff, p2: LUTProjOff, nProjs: Int) {
        let nc = p0.inF / cfg.vDim
        var bp = LUTBuildParams(inF: UInt32(p0.inF), nChunks: UInt32(nc), vDim: UInt32(cfg.vDim), lutStrideHalfs: UInt32(nc * 512))
        enc.setComputePipelineState(pBuildM)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(fileBuf, offset: p0.invX, index: 1); enc.setBuffer(fileBuf, offset: p0.cb, index: 2)
        enc.setBuffer(fileBuf, offset: p1.invX, index: 3); enc.setBuffer(fileBuf, offset: p1.cb, index: 4)
        enc.setBuffer(fileBuf, offset: p2.invX, index: 5); enc.setBuffer(fileBuf, offset: p2.cb, index: 6)
        enc.setBuffer(lutBuf, offset: 0, index: 7); enc.setBytes(&bp, length: MemoryLayout<LUTBuildParams>.stride, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: nc, height: 2, depth: nProjs), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeSingleProj(_ enc: MTLComputeCommandEncoder, _ pr: LUTProjOff, x: MTLBuffer, y: MTLBuffer, ep: UInt32) {
        encodeBuildMulti(enc, x: x, p0: pr, p1: pr, p2: pr, nProjs: 1)
        let nc8 = (pr.inF / cfg.vDim) / 8
        let nTG = (pr.outF + 255) / 256
        let sk = (nTG >= 20) ? 1 : max(1, min(8, min(nc8, (24 + nTG - 1) / nTG)))
        var mp = LUTMatVecParams(outF: UInt32(pr.outF), nC8: UInt32(nc8), splitK: UInt32(sk), epilogue: ep)
        enc.setComputePipelineState(pMatVec)
        enc.setBuffer(fileBuf, offset: pr.codes, index: 0); enc.setBuffer(lutBuf, offset: 0, index: 1)
        enc.setBuffer(fileBuf, offset: pr.aOut, index: 2); enc.setBuffer(fileBuf, offset: pr.bias, index: 3)
        enc.setBuffer(sk == 1 ? y : partialsBuf, offset: 0, index: 4); enc.setBytes(&mp, length: MemoryLayout<LUTMatVecParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: nTG, height: sk, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        if sk > 1 {
            enc.setComputePipelineState(pReduce)
            enc.setBuffer(partialsBuf, offset: 0, index: 0); enc.setBuffer(fileBuf, offset: pr.aOut, index: 1)
            enc.setBuffer(fileBuf, offset: pr.bias, index: 2); enc.setBuffer(y, offset: 0, index: 3)
            enc.setBytes(&mp, length: MemoryLayout<LUTMatVecParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (pr.outF + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    @discardableResult
    func step(tokenId: UInt32, pos: Int, runLMHead: Bool = true) -> Double {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        let kvDim = cfg.nKvHeads * cfg.headDim
        var ep = EmbedParams(tokenId: tokenId, d: UInt32(cfg.d))
        enc.setComputePipelineState(pEmbed)
        enc.setBuffer(fileBuf, offset: wteQOff, index: 0); enc.setBuffer(fileBuf, offset: wteScOff, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2); enc.setBytes(&ep, length: MemoryLayout<EmbedParams>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (cfg.d + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let ncD = cfg.d / cfg.vDim, nc8D = ncD / 8
        let gQ = (cfg.d + 255) / 256, gKV = (kvDim + 255) / 256
        let skQKV = max(1, min(8, min(nc8D, (24 + (gQ + 2 * gKV) - 1) / (gQ + 2 * gKV))))

        for l in 0..<cfg.nLayers {
            let L = layers[l]
            encodeRMS(enc, x: xBuf, wOff: L.ln1, y: normBuf)

            // Fused Q+K+V (3 dispatches instead of 9!)
            encodeBuildMulti(enc, x: normBuf, p0: L.q, p1: L.k, p2: L.v, nProjs: 3)
            var qp = QKVLUTParams(nQ: UInt32(cfg.d), nKV: UInt32(kvDim), gQ: UInt32(gQ), gKV: UInt32(gKV),
                                  nC8: UInt32(nc8D), lutStrideHalfs: UInt32(ncD * 512), splitK: UInt32(skQKV))
            enc.setComputePipelineState(pQKV)
            enc.setBuffer(fileBuf, offset: L.q.codes, index: 0); enc.setBuffer(fileBuf, offset: L.k.codes, index: 1)
            enc.setBuffer(fileBuf, offset: L.v.codes, index: 2); enc.setBuffer(lutBuf, offset: 0, index: 3)
            enc.setBuffer(partialsBuf, offset: 0, index: 4); enc.setBytes(&qp, length: MemoryLayout<QKVLUTParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: gQ + 2 * gKV, height: skQKV, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pQKVRed)
            enc.setBuffer(partialsBuf, offset: 0, index: 0)
            enc.setBuffer(fileBuf, offset: L.q.aOut, index: 1); enc.setBuffer(fileBuf, offset: L.q.bias, index: 2)
            enc.setBuffer(fileBuf, offset: L.k.aOut, index: 3); enc.setBuffer(fileBuf, offset: L.k.bias, index: 4)
            enc.setBuffer(fileBuf, offset: L.v.aOut, index: 5); enc.setBuffer(fileBuf, offset: L.v.bias, index: 6)
            enc.setBuffer(qBuf, offset: 0, index: 7); enc.setBuffer(kBuf, offset: 0, index: 8); enc.setBuffer(vBuf, offset: 0, index: 9)
            enc.setBytes(&qp, length: MemoryLayout<QKVLUTParams>.stride, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: (cfg.d + 2 * kvDim + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var gp = GQAParams(pos: UInt32(pos), d: UInt32(cfg.d), kvDim: UInt32(kvDim),
                               nHeads: UInt32(cfg.nHeads), nKvHeads: UInt32(cfg.nKvHeads),
                               headDim: UInt32(cfg.headDim), ropeTheta: cfg.ropeTheta)
            enc.setComputePipelineState(pGQA)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
            enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(kCache[l], offset: 0, index: 3)
            enc.setBuffer(vCache[l], offset: 0, index: 4); enc.setBuffer(attnBuf, offset: 0, index: 5)
            enc.setBytes(&gp, length: MemoryLayout<GQAParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: cfg.nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            encodeSingleProj(enc, L.o, x: attnBuf, y: xBuf, ep: 1)
            encodeRMS(enc, x: xBuf, wOff: L.ln2, y: normBuf)

            // Fused Gate+Up SwiGLU (2 dispatches instead of 6, ZERO Reduce!)
            encodeBuildMulti(enc, x: normBuf, p0: L.gate, p1: L.up, p2: L.up, nProjs: 2)
            var gup = GULUTParams(outF: UInt32(cfg.inter), nC8: UInt32(nc8D), lutStrideHalfs: UInt32(ncD * 512))
            enc.setComputePipelineState(pGU)
            enc.setBuffer(fileBuf, offset: L.gate.codes, index: 0); enc.setBuffer(fileBuf, offset: L.up.codes, index: 1)
            enc.setBuffer(lutBuf, offset: 0, index: 2)
            enc.setBuffer(fileBuf, offset: L.gate.aOut, index: 3); enc.setBuffer(fileBuf, offset: L.gate.bias, index: 4)
            enc.setBuffer(fileBuf, offset: L.up.aOut, index: 5); enc.setBuffer(fileBuf, offset: L.up.bias, index: 6)
            enc.setBuffer(ffBuf, offset: 0, index: 7); enc.setBytes(&gup, length: MemoryLayout<GULUTParams>.stride, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (cfg.inter + 511) / 512, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            encodeSingleProj(enc, L.down, x: ffBuf, y: xBuf, ep: 1)
        }

        if runLMHead {
            encodeRMS(enc, x: xBuf, wOff: lnFOff, y: normBuf)
            var lp = LMHeadParams(vocabSize: UInt32(cfg.vocabSize), d: UInt32(cfg.d))
            enc.setComputePipelineState(pLMHead)
            enc.setBuffer(normBuf, offset: 0, index: 0); enc.setBuffer(fileBuf, offset: lmQOff, index: 1)
            enc.setBuffer(fileBuf, offset: lmScOff, index: 2); enc.setBuffer(logitsBuf, offset: 0, index: 3)
            enc.setBytes(&lp, length: MemoryLayout<LMHeadParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (cfg.vocabSize + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    }

    func logitsPointer() -> UnsafePointer<Float> { UnsafePointer(logitsBuf.contents().assumingMemoryBound(to: Float.self)) }
    func decode(_ ids: [UInt32]) -> String { ids.map { Int($0) < vocabStrings.count ? vocabStrings[Int($0)] : "" }.joined() }

    func encodeGreedy(_ text: String) -> [UInt32] {
        var out = [UInt32](); var idx = text.startIndex
        while idx < text.endIndex {
            var matched = false
            if let cands = vocabByFirstChar[text[idx]] {
                let rem = text[idx...]
                for (tokStr, tid) in cands where rem.hasPrefix(tokStr) {
                    out.append(tid); idx = text.index(idx, offsetBy: tokStr.count); matched = true; break
                }
            }
            if !matched { idx = text.index(after: idx) }
        }
        return out
    }

    func sampleNext(history: [UInt32], temp: Float, topK: Int, repPen: Float) -> UInt32 {
        let ptr = logitsPointer(), V = cfg.vocabSize, recent = Set(history.suffix(32))
        var topVals = [Float](repeating: -Float.infinity, count: topK), topIds = [UInt32](repeating: 0, count: topK), minIdx = 0
        for i in 0..<V {
            var v = ptr[i]
            if recent.contains(UInt32(i)) { v = v > 0 ? (v / repPen) : (v * repPen) }
            if v > topVals[minIdx] {
                topVals[minIdx] = v; topIds[minIdx] = UInt32(i); minIdx = 0
                for j in 1..<topK { if topVals[j] < topVals[minIdx] { minIdx = j } }
            }
        }
        let maxV = topVals.max() ?? 0
        var probs = [Float](repeating: 0, count: topK), sumP: Float = 0
        for j in 0..<topK { let p = exp((topVals[j] - maxV) / temp); probs[j] = p; sumP += p }
        var r = Float.random(in: 0..<sumP)
        for j in 0..<topK { r -= probs[j]; if r <= 0 { return topIds[j] } }
        return topIds[0]
    }

    func generate(promptIds: [UInt32], maxNew: Int, temp: Float, topK: Int, repPen: Float) -> (text: String, msPerTok: Double) {
        var ids = promptIds
        for (i, tid) in promptIds.enumerated() { step(tokenId: tid, pos: i, runLMHead: (i == promptIds.count - 1)) }
        let t0 = CFAbsoluteTimeGetCurrent()
        for s in 0..<maxNew {
            let nxt = sampleNext(history: ids, temp: temp, topK: topK, repPen: repPen)
            ids.append(nxt)
            if ids.count >= cfg.maxSeq { break }
            if s < maxNew - 1 { step(tokenId: nxt, pos: ids.count - 1, runLMHead: true) }
        }
        return (decode(ids).replacingOccurrences(of: "\n", with: " "), (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(maxNew))
    }
}

let args = CommandLine.arguments
guard args.count >= 2 else { print("Usage: flash3b_lut_engine_v2 <model.f3bl> [--bench_tokens 128] [--prompt \"...\"]"); exit(1) }
func optStr(_ f: String) -> String? { guard let i = args.firstIndex(of: f), i + 1 < args.count else { return nil }; return args[i + 1] }
let benchTokens = Int(optStr("--bench_tokens") ?? "128") ?? 128
let maxNew = Int(optStr("--max_new") ?? "55") ?? 55

let tLoad0 = CFAbsoluteTimeGetCurrent()
let engine = try Flash3bLUTEngineV2(path: args[1])
let tLoad = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
let c = engine.cfg
let bpw = Double(engine.linBytes * 8) / Double(engine.linParams)

print("============================================================================================")
print("Flash3b-LUT Engine v2 (Fused QKV + Fused Gate/Up SwiGLU + TILE_C=8) | GPU: \(engine.device.name)")
print(String(format: "Model: %dL d=%d H=%d/%d inter=%d V=%d | Linear: %.2fB (%.2f b/w = %.1f MB) | File: %.1f MB | Load: %.0f ms",
             c.nLayers, c.d, c.nHeads, c.nKvHeads, c.inter, c.vocabSize,
             Double(engine.linParams)/1e9, bpw, Double(engine.linBytes)/1e6, Double(engine.fileSize)/1e6, tLoad))
print("============================================================================================")

if c.hasRefLogits && !engine.refIds.isEmpty {
    for (i, tid) in engine.refIds.enumerated() { engine.step(tokenId: tid, pos: i, runLMHead: (i == engine.refIds.count - 1)) }
    let mPtr = engine.logitsPointer()
    var dot = 0.0, nM = 0.0, nR = 0.0, maxE: Float = 0, sumE = 0.0
    for i in 0..<c.vocabSize {
        let mv = mPtr[i], rv = engine.refLastLogits[i]
        dot += Double(mv) * Double(rv); nM += Double(mv) * Double(mv); nR += Double(rv) * Double(rv)
        let e = abs(mv - rv); if e > maxE { maxE = e }; sumE += Double(e)
    }
    let cosSim = dot / (sqrt(nM) * sqrt(nR))
    func topKIds(_ fn: (Int) -> Float, _ k: Int) -> [Int] {
        var b = [(Int, Float)]()
        for i in 0..<c.vocabSize {
            let v = fn(i)
            if b.count < k { b.append((i, v)); b.sort { $0.1 > $1.1 } }
            else if v > b[k - 1].1 { b[k - 1] = (i, v); b.sort { $0.1 > $1.1 } }
        }
        return b.map { $0.0 }
    }
    let tM = topKIds({ mPtr[$0] }, 5), tR = topKIds({ engine.refLastLogits[$0] }, 5)
    print(String(format: "Parity: Cosine %.6f | MeanErr %.5f | MaxErr %.5f | Top-1 %@ | Top-5 %d/5",
                 cosSim, sumE / Double(c.vocabSize), maxE, tM[0] == tR[0] ? "PASS" : "DIFF",
                 Set(tM).intersection(Set(tR)).count))
}

if let pText = optStr("--prompt") {
    let g = engine.generate(promptIds: engine.encodeGreedy(pText), maxNew: maxNew, temp: 0.7, topK: 30, repPen: 1.1)
    print(String(format: "\n[PROMPT | %.2f ms/tok]: %@", g.msPerTok, g.text))
} else {
    let g1 = engine.generate(promptIds: engine.refIds, maxNew: maxNew, temp: 0.7, topK: 30, repPen: 1.1)
    let g2 = engine.generate(promptIds: engine.engIds, maxNew: maxNew, temp: 0.7, topK: 30, repPen: 1.1)
    print(String(format: "\n[CODE | %.2f ms/tok]: %@", g1.msPerTok, String(g1.text.prefix(210))))
    print(String(format: "[ENG  | %.2f ms/tok]: %@", g2.msPerTok, String(g2.text.prefix(210))))
}

for w in 0..<16 { engine.step(tokenId: UInt32(w + 1), pos: w, runLMHead: true) }
var gpuFull = 0.0; let wF0 = CFAbsoluteTimeGetCurrent()
for t in 0..<benchTokens { gpuFull += engine.step(tokenId: UInt32((t * 37 + 13) % c.vocabSize), pos: t, runLMHead: true) }
let wallFull = (CFAbsoluteTimeGetCurrent() - wF0) * 1000.0
var gpuBlk = 0.0; let wB0 = CFAbsoluteTimeGetCurrent()
for t in 0..<benchTokens { gpuBlk += engine.step(tokenId: UInt32((t * 37 + 13) % c.vocabSize), pos: t, runLMHead: false) }
let wallBlk = (CFAbsoluteTimeGetCurrent() - wB0) * 1000.0

let fW = wallFull / Double(benchTokens), fG = gpuFull / Double(benchTokens)
let bW = wallBlk / Double(benchTokens), bG = gpuBlk / Double(benchTokens)
let lmMs = fG - bG
let effBW = Double(engine.linBytes) / (bG * 1e6)
let lmBW = Double(c.vocabSize * (c.d + (c.d / 32) * 2)) / (lmMs * 1e6)
print(String(format: "\nFull Decode (%dL + INT8 lm_head) : Wall %5.2f ms/tok (%5.1f tok/s) | GPU %5.2f ms/tok (%5.1f tok/s)", c.nLayers, fW, 1000/fW, fG, 1000/fG))
print(String(format: "Blocks Only (%dL Flash3b-LUT)    : Wall %5.2f ms/tok (%5.1f tok/s) | GPU %5.2f ms/tok (%5.1f tok/s) | %.1f GB/s", c.nLayers, bW, 1000/bW, bG, 1000/bG, effBW))
print(String(format: "INT8 lm_head (%d vocab)      : GPU  %5.2f ms/tok (%.1f GB/s)", c.vocabSize, lmMs, lmBW))
