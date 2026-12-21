import Foundation
import Metal

let metal1TSrc = #"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_atomic>
using namespace metal;

inline float gelu_tanh(float x) {
    float inner = clamp(0.7978845608f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}
inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline uint float_to_ordered_u32(float x) {
    uint u = as_type<uint>(x);
    uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

struct NormParams { uint n; };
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
        if (lane == 0) tg[0] = rsqrt(t / float(p.n) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg[0];
    for (uint i = tid; i < p.n; i += 256) y[i] = x[i] * inv * w[i];
}

struct ActiveNormParams { uint n_active_tiles; };
kernel void active_rmsnorm_f32(
    device float*       ff [[buffer(0)]],
    device const float* w  [[buffer(1)]],
    device const uint*  active_idx [[buffer(2)]],
    constant ActiveNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg[8];
    uint n = p.n_active_tiles * 32;
    float sq = 0.0f;
    for (uint i = tid; i < n; i += 256) sq += ff[i] * ff[i];
    sq = simd_sum(sq);
    if (lane == 0) tg[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float t = simd_sum((lane < 8) ? tg[lane] : 0.0f);
        if (lane == 0) tg[0] = rsqrt(t / float(n) + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg[0];
    for (uint i = tid; i < n; i += 256) {
        uint a = i >> 5, j = i & 31;
        ff[i] = ff[i] * inv * w[active_idx[a] * 32 + j];
    }
}

// 1T-Scale GPU Router (FP16 weights, 4-pass 8-bit Radix Select, ZERO CPU sync, <2 KB TG mem)
struct Router1TParams { uint d; uint bottleneck; uint n_tiles; uint n_shared; uint k_routed; float routed_scale; };

kernel void router_1t_down(
    device const float* h      [[buffer(0)]],
    device const half*  down_w [[buffer(1)]],
    device const float* code   [[buffer(2)]],
    device float*       z_raw  [[buffer(3)]],
    constant Router1TParams& p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg[8];
    device const half4* row4 = (device const half4*)(down_w + uint64_t(r) * p.d);
    device const float4* h4 = (device const float4*)h;
    uint d4 = p.d / 4;
    float4 acc4 = float4(0.0f);
    for (uint i = tid; i < d4; i += 256) acc4 += float4(row4[i]) * h4[i];
    float s = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
    if (lane == 0) tg[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8) ? tg[lane] : 0.0f);
        if (lane == 0) z_raw[r] = tot + code[r];
    }
}

kernel void router_1t_ln_silu(
    device const float* z_raw [[buffer(0)]],
    device const float* ln_w  [[buffer(1)]],
    device const float* ln_b  [[buffer(2)]],
    device float*       z     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float v0 = z_raw[lane], v1 = z_raw[lane + 32];
    float mean = simd_sum(v0 + v1) / 64.0f;
    float d0 = v0 - mean, d1 = v1 - mean;
    float inv = rsqrt(simd_sum(d0 * d0 + d1 * d1) / 64.0f + 1e-5f);
    z[lane]      = silu(d0 * inv * ln_w[lane] + ln_b[lane]);
    z[lane + 32] = silu(d1 * inv * ln_w[lane + 32] + ln_b[lane + 32]);
}

kernel void router_1t_up_scores(
    device const float* z          [[buffer(0)]],
    device const half*  up_w       [[buffer(1)]],
    device const float* up_b       [[buffer(2)]],
    device const float* bias       [[buffer(3)]],
    device float*       logits     [[buffer(4)]],
    device uint*        keys       [[buffer(5)]],
    device uint*        active_idx [[buffer(6)]],
    device float*       tile_gate  [[buffer(7)]],
    constant Router1TParams& p     [[buffer(8)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint gtid [[thread_position_in_grid]]
) {
    threadgroup float tg_z[64];
    if (tid < 64) tg_z[tid] = z[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gtid >= p.n_tiles) return;
    device const half4* row4 = (device const half4*)(up_w + uint64_t(gtid) * 64);
    float acc = up_b[gtid];
    for (uint b = 0; b < 16; ++b) {
        float4 wv = float4(row4[b]);
        uint bi = b * 4;
        acc += wv.x * tg_z[bi] + wv.y * tg_z[bi + 1] + wv.z * tg_z[bi + 2] + wv.w * tg_z[bi + 3];
    }
    logits[gtid] = acc;
    if (gtid < p.n_shared) {
        active_idx[gtid] = gtid;
        tile_gate[gtid] = 2.0f / (1.0f + exp(-acc));
    } else {
        uint j = gtid - p.n_shared;
        keys[j] = float_to_ordered_u32(acc + bias[j]);
    }
}

kernel void router_1t_radix_select(
    device const uint*  keys       [[buffer(0)]],
    device const float* logits     [[buffer(1)]],
    device uint*        active_idx [[buffer(2)]],
    device float*       tile_gate  [[buffer(3)]],
    constant Router1TParams& p     [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint tg_hist[256];
    threadgroup atomic_uint tg_strict_cnt;
    threadgroup atomic_uint tg_eq_cnt;
    threadgroup uint tg_prefix, tg_mask, tg_rem, tg_count_strict;

    uint n_routed = p.n_tiles - p.n_shared;
    if (tid == 0) {
        tg_prefix = 0u; tg_mask = 0u; tg_rem = p.k_routed;
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_eq_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pref = tg_prefix, mask = tg_mask;
        for (uint j = tid; j < n_routed; j += 256) {
            uint kj = keys[j];
            if ((kj & mask) == pref) {
                atomic_fetch_add_explicit(&tg_hist[(kj >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint cum = 0u, chosen_b = 0u, above = 0u, rem = tg_rem;
            for (int b = 255; b >= 0; --b) {
                uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
                if (cum + c >= rem) { chosen_b = uint(b); above = cum; break; }
                cum += c;
            }
            tg_rem = rem - above;
            tg_prefix = pref | (chosen_b << shift);
            tg_mask = mask | (0xFFu << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) tg_count_strict = p.k_routed - tg_rem;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint T_val = tg_prefix, c_strict = tg_count_strict;
    for (uint j = tid; j < n_routed; j += 256) {
        uint kj = keys[j];
        if (kj > T_val) {
            uint slot = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
            uint ti = p.n_shared + j;
            active_idx[p.n_shared + slot] = ti;
            tile_gate[p.n_shared + slot] = p.routed_scale / (1.0f + exp(-logits[ti]));
        } else if (kj == T_val) {
            uint slot = c_strict + atomic_fetch_add_explicit(&tg_eq_cnt, 1u, memory_order_relaxed);
            if (slot < p.k_routed) {
                uint ti = p.n_shared + j;
                active_idx[p.n_shared + slot] = ti;
                tile_gate[p.n_shared + slot] = p.routed_scale / (1.0f + exp(-logits[ti]));
            }
        }
    }
}

struct Pass1Params { uint n_in_active; };
kernel void flash3b_pass1_simd(
    device const float* x [[buffer(0)]],
    device const half*  B [[buffer(1)]],
    device half*        P [[buffer(2)]],
    constant Pass1Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  B_T[1024];
    threadgroup half  X_tg[1024];
    threadgroup float out_f[1024];
    uint k = tgid.x, a0 = tgid.y * 32;
    device const half* Bk = B + k * 1024;
    for (uint elem = tid; elem < 1024; elem += 128) {
        uint i = elem >> 5, j = elem & 31;
        B_T[j * 32 + i] = Bk[elem];
        X_tg[elem] = (a0 + i < p.n_in_active) ? half(x[(a0 + i) * 32 + j]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = 0; col < 32; col += 8) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA, mB;
            simdgroup_load(mA, X_tg + (sg * 8) * 32 + kk, 32);
            simdgroup_load(mB, B_T + kk * 32 + col, 32);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        simdgroup_store(acc, out_f + (sg * 8) * 32 + col, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint elem = tid; elem < 1024; elem += 128) {
        uint al = elem >> 5, i = elem & 31;
        if (a0 + al < p.n_in_active) P[((a0 + al) * 32 + k) * 32 + i] = half(out_f[elem]);
    }
}

struct Pass2Params {
    uint n_out_active; uint n_in_active; uint seed_stride_r; uint seed_stride_c;
    uint is_sparse_out; uint is_sparse_in; uint epilogue;
};
kernel void flash3b_pass2(
    device const uchar* seeds      [[buffer(0)]],
    device const half*  scales     [[buffer(1)]],
    device const half*  P          [[buffer(2)]],
    device const float* bias       [[buffer(3)]],
    device const uint*  active_idx [[buffer(4)]],
    device const float* tile_gate  [[buffer(5)]],
    device float*       out        [[buffer(6)]],
    constant Pass2Params& p        [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  s_tile[2][256];
    threadgroup float out_tile[256];
    uint r0 = tgid * 8, r_loc = tid >> 4, bk = tid & 15;
    bool valid_r = (r0 + r_loc) < p.n_out_active;
    uint r_phys_u = valid_r ? (p.is_sparse_out ? active_idx[r0 + r_loc] : (r0 + r_loc)) : 0;

    if (valid_r) {
        uint c0 = p.is_sparse_in ? active_idx[0] : 0;
        uint t0 = r_phys_u * p.seed_stride_r + c0 * p.seed_stride_c;
        uchar pk = seeds[t0 * 16 + bk]; half sc = scales[t0];
        s_tile[0][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
    } else {
        s_tile[0][r_loc * 32 + bk * 2 + 0] = 0.0h;
        s_tile[0][r_loc * 32 + bk * 2 + 1] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint a = 0; a < p.n_in_active; ++a) {
        uint cur = a & 1, nxt = cur ^ 1;
        if (a + 1 < p.n_in_active) {
            if (valid_r) {
                uint cn = p.is_sparse_in ? active_idx[a + 1] : (a + 1);
                uint tn = r_phys_u * p.seed_stride_r + cn * p.seed_stride_c;
                uchar pk = seeds[tn * 16 + bk]; half sc = scales[tn];
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = half(int(pk & 0x0Fu) - 8) * sc;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = half(int((pk >> 4) & 0x0Fu) - 8) * sc;
            } else {
                s_tile[nxt][r_loc * 32 + bk * 2 + 0] = 0.0h;
                s_tile[nxt][r_loc * 32 + bk * 2 + 1] = 0.0h;
            }
        }
        device const half* P_a = P + a * 1024 + sg * 8;
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA, mB;
            simdgroup_load(mA, s_tile[cur] + kk, 32);
            simdgroup_load(mB, P_a + kk * 32, 32);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, out_tile + sg * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint elem = tid; elem < 256; elem += 128) {
        uint rl = elem >> 5, col = elem & 31, r_slot = r0 + rl;
        if (r_slot < p.n_out_active) {
            uint rp = p.is_sparse_out ? active_idx[r_slot] : r_slot;
            float val = out_tile[elem] + bias[rp * 32 + col];
            if (p.epilogue == 1)      out[r_slot * 32 + col] += val;
            else if (p.epilogue == 2) out[r_slot * 32 + col] = gelu_tanh(val) * tile_gate[r_slot];
            else                      out[r_slot * 32 + col] = val;
        }
    }
}

struct AttnParams { uint pos; uint d; uint n_heads; uint head_dim; };
kernel void attention_kv_decode(
    device const float* qkv     [[buffer(0)]],
    device half*        k_cache [[buffer(1)]],
    device half*        v_cache [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant AttnParams& p      [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint base = h * p.head_dim;
    float qv[4], kv[4], vv[4], acc[4];
    for (uint c = 0; c < 4; ++c) {
        uint j = lane + c * 32;
        qv[c] = qkv[base + j];
        kv[c] = qkv[p.d + base + j];
        vv[c] = qkv[2 * p.d + base + j];
        acc[c] = 0.0f;
        k_cache[uint64_t(p.pos) * p.d + base + j] = half(kv[c]);
        v_cache[uint64_t(p.pos) * p.d + base + j] = half(vv[c]);
    }
    float inv_s = rsqrt(128.0f), m_max = -1e30f, l_sum = 0.0f;
    for (uint t = 0; t <= p.pos; ++t) {
        float dot = 0.0f;
        if (t < p.pos) {
            device const half* kt = k_cache + uint64_t(t) * p.d + base;
            for (uint c = 0; c < 4; ++c) dot += qv[c] * float(kt[lane + c * 32]);
        } else {
            for (uint c = 0; c < 4; ++c) dot += qv[c] * kv[c];
        }
        float sc = simd_sum(dot) * inv_s;
        float nm = max(m_max, sc), alpha = exp(m_max - nm), prob = exp(sc - nm);
        l_sum = l_sum * alpha + prob; m_max = nm;
        if (t < p.pos) {
            device const half* vt = v_cache + uint64_t(t) * p.d + base;
            for (uint c = 0; c < 4; ++c) acc[c] = acc[c] * alpha + prob * float(vt[lane + c * 32]);
        } else {
            for (uint c = 0; c < 4; ++c) acc[c] = acc[c] * alpha + prob * vv[c];
        }
    }
    float inv_l = 1.0f / l_sum;
    for (uint c = 0; c < 4; ++c) out[base + lane + c * 32] = acc[c] * inv_l;
}

// Active-Only Group-32 INT4 Dense Baseline (4.5 b/w exact DRAM traffic)
struct DenseINT4Params { uint out_f; uint in_f; };
kernel void dense_int4_matvec(
    device const uchar* packed [[buffer(0)]],
    device const half*  scales [[buffer(1)]],
    device const float* x      [[buffer(2)]],
    device float*       y      [[buffer(3)]],
    constant DenseINT4Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 8 + sg;
    if (row >= p.out_f) return;
    uint n_groups = p.in_f / 32;
    device const uchar* r_pk = packed + uint64_t(row) * (p.in_f / 2);
    device const half*  r_sc = scales + uint64_t(row) * n_groups;
    float sum = 0.0f;
    for (uint g = lane; g < n_groups; g += 32) {
        float sc = float(r_sc[g]);
        device const uchar* pk = r_pk + g * 16;
        device const float* xg = x + g * 32;
        float gs = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 16; ++k) {
            uchar b = pk[k];
            gs += float(int(b & 0x0Fu) - 8) * xg[k * 2 + 0];
            gs += float(int((b >> 4) & 0x0Fu) - 8) * xg[k * 2 + 1];
        }
        sum += gs * sc;
    }
    float res = simd_sum(sum);
    if (lane == 0) y[row] = res;
}
"""#

struct NormParams { var n: UInt32 }
struct ActiveNormParams { var nActiveTiles: UInt32 }
struct Router1TParams { var d: UInt32; var bottleneck: UInt32; var nTiles: UInt32; var nShared: UInt32; var kRouted: UInt32; var routedScale: Float }
struct Pass1Params { var nInActive: UInt32 }
struct Pass2Params { var nOutActive: UInt32; var nInActive: UInt32; var seedStrideR: UInt32; var seedStrideC: UInt32; var isSparseOut: UInt32; var isSparseIn: UInt32; var epilogue: UInt32 }
struct AttnParams { var pos: UInt32; var d: UInt32; var nHeads: UInt32; var headDim: UInt32 }
struct DenseINT4Params { var outF: UInt32; var inF: UInt32 }

let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let lib = try dev.makeLibrary(source: metal1TSrc, options: nil)
func mkP(_ n: String) throws -> MTLComputePipelineState { try dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func mkBuf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: bytes, options: .storageModeShared)! }

func fillU64(_ buf: MTLBuffer, seed: UInt64 = 0x12345678ABCDEF01) {
    let n = buf.length / 8
    let ptr = buf.contents().assumingMemoryBound(to: UInt64.self)
    var s = seed
    for i in 0..<n { s &+= 0x9E3779B97F4A7C15; var z = s; z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9; ptr[i] = z ^ (z >> 27) }
}
func fillF16(_ buf: MTLBuffer, bits: UInt16) {
    let ptr = buf.contents().assumingMemoryBound(to: UInt16.self)
    for i in 0..<(buf.length / 2) { ptr[i] = bits }
}
func fillF32(_ buf: MTLBuffer, _ val: Float) {
    let ptr = buf.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(buf.length / 4) { ptr[i] = val }
}

// 1T Block Dimensions: 55 layers ~= 1.004T eff params, 17.65 GB INT4 seeds
let d = 16384, ff = 32 * d, nD = d / 32, nTiles = ff / 32 // 512, 16384
let nShared = 512, kRouted = 1536, nAct = nShared + kRouted, nRouted = nTiles - nShared // 2048, 15872
let bottleneck = 64, nHeads = 128, headDim = 128, maxSeq = 512

print("============================================================================================")
print("Flash3b Native 1T-Dimension Full-Block Benchmark | GPU: \(dev.name)")
print("Block: d=\(d), ff=\(ff) (32x), Active=\(nAct)/\(nTiles) tiles (12.5%) | 55L = 1.004T eff, 17.65 GB seeds")
print("Allocating real 18.25B-eff block (320.9 MB INT4 seeds + 4.2 MB FP16 router)...")
print("============================================================================================")

// Flash3b 1T Block Buffers
let qkvSeeds = mkBuf(3 * nD * nD * 16), qkvSc = mkBuf(3 * nD * nD * 2)
let prjSeeds = mkBuf(nD * nD * 16),     prjSc = mkBuf(nD * nD * 2)
let fc1Seeds = mkBuf(nTiles * nD * 16), fc1Sc = mkBuf(nTiles * nD * 2)
let fc2Seeds = mkBuf(nD * nTiles * 16), fc2Sc = mkBuf(nD * nTiles * 2)
let bases = (0..<4).map { _ in mkBuf(32 * 1024 * 2) }
let rDownW = mkBuf(bottleneck * d * 2), rUpW = mkBuf(nTiles * bottleneck * 2)
let rCode = mkBuf(bottleneck * 4), rLnW = mkBuf(bottleneck * 4), rLnB = mkBuf(bottleneck * 4)
let rUpB = mkBuf(nTiles * 4), rBias = mkBuf(nRouted * 4)
let lnW = mkBuf(d * 4), sublnFfnW = mkBuf(ff * 4), biasBig = mkBuf(ff * 4)

let xBuf = mkBuf(d * 4), normBuf = mkBuf(d * 4), qkvBuf = mkBuf(3 * d * 4)
let attnBuf = mkBuf(d * 4), ffBuf = mkBuf(nAct * 32 * 4), pBuf = mkBuf(nAct * 32 * 32 * 2)
let zRaw = mkBuf(bottleneck * 4), zBuf = mkBuf(bottleneck * 4)
let rLogits = mkBuf(nTiles * 4), rKeys = mkBuf(nRouted * 4)
let actIdx = mkBuf(nAct * 4), tileGate = mkBuf(nAct * 4)
let kCache = mkBuf(maxSeq * d * 2), vCache = mkBuf(maxSeq * d * 2)

for (i, b) in [qkvSeeds, prjSeeds, fc1Seeds, fc2Seeds].enumerated() { fillU64(b, seed: UInt64(100 + i)) }
for b in [qkvSc, prjSc, fc1Sc, fc2Sc] { fillF16(b, bits: 0x1819) } // ~0.002 FP16
for b in bases { fillF16(b, bits: 0x211F) }                         // ~0.01 FP16
fillF16(rDownW, bits: 0x1819); fillF16(rUpW, bits: 0x1819)
fillF32(rLnW, 1.0); fillF32(lnW, 1.0); fillF32(sublnFfnW, 1.0)
fillF32(xBuf, 0.05)

let pRMS = try mkP("rmsnorm_f32"), pActRMS = try mkP("active_rmsnorm_f32")
let pRDown = try mkP("router_1t_down"), pRLN = try mkP("router_1t_ln_silu")
let pRUp = try mkP("router_1t_up_scores"), pRRadix = try mkP("router_1t_radix_select")
let pP1 = try mkP("flash3b_pass1_simd"), pP2 = try mkP("flash3b_pass2")
let pAttn = try mkP("attention_kv_decode"), pDense = try mkP("dense_int4_matvec")

func encP1(_ enc: MTLComputeCommandEncoder, _ x: MTLBuffer, _ B: MTLBuffer, _ nIn: Int) {
    var pp = Pass1Params(nInActive: UInt32(nIn))
    enc.setComputePipelineState(pP1)
    enc.setBuffer(x, offset: 0, index: 0); enc.setBuffer(B, offset: 0, index: 1)
    enc.setBuffer(pBuf, offset: 0, index: 2); enc.setBytes(&pp, length: 4, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: 32, height: (nIn + 31) / 32, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}
func encP2(_ enc: MTLComputeCommandEncoder, _ s: MTLBuffer, _ sc: MTLBuffer, _ nOut: Int, _ nIn: Int, _ sr: Int, _ scc: Int, _ spOut: Bool, _ spIn: Bool, _ ep: UInt32, _ out: MTLBuffer) {
    var pp = Pass2Params(nOutActive: UInt32(nOut), nInActive: UInt32(nIn), seedStrideR: UInt32(sr), seedStrideC: UInt32(scc), isSparseOut: spOut ? 1 : 0, isSparseIn: spIn ? 1 : 0, epilogue: ep)
    enc.setComputePipelineState(pP2)
    enc.setBuffer(s, offset: 0, index: 0); enc.setBuffer(sc, offset: 0, index: 1)
    enc.setBuffer(pBuf, offset: 0, index: 2); enc.setBuffer(biasBig, offset: 0, index: 3)
    enc.setBuffer(actIdx, offset: 0, index: 4); enc.setBuffer(tileGate, offset: 0, index: 5)
    enc.setBuffer(out, offset: 0, index: 6); enc.setBytes(&pp, length: MemoryLayout<Pass2Params>.stride, index: 7)
    enc.dispatchThreadgroups(MTLSize(width: (nOut + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}
func timeCB(_ body: (MTLComputeCommandEncoder) -> Void) -> Double {
    let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    body(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
}

func runStageBench(kvPos: Int, iters: Int = 15) {
    var tAttn = 0.0, tRtr = 0.0, tFFN = 0.0, tTot = 0.0
    for _ in 0..<iters {
        tAttn += timeCB { enc in
            var np = NormParams(n: UInt32(d))
            enc.setComputePipelineState(pRMS)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(lnW, offset: 0, index: 1)
            enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encP1(enc, normBuf, bases[0], nD)
            encP2(enc, qkvSeeds, qkvSc, 3 * nD, nD, nD, 1, false, false, 0, qkvBuf)
            var ap = AttnParams(pos: UInt32(kvPos), d: UInt32(d), nHeads: UInt32(nHeads), headDim: UInt32(headDim))
            enc.setComputePipelineState(pAttn)
            enc.setBuffer(qkvBuf, offset: 0, index: 0); enc.setBuffer(kCache, offset: 0, index: 1)
            enc.setBuffer(vCache, offset: 0, index: 2); enc.setBuffer(attnBuf, offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encP1(enc, attnBuf, bases[1], nD)
            encP2(enc, prjSeeds, prjSc, nD, nD, nD, 1, false, false, 1, xBuf)
        }
        tRtr += timeCB { enc in
            var rp = Router1TParams(d: UInt32(d), bottleneck: UInt32(bottleneck), nTiles: UInt32(nTiles), nShared: UInt32(nShared), kRouted: UInt32(kRouted), routedScale: 1.15)
            enc.setComputePipelineState(pRDown)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(rDownW, offset: 0, index: 1)
            enc.setBuffer(rCode, offset: 0, index: 2); enc.setBuffer(zRaw, offset: 0, index: 3)
            enc.setBytes(&rp, length: MemoryLayout<Router1TParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: bottleneck, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pRLN)
            enc.setBuffer(zRaw, offset: 0, index: 0); enc.setBuffer(rLnW, offset: 0, index: 1)
            enc.setBuffer(rLnB, offset: 0, index: 2); enc.setBuffer(zBuf, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.setComputePipelineState(pRUp)
            enc.setBuffer(zBuf, offset: 0, index: 0); enc.setBuffer(rUpW, offset: 0, index: 1)
            enc.setBuffer(rUpB, offset: 0, index: 2); enc.setBuffer(rBias, offset: 0, index: 3)
            enc.setBuffer(rLogits, offset: 0, index: 4); enc.setBuffer(rKeys, offset: 0, index: 5)
            enc.setBuffer(actIdx, offset: 0, index: 6); enc.setBuffer(tileGate, offset: 0, index: 7)
            enc.setBytes(&rp, length: MemoryLayout<Router1TParams>.stride, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: nTiles / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pRRadix)
            enc.setBuffer(rKeys, offset: 0, index: 0); enc.setBuffer(rLogits, offset: 0, index: 1)
            enc.setBuffer(actIdx, offset: 0, index: 2); enc.setBuffer(tileGate, offset: 0, index: 3)
            enc.setBytes(&rp, length: MemoryLayout<Router1TParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        tFFN += timeCB { enc in
            encP1(enc, xBuf, bases[2], nD)
            encP2(enc, fc1Seeds, fc1Sc, nAct, nD, nD, 1, true, false, 2, ffBuf)
            var anp = ActiveNormParams(nActiveTiles: UInt32(nAct))
            enc.setComputePipelineState(pActRMS)
            enc.setBuffer(ffBuf, offset: 0, index: 0); enc.setBuffer(sublnFfnW, offset: 0, index: 1)
            enc.setBuffer(actIdx, offset: 0, index: 2); enc.setBytes(&anp, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encP1(enc, ffBuf, bases[3], nAct)
            encP2(enc, fc2Seeds, fc2Sc, nD, nAct, 1, nD, false, true, 1, xBuf)
        }
        tTot += timeCB { enc in
            var np = NormParams(n: UInt32(d))
            enc.setComputePipelineState(pRMS)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(lnW, offset: 0, index: 1)
            enc.setBuffer(normBuf, offset: 0, index: 2); enc.setBytes(&np, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encP1(enc, normBuf, bases[0], nD)
            encP2(enc, qkvSeeds, qkvSc, 3 * nD, nD, nD, 1, false, false, 0, qkvBuf)
            var ap = AttnParams(pos: UInt32(kvPos), d: UInt32(d), nHeads: UInt32(nHeads), headDim: UInt32(headDim))
            enc.setComputePipelineState(pAttn)
            enc.setBuffer(qkvBuf, offset: 0, index: 0); enc.setBuffer(kCache, offset: 0, index: 1)
            enc.setBuffer(vCache, offset: 0, index: 2); enc.setBuffer(attnBuf, offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: nHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encP1(enc, attnBuf, bases[1], nD)
            encP2(enc, prjSeeds, prjSc, nD, nD, nD, 1, false, false, 1, xBuf)
            var rp = Router1TParams(d: UInt32(d), bottleneck: UInt32(bottleneck), nTiles: UInt32(nTiles), nShared: UInt32(nShared), kRouted: UInt32(kRouted), routedScale: 1.15)
            enc.setComputePipelineState(pRDown)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(rDownW, offset: 0, index: 1)
            enc.setBuffer(rCode, offset: 0, index: 2); enc.setBuffer(zRaw, offset: 0, index: 3)
            enc.setBytes(&rp, length: MemoryLayout<Router1TParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: bottleneck, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pRLN)
            enc.setBuffer(zRaw, offset: 0, index: 0); enc.setBuffer(rLnW, offset: 0, index: 1)
            enc.setBuffer(rLnB, offset: 0, index: 2); enc.setBuffer(zBuf, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.setComputePipelineState(pRUp)
            enc.setBuffer(zBuf, offset: 0, index: 0); enc.setBuffer(rUpW, offset: 0, index: 1)
            enc.setBuffer(rUpB, offset: 0, index: 2); enc.setBuffer(rBias, offset: 0, index: 3)
            enc.setBuffer(rLogits, offset: 0, index: 4); enc.setBuffer(rKeys, offset: 0, index: 5)
            enc.setBuffer(actIdx, offset: 0, index: 6); enc.setBuffer(tileGate, offset: 0, index: 7)
            enc.setBytes(&rp, length: MemoryLayout<Router1TParams>.stride, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: nTiles / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pRRadix)
            enc.setBuffer(rKeys, offset: 0, index: 0); enc.setBuffer(rLogits, offset: 0, index: 1)
            enc.setBuffer(actIdx, offset: 0, index: 2); enc.setBuffer(tileGate, offset: 0, index: 3)
            enc.setBytes(&rp, length: MemoryLayout<Router1TParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encP1(enc, xBuf, bases[2], nD)
            encP2(enc, fc1Seeds, fc1Sc, nAct, nD, nD, 1, true, false, 2, ffBuf)
            var anp = ActiveNormParams(nActiveTiles: UInt32(nAct))
            enc.setComputePipelineState(pActRMS)
            enc.setBuffer(ffBuf, offset: 0, index: 0); enc.setBuffer(sublnFfnW, offset: 0, index: 1)
            enc.setBuffer(actIdx, offset: 0, index: 2); enc.setBytes(&anp, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encP1(enc, ffBuf, bases[3], nAct)
            encP2(enc, fc2Seeds, fc2Sc, nD, nAct, 1, nD, false, true, 1, xBuf)
        }
    }
    let a = tAttn / Double(iters), r = tRtr / Double(iters), f = tFFN / Double(iters), tot = tTot / Double(iters)
    let proj55 = tot * 55.0
    print(String(format: "\n[Flash3b 1T Block @ KV=%3d] Full Block: %5.2f ms | Attn: %4.2f ms | RadixRtr: %4.2f ms | FFN: %4.2f ms | 55L (1.004T): %6.1f ms/tok (%4.1f tok/s)",
                 kvPos, tot, a, r, f, proj55, 1000.0 / proj55))
}

// Warmup & run KV=64 and KV=512
for _ in 0..<2 { _ = timeCB { enc in encP1(enc, xBuf, bases[2], nD) } }
runStageBench(kvPos: 64, iters: 15)
runStageBench(kvPos: 450, iters: 10)

let xp = xBuf.contents().assumingMemoryBound(to: Float.self)
let finite = (0..<d).allSatisfy { xp[$0].isFinite }
let idxP = actIdx.contents().assumingMemoryBound(to: UInt32.self)
let uniq = Set((0..<nAct).map { idxP[$0] }).count
print("Sanity: xBuf finite=\(finite) | RadixRouter unique active tiles=\(uniq)/\(nAct)")

// Active-Only Group-32 INT4 Dense Baseline (3.22B active params = 1.81 GB / block)
print("\nBenchmarking Active-Only Dense INT4 Baseline (4.5 b/w, 1,812 MB / block)...")
let qkvDP = mkBuf(3 * d * d / 2), qkvDS = mkBuf(3 * d * (d / 32) * 2)
let prjDP = mkBuf(d * d / 2),     prjDS = mkBuf(d * (d / 32) * 2)
let fc1DP = mkBuf((nAct * 32) * d / 2), fc1DS = mkBuf((nAct * 32) * (d / 32) * 2)
let fc2DP = mkBuf(d * (nAct * 32) / 2), fc2DS = mkBuf(d * (nAct) * 2)
let yDense = mkBuf((nAct * 32) * 4)
fillF16(qkvDS, bits: 0x1819); fillF16(prjDS, bits: 0x1819); fillF16(fc1DS, bits: 0x1819); fillF16(fc2DS, bits: 0x1819)

func encDense(_ enc: MTLComputeCommandEncoder, _ pk: MTLBuffer, _ sc: MTLBuffer, _ x: MTLBuffer, _ y: MTLBuffer, _ outF: Int, _ inF: Int) {
    var dp = DenseINT4Params(outF: UInt32(outF), inF: UInt32(inF))
    enc.setComputePipelineState(pDense)
    enc.setBuffer(pk, offset: 0, index: 0); enc.setBuffer(sc, offset: 0, index: 1)
    enc.setBuffer(x, offset: 0, index: 2); enc.setBuffer(y, offset: 0, index: 3)
    enc.setBytes(&dp, length: 8, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: (outF + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}
var dTot = 0.0
for i in 0..<6 {
    let ms = timeCB { enc in
        encDense(enc, qkvDP, qkvDS, xBuf, qkvBuf, 3 * d, d)
        encDense(enc, prjDP, prjDS, xBuf, attnBuf, d, d)
        encDense(enc, fc1DP, fc1DS, xBuf, yDense, nAct * 32, d)
        encDense(enc, fc2DP, fc2DS, yDense, normBuf, d, nAct * 32)
    }
    if i >= 1 { dTot += ms }
}
let dAvg = dTot / 5.0
let effBW = 1.81194 / (dAvg / 1000.0)
print(String(format: "[Dense INT4 Active-Only] 4 MatVecs: %5.2f ms/blk (%.1f GB/s) | 55L: %6.1f ms/tok (%4.2f tok/s)",
             dAvg, effBW, dAvg * 55.0, 1000.0 / (dAvg * 55.0)))