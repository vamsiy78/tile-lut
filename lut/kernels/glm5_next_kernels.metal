#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MhcP {
    uint T;
    uint D;
    uint sinkhornIters;
    float rmsEps;
    float hcEps;
    uint pad0;
};

struct KdaConvP {
    uint T;
    uint C;
    uint Ksz;
    uint pad0;
};

struct KdaGateP {
    uint T;
    uint H;
    uint Dh;
    float lowerBound;
};

struct KdaRecP {
    uint T;
    uint H;
    uint Dh;
    float scale;
};

struct KdaNormP {
    uint T;
    uint H;
    uint Dh;
    float eps;
};

struct MlaAbsP {
    uint T;
    uint H;
    uint dHead;   // 256
    uint rKV;     // 512
    uint maxSeq;
    uint nSel;    // number of valid indices (or dense seqLen if useIdx==0)
    uint useIdx;  // 0 = dense causal [0..pos], 1 = sparse topk indices
    float scale;  // 1/sqrt(256) = 0.0625
};

struct KPoolP {
    uint nGroups;
    uint nHeads;   // 32
    uint hd;       // 128
    uint kpool;    // 4
    float qScale;  // 1/sqrt(128)
    float wScale;  // 1/sqrt(32)
    uint pad0;
    uint pad1;
};

struct RouterP {
    uint T;
    uint D;
    uint nExp;     // 288
    uint topK;     // 8
    float scale;   // 2.5
    uint pad0;
};

struct SavqP {
    uint M;
    uint K;
    uint T;
    uint pad0;
};

struct FwhtP {
    uint T;
    uint K;
    uint pad0;
    uint pad1;
};

// ============================================================================
// 1. 4-Stream Manifold-Constrained Hyper-Connections (mHC, 20-iter Sinkhorn)
// ============================================================================
kernel void mhc_pre_sinkhorn(
    device const float* H        [[buffer(0)]], // [T, 4, D]
    device const float* fnW      [[buffer(1)]], // [24, 4*D]
    device const float* baseB    [[buffer(2)]], // [24]
    device const float* sc3      [[buffer(3)]], // [3]
    device float*       outX     [[buffer(4)]], // [T, D] collapsed input
    device float*       outPost  [[buffer(5)]], // [T, 4]
    device float*       outComb  [[buffer(6)]], // [T, 16] row-major [4, 4]
    constant MhcP&      p        [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]  // t in [0..T-1]
) {
    uint tid = sg_id * 32u + lane; // 256 threads
    uint D4 = p.D * 4u;
    device const float* ht = H + uint64_t(tgid) * D4;

    // 1. Unweighted RMSNorm over flattened [4*D]
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float v = ht[i];
        ss = fma(v, v, ss);
    }
    ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
    threadgroup float red[8];
    if (lane == 0u) red[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) tot += red[g];
        invRms = rsqrt(tot / float(D4) + p.rmsEps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scNorm = invRms;

    // 2. Project flattened normed streams -> 24 outputs (each of 8 warps computes 3 rows!)
    threadgroup float proj24[24];
    for (uint r = sg_id; r < 24u; r += 8u) {
        device const float* wr = fnW + uint64_t(r) * D4;
        float acc = 0.0f;
        for (uint i = lane; i < D4; i += 32u) {
            acc = fma(ht[i] * scNorm, wr[i], acc);
        }
        acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 8u); acc += simd_shuffle_xor(acc, 16u);
        if (lane == 0u) proj24[r] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. pre, post, softmax(comb) + 20-iter Sinkhorn-Knopp on thread 0 (tiny 4x4!)
    threadgroup float pre4[4];
    if (tid == 0u) {
        float sPre = sc3[0], sPost = sc3[1], sComb = sc3[2];
        for (uint i = 0u; i < 4u; ++i) {
            pre4[i] = (1.0f / (1.0f + exp(-(proj24[i] * sPre + baseB[i])))) + p.hcEps;
            outPost[tgid * 4u + i] = 2.0f / (1.0f + exp(-(proj24[4u + i] * sPost + baseB[4u + i])));
        }
        float c[16];
        for (uint r = 0u; r < 4u; ++r) {
            float mx = -1e30f;
            for (uint j = 0u; j < 4u; ++j) {
                float v = proj24[8u + r * 4u + j] * sComb + baseB[8u + r * 4u + j];
                c[r * 4u + j] = v;
                mx = max(mx, v);
            }
            float es = 0.0f;
            for (uint j = 0u; j < 4u; ++j) { c[r * 4u + j] = exp(c[r * 4u + j] - mx); es += c[r * 4u + j]; }
            for (uint j = 0u; j < 4u; ++j) { c[r * 4u + j] = (c[r * 4u + j] / es) + p.hcEps; }
        }
        // First col-norm (dim=-2)
        for (uint j = 0u; j < 4u; ++j) {
            float cs = c[0*4+j] + c[1*4+j] + c[2*4+j] + c[3*4+j] + p.hcEps;
            for (uint r = 0u; r < 4u; ++r) c[r * 4u + j] /= cs;
        }
        // (sinkhornIters - 1) alternating row-norm (dim=-1) then col-norm (dim=-2)
        for (uint it = 0u; it < p.sinkhornIters - 1u; ++it) {
            for (uint r = 0u; r < 4u; ++r) {
                float rs = c[r*4+0] + c[r*4+1] + c[r*4+2] + c[r*4+3] + p.hcEps;
                for (uint j = 0u; j < 4u; ++j) c[r * 4u + j] /= rs;
            }
            for (uint j = 0u; j < 4u; ++j) {
                float cs = c[0*4+j] + c[1*4+j] + c[2*4+j] + c[3*4+j] + p.hcEps;
                for (uint r = 0u; r < 4u; ++r) c[r * 4u + j] /= cs;
            }
        }
        for (uint k = 0u; k < 16u; ++k) outComb[tgid * 16u + k] = c[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Collapse 4 streams -> outX[t, D]
    float p0 = pre4[0], p1 = pre4[1], p2 = pre4[2], p3 = pre4[3];
    device float* ox = outX + uint64_t(tgid) * p.D;
    for (uint d = tid; d < p.D; d += 256u) {
        ox[d] = p0 * ht[0u * p.D + d] + p1 * ht[1u * p.D + d] + p2 * ht[2u * p.D + d] + p3 * ht[3u * p.D + d];
    }
}

kernel void mhc_post_mix(
    device float*       H       [[buffer(0)]], // [T, 4, D] updated in-place
    device const float* blockY  [[buffer(1)]], // [T, D]
    device const float* post4   [[buffer(2)]], // [T, 4]
    device const float* comb16  [[buffer(3)]], // [T, 16]
    constant MhcP&      p       [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]      // (d, t)
) {
    uint d = gid.x, t = gid.y;
    if (d >= p.D || t >= p.T) return;
    device float* ht = H + uint64_t(t) * (4u * p.D);
    float r0 = ht[0u * p.D + d], r1 = ht[1u * p.D + d], r2 = ht[2u * p.D + d], r3 = ht[3u * p.D + d];
    float yv = blockY[uint64_t(t) * p.D + d];
    device const float* po = post4  + t * 4u;
    device const float* cm = comb16 + t * 16u;
    // comb^T @ residual: out[i] = post[i]*y + sum_j comb[j*4 + i] * r[j]
    for (uint i = 0u; i < 4u; ++i) {
        float mix = cm[0u * 4u + i] * r0 + cm[1u * 4u + i] * r1 + cm[2u * 4u + i] * r2 + cm[3u * 4u + i] * r3;
        ht[i * p.D + d] = po[i] * yv + mix;
    }
}

// ============================================================================
// 2. KDA (Kimi Delta Attention): Causal Conv1D + ForgetGate + 16KB SRAM Delta Recurrence + Gated RMSNorm
// ============================================================================
kernel void kda_causal_conv1d_silu(
    device const float* xIn   [[buffer(0)]], // [T, C]
    device const float* wConv [[buffer(1)]], // [C, 4]
    device float*       state [[buffer(2)]], // [C, 3] rolling last-3 history
    device float*       yOut  [[buffer(3)]], // [T, C]
    constant KdaConvP&  p     [[buffer(4)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.C) return;
    float s0 = state[c * 3u + 0u];
    float s1 = state[c * 3u + 1u];
    float s2 = state[c * 3u + 2u];
    float w0 = wConv[c * 4u + 0u], w1 = wConv[c * 4u + 1u], w2 = wConv[c * 4u + 2u], w3 = wConv[c * 4u + 3u];
    for (uint t = 0u; t < p.T; ++t) {
        float xt = xIn[uint64_t(t) * p.C + c];
        float v  = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
        yOut[uint64_t(t) * p.C + c] = v / (1.0f + exp(-v)); // SiLU
        s0 = s1; s1 = s2; s2 = xt;
    }
    state[c * 3u + 0u] = s0;
    state[c * 3u + 1u] = s1;
    state[c * 3u + 2u] = s2;
}

kernel void kda_forget_gate(
    device const float* fProj  [[buffer(0)]], // [T, H*Dh]
    device const float* dtBias [[buffer(1)]], // [H*Dh]
    device const float* Alog   [[buffer(2)]], // [H]
    device float*       gOut   [[buffer(3)]], // [T, H*Dh]
    constant KdaGateP&  p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]     // (idx in H*Dh, t)
) {
    uint C = p.H * p.Dh;
    uint idx = gid.x, t = gid.y;
    if (idx >= C || t >= p.T) return;
    uint h = idx / p.Dh;
    float g = fProj[uint64_t(t) * C + idx] + dtBias[idx];
    float decay = exp(Alog[h]);
    gOut[uint64_t(t) * C + idx] = p.lowerBound * (1.0f / (1.0f + exp(-(decay * g))));
}

// 16 KB Threadgroup-SRAM Resident KDA Delta Recurrence!
// Grid: (4 column-tiles of 32 cols, H=64 heads) = 256 threadgroups x 128 threads
// Loads S[h, 128, 32] ONCE from DRAM, runs ALL T tokens inside SRAM, stores ONCE!
kernel void kda_recurrent_sram(
    device const float* Q    [[buffer(0)]], // [T, H, 128]
    device const float* K    [[buffer(1)]], // [T, H, 128]
    device const float* V    [[buffer(2)]], // [T, H, 128]
    device const float* G    [[buffer(3)]], // [T, H, 128] (log-decay <= 0)
    device const float* Beta [[buffer(4)]], // [T, H] (already sigmoided)
    device float*       S    [[buffer(5)]], // [H, 128, 128] FP32 recurrent state (in-place!)
    device float*       Out  [[buffer(6)]], // [T, H, 128]
    constant KdaRecP&   p    [[buffer(7)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]] // (colTile in 0..3, h in 0..H-1)
) {
    uint tid = sg_id * 32u + lane; // 128 threads (4 warps)
    uint c0 = tgid.x * 32u;
    uint h  = tgid.y;
    uint c  = c0 + lane;

    threadgroup float S_sh[128 * 32]; // 16 KB SRAM!
    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float eg_sh[128];
    threadgroup float red_sh[4 * 32];
    threadgroup float delta_sh[32];
    threadgroup float normRed[4];

    device float* Sh = S + uint64_t(h) * 16384u;
    uint rStart = sg_id * 32u;

    // 1. Coalesced load of S[h, 0..127, c0..c0+31] into 16 KB SRAM
    for (uint r = rStart; r < rStart + 32u; ++r) {
        S_sh[r * 32u + lane] = Sh[r * 128u + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hdStr = p.H * 128u;
    for (uint t = 0u; t < p.T; ++t) {
        uint base = t * hdStr + h * 128u;
        float qv = Q[base + tid];
        float kv = K[base + tid];
        eg_sh[tid] = exp(G[base + tid]);

        // L2-norm Q and K in FP32 (eps=1e-6) across 128 threads
        float qs = qv * qv;
        qs += simd_shuffle_xor(qs, 1u); qs += simd_shuffle_xor(qs, 2u);
        qs += simd_shuffle_xor(qs, 4u); qs += simd_shuffle_xor(qs, 8u); qs += simd_shuffle_xor(qs, 16u);
        if (lane == 0u) normRed[sg_id] = qs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float invQ = rsqrt(normRed[0] + normRed[1] + normRed[2] + normRed[3] + 1e-6f) * p.scale;
        q_sh[tid] = qv * invQ;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ks = kv * kv;
        ks += simd_shuffle_xor(ks, 1u); ks += simd_shuffle_xor(ks, 2u);
        ks += simd_shuffle_xor(ks, 4u); ks += simd_shuffle_xor(ks, 8u); ks += simd_shuffle_xor(ks, 16u);
        if (lane == 0u) normRed[sg_id] = ks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float invK = rsqrt(normRed[0] + normRed[1] + normRed[2] + normRed[3] + 1e-6f);
        k_sh[tid] = kv * invK;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: decay S and compute kv_mem[c] = sum_r S[r, c] * k[r]
        float kvAcc = 0.0f;
        for (uint r = rStart; r < rStart + 32u; ++r) {
            float s = S_sh[r * 32u + lane] * eg_sh[r];
            S_sh[r * 32u + lane] = s;
            kvAcc = fma(s, k_sh[r], kvAcc);
        }
        red_sh[sg_id * 32u + lane] = kvAcc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float kvMem = red_sh[0u * 32u + lane] + red_sh[1u * 32u + lane]
                        + red_sh[2u * 32u + lane] + red_sh[3u * 32u + lane];
            float vVal = V[base + c];
            float bVal = Beta[t * p.H + h];
            delta_sh[lane] = (vVal - kvMem) * bVal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: rank-1 delta update S[r, c] += k[r] * delta[c], and output o[c] = sum_r S[r, c] * q[r]
        float dVal = delta_sh[lane];
        float oAcc = 0.0f;
        for (uint r = rStart; r < rStart + 32u; ++r) {
            float s = fma(k_sh[r], dVal, S_sh[r * 32u + lane]);
            S_sh[r * 32u + lane] = s;
            oAcc = fma(s, q_sh[r], oAcc);
        }
        red_sh[sg_id * 32u + lane] = oAcc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            Out[base + c] = red_sh[0u * 32u + lane] + red_sh[1u * 32u + lane]
                          + red_sh[2u * 32u + lane] + red_sh[3u * 32u + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store updated S back to DRAM ONCE
    for (uint r = rStart; r < rStart + 32u; ++r) {
        Sh[r * 128u + c] = S_sh[r * 32u + lane];
    }
}

kernel void kda_rmsnorm_gated(
    device const float* x    [[buffer(0)]], // [T, H, 128]
    device const float* gate [[buffer(1)]], // [T, H, 128]
    device const float* w    [[buffer(2)]], // [128]
    device float*       out  [[buffer(3)]], // [T, H, 128]
    constant KdaNormP&  p    [[buffer(4)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]] // (h, t)
) {
    uint base = (tgid.y * p.H + tgid.x) * p.Dh;
    float v[4];
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        v[i] = x[base + d];
        ss = fma(v[i], v[i], ss);
    }
    ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
    float inv = rsqrt(ss / float(p.Dh) + p.eps);
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane + i * 32u;
        float g = gate[base + d];
        out[base + d] = (v[i] * inv * w[d]) * (1.0f / (1.0f + exp(-g)));
    }
}

// ============================================================================
// 3. KPool-DSA: Key-Pool Compression + Indexer Scoring + Absorbed NoPE MLA (512-dim KV!)
// ============================================================================
kernel void kpool_compress_groups(
    device const float* keys  [[buffer(0)]], // [nGroups * 4, 128]
    device const float* gates [[buffer(1)]], // [nGroups * 4, 128]
    device const float* ape   [[buffer(2)]], // [4, 128]
    device float*       kPool [[buffer(3)]], // [nGroups, 128]
    constant KPoolP&    p     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]    // (d in 0..127, g in 0..nGroups-1)
) {
    uint d = gid.x, g = gid.y;
    if (d >= p.hd || g >= p.nGroups) return;
    float lg[4];
    float mx = -1e30f;
    for (uint j = 0u; j < 4u; ++j) {
        float v = gates[(g * 4u + j) * p.hd + d] + ape[j * p.hd + d];
        lg[j] = v;
        mx = max(mx, v);
    }
    float es = 0.0f;
    for (uint j = 0u; j < 4u; ++j) { lg[j] = exp(lg[j] - mx); es += lg[j]; }
    float acc = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        acc = fma(lg[j] / es, keys[(g * 4u + j) * p.hd + d], acc);
    }
    kPool[g * p.hd + d] = acc;
}

// Indexer score[t, g] = sum_{h=0..31} (w[t, h] * 1/sqrt(32)) * ReLU(dot(q[t, h, :], kPool[g, :]) / sqrt(128))
kernel void kpool_index_score(
    device const float* qIdx   [[buffer(0)]], // [T, 32, 128]
    device const float* wIdx   [[buffer(1)]], // [T, 32]
    device const float* kPool  [[buffer(2)]], // [nGroups, 128]
    device float*       scores [[buffer(3)]], // [T, nGroups]
    constant KPoolP&    p      [[buffer(4)]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]] // (g, t)
) {
    uint g = tgid.x, t = tgid.y;
    if (g >= p.nGroups) return;
    // 4 warps (128 threads), each warp processes 8 heads (32 heads total)
    device const float* kp = kPool + uint64_t(g) * 128u;
    float localSum = 0.0f;
    for (uint h = sg_id; h < p.nHeads; h += 4u) {
        device const float* qh = qIdx + (uint64_t(t) * p.nHeads + h) * 128u;
        float dot = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            uint d = lane + i * 32u;
            dot = fma(qh[d], kp[d], dot);
        }
        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);
        dot += simd_shuffle_xor(dot, 4u); dot += simd_shuffle_xor(dot, 8u); dot += simd_shuffle_xor(dot, 16u);
        if (lane == 0u) {
            float r = max(0.0f, dot * p.qScale);
            localSum = fma(wIdx[t * p.nHeads + h] * p.wScale, r, localSum);
        }
    }
    threadgroup float red[4];
    if (lane == 0u) red[sg_id] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane == 0u) {
        scores[t * p.nGroups + g] = red[0] + red[1] + red[2] + red[3];
    }
}

// Absorbed NoPE MLA Step 1: Q_abs[t, h, 512] = Q[t, h, 256] @ W_K[h, 256, 512]
// Grid: (rKV/32 = 16, H = 64, T) x 128 threads (4 warps; warp computes 8 output r-cols -> wait: 1 warp per r?)
// Simpler & super clean: Grid (rKV=512, H=64, T) -> no, Grid (rKV/4=128, H=64, T) x 128 threads?
// Best: 1 thread per (r in 0..511), Grid (16, H, T) x 32 threads (1 warp = 32 r-cols, coalesced reads of W_K[h, d, r]!)
kernel void mla_absorb_q(
    device const float* Q   [[buffer(0)]], // [T, H, 256]
    device const float* WK  [[buffer(1)]], // [H, 256, 512]
    device float*       Qa  [[buffer(2)]], // [T, H, 512]
    constant MlaAbsP&   p   [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]  // (r in 0..511, h in 0..63, t in 0..T-1)
) {
    uint r = gid.x, h = gid.y, t = gid.z;
    if (r >= p.rKV || h >= p.H || t >= p.T) return;
    device const float* qh = Q  + (uint64_t(t) * p.H + h) * p.dHead;
    device const float* wk = WK + uint64_t(h) * (p.dHead * p.rKV) + r;
    float acc = 0.0f;
    for (uint d = 0u; d < p.dHead; ++d) {
        acc = fma(qh[d], wk[d * p.rKV], acc);
    }
    Qa[(uint64_t(t) * p.H + h) * p.rKV + r] = acc;
}

// Absorbed NoPE MLA Step 2: Sparse/Dense Online Softmax directly in 512-dim c_kv latent space!
// Grid: (H=64, T) x 128 threads (4 warps, each thread owns 4 latent dims of 512 -> 0 spill!)
kernel void mla_latent_attn(
    device const float* Qa      [[buffer(0)]], // [T, H, 512]
    device const float* cKV     [[buffer(1)]], // [maxSeq, 512]
    device const int*   topkIdx [[buffer(2)]], // [T, nSel] (if useIdx==1; -1 = invalid)
    device float*       oLat    [[buffer(3)]], // [T, H, 512]
    constant MlaAbsP&   p       [[buffer(4)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]] // (h, t)
) {
    uint h = tgid.x, t = tgid.y;
    uint tid = sg_id * 32u + lane; // 0..127
    device const float* qh = Qa + (uint64_t(t) * p.H + h) * 512u;

    float qv[4], ov[4];
    for (uint i = 0u; i < 4u; ++i) {
        qv[i] = qh[tid + i * 128u] * p.scale;
        ov[i] = 0.0f;
    }

    uint nCand = (p.useIdx != 0u) ? p.nSel : (p.maxSeq - p.T + t + 1u);
    device const int* idxRow = topkIdx + uint64_t(t) * p.nSel;

    threadgroup float red[4];
    float m = -1e30f, l = 0.0f;

    for (uint k = 0u; k < nCand; ++k) {
        int s = (p.useIdx != 0u) ? idxRow[k] : int(k);
        if (s < 0) continue;
        device const float* kv = cKV + uint64_t(s) * 512u;
        float k0 = kv[tid], k1 = kv[tid + 128u], k2 = kv[tid + 256u], k3 = kv[tid + 384u];
        float dot = qv[0] * k0 + qv[1] * k1 + qv[2] * k2 + qv[3] * k3;
        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);
        dot += simd_shuffle_xor(dot, 4u); dot += simd_shuffle_xor(dot, 8u); dot += simd_shuffle_xor(dot, 16u);
        if (lane == 0u) red[sg_id] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totDot = red[0] + red[1] + red[2] + red[3];

        float mNew = max(m, totDot);
        float alpha = exp(m - mNew);
        float beta  = exp(totDot - mNew);
        l = l * alpha + beta;
        ov[0] = ov[0] * alpha + beta * k0;
        ov[1] = ov[1] * alpha + beta * k1;
        ov[2] = ov[2] * alpha + beta * k2;
        ov[3] = ov[3] * alpha + beta * k3;
        m = mNew;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invL = 1.0f / max(l, 1e-12f);
    device float* oh = oLat + (uint64_t(t) * p.H + h) * 512u;
    for (uint i = 0u; i < 4u; ++i) oh[tid + i * 128u] = ov[i] * invL;
}

// Absorbed NoPE MLA Step 3: O[t, h, 256] = O_lat[t, h, 512] @ W_V[h, 256, 512]^T
kernel void mla_expand_v(
    device const float* oLat [[buffer(0)]], // [T, H, 512]
    device const float* WV   [[buffer(1)]], // [H, 256, 512]
    device float*       O    [[buffer(2)]], // [T, H, 256]
    constant MlaAbsP&   p    [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]   // (d in 0..255, h in 0..63, t in 0..T-1)
) {
    uint d = gid.x, h = gid.y, t = gid.z;
    if (d >= p.dHead || h >= p.H || t >= p.T) return;
    device const float* ol = oLat + (uint64_t(t) * p.H + h) * p.rKV;
    device const float* wv = WV   + (uint64_t(h) * p.dHead + d) * p.rKV;
    float acc = 0.0f;
    for (uint r = 0u; r < p.rKV; ++r) {
        acc = fma(ol[r], wv[r], acc);
    }
    O[(uint64_t(t) * p.H + h) * p.dHead + d] = acc;
}

// ============================================================================
// 4. MoE Top-8 Sigmoid + Correction-Bias Router & Clamped SwiGLU (limit=10.0)
// ============================================================================
kernel void moe_router_topk8(
    device const float* x       [[buffer(0)]], // [T, D]
    device const float* gateW   [[buffer(1)]], // [288, D]
    device const float* eBias   [[buffer(2)]], // [288]
    device int*         outIdx  [[buffer(3)]], // [T, 8]
    device float*       outW    [[buffer(4)]], // [T, 8]
    constant RouterP&   p       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]] // t
) {
    device const float* xt = x + uint64_t(tgid) * p.D;
    threadgroup float sigScores[288];
    threadgroup float choiceScores[288];

    // 8 warps compute 288 dot products
    for (uint e = sg_id; e < p.nExp; e += 8u) {
        device const float* we = gateW + uint64_t(e) * p.D;
        float acc = 0.0f;
        for (uint i = lane; i < p.D; i += 32u) acc = fma(xt[i], we[i], acc);
        acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 8u); acc += simd_shuffle_xor(acc, 16u);
        if (lane == 0u) {
            float sc = 1.0f / (1.0f + exp(-acc));
            sigScores[e]    = sc;
            choiceScores[e] = sc + eBias[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u && lane == 0u) {
        int   bestI[8];
        float bestC[8];
        for (uint k = 0u; k < 8u; ++k) { bestI[k] = -1; bestC[k] = -1e30f; }
        for (uint e = 0u; e < p.nExp; ++e) {
            float cv = choiceScores[e];
            if (cv > bestC[7]) {
                bestC[7] = cv; bestI[7] = int(e);
                for (int j = 7; j > 0 && bestC[j] > bestC[j - 1]; --j) {
                    float tc = bestC[j]; bestC[j] = bestC[j - 1]; bestC[j - 1] = tc;
                    int   ti = bestI[j]; bestI[j] = bestI[j - 1]; bestI[j - 1] = ti;
                }
            }
        }
        float wSum = 1e-20f;
        float wRaw[8];
        for (uint k = 0u; k < 8u; ++k) { wRaw[k] = sigScores[bestI[k]]; wSum += wRaw[k]; }
        for (uint k = 0u; k < 8u; ++k) {
            outIdx[tgid * 8u + k] = bestI[k];
            outW[tgid * 8u + k]   = (wRaw[k] / wSum) * p.scale;
        }
    }
}

kernel void swiglu_clamped_mul(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant float&     lim  [[buffer(3)]],
    constant uint&      n    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = min(gate[gid], lim);
    float u = clamp(up[gid], -lim, lim);
    out[gid] = (g / (1.0f + exp(-g))) * u;
}

// ============================================================================
// 5. Block-1024 FWHT + Sign-Abs-VQ8-256 (4 KB Threadgroup SRAM, 2.00 b/w)
// ============================================================================
constant ushort4 SIGN4[16] = {
    ushort4(0x0000,0x0000,0x0000,0x0000), ushort4(0x8000,0x0000,0x0000,0x0000),
    ushort4(0x0000,0x8000,0x0000,0x0000), ushort4(0x8000,0x8000,0x0000,0x0000),
    ushort4(0x0000,0x0000,0x8000,0x0000), ushort4(0x8000,0x0000,0x8000,0x0000),
    ushort4(0x0000,0x8000,0x8000,0x0000), ushort4(0x8000,0x8000,0x8000,0x0000),
    ushort4(0x0000,0x0000,0x0000,0x8000), ushort4(0x8000,0x0000,0x0000,0x8000),
    ushort4(0x0000,0x8000,0x0000,0x8000), ushort4(0x8000,0x8000,0x0000,0x8000),
    ushort4(0x0000,0x0000,0x8000,0x8000), ushort4(0x8000,0x0000,0x8000,0x8000),
    ushort4(0x0000,0x8000,0x8000,0x8000), ushort4(0x8000,0x8000,0x8000,0x8000)
};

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

kernel void savq8_256_t1(
    constant half4*      x4     [[buffer(0)]],
    device const half4*  cb256  [[buffer(1)]], // [256 * 2] = 4 KB -> SRAM
    device const ushort* codes  [[buffer(2)]], // [M, K/8]
    device const half*   rowSc  [[buffer(3)]], // [M]
    device float*        out    [[buffer(4)]], // [M]
    constant SavqP&      p      [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    threadgroup half4 cb_sh[512];
    cb_sh[tid]       = cb256[tid];       cb_sh[tid + 128] = cb256[tid + 128];
    cb_sh[tid + 256] = cb256[tid + 256]; cb_sh[tid + 384] = cb256[tid + 384];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint nBlk = p.K >> 3;
    device const ushort* cr = codes + uint64_t(r) * nBlk;
    half4 acc = half4(0.0h);
    for (uint b = lane8; b < nBlk; b += 8u) {
        uint c = uint(cr[b]);
        uint idx = c & 0xFFu;
        half4 w0 = as_type<half4>(as_type<ushort4>(cb_sh[idx * 2u])      ^ SIGN4[(c >> 8u)  & 15u]);
        half4 w1 = as_type<half4>(as_type<ushort4>(cb_sh[idx * 2u + 1u]) ^ SIGN4[(c >> 12u) & 15u]);
        acc = fma(w0, x4[b * 2u],      acc);
        acc = fma(w1, x4[b * 2u + 1u], acc);
    }
    float sum = float((acc.x + acc.y) + (acc.z + acc.w));
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}

// ============================================================================
// M4.3b Speed-of-Light Upgrades: Multi-TG FP16 mHC + Router + Batched ushort4 SAVQ8
// ============================================================================
kernel void mhc_rmsnorm_inv(
    device const float4* H4     [[buffer(0)]],
    device float*        invRms [[buffer(1)]],
    constant MhcP&       p      [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    uint n4 = p.D; // (4 * D) / 4
    device const float4* ht = H4 + uint64_t(tgid) * n4;
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = ht[i];
        ss += dot(v, v);
    }
    ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
    threadgroup float red[8];
    if (lane == 0u) red[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        invRms[tgid] = rsqrt(tot / float(p.D * 4u) + p.rmsEps);
    }
}

kernel void mhc_proj_f16(
    device const float4* H4     [[buffer(0)]],
    device const half4*  fnW4   [[buffer(1)]], // [24, 4*D/4] FP16 (786 KB)
    device const float*  invRms [[buffer(2)]],
    device float*        proj24 [[buffer(3)]], // [T, 24]
    constant MhcP&       p      [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]] // (r in 0..23, t in 0..T-1)
) {
    uint tid = sg_id * 32u + lane;
    uint r = tgid.x, t = tgid.y, n4 = p.D;
    device const float4* ht = H4   + uint64_t(t) * n4;
    device const half4*  wr = fnW4 + uint64_t(r) * n4;
    float acc = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        acc += dot(ht[i], float4(wr[i]));
    }
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 8u); acc += simd_shuffle_xor(acc, 16u);
    threadgroup float red[8];
    if (lane == 0u) red[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        proj24[t * 24u + r] = tot * invRms[t];
    }
}

kernel void mhc_sinkhorn_collapse(
    device const float* H       [[buffer(0)]], // [T, 4, D]
    device const float* proj24  [[buffer(1)]], // [T, 24]
    device const float* baseB   [[buffer(2)]], // [24]
    device const float* sc3     [[buffer(3)]], // [3]
    device float*       outX    [[buffer(4)]], // [T, D]
    device float*       outPost [[buffer(5)]], // [T, 4]
    device float*       outComb [[buffer(6)]], // [T, 16]
    constant MhcP&      p       [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float pre4[4];
    if (tid == 0u) {
        device const float* pr = proj24 + tgid * 24u;
        float sPre = sc3[0], sPost = sc3[1], sComb = sc3[2];
        for (uint i = 0u; i < 4u; ++i) {
            pre4[i] = (1.0f / (1.0f + exp(-(pr[i] * sPre + baseB[i])))) + p.hcEps;
            outPost[tgid * 4u + i] = 2.0f / (1.0f + exp(-(pr[4u + i] * sPost + baseB[4u + i])));
        }
        float c[16];
        for (uint r = 0u; r < 4u; ++r) {
            float mx = -1e30f;
            for (uint j = 0u; j < 4u; ++j) {
                float v = pr[8u + r * 4u + j] * sComb + baseB[8u + r * 4u + j];
                c[r * 4u + j] = v; mx = max(mx, v);
            }
            float es = 0.0f;
            for (uint j = 0u; j < 4u; ++j) { c[r * 4u + j] = exp(c[r * 4u + j] - mx); es += c[r * 4u + j]; }
            for (uint j = 0u; j < 4u; ++j) { c[r * 4u + j] = (c[r * 4u + j] / es) + p.hcEps; }
        }
        for (uint j = 0u; j < 4u; ++j) {
            float cs = c[0*4+j] + c[1*4+j] + c[2*4+j] + c[3*4+j] + p.hcEps;
            for (uint r = 0u; r < 4u; ++r) c[r * 4u + j] /= cs;
        }
        for (uint it = 0u; it < p.sinkhornIters - 1u; ++it) {
            for (uint r = 0u; r < 4u; ++r) {
                float rs = c[r*4+0] + c[r*4+1] + c[r*4+2] + c[r*4+3] + p.hcEps;
                for (uint j = 0u; j < 4u; ++j) c[r * 4u + j] /= rs;
            }
            for (uint j = 0u; j < 4u; ++j) {
                float cs = c[0*4+j] + c[1*4+j] + c[2*4+j] + c[3*4+j] + p.hcEps;
                for (uint r = 0u; r < 4u; ++r) c[r * 4u + j] /= cs;
            }
        }
        for (uint k = 0u; k < 16u; ++k) outComb[tgid * 16u + k] = c[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p0 = pre4[0], p1 = pre4[1], p2 = pre4[2], p3 = pre4[3];
    device const float* ht = H + uint64_t(tgid) * (4u * p.D);
    device float* ox = outX + uint64_t(tgid) * p.D;
    for (uint d = tid; d < p.D; d += 256u) {
        ox[d] = p0 * ht[0u * p.D + d] + p1 * ht[1u * p.D + d] + p2 * ht[2u * p.D + d] + p3 * ht[3u * p.D + d];
    }
}

kernel void moe_router_proj_f16(
    device const float4* x4      [[buffer(0)]], // [T, D/4]
    device const half4*  gateW4  [[buffer(1)]], // [288, D/4] FP16 (2.36 MB)
    device const float*  eBias   [[buffer(2)]], // [288]
    device float*        sigOut  [[buffer(3)]], // [T, 288]
    device float*        chOut   [[buffer(4)]], // [T, 288]
    constant RouterP&    p       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]] // (blk in 0..71, t in 0..T-1)
) {
    uint e = tgid.x * 4u + sg_id;
    uint t = tgid.y;
    if (e >= p.nExp) return;
    uint d4 = p.D >> 2;
    device const float4* xt = x4     + uint64_t(t) * d4;
    device const half4*  we = gateW4 + uint64_t(e) * d4;
    float acc = 0.0f;
    for (uint i = lane; i < d4; i += 32u) acc += dot(xt[i], float4(we[i]));
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 8u); acc += simd_shuffle_xor(acc, 16u);
    if (lane == 0u) {
        float sc = 1.0f / (1.0f + exp(-acc));
        sigOut[t * p.nExp + e] = sc;
        chOut[t * p.nExp + e]  = sc + eBias[e];
    }
}

kernel void moe_router_topk8_reduce(
    device const float* sigIn  [[buffer(0)]],
    device const float* chIn   [[buffer(1)]],
    device int*         outIdx [[buffer(2)]],
    device float*       outW   [[buffer(3)]],
    constant RouterP&   p      [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (tid != 0u) return;
    device const float* sg = sigIn + tgid * p.nExp;
    device const float* ch = chIn  + tgid * p.nExp;
    int bestI[8]; float bestC[8];
    for (uint k = 0u; k < 8u; ++k) { bestI[k] = -1; bestC[k] = -1e30f; }
    for (uint e = 0u; e < p.nExp; ++e) {
        float cv = ch[e];
        if (cv > bestC[7]) {
            bestC[7] = cv; bestI[7] = int(e);
            for (int j = 7; j > 0 && bestC[j] > bestC[j - 1]; --j) {
                float tc = bestC[j]; bestC[j] = bestC[j - 1]; bestC[j - 1] = tc;
                int   ti = bestI[j]; bestI[j] = bestI[j - 1]; bestI[j - 1] = ti;
            }
        }
    }
    float wSum = 1e-20f, wRaw[8];
    for (uint k = 0u; k < 8u; ++k) { wRaw[k] = sg[bestI[k]]; wSum += wRaw[k]; }
    for (uint k = 0u; k < 8u; ++k) {
        outIdx[tgid * 8u + k] = bestI[k];
        outW[tgid * 8u + k]   = (wRaw[k] / wSum) * p.scale;
    }
}

// Vectorized 8-byte ushort4 Sign-Abs-VQ8-256 with Batched Multi-Expert Dispatch (grid.y = nActive)
struct SavqBatchP {
    uint M;
    uint K;
    uint sharedX; // 1 = gate/up (all experts share x4[0]), 0 = down (expert e reads x4[e])
    uint pad0;
};

kernel void savq8_256_batched_t1(
    device const half4*    x4          [[buffer(0)]],
    device const half4*    cb256       [[buffer(1)]], // [256 * 2] = 4 KB -> SRAM
    device const ushort4*  codesPool   [[buffer(2)]], // [nSlots, M, K/32]
    device const half*     scPool      [[buffer(3)]], // [nSlots, M]
    device const int*      activeSlots [[buffer(4)]], // [nActive]
    device float*          out         [[buffer(5)]], // [nActive, M]
    constant SavqBatchP&   p           [[buffer(6)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]] // (rowTile, eIdx in 0..nActive-1)
) {
    uint tid = sg_id * 32u + lane;
    threadgroup half4 cb_sh[512];
    cb_sh[tid]       = cb256[tid];       cb_sh[tid + 128] = cb256[tid + 128];
    cb_sh[tid + 256] = cb256[tid + 256]; cb_sh[tid + 384] = cb256[tid + 384];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint eIdx = tgid.y;
    uint slot = uint(activeSlots[eIdx]);
    uint nBlk4 = p.K >> 5;
    device const ushort4* cr4 = codesPool + (uint64_t(slot) * p.M + r) * nBlk4;
    device const half4*   xe4 = x4 + ((p.sharedX != 0u) ? 0u : (uint64_t(eIdx) * (p.K >> 2)));

    half4 acc = half4(0.0h);
    for (uint q = lane8; q < nBlk4; q += 8u) {
        ushort4 cv = cr4[q];
        uint xo = q * 8u;
        uint c0 = uint(cv.x), c1 = uint(cv.y), c2 = uint(cv.z), c3 = uint(cv.w);
        uint i0 = c0 & 0xFFu;
        acc = fma(as_type<half4>(as_type<ushort4>(cb_sh[i0 * 2u])      ^ SIGN4[(c0 >> 8u)  & 15u]), xe4[xo + 0u], acc);
        acc = fma(as_type<half4>(as_type<ushort4>(cb_sh[i0 * 2u + 1u]) ^ SIGN4[(c0 >> 12u) & 15u]), xe4[xo + 1u], acc);
        uint i1 = c1 & 0xFFu;
        acc = fma(as_type<half4>(as_type<ushort4>(cb_sh[i1 * 2u])      ^ SIGN4[(c1 >> 8u)  & 15u]), xe4[xo + 2u], acc);
        acc = fma(as_type<half4>(as_type<ushort4>(cb_sh[i1 * 2u + 1u]) ^ SIGN4[(c1 >> 12u) & 15u]), xe4[xo + 3u], acc);
        uint i2 = c2 & 0xFFu;
        acc = fma(as_type<half4>(as_type<ushort4>(cb_sh[i2 * 2u])      ^ SIGN4[(c2 >> 8u)  & 15u]), xe4[xo + 4u], acc);
        acc = fma(as_type<half4>(as_type<ushort4>(cb_sh[i2 * 2u + 1u]) ^ SIGN4[(c2 >> 12u) & 15u]), xe4[xo + 5u], acc);
        uint i3 = c3 & 0xFFu;
        acc = fma(as_type<half4>(as_type<ushort4>(cb_sh[i3 * 2u])      ^ SIGN4[(c3 >> 8u)  & 15u]), xe4[xo + 6u], acc);
        acc = fma(as_type<half4>(as_type<ushort4>(cb_sh[i3 * 2u + 1u]) ^ SIGN4[(c3 >> 12u) & 15u]), xe4[xo + 7u], acc);
    }
    float sum = float((acc.x + acc.y) + (acc.z + acc.w));
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) {
        out[uint64_t(eIdx) * p.M + r] = sum * float(scPool[uint64_t(slot) * p.M + r]);
    }
}

kernel void moe_weighted_reduce8(
    device const float* expertY [[buffer(0)]], // [8, D]
    device const float* weights [[buffer(1)]], // [8]
    device float*       yOut    [[buffer(2)]], // [D]
    constant uint&      D       [[buffer(3)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= D) return;
    float acc = 0.0f;
    for (uint k = 0u; k < 8u; ++k) acc = fma(weights[k], expertY[uint64_t(k) * D + d], acc);
    yOut[d] = acc;
}
