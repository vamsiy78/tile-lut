import Foundation
import Metal

struct HoloP {
    var M: UInt32      // rows (12288)
    var K: UInt32      // cols (4096)
    var T: UInt32      // batch (1, 8, or 16)
    var pad0: UInt32
}

let msl = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct HoloP { uint M; uint K; uint T; uint pad0; };

// Pure cold-DRAM baseline (100 MB)
kernel void sol_read_u4(
    device const uint4* buf  [[buffer(0)]],
    device uint*        sink [[buffer(1)]],
    constant HoloP&     p    [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]]
) {
    uint acc = 0u;
    for (uint i = gid; i < p.M; i += gsz) {
        uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) sink[0] = acc;
}

// ============================================================================
// 1. TileLUT-Holo D=8 (512 KB Shared L2 Basis, 2.000 b/w: 1 uint16 = 8 weights)
//    bit 15 = sign, bits 0..14 = atom index in [0..32767] -> 8:1 L2/DRAM amp!
// ============================================================================
kernel void holo_d8_t1(
    constant half4*       x4      [[buffer(0)]], // [K/4]
    device const half4*   U_basis [[buffer(1)]], // [32768, 2] = 512 KB (GPU L2 HOT!)
    device const ushort*  idxBuf  [[buffer(2)]], // [M, K/8]
    device const half*    rowSc   [[buffer(3)]], // [M]
    device float*         out     [[buffer(4)]], // [M]
    constant HoloP&       p       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint nBlk = p.K >> 3; // 512 blocks of 8 for K=4096
    device const ushort* ir = idxBuf + uint64_t(r) * nBlk;
    half4 acc = half4(0.0h);

    for (uint b = lane8; b < nBlk; b += 8u) {
        uint code = uint(ir[b]);
        uint atom = code & 0x7FFFu;
        half sgn  = (code & 0x8000u) ? half(-1.0h) : half(1.0h);
        half4 u0  = U_basis[atom * 2u]      * sgn;
        half4 u1  = U_basis[atom * 2u + 1u] * sgn;
        acc = fma(u0, x4[b * 2u],      acc);
        acc = fma(u1, x4[b * 2u + 1u], acc);
    }
    float sum = float((acc.x + acc.y) + (acc.z + acc.w));
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}

// TileLUT-Holo D=8 AMX 64x16 (supports T=8 and B=16 Block-Diffusion!)
// 128 threads (4 warps): 64 rows x 64 K-tile in 8 KB SRAM -> 4x 8x8 AMX tiles/warp!
kernel void holo_d8_amx16(
    constant half4*       x4      [[buffer(0)]], // [T, K/4]
    device const half4*   U_basis [[buffer(1)]], // [32768, 2] = 512 KB L2
    device const ushort*  idxBuf  [[buffer(2)]], // [M, K/8]
    device const half*    rowSc   [[buffer(3)]], // [M]
    device float*         out     [[buffer(4)]], // [T, M]
    constant HoloP&       p       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid * 64u;
    if (m0 >= p.M) return;
    uint tid = sg_id * 32u + lane;
    uint rl = tid >> 1, sub = tid & 1u; // 64 rows x 2 threads/row (each fetches 4 uint16 = 32 weights)
    uint r = m0 + rl;
    bool valid = (r < p.M);

    uint nBlk = p.K >> 3, k4 = p.K >> 2, nt = p.T;
    device const ushort* ir = idxBuf + uint64_t(valid ? r : 0u) * nBlk;

    threadgroup half  W_sh[64 * 64];  // 8 KB
    threadgroup half  X_sh[16 * 64];  // 2 KB (up to B=16!)
    threadgroup float O_sh[4 * 64];   // 1 KB
    threadgroup half4* W4 = (threadgroup half4*)W_sh;
    threadgroup half4* X4 = (threadgroup half4*)X_sh;

    simdgroup_float8x8 a00(0.0f), a10(0.0f), a01(0.0f), a11(0.0f);

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        // Load X_sh[16, 64] = 256 half4s -> 2 per thread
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
                uint atom = code & 0x7FFFu;
                half sgn  = (code & 0x8000u) ? half(-1.0h) : half(1.0h);
                W4[wd + i * 2u]      = U_basis[atom * 2u]      * sgn;
                W4[wd + i * 2u + 1u] = U_basis[atom * 2u + 1u] * sgn;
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
    #define FLUSH_TILE(ACC, ROFF, TOFF) { \\
        simdgroup_store((ACC), os, 8u, ulong2(0,0), false); \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
        for (uint idx = lane; idx < 64u; idx += 32u) { \\
            uint gr = m0 + sg_id * 16u + (ROFF) + (idx >> 3); \\
            uint t  = (TOFF) + (idx & 7u); \\
            if (gr < p.M && t < nt) out[uint64_t(t) * p.M + gr] = os[idx] * float(rowSc[gr]); \\
        } \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
    }
    FLUSH_TILE(a00, 0u, 0u)
    FLUSH_TILE(a10, 8u, 0u)
    if (nt > 8u) {
        FLUSH_TILE(a01, 0u, 8u)
        FLUSH_TILE(a11, 8u, 8u)
    }
    #undef FLUSH_TILE
}

// ============================================================================
// 2. TileLUT-Holo D=16 (1.0 MB Shared L2 Basis, 1.000 b/w: 1 uint16 = 16 weights!)
//    16:1 L2-to-DRAM amplification!
// ============================================================================
kernel void holo_d16_t1(
    constant half4*       x4      [[buffer(0)]], // [K/4]
    device const half4*   U_basis [[buffer(1)]], // [32768, 4] = 1.0 MB (GPU L2 HOT!)
    device const ushort*  idxBuf  [[buffer(2)]], // [M, K/16]
    device const half*    rowSc   [[buffer(3)]], // [M]
    device float*         out     [[buffer(4)]], // [M]
    constant HoloP&       p       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint nBlk = p.K >> 4; // 256 blocks of 16 for K=4096
    device const ushort* ir = idxBuf + uint64_t(r) * nBlk;
    half4 acc = half4(0.0h);

    for (uint b = lane8; b < nBlk; b += 8u) {
        uint code = uint(ir[b]);
        uint atom = code & 0x7FFFu;
        half sgn  = (code & 0x8000u) ? half(-1.0h) : half(1.0h);
        uint uo = atom * 4u, xo = b * 4u;
        acc = fma(U_basis[uo + 0u] * sgn, x4[xo + 0u], acc);
        acc = fma(U_basis[uo + 1u] * sgn, x4[xo + 1u], acc);
        acc = fma(U_basis[uo + 2u] * sgn, x4[xo + 2u], acc);
        acc = fma(U_basis[uo + 3u] * sgn, x4[xo + 3u], acc);
    }
    float sum = float((acc.x + acc.y) + (acc.z + acc.w));
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}

kernel void holo_d16_amx16(
    constant half4*       x4      [[buffer(0)]], // [T, K/4]
    device const half4*   U_basis [[buffer(1)]], // [32768, 4] = 1.0 MB L2
    device const ushort*  idxBuf  [[buffer(2)]], // [M, K/16]
    device const half*    rowSc   [[buffer(3)]], // [M]
    device float*         out     [[buffer(4)]], // [T, M]
    constant HoloP&       p       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid * 64u;
    if (m0 >= p.M) return;
    uint tid = sg_id * 32u + lane;
    uint rl = tid >> 1, sub = tid & 1u; // each thread fetches 2 uint16 = 32 weights
    uint r = m0 + rl;
    bool valid = (r < p.M);

    uint nBlk = p.K >> 4, k4 = p.K >> 2, nt = p.T;
    device const ushort* ir = idxBuf + uint64_t(valid ? r : 0u) * nBlk;

    threadgroup half  W_sh[64 * 64];
    threadgroup half  X_sh[16 * 64];
    threadgroup float O_sh[4 * 64];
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
            uint b0 = (kb >> 4) + sub * 2u;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                uint code = uint(ir[b0 + i]);
                uint atom = code & 0x7FFFu;
                half sgn  = (code & 0x8000u) ? half(-1.0h) : half(1.0h);
                uint uo = atom * 4u;
                W4[wd + i * 4u + 0u] = U_basis[uo + 0u] * sgn;
                W4[wd + i * 4u + 1u] = U_basis[uo + 1u] * sgn;
                W4[wd + i * 4u + 2u] = U_basis[uo + 2u] * sgn;
                W4[wd + i * 4u + 3u] = U_basis[uo + 3u] * sgn;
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
    #define FLUSH16(ACC, ROFF, TOFF) { \\
        simdgroup_store((ACC), os, 8u, ulong2(0,0), false); \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
        for (uint idx = lane; idx < 64u; idx += 32u) { \\
            uint gr = m0 + sg_id * 16u + (ROFF) + (idx >> 3); \\
            uint t  = (TOFF) + (idx & 7u); \\
            if (gr < p.M && t < nt) out[uint64_t(t) * p.M + gr] = os[idx] * float(rowSc[gr]); \\
        } \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
    }
    FLUSH16(a00, 0u, 0u)
    FLUSH16(a10, 8u, 0u)
    if (nt > 8u) {
        FLUSH16(a01, 0u, 8u)
        FLUSH16(a11, 8u, 8u)
    }
    #undef FLUSH16
}

// ============================================================================
// 3. FlashDiff-Metal: Pure32 QTIP 1.5 b/w 64x16 AMX (B=16 Block-Diffusion!)
// ============================================================================
inline half2 qtip_3op_h2(uint s) {
    uint x = s * 0x9E3779B1u + 0x85EBCA6Bu;
    return as_type<half2>((x & 0x8FFF8FFFu) | 0x30003000u);
}
#define Q_H4(W, A, B) half4(qtip_3op_h2(extract_bits((W), (A), 12u)), qtip_3op_h2(extract_bits((W), (B), 12u)))

kernel void qtip15_amx16(
    constant half4*    x4     [[buffer(0)]], // [16, K/4]
    device const uint* W      [[buffer(1)]], // [M, (K/64)*3]
    device const half* rowSc  [[buffer(2)]], // [M]
    device float*      out    [[buffer(3)]], // [16, M]
    constant HoloP&    p      [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid * 64u;
    if (m0 >= p.M) return;
    uint tid = sg_id * 32u + lane;
    uint rl = tid >> 1, sub = tid & 1u;
    uint r = m0 + rl;
    bool valid = (r < p.M);

    uint nb = p.K >> 6, k4 = p.K >> 2, nt = p.T;
    device const uint* wr = W + uint64_t(valid ? r : 0u) * nb * 3u;

    threadgroup half  W_sh[64 * 64];
    threadgroup half  X_sh[16 * 64];
    threadgroup float O_sh[4 * 64];
    threadgroup half4* W4 = (threadgroup half4*)W_sh;
    threadgroup half4* X4 = (threadgroup half4*)X_sh;

    simdgroup_float8x8 a00(0.0f), a10(0.0f), a01(0.0f), a11(0.0f);

    for (uint b = 0u; b < nb; ++b) {
        #pragma unroll
        for (uint rep = 0u; rep < 2u; ++rep) {
            uint xi = tid + rep * 128u;
            uint t = xi >> 4, v = xi & 15u;
            X4[xi] = (t < nt) ? x4[uint64_t(t) * k4 + b * 16u + v] : half4(0.0h);
        }
        uint wd = rl * 16u + sub * 8u;
        if (valid) {
            uint o = b * 3u;
            if (sub == 0u) {
                uint pw = (b > 0u) ? wr[o - 1u] : 0u;
                uint w0 = wr[o], w1 = wr[o + 1u];
                uint m0b = (pw >> 23u) | (w0 << 9u);
                uint m1b = (w0 >> 21u) | (w1 << 11u);
                W4[wd+0u] = Q_H4(m0b, 0u,  3u);
                W4[wd+1u] = half4(qtip_3op_h2(extract_bits(m0b, 6u, 12u)), qtip_3op_h2(extract_bits(w0, 0u, 12u)));
                W4[wd+2u] = Q_H4(w0,  3u,  6u); W4[wd+3u] = Q_H4(w0,  9u, 12u); W4[wd+4u] = Q_H4(w0, 15u, 18u);
                W4[wd+5u] = Q_H4(m1b, 0u,  3u); W4[wd+6u] = Q_H4(m1b, 6u,  9u); W4[wd+7u] = Q_H4(w1,  1u,  4u);
            } else {
                uint w1 = wr[o + 1u], w2 = wr[o + 2u];
                uint m2b = (w1 >> 22u) | (w2 << 10u);
                W4[wd+0u] = Q_H4(w1,  7u, 10u); W4[wd+1u] = Q_H4(w1, 13u, 16u);
                W4[wd+2u] = half4(qtip_3op_h2(extract_bits(w1, 19u, 12u)), qtip_3op_h2(extract_bits(m2b, 0u, 12u)));
                W4[wd+3u] = Q_H4(m2b, 3u,  6u);
                W4[wd+4u] = half4(qtip_3op_h2(extract_bits(m2b, 9u, 12u)), qtip_3op_h2(extract_bits(w2, 2u, 12u)));
                W4[wd+5u] = Q_H4(w2,  5u,  8u); W4[wd+6u] = Q_H4(w2, 11u, 14u); W4[wd+7u] = Q_H4(w2, 17u, 20u);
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
    #define FLUSHQ(ACC, ROFF, TOFF) { \\
        simdgroup_store((ACC), os, 8u, ulong2(0,0), false); \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
        for (uint idx = lane; idx < 64u; idx += 32u) { \\
            uint gr = m0 + sg_id * 16u + (ROFF) + (idx >> 3); \\
            uint t  = (TOFF) + (idx & 7u); \\
            if (gr < p.M && t < nt) out[uint64_t(t) * p.M + gr] = os[idx] * float(rowSc[gr]); \\
        } \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
    }
    FLUSHQ(a00, 0u, 0u)
    FLUSHQ(a10, 8u, 0u)
    if (nt > 8u) {
        FLUSHQ(a01, 0u, 8u)
        FLUSHQ(a11, 8u, 8u)
    }
    #undef FLUSHQ
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: msl, options: nil)
func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func mkB(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }

let pSol = mkP("sol_read_u4")
let pD8_1 = mkP("holo_d8_t1"), pD8_A = mkP("holo_d8_amx16")
let pD16_1 = mkP("holo_d16_t1"), pD16_A = mkP("holo_d16_amx16")
let pQ15_A = mkP("qtip15_amx16")

func bench(_ reps: Int, _ fn: (MTLComputeCommandEncoder) -> Void) -> Double {
    for _ in 0..<2 {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        fn(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    }
    var tot = 0.0
    for _ in 0..<reps {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        fn(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        tot += (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    }
    return tot / Double(reps)
}

var rng: UInt64 = 0x987654321FEDCBA0
func nextU32() -> UInt32 { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return UInt32((rng &* 2685821657736338717) >> 32) }
func randF() -> Float { Float(Int32(bitPattern: nextU32()) >> 20) / 1024.0 }

let M = 12288, K = 4096, nCold = 8, nL = 36

// Shared L2-resident bases: 512 KB (D=8, N=32768) and 1.0 MB (D=16, N=32768)
let uD8Buf  = mkB(32768 * 8 * 2)
let uD16Buf = mkB(32768 * 16 * 2)
do {
    let p8 = uD8Buf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(32768 * 8) { p8[i] = Float16(randF()) }
    let p16 = uD16Buf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(32768 * 16) { p16[i] = Float16(randF()) }
}

// 8 independent cold-DRAM index matrices for D=8 (12.58 MB each = 100.7 MB ring) and D=16 (6.29 MB each = 50.3 MB ring)
let idx8Bytes  = M * (K / 8) * 2
let idx16Bytes = M * (K / 16) * 2
let q15Bytes   = M * (K / 64) * 12

let idx8Bufs = (0..<nCold).map { _ -> MTLBuffer in
    let b = mkB(idx8Bytes); let p = b.contents().assumingMemoryBound(to: UInt16.self)
    for i in 0..<(idx8Bytes / 2) { p[i] = UInt16(truncatingIfNeeded: nextU32()) }; return b
}
let idx16Bufs = (0..<nCold).map { _ -> MTLBuffer in
    let b = mkB(idx16Bytes); let p = b.contents().assumingMemoryBound(to: UInt16.self)
    for i in 0..<(idx16Bytes / 2) { p[i] = UInt16(truncatingIfNeeded: nextU32()) }; return b
}
let q15Bufs = (0..<nCold).map { _ -> MTLBuffer in
    let b = mkB(q15Bytes); let p = b.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<(q15Bytes / 4) { p[i] = nextU32() }; return b
}

let rowScBuf = mkB(M * 2)
do { let p = rowScBuf.contents().assumingMemoryBound(to: Float16.self); for i in 0..<M { p[i] = Float16(0.02 + 0.005 * Float(i & 7)) } }
let xBuf = mkB(16 * K * 2)
do { let p = xBuf.contents().assumingMemoryBound(to: Float16.self); for i in 0..<(16 * K) { p[i] = Float16(randF() * 0.25) } }
let outBuf = mkB(16 * M * 4), sinkBuf = mkB(64)

let solBytes = 100 * 1024 * 1024
let solBuf = mkB(solBytes)
var pSolP = HoloP(M: UInt32(solBytes / 16), K: 0, T: 0, pad0: 0)
let msSol = bench(6) { enc in
    enc.setComputePipelineState(pSol); enc.setBuffer(solBuf, offset: 0, index: 0); enc.setBuffer(sinkBuf, offset: 0, index: 1)
    enc.setBytes(&pSolP, length: MemoryLayout<HoloP>.stride, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: 1024, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}
let solBW = Double(solBytes) / 1e6 / msSol

print("=============================================================================================================")
print("Phase 3 M3.1: TileLUT-Holo (L2-Pinned Shared Basis) + FlashDiff-Metal (B=16 AMX Block-Diffusion) | \(dev.name)")
print(String(format: "Qwen3-8B Shapes: M=%d, K=%d | Cold Ring: %dx matrices | Cold-DRAM SoL: %.1f GB/s", M, K, nCold, solBW))
print("=============================================================================================================")

let fp16BytesRing = Double(nCold * M * K * 2) / 1e6 // 805.3 MB of FP16 weights!

func runHoloBench(name: String, bw: Double, p1: MTLComputePipelineState, pA: MTLComputePipelineState,
                  uBuf: MTLBuffer, iBufs: [MTLBuffer], bytesPerMat: Int, D: Int) {
    let mbDRAM = Double(nCold * bytesPerMat) / 1e6
    var p1P = HoloP(M: UInt32(M), K: UInt32(K), T: 1, pad0: 0)
    var p8P = HoloP(M: UInt32(M), K: UInt32(K), T: 8, pad0: 0)
    var p16P = HoloP(M: UInt32(M), K: UInt32(K), T: 16, pad0: 0)

    let ms1 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(p1)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(uBuf, offset: 0, index: 1)
            enc.setBuffer(iBufs[i], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBytes(&p1P, length: MemoryLayout<HoloP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (M + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    let ms8 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pA)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(uBuf, offset: 0, index: 1)
            enc.setBuffer(iBufs[i], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBytes(&p8P, length: MemoryLayout<HoloP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    let ms16 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pA)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(uBuf, offset: 0, index: 1)
            enc.setBuffer(iBufs[i], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBytes(&p16P, length: MemoryLayout<HoloP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    // Exact CPU parity on B=16 (tok 0 and tok 15, first 32 rows)
    let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pA)
    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(uBuf, offset: 0, index: 1)
    enc.setBuffer(iBufs[0], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3)
    enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBytes(&p16P, length: MemoryLayout<HoloP>.stride, index: 5)
    enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

    let up = uBuf.contents().assumingMemoryBound(to: Float16.self)
    let ip = iBufs[0].contents().assumingMemoryBound(to: UInt16.self)
    let xp = xBuf.contents().assumingMemoryBound(to: Float16.self)
    let sp = rowScBuf.contents().assumingMemoryBound(to: Float16.self)
    let op = outBuf.contents().assumingMemoryBound(to: Float.self)
    let nBlk = K / D
    var maxErr: Float = 0
    for r in 0..<32 {
        var a0: Float = 0, a15: Float = 0
        for b in 0..<nBlk {
            let code = Int(ip[r * nBlk + b])
            let atom = code & 0x7FFF
            let sgn: Float = (code & 0x8000) != 0 ? -1.0 : 1.0
            for d_i in 0..<D {
                let w = Float(up[atom * D + d_i]) * sgn
                a0  += w * Float(xp[b * D + d_i])
                a15 += w * Float(xp[15 * K + b * D + d_i])
            }
        }
        a0 *= Float(sp[r]); a15 *= Float(sp[r])
        maxErr = max(maxErr, max(abs(a0 - op[r]), abs(a15 - op[15 * M + r])))
    }

    // 36L Qwen3-8B Block-Diffusion (B=16) projection: 36L x (Attn=0.83x + 3x MLP) = 3.83x one MLP matrix
    // 4 denoising steps for 16 tokens -> tok/s = 16000 / (4 * pass_ms)
    let pass16_36L = (ms16 / Double(nCold)) * Double(nL) * 3.833
    let diff4TokS  = 16000.0 / (4.0 * pass16_36L)
    let diff3TokS  = 16000.0 / (3.0 * pass16_36L)
    print(String(format: "  %@ | T=1: %4.2f ms (%4.1f DRAM / %4.0f FP16 GB/s) | T=8: %4.2f ms (%4.0f GB/s) | B=16: %4.2f ms (%4.0f GB/s) | MaxErr=%.5f",
                 name, ms1, mbDRAM/ms1, fp16BytesRing/ms1, ms8, fp16BytesRing*8.0/ms8, ms16, fp16BytesRing*16.0/ms16, maxErr))
    print(String(format: "    -> 36L 8B Dense B=16 Pass: %4.1f ms | Block-Diffusion (4-step): %5.1f tok/s | (3-step): %5.1f tok/s (ZERO drafter!)",
                 pass16_36L, diff4TokS, diff3TokS))
}

runHoloBench(name: "Holo D=8  (512KB L2, 2.0 b/w)", bw: 2.0, p1: pD8_1,  pA: pD8_A,  uBuf: uD8Buf,  iBufs: idx8Bufs,  bytesPerMat: idx8Bytes,  D: 8)
runHoloBench(name: "Holo D=16 (1.0MB L2, 1.0 b/w)", bw: 1.0, p1: pD16_1, pA: pD16_A, uBuf: uD16Buf, iBufs: idx16Bufs, bytesPerMat: idx16Bytes, D: 16)

// Also benchmark FlashDiff-Metal B=16 with Phase 1 Pure32 QTIP 1.5 b/w!
var pq8 = HoloP(M: UInt32(M), K: UInt32(K), T: 8, pad0: 0)
var pq16 = HoloP(M: UInt32(M), K: UInt32(K), T: 16, pad0: 0)
let msQ8 = bench(6) { enc in
    for i in 0..<nCold {
        enc.setComputePipelineState(pQ15_A)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(q15Bufs[i], offset: 0, index: 1)
        enc.setBuffer(rowScBuf, offset: 0, index: 2); enc.setBuffer(outBuf, offset: 0, index: 3)
        enc.setBytes(&pq8, length: MemoryLayout<HoloP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}
let msQ16 = bench(6) { enc in
    for i in 0..<nCold {
        enc.setComputePipelineState(pQ15_A)
        enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(q15Bufs[i], offset: 0, index: 1)
        enc.setBuffer(rowScBuf, offset: 0, index: 2); enc.setBuffer(outBuf, offset: 0, index: 3)
        enc.setBytes(&pq16, length: MemoryLayout<HoloP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}
let passQ16_36L = (msQ16 / Double(nCold)) * Double(nL) * 3.833
print(String(format: "  QTIP 1.5 b/w (Zero-LUT Reg)  | T=8: %4.2f ms (%4.0f GB/s FP16) | B=16: %4.2f ms (%4.0f GB/s FP16!!)",
             msQ8, fp16BytesRing*8.0/msQ8, msQ16, fp16BytesRing*16.0/msQ16))
print(String(format: "    -> 36L 8B Dense B=16 Pass: %4.1f ms | Block-Diffusion (4-step): %5.1f tok/s | (3-step): %5.1f tok/s (with 35%% Sparsity: ~%.0f tok/s!)",
             passQ16_36L, 16000.0/(4.0*passQ16_36L), 16000.0/(3.0*passQ16_36L), 16000.0/(3.0*passQ16_36L*0.65)))
