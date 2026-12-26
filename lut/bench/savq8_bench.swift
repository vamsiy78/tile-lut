import Foundation
import Metal

struct SavqP {
    var M: UInt32      // rows (2048 for GLM-5.3-Flash routed expert gate/up)
    var K: UInt32      // cols (4096)
    var T: UInt32      // 1, 8, or 16
    var pad0: UInt32
}

let msl = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct SavqP { uint M; uint K; uint T; uint pad0; };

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

inline half4 apply_s4(half4 v, uint s4) {
    return as_type<half4>(as_type<ushort4>(v) ^ SIGN4[s4]);
}

// ============================================================================
// 1. Sign-Abs-VQ8-256 (4 KB Threadgroup SRAM, 2.000 b/w: 1 uint16 = 8 weights)
//    bits 0..7 = abs shape in [0..255], bits 8..11 = sign w0..w3, bits 12..15 = sign w4..w7
// ============================================================================
kernel void savq8_256_t1(
    constant half4*      x4     [[buffer(0)]],
    device const half4*  cb256  [[buffer(1)]], // [256 * 2] = 4 KB -> loaded into SRAM once/TG!
    device const ushort* codes  [[buffer(2)]], // [M, K/8]
    device const half*   rowSc  [[buffer(3)]], // [M]
    device float*        out    [[buffer(4)]], // [M]
    constant SavqP&      p      [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane; // 128 threads
    threadgroup half4 cb_sh[512];  // 4 KB SRAM (zero L2 reads during compute!)
    cb_sh[tid]       = cb256[tid];
    cb_sh[tid + 128] = cb256[tid + 128];
    cb_sh[tid + 256] = cb256[tid + 256];
    cb_sh[tid + 384] = cb256[tid + 384];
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
        half4 w0 = apply_s4(cb_sh[idx * 2u],      (c >> 8u)  & 15u);
        half4 w1 = apply_s4(cb_sh[idx * 2u + 1u], (c >> 12u) & 15u);
        acc = fma(w0, x4[b * 2u],      acc);
        acc = fma(w1, x4[b * 2u + 1u], acc);
    }
    float sum = float((acc.x + acc.y) + (acc.z + acc.w));
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}

kernel void savq8_256_amx16(
    constant half4*      x4     [[buffer(0)]],
    device const half4*  cb256  [[buffer(1)]],
    device const ushort* codes  [[buffer(2)]],
    device const half*   rowSc  [[buffer(3)]],
    device float*        out    [[buffer(4)]],
    constant SavqP&      p      [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid * 64u;
    if (m0 >= p.M) return;
    uint tid = sg_id * 32u + lane;
    threadgroup half4 cb_sh[512];  // 4 KB
    threadgroup half  W_sh[64*64]; // 8 KB
    threadgroup half  X_sh[16*64]; // 2 KB
    threadgroup float O_sh[4*64];  // 1 KB -> Total 15 KB SRAM!
    cb_sh[tid]       = cb256[tid];       cb_sh[tid + 128] = cb256[tid + 128];
    cb_sh[tid + 256] = cb256[tid + 256]; cb_sh[tid + 384] = cb256[tid + 384];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rl = tid >> 1, sub = tid & 1u, r = m0 + rl;
    bool valid = (r < p.M);
    uint nBlk = p.K >> 3, k4 = p.K >> 2, nt = p.T;
    device const ushort* cr = codes + uint64_t(valid ? r : 0u) * nBlk;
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
            uint b0 = (kb >> 3) + sub * 4u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                uint c = uint(cr[b0 + i]);
                uint idx = c & 0xFFu;
                W4[wd + i*2u]      = apply_s4(cb_sh[idx*2u],      (c >> 8u)  & 15u);
                W4[wd + i*2u + 1u] = apply_s4(cb_sh[idx*2u + 1u], (c >> 12u) & 15u);
            }
        } else { for (uint i = 0u; i < 8u; ++i) W4[wd + i] = 0; }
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
    #define FLUSH_S(ACC, ROFF, TOFF) { \\
        simdgroup_store((ACC), os, 8u, ulong2(0,0), false); \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
        for (uint idx = lane; idx < 64u; idx += 32u) { \\
            uint gr = m0 + sg_id * 16u + (ROFF) + (idx >> 3), t = (TOFF) + (idx & 7u); \\
            if (gr < p.M && t < nt) out[uint64_t(t) * p.M + gr] = os[idx] * float(rowSc[gr]); \\
        } \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
    }
    FLUSH_S(a00, 0u, 0u) FLUSH_S(a10, 8u, 0u)
    if (nt > 8u) { FLUSH_S(a01, 0u, 8u) FLUSH_S(a11, 8u, 8u) }
    #undef FLUSH_S
}

// ============================================================================
// 2. Sign-Abs-VQ8-16 (256 B SRAM, 1.500 b/w: 3 uint32 = 8x12b = 64 weights)
//    bits 0..3 = abs shape in [0..15], bits 4..7 = sign w0..w3, bits 8..11 = sign w4..w7
// ============================================================================
inline void dec_12b(uint c, threadgroup const half4* cb, thread half4& w0, thread half4& w1) {
    uint idx = c & 15u;
    w0 = apply_s4(cb[idx * 2u],      (c >> 4u) & 15u);
    w1 = apply_s4(cb[idx * 2u + 1u], (c >> 8u) & 15u);
}

kernel void savq8_16_t1(
    constant half4*     x4    [[buffer(0)]],
    device const half4* cb16  [[buffer(1)]], // [16 * 2] = 256 BYTES!
    device const uint*  words [[buffer(2)]], // [M, (K/64)*3]
    device const half*  rowSc [[buffer(3)]],
    device float*       out   [[buffer(4)]],
    constant SavqP&     p     [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    threadgroup half4 cb_sh[32];
    if (tid < 32u) cb_sh[tid] = cb16[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint nb = p.K >> 6;
    device const uint* wr = words + uint64_t(r) * nb * 3u;
    half4 acc = half4(0.0h);

    for (uint b = lane8; b < nb; b += 8u) {
        uint w0 = wr[b*3u], w1 = wr[b*3u + 1u], w2 = wr[b*3u + 2u];
        uint c[8] = {
            w0 & 0xFFFu, (w0 >> 12u) & 0xFFFu, ((w0 >> 24u) | (w1 << 8u)) & 0xFFFu, (w1 >> 4u) & 0xFFFu,
            (w1 >> 16u) & 0xFFFu, ((w1 >> 28u) | (w2 << 4u)) & 0xFFFu, (w2 >> 8u) & 0xFFFu, (w2 >> 20u) & 0xFFFu
        };
        uint xo = b * 16u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            half4 a, bb; dec_12b(c[i], cb_sh, a, bb);
            acc = fma(a,  x4[xo + i*2u],      acc);
            acc = fma(bb, x4[xo + i*2u + 1u], acc);
        }
    }
    float sum = float((acc.x + acc.y) + (acc.z + acc.w));
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}

kernel void savq8_16_amx16(
    constant half4*     x4    [[buffer(0)]],
    device const half4* cb16  [[buffer(1)]],
    device const uint*  words [[buffer(2)]],
    device const half*  rowSc [[buffer(3)]],
    device float*       out   [[buffer(4)]],
    constant SavqP&     p     [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid * 64u;
    if (m0 >= p.M) return;
    uint tid = sg_id * 32u + lane;
    threadgroup half4 cb_sh[32];
    threadgroup half  W_sh[64*64];
    threadgroup half  X_sh[16*64];
    threadgroup float O_sh[4*64];
    if (tid < 32u) cb_sh[tid] = cb16[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rl = tid >> 1, sub = tid & 1u, r = m0 + rl;
    bool valid = (r < p.M);
    uint nb = p.K >> 6, k4 = p.K >> 2, nt = p.T;
    device const uint* wr = words + uint64_t(valid ? r : 0u) * nb * 3u;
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
            uint c[4];
            if (sub == 0u) {
                uint w0 = wr[o], w1 = wr[o + 1u];
                c[0] = w0 & 0xFFFu; c[1] = (w0 >> 12u) & 0xFFFu;
                c[2] = ((w0 >> 24u) | (w1 << 8u)) & 0xFFFu; c[3] = (w1 >> 4u) & 0xFFFu;
            } else {
                uint w1 = wr[o + 1u], w2 = wr[o + 2u];
                c[0] = (w1 >> 16u) & 0xFFFu; c[1] = ((w1 >> 28u) | (w2 << 4u)) & 0xFFFu;
                c[2] = (w2 >> 8u) & 0xFFFu; c[3] = (w2 >> 20u) & 0xFFFu;
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                half4 a, bb; dec_12b(c[i], cb_sh, a, bb);
                W4[wd + i*2u] = a; W4[wd + i*2u + 1u] = bb;
            }
        } else { for (uint i = 0u; i < 8u; ++i) W4[wd + i] = 0; }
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
    #define FLUSH_S16(ACC, ROFF, TOFF) { \\
        simdgroup_store((ACC), os, 8u, ulong2(0,0), false); \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
        for (uint idx = lane; idx < 64u; idx += 32u) { \\
            uint gr = m0 + sg_id * 16u + (ROFF) + (idx >> 3), t = (TOFF) + (idx & 7u); \\
            if (gr < p.M && t < nt) out[uint64_t(t) * p.M + gr] = os[idx] * float(rowSc[gr]); \\
        } \\
        simdgroup_barrier(mem_flags::mem_threadgroup); \\
    }
    FLUSH_S16(a00, 0u, 0u) FLUSH_S16(a10, 8u, 0u)
    if (nt > 8u) { FLUSH_S16(a01, 0u, 8u) FLUSH_S16(a11, 8u, 8u) }
    #undef FLUSH_S16
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: msl, options: nil)
func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func mkB(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }

let p256_1 = mkP("savq8_256_t1"), p256_A = mkP("savq8_256_amx16")
let p16_1  = mkP("savq8_16_t1"),  p16_A  = mkP("savq8_16_amx16")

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

var rng: UInt64 = 0x123456789ABCDEF0
func nextU32() -> UInt32 { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return UInt32((rng &* 2685821657736338717) >> 32) }
func randPos() -> Float { Float(nextU32() & 0xFFF) / 2048.0 + 0.05 }

// Exact GLM-5.3-Flash routed expert shape: M=2048, K=4096 (8.39M weights/proj; 48 cold matrices = 100.7 MB @ 2.0b/w!)
let M = 2048, K = 4096, nCold = 48
let cb256Buf = mkB(256 * 8 * 2), cb16Buf = mkB(16 * 8 * 2)
do {
    let p256 = cb256Buf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(256 * 8) { p256[i] = Float16(randPos()) }
    let p16 = cb16Buf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(16 * 8) { p16[i] = Float16(randPos()) }
}

let bytes256 = M * (K / 8) * 2
let bytes16  = M * (K / 64) * 12
let c256Bufs = (0..<nCold).map { _ -> MTLBuffer in
    let b = mkB(bytes256); let p = b.contents().assumingMemoryBound(to: UInt16.self)
    for i in 0..<(bytes256 / 2) { p[i] = UInt16(truncatingIfNeeded: nextU32()) }; return b
}
let c16Bufs = (0..<nCold).map { _ -> MTLBuffer in
    let b = mkB(bytes16); let p = b.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<(bytes16 / 4) { p[i] = nextU32() }; return b
}

let rowScBuf = mkB(M * 2), xBuf = mkB(16 * K * 2), outBuf = mkB(16 * M * 4)
do {
    let sp = rowScBuf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<M { sp[i] = Float16(0.02 + 0.005 * Float(i & 7)) }
    let xp = xBuf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(16 * K) { xp[i] = Float16((Float(Int32(bitPattern: nextU32()) >> 20) / 1024.0) * 0.25) }
}

print("\n===========================================================================================================")
print("Phase 4 M4.2c: Sign-Abs-VQ8 (Zero-L2 SRAM Codebook + 1-XOR Sign) on GLM-5.3-Flash Expert Shapes | \(dev.name)")
print(String(format: "Expert Proj: M=%d, K=%d | Cold Ring: %dx matrices (%.1f MB FP16 equiv)", M, K, nCold, Double(nCold*M*K*2)/1e6))
print("===========================================================================================================")

let fp16RingMB = Double(nCold * M * K * 2) / 1e6

func testSAVQ(_ name: String, _ p1: MTLComputePipelineState, _ pA: MTLComputePipelineState,
              _ cbBuf: MTLBuffer, _ bufs: [MTLBuffer], _ bPerMat: Int, _ is16: Bool) {
    let dramRingMB = Double(nCold * bPerMat) / 1e6
    var pa1 = SavqP(M: UInt32(M), K: UInt32(K), T: 1, pad0: 0)
    var pa8 = SavqP(M: UInt32(M), K: UInt32(K), T: 8, pad0: 0)
    var pa16 = SavqP(M: UInt32(M), K: UInt32(K), T: 16, pad0: 0)

    let ms1 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(p1)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(cbBuf, offset: 0, index: 1)
            enc.setBuffer(bufs[i], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBytes(&pa1, length: MemoryLayout<SavqP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (M + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    let ms8 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pA)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(cbBuf, offset: 0, index: 1)
            enc.setBuffer(bufs[i], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBytes(&pa8, length: MemoryLayout<SavqP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    let ms16 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pA)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(cbBuf, offset: 0, index: 1)
            enc.setBuffer(bufs[i], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBytes(&pa16, length: MemoryLayout<SavqP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    // Exact CPU parity on B=16 (tok 0 and tok 15, first 32 rows)
    let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pA)
    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(cbBuf, offset: 0, index: 1)
    enc.setBuffer(bufs[0], offset: 0, index: 2); enc.setBuffer(rowScBuf, offset: 0, index: 3)
    enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBytes(&pa16, length: MemoryLayout<SavqP>.stride, index: 5)
    enc.dispatchThreadgroups(MTLSize(width: (M + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

    let cbp = cbBuf.contents().assumingMemoryBound(to: Float16.self)
    let xp = xBuf.contents().assumingMemoryBound(to: Float16.self)
    let sp = rowScBuf.contents().assumingMemoryBound(to: Float16.self)
    let op = outBuf.contents().assumingMemoryBound(to: Float.self)
    var maxErr: Float = 0
    for r in 0..<32 {
        var a0: Float = 0, a15: Float = 0
        if !is16 {
            let cp = bufs[0].contents().assumingMemoryBound(to: UInt16.self).advanced(by: r * (K / 8))
            for b in 0..<(K / 8) {
                let c = Int(cp[b]); let idx = c & 0xFF; let s8 = (c >> 8) & 0xFF
                for j in 0..<8 {
                    let sgn: Float = ((s8 >> j) & 1) != 0 ? -1.0 : 1.0
                    let w = Float(cbp[idx * 8 + j]) * sgn
                    a0 += w * Float(xp[b * 8 + j]); a15 += w * Float(xp[15 * K + b * 8 + j])
                }
            }
        } else {
            let wp = bufs[0].contents().assumingMemoryBound(to: UInt32.self).advanced(by: r * (K / 64) * 3)
            for blk in 0..<(K / 64) {
                let w0 = wp[blk*3], w1 = wp[blk*3+1], w2 = wp[blk*3+2]
                let cs: [UInt32] = [
                    w0 & 0xFFF, (w0 >> 12) & 0xFFF, ((w0 >> 24) | (w1 << 8)) & 0xFFF, (w1 >> 4) & 0xFFF,
                    (w1 >> 16) & 0xFFF, ((w1 >> 28) | (w2 << 4)) & 0xFFF, (w2 >> 8) & 0xFFF, (w2 >> 20) & 0xFFF
                ]
                for i in 0..<8 {
                    let idx = Int(cs[i] & 15); let s8 = Int((cs[i] >> 4) & 0xFF)
                    for j in 0..<8 {
                        let sgn: Float = ((s8 >> j) & 1) != 0 ? -1.0 : 1.0
                        let w = Float(cbp[idx * 8 + j]) * sgn
                        let col = blk * 64 + i * 8 + j
                        a0 += w * Float(xp[col]); a15 += w * Float(xp[15 * K + col])
                    }
                }
            }
        }
        a0 *= Float(sp[r]); a15 *= Float(sp[r])
        maxErr = max(maxErr, max(abs(a0 - op[r]), abs(a15 - op[15 * M + r])))
    }

    // Full 42-layer active routed MoE (336 experts x 3 projs = 1008 matrices)
    let ms336_T1 = (ms1 / Double(nCold)) * 1008.0
    print(String(format: "  %@ | T=1: %4.2f ms (%4.1f DRAM / %3.0f FP16 GB/s) | T=8: %4.2f ms (%4.0f GB/s) | B=16: %4.2f ms (%4.0f GB/s) | MaxErr=%.5f",
                 name, ms1, dramRingMB/ms1, fp16RingMB/ms1, ms8, fp16RingMB*8.0/ms8, ms16, fp16RingMB*16.0/ms16, maxErr))
    print(String(format: "    -> Full 42L Active Routed MoE (336 experts, 8.46B active): T=1 = %4.1f ms (if RAM-hot!)", ms336_T1))
}

testSAVQ("Sign-Abs-VQ8-256 (4KB SRAM, 2.0b/w)", p256_1, p256_A, cb256Buf, c256Bufs, bytes256, false)
testSAVQ("Sign-Abs-VQ8-16  (256B SRAM, 1.5b/w)", p16_1, p16_A, cb16Buf, c16Bufs, bytes16, true)
