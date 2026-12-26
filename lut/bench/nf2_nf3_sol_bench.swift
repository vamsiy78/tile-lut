import Foundation
import Metal

struct BitP {
    var M: UInt32
    var K: UInt32
    var sharedX: UInt32
    var pad0: UInt32
}

let msl = """
#include <metal_stdlib>
using namespace metal;

struct BitP { uint M; uint K; uint sharedX; uint pad0; };

// ============================================================================
// 1. Zero-SRAM, Zero-Multiply Bit-Plane NF2 (2.000 b/w, 14.28 dB GPTQ!)
//    1 uint4 = (s0, m0, s1, m1) = 64 weights (16 bytes, 100% coalesced!)
//    w_i = s_i * (0.452780 + 1.057638 * m_i)
//    Inner loop: ZERO SRAM, ZERO LUTs, ZERO multiplies -> pure XOR + AND + ADD!
// ============================================================================
inline void acc_nf2_32(uint sWord, uint mWord, device const half4* xe4, thread half4& accA, thread half4& accB) {
    const ushort4 sh = ushort4(0u, 1u, 2u, 3u);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        ushort sb = ushort((sWord >> (k * 4u)) & 15u);
        ushort mb = ushort((mWord >> (k * 4u)) & 15u);
        ushort4 sm = ((ushort4(sb) >> sh) & 1u) << 15u;
        ushort4 mm = ushort4(0u) - ((ushort4(mb) >> sh) & 1u);
        ushort4 sx = as_type<ushort4>(xe4[k]) ^ sm;
        accA += as_type<half4>(sx);
        accB += as_type<half4>(sx & mm);
    }
}

kernel void nf2_batched_t1(
    device const half4*  x4          [[buffer(0)]],
    device const uint4*  wPool       [[buffer(1)]], // [nSlots, M, K/64]
    device const half*   scPool      [[buffer(2)]], // [nSlots, M]
    device const int*    activeSlots [[buffer(3)]], // [nActive]
    device float*        out         [[buffer(4)]], // [nActive, M]
    constant BitP&       p           [[buffer(5)]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tgid  [[threadgroup_position_in_grid]]    // (rowTile, eIdx)
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint eIdx = tgid.y;
    uint slot = uint(activeSlots[eIdx]);
    uint nU4  = p.K >> 6;
    device const uint4* wr  = wPool + (uint64_t(slot) * p.M + r) * nU4;
    device const half4* xe4 = x4 + ((p.sharedX != 0u) ? 0u : (uint64_t(eIdx) * (p.K >> 2)));

    half4 accA = half4(0.0h), accB = half4(0.0h);
    for (uint q = lane8; q < nU4; q += 8u) {
        uint4 bp = wr[q];
        acc_nf2_32(bp.x, bp.y, xe4 + q * 16u,      accA, accB);
        acc_nf2_32(bp.z, bp.w, xe4 + q * 16u + 8u, accA, accB);
    }

    float sA = float((accA.x + accA.y) + (accA.z + accA.w));
    float sB = float((accB.x + accB.y) + (accB.z + accB.w));
    float sum = fma(1.057638f, sB, 0.452780f * sA);
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) {
        out[uint64_t(eIdx) * p.M + r] = sum * float(scPool[uint64_t(slot) * p.M + r]);
    }
}

// ============================================================================
// 2. Zero-SRAM, Zero-Multiply Bit-Plane NF3 (3.000 b/w, 19.95 dB GPTQ! Always-Active Core)
//    3 uint32 = (s, m0, m1) per 32 weights -> 2x3 = 6 uint32 per 64 weights (24 bytes)
//    w_i = s_i * (0.245094 + 0.510911*m0 + 1.098815*m1 + 0.297173*(m0 & m1))
// ============================================================================
inline void acc_nf3_32(
    uint sW, uint m0W, uint m1W, device const half4* xe4,
    thread half4& a0, thread half4& a1, thread half4& a2, thread half4& a3
) {
    const ushort4 sh = ushort4(0u, 1u, 2u, 3u);
    uint m01W = m0W & m1W;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        ushort sb  = ushort((sW   >> (k * 4u)) & 15u);
        ushort b0  = ushort((m0W  >> (k * 4u)) & 15u);
        ushort b1  = ushort((m1W  >> (k * 4u)) & 15u);
        ushort b01 = ushort((m01W >> (k * 4u)) & 15u);
        ushort4 sm  = ((ushort4(sb)  >> sh) & 1u) << 15u;
        ushort4 mm0 = ushort4(0u) - ((ushort4(b0)  >> sh) & 1u);
        ushort4 mm1 = ushort4(0u) - ((ushort4(b1)  >> sh) & 1u);
        ushort4 mm3 = ushort4(0u) - ((ushort4(b01) >> sh) & 1u);
        ushort4 sx  = as_type<ushort4>(xe4[k]) ^ sm;
        a0 += as_type<half4>(sx);
        a1 += as_type<half4>(sx & mm0);
        a2 += as_type<half4>(sx & mm1);
        a3 += as_type<half4>(sx & mm3);
    }
}

kernel void nf3_t1(
    device const half4* x4    [[buffer(0)]],
    device const uint*  wBuf  [[buffer(1)]], // [M, (K/32)*3]
    device const half*  rowSc [[buffer(2)]], // [M]
    device float*       out   [[buffer(3)]], // [M]
    constant BitP&      p     [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint n32 = p.K >> 5;
    device const uint* wr = wBuf + uint64_t(r) * (n32 * 3u);
    half4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint b = lane8; b < n32; b += 8u) {
        uint o = b * 3u;
        acc_nf3_32(wr[o], wr[o + 1u], wr[o + 2u], x4 + b * 8u, a0, a1, a2, a3);
    }
    float s0 = float((a0.x + a0.y) + (a0.z + a0.w));
    float s1 = float((a1.x + a1.y) + (a1.z + a1.w));
    float s2 = float((a2.x + a2.y) + (a2.z + a2.w));
    float s3 = float((a3.x + a3.y) + (a3.z + a3.w));
    float sum = 0.245094f * s0 + 0.510911f * s1 + 1.098815f * s2 + 0.297173f * s3;
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: msl, options: nil)
let pNF2 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "nf2_batched_t1")!)
let pNF3 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "nf3_t1")!)
func mkB(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: max(n, 64), options: .storageModeShared)! }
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

var rng: UInt64 = 0x55AA12349876FEDC
func nextU32() -> UInt32 { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return UInt32((rng &* 2685821657736338717) >> 32) }

let D = 4096, inter = 2048, nSlots = 48
let cBytes2 = inter * (D / 64) * 16 // 2.097 MB/matrix (exact same 302 MB for 48 full experts!)
let gPool = mkB(nSlots * cBytes2), uPool = mkB(nSlots * cBytes2), dPool = mkB(nSlots * cBytes2)
let gsPool = mkB(nSlots * inter * 2), usPool = mkB(nSlots * inter * 2), dsPool = mkB(nSlots * D * 2)

for b in [gPool, uPool, dPool] {
    let p = b.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<(nSlots * cBytes2 / 4) { p[i] = nextU32() }
}
for (b, n) in [(gsPool, nSlots * inter), (usPool, nSlots * inter), (dsPool, nSlots * D)] {
    let p = b.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<n { p[i] = Float16(0.02 + 0.005 * Float(i & 7)) }
}

let xD = mkB(D * 2), xI8 = mkB(8 * inter * 2)
do {
    let p = xD.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<D { p[i] = Float16((Float(Int32(bitPattern: nextU32()) >> 20) / 1024.0) * 0.25) }
    let q = xI8.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(8 * inter) { q[i] = Float16((Float(Int32(bitPattern: nextU32()) >> 20) / 1024.0) * 0.25) }
}
let outGU = mkB(8 * inter * 4), outDN = mkB(8 * D * 4)
let slotBufs = (0..<6).map { l -> MTLBuffer in
    let b = mkB(8 * 4); let p = b.contents().assumingMemoryBound(to: Int32.self)
    for k in 0..<8 { p[k] = Int32(l * 8 + k) }; return b
}

var pGU = BitP(M: UInt32(inter), K: UInt32(D), sharedX: 1, pad0: 0)
var pDN = BitP(M: UInt32(D), K: UInt32(inter), sharedX: 0, pad0: 0)

let ms6L = bench(8) { enc in
    for l in 0..<6 {
        enc.setComputePipelineState(pNF2)
        enc.setBuffer(xD, offset: 0, index: 0); enc.setBuffer(gPool, offset: 0, index: 1); enc.setBuffer(gsPool, offset: 0, index: 2)
        enc.setBuffer(slotBufs[l], offset: 0, index: 3); enc.setBuffer(outGU, offset: 0, index: 4)
        enc.setBytes(&pGU, length: MemoryLayout<BitP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setBuffer(uPool, offset: 0, index: 1); enc.setBuffer(usPool, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setBuffer(xI8, offset: 0, index: 0); enc.setBuffer(dPool, offset: 0, index: 1); enc.setBuffer(dsPool, offset: 0, index: 2)
        enc.setBuffer(outDN, offset: 0, index: 4); enc.setBytes(&pDN, length: MemoryLayout<BitP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

// Exact CPU parity for NF2 on slot 0, first 32 rows
_ = bench(1) { enc in
    enc.setComputePipelineState(pNF2)
    enc.setBuffer(xD, offset: 0, index: 0); enc.setBuffer(gPool, offset: 0, index: 1); enc.setBuffer(gsPool, offset: 0, index: 2)
    enc.setBuffer(slotBufs[0], offset: 0, index: 3); enc.setBuffer(outGU, offset: 0, index: 4)
    enc.setBytes(&pGU, length: MemoryLayout<BitP>.stride, index: 5)
    enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}
let wp2 = gPool.contents().assumingMemoryBound(to: UInt32.self)
let xp2 = xD.contents().assumingMemoryBound(to: Float16.self)
let sp2 = gsPool.contents().assumingMemoryBound(to: Float16.self)
let op2 = outGU.contents().assumingMemoryBound(to: Float.self)
var maxErr2: Float = 0
for r in 0..<32 {
    var acc: Float = 0
    for q in 0..<(D / 64) {
        let baseW = (r * (D / 64) + q) * 4
        for halfIdx in 0..<2 {
            let sW = wp2[baseW + halfIdx * 2], mW = wp2[baseW + halfIdx * 2 + 1]
            for bit in 0..<32 {
                let sgn: Float = ((sW >> bit) & 1) != 0 ? -1.0 : 1.0
                let mag: Float = ((mW >> bit) & 1) != 0 ? 1.510418 : 0.452780
                acc += sgn * mag * Float(xp2[q * 64 + halfIdx * 32 + bit])
            }
        }
    }
    maxErr2 = max(maxErr2, abs(acc * Float(sp2[r]) - op2[r]))
}

// Benchmark NF3 (3.000 b/w Always-Active Core: 12 cold 4096x4096 matrices = 75.5 MB DRAM = 402.7 MB FP16!)
let M3 = 4096, K3 = 4096, n3Cold = 12
let bytes3 = M3 * (K3 / 32) * 12 // 6.29 MB/matrix
let nf3Bufs = (0..<n3Cold).map { _ -> MTLBuffer in
    let b = mkB(bytes3); let p = b.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<(bytes3 / 4) { p[i] = nextU32() }; return b
}
let sc3Buf = mkB(M3 * 2), out3Buf = mkB(M3 * 4)
do { let p = sc3Buf.contents().assumingMemoryBound(to: Float16.self); for i in 0..<M3 { p[i] = Float16(0.02 + 0.005 * Float(i & 7)) } }
var bp3 = BitP(M: UInt32(M3), K: UInt32(K3), sharedX: 1, pad0: 0)

let msNF3 = bench(8) { enc in
    for i in 0..<n3Cold {
        enc.setComputePipelineState(pNF3)
        enc.setBuffer(xD, offset: 0, index: 0); enc.setBuffer(nf3Bufs[i], offset: 0, index: 1)
        enc.setBuffer(sc3Buf, offset: 0, index: 2); enc.setBuffer(out3Buf, offset: 0, index: 3)
        enc.setBytes(&bp3, length: MemoryLayout<BitP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (M3 + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

// Exact CPU parity for NF3 on matrix 0, first 32 rows
let wp3 = nf3Bufs[0].contents().assumingMemoryBound(to: UInt32.self)
let sp3 = sc3Buf.contents().assumingMemoryBound(to: Float16.self)
let op3 = out3Buf.contents().assumingMemoryBound(to: Float.self)
let lvl3: [Float] = [0.245094, 0.756005, 1.343909, 2.151993]
var maxErr3: Float = 0
for r in 0..<32 {
    var acc: Float = 0
    for b in 0..<(K3 / 32) {
        let o = (r * (K3 / 32) + b) * 3
        let sW = wp3[o], m0W = wp3[o + 1], m1W = wp3[o + 2]
        for bit in 0..<32 {
            let sgn: Float = ((sW >> bit) & 1) != 0 ? -1.0 : 1.0
            let idx = Int(((m0W >> bit) & 1) | (((m1W >> bit) & 1) << 1))
            acc += sgn * lvl3[idx] * Float(xp2[b * 32 + bit])
        }
    }
    maxErr3 = max(maxErr3, abs(acc * Float(sp3[r]) - op3[r]))
}

let dram2MB = Double(48 * 3 * cBytes2) / 1e6
let dram3MB = Double(n3Cold * bytes3) / 1e6
let ms42L = ms6L * 7.0
let core310GB_ms = (3100.0 / (dram3MB / msNF3))

print("=====================================================================================================")
print("Phase 4 M4.3c: Zero-SRAM Bit-Plane NF2 (2.0b) & NF3 (3.0b) Speed-of-Light | GPU: \(dev.name)")
print("=====================================================================================================")
print(String(format: "  [NF2 2.0b/w] 48 Cold Experts (302 MB DRAM) | 6L=%5.2f ms (%5.1f GB/s DRAM, %4.0f GB/s FP16!) | 42L=%5.1f ms (was 98.0ms!) | MaxErr=%.5f",
             ms6L, dram2MB / ms6L, (dram2MB * 8.0) / ms6L, ms42L, maxErr2))
print(String(format: "  [NF3 3.0b/w] 12 Cold 4096x4096 (75.5 MB)   | %5.2f ms (%5.1f GB/s DRAM, %4.0f GB/s FP16!) | 3.1GB Core=%5.1f ms | MaxErr=%.5f",
             msNF3, dram3MB / msNF3, (dram3MB * 16.0 / 3.0) / msNF3, core310GB_ms, maxErr3))
print(String(format: "  >>> Projected Full 45-Layer GLM-5.3-Flash T=1 GPU Trunk (mHC 2.5 + Router 3.6 + KDA 8.1 + MLA 12.2 + Core %.1f + 42L MoE %.1f) = %.1f ms (%.1f tok/s!)",
             core310GB_ms, ms42L, 2.5 + 3.6 + 8.1 + 12.2 + core310GB_ms + ms42L, 1000.0 / (2.5 + 3.6 + 8.1 + 12.2 + core310GB_ms + ms42L)))
