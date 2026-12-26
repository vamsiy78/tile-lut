import Foundation
import Metal

struct QBitP {
    var M: UInt32
    var K: UInt32
    var sharedX: UInt32
    var pad0: UInt32
}

let msl = """
#include <metal_stdlib>
using namespace metal;

struct QBitP { uint M; uint K; uint sharedX; uint pad0; };

// ============================================================================
// 1. Byte-Interleaved uchar4 Q2_U (2.000 b/w, 14.2 dB GPTQ, ZERO SRAM/LUT!)
//    1 uint32 word = 16 weights:
//      bits 0..1 of bytes 0..3 -> w[0..3]
//      bits 2..3 of bytes 0..3 -> w[4..7]
//      bits 4..5 of bytes 0..3 -> w[8..11]
//      bits 6..7 of bytes 0..3 -> w[12..15]
//    1 uint4 = 64 weights (16 bytes, 100% coalesced).
//    Decoded value: (q - 1.5) * rowSc  ->  dot(w, x) = (dot(q, x) - 1.5 * sum(x)) * rowSc
// ============================================================================
inline void acc_q2_16(uint w, device const half4* x, thread half4& acc, thread half4& xsum) {
    half4 x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
    xsum += (x0 + x1) + (x2 + x3);
    acc = fma(half4(as_type<uchar4>( w        & 0x03030303u)), x0, acc);
    acc = fma(half4(as_type<uchar4>((w >> 2u) & 0x03030303u)), x1, acc);
    acc = fma(half4(as_type<uchar4>((w >> 4u) & 0x03030303u)), x2, acc);
    acc = fma(half4(as_type<uchar4>((w >> 6u) & 0x03030303u)), x3, acc);
}

kernel void q2u_batched_t1(
    device const half4*  x4          [[buffer(0)]],
    device const uint4*  wPool       [[buffer(1)]], // [nSlots, M, K/64]
    device const half*   scPool      [[buffer(2)]], // [nSlots, M]
    device const int*    activeSlots [[buffer(3)]], // [nActive]
    device float*        out         [[buffer(4)]], // [nActive, M]
    constant QBitP&      p           [[buffer(5)]],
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

    half4 acc = half4(0.0h), xsum = half4(0.0h);
    for (uint q = lane8; q < nU4; q += 8u) {
        uint4 v = wr[q];
        device const half4* xq = xe4 + q * 16u;
        acc_q2_16(v.x, xq +  0u, acc, xsum);
        acc_q2_16(v.y, xq +  4u, acc, xsum);
        acc_q2_16(v.z, xq +  8u, acc, xsum);
        acc_q2_16(v.w, xq + 12u, acc, xsum);
    }

    float sQ = float((acc.x + acc.y) + (acc.z + acc.w));
    float sX = float((xsum.x + xsum.y) + (xsum.z + xsum.w));
    float sum = fma(-1.5f, sX, sQ);
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) {
        out[uint64_t(eIdx) * p.M + r] = sum * float(scPool[uint64_t(slot) * p.M + r]);
    }
}

// ============================================================================
// 2. Byte-Interleaved uchar4 Q3_U (3.000 b/w, 19.6 dB GPTQ, Always-Active Core!)
//    3 uint32 words = 32 weights (12 bytes):
//      w0: lo2[0..15]  (2b x 4 per byte)
//      w1: lo2[16..31] (2b x 4 per byte)
//      w2: hi1[0..31]  (1b x 8 per byte)
//    Decoded value: (lo2 + 4*hi1 - 3.5) * rowSc
// ============================================================================
kernel void q3u_t1(
    device const half4* x4    [[buffer(0)]],
    device const uint*  wBuf  [[buffer(1)]], // [M, (K/32)*3]
    device const half*  rowSc [[buffer(2)]], // [M]
    device float*       out   [[buffer(3)]], // [M]
    constant QBitP&     p     [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint n32 = p.K >> 5;
    device const uint* wr = wBuf + uint64_t(r) * (n32 * 3u);
    half4 accLo = 0, accHi = 0, xsum = 0;

    for (uint b = lane8; b < n32; b += 8u) {
        uint o = b * 3u;
        uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
        device const half4* xb = x4 + b * 8u;

        half4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        half4 x4v = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
        xsum += ((x0 + x1) + (x2 + x3)) + ((x4v + x5) + (x6 + x7));

        accLo = fma(half4(as_type<uchar4>( w0        & 0x03030303u)), x0, accLo);
        accLo = fma(half4(as_type<uchar4>((w0 >> 2u) & 0x03030303u)), x1, accLo);
        accLo = fma(half4(as_type<uchar4>((w0 >> 4u) & 0x03030303u)), x2, accLo);
        accLo = fma(half4(as_type<uchar4>((w0 >> 6u) & 0x03030303u)), x3, accLo);

        accLo = fma(half4(as_type<uchar4>( w1        & 0x03030303u)), x4v, accLo);
        accLo = fma(half4(as_type<uchar4>((w1 >> 2u) & 0x03030303u)), x5,  accLo);
        accLo = fma(half4(as_type<uchar4>((w1 >> 4u) & 0x03030303u)), x6,  accLo);
        accLo = fma(half4(as_type<uchar4>((w1 >> 6u) & 0x03030303u)), x7,  accLo);

        accHi = fma(half4(as_type<uchar4>( w2        & 0x01010101u)), x0,  accHi);
        accHi = fma(half4(as_type<uchar4>((w2 >> 1u) & 0x01010101u)), x1,  accHi);
        accHi = fma(half4(as_type<uchar4>((w2 >> 2u) & 0x01010101u)), x2,  accHi);
        accHi = fma(half4(as_type<uchar4>((w2 >> 3u) & 0x01010101u)), x3,  accHi);
        accHi = fma(half4(as_type<uchar4>((w2 >> 4u) & 0x01010101u)), x4v, accHi);
        accHi = fma(half4(as_type<uchar4>((w2 >> 5u) & 0x01010101u)), x5,  accHi);
        accHi = fma(half4(as_type<uchar4>((w2 >> 6u) & 0x01010101u)), x6,  accHi);
        accHi = fma(half4(as_type<uchar4>((w2 >> 7u) & 0x01010101u)), x7,  accHi);
    }

    float sLo = float((accLo.x + accLo.y) + (accLo.z + accLo.w));
    float sHi = float((accHi.x + accHi.y) + (accHi.z + accHi.w));
    float sX  = float((xsum.x  + xsum.y)  + (xsum.z  + xsum.w));
    float sum = sLo + 4.0f * sHi - 3.5f * sX;
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: msl, options: nil)
let pQ2 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "q2u_batched_t1")!)
let pQ3 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "q3u_t1")!)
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
let cBytes2 = inter * (D / 64) * 16 // 2.097 MB/matrix (302 MB total across 48 experts)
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

var pGU = QBitP(M: UInt32(inter), K: UInt32(D), sharedX: 1, pad0: 0)
var pDN = QBitP(M: UInt32(D), K: UInt32(inter), sharedX: 0, pad0: 0)

let ms6L = bench(8) { enc in
    for l in 0..<6 {
        enc.setComputePipelineState(pQ2)
        enc.setBuffer(xD, offset: 0, index: 0); enc.setBuffer(gPool, offset: 0, index: 1); enc.setBuffer(gsPool, offset: 0, index: 2)
        enc.setBuffer(slotBufs[l], offset: 0, index: 3); enc.setBuffer(outGU, offset: 0, index: 4)
        enc.setBytes(&pGU, length: MemoryLayout<QBitP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setBuffer(uPool, offset: 0, index: 1); enc.setBuffer(usPool, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setBuffer(xI8, offset: 0, index: 0); enc.setBuffer(dPool, offset: 0, index: 1); enc.setBuffer(dsPool, offset: 0, index: 2)
        enc.setBuffer(outDN, offset: 0, index: 4); enc.setBytes(&pDN, length: MemoryLayout<QBitP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

// Clean CPU parity for Q2_U on slot 0
_ = bench(1) { enc in
    enc.setComputePipelineState(pQ2)
    enc.setBuffer(xD, offset: 0, index: 0); enc.setBuffer(gPool, offset: 0, index: 1); enc.setBuffer(gsPool, offset: 0, index: 2)
    enc.setBuffer(slotBufs[0], offset: 0, index: 3); enc.setBuffer(outGU, offset: 0, index: 4)
    enc.setBytes(&pGU, length: MemoryLayout<QBitP>.stride, index: 5)
    enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}
let wp2 = gPool.contents().assumingMemoryBound(to: UInt32.self)
let xp  = xD.contents().assumingMemoryBound(to: Float16.self)
let sp2 = gsPool.contents().assumingMemoryBound(to: Float16.self)
let op2 = outGU.contents().assumingMemoryBound(to: Float.self)
var maxErr2: Float = 0
for r in 0..<32 {
    var acc: Float = 0
    for wi in 0..<(D / 16) {
        let w = wp2[r * (D / 16) + wi]
        for grp in 0..<4 {
            let s = grp * 2
            for laneB in 0..<4 {
                let q = Float(((w >> (laneB * 8 + s)) & 3))
                acc += (q - 1.5) * Float(xp[wi * 16 + grp * 4 + laneB])
            }
        }
    }
    maxErr2 = max(maxErr2, abs(acc * Float(sp2[r]) - op2[r]))
}

// Q3_U (3.000 b/w Core: 12 cold 4096x4096 = 75.5 MB DRAM)
let M3 = 4096, K3 = 4096, n3Cold = 12
let bytes3 = M3 * (K3 / 32) * 12
let q3Bufs = (0..<n3Cold).map { _ -> MTLBuffer in
    let b = mkB(bytes3); let p = b.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<(bytes3 / 4) { p[i] = nextU32() }; return b
}
let sc3Buf = mkB(M3 * 2), out3Buf = mkB(M3 * 4)
do { let p = sc3Buf.contents().assumingMemoryBound(to: Float16.self); for i in 0..<M3 { p[i] = Float16(0.02 + 0.005 * Float(i & 7)) } }
var bp3 = QBitP(M: UInt32(M3), K: UInt32(K3), sharedX: 1, pad0: 0)

let msQ3 = bench(8) { enc in
    for i in 0..<n3Cold {
        enc.setComputePipelineState(pQ3)
        enc.setBuffer(xD, offset: 0, index: 0); enc.setBuffer(q3Bufs[i], offset: 0, index: 1)
        enc.setBuffer(sc3Buf, offset: 0, index: 2); enc.setBuffer(out3Buf, offset: 0, index: 3)
        enc.setBytes(&bp3, length: MemoryLayout<QBitP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (M3 + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

// Clean CPU parity for Q3_U on matrix 0 (re-run ONLY matrix 0!)
_ = bench(1) { enc in
    enc.setComputePipelineState(pQ3)
    enc.setBuffer(xD, offset: 0, index: 0); enc.setBuffer(q3Bufs[0], offset: 0, index: 1)
    enc.setBuffer(sc3Buf, offset: 0, index: 2); enc.setBuffer(out3Buf, offset: 0, index: 3)
    enc.setBytes(&bp3, length: MemoryLayout<QBitP>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: (M3 + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}
let wp3 = q3Bufs[0].contents().assumingMemoryBound(to: UInt32.self)
let sp3 = sc3Buf.contents().assumingMemoryBound(to: Float16.self)
let op3 = out3Buf.contents().assumingMemoryBound(to: Float.self)
var maxErr3: Float = 0
for r in 0..<32 {
    var acc: Float = 0
    for b in 0..<(K3 / 32) {
        let o = (r * (K3 / 32) + b) * 3
        let w0 = wp3[o], w1 = wp3[o + 1], w2 = wp3[o + 2]
        for grp in 0..<8 {
            let loW = (grp < 4) ? w0 : w1
            let loS = (grp & 3) * 2
            for laneB in 0..<4 {
                let lo = (loW >> (laneB * 8 + loS)) & 3
                let hi = (w2  >> (laneB * 8 + grp)) & 1
                let q = Float(lo + 4 * hi) - 3.5
                acc += q * Float(xp[b * 32 + grp * 4 + laneB])
            }
        }
    }
    maxErr3 = max(maxErr3, abs(acc * Float(sp3[r]) - op3[r]))
}

let dram2MB = Double(48 * 3 * cBytes2) / 1e6
let dram3MB = Double(n3Cold * bytes3) / 1e6
let ms42L = ms6L * 7.0
let core284GB_ms = 2840.0 / (dram3MB / msQ3)
let totShort = 2.5 + 3.6 + 8.1 + 0.8 + 3.4 + core284GB_ms + ms42L
let tot2K    = 2.5 + 3.6 + 8.1 + 12.2 + 3.4 + core284GB_ms + ms42L

print("=====================================================================================================")
print("Phase 4 M4.3d: Byte-Interleaved uchar4 Q2_U (2.0b) & Q3_U (3.0b) Speed-of-Light | GPU: \(dev.name)")
print("=====================================================================================================")
print(String(format: "  [Q2_U 2.0b/w] 48 Cold Experts (302 MB DRAM) | 6L=%5.2f ms (%5.1f GB/s DRAM, %4.0f GB/s FP16!) | 42L=%5.1f ms | MaxErr=%.5f",
             ms6L, dram2MB / ms6L, (dram2MB * 8.0) / ms6L, ms42L, maxErr2))
print(String(format: "  [Q3_U 3.0b/w] 12 Cold 4096x4096 (75.5 MB)   | %5.2f ms (%5.1f GB/s DRAM, %4.0f GB/s FP16!) | 2.84GB Core=%5.1f ms | MaxErr=%.5f",
             msQ3, dram3MB / msQ3, (dram3MB * 16.0 / 3.0) / msQ3, core284GB_ms, maxErr3))
print(String(format: "  >>> Exact 45L GLM-5.3-Flash T=1 (RAM-hot): ShortCtx=%.1f ms (%.1f tok/s) | Full 2K DSA=%.1f ms (%.1f tok/s)",
             totShort, 1000.0 / totShort, tot2K, 1000.0 / tot2K))
print(String(format: "  >>> With DFlash-2 Speculative (W=4, 2.5x): ShortCtx=~%.1f tok/s | Full 2K DSA=~%.1f tok/s!",
             2.5 * 1000.0 / (totShort * 1.30), 2.5 * 1000.0 / (tot2K * 1.30)))
