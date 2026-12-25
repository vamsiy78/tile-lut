import Foundation
import Metal

struct RansP {
    var M: UInt32      // rows
    var K: UInt32      // cols (4096 = 64 steps x 32 lanes x 2 weights/pair)
    var T: UInt32      // 1 or 8
    var pad0: UInt32
}

let msl = """
#include <metal_stdlib>
using namespace metal;

struct RansP { uint M; uint K; uint T; uint pad0; };

kernel void sol_read_u4(
    device const uint4* buf  [[buffer(0)]],
    device uint*        sink [[buffer(1)]],
    constant RansP&     p    [[buffer(2)]],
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
// Pair-Symbol (V=2) Zero-Shuffle SRAM Warp-rANS v2 (T=1)
//   - 4 warps/TG (128 threads), 1 warp = 1 row (K=4096 = 64 steps x 32 lanes x 2w)
//   - Per-row SRAM payload: 32B laneLens + compressed streams (1 coalesced uint burst!)
//   - ONLY ONE simd_prefix_exclusive_sum per 4096 weights (0 shuffles in inner loop!)
//   - 2 KB SRAM LUT: lutW[256] = half2(w0, w1), lutM[256] = freq | (bias << 16)
// ============================================================================
kernel void warp_rans_v2_t1(
    constant half2*      x2       [[buffer(0)]], // [K/2]
    device const uint*   lutW     [[buffer(1)]], // [256] as_type<half2>
    device const uint*   lutM     [[buffer(2)]], // [256] freq | (bias << 16)
    device const ushort* initSt   [[buffer(3)]], // [M, 32]
    device const uint*   tileOff  [[buffer(4)]], // [M + 1] uint32 offsets into stream
    device const uint*   stream   [[buffer(5)]], // [32B laneLens | packed lane streams]
    device const half*   rowSc    [[buffer(6)]], // [M]
    device float*        out      [[buffer(7)]], // [M]
    constant RansP&      p        [[buffer(8)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    threadgroup uint lutW_sh[256];      // 1 KB
    threadgroup uint lutM_sh[256];      // 1 KB
    threadgroup uint buf_u32[4 * 448];  // 7 KB (up to 1792 B/row = 3.5 b/w @ 4096w)
    lutW_sh[tid]       = lutW[tid];
    lutW_sh[tid + 128] = lutW[tid + 128];
    lutM_sh[tid]       = lutM[tid];
    lutM_sh[tid + 128] = lutM[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = tgid * 4u + sg_id;
    if (r >= p.M) return;

    uint wStart = tileOff[r];
    uint wLen   = tileOff[r + 1u] - wStart;
    threadgroup uint* myU32 = buf_u32 + sg_id * 448u;
    for (uint i = lane; i < wLen; i += 32u) myU32[i] = stream[wStart + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const uchar* myBytes = (threadgroup const uchar*)myU32;
    uint myLen = uint(myBytes[lane]);
    uint ptr   = 32u + simd_prefix_exclusive_sum(myLen);
    uint st    = uint(initSt[uint64_t(r) * 32u + lane]);

    uint nSteps = p.K >> 6; // 64 steps for K=4096
    half2 acc = half2(0.0h);

    for (uint t = 0u; t < nSteps; ++t) {
        uint slot = st & 255u;
        half2 w = as_type<half2>(lutW_sh[slot]);
        uint  m = lutM_sh[slot];
        st = (st >> 8u) * (m & 0xFFFFu) + (m >> 16u);
        if (st < 256u) { st = (st << 8u) | uint(myBytes[ptr]); ptr += 1u; }
        acc = fma(w, x2[(t << 5) + lane], acc);
    }

    float sum = float(acc.x) + float(acc.y);
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u);
    sum += simd_shuffle_xor(sum, 4u); sum += simd_shuffle_xor(sum, 8u);
    sum += simd_shuffle_xor(sum, 16u);
    if (lane == 0u) out[r] = sum * float(rowSc[r]);
}

// ============================================================================
// Pair-Symbol (V=2) Zero-Shuffle SRAM Warp-rANS v2 Batched T=8 (half2 FMAs!)
// ============================================================================
kernel void warp_rans_v2_t8(
    constant half2*      x2       [[buffer(0)]], // [8, K/2]
    device const uint*   lutW     [[buffer(1)]],
    device const uint*   lutM     [[buffer(2)]],
    device const ushort* initSt   [[buffer(3)]],
    device const uint*   tileOff  [[buffer(4)]],
    device const uint*   stream   [[buffer(5)]],
    device const half*   rowSc    [[buffer(6)]],
    device float*        out      [[buffer(7)]], // [8, M]
    constant RansP&      p        [[buffer(8)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    threadgroup uint lutW_sh[256];
    threadgroup uint lutM_sh[256];
    threadgroup uint buf_u32[4 * 448];
    lutW_sh[tid]       = lutW[tid];
    lutW_sh[tid + 128] = lutW[tid + 128];
    lutM_sh[tid]       = lutM[tid];
    lutM_sh[tid + 128] = lutM[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = tgid * 4u + sg_id;
    if (r >= p.M) return;

    uint wStart = tileOff[r];
    uint wLen   = tileOff[r + 1u] - wStart;
    threadgroup uint* myU32 = buf_u32 + sg_id * 448u;
    for (uint i = lane; i < wLen; i += 32u) myU32[i] = stream[wStart + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const uchar* myBytes = (threadgroup const uchar*)myU32;
    uint myLen = uint(myBytes[lane]);
    uint ptr   = 32u + simd_prefix_exclusive_sum(myLen);
    uint st    = uint(initSt[uint64_t(r) * 32u + lane]);

    uint nSteps = p.K >> 6;
    uint k2 = p.K >> 1;

    half2 a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    for (uint t = 0u; t < nSteps; ++t) {
        uint slot = st & 255u;
        half2 w = as_type<half2>(lutW_sh[slot]);
        uint  m = lutM_sh[slot];
        st = (st >> 8u) * (m & 0xFFFFu) + (m >> 16u);
        if (st < 256u) { st = (st << 8u) | uint(myBytes[ptr]); ptr += 1u; }

        uint xi = (t << 5) + lane;
        a0 = fma(w, x2[0u * k2 + xi], a0); a1 = fma(w, x2[1u * k2 + xi], a1);
        a2 = fma(w, x2[2u * k2 + xi], a2); a3 = fma(w, x2[3u * k2 + xi], a3);
        a4 = fma(w, x2[4u * k2 + xi], a4); a5 = fma(w, x2[5u * k2 + xi], a5);
        a6 = fma(w, x2[6u * k2 + xi], a6); a7 = fma(w, x2[7u * k2 + xi], a7);
    }

    float sc = float(rowSc[r]);
    #define REDW2(TI, A) { \\
        float v = float((A).x) + float((A).y); \\
        v += simd_shuffle_xor(v, 1u); v += simd_shuffle_xor(v, 2u); \\
        v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 8u); v += simd_shuffle_xor(v, 16u); \\
        if (lane == 0u) out[uint64_t(TI) * p.M + r] = v * sc; \\
    }
    REDW2(0u, a0) REDW2(1u, a1) REDW2(2u, a2) REDW2(3u, a3)
    REDW2(4u, a4) REDW2(5u, a5) REDW2(6u, a6) REDW2(7u, a7)
    #undef REDW2
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: msl, options: nil)
func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func mkB(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }

let pSol = mkP("sol_read_u4"), pT1 = mkP("warp_rans_v2_t1"), pT8 = mkP("warp_rans_v2_t8")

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

var rng: UInt64 = 0xCAFEBABE12345678
func u01() -> Double { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return Double((rng &* 2685821657736338717) >> 11) / Double(1 << 53) }
func gauss() -> Float { Float(sqrt(-2.0 * log(max(1e-12, u01()))) * cos(2.0 * Double.pi * u01())) }

let M = 12288, K = 4096, nCold = 8
let xBuf = mkB(8 * K * 2)
var xHost = [Float](repeating: 0, count: 8 * K)
do {
    let xp = xBuf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(8 * K) { let h = Float16(gauss() * 0.25); xp[i] = h; xHost[i] = Float(h) }
}
let rowScBuf = mkB(M * 2)
var scHost = [Float](repeating: 0, count: M)
do {
    let sp = rowScBuf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<M { let h = Float16(0.02 + 0.005 * Float(i & 7)); sp[i] = h; scHost[i] = Float(h) }
}
let outBuf = mkB(8 * M * 4), sinkBuf = mkB(64)

let solBytes = 100 * 1024 * 1024
let solBuf = mkB(solBytes)
var pSolP = RansP(M: UInt32(solBytes / 16), K: 0, T: 0, pad0: 0)
let msSol = bench(6) { enc in
    enc.setComputePipelineState(pSol); enc.setBuffer(solBuf, offset: 0, index: 0); enc.setBuffer(sinkBuf, offset: 0, index: 1)
    enc.setBytes(&pSolP, length: MemoryLayout<RansP>.stride, index: 2)
    enc.dispatchThreadgroups(MTLSize(width: 1024, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}
let solBW = Double(solBytes) / 1e6 / msSol

print("========================================================================================================")
print("Phase 2 M2.1c: Pair-Symbol (V=2) Zero-Shuffle SRAM Warp-rANS v2 Speed-of-Light | GPU: \(dev.name)")
print(String(format: "Qwen3-8B MLP Shapes: M=%d, K=%d | Cold Ring: %dx matrices | Cold-DRAM SoL: %.1f GB/s", M, K, nCold, solBW))
print("========================================================================================================")

struct PairCfg { let name: String; let levels: [Float] }
let cfgs = [
    PairCfg(name: "Ternary (3-lvl,  7.2 dB)", levels: [-1.224, 0.0, 1.224]),
    PairCfg(name: "Quinary (5-lvl, 10.1 dB)", levels: [-2.22, -1.07, 0.0, 1.07, 2.22]),
    PairCfg(name: "ECSQ-7  (7-lvl, 11.9 dB)", levels: [-2.85, -1.80, -0.89, 0.0, 0.89, 1.80, 2.85]),
    PairCfg(name: "ECSQ-9  (9-lvl, 13.9 dB)", levels: [-3.00, -2.14, -1.40, -0.69, 0.0, 0.69, 1.40, 2.14, 3.00]),
]

let nUnique = 128
let nSteps = K / 64 // 64 pair-steps per lane (64 x 32 x 2 = 4096 weights!)

for cfg in cfgs {
    let nL = cfg.levels.count, nP = nL * nL
    var qIdx = [Int](repeating: 0, count: nUnique * K)
    var lvlCnt = [Int](repeating: 0, count: nL), lvlSum = [Double](repeating: 0, count: nL)
    for i in 0..<(nUnique * K) {
        let w = gauss()
        var best = 0; var bestD = abs(w - cfg.levels[0])
        for k in 1..<nL { let dd = abs(w - cfg.levels[k]); if dd < bestD { bestD = dd; best = k } }
        qIdx[i] = best; lvlCnt[best] += 1; lvlSum[best] += Double(w)
    }
    var cents = [Float16](repeating: 0, count: nL)
    for k in 0..<nL { cents[k] = Float16(lvlCnt[k] > 0 ? lvlSum[k] / Double(lvlCnt[k]) : Double(cfg.levels[k])) }

    // Pair symbols: step t, lane l -> weights at (t*32 + l)*2 and +1
    var pairSyms = [Int](repeating: 0, count: nUnique * (K / 2))
    var pCnt = [Int](repeating: 0, count: nP)
    for i in 0..<(nUnique * (K / 2)) {
        let p = qIdx[i * 2] * nL + qIdx[i * 2 + 1]
        pairSyms[i] = p; pCnt[p] += 1
    }

    // M = 256 integer frequencies
    let totP = Double(nUnique * (K / 2))
    var freqs = [Int](repeating: 0, count: nP)
    for s in 0..<nP { if pCnt[s] > 0 { freqs[s] = 1 } }
    let rem = 256 - freqs.reduce(0, +)
    var fracs = [(Int, Double)](); var used = 0
    for s in 0..<nP where pCnt[s] > 0 {
        let ideal = Double(pCnt[s]) / totP * Double(rem)
        let add = Int(floor(ideal)); freqs[s] += add; used += add
        fracs.append((s, ideal - Double(add)))
    }
    fracs.sort { $0.1 > $1.1 }
    for i in 0..<(rem - used) { freqs[fracs[i].0] += 1 }
    var cdf = [Int](repeating: 0, count: nP + 1)
    for s in 0..<nP { cdf[s + 1] = cdf[s] + freqs[s] }

    let lutWBuf = mkB(256 * 4), lutMBuf = mkB(256 * 4)
    let lwp = lutWBuf.contents().assumingMemoryBound(to: UInt32.self)
    let lmp = lutMBuf.contents().assumingMemoryBound(to: UInt32.self)
    for s in 0..<nP {
        let c0 = UInt32(cents[s / nL].bitPattern), c1 = UInt32(cents[s % nL].bitPattern)
        let h2 = c0 | (c1 << 16)
        for slot in cdf[s]..<cdf[s + 1] {
            lwp[slot] = h2
            lmp[slot] = UInt32(freqs[s]) | (UInt32(slot - cdf[s]) << 16)
        }
    }

    // Encode each of the 128 unique rows with independent per-lane streams
    var uInit = [[UInt16]](repeating: [UInt16](repeating: 0, count: 32), count: nUnique)
    var uWords = [[UInt32]](repeating: [], count: nUnique)
    var refDot0 = [Float](repeating: 0, count: 32), refDot7 = [Float](repeating: 0, count: 32)

    for r in 0..<nUnique {
        var laneLens = [UInt8](repeating: 0, count: 32)
        var flat = [UInt8](); flat.reserveCapacity(1800)
        var laneBytes = [[UInt8]](repeating: [], count: 32)
        for l in 0..<32 {
            var x: UInt32 = 256
            var rev = [UInt8]()
            for t in stride(from: nSteps - 1, through: 0, by: -1) {
                let s = pairSyms[r * (K / 2) + t * 32 + l]
                let f = UInt32(freqs[s]), c = UInt32(cdf[s])
                if x >= 256 * f { rev.append(UInt8(x & 0xFF)); x >>= 8 }
                x = (x / f) * 256 + c + (x % f)
            }
            uInit[r][l] = UInt16(x)
            let fwd = Array(rev.reversed())
            precondition(fwd.count < 256, "Lane stream overflow")
            laneLens[l] = UInt8(fwd.count)
            laneBytes[l] = fwd
        }
        flat.append(contentsOf: laneLens)
        for l in 0..<32 { flat.append(contentsOf: laneBytes[l]) }
        while (flat.count & 3) != 0 { flat.append(0) }
        var wArr = [UInt32](repeating: 0, count: flat.count / 4)
        for wi in 0..<wArr.count {
            wArr[wi] = UInt32(flat[wi*4]) | (UInt32(flat[wi*4+1]) << 8) | (UInt32(flat[wi*4+2]) << 16) | (UInt32(flat[wi*4+3]) << 24)
        }
        uWords[r] = wArr
        if r < 32 {
            var d0: Float = 0, d7: Float = 0
            for c in 0..<K {
                let wv = Float(cents[qIdx[r * K + c]])
                d0 += wv * xHost[c]; d7 += wv * xHost[7 * K + c]
            }
            refDot0[r] = d0 * scHost[r]; refDot7[r] = d7 * scHost[r]
        }
    }

    let initBuf = mkB(M * 32 * 2), offBuf = mkB((M + 1) * 4)
    let ip = initBuf.contents().assumingMemoryBound(to: UInt16.self)
    let op = offBuf.contents().assumingMemoryBound(to: UInt32.self)
    var totWords = 0
    for r in 0..<M {
        let src = r % nUnique
        for l in 0..<32 { ip[r * 32 + l] = uInit[src][l] }
        op[r] = UInt32(totWords); totWords += uWords[src].count
    }
    op[M] = UInt32(totWords)

    let strmBytes = totWords * 4
    let strmBufs = (0..<nCold).map { _ -> MTLBuffer in
        let b = mkB(strmBytes); let dst = b.contents().assumingMemoryBound(to: UInt32.self)
        var cur = 0
        for r in 0..<M { for v in uWords[r % nUnique] { dst[cur] = v; cur += 1 } }
        return b
    }

    let matBytes = strmBytes + M * 32 * 2 + (M + 1) * 4 + M * 2
    let effBw = Double(matBytes) * 8.0 / Double(M * K)
    let mbCold = Double(nCold * matBytes) / 1e6

    var rp1 = RansP(M: UInt32(M), K: UInt32(K), T: 1, pad0: 0)
    var rp8 = RansP(M: UInt32(M), K: UInt32(K), T: 8, pad0: 0)

    let ms1 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pT1)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(lutWBuf, offset: 0, index: 1)
            enc.setBuffer(lutMBuf, offset: 0, index: 2); enc.setBuffer(initBuf, offset: 0, index: 3)
            enc.setBuffer(offBuf, offset: 0, index: 4); enc.setBuffer(strmBufs[i], offset: 0, index: 5)
            enc.setBuffer(rowScBuf, offset: 0, index: 6); enc.setBuffer(outBuf, offset: 0, index: 7)
            enc.setBytes(&rp1, length: MemoryLayout<RansP>.stride, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    let ms8 = bench(6) { enc in
        for i in 0..<nCold {
            enc.setComputePipelineState(pT8)
            enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(lutWBuf, offset: 0, index: 1)
            enc.setBuffer(lutMBuf, offset: 0, index: 2); enc.setBuffer(initBuf, offset: 0, index: 3)
            enc.setBuffer(offBuf, offset: 0, index: 4); enc.setBuffer(strmBufs[i], offset: 0, index: 5)
            enc.setBuffer(rowScBuf, offset: 0, index: 6); enc.setBuffer(outBuf, offset: 0, index: 7)
            enc.setBytes(&rp8, length: MemoryLayout<RansP>.stride, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pT8)
    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(lutWBuf, offset: 0, index: 1)
    enc.setBuffer(lutMBuf, offset: 0, index: 2); enc.setBuffer(initBuf, offset: 0, index: 3)
    enc.setBuffer(offBuf, offset: 0, index: 4); enc.setBuffer(strmBufs[0], offset: 0, index: 5)
    enc.setBuffer(rowScBuf, offset: 0, index: 6); enc.setBuffer(outBuf, offset: 0, index: 7)
    enc.setBytes(&rp8, length: MemoryLayout<RansP>.stride, index: 8)
    enc.dispatchThreadgroups(MTLSize(width: (M + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let gp = outBuf.contents().assumingMemoryBound(to: Float.self)
    var maxErr: Float = 0
    for r in 0..<32 { maxErr = max(maxErr, max(abs(gp[r] - refDot0[r]), abs(gp[7 * M + r] - refDot7[r]))) }

    let bw1 = mbCold / ms1, bw8 = mbCold / ms8
    let fp16Eq1 = bw1 * (16.0 / effBw)
    let fp16Eq8 = bw8 * (16.0 / effBw) * 8.0
    print(String(format: "  %@ | Eff=%.2f b/w | T=1: %4.2f ms (%4.1f GB/s -> %3.0f GB/s FP16) | T=8: %4.2f ms (%4.1f GB/s -> %4.0f GB/s FP16) | MaxErr=%.5f",
                 cfg.name, effBw, ms1, bw1, fp16Eq1, ms8, bw8, fp16Eq8, maxErr))
}
