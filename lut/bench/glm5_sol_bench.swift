import Foundation
import Metal

struct MhcP       { var T: UInt32; var D: UInt32; var sinkhornIters: UInt32; var rmsEps: Float; var hcEps: Float; var pad0: UInt32 }
struct RouterP    { var T: UInt32; var D: UInt32; var nExp: UInt32; var topK: UInt32; var scale: Float; var pad0: UInt32 }
struct SavqBatchP { var M: UInt32; var K: UInt32; var sharedX: UInt32; var pad0: UInt32 }
struct FwhtP      { var T: UInt32; var K: UInt32; var pad0: UInt32; var pad1: UInt32 }

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let src = try String(contentsOfFile: "lut/kernels/glm5_next_kernels.metal", encoding: .utf8)
let lib = try dev.makeLibrary(source: src, options: nil)
func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func mkB(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: max(n, 64), options: .storageModeShared)! }
func loadB(_ path: String) -> MTLBuffer {
    let data = try! Data(contentsOf: URL(fileURLWithPath: path))
    let b = mkB(data.count)
    _ = data.withUnsafeBytes { memcpy(b.contents(), $0.baseAddress!, data.count) }
    return b
}
func f32ToF16Buf(_ srcB: MTLBuffer, count: Int) -> MTLBuffer {
    let dst = mkB(count * 2)
    let sp = srcB.contents().assumingMemoryBound(to: Float.self)
    let dp = dst.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<count { dp[i] = Float16(sp[i]) }
    return dst
}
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
func cosDiff(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>, _ n: Int) -> (Double, Float) {
    var dot = 0.0, n1 = 0.0, n2 = 0.0, mx: Float = 0
    for i in 0..<n {
        dot += Double(a[i]) * Double(b[i]); n1 += Double(a[i]) * Double(a[i]); n2 += Double(b[i]) * Double(b[i])
        mx = max(mx, abs(a[i] - b[i]))
    }
    return (dot / (sqrt(n1) * sqrt(n2) + 1e-12), mx)
}

let dir = "/tmp/glm5_next_m43"
let pInv = mkP("mhc_rmsnorm_inv"), pMhcP = mkP("mhc_proj_f16"), pSink = mkP("mhc_sinkhorn_collapse"), pPost = mkP("mhc_post_mix")
let pRtP = mkP("moe_router_proj_f16"), pRtK = mkP("moe_router_topk8_reduce")
let pFwht = mkP("fwht_b1024_sign_to_h"), pSavqB = mkP("savq8_256_batched_t1"), pSwiglu = mkP("swiglu_clamped_mul"), pRed8 = mkP("moe_weighted_reduce8")

print("=====================================================================================================")
print("Phase 4 M4.3b: Speed-of-Light mHC + Router + Vectorized ushort4 Batched 8-Expert MoE | \(dev.name)")
print("=====================================================================================================")

// [1] Multi-TG FP16 mHC Parity + Cold 90-Call Sweep (70.8 MB across all 45 layers!)
do {
    let D = 4096
    let H = loadB("\(dir)/mhc_H.bin"), fn32 = loadB("\(dir)/mhc_fn.bin")
    let fn16 = f32ToF16Buf(fn32, count: 24 * 16384)
    let baseB = loadB("\(dir)/mhc_base.bin"), sc3 = loadB("\(dir)/mhc_scale.bin"), blockY = loadB("\(dir)/mhc_blockY.bin")
    let refX = loadB("\(dir)/mhc_outX_metal.bin")
    let invB = mkB(4 * 4), projB = mkB(4 * 24 * 4), outX = mkB(4 * D * 4), outPost = mkB(4 * 16), outComb = mkB(4 * 64)
    var mp4 = MhcP(T: 4, D: UInt32(D), sinkhornIters: 20, rmsEps: 1e-5, hcEps: 1e-6, pad0: 0)

    _ = bench(1) { enc in
        enc.setComputePipelineState(pInv)
        enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(invB, offset: 0, index: 1); enc.setBytes(&mp4, length: MemoryLayout<MhcP>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(pMhcP)
        enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(fn16, offset: 0, index: 1); enc.setBuffer(invB, offset: 0, index: 2)
        enc.setBuffer(projB, offset: 0, index: 3); enc.setBytes(&mp4, length: MemoryLayout<MhcP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 24, height: 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(pSink)
        enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(projB, offset: 0, index: 1); enc.setBuffer(baseB, offset: 0, index: 2)
        enc.setBuffer(sc3, offset: 0, index: 3); enc.setBuffer(outX, offset: 0, index: 4); enc.setBuffer(outPost, offset: 0, index: 5)
        enc.setBuffer(outComb, offset: 0, index: 6); enc.setBytes(&mp4, length: MemoryLayout<MhcP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    let (c, mx) = cosDiff(refX.contents().assumingMemoryBound(to: Float.self), outX.contents().assumingMemoryBound(to: Float.self), 4 * D)

    // Cold 90-layer ring (70.8 MB FP16)
    let fnRing = (0..<90).map { _ -> MTLBuffer in let b = mkB(24 * 16384 * 2); memcpy(b.contents(), fn16.contents(), 24 * 16384 * 2); return b }
    var mp1 = MhcP(T: 1, D: UInt32(D), sinkhornIters: 20, rmsEps: 1e-5, hcEps: 1e-6, pad0: 0)
    let ms90 = bench(6) { enc in
        for i in 0..<90 {
            enc.setComputePipelineState(pInv)
            enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(invB, offset: 0, index: 1); enc.setBytes(&mp1, length: MemoryLayout<MhcP>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pMhcP)
            enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(fnRing[i], offset: 0, index: 1); enc.setBuffer(invB, offset: 0, index: 2)
            enc.setBuffer(projB, offset: 0, index: 3); enc.setBytes(&mp1, length: MemoryLayout<MhcP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pSink)
            enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(projB, offset: 0, index: 1); enc.setBuffer(baseB, offset: 0, index: 2)
            enc.setBuffer(sc3, offset: 0, index: 3); enc.setBuffer(outX, offset: 0, index: 4); enc.setBuffer(outPost, offset: 0, index: 5)
            enc.setBuffer(outComb, offset: 0, index: 6); enc.setBytes(&mp1, length: MemoryLayout<MhcP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pPost)
            enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(blockY, offset: 0, index: 1); enc.setBuffer(outPost, offset: 0, index: 2)
            enc.setBuffer(outComb, offset: 0, index: 3); enc.setBytes(&mp1, length: MemoryLayout<MhcP>.stride, index: 4)
            enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }
    print(String(format: "  [1] mHC FP16 Multi-TG (x90 Cold = 70.8 MB)   | Total: %5.2f ms (was 89.15 ms -> %4.1fx faster!) | Parity Cos=%.6f MaxErr=%.6f",
                 ms90, 89.15 / ms90, c, mx))
}

// [2] Multi-TG FP16 Router Parity + Cold 42-Layer Sweep (99.1 MB across all 42 MoE layers!)
do {
    let rx = loadB("\(dir)/router_x.bin"), rW32 = loadB("\(dir)/router_W.bin"), rB = loadB("\(dir)/router_b.bin")
    let rW16 = f32ToF16Buf(rW32, count: 288 * 4096)
    let refIdx = loadB("\(dir)/router_idx_metal.bin"), refW = loadB("\(dir)/router_w_metal.bin")
    let sigB = mkB(4 * 288 * 4), chB = mkB(4 * 288 * 4), outIdx = mkB(4 * 8 * 4), outW = mkB(4 * 8 * 4)
    var rp4 = RouterP(T: 4, D: 4096, nExp: 288, topK: 8, scale: 2.5, pad0: 0)

    _ = bench(1) { enc in
        enc.setComputePipelineState(pRtP)
        enc.setBuffer(rx, offset: 0, index: 0); enc.setBuffer(rW16, offset: 0, index: 1); enc.setBuffer(rB, offset: 0, index: 2)
        enc.setBuffer(sigB, offset: 0, index: 3); enc.setBuffer(chB, offset: 0, index: 4); enc.setBytes(&rp4, length: MemoryLayout<RouterP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 72, height: 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(pRtK)
        enc.setBuffer(sigB, offset: 0, index: 0); enc.setBuffer(chB, offset: 0, index: 1)
        enc.setBuffer(outIdx, offset: 0, index: 2); enc.setBuffer(outW, offset: 0, index: 3); enc.setBytes(&rp4, length: MemoryLayout<RouterP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    let ri = refIdx.contents().assumingMemoryBound(to: Int32.self), oi = outIdx.contents().assumingMemoryBound(to: Int32.self)
    var exact = 0; for k in 0..<32 { if ri[k] == oi[k] { exact += 1 } }
    let (_, wmx) = cosDiff(refW.contents().assumingMemoryBound(to: Float.self), outW.contents().assumingMemoryBound(to: Float.self), 32)

    let rtRing = (0..<42).map { _ -> MTLBuffer in let b = mkB(288 * 4096 * 2); memcpy(b.contents(), rW16.contents(), 288 * 4096 * 2); return b }
    var rp1 = RouterP(T: 1, D: 4096, nExp: 288, topK: 8, scale: 2.5, pad0: 0)
    let ms42 = bench(6) { enc in
        for i in 0..<42 {
            enc.setComputePipelineState(pRtP)
            enc.setBuffer(rx, offset: 0, index: 0); enc.setBuffer(rtRing[i], offset: 0, index: 1); enc.setBuffer(rB, offset: 0, index: 2)
            enc.setBuffer(sigB, offset: 0, index: 3); enc.setBuffer(chB, offset: 0, index: 4); enc.setBytes(&rp1, length: MemoryLayout<RouterP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 72, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.setComputePipelineState(pRtK)
            enc.setBuffer(sigB, offset: 0, index: 0); enc.setBuffer(chB, offset: 0, index: 1)
            enc.setBuffer(outIdx, offset: 0, index: 2); enc.setBuffer(outW, offset: 0, index: 3); enc.setBytes(&rp1, length: MemoryLayout<RouterP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
    }
    print(String(format: "  [2] Router FP16 Multi-TG (x42 Cold = 99.1 MB)| Total: %5.2f ms (%.1f GB/s!) | Top-8 Exact=%d/32 MaxWErr=%.6f",
                 ms42, 99.1 / ms42, exact, wmx))
}

// [3] Vectorized ushort4 Batched 8-Expert Sign-Abs-VQ8-256 Parity + Cold 6-Layer (48 Experts = 302 MB!) Sweep
do {
    let D = 4096, inter = 2048, nSlots = 48
    let exX = loadB("\(dir)/exp_x.bin"), cb256 = loadB("\(dir)/exp_cb256.bin")
    let s4096 = loadB("\(dir)/exp_s4096.bin"), s2048 = loadB("\(dir)/exp_s2048.bin")
    let gCode = loadB("\(dir)/exp_gCode.bin"), gSc = loadB("\(dir)/exp_gSc.bin")
    let uCode = loadB("\(dir)/exp_uCode.bin"), uSc = loadB("\(dir)/exp_uSc.bin")
    let dCode = loadB("\(dir)/exp_dCode.bin"), dSc = loadB("\(dir)/exp_dSc.bin")
    let refExp = loadB("\(dir)/exp_out_metal.bin")

    let cBytes = inter * (D / 8) * 2  // 2.097 MB per matrix
    let gPool = mkB(nSlots * cBytes), uPool = mkB(nSlots * cBytes), dPool = mkB(nSlots * cBytes)
    let gsPool = mkB(nSlots * inter * 2), usPool = mkB(nSlots * inter * 2), dsPool = mkB(nSlots * D * 2)
    for s in 0..<nSlots {
        memcpy(gPool.contents().advanced(by: s * cBytes), gCode.contents(), cBytes)
        memcpy(uPool.contents().advanced(by: s * cBytes), uCode.contents(), cBytes)
        memcpy(dPool.contents().advanced(by: s * cBytes), dCode.contents(), cBytes)
        memcpy(gsPool.contents().advanced(by: s * inter * 2), gSc.contents(), inter * 2)
        memcpy(usPool.contents().advanced(by: s * inter * 2), uSc.contents(), inter * 2)
        memcpy(dsPool.contents().advanced(by: s * D * 2), dSc.contents(), D * 2)
    }

    let slotBufs = (0..<6).map { l -> MTLBuffer in
        let b = mkB(8 * 4); let p = b.contents().assumingMemoryBound(to: Int32.self)
        for k in 0..<8 { p[k] = Int32(l * 8 + k) }; return b
    }
    let wBuf = mkB(8 * 4)
    do { let p = wBuf.contents().assumingMemoryBound(to: Float.self); for k in 0..<8 { p[k] = 0.125 } }

    let rotD = mkB(D * 2), gateB = mkB(8 * inter * 4), upB = mkB(8 * inter * 4), actB = mkB(8 * inter * 4)
    let rotI = mkB(8 * inter * 2), dnOut = mkB(8 * D * 4), yOut = mkB(D * 4)
    var fpD = FwhtP(T: 1, K: UInt32(D), pad0: 0, pad1: 0)
    var fpI8 = FwhtP(T: 8, K: UInt32(inter), pad0: 0, pad1: 0)
    var spGU = SavqBatchP(M: UInt32(inter), K: UInt32(D), sharedX: 1, pad0: 0)
    var spDN = SavqBatchP(M: UInt32(D), K: UInt32(inter), sharedX: 0, pad0: 0)
    var lim: Float = 10.0, nAct = UInt32(8 * inter), uD = UInt32(D)

    func enc8Exp(_ enc: MTLComputeCommandEncoder, _ slBuf: MTLBuffer) {
        enc.setComputePipelineState(pFwht)
        enc.setBuffer(exX, offset: 0, index: 0); enc.setBuffer(s4096, offset: 0, index: 1); enc.setBuffer(rotD, offset: 0, index: 2)
        enc.setBytes(&fpD, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: D / 1024, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pSavqB)
        enc.setBuffer(rotD, offset: 0, index: 0); enc.setBuffer(cb256, offset: 0, index: 1)
        enc.setBuffer(gPool, offset: 0, index: 2); enc.setBuffer(gsPool, offset: 0, index: 3)
        enc.setBuffer(slBuf, offset: 0, index: 4); enc.setBuffer(gateB, offset: 0, index: 5)
        enc.setBytes(&spGU, length: MemoryLayout<SavqBatchP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setBuffer(uPool, offset: 0, index: 2); enc.setBuffer(usPool, offset: 0, index: 3); enc.setBuffer(upB, offset: 0, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pSwiglu)
        enc.setBuffer(gateB, offset: 0, index: 0); enc.setBuffer(upB, offset: 0, index: 1); enc.setBuffer(actB, offset: 0, index: 2)
        enc.setBytes(&lim, length: 4, index: 3); enc.setBytes(&nAct, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: 8 * inter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pFwht)
        enc.setBuffer(actB, offset: 0, index: 0); enc.setBuffer(s2048, offset: 0, index: 1); enc.setBuffer(rotI, offset: 0, index: 2)
        enc.setBytes(&fpI8, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: inter / 1024, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pSavqB)
        enc.setBuffer(rotI, offset: 0, index: 0); enc.setBuffer(cb256, offset: 0, index: 1)
        enc.setBuffer(dPool, offset: 0, index: 2); enc.setBuffer(dsPool, offset: 0, index: 3)
        enc.setBuffer(slBuf, offset: 0, index: 4); enc.setBuffer(dnOut, offset: 0, index: 5)
        enc.setBytes(&spDN, length: MemoryLayout<SavqBatchP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pRed8)
        enc.setBuffer(dnOut, offset: 0, index: 0); enc.setBuffer(wBuf, offset: 0, index: 1); enc.setBuffer(yOut, offset: 0, index: 2)
        enc.setBytes(&uD, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    _ = bench(1) { enc in enc8Exp(enc, slotBufs[0]) }
    let (ce, mxe) = cosDiff(refExp.contents().assumingMemoryBound(to: Float.self), yOut.contents().assumingMemoryBound(to: Float.self), D)

    let ms6L = bench(6) { enc in for l in 0..<6 { enc8Exp(enc, slotBufs[l]) } }
    let ms42L = ms6L * 7.0
    let dramMB = Double(48 * 3 * cBytes) / 1e6 // 302.0 MB cold DRAM!
    print(String(format: "  [3] Batched 8-Expert ushort4 (48 Cold=302MB) | 6L=%5.2f ms (%5.1f GB/s DRAM, %3.0f GB/s FP16!) | 42L=%5.1f ms (was 121ms!) | Cos=%.6f MaxErr=%.6f",
                 ms6L, dramMB / ms6L, (dramMB * 8.0) / ms6L, ms42L, ce, mxe))
}
