import Foundation
import Metal

struct MhcP     { var T: UInt32; var D: UInt32; var sinkhornIters: UInt32; var rmsEps: Float; var hcEps: Float; var pad0: UInt32 }
struct KdaConvP { var T: UInt32; var C: UInt32; var Ksz: UInt32; var pad0: UInt32 }
struct KdaGateP { var T: UInt32; var H: UInt32; var Dh: UInt32; var lowerBound: Float }
struct KdaRecP  { var T: UInt32; var H: UInt32; var Dh: UInt32; var scale: Float }
struct KdaNormP { var T: UInt32; var H: UInt32; var Dh: UInt32; var eps: Float }
struct MlaAbsP  { var T: UInt32; var H: UInt32; var dHead: UInt32; var rKV: UInt32; var maxSeq: UInt32; var nSel: UInt32; var useIdx: UInt32; var scale: Float }
struct KPoolP   { var nGroups: UInt32; var nHeads: UInt32; var hd: UInt32; var kpool: UInt32; var qScale: Float; var wScale: Float; var pad0: UInt32; var pad1: UInt32 }
struct RouterP  { var T: UInt32; var D: UInt32; var nExp: UInt32; var topK: UInt32; var scale: Float; var pad0: UInt32 }
struct SavqP    { var M: UInt32; var K: UInt32; var T: UInt32; var pad0: UInt32 }
struct FwhtP    { var T: UInt32; var K: UInt32; var pad0: UInt32; var pad1: UInt32 }

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let src = try String(contentsOfFile: "lut/kernels/glm5_next_kernels.metal", encoding: .utf8)
let lib = try dev.makeLibrary(source: src, options: nil)

func mkP(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func loadB(_ path: String) -> MTLBuffer {
    let data = try! Data(contentsOf: URL(fileURLWithPath: path))
    let b = dev.makeBuffer(length: max(data.count, 64), options: .storageModeShared)!
    _ = data.withUnsafeBytes { memcpy(b.contents(), $0.baseAddress!, data.count) }
    return b
}
func mkB(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(bytes, 64), options: .storageModeShared)! }
func saveB(_ b: MTLBuffer, _ bytes: Int, _ path: String) {
    try! Data(bytes: b.contents(), count: bytes).write(to: URL(fileURLWithPath: path))
}
func runGPU(_ fn: (MTLComputeCommandEncoder) -> Void) -> Double {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    fn(enc)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
}

let dir = CommandLine.arguments[1]
let pMhcPre = mkP("mhc_pre_sinkhorn"), pMhcPost = mkP("mhc_post_mix")
let pConv = mkP("kda_causal_conv1d_silu"), pFGate = mkP("kda_forget_gate"), pKdaRec = mkP("kda_recurrent_sram"), pKdaNorm = mkP("kda_rmsnorm_gated")
let pKPComp = mkP("kpool_compress_groups"), pKPScore = mkP("kpool_index_score")
let pAbsQ = mkP("mla_absorb_q"), pLatAttn = mkP("mla_latent_attn"), pExpV = mkP("mla_expand_v")
let pRouter = mkP("moe_router_topk8"), pSwiglu = mkP("swiglu_clamped_mul")
let pFwht = mkP("fwht_b1024_sign_to_h"), pSavq = mkP("savq8_256_t1")

// ---- [1] 4-Stream mHC (Real Layer-3 Weights, T=4) ----
do {
    let T = 4, D = 4096
    let H = loadB("\(dir)/mhc_H.bin"), fnW = loadB("\(dir)/mhc_fn.bin")
    let baseB = loadB("\(dir)/mhc_base.bin"), sc3 = loadB("\(dir)/mhc_scale.bin")
    let blockY = loadB("\(dir)/mhc_blockY.bin")
    let outX = mkB(T * D * 4), outPost = mkB(T * 4 * 4), outComb = mkB(T * 16 * 4)
    var mp = MhcP(T: UInt32(T), D: UInt32(D), sinkhornIters: 20, rmsEps: 1e-5, hcEps: 1e-6, pad0: 0)

    let msPre = runGPU { enc in
        enc.setComputePipelineState(pMhcPre)
        enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(fnW, offset: 0, index: 1)
        enc.setBuffer(baseB, offset: 0, index: 2); enc.setBuffer(sc3, offset: 0, index: 3)
        enc.setBuffer(outX, offset: 0, index: 4); enc.setBuffer(outPost, offset: 0, index: 5); enc.setBuffer(outComb, offset: 0, index: 6)
        enc.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    let msPost = runGPU { enc in
        enc.setComputePipelineState(pMhcPost)
        enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(blockY, offset: 0, index: 1)
        enc.setBuffer(outPost, offset: 0, index: 2); enc.setBuffer(outComb, offset: 0, index: 3)
        enc.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 4)
        enc.dispatchThreads(MTLSize(width: D, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    saveB(outX, T * D * 4, "\(dir)/mhc_outX_metal.bin")
    saveB(outPost, T * 4 * 4, "\(dir)/mhc_outPost_metal.bin")
    saveB(outComb, T * 16 * 4, "\(dir)/mhc_outComb_metal.bin")
    saveB(H, T * 4 * D * 4, "\(dir)/mhc_outH_metal.bin")

    // T=1 latency
    var mp1 = MhcP(T: 1, D: UInt32(D), sinkhornIters: 20, rmsEps: 1e-5, hcEps: 1e-6, pad0: 0)
    var lat = 0.0
    for _ in 0..<8 {
        lat += runGPU { enc in
            enc.setComputePipelineState(pMhcPre)
            enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(fnW, offset: 0, index: 1)
            enc.setBuffer(baseB, offset: 0, index: 2); enc.setBuffer(sc3, offset: 0, index: 3)
            enc.setBuffer(outX, offset: 0, index: 4); enc.setBuffer(outPost, offset: 0, index: 5); enc.setBuffer(outComb, offset: 0, index: 6)
            enc.setBytes(&mp1, length: MemoryLayout<MhcP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pMhcPost)
            enc.setBuffer(H, offset: 0, index: 0); enc.setBuffer(blockY, offset: 0, index: 1)
            enc.setBuffer(outPost, offset: 0, index: 2); enc.setBuffer(outComb, offset: 0, index: 3)
            enc.setBytes(&mp1, length: MemoryLayout<MhcP>.stride, index: 4)
            enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }
    print(String(format: "[Metal M4.3] mHC (4-stream, 20-iter Sinkhorn) : T=4 (%.3f + %.3f ms) | T=1 avg = %.3f ms (x90/tok = %.2f ms)",
                 msPre, msPost, lat / 8.0, (lat / 8.0) * 90.0))
}

// ---- [2] KDA Linear Attention (64 heads x 128x128 FP32 SRAM Recurrence, T=12) ----
do {
    let T = 12, H = 64, Dh = 128, C = H * Dh
    let qIn = loadB("\(dir)/kda_qIn.bin"), kIn = loadB("\(dir)/kda_kIn.bin"), vIn = loadB("\(dir)/kda_vIn.bin")
    let wqC = loadB("\(dir)/kda_wqC.bin"), wkC = loadB("\(dir)/kda_wkC.bin"), wvC = loadB("\(dir)/kda_wvC.bin")
    let fProj = loadB("\(dir)/kda_fProj.bin"), dtBias = loadB("\(dir)/kda_dtBias.bin"), aLog = loadB("\(dir)/kda_Alog.bin")
    let beta = loadB("\(dir)/kda_beta.bin"), gate = loadB("\(dir)/kda_gate.bin"), oNormW = loadB("\(dir)/kda_oNormW.bin")

    let stQ = mkB(C * 3 * 4), stK = mkB(C * 3 * 4), stV = mkB(C * 3 * 4)
    memset(stQ.contents(), 0, C * 12); memset(stK.contents(), 0, C * 12); memset(stV.contents(), 0, C * 12)
    let qC = mkB(T * C * 4), kC = mkB(T * C * 4), vC = mkB(T * C * 4)
    let gBuf = mkB(T * C * 4), S = mkB(H * Dh * Dh * 4), coreOut = mkB(T * C * 4), normOut = mkB(T * C * 4)
    memset(S.contents(), 0, H * Dh * Dh * 4)

    var cp = KdaConvP(T: UInt32(T), C: UInt32(C), Ksz: 4, pad0: 0)
    var gp = KdaGateP(T: UInt32(T), H: UInt32(H), Dh: UInt32(Dh), lowerBound: -5.0)
    var rp = KdaRecP(T: UInt32(T), H: UInt32(H), Dh: UInt32(Dh), scale: 1.0 / sqrt(Float(Dh)))
    var np = KdaNormP(T: UInt32(T), H: UInt32(H), Dh: UInt32(Dh), eps: 1e-5)

    let msT12 = runGPU { enc in
        for (inp, w, st, out) in [(qIn, wqC, stQ, qC), (kIn, wkC, stK, kC), (vIn, wvC, stV, vC)] {
            enc.setComputePipelineState(pConv)
            enc.setBuffer(inp, offset: 0, index: 0); enc.setBuffer(w, offset: 0, index: 1)
            enc.setBuffer(st, offset: 0, index: 2); enc.setBuffer(out, offset: 0, index: 3)
            enc.setBytes(&cp, length: MemoryLayout<KdaConvP>.stride, index: 4)
            enc.dispatchThreads(MTLSize(width: C, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.setComputePipelineState(pFGate)
        enc.setBuffer(fProj, offset: 0, index: 0); enc.setBuffer(dtBias, offset: 0, index: 1)
        enc.setBuffer(aLog, offset: 0, index: 2); enc.setBuffer(gBuf, offset: 0, index: 3)
        enc.setBytes(&gp, length: MemoryLayout<KdaGateP>.stride, index: 4)
        enc.dispatchThreads(MTLSize(width: C, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pKdaRec)
        enc.setBuffer(qC, offset: 0, index: 0); enc.setBuffer(kC, offset: 0, index: 1); enc.setBuffer(vC, offset: 0, index: 2)
        enc.setBuffer(gBuf, offset: 0, index: 3); enc.setBuffer(beta, offset: 0, index: 4)
        enc.setBuffer(S, offset: 0, index: 5); enc.setBuffer(coreOut, offset: 0, index: 6)
        enc.setBytes(&rp, length: MemoryLayout<KdaRecP>.stride, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: 4, height: H, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pKdaNorm)
        enc.setBuffer(coreOut, offset: 0, index: 0); enc.setBuffer(gate, offset: 0, index: 1)
        enc.setBuffer(oNormW, offset: 0, index: 2); enc.setBuffer(normOut, offset: 0, index: 3)
        enc.setBytes(&np, length: MemoryLayout<KdaNormP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: H, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    saveB(normOut, T * C * 4, "\(dir)/kda_out_metal.bin")
    saveB(S, H * Dh * Dh * 4, "\(dir)/kda_state_metal.bin")

    // Benchmark T=1 single-token KDA recurrence step (4 MB FP32 state)
    var rp1 = KdaRecP(T: 1, H: UInt32(H), Dh: UInt32(Dh), scale: 1.0 / sqrt(Float(Dh)))
    var lat1 = 0.0
    for _ in 0..<8 {
        lat1 += runGPU { enc in
            enc.setComputePipelineState(pKdaRec)
            enc.setBuffer(qC, offset: 0, index: 0); enc.setBuffer(kC, offset: 0, index: 1); enc.setBuffer(vC, offset: 0, index: 2)
            enc.setBuffer(gBuf, offset: 0, index: 3); enc.setBuffer(beta, offset: 0, index: 4)
            enc.setBuffer(S, offset: 0, index: 5); enc.setBuffer(coreOut, offset: 0, index: 6)
            enc.setBytes(&rp1, length: MemoryLayout<KdaRecP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: 4, height: H, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    print(String(format: "[Metal M4.3] KDA Recurrence (64x128x128 FP32) : T=12 full = %.3f ms | T=1 step = %.3f ms (x34L = %.2f ms!)",
                 msT12, lat1 / 8.0, (lat1 / 8.0) * 34.0))
}

// ---- [3] KPool-DSA Indexer + Absorbed NoPE MLA (Real Layer-3 Weights, Seq=32, Sparse Top-3 Groups + Tail) ----
do {
    let T = 32, H = 64, dHead = 256, rKV = 512, nGroups = T / 4, nSel = 15 // 3 groups (12) + 3 tail
    let kpKeys = loadB("\(dir)/kp_keys.bin"), kpGates = loadB("\(dir)/kp_gates.bin"), kpApe = loadB("\(dir)/kp_ape.bin")
    let kpQ = loadB("\(dir)/kp_q.bin"), kpW = loadB("\(dir)/kp_w.bin")
    let kPoolBuf = mkB(nGroups * 128 * 4), kpScores = mkB(T * nGroups * 4)
    var kpp = KPoolP(nGroups: UInt32(nGroups), nHeads: 32, hd: 128, kpool: 4, qScale: 1.0 / sqrt(128.0), wScale: 1.0 / sqrt(32.0), pad0: 0, pad1: 0)

    let msKP = runGPU { enc in
        enc.setComputePipelineState(pKPComp)
        enc.setBuffer(kpKeys, offset: 0, index: 0); enc.setBuffer(kpGates, offset: 0, index: 1)
        enc.setBuffer(kpApe, offset: 0, index: 2); enc.setBuffer(kPoolBuf, offset: 0, index: 3)
        enc.setBytes(&kpp, length: MemoryLayout<KPoolP>.stride, index: 4)
        enc.dispatchThreads(MTLSize(width: 128, height: nGroups, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pKPScore)
        enc.setBuffer(kpQ, offset: 0, index: 0); enc.setBuffer(kpW, offset: 0, index: 1)
        enc.setBuffer(kPoolBuf, offset: 0, index: 2); enc.setBuffer(kpScores, offset: 0, index: 3)
        enc.setBytes(&kpp, length: MemoryLayout<KPoolP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: nGroups, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    saveB(kPoolBuf, nGroups * 128 * 4, "\(dir)/kp_pool_metal.bin")
    saveB(kpScores, T * nGroups * 4, "\(dir)/kp_scores_metal.bin")

    // Absorbed NoPE MLA (Sparse using PyTorch topk_indices)
    let mlaQ = loadB("\(dir)/mla_Q.bin"), mlaCKV = loadB("\(dir)/mla_cKV.bin")
    let mlaWK = loadB("\(dir)/mla_WK.bin"), mlaWV = loadB("\(dir)/mla_WV.bin")
    let mlaIdx = loadB("\(dir)/mla_topkIdx.bin")
    let qAbs = mkB(T * H * rKV * 4), oLat = mkB(T * H * rKV * 4), oOut = mkB(T * H * dHead * 4)
    var mp = MlaAbsP(T: UInt32(T), H: UInt32(H), dHead: UInt32(dHead), rKV: UInt32(rKV), maxSeq: UInt32(T), nSel: UInt32(nSel), useIdx: 1, scale: 1.0 / sqrt(Float(dHead)))

    let msMLA = runGPU { enc in
        enc.setComputePipelineState(pAbsQ)
        enc.setBuffer(mlaQ, offset: 0, index: 0); enc.setBuffer(mlaWK, offset: 0, index: 1); enc.setBuffer(qAbs, offset: 0, index: 2)
        enc.setBytes(&mp, length: MemoryLayout<MlaAbsP>.stride, index: 3)
        enc.dispatchThreads(MTLSize(width: rKV, height: H, depth: T), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        enc.setComputePipelineState(pLatAttn)
        enc.setBuffer(qAbs, offset: 0, index: 0); enc.setBuffer(mlaCKV, offset: 0, index: 1)
        enc.setBuffer(mlaIdx, offset: 0, index: 2); enc.setBuffer(oLat, offset: 0, index: 3)
        enc.setBytes(&mp, length: MemoryLayout<MlaAbsP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: H, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pExpV)
        enc.setBuffer(oLat, offset: 0, index: 0); enc.setBuffer(mlaWV, offset: 0, index: 1); enc.setBuffer(oOut, offset: 0, index: 2)
        enc.setBytes(&mp, length: MemoryLayout<MlaAbsP>.stride, index: 3)
        enc.dispatchThreads(MTLSize(width: dHead, height: H, depth: T), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    saveB(oOut, T * H * dHead * 4, "\(dir)/mla_out_metal.bin")

    // T=1 @ 2048-token Sparse MLA decode benchmark (exact max budget of GLM-5.3-Flash!)
    let kv2k = mkB(2048 * 512 * 4)
    var mp2k = MlaAbsP(T: 1, H: 64, dHead: 256, rKV: 512, maxSeq: 2048, nSel: 2048, useIdx: 0, scale: 0.0625)
    var lat2k = 0.0
    for _ in 0..<8 {
        lat2k += runGPU { enc in
            enc.setComputePipelineState(pLatAttn)
            enc.setBuffer(qAbs, offset: 0, index: 0); enc.setBuffer(kv2k, offset: 0, index: 1)
            enc.setBuffer(mlaIdx, offset: 0, index: 2); enc.setBuffer(oLat, offset: 0, index: 3)
            enc.setBytes(&mp2k, length: MemoryLayout<MlaAbsP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }
    print(String(format: "[Metal M4.3] KPool-DSA + Absorbed NoPE MLA    : T=32 (KP %.3f + MLA %.3f ms) | T=1 @ 2048-tok latent = %.3f ms (x11L = %.2f ms!)",
                 msKP, msMLA, lat2k / 8.0, (lat2k / 8.0) * 11.0))
}

// ---- [4] Real Layer-3 Top-8 Router + Sign-Abs-VQ8-256 Active Routed Expert ----
do {
    let T = 4, D = 4096, inter = 2048
    let rx = loadB("\(dir)/router_x.bin"), rW = loadB("\(dir)/router_W.bin"), rB = loadB("\(dir)/router_b.bin")
    let outIdx = mkB(T * 8 * 4), outW = mkB(T * 8 * 4)
    var rtp = RouterP(T: UInt32(T), D: UInt32(D), nExp: 288, topK: 8, scale: 2.5, pad0: 0)
    let msR = runGPU { enc in
        enc.setComputePipelineState(pRouter)
        enc.setBuffer(rx, offset: 0, index: 0); enc.setBuffer(rW, offset: 0, index: 1); enc.setBuffer(rB, offset: 0, index: 2)
        enc.setBuffer(outIdx, offset: 0, index: 3); enc.setBuffer(outW, offset: 0, index: 4)
        enc.setBytes(&rtp, length: MemoryLayout<RouterP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    saveB(outIdx, T * 8 * 4, "\(dir)/router_idx_metal.bin")
    saveB(outW, T * 8 * 4, "\(dir)/router_w_metal.bin")

    // Single real Layer-3 expert forward via Block-1024 FWHT + Sign-Abs-VQ8-256 (4KB SRAM) + Clamped SwiGLU!
    let exX = loadB("\(dir)/exp_x.bin")
    let cb256 = loadB("\(dir)/exp_cb256.bin")
    let s4096 = loadB("\(dir)/exp_s4096.bin"), s2048 = loadB("\(dir)/exp_s2048.bin")
    let gCode = loadB("\(dir)/exp_gCode.bin"), gSc = loadB("\(dir)/exp_gSc.bin")
    let uCode = loadB("\(dir)/exp_uCode.bin"), uSc = loadB("\(dir)/exp_uSc.bin")
    let dCode = loadB("\(dir)/exp_dCode.bin"), dSc = loadB("\(dir)/exp_dSc.bin")

    let rotBuf = mkB(D * 2), gateBuf = mkB(inter * 4), upBuf = mkB(inter * 4), actBuf = mkB(inter * 4), yBuf = mkB(D * 4)
    var fpD = FwhtP(T: 1, K: UInt32(D), pad0: 0, pad1: 0)
    var fpI = FwhtP(T: 1, K: UInt32(inter), pad0: 0, pad1: 0)
    var spGU = SavqP(M: UInt32(inter), K: UInt32(D), T: 1, pad0: 0)
    var spDN = SavqP(M: UInt32(D), K: UInt32(inter), T: 1, pad0: 0)
    var lim: Float = 10.0, nInter = UInt32(inter)

    let msExp = runGPU { enc in
        enc.setComputePipelineState(pFwht)
        enc.setBuffer(exX, offset: 0, index: 0); enc.setBuffer(s4096, offset: 0, index: 1); enc.setBuffer(rotBuf, offset: 0, index: 2)
        enc.setBytes(&fpD, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: D / 1024, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pSavq)
        enc.setBuffer(rotBuf, offset: 0, index: 0); enc.setBuffer(cb256, offset: 0, index: 1)
        enc.setBuffer(gCode, offset: 0, index: 2); enc.setBuffer(gSc, offset: 0, index: 3); enc.setBuffer(gateBuf, offset: 0, index: 4)
        enc.setBytes(&spGU, length: MemoryLayout<SavqP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setBuffer(uCode, offset: 0, index: 2); enc.setBuffer(uSc, offset: 0, index: 3); enc.setBuffer(upBuf, offset: 0, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pSwiglu)
        enc.setBuffer(gateBuf, offset: 0, index: 0); enc.setBuffer(upBuf, offset: 0, index: 1); enc.setBuffer(actBuf, offset: 0, index: 2)
        enc.setBytes(&lim, length: 4, index: 3); enc.setBytes(&nInter, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: inter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pFwht)
        enc.setBuffer(actBuf, offset: 0, index: 0); enc.setBuffer(s2048, offset: 0, index: 1); enc.setBuffer(rotBuf, offset: 0, index: 2)
        enc.setBytes(&fpI, length: MemoryLayout<FwhtP>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: inter / 1024, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pSavq)
        enc.setBuffer(rotBuf, offset: 0, index: 0); enc.setBuffer(cb256, offset: 0, index: 1)
        enc.setBuffer(dCode, offset: 0, index: 2); enc.setBuffer(dSc, offset: 0, index: 3); enc.setBuffer(yBuf, offset: 0, index: 4)
        enc.setBytes(&spDN, length: MemoryLayout<SavqP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    saveB(yBuf, D * 4, "\(dir)/exp_out_metal.bin")
    print(String(format: "[Metal M4.3] Router(288->8) + Real L3 SAVQ8 Expert: Router=%.3f ms | 1 Expert=%.3f ms", msR, msExp))
}
