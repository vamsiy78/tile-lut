import Foundation
import Metal

let metalSrc = #"""
#include <metal_stdlib>
using namespace metal;

// Pass 1: Build per-chunk FP16 LUT (2 codebooks x 256 entries = 512 halfs = 1 KB per chunk)
struct LUTBuildParams { uint in_f; uint n_chunks; uint v_dim; };
kernel void lut_build_2cb(
    device const float* x         [[buffer(0)]],
    device const half*  inv_x     [[buffer(1)]],
    device const half*  codebooks [[buffer(2)]], // [2][256][v_dim]
    device half*        lut       [[buffer(3)]], // [n_chunks][512]
    constant LUTBuildParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = chunk, y = cb (0 or 1)
    uint  tid  [[thread_index_in_threadgroup]]   // 0..255 (1 thread per codebook entry!)
) {
    threadgroup float xs[16];
    uint chunk = tgid.x, cb = tgid.y;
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
    lut[chunk * 512 + cb * 256 + tid] = half(dot);
}

// Pass 2: Zero-Multiply SRAM-LUT MatVec (TILE_C = 8 chunks = 8 KB SRAM, 128 threads x 2 rows = 256 rows/TG)
struct LUTMatVecParams { uint out_f; uint n_chunks; uint epilogue; };
kernel void lut_matvec_2cb(
    device const uint2* codes4    [[buffer(0)]], // [n_chunks/4][out_f], each uint2 = 4 chunks x 2 uint8 codes
    device const half*  lut       [[buffer(1)]], // [n_chunks][512]
    device const half*  alpha_out [[buffer(2)]], // [out_f]
    device float*       out       [[buffer(3)]], // [out_f]
    constant LUTMatVecParams& p   [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]    // 0..127
) {
    threadgroup half tg_lut[8][512];             // 8 KB SRAM -> up to 4 resident TGs per M4 core
    uint r0 = tgid * 256 + tid;
    uint r1 = r0 + 128;
    bool v0 = r0 < p.out_f, v1 = r1 < p.out_f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint c0 = 0; c0 < p.n_chunks; c0 += 8) {
        // Coalesced load of 8 chunks x 512 halfs = 4096 halfs = 1024 half4s across 128 threads (8 half4s/thread)
        device const half4* src4 = (device const half4*)(lut + c0 * 512);
        threadgroup half4*  dst4 = (threadgroup half4*)(&tg_lut[0][0]);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uint idx = i * 128 + tid;
            dst4[idx] = src4[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2 groups of 4 chunks = 8 chunks total; ZERO multiplies, pure SRAM lookup + add
        uint base_g = c0 >> 2;
        #pragma unroll
        for (uint g = 0; g < 2; ++g) {
            uint row_off = (base_g + g) * p.out_f;
            uint k = g * 4;
            if (v0) {
                uint2 pk = codes4[row_off + r0];
                acc0 += float(tg_lut[k + 0][ pk.x        & 0xFFu]) + float(tg_lut[k + 0][256 + ((pk.x >>  8) & 0xFFu)]);
                acc0 += float(tg_lut[k + 1][(pk.x >> 16) & 0xFFu]) + float(tg_lut[k + 1][256 + ((pk.x >> 24) & 0xFFu)]);
                acc0 += float(tg_lut[k + 2][ pk.y        & 0xFFu]) + float(tg_lut[k + 2][256 + ((pk.y >>  8) & 0xFFu)]);
                acc0 += float(tg_lut[k + 3][(pk.y >> 16) & 0xFFu]) + float(tg_lut[k + 3][256 + ((pk.y >> 24) & 0xFFu)]);
            }
            if (v1) {
                uint2 pk = codes4[row_off + r1];
                acc1 += float(tg_lut[k + 0][ pk.x        & 0xFFu]) + float(tg_lut[k + 0][256 + ((pk.x >>  8) & 0xFFu)]);
                acc1 += float(tg_lut[k + 1][(pk.x >> 16) & 0xFFu]) + float(tg_lut[k + 1][256 + ((pk.x >> 24) & 0xFFu)]);
                acc1 += float(tg_lut[k + 2][ pk.y        & 0xFFu]) + float(tg_lut[k + 2][256 + ((pk.y >>  8) & 0xFFu)]);
                acc1 += float(tg_lut[k + 3][(pk.y >> 16) & 0xFFu]) + float(tg_lut[k + 3][256 + ((pk.y >> 24) & 0xFFu)]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (v0) {
        float y = acc0 * float(alpha_out[r0]);
        if (p.epilogue == 1) out[r0] += y;
        else if (p.epilogue == 2) out[r0] = y / (1.0f + exp(-y));
        else if (p.epilogue == 3) out[r0] *= y;
        else out[r0] = y;
    }
    if (v1) {
        float y = acc1 * float(alpha_out[r1]);
        if (p.epilogue == 1) out[r1] += y;
        else if (p.epilogue == 2) out[r1] = y / (1.0f + exp(-y));
        else if (p.epilogue == 3) out[r1] *= y;
        else out[r1] = y;
    }
}

// Baseline: Dense Group-32 INT4 MatVec (4.5 b/w, exact MLX/llama.cpp Q4 bandwidth comparator)
struct Q4Params { uint out_f; uint in_f; };
kernel void dense_q4_matvec(
    device const uchar* w_pk [[buffer(0)]],
    device const half*  w_sc [[buffer(1)]],
    device const float* x    [[buffer(2)]],
    device float*       y    [[buffer(3)]],
    constant Q4Params&  p    [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid * 8 + sg_id;
    if (row >= p.out_f) return;
    uint n_grp = p.in_f >> 5;
    device const uchar* rp = w_pk + uint64_t(row) * (p.in_f >> 1);
    device const half*  rs = w_sc + uint64_t(row) * n_grp;
    float sum = 0.0f;
    for (uint g = lane; g < n_grp; g += 32) {
        float sc = float(rs[g]);
        device const uchar* pk = rp + g * 16;
        uint xb = g << 5;
        float gs = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 16; ++k) {
            uchar b = pk[k];
            gs += float(int(b & 0x0Fu) - 8) * x[xb + k * 2];
            gs += float(int((b >> 4) & 0x0Fu) - 8) * x[xb + k * 2 + 1];
        }
        sum += gs * sc;
    }
    float tot = simd_sum(sum);
    if (lane == 0) y[row] = tot;
}
"""#

struct LUTBuildParams { var inF: UInt32; var nChunks: UInt32; var vDim: UInt32 }
struct LUTMatVecParams { var outF: UInt32; var nChunks: UInt32; var epilogue: UInt32 }
struct Q4Params { var outF: UInt32; var inF: UInt32 }

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
let pBuild = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_build_2cb")!)
let pMatVec = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_matvec_2cb")!)
let pQ4 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "dense_q4_matvec")!)

func mkBuf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(64, bytes), options: .storageModeShared)! }
func fillRandBytes(_ buf: MTLBuffer, seed: UInt64) {
    var s = seed
    let p = buf.contents().assumingMemoryBound(to: UInt64.self)
    for i in 0..<(buf.length / 8) { s = s &* 6364136223846793005 &+ 1442695040888963407; p[i] = s }
}
func fillF16Small(_ buf: MTLBuffer, seed: UInt64, scale: Float = 0.05) {
    var s = seed
    let p = buf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(buf.length / 2) {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        let u = Float(Int64(bitPattern: s) >> 40) / Float(1 << 23)
        p[i] = Float16(u * scale)
    }
}
func fillF32Rand(_ buf: MTLBuffer, seed: UInt64) {
    var s = seed
    let p = buf.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(buf.length / 4) {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        p[i] = Float(Int64(bitPattern: s) >> 40) / Float(1 << 23)
    }
}

// 1. Exact CPU Parity Verification (both V=8 and V=16)
func verifyParity(vDim: Int, outF: Int, inF: Int) {
    let nChunks = inF / vDim
    let xBuf = mkBuf(inF * 4), invX = mkBuf(inF * 2), cbBuf = mkBuf(2 * 256 * vDim * 2)
    let codesBuf = mkBuf((nChunks / 4) * outF * 8), lutBuf = mkBuf(nChunks * 512 * 2)
    let aOut = mkBuf(outF * 2), yBuf = mkBuf(outF * 4)
    fillF32Rand(xBuf, seed: 11); fillF16Small(invX, seed: 22, scale: 1.0)
    fillF16Small(cbBuf, seed: 33, scale: 0.2); fillRandBytes(codesBuf, seed: 44)
    fillF16Small(aOut, seed: 55, scale: 1.0)

    let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    var bp = LUTBuildParams(inF: UInt32(inF), nChunks: UInt32(nChunks), vDim: UInt32(vDim))
    enc.setComputePipelineState(pBuild)
    enc.setBuffer(xBuf, offset: 0, index: 0); enc.setBuffer(invX, offset: 0, index: 1)
    enc.setBuffer(cbBuf, offset: 0, index: 2); enc.setBuffer(lutBuf, offset: 0, index: 3)
    enc.setBytes(&bp, length: MemoryLayout<LUTBuildParams>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: nChunks, height: 2, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    var mp = LUTMatVecParams(outF: UInt32(outF), nChunks: UInt32(nChunks), epilogue: 0)
    enc.setComputePipelineState(pMatVec)
    enc.setBuffer(codesBuf, offset: 0, index: 0); enc.setBuffer(lutBuf, offset: 0, index: 1)
    enc.setBuffer(aOut, offset: 0, index: 2); enc.setBuffer(yBuf, offset: 0, index: 3)
    enc.setBytes(&mp, length: MemoryLayout<LUTMatVecParams>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: (outF + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

    // Exact CPU dense matvec reference
    let xP = xBuf.contents().assumingMemoryBound(to: Float.self)
    let ixP = invX.contents().assumingMemoryBound(to: Float16.self)
    let cP = cbBuf.contents().assumingMemoryBound(to: Float16.self)
    let pkP = codesBuf.contents().assumingMemoryBound(to: UInt32.self)
    let aoP = aOut.contents().assumingMemoryBound(to: Float16.self)
    let yP = yBuf.contents().assumingMemoryBound(to: Float.self)

    var dot = 0.0, nG = 0.0, nR = 0.0, maxE: Float = 0
    for r in 0..<outF {
        var acc: Float = 0
        for g in 0..<(nChunks / 4) {
            let w0 = pkP[(g * outF + r) * 2 + 0]
            let w1 = pkP[(g * outF + r) * 2 + 1]
            let pairs: [(Int, Int)] = [
                (Int(w0 & 0xFF), Int((w0 >> 8) & 0xFF)),
                (Int((w0 >> 16) & 0xFF), Int((w0 >> 24) & 0xFF)),
                (Int(w1 & 0xFF), Int((w1 >> 8) & 0xFF)),
                (Int((w1 >> 16) & 0xFF), Int((w1 >> 24) & 0xFF)),
            ]
            for (k, (i0, i1)) in pairs.enumerated() {
                let c = g * 4 + k
                for j in 0..<vDim {
                    let xv = xP[c * vDim + j] * Float(ixP[c * vDim + j])
                    let wv = Float(cP[(0 * 256 + i0) * vDim + j]) + Float(cP[(1 * 256 + i1) * vDim + j])
                    acc += xv * wv
                }
            }
        }
        let ref = acc * Float(aoP[r])
        let gpu = yP[r]
        dot += Double(gpu) * Double(ref); nG += Double(gpu) * Double(gpu); nR += Double(ref) * Double(ref)
        maxE = max(maxE, abs(gpu - ref))
    }
    let cos = dot / (sqrt(nG) * sqrt(nR))
    print(String(format: "Parity V=%2d (2x256, %dx%d): Cosine %.7f | MaxErr %.6f | %@", vDim, outF, inF, cos, maxE, cos > 0.99999 ? "PASS" : "FAIL"))
}

// 2. Full-Block Benchmark (7 SwiGLU+GQA projections: Q, K, V, O, Gate, Up, Down) vs Dense INT4
struct LUTProj { let outF: Int; let inF: Int; let vDim: Int; let ep: UInt32; let codes: MTLBuffer; let cb: MTLBuffer; let invX: MTLBuffer; let aOut: MTLBuffer; let xIn: MTLBuffer; let yOut: MTLBuffer }
struct Q4Proj  { let outF: Int; let inF: Int; let pk: MTLBuffer; let sc: MTLBuffer; let xIn: MTLBuffer; let yOut: MTLBuffer }

func benchBlock(name: String, nLayers: Int, d: Int, kv: Int, inter: Int, vDim: Int) {
    let shapes: [(Int, Int, UInt32)] = [
        (d, d, 0), (kv, d, 0), (kv, d, 0), (d, d, 1),       // Q, K, V, O
        (inter, d, 2), (inter, d, 3), (d, inter, 1),        // Gate(silu), Up(*=), Down(+=)
    ]
    let xBuf = mkBuf(d * 4), qBuf = mkBuf(d * 4), kBuf = mkBuf(kv * 4), vBuf = mkBuf(kv * 4), ffBuf = mkBuf(inter * 4)
    let lutScratch = mkBuf((max(d, inter) / vDim) * 512 * 2)
    fillF32Rand(xBuf, seed: 101); fillF32Rand(ffBuf, seed: 102)
    let io: [(MTLBuffer, MTLBuffer)] = [(xBuf, qBuf), (xBuf, kBuf), (xBuf, vBuf), (qBuf, xBuf), (xBuf, ffBuf), (xBuf, ffBuf), (ffBuf, xBuf)]

    var lutProjs = [LUTProj]()
    var totParams = 0, lutBytes = 0
    for (idx, sh) in shapes.enumerated() {
        let (o, i, ep) = sh; let nc = i / vDim
        let cBuf = mkBuf((nc / 4) * o * 8); fillRandBytes(cBuf, seed: UInt64(200 + idx))
        let cbBuf = mkBuf(2 * 256 * vDim * 2); fillF16Small(cbBuf, seed: UInt64(300 + idx), scale: 0.01)
        let ixBuf = mkBuf(i * 2); fillF16Small(ixBuf, seed: UInt64(400 + idx), scale: 1.0)
        let aoBuf = mkBuf(o * 2); fillF16Small(aoBuf, seed: UInt64(500 + idx), scale: 0.05)
        totParams += o * i; lutBytes += cBuf.length + cbBuf.length + ixBuf.length + aoBuf.length
        lutProjs.append(LUTProj(outF: o, inF: i, vDim: vDim, ep: ep, codes: cBuf, cb: cbBuf, invX: ixBuf, aOut: aoBuf, xIn: io[idx].0, yOut: io[idx].1))
    }

    func runLUTStep() -> Double {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        for pr in lutProjs {
            let nc = pr.inF / pr.vDim
            var bp = LUTBuildParams(inF: UInt32(pr.inF), nChunks: UInt32(nc), vDim: UInt32(pr.vDim))
            enc.setComputePipelineState(pBuild)
            enc.setBuffer(pr.xIn, offset: 0, index: 0); enc.setBuffer(pr.invX, offset: 0, index: 1)
            enc.setBuffer(pr.cb, offset: 0, index: 2); enc.setBuffer(lutScratch, offset: 0, index: 3)
            enc.setBytes(&bp, length: MemoryLayout<LUTBuildParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: nc, height: 2, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var mp = LUTMatVecParams(outF: UInt32(pr.outF), nChunks: UInt32(nc), epilogue: pr.ep)
            enc.setComputePipelineState(pMatVec)
            enc.setBuffer(pr.codes, offset: 0, index: 0); enc.setBuffer(lutScratch, offset: 0, index: 1)
            enc.setBuffer(pr.aOut, offset: 0, index: 2); enc.setBuffer(pr.yOut, offset: 0, index: 3)
            enc.setBytes(&mp, length: MemoryLayout<LUTMatVecParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (pr.outF + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    }

    for _ in 0..<10 { _ = runLUTStep() }
    var tLut = 0.0; let iters = 30
    for _ in 0..<iters { tLut += runLUTStep() }
    let lutMs = tLut / Double(iters)
    lutProjs.removeAll() // free before allocating Q4 baseline

    // Dense Group-32 INT4 baseline (4.5 b/w)
    var q4Projs = [Q4Proj](); var q4Bytes = 0
    for (idx, sh) in shapes.enumerated() {
        let (o, i, _) = sh
        let pk = mkBuf(o * (i / 2)); fillRandBytes(pk, seed: UInt64(600 + idx))
        let sc = mkBuf(o * (i / 32) * 2); fillF16Small(sc, seed: UInt64(700 + idx), scale: 0.01)
        q4Bytes += pk.length + sc.length
        q4Projs.append(Q4Proj(outF: o, inF: i, pk: pk, sc: sc, xIn: io[idx].0, yOut: io[idx].1))
    }
    func runQ4Step() -> Double {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        for pr in q4Projs {
            var qp = Q4Params(outF: UInt32(pr.outF), inF: UInt32(pr.inF))
            enc.setComputePipelineState(pQ4)
            enc.setBuffer(pr.pk, offset: 0, index: 0); enc.setBuffer(pr.sc, offset: 0, index: 1)
            enc.setBuffer(pr.xIn, offset: 0, index: 2); enc.setBuffer(pr.yOut, offset: 0, index: 3)
            enc.setBytes(&qp, length: MemoryLayout<Q4Params>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (pr.outF + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    }
    for _ in 0..<8 { _ = runQ4Step() }
    var tQ4 = 0.0
    for _ in 0..<20 { tQ4 += runQ4Step() }
    let q4Ms = tQ4 / 20.0

    let bpw = Double(lutBytes * 8) / Double(totParams)
    let lutBW = Double(lutBytes) / (lutMs * 1e6)
    let q4BW = Double(q4Bytes) / (q4Ms * 1e6)
    let lutTotGB = Double(lutBytes * nLayers) / 1e9
    let q4TotGB = Double(q4Bytes * nLayers) / 1e9
    let lutTokS = 1000.0 / (lutMs * Double(nLayers))
    let q4TokS = 1000.0 / (q4Ms * Double(nLayers))
    print("\n[\(name)] \(nLayers)L = \(String(format: "%.1fB", Double(totParams * nLayers) / 1e9)) dense linear params")
    print(String(format: "  Flash3b-LUT (%.2f b/w) : %5.2f ms/blk (%5.1f GB/s) | %dL: %5.2f GB RAM | %5.1f tok/s | %.2fx vs Q4",
                 bpw, lutMs, lutBW, nLayers, lutTotGB, lutTokS, q4Ms / lutMs))
    print(String(format: "  Dense INT4  (4.50 b/w) : %5.2f ms/blk (%5.1f GB/s) | %dL: %5.2f GB RAM | %5.1f tok/s (OOMs 16GB!)",
                 q4Ms, q4BW, nLayers, q4TotGB, q4TokS))
}

print("============================================================================================")
print("Flash3b-LUT Zero-Multiply SRAM-LUT Benchmark | GPU: \(dev.name)")
print("============================================================================================")
verifyParity(vDim: 8,  outF: 512, inF: 512)
verifyParity(vDim: 16, outF: 512, inF: 512)
benchBlock(name: "Qwen2.5-32B Dense @ 2.0 b/w (V=8, 2x256)",  nLayers: 64, d: 5120, kv: 1024, inter: 27648, vDim: 8)
benchBlock(name: "Llama-3-70B Dense @ 1.0 b/w (V=16, 2x256)", nLayers: 80, d: 8192, kv: 1024, inter: 28672, vDim: 16)
