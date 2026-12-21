import Foundation
import Metal

let metalSrc = #"""
#include <metal_stdlib>
using namespace metal;

struct LUTBuildParams { uint in_f; uint n_chunks; uint v_dim; };
kernel void lut_build_2cb(
    device const float* x         [[buffer(0)]],
    device const half*  inv_x     [[buffer(1)]],
    device const half*  codebooks [[buffer(2)]],
    device half*        lut       [[buffer(3)]],
    constant LUTBuildParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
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

// v3: Row-Major SIMDgroup LUT (1 SIMDgroup per row, 8 rows/TG, ZERO threadgroup barriers, ZERO Split-K, ZERO SRAM copy)
// codes4 layout: [out_f][n_c4] of uint2 (4 chunks x 2 uint8 codes). 32 lanes read 256 contiguous bytes per row!
struct LUTRowParams { uint out_f; uint n_c4; uint epilogue; };
kernel void lut_matvec_rowmajor_sg(
    device const uint2* codes4    [[buffer(0)]],
    device const half*  lut       [[buffer(1)]],
    device const half*  alpha_out [[buffer(2)]],
    device float*       out       [[buffer(3)]],
    constant LUTRowParams& p      [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    // 2 rows per SIMDgroup (16 rows/TG) amortizes LUT L1/L2 lines across consecutive rows
    uint r0 = tgid * 16 + sg_id * 2;
    uint r1 = r0 + 1;
    bool v0 = r0 < p.out_f, v1 = r1 < p.out_f;
    device const uint2* row0 = codes4 + uint64_t(r0) * p.n_c4;
    device const uint2* row1 = codes4 + uint64_t(r1) * p.n_c4;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = lane; g < p.n_c4; g += 32) {
        device const half* l0 = lut + (g * 4 + 0) * 512;
        device const half* l1 = l0 + 512;
        device const half* l2 = l0 + 1024;
        device const half* l3 = l0 + 1536;
        if (v0) {
            uint2 pk = row0[g];
            acc0 += (float(l0[ pk.x        & 0xFFu]) + float(l0[256 + ((pk.x >>  8) & 0xFFu)]))
                  + (float(l1[(pk.x >> 16) & 0xFFu]) + float(l1[256 + ((pk.x >> 24) & 0xFFu)]))
                  + (float(l2[ pk.y        & 0xFFu]) + float(l2[256 + ((pk.y >>  8) & 0xFFu)]))
                  + (float(l3[(pk.y >> 16) & 0xFFu]) + float(l3[256 + ((pk.y >> 24) & 0xFFu)]));
        }
        if (v1) {
            uint2 pk = row1[g];
            acc1 += (float(l0[ pk.x        & 0xFFu]) + float(l0[256 + ((pk.x >>  8) & 0xFFu)]))
                  + (float(l1[(pk.x >> 16) & 0xFFu]) + float(l1[256 + ((pk.x >> 24) & 0xFFu)]))
                  + (float(l2[ pk.y        & 0xFFu]) + float(l2[256 + ((pk.y >>  8) & 0xFFu)]))
                  + (float(l3[(pk.y >> 16) & 0xFFu]) + float(l3[256 + ((pk.y >> 24) & 0xFFu)]));
        }
    }
    float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0) {
        if (v0) {
            float y = s0 * float(alpha_out[r0]);
            if (p.epilogue == 1) out[r0] += y;
            else if (p.epilogue == 2) out[r0] = y / (1.0f + exp(-y));
            else if (p.epilogue == 3) out[r0] *= y;
            else out[r0] = y;
        }
        if (v1) {
            float y = s1 * float(alpha_out[r1]);
            if (p.epilogue == 1) out[r1] += y;
            else if (p.epilogue == 2) out[r1] = y / (1.0f + exp(-y));
            else if (p.epilogue == 3) out[r1] *= y;
            else out[r1] = y;
        }
    }
}
"""#

struct LUTBuildParams { var inF: UInt32; var nChunks: UInt32; var vDim: UInt32 }
struct LUTRowParams { var outF: UInt32; var nC4: UInt32; var epilogue: UInt32 }

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
let pBuild = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_build_2cb")!)
let pRow = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_matvec_rowmajor_sg")!)

func mkBuf(_ bytes: Int) -> MTLBuffer { dev.makeBuffer(length: max(64, bytes), options: .storageModeShared)! }
func fillRand(_ buf: MTLBuffer, seed: UInt64) {
    var s = seed; let p = buf.contents().assumingMemoryBound(to: UInt64.self)
    for i in 0..<(buf.length / 8) { s = s &* 6364136223846793005 &+ 1442695040888963407; p[i] = s }
}
func fillF16(_ buf: MTLBuffer, seed: UInt64, sc: Float) {
    var s = seed; let p = buf.contents().assumingMemoryBound(to: Float16.self)
    for i in 0..<(buf.length / 2) { s = s &* 6364136223846793005 &+ 1442695040888963407; p[i] = Float16(Float(Int64(bitPattern: s) >> 40) / Float(1 << 23) * sc) }
}
func fillF32(_ buf: MTLBuffer, seed: UInt64) {
    var s = seed; let p = buf.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<(buf.length / 4) { s = s &* 6364136223846793005 &+ 1442695040888963407; p[i] = Float(Int64(bitPattern: s) >> 40) / Float(1 << 23) }
}

struct Proj { let o: Int; let i: Int; let v: Int; let ep: UInt32; let codes: MTLBuffer; let cb: MTLBuffer; let ix: MTLBuffer; let ao: MTLBuffer; let x: MTLBuffer; let y: MTLBuffer }

func benchBlock(name: String, nL: Int, d: Int, kv: Int, inter: Int, vDim: Int) {
    let shapes: [(Int, Int, UInt32)] = [(d,d,0),(kv,d,0),(kv,d,0),(d,d,1),(inter,d,2),(inter,d,3),(d,inter,1)]
    let xBuf = mkBuf(d * 4), qBuf = mkBuf(d * 4), kBuf = mkBuf(kv * 4), vBuf = mkBuf(kv * 4), ffBuf = mkBuf(inter * 4)
    let lutScratch = mkBuf((max(d, inter) / vDim) * 512 * 2)
    fillF32(xBuf, seed: 1); fillF32(ffBuf, seed: 2)
    let io: [(MTLBuffer, MTLBuffer)] = [(xBuf,qBuf),(xBuf,kBuf),(xBuf,vBuf),(qBuf,xBuf),(xBuf,ffBuf),(xBuf,ffBuf),(ffBuf,xBuf)]

    var projs = [Proj](); var totP = 0; var totB = 0
    for (idx, sh) in shapes.enumerated() {
        let (o, i, ep) = sh; let nc = i / vDim
        let cB = mkBuf(o * (nc / 4) * 8); fillRand(cB, seed: UInt64(10 + idx))
        let cbB = mkBuf(2 * 256 * vDim * 2); fillF16(cbB, seed: UInt64(20 + idx), sc: 0.01)
        let ixB = mkBuf(i * 2); fillF16(ixB, seed: UInt64(30 + idx), sc: 1.0)
        let aoB = mkBuf(o * 2); fillF16(aoB, seed: UInt64(40 + idx), sc: 0.05)
        totP += o * i; totB += cB.length + cbB.length + ixB.length + aoB.length
        projs.append(Proj(o: o, i: i, v: vDim, ep: ep, codes: cB, cb: cbB, ix: ixB, ao: aoB, x: io[idx].0, y: io[idx].1))
    }

    func runStep(mode: Int) -> Double {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        for pr in projs {
            let nc = pr.i / pr.v, nc4 = nc / 4
            if mode == 0 || mode == 1 {
                var bp = LUTBuildParams(inF: UInt32(pr.i), nChunks: UInt32(nc), vDim: UInt32(pr.v))
                enc.setComputePipelineState(pBuild)
                enc.setBuffer(pr.x, offset: 0, index: 0); enc.setBuffer(pr.ix, offset: 0, index: 1)
                enc.setBuffer(pr.cb, offset: 0, index: 2); enc.setBuffer(lutScratch, offset: 0, index: 3)
                enc.setBytes(&bp, length: MemoryLayout<LUTBuildParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: nc, height: 2, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            if mode == 0 || mode == 2 {
                var rp = LUTRowParams(outF: UInt32(pr.o), nC4: UInt32(nc4), epilogue: pr.ep)
                enc.setComputePipelineState(pRow)
                enc.setBuffer(pr.codes, offset: 0, index: 0); enc.setBuffer(lutScratch, offset: 0, index: 1)
                enc.setBuffer(pr.ao, offset: 0, index: 2); enc.setBuffer(pr.y, offset: 0, index: 3)
                enc.setBytes(&rp, length: MemoryLayout<LUTRowParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (pr.o + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    }

    for _ in 0..<12 { _ = runStep(mode: 0) }
    var tFull = 0.0, tP1 = 0.0, tP2 = 0.0
    for _ in 0..<40 { tFull += runStep(mode: 0) }
    for _ in 0..<25 { tP1 += runStep(mode: 1); tP2 += runStep(mode: 2) }
    tFull /= 40.0; tP1 /= 25.0; tP2 /= 25.0
    let bw = Double(totB) / (tFull * 1e6)
    let totGB = Double(totB * nL) / 1e9
    print(String(format: "[%@] %2dL (%4.1fB): %5.2f ms/blk (P1 %4.2f + P2 %4.2f) | %5.1f GB/s | %5.2f GB RAM | %6.1f tok/s",
                 name, nL, Double(totP * nL)/1e9, tFull, tP1, tP2, bw, totGB, 1000.0 / (tFull * Double(nL))))
}

print("================================================================================================")
print("Flash3b-LUT v3 (Row-Major SIMDgroup L1/L2 LUT — ZERO Barriers, ZERO Split-K) | GPU: \(dev.name)")
print("================================================================================================")
benchBlock(name: "Qwen2.5-1.5B @ 2.0 b/w", nL: 28, d: 1536, kv: 256,  inter:  8960, vDim:  8)
benchBlock(name: "Qwen2.5-32B  @ 2.0 b/w", nL: 64, d: 5120, kv: 1024, inter: 27648, vDim:  8)
benchBlock(name: "Llama-3-70B  @ 1.0 b/w", nL: 80, d: 8192, kv: 1024, inter: 28672, vDim: 16)
