import Foundation
import Metal

let metalSrc = #"""
#include <metal_stdlib>
using namespace metal;

// v5: Single-Pass Codebook-in-SRAM (ZERO Pass-1 LUT, ZERO Split-K, ZERO Reduce, 1 barrier per matrix!)
// V=8  codebook: [2][256][8]  FP16 =  8 KB SRAM (1024 half4s)
// V=16 codebook: [2][256][16] FP16 = 16 KB SRAM (2048 half4s)
// codes layout:  Row-Major [out_f][n_chunks] of ushort (low byte = cb0 idx, high byte = cb1 idx)
struct DirectCBParams { uint out_f; uint n_chunks; uint epilogue; };

kernel void lut_direct_cb_v8(
    device const ushort* codes     [[buffer(0)]],
    device const half4*  codebooks [[buffer(1)]], // 1024 half4s = 8 KB
    device const float4* x4        [[buffer(2)]], // in_f / 4
    device const half4*  inv_x4    [[buffer(3)]], // in_f / 4
    device const half*   alpha_out [[buffer(4)]],
    device float*        out       [[buffer(5)]],
    constant DirectCBParams& p     [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],   // 0..255 (8 SIMDgroups)
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half4 tg_cb[1024]; // [cb0: 0..511][cb1: 512..1023], 2 half4s per entry
    tg_cb[tid]       = codebooks[tid];
    tg_cb[tid + 256] = codebooks[tid + 256];
    tg_cb[tid + 512] = codebooks[tid + 512];
    tg_cb[tid + 768] = codebooks[tid + 768];
    threadgroup_barrier(mem_flags::mem_threadgroup); // ONLY barrier in the entire kernel!

    uint r0 = tgid * 16 + sg_id * 2;
    uint r1 = r0 + 1;
    bool v0 = r0 < p.out_f, v1 = r1 < p.out_f;
    device const ushort* row0 = codes + uint64_t(r0) * p.n_chunks;
    device const ushort* row1 = codes + uint64_t(r1) * p.n_chunks;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lane; c < p.n_chunks; c += 32) {
        float4 xs0 = x4[c * 2 + 0] * float4(inv_x4[c * 2 + 0]);
        float4 xs1 = x4[c * 2 + 1] * float4(inv_x4[c * 2 + 1]);
        if (v0) {
            ushort pk = row0[c];
            uint i0 = (pk & 0xFFu) * 2u;
            uint i1 = 512u + ((pk >> 8) & 0xFFu) * 2u;
            acc0 += dot(float4(tg_cb[i0])     + float4(tg_cb[i1]),     xs0)
                  + dot(float4(tg_cb[i0 + 1]) + float4(tg_cb[i1 + 1]), xs1);
        }
        if (v1) {
            ushort pk = row1[c];
            uint i0 = (pk & 0xFFu) * 2u;
            uint i1 = 512u + ((pk >> 8) & 0xFFu) * 2u;
            acc1 += dot(float4(tg_cb[i0])     + float4(tg_cb[i1]),     xs0)
                  + dot(float4(tg_cb[i0 + 1]) + float4(tg_cb[i1 + 1]), xs1);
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

kernel void lut_direct_cb_v16(
    device const ushort* codes     [[buffer(0)]],
    device const half4*  codebooks [[buffer(1)]], // 2048 half4s = 16 KB
    device const float4* x4        [[buffer(2)]],
    device const half4*  inv_x4    [[buffer(3)]],
    device const half*   alpha_out [[buffer(4)]],
    device float*        out       [[buffer(5)]],
    constant DirectCBParams& p     [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half4 tg_cb[2048]; // [cb0: 0..1023][cb1: 1024..2047], 4 half4s per entry
    #pragma unroll
    for (uint i = 0; i < 8; ++i) tg_cb[i * 256 + tid] = codebooks[i * 256 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = tgid * 16 + sg_id * 2;
    uint r1 = r0 + 1;
    bool v0 = r0 < p.out_f, v1 = r1 < p.out_f;
    device const ushort* row0 = codes + uint64_t(r0) * p.n_chunks;
    device const ushort* row1 = codes + uint64_t(r1) * p.n_chunks;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lane; c < p.n_chunks; c += 32) {
        float4 xs0 = x4[c * 4 + 0] * float4(inv_x4[c * 4 + 0]);
        float4 xs1 = x4[c * 4 + 1] * float4(inv_x4[c * 4 + 1]);
        float4 xs2 = x4[c * 4 + 2] * float4(inv_x4[c * 4 + 2]);
        float4 xs3 = x4[c * 4 + 3] * float4(inv_x4[c * 4 + 3]);
        if (v0) {
            ushort pk = row0[c];
            uint i0 = (pk & 0xFFu) * 4u;
            uint i1 = 1024u + ((pk >> 8) & 0xFFu) * 4u;
            acc0 += dot(float4(tg_cb[i0])     + float4(tg_cb[i1]),     xs0)
                  + dot(float4(tg_cb[i0 + 1]) + float4(tg_cb[i1 + 1]), xs1)
                  + dot(float4(tg_cb[i0 + 2]) + float4(tg_cb[i1 + 2]), xs2)
                  + dot(float4(tg_cb[i0 + 3]) + float4(tg_cb[i1 + 3]), xs3);
        }
        if (v1) {
            ushort pk = row1[c];
            uint i0 = (pk & 0xFFu) * 4u;
            uint i1 = 1024u + ((pk >> 8) & 0xFFu) * 4u;
            acc1 += dot(float4(tg_cb[i0])     + float4(tg_cb[i1]),     xs0)
                  + dot(float4(tg_cb[i0 + 1]) + float4(tg_cb[i1 + 1]), xs1)
                  + dot(float4(tg_cb[i0 + 2]) + float4(tg_cb[i1 + 2]), xs2)
                  + dot(float4(tg_cb[i0 + 3]) + float4(tg_cb[i1 + 3]), xs3);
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

struct DirectCBParams { var outF: UInt32; var nChunks: UInt32; var epilogue: UInt32 }

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
let pV8 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_direct_cb_v8")!)
let pV16 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_direct_cb_v16")!)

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

func verifyParity(vDim: Int, outF: Int, inF: Int) {
    let nc = inF / vDim
    let cB = mkBuf(outF * nc * 2), cbB = mkBuf(2 * 256 * vDim * 2)
    let xB = mkBuf(inF * 4), ixB = mkBuf(inF * 2), aoB = mkBuf(outF * 2), yB = mkBuf(outF * 4)
    fillRand(cB, seed: 11); fillF16(cbB, seed: 22, sc: 0.2); fillF32(xB, seed: 33)
    fillF16(ixB, seed: 44, sc: 1.0); fillF16(aoB, seed: 55, sc: 1.0)

    let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    var dp = DirectCBParams(outF: UInt32(outF), nChunks: UInt32(nc), epilogue: 0)
    enc.setComputePipelineState(vDim == 8 ? pV8 : pV16)
    enc.setBuffer(cB, offset: 0, index: 0); enc.setBuffer(cbB, offset: 0, index: 1)
    enc.setBuffer(xB, offset: 0, index: 2); enc.setBuffer(ixB, offset: 0, index: 3)
    enc.setBuffer(aoB, offset: 0, index: 4); enc.setBuffer(yB, offset: 0, index: 5)
    enc.setBytes(&dp, length: MemoryLayout<DirectCBParams>.stride, index: 6)
    enc.dispatchThreadgroups(MTLSize(width: (outF + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

    let pkP = cB.contents().assumingMemoryBound(to: UInt16.self)
    let cP = cbB.contents().assumingMemoryBound(to: Float16.self)
    let xP = xB.contents().assumingMemoryBound(to: Float.self)
    let ixP = ixB.contents().assumingMemoryBound(to: Float16.self)
    let aoP = aoB.contents().assumingMemoryBound(to: Float16.self)
    let yP = yB.contents().assumingMemoryBound(to: Float.self)

    var dot = 0.0, nG = 0.0, nR = 0.0, maxE: Float = 0
    for r in 0..<outF {
        var acc: Float = 0
        for c in 0..<nc {
            let pk = pkP[r * nc + c], i0 = Int(pk & 0xFF), i1 = Int((pk >> 8) & 0xFF)
            for j in 0..<vDim {
                let xv = xP[c * vDim + j] * Float(ixP[c * vDim + j])
                let wv = Float(cP[i0 * vDim + j]) + Float(cP[(256 + i1) * vDim + j])
                acc += xv * wv
            }
        }
        let ref = acc * Float(aoP[r]), gpu = yP[r]
        dot += Double(gpu) * Double(ref); nG += Double(gpu) * Double(gpu); nR += Double(ref) * Double(ref)
        maxE = max(maxE, abs(gpu - ref))
    }
    let cos = dot / (sqrt(nG) * sqrt(nR))
    print(String(format: "Parity Direct-CB V=%2d (%dx%d): Cosine %.7f | MaxErr %.6f | %@", vDim, outF, inF, cos, maxE, cos > 0.999999 ? "PASS" : "FAIL"))
}

struct Proj { let o: Int; let i: Int; let v: Int; let ep: UInt32; let codes: MTLBuffer; let cb: MTLBuffer; let ix: MTLBuffer; let ao: MTLBuffer; let x: MTLBuffer; let y: MTLBuffer }

func benchBlock(name: String, nL: Int, d: Int, kv: Int, inter: Int, vDim: Int) {
    let shapes: [(Int, Int, UInt32)] = [(d,d,0),(kv,d,0),(kv,d,0),(d,d,1),(inter,d,2),(inter,d,3),(d,inter,1)]
    let xBuf = mkBuf(d * 4), qBuf = mkBuf(d * 4), kBuf = mkBuf(kv * 4), vBuf = mkBuf(kv * 4), ffBuf = mkBuf(inter * 4)
    fillF32(xBuf, seed: 1); fillF32(ffBuf, seed: 2)
    let io: [(MTLBuffer, MTLBuffer)] = [(xBuf,qBuf),(xBuf,kBuf),(xBuf,vBuf),(qBuf,xBuf),(xBuf,ffBuf),(xBuf,ffBuf),(ffBuf,xBuf)]

    var projs = [Proj](); var totP = 0; var totB = 0
    for (idx, sh) in shapes.enumerated() {
        let (o, i, ep) = sh; let nc = i / vDim
        let cB = mkBuf(o * nc * 2); fillRand(cB, seed: UInt64(10 + idx))
        let cbB = mkBuf(2 * 256 * vDim * 2); fillF16(cbB, seed: UInt64(20 + idx), sc: 0.01)
        let ixB = mkBuf(i * 2); fillF16(ixB, seed: UInt64(30 + idx), sc: 1.0)
        let aoB = mkBuf(o * 2); fillF16(aoB, seed: UInt64(40 + idx), sc: 0.05)
        totP += o * i; totB += cB.length + cbB.length + ixB.length + aoB.length
        projs.append(Proj(o: o, i: i, v: vDim, ep: ep, codes: cB, cb: cbB, ix: ixB, ao: aoB, x: io[idx].0, y: io[idx].1))
    }

    let pipe = (vDim == 8) ? pV8 : pV16
    func runStep() -> Double {
        let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipe)
        for pr in projs {
            var dp = DirectCBParams(outF: UInt32(pr.o), nChunks: UInt32(pr.i / pr.v), epilogue: pr.ep)
            enc.setBuffer(pr.codes, offset: 0, index: 0); enc.setBuffer(pr.cb, offset: 0, index: 1)
            enc.setBuffer(pr.x, offset: 0, index: 2); enc.setBuffer(pr.ix, offset: 0, index: 3)
            enc.setBuffer(pr.ao, offset: 0, index: 4); enc.setBuffer(pr.y, offset: 0, index: 5)
            enc.setBytes(&dp, length: MemoryLayout<DirectCBParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (pr.o + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    }

    // Ramp GPU clocks cleanly (>60 ms warmup)
    var wMs = 0.0; while wMs < 80.0 { wMs += runStep() }
    var tFull = 0.0; let iters = 40
    for _ in 0..<iters { tFull += runStep() }
    tFull /= Double(iters)
    let bw = Double(totB) / (tFull * 1e6)
    let totGB = Double(totB * nL) / 1e9
    print(String(format: "[%@] %2dL (%4.1fB): %5.2f ms/blk | %5.1f GB/s | %5.2f GB RAM | %6.1f tok/s (7 dispatches/blk!)",
                 name, nL, Double(totP * nL)/1e9, tFull, bw, totGB, 1000.0 / (tFull * Double(nL))))
}

print("================================================================================================")
print("Flash3b-LUT v5 (Single-Pass Codebook-in-SRAM — 1 Barrier, 0 Pass-1, 0 Split-K) | GPU: \(dev.name)")
print("================================================================================================")
verifyParity(vDim: 8,  outF: 512, inF: 512)
verifyParity(vDim: 16, outF: 512, inF: 512)
benchBlock(name: "Qwen2.5-1.5B @ 2.0 b/w", nL: 28, d: 1536, kv: 256,  inter:  8960, vDim:  8)
benchBlock(name: "Qwen2.5-32B  @ 2.0 b/w", nL: 64, d: 5120, kv: 1024, inter: 27648, vDim:  8)
benchBlock(name: "Llama-3-70B  @ 1.0 b/w", nL: 80, d: 8192, kv: 1024, inter: 28672, vDim: 16)
