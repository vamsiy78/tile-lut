import Foundation
import Metal

let metalSrc = #"""
#include <metal_stdlib>
using namespace metal;

// Pass 1: Build compact 4x16 FP16 LUT (only 64 halfs = 128 B per chunk — 8x smaller than 2x256!)
struct LUTBuild4x16Params { uint in_f; uint n_chunks; uint v_dim; };
kernel void lut_build_4x16(
    device const float* x         [[buffer(0)]],
    device const half*  inv_x     [[buffer(1)]],
    device const half*  codebooks [[buffer(2)]], // [4][16][v_dim]
    device half*        lut       [[buffer(3)]], // [n_chunks][64]
    constant LUTBuild4x16Params& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],  // chunk index
    uint tid  [[thread_index_in_threadgroup]]    // 0..63 (cb = tid>>4, ent = tid&15)
) {
    threadgroup float xs[16];
    if (tid < p.v_dim) {
        uint idx = tgid * p.v_dim + tid;
        xs[tid] = x[idx] * float(inv_x[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const half* cent = codebooks + tid * p.v_dim;
    float dot = 0.0f;
    if (p.v_dim == 8) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) dot += xs[i] * float(cent[i]);
    } else {
        #pragma unroll
        for (uint i = 0; i < 16; ++i) dot += xs[i] * float(cent[i]);
    }
    lut[tgid * 64 + tid] = half(dot);
}

// Pass 2: ZERO-SRAM, ZERO-BARRIER, ZERO-MULTIPLY simd_shuffle MatVec
// 2 SIMDgroups (64 threads) x 4 rows/lane = 256 rows/TG (divides every Qwen/Llama dim cleanly!)
struct LUTShuffleParams { uint out_f; uint n_c4; uint split_k; uint epilogue; };
kernel void lut_matvec_4x16_shuffle(
    device const uint2* codes4    [[buffer(0)]], // [n_c4][out_f]
    device const half*  lut       [[buffer(1)]], // [n_c4 * 4][64]
    device const half*  alpha_out [[buffer(2)]],
    device float*       out_or_p  [[buffer(3)]],
    constant LUTShuffleParams& p  [[buffer(4)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint r_base = (tgid.x * 2 + sg_id) * 128 + lane;
    uint s = tgid.y;
    uint g_chunk = (p.n_c4 + p.split_k - 1) / p.split_k;
    uint g_start = s * g_chunk;
    uint g_end = min(g_start + g_chunk, p.n_c4);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    bool v0 = (r_base +  0) < p.out_f;
    bool v1 = (r_base + 32) < p.out_f;
    bool v2 = (r_base + 64) < p.out_f;
    bool v3 = (r_base + 96) < p.out_f;

    for (uint g = g_start; g < g_end; ++g) {
        // 4 coalesced 256-byte bursts across 32 lanes
        device const uint2* rp = codes4 + uint64_t(g) * p.out_f + r_base;
        uint2 pk0 = v0 ? rp[ 0] : uint2(0);
        uint2 pk1 = v1 ? rp[32] : uint2(0);
        uint2 pk2 = v2 ? rp[64] : uint2(0);
        uint2 pk3 = v3 ? rp[96] : uint2(0);

        device const half* lb = lut + (g * 4) * 64;
        // 4 chunks: each chunk loads 2 halfs/lane into registers & does pure 1-cycle simd_shuffle!
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            float l01 = float(lb[k * 64 + lane]);
            float l23 = float(lb[k * 64 + 32 + lane]);
            uint shift = (k & 1u) * 16u;
            uint h0 = ((k < 2) ? pk0.x : pk0.y) >> shift;
            uint h1 = ((k < 2) ? pk1.x : pk1.y) >> shift;
            uint h2 = ((k < 2) ? pk2.x : pk2.y) >> shift;
            uint h3 = ((k < 2) ? pk3.x : pk3.y) >> shift;

            acc0 += (simd_shuffle(l01, ushort(h0 & 15u)) + simd_shuffle(l01, ushort(16u + ((h0 >> 4) & 15u))))
                  + (simd_shuffle(l23, ushort((h0 >> 8) & 15u)) + simd_shuffle(l23, ushort(16u + ((h0 >> 12) & 15u))));
            acc1 += (simd_shuffle(l01, ushort(h1 & 15u)) + simd_shuffle(l01, ushort(16u + ((h1 >> 4) & 15u))))
                  + (simd_shuffle(l23, ushort((h1 >> 8) & 15u)) + simd_shuffle(l23, ushort(16u + ((h1 >> 12) & 15u))));
            acc2 += (simd_shuffle(l01, ushort(h2 & 15u)) + simd_shuffle(l01, ushort(16u + ((h2 >> 4) & 15u))))
                  + (simd_shuffle(l23, ushort((h2 >> 8) & 15u)) + simd_shuffle(l23, ushort(16u + ((h2 >> 12) & 15u))));
            acc3 += (simd_shuffle(l01, ushort(h3 & 15u)) + simd_shuffle(l01, ushort(16u + ((h3 >> 4) & 15u))))
                  + (simd_shuffle(l23, ushort((h3 >> 8) & 15u)) + simd_shuffle(l23, ushort(16u + ((h3 >> 12) & 15u))));
        }
    }

    float vals[4] = {acc0, acc1, acc2, acc3};
    bool  mask[4] = {v0, v1, v2, v3};
    if (p.split_k == 1) {
        #pragma unroll
        for (uint m = 0; m < 4; ++m) {
            if (mask[m]) {
                uint r = r_base + m * 32;
                float y = vals[m] * float(alpha_out[r]);
                if (p.epilogue == 1)      out_or_p[r] += y;
                else if (p.epilogue == 2) out_or_p[r] = y / (1.0f + exp(-y));
                else if (p.epilogue == 3) out_or_p[r] *= y;
                else                      out_or_p[r] = y;
            }
        }
    } else {
        uint p_off = s * p.out_f;
        #pragma unroll
        for (uint m = 0; m < 4; ++m) {
            if (mask[m]) out_or_p[p_off + r_base + m * 32] = vals[m];
        }
    }
}

kernel void lut_reduce_epilogue(
    device const float* partials  [[buffer(0)]],
    device const half*  alpha_out [[buffer(1)]],
    device float*       out       [[buffer(2)]],
    constant LUTShuffleParams& p  [[buffer(3)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= p.out_f) return;
    float sum = 0.0f;
    for (uint s = 0; s < p.split_k; ++s) sum += partials[s * p.out_f + r];
    float y = sum * float(alpha_out[r]);
    if (p.epilogue == 1)      out[r] += y;
    else if (p.epilogue == 2) out[r] = y / (1.0f + exp(-y));
    else if (p.epilogue == 3) out[r] *= y;
    else                      out[r] = y;
}
"""#

struct LUTBuild4x16Params { var inF: UInt32; var nChunks: UInt32; var vDim: UInt32 }
struct LUTShuffleParams { var outF: UInt32; var nC4: UInt32; var splitK: UInt32; var epilogue: UInt32 }

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
let pBuild = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_build_4x16")!)
let pShuf = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_matvec_4x16_shuffle")!)
let pRed = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_reduce_epilogue")!)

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
    let nc = inF / vDim, nc4 = nc / 4
    let xB = mkBuf(inF * 4), ixB = mkBuf(inF * 2), cbB = mkBuf(4 * 16 * vDim * 2)
    let cB = mkBuf(nc4 * outF * 8), lutB = mkBuf(nc * 64 * 2), aoB = mkBuf(outF * 2), yB = mkBuf(outF * 4)
    fillF32(xB, seed: 11); fillF16(ixB, seed: 22, sc: 1.0); fillF16(cbB, seed: 33, sc: 0.2)
    fillRand(cB, seed: 44); fillF16(aoB, seed: 55, sc: 1.0)

    let cb = queue.makeCommandBuffer()!; let enc = cb.makeComputeCommandEncoder()!
    var bp = LUTBuild4x16Params(inF: UInt32(inF), nChunks: UInt32(nc), vDim: UInt32(vDim))
    enc.setComputePipelineState(pBuild)
    enc.setBuffer(xB, offset: 0, index: 0); enc.setBuffer(ixB, offset: 0, index: 1)
    enc.setBuffer(cbB, offset: 0, index: 2); enc.setBuffer(lutB, offset: 0, index: 3)
    enc.setBytes(&bp, length: MemoryLayout<LUTBuild4x16Params>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: nc, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

    var sp = LUTShuffleParams(outF: UInt32(outF), nC4: UInt32(nc4), splitK: 1, epilogue: 0)
    enc.setComputePipelineState(pShuf)
    enc.setBuffer(cB, offset: 0, index: 0); enc.setBuffer(lutB, offset: 0, index: 1)
    enc.setBuffer(aoB, offset: 0, index: 2); enc.setBuffer(yB, offset: 0, index: 3)
    enc.setBytes(&sp, length: MemoryLayout<LUTShuffleParams>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: (outF + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

    let xP = xB.contents().assumingMemoryBound(to: Float.self)
    let ixP = ixB.contents().assumingMemoryBound(to: Float16.self)
    let cP = cbB.contents().assumingMemoryBound(to: Float16.self)
    let pkP = cB.contents().assumingMemoryBound(to: UInt32.self)
    let aoP = aoB.contents().assumingMemoryBound(to: Float16.self)
    let yP = yB.contents().assumingMemoryBound(to: Float.self)

    var dot = 0.0, nG = 0.0, nR = 0.0, maxE: Float = 0
    for r in 0..<outF {
        var acc: Float = 0
        for g in 0..<nc4 {
            let w0 = pkP[(g * outF + r) * 2 + 0], w1 = pkP[(g * outF + r) * 2 + 1]
            let h16s: [UInt32] = [w0 & 0xFFFF, w0 >> 16, w1 & 0xFFFF, w1 >> 16]
            for k in 0..<4 {
                let c = g * 4 + k, h = h16s[k]
                let idx = [Int(h & 15), Int((h >> 4) & 15), Int((h >> 8) & 15), Int((h >> 12) & 15)]
                for j in 0..<vDim {
                    let xv = xP[c * vDim + j] * Float(ixP[c * vDim + j])
                    var wv: Float = 0
                    for b in 0..<4 { wv += Float(cP[(b * 16 + idx[b]) * vDim + j]) }
                    acc += xv * wv
                }
            }
        }
        let ref = acc * Float(aoP[r]), gpu = yP[r]
        dot += Double(gpu) * Double(ref); nG += Double(gpu) * Double(gpu); nR += Double(ref) * Double(ref)
        maxE = max(maxE, abs(gpu - ref))
    }
    let cos = dot / (sqrt(nG) * sqrt(nR))
    print(String(format: "Parity 4x16 V=%2d (%dx%d): Cosine %.7f | MaxErr %.6f | %@", vDim, outF, inF, cos, maxE, cos > 0.99999 ? "PASS" : "FAIL"))
}

struct Proj { let o: Int; let i: Int; let v: Int; let ep: UInt32; let codes: MTLBuffer; let cb: MTLBuffer; let ix: MTLBuffer; let ao: MTLBuffer; let x: MTLBuffer; let y: MTLBuffer }

func benchBlock(name: String, nL: Int, d: Int, kv: Int, inter: Int, vDim: Int) {
    let shapes: [(Int, Int, UInt32)] = [(d,d,0),(kv,d,0),(kv,d,0),(d,d,1),(inter,d,2),(inter,d,3),(d,inter,1)]
    let xBuf = mkBuf(d * 4), qBuf = mkBuf(d * 4), kBuf = mkBuf(kv * 4), vBuf = mkBuf(kv * 4), ffBuf = mkBuf(inter * 4)
    let lutScratch = mkBuf((max(d, inter) / vDim) * 64 * 2)
    let partials = mkBuf(8 * max(d, inter) * 4)
    fillF32(xBuf, seed: 1); fillF32(ffBuf, seed: 2)
    let io: [(MTLBuffer, MTLBuffer)] = [(xBuf,qBuf),(xBuf,kBuf),(xBuf,vBuf),(qBuf,xBuf),(xBuf,ffBuf),(xBuf,ffBuf),(ffBuf,xBuf)]

    var projs = [Proj](); var totP = 0; var totB = 0
    for (idx, sh) in shapes.enumerated() {
        let (o, i, ep) = sh; let nc = i / vDim
        let cB = mkBuf((nc / 4) * o * 8); fillRand(cB, seed: UInt64(10 + idx))
        let cbB = mkBuf(4 * 16 * vDim * 2); fillF16(cbB, seed: UInt64(20 + idx), sc: 0.01)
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
                var bp = LUTBuild4x16Params(inF: UInt32(pr.i), nChunks: UInt32(nc), vDim: UInt32(pr.v))
                enc.setComputePipelineState(pBuild)
                enc.setBuffer(pr.x, offset: 0, index: 0); enc.setBuffer(pr.ix, offset: 0, index: 1)
                enc.setBuffer(pr.cb, offset: 0, index: 2); enc.setBuffer(lutScratch, offset: 0, index: 3)
                enc.setBytes(&bp, length: MemoryLayout<LUTBuild4x16Params>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: nc, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            if mode == 0 || mode == 2 {
                let nTG = (pr.o + 255) / 256
                let sk = (nTG >= 20) ? 1 : max(1, min(8, min(nc4 / 2, (20 + nTG - 1) / nTG)))
                var sp = LUTShuffleParams(outF: UInt32(pr.o), nC4: UInt32(nc4), splitK: UInt32(sk), epilogue: pr.ep)
                enc.setComputePipelineState(pShuf)
                enc.setBuffer(pr.codes, offset: 0, index: 0); enc.setBuffer(lutScratch, offset: 0, index: 1)
                enc.setBuffer(pr.ao, offset: 0, index: 2); enc.setBuffer(sk == 1 ? pr.y : partials, offset: 0, index: 3)
                enc.setBytes(&sp, length: MemoryLayout<LUTShuffleParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: nTG, height: sk, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                if sk > 1 {
                    enc.setComputePipelineState(pRed)
                    enc.setBuffer(partials, offset: 0, index: 0); enc.setBuffer(pr.ao, offset: 0, index: 1)
                    enc.setBuffer(pr.y, offset: 0, index: 2); enc.setBytes(&sp, length: MemoryLayout<LUTShuffleParams>.stride, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: (pr.o + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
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
print("Flash3b-LUT v4 (4x16 Register simd_shuffle — 0 B SRAM, 0 Barriers, 0 Mults) | GPU: \(dev.name)")
print("================================================================================================")
verifyParity(vDim: 8,  outF: 512, inF: 512)
verifyParity(vDim: 16, outF: 512, inF: 512)
benchBlock(name: "Qwen2.5-1.5B @ 2.0 b/w", nL: 28, d: 1536, kv: 256,  inter:  8960, vDim:  8)
benchBlock(name: "Qwen2.5-32B  @ 2.0 b/w", nL: 64, d: 5120, kv: 1024, inter: 27648, vDim:  8)
benchBlock(name: "Llama-3-70B  @ 1.0 b/w", nL: 80, d: 8192, kv: 1024, inter: 28672, vDim: 16)
