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

// v2: 128 threads x 8 rows = 1,024 rows/TG, TILE_C = 4 chunks (4 KB SRAM -> max TG occupancy, 4x less LUT traffic) + Split-K
struct LUTMatVecParams { uint out_f; uint n_c4; uint split_k; uint epilogue; };

kernel void lut_matvec_r8_sk(
    device const uint2* codes4    [[buffer(0)]], // [n_c4][out_f]
    device const half*  lut       [[buffer(1)]], // [n_c4 * 4][512]
    device const half*  alpha_out [[buffer(2)]],
    device float*       out_or_p  [[buffer(3)]], // out if split_k==1, else partials[split_k][out_f]
    constant LUTMatVecParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = row block (1024 rows), y = split_k slice
    uint  tid  [[thread_index_in_threadgroup]]   // 0..127
) {
    threadgroup half tg_lut[4][512];             // Only 4 KB SRAM!
    uint r_base = tgid.x * 1024 + tid;
    uint s = tgid.y;
    uint g_chunk = (p.n_c4 + p.split_k - 1) / p.split_k;
    uint g_start = s * g_chunk;
    uint g_end = min(g_start + g_chunk, p.n_c4);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool  val[8];
    #pragma unroll
    for (uint m = 0; m < 8; ++m) val[m] = (r_base + m * 128) < p.out_f;

    for (uint g = g_start; g < g_end; ++g) {
        device const half4* src4 = (device const half4*)(lut + g * 2048);
        threadgroup half4*  dst4 = (threadgroup half4*)(&tg_lut[0][0]);
        dst4[tid]       = src4[tid];
        dst4[tid + 128] = src4[tid + 128];
        dst4[tid + 256] = src4[tid + 256];
        dst4[tid + 384] = src4[tid + 384];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const uint2* row_ptr = codes4 + uint64_t(g) * p.out_f + r_base;
        #pragma unroll
        for (uint m = 0; m < 8; ++m) {
            if (val[m]) {
                uint2 pk = row_ptr[m * 128];
                float s0 = float(tg_lut[0][ pk.x        & 0xFFu]) + float(tg_lut[0][256 + ((pk.x >>  8) & 0xFFu)]);
                float s1 = float(tg_lut[1][(pk.x >> 16) & 0xFFu]) + float(tg_lut[1][256 + ((pk.x >> 24) & 0xFFu)]);
                float s2 = float(tg_lut[2][ pk.y        & 0xFFu]) + float(tg_lut[2][256 + ((pk.y >>  8) & 0xFFu)]);
                float s3 = float(tg_lut[3][(pk.y >> 16) & 0xFFu]) + float(tg_lut[3][256 + ((pk.y >> 24) & 0xFFu)]);
                acc[m] += (s0 + s1) + (s2 + s3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.split_k == 1) {
        #pragma unroll
        for (uint m = 0; m < 8; ++m) {
            uint r = r_base + m * 128;
            if (r < p.out_f) {
                float y = acc[m] * float(alpha_out[r]);
                if (p.epilogue == 1)      out_or_p[r] += y;
                else if (p.epilogue == 2) out_or_p[r] = y / (1.0f + exp(-y));
                else if (p.epilogue == 3) out_or_p[r] *= y;
                else                      out_or_p[r] = y;
            }
        }
    } else {
        uint p_off = s * p.out_f;
        #pragma unroll
        for (uint m = 0; m < 8; ++m) {
            uint r = r_base + m * 128;
            if (r < p.out_f) out_or_p[p_off + r] = acc[m];
        }
    }
}

kernel void lut_reduce_epilogue(
    device const float* partials  [[buffer(0)]],
    device const half*  alpha_out [[buffer(1)]],
    device float*       out       [[buffer(2)]],
    constant LUTMatVecParams& p   [[buffer(3)]],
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

struct LUTBuildParams { var inF: UInt32; var nChunks: UInt32; var vDim: UInt32 }
struct LUTMatVecParams { var outF: UInt32; var nC4: UInt32; var splitK: UInt32; var epilogue: UInt32 }

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
let pBuild = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_build_2cb")!)
let pMatVec = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_matvec_r8_sk")!)
let pReduce = try dev.makeComputePipelineState(function: lib.makeFunction(name: "lut_reduce_epilogue")!)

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

func chooseSK(outF: Int, nC4: Int) -> Int {
    let nTG = (outF + 1023) / 1024
    if nTG >= 20 { return 1 }
    return max(1, min(8, min(nC4 / 2, (20 + nTG - 1) / nTG)))
}

struct Proj { let o: Int; let i: Int; let v: Int; let ep: UInt32; let codes: MTLBuffer; let cb: MTLBuffer; let ix: MTLBuffer; let ao: MTLBuffer; let x: MTLBuffer; let y: MTLBuffer }

func benchBlock(name: String, nL: Int, d: Int, kv: Int, inter: Int, vDim: Int) {
    let shapes: [(Int, Int, UInt32)] = [(d,d,0),(kv,d,0),(kv,d,0),(d,d,1),(inter,d,2),(inter,d,3),(d,inter,1)]
    let xBuf = mkBuf(d * 4), qBuf = mkBuf(d * 4), kBuf = mkBuf(kv * 4), vBuf = mkBuf(kv * 4), ffBuf = mkBuf(inter * 4)
    let lutScratch = mkBuf((max(d, inter) / vDim) * 512 * 2)
    let partials = mkBuf(8 * max(d, inter) * 4)
    fillF32(xBuf, seed: 1); fillF32(ffBuf, seed: 2)
    let io: [(MTLBuffer, MTLBuffer)] = [(xBuf,qBuf),(xBuf,kBuf),(xBuf,vBuf),(qBuf,xBuf),(xBuf,ffBuf),(xBuf,ffBuf),(ffBuf,xBuf)]

    var projs = [Proj](); var totP = 0; var totB = 0
    for (idx, sh) in shapes.enumerated() {
        let (o, i, ep) = sh; let nc = i / vDim
        let cB = mkBuf((nc / 4) * o * 8); fillRand(cB, seed: UInt64(10 + idx))
        let cbB = mkBuf(2 * 256 * vDim * 2); fillF16(cbB, seed: UInt64(20 + idx), sc: 0.01)
        let ixB = mkBuf(i * 2); fillF16(ixB, seed: UInt64(30 + idx), sc: 1.0)
        let aoB = mkBuf(o * 2); fillF16(aoB, seed: UInt64(40 + idx), sc: 0.05)
        totP += o * i; totB += cB.length + cbB.length + ixB.length + aoB.length
        projs.append(Proj(o: o, i: i, v: vDim, ep: ep, codes: cB, cb: cbB, ix: ixB, ao: aoB, x: io[idx].0, y: io[idx].1))
    }

    func runStep(mode: Int) -> Double { // 0=full, 1=pass1 only, 2=pass2 only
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
                let sk = chooseSK(outF: pr.o, nC4: nc4)
                var mp = LUTMatVecParams(outF: UInt32(pr.o), nC4: UInt32(nc4), splitK: UInt32(sk), epilogue: pr.ep)
                enc.setComputePipelineState(pMatVec)
                enc.setBuffer(pr.codes, offset: 0, index: 0); enc.setBuffer(lutScratch, offset: 0, index: 1)
                enc.setBuffer(pr.ao, offset: 0, index: 2); enc.setBuffer(sk == 1 ? pr.y : partials, offset: 0, index: 3)
                enc.setBytes(&mp, length: MemoryLayout<LUTMatVecParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (pr.o + 1023) / 1024, height: sk, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                if sk > 1 {
                    enc.setComputePipelineState(pReduce)
                    enc.setBuffer(partials, offset: 0, index: 0); enc.setBuffer(pr.ao, offset: 0, index: 1)
                    enc.setBuffer(pr.y, offset: 0, index: 2); enc.setBytes(&mp, length: MemoryLayout<LUTMatVecParams>.stride, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: (pr.o + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
            }
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
    }

    for _ in 0..<10 { _ = runStep(mode: 0) }
    var tFull = 0.0, tP1 = 0.0, tP2 = 0.0
    for _ in 0..<30 { tFull += runStep(mode: 0) }
    for _ in 0..<20 { tP1 += runStep(mode: 1); tP2 += runStep(mode: 2) }
    tFull /= 30.0; tP1 /= 20.0; tP2 /= 20.0
    let bw = Double(totB) / (tFull * 1e6)
    let totGB = Double(totB * nL) / 1e9
    print(String(format: "[%@] %dL (%.1fB): %5.2f ms/blk (P1 %4.2f + P2 %4.2f) | %5.1f GB/s | %5.2f GB RAM | %5.1f tok/s",
                 name, nL, Double(totP * nL)/1e9, tFull, tP1, tP2, bw, totGB, 1000.0 / (tFull * Double(nL))))
}

print("============================================================================================")
print("Flash3b-LUT v2 (1024 rows/TG + 4 KB SRAM + Split-K) | GPU: \(dev.name)")
print("============================================================================================")
benchBlock(name: "Qwen2.5-32B @ 2.0 b/w", nL: 64, d: 5120, kv: 1024, inter: 27648, vDim: 8)
benchBlock(name: "Llama-3-70B @ 1.0 b/w", nL: 80, d: 8192, kv: 1024, inter: 28672, vDim: 16)
