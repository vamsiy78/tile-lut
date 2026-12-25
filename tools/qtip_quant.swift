import Foundation
import Metal

struct VitP {
    var rows: UInt32
    var K: UInt32
    var kBits: UInt32
    var c0: UInt32
    var blockB: UInt32
    var rowOff: UInt32
    var hasD: UInt32
    var pad0: UInt32
}

struct UpdP {
    var M: UInt32
    var K: UInt32
    var c0: UInt32
    var B: UInt32
}

let msl = """
#include <metal_stdlib>
using namespace metal;

struct VitP {
    uint rows; uint K; uint kBits; uint c0;
    uint blockB; uint rowOff; uint hasD; uint pad0;
};

struct UpdP {
    uint M; uint K; uint c0; uint B;
};

inline float2 qtip_3op_f2(uint s) {
    uint x = s * 0x9E3779B1u + 0x85EBCA6Bu;
    half2 h = as_type<half2>((x & 0x8FFF8FFFu) | 0x30003000u);
    return float2(h);
}

// ----------------------------------------------------------------------------
// 1. State-Carried Block Viterbi (L=12) for Column-Axis U-LDLQ (B=16..K)
//    Runs B/2 steps starting from stateVec[gRow], updates stateVec[gRow],
//    packs symbols into outW, and outputs exact error E_blk = W_orig - Q.
// ----------------------------------------------------------------------------
kernel void viterbi_block_l12(
    device const float* W_orig   [[buffer(0)]], // [totalRows, K] normalized
    device const float* W_tilde  [[buffer(1)]], // [totalRows, K] LDLQ-updated
    device const float* D_vec    [[buffer(2)]], // [K]
    device uint*        stateVec [[buffer(3)]], // [totalRows]
    device uchar*       back     [[buffer(4)]], // [batchRows, blockB/2, 4096]
    device uint*        outW     [[buffer(5)]], // [totalRows, (K/64)*kBits]
    device float*       E_blk    [[buffer(6)]], // [totalRows, blockB]
    constant VitP&      p        [[buffer(7)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]]
) {
    uint bRow = tgid;
    if (bRow >= p.rows) return;
    uint gRow = p.rowOff + bRow;
    uint tid = sg_id * 32u + lane;
    uint nSteps = p.blockB >> 1;
    uint k = p.kBits;
    uint nSym = 1u << k;
    uint startSt = stateVec[gRow];

    float2 cb[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) cb[i] = qtip_3op_f2(tid + i * 256u);

    threadgroup float dp[4096];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint s = tid + i * 256u;
        dp[s] = (s == startSt) ? 0.0f : 1e20f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* rowTil = W_tilde + uint64_t(gRow) * p.K + p.c0;
    device uchar* rowBack = back + uint64_t(bRow) * nSteps * 4096u;

    for (uint t = 0u; t < nSteps; ++t) {
        float w0 = rowTil[t * 2u];
        float w1 = rowTil[t * 2u + 1u];
        float d0w = (p.hasD != 0u) ? D_vec[p.c0 + t * 2u]      : 1.0f;
        float d1w = (p.hasD != 0u) ? D_vec[p.c0 + t * 2u + 1u] : 1.0f;

        float nxt[16];
        device uchar* bk_t = rowBack + uint64_t(t) * 4096u;
        for (uint i = 0u; i < 16u; ++i) {
            uint s = tid + i * 256u;
            uint pBase = (s << k) & 0xFFFu;
            float bestC = dp[pBase];
            uint  bestA = 0u;
            for (uint a = 1u; a < nSym; ++a) {
                float c = dp[pBase | a];
                if (c < bestC) { bestC = c; bestA = a; }
            }
            float e0 = cb[i].x - w0;
            float e1 = cb[i].y - w1;
            nxt[i] = bestC + d0w * e0 * e0 + d1w * e1 * e1;
            bk_t[s] = uchar(bestA);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) dp[tid + i * 256u] = nxt[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float redV[8];
    threadgroup uint  redI[8];
    float myV = 1e30f; uint myI = 0u;
    for (uint i = 0u; i < 16u; ++i) {
        uint s = tid + i * 256u;
        float v = dp[s];
        if (v < myV) { myV = v; myI = s; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(myV, off);
        uint  oi = simd_shuffle_xor(myI, off);
        if (ov < myV) { myV = ov; myI = oi; }
    }
    if (lane == 0u) { redV[sg_id] = myV; redI[sg_id] = myI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bestV = redV[0]; uint cur = redI[0];
        for (uint g = 1u; g < 8u; ++g) {
            if (redV[g] < bestV) { bestV = redV[g]; cur = redI[g]; }
        }
        stateVec[gRow] = cur;
        uint wordsPerRow = (p.K >> 6) * k;
        device uint* dst = outW + uint64_t(gRow) * wordsPerRow;
        device const float* rowOrig = W_orig + uint64_t(gRow) * p.K + p.c0;
        device float* rowErr = E_blk + uint64_t(gRow) * p.blockB;

        uint shiftTop = 12u - k;
        uint stepOff = p.c0 >> 1;
        for (int t = int(nSteps) - 1; t >= 0; --t) {
            float2 q = qtip_3op_f2(cur);
            rowErr[t * 2]     = rowOrig[t * 2]     - q.x;
            rowErr[t * 2 + 1] = rowOrig[t * 2 + 1] - q.y;

            uint sym = cur >> shiftTop;
            uint bitPos = (stepOff + uint(t)) * k;
            uint wi = bitPos >> 5;
            uint bi = bitPos & 31u;
            dst[wi] |= (sym << bi);
            if (bi + k > 32u) dst[wi + 1u] |= (sym >> (32u - bi));

            uint a = uint(rowBack[uint64_t(t) * 4096u + cur]);
            cur = ((cur << k) | a) & 0xFFFu;
        }
    }
}

// Column-axis LDLQ update: W_tilde[r, c] += sum_{b=0..B-1} E_blk[r, b] * U[(c0+b)*K + c]
kernel void ldlq_update_cols(
    device float*       W_tilde [[buffer(0)]],
    device const float* E_blk   [[buffer(1)]], // [M, B]
    device const float* U       [[buffer(2)]], // [K, K]
    constant UpdP&      p       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]      // (c - c1, r)
) {
    uint c = p.c0 + p.B + gid.x;
    uint r = gid.y;
    if (c >= p.K || r >= p.M) return;
    float s = 0.0f;
    device const float* er = E_blk + uint64_t(r) * p.B;
    for (uint b = 0u; b < p.B; ++b) {
        s = fma(er[b], U[uint64_t(p.c0 + b) * p.K + c], s);
    }
    W_tilde[uint64_t(r) * p.K + c] += s;
}

// ----------------------------------------------------------------------------
// 2. Full-Row Viterbi (L=12) for Row-Axis U-LDLQ on Neuron-Contiguous W_down^T
//    Computes per-row FP16 scale sc, quantizes full row of length K, and
//    outputs unnormalized error E_rows[bRow, K] = W_orig[gRow, :] - Q * sc.
// ----------------------------------------------------------------------------
kernel void viterbi_rows_unnorm_l12(
    device const float* W_orig  [[buffer(0)]], // [M, K] unnormalized W_rot
    device const float* W_tilde [[buffer(1)]], // [M, K] unnormalized LDLQ-updated
    device uchar*       back    [[buffer(2)]], // [B, K/2, 4096]
    device uint*        outW    [[buffer(3)]], // [M, (K/64)*kBits]
    device half*        rowSc   [[buffer(4)]], // [M]
    device float*       E_rows  [[buffer(5)]], // [B, K]
    constant VitP&      p       [[buffer(6)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint tgid  [[threadgroup_position_in_grid]]
) {
    uint bRow = tgid;
    if (bRow >= p.rows) return;
    uint gRow = p.rowOff + bRow;
    uint tid = sg_id * 32u + lane;
    uint nSteps = p.K >> 1;
    uint k = p.kBits;
    uint nSym = 1u << k;

    device const float* rowTil = W_tilde + uint64_t(gRow) * p.K;

    // Parallel RMS over row to compute FP16 scale sc
    threadgroup float rmsRed[8];
    float mySq = 0.0f;
    for (uint c = tid; c < p.K; c += 256u) { float v = rowTil[c]; mySq += v * v; }
    mySq += simd_shuffle_xor(mySq, 1u); mySq += simd_shuffle_xor(mySq, 2u);
    mySq += simd_shuffle_xor(mySq, 4u); mySq += simd_shuffle_xor(mySq, 8u); mySq += simd_shuffle_xor(mySq, 16u);
    if (lane == 0u) rmsRed[sg_id] = mySq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float scSh;
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) tot += rmsRed[g];
        half scH = half(sqrt(tot / float(p.K) + 1e-12f) / 0.87973f);
        if (float(scH) < 1e-6f) scH = half(1e-6f);
        rowSc[gRow] = scH;
        scSh = float(scH);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invSc = 1.0f / scSh;

    float2 cb[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) cb[i] = qtip_3op_f2(tid + i * 256u);

    threadgroup float dp[4096];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uint s = tid + i * 256u;
        dp[s] = (s == 0u) ? 0.0f : 1e20f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uchar* rowBack = back + uint64_t(bRow) * nSteps * 4096u;
    for (uint t = 0u; t < nSteps; ++t) {
        float w0 = rowTil[t * 2u] * invSc;
        float w1 = rowTil[t * 2u + 1u] * invSc;
        float nxt[16];
        device uchar* bk_t = rowBack + uint64_t(t) * 4096u;
        for (uint i = 0u; i < 16u; ++i) {
            uint s = tid + i * 256u;
            uint pBase = (s << k) & 0xFFFu;
            float bestC = dp[pBase];
            uint  bestA = 0u;
            for (uint a = 1u; a < nSym; ++a) {
                float c = dp[pBase | a];
                if (c < bestC) { bestC = c; bestA = a; }
            }
            float e0 = cb[i].x - w0;
            float e1 = cb[i].y - w1;
            nxt[i] = bestC + e0 * e0 + e1 * e1;
            bk_t[s] = uchar(bestA);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) dp[tid + i * 256u] = nxt[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float redV[8];
    threadgroup uint  redI[8];
    float myV = 1e30f; uint myI = 0u;
    for (uint i = 0u; i < 16u; ++i) {
        uint s = tid + i * 256u;
        float v = dp[s];
        if (v < myV) { myV = v; myI = s; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(myV, off);
        uint  oi = simd_shuffle_xor(myI, off);
        if (ov < myV) { myV = ov; myI = oi; }
    }
    if (lane == 0u) { redV[sg_id] = myV; redI[sg_id] = myI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bestV = redV[0]; uint cur = redI[0];
        for (uint g = 1u; g < 8u; ++g) {
            if (redV[g] < bestV) { bestV = redV[g]; cur = redI[g]; }
        }
        uint wordsPerRow = (p.K >> 6) * k;
        device uint* dst = outW + uint64_t(gRow) * wordsPerRow;
        for (uint wi = 0u; wi < wordsPerRow; ++wi) dst[wi] = 0u;

        device const float* rowOrig = W_orig + uint64_t(gRow) * p.K;
        device float* rowErr = E_rows + uint64_t(bRow) * p.K;
        float scF = scSh;
        uint shiftTop = 12u - k;
        for (int t = int(nSteps) - 1; t >= 0; --t) {
            float2 q = qtip_3op_f2(cur);
            rowErr[t * 2]     = rowOrig[t * 2]     - q.x * scF;
            rowErr[t * 2 + 1] = rowOrig[t * 2 + 1] - q.y * scF;

            uint sym = cur >> shiftTop;
            uint bitPos = uint(t) * k;
            uint wi = bitPos >> 5;
            uint bi = bitPos & 31u;
            dst[wi] |= (sym << bi);
            if (bi + k > 32u) dst[wi + 1u] |= (sym >> (32u - bi));

            uint a = uint(rowBack[uint64_t(t) * 4096u + cur]);
            cur = ((cur << k) | a) & 0xFFFu;
        }
    }
}

// Row-axis LDLQ update: W_tilde[j, c] += sum_{b=0..B-1} U_down[(j0+b)*M + j] * E_rows[b, c]
kernel void ldlq_update_rows(
    device float*       W_tilde [[buffer(0)]],
    device const float* E_rows  [[buffer(1)]], // [B, K]
    device const float* U       [[buffer(2)]], // [M, M]
    constant UpdP&      p       [[buffer(3)]], // M=inter, K=d, c0=j0, B=bRows
    uint2 gid [[thread_position_in_grid]]      // (c, j - j1)
) {
    uint c = gid.x;
    uint j = p.c0 + p.B + gid.y;
    if (c >= p.K || j >= p.M) return;
    float s = 0.0f;
    for (uint b = 0u; b < p.B; ++b) {
        s = fma(U[uint64_t(p.c0 + b) * p.M + j], E_rows[uint64_t(b) * p.K + c], s);
    }
    W_tilde[uint64_t(j) * p.K + c] += s;
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
    fputs("No Metal device\n", stderr); exit(1)
}
let lib = try dev.makeLibrary(source: msl, options: nil)
let pVitBlk  = try dev.makeComputePipelineState(function: lib.makeFunction(name: "viterbi_block_l12")!)
let pUpdCols = try dev.makeComputePipelineState(function: lib.makeFunction(name: "ldlq_update_cols")!)
let pVitRowU = try dev.makeComputePipelineState(function: lib.makeFunction(name: "viterbi_rows_unnorm_l12")!)
let pUpdRows = try dev.makeComputePipelineState(function: lib.makeFunction(name: "ldlq_update_rows")!)

let args = CommandLine.arguments

func runColLDLQ(_ wOrigBuf: MTLBuffer, _ uBuf: MTLBuffer?, _ dBuf: MTLBuffer?,
                _ rows: Int, _ K: Int, _ kBits: Int, _ blockB: Int) -> MTLBuffer {
    let wordsPerRow = (K / 64) * kBits
    let outBuf = dev.makeBuffer(length: rows * wordsPerRow * 4, options: .storageModeShared)!
    memset(outBuf.contents(), 0, rows * wordsPerRow * 4)

    let wTilBuf = dev.makeBuffer(length: rows * K * 4, options: .storageModeShared)!
    memcpy(wTilBuf.contents(), wOrigBuf.contents(), rows * K * 4)

    let stBuf = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
    memset(stBuf.contents(), 0, rows * 4)

    let eBlkBuf = dev.makeBuffer(length: rows * blockB * 4, options: .storageModePrivate)!
    let dummyBuf = dev.makeBuffer(length: max(K * 4, 64), options: .storageModeShared)!
    let dUse = dBuf ?? dummyBuf

    let nStepsBlk = blockB / 2
    let batchMax = min(rows, max(1, (128 * 1024 * 1024) / (nStepsBlk * 4096)))
    let backBuf = dev.makeBuffer(length: batchMax * nStepsBlk * 4096, options: .storageModePrivate)!

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    var c0 = 0
    while c0 < K {
        let curB = min(blockB, K - c0)
        var rOff = 0
        while rOff < rows {
            let bRows = min(batchMax, rows - rOff)
            var vp = VitP(rows: UInt32(bRows), K: UInt32(K), kBits: UInt32(kBits),
                          c0: UInt32(c0), blockB: UInt32(curB), rowOff: UInt32(rOff),
                          hasD: (dBuf != nil) ? 1 : 0, pad0: 0)
            enc.setComputePipelineState(pVitBlk)
            enc.setBuffer(wOrigBuf, offset: 0, index: 0)
            enc.setBuffer(wTilBuf,  offset: 0, index: 1)
            enc.setBuffer(dUse,     offset: 0, index: 2)
            enc.setBuffer(stBuf,    offset: 0, index: 3)
            enc.setBuffer(backBuf,  offset: 0, index: 4)
            enc.setBuffer(outBuf,   offset: 0, index: 5)
            enc.setBuffer(eBlkBuf,  offset: 0, index: 6)
            enc.setBytes(&vp, length: MemoryLayout<VitP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: bRows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            rOff += bRows
        }
        let remCols = K - (c0 + curB)
        if let uB = uBuf, remCols > 0 {
            var up = UpdP(M: UInt32(rows), K: UInt32(K), c0: UInt32(c0), B: UInt32(curB))
            enc.setComputePipelineState(pUpdCols)
            enc.setBuffer(wTilBuf, offset: 0, index: 0)
            enc.setBuffer(eBlkBuf, offset: 0, index: 1)
            enc.setBuffer(uB,      offset: 0, index: 2)
            enc.setBytes(&up, length: MemoryLayout<UpdP>.stride, index: 3)
            enc.dispatchThreads(MTLSize(width: remCols, height: rows, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        }
        c0 += curB
    }
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return outBuf
}

func runRowLDLQ(_ wOrigBuf: MTLBuffer, _ uBuf: MTLBuffer, _ rows: Int, _ K: Int, _ kBits: Int, _ blockR: Int) -> (MTLBuffer, MTLBuffer) {
    let wordsPerRow = (K / 64) * kBits
    let outBuf = dev.makeBuffer(length: rows * wordsPerRow * 4, options: .storageModeShared)!
    let scBuf  = dev.makeBuffer(length: rows * 2, options: .storageModeShared)!
    let wTilBuf = dev.makeBuffer(length: rows * K * 4, options: .storageModeShared)!
    memcpy(wTilBuf.contents(), wOrigBuf.contents(), rows * K * 4)

    let eRowsBuf = dev.makeBuffer(length: blockR * K * 4, options: .storageModePrivate)!
    let backBuf  = dev.makeBuffer(length: blockR * (K / 2) * 4096, options: .storageModePrivate)!

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!

    var j0 = 0
    while j0 < rows {
        let curB = min(blockR, rows - j0)
        var vp = VitP(rows: UInt32(curB), K: UInt32(K), kBits: UInt32(kBits),
                      c0: 0, blockB: UInt32(K), rowOff: UInt32(j0), hasD: 0, pad0: 0)
        enc.setComputePipelineState(pVitRowU)
        enc.setBuffer(wOrigBuf, offset: 0, index: 0)
        enc.setBuffer(wTilBuf,  offset: 0, index: 1)
        enc.setBuffer(backBuf,  offset: 0, index: 2)
        enc.setBuffer(outBuf,   offset: 0, index: 3)
        enc.setBuffer(scBuf,    offset: 0, index: 4)
        enc.setBuffer(eRowsBuf, offset: 0, index: 5)
        enc.setBytes(&vp, length: MemoryLayout<VitP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: curB, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let remRows = rows - (j0 + curB)
        if remRows > 0 {
            var up = UpdP(M: UInt32(rows), K: UInt32(K), c0: UInt32(j0), B: UInt32(curB))
            enc.setComputePipelineState(pUpdRows)
            enc.setBuffer(wTilBuf,  offset: 0, index: 0)
            enc.setBuffer(eRowsBuf, offset: 0, index: 1)
            enc.setBuffer(uBuf,     offset: 0, index: 2)
            enc.setBytes(&up, length: MemoryLayout<UpdP>.stride, index: 3)
            enc.dispatchThreads(MTLSize(width: K, height: remRows, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        }
        j0 += curB
    }
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (outBuf, scBuf)
}

func loadBuf(_ path: String, _ expectedBytes: Int) -> MTLBuffer {
    let data = try! Data(contentsOf: URL(fileURLWithPath: path))
    precondition(data.count == expectedBytes, "Size mismatch for \(path): got \(data.count), expected \(expectedBytes)")
    let buf = dev.makeBuffer(length: expectedBytes, options: .storageModeShared)!
    data.copyBytes(to: buf.contents().assumingMemoryBound(to: UInt8.self), count: expectedBytes)
    return buf
}

if args.count >= 2 && args[1] == "--col_ldlq" {
    // qtip_quant --col_ldlq <w_norm.bin> <U.bin> <D.bin> <out_u32.bin> <rows> <K> <kBits> <blockB>
    let wPath = args[2], uPath = args[3], dPath = args[4], outPath = args[5]
    let rows = Int(args[6])!, K = Int(args[7])!, kBits = Int(args[8])!, blockB = Int(args[9])!
    let wBuf = loadBuf(wPath, rows * K * 4)
    let uBuf = (uPath != "-") ? loadBuf(uPath, K * K * 4) : nil
    let dBuf = (dPath != "-") ? loadBuf(dPath, K * 4) : nil
    let outBuf = runColLDLQ(wBuf, uBuf, dBuf, rows, K, kBits, blockB)
    let outBytes = rows * (K / 64) * kBits * 4
    try Data(bytesNoCopy: outBuf.contents(), count: outBytes, deallocator: .none).write(to: URL(fileURLWithPath: outPath))
    exit(0)
}

if args.count >= 2 && args[1] == "--row_ldlq" {
    // qtip_quant --row_ldlq <w_rot.bin> <U_down.bin> <out_u32.bin> <out_sc.bin> <rows> <K> <kBits> <blockR>
    let wPath = args[2], uPath = args[3], outPath = args[4], scPath = args[5]
    let rows = Int(args[6])!, K = Int(args[7])!, kBits = Int(args[8])!, blockR = Int(args[9])!
    let wBuf = loadBuf(wPath, rows * K * 4)
    let uBuf = loadBuf(uPath, rows * rows * 4)
    let (outBuf, scBuf) = runRowLDLQ(wBuf, uBuf, rows, K, kBits, blockR)
    let outBytes = rows * (K / 64) * kBits * 4
    try Data(bytesNoCopy: outBuf.contents(), count: outBytes, deallocator: .none).write(to: URL(fileURLWithPath: outPath))
    try Data(bytesNoCopy: scBuf.contents(),  count: rows * 2,  deallocator: .none).write(to: URL(fileURLWithPath: scPath))
    exit(0)
}

fputs("Usage:\n  qtip_quant --col_ldlq <w> <U> <D> <out> <rows> <K> <kBits> <blockB>\n  qtip_quant --row_ldlq <w> <U> <out> <sc> <rows> <K> <kBits> <blockR>\n", stderr)
exit(1)
