import Foundation
import Metal

struct MhcP       { var T: UInt32; var D: UInt32; var sinkhornIters: UInt32; var rmsEps: Float; var hcEps: Float; var pad0: UInt32 }
struct NormP      { var T: UInt32; var d: UInt32; var eps: Float; var pad: UInt32 }
struct FwhtP      { var T: UInt32; var K: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct Q3P        { var M: UInt32; var K: UInt32; var pad0: UInt32; var pad1: UInt32 }
struct Q2SlotP    { var M: UInt32; var K: UInt32; var sharedX: UInt32; var expertStride: UInt32; var codeOff: UInt32; var scOff: UInt32 }
struct MlaAbsP    { var T: UInt32; var H: UInt32; var dHead: UInt32; var rKV: UInt32; var maxSeq: UInt32; var nSel: UInt32; var useIdx: UInt32; var scale: Float }
struct RouterP    { var T: UInt32; var D: UInt32; var nExp: UInt32; var topK: UInt32; var scale: Float; var pad0: UInt32 }

let mslExtra = """
#include <metal_stdlib>
using namespace metal;

struct MhcP    { uint T; uint D; uint sinkhornIters; float rmsEps; float hcEps; uint pad0; };
struct NormP   { uint T; uint d; float eps; uint pad; };
struct FwhtP   { uint T; uint K; uint pad0; uint pad1; };
struct Q3P     { uint M; uint K; uint pad0; uint pad1; };
struct Q2SlotP { uint M; uint K; uint sharedX; uint expertStride; uint codeOff; uint scOff; };
struct MlaAbsP { uint T; uint H; uint dHead; uint rKV; uint maxSeq; uint nSel; uint useIdx; float scale; };
struct RouterP { uint T; uint D; uint nExp; uint topK; float scale; uint pad0; };

kernel void rmsnorm_f32(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant NormP&     p   [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane;
    uint base = tgid * p.d;
    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) { float v = x[base + i]; ss = fma(v, v, ss); }
    ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u); ss += simd_shuffle_xor(ss, 8u); ss += simd_shuffle_xor(ss, 16u);
    threadgroup float red[8];
    if (lane == 0u) red[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float invRms;
    if (tid == 0u) {
        float tot = red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7];
        invRms = rsqrt(tot / float(p.d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = invRms;
    for (uint i = tid; i < p.d; i += 256u) out[base + i] = x[base + i] * sc * w[i];
}

// Block-512 Fast Walsh-Hadamard Transform (2 KB SRAM; covers 512, 1536, 2048, 4096, 8192, 12288, 16384!)
kernel void fwht_b512_sign_to_h(
    device const float* x_in  [[buffer(0)]],
    device const half*  signs [[buffer(1)]],
    device half*        x_out [[buffer(2)]],
    constant FwhtP&     p     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint tid = sg_id * 32u + lane; // 256 threads
    uint blkOff = tgid.x * 512u, base = tgid.y * p.K + blkOff;
    threadgroup float s[512];
    s[tid]        = x_in[base + tid]        * float(signs[blkOff + tid]);
    s[tid + 256u] = x_in[base + tid + 256u] * float(signs[blkOff + tid + 256u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 1u; len < 512u; len <<= 1u) {
        uint i0 = ((tid & ~(len - 1u)) << 1u) | (tid & (len - 1u));
        uint i1 = i0 + len;
        float a = s[i0], b = s[i1];
        s[i0] = a + b; s[i1] = a - b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 0.04419417382415922f; // 1 / sqrt(512)
    x_out[base + tid]        = half(s[tid]        * inv);
    x_out[base + tid + 256u] = half(s[tid + 256u] * inv);
}

// High-Precision Float4-Accumulated Q3_U (3.00 b/w Core)
kernel void q3u_t1_fp32acc(
    device const half4* x4    [[buffer(0)]],
    device const uint*  wBuf  [[buffer(1)]],
    device const half*  rowSc [[buffer(2)]],
    device float*       out   [[buffer(3)]],
    constant Q3P&       p     [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint n32 = p.K >> 5;
    device const uint* wr = wBuf + uint64_t(r) * (n32 * 3u);
    float4 accLo = 0.0f, accHi = 0.0f, xsum = 0.0f;

    for (uint b = lane8; b < n32; b += 8u) {
        uint o = b * 3u;
        uint w0 = wr[o], w1 = wr[o + 1u], w2 = wr[o + 2u];
        device const half4* xb = x4 + b * 8u;
        float4 x0 = float4(xb[0]), x1 = float4(xb[1]), x2 = float4(xb[2]), x3 = float4(xb[3]);
        float4 x4v = float4(xb[4]), x5 = float4(xb[5]), x6 = float4(xb[6]), x7 = float4(xb[7]);
        xsum += ((x0 + x1) + (x2 + x3)) + ((x4v + x5) + (x6 + x7));

        accLo = fma(float4(as_type<uchar4>( w0        & 0x03030303u)), x0,  accLo);
        accLo = fma(float4(as_type<uchar4>((w0 >> 2u) & 0x03030303u)), x1,  accLo);
        accLo = fma(float4(as_type<uchar4>((w0 >> 4u) & 0x03030303u)), x2,  accLo);
        accLo = fma(float4(as_type<uchar4>((w0 >> 6u) & 0x03030303u)), x3,  accLo);
        accLo = fma(float4(as_type<uchar4>( w1        & 0x03030303u)), x4v, accLo);
        accLo = fma(float4(as_type<uchar4>((w1 >> 2u) & 0x03030303u)), x5,  accLo);
        accLo = fma(float4(as_type<uchar4>((w1 >> 4u) & 0x03030303u)), x6,  accLo);
        accLo = fma(float4(as_type<uchar4>((w1 >> 6u) & 0x03030303u)), x7,  accLo);

        accHi = fma(float4(as_type<uchar4>( w2        & 0x01010101u)), x0,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 1u) & 0x01010101u)), x1,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 2u) & 0x01010101u)), x2,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 3u) & 0x01010101u)), x3,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 4u) & 0x01010101u)), x4v, accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 5u) & 0x01010101u)), x5,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 6u) & 0x01010101u)), x6,  accHi);
        accHi = fma(float4(as_type<uchar4>((w2 >> 7u) & 0x01010101u)), x7,  accHi);
    }

    float sLo = (accLo.x + accLo.y) + (accLo.z + accLo.w);
    float sHi = (accHi.x + accHi.y) + (accHi.z + accHi.w);
    float sX  = (xsum.x  + xsum.y)  + (xsum.z  + xsum.w);
    float sum = sLo + 4.0f * sHi - 3.5f * sX;
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[r] = sum * float(rowSc[r]);
}

// High-Precision Float4-Accumulated Batched Q2_U Directly from Contiguous Zero-Copy Expert Ring Slots!
inline void acc_q2_16_f32(uint w, device const half4* x, thread float4& acc, thread float4& xsum) {
    float4 x0 = float4(x[0]), x1 = float4(x[1]), x2 = float4(x[2]), x3 = float4(x[3]);
    xsum += (x0 + x1) + (x2 + x3);
    acc = fma(float4(as_type<uchar4>( w        & 0x03030303u)), x0, acc);
    acc = fma(float4(as_type<uchar4>((w >> 2u) & 0x03030303u)), x1, acc);
    acc = fma(float4(as_type<uchar4>((w >> 4u) & 0x03030303u)), x2, acc);
    acc = fma(float4(as_type<uchar4>((w >> 6u) & 0x03030303u)), x3, acc);
}

kernel void q2u_expert_slot_t1(
    device const half4*  x4          [[buffer(0)]],
    device const uchar*  expertPool  [[buffer(1)]], // [nSlots * 6,307,840 B] zero-copy NVMe ring!
    device const int*    activeSlots [[buffer(2)]], // [8]
    device float*        out         [[buffer(3)]], // [8, M]
    constant Q2SlotP&    p           [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint row_in_sg = lane >> 3, lane8 = lane & 7u;
    uint r = tgid.x * 16u + sg_id * 4u + row_in_sg;
    if (r >= p.M) return;

    uint eIdx = tgid.y;
    uint slot = uint(activeSlots[eIdx]);
    device const uchar* sBase = expertPool + uint64_t(slot) * uint64_t(p.expertStride);
    uint nU4 = p.K >> 6;
    device const uint4* wr  = ((device const uint4*)(sBase + p.codeOff)) + uint64_t(r) * nU4;
    device const half*  sc  = (device const half*)(sBase + p.scOff);
    device const half4* xe4 = x4 + ((p.sharedX != 0u) ? 0u : (uint64_t(eIdx) * (p.K >> 2)));

    float4 acc = 0.0f, xsum = 0.0f;
    for (uint q = lane8; q < nU4; q += 8u) {
        uint4 v = wr[q];
        device const half4* xq = xe4 + q * 16u;
        acc_q2_16_f32(v.x, xq +  0u, acc, xsum);
        acc_q2_16_f32(v.y, xq +  4u, acc, xsum);
        acc_q2_16_f32(v.z, xq +  8u, acc, xsum);
        acc_q2_16_f32(v.w, xq + 12u, acc, xsum);
    }
    float sQ = (acc.x + acc.y) + (acc.z + acc.w);
    float sX = (xsum.x + xsum.y) + (xsum.z + xsum.w);
    float sum = fma(-1.5f, sX, sQ);
    sum += simd_shuffle_xor(sum, 1u); sum += simd_shuffle_xor(sum, 2u); sum += simd_shuffle_xor(sum, 4u);
    if (lane8 == 0u) out[uint64_t(eIdx) * p.M + r] = sum * float(sc[r]);
}

// FP16 Absorbed NoPE MLA: Q_abs[h, 512] = Q[h, 256] @ WK_f16[h, 256, 512]
kernel void mla_absorb_q_f16(
    device const float* Q   [[buffer(0)]],
    device const half*  WK  [[buffer(1)]], // [64, 256, 512] FP16
    device float*       Qa  [[buffer(2)]],
    constant MlaAbsP&   p   [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]  // (r in 0..511, h in 0..63, t)
) {
    uint r = gid.x, h = gid.y, t = gid.z;
    if (r >= p.rKV || h >= p.H || t >= p.T) return;
    device const float* qh = Q  + (uint64_t(t) * p.H + h) * p.dHead;
    device const half*  wk = WK + uint64_t(h) * (p.dHead * p.rKV) + r;
    float acc = 0.0f;
    for (uint d = 0u; d < p.dHead; ++d) acc = fma(qh[d], float(wk[d * p.rKV]), acc);
    Qa[(uint64_t(t) * p.H + h) * p.rKV + r] = acc;
}

// Coalesced Warp-Reduced FP16 Absorbed MLA V-Expansion: O[h, 256] = oLat[h, 512] @ WV_f16[h, 256, 512]^T
kernel void mla_expand_v_f16(
    device const float4* oLat4 [[buffer(0)]], // [T, 64, 128] float4
    device const half4*  WV4   [[buffer(1)]], // [64, 256, 128] half4
    device float*        O     [[buffer(2)]], // [T, 64, 256]
    constant MlaAbsP&    p     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint d = tgid.x * 4u + sg_id, h = tgid.y, t = tgid.z;
    if (d >= p.dHead || h >= p.H || t >= p.T) return;
    uint r4 = p.rKV >> 2; // 128
    device const float4* ol = oLat4 + (uint64_t(t) * p.H + h) * r4;
    device const half4*  wv = WV4   + (uint64_t(h) * p.dHead + d) * r4;
    float acc = 0.0f;
    for (uint i = lane; i < r4; i += 32u) acc += dot(ol[i], float4(wv[i]));
    acc += simd_shuffle_xor(acc, 1u); acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 8u); acc += simd_shuffle_xor(acc, 16u);
    if (lane == 0u) O[(uint64_t(t) * p.H + h) * p.dHead + d] = acc;
}

kernel void moe_add_weighted8(
    device float*       sharedY [[buffer(0)]], // [D] updated in-place: shared + sum_k w[k]*expertY[k]
    device const float* expertY [[buffer(1)]], // [8, D]
    device const float* weights [[buffer(2)]], // [8]
    constant uint&      D       [[buffer(3)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= D) return;
    float acc = sharedY[d];
    for (uint k = 0u; k < 8u; ++k) acc = fma(weights[k], expertY[uint64_t(k) * D + d], acc);
    sharedY[d] = acc;
}
"""

struct CoreHeader: Codable {
    let layer_idx: Int; let is_kda: Bool; let is_moe: Bool
    let d: Int; let moe_inter: Int; let dense_inter: Int; let n_experts: Int; let top_k: Int
    let expert_stride: Int; let swiglu_limit: Float; let routed_scale: Float
    let rms_eps: Float; let hc_eps: Float; let sinkhorn_iters: Int
    let offsets: [String: Int]
}

// ============================================================================
// Zero-Copy F_NOCACHE NVMe -> Metal Unified RAM LRU Expert Ring Cache
// ============================================================================
final class NVMeExpertCache {
    let fd: Int32
    let stride: Int
    let capacity: Int
    let poolPtr: UnsafeMutableRawPointer
    let poolBuf: MTLBuffer
    private var expToSlot: [Int: Int] = [:]
    private var slotToExp: [Int]
    private var slotStamp: [UInt64]
    private var tick: UInt64 = 0
    var hits: Int = 0
    var misses: Int = 0
    var totalReadMs: Double = 0.0

    init(device: MTLDevice, path: String, capacity: Int, stride: Int) {
        self.fd = open(path, O_RDONLY)
        precondition(self.fd >= 0, "Cannot open \(path)")
        _ = fcntl(self.fd, F_NOCACHE, 1)
        _ = fcntl(self.fd, F_RDAHEAD, 0)
        self.stride = stride
        self.capacity = capacity
        var ptr: UnsafeMutableRawPointer? = nil
        let totalBytes = capacity * stride
        precondition(posix_memalign(&ptr, 4096, totalBytes) == 0 && ptr != nil, "posix_memalign failed")
        self.poolPtr = ptr!
        self.poolBuf = device.makeBuffer(bytesNoCopy: ptr!, length: totalBytes, options: .storageModeShared, deallocator: nil)!
        self.slotToExp = [Int](repeating: -1, count: capacity)
        self.slotStamp = [UInt64](repeating: 0, count: capacity)
    }

    deinit { close(fd); free(poolPtr) }

    func reset() {
        expToSlot.removeAll(keepingCapacity: true)
        for i in 0..<capacity { slotToExp[i] = -1; slotStamp[i] = 0 }
        hits = 0; misses = 0; totalReadMs = 0.0
    }

    // Ensures all requested expert IDs are resident in Metal RAM; streams misses concurrently via 4-thread F_NOCACHE pread!
    func fetchBatch(_ expertIds: [Int]) -> (slots: [Int32], missCount: Int, ioMs: Double) {
        tick += 1
        var outSlots = [Int32](repeating: 0, count: expertIds.count)
        var jobs: [(exp: Int, slot: Int)] = []
        let pinned = Set(expertIds)

        for (i, e) in expertIds.enumerated() {
            if let s = expToSlot[e] {
                slotStamp[s] = tick
                outSlots[i] = Int32(s)
                hits += 1
            } else {
                // Find free or LRU unpinned slot
                var victim = -1
                var bestStamp = UInt64.max
                for s in 0..<capacity {
                    let curE = slotToExp[s]
                    if curE == -1 { victim = s; break }
                    if !pinned.contains(curE) && slotStamp[s] < bestStamp {
                        bestStamp = slotStamp[s]; victim = s
                    }
                }
                precondition(victim >= 0, "Cache capacity too small")
                if slotToExp[victim] >= 0 { expToSlot.removeValue(forKey: slotToExp[victim]) }
                slotToExp[victim] = e
                slotStamp[victim] = tick
                expToSlot[e] = victim
                outSlots[i] = Int32(victim)
                jobs.append((e, victim))
                misses += 1
            }
        }

        if jobs.isEmpty { return (outSlots, 0, 0.0) }

        let t0 = CFAbsoluteTimeGetCurrent()
        let grp = DispatchGroup()
        let q = DispatchQueue.global(qos: .userInteractive)
        let localFD = self.fd
        let localStride = self.stride
        let localBase = self.poolPtr
        let immutableJobs = jobs
        let nWorkers = min(4, immutableJobs.count)

        for w in 0..<nWorkers {
            grp.enter()
            q.async {
                var idx = w
                while idx < immutableJobs.count {
                    let j = immutableJobs[idx]
                    let dst = localBase.advanced(by: j.slot * localStride)
                    let off = off_t(j.exp) * off_t(localStride)
                    var done = 0
                    while done < localStride {
                        let got = pread(localFD, dst.advanced(by: done), localStride - done, off + off_t(done))
                        precondition(got > 0, "pread failed")
                        done += got
                    }
                    idx += nWorkers
                }
                grp.leave()
            }
        }
        grp.wait()
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        totalReadMs += ms
        return (outSlots, jobs.count, ms)
    }
}

// ============================================================================
// Main: Load Real Layer 3 (.core + .experts), Verify Parity vs PyTorch, Benchmark!
// ============================================================================
let args = CommandLine.arguments
let corePath = args.count > 1 ? args[1] : "models/glm53_titan/core/layer_03.core"
let expPath  = args.count > 2 ? args[2] : "models/glm53_titan/experts/layer_03.experts"
let tmpDir   = args.count > 3 ? args[3] : "/tmp/titan_l3_verify"

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }

let kSrcBase = try String(contentsOfFile: "lut/kernels/glm5_next_kernels.metal", encoding: .utf8)
let libBase  = try dev.makeLibrary(source: kSrcBase, options: nil)
let libExtra = try dev.makeLibrary(source: mslExtra, options: nil)

func mkPB(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: libBase.makeFunction(name: n)!) }
func mkPE(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: libExtra.makeFunction(name: n)!) }
func mkB(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: max(n, 64), options: .storageModeShared)! }

let pInv = mkPB("mhc_rmsnorm_inv"), pMhcP = mkPB("mhc_proj_f16"), pSink = mkPB("mhc_sinkhorn_collapse"), pPost = mkPB("mhc_post_mix")
let pLatAttn = mkPB("mla_latent_attn"), pRtP = mkPB("moe_router_proj_f16"), pRtK = mkPB("moe_router_topk8_reduce"), pSwiglu = mkPB("swiglu_clamped_mul")
let pNorm = mkPE("rmsnorm_f32"), pFwht512 = mkPE("fwht_b512_sign_to_h"), pQ3 = mkPE("q3u_t1_fp32acc"), pQ2Slot = mkPE("q2u_expert_slot_t1")
let pAbsQ = mkPE("mla_absorb_q_f16"), pExpV = mkPE("mla_expand_v_f16"), pAddW8 = mkPE("moe_add_weighted8")

// Zero-copy mmap layer_03.core
let cfd = open(corePath, O_RDONLY); precondition(cfd >= 0)
var st = stat(); fstat(cfd, &st)
let cSize = Int(st.st_size)
let cMap = mmap(nil, cSize, PROT_READ, MAP_PRIVATE, cfd, 0)!
let magic = String(decoding: UnsafeRawBufferPointer(start: cMap, count: 4), as: UTF8.self)
precondition(magic == "TITC", "Bad magic \(magic)")
let hdrLen = Int(cMap.load(fromByteOffset: 8, as: UInt32.self))
let hdr = try JSONDecoder().decode(CoreHeader.self, from: Data(bytesNoCopy: cMap.advanced(by: 16), count: hdrLen, deallocator: .none))
let dStart = ((16 + hdrLen + 4095) / 4096) * 4096
let coreBuf = dev.makeBuffer(bytesNoCopy: cMap.advanced(by: dStart), length: cSize - dStart, options: .storageModeShared, deallocator: nil)!
func off(_ k: String) -> Int { hdr.offsets[k]! }

// Allocate 64-slot Zero-Copy NVMe Expert RAM Cache (64 * 6.31 MB = 403.7 MB)
let expCache = NVMeExpertCache(device: dev, path: expPath, capacity: 64, stride: hdr.expert_stride)

let D = 4096, inter = 2048, qRank = 1536, rKV = 512, nH = 64, dHead = 256, maxSeq = 128
let hBuf       = mkB(4 * D * 4)
let invBuf     = mkB(64), projBuf = mkB(24 * 4), postBuf = mkB(16), combBuf = mkB(64)
let xColBuf    = mkB(D * 4), xnBuf = mkB(D * 4)
let rotBuf     = mkB(16384 * 2) // handles up to K=16384!
let qrRawBuf   = mkB(qRank * 4), qrBuf = mkB(qRank * 4), qBuf = mkB(nH * dHead * 4)
let ckvRawBuf  = mkB(rKV * 4), ckvCache = mkB(maxSeq * rKV * 4), dummyIdx = mkB(64)
let qaBuf      = mkB(nH * rKV * 4), oLatBuf = mkB(nH * rKV * 4), aoBuf = mkB(nH * dHead * 4), yAttnBuf = mkB(D * 4)
let sigBuf     = mkB(288 * 4), chBuf = mkB(288 * 4), topIdxBuf = mkB(8 * 4), topWBuf = mkB(8 * 4), activeSlotBuf = mkB(8 * 4)
let shGateBuf  = mkB(inter * 4), shUpBuf = mkB(inter * 4), shActBuf = mkB(inter * 4), yMlpBuf = mkB(D * 4)
let expGateBuf = mkB(8 * inter * 4), expUpBuf = mkB(8 * inter * 4), expActBuf = mkB(8 * inter * 4)
let rotI8Buf   = mkB(8 * inter * 2), expDnBuf = mkB(8 * D * 4)

func encFwht(_ enc: MTLComputeCommandEncoder, _ xIn: MTLBuffer, _ sgnKey: String, _ xOut: MTLBuffer, _ K: Int, _ T: Int = 1) {
    var fp = FwhtP(T: UInt32(T), K: UInt32(K), pad0: 0, pad1: 0)
    enc.setComputePipelineState(pFwht512)
    enc.setBuffer(xIn, offset: 0, index: 0); enc.setBuffer(coreBuf, offset: off(sgnKey), index: 1)
    enc.setBuffer(xOut, offset: 0, index: 2); enc.setBytes(&fp, length: MemoryLayout<FwhtP>.stride, index: 3)
    enc.dispatchThreadgroups(MTLSize(width: K / 512, height: T, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encQ3(_ enc: MTLComputeCommandEncoder, _ xRot: MTLBuffer, _ q3Key: String, _ scKey: String, _ outB: MTLBuffer, _ M: Int, _ K: Int) {
    var qp = Q3P(M: UInt32(M), K: UInt32(K), pad0: 0, pad1: 0)
    enc.setComputePipelineState(pQ3)
    enc.setBuffer(xRot, offset: 0, index: 0); enc.setBuffer(coreBuf, offset: off(q3Key), index: 1)
    enc.setBuffer(coreBuf, offset: off(scKey), index: 2); enc.setBuffer(outB, offset: 0, index: 3)
    enc.setBytes(&qp, length: MemoryLayout<Q3P>.stride, index: 4)
    enc.dispatchThreadgroups(MTLSize(width: (M + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}

func runLayer3Token(pos: Int) -> (gpuMs: Double, ioMs: Double, misses: Int, activeExp: [Int]) {
    var mp = MhcP(T: 1, D: UInt32(D), sinkhornIters: UInt32(hdr.sinkhorn_iters), rmsEps: hdr.rms_eps, hcEps: hdr.hc_eps, pad0: 0)
    var npD = NormP(T: 1, d: UInt32(D), eps: hdr.rms_eps, pad: 0)
    var npQ = NormP(T: 1, d: UInt32(qRank), eps: hdr.rms_eps, pad: 0)
    var npK = NormP(T: 1, d: UInt32(rKV), eps: hdr.rms_eps, pad: 0)
    var mlaP = MlaAbsP(T: 1, H: UInt32(nH), dHead: UInt32(dHead), rKV: UInt32(rKV), maxSeq: UInt32(pos + 1), nSel: UInt32(pos + 1), useIdx: 0, scale: 1.0 / sqrt(Float(dHead)))
    var rtp = RouterP(T: 1, D: UInt32(D), nExp: 288, topK: 8, scale: hdr.routed_scale, pad0: 0)

    // Phase A: Attn mHC + Absorbed NoPE MLA + FFN mHC + Router (returns top-8 expert IDs!)
    let cbA = queue.makeCommandBuffer()!
    let encA = cbA.makeComputeCommandEncoder()!

    // 1. Attn mHC pre
    encA.setComputePipelineState(pInv)
    encA.setBuffer(hBuf, offset: 0, index: 0); encA.setBuffer(invBuf, offset: 0, index: 1); encA.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 2)
    encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encA.setComputePipelineState(pMhcP)
    encA.setBuffer(hBuf, offset: 0, index: 0); encA.setBuffer(coreBuf, offset: off("hc_attn_fn"), index: 1); encA.setBuffer(invBuf, offset: 0, index: 2)
    encA.setBuffer(projBuf, offset: 0, index: 3); encA.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 4)
    encA.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encA.setComputePipelineState(pSink)
    encA.setBuffer(hBuf, offset: 0, index: 0); encA.setBuffer(projBuf, offset: 0, index: 1)
    encA.setBuffer(coreBuf, offset: off("hc_attn_base"), index: 2); encA.setBuffer(coreBuf, offset: off("hc_attn_scale"), index: 3)
    encA.setBuffer(xColBuf, offset: 0, index: 4); encA.setBuffer(postBuf, offset: 0, index: 5); encA.setBuffer(combBuf, offset: 0, index: 6)
    encA.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 7)
    encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    // 2. input_layernorm + MLA q_a / kv_a / q_b
    encA.setComputePipelineState(pNorm)
    encA.setBuffer(xColBuf, offset: 0, index: 0); encA.setBuffer(coreBuf, offset: off("in_norm"), index: 1)
    encA.setBuffer(xnBuf, offset: 0, index: 2); encA.setBytes(&npD, length: MemoryLayout<NormP>.stride, index: 3)
    encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    encFwht(encA, xnBuf, "s_mla_4096", rotBuf, D)
    encQ3(encA, rotBuf, "mla_q_a_proj_q3",  "mla_q_a_proj_sc",  qrRawBuf,  qRank, D)
    encQ3(encA, rotBuf, "mla_kv_a_proj_q3", "mla_kv_a_proj_sc", ckvRawBuf, rKV,   D)

    encA.setComputePipelineState(pNorm)
    encA.setBuffer(qrRawBuf, offset: 0, index: 0); encA.setBuffer(coreBuf, offset: off("mla_q_a_norm"), index: 1)
    encA.setBuffer(qrBuf, offset: 0, index: 2); encA.setBytes(&npQ, length: MemoryLayout<NormP>.stride, index: 3)
    encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    encA.setBuffer(ckvRawBuf, offset: 0, index: 0); encA.setBuffer(coreBuf, offset: off("mla_kv_a_norm"), index: 1)
    encA.setBuffer(ckvCache, offset: pos * rKV * 4, index: 2); encA.setBytes(&npK, length: MemoryLayout<NormP>.stride, index: 3)
    encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    encFwht(encA, qrBuf, "s_mla_1536", rotBuf, qRank)
    encQ3(encA, rotBuf, "mla_q_b_proj_q3", "mla_q_b_proj_sc", qBuf, nH * dHead, qRank)

    // 3. Absorbed NoPE MLA (512-dim latent KV) + o_proj + Attn mHC post-mix
    encA.setComputePipelineState(pAbsQ)
    encA.setBuffer(qBuf, offset: 0, index: 0); encA.setBuffer(coreBuf, offset: off("mla_WK_f16"), index: 1); encA.setBuffer(qaBuf, offset: 0, index: 2)
    encA.setBytes(&mlaP, length: MemoryLayout<MlaAbsP>.stride, index: 3)
    encA.dispatchThreads(MTLSize(width: rKV, height: nH, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

    encA.setComputePipelineState(pLatAttn)
    encA.setBuffer(qaBuf, offset: 0, index: 0); encA.setBuffer(ckvCache, offset: 0, index: 1)
    encA.setBuffer(dummyIdx, offset: 0, index: 2); encA.setBuffer(oLatBuf, offset: 0, index: 3)
    encA.setBytes(&mlaP, length: MemoryLayout<MlaAbsP>.stride, index: 4)
    encA.dispatchThreadgroups(MTLSize(width: nH, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    encA.setComputePipelineState(pExpV)
    encA.setBuffer(oLatBuf, offset: 0, index: 0); encA.setBuffer(coreBuf, offset: off("mla_WV_f16"), index: 1); encA.setBuffer(aoBuf, offset: 0, index: 2)
    encA.setBytes(&mlaP, length: MemoryLayout<MlaAbsP>.stride, index: 3)
    encA.dispatchThreadgroups(MTLSize(width: dHead / 4, height: nH, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    encFwht(encA, aoBuf, "s_mla_16384", rotBuf, nH * dHead)
    encQ3(encA, rotBuf, "mla_o_proj_q3", "mla_o_proj_sc", yAttnBuf, D, nH * dHead)

    encA.setComputePipelineState(pPost)
    encA.setBuffer(hBuf, offset: 0, index: 0); encA.setBuffer(yAttnBuf, offset: 0, index: 1)
    encA.setBuffer(postBuf, offset: 0, index: 2); encA.setBuffer(combBuf, offset: 0, index: 3)
    encA.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 4)
    encA.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    // 4. FFN mHC pre + post_attention_layernorm + Top-8 Router + Shared Expert (overlappable!)
    encA.setComputePipelineState(pInv)
    encA.setBuffer(hBuf, offset: 0, index: 0); encA.setBuffer(invBuf, offset: 0, index: 1); encA.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 2)
    encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encA.setComputePipelineState(pMhcP)
    encA.setBuffer(hBuf, offset: 0, index: 0); encA.setBuffer(coreBuf, offset: off("hc_ffn_fn"), index: 1); encA.setBuffer(invBuf, offset: 0, index: 2)
    encA.setBuffer(projBuf, offset: 0, index: 3); encA.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 4)
    encA.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encA.setComputePipelineState(pSink)
    encA.setBuffer(hBuf, offset: 0, index: 0); encA.setBuffer(projBuf, offset: 0, index: 1)
    encA.setBuffer(coreBuf, offset: off("hc_ffn_base"), index: 2); encA.setBuffer(coreBuf, offset: off("hc_ffn_scale"), index: 3)
    encA.setBuffer(xColBuf, offset: 0, index: 4); encA.setBuffer(postBuf, offset: 0, index: 5); encA.setBuffer(combBuf, offset: 0, index: 6)
    encA.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 7)
    encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    encA.setComputePipelineState(pNorm)
    encA.setBuffer(xColBuf, offset: 0, index: 0); encA.setBuffer(coreBuf, offset: off("post_norm"), index: 1)
    encA.setBuffer(xnBuf, offset: 0, index: 2); encA.setBytes(&npD, length: MemoryLayout<NormP>.stride, index: 3)
    encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    encA.setComputePipelineState(pRtP)
    encA.setBuffer(xnBuf, offset: 0, index: 0); encA.setBuffer(coreBuf, offset: off("router_W_f16"), index: 1)
    encA.setBuffer(coreBuf, offset: off("router_bias"), index: 2); encA.setBuffer(sigBuf, offset: 0, index: 3); encA.setBuffer(chBuf, offset: 0, index: 4)
    encA.setBytes(&rtp, length: MemoryLayout<RouterP>.stride, index: 5)
    encA.dispatchThreadgroups(MTLSize(width: 72, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    encA.setComputePipelineState(pRtK)
    encA.setBuffer(sigBuf, offset: 0, index: 0); encA.setBuffer(chBuf, offset: 0, index: 1)
    encA.setBuffer(topIdxBuf, offset: 0, index: 2); encA.setBuffer(topWBuf, offset: 0, index: 3)
    encA.setBytes(&rtp, length: MemoryLayout<RouterP>.stride, index: 4)
    encA.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

    // Shared Expert (Q3_U) + rotate xnBuf once for all 8 routed experts too!
    encFwht(encA, xnBuf, "s_mlp_4096", rotBuf, D)
    encQ3(encA, rotBuf, "shared_gate_proj_q3", "shared_gate_proj_sc", shGateBuf, inter, D)
    encQ3(encA, rotBuf, "shared_up_proj_q3",   "shared_up_proj_sc",   shUpBuf,   inter, D)
    var lim = hdr.swiglu_limit, nSh = UInt32(inter)
    encA.setComputePipelineState(pSwiglu)
    encA.setBuffer(shGateBuf, offset: 0, index: 0); encA.setBuffer(shUpBuf, offset: 0, index: 1); encA.setBuffer(shActBuf, offset: 0, index: 2)
    encA.setBytes(&lim, length: 4, index: 3); encA.setBytes(&nSh, length: 4, index: 4)
    encA.dispatchThreads(MTLSize(width: inter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encFwht(encA, shActBuf, "s_mlp_2048", rotI8Buf, inter)
    encQ3(encA, rotI8Buf, "shared_down_proj_q3", "shared_down_proj_sc", yMlpBuf, D, inter)

    encA.endEncoding()
    cbA.commit()
    cbA.waitUntilCompleted()
    let gpuA = (cbA.gpuEndTime - cbA.gpuStartTime) * 1000.0

    // Read top-8 expert IDs and stream any misses straight from NVMe into Metal RAM!
    let idxPtr = topIdxBuf.contents().assumingMemoryBound(to: Int32.self)
    var activeExp = [Int](repeating: 0, count: 8)
    for k in 0..<8 { activeExp[k] = Int(idxPtr[k]) }
    let (slots, misses, ioMs) = expCache.fetchBatch(activeExp)
    let slPtr = activeSlotBuf.contents().assumingMemoryBound(to: Int32.self)
    for k in 0..<8 { slPtr[k] = slots[k] }

    // Phase B: Batched 8 Routed Experts (Q2_U from Zero-Copy NVMe Ring) + Weighted Sum + FFN mHC Post-Mix
    let cbB = queue.makeCommandBuffer()!
    let encB = cbB.makeComputeCommandEncoder()!

    var pGate = Q2SlotP(M: UInt32(inter), K: UInt32(D), sharedX: 1, expertStride: UInt32(hdr.expert_stride), codeOff: 0,       scOff: 6291456)
    var pUp   = Q2SlotP(M: UInt32(inter), K: UInt32(D), sharedX: 1, expertStride: UInt32(hdr.expert_stride), codeOff: 2097152, scOff: 6295552)
    var pDown = Q2SlotP(M: UInt32(D), K: UInt32(inter), sharedX: 0, expertStride: UInt32(hdr.expert_stride), codeOff: 4194304, scOff: 6299648)

    encB.setComputePipelineState(pQ2Slot)
    encB.setBuffer(rotBuf, offset: 0, index: 0); encB.setBuffer(expCache.poolBuf, offset: 0, index: 1)
    encB.setBuffer(activeSlotBuf, offset: 0, index: 2); encB.setBuffer(expGateBuf, offset: 0, index: 3)
    encB.setBytes(&pGate, length: MemoryLayout<Q2SlotP>.stride, index: 4)
    encB.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    encB.setBuffer(expUpBuf, offset: 0, index: 3); encB.setBytes(&pUp, length: MemoryLayout<Q2SlotP>.stride, index: 4)
    encB.dispatchThreadgroups(MTLSize(width: (inter + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    var nAct8 = UInt32(8 * inter)
    encB.setComputePipelineState(pSwiglu)
    encB.setBuffer(expGateBuf, offset: 0, index: 0); encB.setBuffer(expUpBuf, offset: 0, index: 1); encB.setBuffer(expActBuf, offset: 0, index: 2)
    encB.setBytes(&lim, length: 4, index: 3); encB.setBytes(&nAct8, length: 4, index: 4)
    encB.dispatchThreads(MTLSize(width: 8 * inter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    encFwht(encB, expActBuf, "s_mlp_2048", rotI8Buf, inter, 8)

    encB.setComputePipelineState(pQ2Slot)
    encB.setBuffer(rotI8Buf, offset: 0, index: 0); encB.setBuffer(expCache.poolBuf, offset: 0, index: 1)
    encB.setBuffer(activeSlotBuf, offset: 0, index: 2); encB.setBuffer(expDnBuf, offset: 0, index: 3)
    encB.setBytes(&pDown, length: MemoryLayout<Q2SlotP>.stride, index: 4)
    encB.dispatchThreadgroups(MTLSize(width: (D + 15) / 16, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

    var uD = UInt32(D)
    encB.setComputePipelineState(pAddW8)
    encB.setBuffer(yMlpBuf, offset: 0, index: 0); encB.setBuffer(expDnBuf, offset: 0, index: 1)
    encB.setBuffer(topWBuf, offset: 0, index: 2); encB.setBytes(&uD, length: 4, index: 3)
    encB.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    encB.setComputePipelineState(pPost)
    encB.setBuffer(hBuf, offset: 0, index: 0); encB.setBuffer(yMlpBuf, offset: 0, index: 1)
    encB.setBuffer(postBuf, offset: 0, index: 2); encB.setBuffer(combBuf, offset: 0, index: 3)
    encB.setBytes(&mp, length: MemoryLayout<MhcP>.stride, index: 4)
    encB.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

    encB.endEncoding()
    cbB.commit()
    cbB.waitUntilCompleted()
    let gpuB = (cbB.gpuEndTime - cbB.gpuStartTime) * 1000.0
    return (gpuA + gpuB, ioMs, misses, activeExp)
}

print("=====================================================================================================")
print("Phase 4 M4.4b: FlashTitan-320B Real Layer-3 Engine (mmap .core + Zero-Copy F_NOCACHE NVMe Ring)")
print(String(format: "  GPU: %@ | Core: %.1f MB | Experts SSD: %.1f MB (288 x 6.31 MB) | RAM Ring: 64 slots",
             dev.name, Double(cSize)/(1024*1024), Double(288 * hdr.expert_stride)/(1024*1024)))
print("=====================================================================================================")

// [1] Full Layer-3 Parity Run on 4 Sequential Tokens from layer_03.ref.npz
let hInData = try Data(contentsOf: URL(fileURLWithPath: "\(tmpDir)/H_in.bin"))
let tokStride = 4 * D * 4
var hOutAll = Data(capacity: 4 * tokStride)
var rIdxAll = [Int32]()

for t in 0..<4 {
    _ = hInData.withUnsafeBytes { memcpy(hBuf.contents(), $0.baseAddress!.advanced(by: t * tokStride), tokStride) }
    let res = runLayer3Token(pos: t)
    hOutAll.append(Data(bytes: hBuf.contents(), count: tokStride))
    for e in res.activeExp { rIdxAll.append(Int32(e)) }
    print(String(format: "  [Parity tok %d] GPU=%.2f ms | NVMe=%.2f ms (%d cold misses = %.1f MB) | Experts=%@",
                 t, res.gpuMs, res.ioMs, res.misses, Double(res.misses * hdr.expert_stride)/1e6, "\(res.activeExp)"))
}
try hOutAll.write(to: URL(fileURLWithPath: "\(tmpDir)/H_out_metal.bin"))
try Data(bytes: rIdxAll, count: rIdxAll.count * 4).write(to: URL(fileURLWithPath: "\(tmpDir)/router_idx_metal.bin"))

// [2] Real Layer-3 Speed Benchmarks: Warm RAM-Hot vs Cold SSD-Miss
_ = hInData.withUnsafeBytes { memcpy(hBuf.contents(), $0.baseAddress!, tokStride) }
var warmGPU = 0.0
for _ in 0..<10 {
    _ = hInData.withUnsafeBytes { memcpy(hBuf.contents(), $0.baseAddress!, tokStride) }
    warmGPU += runLayer3Token(pos: 3).gpuMs
}
warmGPU /= 10.0

expCache.reset()
_ = hInData.withUnsafeBytes { memcpy(hBuf.contents(), $0.baseAddress!, tokStride) }
let coldRes = runLayer3Token(pos: 3)

print(String(format: "\n  [Bench L03 Warm RAM-Hot]  GPU=%.2f ms/layer (NVMe=0.00 ms) -> x45L equiv ~%.1f ms (%.1f tok/s!)",
             warmGPU, warmGPU * 45.0, 1000.0 / (warmGPU * 45.0)))
print(String(format: "  [Bench L03 100%% Cold SSD] GPU=%.2f ms + NVMe=%.2f ms (%d misses = 50.5 MB @ %.2f GB/s!)",
             coldRes.gpuMs, coldRes.ioMs, coldRes.misses, Double(coldRes.misses * hdr.expert_stride)/1e6 / coldRes.ioMs))
