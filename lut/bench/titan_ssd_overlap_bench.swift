import Foundation
import Metal

// ============================================================================
// Phase 4 M4.1: True Uncached NVMe (F_NOCACHE pread) + Metal GPU Concurrency
//   - Measures real M4 Air SSD bandwidth on 3.0 MiB expert-delta chunks
//   - Zero OS page-cache pollution (F_NOCACHE on both write & read!)
//   - Overlaps real NVMe reads against a 3.46 GB Metal GPU cold-DRAM pass
//     (exact per-token RAM read of FlashTitan-320B core + cluster bases)
// ============================================================================
let msl = """
#include <metal_stdlib>
using namespace metal;
kernel void gpu_core_stream(
    device const uint4* buf  [[buffer(0)]],
    device uint*        sink [[buffer(1)]],
    constant uint&      n    [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]]
) {
    uint acc = 0u;
    for (uint i = gid; i < n; i += gsz) {
        uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) sink[0] = acc;
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fatalError("No Metal") }
let lib = try dev.makeLibrary(source: msl, options: nil)
let pStream = try dev.makeComputePipelineState(function: lib.makeFunction(name: "gpu_core_stream")!)

let deltaBytes = 3 * 1024 * 1024  // 3.00 MiB = exact 1.0 b/w GLM-5.3-Flash expert delta (3.15 MB)
let nChunks    = 342              // 1,026 MiB (> SSD controller DRAM cache)
let ringPath   = "/tmp/titan_nvme_ring.bin"

defer { unlink(ringPath) }

print("=====================================================================================================")
print("Phase 4 M4.1: M4 Air Uncached NVMe (F_NOCACHE) + Metal GPU 3.46 GB Core Overlap | GPU: \(dev.name)")
print("=====================================================================================================")
print(String(format: "Creating temporary %.0f MiB F_NOCACHE ring file (%d x 3.0 MiB expert deltas)...",
             Double(nChunks * deltaBytes) / (1024*1024), nChunks))

// 1. Write 1 GiB ring file with F_NOCACHE so zero bytes enter OS RAM page cache
var wPtr: UnsafeMutableRawPointer? = nil
posix_memalign(&wPtr, 4096, deltaBytes)
defer { free(wPtr) }
do {
    let p64 = wPtr!.assumingMemoryBound(to: UInt64.self)
    for i in 0..<(deltaBytes / 8) { p64[i] = UInt64(i) &* 0x9E3779B97F4A7C15 }
}
let wfd = open(ringPath, O_CREAT | O_WRONLY | O_TRUNC, 0o600)
guard wfd >= 0 else { fatalError("open write failed") }
_ = fcntl(wfd, F_NOCACHE, 1)
for c in 0..<nChunks {
    let wrote = pwrite(wfd, wPtr!, deltaBytes, off_t(c) * off_t(deltaBytes))
    precondition(wrote == deltaBytes, "pwrite short")
}
fsync(wfd)
close(wfd)

// 2. Reopen read-only with F_NOCACHE + F_RDAHEAD=0 (strictly uncached random pread)
let rfd = open(ringPath, O_RDONLY)
guard rfd >= 0 else { fatalError("open read failed") }
defer { close(rfd) }
_ = fcntl(rfd, F_NOCACHE, 1)
_ = fcntl(rfd, F_RDAHEAD, 0)

func runNVMeReads(count: Int, threads: Int, seedOff: Int) -> (ms: Double, gbps: Double) {
    var bufs = [UnsafeMutableRawPointer]()
    for _ in 0..<threads {
        var b: UnsafeMutableRawPointer? = nil
        posix_memalign(&b, 4096, deltaBytes)
        bufs.append(b!)
    }
    defer { for b in bufs { free(b) } }

    let t0 = CFAbsoluteTimeGetCurrent()
    let grp = DispatchGroup()
    let q = DispatchQueue.global(qos: .userInteractive)
    for tid in 0..<threads {
        grp.enter()
        q.async {
            let myBuf = bufs[tid]
            var idx = tid
            while idx < count {
                // Pseudo-random chunk index across 1 GiB ring (defeats sequential prefetcher)
                let chunk = ((idx &* 97 + seedOff &* 31) % nChunks)
                let got = pread(rfd, myBuf, deltaBytes, off_t(chunk) * off_t(deltaBytes))
                precondition(got == deltaBytes, "pread failed")
                idx += threads
            }
            grp.leave()
        }
    }
    grp.wait()
    let dt = CFAbsoluteTimeGetCurrent() - t0
    let gb = Double(count * deltaBytes) / 1e9
    return (dt * 1000.0, gb / dt)
}

print("\n[1] Pure Uncached Random NVMe Read Sweep (64 x 3.0 MiB = 201 MB, F_NOCACHE + F_RDAHEAD=0):")
var bestThreads = 4
var bestBW = 0.0
for th in [1, 2, 4, 8] {
    _ = runNVMeReads(count: 8, threads: th, seedOff: 1)
    let r = runNVMeReads(count: 64, threads: th, seedOff: th * 13)
    print(String(format: "  Threads=%d | %6.2f ms | %5.2f GB/s (%.2f ms per 3.0 MiB expert delta)",
                 th, r.ms, r.gbps, r.ms / 64.0))
    if r.gbps > bestBW { bestBW = r.gbps; bestThreads = th }
}

// 3. Metal GPU 3.46 GB cold-DRAM pass (27 x 128 MB) simulating FlashTitan-320B active RAM core + bases
let slabBytes = 128 * 1024 * 1024
let slabBuf = dev.makeBuffer(length: slabBytes, options: .storageModeShared)!
let sinkBuf = dev.makeBuffer(length: 64, options: .storageModeShared)!
var nU4 = UInt32(slabBytes / 16)
let nPasses = 27 // 27 * 134.2 MB = 3.62 GB (exact 2.9 GB active core + 0.56 GB bases + 0.16 GB hot deltas)

func submitGPUCorePass() -> MTLCommandBuffer {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pStream)
    enc.setBuffer(slabBuf, offset: 0, index: 0)
    enc.setBuffer(sinkBuf, offset: 0, index: 1)
    enc.setBytes(&nU4, length: 4, index: 2)
    for _ in 0..<nPasses {
        enc.dispatchThreadgroups(MTLSize(width: 1024, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    enc.endEncoding()
    cb.commit()
    return cb
}

// Warmup + GPU-only baseline
for _ in 0..<2 { submitGPUCorePass().waitUntilCompleted() }
var gpuOnlySum = 0.0
for _ in 0..<6 {
    let t0 = CFAbsoluteTimeGetCurrent()
    submitGPUCorePass().waitUntilCompleted()
    gpuOnlySum += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
}
let gpuOnlyMs = gpuOnlySum / 6.0
let gpuOnlyBW = Double(nPasses * slabBytes) / 1e6 / gpuOnlyMs
print(String(format: "\n[2] Metal GPU 3.62 GB RAM Pass ALONE: %.2f ms (%.1f GB/s DRAM -> %.1f tok/s RAM ceiling)",
             gpuOnlyMs, gpuOnlyBW, 1000.0 / gpuOnlyMs))

// 4. Simultaneous GPU 3.62 GB Pass + Async NVMe Cold-Delta Reads (using bestThreads)
print("\n[3] TRUE CONCURRENT OVERLAP: Metal GPU (3.62 GB RAM) + Async NVMe Cold Deltas (F_NOCACHE, \(bestThreads) threads):")
for (label, nMiss) in [
    ("90% RAM hit (17 misses =  53 MB)", 17),
    ("85% RAM hit (25 misses =  79 MB)", 25),
    ("80% RAM hit (34 misses = 107 MB)", 34),
    ("70% RAM hit (50 misses = 157 MB)", 50),
    ("50% RAM hit (84 misses = 264 MB)", 84),
] {
    var wallSum = 0.0, gpuSum = 0.0, ssdSum = 0.0
    let reps = 4
    for r in 0..<reps {
        let w0 = CFAbsoluteTimeGetCurrent()
        let cb = submitGPUCorePass()
        let ssdRes = runNVMeReads(count: nMiss, threads: bestThreads, seedOff: r * 17 + nMiss)
        cb.waitUntilCompleted()
        let wallMs = (CFAbsoluteTimeGetCurrent() - w0) * 1000.0
        let gMs = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
        wallSum += wallMs; gpuSum += gMs; ssdSum += ssdRes.ms
    }
    let wAvg = wallSum / Double(reps), gAvg = gpuSum / Double(reps), sAvg = ssdSum / Double(reps)
    let hiddenPct = min(100.0, (1.0 - max(0.0, wAvg - gAvg) / max(0.01, sAvg)) * 100.0)
    print(String(format: "  %@ | Wall: %5.1f ms (%4.1f t/s) | GPU: %4.1f ms | NVMe: %5.1f ms | SSD Hidden: %5.1f%%",
                 label, wAvg, 1000.0 / wAvg, gAvg, sAvg, hiddenPct))
}
