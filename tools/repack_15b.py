#!/usr/bin/env python3
"""
Repack F3BM v1 (2.01 b/w all, 8.27 GB) -> F3BM v3 (2.01 b/w Attn + 1.50 b/w 8+4-bit MoE, 6.44 GB)
via exact closed-form Joint Alternating Refit on the 256x256 (c0, c1) histogram + LSQ alpha_out.
Zero training, zero overfitting, ~50s total on Apple Silicon CPU.
"""
import argparse, os, struct, time
import numpy as np

def align64(x: int) -> int:
    return (x + 63) & ~63

def align16k(x: int) -> int:
    return (x + 16383) & ~16383

def joint_refit_8plus4(cb0_orig: np.ndarray, cb1_orig: np.ndarray, H: np.ndarray, iters: int = 5):
    """
    Exact histogram-weighted alternating optimization over all 65,536 (c0, c1) pairs:
      min_{cb0, cb1_16, map[i,j] in 0..15} sum_{i,j} H[i,j] * || (cb0_orig[i]+cb1_orig[j]) - (cb0[i]+cb1_16[map[i,j]]) ||^2
    Returns: cb0_h (256,8) f16, cb1_16_h (16,8) f16, map_flat (65536,) uint8
    """
    H32 = H.astype(np.float32)
    h_flat = H32.ravel()
    w_exact = (cb0_orig[:, None, :] + cb1_orig[None, :, :]).reshape(65536, 8)  # (65536, 8) f32

    # Initialize cb1_16 via weighted k-means on the 256 cb1_orig centroids
    w1 = H32.sum(axis=0)  # (256,)
    top16 = np.argsort(w1)[-16:]
    cb1_16 = cb1_orig[top16].copy()
    cb1_n2 = np.sum(cb1_orig * cb1_orig, axis=1, keepdims=True)
    for _ in range(12):
        c2 = np.sum(cb1_16 * cb1_16, axis=1)[None, :]
        d2 = cb1_n2 + c2 - 2.0 * (cb1_orig @ cb1_16.T)
        a = np.argmin(d2, axis=1)
        for k in range(16):
            m = (a == k)
            if m.any():
                wk = w1[m]
                s = float(wk.sum())
                if s > 0:
                    cb1_16[k] = (cb1_orig[m] * wk[:, None]).sum(axis=0) / s

    cb0 = cb0_orig.copy()
    row_sum = np.maximum(H32.sum(axis=1, keepdims=True), 1.0)  # (256, 1)

    for _ in range(iters):
        # 1. Optimal 4-bit assignment map[i, j] in 0..15 for every (i, j) pair
        res = w_exact - np.repeat(cb0, 256, axis=0)  # (65536, 8)
        c2 = np.sum(cb1_16 * cb1_16, axis=1)[None, :]
        d2 = c2 - 2.0 * (res @ cb1_16.T)             # (65536, 16)
        k_map = np.argmin(d2, axis=1).astype(np.uint8)

        # 2. Exact weighted update of cb1_16 (16, 8)
        for k in range(16):
            m = (k_map == k)
            if m.any():
                wk = h_flat[m]
                s = float(wk.sum())
                if s > 0:
                    cb1_16[k] = (res[m] * wk[:, None]).sum(axis=0) / s

        # 3. Exact weighted update of cb0 (256, 8)
        diff = (w_exact - cb1_16[k_map]).reshape(256, 256, 8)
        cb0 = (diff * H32[:, :, None]).sum(axis=1) / row_sum

    # Final FP16 quantization + exact final k_map against FP16 centroids
    cb0_h = cb0.astype(np.float16)
    cb1_16_h = cb1_16.astype(np.float16)
    v0 = cb0_h.astype(np.float32)
    v1 = cb1_16_h.astype(np.float32)
    res = w_exact - np.repeat(v0, 256, axis=0)
    d2 = np.sum(v1 * v1, axis=1)[None, :] - 2.0 * (res @ v1.T)
    k_map = np.argmin(d2, axis=1).astype(np.uint8)
    return cb0_h, cb1_16_h, k_map

def pack_nibbles(k4: np.ndarray) -> np.ndarray:
    # k4: (..., 4) uint8 in 0..15 -> (...) uint16
    return (
        k4[..., 0].astype(np.uint16)
        | (k4[..., 1].astype(np.uint16) << 4)
        | (k4[..., 2].astype(np.uint16) << 8)
        | (k4[..., 3].astype(np.uint16) << 12)
    )

def refit_shared_15b(codes_u8: np.ndarray, cb_fp16: np.ndarray, ao_fp16: np.ndarray):
    # codes_u8: (n_exp, nc4, out_f, 4, 2)
    c0 = np.ascontiguousarray(codes_u8[..., 0])
    c1 = np.ascontiguousarray(codes_u8[..., 1])
    cb0_o = cb_fp16[0].astype(np.float32)
    cb1_o = cb_fp16[1].astype(np.float32)

    pair = (c0.astype(np.int32).ravel() << 8) | c1.astype(np.int32).ravel()
    H = np.bincount(pair, minlength=65536).reshape(256, 256)
    cb0_h, cb1_16_h, k_map = joint_refit_8plus4(cb0_o, cb1_o, H, iters=5)

    # Exact per-row LSQ alpha_out via 65,536-entry dot tables
    u = (cb0_o[:, None, :] + cb1_o[None, :, :]).reshape(65536, 8)
    v = np.repeat(cb0_h.astype(np.float32), 256, axis=0) + cb1_16_h.astype(np.float32)[k_map]
    D_uv = np.sum(u * v, axis=1)
    D_vv = np.sum(v * v, axis=1)
    D_uu = np.sum(u * u, axis=1)

    n_exp, nc4, out_f, _ = c0.shape
    uv = D_uv[pair].reshape(n_exp, nc4, out_f, 4).sum(axis=(1, 3), dtype=np.float64)
    vv = D_vv[pair].reshape(n_exp, nc4, out_f, 4).sum(axis=(1, 3), dtype=np.float64)
    uu = D_uu[pair].reshape(n_exp, nc4, out_f, 4).sum(axis=(1, 3), dtype=np.float64)

    scale = np.clip(np.where(vv > 1e-12, uv / np.maximum(vv, 1e-12), 1.0), 0.25, 4.0)
    new_ao = (ao_fp16.astype(np.float32) * scale.astype(np.float32)).astype(np.float16)

    c1_nib = pack_nibbles(k_map[pair].reshape(n_exp, nc4, out_f, 4))
    cb_272 = np.concatenate([cb0_h, cb1_16_h], axis=0)  # (272, 8) f16
    cos = float(np.sum(uv) / np.sqrt(max(float(np.sum(uu)) * float(np.sum(vv)), 1e-12)))
    return c0, c1_nib, cb_272, new_ao, cos

def refit_per_expert_15b(codes_u8: np.ndarray, cb_fp16: np.ndarray, ao_fp16: np.ndarray):
    n_exp, nc4, out_f, _, _ = codes_u8.shape
    c0_all = np.empty((n_exp, nc4, out_f, 4), dtype=np.uint8)
    c1_all = np.empty((n_exp, nc4, out_f), dtype=np.uint16)
    cb_all = np.empty((n_exp, 272, 8), dtype=np.float16)
    ao_all = np.empty((n_exp, out_f), dtype=np.float16)
    uv_tot = uu_tot = vv_tot = 0.0

    for e in range(n_exp):
        c0 = np.ascontiguousarray(codes_u8[e, ..., 0])
        c1 = np.ascontiguousarray(codes_u8[e, ..., 1])
        cb0_o = cb_fp16[e, 0].astype(np.float32)
        cb1_o = cb_fp16[e, 1].astype(np.float32)

        pair = (c0.astype(np.int32).ravel() << 8) | c1.astype(np.int32).ravel()
        H = np.bincount(pair, minlength=65536).reshape(256, 256)
        cb0_h, cb1_16_h, k_map = joint_refit_8plus4(cb0_o, cb1_o, H, iters=4)

        u = (cb0_o[:, None, :] + cb1_o[None, :, :]).reshape(65536, 8)
        v = np.repeat(cb0_h.astype(np.float32), 256, axis=0) + cb1_16_h.astype(np.float32)[k_map]
        D_uv = np.sum(u * v, axis=1)
        D_vv = np.sum(v * v, axis=1)
        D_uu = np.sum(u * u, axis=1)

        uv = D_uv[pair].reshape(nc4, out_f, 4).sum(axis=(0, 2), dtype=np.float64)
        vv = D_vv[pair].reshape(nc4, out_f, 4).sum(axis=(0, 2), dtype=np.float64)
        uu = D_uu[pair].reshape(nc4, out_f, 4).sum(axis=(0, 2), dtype=np.float64)

        scale = np.clip(np.where(vv > 1e-12, uv / np.maximum(vv, 1e-12), 1.0), 0.25, 4.0)
        c0_all[e] = c0
        c1_all[e] = pack_nibbles(k_map[pair].reshape(nc4, out_f, 4))
        cb_all[e, :256] = cb0_h
        cb_all[e, 256:] = cb1_16_h
        ao_all[e] = (ao_fp16[e].astype(np.float32) * scale.astype(np.float32)).astype(np.float16)
        uv_tot += float(np.sum(uv)); uu_tot += float(np.sum(uu)); vv_tot += float(np.sum(vv))

    cos = uv_tot / np.sqrt(max(uu_tot * vv_tot, 1e-12))
    return c0_all, c1_all, cb_all, ao_all, cos

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="Input F3BM v1 file")
    ap.add_argument("dst", help="Output F3BM v3 (1.50 b/w 8+4-bit MoE) file")
    args = ap.parse_args()

    t0 = time.time()
    with open(args.src, "rb") as fin:
        hdr = bytearray(fin.read(256))
        assert hdr[:4] == b"F3BM", f"Bad magic: {hdr[:4]}"
        u32 = struct.unpack_from("<15I", hdr, 4)
        ver, nL, d, qOut, kvOut, nHeads, nKv, hd, nExp, topK, inter, V, normTopk, nRef, _ = u32
        assert ver == 1, f"Expected F3BM v1, got v{ver}"
        u64 = struct.unpack_from("<9Q", hdr, 80)
        offLayers, layerStrideV1 = u64[7], u64[8]

        cur = 0
        def nxt(nb):
            nonlocal cur
            s = align64(cur); cur = s + nb; return s

        _ = nxt(d*4), nxt(d*4), nxt(hd*4), nxt(hd*4), nxt(nExp*d*2)
        for oc, ic in [(qOut, d), (kvOut, d), (kvOut, d), (d, qOut)]:
            _ = nxt((ic//32)*oc*8), nxt(2*256*8*2), nxt(ic*2), nxt(oc*2)
        attn_end = cur

        g_u2 = (d // 32) * inter
        d_u2 = (inter // 32) * d
        oGCodes1 = nxt(nExp*g_u2*8); oGCb1 = nxt(2*256*8*2); oGIx1 = nxt(d*2); oGAo1 = nxt(nExp*inter*2)
        oUCodes1 = nxt(nExp*g_u2*8); oUCb1 = nxt(2*256*8*2); oUIx1 = nxt(d*2); oUAo1 = nxt(nExp*inter*2)
        oDnCodes1 = nxt(nExp*d_u2*8); oDnCb1 = nxt(nExp*2*256*8*2); oDnIx1 = nxt(nExp*inter*2); oDnAo1 = nxt(nExp*d*2)
        assert align16k(cur) == layerStrideV1

        cur3 = attn_end
        def nxt3(nb):
            nonlocal cur3
            s = align64(cur3); cur3 = s + nb; return s
        oGC0 = nxt3(nExp*g_u2*4); oGC1 = nxt3(nExp*g_u2*2); oGCb3 = nxt3(272*8*2); oGIx3 = nxt3(d*2); oGAo3 = nxt3(nExp*inter*2)
        oUC0 = nxt3(nExp*g_u2*4); oUC1 = nxt3(nExp*g_u2*2); oUCb3 = nxt3(272*8*2); oUIx3 = nxt3(d*2); oUAo3 = nxt3(nExp*inter*2)
        oDC0 = nxt3(nExp*d_u2*4); oDC1 = nxt3(nExp*d_u2*2); oDCb3 = nxt3(nExp*272*8*2); oDIx3 = nxt3(nExp*inter*2); oDAo3 = nxt3(nExp*d*2)
        layerStrideV3 = align16k(cur3)

        fileSizeV1 = os.path.getsize(args.src)
        layersEndV1 = offLayers + nL * layerStrideV1
        layersEndV3 = offLayers + nL * layerStrideV3
        tailBytes = fileSizeV1 - layersEndV1
        delta = layersEndV3 - layersEndV1
        est_gb = (layersEndV3 + tailBytes) / 1e9
        print(f"Repacking F3BM v1 -> v3 (2.01 b/w Attn + 1.50 b/w 8+4-bit MoE Experts)")
        print(f"  Model: {nL}L d={d} E={nExp}(top-{topK}) inter={inter} | Layer: {layerStrideV1/1e6:.2f} -> {layerStrideV3/1e6:.2f} MB | Output: {est_gb:.2f} GB")

        with open(args.dst, "wb") as fout:
            fin.seek(0)
            fout.write(fin.read(offLayers))
            fout.seek(4)
            fout.write(struct.pack("<I", 3))
            new_u64 = [u64[i] + delta if u64[i] >= layersEndV1 else u64[i] for i in range(7)] + [offLayers, layerStrideV3]
            fout.seek(80)
            fout.write(struct.pack("<9Q", *new_u64))
            fout.seek(offLayers)

            cos_g_all, cos_u_all, cos_d_all = [], [], []
            for l in range(nL):
                tl = time.time()
                fin.seek(offLayers + l * layerStrideV1)
                raw = memoryview(fin.read(layerStrideV1))
                out = bytearray(layerStrideV3)
                out[:attn_end] = raw[:attn_end]

                gc = np.frombuffer(raw[oGCodes1 : oGCodes1 + nExp*g_u2*8], dtype=np.uint8).reshape(nExp, d//32, inter, 4, 2)
                gcb = np.frombuffer(raw[oGCb1 : oGCb1 + 2*256*8*2], dtype=np.float16).reshape(2, 256, 8)
                gao = np.frombuffer(raw[oGAo1 : oGAo1 + nExp*inter*2], dtype=np.float16).reshape(nExp, inter)
                gc0, gc1, gcb3, gao3, cg = refit_shared_15b(gc, gcb, gao)
                out[oGC0 : oGC0 + gc0.nbytes] = gc0.tobytes()
                out[oGC1 : oGC1 + gc1.nbytes] = gc1.tobytes()
                out[oGCb3 : oGCb3 + gcb3.nbytes] = gcb3.tobytes()
                out[oGIx3 : oGIx3 + d*2] = raw[oGIx1 : oGIx1 + d*2]
                out[oGAo3 : oGAo3 + gao3.nbytes] = gao3.tobytes()

                uc = np.frombuffer(raw[oUCodes1 : oUCodes1 + nExp*g_u2*8], dtype=np.uint8).reshape(nExp, d//32, inter, 4, 2)
                ucb = np.frombuffer(raw[oUCb1 : oUCb1 + 2*256*8*2], dtype=np.float16).reshape(2, 256, 8)
                uao = np.frombuffer(raw[oUAo1 : oUAo1 + nExp*inter*2], dtype=np.float16).reshape(nExp, inter)
                uc0, uc1, ucb3, uao3, cu = refit_shared_15b(uc, ucb, uao)
                out[oUC0 : oUC0 + uc0.nbytes] = uc0.tobytes()
                out[oUC1 : oUC1 + uc1.nbytes] = uc1.tobytes()
                out[oUCb3 : oUCb3 + ucb3.nbytes] = ucb3.tobytes()
                out[oUIx3 : oUIx3 + d*2] = raw[oUIx1 : oUIx1 + d*2]
                out[oUAo3 : oUAo3 + uao3.nbytes] = uao3.tobytes()

                dc = np.frombuffer(raw[oDnCodes1 : oDnCodes1 + nExp*d_u2*8], dtype=np.uint8).reshape(nExp, inter//32, d, 4, 2)
                dcb = np.frombuffer(raw[oDnCb1 : oDnCb1 + nExp*2*256*8*2], dtype=np.float16).reshape(nExp, 2, 256, 8)
                dao = np.frombuffer(raw[oDnAo1 : oDnAo1 + nExp*d*2], dtype=np.float16).reshape(nExp, d)
                dc0, dc1, dcb3, dao3, cd = refit_per_expert_15b(dc, dcb, dao)
                out[oDC0 : oDC0 + dc0.nbytes] = dc0.tobytes()
                out[oDC1 : oDC1 + dc1.nbytes] = dc1.tobytes()
                out[oDCb3 : oDCb3 + dcb3.nbytes] = dcb3.tobytes()
                out[oDIx3 : oDIx3 + nExp*inter*2] = raw[oDnIx1 : oDnIx1 + nExp*inter*2]
                out[oDAo3 : oDAo3 + dao3.nbytes] = dao3.tobytes()

                fout.write(out)
                cos_g_all.append(cg); cos_u_all.append(cu); cos_d_all.append(cd)
                if l % 8 == 0 or l == nL - 1:
                    print(f"  Layer {l:2d}/{nL-1} | 1.50b vs 2b Cos: G={cg:.4f} U={cu:.4f} D={cd:.4f} | {time.time()-tl:.2f}s", flush=True)

            fin.seek(layersEndV1)
            rem = tailBytes
            while rem > 0:
                chunk = fin.read(min(rem, 16 * 1024 * 1024))
                fout.write(chunk)
                rem -= len(chunk)

    sz = os.path.getsize(args.dst) / 1e9
    print(f"DONE in {time.time()-t0:.1f}s -> {args.dst} ({sz:.2f} GB) | Avg Cos: G={np.mean(cos_g_all):.4f} U={np.mean(cos_u_all):.4f} D={np.mean(cos_d_all):.4f}")

if __name__ == "__main__":
    main()
