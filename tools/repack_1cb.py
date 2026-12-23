#!/usr/bin/env python3
"""
Repack an F3BM v1 (2.01 b/w all) model into F3BM v2 (2.01 b/w Attention + 1.01 b/w MoE Experts)
with exact closed-form conditional-mean centroid refit + per-row LSQ alpha_out rescaling.
Zero re-download required; processes one layer at a time (<400 MB RAM).
"""
import argparse, os, struct, sys, time
import numpy as np

def align64(x: int) -> int:
    return (x + 63) & ~63

def align16k(x: int) -> int:
    return (x + 16383) & ~16383

def refit_shared_1cb(codes_u8: np.ndarray, cb_fp16: np.ndarray, ao_fp16: np.ndarray):
    """
    codes_u8: (n_exp, nc4, out_f, 4, 2) uint8 -> [..., 0]=c0, [..., 1]=c1
    cb_fp16 : (2, 256, 8) float16
    ao_fp16 : (n_exp, out_f) float16
    Returns : (c0_packed_u8, new_cb0_fp16, new_ao_fp16, cos_sim)
    """
    c0 = np.ascontiguousarray(codes_u8[..., 0])
    c1 = np.ascontiguousarray(codes_u8[..., 1])
    cb0 = cb_fp16[0].astype(np.float32)  # (256, 8)
    cb1 = cb_fp16[1].astype(np.float32)  # (256, 8)

    # 1. Closed-form conditional-mean centroid refit via 256x256 joint histogram
    pair = (c0.astype(np.int32).ravel() << 8) | c1.astype(np.int32).ravel()
    H = np.bincount(pair, minlength=65536).reshape(256, 256).astype(np.float64)
    cnt = np.maximum(H.sum(axis=1, keepdims=True), 1.0)
    new_cb0 = (cb0 + (H @ cb1) / cnt).astype(np.float32)
    new_cb0_h = new_cb0.astype(np.float16)
    v_cb = new_cb0_h.astype(np.float32)  # account for fp16 quantization of new_cb0

    # 2. Exact per-row MSE-optimal alpha_out rescaling via 256x256 dot tables
    # u = cb0[i] + cb1[j], v = v_cb[i]
    dot_cb0_v = np.sum(cb0 * v_cb, axis=1)                # (256,)
    dot_cb1_v = v_cb @ cb1.T                              # (256, 256): [i, j] = v_cb[i] . cb1[j]
    D_uv = (dot_cb0_v[:, None] + dot_cb1_v).ravel()       # (65536,)
    D_vv = np.sum(v_cb * v_cb, axis=1)                    # (256,)
    dot_cb0_cb1 = cb0 @ cb1.T
    D_uu = (np.sum(cb0 * cb0, axis=1)[:, None] + np.sum(cb1 * cb1, axis=1)[None, :] + 2.0 * dot_cb0_cb1).ravel()

    n_exp, nc4, out_f, _ = c0.shape
    uv = D_uv[pair].reshape(n_exp, nc4, out_f, 4).sum(axis=(1, 3), dtype=np.float64)
    vv = D_vv[c0.ravel()].reshape(n_exp, nc4, out_f, 4).sum(axis=(1, 3), dtype=np.float64)
    uu = D_uu[pair].reshape(n_exp, nc4, out_f, 4).sum(axis=(1, 3), dtype=np.float64)

    scale = np.where(vv > 1e-12, uv / np.maximum(vv, 1e-12), 1.0)
    scale = np.clip(scale, 0.25, 4.0)
    new_ao = (ao_fp16.astype(np.float32) * scale.astype(np.float32)).astype(np.float16)

    cos = float(np.sum(uv) / np.sqrt(max(float(np.sum(uu)) * float(np.sum(vv)), 1e-12)))
    return c0, new_cb0_h, new_ao, cos

def refit_per_expert_1cb(codes_u8: np.ndarray, cb_fp16: np.ndarray, ao_fp16: np.ndarray):
    """
    codes_u8: (n_exp, nc4, out_f, 4, 2) uint8
    cb_fp16 : (n_exp, 2, 256, 8) float16
    ao_fp16 : (n_exp, out_f) float16
    """
    n_exp, nc4, out_f, _, _ = codes_u8.shape
    c0_all = np.empty((n_exp, nc4, out_f, 4), dtype=np.uint8)
    new_cb_all = np.empty((n_exp, 256, 8), dtype=np.float16)
    new_ao_all = np.empty((n_exp, out_f), dtype=np.float16)
    uv_tot = uu_tot = vv_tot = 0.0

    for e in range(n_exp):
        c0 = np.ascontiguousarray(codes_u8[e, ..., 0])
        c1 = np.ascontiguousarray(codes_u8[e, ..., 1])
        cb0 = cb_fp16[e, 0].astype(np.float32)
        cb1 = cb_fp16[e, 1].astype(np.float32)

        pair = (c0.astype(np.int32).ravel() << 8) | c1.astype(np.int32).ravel()
        H = np.bincount(pair, minlength=65536).reshape(256, 256).astype(np.float64)
        cnt = np.maximum(H.sum(axis=1, keepdims=True), 1.0)
        new_cb0_h = (cb0 + (H @ cb1) / cnt).astype(np.float16)
        v_cb = new_cb0_h.astype(np.float32)

        D_uv = (np.sum(cb0 * v_cb, axis=1)[:, None] + (v_cb @ cb1.T)).ravel()
        D_vv = np.sum(v_cb * v_cb, axis=1)
        D_uu = (np.sum(cb0 * cb0, axis=1)[:, None] + np.sum(cb1 * cb1, axis=1)[None, :] + 2.0 * (cb0 @ cb1.T)).ravel()

        uv = D_uv[pair].reshape(nc4, out_f, 4).sum(axis=(0, 2), dtype=np.float64)
        vv = D_vv[c0.ravel()].reshape(nc4, out_f, 4).sum(axis=(0, 2), dtype=np.float64)
        uu = D_uu[pair].reshape(nc4, out_f, 4).sum(axis=(0, 2), dtype=np.float64)

        scale = np.clip(np.where(vv > 1e-12, uv / np.maximum(vv, 1e-12), 1.0), 0.25, 4.0)
        c0_all[e] = c0
        new_cb_all[e] = new_cb0_h
        new_ao_all[e] = (ao_fp16[e].astype(np.float32) * scale.astype(np.float32)).astype(np.float16)
        uv_tot += float(np.sum(uv)); uu_tot += float(np.sum(uu)); vv_tot += float(np.sum(vv))

    cos = uv_tot / np.sqrt(max(uu_tot * vv_tot, 1e-12))
    return c0_all, new_cb_all, new_ao_all, cos

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="Input F3BM v1 file")
    ap.add_argument("dst", help="Output F3BM v2 (1.01 b/w MoE) file")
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

        # Compute v1 intra-layer offsets
        cur = 0
        def nxt(nb):
            nonlocal cur
            s = align64(cur); cur = s + nb; return s

        _ = nxt(d*4), nxt(d*4), nxt(hd*4), nxt(hd*4)
        _ = nxt(nExp*d*2)
        for oc, ic in [(qOut, d), (kvOut, d), (kvOut, d), (d, qOut)]:
            _ = nxt((ic//32)*oc*8), nxt(2*256*8*2), nxt(ic*2), nxt(oc*2)
        attn_end = cur

        g_u2 = (d // 32) * inter
        d_u2 = (inter // 32) * d
        oGCodes1 = nxt(nExp*g_u2*8); oGCb1 = nxt(2*256*8*2); oGIx1 = nxt(d*2); oGAo1 = nxt(nExp*inter*2)
        oUCodes1 = nxt(nExp*g_u2*8); oUCb1 = nxt(2*256*8*2); oUIx1 = nxt(d*2); oUAo1 = nxt(nExp*inter*2)
        oDnCodes1 = nxt(nExp*d_u2*8); oDnCb1 = nxt(nExp*2*256*8*2); oDnIx1 = nxt(nExp*inter*2); oDnAo1 = nxt(nExp*d*2)
        assert align16k(cur) == layerStrideV1, f"Layer stride mismatch: {align16k(cur)} vs {layerStrideV1}"

        # Compute v2 intra-layer offsets (1-codebook MoE = uint codes + 1*256*8*2 cb)
        cur2 = attn_end
        def nxt2(nb):
            nonlocal cur2
            s = align64(cur2); cur2 = s + nb; return s
        oGCodes2 = nxt2(nExp*g_u2*4); oGCb2 = nxt2(1*256*8*2); oGIx2 = nxt2(d*2); oGAo2 = nxt2(nExp*inter*2)
        oUCodes2 = nxt2(nExp*g_u2*4); oUCb2 = nxt2(1*256*8*2); oUIx2 = nxt2(d*2); oUAo2 = nxt2(nExp*inter*2)
        oDnCodes2 = nxt2(nExp*d_u2*4); oDnCb2 = nxt2(nExp*1*256*8*2); oDnIx2 = nxt2(nExp*inter*2); oDnAo2 = nxt2(nExp*d*2)
        layerStrideV2 = align16k(cur2)

        fileSizeV1 = os.path.getsize(args.src)
        layersEndV1 = offLayers + nL * layerStrideV1
        layersEndV2 = offLayers + nL * layerStrideV2
        tailBytes = fileSizeV1 - layersEndV1
        delta = layersEndV2 - layersEndV1
        est_gb = (layersEndV2 + tailBytes) / 1e9
        print(f"Repacking F3BM v1 -> v2 (2.01 b/w Attn + 1.01 b/w MoE Experts)")
        print(f"  Model: {nL}L d={d} E={nExp}(top-{topK}) inter={inter} | Layer: {layerStrideV1/1e6:.2f} MB -> {layerStrideV2/1e6:.2f} MB | Tail: {tailBytes/1e6:.1f} MB | Output: {est_gb:.2f} GB")

        with open(args.dst, "wb") as fout:
            fin.seek(0)
            fout.write(fin.read(offLayers))
            fout.seek(4)
            fout.write(struct.pack("<I", 2))
            new_u64 = [u64[i] + delta if u64[i] >= layersEndV1 else u64[i] for i in range(7)] + [offLayers, layerStrideV2]
            fout.seek(80)
            fout.write(struct.pack("<9Q", *new_u64))
            fout.seek(offLayers)

            cos_g_all, cos_u_all, cos_d_all = [], [], []
            for l in range(nL):
                tl = time.time()
                fin.seek(offLayers + l * layerStrideV1)
                raw = memoryview(fin.read(layerStrideV1))
                out = bytearray(layerStrideV2)

                # Copy norms + router + Q/K/V/O verbatim
                out[:attn_end] = raw[:attn_end]

                # Gate (shared codebook)
                gc = np.frombuffer(raw[oGCodes1 : oGCodes1 + nExp*g_u2*8], dtype=np.uint8).reshape(nExp, d//32, inter, 4, 2)
                gcb = np.frombuffer(raw[oGCb1 : oGCb1 + 2*256*8*2], dtype=np.float16).reshape(2, 256, 8)
                gao = np.frombuffer(raw[oGAo1 : oGAo1 + nExp*inter*2], dtype=np.float16).reshape(nExp, inter)
                gc2, gcb2, gao2, cg = refit_shared_1cb(gc, gcb, gao)
                out[oGCodes2 : oGCodes2 + gc2.nbytes] = gc2.tobytes()
                out[oGCb2 : oGCb2 + gcb2.nbytes] = gcb2.tobytes()
                out[oGIx2 : oGIx2 + d*2] = raw[oGIx1 : oGIx1 + d*2]
                out[oGAo2 : oGAo2 + gao2.nbytes] = gao2.tobytes()

                # Up (shared codebook)
                uc = np.frombuffer(raw[oUCodes1 : oUCodes1 + nExp*g_u2*8], dtype=np.uint8).reshape(nExp, d//32, inter, 4, 2)
                ucb = np.frombuffer(raw[oUCb1 : oUCb1 + 2*256*8*2], dtype=np.float16).reshape(2, 256, 8)
                uao = np.frombuffer(raw[oUAo1 : oUAo1 + nExp*inter*2], dtype=np.float16).reshape(nExp, inter)
                uc2, ucb2, uao2, cu = refit_shared_1cb(uc, ucb, uao)
                out[oUCodes2 : oUCodes2 + uc2.nbytes] = uc2.tobytes()
                out[oUCb2 : oUCb2 + ucb2.nbytes] = ucb2.tobytes()
                out[oUIx2 : oUIx2 + d*2] = raw[oUIx1 : oUIx1 + d*2]
                out[oUAo2 : oUAo2 + uao2.nbytes] = uao2.tobytes()

                # Down (per-expert codebook)
                dc = np.frombuffer(raw[oDnCodes1 : oDnCodes1 + nExp*d_u2*8], dtype=np.uint8).reshape(nExp, inter//32, d, 4, 2)
                dcb = np.frombuffer(raw[oDnCb1 : oDnCb1 + nExp*2*256*8*2], dtype=np.float16).reshape(nExp, 2, 256, 8)
                dao = np.frombuffer(raw[oDnAo1 : oDnAo1 + nExp*d*2], dtype=np.float16).reshape(nExp, d)
                dc2, dcb2, dao2, cd = refit_per_expert_1cb(dc, dcb, dao)
                out[oDnCodes2 : oDnCodes2 + dc2.nbytes] = dc2.tobytes()
                out[oDnCb2 : oDnCb2 + dcb2.nbytes] = dcb2.tobytes()
                out[oDnIx2 : oDnIx2 + nExp*inter*2] = raw[oDnIx1 : oDnIx1 + nExp*inter*2]
                out[oDnAo2 : oDnAo2 + dao2.nbytes] = dao2.tobytes()

                fout.write(out)
                cos_g_all.append(cg); cos_u_all.append(cu); cos_d_all.append(cd)
                if l % 8 == 0 or l == nL - 1:
                    print(f"  Layer {l:2d}/{nL-1} | 1-cb vs 2-cb Cos: G={cg:.4f} U={cu:.4f} D={cd:.4f} | {time.time()-tl:.2f}s", flush=True)

            # Copy tail (emb, lm_head, fnorm, ref, vocab) verbatim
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
