#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

// 1. Blocked B=128 Exact Scalar GPTQ for ECSQ (M rows x K cols, C = upper Cholesky of H^{-1})
//    Quantizes W_in (row-major [M, K]) in-place into Q_out [M, K] and qIdx_out [M, K] (uint8)
void gptq_ecsq_f32(
    float* W,               // [M, K] modified in-place
    const float* C,         // [K, K] upper-triangular Cholesky of H^{-1}
    const float* levels,    // [nL] sorted ascending
    int nL,
    int M, int K, int blockB,
    float* Q_out,           // [M, K]
    uint8_t* idx_out        // [M, K]
) {
    float thresh[32];
    for (int i = 0; i < nL - 1; ++i) thresh[i] = 0.5f * (levels[i] + levels[i + 1]);

    float* Err = (float*)malloc((size_t)M * (size_t)blockB * sizeof(float));

    for (int j0 = 0; j0 < K; j0 += blockB) {
        int curB = (j0 + blockB <= K) ? blockB : (K - j0);

        for (int k = 0; k < curB; ++k) {
            int col = j0 + k;
            float invC = 1.0f / C[(size_t)col * K + col];

            for (int r = 0; r < M; ++r) {
                float v = W[(size_t)r * K + col];
                int lo = 0;
                while (lo < nL - 1 && v > thresh[lo]) lo++;
                float q = levels[lo];
                Q_out[(size_t)r * K + col] = q;
                idx_out[(size_t)r * K + col] = (uint8_t)lo;
                Err[(size_t)r * curB + k] = (v - q) * invC;
            }

            // Intra-block update: W[r, j0+k+1 .. j0+curB-1] -= Err[r, k] * C[col, j0+k+1 .. j0+curB-1]
            int remIn = curB - 1 - k;
            if (remIn > 0) {
                const float* cRow = C + (size_t)col * K + (col + 1);
                for (int r = 0; r < M; ++r) {
                    float e = Err[(size_t)r * curB + k];
                    float* wRow = W + (size_t)r * K + (col + 1);
                    for (int t = 0; t < remIn; ++t) wRow[t] -= e * cRow[t];
                }
            }
        }

        // Inter-block BLAS SGEMM update: W[:, j1:K] -= Err[M, curB] @ C[j0:j1, j1:K]
        int j1 = j0 + curB;
        int remCols = K - j1;
        if (remCols > 0) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        M, remCols, curB,
                        -1.0f,
                        Err, curB,
                        C + (size_t)j0 * K + j1, K,
                        1.0f,
                        W + j1, K);
        }
    }
    free(Err);
}

// 2. Multi-threaded Pair-Symbol (V=2) Zero-Shuffle Warp-rANS v2 Encoder + Exact Verifier
//    Encodes nTiles tiles, each covering rowsPerTile consecutive rows (total stepsPerLane = rowsPerTile * (K / 64)).
//    Returns total uint32 words written into outStream, or -1 on verification error.
int64_t wrans_encode_v2(
    const uint8_t* qIdx,    // [M, K] values in 0..nL-1
    int M, int K, int nL, int rowsPerTile,
    const uint16_t* freqs,  // [nL*nL]
    const uint16_t* cdf,    // [nL*nL + 1]
    const uint16_t* lutSym, // [256] for round-trip verify
    const uint16_t* lutF,   // [256]
    const uint16_t* lutB,   // [256]
    uint16_t* outInitSt,    // [nTiles * 32]
    uint32_t* outTileOff,   // [nTiles + 1]
    uint32_t* outStream,    // caller-allocated worst-case buffer
    int64_t maxOutWords
) {
    int nTiles = M / rowsPerTile;
    int stepsPerRow = K / 64;
    int totalSteps = rowsPerTile * stepsPerRow;

    uint32_t* tileWordLens = (uint32_t*)calloc((size_t)nTiles, sizeof(uint32_t));
    uint8_t** tileBufs = (uint8_t**)calloc((size_t)nTiles, sizeof(uint8_t*));
    __block int verifyErr = 0;

    dispatch_apply((size_t)nTiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ti) {
        int r0 = (int)ti * rowsPerTile;
        uint8_t laneLens[32];
        uint8_t laneRev[32][256];
        uint16_t initSt[32];
        int totalLaneBytes = 0;

        for (int l = 0; l < 32; ++l) {
            uint32_t x = 256u;
            int cnt = 0;
            for (int st = totalSteps - 1; st >= 0; --st) {
                int rr = st / stepsPerRow;
                int t  = st % stepsPerRow;
                int c0 = (t * 32 + l) * 2;
                const uint8_t* row = qIdx + (size_t)(r0 + rr) * K;
                int sym = (int)row[c0] * nL + (int)row[c0 + 1];
                uint32_t f = freqs[sym];
                uint32_t c = cdf[sym];
                if (x >= 256u * f) {
                    laneRev[l][cnt++] = (uint8_t)(x & 0xFFu);
                    x >>= 8;
                }
                x = (x / f) * 256u + c + (x % f);
            }
            if (cnt >= 256) { verifyErr = 1; return; }
            initSt[l] = (uint16_t)x;
            laneLens[l] = (uint8_t)cnt;
            totalLaneBytes += cnt;
        }

        int rawBytes = 32 + totalLaneBytes;
        int padBytes = (rawBytes + 3) & ~3;
        uint8_t* buf = (uint8_t*)calloc((size_t)padBytes, 1);
        memcpy(buf, laneLens, 32);
        int pos = 32;
        for (int l = 0; l < 32; ++l) {
            int len = laneLens[l];
            for (int k = 0; k < len; ++k) buf[pos++] = laneRev[l][len - 1 - k];
        }

        // Fast bit-exact round-trip verification on every 16th tile
        if ((ti & 15u) == 0u) {
            int ptr = 32;
            for (int l = 0; l < 32; ++l) {
                uint32_t x = initSt[l];
                int p = ptr;
                for (int st = 0; st < totalSteps; ++st) {
                    int rr = st / stepsPerRow;
                    int t  = st % stepsPerRow;
                    int c0 = (t * 32 + l) * 2;
                    const uint8_t* row = qIdx + (size_t)(r0 + rr) * K;
                    int want = (int)row[c0] * nL + (int)row[c0 + 1];
                    uint32_t slot = x & 255u;
                    if ((int)lutSym[slot] != want) { verifyErr = 2; break; }
                    x = (x >> 8) * lutF[slot] + lutB[slot];
                    if (x < 256u) { x = (x << 8) | buf[p++]; }
                }
                if (x != 256u || p != ptr + laneLens[l]) { verifyErr = 3; break; }
                ptr += laneLens[l];
            }
        }

        memcpy(outInitSt + ti * 32, initSt, 32 * sizeof(uint16_t));
        tileBufs[ti] = buf;
        tileWordLens[ti] = (uint32_t)(padBytes / 4);
    });

    if (verifyErr != 0) {
        for (int ti = 0; ti < nTiles; ++ti) free(tileBufs[ti]);
        free(tileBufs); free(tileWordLens);
        return -verifyErr;
    }

    int64_t curWord = 0;
    for (int ti = 0; ti < nTiles; ++ti) {
        outTileOff[ti] = (uint32_t)curWord;
        uint32_t wl = tileWordLens[ti];
        if (curWord + wl > maxOutWords) { verifyErr = 4; break; }
        memcpy(outStream + curWord, tileBufs[ti], (size_t)wl * 4);
        curWord += wl;
        free(tileBufs[ti]);
    }
    outTileOff[nTiles] = (uint32_t)curWord;
    free(tileBufs); free(tileWordLens);
    return (verifyErr == 0) ? curWord : -verifyErr;
}
