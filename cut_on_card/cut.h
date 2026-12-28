// Where a traced sheet runs through the scan and what the 21 layers around it hold: the arithmetic of sheetcut.py (window) and quick_cut.py (need, sampl), number for number.
// The same lines run on the card (cut.cu) and on the processor (cut_cpu.cpp). Compile without fused multiply-add (-fmad=false, -ffp-contract=off): the few fused steps cv2 takes are written out as fmaf.
#pragma once
#include <math.h>
#include <stdint.h>
#ifdef __CUDACC__
#define HD __host__ __device__ inline __attribute__((always_inline))
#else
#define HD inline __attribute__((always_inline))
#endif
struct Vol { int sh[3], lo[3], n[3], s; const int* at; const uint8_t* pool; };          // scan's size; box of blocks (1 << s voxels wide) the window lies in; per block its place in the pool, -1: nothing stored there
struct Win { int y0, x0, h, w, tail, rows, cols, ne; float shift; const float* g; };     // window; from column `tail` on cv2 adds in another order; sheet every 8 voxels: 7 grids: papyrus there, normal z y x, place z y x
// one value of a grid enlarged 8 times, as cv2.remap(INTER_LINEAR) gives it: vector path (fused, last corner first), and the row's end that does not fill a vector (four products, added one by one)
HD float up(const float* g, int cols, int y, int x, bool tail) {
    float b = (y & 7) * .125f, a = (x & 7) * .125f, w00 = (1 - b) * (1 - a), w01 = (1 - b) * a, w10 = b * (1 - a), w11 = b * a; const float* p = g + (long)(y >> 3) * cols + (x >> 3); float p00 = p[0], p01 = p[1], p10 = p[cols], p11 = p[cols + 1];
    if (tail) { float s = p00 * w00; s = s + p01 * w01; s = s + p10 * w10; return s + p11 * w11; }
    return fmaf(p00, w00, fmaf(p01, w01, fmaf(p10, w10, p11 * w11)));
}
HD bool surface(const Win& W, int y, int x, double* A, double* B) {
    bool t = x >= W.tail; long m = (long)W.rows * W.cols; y += W.y0; x += W.x0; if (!(up(W.g, W.cols, y, x, t) > .999f)) return false;
    float N[3]; for (int i = 0; i < 3; i++) N[i] = up(W.g + m * (1 + i), W.cols, y, x, t);
    float r = N[0] * N[0]; r = r + N[1] * N[1]; r = sqrtf(r + N[2] * N[2]); if (!(r > .7f)) return false;
    for (int i = 0; i < 3; i++) { float n = N[i] / r, p = up(W.g + m * (4 + i), W.cols, y, x, t); float q = n * W.shift; A[i] = p + q; B[i] = n; }
    return true;
}
struct At { int z, y, x; float fz, fy, fx; };
HD bool where(const Vol& V, const double* A, const double* B, double e, At& p) {
    double a = e * B[0], b = e * B[1], c = e * B[2]; p.fz = (float)(A[0] + a); p.fy = (float)(A[1] + b); p.fx = (float)(A[2] + c); p.z = (int)floorf(p.fz); p.y = (int)floorf(p.fy); p.x = (int)floorf(p.fx);
    return !(p.z < 0 || p.y < 0 || p.x < 0 || p.z + 1 >= V.sh[0] || p.y + 1 >= V.sh[1] || p.x + 1 >= V.sh[2]);
}
HD long block(const Vol& V, int z, int y, int x) { return ((long)((z >> V.s) - V.lo[0]) * V.n[1] + ((y >> V.s) - V.lo[1])) * V.n[2] + ((x >> V.s) - V.lo[2]); }
// the blocks the layers of one place read. In float32, which is quick on the card, with 1/64 voxel of room on both sides so that no block can be missed (now and then one too many); near the scan's edge as exactly as value() goes
HD void mark(const Vol& V, const double* A, const double* B, const double* E, int ne, uint8_t* K) {
    long last = -1; const float r = 1.f / 64; float a[3], d[3]; for (int i = 0; i < 3; i++) a[i] = (float)A[i], d[i] = (float)B[i];
    for (int l = 0; l < ne; l++) { float e = (float)E[l], z = fmaf(e, d[0], a[0]), y = fmaf(e, d[1], a[1]), x = fmaf(e, d[2], a[2]);
        if (z >= 1 && y >= 1 && x >= 1 && z + 2 < V.sh[0] && y + 2 < V.sh[1] && x + 2 < V.sh[2] && z < 65536 && y < 65536 && x < 65536) {
            int z0 = (int)(z - r), y0 = (int)(y - r), x0 = (int)(x - r), z1 = (int)(z + 1 + r), y1 = (int)(y + 1 + r), x1 = (int)(x + 1 + r); long p = block(V, z0, y0, x0), q = block(V, z1, y1, x1); if (p == q) { if (p != last && !K[p]) K[p] = 1; last = p; continue; }
            for (int k = 0; k < 8; k++) { long g = block(V, k & 4 ? z1 : z0, k & 2 ? y1 : y0, k & 1 ? x1 : x0); if (!K[g]) K[g] = 1; } continue; }
        At p; if (!where(V, A, B, E[l], p)) continue; long a = block(V, p.z, p.y, p.x), b = block(V, p.z + 1, p.y + 1, p.x + 1); if (a == b) { if (a != last && !K[a]) K[a] = 1; last = a; continue; } for (int k = 0; k < 8; k++) { long q = block(V, p.z + (k >> 2), p.y + (k >> 1 & 1), p.x + (k & 1)); if (!K[q]) K[q] = 1; } }
}
HD uint8_t value(const Vol& V, const double* A, const double* B, double e) {
    At p; if (!where(V, A, B, e, p)) return 0; int m = (1 << V.s) - 1, s = V.s; long a = block(V, p.z, p.y, p.x), b = block(V, p.z + 1, p.y + 1, p.x + 1); bool one = a == b; int j0 = V.at[a]; if (one && j0 < 0) return 0;
    if (p.z >= 1024 && p.y >= 1024 && p.x >= 1024 && p.z < 1 << 23 && p.y < 1 << 23 && p.x < 1 << 23) {
        // from 1024 on a float32 place is a whole number of 1/8192: the weighted sum in float64 is then exact, and the same sum in whole numbers (of 2^-39) gives the same value, much quicker on the card
        int Z = (int)((p.fz - (float)p.z) * 8192.f), Y = (int)((p.fy - (float)p.y) * 8192.f), X = (int)((p.fx - (float)p.x) * 8192.f), h[4];
        if (one) { const uint8_t* q = V.pool + (((long)j0 << 3 * s) + ((((long)(p.z & m) << s) + (p.y & m)) << s) + (p.x & m)); long n = 1l << s, N = n << s; for (int k = 0; k < 4; k++) { const uint8_t* t = q + (k & 1 ? n : 0) + (k & 2 ? N : 0); int c0 = t[0], c1 = t[1]; h[k] = (c0 << 13) + (c1 - c0) * X; } }
        else { int c[8]; for (int k = 0; k < 8; k++) { int z = p.z + (k >> 2), y = p.y + (k >> 1 & 1), x = p.x + (k & 1), j = V.at[block(V, z, y, x)]; c[k] = j < 0 ? 0 : V.pool[((long)j << 3 * s) + ((((long)(z & m) << s) + (y & m)) << s) + (x & m)]; } for (int k = 0; k < 4; k++) h[k] = (c[2 * k] << 13) + (c[2 * k + 1] - c[2 * k]) * X; }
        int64_t u = ((int64_t)h[0] << 13) + (int64_t)(h[1] - h[0]) * Y, w = ((int64_t)h[2] << 13) + (int64_t)(h[3] - h[2]) * Y, v = (u << 13) + (w - u) * Z; v = (v + (1ll << 38)) >> 39; return (uint8_t)(v < 255 ? v : 255);
    }
    double Z[2] = {1 - fabs((double)p.fz - p.z), 1 - fabs((double)p.fz - (p.z + 1))}, Y[2] = {1 - fabs((double)p.fy - p.y), 1 - fabs((double)p.fy - (p.y + 1))}, X[2] = {1 - fabs((double)p.fx - p.x), 1 - fabs((double)p.fx - (p.x + 1))}, v = 0;
    for (int k = 0; k < 8; k++) { int z = p.z + (k >> 2), y = p.y + (k >> 1 & 1), x = p.x + (k & 1), j = one ? j0 : V.at[block(V, z, y, x)]; if (j < 0) continue; int c = V.pool[((long)j << 3 * s) + ((((long)(z & m) << s) + (y & m)) << s) + (x & m)]; double t = c * Z[k >> 2]; t = t * Y[k >> 1 & 1]; t = t * X[k & 1]; v = v + t; }
    v = v + .5; return (uint8_t)(v < 255. ? v : 255.);
}
// the steps for one place i, all alike in form so that one loop runs them
struct MarkSheet { Vol V; Win W; const double* E; uint8_t* K; HD void operator()(long i) const { double A[3], B[3]; if (surface(W, (int)(i / W.w), (int)(i % W.w), A, B)) mark(V, A, B, E, W.ne, K); } };
struct MarkList { Vol V; const double *A, *B, *E; int ne; uint8_t* K; HD void operator()(long i) const { mark(V, A + 3 * i, B + 3 * i, E, ne, K); } };
struct CutSheet { Vol V; Win W; const double* E; uint8_t* o; HD void operator()(long i) const {
    double A[3], B[3]; long n = (long)W.h * W.w; int c = W.ne / 2; uint8_t m = surface(W, (int)(i / W.w), (int)(i % W.w), A, B) ? value(V, A, B, E[c]) : 0;
    for (int l = 0; l < W.ne; l++) o[l * n + i] = !m ? 0 : l == c ? m : value(V, A, B, E[l]); } };          // sheetcut keeps nothing where the middle layer is 0
struct CutList { Vol V; const double *A, *B, *E; int ne; long n; uint8_t* o; HD void operator()(long i) const { for (int l = 0; l < ne; l++) o[l * n + i] = value(V, A + 3 * i, B + 3 * i, E[l]); } };
