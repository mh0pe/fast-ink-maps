// cut.h on the card. nvcc -O3 -fmad=false
#include <cuda_runtime.h>
#include "cut.h"
template <class F> __global__ void go(F f, long n) { long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) f(i); }
template <class F> int each(void* q, F f, long n) { if (!n) return 0; go<F><<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)q>>>(f, n); return cudaGetLastError(); }
// sheets: 16 x 16 places at a time, so that the threads of a group read the same corner of the scan
template <class F> __global__ void go2(F f, int h, int w) { int y = blockIdx.y * 16 + threadIdx.x / 16, x = blockIdx.x * 16 + threadIdx.x % 16; if (y < h && x < w) f((long)y * w + x); }
template <class F> int each2(void* q, F f, int h, int w) { if (!h || !w) return 0; go2<F><<<dim3((w + 15) / 16, (h + 15) / 16), 256, 0, (cudaStream_t)q>>>(f, h, w); return cudaGetLastError(); }
#include "cut_api.h"
