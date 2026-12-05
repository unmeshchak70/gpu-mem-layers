#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                         \
  do {                                                                                \
    cudaError_t e_ = (x);                                                             \
    if (e_ != cudaSuccess) {                                                          \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
      exit(1);                                                                        \
    }                                                                                 \
  } while (0)

namespace pkm {

constexpr int WIDTH = 512;
constexpr size_t ROW_BYTES = WIDTH * sizeof(__half);
constexpr int VEC_PER_ROW = (int)(ROW_BYTES / sizeof(uint4)); 
constexpr int WARPS_PER_BLOCK = 8;
constexpr int BLOCK = 32 * WARPS_PER_BLOCK;
constexpr unsigned FULL_MASK = 0xffffffffu;

inline int blocks_for_warps(size_t warps) {
  return (int)((warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
}

// synthetic table like pytorch ref
__host__ __device__ inline float synthetic_value(uint32_t r, uint32_t c) {
  return (float)((r * 2654435761u + c * 40503u) & 1023u) / 1024.0f - 0.5f;
}

// https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/struct____half2.html

// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#pragma-unroll
// 5.4.9.1. #pragma unroll

__global__ void fill_synthetic(uint4* __restrict__ table, size_t rows) {
  const size_t nvec = rows * VEC_PER_ROW;
  for (size_t v = blockIdx.x * (size_t)blockDim.x + threadIdx.x; v < nvec; v += (size_t)gridDim.x * blockDim.x) {
    const uint32_t r = (uint32_t)(v / VEC_PER_ROW);
    const uint32_t c0 = (uint32_t)(v % VEC_PER_ROW) * 8;
    uint4 out;
    __half2* h = reinterpret_cast<__half2*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; i++)
      h[i] = __floats2half2_rn(synthetic_value(r, c0 + 2 * i), synthetic_value(r, c0 + 2 * i + 1));
    table[v] = out;
  }
}

__device__ __forceinline__ void fma_row(float (&acc)[16], const uint4& a, const uint4& b,
                                        float wt) {
  const __half2* ha = reinterpret_cast<const __half2*>(&a);
  const __half2* hb = reinterpret_cast<const __half2*>(&b);
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 fa = __half22float2(ha[i]);
    const float2 fb = __half22float2(hb[i]);
    acc[2 * i] = fmaf(wt, fa.x, acc[2 * i]);
    acc[2 * i + 1] = fmaf(wt, fa.y, acc[2 * i + 1]);
    acc[8 + 2 * i] = fmaf(wt, fb.x, acc[8 + 2 * i]);
    acc[8 + 2 * i + 1] = fmaf(wt, fb.y, acc[8 + 2 * i + 1]);
  }
}

// main baseline kernel
// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#launch-bounds
// 5.4.3.2. Launch Bounds
// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions
// 5.4.6.5. Warp Shuffle Functions
template <bool STAGED, int UNROLL = 4>
__global__ void __launch_bounds__(BLOCK)
    weighted_sum(const uint4* __restrict__ rows, const uint32_t* __restrict__ ids,
                 const float* __restrict__ w, int n_lookups, int k, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const size_t n = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
  if (n >= (size_t)n_lookups) return;

  const size_t base = n * (size_t)k;
  float acc[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) acc[i] = 0.f;

  for (int j0 = 0; j0 < k; j0 += 32) {
    const int cnt = min(32, k - j0);
    uint32_t my_id = 0;
    float my_w = 0.f;
    if (lane < cnt) {
      if (!STAGED) my_id = ids[base + j0 + lane];
      my_w = w[base + j0 + lane];
    }

    int j = 0;
    for (; j + UNROLL <= cnt; j += UNROLL) {
      uint4 a[UNROLL], b[UNROLL];
      float wt[UNROLL];
      #pragma unroll
      for (int u = 0; u < UNROLL; u++) {
        const size_t r = STAGED ? base + j0 + j + u : (size_t)__shfl_sync(FULL_MASK, my_id, j + u);
        wt[u] = __shfl_sync(FULL_MASK, my_w, j + u);
        const uint4* row = rows + r * VEC_PER_ROW;
        a[u] = row[lane];
        b[u] = row[lane + 32];
      }
      #pragma unroll
      for (int u = 0; u < UNROLL; u++) fma_row(acc, a[u], b[u], wt[u]);
    }
    for (; j < cnt; j++) {
      const size_t r = STAGED ? base + j0 + j : (size_t)__shfl_sync(FULL_MASK, my_id, j);
      const float wt = __shfl_sync(FULL_MASK, my_w, j);
      const uint4* row = rows + r * VEC_PER_ROW;
      fma_row(acc, row[lane], row[lane + 32], wt);
    }
  }

  float4* out = reinterpret_cast<float4*>(y + n * WIDTH);
  out[2 * lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  out[2 * lane + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  out[64 + 2 * lane] = make_float4(acc[8], acc[9], acc[10], acc[11]);
  out[64 + 2 * lane + 1] = make_float4(acc[12], acc[13], acc[14], acc[15]);
}

// on-demand host fetch
inline cudaError_t ondemand_fetch(uint4* d_staged, const uint4* h_table, const uint32_t* h_ids,
                                  size_t count, cudaStream_t stream) {
  for (size_t i = 0; i < count; i++) {
    cudaError_t e = cudaMemcpyAsync(d_staged + i * VEC_PER_ROW,
                                    h_table + (size_t)h_ids[i] * VEC_PER_ROW, ROW_BYTES,
                                    cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

}
