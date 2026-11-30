#include "buffer_pool.h"

BufferPool::BufferPool(int bpSize, int clSize, float* vRows) {
    bufferPoolSize = bpSize;
    currSize = 0;
    colSize = clSize;
    valueRows = vRows;
}

BufferPool::~BufferPool() {}

auto BufferPool::Find(int idx) -> float* {
  if(rows != nullptr) {
    return rows[idx];
  } 
  
  float* cudaDeviceRow;
  cudaMalloc(&cudaDeviceRow, sizeof(float) * colSize);

  cudaMemcpy(valueRows,
               valueRows + idx * colSize,
               sizeof(float) * colSize,
               cudaMemcpyHostToDevice);

  if(currSize == bufferPoolSize) {
    for(auto [idx, row] : rows) {
      rows.erase(idx);
      break;
    }
  } else {
    currSize++;
  }

  rows[idx] = cudaDeviceRow;

  return cudaDeviceRow;

}