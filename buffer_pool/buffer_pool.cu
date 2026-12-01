#include "buffer_pool.h"
#include <unordered_map>

BufferPool::BufferPool(int bpSize, int clSize, float* vRows) {
  bufferPoolSize = bpSize;
  currSize = 0;
  colSize = clSize;
  valueRows = vRows;
  switch (style) {
    case CacheType::LRU:
      break;
    case CacheType::Hash:
      break;
    case CacheType::LFU:
      break;
  }
}

BufferPool::~BufferPool() {}

auto BufferPool::FindHash(int idx) -> float* {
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

auto BufferPool::FindLRU(int idx) -> float* {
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


auto BufferPool::FindLFU(int idx) -> float* {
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