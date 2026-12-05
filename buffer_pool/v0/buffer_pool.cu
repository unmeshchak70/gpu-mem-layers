#include "buffer_pool.h"
#include <cuda_runtime.h>
#include <unordered_map>

BufferPool::BufferPool(int bpSize, int clSize, float* vRows) : lru(bpSize), lfu(bpSize) {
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

BufferPool::~BufferPool() {
  FreeEvicted();
  for (auto& [id, row] : rows) cudaFree(row);
}

int BufferPool::Size() const { return currSize; }

void BufferPool::FreeEvicted() {
  for (float* row : evicted) cudaFree(row);
  evicted.clear();
}

auto BufferPool::Fetch(int idx) -> float* {
  misses++;
  float* cudaDeviceRow;
  cudaMalloc(&cudaDeviceRow, sizeof(float) * colSize);

  cudaMemcpy(cudaDeviceRow,
                   valueRows + (size_t)idx * colSize,
                   sizeof(float) * colSize,
                   cudaMemcpyHostToDevice);

  rows[idx] = cudaDeviceRow;
  return cudaDeviceRow;
}

void BufferPool::Evict(int idx) {
  evicted.push_back(rows[idx]);
  rows.erase(idx);
}

auto BufferPool::FindHash(int idx) -> float* {
  auto it = rows.find(idx);
  if (it != rows.end()) return it->second;

  if (currSize == bufferPoolSize) {
    Evict(rows.begin()->first);
  } else {
    currSize++;
  }
  return Fetch(idx);
}

auto BufferPool::FindLRU(int idx) -> float* {
  auto it = rows.find(idx);
  if (it != rows.end()) {
    lru.get(idx);
    return it->second;
  }

  if (currSize == bufferPoolSize) {
    Evict(lru.evict());
  } else {
    currSize++;
  }
  lru.put(idx, idx);
  return Fetch(idx);
}

auto BufferPool::FindLFU(int idx) -> float* {
  auto it = rows.find(idx);
  if (it != rows.end()) {
    lfu.get(idx);
    return it->second;
  }

  if (currSize == bufferPoolSize) {
    Evict(lfu.evict());
  } else {
    currSize++;
  }
  lfu.put(idx, idx);
  return Fetch(idx);
}
