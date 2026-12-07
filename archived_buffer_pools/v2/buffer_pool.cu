#pragma once

#include "../v2/buffer_pool.h"
#include <cuda_runtime.h>

BufferPool::BufferPool(int bpSize, int clSize, int bSize, float* vRows) : lru(bpSize), lfu(bpSize) {
  bpm_capacity = bpSize;
  bpm_size = 0;
  query_size = clSize;
  batch_size = bSize;
  valueRows = vRows;
  cudaMalloc(&rows_cached, bpm_capacity * clSize * sizeof(float));
  cudaMalloc(&rows_requested, batch_size * clSize * sizeof(float));
  for (int i = 0; i < bpm_capacity; i++) {
    free_slots.push_back(i);
  }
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
  cudaFree(rows_cached);
  cudaFree(rows_requested);
}

int BufferPool::Size() const { 
  return bpm_size; 
}

auto BufferPool::Fetch(int row_idx, int batch_idx) -> float* {
  float* offset = rows_requested + batch_idx * query_size;
  cudaMemcpy(offset,
             valueRows + row_idx * query_size,
             query_size * sizeof(float),
             cudaMemcpyHostToDevice);
  return offset;
}

auto BufferPool::FetchBatch(std::vector<int>& row_idxs) -> float* {
  std::vector<float> batch_values(row_idxs.size() * query_size);
  for(int i = 0; i < row_idxs.size(); i++) {
    for(int j = 0; j < query_size; j++) {
      batch_values[i*query_size+j] = valueRows[row_idxs[i]*query_size+j];
    }
  }
  cudaMemcpy(rows_requested,
             valueRows + row_idx * query_size,
             query_size * sizeof(float),
             cudaMemcpyHostToDevice);
  return rows_requested;
}


void BufferPool::Evict(int idx) {
  auto it = rows.find(idx);
  if(it == rows.end()) return;

  int slot = (it->second - rows_cached) / query_size;
  free_slots.push_back(slot);
  rows.erase(it);
  bpm_size--;
}

void BufferPool::Write(float* query, int row_idx) {
  if(free_slots.size() == 0) return;
  int idx = free_slots.back();
  float* offset = rows_cached + idx * query_size;
  cudaMemcpy(offset, query, query_size * sizeof(float), cudaMemcpyDeviceToDevice);

  rows[row_idx] = offset;
  free_slots.pop_back();
  bpm_size++;
  return;
}


auto BufferPool::FindHash(int row_idx, int batch_idx) -> float* {
  auto it = rows.find(row_idx);
  if (it != rows.end()) return it->second;

  if (bpm_size == bpm_capacity) {
    Evict(rows.begin()->first);
  } 
  Write(Fetch(row_idx, batch_idx), row_idx);
  return rows[row_idx];
}

auto BufferPool::FindLRU(int row_idx, int batch_idx) -> float* {
  auto it = rows.find(row_idx);
  if (it != rows.end()) {
    lru.get(row_idx);
    return it->second;
  }

  if (bpm_size == bpm_capacity) {
    Evict(lru.evict());
  } 
  Write(Fetch(row_idx, batch_idx), row_idx);
  lru.put(row_idx, row_idx);
  return rows[row_idx];
}

auto BufferPool::FindLFU(int row_idx, int batch_idx) -> float* {
  auto it = rows.find(row_idx);
  if (it != rows.end()) {
    lfu.get(row_idx);
    return it->second;
  }

  if (bpm_size == bpm_capacity) {
    Evict(lfu.evict());
  } 
  Write(Fetch(row_idx, batch_idx), row_idx);
  lfu.put(row_idx, row_idx);
  return rows[row_idx];
}
