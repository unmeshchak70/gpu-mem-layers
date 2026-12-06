#pragma once

#include "buffer_pool.h"
#include <cuda_runtime.h>

BufferPool::BufferPool(int bpSize, int clSize, int bSize, float* vRows, int sId) : lru(bpSize), lfu(bpSize) {
  bpm_capacity = bpSize;
  bpm_size = 0;
  query_size = clSize;
  batch_size = bSize;
  valueRows = vRows;
  shardId = sid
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
