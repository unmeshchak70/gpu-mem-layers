#pragma once

#include "buffer_pool.h"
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

auto BufferPool::Fetch(std::vector<std::pair<int,int>>& row_idxs, std::vector<float>& batch_values) -> float* {
  for(int i = 0; i < row_idxs.size(); i++) {
    for(int j = 0; j < query_size; j++) {
      batch_values[row_idxs[i].first*query_size+j] = valueRows[row_idxs[i].second*query_size+j];
    }
  }
  cudaMemcpy(rows_requested,
             batch_values.data(),
             batch_values.size() * sizeof(float),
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

void BufferPool::Write(float* value, int row_idx) {
  if(free_slots.size() == 0) return;
  int idx = free_slots.back();
  float* offset = rows_cached + idx * query_size;
  cudaMemcpy(offset, value, query_size * sizeof(float), cudaMemcpyDeviceToDevice);

  rows[row_idx] = offset;
  free_slots.pop_back();
  bpm_size++;
  return;
}


auto BufferPool::FindHash(std::vector<int>& row_idxs, int batch_idx) -> float* {
  std::vector<float> batch_values(row_idxs.size() * query_size);
  int num_evicted = 0;
  std::vector<std::pair<int, int>> row_idxs_to_fetch;
  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rows.find(row_idxs[i]);
    if (it == rows.end()) {
      num_evicted++;
      row_idxs_to_fetch.push_back({i, row_idxs[i]});
    }
  }

  float* values_returned = Fetch(row_idxs_to_fetch, batch_values);


  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rows.find(row_idxs[i]);
    if (it != rows.end()) {
      cudaMemcpy(values_returned + i * query_size, it->second,
                query_size * sizeof(float), cudaMemcpyDeviceToDevice);
    }
  }

  cudaDeviceSynchronize();

  for(int i = 0; i < row_idxs_to_fetch.size(); i++) {
    int offset = row_idxs_to_fetch[i].first;
    int row_idx = row_idxs_to_fetch[i].second;

    if (rows.find(row_idx) != rows.end())
        continue;

    if (bpm_size == bpm_capacity)
        Evict(rows.begin()->first);

    Write(rows_requested + offset * query_size, row_idx);
  }
  
  return rows_requested;
}

auto BufferPool::FindLRU(std::vector<int>& row_idxs, int batch_idx) -> float* {
  std::vector<float> batch_values(row_idxs.size() * query_size);
  int num_evicted = 0;
  std::vector<std::pair<int, int>> row_idxs_to_fetch;
  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rows.find(row_idxs[i]);
    if (it == rows.end()) {
      num_evicted++;
      row_idxs_to_fetch.push_back({i, row_idxs[i]});
    }
  }

  float* values_returned = Fetch(row_idxs_to_fetch, batch_values);

  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rows.find(row_idxs[i]);
    if (it != rows.end()) {
      lru.get(row_idxs[i]);
      cudaMemcpy(values_returned + i * query_size, it->second,
                query_size * sizeof(float), cudaMemcpyDeviceToDevice);
    }
  }

  cudaDeviceSynchronize();

  for(int i = 0; i < row_idxs_to_fetch.size(); i++) {
    int offset = row_idxs_to_fetch[i].first;
    int row_idx = row_idxs_to_fetch[i].second;
    auto it = rows.find(row_idx);
    if (it != rows.end()) {
      continue;
    }
    if(bpm_capacity == bpm_size) {
      Evict(lru.evict());
    }
    
    Write(rows_requested + offset * query_size, row_idx);
    lru.put(row_idx, row_idx);
  }
  
  return rows_requested;
}


auto BufferPool::FindLFU(std::vector<int>& row_idxs, int batch_idx) -> float* {
  std::vector<float> batch_values(row_idxs.size() * query_size);
  int num_evicted = 0;
  std::vector<std::pair<int, int>> row_idxs_to_fetch;
  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rows.find(row_idxs[i]);
    if (it == rows.end()) {
      num_evicted++;
      row_idxs_to_fetch.push_back({i, row_idxs[i]});
    }
  }

  float* values_returned = Fetch(row_idxs_to_fetch, batch_values);


  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rows.find(row_idxs[i]);
    if (it != rows.end()) {
      lfu.get(row_idxs[i]);
      cudaMemcpy(values_returned + i * query_size, it->second,
                query_size * sizeof(float), cudaMemcpyDeviceToDevice);
    }
  }

  cudaDeviceSynchronize();

  for(int i = 0; i < row_idxs_to_fetch.size(); i++) {
    int offset = row_idxs_to_fetch[i].first;
    int row_idx = row_idxs_to_fetch[i].second;
    auto it = rows.find(row_idx);
    if (it != rows.end()) {
      lfu.get(row_idx);
      continue;
    }
    if(bpm_capacity == bpm_size) {
      Evict(lfu.evict());
    }
    
    Write(rows_requested + offset * query_size, row_idx);
    lfu.put(row_idx, row_idx);
  }
  
  return rows_requested;
}