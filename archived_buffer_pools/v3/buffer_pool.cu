#pragma once

#include "buffer_pool.h"
#include <cuda_runtime.h>
#include <unordered_set>

#define NUM_THREADS 256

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
  cudaMemcpy(rows_requested, batch_values.data(), batch_values.size() * sizeof(float), cudaMemcpyHostToDevice);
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

  std::vector<float*> offsets;
  std::vector<int> row_idxs_to_write;
  std::unordered_set<int> seen;

  for(int i = 0; i < row_idxs_to_fetch.size(); i++) {
    int original_idx = row_idxs_to_fetch[i].first;
    int row_idx = row_idxs_to_fetch[i].second;
    auto it = rows.find(row_idx);
    if (it != rows.end()) {
      continue;
    }

    if(seen.find(row_idx) != seen.end()) {
      continue;
    }
    
    seen.insert(row_idx);
    
    float* offset = rows_requested + original_idx * query_size;
    offsets.push_back(offset);
    row_idxs_to_write.push_back(row_idx);
  }

  while(free_slots.size() < row_idxs_to_write.size()) {
    Evict(rows.begin()->first);
  }

  for(int i = 0; i < row_idxs_to_write.size(); i++) {
    Write(offsets[i], row_idxs_to_write[i]);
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


  std::vector<float*> offsets;
  std::vector<int> row_idxs_to_write;
  std::unordered_set<int> seen;

  for(int i = 0; i < row_idxs_to_fetch.size(); i++) {
    int original_idx = row_idxs_to_fetch[i].first;
    int row_idx = row_idxs_to_fetch[i].second;
    auto it = rows.find(row_idx);
    if (it != rows.end()) {
      continue;
    }

    if(seen.find(row_idx) != seen.end()) {
      continue;
    }
    
    seen.insert(row_idx);
    
    float* offset = rows_requested + original_idx * query_size;
    offsets.push_back(offset);
    row_idxs_to_write.push_back(row_idx);
  }

  while(free_slots.size() < row_idxs_to_write.size()) {
    Evict(lru.evict());
  }
  
  for(int i = 0; i < row_idxs_to_write.size(); i++) {
    lru.put(row_idxs_to_write[i], row_idxs_to_write[i]);
    Write(offsets[i], row_idxs_to_write[i]);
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


  std::vector<float*> offsets;
  std::vector<int> row_idxs_to_write;
  std::unordered_set<int> seen;

  for(int i = 0; i < row_idxs_to_fetch.size(); i++) {
    int original_idx = row_idxs_to_fetch[i].first;
    int row_idx = row_idxs_to_fetch[i].second;
    auto it = rows.find(row_idx);
    if (it != rows.end()) {
      continue;
    }

    if(seen.find(row_idx) != seen.end()) {
      continue;
    }
    
    seen.insert(row_idx);
    
    float* offset = rows_requested + original_idx * query_size;
    offsets.push_back(offset);
    row_idxs_to_write.push_back(row_idx);
  }

  while(free_slots.size() < row_idxs_to_write.size()) {
    Evict(lfu.evict());
  }

  for(int i = 0; i < row_idxs_to_write.size(); i++) {
    lfu.put(row_idxs_to_write[i], row_idxs_to_write[i]);
    Write(offsets[i], row_idxs_to_write[i]);
  }
  return rows_requested;
}