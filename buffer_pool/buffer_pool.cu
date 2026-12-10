#include "buffer_pool.h"
#include <cuda_runtime.h>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <numeric>

#define NUM_THREADS 256

BufferPool::BufferPool(int bpSize, int clSize, int bSize, float* vRows) : lru(bpSize), lfu(bpSize) {
  bpm_capacity = bpSize;
  bpm_size = 0;
  query_size = clSize;
  batch_size = bSize;
  valueRows = vRows;
  cudaStreamCreate(&stream);
  cudaStreamCreate(&hitStream);
  cudaHostGetDevicePointer(&cpu_mapped_values, vRows, 0);
  cudaMalloc(&miss_ids, 2048 * sizeof(int));
  cudaMalloc(&rows_cached, bpm_capacity * clSize * sizeof(float));
  cudaMalloc(&rows_requested, batch_size * clSize * sizeof(float));
  cudaMalloc(&rows_to_write, batch_size * sizeof(float*));
  cudaMalloc(&cache_idxs_to_write, batch_size * sizeof(int));
  cudaMalloc(&rows_hit, batch_size * sizeof(float*));
  cudaMalloc(&batch_idxs_hit, batch_size * sizeof(int));
  cudaMalloc(&rows_to_fetch, batch_size * query_size*sizeof(float));
  cudaMalloc(&batch_idxs_to_fetch, batch_size * sizeof(int));
  cudaMalloc(&buffer_idxs_to_fetch, batch_size * sizeof(int));
  batch_values.resize(batch_size * query_size);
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
  cudaFree(rows_to_write);
  cudaFree(cache_idxs_to_write);
  cudaFree(rows_hit);
  cudaFree(batch_idxs_hit);
  cudaFree(rows_to_fetch);
  cudaFree(batch_idxs_to_fetch);
  cudaFree(buffer_idxs_to_fetch);
  cudaFree(miss_ids);
  cudaStreamDestroy(stream);
  cudaStreamDestroy(hitStream);
}

int BufferPool::Size() { 
  return bpm_size; 
}

__global__ void fetchRows(float* rows_requested, float* values, int* batch_idxs, int numToFetch, int query_size, int* buffer_idxs_to_fetch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numToFetch * query_size) return;

    int row = i / query_size;
    int col = i % query_size;

    rows_requested[batch_idxs[row]*query_size+col] = values[buffer_idxs_to_fetch[row]*query_size+col]; 
}

__global__ void fetchRowsZeroCopy(float* rows_requested, float* values, int* batch_idxs, int numToFetch, int query_size, int* row_ids) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numToFetch * query_size) return;

    int row = i / query_size;
    int col = i % query_size;

    rows_requested[batch_idxs[row]*query_size+col] = values[row_ids[row]*query_size+col]; 
}



auto BufferPool::Fetch(std::vector<int>& row_idxs, std::vector<int>& batch_idxs, std::vector<float>& batch_values) -> float* {  
  if(row_idxs.size() <= 2048) {
    cudaMemcpyAsync(miss_ids, row_idxs.data(), row_idxs.size() * sizeof(int), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(batch_idxs_to_fetch, batch_idxs.data(), row_idxs.size() * sizeof(int),cudaMemcpyHostToDevice, stream);
    int blocks = (row_idxs.size()*query_size + NUM_THREADS - 1)/NUM_THREADS;
    fetchRowsZeroCopy<<<blocks, NUM_THREADS, 0, stream>>>(rows_requested, cpu_mapped_values, batch_idxs_to_fetch, row_idxs.size(), query_size, miss_ids);
    return rows_requested;
  }

  std::unordered_map<int, int> rowIdxPos;
  fetchBufferPos.resize(row_idxs.size());

  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rowIdxPos.find(row_idxs[i]);
    if(it != rowIdxPos.end()) {
      fetchBufferPos[i] = it->second;
      continue;
    }
    
    int loc = rowIdxPos.size();
    fetchBufferPos[i] = loc;
    rowIdxPos[row_idxs[i]] = loc;

    for(int j = 0; j < query_size; j++) {
      batch_values[loc*query_size+j] = valueRows[row_idxs[i]*query_size+j];
    }
  }

  cudaMemcpyAsync(rows_to_fetch, batch_values.data(), rowIdxPos.size() * query_size * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(batch_idxs_to_fetch, batch_idxs.data(), row_idxs.size() * sizeof(int),cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(buffer_idxs_to_fetch, fetchBufferPos.data(), fetchBufferPos.size() * sizeof(int),cudaMemcpyHostToDevice, stream);

  int blocks = (row_idxs.size()*query_size + NUM_THREADS - 1)/NUM_THREADS;
  fetchRows<<<blocks, NUM_THREADS, 0, stream>>>(rows_requested, rows_to_fetch, batch_idxs_to_fetch, row_idxs.size(), query_size, buffer_idxs_to_fetch);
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

__global__ void writeRows(float* rows_cached, float** values, int* cache_idxs, int numToWrite, int query_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numToWrite * query_size) return;

    int row = i / query_size;
    int col = i % query_size;

    rows_cached[cache_idxs[row]*query_size+col] = values[row][col]; 
}


void BufferPool::Write(std::vector<float*>& value, std::vector<int>& row_idxs) {
    if(row_idxs.size() == 0) return;
    std::vector<float*> values;
    std::vector<int> cacheIdxs;

    for (int i = 0; i < row_idxs.size(); i++) {
        int cache_idx = free_slots.back();
        free_slots.pop_back();
        cacheIdxs.push_back(cache_idx);
        values.push_back(value[i]);
    }

    cudaMemcpyAsync(rows_to_write, value.data(),
               row_idxs.size() * sizeof(float*), 
               cudaMemcpyHostToDevice, stream);

    cudaMemcpyAsync(cache_idxs_to_write, cacheIdxs.data(),
               row_idxs.size() * sizeof(int), 
               cudaMemcpyHostToDevice, stream);


    int blocks = (row_idxs.size()*query_size + NUM_THREADS - 1)/NUM_THREADS;
    writeRows<<<blocks, NUM_THREADS, 0, stream>>>(rows_cached, rows_to_write, cache_idxs_to_write, row_idxs.size(), query_size);

    cudaStreamSynchronize(stream);

    for (int i = 0; i < row_idxs.size(); i++) {
        rows[row_idxs[i]] = rows_cached + cacheIdxs[i] * query_size;
        bpm_size++;
    }
}

__global__ void getHits(float* rows_requested, float** values, int* batch_idxs, int numToWrite, int query_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numToWrite * query_size) return;

    int row = i / query_size;
    int col = i % query_size;

    rows_requested[batch_idxs[row]*query_size+col] = values[row][col]; 
}


auto BufferPool::FindHash(std::vector<int>& row_idxs) -> float* {
  int num_evicted = 0;
  int numHits = 0;
  std::vector<int> row_idxs_to_fetch;
  std::vector<int> batch_idxs_to_fetch;
  std::vector<float*> hits;
  std::vector<int> batch_idxs;
  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rows.find(row_idxs[i]);
    if (it == rows.end()) {
      num_evicted++;
      row_idxs_to_fetch.push_back(row_idxs[i]);
      batch_idxs_to_fetch.push_back(i);
    } else {
      hits.push_back(it->second);
      batch_idxs.push_back(i);
      numHits++;
    }
  }

  if(numHits > 0) {
    int blocks = (numHits * query_size + NUM_THREADS - 1) / NUM_THREADS;
  cudaMemcpyAsync(rows_hit, hits.data(),
              numHits * sizeof(float*), 
              cudaMemcpyHostToDevice, hitStream);

  cudaMemcpyAsync(batch_idxs_hit, batch_idxs.data(),
              numHits * sizeof(int), 
              cudaMemcpyHostToDevice, hitStream);
    getHits<<<blocks, NUM_THREADS, 0, hitStream>>>(rows_requested, rows_hit, batch_idxs_hit, numHits, query_size);
  }

  float* values_returned = Fetch(row_idxs_to_fetch, batch_idxs_to_fetch, batch_values);

  cudaStreamSynchronize(hitStream);
  cudaStreamSynchronize(stream);

  std::vector<float*> offsets;
  std::vector<int> row_idxs_to_write;
  std::unordered_set<int> seen;

  for(int i = 0; i < row_idxs_to_fetch.size(); i++) {
    int original_idx = batch_idxs_to_fetch[i];
    int row_idx = row_idxs_to_fetch[i];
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

  if (row_idxs_to_write.size() > bpm_capacity) {
    row_idxs_to_write.resize(bpm_capacity);
    offsets.resize(bpm_capacity);
  }

  while(free_slots.size() < row_idxs_to_write.size()) {
    Evict(rows.begin()->first);
  }

  Write(offsets, row_idxs_to_write);
  
  return rows_requested;
}

auto BufferPool::FindLRU(std::vector<int>& row_idxs) -> float* {
  int numHits = 0;
  int num_evicted = 0;
  std::vector<int> row_idxs_to_fetch;
  std::vector<int> batch_idxs_to_fetch;
  std::vector<float*> hits;
  std::vector<int> batch_idxs;
  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rows.find(row_idxs[i]);
    if (it == rows.end()) {
      num_evicted++;
      row_idxs_to_fetch.push_back(row_idxs[i]);
      batch_idxs_to_fetch.push_back(i);
    } else {
      lru.get(row_idxs[i]);
      hits.push_back(it->second);
      batch_idxs.push_back(i);
      numHits++;
    }
  }

  if(numHits > 0) {
    int blocks = (numHits * query_size + NUM_THREADS - 1) / NUM_THREADS;
  cudaMemcpyAsync(rows_hit, hits.data(),
              numHits * sizeof(float*), 
              cudaMemcpyHostToDevice, hitStream);

  cudaMemcpyAsync(batch_idxs_hit, batch_idxs.data(),
              numHits * sizeof(int), 
              cudaMemcpyHostToDevice, hitStream);
    getHits<<<blocks, NUM_THREADS, 0, hitStream>>>(rows_requested, rows_hit, batch_idxs_hit, numHits, query_size);
  }

  float* values_returned = Fetch(row_idxs_to_fetch, batch_idxs_to_fetch, batch_values);

  cudaStreamSynchronize(hitStream);
  cudaStreamSynchronize(stream);


  std::vector<float*> offsets;
  std::vector<int> row_idxs_to_write;
  std::unordered_set<int> seen;

  for(int i = 0; i < row_idxs_to_fetch.size(); i++) {
    int original_idx = batch_idxs_to_fetch[i];
    int row_idx = row_idxs_to_fetch[i];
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

  if (row_idxs_to_write.size() > bpm_capacity) {
    row_idxs_to_write.resize(bpm_capacity);
    offsets.resize(bpm_capacity);
  }

  while(free_slots.size() < row_idxs_to_write.size()) {
    Evict(lru.evict());
  }

  Write(offsets, row_idxs_to_write);
  
  for(int i = 0; i < row_idxs_to_write.size(); i++) {
    lru.put(row_idxs_to_write[i], row_idxs_to_write[i]);
  }
  return rows_requested;
}

auto BufferPool::FindLFU(std::vector<int>& row_idxs) -> float* {
  int numHits = 0;
  int num_evicted = 0;
  std::vector<int> row_idxs_to_fetch;
  std::vector<int> batch_idxs_to_fetch;
  std::vector<float*> hits;
  std::vector<int> batch_idxs;
  for(int i = 0; i < row_idxs.size(); i++) {
    auto it = rows.find(row_idxs[i]);
    if (it == rows.end()) {
      num_evicted++;
      row_idxs_to_fetch.push_back(row_idxs[i]);
      batch_idxs_to_fetch.push_back(i);
    } else {
      lfu.get(row_idxs[i]);
      hits.push_back(it->second);
      batch_idxs.push_back(i);
      numHits++;
    }
  }

  if(numHits > 0) {
    int blocks = (numHits * query_size + NUM_THREADS - 1) / NUM_THREADS;
  cudaMemcpyAsync(rows_hit, hits.data(),
              numHits * sizeof(float*), 
              cudaMemcpyHostToDevice, hitStream);

  cudaMemcpyAsync(batch_idxs_hit, batch_idxs.data(),
              numHits * sizeof(int), 
              cudaMemcpyHostToDevice, hitStream);
    getHits<<<blocks, NUM_THREADS, 0, hitStream>>>(rows_requested, rows_hit, batch_idxs_hit, numHits, query_size);
  }

  float* values_returned = Fetch(row_idxs_to_fetch, batch_idxs_to_fetch, batch_values);

  cudaStreamSynchronize(hitStream);
  cudaStreamSynchronize(stream);

  std::vector<float*> offsets;
  std::vector<int> row_idxs_to_write;
  std::unordered_set<int> seen;

  for(int i = 0; i < row_idxs_to_fetch.size(); i++) {
    int original_idx = batch_idxs_to_fetch[i];
    int row_idx = row_idxs_to_fetch[i];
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

  if (row_idxs_to_write.size() > bpm_capacity) {
    row_idxs_to_write.resize(bpm_capacity);
    offsets.resize(bpm_capacity);
  }

  while(free_slots.size() < row_idxs_to_write.size()) {
    Evict(lfu.evict());
  }

  Write(offsets, row_idxs_to_write);
  
  for(int i = 0; i < row_idxs_to_write.size(); i++) {
    lfu.put(row_idxs_to_write[i], row_idxs_to_write[i]);
  }
  return rows_requested;
}
