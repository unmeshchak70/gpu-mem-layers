#pragma once

#include <cuda_runtime_api.h>

#include <unordered_map>
#include <utility>
#include <vector>

#include "lfu_cache.h"
#include "lru_cache.h"

class BufferPool {
 public:
  BufferPool(int bufferPoolSize, int querySize, int batchSize, float *valueRows);
  virtual ~BufferPool();

  int Size();
  auto FindHash(std::vector<int>& row_idxs) -> float*;
  auto FindLRU(std::vector<int>& row_idxs) -> float*;
  auto FindLFU(std::vector<int>& row_idxs) -> float*;

 private:
  auto Fetch(std::vector<int>& row_idxs, std::vector<int>& batch_idxs, std::vector<float>& batch_values) -> float*;
  void Evict(int idx);
  void Write(std::vector<float*>& value, std::vector<int>& row_idxs);

  int bpm_capacity;
  int bpm_size;
  int query_size;
  float* rows_cached;
  float* rows_requested;
  float** rows_to_write;
  int* cache_idxs_to_write;
  float** rows_hit;
  int* batch_idxs_hit;
  float* rows_to_fetch;
  int* batch_idxs_to_fetch;
  int* buffer_idxs_to_fetch;
  int batch_size;
  float* cpu_mapped_values;
  int* miss_ids;

  std::vector<float> batch_values;
  std::vector<int> fetchBufferPos;
  std::vector<int> free_slots;


  enum class CacheType {LRU, Hash, LFU};
  CacheType style = CacheType::LRU;
  cudaStream_t stream;
  cudaStream_t hitStream;

  // value rows to fetch from CPU memory
  float *valueRows;

  // maps rows in CPU memory to offsets in GPU memory
  std::unordered_map<int, float*> rows;
  LRUCache lru;
  LFUCache lfu;
};
