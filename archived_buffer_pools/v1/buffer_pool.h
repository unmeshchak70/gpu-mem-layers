#pragma once

#include <unordered_map>
#include <vector>

#include "lfu_cache.h"
#include "lru_cache.h"

class BufferPool {
 public:
  BufferPool(int bufferPoolSize, int querySize, int batchSize, float *valueRows);
  virtual ~BufferPool();

  int Size() const;
  auto FindHash(int row_idx, int batch_idx) -> float*;
  auto FindLRU(int row_idx, int batch_idx) -> float*;
  auto FindLFU(int row_idx, int batch_idx) -> float*;

 private:
  auto Fetch(int row_idx, int batch_idx) -> float*;
  auto FetchBatch(std::vector<int>& row_idxs) -> float*;
  void Evict(int idx);
  void Write(float* query, int idx);

  int bpm_capacity;
  int bpm_size;
  int query_size;
  float* rows_cached;
  float* rows_requested;
  int batch_size;

  std::vector<int> free_slots;


  enum class CacheType {LRU, Hash, LFU};
  CacheType style = CacheType::LRU;

  // value rows to fetch from CPU memory
  float *valueRows;

  // maps rows in CPU memory to offsets in GPU memory
  std::unordered_map<int, float*> rows;
  LRUCache lru;
  LFUCache lfu;
};
