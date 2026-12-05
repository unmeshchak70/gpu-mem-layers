#pragma once

#include <unordered_map>
#include <vector>

#include "lfu_cache.h"
#include "lru_cache.h"

// Use one Find* per pool. A pointer returned by Find* stays valid until the next FreeEvicted(),
// even if its row is evicted before then, so a kernel can read every row a batch looked up.
class BufferPool {
 public:
  BufferPool(int bpSize, int clSize, float* vRows);
  virtual ~BufferPool();

  int Size() const;
  auto FindHash(int idx) -> float*;
  auto FindLRU(int idx) -> float*;
  auto FindLFU(int idx) -> float*;
  void FreeEvicted();  // call after the kernel reading the returned rows has finished

  long misses = 0;

 private:
  auto Fetch(int idx) -> float*;  // copy row idx from host memory into a new device row
  void Evict(int idx);

  int bufferPoolSize;
  int currSize;
  int colSize;

  enum class CacheType {LRU, Hash, LFU};
  CacheType style = CacheType::LRU;

  // value rows to fetch from CPU memory
  float *valueRows;

  std::unordered_map<int, float*> rows;
  LRUCache lru;  // key and value are both the row id, so evict() returns the id to drop
  LFUCache lfu;
  std::vector<float*> evicted;
};
