#pragma once

#include <unordered_map>
#include <vector>

#include "buffer_pool.h"

class ShardedBufferPool {
 public:
  ShardedBufferPool(int numShards);
  virtual ~ShardedBufferPool();

  int Size() const;
  auto FindHash(int row_idx, int batch_idx) -> float*;
  auto FindLRU(int row_idx, int batch_idx) -> float*;
  auto FindLFU(int row_idx, int batch_idx) -> float*;

 private:
  std::vector<BufferPool> pools;
};

