#pragma once

#include <unordered_map>
#include <vector>

#include "buffer_pool.h"
#include <pthread.h>

#define NUM_BUFFER_POOLS 8

enum class CacheType {LRU, Hash, LFU};

typedef struct {
  int bufferPoolSize;
  int querySize;
  int batchSize;
  float* valueRows;
  int threadId;
  std::vector<int> row_idxs;
  int numShards;
  int rowsPerPool;
  BufferPool* pool;
  CacheType type;
  float* rowsReturnedWorker;
  std::vector<int> original_idxs;
} WorkerArgs;

class ShardedBufferPool {
 public:
  ShardedBufferPool(int bpSize, int clSize, int bSize, float* vRows, int totalRows);
  virtual ~ShardedBufferPool();

  auto FindHash(std::vector<int>& row_idxs) -> float*;
  auto FindLRU(std::vector<int>& row_idxs) -> float*;
  auto FindLFU(std::vector<int>& row_idxs) -> float*;

 private:
  std::vector<BufferPool> pools;
  int numShards;
  float* rows_requested;
  float** row_locs;

    pthread_t workers[NUM_BUFFER_POOLS];
    WorkerArgs args[NUM_BUFFER_POOLS];
};

