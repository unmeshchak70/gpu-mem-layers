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
  BufferPool* pool;
  CacheType type;
  float* rowsReturnedWorker;
  std::vector<int> original_idxs;
} WorkerArgs;

class ShardedBufferPool {
 public:
  ShardedBufferPool(int bpSize, int clSize, int bSize, float* vRows);
  virtual ~ShardedBufferPool();

  auto FindHash(std::vector<int>& row_idxs) -> float*;
  auto FindLRU(std::vector<int>& row_idxs) -> float*;
  auto FindLFU(std::vector<int>& row_idxs) -> float*;

 private:
  std::vector<BufferPool> pools;
  int numShards;
  float* rows_requested;
  float** row_locs;
  float* hot_rows;
  int* hot_row_ids;
  void updateHotRows(std::vector<int>& rowIds);
  int querySize = 0;
  std::unordered_map<int, int> hotIdx;
  std::unordered_map<int, int> hotCnts;

    pthread_t workers[NUM_BUFFER_POOLS];
    WorkerArgs args[NUM_BUFFER_POOLS];
};
