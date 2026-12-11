#pragma once

#include <mutex>
#include <unordered_map>
#include <vector>
#include <atomic>

#include "buffer_pool.h"
#include <pthread.h>

#define NUM_BUFFER_POOLS 8
#define ROWS_PER_TASK 1024

enum class CacheType {LRU, Hash, LFU};


class ShardedBufferPool {
 public:
  ShardedBufferPool(int bpSize, int clSize, int bSize, float* vRows);
  virtual ~ShardedBufferPool();

  auto FindHash(std::vector<int>& row_idxs) -> float*;
  auto FindLRU(std::vector<int>& row_idxs) -> float*;
  auto FindLFU(std::vector<int>& row_idxs) -> float*;

  struct WorkerArgs {
    int querySize;
    CacheType type;
    ShardedBufferPool* bufferPools;
  };

  struct Task {
    int shard;
    std::vector<int> row_idxs;
    std::vector<int> original_idxs;
    int offset;
  };

  std::mutex shardLocks[NUM_BUFFER_POOLS];

  std::vector<Task> workQ;
  std::atomic<int> nextTask{0};
  std::vector<float*> locs;

  float* task_rows;
  std::vector<BufferPool> pools;

 private:

  float* Find(std::vector<int>& row_idxs, CacheType type);
  int numShards;
  float* rows_requested;
  float** row_locs;

    pthread_t workers[NUM_BUFFER_POOLS];
    WorkerArgs args[NUM_BUFFER_POOLS];
};