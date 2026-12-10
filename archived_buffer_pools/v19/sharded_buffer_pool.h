#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>
#include <atomic>

#include "buffer_pool.h"
#include <pthread.h>

#define NUM_BUFFER_POOLS 16

enum class CacheType {LRU, Hash, LFU};

class ShardedBufferPool {
 public:
  ShardedBufferPool(int bpSize, int clSize, int bSize, float* vRows);
  virtual ~ShardedBufferPool();

  auto FindHash(std::vector<int>& row_idxs) -> float**;
  auto FindLRU(std::vector<int>& row_idxs) -> float**;
  auto FindLFU(std::vector<int>& row_idxs) -> float**;

  typedef struct {
    int bufferPoolSize;
    int querySize;
    int batchSize;
    float* valueRows;
    int threadId;
    std::vector<int> row_idxs;
    int numShards;
    CacheType type;
    std::vector<float*> rowsReturnedWorker;
    std::vector<int> original_idxs;
    ShardedBufferPool* shardedPool;
  } WorkerArgs;


  struct Task {
    int shard;
    std::vector<int> row_idxs;
    std::vector<int> original_idxs;
    float* rowsReturned;
  };
  std::atomic<int> currTask{0};
  std::vector<Task> tasks;
  std::vector<BufferPool> pools;
  std::vector<float*> locs;

 private:
  void sortTasksBySize();

  int numShards;
  float** row_locs;

    pthread_t workers[NUM_BUFFER_POOLS];
    WorkerArgs args[NUM_BUFFER_POOLS];
};
