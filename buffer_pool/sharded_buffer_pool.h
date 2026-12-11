#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>
#include <atomic>
#include <chrono>

#include "buffer_pool.h"
#include <pthread.h>

#define NUM_BUFFER_POOLS 16

enum class CacheType {LRU, Hash, LFU};

class ShardedBufferPool {
 public:
  using Clock = std::chrono::steady_clock;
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
    Clock::time_point finishedAt;
    bool measureLRU = false;
  } WorkerArgs;


  struct Task {
    int shard;
    std::vector<int> row_idxs;
    std::vector<int> original_idxs;
    float* rowsReturned;
    Clock::time_point lookupStarted;
    Clock::time_point lookupFinished;
  };
  std::atomic<int> currTask{0};
  std::vector<Task> tasks;
  std::vector<BufferPool> pools;
  std::vector<float*> locs;
  Clock::time_point lastWorkerLaunch;
  Clock::time_point firstWorkerFinish;
  bool measureLRU = false;
  Clock::time_point dispatchStarted;
  Clock::time_point workersJoined;
  Clock::time_point pointersReady;
  // Intervals with zero, one, or at least two workers inside FindLRU.
  std::array<double, 3> lookupMs{};
  void measureLookupIntervals();

 private:

  int numShards;
  float** row_locs;

    pthread_t workers[NUM_BUFFER_POOLS];
    WorkerArgs args[NUM_BUFFER_POOLS];
};
