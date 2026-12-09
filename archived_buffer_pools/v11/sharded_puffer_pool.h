#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <queue>
#include <unordered_map>
#include <utility>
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
  using HotEntry = std::pair<int, int>;
  using HotHeap = std::priority_queue<HotEntry, std::vector<HotEntry>, std::greater<HotEntry>>;
  void refreshHotRows(HotHeap& heap);
  float* findRows(std::vector<int>& row_idxs, CacheType policy);
  void selectHotRows(HotHeap& heap, int id, int count);

  static constexpr int hotCapacity = 128;

  std::vector<BufferPool> pools;
  int numShards;
  float* rows_requested;
  float** row_locs;
  float* hot_rows;
  const void* mappedRows;
  void* deviceHotUpdates = nullptr;
  int querySize = 0;
  std::unordered_map<int, int> hotIdx;
  std::unordered_map<int, int> hotCnts;
  std::array<int, hotCapacity> slotRows;
  std::vector<std::int8_t> hotSlots;
  std::vector<int> counts;
  std::vector<int> touched;
  std::vector<float*> locations;

    pthread_t workers[NUM_BUFFER_POOLS];
    WorkerArgs args[NUM_BUFFER_POOLS];
};
