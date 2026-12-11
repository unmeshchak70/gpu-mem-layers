#include "buffer_pool.h"
#include "sharded_buffer_pool.h"
#include <cuda_runtime.h>
#include <vector>
#include <pthread.h>
#include <algorithm>

#define NUM_WORKERS 8
#define NUM_THREADS 256

ShardedBufferPool::ShardedBufferPool(int bpSize, int clSize, int bSize, float* vRows) {
    pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
    tasks.reserve(NUM_BUFFER_POOLS);
    cudaMalloc(&row_locs, bSize * sizeof(float*));
    pools.reserve(NUM_BUFFER_POOLS);
    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        pools.emplace_back(bpSize, clSize, bSize, vRows);
        tasks.push_back({i, {}, {}, nullptr});
    }

    for (int i=0; i<NUM_WORKERS; i++) {
        // TODO: Set thread arguments here.
        args[i].threadId = i;
        args[i].querySize = clSize;
        args[i].batchSize = bSize;
        args[i].valueRows = vRows;
    }
}

ShardedBufferPool::~ShardedBufferPool() {
    cudaFree(row_locs);
}



__global__ void combineRows(float* rows_requested, float** values, int numToFetch, int query_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numToFetch * query_size) return;

    int row = i / query_size;
    int col = i % query_size;

    rows_requested[i] = values[row][col]; 
}



void* workerThreadStart(void* threadArgs) {

    ShardedBufferPool::WorkerArgs* args = static_cast<ShardedBufferPool::WorkerArgs*>(threadArgs);
    ShardedBufferPool* sPool = args->shardedPool;

    while(true) {
        int i = sPool->currTask.fetch_add(1);
        if(i >= sPool->tasks.size()) {
            args->finishedAt = ShardedBufferPool::Clock::now();
            break;
        }

        if (args->measureLRU) sPool->tasks[i].lookupStarted = ShardedBufferPool::Clock::now();
        if(args->type == CacheType::Hash) {
            sPool->tasks[i].rowsReturned = sPool->pools[sPool->tasks[i].shard].FindHash(sPool->tasks[i].row_idxs);
        } else if (args->type == CacheType::LRU) {
            sPool->tasks[i].rowsReturned = sPool->pools[sPool->tasks[i].shard].FindLRU(sPool->tasks[i].row_idxs);
        } else if (args->type == CacheType::LFU) {
            sPool->tasks[i].rowsReturned = sPool->pools[sPool->tasks[i].shard].FindLFU(sPool->tasks[i].row_idxs);
        }
        if (args->measureLRU) sPool->tasks[i].lookupFinished = ShardedBufferPool::Clock::now();
        for (int j = 0; j < sPool->tasks[i].original_idxs.size(); j++) {
            sPool->locs[sPool->tasks[i].original_idxs[j]] = sPool->tasks[i].rowsReturned + j * args->querySize;
        }

    }

    return NULL;
    
}


auto ShardedBufferPool::FindHash(std::vector<int>& row_idxs) -> float** {
    locs.resize(row_idxs.size());
    currTask.store(0);
    for(int i = 0; i < NUM_WORKERS; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
        args[i].shardedPool = this;
        args[i].finishedAt = Clock::time_point::max();
        args[i].measureLRU = measureLRU;
    }

    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        tasks[i].row_idxs.clear();
        tasks[i].original_idxs.clear();
    }

    for (int i=0; i<row_idxs.size(); i++) {
        int shard = row_idxs[i] % NUM_BUFFER_POOLS;
        tasks[shard].row_idxs.push_back(row_idxs[i]);
        tasks[shard].original_idxs.push_back(i);
    }

    for (int i=0; i<NUM_WORKERS; i++) {
        args[i].type = CacheType::Hash;
        if (i != 0) {
            pthread_create(&workers[i], NULL, workerThreadStart, &args[i]);
            if (measureLRU && i == 1) dispatchStarted = Clock::now();
        }
    }

    lastWorkerLaunch = Clock::now();
    workerThreadStart(&args[0]);

    // wait for worker threads to complete
    for (int i=1; i<NUM_WORKERS; i++)
        pthread_join(workers[i], NULL);

    if (measureLRU) workersJoined = Clock::now();
    firstWorkerFinish = args[0].finishedAt;
    for (int i = 1; i < NUM_WORKERS; i++) {
        firstWorkerFinish = std::min(firstWorkerFinish, args[i].finishedAt);
    }

    cudaDeviceSynchronize();
    cudaMemcpy(row_locs, locs.data(),
               locs.size() * sizeof(float*), cudaMemcpyHostToDevice);

    if (measureLRU) pointersReady = Clock::now();
    return row_locs;
}

void ShardedBufferPool::measureLookupIntervals() {
    using Ms = std::chrono::duration<double, std::milli>;
    struct Event { Clock::time_point time; int delta; };
    std::array<Event, 2 * NUM_BUFFER_POOLS> events;
    size_t eventCount = 0;
    for (const auto& task : tasks) {
        if (task.lookupFinished <= dispatchStarted) continue;
        events[eventCount++] = {std::max(task.lookupStarted, dispatchStarted), 1};
        events[eventCount++] = {task.lookupFinished, -1};
    }
    std::sort(events.begin(), events.begin() + eventCount, [](const Event& a, const Event& b) {
        return a.time < b.time;
    });
    lookupMs.fill(0.0);
    int active = 0;
    auto previous = dispatchStarted;
    for (size_t i = 0; i < eventCount; ++i) {
        const auto& event = events[i];
        lookupMs[std::min(active, 2)] += Ms(event.time - previous).count();
        active += event.delta;
        previous = event.time;
    }
    lookupMs[0] += Ms(workersJoined - previous).count();
}

auto ShardedBufferPool::FindLRU(std::vector<int>& row_idxs) -> float** {
    locs.resize(row_idxs.size());
    currTask.store(0);
    for(int i = 0; i < NUM_WORKERS; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
        args[i].shardedPool = this;
        args[i].finishedAt = Clock::time_point::max();
        args[i].measureLRU = measureLRU;
    }

    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        tasks[i].row_idxs.clear();
        tasks[i].original_idxs.clear();
    }

    for (int i=0; i<row_idxs.size(); i++) {
        int shard = row_idxs[i] % NUM_BUFFER_POOLS;
        tasks[shard].row_idxs.push_back(row_idxs[i]);
        tasks[shard].original_idxs.push_back(i);
    }

    for (int i=0; i<NUM_WORKERS; i++) {
        args[i].type = CacheType::LRU;
        if (i != 0) {
            pthread_create(&workers[i], NULL, workerThreadStart, &args[i]);
            if (measureLRU && i == 1) dispatchStarted = Clock::now();
        }
    }

    lastWorkerLaunch = Clock::now();
    workerThreadStart(&args[0]);

    // wait for worker threads to complete
    for (int i=1; i<NUM_WORKERS; i++)
        pthread_join(workers[i], NULL);

    if (measureLRU) workersJoined = Clock::now();
    firstWorkerFinish = args[0].finishedAt;
    for (int i = 1; i < NUM_WORKERS; i++) {
        firstWorkerFinish = std::min(firstWorkerFinish, args[i].finishedAt);
    }

    cudaDeviceSynchronize();
    cudaMemcpy(row_locs, locs.data(),
               locs.size() * sizeof(float*), cudaMemcpyHostToDevice);

    if (measureLRU) pointersReady = Clock::now();
    return row_locs;
}

auto ShardedBufferPool::FindLFU(std::vector<int>& row_idxs) -> float** {
    locs.resize(row_idxs.size());
    currTask.store(0);
    for(int i = 0; i < NUM_WORKERS; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
        args[i].shardedPool = this;
    }

    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        tasks[i].row_idxs.clear();
        tasks[i].original_idxs.clear();
    }

    for (int i=0; i<row_idxs.size(); i++) {
        int shard = row_idxs[i] % NUM_BUFFER_POOLS;
        tasks[shard].row_idxs.push_back(row_idxs[i]);
        tasks[shard].original_idxs.push_back(i);
    }

    for (int i=0; i<NUM_WORKERS; i++) {
        args[i].type = CacheType::LFU;
        if(i != 0) pthread_create(&workers[i], NULL, workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // wait for worker threads to complete
    for (int i=1; i<NUM_WORKERS; i++)
        pthread_join(workers[i], NULL);

    cudaDeviceSynchronize();
    cudaMemcpy(row_locs, locs.data(),
               locs.size() * sizeof(float*), cudaMemcpyHostToDevice);

    return row_locs;
}
