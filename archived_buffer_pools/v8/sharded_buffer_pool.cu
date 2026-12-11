#include "buffer_pool.h"
#include "sharded_buffer_pool.h"
#include <cuda_runtime.h>
#include <mutex>
#include <vector>
#include <pthread.h>
#include <algorithm>

#define NUM_THREADS 256

ShardedBufferPool::ShardedBufferPool(int bpSize, int clSize, int bSize, float* vRows) {
    cudaMalloc(&rows_requested, bSize * clSize * sizeof(float));
    cudaMalloc(&task_rows, (size_t)bSize * clSize * sizeof(float));
    cudaMalloc(&row_locs, bSize * sizeof(float*));
    pools.reserve(NUM_BUFFER_POOLS);
    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        pools.emplace_back(bpSize, clSize, bSize, vRows);
    }
    numShards = NUM_BUFFER_POOLS;

    for (int i=0; i<NUM_BUFFER_POOLS; i++) {
        args[i].querySize = clSize;
        args[i].bufferPools = this;
    }
}

ShardedBufferPool::~ShardedBufferPool() {
    cudaFree(rows_requested);
    cudaFree(row_locs);
    cudaFree(task_rows);
}



__global__ void combineRows(float* rows_requested, float** values, int numToFetch, int query_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numToFetch * query_size) return;

    int row = i / query_size;
    int col = i % query_size;

    rows_requested[i] = values[row][col]; 
}



void* workerThreadStart(void* threadArgs) {
    auto* args = static_cast<ShardedBufferPool::WorkerArgs*>(threadArgs);
    auto& sharded = *args->bufferPools;
    const size_t width = args->querySize;

    while (true) {
        const int taskNum = sharded.nextTask.fetch_add(1);
        if (static_cast<size_t>(taskNum) >= sharded.workQ.size()) return nullptr;

        auto& task = sharded.workQ[taskNum];
        std::lock_guard<std::mutex> lock(sharded.shardLocks[task.shard]);
        auto& pool = sharded.pools[task.shard];

        float* rows;
        switch (args->type) {
            case CacheType::Hash: rows = pool.FindHash(task.row_idxs); break;
            case CacheType::LRU:  rows = pool.FindLRU(task.row_idxs); break;
            case CacheType::LFU:  rows = pool.FindLFU(task.row_idxs); break;
        }

        // The next task on this shard reuses its output buffer.
        float* saved = sharded.task_rows + static_cast<size_t>(task.offset) * width;
        cudaMemcpy(saved, rows, task.row_idxs.size() * width * sizeof(float),
                   cudaMemcpyDeviceToDevice);
        cudaStreamSynchronize(0);
        for (size_t j = 0; j < task.original_idxs.size(); ++j) {
            sharded.locs[task.original_idxs[j]] = saved + j * width;
        }
    }
}

auto ShardedBufferPool::Find(std::vector<int>& row_idxs, CacheType type) -> float* {
    if (row_idxs.empty()) return rows_requested;

    workQ.clear();
    nextTask.store(0);
    locs.resize(row_idxs.size());

    int offset = 0;
    for (size_t first = 0; first < row_idxs.size(); first += ROWS_PER_TASK) {
        std::vector<Task> taskSharding(numShards);
        const size_t end = std::min(first + ROWS_PER_TASK, row_idxs.size());
        for (size_t j = first; j < end; ++j) {
            const int shard = row_idxs[j] % numShards;
            taskSharding[shard].row_idxs.push_back(row_idxs[j]);
            taskSharding[shard].original_idxs.push_back(j);
        }
        for (int shard = 0; shard < numShards; ++shard) {
            auto& task = taskSharding[shard];
            if (task.row_idxs.empty()) continue;
            task.shard = shard;
            task.offset = offset;
            offset += task.row_idxs.size();
            workQ.push_back(std::move(task));
        }
    }

    for (int i=0; i<numShards; i++) {
        args[i].type = type;
        if(i != 0) pthread_create(&workers[i], NULL, workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // wait for worker threads to complete
    for (int i=1; i<numShards; i++)
        pthread_join(workers[i], NULL);

    cudaDeviceSynchronize();

    cudaMemcpy(row_locs, locs.data(),
               locs.size() * sizeof(float*), cudaMemcpyHostToDevice);


    int blocks = (row_idxs.size()*args[0].querySize + NUM_THREADS - 1)/NUM_THREADS;

    combineRows<<<blocks,NUM_THREADS>>>(rows_requested, row_locs, row_idxs.size(), args[0].querySize);
    cudaDeviceSynchronize();
    return rows_requested;
}


auto ShardedBufferPool::FindHash(std::vector<int>& row_idxs) -> float* {
    return Find(row_idxs, CacheType::Hash);
}

auto ShardedBufferPool::FindLRU(std::vector<int>& row_idxs) -> float* {
    return Find(row_idxs, CacheType::LRU);
}

auto ShardedBufferPool::FindLFU(std::vector<int>& row_idxs) -> float* {
    return Find(row_idxs, CacheType::LFU);
}
