#pragma once

#include "buffer_pool.h"
#include "sharded_puffer_pool.h"
#include <cuda_runtime.h>
#include <vector>
#include <pthread.h>

#define NUM_BUFFER_POOLS 32;
#define NUM_WORKERS 8
#define NUM_THREADS 256

ShardedBufferPool::ShardedBufferPool(int bpSize, int clSize, int bSize, float* vRows) {
    tasks.resize(NUM_THREADS);
    cudaMalloc(&rows_requested, bSize * clSize * sizeof(float));
    cudaMalloc(&row_locs, bSize * sizeof(float*));
    pools.reserve(NUM_BUFFER_POOLS);
    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        pools.emplace_back(bpSize, clSize, bSize, vRows);
        tasks.push_back({i, {}, {}, nullptr});
    }
    numShards = NUM_BUFFER_POOLS;

    for (int i=0; i<NUM_WORKERS; i++) {
        // TODO: Set thread arguments here.
        args[i].threadId = i;
        args[i].querySize = clSize;
        args[i].batchSize = bSize;
        args[i].valueRows = vRows;
    }
}

ShardedBufferPool::~ShardedBufferPool() {
    cudaFree(rows_requested);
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
            return nullptr;
        }

        if(args->type == CacheType::Hash) {
            sPool->tasks[i].rowsReturned = sPool->pools[sPool->tasks[i].shard].FindHash(sPool->tasks[i].row_idxs);
        } else if (args->type == CacheType::LRU) {
            sPool->tasks[i].rowsReturned = sPool->pools[sPool->tasks[i].shard].FindLRU(sPool->tasks[i].row_idxs);
        } else if (args->type == CacheType::LFU) {
            sPool->tasks[i].rowsReturned = sPool->pools[sPool->tasks[i].shard].FindLFU(sPool->tasks[i].row_idxs);
        }

    }

    return NULL;
    
}


auto ShardedBufferPool::FindHash(std::vector<int>& row_idxs) -> float* {
    currTask.store(0);
    for(int i = 0; i < NUM_WORKERS; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
        args[i].shardedPool = this;
    }

    for (int i=0; i<row_idxs.size(); i++) {
        int shard = row_idxs[i] % numShards;
        tasks[shard].row_idxs.push_back(row_idxs[i]);
        tasks[shard].original_idxs.push_back(i);
    }

    for (int i=0; i<numShards; i++) {
        args[i].type = CacheType::LRU;
        if(i != 0) pthread_create(&workers[i], NULL, workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // wait for worker threads to complete
    for (int i=1; i<numShards; i++)
        pthread_join(workers[i], NULL);

    std::vector<float*> locs(row_idxs.size());
    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        for(int j = 0; j < tasks[i].original_idxs.size(); j++) {
            locs[tasks[i].original_idxs[j]] = tasks[i].rowsReturned+j*args[0].querySize;
        }
    }

    cudaDeviceSynchronize();

    cudaMemcpy(row_locs, locs.data(),
               locs.size() * sizeof(float*), cudaMemcpyHostToDevice);


    int blocks = (row_idxs.size()*args[0].querySize + NUM_THREADS - 1)/NUM_THREADS;

    combineRows<<<blocks,NUM_THREADS>>>(rows_requested, row_locs, row_idxs.size(), args[0].querySize);
    cudaDeviceSynchronize();
    return rows_requested;
}


auto ShardedBufferPool::FindLRU(std::vector<int>& row_idxs) -> float* {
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
        int shard = row_idxs[i] % numShards;
        tasks[shard].row_idxs.push_back(row_idxs[i]);
        tasks[shard].original_idxs.push_back(i);
    }

    for (int i=0; i<numShards; i++) {
        args[i].type = CacheType::LRU;
        if(i != 0) pthread_create(&workers[i], NULL, workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // wait for worker threads to complete
    for (int i=1; i<numShards; i++)
        pthread_join(workers[i], NULL);

    std::vector<float*> locs(row_idxs.size());
    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        for(int j = 0; j < tasks[i].original_idxs.size(); j++) {
            locs[tasks[i].original_idxs[j]] = tasks[i].rowsReturned+j*args[0].querySize;
        }
    }

    cudaDeviceSynchronize();

    cudaMemcpy(row_locs, locs.data(),
               locs.size() * sizeof(float*), cudaMemcpyHostToDevice);


    int blocks = (row_idxs.size()*args[0].querySize + NUM_THREADS - 1)/NUM_THREADS;

    combineRows<<<blocks,NUM_THREADS>>>(rows_requested, row_locs, row_idxs.size(), args[0].querySize);
    cudaDeviceSynchronize();
    return rows_requested;
}

auto ShardedBufferPool::FindLFU(std::vector<int>& row_idxs) -> float* {
    currTask.store(0);
    for(int i = 0; i < NUM_WORKERS; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
        args[i].shardedPool = this;
    }

    for (int i=0; i<row_idxs.size(); i++) {
        int shard = row_idxs[i] % numShards;
        tasks[shard].row_idxs.push_back(row_idxs[i]);
        tasks[shard].original_idxs.push_back(i);
    }

    for (int i=0; i<numShards; i++) {
        args[i].type = CacheType::LFU;
        if(i != 0) pthread_create(&workers[i], NULL, workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // wait for worker threads to complete
    for (int i=1; i<numShards; i++)
        pthread_join(workers[i], NULL);

    std::vector<float*> locs(row_idxs.size());
    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        for(int j = 0; j < tasks[i].original_idxs.size(); j++) {
            locs[tasks[i].original_idxs[j]] = tasks[i].rowsReturned+j*args[0].querySize;
        }
    }

    cudaDeviceSynchronize();

    cudaMemcpy(row_locs, locs.data(),
               locs.size() * sizeof(float*), cudaMemcpyHostToDevice);


    int blocks = (row_idxs.size()*args[0].querySize + NUM_THREADS - 1)/NUM_THREADS;

    combineRows<<<blocks,NUM_THREADS>>>(rows_requested, row_locs, row_idxs.size(), args[0].querySize);
    cudaDeviceSynchronize();
    return rows_requested;
}