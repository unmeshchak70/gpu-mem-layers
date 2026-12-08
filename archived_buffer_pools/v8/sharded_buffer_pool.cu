#pragma once

#include "buffer_pool.h"
#include "sharded_puffer_pool.h"
#include <cuda_runtime.h>
#include <mutex>
#include <vector>
#include <pthread.h>
#include <omp.h>
#include <atomic>

#define NUM_BUFFER_POOLS 8
#define NUM_THREADS 256
#define ROWS_PER_TASK 1024

ShardedBufferPool::ShardedBufferPool(int bpSize, int clSize, int bSize, float* vRows) {
    cudaMalloc(&rows_requested, bSize * clSize * sizeof(float));
    cudaMalloc(&row_locs, bSize * sizeof(float*));
    pools.reserve(NUM_BUFFER_POOLS);
    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        pools.emplace_back(bpSize, clSize, bSize, vRows);
    }
    numShards = NUM_BUFFER_POOLS;

    for (int i=0; i<NUM_BUFFER_POOLS; i++) {
        // TODO: Set thread arguments here.
        args[i].threadId = i;
        args[i].querySize = clSize;
        args[i].batchSize = bSize;
        args[i].valueRows = vRows;
        args[i].numShards = NUM_BUFFER_POOLS;
        args[i].bufferPools = this;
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

    while(true) {   
        int taskNum = args->bufferPools->nextTask.fetch_add(1);
        if(taskNum>args->bufferPools->numTasks) {
            return NULL;
        } 
        ShardedBufferPool::Task& task = args->bufferPools->workQ[taskNum];


        std::lock_guard<std::mutex> lock(args->bufferPools->shardLocks[task.shard]);
        BufferPool& pool = args->bufferPools->pools[task.shard];
    
        float* rowsReturnedWorker;
        if(args->type == CacheType::Hash) {
            rowsReturnedWorker=pool.FindHash(args->row_idxs);
        } else if (args->type == CacheType::LRU) {
            rowsReturnedWorker=pool.FindLRU(args->row_idxs);
        } else if (args->type == CacheType::LFU) {
            rowsReturnedWorker=pool.FindLFU(args->row_idxs);
        }

        for(int j = 0; j < task.original_idxs.size(); j++) {
            args->bufferPools->locs[task.original_idxs[j]] = task.rowsReturnedWorker+j*task.querySize;
        }
    }
    return NULL;
    
}


auto ShardedBufferPool::FindHash(std::vector<int>& row_idxs) -> float* {
    for(int i = 0; i < numShards; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
    }

    workQ.clear();
    nextTask.store(0);
    locs.resize(row_idxs.size());

    std::vector<Task> taskSharding(numShards); 
    for (int i=0; i<row_idxs.size(); i+=ROWS_PER_TASK) {
        taskSharding.clear();
        for(int j = 0; j < ROWS_PER_TASK; j++) {
            int shard = row_idxs[j] % numShards;
            taskSharding[shard].row_idxs.push_back(row_idxs[j]);
            taskSharding[shard].original_idxs.push_back(j);
        }
        for(int i = 0; i < numShards; i++) {
            if(taskSharding[i].size() != 0) {
                taskSharding[i].shard = i;
                workQ.push_back(std::move(taskSharding[i]));
                numTasks++;
            }
        }
    }

    for (int i=0; i<numShards; i++) {
        args[i].type = CacheType::Hash;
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


auto ShardedBufferPool::FindLRU(std::vector<int>& row_idxs) -> float* {
    for(int i = 0; i < numShards; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
    }

    for (int i=0; i<row_idxs.size(); i++) {
        int shard = row_idxs[i] % numShards;
        args[shard].row_idxs.push_back(row_idxs[i]);
        args[shard].original_idxs.push_back(i);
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
    for(int i = 0; i < numShards; i++) {
        for(int j = 0; j < args[i].original_idxs.size(); j++) {
            locs[args[i].original_idxs[j]] = args[i].rowsReturnedWorker+j*args[i].querySize;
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
    for(int i = 0; i < numShards; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
    }

    for (int i=0; i<row_idxs.size(); i++) {
        int shard = row_idxs[i] % numShards;
        args[shard].row_idxs.push_back(row_idxs[i]);
        args[shard].original_idxs.push_back(i);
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
    for(int i = 0; i < numShards; i++) {
        for(int j = 0; j < args[i].original_idxs.size(); j++) {
            locs[args[i].original_idxs[j]] = args[i].rowsReturnedWorker+j*args[i].querySize;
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