#pragma once

#include "buffer_pool.h"
#include "sharded_buffer_pool.h"
#include <cuda_runtime.h>
#include <queue>
#include <vector>
#include <pthread.h>

#define NUM_BUFFER_POOLS 8
#define NUM_THREADS 256
#define HOT_CACHE_SIZE 128

ShardedBufferPool::ShardedBufferPool(int bpSize, int clSize, int bSize, float* vRows) {
    cudaMalloc(&rows_requested, bSize * clSize * sizeof(float));
    cudaMalloc(&row_locs, bSize * sizeof(float*));
    cudaMalloc(&hot_rows, HOT_CACHE_SIZE * clSize * sizeof(float));
    cudaMalloc(&hot_row_ids, HOT_CACHE_SIZE * sizeof(int));
    pools.reserve(NUM_BUFFER_POOLS);
    for(int i = 0; i < NUM_BUFFER_POOLS; i++) {
        pools.emplace_back(bpSize, clSize, bSize, vRows);
    }
    numShards = NUM_BUFFER_POOLS;
    querySize = clSize;

    for (int i=0; i<NUM_BUFFER_POOLS; i++) {
        // TODO: Set thread arguments here.
        args[i].threadId = i;
        args[i].querySize = clSize;
        args[i].batchSize = bSize;
        args[i].valueRows = vRows;
        args[i].pool = &pools[i];
        args[i].numShards = NUM_BUFFER_POOLS;
    }
}

ShardedBufferPool::~ShardedBufferPool() {
    cudaFree(rows_requested);
    cudaFree(row_locs);
    cudaFree(hot_rows);
    cudaFree(hot_row_ids);
}



__global__ void combineRows(float* rows_requested, float** values, int numToFetch, int query_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numToFetch * query_size) return;

    int row = i / query_size;
    int col = i % query_size;

    rows_requested[i] = values[row][col]; 
}



void* workerThreadStart(void* threadArgs) {

    WorkerArgs* args = static_cast<WorkerArgs*>(threadArgs);
    
    if(args->type == CacheType::Hash) {
        args->rowsReturnedWorker=args->pool->FindHash(args->row_idxs);
    } else if (args->type == CacheType::LRU) {
        args->rowsReturnedWorker=args->pool->FindLRU(args->row_idxs);
    } else if (args->type == CacheType::LFU) {
        args->rowsReturnedWorker=args->pool->FindLFU(args->row_idxs);
    }

    return NULL;
    
}


__global__ void updateHotRows(float* hot_rows, float* values, int* row_ids, int numRows, int query_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numRows * query_size) return;

    int row = i / query_size;
    int col = i % query_size;

    hot_rows[i] = values[(size_t)row_ids[row]*query_size+col];
}


auto ShardedBufferPool::FindHash(std::vector<int>& row_idxs) -> float* {
    hotCnts.clear();
    std::vector<float*> locs(row_idxs.size());

    for(int i = 0; i < numShards; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
    }

    std::priority_queue<std::pair<int, int>, std::vector<std::pair<int, int>>, std::greater<std::pair<int, int>>> minHeap;

    for (int i=0; i<row_idxs.size(); i++) {

        auto it = hotIdx.find(row_idxs[i]);
        if(it != hotIdx.end()) {
            locs[i] = hot_rows + hotIdx[row_idxs[i]]*querySize;
            continue;
        }

        int shard = row_idxs[i] % numShards;
        args[shard].row_idxs.push_back(row_idxs[i]);
        args[shard].original_idxs.push_back(i);
        hotCnts[row_idxs[i]]++;

    }

    for (const auto &[idx, cnt]: hotCnts) {
        if(minHeap.size() >= HOT_CACHE_SIZE) {
            if(minHeap.top().first < cnt) {
                minHeap.pop();
                minHeap.push({cnt, idx});
            }
        } else {
            minHeap.push({cnt, idx});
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

    hotIdx.clear();
    std::vector<int> rowIds;
    while(!minHeap.empty()) {
        int rowId = minHeap.top().second;
        minHeap.pop();
        hotIdx[rowId] = rowIds.size();
        rowIds.push_back(rowId);
    }

    if(rowIds.empty()) return;

    cudaMemcpy(hot_row_ids, rowIds.data(), rowIds.size() * sizeof(int), cudaMemcpyHostToDevice);
    int blocks = (rowIds.size()*querySize + NUM_THREADS - 1)/NUM_THREADS;
    updateHotRows<<<blocks, NUM_THREADS>>>(hot_rows, args[0].valueRows, hot_row_ids, rowIds.size(), querySize);
    cudaDeviceSynchronize();

    return rows_requested;
}


auto ShardedBufferPool::FindLRU(std::vector<int>& row_idxs) -> float* {
    hotCnts.clear();
    std::vector<float*> locs(row_idxs.size());

    for(int i = 0; i < numShards; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
    }

    std::priority_queue<std::pair<int, int>, std::vector<std::pair<int, int>>, std::greater<std::pair<int, int>>> minHeap;

    for (int i=0; i<row_idxs.size(); i++) {

        hotCnts[row_idxs[i]]++;
        auto it = hotIdx.find(row_idxs[i]);
        if(it != hotIdx.end()) {
            locs[i] = hot_rows + hotIdx[row_idxs[i]]*querySize;
            continue;
        }

        int shard = row_idxs[i] % numShards;
        args[shard].row_idxs.push_back(row_idxs[i]);
        args[shard].original_idxs.push_back(i);

    }

    for (const auto &[idx, cnt]: hotCnts) {
        if(minHeap.size() >= HOT_CACHE_SIZE) {
            if(minHeap.top().first < cnt) {
                minHeap.pop();
                minHeap.push({cnt, idx});
            }
        } else {
            minHeap.push({cnt, idx});
        }
    }

    for (int i=0; i<numShards; i++) {
        args[i].type = CacheType::LRU;
        if(i != 0) pthread_create(&workers[i], NULL, workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // wait for worker threads to complete
    for (int i=1; i<numShards; i++)
        pthread_join(workers[i], NULL);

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

    hotIdx.clear();
    std::vector<int> rowIds;
    while(!minHeap.empty()) {
        int rowId = minHeap.top().second;
        minHeap.pop();
        hotIdx[rowId] = rowIds.size();
        rowIds.push_back(rowId);
    }
    updateHotRows(rowIds);

    return rows_requested;
}

auto ShardedBufferPool::FindLFU(std::vector<int>& row_idxs) -> float* {
    hotCnts.clear();
    std::vector<float*> locs(row_idxs.size());

    for(int i = 0; i < numShards; i++) {
        args[i].row_idxs.clear();
        args[i].original_idxs.clear();
    }

    std::priority_queue<std::pair<int, int>, std::vector<std::pair<int, int>>, std::greater<std::pair<int, int>>> minHeap;

    for (int i=0; i<row_idxs.size(); i++) {

        auto it = hotIdx.find(row_idxs[i]);
        if(it != hotIdx.end()) {
            locs[i] = hot_rows + hotIdx[row_idxs[i]]*querySize;
            continue;
        }

        int shard = row_idxs[i] % numShards;
        args[shard].row_idxs.push_back(row_idxs[i]);
        args[shard].original_idxs.push_back(i);
        hotCnts[row_idxs[i]]++;

    }

    for (const auto &[idx, cnt]: hotCnts) {
        if(minHeap.size() >= HOT_CACHE_SIZE) {
            if(minHeap.top().first < cnt) {
                minHeap.pop();
                minHeap.push({cnt, idx});
            }
        } else {
            minHeap.push({cnt, idx});
        }
    }

    for (int i=0; i<numShards; i++) {
        args[i].type = CacheType::LFU;
        if(i != 0) pthread_create(&workers[i], NULL, workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // wait for worker threads to complete
    for (int i=1; i<numShards; i++)
        pthread_join(workers[i], NULL);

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

    hotIdx.clear();
    std::vector<int> rowIds;
    while(!minHeap.empty()) {
        int rowId = minHeap.top().second;
        minHeap.pop();
        hotIdx[rowId] = rowIds.size();
        rowIds.push_back(rowId);
    }
    updateHotRows(rowIds);

    return rows_requested;
}