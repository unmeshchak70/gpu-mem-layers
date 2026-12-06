#include "CycleTimer.h"
#include <tuple>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <vector>
#include <cuda_runtime.h>

#include "buffer_pool.cu"
#include "lru_cache.cu"
#include "lfu_cache.cu"

const int NUM_SHARDS = 8;

__global__ void kernelWeightedSum(float* rows, const float* scores, float* output,
                                  int queries, int numRows, int valuesPerRow) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= queries * valuesPerRow)
        return;

    int query = index / valuesPerRow;
    int column = index % valuesPerRow;
    float sum = 0.f;

    for (int i = 0; i < numRows; i++) {
        int row = query * numRows + i;
        sum += scores[row] * rows[row * valuesPerRow + column];
    }
    output[index] = sum;
}

// References for learning how to use PyTorch to CUDA implementation
// https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html#registering-backend-implementations-for-an-operator
// https://docs.pytorch.org/cppdocs/api/stable/operators.html
std::tuple<torch::stable::Tensor, double> benchmark_lru(
    torch::stable::Tensor values, torch::stable::Tensor ids, torch::stable::Tensor scores, int64_t capacity) {
    int numQueries = ids.size(0);
    int numRows = ids.size(1);
    int valuesPerRow = values.size(1);
    int numberOfRows = numQueries * numRows;
    int rowsPerPool = capacity / NUM_SHARDS;

    std::vector<BufferPool> pools;
    for(int i = 0; i < NUM_SHARDS; i++) {    
        BufferPool pool(rowsPerPool, valuesPerRow, numberOfRows, values.mutable_data_ptr<float>());
        pools.push_back(pool);
    }
    torch::stable::Tensor rows = torch::stable::new_empty(scores, {numberOfRows, valuesPerRow});
    torch::stable::Tensor output = torch::stable::new_empty(scores, {numQueries, valuesPerRow});
    float* cudaRows = rows.mutable_data_ptr<float>();

    std::vector<int> retrieve(numberOfRows);
    const int threadsPerBlock = 512;
    const int blocks = (numQueries * valuesPerRow + threadsPerBlock - 1) / threadsPerBlock;
    cudaDeviceSynchronize();
    double startTime = CycleTimer::currentSeconds();

    cudaMemcpy(retrieve.data(), ids.const_data_ptr<int>(),
                numberOfRows * sizeof(int), cudaMemcpyDeviceToHost);
    int* rowIds = retrieve.data();
    int shardID = rowIds / numRows;
    for (int j = 0; j < numberOfRows; j++) {
        float* row = pool[shardID].FindLRU(rowIds[j], j);
        cudaMemcpy(cudaRows + j * valuesPerRow, row,
                    sizeof(float) * valuesPerRow, cudaMemcpyDeviceToDevice);
    }

    kernelWeightedSum<<<blocks, threadsPerBlock>>>(
        cudaRows, scores.const_data_ptr<float>(), output.mutable_data_ptr<float>(),
        queries, numRows, valuesPerRow);
    
    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
    double overallDuration = (endTime - startTime) * 1000;
    return {output, overallDuration};
}

STABLE_TORCH_LIBRARY(minimal_pkm_pool, m) {
    m.def("benchmark_lru(Tensor values, Tensor ids, Tensor scores, int capacity) -> (Tensor, float)");
}

STABLE_TORCH_LIBRARY_IMPL(minimal_pkm_pool, CUDA, m) {
    m.impl("benchmark_lru", TORCH_BOX(&benchmark_lru));
}
