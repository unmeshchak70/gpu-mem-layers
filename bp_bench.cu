#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "baselines.h"
#include "buffer_pool/buffer_pool.h"
#include "buffer_pool/sharded_puffer_pool.h"
#include "pkm/CycleTimer.h"

const double CACHE_FRACS[] = {0.05, 0.10, 0.25};

int num_rows, k, ids_per_batch, num_lookups, num_batches;
std::string policy;
int* ids;
float* host_table;
float* mapped_table;
std::vector<float> weights;
float* device_weights;
float* device_output;
int* device_ids;

const int* batch_ids(int b) { return ids + (size_t)b * ids_per_batch; }

void check_output(const std::string& name, int b) {
  const int* batch = batch_ids(b);
  std::vector<float> y(VALUES_PER_ROW);
  for (int n = 0; n < num_lookups; n += 32) {
    cudaMemcpy(y.data(), device_output + (size_t)n * VALUES_PER_ROW, ROW_BYTES, cudaMemcpyDeviceToHost);
    for (int col = 0; col < VALUES_PER_ROW; col++) {
      float expected = 0.f;
      for (int j = 0; j < k; j++) {
        expected += weights[n * k + j] * synthetic_value(batch[n * k + j], col);
      }
      if (fabsf(y[col] - expected) > 1e-4f) {
        fprintf(stderr, "FAIL %s: batch %d lookup %d col %d = %f, want %f\n", name.c_str(), b, n,
                col, y[col], expected);
        exit(1);
      }
    }
  }
}

template <class F>
void run_batches(const std::string& name, int cache_rows, F run_batch) {
  for (int b = 0; b < num_batches; b++) {
    double start = CycleTimer::currentSeconds();
    run_batch(b);
    cudaDeviceSynchronize();
    double ms = 1000.0 * (CycleTimer::currentSeconds() - start);

    if (b == 0 || b == num_batches - 1) check_output(name, b);
    printf("%s,%d,%d,%.4f\n", name.c_str(), cache_rows, b, ms);
  }
}

template <class Pool>
void run_pool(const std::string& name, int rows_per_pool, int num_pools) {
  Pool pool(rows_per_pool, VALUES_PER_ROW, ids_per_batch, host_table);
  std::vector<int> batch;
  run_batches(name, rows_per_pool * num_pools, [&](int b) {
    batch.assign(batch_ids(b), batch_ids(b) + ids_per_batch);
    float* rows;
    if (policy == "lru") rows = pool.FindLRU(batch);
    else if (policy == "lfu") rows = pool.FindLFU(batch);
    else rows = pool.FindHash(batch);
    weighted_sum(rows, nullptr, device_weights, num_lookups, k, device_output);
  });
}

int main(int argc, char** argv) {
  if (argc != 6) {
    fprintf(stderr, "usage: bp_bench <trace.bin> <rows> <k> <ids per batch> <lru|lfu|hash>\n");
    return 1;
  }
  num_rows = atoi(argv[2]);
  k = atoi(argv[3]);
  ids_per_batch = atoi(argv[4]);
  policy = argv[5];
  num_lookups = ids_per_batch / k;

  std::ifstream trace_file(argv[1], std::ios::binary | std::ios::ate);
  size_t ids_bytes = (size_t)ids_per_batch * sizeof(int);
  num_batches = (int)(trace_file.tellg() / ids_bytes);
  trace_file.seekg(0);
  cudaMallocHost(&ids, num_batches * ids_bytes);
  trace_file.read((char*)ids, num_batches * ids_bytes);

  size_t table_bytes = (size_t)num_rows * ROW_BYTES;
  cudaHostAlloc(&host_table, table_bytes, cudaHostAllocMapped);
  cudaHostGetDevicePointer((void**)&mapped_table, host_table, 0);
  fill_synthetic(mapped_table, num_rows);

  std::mt19937 rng(0);
  std::uniform_real_distribution<float> uniform(0.f, 1.f);
  weights.resize(ids_per_batch);
  for (int i = 0; i < ids_per_batch; i++) weights[i] = uniform(rng) / k;

  cudaMalloc(&device_weights, ids_per_batch * sizeof(float));
  cudaMalloc(&device_output, (size_t)num_lookups * ROW_BYTES);
  cudaMalloc(&device_ids, ids_bytes);
  cudaMemcpy(device_weights, weights.data(), ids_per_batch * sizeof(float), cudaMemcpyHostToDevice);

  printf("strategy,cache_rows,batch,ms\n");

  float* device_table;
  cudaMalloc(&device_table, table_bytes);
  fill_synthetic(device_table, num_rows);
  run_batches("device", num_rows, [&](int b) {
    cudaMemcpy(device_ids, batch_ids(b), ids_bytes, cudaMemcpyHostToDevice);
    weighted_sum(device_table, device_ids, device_weights, num_lookups, k, device_output);
  });
  cudaFree(device_table);

  run_batches("zerocopy", 0, [&](int b) {
    cudaMemcpy(device_ids, batch_ids(b), ids_bytes, cudaMemcpyHostToDevice);
    weighted_sum(mapped_table, device_ids, device_weights, num_lookups, k, device_output);
  });

  float* staged;
  cudaMalloc(&staged, (size_t)ids_per_batch * ROW_BYTES);
  run_batches("ondemand", 0, [&](int b) {
    ondemand_fetch(staged, host_table, batch_ids(b), ids_per_batch);
    weighted_sum(staged, nullptr, device_weights, num_lookups, k, device_output);
  });
  cudaFree(staged);

  for (double f : CACHE_FRACS) {
    run_pool<BufferPool>("pool_" + policy, (int)(f * num_rows), 1);
  }
  for (double f : CACHE_FRACS) {
    run_pool<ShardedBufferPool>("sharded_" + policy, (int)(f * num_rows) / NUM_BUFFER_POOLS,
                                NUM_BUFFER_POOLS);
  }

  cudaFree(device_ids);
  cudaFree(device_output);
  cudaFree(device_weights);
  cudaFreeHost(host_table);
  cudaFreeHost(ids);
  return 0;
}
