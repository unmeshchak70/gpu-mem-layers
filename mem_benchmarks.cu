#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "baselines.h"
#include "pkm/CycleTimer.h"

#define DEV_ROWS (1 << 21)
#define HOST_ROWS (1 << 21)
#define MAX_BYTES (1 << 30)
#define MAX_ROWS (1 << 20)
#define MAX_PER_ROW (1 << 14)
#define ITERS 20
#define NUM_SETS (ITERS + 1)

#define MAGIC_VALUE 1e30f

float* device_table;
float* host_table;
float* mapped_table;
char* pageable;
float* device_out;
float* host_staging;
float* device_staging;
std::vector<int> device_ids_host, host_ids_host;
int* device_ids;
int* host_ids;
std::vector<int> slots;
int* device_slots;
float* sink;

__global__ void kernel_read_seq(const float* data, size_t n, float* sink) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= n) return;

  float v = data[i];
  if (v == MAGIC_VALUE) *sink = v;
}

__global__ void kernel_gather_rows(const float* table, const int* ids, int m, bool write,
                                   float* out, float* sink) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)m * VALUES_PER_ROW) return;

  int row = (int)(i / VALUES_PER_ROW);
  int col = (int)(i % VALUES_PER_ROW);
  float v = table[(size_t)ids[row] * VALUES_PER_ROW + col];
  if (write) out[i] = v;
  else if (v == MAGIC_VALUE) *sink = v;
}

__global__ void kernel_scatter_rows(const float* staging, const int* slots, int m, float* cache) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)m * VALUES_PER_ROW) return;

  int row = (int)(i / VALUES_PER_ROW);
  int col = (int)(i % VALUES_PER_ROW);
  cache[(size_t)slots[row] * VALUES_PER_ROW + col] = staging[i];
}

int blocks_for(size_t num_threads) {
  return (int)((num_threads + NUM_THREADS - 1) / NUM_THREADS);
}

float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

template <class F>
float median_ms(F run_once) {
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  run_once(ITERS);
  cudaDeviceSynchronize();

  std::vector<float> times(ITERS);
  for (int i = 0; i < ITERS; i++) {
    cudaEventRecord(start);
    run_once(i);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&times[i], start, stop);
  }
  return median(times);
}

void print_csv(const char* bench, size_t bytes, size_t rows, double ms) {
  double s = ms / 1e3;
  printf("%s,%zu,%zu,%.6f,%.3f,%.1f\n", bench, bytes, rows, ms, bytes / s / 1e9, rows / s);
}

void check_rows(const char* name, const int* ids, const int* slots, int m) {
  std::vector<float> row(VALUES_PER_ROW);
  for (int i = 0; i < m; i += m / 64) {
    size_t dst = slots ? slots[i] : i;
    cudaMemcpy(row.data(), device_out + dst * VALUES_PER_ROW, ROW_BYTES, cudaMemcpyDeviceToHost);
    for (int col = 0; col < VALUES_PER_ROW; col++) {
      if (row[col] != synthetic_value(ids[i], col)) {
        fprintf(stderr, "FAIL %s: output row %zu col %d\n", name, dst, col);
        exit(1);
      }
    }
  }
}

void bench_seq(const char* name, const float* data, size_t avail_bytes) {
  for (size_t bytes = 4096; bytes <= MAX_BYTES; bytes *= 2) {
    size_t n = bytes / sizeof(float);
    size_t windows = avail_bytes / bytes;
    float ms = median_ms([&](int i) {
      kernel_read_seq<<<blocks_for(n), NUM_THREADS>>>(data + (i % windows) * n, n, sink);
    });
    print_csv(name, bytes, bytes / ROW_BYTES, ms);
  }
}

void bench_gather(const char* name, bool write, const float* table, const int* ids,
                  const int* ids_host) {
  for (int m = 1; m <= MAX_ROWS; m *= 2) {
    float ms = median_ms([&](int i) {
      kernel_gather_rows<<<blocks_for((size_t)m * VALUES_PER_ROW), NUM_THREADS>>>(
          table, ids + (size_t)i * MAX_ROWS, m, write, device_out, sink);
    });
    print_csv(name, (size_t)m * ROW_BYTES, m, ms);
  }
  if (write) check_rows(name, ids_host + (size_t)(ITERS - 1) * MAX_ROWS, nullptr, MAX_ROWS);
}

void bench_h2d(const char* name, const char* src, size_t avail_bytes) {
  for (size_t bytes = 4096; bytes <= MAX_BYTES; bytes *= 2) {
    size_t windows = avail_bytes / bytes;
    float ms = median_ms([&](int i) {
      cudaMemcpyAsync(device_out, src + (i % windows) * bytes, bytes, cudaMemcpyHostToDevice);
    });
    print_csv(name, bytes, bytes / ROW_BYTES, ms);
  }
}

void bench_per_row() {
  for (int m = 1; m <= MAX_PER_ROW; m *= 2) {
    float ms = median_ms([&](int i) {
      ondemand_fetch(device_out, host_table, host_ids_host.data() + (size_t)i * MAX_ROWS, m);
    });
    print_csv("h2d_per_row", (size_t)m * ROW_BYTES, m, ms);
  }
  check_rows("h2d_per_row", host_ids_host.data() + (size_t)(ITERS - 1) * MAX_ROWS, nullptr,
             MAX_PER_ROW);
}

void bulk_once(const int* ids, int m, cudaEvent_t start, cudaEvent_t stop, float* cpu_ms,
               float* xfer_ms, float* total_ms) {
  double t0 = CycleTimer::currentSeconds();
  #pragma omp parallel for schedule(static) if (m >= 256)
  for (int i = 0; i < m; i++) {
    memcpy(host_staging + (size_t)i * VALUES_PER_ROW,
           host_table + (size_t)ids[i] * VALUES_PER_ROW, ROW_BYTES);
  }
  double t1 = CycleTimer::currentSeconds();

  cudaEventRecord(start);
  cudaMemcpyAsync(device_staging, host_staging, (size_t)m * ROW_BYTES, cudaMemcpyHostToDevice);
  kernel_scatter_rows<<<blocks_for((size_t)m * VALUES_PER_ROW), NUM_THREADS>>>(
      device_staging, device_slots, m, device_out);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  double t2 = CycleTimer::currentSeconds();

  cudaEventElapsedTime(xfer_ms, start, stop);
  *cpu_ms = (float)(1000.0 * (t1 - t0));
  *total_ms = (float)(1000.0 * (t2 - t0));
}

void bench_bulk() {
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  for (int m = 1; m <= MAX_ROWS; m *= 2) {
    std::vector<float> cpu(ITERS), xfer(ITERS), total(ITERS);
    float unused;
    bulk_once(host_ids_host.data() + (size_t)ITERS * MAX_ROWS, m, start, stop, &unused, &unused,
              &unused);
    for (int i = 0; i < ITERS; i++) {
      bulk_once(host_ids_host.data() + (size_t)i * MAX_ROWS, m, start, stop, &cpu[i], &xfer[i],
                &total[i]);
    }
    size_t bytes = (size_t)m * ROW_BYTES;
    print_csv("bulk_cpu", bytes, m, median(cpu));
    print_csv("bulk_xfer", bytes, m, median(xfer));
    print_csv("bulk_total", bytes, m, median(total));
  }
  check_rows("bulk_gather", host_ids_host.data() + (size_t)(ITERS - 1) * MAX_ROWS, slots.data(),
             MAX_ROWS);
}

void make_ids(std::vector<int>& ids_host, int** ids_device, int rows, unsigned seed) {
  size_t n = (size_t)NUM_SETS * MAX_ROWS;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> dist(0, rows - 1);
  ids_host.resize(n);
  for (size_t i = 0; i < n; i++) ids_host[i] = dist(rng);
  cudaMalloc(ids_device, n * sizeof(int));
  cudaMemcpy(*ids_device, ids_host.data(), n * sizeof(int), cudaMemcpyHostToDevice);
}

int main() {
  cudaMalloc(&device_table, DEV_ROWS * ROW_BYTES);
  fill_synthetic(device_table, DEV_ROWS);
  cudaHostAlloc(&host_table, HOST_ROWS * ROW_BYTES, cudaHostAllocMapped);
  cudaHostGetDevicePointer((void**)&mapped_table, host_table, 0);
  fill_synthetic(mapped_table, HOST_ROWS);
  pageable = (char*)malloc(MAX_BYTES);
  memset(pageable, 1, MAX_BYTES);

  cudaMalloc(&device_out, MAX_BYTES);
  cudaMalloc(&sink, sizeof(float));
  cudaHostAlloc(&host_staging, MAX_BYTES, cudaHostAllocDefault);
  cudaMalloc(&device_staging, MAX_BYTES);

  make_ids(device_ids_host, &device_ids, DEV_ROWS, 1);
  make_ids(host_ids_host, &host_ids, HOST_ROWS, 2);
  slots.resize(MAX_ROWS);
  for (int i = 0; i < MAX_ROWS; i++) slots[i] = i;
  std::mt19937 rng(3);
  std::shuffle(slots.begin(), slots.end(), rng);
  cudaMalloc(&device_slots, MAX_ROWS * sizeof(int));
  cudaMemcpy(device_slots, slots.data(), MAX_ROWS * sizeof(int), cudaMemcpyHostToDevice);
  cudaDeviceSynchronize();

  printf("bench,bytes,rows,time_ms,gbps,rows_per_s\n");
  bench_seq("dev_seq", device_table, DEV_ROWS * ROW_BYTES);
  bench_gather("dev_gather", true, device_table, device_ids, device_ids_host.data());
  bench_gather("dev_gather_ro", false, device_table, device_ids, device_ids_host.data());
  bench_seq("zc_seq", mapped_table, HOST_ROWS * ROW_BYTES);
  bench_gather("zc_gather", true, mapped_table, host_ids, host_ids_host.data());
  bench_gather("zc_gather_ro", false, mapped_table, host_ids, host_ids_host.data());
  bench_h2d("h2d_pinned", (const char*)host_table, HOST_ROWS * ROW_BYTES);
  bench_h2d("h2d_pageable", pageable, MAX_BYTES);
  bench_per_row();
  bench_bulk();
  return 0;
}
