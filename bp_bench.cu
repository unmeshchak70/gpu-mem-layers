#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "baselines.cuh"
#include "buffer_pool/buffer_pool.cuh"
#include "buffer_pool/buffer_pool.h"

using namespace pkm;

struct Args {
  std::string trace;
  std::string only = "device,zerocopy,ondemand,first,pool";
  std::string policy = "lru";
  std::vector<double> fracs = {0.01, 0.05, 0.10, 0.25};
  int batches = 0;  // 0 = all
  int warmup = 1;
};

struct Trace {
  size_t rows = 0, batches = 0, per_batch = 0;
  int k = 0, n_lookups = 0;
  uint32_t* ids = nullptr;  // pinned, [batches][per_batch]
  const uint32_t* batch(size_t b) const { return ids + b * per_batch; }
};

struct Ctx {
  Args a;
  Trace t;
  uint4* h_table = nullptr;  // pinned + mapped
  const uint4* h_table_dev = nullptr;
  std::vector<float> h_w;
  float* d_w = nullptr;
  float* d_y = nullptr;
  uint32_t* d_ids = nullptr;
};

struct Counts {
  long unique = -1, misses = -1;
};

static void usage(int code) {
  fprintf(code ? stderr : stdout,
          "usage: bp_bench --trace DIR [--only device,zerocopy,ondemand,first,pool]\n"
          "                [--policy lru|lfu|hash (hash: first only)]\n"
          "                [--cache-fracs 0.01,0.05,0.1,0.25] [--batches N] [--warmup N]\n");
  exit(code);
}

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage(1);
      return argv[++i];
    };
    if (k == "--trace") a.trace = next();
    else if (k == "--only") a.only = next();
    else if (k == "--policy") a.policy = next();
    else if (k == "--batches") a.batches = std::stoi(next());
    else if (k == "--warmup") a.warmup = std::stoi(next());
    else if (k == "--cache-fracs") {
      a.fracs.clear();
      std::stringstream ss(next());
      for (std::string x; std::getline(ss, x, ',');) a.fracs.push_back(std::stod(x));
    } else if (k == "-h" || k == "--help") usage(0);
    else usage(1);
  }
  if (a.trace.empty() || (a.policy != "lru" && a.policy != "lfu" && a.policy != "hash") || a.warmup < 0) usage(1);
  return a;
}

static bool want(const Args& a, const char* name) {
  return ("," + a.only + ",").find(std::string(",") + name + ",") != std::string::npos;
}

static long meta_int(const std::string& meta, const char* key) {
  size_t p = meta.find(std::string("\"") + key + "\"");
  if (p == std::string::npos) {
    fprintf(stderr, "meta.json has no %s\n", key);
    exit(1);
  }
  return std::stol(meta.substr(meta.find(':', p) + 1));
}

static Trace load_trace(const std::string& dir, int max_batches) {
  std::ifstream mf(dir + "/meta.json");
  std::ifstream tf(dir + "/trace.bin", std::ios::binary);
  if (!mf || !tf) {
    fprintf(stderr, "cannot open %s/meta.json and trace.bin\n", dir.c_str());
    exit(1);
  }
  std::stringstream ss;
  ss << mf.rdbuf();
  const std::string meta = ss.str();

  Trace t;
  t.rows = meta_int(meta, "rows");
  t.batches = meta_int(meta, "batches");
  t.per_batch = meta_int(meta, "ids_per_batch");
  t.k = (int)meta_int(meta, "k");
  t.n_lookups = (int)(t.per_batch / t.k);
  if (max_batches > 0) t.batches = std::min(t.batches, (size_t)max_batches);

  const size_t bytes = t.batches * t.per_batch * sizeof(uint32_t);
  CK(cudaMallocHost(&t.ids, bytes));
  if (!tf.read((char*)t.ids, bytes)) {
    fprintf(stderr, "%s/trace.bin is shorter than meta.json says\n", dir.c_str());
    exit(1);
  }
  return t;
}

// compare a sample of output rows of batch b against a CPU weighted sum
static void check(const char* name, const Ctx& c, size_t b) {
  const uint32_t* ids = c.t.batch(b);
  std::vector<float> y(WIDTH);
  for (int n = 0; n < c.t.n_lookups; n += std::max(1, c.t.n_lookups / 32)) {
    CK(cudaMemcpy(y.data(), c.d_y + (size_t)n * WIDTH, WIDTH * sizeof(float), cudaMemcpyDeviceToHost));
    for (int col = 0; col < WIDTH; col++) {
      float ref = 0.f;
      for (int j = 0; j < c.t.k; j++) {
        const size_t i = (size_t)n * c.t.k + j;
        ref += c.h_w[i] * __half2float(__float2half(synthetic_value(ids[i], col)));
      }
      if (fabsf(y[col] - ref) > 1e-3f) {
        fprintf(stderr, "FAIL %s: batch %zu lookup %d col %d = %f, want %f\n", name, b, n, col,
                y[col], ref);
        exit(1);
      }
    }
  }
}

template <bool STAGED>
static void launch(const uint4* rows, const uint32_t* d_ids, const Ctx& c) {
  weighted_sum<STAGED><<<blocks_for_warps(c.t.n_lookups), BLOCK>>>(rows, d_ids, c.d_w, c.t.n_lookups,
                                                                   c.t.k, c.d_y);
  CK(cudaGetLastError());
}

// time fn(b) over every batch, print one CSV row per batch and a summary on stderr
template <class F>
static void run(const std::string& name, size_t cache_rows, const Ctx& c, F fn) {
  using clk = std::chrono::steady_clock;
  std::vector<double> ms;
  long uniq = 0, miss = 0;
  for (size_t b = 0; b < c.t.batches; b++) {
    const auto t0 = clk::now();
    const Counts n = fn(b);
    CK(cudaDeviceSynchronize());
    const double dt = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    if (b == 0 || b + 1 == c.t.batches) check(name.c_str(), c, b);
    printf("%s,%zu,%zu,%.4f,", name.c_str(), cache_rows, b, dt);
    if (n.unique >= 0) printf("%ld,%ld", n.unique, n.misses);
    printf("\n");
    if ((int)b < c.a.warmup) continue;
    ms.push_back(dt);
    if (n.unique >= 0) uniq += n.unique, miss += n.misses;
  }
  fflush(stdout);
  std::sort(ms.begin(), ms.end());
  fprintf(stderr, "%-9s cache %9zu rows  median %9.3f ms/batch", name.c_str(), cache_rows,
          ms[ms.size() / 2]);
  if (uniq) fprintf(stderr, "  unique hit %.3f", 1.0 - (double)miss / uniq);
  fprintf(stderr, "  (checks ok)\n");
}

// dst row i = *src[i], one warp per row
__global__ void gather_ptrs(const uint4* const* __restrict__ src, int m, uint4* __restrict__ dst) {
  const int w = (int)((blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  if (w >= m) return;
  dst[(size_t)w * VEC_PER_ROW + lane] = src[w][lane];
  dst[(size_t)w * VEC_PER_ROW + lane + 32] = src[w][lane + 32];
}

// first buffer pool: one Find per unique id of the batch then the returned rows are
// gathered into one buffer so the same weighted_sum kernel can read them
static void run_first(const Ctx& c) {
  using Find = float* (::BufferPool::*)(int);
  const Find find = c.a.policy == "lru"   ? &::BufferPool::FindLRU
                    : c.a.policy == "lfu" ? &::BufferPool::FindLFU
                                          : &::BufferPool::FindHash;
  const Trace& t = c.t;
  std::vector<uint32_t> uniq;
  const uint4** h_ptrs = nullptr;
  const uint4** d_ptrs = nullptr;
  uint32_t* h_ids = nullptr;
  uint4* d_rows = nullptr;
  CK(cudaMallocHost(&h_ptrs, t.per_batch * sizeof(*h_ptrs)));
  CK(cudaMallocHost(&h_ids, t.per_batch * sizeof(uint32_t)));
  CK(cudaMalloc(&d_ptrs, t.per_batch * sizeof(*d_ptrs)));
  CK(cudaMalloc(&d_rows, t.per_batch * ROW_BYTES));

  for (double f : c.a.fracs) {
    const int cap = std::max(1, (int)(f * t.rows));
    ::BufferPool bp(cap, (int)(ROW_BYTES / sizeof(float)), (float*)c.h_table);
    run("first_" + c.a.policy, cap, c, [&](size_t b) {
      const uint32_t* ids = t.batch(b);
      uniq.assign(ids, ids + t.per_batch);
      std::sort(uniq.begin(), uniq.end());
      uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

      const long misses0 = bp.misses;
      for (size_t i = 0; i < uniq.size(); i++) h_ptrs[i] = (const uint4*)(bp.*find)((int)uniq[i]);
      for (size_t i = 0; i < t.per_batch; i++)
        h_ids[i] = (uint32_t)(std::lower_bound(uniq.begin(), uniq.end(), ids[i]) - uniq.begin());

      const int nu = (int)uniq.size();
      CK(cudaMemcpyAsync(d_ptrs, h_ptrs, nu * sizeof(*h_ptrs), cudaMemcpyHostToDevice));
      CK(cudaMemcpyAsync(c.d_ids, h_ids, t.per_batch * sizeof(uint32_t), cudaMemcpyHostToDevice));
      gather_ptrs<<<blocks_for_warps(nu), BLOCK>>>(d_ptrs, nu, d_rows);
      launch<false>(d_rows, c.d_ids, c);
      CK(cudaDeviceSynchronize());
      bp.FreeEvicted();
      return Counts{nu, bp.misses - misses0};
    });
  }
  CK(cudaFreeHost(h_ptrs));
  CK(cudaFreeHost(h_ids));
  CK(cudaFree(d_ptrs));
  CK(cudaFree(d_rows));
}

template <class Policy>
static void run_pool(const Ctx& c) {
  for (double f : c.a.fracs) {
    const size_t cap = std::max<size_t>(1, (size_t)(f * c.t.rows));
    pkm::BufferPool<Policy> bp(cap, c.t.per_batch, c.h_table);
    run("pool_" + c.a.policy, cap, c, [&](size_t b) {
      bp.stage(c.t.batch(b), c.t.per_batch, c.d_ids, 0);
      launch<false>(bp.arena(), c.d_ids, c);
      bp.admit(0);
      return Counts{(long)bp.unique(), (long)bp.misses()};
    });
  }
}

int main(int argc, char** argv) {
  Ctx c;
  c.a = parse(argc, argv);
  CK(cudaSetDeviceFlags(cudaDeviceMapHost));
  c.t = load_trace(c.a.trace, c.a.batches);
  const Trace& t = c.t;
  if (t.batches <= (size_t)c.a.warmup) {
    fprintf(stderr, "need more than --warmup %d batches\n", c.a.warmup);
    return 1;
  }
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const size_t table_bytes = t.rows * ROW_BYTES;
  fprintf(stderr, "trace %s: %zu rows (%.2f GB), %zu batches x %zu ids (k=%d)\n", c.a.trace.c_str(),
          t.rows, table_bytes / 1e9, t.batches, t.per_batch, t.k);

  CK(cudaHostAlloc(&c.h_table, table_bytes, cudaHostAllocMapped));
  void* dp = nullptr;
  CK(cudaHostGetDevicePointer(&dp, c.h_table, 0));
  c.h_table_dev = (const uint4*)dp;
  fill_synthetic<<<sms * 8, BLOCK>>>((uint4*)dp, t.rows);
  CK(cudaGetLastError());

  std::mt19937 rng(0);
  std::uniform_real_distribution<float> u01(0.f, 1.f);
  c.h_w.resize(t.per_batch);
  for (auto& w : c.h_w) w = u01(rng) / t.k;
  CK(cudaMalloc(&c.d_w, t.per_batch * sizeof(float)));
  CK(cudaMemcpy(c.d_w, c.h_w.data(), t.per_batch * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&c.d_y, (size_t)t.n_lookups * WIDTH * sizeof(float)));
  CK(cudaMalloc(&c.d_ids, t.per_batch * sizeof(uint32_t)));
  CK(cudaDeviceSynchronize());

  printf("strategy,cache_rows,batch,ms,unique,misses\n");

  if (want(c.a, "device")) {
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (table_bytes > free_b * 0.9) {
      fprintf(stderr, "device    skipped: table needs %.2f GB, %.2f GB free\n", table_bytes / 1e9,
              free_b / 1e9);
    } else {
      uint4* d_table = nullptr;
      CK(cudaMalloc(&d_table, table_bytes));
      fill_synthetic<<<sms * 8, BLOCK>>>(d_table, t.rows);
      run("device", t.rows, c, [&](size_t b) {
        CK(cudaMemcpyAsync(c.d_ids, t.batch(b), t.per_batch * sizeof(uint32_t), cudaMemcpyHostToDevice));
        launch<false>(d_table, c.d_ids, c);
        return Counts{};
      });
      CK(cudaFree(d_table));
    }
  }

  if (want(c.a, "zerocopy")) {
    run("zerocopy", 0, c, [&](size_t b) {
      CK(cudaMemcpyAsync(c.d_ids, t.batch(b), t.per_batch * sizeof(uint32_t), cudaMemcpyHostToDevice));
      launch<false>(c.h_table_dev, c.d_ids, c);
      return Counts{};
    });
  }

  if (want(c.a, "ondemand")) {
    uint4* d_staged = nullptr;
    CK(cudaMalloc(&d_staged, t.per_batch * ROW_BYTES));
    run("ondemand", 0, c, [&](size_t b) {
      CK(ondemand_fetch(d_staged, c.h_table, t.batch(b), t.per_batch, 0));
      launch<true>(d_staged, nullptr, c);
      return Counts{};
    });
    CK(cudaFree(d_staged));
  }

  if (want(c.a, "first")) run_first(c);

  if (want(c.a, "pool")) {
    if (c.a.policy == "lru") run_pool<LRUCache>(c);
    else if (c.a.policy == "lfu") run_pool<LFUCache>(c);
    else fprintf(stderr, "pool      skipped: no hash policy\n");
  }

  CK(cudaFree(c.d_ids));
  CK(cudaFree(c.d_y));
  CK(cudaFree(c.d_w));
  CK(cudaFreeHost(c.h_table));
  CK(cudaFreeHost(c.t.ids));
  return 0;
}
