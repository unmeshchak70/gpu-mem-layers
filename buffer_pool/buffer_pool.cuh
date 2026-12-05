#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "../baselines.cuh"
#include "lfu_cache.h"
#include "lru_cache.h"

namespace pkm {

// arena[dst] = arena[src] for each (src, dst) move, one warp per row
__global__ void move_rows(uint4* arena, const uint2* __restrict__ moves, int m) {
  const int w = (int)((blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  if (w >= m) return;
  const uint4* src = arena + (size_t)moves[w].x * VEC_PER_ROW;
  uint4* dst = arena + (size_t)moves[w].y * VEC_PER_ROW;
  dst[lane] = src[lane];
  dst[lane + 32] = src[lane + 32];
}

// device row cache in front of a pinned host table
// policy is LRUCache or LFUCache
//
// Per batch:
//   stage(ids)  remaps ids to arena rows (hit -> slot, miss -> staging row), CPU-gathers the
//               misses into pinned memory and copies them and the remapped ids to the device
//   <kernel reading arena() at the remapped ids>
//   admit()     inserts the misses into the policy and moves them from staging into slots.
//               Runs after the kernel on the same stream, so evicting a row this batch
//               still reads is safe.
template <class Policy>
class BufferPool {
 public:
 // arena layout: [0, cap) cached slots, [cap, cap + max_ids) staging for this batch's misses
  BufferPool(size_t capacity, size_t max_ids, const uint4* h_table)
      : cap_(capacity), max_ids_(max_ids), h_table_(h_table), policy_((int)capacity) {
    CK(cudaMalloc(&arena_, (cap_ + max_ids_) * ROW_BYTES));
    CK(cudaMalloc(&d_moves_, max_ids_ * sizeof(uint2)));
    CK(cudaMallocHost(&h_stage_, max_ids_ * ROW_BYTES));
    CK(cudaMallocHost(&h_ids_, max_ids_ * sizeof(uint32_t)));
    CK(cudaMallocHost(&h_moves_, max_ids_ * sizeof(uint2)));
  }
  ~BufferPool() {
    cudaFree(arena_);
    cudaFree(d_moves_);
    cudaFreeHost(h_stage_);
    cudaFreeHost(h_ids_);
    cudaFreeHost(h_moves_);
  }
  BufferPool(const BufferPool&) = delete;
  BufferPool& operator=(const BufferPool&) = delete;

  const uint4* arena() const { return arena_; }
  size_t unique() const { return uniq_.size(); }
  size_t misses() const { return miss_.size(); }

  // per batch

  // remaps ids to arena rows (hit -> slot, miss -> staging row), CPU-gathers the
  // misses into pinned memory and copies them and the remapped ids to the device
  void stage(const uint32_t* ids, size_t n, uint32_t* d_ids, cudaStream_t s) {
    if (n > max_ids_) {
      fprintf(stderr, "BufferPool: batch of %zu ids > max_ids %zu\n", n, max_ids_);
      exit(1);
    }
    CK(cudaStreamSynchronize(s));  // the pinned buffers below are reused

    uniq_.assign(ids, ids + n);
    std::sort(uniq_.begin(), uniq_.end());
    uniq_.erase(std::unique(uniq_.begin(), uniq_.end()), uniq_.end());

    // probe every unique id before inserting any so hits are judged against last batch state
    where_.resize(uniq_.size());
    miss_.clear();
    for (size_t i = 0; i < uniq_.size(); i++) {
      const int slot = policy_.get((int)uniq_[i]);
      if (slot >= 0) {
        where_[i] = (uint32_t)slot;
      } else {
        where_[i] = (uint32_t)(cap_ + miss_.size());
        miss_.push_back(uniq_[i]);
      }
    }
    for (size_t i = 0; i < n; i++)
      h_ids_[i] = where_[std::lower_bound(uniq_.begin(), uniq_.end(), ids[i]) - uniq_.begin()];

    const long m = (long)miss_.size();
    #pragma omp parallel for schedule(static) if (m >= 256)
    for (long i = 0; i < m; i++)
      memcpy(h_stage_ + i * VEC_PER_ROW, h_table_ + (size_t)miss_[i] * VEC_PER_ROW, ROW_BYTES);

    CK(cudaMemcpyAsync(arena_ + cap_ * VEC_PER_ROW, h_stage_, m * ROW_BYTES,
                       cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(d_ids, h_ids_, n * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
  }

  // inserts the misses into the policy and moves them from staging into slots
  // runs after the kernel on the same stream so evicting a row this batch still reads is safe
  void admit(cudaStream_t s) {
    // admit at most cap - hits misses so (under LRU) a batch never evicts rows it just hit
    // other policies can still evict an earlier miss of this batch
    // keep each slot's last owner
    const size_t hits = uniq_.size() - miss_.size();
    const size_t n_admit = std::min(miss_.size(), cap_ - std::min(cap_, hits));
    owner_.clear();
    for (size_t i = 0; i < n_admit; i++) {
      const int slot = used_ < cap_ ? (int)used_++ : policy_.evict();
      policy_.put((int)miss_[i], slot);
      owner_[slot] = (uint32_t)i;
    }
    int m = 0;
    for (const auto& [slot, i] : owner_) h_moves_[m++] = make_uint2((uint32_t)(cap_ + i), (uint32_t)slot);
    if (m == 0) return;
    CK(cudaMemcpyAsync(d_moves_, h_moves_, m * sizeof(uint2), cudaMemcpyHostToDevice, s));
    move_rows<<<blocks_for_warps(m), BLOCK, 0, s>>>(arena_, d_moves_, m);
    CK(cudaGetLastError());
  }

 private:
  size_t cap_, max_ids_, used_ = 0;
  const uint4* h_table_;
  Policy policy_;

  uint4* arena_ = nullptr;
  uint2* d_moves_ = nullptr;
  uint4* h_stage_ = nullptr;
  uint32_t* h_ids_ = nullptr;
  uint2* h_moves_ = nullptr;

  std::vector<uint32_t> uniq_, where_, miss_;
  std::unordered_map<int, uint32_t> owner_;
};

}  // namespace pkm
