#ifndef uint
#define uint unsigned int
#endif

#include <unordered_map>


class BufferPool {
 public:
  BufferPool(int bpSize, int clSize, float* vRows);
  virtual ~BufferPool();

  auto Size() const;
  auto FindHash(int idx) -> float*;
  auto FindLRU(int idx) -> float*;
  auto FindLFU(int idx) -> float*;

 private:
  int bufferPoolSize;
  int currSize;
  int colSize;

  enum class CacheType {LRU, Hash, LFU};
  CacheType style = CacheType::LRU;

  // value rows to fetch from CPU memory
  float *valueRows;

  std::unordered_map<int, float*> rows;
};