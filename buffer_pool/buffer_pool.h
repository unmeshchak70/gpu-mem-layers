#ifndef uint
#define uint unsigned int
#endif

#include <unordered_map>


class BufferPool {
 public:
  BufferPool(int bpSize);
  virtual ~BufferPool();

  auto Size() const;
  auto Find(int idx) -> float*;

 private:
  int bufferPoolSize;
  int currSize;
  int colSize;

  // value rows to fetch from CPU memory
  float *valueRows;

  std::unordered_map<int, float*> rows;
};