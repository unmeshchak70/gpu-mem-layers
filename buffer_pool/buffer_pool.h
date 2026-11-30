#ifndef uint
#define uint unsigned int
#endif

#include <unordered_map>


class BufferPoolManager {
 public:
  BufferPoolManager(size_t num_frames);
  ~BufferPoolManager();

  auto Size() const;
  auto Gather();
  auto Scatter();

 private:
  const int num_rows_;

  std::unordered_map<int, float*> rows;
};