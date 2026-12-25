// Process-wide bounded worker pool. One pool for all indexes so concurrent callers share
// hardware_concurrency() workers instead of each spawning their own (no oversubscription).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace atlas::detail {

class WorkerPool {
 public:
  static WorkerPool& instance();
  size_t size() const { return threads_.size(); }
  // Runs fn(i) for i in [0, n) on up to `max_workers` threads (0 = all), including the caller.
  // Nested calls from a worker run serially on that worker.
  void parallel_for(size_t n, size_t max_workers, const std::function<void(size_t)>& fn);
  ~WorkerPool();

 private:
  explicit WorkerPool(size_t n);
  void loop();
  std::vector<std::thread> threads_;
  std::queue<std::function<void()>> jobs_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
};

}  // namespace atlas::detail
