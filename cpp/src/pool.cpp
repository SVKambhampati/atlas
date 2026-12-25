#include "pool.h"

#include <algorithm>

namespace atlas::detail {

namespace {
thread_local bool t_in_worker = false;
}

WorkerPool& WorkerPool::instance() {
  static WorkerPool pool(std::max(1u, std::thread::hardware_concurrency()) - 1);
  return pool;
}

WorkerPool::WorkerPool(size_t n) {
  for (size_t i = 0; i < n; ++i) threads_.emplace_back([this] { loop(); });
}

WorkerPool::~WorkerPool() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto& t : threads_) t.join();
}

void WorkerPool::loop() {
  t_in_worker = true;
  for (;;) {
    std::function<void()> job;
    {
      std::unique_lock<std::mutex> l(mu_);
      cv_.wait(l, [&] { return stop_ || !jobs_.empty(); });
      if (stop_ && jobs_.empty()) return;
      job = std::move(jobs_.front());
      jobs_.pop();
    }
    job();
  }
}

void WorkerPool::parallel_for(size_t n, size_t max_workers, const std::function<void(size_t)>& fn) {
  size_t workers = std::min(n, max_workers == 0 ? size() + 1 : std::min(max_workers, size() + 1));
  if (t_in_worker || workers <= 1) {
    for (size_t i = 0; i < n; ++i) fn(i);
    return;
  }
  std::atomic<size_t> next{0};
  std::mutex done_mu;
  std::condition_variable done_cv;
  size_t remaining = workers - 1;
  auto drain = [&] {
    for (size_t i; (i = next.fetch_add(1)) < n;) fn(i);
  };
  {
    std::lock_guard<std::mutex> g(mu_);
    for (size_t w = 0; w + 1 < workers; ++w) {
      jobs_.push([&] {
        drain();
        std::lock_guard<std::mutex> d(done_mu);
        if (--remaining == 0) done_cv.notify_one();
      });
    }
  }
  cv_.notify_all();
  drain();
  std::unique_lock<std::mutex> l(done_mu);
  done_cv.wait(l, [&] { return remaining == 0; });
}

}  // namespace atlas::detail
