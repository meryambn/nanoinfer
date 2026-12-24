// Persistent thread pool with a spin-then-sleep handoff. Decoding one token issues ~200 parallel
// regions, so waking threads through a condition variable on every call would dominate; workers spin
// briefly on the job counter before falling back to sleeping.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nanoinfer {

class ThreadPool {
 public:
  explicit ThreadPool(int threads) : n_(std::max(1, threads)) {
    for (int i = 1; i < n_; ++i) workers_.emplace_back([this] { loop(); });
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> g(m_);
      stop_ = true;
      gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& w : workers_) w.join();
  }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return n_; }

  /// Calls f(begin, end) over [0, n) in dynamically scheduled chunks; returns when all are done.
  void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)>& f, int64_t chunk = 0) {
    if (n <= 0) return;
    if (chunk <= 0) chunk = std::max<int64_t>(1, n / (static_cast<int64_t>(n_) * 4));
    if (n_ == 1 || n <= chunk) {
      f(0, n);
      return;
    }
    fn_ = &f;
    total_ = n;
    chunk_ = chunk;
    next_.store(0, std::memory_order_relaxed);
    active_.store(n_ - 1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> g(m_);
      gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    work();
    while (active_.load(std::memory_order_acquire) != 0) std::this_thread::yield();
  }

 private:
  void work() {
    for (;;) {
      int64_t s = next_.fetch_add(chunk_, std::memory_order_relaxed);
      if (s >= total_) return;
      (*fn_)(s, std::min(total_, s + chunk_));
    }
  }

  void loop() {
    uint64_t seen = 0;
    for (;;) {
      int spins = 0;
      while (gen_.load(std::memory_order_acquire) == seen) {
        if (++spins < 20000) {
          std::this_thread::yield();
          continue;
        }
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return gen_.load(std::memory_order_acquire) != seen; });
        break;
      }
      seen = gen_.load(std::memory_order_acquire);
      if (stop_) return;
      work();
      active_.fetch_sub(1, std::memory_order_acq_rel);
    }
  }

  int n_;
  std::vector<std::thread> workers_;
  std::mutex m_;
  std::condition_variable cv_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int64_t> next_{0};
  std::atomic<int> active_{0};
  const std::function<void(int64_t, int64_t)>* fn_ = nullptr;
  int64_t total_ = 0, chunk_ = 1;
  bool stop_ = false;
};

}  // namespace nanoinfer
