#pragma once
#include "core.hpp"
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
namespace go2_control {
struct MotionSample {
  uint32_t tick;
  uint64_t sequence;
  Vec linear, angular;
  int angular_source;
};
// A bounded FIFO preserves policy-rate samples under normal operation. Under
// publisher backpressure, discard obsolete estimates rather than block control
// or replay velocities older than the consumer's 50ms freshness budget.
class MotionPublisher {
  using Clock = std::chrono::steady_clock;
  struct Pending {
    MotionSample sample;
    Clock::time_point queued;
  };
  std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<Pending> pending_;
  bool stopped_ = false;
  std::function<void(const MotionSample &)> publish_;
  std::thread worker_;
  void run() {
    while (true) {
      Pending item;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [&] { return stopped_ || !pending_.empty(); });
        if (stopped_)
          return;
        item = pending_.front();
        pending_.pop_front();
      }
      if (Clock::now() - item.queued <= std::chrono::milliseconds(50))
        publish_(item.sample);
    }
  }

public:
  explicit MotionPublisher(std::function<void(const MotionSample &)> publish)
      : publish_(std::move(publish)), worker_([this] { run(); }) {}
  ~MotionPublisher() { close(); }
  void submit(const MotionSample &sample) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopped_)
        return;
      if (pending_.size() == 8)
        pending_.pop_front();
      pending_.push_back({sample, Clock::now()});
    }
    condition_.notify_one();
  }
  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.clear();
  }
  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopped_ = true;
      pending_.clear();
    }
    condition_.notify_one();
    if (worker_.joinable())
      worker_.join();
  }
};
} // namespace go2_control
