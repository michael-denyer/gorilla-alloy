#pragma once

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>

namespace q4e {

// Hands the model to one request at a time, in the order in which they joined the queue.
class ModelQueue {
public:
  // One request's place in the queue, until release() or the end of its scope.
  class Turn {
  public:
    explicit Turn(ModelQueue &queue) : queue_(queue) {
      std::lock_guard<std::mutex> lock(queue_.mutex_);
      queue_.turns_.push_back(this);
    }
    ~Turn() { release(); }
    Turn(const Turn &) = delete;
    Turn &operator=(const Turn &) = delete;

    // Waits up to `limit`. True once every request that joined earlier has left.
    bool waitFor(std::chrono::milliseconds limit) {
      std::unique_lock<std::mutex> lock(queue_.mutex_);
      return queue_.left_.wait_for(lock, limit, [this] { return queue_.turns_.front() == this; });
    }

    // Lets the next request go on. Do not wait again afterwards.
    void release() {
      std::lock_guard<std::mutex> lock(queue_.mutex_);
      std::erase(queue_.turns_, this);
      queue_.left_.notify_all();
    }

  private:
    ModelQueue &queue_;
  };

private:
  std::mutex mutex_;
  std::condition_variable left_;
  std::deque<const Turn *> turns_; // the first one has the model
};

} // namespace q4e
