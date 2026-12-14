#ifndef LSYM_THREAD_POOL_HPP
#define LSYM_THREAD_POOL_HPP
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace lsym {
// One submitting owner. The owner participates; count includes that thread.
// Every parallel_for is a barrier, including when a task throws.
class ThreadPool {
public:
    explicit ThreadPool(unsigned count) : count_(count) {
        if (count < 1 || count > 256) throw std::invalid_argument("threads must be in [1, 256]");
        try {
            for (unsigned i = 1; i < count; ++i)
                workers_.emplace_back([this] { worker(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~ThreadPool() { stop(); }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    unsigned size() const { return count_; }

    void parallel_for(std::size_t n, std::size_t grain,
                      const std::function<void(std::size_t, std::size_t)>& function) {
        if (!grain) throw std::invalid_argument("grain must be positive");
        if (!n) return;
        if (count_ == 1 || n <= grain) { function(0, n); return; }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            function_ = function;
            n_ = n;
            grain_ = grain;
            next_.store(0, std::memory_order_relaxed);
            error_ = nullptr;
            pending_ = workers_.size();
            ++generation_;
        }
        ready_.notify_all();
        consume();
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
        function_ = {};
        if (error_) std::rethrow_exception(error_);
    }
private:
    void consume() {
        try {
            for (;;) {
                const auto begin = next_.fetch_add(grain_, std::memory_order_relaxed);
                if (begin >= n_) break;
                function_(begin, std::min(n_, begin + grain_));
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }
    void worker() {
        std::size_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [&] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
            lock.unlock();
            consume();
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }
    void stop() {
        { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
        ready_.notify_all();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }
    unsigned count_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    bool stopping_ = false;
    std::size_t generation_ = 0, pending_ = 0, n_ = 0, grain_ = 1;
    std::atomic<std::size_t> next_{0};
    std::function<void(std::size_t, std::size_t)> function_;
    std::exception_ptr error_;
};
}
#endif
