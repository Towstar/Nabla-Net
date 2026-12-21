#include <nablanet/execution.hpp>
#include "detail/execution.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace nablanet {
namespace {
thread_local bool inside_batch_worker = false;
}

struct BatchExecutor::Impl {
    struct Worker {
        std::condition_variable ready;
        std::exception_ptr failure;
    };

    const std::size_t capacity;
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::thread> threads;
    std::mutex invocation_mutex, state_mutex;
    std::condition_variable done;
    std::function<void(std::size_t, std::size_t)> action;
    std::size_t generation = 0, active = 0, remaining = 0, samples = 0;
    bool stopping = false;

    explicit Impl(const std::size_t count) : capacity(count) {
        if (count == 0) throw std::invalid_argument("Worker budget must be greater than zero.");
        if (count == 1) return;
        workers.reserve(count);
        threads.reserve(count);
        for (std::size_t i = 0; i < count; ++i) workers.push_back(std::make_unique<Worker>());
        try {
            for (std::size_t i = 0; i < count; ++i)
                threads.emplace_back([this, i] { work(i); });
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~Impl() { shutdown(); }

    void shutdown() noexcept {
        {
            std::lock_guard lock(state_mutex);
            stopping = true;
        }
        for (auto& worker : workers) worker->ready.notify_one();
        for (auto& thread : threads) if (thread.joinable()) thread.join();
    }

    void work(const std::size_t index) {
        std::size_t seen = 0;
        std::unique_lock lock(state_mutex);
        for (;;) {
            workers[index]->ready.wait(lock, [&] {
                return stopping || (generation != seen && index < active);
            });
            if (stopping) return;
            seen = generation;
            const std::size_t base = samples / active, extra = samples % active;
            const std::size_t begin = index * base + std::min(index, extra);
            const std::size_t end = begin + base + (index < extra ? 1u : 0u);
            lock.unlock();
            std::exception_ptr failure;
            inside_batch_worker = true;
            try { action(begin, end); }
            catch (...) { failure = std::current_exception(); }
            inside_batch_worker = false;
            lock.lock();
            workers[index]->failure = std::exchange(failure, nullptr);
            if (--remaining == 0) done.notify_one();
        }
    }

    void run(
        const std::size_t sample_count,
        const std::size_t worker_count,
        const std::function<void(std::size_t, std::size_t)>& callback
    ) {
        std::vector<std::exception_ptr> failures(worker_count);
        std::unique_lock invocation_lock(invocation_mutex);
        std::unique_lock lock(state_mutex);
        action = callback;
        samples = sample_count;
        active = worker_count;
        remaining = active;
        for (std::size_t i = 0; i < active; ++i) workers[i]->failure = nullptr;
        ++generation;
        for (std::size_t i = 0; i < active; ++i) workers[i]->ready.notify_one();
        done.wait(lock, [&] { return remaining == 0; });
        for (std::size_t i = 0; i < active; ++i) {
            failures[i] = std::exchange(workers[i]->failure, nullptr);
        }
        action = {};
        lock.unlock();
        invocation_lock.unlock();
        // Failed jobs must not retain exception-owned resources in a cached
        // pool. Destroy/rethrow them only after releasing both pool locks.
        for (const auto& failure : failures) {
            if (failure) std::rethrow_exception(failure);
        }
    }
};

BatchExecutor::BatchExecutor(const std::size_t max_workers)
    : impl_(std::make_unique<Impl>(max_workers)) {}
BatchExecutor::~BatchExecutor() = default;
std::size_t BatchExecutor::max_workers() const noexcept { return impl_->capacity; }

namespace detail {

struct ExecutionAccess {
    static void run(BatchExecutor& executor, const std::size_t samples,
                    const std::size_t workers,
                    const std::function<void(std::size_t, std::size_t)>& action) {
        executor.impl_->run(samples, workers, action);
    }
};

void validate_execution_options(const BatchExecutionOptions& execution) {
    if (execution.max_workers == 0)
        throw std::invalid_argument("Worker budget must be greater than zero.");
}

std::size_t effective_worker_count(
    const BatchExecutionOptions& execution, const std::size_t sample_count
) {
    validate_execution_options(execution);
    if (inside_batch_worker) return std::min<std::size_t>(1, sample_count);
    const std::size_t capacity = execution.executor
        ? execution.executor->max_workers() : execution.max_workers;
    return std::min({execution.max_workers, capacity, sample_count});
}

void parallel_sample_ranges(
    const std::size_t sample_count,
    const BatchExecutionOptions& execution,
    const std::function<void(std::size_t, std::size_t)>& action
) {
    const std::size_t workers = effective_worker_count(execution, sample_count);
    if (workers <= 1) { action(0, sample_count); return; }
    std::shared_ptr<BatchExecutor> executor = execution.executor;
    if (!executor) {
        // Pool destruction joins threads. Keep ownership out of thread-local
        // teardown, which can hold runtime locks needed by those worker exits.
        static std::mutex cache_mutex;
        static std::shared_ptr<BatchExecutor> cached_executor;
        std::shared_ptr<BatchExecutor> retired_executor;
        {
            std::lock_guard lock(cache_mutex);
            if (!cached_executor || cached_executor->max_workers() < workers) {
                auto replacement = std::make_shared<BatchExecutor>(workers);
                retired_executor = std::move(cached_executor);
                cached_executor = std::move(replacement);
            }
            executor = cached_executor;
        }
        // Release replaced pools outside the cache lock, on a normal call
        // stack rather than during a calling thread's TLS destruction.
    }
    ExecutionAccess::run(*executor, sample_count, workers, action);
}

} // namespace detail
} // namespace nablanet
