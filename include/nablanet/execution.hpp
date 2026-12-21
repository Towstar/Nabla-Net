#pragma once

#include <cstddef>
#include <memory>

namespace nablanet {

namespace detail { struct ExecutionAccess; }

/// Owns reusable workers for synchronous batch evaluations. Dispatches sharing
/// an executor are serialized; nested evaluations run serially.
class BatchExecutor {
public:
    explicit BatchExecutor(std::size_t max_workers);
    ~BatchExecutor();
    BatchExecutor(const BatchExecutor&) = delete;
    BatchExecutor& operator=(const BatchExecutor&) = delete;

    std::size_t max_workers() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend struct detail::ExecutionAccess;
};

/// Existing APIs and default options use serial execution. A zero budget is
/// invalid. Larger budgets are clamped to available samples and executor size.
/// Samples are reduced in original order. Matching serial results requires
/// deterministic callbacks supporting concurrent calls, with no model/batch
/// mutation during evaluation. Regularization runs once on the caller.
struct BatchExecutionOptions {
    std::size_t max_workers{1};
    // Optional explicit lifetime/sharing. Otherwise evaluations share a lazy
    // process cache, growing it only when a larger budget is used.
    std::shared_ptr<BatchExecutor> executor{};
};

} // namespace nablanet
