#pragma once

#include <nablanet/execution.hpp>

#include <algorithm>
#include <functional>
#include <type_traits>
#include <vector>

namespace nablanet::detail {

void validate_execution_options(const BatchExecutionOptions& execution);
std::size_t effective_worker_count(
    const BatchExecutionOptions& execution, std::size_t sample_count
);

// Returns after every dispatched range finishes, including on failure.
void parallel_sample_ranges(
    std::size_t sample_count,
    const BatchExecutionOptions& execution,
    const std::function<void(std::size_t, std::size_t)>& action
);

// Bound temporary storage and retain the original sample addition order.
template<class Evaluate, class Accumulate>
void ordered_sample_results(
    const std::size_t sample_count,
    const BatchExecutionOptions& execution,
    const Evaluate& evaluate,
    const Accumulate& accumulate
) {
    using Result = std::invoke_result_t<Evaluate, std::size_t>;
    constexpr std::size_t window_size = 32;
    for (std::size_t base = 0; base < sample_count;) {
        const std::size_t count = std::min(window_size, sample_count - base);
        std::vector<Result> results(count);
        parallel_sample_ranges(count, execution, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) results[i] = evaluate(base + i);
        });
        for (const Result& result : results) accumulate(result);
        base += count;
    }
}

} // namespace nablanet::detail
