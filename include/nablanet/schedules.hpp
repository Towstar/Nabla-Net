#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <type_traits>
#include <typeindex>
#include <typeinfo>
#include <utility>

namespace nablanet {

/// The index counts accepted updates since reset and starts at zero.
template<class Result>
using Schedule = std::function<Result(std::size_t update_index)>;

using LearningRateSchedule = Schedule<double>;

/// The tag identifies the quantity. The signature determines the callable
/// returned by Optimizer::schedule. Built-in schedules take an update index.
template<class Tag, class Signature = double(std::size_t)>
struct ScheduleKey {
    using value_type = std::remove_cvref_t<typename std::function<Signature>::result_type>;
};

namespace schedules {
struct LearningRateTag;
struct MomentumTag;
struct WeightDecayTag;
inline constexpr ScheduleKey<LearningRateTag> learning_rate{};
inline constexpr ScheduleKey<MomentumTag> momentum{};
inline constexpr ScheduleKey<WeightDecayTag> weight_decay{};
} // namespace schedules

struct TrainingStepResult;
struct OptimizerProperties;

namespace detail {
// Momentum and weight decay have named result/property fields. Keep the raw
// scheduled rate inline too. Only custom keys need dynamically allocated storage.
class AdditionalScheduleValues {
    friend struct nablanet::TrainingStepResult;
    friend struct nablanet::OptimizerProperties;

    void record(decltype(schedules::learning_rate), double value) noexcept { learning_rate_ = value; }
    const double* find(decltype(schedules::learning_rate)) const noexcept {
        return learning_rate_ ? &*learning_rate_ : nullptr;
    }

    template<class Tag, class Signature>
    void record(ScheduleKey<Tag, Signature> key, typename ScheduleKey<Tag, Signature>::value_type&& value) {
        using Value = typename ScheduleKey<Tag, Signature>::value_type;
        auto stored = std::make_shared<const Value>(std::move(value));
        // Publishing/copying an accepted snapshot cannot throw or rerun user code.
        // Editing a returned result detaches its table from existing snapshots.
        if (!entries_) entries_ = std::make_shared<Entries>();
        else if (entries_.use_count() > 1) entries_ = std::make_shared<Entries>(*entries_);
        entries_->insert_or_assign(typeid(key), std::move(stored));
    }

    template<class Tag, class Signature>
    const typename ScheduleKey<Tag, Signature>::value_type* find(ScheduleKey<Tag, Signature> key) const noexcept {
        if (!entries_) return nullptr;
        const auto it = entries_->find(typeid(key));
        using Value = typename ScheduleKey<Tag, Signature>::value_type;
        return it == entries_->end() ? nullptr : static_cast<const Value*>(it->second.get());
    }

    using Entries = std::map<std::type_index, std::shared_ptr<const void>>;
    std::shared_ptr<Entries> entries_{};
    std::optional<double> learning_rate_{};
};
} // namespace detail

/// Custom optimizers match keys against the stored callables used by step().
class ScheduleQuery {
public:
    template<class Tag, class Signature>
    void match(ScheduleKey<Tag, Signature> key, const std::function<Signature>& callback) noexcept {
        if (key_type_ == typeid(key) && callback) callback_ = &callback;
    }

    // The returned pointer must refer to a callable owned by the live instance.
    template<class Tag, class Signature>
    void match(ScheduleKey<Tag, Signature>, const std::function<Signature>&&) = delete;

private:
    friend class Optimizer;
    explicit ScheduleQuery(const std::type_info& key_type) noexcept : key_type_(key_type) {}
    const std::type_info& key_type_;
    const void* callback_{};
};

} // namespace nablanet
