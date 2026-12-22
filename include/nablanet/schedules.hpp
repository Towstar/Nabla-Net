#pragma once

#include <cstddef>
#include <functional>
#include <typeinfo>

namespace nablanet {

/// The index counts accepted updates since reset and starts at zero.
template<class Result>
using Schedule = std::function<Result(std::size_t update_index)>;

using LearningRateSchedule = Schedule<double>;

/// The tag identifies the quantity. The signature determines the callable
/// returned by Optimizer::schedule. Built-in schedules take an update index.
template<class Tag, class Signature = double(std::size_t)>
struct ScheduleKey {};

namespace schedules {
struct LearningRateTag;
struct MomentumTag;
struct WeightDecayTag;
inline constexpr ScheduleKey<LearningRateTag> learning_rate{};
inline constexpr ScheduleKey<MomentumTag> momentum{};
inline constexpr ScheduleKey<WeightDecayTag> weight_decay{};
} // namespace schedules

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
