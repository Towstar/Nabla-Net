#pragma once

#include "gradient_transforms.hpp"

#include <deque>

namespace nablanet {

/// A disjoint selection in layout order. Empty options inherit optimizer defaults.
class ParameterGroup {
public:
    ParameterGroup(const ParameterGroup&) = default;
    ParameterGroup(ParameterGroup&&) noexcept = default;
    ParameterGroup& operator=(const ParameterGroup&) = delete;
    ParameterGroup& operator=(ParameterGroup&&) = delete;
    const std::string& name() const noexcept { return name_; }
    std::span<const std::size_t> indices() const noexcept { return indices_; }
    std::optional<double> learning_rate{};
    LearningRateSchedule learning_rate_schedule{};
    std::optional<double> momentum{};
    Schedule<double> momentum_schedule{};
    std::optional<double> weight_decay{};
    Schedule<double> weight_decay_schedule{};
    ClipLimits clipping{};

private:
    friend class ParameterGroups;
    friend class Optimizer;
    ParameterGroup(std::string name, std::vector<std::size_t> indices)
        : name_(std::move(name)), indices_(std::move(indices)) {}
    std::string name_;
    std::vector<std::size_t> indices_;
};

/// Selections are resolved once. References remain stable when adding groups.
class ParameterGroups {
public:
    ParameterGroups(Parameters parameters) : parameters_(std::move(parameters)) {}
    Parameters& parameters() noexcept { return parameters_; }
    const Parameters& parameters() const noexcept { return parameters_; }
    const ParameterLayout& layout() const noexcept { return parameters_.layout(); }
    ParameterGroup& add_group(std::string name, std::initializer_list<std::string_view> members);
    ParameterGroup& add_group(std::string name, ParameterKind kind);
    ParameterGroup& add_group_if(std::string name, const std::function<bool(const ParameterInfo&)>& select);
    const std::deque<ParameterGroup>& groups() const noexcept { return *groups_; }
    const ParameterGroup& group(std::string_view name) const;
    ParameterGroup& group(std::string_view name);
    void freeze_group(std::string_view name);
    void unfreeze_group(std::string_view name);

private:
    ParameterGroup& add(std::string name, std::vector<std::size_t> indices);
    Parameters parameters_;
    std::shared_ptr<std::deque<ParameterGroup>> groups_{std::make_shared<std::deque<ParameterGroup>>()};
};

struct GroupProperties {
    std::string group_name;
    std::size_t trainable_count{};
    std::optional<double> current_step_size{};
    std::optional<double> current_momentum{};
    std::optional<double> current_weight_decay{};

    bool decay_biases{};
    bool scheduled_method{};
    const std::string& name() const noexcept { return group_name; }
    template<class Tag>
    const double* last_schedule_value(ScheduleKey<Tag>) const noexcept {
        if constexpr (std::is_same_v<Tag, schedules::LearningRateTag>)
            return scheduled_method && current_step_size ? &*current_step_size : nullptr;
        if constexpr (std::is_same_v<Tag, schedules::MomentumTag>)
            return current_momentum ? &*current_momentum : nullptr;
        if constexpr (std::is_same_v<Tag, schedules::WeightDecayTag>)
            return current_weight_decay ? &*current_weight_decay : nullptr;
        return nullptr;
    }
};

} // namespace nablanet
