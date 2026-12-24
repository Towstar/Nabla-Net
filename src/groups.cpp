#include "detail/problem.hpp"
#include "detail/gradient_transforms.hpp"
#include "detail/validation.hpp"

#include <algorithm>

namespace nablanet {
namespace {

template<class Range>
auto& find_group(Range& groups, std::string_view name) {
    for (auto& group : groups)
        if (group.name() == name) return group;
    throw std::invalid_argument("Unknown parameter group: " + std::string(name));
}

void validate_option(const std::optional<double>& scalar, const Schedule<double>& schedule,
                     bool supported, std::string_view name) {
    if (scalar && schedule)
        throw std::invalid_argument("Specify a constant or schedule for " + std::string(name) + ".");
    if ((scalar || schedule) && !supported)
        throw std::invalid_argument("Unsupported group option: " + std::string(name));
}

// One evaluation of each inherited schedule, even across disjoint groups.
double resolve(const std::optional<double>& scalar, const Schedule<double>& schedule,
               std::optional<double>& inherited, const Schedule<double>* global,
               double fallback, std::size_t index) {
    if (scalar) return *scalar;
    if (schedule) return schedule(index);
    if (!inherited) inherited = global ? (*global)(index) : fallback;
    return *inherited;
}

std::optional<double> common_value(const std::vector<GroupProperties>& values,
                                   std::optional<double> GroupProperties::*field) {
    std::optional<double> result;
    bool first = true;
    for (const auto& group : values) {
        if (!group.trainable_count) continue;
        if (!first && result != group.*field) return {};
        result = group.*field;
        first = false;
    }
    return result;
}

} // namespace

ParameterGroup& ParameterGroups::add(std::string name, std::vector<std::size_t> indices) {
    if (name.find_first_not_of(" \t\r\n") == std::string::npos || name == "default")
        throw std::invalid_argument("Group name is blank or reserved.");
    detail::require_nonempty(indices.size(), "Parameter group");
    std::sort(indices.begin(), indices.end());
    if (std::adjacent_find(indices.begin(), indices.end()) != indices.end())
        throw std::invalid_argument("Duplicate group member.");
    for (const auto& group : groups()) {
        if (group.name() == name) throw std::invalid_argument("Duplicate group name: " + name);
        for (auto index : group.indices())
            if (std::binary_search(indices.begin(), indices.end(), index))
                throw std::invalid_argument("Overlapping parameter groups at " + layout()[index].name);
    }
    groups_->push_back(ParameterGroup(std::move(name), std::move(indices)));
    return groups_->back();
}

ParameterGroup& ParameterGroups::add_group(std::string name, std::initializer_list<std::string_view> members) {
    std::vector<std::size_t> indices;
    for (const auto member : members) indices.push_back(layout().index_of(member));
    return add(std::move(name), std::move(indices));
}

ParameterGroup& ParameterGroups::add_group(std::string name, ParameterKind kind) {
    return add_group_if(std::move(name), [kind](const ParameterInfo& block) { return block.kind == kind; });
}

ParameterGroup& ParameterGroups::add_group_if(std::string name,
                                              const std::function<bool(const ParameterInfo&)>& select) {
    if (!select) throw std::invalid_argument("Missing group predicate.");
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < layout().size(); ++i)
        if (select(layout()[i])) indices.push_back(i);
    return add(std::move(name), std::move(indices));
}

const ParameterGroup& ParameterGroups::group(std::string_view name) const { return find_group(groups(), name); }
ParameterGroup& ParameterGroups::group(std::string_view name) {
    return find_group(*groups_, name);
}
void ParameterGroups::freeze_group(std::string_view name) {
    for (auto index : group(name).indices()) parameters_.set_trainable(index, false);
}
void ParameterGroups::unfreeze_group(std::string_view name) {
    for (auto index : group(name).indices()) parameters_.set_trainable(index, true);
}

const ParameterGroup& Optimizer::group_configuration(std::string_view name) const {
    return find_group(groups_, name);
}

const GroupProperties& OptimizerProperties::group(std::string_view name) const {
    return find_group(group_values, name);
}

void detail::project(const ParameterLayout& layout, Values& values) {
    require_size(values.size(), layout.total_count(), "Projected vector");
    for (const auto& block : layout)
        if (!block.trainable) std::fill_n(values.begin() + block.offset, block.size, 0.0);
}

void detail::validate_momentum(double momentum, MomentumMode mode) {
    if (!(momentum >= 0.0 && momentum < 1.0))
        throw std::invalid_argument("Momentum must be in [0, 1).");
    if (mode == MomentumMode::Nesterov && momentum == 0.0)
        throw std::invalid_argument("Nesterov momentum requires a positive momentum coefficient.");
}

bool detail::group_clipping(std::span<const ParameterGroup> groups) {
    return std::any_of(groups.begin(), groups.end(), [](const auto& g) { return g.clipping.enabled(); });
}

void Optimizer::configure(ParameterLayout layout, const std::deque<ParameterGroup>& groups) {
    const auto defaults = group_defaults();
    std::vector<ParameterGroup> configured(groups.begin(), groups.end());
    std::vector<std::size_t> membership(layout.size(), groups.size());
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto& group = groups[i];
        validate_option(group.learning_rate, group.learning_rate_schedule,
                        traits().supports_learning_rate_schedule || !supports_problems(), "learning rate");
        validate_option(group.momentum, group.momentum_schedule,
                        defaults.mode != MomentumMode::None, "momentum");
        validate_option(group.weight_decay, group.weight_decay_schedule,
                        defaults.weight_decay.has_value(), "weight decay");
        if (group.learning_rate) detail::require_positive(*group.learning_rate, "Learning rate");
        if (group.momentum) detail::validate_momentum(*group.momentum, defaults.mode);
        if (group.weight_decay) detail::require_nonnegative(*group.weight_decay, "Weight decay");
        detail::validate_clipping({group.clipping, {}});
        for (auto index : group.indices()) {
            if (index >= layout.size() || membership[index] != groups.size())
                throw std::invalid_argument("Invalid or overlapping group selection.");
            membership[index] = i;
        }
    }
    std::vector<std::size_t> remaining;
    std::vector<bool> trainable(layout.size());
    for (std::size_t i = 0; i < layout.size(); ++i) {
        if (membership[i] == groups.size()) remaining.push_back(i);
        trainable[i] = layout[i].trainable;
    }
    if (!remaining.empty() && traits().supports_parameter_groups)
        configured.push_back(ParameterGroup("default", std::move(remaining)));
    std::vector<std::size_t> ages(layout.size());
    reset_problem(layout);
    layout_ = std::move(layout);
    groups_ = std::move(configured);
    membership_ = std::move(membership);
    active_steps_ = std::move(ages);
    last_trainable_ = std::move(trainable);
}

bool Optimizer::bias_only(const ParameterGroup& group) const {
    return std::all_of(group.indices().begin(), group.indices().end(), [&](std::size_t i) {
        return (*layout_)[i].kind == ParameterKind::Biases;
    });
}

TrainingStepResult Optimizer::grouped_step(ProblemContext& context) {
    const auto& layout = context.problem.layout();
    if (!layout.trainable_count()) {
        TrainingStepResult stopped;
        stopped.previous_loss = stopped.new_loss = context.current_loss;
        return stopped;
    }

    auto attempt = context;
    std::vector<GroupProperties> pending;
    pending.reserve(groups_.size());
    std::optional<double> rate, momentum, decay;
    const auto defaults = group_defaults();
    const auto step = properties_.completed_steps;
    for (const auto& group : groups_) {
        auto& state = pending.emplace_back();
        state.group_name = group.name();
        bool active_nonbias = false;
        for (auto index : group.indices()) {
            const auto& block = layout[index];
            if (block.trainable) {
                state.trainable_count += block.size;
                if (block.kind != ParameterKind::Biases) active_nonbias = true;
            }
            if (block.trainable != last_trainable_[index]) attempt.mask_changed = true;
        }
        if (!supports_problems() && state.trainable_count &&
            (group.learning_rate || group.learning_rate_schedule)) {
            state.scheduled_method = true;
            state.current_step_size = group.learning_rate ? *group.learning_rate : group.learning_rate_schedule(step);
            detail::require_positive(*state.current_step_size, "Learning rate");
        }
        if (!state.trainable_count || !traits().supports_learning_rate_schedule) continue;
        state.scheduled_method = true;
        state.current_step_size = resolve(group.learning_rate, group.learning_rate_schedule, rate,
                                          schedule(schedules::learning_rate), 0.0, step);
        detail::require_positive(*state.current_step_size, "Learning rate");
        if (defaults.mode != MomentumMode::None) {
            state.current_momentum = resolve(group.momentum, group.momentum_schedule, momentum,
                                             schedule(schedules::momentum), defaults.momentum, step);
            detail::validate_momentum(*state.current_momentum, defaults.mode);
        }
        if (defaults.weight_decay) {
            state.decay_biases = defaults.decay_biases || group.weight_decay || group.weight_decay_schedule;
            state.current_weight_decay = !state.decay_biases && !active_nonbias ? 0.0 :
                resolve(group.weight_decay, group.weight_decay_schedule, decay,
                        schedule(schedules::weight_decay), *defaults.weight_decay, step);
            detail::require_nonnegative(*state.current_weight_decay, "Weight decay");
        }
    }
    attempt.groups = pending;
    attempt.membership = membership_;
    attempt.active_steps = active_steps_;
    auto result = step_problem(attempt);
    if (!result.updated) return result;

    // All allocation, callbacks, trial validation and buffer preparation have
    // completed. Publish the observations and local clocks without reevaluation.
    if (traits().supports_learning_rate_schedule) {
        result.effective_step_size = common_value(pending, &GroupProperties::current_step_size);
        result.effective_momentum = common_value(pending, &GroupProperties::current_momentum);
        result.effective_weight_decay = common_value(pending, &GroupProperties::current_weight_decay);
        if (result.effective_step_size)
            result.record_schedule_value(schedules::learning_rate, *result.effective_step_size);
    } else {
        for (auto& group : pending)
            if (group.trainable_count && !group.current_step_size) group.current_step_size = result.effective_step_size;
        result.effective_step_size = common_value(pending, &GroupProperties::current_step_size);
    }
    for (std::size_t i = 0; i < layout.size(); ++i) {
        last_trainable_[i] = layout[i].trainable;
        if (layout[i].trainable) ++active_steps_[i];
    }
    properties_.group_values = std::move(pending);
    return result;
}

} // namespace nablanet
