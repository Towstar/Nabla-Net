#include "../include/nablanet/optimizers.hpp"
#include "detail/wolfe_analysis.hpp"
#include "detail/problem.hpp"
#include "detail/execution.hpp"
#include "detail/gradient_transforms.hpp"
#include "detail/train.hpp"
#include "detail/validation.hpp"

#include <cmath>
#include <cctype>
#include <memory>
#include <map>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <algorithm>

namespace nablanet {

void Optimizer::clear_observations() {
    properties_ = {.cautious = properties_.cautious, .cautious_epsilon = properties_.cautious_epsilon};
}

void Optimizer::publish(const TrainingStepResult& result, std::optional<BatchMode> mode,
                        std::optional<std::size_t> batch_size) {
    if (!result.updated) return;
    properties_.batch_mode = mode;
    properties_.batch_size = batch_size;
    properties_.current_step_size = result.effective_step_size;
    properties_.current_momentum = result.effective_momentum;
    properties_.current_weight_decay = result.effective_weight_decay;
    properties_.additional_schedule_values = result.additional_schedule_values;
    ++properties_.completed_steps;
}

void detail::OptimizerCalls::reset(const MLP& network) {
    auto& optimizer = static_cast<Optimizer&>(*this);
    optimizer.reset_impl(network);
    optimizer.clear_observations();
}

TrainingStepResult detail::OptimizerCalls::step(OptimizerContext& context) {
    auto& optimizer = static_cast<Optimizer&>(*this);
    auto result = optimizer.step_impl(context);
    optimizer.publish(result, context.batch_mode, context.batch.size());
    return result;
}

const OptimizerTraits& Optimizer::traits() const {
    if (!traits_) throw std::invalid_argument("An MLP-only optimizer requires its optimizer specification.");
    return *traits_;
}

void Optimizer::reset_impl(const MLP& network) {
    if (!traits_) return detail::OptimizerHooks::reset_impl(network);
    configure(parameter_layout(network), {});
}

TrainingStepResult Optimizer::step_impl(OptimizerContext& context) {
    if (!traits_) return detail::OptimizerHooks::step_impl(context);
    validate_gradients_like(context.network, context.current_gradient);
    if (context.unclipped_gradient) validate_gradients_like(context.network, *context.unclipped_gradient);
    // Retain the layer-specific diagnostics of legacy accumulator checks.
    if (!layout_ && !requires_buffers()) reset_impl(context.network);
    detail::require_size(layout_ ? layout_->size() / 2 : 0, context.network.layers.size(), "Gradient layers");
    for (std::size_t i = 0; i < context.network.layers.size(); ++i) {
        const auto& layer = context.network.layers[i];
        detail::require_size((*layout_)[2*i].size, layer.weights.size(), "Gradient weights");
        detail::require_size((*layout_)[2*i + 1].size, layer.biases.size(), "Gradient biases");
    }
    auto p = parameters_of(context.network);
    auto problem = detail::batch_problem(p, context.network, context.batch, context.objective, context.execution);
    const auto point = p.flatten();
    const auto gradient = parameters_of(context.network, context.current_gradient).flatten();
    Values raw;
    if (context.unclipped_gradient) raw = parameters_of(context.network, *context.unclipped_gradient).flatten();
    ProblemContext attempt{problem, point, context.current_loss, gradient,
                           raw.empty() ? nullptr : &raw, context.batch_mode, context.batch.size(), &context.network};
    return perform(attempt);
}

void Optimizer::initialize(OptimizationProblem& problem) {
    detail::validate_problem(problem, traits(), proximal_, requirement_);
    configure(problem.layout(), problem.groups());
    clear_observations();
}

TrainingStepResult Optimizer::advance(OptimizationProblem& problem, const ClipLimits& clipping) {
    detail::validate_problem(problem, traits(), proximal_, requirement_);
    if (!layout_) throw std::logic_error("Initialize the optimizer before advancing.");
    layout_->require_compatible(problem.layout());
    const auto point = problem.parameters().flatten();
    const double loss = problem.value(point);
    auto gradient = problem.gradient(point);
    Values raw;
    if (clipping.enabled() || detail::group_clipping(groups_)) {
        raw = gradient;
        detail::clip_groups(problem.parameters().bind(gradient), groups_, clipping);
    }
    ProblemContext context{problem, point, loss, gradient, raw.empty() ? nullptr : &raw, BatchMode::FullBatch};
    return apply(context);
}

TrainingStepResult Optimizer::apply(ProblemContext& context) {
    auto result = perform(context);
    publish(result, context.batch_mode, context.batch_size);
    return result;
}

TrainingStepResult Optimizer::perform(ProblemContext& context) {
    detail::validate_problem(context.problem, traits(), proximal_, requirement_);
    if (!layout_) throw std::logic_error("Initialize the optimizer before stepping.");
    layout_->require_compatible(context.problem.layout());
    if (context.batch_mode) {
        const auto mode = *context.batch_mode;
        const auto& modes = traits().batch_modes;
        const bool supported = mode == BatchMode::FullBatch ? modes.full_batch :
            mode == BatchMode::MiniBatch ? modes.mini_batch : mode == BatchMode::Stochastic && modes.stochastic;
        if (!supported || (requirement_ == OptimizerRequirement::DeterministicFullBatch && mode != BatchMode::FullBatch))
            throw std::invalid_argument("Optimizer does not support this batch mode.");
    }
    detail::require_finite(context.current_loss, "Current loss");
    detail::require_vector(context.point, layout_->total_count(), "Current point");
    detail::require_vector(context.current_gradient, context.point.size(), "Gradient");
    if (context.unclipped_gradient)
        detail::require_vector(*context.unclipped_gradient, context.point.size(), "Objective derivative");
    if (traits().supports_parameter_groups) {
        for (const auto& block : context.problem.parameters()) {
            if (block.trainable()) continue;
            for (std::size_t j = 0; j < block.size(); ++j) {
                const auto i = block.offset() + j;
                if (context.point[i] != block[j] || std::signbit(context.point[i]) != std::signbit(block[j]))
                    throw std::invalid_argument("A frozen coordinate differs from the accepted point.");
                if (context.current_gradient[i] != 0 || context.objective_gradient()[i] != 0)
                    throw std::invalid_argument("Frozen coordinates require a projected gradient.");
            }
        }
        return grouped_step(context);
    }
    return step_problem(context);
}

TrainingStepResult Optimizer::step_problem(ProblemContext&) {
    throw std::logic_error("A general optimizer must implement step_problem.");
}

void Optimizer::mask_direction(Values& direction, const ProblemContext& context,
                               DirectionConvention convention) const {
    if (!properties_.cautious_epsilon) return;
    const auto& p = context.problem.parameters();
    apply_cautious_mask(p.bind(direction), p.bind(context.current_gradient),
                        *properties_.cautious_epsilon, convention);
}

TrainingStepResult ProblemContext::accept(Values candidate, double step_size) const {
    detail::require_positive(step_size, "Effective step size");
    TrainingStepResult result;
    result.previous_loss = current_loss;
    result.gradient_norm = detail::gradient_norm(current_gradient, unclipped_gradient != nullptr);
    result.effective_step_size = step_size;
    detail::require_vector(candidate, point.size(), "Candidate");
    const auto& layout = problem.layout();
    const auto restore_frozen = [&] {
        for (const auto& block : layout)
            if (!block.trainable)
                std::copy_n(point.begin() + block.offset, block.size, candidate.begin() + block.offset);
    };
    restore_frozen();
    if (problem.capabilities().proximal) {
        // A scalar proximal operator can be restricted to separate blocks only
        // when it acts coordinatewise. Evaluate once per distinct active rate.
        std::map<double, std::vector<std::size_t>> by_rate;
        for (std::size_t i = 0; i < layout.size(); ++i) {
            if (!layout[i].trainable) continue;
            const auto rate = groups.empty() ? step_size : group_for(i).current_step_size.value_or(step_size);
            by_rate[rate].push_back(i);
        }
        if ((by_rate.size() > 1 || layout.frozen_count()) && !problem.separable_proximal())
            throw std::invalid_argument("Frozen or unequal-rate proximal updates require a separable operator.");
        if (by_rate.size() == 1) {
            problem.apply_proximal(candidate, by_rate.begin()->first);
            restore_frozen();
        } else {
            const auto before = candidate;
            for (const auto& [rate, blocks] : by_rate) {
                auto trial = before;
                problem.apply_proximal(trial, rate);
                for (auto index : blocks) {
                    const auto& block = layout[index];
                    std::copy_n(trial.begin() + block.offset, block.size, candidate.begin() + block.offset);
                }
            }
        }
    }
    result.new_loss = problem.value(candidate);
    detail::commit_candidate(*this, candidate);
    result.updated = true;
    return result;
}

std::unique_ptr<Optimizer> detail::CautiousFactory::operator()() const {
    auto instance = create();
    if (instance) {
        instance->properties_.cautious = true;
        instance->properties_.cautious_epsilon = epsilon;
    }
    return instance;
}

bool OptimizerSpec::supports_batch_mode(BatchMode mode) const noexcept {
    const auto& modes = traits.batch_modes;
    switch (mode) {
    case BatchMode::FullBatch: return modes.full_batch;
    case BatchMode::MiniBatch: return modes.mini_batch && requirement != OptimizerRequirement::DeterministicFullBatch;
    case BatchMode::Stochastic: return modes.stochastic && requirement != OptimizerRequirement::DeterministicFullBatch;
    }
    return false;
}

OptimizerSpec with_cautious(OptimizerSpec optimizer, double epsilon) {
    validate_optimizer_spec(optimizer);
    detail::require_positive(epsilon, "Cautious epsilon");
    if (!optimizer.traits.supports_cautious_masking)
        throw std::invalid_argument("Optimizer must support cautious direction masking.");
    auto* policy = optimizer.make.target<detail::CautiousFactory>();
    auto create = policy ? std::move(policy->create) : std::move(optimizer.make);
    // The compatibility options expose a second view of the same setting.
    if (auto* legacy = create.target<ConfiguredOptimizerFactory<CAdamWOptions>>())
        legacy->options_.cautious_epsilon = epsilon;
    optimizer.make = detail::CautiousFactory{std::move(create), epsilon};
    return optimizer;
}

#pragma region Optimizer Implementations and Factories

namespace
{

    constexpr OptimizerTraits scheduled_traits{
        .objective_reevaluation = ObjectiveReevaluation::PostUpdateLoss,
        .supports_learning_rate_schedule = true,
        .supports_cautious_masking = true,
        .supports_parameter_groups = true
    };

    constexpr OptimizerTraits line_search_traits(bool uses_curvature_products) {
        return {
            .objective_reevaluation = ObjectiveReevaluation::LineSearch,
            .requires_curvature_products = uses_curvature_products,
            .requires_smooth_regularizers = true,
            .supports_cautious_masking = true,
            .batch_modes = {true, false, false},
            .supports_parameter_groups = true
        };
    }

    constexpr OptimizerTraits sgd_traits() {
        auto traits = scheduled_traits;
        traits.supports_classical_momentum = true;
        traits.supports_nesterov_momentum = true;
        traits.supports_dampening = true;
        traits.supports_momentum_schedule = true;
        return traits;
    }

    constexpr OptimizerTraits adamw_traits() {
        auto traits = scheduled_traits;
        traits.supports_decoupled_weight_decay = true;
        traits.supports_weight_decay_schedule = true;
        return traits;
    }

    double input_gradient_norm(const ProblemContext& context) {
        return detail::gradient_norm(context.current_gradient, context.unclipped_gradient != nullptr);
    }

    void add_scaled(Values& destination, const Values& source, double scale) {
        detail::require_finite(scale, "Gradient scale");
        detail::require_size(source.size(), destination.size(), "Gradient");
        for (std::size_t i = 0; i < source.size(); ++i) destination[i] += scale * source[i];
    }

    Values scaled_gradient(Values source, double scale) {
        for (double& value : source) value *= scale;
        return source;
    }

    Values make_negative_gradient_direction(const Values& source) {
        return scaled_gradient(source, -1.0);
    }

    TrainingStepResult scheduled_update(const ProblemContext& context, const Values& direction) {
        Values candidate = context.point;
        const auto& layout = context.problem.layout();
        double rate = 0;
        for (std::size_t b = 0; b < layout.size(); ++b) {
            const auto& block = layout[b];
            if (!block.trainable) continue;
            const auto& group = context.group_for(b);
            rate = *group.current_step_size;
            const double decay = (block.kind == ParameterKind::Biases && !group.decay_biases)
                ? 0.0 : group.current_weight_decay.value_or(0.0);
            for (std::size_t i = block.offset; i < block.offset + block.size; ++i) {
                double value = candidate[i] - rate * direction[i];
                if (decay != 0.0) value -= rate * decay * value;
                detail::require_finite<std::overflow_error>(value, "Updated parameter");
                candidate[i] = value;
            }
        }
        return context.accept(std::move(candidate), rate);
    }

    const char* sgd_name(MomentumMode mode) {
        switch (mode) {
        case MomentumMode::None:      return "SGD";
        case MomentumMode::Classical: return "MomentumSGD";
        case MomentumMode::Nesterov:  return "NesterovSGD";
        }
        throw std::invalid_argument("Unknown SGD momentum mode.");
    }

    class SGDOptimizer final : public Optimizer {
    public:
        explicit SGDOptimizer(SGDOptions options) : Optimizer(sgd_traits(), true), options_(std::move(options)) {}

        const char* name() const noexcept override { return sgd_name(options_.momentum_mode); }

    private:
        bool requires_buffers() const noexcept override { return options_.momentum_mode != MomentumMode::None; }

        void reset_problem(const ParameterLayout& layout) override {
            if (options_.momentum_mode != MomentumMode::None)
                velocity_.assign(layout.total_count(), 0.0);
        }

        TrainingStepResult step_problem(ProblemContext& context) override {
            const auto& gradient = context.current_gradient;
            Values next_velocity = velocity_;
            Values direction = gradient;
            if (options_.momentum_mode != MomentumMode::None) {
                const auto& layout = context.problem.layout();
                for (std::size_t b = 0; b < layout.size(); ++b) {
                    const auto& block = layout[b];
                    if (!block.trainable) continue;
                    const double momentum = *context.group_for(b).current_momentum;
                    const double weight = context.active_steps[b] == 0 ? 1.0 : 1.0 - options_.dampening;
                    for (std::size_t i = block.offset; i < block.offset + block.size; ++i) {
                        next_velocity[i] = momentum * velocity_[i] + weight * gradient[i];
                        detail::require_finite<std::overflow_error>(next_velocity[i], "Velocity");
                        direction[i] = options_.momentum_mode == MomentumMode::Nesterov
                            ? gradient[i] + momentum * next_velocity[i] : next_velocity[i];
                    }
                }
            }
            mask_direction(direction, context);
            auto result = scheduled_update(context, direction);
            velocity_ = std::move(next_velocity);
            return result;
        }

        void query_schedules(ScheduleQuery& query) const noexcept override {
            query.match(schedules::learning_rate, options_.learning_rate_schedule);
            if (options_.momentum_mode != MomentumMode::None)
                query.match(schedules::momentum, options_.momentum_schedule);
        }

        GroupDefaults group_defaults() const noexcept override {
            return {options_.momentum_mode, options_.momentum};
        }

        SGDOptions options_;
        Values velocity_;
    };

    // Construct a direction from each gradient coordinate and its corresponding
    // state entries. State belongs to the pending update until acceptance.
    template<class Transform, class... States>
    Values adaptive_direction(const ProblemContext& context, Transform transform, States&... states) {
        Values direction(context.point.size());
        const auto& layout = context.problem.layout();
        for (std::size_t b = 0; b < layout.size(); ++b) {
            const auto& block = layout[b];
            if (!block.trainable) continue;
            const auto coordinate = transform(context.active_steps[b] + 1);
            for (std::size_t i = block.offset; i < block.offset + block.size; ++i)
                direction[i] = coordinate(context.current_gradient[i], states[i]...);
        }
        return direction;
    }

    class SquaredGradientOptimizer final : public Optimizer {
    public:
        explicit SquaredGradientOptimizer(AdaGradOptions options)
            : Optimizer(scheduled_traits, true), schedule_(std::move(options.learning_rate_schedule)), epsilon_(options.epsilon) {}
        explicit SquaredGradientOptimizer(RMSPropOptions options)
            : Optimizer(scheduled_traits, true), schedule_(std::move(options.learning_rate_schedule)), epsilon_(options.epsilon), decay_(options.decay) {}

        const char* name() const noexcept override { return decay_ ? "RMSProp" : "AdaGrad"; }

    private:
        bool requires_buffers() const noexcept override { return true; }

        void reset_problem(const ParameterLayout& layout) override {
            squared_gradient_.assign(layout.total_count(), 0.0);
        }

        TrainingStepResult step_problem(ProblemContext& context) override {
            auto next = squared_gradient_;
            auto direction = adaptive_direction(context, [this](std::size_t) {
                return [this](double g, double& accumulator) {
                    const double square = g * g;
                    accumulator = decay_ ? *decay_ * accumulator + (1.0 - *decay_) * square : accumulator + square;
                    detail::require_finite<std::overflow_error>(accumulator, "Squared-gradient accumulator");
                    return g / (std::sqrt(accumulator) + epsilon_);
                };
            }, next);
            mask_direction(direction, context);
            auto result = scheduled_update(context, direction);
            squared_gradient_ = std::move(next);
            return result;
        }

        void query_schedules(ScheduleQuery& query) const noexcept override {
            query.match(schedules::learning_rate, schedule_);
        }

        LearningRateSchedule schedule_;
        double epsilon_;
        std::optional<double> decay_;
        Values squared_gradient_;
    };

    class AdamOptimizer final : public Optimizer {
    public:
        explicit AdamOptimizer(AdamOptions options)
            : Optimizer(scheduled_traits, true), options_(std::move(options)), name_("Adam") {}
        explicit AdamOptimizer(AdamWOptions options)
            : AdamOptimizer(std::move(options), "AdamW") {}
        explicit AdamOptimizer(CAdamWOptions options)
            : AdamOptimizer(std::move(options), "CAdamW") {}

        const char* name() const noexcept override { return name_; }

    private:
        bool requires_buffers() const noexcept override { return true; }

        void reset_problem(const ParameterLayout& layout) override {
            Values first(layout.total_count());
            auto second = first;
            first_moment_ = std::move(first);
            second_moment_ = std::move(second);
        }

        TrainingStepResult step_problem(ProblemContext& context) override {
            auto next_first = first_moment_;
            auto next_second = second_moment_;
            auto direction = adaptive_direction(context, [this](std::size_t age) {
                const double correction1 = 1.0 - std::pow(options_.beta1, age);
                const double correction2 = 1.0 - std::pow(options_.beta2, age);
                return [this, correction1, correction2](double g, double& first, double& second) {
                    first = options_.beta1 * first + (1.0 - options_.beta1) * g;
                    second = options_.beta2 * second + (1.0 - options_.beta2) * (g * g);
                    detail::require_finite(first, "First moment");
                    detail::require_finite(second, "Second moment");
                    return (first / correction1) / (std::sqrt(second / correction2) + options_.epsilon);
                };
            }, next_first, next_second);
            mask_direction(direction, context);
            auto result = scheduled_update(context, direction);
            first_moment_ = std::move(next_first);
            second_moment_ = std::move(next_second);
            return result;
        }

        template<class Options>
        AdamOptimizer(Options options, const char* name)
            : Optimizer(adamw_traits(), true),
              options_{std::move(options.learning_rate_schedule), options.beta1, options.beta2, options.epsilon},
              name_(name), weight_decay_(options.weight_decay), decay_biases_(options.decay_biases),
              weight_decay_schedule_(std::move(options.weight_decay_schedule)) {}

        void query_schedules(ScheduleQuery& query) const noexcept override {
            query.match(schedules::learning_rate, options_.learning_rate_schedule);
            query.match(schedules::weight_decay, weight_decay_schedule_);
        }

        GroupDefaults group_defaults() const noexcept override {
            return {.weight_decay = weight_decay_, .decay_biases = decay_biases_};
        }

        AdamOptions options_;
        const char* name_;
        std::optional<double> weight_decay_{};
        bool decay_biases_{};
        Schedule<double> weight_decay_schedule_{};
        Values first_moment_;
        Values second_moment_;
    };

    Values gradient_difference(
        const Values& left,
        const Values& right
    ) {
        Values result = left;
        add_scaled(result, right, -1.0);
        return result;
    }

    class NewtonCGOptimizer final : public Optimizer {
    public:
        explicit NewtonCGOptimizer(NewtonCGOptions options)
            : Optimizer(line_search_traits(true), false, OptimizerRequirement::DeterministicFullBatch),
              options_(std::move(options)) {}

        const char* name() const noexcept override {
            return "NewtonCG";
        }

    private:
        TrainingStepResult step_problem(ProblemContext& context) override {
            const auto dot = [&](const Values& a, const Values& b) {
                return detail::dot(context.problem.layout(), a, b);
            };
            TrainingStepResult result{};
            result.previous_loss = context.current_loss;
            result.new_loss = context.current_loss;
            result.gradient_norm = input_gradient_norm(context);
            if (result.gradient_norm == 0.0) {
                return result;
            }

            Values solution(context.point.size());
            Values residual =
                make_negative_gradient_direction(context.current_gradient);
            Values direction = residual;
            double residual_square = dot(residual, residual);
            const double initial_residual_norm = std::sqrt(residual_square);
            const double target_residual_norm = std::max(
                options_.absolute_residual_tolerance,
                options_.relative_residual_tolerance * initial_residual_norm
            );

            for (std::size_t iteration = 0; iteration < options_.maximum_cg_iterations; ++iteration) {
                Values system_direction = context.problem.hessian_vector_product(context.point, direction);
                add_scaled(system_direction, direction, options_.damping);

                const double direction_square = dot(direction, direction);
                const double curvature =
                    dot(direction, system_direction);
                if (curvature <= options_.negative_curvature_tolerance * direction_square) {
                    if (iteration == 0) {
                        solution = make_negative_gradient_direction(context.current_gradient);
                    }
                    break;
                }

                const double alpha = residual_square / curvature;
                add_scaled(solution, direction, alpha);
                add_scaled(residual, system_direction, -alpha);
                const double next_residual_square = dot(residual, residual);
                if (std::sqrt(next_residual_square) <= target_residual_norm)
                    break;

                const double beta = next_residual_square / residual_square;
                Values next_direction = residual;
                add_scaled(next_direction, direction, beta);
                direction = std::move(next_direction);
                residual_square = next_residual_square;
            }

            const auto& derivative = context.objective_gradient();
            mask_direction(solution, context, DirectionConvention::Add);
            if (!detail::downhill(derivative, solution)) {
                solution = make_negative_gradient_direction(context.current_gradient);
                mask_direction(solution, context, DirectionConvention::Add);
                if (!detail::downhill(derivative, solution)) return result;
            }

            result.line_search = detail::search(context, solution, options_.line_search);
            if (result.line_search.status == LineSearchStatus::Failed) {
                return result;
            }

            detail::commit_candidate(context, result.line_search.selected_point);
            result.updated = true;
            result.new_loss = result.line_search.selected_loss;
            result.effective_step_size = result.line_search.step_size;
            return result;
        }

        NewtonCGOptions options_;
    };

    class LBFGSOptimizer final : public Optimizer
    {
    public:
        explicit LBFGSOptimizer(LBFGSOptions options)
            : Optimizer(line_search_traits(false), false, OptimizerRequirement::DeterministicFullBatch),
              options_(std::move(options)) {}

        const char* name() const noexcept override
        {
            return "LBFGS";
        }

    private:
        void reset_problem(const ParameterLayout&) override { history_.clear(); }

        TrainingStepResult step_problem(ProblemContext& context) override {
            const auto& layout = context.problem.layout();
            TrainingStepResult result{};
            result.previous_loss = context.current_loss;
            result.new_loss = context.current_loss;
            result.gradient_norm = input_gradient_norm(context);
            if (result.gradient_norm == 0.0) {
                return result;
            }

            Values direction = context.mask_changed ? make_negative_gradient_direction(context.current_gradient)
                                                    : make_lbfgs_direction(layout, context.current_gradient);
            const auto& derivative = context.objective_gradient();
            mask_direction(direction, context, DirectionConvention::Add);
            bool restart = context.mask_changed;
            if (!detail::downhill(derivative, direction)) {
                restart = true;
                direction = make_negative_gradient_direction(context.current_gradient);
                mask_direction(direction, context, DirectionConvention::Add);
                if (!detail::downhill(derivative, direction)) return result;
            }

            result.line_search = detail::search(context, direction, options_.line_search);
            // A very short inverse-Hessian direction can satisfy Armijo even
            // at the step cap while failing curvature at every smaller step.
            // Try steepest descent once. Keep history until actual acceptance.
            if (!restart && !history_.empty() &&
                options_.line_search_policy == LBFGSLineSearchPolicy::StrongWolfeRequired &&
                result.line_search.status == LineSearchStatus::SufficientDecreaseFallback) {
                auto retry = make_negative_gradient_direction(context.current_gradient);
                mask_direction(retry, context, DirectionConvention::Add);
                if (detail::downhill(derivative, retry, options_.line_search.minimum_downhill_cosine)) {
                    direction = std::move(retry);
                    result.line_search = detail::search(context, direction, options_.line_search);
                    restart = true;
                }
            }
            const bool strong_wolfe =
                result.line_search.status == LineSearchStatus::StrongWolfeSatisfied;
            const bool armijo_fallback =
                result.line_search.status == LineSearchStatus::SufficientDecreaseFallback;
            if (!strong_wolfe &&
                !(armijo_fallback &&
                  options_.line_search_policy ==
                      LBFGSLineSearchPolicy::ArmijoFallbackWithoutHistory)) {
                result.line_search.status = LineSearchStatus::Failed;
                return result;
            }

            std::optional<Pair> next;
            if (strong_wolfe) {
                next = curvature_pair(layout, scaled_gradient(direction, result.line_search.step_size),
                                      gradient_difference(result.line_search.selected_derivative, derivative));
                if (next && history_.size() < options_.history_size)
                    history_.reserve(history_.size() + 1);
            }

            detail::commit_candidate(context, result.line_search.selected_point);
            // No allocation or user callback after the accepted point changes.
            if (restart) history_.clear();
            if (next) {
                if (history_.size() == options_.history_size) history_.erase(history_.begin());
                history_.push_back(std::move(*next));
            }
            result.updated = true;
            result.new_loss = result.line_search.selected_loss;
            result.effective_step_size = result.line_search.step_size;
            return result;
        }

        struct Pair {
            Values step;
            Values change;
            double inverse_curvature;
        };

        Values make_lbfgs_direction(
            const ParameterLayout& layout,
            const Values& gradient
        ) const
        {
            const auto dot = [&](const Values& a, const Values& b) { return detail::dot(layout, a, b); };
            Values q = gradient;
            std::vector<double> alphas(history_.size(), 0.0);
            for (std::size_t reverse_index = history_.size();
                 reverse_index > 0;
                 --reverse_index) {
                const std::size_t index = reverse_index - 1;
                alphas[index] = history_[index].inverse_curvature * dot(
                    history_[index].step, q
                );
                add_scaled(q, history_[index].change, -alphas[index]);
            }

            double initial_scale = 1.0;
            if (!history_.empty()) {
                const Values& last_step = history_.back().step;
                const Values& last_change = history_.back().change;
                const double change_square = dot(
                    last_change, last_change
                );
                const double curvature = dot(last_step, last_change);
                if (change_square > 0.0 && curvature > 0.0) {
                    initial_scale = curvature / change_square;
                }
            }
            Values r = scaled_gradient(q, initial_scale);
            for (std::size_t index = 0; index < history_.size(); ++index) {
                const double beta = history_[index].inverse_curvature * dot(
                    history_[index].change, r
                );
                add_scaled(r, history_[index].step, alphas[index] - beta);
            }
            return make_negative_gradient_direction(r);
        }

        std::optional<Pair> curvature_pair(const ParameterLayout& layout, Values step, Values change) const {
            const double step_square = detail::dot(layout, step, step);
            const double change_square = detail::dot(layout, change, change);
            const double curvature = detail::dot(layout, step, change);
            if (step_square == 0.0 || change_square == 0.0 ||
                curvature <= options_.curvature_tolerance * std::sqrt(step_square * change_square))
                return std::nullopt;
            detail::require_finite<std::overflow_error>(1.0 / curvature, "Inverse curvature");
            return Pair{std::move(step), std::move(change), 1.0 / curvature};
        }

        LBFGSOptions options_;
        std::vector<Pair> history_;
    };

    void require_schedule(const LearningRateSchedule& schedule) {
        if (!schedule) {
            throw std::invalid_argument("Learning-rate schedule must not be empty.");
        }
    }

    template<class Options>
    void validate_adam_options(const Options& options) {
        require_schedule(options.learning_rate_schedule);
        detail::require_open_unit_interval(options.beta1, "Beta1");
        detail::require_open_unit_interval(options.beta2, "Beta2");
        detail::require_positive(options.epsilon, "Epsilon");
    }

    template<class Implementation, class Options>
    OptimizerSpec make_builtin(const char* name, Options options,
                               OptimizerRequirement requirement, bool supports_proximal,
                               OptimizerTraits traits) {
        ConfiguredOptimizerFactory<Options> factory{
            std::move(options),
            [](const Options& configured) { return std::make_unique<Implementation>(configured); }
        };
        return make_custom_optimizer(name, requirement, std::move(factory), supports_proximal, traits);
    }

    template<class Options>
    OptimizerSpec adamw_spec(const char* name, Options options) {
        validate_adam_options(options);
        if (!options.weight_decay_schedule) detail::require_nonnegative(options.weight_decay, "Weight decay");
        return make_builtin<AdamOptimizer>(name, std::move(options),
            OptimizerRequirement::MiniBatchCompatible, true, adamw_traits());
    }
}

OptimizerSpec make_sgd(SGDOptions options) {
    const char* name = sgd_name(options.momentum_mode);
    require_schedule(options.learning_rate_schedule);
    if (!options.momentum_schedule) detail::validate_momentum(options.momentum, options.momentum_mode);
    detail::require_closed_unit_interval(options.dampening, "Dampening");
    if (options.momentum_mode != MomentumMode::Classical && options.dampening != 0.0) {
        throw std::invalid_argument("Nonzero dampening requires classical momentum.");
    }
    return make_builtin<SGDOptimizer>(name, std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, sgd_traits());
}

OptimizerSpec make_momentum_sgd(MomentumSGDOptions options) {
    return make_sgd({std::move(options.learning_rate_schedule), MomentumMode::Classical,
                     options.momentum, 0.0, std::move(options.momentum_schedule)});
}

OptimizerSpec make_adagrad(AdaGradOptions options) {
    require_schedule(options.learning_rate_schedule);
    detail::require_positive(options.epsilon, "Epsilon");
    return make_builtin<SquaredGradientOptimizer>("AdaGrad", std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, scheduled_traits);
}

OptimizerSpec make_rmsprop(RMSPropOptions options) {
    require_schedule(options.learning_rate_schedule);
    detail::require_positive(options.epsilon, "Epsilon");
    detail::require_open_unit_interval(options.decay, "Decay");
    return make_builtin<SquaredGradientOptimizer>("RMSProp", std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, scheduled_traits);
}

OptimizerSpec make_adam(AdamOptions options) {
    validate_adam_options(options);
    return make_builtin<AdamOptimizer>("Adam", std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, scheduled_traits);
}

OptimizerSpec make_adamw(AdamWOptions options) {
    return adamw_spec("AdamW", std::move(options));
}

OptimizerSpec make_cadamw(CAdamWOptions options) {
    const double epsilon = options.cautious_epsilon;
    return with_cautious(adamw_spec("CAdamW", std::move(options)), epsilon);
}

OptimizerSpec make_newton_cg(NewtonCGOptions options) {
    detail::require_positive(options.damping, "Newton-CG damping");
    detail::require_positive_count(options.maximum_cg_iterations, "Maximum CG iterations");
    detail::require_nonnegative(options.absolute_residual_tolerance, "Absolute residual tolerance");
    detail::require_nonnegative(options.relative_residual_tolerance, "Relative residual tolerance");
    detail::require_nonnegative(options.negative_curvature_tolerance, "Negative curvature tolerance");
    validate_wolfe_parameters(options.line_search);
    return make_builtin<NewtonCGOptimizer>("NewtonCG", std::move(options),
        OptimizerRequirement::DeterministicFullBatch, false, line_search_traits(true));
}

OptimizerSpec make_lbfgs(LBFGSOptions options) {
    detail::require_positive_count(options.history_size, "L-BFGS history size");
    detail::require_positive(options.curvature_tolerance, "L-BFGS curvature tolerance");
    switch (options.line_search_policy) {
    case LBFGSLineSearchPolicy::StrongWolfeRequired:
    case LBFGSLineSearchPolicy::ArmijoFallbackWithoutHistory:
        break;
    default:
        throw std::invalid_argument("Unknown L-BFGS line-search policy.");
    }
    validate_wolfe_parameters(options.line_search);
    return make_builtin<LBFGSOptimizer>("LBFGS", std::move(options),
        OptimizerRequirement::DeterministicFullBatch, false, line_search_traits(false));
}
#pragma endregion

#pragma region Built-in Optimizer Specifications

namespace Optimizers {
    const OptimizerSpec SGD = make_sgd();

    const OptimizerSpec MomentumSGD = make_momentum_sgd();

    const OptimizerSpec AdaGrad = make_adagrad();

    const OptimizerSpec RMSProp = make_rmsprop();

    const OptimizerSpec Adam = make_adam();

    const OptimizerSpec AdamW = make_adamw();

    const OptimizerSpec CAdamW = make_cadamw();

    const OptimizerSpec NewtonCG = make_newton_cg();

    const OptimizerSpec LBFGS = make_lbfgs();
}

#pragma endregion

#pragma region Optimizer Validation Helpers

namespace
{
    bool is_valid_optimizer_requirement(
        const OptimizerRequirement requirement
    ) noexcept
    {
        switch (requirement)
        {
        case OptimizerRequirement::MiniBatchCompatible:
        case OptimizerRequirement::DeterministicFullBatch:
            return true;

        default:
            return false;
        }
    }
}

#pragma endregion

#pragma region Custom Optimizer API

OptimizerSpec make_custom_optimizer(
    std::string name,
    const OptimizerRequirement requirement,
    OptimizerFactory factory,
    const bool supports_proximal,
    OptimizerTraits traits
)
{
    OptimizerSpec spec{
        std::move(name),
        requirement,
        std::move(factory),
        supports_proximal,
        traits
    };

    validate_optimizer_spec(spec);
    return spec;
}

void validate_optimizer_spec(const OptimizerSpec& optimizer)
{
    if (optimizer.name.empty())
    {
        throw std::invalid_argument(
            "Optimizer name cannot be empty."
        );
    }

    if (!is_valid_optimizer_requirement(optimizer.requirement))
    {
        throw std::invalid_argument(
            "Optimizer has an invalid requirement."
        );
    }

    if (!optimizer.make)
    {
        throw std::invalid_argument(
            "Optimizer factory cannot be empty."
        );
    }
    switch (optimizer.traits.objective_reevaluation) {
    case ObjectiveReevaluation::None:
    case ObjectiveReevaluation::PostUpdateLoss:
    case ObjectiveReevaluation::LineSearch:
        break;
    default:
        throw std::invalid_argument("Unknown objective reevaluation policy.");
    }
}

#pragma endregion

#pragma region Training Configuration & Report Formatting

void validate_training_config(const TrainingConfig& config)
{
    detail::validate_execution_options(config.execution);
    detail::validate_clipping(config.gradient_clipping);
    switch (config.batch_mode) {
    case BatchMode::FullBatch:
        if (config.batch_size != 0) {
            throw std::invalid_argument(
                "Full-batch training must use batch_size == 0."
            );
        }
        break;

    case BatchMode::MiniBatch:
        if (config.batch_size == 0) {
            throw std::invalid_argument(
                "Mini-batch training requires a positive batch size."
            );
        }
        break;

    case BatchMode::Stochastic:
        if (config.batch_size > 1) {
            throw std::invalid_argument(
                "Stochastic training uses batch size one."
            );
        }
        break;

    default:
        throw std::invalid_argument(
            "Training configuration has an invalid batch mode."
        );
    }

    if (!config.max_iterations.has_value() &&
        !config.max_epochs.has_value()) {
        throw std::invalid_argument(
            "Training must specify a maximum iteration or epoch count."
        );
    }

    if (config.max_iterations.has_value() &&
        *config.max_iterations == 0) {
        throw std::invalid_argument(
            "Maximum training iterations must be positive."
        );
    }

    if (config.max_epochs.has_value() &&
        *config.max_epochs == 0) {
        throw std::invalid_argument(
            "Maximum training epochs must be positive."
        );
    }

    if (config.gradient_tolerance) {
        detail::require_nonnegative(*config.gradient_tolerance, "Gradient tolerance");
    }
    if (config.parameter_change_tolerance) {
        detail::require_nonnegative(*config.parameter_change_tolerance, "Parameter-change tolerance");
    }
}

std::ostream& operator<<(std::ostream& output, const TrainingReport& report)
{
    std::string stop_reason =
        trainingStopReasonToString(report.stop_reason);

    std::transform(stop_reason.begin(), stop_reason.end(), stop_reason.begin(),
        [](unsigned char character) {
            return static_cast<char>(std::toupper(character));
        }
    );

    output << "OPTIMIZER: " << report.optimizer_name << std::endl
           << "COMPLETED: " << (report.completed ? "TRUE" : "FALSE") << std::endl
           << "STOP REASON: " << stop_reason << std::endl
           << "EPOCHS COMPLETED: " << report.epochs_completed << std::endl
           << "STEPS: " << report.steps << std::endl
           << "INITIAL LOSS: " << report.initial_loss << std::endl
           << "FINAL LOSS: " << report.final_loss << std::endl
           << "FINAL GRADIENT NORM: " << report.final_gradient_norm << std::endl
           << "FINAL PARAMETER CHANGE: " << report.final_parameter_change << std::endl;

    return output;
}

std::string trainingStopReasonToString(TrainingStopReason reason) {
    switch (reason) {
    case TrainingStopReason::NotStarted:
        return "Not Started";
    case TrainingStopReason::MaxIterations:
        return "Max Iterations";
    case TrainingStopReason::MaxEpochs:
        return "Max Epochs";
    case TrainingStopReason::GradientTolerance:
        return "Gradient Tolerance";
    case TrainingStopReason::ParameterChangeTolerance:
        return "Parameter Change Tolerance";
    case TrainingStopReason::OptimizerStopped:
        return "Optimizer Stopped";
    default:
        throw std::invalid_argument("TrainingStopReason Provided does not have a valid string overload");
    }
}

#pragma endregion

} // namespace nablanet
