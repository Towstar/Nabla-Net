#include "../include/nablanet/optimizers.hpp"
#include "detail/wolfe_analysis.hpp"
#include "detail/execution.hpp"
#include "detail/gradient_transforms.hpp"
#include "detail/train.hpp"
#include "detail/validation.hpp"

#include <cmath>
#include <cctype>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <algorithm>

namespace nablanet {

void detail::OptimizerCalls::reset(const MLP& network) {
    auto& optimizer = static_cast<Optimizer&>(*this);
    optimizer.reset_impl(network);
    auto& state = optimizer.properties_;
    state = {
        .cautious = state.cautious,
        .cautious_epsilon = state.cautious_epsilon
    };
}

TrainingStepResult detail::OptimizerCalls::step(OptimizerContext& context) {
    auto& optimizer = static_cast<Optimizer&>(*this);
    auto result = optimizer.step_impl(context);
    if (result.updated) {
        auto& state = optimizer.properties_;
        state.batch_mode = context.batch_mode;
        state.batch_size = context.batch.size();
        state.current_step_size = result.effective_step_size;
        state.current_momentum = result.effective_momentum;
        state.current_weight_decay = result.effective_weight_decay;
        state.additional_schedule_values = result.additional_schedule_values;
        ++state.completed_steps;
    }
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
        .supports_cautious_masking = true
    };

    constexpr OptimizerTraits line_search_traits(bool uses_curvature_products) {
        return {
            .objective_reevaluation = ObjectiveReevaluation::LineSearch,
            .requires_curvature_products = uses_curvature_products,
            .requires_smooth_regularizers = true,
            .supports_cautious_masking = true,
            .batch_modes = {true, false, false}
        };
    }

    void validate_step_context(const OptimizerContext& context,
                               const OptimizerTraits& traits = scheduled_traits,
                               bool supports_proximal = true) {
        validate_gradients_like(context.network, context.current_gradient);
        if (context.unclipped_gradient)
            validate_gradients_like(context.network, *context.unclipped_gradient);
        detail::validate_optimizer_objective(context.objective, traits, supports_proximal);
        detail::validate_execution_options(context.execution);
        detail::require_nonempty(context.batch.size(), "Batch");
        detail::require_finite(context.current_loss, "Current loss");
    }

    double scheduled_rate(const LearningRateSchedule& schedule, std::size_t index) {
        const double rate = schedule(index);
        detail::require_positive(rate, "Learning rate");
        return rate;
    }

    double input_gradient_norm(const OptimizerContext& context) {
        return context.unclipped_gradient ? detail::scaled_gradient_norm(context.current_gradient)
                                         : gradient_l2_norm(context.current_gradient);
    }

    TrainingStepResult evaluate_scheduled_update(const OptimizerContext& context,
                                                 const MLP& candidate, double rate) {
        TrainingStepResult result{};
        result.previous_loss = context.current_loss;
        result.gradient_norm = input_gradient_norm(context);
        result.effective_step_size = rate;
        result.record_schedule_value(schedules::learning_rate, rate);
        result.new_loss = objective_loss(candidate, context.batch, context.objective, context.execution);
        result.updated = true;
        return result;
    }

    void add_scaled(
        NetworkGradients& destination,
        const NetworkGradients& source,
        const double scale
    ) {
        detail::require_finite(scale, "Gradient scale");
        detail::require_gradient_shape(source, destination);
        for (std::size_t layer_index = 0;
             layer_index < destination.layers.size();
             ++layer_index) {
            LayerGradients& destination_layer = destination.layers[layer_index];
            const LayerGradients& source_layer = source.layers[layer_index];
            for (std::size_t index = 0;
                 index < destination_layer.weights.size();
                 ++index) {
                destination_layer.weights[index] += scale * source_layer.weights[index];
            }
            for (std::size_t index = 0;
                 index < destination_layer.biases.size();
                 ++index) {
                destination_layer.biases[index] += scale * source_layer.biases[index];
            }
        }
    }

    NetworkGradients scaled_gradient(
        const NetworkGradients& source,
        const double scale
    ) {
        NetworkGradients result = source;
        for (LayerGradients& layer : result.layers) {
            for (double& value : layer.weights) {
                value *= scale;
            }
            for (double& value : layer.biases) {
                value *= scale;
            }
        }
        return result;
    }

    MLP scheduled_candidate(const MLP& network, const NetworkGradients& direction, double rate,
                            double weight_decay = 0.0, bool decay_biases = false) {
        MLP candidate = network;
        const auto update = [rate](Values& parameters, const Values& directions, double decay) {
            for (std::size_t i = 0; i < parameters.size(); ++i) {
                double value = parameters[i] - rate * directions[i];
                if (decay != 0.0) value -= rate * decay * value;
                detail::require_finite<std::overflow_error>(value, "Updated parameter");
                parameters[i] = value;
            }
        };
        for (std::size_t l = 0; l < candidate.layers.size(); ++l) {
            update(candidate.layers[l].weights, direction.layers[l].weights, weight_decay);
            update(candidate.layers[l].biases, direction.layers[l].biases, decay_biases ? weight_decay : 0.0);
        }
        return candidate;
    }

    const char* sgd_name(MomentumMode mode) {
        switch (mode) {
        case MomentumMode::None:      return "SGD";
        case MomentumMode::Classical: return "MomentumSGD";
        case MomentumMode::Nesterov:  return "NesterovSGD";
        }
        throw std::invalid_argument("Unknown SGD momentum mode.");
    }

    void validate_momentum(double momentum, MomentumMode mode) {
        if (!(momentum >= 0.0 && momentum < 1.0))
            throw std::invalid_argument("Momentum must be in [0, 1).");
        if (mode == MomentumMode::Nesterov && momentum == 0.0)
            throw std::invalid_argument("Nesterov momentum requires a positive momentum coefficient.");
    }

    class SGDOptimizer final : public Optimizer {
    public:
        explicit SGDOptimizer(SGDOptions options) : options_(std::move(options)) {}

        const char* name() const noexcept override { return sgd_name(options_.momentum_mode); }

    private:
        void reset_impl(const MLP& network) override {
            if (options_.momentum_mode == MomentumMode::None) {
                validate_network(network);
            } else {
                velocity_ = make_zero_gradients_like(network);
            }
        }

        TrainingStepResult step_impl(OptimizerContext& context) override {
            validate_step_context(context);
            const auto index = properties().completed_steps;
            const double rate = scheduled_rate(options_.learning_rate_schedule, index);
            const auto& gradient = context.current_gradient;
            NetworkGradients next_velocity;
            NetworkGradients direction = gradient;
            std::optional<double> used_momentum;
            if (options_.momentum_mode != MomentumMode::None) {
                double momentum = options_.momentum;
                if (options_.momentum_schedule) {
                    momentum = options_.momentum_schedule(index);
                    validate_momentum(momentum, options_.momentum_mode);
                }
                used_momentum = momentum;
                next_velocity = scaled_gradient(velocity_, momentum);
                const double gradient_weight = index == 0 ? 1.0 : 1.0 - options_.dampening;
                add_scaled(next_velocity, gradient, gradient_weight);
                if (options_.momentum_mode == MomentumMode::Nesterov) {
                    add_scaled(direction, next_velocity, momentum);
                } else {
                    direction = next_velocity;
                }
            }
            mask_direction(direction, gradient);
            MLP candidate = scheduled_candidate(context.network, direction, rate);

            auto result = evaluate_scheduled_update(context, candidate, rate);
            result.effective_momentum = used_momentum;
            context.network = std::move(candidate);
            velocity_ = std::move(next_velocity);
            return result;
        }

        void query_schedules(ScheduleQuery& query) const noexcept override {
            query.match(schedules::learning_rate, options_.learning_rate_schedule);
            if (options_.momentum_mode != MomentumMode::None)
                query.match(schedules::momentum, options_.momentum_schedule);
        }

        SGDOptions options_;
        NetworkGradients velocity_;
    };

    // Construct a direction from each gradient coordinate and its corresponding
    // state entries. State belongs to the pending update until acceptance.
    template<class Transform, class... States>
    NetworkGradients adaptive_direction(const NetworkGradients& gradient, Transform transform, States&... states) {
        NetworkGradients direction = gradient;
        for (std::size_t l = 0; l < gradient.layers.size(); ++l) {
            for (auto member : {&LayerGradients::weights, &LayerGradients::biases}) {
                auto& block = direction.layers[l].*member;
                for (std::size_t i = 0; i < block.size(); ++i)
                    block[i] = transform(block[i], (states.layers[l].*member)[i]...);
            }
        }
        return direction;
    }

    class SquaredGradientOptimizer final : public Optimizer {
    public:
        explicit SquaredGradientOptimizer(AdaGradOptions options)
            : schedule_(std::move(options.learning_rate_schedule)), epsilon_(options.epsilon) {}
        explicit SquaredGradientOptimizer(RMSPropOptions options)
            : schedule_(std::move(options.learning_rate_schedule)), epsilon_(options.epsilon), decay_(options.decay) {}

        const char* name() const noexcept override { return decay_ ? "RMSProp" : "AdaGrad"; }

    private:
        void reset_impl(const MLP& network) override {
            squared_gradient_ = make_zero_gradients_like(network);
        }

        TrainingStepResult step_impl(OptimizerContext& context) override {
            validate_step_context(context);
            detail::require_gradient_shape(squared_gradient_, context.network);
            const double rate = scheduled_rate(schedule_, properties().completed_steps);
            auto next = squared_gradient_;
            auto direction = adaptive_direction(context.current_gradient, [&](double g, double& accumulator) {
                const double square = g * g;
                accumulator = decay_ ? *decay_ * accumulator + (1.0 - *decay_) * square : accumulator + square;
                detail::require_finite<std::overflow_error>(accumulator, "Squared-gradient accumulator");
                return g / (std::sqrt(accumulator) + epsilon_);
            }, next);
            mask_direction(direction, context.current_gradient);
            MLP candidate = scheduled_candidate(context.network, direction, rate);
            auto result = evaluate_scheduled_update(context, candidate, rate);
            context.network = std::move(candidate);
            squared_gradient_ = std::move(next);
            return result;
        }

        void query_schedules(ScheduleQuery& query) const noexcept override {
            query.match(schedules::learning_rate, schedule_);
        }

        LearningRateSchedule schedule_;
        double epsilon_;
        std::optional<double> decay_;
        NetworkGradients squared_gradient_;
    };

    class AdamOptimizer final : public Optimizer {
    public:
        explicit AdamOptimizer(AdamOptions options)
            : options_(std::move(options)), name_("Adam") {}
        explicit AdamOptimizer(AdamWOptions options)
            : AdamOptimizer(std::move(options), "AdamW") {}
        explicit AdamOptimizer(CAdamWOptions options)
            : AdamOptimizer(std::move(options), "CAdamW") {}

        const char* name() const noexcept override { return name_; }

    private:
        void reset_impl(const MLP& network) override {
            auto first = make_zero_gradients_like(network);
            auto second = first;
            first_moment_ = std::move(first);
            second_moment_ = std::move(second);
        }

        TrainingStepResult step_impl(OptimizerContext& context) override {
            validate_step_context(context);
            detail::require_gradient_shape(first_moment_, context.network);
            const auto index = properties().completed_steps;
            const double rate = scheduled_rate(options_.learning_rate_schedule, index);
            auto decay = weight_decay_;
            if (weight_decay_schedule_) {
                decay = weight_decay_schedule_(index);
                detail::require_nonnegative(*decay, "Weight decay");
            }
            const double correction1 = 1.0 - std::pow(options_.beta1, index + 1);
            const double correction2 = 1.0 - std::pow(options_.beta2, index + 1);
            auto next_first = first_moment_;
            auto next_second = second_moment_;
            auto direction = adaptive_direction(context.current_gradient, [&](double g, double& first, double& second) {
                first = options_.beta1 * first + (1.0 - options_.beta1) * g;
                second = options_.beta2 * second + (1.0 - options_.beta2) * (g * g);
                detail::require_finite(first, "First moment");
                detail::require_finite(second, "Second moment");
                return (first / correction1) / (std::sqrt(second / correction2) + options_.epsilon);
            }, next_first, next_second);
            mask_direction(direction, context.current_gradient);
            MLP candidate = scheduled_candidate(context.network, direction, rate, decay.value_or(0.0), decay_biases_);
            auto result = evaluate_scheduled_update(context, candidate, rate);
            result.effective_weight_decay = decay;
            context.network = std::move(candidate);
            first_moment_ = std::move(next_first);
            second_moment_ = std::move(next_second);
            return result;
        }

        template<class Options>
        AdamOptimizer(Options options, const char* name)
            : options_{std::move(options.learning_rate_schedule), options.beta1, options.beta2, options.epsilon},
              name_(name), weight_decay_(options.weight_decay), decay_biases_(options.decay_biases),
              weight_decay_schedule_(std::move(options.weight_decay_schedule)) {}

        void query_schedules(ScheduleQuery& query) const noexcept override {
            query.match(schedules::learning_rate, options_.learning_rate_schedule);
            query.match(schedules::weight_decay, weight_decay_schedule_);
        }

        AdamOptions options_;
        const char* name_;
        std::optional<double> weight_decay_{};
        bool decay_biases_{};
        Schedule<double> weight_decay_schedule_{};
        NetworkGradients first_moment_;
        NetworkGradients second_moment_;
    };

    NetworkGradients gradient_difference(
        const NetworkGradients& left,
        const NetworkGradients& right
    ) {
        NetworkGradients result = left;
        add_scaled(result, right, -1.0);
        return result;
    }

    class NewtonCGOptimizer final : public Optimizer {
    public:
        explicit NewtonCGOptimizer(NewtonCGOptions options) : options_(std::move(options)) {}

        const char* name() const noexcept override {
            return "NewtonCG";
        }

    private:
        void reset_impl(const MLP& network) override {
            validate_network(network);
        }

        TrainingStepResult step_impl(OptimizerContext& context) override {
            validate_step_context(context, line_search_traits(true), false);

            TrainingStepResult result{};
            result.previous_loss = context.current_loss;
            result.new_loss = context.current_loss;
            result.gradient_norm = input_gradient_norm(context);
            if (result.gradient_norm == 0.0) {
                return result;
            }

            NetworkGradients solution = make_zero_gradients_like(context.network);
            NetworkGradients residual =
                make_negative_gradient_direction(context.current_gradient);
            NetworkGradients direction = residual;
            double residual_square = network_vector_dot(residual, residual);
            const double initial_residual_norm = std::sqrt(residual_square);
            const double target_residual_norm = std::max(
                options_.absolute_residual_tolerance,
                options_.relative_residual_tolerance * initial_residual_norm
            );

            for (std::size_t iteration = 0; iteration < options_.maximum_cg_iterations; ++iteration) {
                NetworkGradients system_direction = objective_hessian_vector_product(
                    context.network,
                    context.batch,
                    direction,
                    context.objective,
                    context.execution
                );
                add_scaled(system_direction, direction, options_.damping);

                const double direction_square = network_vector_dot(direction, direction);
                const double curvature =
                    network_vector_dot(direction, system_direction);
                if (curvature <= options_.negative_curvature_tolerance * direction_square) {
                    if (iteration == 0) {
                        solution = make_negative_gradient_direction(context.current_gradient);
                    }
                    break;
                }

                const double alpha = residual_square / curvature;
                add_scaled(solution, direction, alpha);
                add_scaled(residual, system_direction, -alpha);
                const double next_residual_square = network_vector_dot(residual, residual);
                if (std::sqrt(next_residual_square) <= target_residual_norm)
                    break;

                const double beta = next_residual_square / residual_square;
                NetworkGradients next_direction = residual;
                add_scaled(next_direction, direction, beta);
                direction = std::move(next_direction);
                residual_square = next_residual_square;
            }

            const auto& derivative = context.objective_gradient();
            mask_direction(solution, context.current_gradient, DirectionConvention::Add);
            if (!is_downhill_direction(derivative, solution)) {
                solution = make_negative_gradient_direction(context.current_gradient);
                mask_direction(solution, context.current_gradient, DirectionConvention::Add);
                if (!is_downhill_direction(derivative, solution)) return result;
            }

            result.line_search = backtracking_wolfe_stepsize(
                context.network,
                context.batch,
                context.current_loss,
                derivative,
                solution,
                options_.line_search,
                context.objective,
                context.execution
            );
            if (result.line_search.status == LineSearchStatus::Failed) {
                return result;
            }

            context.network = result.line_search.selected_network;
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
        explicit LBFGSOptimizer(LBFGSOptions options) : options_(std::move(options)) {}

        const char* name() const noexcept override
        {
            return "LBFGS";
        }

    private:
        void reset_impl(const MLP& network) override
        {
            validate_network(network);
            clear_history();
        }

        void clear_history() {
            steps_.clear();
            gradient_changes_.clear();
            inverse_curvatures_.clear();
        }

        TrainingStepResult step_impl(OptimizerContext& context) override
        {
            validate_step_context(context, line_search_traits(false), false);

            TrainingStepResult result{};
            result.previous_loss = context.current_loss;
            result.new_loss = context.current_loss;
            result.gradient_norm = input_gradient_norm(context);
            if (result.gradient_norm == 0.0) {
                return result;
            }

            NetworkGradients direction = make_lbfgs_direction(
                context.current_gradient
            );
            const auto& derivative = context.objective_gradient();
            mask_direction(direction, context.current_gradient, DirectionConvention::Add);
            const bool restart = !is_downhill_direction(derivative, direction);
            if (restart) {
                direction = make_negative_gradient_direction(context.current_gradient);
                mask_direction(direction, context.current_gradient, DirectionConvention::Add);
                if (!is_downhill_direction(derivative, direction)) return result;
            }

            result.line_search = backtracking_wolfe_stepsize(
                context.network,
                context.batch,
                context.current_loss,
                derivative,
                direction,
                options_.line_search,
                context.objective,
                context.execution
            );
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

            if (restart) clear_history();
            if (strong_wolfe) {
                const NetworkGradients step = scaled_gradient(
                    direction, result.line_search.step_size
                );
                const NetworkGradients gradient_change = gradient_difference(
                    result.line_search.selected_gradient,
                    derivative
                );
                append_curvature_pair(step, gradient_change);
            }

            context.network = result.line_search.selected_network;
            result.updated = true;
            result.new_loss = result.line_search.selected_loss;
            result.effective_step_size = result.line_search.step_size;
            return result;
        }

        NetworkGradients make_lbfgs_direction(
            const NetworkGradients& gradient
        ) const
        {
            NetworkGradients q = gradient;
            std::vector<double> alphas(steps_.size(), 0.0);
            for (std::size_t reverse_index = steps_.size();
                 reverse_index > 0;
                 --reverse_index) {
                const std::size_t index = reverse_index - 1;
                alphas[index] = inverse_curvatures_[index] * network_vector_dot(
                    steps_[index], q
                );
                add_scaled(q, gradient_changes_[index], -alphas[index]);
            }

            double initial_scale = 1.0;
            if (!steps_.empty()) {
                const NetworkGradients& last_step = steps_.back();
                const NetworkGradients& last_change = gradient_changes_.back();
                const double change_square = network_vector_dot(
                    last_change, last_change
                );
                const double curvature = network_vector_dot(last_step, last_change);
                if (change_square > 0.0 && curvature > 0.0) {
                    initial_scale = curvature / change_square;
                }
            }
            NetworkGradients r = scaled_gradient(q, initial_scale);
            for (std::size_t index = 0; index < steps_.size(); ++index) {
                const double beta = inverse_curvatures_[index] * network_vector_dot(
                    gradient_changes_[index], r
                );
                add_scaled(r, steps_[index], alphas[index] - beta);
            }
            return make_negative_gradient_direction(r);
        }

        void append_curvature_pair(
            const NetworkGradients& step,
            const NetworkGradients& gradient_change
        )
        {
            const double step_square = network_vector_dot(step, step);
            const double change_square = network_vector_dot(
                gradient_change, gradient_change
            );
            const double curvature = network_vector_dot(step, gradient_change);
            if (step_square == 0.0 || change_square == 0.0 ||
                curvature <= options_.curvature_tolerance *
                    std::sqrt(step_square * change_square)) {
                return;
            }
            if (steps_.size() == options_.history_size) {
                steps_.erase(steps_.begin());
                gradient_changes_.erase(gradient_changes_.begin());
                inverse_curvatures_.erase(inverse_curvatures_.begin());
            }
            steps_.push_back(step);
            gradient_changes_.push_back(gradient_change);
            inverse_curvatures_.push_back(1.0 / curvature);
        }

        LBFGSOptions options_;
        std::vector<NetworkGradients> steps_;
        std::vector<NetworkGradients> gradient_changes_;
        std::vector<double> inverse_curvatures_;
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
        auto traits = scheduled_traits;
        traits.supports_decoupled_weight_decay = true;
        traits.supports_weight_decay_schedule = true;
        return make_builtin<AdamOptimizer>(name, std::move(options),
            OptimizerRequirement::MiniBatchCompatible, true, traits);
    }
}

OptimizerSpec make_sgd(SGDOptions options) {
    const char* name = sgd_name(options.momentum_mode);
    require_schedule(options.learning_rate_schedule);
    if (!options.momentum_schedule) validate_momentum(options.momentum, options.momentum_mode);
    detail::require_closed_unit_interval(options.dampening, "Dampening");
    if (options.momentum_mode != MomentumMode::Classical && options.dampening != 0.0) {
        throw std::invalid_argument("Nonzero dampening requires classical momentum.");
    }
    auto traits = scheduled_traits;
    traits.supports_classical_momentum = true;
    traits.supports_nesterov_momentum = true;
    traits.supports_dampening = true;
    traits.supports_momentum_schedule = true;
    return make_builtin<SGDOptimizer>(name, std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, traits);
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
