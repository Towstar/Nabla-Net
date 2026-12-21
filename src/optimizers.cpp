#include "../include/nablanet/optimizers.hpp"
#include "detail/wolfe_analysis.hpp"
#include "detail/execution.hpp"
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

#pragma region Optimizer Implementations and Factories

namespace
{

    constexpr OptimizerTraits scheduled_traits{
        .objective_reevaluation = ObjectiveReevaluation::PostUpdateLoss,
        .supports_learning_rate_schedule = true
    };

    constexpr OptimizerTraits line_search_traits(bool uses_curvature_products) {
        return {
            .objective_reevaluation = ObjectiveReevaluation::LineSearch,
            .requires_curvature_products = uses_curvature_products,
            .requires_smooth_regularizers = true
        };
    }

    void validate_step_context(const OptimizerContext& context,
                               const OptimizerTraits& traits = scheduled_traits,
                               bool supports_proximal = true) {
        validate_gradients_like(context.network, context.current_gradient);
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

    TrainingStepResult evaluate_scheduled_update(const OptimizerContext& context,
                                                 const MLP& candidate, double rate) {
        TrainingStepResult result{};
        result.previous_loss = context.current_loss;
        result.gradient_norm = gradient_l2_norm(context.current_gradient);
        result.effective_step_size = rate;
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
        explicit SGDOptimizer(SGDOptions options) : options_(std::move(options)) {}

        const char* name() const noexcept override { return sgd_name(options_.momentum_mode); }

        void reset(const MLP& network) override {
            if (options_.momentum_mode == MomentumMode::None) {
                validate_network(network);
            } else {
                velocity_ = make_zero_gradients_like(network);
            }
            update_index_ = 0;
        }

        TrainingStepResult step(OptimizerContext& context) override {
            validate_step_context(context);
            const double rate = scheduled_rate(options_.learning_rate_schedule, update_index_);
            const auto& gradient = context.current_gradient;
            MLP candidate = context.network;
            NetworkGradients next_velocity;
            if (options_.momentum_mode == MomentumMode::None) {
                apply_gradient(candidate, gradient, rate);
            } else {
                next_velocity = scaled_gradient(velocity_, options_.momentum);
                const double gradient_weight = update_index_ == 0 ? 1.0 : 1.0 - options_.dampening;
                add_scaled(next_velocity, gradient, gradient_weight);
                if (options_.momentum_mode == MomentumMode::Nesterov) {
                    NetworkGradients direction = gradient;
                    add_scaled(direction, next_velocity, options_.momentum);
                    apply_gradient(candidate, direction, rate);
                } else {
                    apply_gradient(candidate, next_velocity, rate);
                }
            }

            auto result = evaluate_scheduled_update(context, candidate, rate);
            context.network = std::move(candidate);
            velocity_ = std::move(next_velocity);
            ++update_index_;
            return result;
        }

    private:
        SGDOptions options_;
        NetworkGradients velocity_;
        std::size_t update_index_{};
    };

    class AdaGradOptimizer final : public Optimizer
    {
    public:
        explicit AdaGradOptimizer(AdaGradOptions options)
            : epsilon(options.epsilon),
              schedule(std::move(options.learning_rate_schedule)) {}

        const char* name() const noexcept override {
            return "AdaGrad";
        }
        void reset(const MLP& network) override {
            validate_network(network);
            accumulated_squared_gradient = make_zero_gradients_like(network);
            update_index = 0;
        }
        TrainingStepResult step(OptimizerContext& context) override {
            validate_step_context(context);
            detail::require_gradient_shape(accumulated_squared_gradient, context.network);
            return _step(context);
        }
    private:
        size_t update_index{ 0 };
        NetworkGradients accumulated_squared_gradient;
        double epsilon{ 0.01 };
        LearningRateSchedule schedule;

        TrainingStepResult _step(OptimizerContext& context) {

            MLP candidate = context.network;
            const NetworkGradients& gradient = context.current_gradient;

            NetworkGradients next_accumulated = accumulated_squared_gradient;

            const double learning_rate = scheduled_rate(schedule, update_index);

            for (std::size_t layer_index = 0; layer_index < gradient.layers.size(); layer_index++) {
                const LayerGradients& grad_layer = gradient.layers[layer_index];
                LayerGradients& acx_layer = next_accumulated.layers[layer_index];
                DenseLayer& candidate_layer = candidate.layers[layer_index];

                for (std::size_t i = 0; i < grad_layer.weights.size(); i++) {
                    const double g = grad_layer.weights[i];
                    acx_layer.weights[i] += g * g;

                    if (!std::isfinite(acx_layer.weights[i])) {
                        throw std::overflow_error(
                            "AdaGrad squared-gradient accumulator overflowed."
                        );
                    }

                    const double update = learning_rate * g / (std::sqrt(acx_layer.weights[i]) + epsilon);
                    candidate_layer.weights[i] -= update;
                }

                for (std::size_t i = 0; i < grad_layer.biases.size(); i++) {
                    const double g = grad_layer.biases[i];
                    acx_layer.biases[i] += g * g;

                    if (!std::isfinite(acx_layer.biases[i])) {
                        throw std::overflow_error(
                            "AdaGrad squared-gradient accumulator overflowed."
                        );
                    }

                    const double update = learning_rate * g / (std::sqrt(acx_layer.biases[i]) + epsilon);
                    candidate_layer.biases[i] -= update;
                }
            }

            auto result = evaluate_scheduled_update(context, candidate, learning_rate);

            context.network = std::move(candidate);
            accumulated_squared_gradient = std::move(next_accumulated);

            update_index++;
            return result;
        }
    };

    class RMSPropOptimizer final : public Optimizer
    {
    public:
        explicit RMSPropOptimizer(RMSPropOptions options)
            : decay(options.decay),
              epsilon(options.epsilon),
              schedule(std::move(options.learning_rate_schedule)) {}

        const char* name() const noexcept override {
            return "RMSProp";
        }
        void reset(const MLP& network) override {
            squared_gradient_exponential_moving_average =
                make_zero_gradients_like(network);

            update_index = 0;
        }
        TrainingStepResult step(OptimizerContext& context) override {
            validate_step_context(context);
            detail::require_gradient_shape(squared_gradient_exponential_moving_average, context.network);
            return _step(context);
        }
    private:
        std::size_t update_index{};
        NetworkGradients squared_gradient_exponential_moving_average;
        double decay;
        double epsilon;
        LearningRateSchedule schedule;

        TrainingStepResult _step(OptimizerContext& context) {
            const NetworkGradients& gradient = context.current_gradient;
            MLP candidate = context.network;
            NetworkGradients next_average = squared_gradient_exponential_moving_average;
            const double learning_rate = scheduled_rate(schedule, update_index);

            for (std::size_t layer_index = 0; layer_index < gradient.layers.size(); layer_index++) {
                const LayerGradients& grad_layer = gradient.layers[layer_index];
                LayerGradients& average_layer = next_average.layers[layer_index];
                DenseLayer& candidate_layer = candidate.layers[layer_index];

                for (std::size_t i = 0; i < grad_layer.weights.size(); i++) {
                    const double grad = grad_layer.weights[i];
                    const double current_average = decay * average_layer.weights[i] + (1.0 - decay) * (grad * grad);

                    if (!std::isfinite(current_average)) {
                        throw std::overflow_error(
                            "RMSProp squared-gradient average overflowed."
                        );
                    }

                    const double update = learning_rate * grad / (std::sqrt(current_average) + epsilon);

                    if (!std::isfinite(update)) {
                        throw std::overflow_error(
                            "RMSProp update overflowed."
                        );
                    }

                    const double new_weight = candidate_layer.weights[i] - update;

                    average_layer.weights[i] = current_average;
                    candidate_layer.weights[i] = new_weight;
                }
                for (std::size_t i = 0; i < grad_layer.biases.size(); i++) {
                    const double grad = grad_layer.biases[i];
                    const double current_average = decay * average_layer.biases[i] + (1.0 - decay) * (grad * grad);
                    const double update = learning_rate * grad / (std::sqrt(current_average) + epsilon);
                    const double new_bias = candidate_layer.biases[i] - update;

                    if (!std::isfinite(current_average)) {
                        throw std::overflow_error(
                            "RMSProp squared-gradient average overflowed."
                        );
                    }

                    average_layer.biases[i] = current_average;
                    candidate_layer.biases[i] = new_bias;
                }
            }
            auto result = evaluate_scheduled_update(context, candidate, learning_rate);
            context.network = std::move(candidate);
            squared_gradient_exponential_moving_average = std::move(next_average);
            update_index++;
            return result;
        }
    };

    /// <summary>
    /// Designed with the intentions of combining the strengths of AdaGrad and RMSProp, Adam only requires first order gradients.
    /// </summary>
    class AdamOptimizer final : public Optimizer
    {
    public:
        explicit AdamOptimizer(AdamOptions options)
            : beta1(options.beta1),
              beta2(options.beta2),
              epsilon(options.epsilon),
              schedule(std::move(options.learning_rate_schedule)) {}

        const char* name() const noexcept override {
            return "Adam";
        }
        void reset(const MLP& network) override {
            validate_network(network);
            first_moment = make_zero_gradients_like(network);
            second_moment = make_zero_gradients_like(network);
            update_index = 0;

        }
        TrainingStepResult step(OptimizerContext& context) override {
            validate_step_context(context);
            detail::require_gradient_shape(first_moment, context.network);
            detail::require_gradient_shape(second_moment, context.network);
            return _step(context);
        }
    private:
        std::size_t update_index{};

        // Roughly E[g_t]
        NetworkGradients first_moment;

        // Roughly E[(g_t)^2]
        NetworkGradients second_moment;

        double beta1;
        double beta2;
        double epsilon;
        LearningRateSchedule schedule;
        TrainingStepResult _step(OptimizerContext& context) {
            size_t t = update_index + 1;
            const double learning_rate = scheduled_rate(schedule, update_index);

            // remove the pull towards zero on start
            double bias1_correction = 1 - std::pow(beta1, t);
            double bias2_correction = 1 - std::pow(beta2, t);

            const auto& grad = context.current_gradient;
            MLP candidate = context.network;

            auto next_first_moment = first_moment;
            auto next_second_moment = second_moment;

            for (std::size_t layer_index = 0; layer_index < grad.layers.size(); layer_index++) {
                const LayerGradients& grad_layer = grad.layers[layer_index];
                DenseLayer& candidate_layer = candidate.layers[layer_index];

                for (std::size_t i = 0; i < grad_layer.weights.size(); i++) {
                    const double weight_grad_i = grad_layer.weights[i];
                    next_first_moment.layers[layer_index].weights[i] = beta1 * first_moment.layers[layer_index].weights[i] + (1 - beta1) * weight_grad_i;
                    next_second_moment.layers[layer_index].weights[i] = beta2 * second_moment.layers[layer_index].weights[i] + (1 - beta2) * (weight_grad_i * weight_grad_i);
                    double bias_corrected_first_moment = next_first_moment.layers[layer_index].weights[i] / bias1_correction;
                    double bias_corrected_second_moment = next_second_moment.layers[layer_index].weights[i] / bias2_correction;
                    double update = learning_rate * (bias_corrected_first_moment) / (std::sqrt(bias_corrected_second_moment) + epsilon);
                    candidate_layer.weights[i] -= update;
                }
                for (std::size_t i = 0; i < grad_layer.biases.size(); i++) {
                    const double bias_grad_i = grad_layer.biases[i];
                    next_first_moment.layers[layer_index].biases[i] = beta1 * first_moment.layers[layer_index].biases[i] + (1 - beta1) * bias_grad_i;
                    next_second_moment.layers[layer_index].biases[i] = beta2 * second_moment.layers[layer_index].biases[i] + (1 - beta2) * (bias_grad_i * bias_grad_i);
                    double bias_corrected_first_moment = next_first_moment.layers[layer_index].biases[i] / bias1_correction;
                    double bias_corrected_second_moment = next_second_moment.layers[layer_index].biases[i] / bias2_correction;
                    double update = learning_rate * (bias_corrected_first_moment) / (std::sqrt(bias_corrected_second_moment) + epsilon);
                    candidate_layer.biases[i] -= update;
                }
            }
            auto result = evaluate_scheduled_update(context, candidate, learning_rate);
            detail::require_finite(next_first_moment);
            detail::require_finite(next_second_moment);
            context.network = std::move(candidate);
            first_moment = std::move(next_first_moment);
            second_moment = std::move(next_second_moment);
            update_index++;
            return result;
        }
    };

    class AdamWOptimizer final : public Optimizer
    {
    public:
        explicit AdamWOptimizer(AdamWOptions options)
            : beta1(options.beta1),
              beta2(options.beta2),
              epsilon(options.epsilon),
              weight_decay(options.weight_decay),
              decay_biases(options.decay_biases),
              schedule(std::move(options.learning_rate_schedule)) {}

        const char* name() const noexcept override {
            return "AdamW";
        }
        void reset(const MLP& network) override {
            validate_network(network);
            first_moment = make_zero_gradients_like(network);
            second_moment = make_zero_gradients_like(network);
            update_index = 0;
        }
        TrainingStepResult step(OptimizerContext& context) override {
            validate_step_context(context);
            detail::require_gradient_shape(first_moment, context.network);
            detail::require_gradient_shape(second_moment, context.network);
            return _step(context);
        }
    private:
        std::size_t update_index{};

        // Roughly E[g_t]
        NetworkGradients first_moment;

        // Roughly E[(g_t)^2]
        NetworkGradients second_moment;

        double beta1;
        double beta2;
        double epsilon;
        double weight_decay;
        bool decay_biases;
        LearningRateSchedule schedule;

        TrainingStepResult _step(OptimizerContext& context) {
            size_t t = update_index + 1;
            const double learning_rate = scheduled_rate(schedule, update_index);

            // remove the pull towards zero on start
            double bias1_correction = 1 - std::pow(beta1, t);
            double bias2_correction = 1 - std::pow(beta2, t);

            const auto& grad = context.current_gradient;
            MLP candidate = context.network;

            auto next_first_moment = first_moment;
            auto next_second_moment = second_moment;

            for (std::size_t layer_index = 0; layer_index < grad.layers.size(); layer_index++) {
                const LayerGradients& grad_layer = grad.layers[layer_index];
                DenseLayer& candidate_layer = candidate.layers[layer_index];

                for (std::size_t i = 0; i < grad_layer.weights.size(); i++) {
                    const double weight_grad_i = grad_layer.weights[i];
                    next_first_moment.layers[layer_index].weights[i] = beta1 * first_moment.layers[layer_index].weights[i] + (1 - beta1) * weight_grad_i;
                    next_second_moment.layers[layer_index].weights[i] = beta2 * second_moment.layers[layer_index].weights[i] + (1 - beta2) * (weight_grad_i * weight_grad_i);
                    double bias_corrected_first_moment = next_first_moment.layers[layer_index].weights[i] / bias1_correction;
                    double bias_corrected_second_moment = next_second_moment.layers[layer_index].weights[i] / bias2_correction;
                    const double adam_update = learning_rate * bias_corrected_first_moment / (std::sqrt(bias_corrected_second_moment) + epsilon);
                    candidate_layer.weights[i] -= adam_update;
                    candidate_layer.weights[i] -=
                        learning_rate * weight_decay * candidate_layer.weights[i];
                }
                for (std::size_t i = 0; i < grad_layer.biases.size(); i++) {
                    const double bias_grad_i = grad_layer.biases[i];
                    next_first_moment.layers[layer_index].biases[i] = beta1 * first_moment.layers[layer_index].biases[i] + (1 - beta1) * bias_grad_i;
                    next_second_moment.layers[layer_index].biases[i] = beta2 * second_moment.layers[layer_index].biases[i] + (1 - beta2) * (bias_grad_i * bias_grad_i);
                    double bias_corrected_first_moment = next_first_moment.layers[layer_index].biases[i] / bias1_correction;
                    double bias_corrected_second_moment = next_second_moment.layers[layer_index].biases[i] / bias2_correction;
                    const double adam_update = learning_rate * bias_corrected_first_moment / (std::sqrt(bias_corrected_second_moment) + epsilon);
                    candidate_layer.biases[i] -= adam_update;
                    if (decay_biases) {
                        candidate_layer.biases[i] -=
                            learning_rate * weight_decay * candidate_layer.biases[i];
                    }
                }
            }
            auto result = evaluate_scheduled_update(context, candidate, learning_rate);
            detail::require_finite(next_first_moment);
            detail::require_finite(next_second_moment);
            context.network = std::move(candidate);
            first_moment = std::move(next_first_moment);
            second_moment = std::move(next_second_moment);
            update_index++;
            return result;
        }
    };

    // Cautious AdamW
    class CAdamWOptimizer final : public Optimizer
    {
    public:
        explicit CAdamWOptimizer(CAdamWOptions options)
            : beta1(options.beta1),
              beta2(options.beta2),
              epsilon(options.epsilon),
              weight_decay(options.weight_decay),
              decay_biases(options.decay_biases),
              cautious_epsilon(options.cautious_epsilon),
              schedule(std::move(options.learning_rate_schedule)) {}

        const char* name() const noexcept override {
            return "CAdamW";
        }
        void reset(const MLP& network) override {
            validate_network(network);
            first_moment = make_zero_gradients_like(network);
            second_moment = make_zero_gradients_like(network);
            update_index = 0;
        }
        TrainingStepResult step(OptimizerContext& context) override {
            validate_step_context(context);
            detail::require_gradient_shape(first_moment, context.network);
            detail::require_gradient_shape(second_moment, context.network);
            return _step(context);
        }
    private:
        std::size_t update_index{};

        // Roughly E[g_t]
        NetworkGradients first_moment;

        // Roughly E[(g_t)^2]
        NetworkGradients second_moment;

        double beta1;
        double beta2;
        double epsilon;
        double weight_decay;
        bool decay_biases;
        double cautious_epsilon;
        LearningRateSchedule schedule;

        TrainingStepResult _step(OptimizerContext& context) {
            size_t t = update_index + 1;
            const double learning_rate = scheduled_rate(schedule, update_index);

            // remove the pull towards zero on start
            double bias1_correction = 1 - std::pow(beta1, t);
            double bias2_correction = 1 - std::pow(beta2, t);

            const auto& grad = context.current_gradient;
            MLP candidate = context.network;

            auto next_first_moment = first_moment;
            auto next_second_moment = second_moment;

            for (std::size_t layer_index = 0; layer_index < grad.layers.size(); ++layer_index) {
                const LayerGradients& grad_layer = grad.layers[layer_index];
                LayerGradients& next_layer = next_first_moment.layers[layer_index];
                LayerGradients& next_square_layer = next_second_moment.layers[layer_index];
                const LayerGradients& old_layer = first_moment.layers[layer_index];
                const LayerGradients& old_square_layer = second_moment.layers[layer_index];

                for (std::size_t i = 0; i < grad_layer.weights.size(); ++i) {
                    const double g = grad_layer.weights[i];
                    next_layer.weights[i] = beta1 * old_layer.weights[i] + (1.0 - beta1) * g;
                    next_square_layer.weights[i] = beta2 * old_square_layer.weights[i] + (1.0 - beta2) * g * g;
                }
                for (std::size_t i = 0; i < grad_layer.biases.size(); ++i) {
                    const double g = grad_layer.biases[i];
                    next_layer.biases[i] = beta1 * old_layer.biases[i] + (1.0 - beta1) * g;
                    next_square_layer.biases[i] = beta2 * old_square_layer.biases[i] + (1.0 - beta2) * g * g;
                }
            }

            std::size_t total_coordinates = 0;
            std::size_t active_coordinates = 0;
            for (std::size_t layer_index = 0; layer_index < grad.layers.size(); ++layer_index) {
                const LayerGradients& grad_layer = grad.layers[layer_index];
                const LayerGradients& next_layer = next_first_moment.layers[layer_index];
                const LayerGradients& next_square_layer = next_second_moment.layers[layer_index];
                total_coordinates += grad_layer.weights.size() + grad_layer.biases.size();

                for (std::size_t i = 0; i < grad_layer.weights.size(); ++i) {
                    const double direction =
                        (next_layer.weights[i] / bias1_correction) /
                        (std::sqrt(next_square_layer.weights[i] / bias2_correction) + epsilon);
                    if (direction * grad_layer.weights[i] > 0.0) {
                        ++active_coordinates;
                    }
                }
                for (std::size_t i = 0; i < grad_layer.biases.size(); ++i) {
                    const double direction =
                        (next_layer.biases[i] / bias1_correction) /
                        (std::sqrt(next_square_layer.biases[i] / bias2_correction) + epsilon);
                    if (direction * grad_layer.biases[i] > 0.0) {
                        ++active_coordinates;
                    }
                }
            }

            const double mask_scale =
                static_cast<double>(total_coordinates) /
                (static_cast<double>(active_coordinates) + cautious_epsilon);
            if (!std::isfinite(mask_scale)) {
                throw std::overflow_error("CAdamW mask scale is not finite.");
            }

            for (std::size_t layer_index = 0; layer_index < grad.layers.size(); ++layer_index) {
                const LayerGradients& grad_layer = grad.layers[layer_index];
                const LayerGradients& next_layer = next_first_moment.layers[layer_index];
                const LayerGradients& next_square_layer = next_second_moment.layers[layer_index];
                DenseLayer& candidate_layer = candidate.layers[layer_index];

                for (std::size_t i = 0; i < grad_layer.weights.size(); ++i) {
                    const double direction =
                        (next_layer.weights[i] / bias1_correction) /
                        (std::sqrt(next_square_layer.weights[i] / bias2_correction) + epsilon);
                    if (direction * grad_layer.weights[i] > 0.0) {
                        candidate_layer.weights[i] -= learning_rate * mask_scale * direction;
                    }
                    candidate_layer.weights[i] -=
                        learning_rate * weight_decay * candidate_layer.weights[i];
                }
                for (std::size_t i = 0; i < grad_layer.biases.size(); ++i) {
                    const double direction =
                        (next_layer.biases[i] / bias1_correction) /
                        (std::sqrt(next_square_layer.biases[i] / bias2_correction) + epsilon);
                    if (direction * grad_layer.biases[i] > 0.0) {
                        candidate_layer.biases[i] -= learning_rate * mask_scale * direction;
                    }
                    if (decay_biases) {
                        candidate_layer.biases[i] -=
                            learning_rate * weight_decay * candidate_layer.biases[i];
                    }
                }
            }
            auto result = evaluate_scheduled_update(context, candidate, learning_rate);
            detail::require_finite(next_first_moment);
            detail::require_finite(next_second_moment);
            context.network = std::move(candidate);
            first_moment = std::move(next_first_moment);
            second_moment = std::move(next_second_moment);
            update_index++;
            return result;
        }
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

        void reset(const MLP& network) override {
            validate_network(network);
        }

        TrainingStepResult step(OptimizerContext& context) override {
            validate_step_context(context, line_search_traits(true), false);

            return _step(context);
        }

    private:
        NewtonCGOptions options_;

        TrainingStepResult _step(OptimizerContext& context) {
            TrainingStepResult result{};
            result.previous_loss = context.current_loss;
            result.new_loss = context.current_loss;
            result.gradient_norm = gradient_l2_norm(context.current_gradient);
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

            if (!is_downhill_direction(context.current_gradient, solution)) {
                solution = make_negative_gradient_direction(context.current_gradient);
            }

            result.line_search = backtracking_wolfe_stepsize(
                context.network,
                context.batch,
                context.current_loss,
                context.current_gradient,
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
    };

    class LBFGSOptimizer final : public Optimizer
    {
    public:
        explicit LBFGSOptimizer(LBFGSOptions options) : options_(std::move(options)) {}

        const char* name() const noexcept override
        {
            return "LBFGS";
        }

        void reset(const MLP& network) override
        {
            validate_network(network);
            steps_.clear();
            gradient_changes_.clear();
            inverse_curvatures_.clear();
        }

        TrainingStepResult step(OptimizerContext& context) override
        {
            validate_step_context(context, line_search_traits(false), false);

            TrainingStepResult result{};
            result.previous_loss = context.current_loss;
            result.new_loss = context.current_loss;
            result.gradient_norm = gradient_l2_norm(context.current_gradient);
            if (result.gradient_norm == 0.0) {
                return result;
            }

            NetworkGradients direction = make_lbfgs_direction(
                context.current_gradient
            );
            if (!is_downhill_direction(context.current_gradient, direction)) {
                reset(context.network);
                direction = make_negative_gradient_direction(context.current_gradient);
            }

            result.line_search = backtracking_wolfe_stepsize(
                context.network,
                context.batch,
                context.current_loss,
                context.current_gradient,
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

            if (strong_wolfe) {
                const NetworkGradients step = scaled_gradient(
                    direction, result.line_search.step_size
                );
                const NetworkGradients gradient_change = gradient_difference(
                    result.line_search.selected_gradient,
                    context.current_gradient
                );
                append_curvature_pair(step, gradient_change);
            }

            context.network = result.line_search.selected_network;
            result.updated = true;
            result.new_loss = result.line_search.selected_loss;
            result.effective_step_size = result.line_search.step_size;
            return result;
        }

    private:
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
}

OptimizerSpec make_sgd(SGDOptions options) {
    const char* name = sgd_name(options.momentum_mode);
    require_schedule(options.learning_rate_schedule);
    if (!(options.momentum >= 0.0 && options.momentum < 1.0)) {
        throw std::invalid_argument("Momentum must be in [0, 1).");
    }
    detail::require_closed_unit_interval(options.dampening, "Dampening");
    if (options.momentum_mode != MomentumMode::Classical && options.dampening != 0.0) {
        throw std::invalid_argument("Nonzero dampening requires classical momentum.");
    }
    if (options.momentum_mode == MomentumMode::Nesterov && options.momentum == 0.0) {
        throw std::invalid_argument("Nesterov momentum requires a positive momentum coefficient.");
    }
    auto traits = scheduled_traits;
    traits.supports_classical_momentum = true;
    traits.supports_nesterov_momentum = true;
    traits.supports_dampening = true;
    return make_builtin<SGDOptimizer>(name, std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, traits);
}

OptimizerSpec make_momentum_sgd(MomentumSGDOptions options) {
    return make_sgd({std::move(options.learning_rate_schedule), MomentumMode::Classical, options.momentum});
}

OptimizerSpec make_adagrad(AdaGradOptions options) {
    require_schedule(options.learning_rate_schedule);
    detail::require_positive(options.epsilon, "Epsilon");
    return make_builtin<AdaGradOptimizer>("AdaGrad", std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, scheduled_traits);
}

OptimizerSpec make_rmsprop(RMSPropOptions options) {
    require_schedule(options.learning_rate_schedule);
    detail::require_positive(options.epsilon, "Epsilon");
    detail::require_open_unit_interval(options.decay, "Decay");
    return make_builtin<RMSPropOptimizer>("RMSProp", std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, scheduled_traits);
}

OptimizerSpec make_adam(AdamOptions options) {
    validate_adam_options(options);
    return make_builtin<AdamOptimizer>("Adam", std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, scheduled_traits);
}

OptimizerSpec make_adamw(AdamWOptions options) {
    validate_adam_options(options);
    detail::require_nonnegative(options.weight_decay, "Weight decay");
    auto traits = scheduled_traits;
    traits.supports_decoupled_weight_decay = true;
    return make_builtin<AdamWOptimizer>("AdamW", std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, traits);
}

OptimizerSpec make_cadamw(CAdamWOptions options) {
    validate_adam_options(options);
    detail::require_nonnegative(options.weight_decay, "Weight decay");
    detail::require_positive(options.cautious_epsilon, "Cautious epsilon");
    auto traits = scheduled_traits;
    traits.supports_decoupled_weight_decay = true;
    return make_builtin<CAdamWOptimizer>("CAdamW", std::move(options),
        OptimizerRequirement::MiniBatchCompatible, true, traits);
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
