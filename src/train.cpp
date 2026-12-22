#include "detail/train.hpp"
#include "detail/problem.hpp"

#include "detail/gradient_transforms.hpp"
#include "detail/objective_functions.hpp"
#include "detail/validation.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>

namespace nablanet {

namespace {
void validate_batch_mode(const TrainingConfig& config, const OptimizerTraits& traits,
                         OptimizerRequirement requirement) {
    if (requirement == OptimizerRequirement::DeterministicFullBatch &&
        (config.batch_mode != BatchMode::FullBatch || config.shuffle))
        throw std::invalid_argument("This optimizer requires deterministic full batch training.");
    const auto& modes = traits.batch_modes;
    if ((config.batch_mode == BatchMode::FullBatch && !modes.full_batch) ||
        (config.batch_mode == BatchMode::MiniBatch && !modes.mini_batch) ||
        (config.batch_mode == BatchMode::Stochastic && !modes.stochastic))
        throw std::invalid_argument("The selected optimizer does not support this batch mode.");
}

// Keep the original override contract at the MLP boundary. A legacy optimizer
// may replace every vector in the candidate. Scatter only its accepted values.
TrainingStepResult legacy_step(Optimizer& optimizer, TrainingProblem& training,
                               const Dataset& batch, const TrainingConfig& config,
                               ProblemContext& attempt) {
    auto model = training.model();
    auto gradient = make_zero_gradients_like(model);
    parameters_of(model, gradient).unflatten(attempt.current_gradient);
    NetworkGradients raw;
    if (attempt.unclipped_gradient) {
        raw = make_zero_gradients_like(model);
        parameters_of(model, raw).unflatten(*attempt.unclipped_gradient);
    }
    OptimizerContext context{model, batch, training.objective(), attempt.current_loss, std::move(gradient),
                             config.execution, config.batch_mode, attempt.unclipped_gradient ? &raw : nullptr};
    auto result = optimizer.step(context);
    if (!result.updated) return result;
    if (attempt.problem.capabilities().proximal) {
        if (!result.effective_step_size)
            throw std::runtime_error("A proximal regularizer requires an effective step size.");
        apply_proximal_updates(model, training.objective(), *result.effective_step_size);
        result.new_loss = objective_loss(model, batch, training.objective(), config.execution);
    }
    auto updated = parameters_of(model);
    attempt.problem.layout().require_compatible(updated.layout());
    detail::commit_candidate(attempt, updated.flatten());
    return result;
}

double maximum_change(const Values& before, const Parameters& after) {
    double change = 0;
    for (const auto& block : after)
        for (std::size_t i = 0; i < block.size(); ++i)
            change = std::max(change, std::abs(before[block.offset() + i] - block[i]));
    detail::require_finite<std::overflow_error>(change, "Parameter change");
    return change;
}

TrainingStopReason run_training(OptimizationProblem& full, TrainingProblem* training,
                                Optimizer& optimizer, const TrainingConfig& config,
                                TrainingReport& report) {
    const auto groups = optimizer.group_configurations();
    const bool clipping = config.gradient_clipping.enabled() || detail::group_clipping(groups);
    const auto size = training ? training->dataset().size() : 1;
    const auto batch_size = get_effective_batch_size(config, size);
    std::mt19937 engine(config.shuffle_seed);
    for (;;) {
        const auto order = config.shuffle ? make_epoch_order(size, config, engine) : std::vector<std::size_t>{};
        for (std::size_t begin = 0; begin < size; begin += batch_size) {
            const auto count = std::min(batch_size, size - begin);
            const auto end = begin + count;
            Dataset batch;
            std::optional<OptimizationProblem> subset;
            if (training && (config.shuffle || count != size)) {
                const auto& data = training->dataset();
                if (config.shuffle) batch = make_batch(data, order, begin, end);
                else batch.assign(data.begin() + begin, data.begin() + end);
                subset = detail::batch_problem(*training, training->model(), batch,
                                               training->objective(), config.execution);
            }
            auto& problem = subset ? *subset : full;
            const auto point = problem.parameters().flatten();
            const double current_loss = problem.value(point);
            auto gradient = problem.gradient(point);
            const double norm = detail::gradient_norm(gradient, clipping);
            if (report.steps == 0) report.initial_loss = current_loss;
            if (problem.parameters().trainable_count() == 0 ||
                (config.gradient_tolerance && norm <= *config.gradient_tolerance)) {
                report.final_loss = current_loss;
                report.final_gradient_norm = norm;
                report.final_parameter_change = 0.0;
                return TrainingStopReason::GradientTolerance;
            }

            Values raw;
            if (clipping) {
                raw = gradient;
                if (config.gradient_clipping.groups.empty()) {
                    detail::clip_groups(problem.parameters().bind(gradient), groups, config.gradient_clipping.global);
                } else {
                    auto structured = make_zero_gradients_like(training->model());
                    auto blocks = parameters_of(training->model(), structured);
                    blocks.unflatten(gradient);
                    clip_gradients(structured, config.gradient_clipping);
                    blocks.flatten_into(gradient);
                }
            }
            ProblemContext context{problem, point, current_loss, gradient, clipping ? &raw : nullptr,
                                   config.batch_mode, training ? std::optional{count} : std::nullopt,
                                   training ? &training->model() : nullptr};
            if (config.observer) config.observer->on_step_begin(report.optimizer_properties);
            const auto step = optimizer.supports_problems() ? optimizer.apply(context)
                : legacy_step(optimizer, *training, subset ? batch : training->dataset(), config, context);
            report.final_loss = step.new_loss;
            report.final_gradient_norm = clipping ? norm : step.gradient_norm;
            report.final_parameter_change = maximum_change(point, problem.parameters());
            if (config.observer) config.observer->on_step_end(step);
            if (!step.updated) return TrainingStopReason::OptimizerStopped;

            report.optimizer_properties = optimizer.properties();
            report.steps = report.optimizer_properties.completed_steps;
            if (config.record_history) {
                report.losses.push_back(step.new_loss);
                report.gradient_norms.push_back(report.final_gradient_norm);
                report.parameter_changes.push_back(report.final_parameter_change);
                report.step_sizes.push_back(step.effective_step_size);
            }
            if (end == size) ++report.epochs_completed;
            if (config.parameter_change_tolerance && report.final_parameter_change <= *config.parameter_change_tolerance)
                return TrainingStopReason::ParameterChangeTolerance;
            if (config.max_iterations && report.steps >= *config.max_iterations)
                return TrainingStopReason::MaxIterations;
            if (config.max_epochs && report.epochs_completed >= *config.max_epochs)
                return TrainingStopReason::MaxEpochs;
        }
    }
}

TrainingReport run(OptimizationProblem& full, TrainingProblem* training, Optimizer& optimizer,
                   const TrainingConfig& config, const OptimizerSpec* spec = nullptr) {
    validate_training_config(config);
    if (training) detail::validate_clipping(config.gradient_clipping, training->model().layers.size());
    if (!config.gradient_clipping.groups.empty() &&
        std::any_of(full.groups().begin(), full.groups().end(), [](const auto& group) {
            return group.clipping.enabled();
        }))
        throw std::invalid_argument("Use named or layer-based clipping groups in a run, not both.");
    if (spec) {
        validate_batch_mode(config, spec->traits, spec->requirement);
        detail::validate_problem(full, spec->traits, spec->supports_proximal, spec->requirement);
    }
    if (optimizer.supports_problems()) {
        validate_batch_mode(config, optimizer.traits(), optimizer.requirement());
        optimizer.initialize(full);
    } else {
        if (!training || !spec)
            throw std::invalid_argument("An MLP-only optimizer requires train() with its specification.");
        if (!full.groups().empty() || full.parameters().frozen_count())
            throw std::invalid_argument("MLP-only optimizer hooks cannot apply group options or freezing.");
        optimizer.reset(training->model());
    }

    TrainingReport report;
    report.optimizer_name = spec ? spec->name : optimizer.name();
    report.optimizer_properties = optimizer.properties();
    report.optimizer_properties.batch_mode = config.batch_mode;
    if (config.observer) config.observer->on_training_begin();
    report.stop_reason = run_training(full, training, optimizer, config, report);
    report.completed = true;
    if (config.observer) config.observer->on_training_end(report);
    return report;
}

std::unique_ptr<Optimizer> create_instance(const OptimizerSpec& spec) {
    validate_optimizer_spec(spec);
    auto instance = spec.make();
    if (!instance) throw std::runtime_error("Optimizer factory returned a null optimizer.");
    return instance;
}

TrainingConfig training_config(const OptimizationConfig& config) {
    TrainingConfig result;
    result.max_iterations = config.max_iterations;
    result.max_epochs.reset();
    result.gradient_tolerance = config.gradient_tolerance;
    result.parameter_change_tolerance = config.parameter_change_tolerance;
    result.record_history = config.record_history;
    result.gradient_clipping.global = config.gradient_clipping;
    result.observer = config.observer;
    return result;
}
} // namespace

TrainingReport train(MLP& network, const Dataset& dataset, const OptimizerSpec& optimizer,
                     const TrainingConfig& config, const ObjectiveConfig& objective) {
    auto problem = make_problem(network, dataset, objective);
    return train(problem, optimizer, config);
}

TrainingReport train(TrainingProblem& problem, const OptimizerSpec& optimizer, const TrainingConfig& config) {
    validate_training_inputs(problem.model(), problem.dataset(), optimizer, config, problem.objective());
    auto full = problem.full_batch(config.execution);
    auto instance = create_instance(optimizer);
    return run(full, &problem, *instance, config, &optimizer);
}

TrainingReport train(TrainingProblem& problem, Optimizer& optimizer, const TrainingConfig& config) {
    auto full = problem.full_batch(config.execution);
    return run(full, &problem, optimizer, config);
}

TrainingReport minimize(OptimizationProblem& problem, const OptimizerSpec& spec,
                        const OptimizationConfig& config) {
    auto instance = create_instance(spec);
    return run(problem, nullptr, *instance, training_config(config), &spec);
}

TrainingReport minimize(OptimizationProblem& problem, Optimizer& optimizer, const OptimizationConfig& config) {
    return run(problem, nullptr, optimizer, training_config(config));
}

TrainingReport minimize(Values& point, DifferentiableObjective objective, const OptimizerSpec& optimizer,
                        const OptimizationConfig& config) {
    auto problem = make_problem(point, std::move(objective));
    return minimize(problem, optimizer, config);
}

TrainingReport minimize(Values& point, DifferentiableObjective objective, Optimizer& optimizer,
                        const OptimizationConfig& config) {
    auto problem = make_problem(point, std::move(objective));
    return minimize(problem, optimizer, config);
}

void detail::validate_optimizer_objective(const ObjectiveConfig& objective,
                                          const OptimizerTraits& traits, bool supports_proximal) {
    validate_objective_config(objective);
    if (traits.requires_curvature_products && !objective.data_objective.sample_loss_hessian_vector_product) {
        throw std::invalid_argument("The optimizer requires an objective loss HVP callback.");
    }
    for (const auto& term : objective.regularizers) {
        if (term.proximal && !supports_proximal) {
            throw std::invalid_argument("The selected optimizer does not support proximal regularization.");
        }
        if (traits.requires_smooth_regularizers && !term.smooth) {
            throw std::invalid_argument("The optimizer requires smooth regularizers.");
        }
        if (traits.requires_curvature_products && !term.add_hessian_vector_product) {
            throw std::invalid_argument("The optimizer requires an HVP callback for every regularizer.");
        }
    }
}

void validate_training_inputs(
    const MLP& network,
    const Dataset& dataset,
    const OptimizerSpec& optimizer,
    const TrainingConfig& config,
    const ObjectiveConfig& objective)
{
    validate_network(network);
    validate_optimizer_spec(optimizer);
    validate_training_config(config);
    detail::validate_optimizer_objective(objective, optimizer.traits, optimizer.supports_proximal);
    detail::require_nonempty(dataset.size(), "Dataset");
    detail::validate_clipping(config.gradient_clipping, network.layers.size());

    validate_batch_mode(config, optimizer.traits, optimizer.requirement);
}

std::size_t get_effective_batch_size(
    const TrainingConfig& config,
    const std::size_t dataset_size
) {
    switch (config.batch_mode) {
        case BatchMode::FullBatch:
            return dataset_size;
        case BatchMode::MiniBatch:
            return config.batch_size;
        case BatchMode::Stochastic:
            return 1;
        default:
            throw std::invalid_argument("Invalid batch mode.");
    }
}

std::vector<std::size_t> make_epoch_order(
    const std::size_t dataset_size,
    const TrainingConfig& config,
    std::mt19937& random_engine
) {
    std::vector<std::size_t> order(dataset_size);

    for (std::size_t idx = 0; idx < dataset_size; idx++)
        order[idx] = idx;
    if (config.shuffle)
        std::shuffle(order.begin(), order.end(), random_engine);
    return order;
}

Dataset make_batch(
    const Dataset& dataset,
    const std::vector<std::size_t>& order,
    const std::size_t begin,
    const std::size_t end
) {
    Dataset batch;
    batch.reserve(end - begin);

    for (std::size_t pos = begin; pos < end; pos++)
        batch.push_back(dataset[order[pos]]);
    return batch;
}

/// <summary>
/// Uses infinity norm to asses change in parameters
/// </summary>
/// <param name="before">: Network parameters (weights and biases) from before any parameter changes</param>
/// <param name="after">: Network parameters (weights and biases) after any parameter changes</param>
/// <returns></returns>
double parameter_change(const MLP& before, const MLP& after) {
    validate_network(before);
    validate_network(after);

    if (before.layer_sizes != after.layer_sizes)
        throw std::invalid_argument("Networks must have matching parameter shapes.");

    double maximum_change = 0.0;

    for (std::size_t layer_idx = 0; layer_idx < before.layers.size(); layer_idx++) {
        const DenseLayer& before_layer = before.layers[layer_idx];
        const DenseLayer& after_layer = after.layers[layer_idx];

        for (std::size_t idx = 0; idx < before_layer.weights.size(); idx++)
            maximum_change =
                std::max(maximum_change, std::abs(after_layer.weights[idx] - before_layer.weights[idx]));
        for (std::size_t idx = 0; idx < before_layer.biases.size(); idx++)
            maximum_change =
                std::max(maximum_change, std::abs(after_layer.biases[idx] - before_layer.biases[idx]));
        if (!std::isfinite(maximum_change))
            throw std::overflow_error("Parameter-change norm is not finite.");
    }
    return maximum_change;
}

} // namespace nablanet
