#include "detail/problem.hpp"
#include "detail/execution.hpp"
#include "detail/objective_functions.hpp"
#include "detail/validation.hpp"

#include <algorithm>
#include <utility>

namespace nablanet {

OptimizationProblem::OptimizationProblem(ParameterGroups parameters, DifferentiableObjective objective)
    : ParameterGroups(std::move(parameters)), objective_(std::move(objective)) {
    if (!objective_.value || !objective_.gradient)
        throw std::invalid_argument("A differentiable objective needs value and gradient callbacks.");
    for (const auto& block : this->parameters()) detail::require_finite(block.values(), block.name());
}

ProblemCapabilities OptimizationProblem::capabilities() const noexcept {
    const bool matrix = std::any_of(layout().begin(), layout().end(),
        [](const ParameterInfo& block) { return block.trainable && block.shape.size() == 2; });
    return {bool(objective_.gradient), bool(objective_.hessian_vector_product),
            objective_.deterministic, objective_.supports_reevaluation,
            objective_.smooth_regularizers, bool(objective_.proximal_update), matrix};
}

double OptimizationProblem::value(const Values& point) const {
    detail::require_vector(point, layout().total_count(), "Objective point");
    const double loss = objective_.value(point);
    detail::require_finite(loss, "Objective value");
    return loss;
}

Values OptimizationProblem::gradient(const Values& point) const {
    detail::require_vector(point, layout().total_count(), "Objective point");
    auto result = objective_.gradient(point);
    detail::require_vector(result, point.size(), "Objective gradient");
    detail::project(layout(), result);
    return result;
}

Values OptimizationProblem::hessian_vector_product(const Values& point, const Values& tangent) const {
    if (!objective_.hessian_vector_product)
        throw std::invalid_argument("Objective has no Hessian-vector product.");
    detail::require_vector(point, layout().total_count(), "Objective point");
    detail::require_vector(tangent, point.size(), "Parameter tangent");
    Values projected;
    if (layout().frozen_count()) {
        projected = tangent;
        detail::project(layout(), projected);
    }
    auto product = objective_.hessian_vector_product(point, projected.empty() ? tangent : projected);
    detail::require_vector(product, point.size(), "Hessian-vector product");
    detail::project(layout(), product);
    return product;
}

void OptimizationProblem::apply_proximal(Values& candidate, double rate) const {
    if (!objective_.proximal_update) return;
    detail::require_positive(rate, "Proximal step size");
    detail::require_vector(candidate, layout().total_count(), "Proximal candidate");
    objective_.proximal_update(candidate, rate);
    detail::require_vector(candidate, layout().total_count(), "Proximal result");
}

OptimizationProblem make_problem(Values& point, DifferentiableObjective objective) {
    return make_problem(Parameters(ParameterLayout({{"point", {point.size()}}}), point),
                        std::move(objective));
}

OptimizationProblem make_problem(Parameters parameters, DifferentiableObjective objective) {
    return {std::move(parameters), std::move(objective)};
}

void detail::commit_candidate(const ProblemContext& context, const Values& candidate) {
    // A finite trial can still have an unrepresentable displacement. The
    // training report must be able to measure it before any state is published.
    require_size(candidate.size(), context.point.size(), "Candidate");
    for (std::size_t i = 0; i < candidate.size(); ++i)
        require_finite<std::overflow_error>(candidate[i] - context.point[i], "Parameter change");
    context.problem.parameters().unflatten(candidate);
}

void detail::validate_problem(const OptimizationProblem& problem, const OptimizerTraits& traits,
                              bool supports_proximal, OptimizerRequirement requirement) {
    const auto caps = problem.capabilities();
    if ((!problem.groups().empty() || problem.parameters().frozen_count()) && !traits.supports_parameter_groups)
        throw std::invalid_argument("Optimizer does not support parameter groups or freezing.");
    if (traits.requires_gradients && !caps.gradients)
        throw std::invalid_argument("Optimizer requires gradients.");
    if (traits.requires_curvature_products && !caps.curvature_products)
        throw std::invalid_argument("Optimizer requires Hessian-vector products.");
    if (traits.requires_matrix_parameters && !caps.matrix_parameters)
        throw std::invalid_argument("Optimizer requires a matrix parameter.");
    if (traits.requires_objective_reevaluation() && !caps.reevaluation)
        throw std::invalid_argument("Optimizer requires candidate evaluations.");
    if ((requirement == OptimizerRequirement::DeterministicFullBatch || traits.requires_trial_evaluations())
        && !caps.deterministic)
        throw std::invalid_argument("Optimizer requires a deterministic objective.");
    if (traits.requires_smooth_regularizers && !caps.smooth_regularizers)
        throw std::invalid_argument("Optimizer requires smooth regularizers.");
    if (caps.proximal && problem.layout().frozen_count() && !problem.separable_proximal())
        throw std::invalid_argument("Freezing requires a separable proximal operator.");
    if (caps.proximal && !supports_proximal)
        throw std::invalid_argument("Optimizer does not support proximal updates.");
}

namespace {
// A private model for the batch. No trial needs to swap out live MLP storage.
// Flatten derivatives directly in the validated layout order.
struct MLPEvaluator {
    MLP scratch;
    const Dataset& batch;
    ObjectiveConfig objective;
    BatchExecutionOptions execution;
    Parameters views;

    MLPEvaluator(const MLP& model, const Dataset& data, const ObjectiveConfig& config,
                 BatchExecutionOptions options)
        : scratch(model), batch(data), objective(config), execution(options), views(parameters_of(scratch)) {}

    const MLP& at(const Values& point) {
        views.unflatten(point);
        return scratch;
    }

    Values flatten(const NetworkGradients& gradient) const {
        Values result;
        result.reserve(views.total_count());
        for (const auto& layer : gradient.layers) {
            result.insert(result.end(), layer.weights.begin(), layer.weights.end());
            result.insert(result.end(), layer.biases.begin(), layer.biases.end());
        }
        return result;
    }
};

bool has_hvp(const MLP& model, const ObjectiveConfig& objective) {
    if (!objective.data_objective.sample_loss_hessian_vector_product) return false;
    for (const auto& term : objective.regularizers)
        if (!term.add_hessian_vector_product) return false;
    for (std::size_t i = 0; i < model.layer_activations.size(); ++i) {
        const auto& activation = model.layer_activations[i];
        const bool backward = i + 1 < model.layers.size() ||
            objective.data_objective.input_domain == ObjectiveInputDomain::ActivatedOutput;
        if (!activation.jvp || (backward && !activation.backward_jvp)) return false;
    }
    return true;
}
} // namespace

OptimizationProblem detail::batch_problem(const ParameterGroups& parameters, const MLP& model,
                                           const Dataset& batch, const ObjectiveConfig& objective,
                                           BatchExecutionOptions execution) {
    validate_execution_options(execution);
    validate_objective_config(objective);
    require_nonempty(batch.size(), "Batch");
    auto eval = std::make_shared<MLPEvaluator>(model, batch, objective, execution);
    parameters.layout().require_compatible(eval->views.layout());

    DifferentiableObjective callbacks;
    callbacks.value = [eval](const Values& point) {
        return objective_loss(eval->at(point), eval->batch, eval->objective, eval->execution);
    };
    callbacks.gradient = [eval](const Values& point) {
        return eval->flatten(objective_gradients(eval->at(point), eval->batch, eval->objective, eval->execution));
    };
    if (has_hvp(model, objective)) {
        callbacks.hessian_vector_product = [eval](const Values& point, const Values& tangent) {
            const auto& current = eval->at(point);
            auto v = make_zero_gradients_like(current);
            parameters_of(current, v).unflatten(tangent);
            return eval->flatten(objective_hessian_vector_product(
                current, eval->batch, v, eval->objective, eval->execution));
        };
    }
    callbacks.separable_proximal = true;
    for (const auto& term : objective.regularizers) {
        if (term.proximal && !term.separable_proximal) callbacks.separable_proximal = false;
        if (!term.smooth) callbacks.smooth_regularizers = false;
        if (term.proximal) {
            callbacks.proximal_update = [eval](Values& candidate, double rate) {
                auto updated = eval->at(candidate);
                apply_proximal_updates(updated, eval->objective, rate);
                eval->views.layout().require_compatible(parameter_layout(updated));
                parameters_of(updated).flatten_into(candidate);
            };
        }
    }
    return OptimizationProblem(parameters, std::move(callbacks));
}

TrainingProblem::TrainingProblem(MLP& model, const Dataset& data, ObjectiveConfig objective)
    : ParameterGroups(parameters_of(model)), model_(model), data_(data), objective_(std::move(objective)) {
    detail::require_nonempty(data.size(), "Dataset");
    validate_objective_config(objective_);
}

OptimizationProblem TrainingProblem::full_batch(BatchExecutionOptions execution) const {
    return detail::batch_problem(*this, model_, data_, objective_, execution);
}

TrainingProblem make_problem(MLP& model, const Dataset& data, ObjectiveConfig objective) {
    return TrainingProblem(model, data, std::move(objective));
}

} // namespace nablanet
