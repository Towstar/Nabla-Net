#include "detail/problem.hpp"
#include "detail/execution.hpp"
#include "detail/objective_functions.hpp"
#include "detail/validation.hpp"

#include <algorithm>
#include <cmath>
#include <map>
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
            objective_.smooth_regularizers, bool(objective_.proximal_update || objective_.metric_proximal_update), matrix};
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

namespace {
// Coordinatewise operators can be restricted to a metric by selecting
// coordinates from independent trials. Coupled operators need one joint solve.
void apply_metric(Values& candidate, std::span<const double> rates,
                  const MetricProximalUpdate& joint, bool separable, auto scalar) {
    if (joint) {
        const auto before = candidate;
        joint(candidate, rates);
        detail::require_vector(candidate, rates.size(), "Joint proximal result");
        for (std::size_t i = 0; i < rates.size(); ++i)
            if (rates[i] == 0.0) candidate[i] = before[i];
        return;
    }
    if (std::all_of(rates.begin(), rates.end(), [&](double r) { return r == rates.front(); })) {
        if (rates.front() > 0) scalar(candidate, rates.front());
        detail::require_vector(candidate, rates.size(), "Proximal result");
        return;
    }
    if (!separable)
        throw std::invalid_argument("Unequal rates require a metric or separable proximal callback.");
    std::map<double, std::vector<std::size_t>> by_rate;
    for (std::size_t i = 0; i < rates.size(); ++i)
        if (rates[i] > 0) by_rate[rates[i]].push_back(i);
    const auto before = candidate;
    for (const auto& [rate, indices] : by_rate) {
        auto trial = before;
        scalar(trial, rate);
        detail::require_vector(trial, rates.size(), "Proximal result");
        for (auto i : indices) candidate[i] = trial[i];
    }
}
} // namespace

void OptimizationProblem::apply_proximal(Values& candidate, double rate) const {
    detail::require_positive(rate, "Proximal step size");
    Values rates(layout().total_count(), rate);
    detail::project(layout(), rates);
    apply_proximal(candidate, rates);
}

void OptimizationProblem::apply_proximal(Values& candidate, std::span<const double> rates) const {
    if (!objective_.proximal_update && !objective_.metric_proximal_update) return;
    detail::require_vector(candidate, layout().total_count(), "Proximal candidate");
    detail::require_size(rates.size(), candidate.size(), "Proximal rates");
    for (const auto& block : layout()) {
        for (double rate : rates.subspan(block.offset, block.size)) {
            if (block.trainable) detail::require_positive(rate, "Proximal step size");
            else if (rate != 0) throw std::invalid_argument("A frozen coordinate requires rate zero.");
        }
    }
    apply_metric(candidate, rates, objective_.metric_proximal_update, separable_proximal(),
                 std::cref(objective_.proximal_update));
}

OptimizationProblem make_problem(Values&& point, DifferentiableObjective objective) {
    ParameterLayout layout({{"point", {point.size()}}});
    return make_problem(Parameters::own(std::move(layout), std::move(point)), std::move(objective));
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
    if (caps.proximal && problem.layout().frozen_count() && !problem.supports_metric_proximal())
        throw std::invalid_argument("Freezing requires a metric or separable proximal callback.");
    if (caps.proximal && !supports_proximal)
        throw std::invalid_argument("Optimizer does not support proximal updates.");
}

// A private model for the batch. No trial needs to swap out live MLP storage.
// Flatten derivatives directly in the validated layout order.
struct detail::MLPEvaluator {
    static void attach(OptimizationProblem& problem, std::shared_ptr<MLPEvaluator> eval) {
        problem.mlp_ = std::move(eval);
    }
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

void Optimizer::reset_mlp(OptimizationProblem& problem) {
    if (!problem.mlp_) throw std::invalid_argument("An MLP override needs a training or full-batch MLP problem.");
    reset_impl(problem.mlp_->at(problem.parameters().flatten()));
}

// Original overrides operate on a private MLP. The common grouped pipeline
// controls clipping, the accepted-step clock and publication of the result.
TrainingStepResult Optimizer::step_problem(ProblemContext& attempt) {
    if (supports_problems()) throw std::logic_error("A general optimizer must implement step_problem.");
    if (!attempt.problem.mlp_) throw std::invalid_argument("Expected an MLP problem.");
    auto& eval = *attempt.problem.mlp_;
    auto model = eval.at(attempt.point);
    auto gradient = make_zero_gradients_like(model);
    parameters_of(model, gradient).unflatten(attempt.current_gradient);
    NetworkGradients raw;
    if (attempt.unclipped_gradient) {
        raw = make_zero_gradients_like(model);
        parameters_of(model, raw).unflatten(*attempt.unclipped_gradient);
    }
    OptimizerContext context{model, eval.batch, eval.objective, attempt.current_loss, std::move(gradient),
                             eval.execution, attempt.batch_mode, attempt.unclipped_gradient ? &raw : nullptr};
    auto result = step_impl(context);
    if (!result.updated) return result;
    auto updated = parameters_of(model);
    const auto& layout = attempt.problem.layout();
    layout.require_compatible(updated.layout());
    auto candidate = updated.flatten();
    bool reevaluate = layout.frozen_count() || attempt.problem.capabilities().proximal;
    for (std::size_t i = 0; i < layout.size(); ++i) {
        const auto rate = attempt.group_for(i).current_step_size;
        if (!rate || !layout[i].trainable) continue;
        if (!result.effective_step_size)
            throw std::invalid_argument("An MLP step must report its base rate for group learning rates.");
        detail::require_positive(*result.effective_step_size, "MLP base rate");
        for (std::size_t j = layout[i].offset; j < layout[i].offset + layout[i].size; ++j)
            candidate[j] = std::lerp(attempt.point[j], candidate[j], *rate / *result.effective_step_size);
        reevaluate = true;
    }
    if (reevaluate) {
        if (attempt.problem.capabilities().proximal && !result.effective_step_size)
            throw std::runtime_error("A proximal regularizer requires an effective step size.");
        auto accepted = attempt.accept(std::move(candidate), result.effective_step_size.value_or(1.0));
        result.new_loss = accepted.new_loss;
    } else {
        detail::commit_candidate(attempt, candidate);
    }
    return result;
}

namespace {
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
    auto eval = std::make_shared<detail::MLPEvaluator>(model, batch, objective, execution);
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
    bool proximal = false, metric = true;
    callbacks.separable_proximal = true;
    for (const auto& term : objective.regularizers) {
        if (!term.smooth) callbacks.smooth_regularizers = false;
        if (!term.proximal) continue;
        proximal = true;
        if (!term.separable_proximal) callbacks.separable_proximal = false;
        if (!term.separable_proximal && !term.metric_proximal_update) metric = false;
    }
    if (proximal && metric) {
        callbacks.metric_proximal_update = [eval](Values& candidate, std::span<const double> rates) {
            for (const auto& term : eval->objective.regularizers) {
                if (!term.proximal) continue;
                apply_metric(candidate, rates, term.metric_proximal_update, term.separable_proximal,
                    [&](Values& trial, double rate) {
                        auto updated = eval->at(trial);
                        term.proximal_update(updated, rate);
                        auto params = parameters_of(updated);
                        eval->views.layout().require_compatible(params.layout());
                        params.flatten_into(trial);
                    });
            }
        };
    } else if (proximal) {
        callbacks.proximal_update = [eval](Values& candidate, double rate) {
            auto updated = eval->at(candidate);
            apply_proximal_updates(updated, eval->objective, rate);
            eval->views.layout().require_compatible(parameter_layout(updated));
            parameters_of(updated).flatten_into(candidate);
        };
    }
    OptimizationProblem problem(parameters, std::move(callbacks));
    detail::MLPEvaluator::attach(problem, std::move(eval));
    return problem;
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
