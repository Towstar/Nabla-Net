#pragma once

#include "parameters.hpp"
#include "objective_functions.hpp"

namespace nablanet {

/// Evaluate the supplied point. Never mutate accepted storage from a callback.
struct DifferentiableObjective {
    std::function<double(const Values&)> value;
    std::function<Values(const Values&)> gradient;
    std::function<Values(const Values&, const Values&)> hessian_vector_product{};
    bool deterministic{true};
    bool supports_reevaluation{true};
    bool smooth_regularizers{true};
    std::function<void(Values&, double)> proximal_update{};
};

struct ProblemCapabilities {
    bool gradients;
    bool curvature_products;
    bool deterministic;
    bool reevaluation;
    bool smooth_regularizers;
    bool proximal;
    bool matrix_parameters;
};

/// Owns callbacks and views. The model or flat buffer remains caller-owned.
class OptimizationProblem {
public:
    OptimizationProblem(Parameters parameters, DifferentiableObjective objective);
    Parameters& parameters() noexcept { return parameters_; }
    const Parameters& parameters() const noexcept { return parameters_; }
    const ParameterLayout& layout() const noexcept { return parameters_.layout(); }
    ProblemCapabilities capabilities() const noexcept;

    double value(const Values& point) const;
    Values gradient(const Values& point) const;
    Values hessian_vector_product(const Values& point, const Values& tangent) const;
    void apply_proximal(Values& candidate, double rate) const;

private:
    Parameters parameters_;
    DifferentiableObjective objective_;
};

OptimizationProblem make_problem(Values& point, DifferentiableObjective objective);
OptimizationProblem make_problem(Parameters parameters, DifferentiableObjective objective);

/// A model supplies its own layout and borrowed storage. Callbacks can bind
/// that layout to read-only candidate values without mutating the model.
template<class Model> requires requires(Model& model) {
    { model.parameters() } -> std::same_as<Parameters>;
}
OptimizationProblem make_problem(Model& model, DifferentiableObjective objective) {
    return make_problem(model.parameters(), std::move(objective));
}

/// Borrows the MLP and dataset. Owns its objective configuration.
class TrainingProblem {
public:
    TrainingProblem(MLP& model, const Dataset& data, ObjectiveConfig objective);
    MLP& model() const noexcept { return model_; }
    const Dataset& dataset() const noexcept { return data_; }
    const ObjectiveConfig& objective() const noexcept { return objective_; }
    Parameters& parameters() noexcept { return parameters_; }
    const Parameters& parameters() const noexcept { return parameters_; }

    /// Manual optimization over the entire dataset. Keep the dataset and model alive.
    OptimizationProblem full_batch(BatchExecutionOptions execution = {}) const;

private:
    MLP& model_;
    const Dataset& data_;
    ObjectiveConfig objective_;
    Parameters parameters_;
};

TrainingProblem make_problem(MLP& model, const Dataset& data, ObjectiveConfig objective);
TrainingProblem make_problem(MLP&, const Dataset&&, ObjectiveConfig) = delete;

} // namespace nablanet
