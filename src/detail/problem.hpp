#pragma once

#include <nablanet/optimizers.hpp>

namespace nablanet::detail {

OptimizationProblem batch_problem(const Parameters& parameters, const MLP& model, const Dataset& batch,
                                  const ObjectiveConfig& objective, BatchExecutionOptions execution);
void validate_problem(const OptimizationProblem& problem, const OptimizerTraits& traits,
                      bool supports_proximal, OptimizerRequirement requirement);
double dot(const ParameterLayout& layout, const Values& left, const Values& right);
bool downhill(const Values& gradient, const Values& direction, double minimum_cosine = 0.0);
LineSearchResult search(const ProblemContext& context, const Values& direction,
                        const WolfeParameters& options);

} // namespace nablanet::detail
