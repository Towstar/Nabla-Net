#pragma once

#include <nablanet/optimizers.hpp>

namespace nablanet::detail {

void validate_momentum(double momentum, MomentumMode mode);
void clip_groups(const ParameterGradients& gradient, std::span<const ParameterGroup> groups,
                 const ClipLimits& global);
bool group_clipping(std::span<const ParameterGroup> groups);
void commit_candidate(const ProblemContext& context, const Values& candidate);
void project(const ParameterLayout& layout, Values& values);
OptimizationProblem batch_problem(const ParameterGroups& parameters, const MLP& model, const Dataset& batch,
                                  const ObjectiveConfig& objective, BatchExecutionOptions execution);
void validate_problem(const OptimizationProblem& problem, const OptimizerTraits& traits,
                      bool supports_proximal, OptimizerRequirement requirement);
double dot(const ParameterLayout& layout, const Values& left, const Values& right);
bool downhill(const Values& gradient, const Values& direction, double minimum_cosine = 0.0);
LineSearchResult search(const ProblemContext& context, const Values& direction,
                        const WolfeParameters& options);

} // namespace nablanet::detail
