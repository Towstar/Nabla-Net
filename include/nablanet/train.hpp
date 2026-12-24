#pragma once

#include "optimizers.hpp"

#include <functional>
#include <iosfwd>

namespace nablanet {

/// Optional instrumentation for train(). Override the events you need.
/// Callbacks run synchronously on the calling thread, even with parallel batches.
/// Arguments are borrowed during each call. Exceptions propagate immediately.
class TrainingObserver {
public:
    virtual ~TrainingObserver() = default;

    /// Called once after validation and optimizer reset.
    virtual void on_training_begin() {}

    /// Called before each attempted update with the last accepted properties.
    /// The configured batch mode is available even before the first update.
    virtual void on_step_begin(const OptimizerProperties&) {}

    /// Includes rejected attempts (updated == false). Accepted results include
    /// any proximal update and the resulting loss.
    virtual void on_step_end(const TrainingStepResult&) {}

    /// Called once on normal completion, including early stopping.
    virtual void on_training_end(const TrainingReport&) {}

    /// Dataset training only. An interrupted pass has no matching end event.
    virtual void on_epoch_begin(const EpochInfo&) {}
    virtual void on_epoch_end(const EpochReport&) {}
};

/// A formatter writes the whole record, including any line ending.
using EpochFormatter = std::function<void(std::ostream&, const EpochReport&)>;

/// Assign to TrainingConfig::on_epoch_end. Both overloads log every nth
/// epoch and the configured final epoch. The stream is borrowed.
std::function<void(const EpochReport&)> epoch_logger(std::ostream& stream, std::size_t every = 1);
/// The logger owns its formatter. Keep any captured references alive through training.
std::function<void(const EpochReport&)> epoch_logger(EpochFormatter formatter, std::ostream& stream,
                                                    std::size_t every = 1);

/// <summary>
/// Trains a network according to the optimizer and training configuration.
/// </summary>
TrainingReport train(
    MLP& network,
    const Dataset& dataset,
    const OptimizerSpec& optimizer,
    const TrainingConfig& config,
    const ObjectiveConfig& objective
);


TrainingReport train(TrainingProblem& problem, const OptimizerSpec& optimizer,
                     const TrainingConfig& config = {});
TrainingReport train(TrainingProblem& problem, Optimizer& optimizer,
                     const TrainingConfig& config = {});

struct OptimizationConfig {
    std::size_t max_iterations{1000};
    std::optional<double> gradient_tolerance{};
    std::optional<double> parameter_change_tolerance{};
    bool record_history{true};
    ClipLimits gradient_clipping{};
    TrainingObserver* observer{};
};

TrainingReport minimize(OptimizationProblem& problem, const OptimizerSpec& optimizer,
                        const OptimizationConfig& config = {});
TrainingReport minimize(OptimizationProblem& problem, Optimizer& optimizer,
                        const OptimizationConfig& config = {});
TrainingReport minimize(Values& point, DifferentiableObjective objective,
                        const OptimizerSpec& optimizer, const OptimizationConfig& config = {});
TrainingReport minimize(Values& point, DifferentiableObjective objective,
                        Optimizer& optimizer, const OptimizationConfig& config = {});

} // namespace nablanet
