#pragma once

#include "optimizers.hpp"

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
};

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

} // namespace nablanet
