#include <nablanet/nablanet.hpp>

#include <memory>

// Exercise the original subclass contract using the installed public headers.
struct ExistingOptimizer final : nablanet::Optimizer {
    const char* name() const noexcept override { return "Existing"; }
    void reset(const nablanet::MLP&) override {}
    nablanet::TrainingStepResult step(nablanet::OptimizerContext& context) override {
        nablanet::TrainingStepResult result;
        result.updated = true;
        result.new_loss = context.current_loss;
        result.effective_step_size = 0.125;
        return result;
    }
};

struct StepCounter final : nablanet::TrainingObserver {
    std::size_t accepted{};
    void on_step_end(const nablanet::TrainingStepResult& step) override {
        if (step.updated) ++accepted;
    }
};

int main()
{
    nablanet::MLP network = nablanet::make_zero_network({ 1, 1 });
    network.layers[0].weights[0] = 3.0;
    network.layers[0].biases[0] = 4.0;
    auto parameters = nablanet::parameters_of(network);
    if (parameters["layers.0.weights"](0, 0) != 3.0 ||
        parameters.flatten() != nablanet::Values{3.0, 4.0}) return 1;
    nablanet::Values point{2.0};
    auto problem = nablanet::make_problem(point, {
        [](const auto& x) { return x[0]*x[0]; },
        [](const auto& x) { return nablanet::Values{2*x[0]}; }
    });
    if (nablanet::minimize(problem, nablanet::make_lbfgs(), {.max_iterations = 1}).final_loss != 0) return 1;
    problem.add_group("all", nablanet::ParameterKind::Other).learning_rate = 0.1;
    auto grouped = nablanet::make_sgd().make();
    grouped->initialize(problem);
    problem.freeze_group("all");
    if (grouped->advance(problem).updated) return 1;
    problem.unfreeze_group("all");
    if (!grouped->advance(problem).updated || grouped->properties().group("all").current_step_size != 0.1 ||
        grouped->schedule("all", nablanet::schedules::learning_rate)) return 1;
    const auto l2 = nablanet::make_lp_norm(2.0);
    const auto sgd = nablanet::make_sgd();
    const auto* options = sgd.configuration<nablanet::SGDOptions>();
    auto gradient = nablanet::make_zero_gradients_like(network);
    gradient.layers[0].weights[0] = 4.0;
    nablanet::clip_gradients(gradient, {{.max_norm = 2.0}, {}});
    const auto cautious = nablanet::with_cautious(sgd);
    const auto instance = cautious.make();
    auto training_network = network;
    const nablanet::Dataset batch{{{0.0}, {0.0}}};
    const auto objective = nablanet::make_objective_config(nablanet::make_mean_squared_error_objective());
    StepCounter counter;
    nablanet::TrainingConfig config;
    config.observer = &counter;
    const auto report = nablanet::train(training_network, batch, nablanet::make_momentum_sgd({.momentum = 0.75}), config, objective);
    const auto& state = report.optimizer_properties;
    const auto existing = nablanet::make_custom_optimizer("Existing",
        nablanet::OptimizerRequirement::MiniBatchCompatible,
        [] { return std::make_unique<ExistingOptimizer>(); });
    const auto legacy = nablanet::train(training_network, batch, existing, {}, objective);
    return legacy.steps == 1 && legacy.optimizer_properties.current_step_size == 0.125 &&
        sgd.traits.supports_nesterov_momentum && options &&
        options->momentum_mode == nablanet::MomentumMode::None &&
        gradient.layers[0].weights[0] == 2.0 && instance->properties().cautious &&
        instance->schedule(nablanet::schedules::learning_rate) &&
        !instance->schedule(nablanet::schedules::momentum) &&
        counter.accepted == 1 && state.completed_steps == counter.accepted &&
        state.current_momentum == 0.75 && !state.current_weight_decay &&
        state.last_schedule_value(nablanet::schedules::learning_rate) &&
        cautious.supports_batch_mode(nablanet::BatchMode::MiniBatch) &&
        nablanet::parameter_count(network) == 2 &&
        nablanet::network_norm(network, l2) == 5.0 &&
        nablanet::vector_norm({ 3.0, 4.0 }, l2) == 5.0 &&
        nablanet::network_norm(nablanet::make_zero_gradients_like(network), l2) == 0.0
        ? 0 : 1;
}
