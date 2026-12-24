#include <nablanet/nablanet.hpp>
#include <iostream>

int main() {
    using namespace nablanet;
    auto model = make_mlp({2, 4, 1}, 42);
    const Dataset data{{{0, 1}, {1}}, {{1, 0}, {0}}, {{1, 1}, {1}}};
    auto problem = make_problem(model, data, make_objective_config(make_mean_squared_error_objective()));
    problem.add_group_if("features", [](const auto& p) { return p.layer == 0; });
    problem.freeze_group("features");

    auto& head = problem.add_group("head", {"layers.1.weights"});
    head.learning_rate_schedule = [](std::size_t i) { return 0.01 / (1.0 + 0.01*i); };
    head.weight_decay_schedule = [](std::size_t i) { return i < 2 ? 0.0 : 0.005; };
    head.clipping.max_norm = 1.0;
    auto& bias = problem.add_group("intercept", {"layers.1.biases"});
    bias.learning_rate = 0.001;
    bias.weight_decay = 0;

    auto optimizer = with_cautious(make_adamw()).make();
    TrainingConfig config;
    config.max_epochs = 5;
    config.batch_mode = BatchMode::MiniBatch;
    config.batch_size = 2;
    config.gradient_clipping.global.max_norm = 2.0;
    const auto report = train(problem, *optimizer, config);
    for (const auto& group : optimizer->properties().groups()) {
        std::cout << group.name() << " has " << group.trainable_count << " trainable values";
        if (group.current_step_size) std::cout << ", step " << *group.current_step_size;
        if (group.current_weight_decay) std::cout << ", decay " << *group.current_weight_decay;
        std::cout << '\n';
    }
    return report.steps == 10 && optimizer->schedule("head", schedules::learning_rate) ? 0 : 1;
}
