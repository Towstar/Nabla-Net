#include <nablanet/nablanet.hpp>
#include "standardize.hpp"

#include <algorithm>
#include <iostream>
#include <map>
#include <random>

using namespace nablanet;

int main() {
    auto power = load_power_plant();
    // Assign whole predictor groups to approximately 70/15/15 percent splits.
    std::map<Values, Dataset> groups;
    for (const auto& row : power.samples) groups[row.input].push_back(row);
    std::vector<const Dataset*> order;
    for (const auto& entry : groups) order.push_back(&entry.second);
    std::mt19937 rng(42);
    std::shuffle(order.begin(), order.end(), rng);
    Dataset training, validation, test;
    std::size_t used = 0;
    for (const auto* group : order) {
        auto& split = used < power.samples.size()*70/100 ? training :
                      used < power.samples.size()*85/100 ? validation : test;
        split.insert(split.end(), group->begin(), group->end());
        used += group->size();
    }
    examples::Standardizer inputs(training, &Sample::input), targets(training, &Sample::target);
    for (auto& row : training) {
        inputs.transform(row.input);
        targets.transform(row.target);
    }
    auto model = make_mlp({4, 32, 32, 1}, 42);
    model.layer_activations = {Activations::Tanh, Activations::Tanh, Activations::Linear};
    TrainingConfig config{.batch_mode = BatchMode::MiniBatch, .batch_size = 128,
                          .max_epochs = 3, .shuffle = true, .shuffle_seed = 42};
    train(model, training, make_adam(), config, make_objective_config(make_mean_squared_error_objective()));

    auto evaluate = [&](const char* name, const Dataset& rows) {
        double squared = 0, absolute = 0;
        for (const auto& row : rows) {
            auto x = row.input;
            inputs.transform(x);
            const double output = forward_pass(model, x).activations.back()[0];
            const double error = targets.original(output)-row.target[0];
            squared += error*error;
            absolute += std::abs(error);
        }
        std::cout << name << " n=" << rows.size() << " RMSE " << std::sqrt(squared/rows.size())
                  << " MW, MAE " << absolute/rows.size() << " MW\n";
    };
    std::cout << "Training n=" << training.size() << '\n';
    evaluate("Validation", validation);
    evaluate("Test", test);
}
