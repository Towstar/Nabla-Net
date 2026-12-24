#include <nablanet/nablanet.hpp>

#include <cmath>
#include <iostream>

using namespace nablanet;

int main() {
    const auto heat = load_heat_equation();
    auto model = make_mlp({2, 32, 32, 1}, 42);
    model.layer_activations = {Activations::Tanh, Activations::Tanh, Activations::Linear};
    TrainingConfig config{.batch_mode = BatchMode::MiniBatch, .batch_size = 128,
                          .max_epochs = 3, .shuffle = true, .shuffle_seed = 42};
    train(model, heat.observations, make_adam(), config, make_objective_config(make_mean_squared_error_objective()));

    // Supervised regression only. A PINN would penalize errors on initial and
    // boundary rows plus the model's u_t - alpha*u_xx at collocation points.
    double squared = 0;
    for (const auto& row : heat.reference) {
        const double error = forward_pass(model, row.input).activations.back()[0]-row.target[0];
        squared += error*error;
    }
    std::cout << "Clean reference grid RMSE " << std::sqrt(squared/heat.reference.size()) << '\n';
}
