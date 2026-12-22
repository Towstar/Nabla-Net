#include <nablanet/nablanet.hpp>

int main()
{
    nablanet::MLP network = nablanet::make_zero_network({ 1, 1 });
    network.layers[0].weights[0] = 3.0;
    network.layers[0].biases[0] = 4.0;
    const auto l2 = nablanet::make_lp_norm(2.0);
    const auto sgd = nablanet::make_sgd();
    const auto* options = sgd.configuration<nablanet::SGDOptions>();
    auto gradient = nablanet::make_zero_gradients_like(network);
    gradient.layers[0].weights[0] = 4.0;
    nablanet::clip_gradients(gradient, {{.max_norm = 2.0}, {}});
    const auto cautious = nablanet::with_cautious(sgd);
    const auto instance = cautious.make();
    return sgd.traits.supports_nesterov_momentum && options &&
        options->momentum_mode == nablanet::MomentumMode::None &&
        gradient.layers[0].weights[0] == 2.0 && instance->properties().cautious &&
        instance->schedule(nablanet::schedules::learning_rate) &&
        !instance->schedule(nablanet::schedules::momentum) &&
        cautious.supports_batch_mode(nablanet::BatchMode::MiniBatch) &&
        nablanet::parameter_count(network) == 2 &&
        nablanet::network_norm(network, l2) == 5.0 &&
        nablanet::vector_norm({ 3.0, 4.0 }, l2) == 5.0 &&
        nablanet::network_norm(nablanet::make_zero_gradients_like(network), l2) == 0.0
        ? 0 : 1;
}
