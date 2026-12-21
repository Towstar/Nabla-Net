#include <nablanet/nablanet.hpp>

#include <array>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace nablanet;

namespace {

template<class Action>
void expect_invalid(Action action, const std::string& expected) {
    try {
        action();
    } catch (const std::invalid_argument& error) {
        if (error.what() == expected) return;
        throw std::runtime_error("Expected '" + expected + "', got '" + error.what() + "'");
    }
    throw std::runtime_error("Missing error: " + expected);
}

void test_shared_shapes() {
    const std::array objectives{make_binary_cross_entropy_objective(), make_mean_squared_error_objective(),
        make_softmax_cross_entropy_objective(), make_exponential_objective(), make_hinge_objective()};
    for (const auto& objective : objectives) {
        const std::string message = "Targets expected size 2, got 1.";
        expect_invalid([&] { objective.sample_loss({0.0, 1.0}, {1.0}); }, message);
        expect_invalid([&] { objective.sample_loss_gradient({0.0, 1.0}, {1.0}); }, message);
        if (objective.sample_loss_hessian_vector_product) {
            expect_invalid([&] { objective.sample_loss_hessian_vector_product({0.0, 1.0}, {1.0}, {1.0, 2.0}); },
                           message);
        }
    }

    auto network = make_zero_network({1, 2, 1});
    auto cache = forward_pass(network, {1.0});
    cache.activations[1].pop_back();
    const std::string cache_message = "Cached activation expected size 2, got 1.";
    expect_invalid([&] { sample_cost(network, cache, {1.0}); }, cache_message);
    expect_invalid([&] { backward(network, cache, {1.0}); }, cache_message);
    auto tangent = make_zero_gradients_like(network);
    expect_invalid([&] { forward_jvp(network, cache, tangent); }, cache_message);

    tangent.layers[0].biases.pop_back();
    expect_invalid([&] { validate_gradients_like(network, tangent); }, "Gradient biases expected size 2, got 1.");
    network.layers[0].weights[0] = std::numeric_limits<double>::quiet_NaN();
    expect_invalid([&] { validate_network(network); }, "Layer weights must be finite.");
    expect_invalid([&] { network_norm(network, make_lp_norm(2.0)); }, "Layer weights must be finite.");
    expect_invalid([] { make_zero_network({std::numeric_limits<std::size_t>::max(), 2}); },
                   "Layer weight count exceeds the maximum representable size.");
}

void test_shared_ranges() {
    for (double invalid : {0.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        AdaGradOptions adagrad;
        RMSPropOptions rmsprop;
        AdamOptions adam;
        AdamWOptions adamw;
        CAdamWOptions cadamw;
        adagrad.epsilon = rmsprop.epsilon = adam.epsilon = adamw.epsilon = cadamw.epsilon = invalid;
        const std::string message = "Epsilon must be positive and finite.";
        expect_invalid([&] { make_adagrad(adagrad); }, message);
        expect_invalid([&] { make_rmsprop(rmsprop); }, message);
        expect_invalid([&] { make_adam(adam); }, message);
        expect_invalid([&] { make_adamw(adamw); }, message);
        expect_invalid([&] { make_cadamw(cadamw); }, message);
    }
}

void test_optimizer_inputs() {
    auto network = make_zero_network({1, 1});
    const Dataset batch{{{1.0}, {0.0}}};
    const auto objective = make_objective_config();
    OptimizerContext context{network, batch, objective, 0.0, make_zero_gradients_like(network)};
    for (const auto* spec : {&Optimizers::AdaGrad, &Optimizers::RMSProp}) {
        auto optimizer = spec->make();
        expect_invalid([&] { optimizer->step(context); }, "Gradient layers expected size 1, got 0.");
        optimizer->reset(make_zero_network({2, 1}));
        expect_invalid([&] { optimizer->step(context); }, "Gradient weights expected size 1, got 2.");
    }
    const Dataset empty;
    OptimizerContext empty_context{network, empty, objective, 0.0, context.current_gradient};
    for (const auto* spec : {&Optimizers::SGD, &Optimizers::Adam, &Optimizers::LBFGS, &Optimizers::NewtonCG}) {
        auto optimizer = spec->make();
        optimizer->reset(network);
        expect_invalid([&] { optimizer->step(empty_context); }, "Batch must not be empty.");
    }
}
} // namespace

int main() {
    try {
        test_shared_shapes();
        test_shared_ranges();
        test_optimizer_inputs();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
