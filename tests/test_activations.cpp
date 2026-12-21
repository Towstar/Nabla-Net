#include <nablanet/mlp.hpp>
#include <nablanet/objective_functions.hpp>

#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace nablanet;

namespace {
void require_near(double actual, double expected, double tolerance, const char* message)
{
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message);
    }
}

void require_values_near(
    const Values& actual,
    const Values& expected,
    const double tolerance,
    const char* message
)
{
    if (actual.size() != expected.size()) {
        throw std::runtime_error(message);
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require_near(actual[i], expected[i], tolerance, message);
    }
}

template <typename Exception, typename Action>
void require_throws(Action&& action, const char* message)
{
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_solu_forward_and_backward()
{
    const ActivationFunction& solu = Activations::SoLU;
    require_values_near(solu.forward({ 1.0, 1.0 }), { 0.5, 0.5 }, 1e-15,
        "SoLU must multiply by softmax, rather than softplus");
    require_values_near(solu.forward({ 1.0, 1.0, 1.0, 1.0 }),
        { 0.25, 0.25, 0.25, 0.25 }, 1e-15,
        "SoLU must normalize over the whole layer");

    const double denominator = 2.0 * (std::exp(4.0) + std::exp(1.0));
    require_values_near(solu.forward({ 4.0, 1.0, 4.0, 1.0 }),
        { 4.0 * std::exp(4.0) / denominator, std::exp(1.0) / denominator,
          4.0 * std::exp(4.0) / denominator, std::exp(1.0) / denominator },
        1e-15, "SoLU must reproduce the paper's lateral-inhibition example");
    require_values_near(solu.forward({ -2.5 }), { -2.5 }, 0.0,
        "Single-coordinate SoLU must be the identity");
    require_values_near(solu.forward({ 1000.0, 1000.0 }), { 500.0, 500.0 }, 0.0,
        "SoLU must use a stable softmax for large positive inputs");
    require_values_near(solu.forward({ -1000.0, -1000.0 }), { -500.0, -500.0 }, 0.0,
        "SoLU must use a stable softmax for large negative inputs");
    require_values_near(solu.forward({ 1000.0, -1000.0 }), { 1000.0, 0.0 }, 0.0,
        "SoLU must handle a saturated softmax");

    require_values_near(solu.backward({ 1.0, 1.0 }, { 1.0, 0.0 }),
        { 0.75, -0.25 }, 1e-15,
        "SoLU backward must include derivatives between different neurons");
    require_values_near(solu.backward({ 1000.0 }, { -0.7 }), { -0.7 }, 0.0,
        "Single-coordinate SoLU backward must preserve the upstream gradient");
    const double maximum = std::numeric_limits<double>::max();
    require_values_near(solu.backward({ maximum }, { maximum }), { maximum }, 0.0,
        "Single-coordinate SoLU backward must avoid overflowing cancelled terms");

    const Values pre_activations{ -0.8, 0.0, 0.6 };
    const Values upstream{ -0.7, 0.5, 0.9 };
    const Values actual = solu.backward(pre_activations, upstream);
    constexpr double step = 1e-6;
    for (std::size_t i = 0; i < pre_activations.size(); ++i) {
        Values plus = pre_activations;
        Values minus = pre_activations;
        plus[i] += step;
        minus[i] -= step;
        const Values plus_output = solu.forward(plus);
        const Values minus_output = solu.forward(minus);
        double plus_loss = 0.0;
        double minus_loss = 0.0;
        for (std::size_t j = 0; j < upstream.size(); ++j) {
            plus_loss += plus_output[j] * upstream[j];
            minus_loss += minus_output[j] * upstream[j];
        }
        require_near(actual[i], (plus_loss - minus_loss) / (2.0 * step), 1e-9,
            "SoLU backward must match finite differences of a scalar loss");
    }
}

void test_solu_validation()
{
    const ActivationFunction& solu = Activations::SoLU;
    const Values valid{ -0.8, 0.0, 0.6 };
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Values invalid_vectors[]{
        {}, { 0.0 }, { nan, 0.0, 0.6 },
        { -0.8, infinity, 0.6 }, { -0.8, 0.0, -infinity }
    };
    for (const Values& invalid : invalid_vectors) {
        if (invalid.empty() || invalid.size() == valid.size()) {
            require_throws<std::invalid_argument>([&] { solu.forward(invalid); },
                "SoLU forward must reject empty or non-finite inputs");
        }
        require_throws<std::invalid_argument>([&] { solu.backward(invalid, valid); },
            "SoLU backward must reject invalid pre-activations");
        require_throws<std::invalid_argument>([&] { solu.backward(valid, invalid); },
            "SoLU backward must reject invalid upstream gradients");
        require_throws<std::invalid_argument>([&] { solu.jvp(invalid, valid); },
            "SoLU JVP must reject invalid pre-activations");
        require_throws<std::invalid_argument>([&] { solu.jvp(valid, invalid); },
            "SoLU JVP must reject invalid pre-activation tangents");
        require_throws<std::invalid_argument>([&] {
            solu.backward_jvp(invalid, valid, valid, valid);
        }, "SoLU backward JVP must reject invalid pre-activations");
        require_throws<std::invalid_argument>([&] {
            solu.backward_jvp(valid, invalid, valid, valid);
        }, "SoLU backward JVP must reject invalid pre-activation tangents");
        require_throws<std::invalid_argument>([&] {
            solu.backward_jvp(valid, valid, invalid, valid);
        }, "SoLU backward JVP must reject invalid upstream gradients");
        require_throws<std::invalid_argument>([&] {
            solu.backward_jvp(valid, valid, valid, invalid);
        }, "SoLU backward JVP must reject invalid upstream-gradient tangents");
    }
    require_throws<std::invalid_argument>([&] { solu.backward({}, {}); },
        "SoLU backward must reject empty vectors even when their sizes match");
    require_throws<std::invalid_argument>([&] { solu.jvp({}, {}); },
        "SoLU JVP must reject empty vectors even when their sizes match");
    require_throws<std::invalid_argument>([&] { solu.backward_jvp({}, {}, {}, {}); },
        "SoLU backward JVP must reject empty vectors even when their sizes match");

    const double maximum = std::numeric_limits<double>::max();
    const Values extreme{ maximum, -maximum };
    require_throws<std::overflow_error>([&] { solu.backward({ 2.0, 2.0 }, extreme); },
        "SoLU backward must reject non-finite results");
    require_throws<std::overflow_error>([&] { solu.jvp({ 2.0, 2.0 }, extreme); },
        "SoLU JVP must reject non-finite results");
    require_throws<std::overflow_error>([&] {
        solu.backward_jvp({ 2.0, 2.0 }, { 0.0, 0.0 }, { 0.0, 0.0 }, extreme);
    }, "SoLU backward JVP must reject non-finite results");
}
}

int main()
{
    try {
        MLP network = make_zero_network({ 1, 1 });
        network.layer_activations = { Activations::Sigmoid };
        network.layers[0].weights[0] = 0.7;
        network.layers[0].biases[0] = -0.2;
        const Dataset batch{ { { 0.4 }, { 0.8 } } };
        const ObjectiveFunctions objective = make_mean_squared_error_objective();
        const ForwardCache cache = forward_pass(network, batch.front().input);
        const NetworkGradients gradients = backward(
            network,
            cache,
            batch.front().target,
            objective
        );

        constexpr double finite_difference_step = 1e-6;
        const double original = network.layers[0].weights[0];
        network.layers[0].weights[0] = original + finite_difference_step;
        const double plus = batch_loss(network, batch, objective);
        network.layers[0].weights[0] = original - finite_difference_step;
        const double minus = batch_loss(network, batch, objective);
        network.layers[0].weights[0] = original;

        const double numerical = (plus - minus) / (2.0 * finite_difference_step);
        require_near(
            gradients.layers[0].weights[0],
            numerical,
            1e-7,
            "MSE must pull the gradient through the configured output activation"
        );

        require_near(
            Activations::GELU.forward({ 0.0 })[0],
            0.0,
            1e-15,
            "GELU(0) must equal zero"
        );
        require_near(
            Activations::GELU.backward({ 0.0 }, { 1.0 })[0],
            0.5,
            1e-12,
            "GELU derivative at zero must equal one half"
        );

        test_solu_forward_and_backward();
        test_solu_validation();
        std::cout << "[PASS] per-layer activations, SoLU, and output pullback\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "[FAIL] " << exception.what() << '\n';
        return 1;
    }
}
