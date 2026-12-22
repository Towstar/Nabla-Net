#include <nablanet/gradient_transforms.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace nablanet;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double actual, double expected) {
    check(std::abs(actual - expected) <= 1e-13, "Unexpected transformed coordinate");
}

void test_clipping_order() {
    NetworkGradients g{{{{12, -3}, {8}}, {{2}, {7}}}};
    GradientClipping clip;
    clip.global = {.max_value = 6, .max_norm = 4};
    clip.groups.push_back({{{0, ParameterKind::Weights}, {1, ParameterKind::Biases}},
                           {.max_value = 4, .max_norm = 5}});
    clip_gradients(g, clip);
    const double group = 5 / std::sqrt(41.0);
    const double global = 4 / std::sqrt(65.0);
    near(g.layers[0].weights[0], 4 * group * global);
    near(g.layers[0].weights[1], -3 * group * global);
    near(g.layers[0].biases[0], 6 * global);
    near(g.layers[1].weights[0], 2 * global);
    near(g.layers[1].biases[0], 4 * group * global);

    clip.global = {};
    clip.groups.push_back({{{0, ParameterKind::Biases}}, {.max_value = 0}});
    clip_gradients(g, clip);
    near(g.layers[0].biases[0], 0);
    near(g.layers[1].weights[0], 2 * global);
}

void test_value_modes() {
    NetworkGradients original{{{{-4, 8}, {2}}}};
    auto g = original;
    GradientClipping clip;
    clip.global.max_value = 5;
    clip.global.min_value = -2;
    clip_gradients(g, clip);
    check(g.layers[0].weights == Values{-2, 5}, "Asymmetric clamp");
    g = original;
    clip.global.value_mode = ValueClipMode::Rescale;
    clip_gradients(g, clip);
    check(g.layers[0].weights == Values{-2, 4} && g.layers[0].biases[0] == 1, "Negative bound dominates");
    clip_gradients(g, clip);
    check(g.layers[0].weights == Values{-2, 4}, "Never scale up");
    clip.global.min_value.reset();
    clip.global.max_value = 500;
    g = {{{{-1000, 250}, {100}}}};
    clip_gradients(g, clip);
    check(g.layers[0].weights == Values{-500, 125} && g.layers[0].biases[0] == 50, "Infinity norm");
    g = original;
    clip.global = {};
    clip.groups.push_back({{{0, ParameterKind::Weights}},
                           {.max_value = 2, .min_value = -3, .value_mode = ValueClipMode::Rescale}});
    clip_gradients(g, clip);
    check(g.layers[0].weights == Values{-1, 2} && g.layers[0].biases[0] == 2, "Group rescaling");
    clip.groups[0].limits.min_value = 0;
    clip_gradients(g, clip);
    check(g.layers[0].weights == Values{0, 0}, "Zero lower bound with a negative coordinate");
    clip.groups.clear();
    clip.global = {.min_value = -1};
    g = original;
    clip_gradients(g, clip);
    check(g.layers[0].weights == Values{-1, 8}, "Lower bound alone");
    const double big = std::numeric_limits<double>::max();
    g = {{{{-big, big / 2}, {0}}}};
    clip.global = {.max_value = 1e-100, .min_value = -1e-101, .value_mode = ValueClipMode::Rescale};
    clip_gradients(g, clip);
    near(g.layers[0].weights[0] / 1e-101, -1);
    near(g.layers[0].weights[1] / 1e-101, 0.5);
}

void test_extreme_norms() {
    const double big = std::numeric_limits<double>::max();
    NetworkGradients g{{{{big}, {-big}}}};
    GradientClipping clip;
    clip.global.max_norm = 1;
    clip_gradients(g, clip);
    near(g.layers[0].weights[0], std::sqrt(0.5));
    near(g.layers[0].biases[0], -std::sqrt(0.5));
    g.layers[0].weights[0] = big;
    clip.global.max_norm = 1e-100;
    clip_gradients(g, clip);
    near(g.layers[0].weights[0] / 1e-100, 1.0);
    clip.global.max_norm = 0;
    clip_gradients(g, clip);
    check(g.layers[0].weights[0] == 0 && g.layers[0].biases[0] == 0, "Zero norm limit");
    clip_gradients(g, clip);
}

void test_invalid_clipping() {
    NetworkGradients g{{{{8}, {4}}}};
    const auto reject = [&](GradientClipping clip) {
        try {
            clip_gradients(g, clip);
        } catch (const std::invalid_argument&) {
            check(g.layers[0].weights[0] == 8 && g.layers[0].biases[0] == 4, "Partial clip on error");
            return;
        }
        throw std::runtime_error("Invalid clipping accepted");
    };
    for (double limit : {-1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
        reject({{.max_norm = limit}, {}});
        reject({{.min_value = -limit}, {}});
        reject({{}, {{{{0, ParameterKind::Biases}}, {.max_value = limit}}}});
    }
    GradientClipping clip{{.max_value = 1}, {{{{0, ParameterKind::Weights}}, {.max_norm = 1}}}};
    auto invalid = clip;
    invalid.groups.push_back(clip.groups.front());
    reject(invalid);
    invalid = clip;
    invalid.groups[0].blocks.clear();
    reject(invalid);
    invalid.groups[0].blocks.push_back({0, static_cast<ParameterKind>(99)});
    reject(invalid);
    invalid.groups[0].blocks = {{1, ParameterKind::Weights}};
    reject(invalid);
    clip.groups[0].limits = {};
    reject(clip);
}

void test_cautious_mask() {
    NetworkGradients gradient{{{{-1, 3, 0}, {1e-200}}}};
    NetworkGradients d{{{{2, 3, 4}, {1e-200}}}};
    apply_cautious_mask(d, gradient, 2);
    check(d.layers[0].weights == Values{0, 3, 0}, "Strict sign agreement");
    check(d.layers[0].biases[0] == 1e-200, "Tiny agreeing coordinates survive");
    NetworkGradients added{{{{2, -3, 4}, {1e-200}}}};
    apply_cautious_mask(added, gradient, 2, DirectionConvention::Add);
    check(added.layers[0].weights == Values{2, -3, 0} && added.layers[0].biases[0] == 0,
          "Added descent direction convention");

    NetworkGradients huge{{{{std::numeric_limits<double>::max(), 0, 0}, {0}}}};
    try {
        apply_cautious_mask(huge, huge, 0.5);
        throw std::runtime_error("Expected mask scaling overflow");
    } catch (const std::overflow_error&) {
        check(huge.layers[0].weights[0] == std::numeric_limits<double>::max(), "Partial mask on error");
    }
}
} // namespace

int main() {
    try {
        test_clipping_order();
        test_value_modes();
        test_extreme_norms();
        test_invalid_clipping();
        test_cautious_mask();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
