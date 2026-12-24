#include <nablanet/nablanet.hpp>
#include "require_near.hpp"

#include <limits>
#include <numeric>
#include <type_traits>

using namespace nablanet;
using test_support::require_near;

namespace {
void check(bool condition) {
    if (!condition) throw std::runtime_error("Parameter view check failed.");
}

template<class Error = std::invalid_argument>
void reject(auto action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected parameter validation failure.");
}

void test_relocation() {
    Values v{1, 2};
    Parameters tracked(ParameterLayout({{"v", {2}}}), v);
    auto block = tracked[0];
    v = Values{3, 4};
    block[0] += 1;
    check(v[0] == 4 && tracked.flatten() == v);
    v.resize(1);
    reject([&] { tracked.unflatten(Values{5, 6}); });
    reject([&] { block[0]; });
    auto owned = Parameters::own(ParameterLayout({{"scalar", {}}}), {4})[0];
    check(owned() == 4);
    auto net = make_zero_network({2, 1});
    auto weights = parameters_of(net)[0];
    auto gradient = make_zero_gradients_like(net);
    auto biases = parameters_of(net, gradient)[1];
    net = make_zero_network({2, 1});
    gradient = make_zero_gradients_like(net);
    weights[0] = 7;
    biases[0] = 2;
    check(net.layers[0].weights[0] == 7 && gradient.layers[0].biases[0] == 2);
    net = make_zero_network({1, 2});
    reject([&] { weights[0]; });
}

void test_layout() {
    ParameterLayout layout({{"tensor", {2, 3, 4}}, {"scale", {}, ParameterKind::Other, false}});
    Values values(25);
    Parameters p(layout, values);
    check(p.size() == 2 && p.total_count() == 25 && p.trainable_count() == 24 && p.frozen_count() == 1);
    check(p[0].rank() == 3 && p[0].dimension(1) == 3 && !p["scale"].trainable());
    p["tensor"](1, 1, 2) = 4;
    p["scale"]() = -3;
    check(values[18] == 4 && values[24] == -3);
    p.unflatten(values);
    check(p.flatten() == values);
    reject([&] { p[0](1, 1); });
    reject<std::out_of_range>([&] { p[0](1, 3, 0); });
    reject<std::out_of_range>([&] { p[1][1]; });
    reject([&] { p["unknown"]; });
    reject([&] { p.unflatten(Values(24)); });
    reject([&] { p.flatten_into(std::span(values).first(2)); });
    auto bad = values;
    bad.front() = 1;
    bad.back() = std::numeric_limits<double>::quiet_NaN();
    reject([&] { p.unflatten(bad); });
    check(values.front() == 0 && values.back() == -3);
    reject([] { ParameterLayout({}); });
    reject([] { ParameterLayout({{" ", {1}}}); });
    reject([] { ParameterLayout({{"x", {}}, {"x", {3}}}); });
    reject([] { ParameterLayout({{"x", {2, 0}}}); });
    const auto max = std::numeric_limits<std::size_t>::max();
    reject<std::overflow_error>([&] { ParameterLayout({{"x", {max, 2}}}); });
    reject<std::overflow_error>([&] { ParameterLayout({{"x", {max}}, {"y", {}}}); });
    reject([&] { Parameters invalid(layout, std::span(values).first(24)); });
    reject([&] { Parameters invalid(layout, {std::span(values).first(24), std::span(values).first(1)}); });
    reject([&] { layout.require_compatible(ParameterLayout({{"tensor", {24}}, {"scale", {}}})); });
    reject([&] { layout.require_compatible(ParameterLayout({{"other", {2, 3, 4}}, {"scale", {}}})); });
}

void test_mlp() {
    auto model = make_mlp({3, 2, 1}, 42);
    auto p = parameters_of(model);
    auto w = parameters_of(model)["layers.0.weights"];
    check(w.shape() == ParameterShape{2, 3} && p[1].shape() == ParameterShape{2});
    check(p[1].offset() == 6 && p[2].offset() == 8 && p[3].offset() == 10);
    check(p[2].name() == "layers.1.weights" && p[3].kind() == ParameterKind::Biases);
    check(p.total_count() == parameter_count(model));
    const auto original = p.flatten();
    Values ordered(original.size());
    std::iota(ordered.begin(), ordered.end(), 1.0);
    p.unflatten(ordered);
    check(model.layers[0].weight(1, 2) == 6 && model.layers[1].biases[0] == 11);
    const auto read_only = parameters_of(std::as_const(model));
    static_assert(std::is_same_v<decltype(read_only[0](0, 0)), const double&>);
    w(1, 2) = -4;
    check(read_only[0](1, 2) == -4);
    require_near(parameter_norm(read_only, make_lp_norm(2)), network_norm(model, make_lp_norm(2)), 0, "MLP norm");
    p.unflatten(original);
    check(read_only.flatten() == original);

    auto g = make_zero_gradients_like(model);
    auto gradient = parameters_of(model, g);
    gradient.unflatten(ordered);
    auto reference = g;
    clip_gradients(reference, {{.max_value = 5, .max_norm = 2}, {}});
    clip_gradients(gradient, {.max_value = 5, .max_norm = 2});
    check(gradient.flatten() == parameters_of(model, reference).flatten());
    auto direction = ordered;
    direction[1] *= -1;
    ParameterTangent tangent = p.bind(direction);
    const auto clipped = gradient.flatten();
    apply_cautious_mask(tangent, p.bind(clipped));
    check(direction[1] == 0 && direction[2] == 3);
    g.layers[0].weights.pop_back();
    reject([&] { parameters_of(model, g); });
    model.layers[0].biases.clear();
    reject([&] { parameters_of(model); });
}
} // namespace

int main() {
    test_relocation();
    test_layout();
    test_mlp();
}
