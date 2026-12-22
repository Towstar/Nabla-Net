#include <nablanet/nablanet.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

using namespace nablanet;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double actual, double expected, const char* message) {
    check(std::abs(actual - expected) < 1e-12, message);
}

MLP linear() {
    auto network = make_zero_network({1, 1});
    network.layer_activations = {Activations::Linear};
    return network;
}

const Dataset sample{{{1}, {1}}};
const auto objective = make_objective_config(make_mean_squared_error_objective());

TrainingStepResult step(Optimizer& optimizer, MLP& network, double gradient) {
    NetworkGradients g{{{{gradient}, {gradient}}}};
    OptimizerContext ctx{network, sample, objective, objective_loss(network, sample, objective), std::move(g)};
    return optimizer.step(ctx);
}

struct CountingRate {
    std::vector<std::size_t> indices;
    double operator()(std::size_t index) {
        indices.push_back(index);
        return 0.01 * indices.size();
    }
};

template<class Options>
Options counted() {
    Options options;
    options.learning_rate_schedule = CountingRate{};
    return options;
}

void test_live_learning_rates() {
    for (const auto& spec : {make_sgd(counted<SGDOptions>()), make_momentum_sgd(counted<MomentumSGDOptions>()),
                             make_adagrad(counted<AdaGradOptions>()), make_rmsprop(counted<RMSPropOptions>()),
                             make_adam(counted<AdamOptions>()), make_adamw(counted<AdamWOptions>()),
                             make_cadamw(counted<CAdamWOptions>())}) {
        auto optimizer = with_cautious(spec).make();
        auto network = linear();
        const auto* rate = optimizer->schedule(schedules::learning_rate);
        check(rate && rate->target<CountingRate>(), "Missing live learning-rate target");
        const auto& calls = rate->target<CountingRate>()->indices;
        check(calls.empty() && !optimizer->properties().current_step_size, "Lookup invoked the schedule");
        auto other = spec.make();
        const auto* other_rate = other->schedule(schedules::learning_rate);
        check(other_rate && other_rate != rate, "Independent instances share a callable object");
        check(!optimizer->schedule(schedules::momentum) && !optimizer->schedule(schedules::weight_decay),
              "A fixed coefficient was exposed as a schedule");
        optimizer->reset(network);
        step(*optimizer, network, 1);
        near(*optimizer->properties().current_step_size, 0.01, "First accepted rate");
        near((*rate)(9), 0.02, "Explicit invocation must use the same callable state");
        near(*optimizer->properties().current_step_size, 0.01, "Direct invocation changed accepted rate");
        step(*optimizer, network, 1);
        near(*optimizer->properties().current_step_size, 0.03, "Step used a different callable object");
        optimizer->reset(network);
        check(optimizer->schedule(schedules::learning_rate) == rate && !optimizer->properties().current_step_size,
              "Reset changed live pointer or retained accepted rate");
        step(*optimizer, network, 1);
        check(calls == std::vector<std::size_t>{0, 9, 1, 0}, "Incorrect callback identity or reset index");
        check(other_rate->target<CountingRate>()->indices.empty(), "Another instance's callable was advanced");
    }
    for (const auto& spec : {make_lbfgs(), make_newton_cg()}) {
        auto optimizer = spec.make();
        check(!optimizer->schedule(schedules::learning_rate) && !optimizer->schedule(schedules::momentum) &&
              !optimizer->schedule(schedules::weight_decay), "Wolfe methods exposed a nonexistent schedule");
    }
}

struct TwoValues {
    double first, second;
    std::vector<std::size_t> indices{};
    double operator()(std::size_t index) {
        indices.push_back(index);
        return index == 0 ? first : second;
    }
};

void test_momentum() {
    SGDOptions options;
    options.learning_rate_schedule = [](std::size_t) { return 0.1; };
    options.momentum_schedule = TwoValues{0.2, 0.75};
    auto network = linear();
    auto plain_options = options;
    plain_options.momentum_schedule = [](std::size_t) -> double { throw std::logic_error("Inactive callback ran"); };
    auto plain = make_sgd(plain_options).make();
    plain->reset(network);
    check(!plain->schedule(schedules::momentum), "Inactive momentum exposed a schedule");
    step(*plain, network, 2);
    near(network.layers[0].weights[0], -0.2, "A schedule enabled momentum in plain SGD");

    const auto run = [&](const OptimizerSpec& spec, double first, double second) {
        check(spec.traits.supports_momentum_schedule && !spec.traits.supports_weight_decay_schedule,
              "SGD schedule capabilities");
        auto optimizer = spec.make();
        network = linear();
        optimizer->reset(network);
        const auto* callback = optimizer->schedule(schedules::momentum);
        check(callback && callback->target<TwoValues>(), "Missing momentum callback");
        step(*optimizer, network, 2);
        near(network.layers[0].weights[0], first, "First scheduled momentum step");
        step(*optimizer, network, -1);
        near(network.layers[0].weights[0], second, "Second scheduled momentum step");
        check(callback->target<TwoValues>()->indices == std::vector<std::size_t>{0, 1}, "Momentum evaluated twice");
        check(spec.configuration<SGDOptions>()->momentum_schedule.target<TwoValues>()->indices.empty(),
              "Live callback advanced the configuration snapshot");
    };
    options.momentum_mode = MomentumMode::Classical;
    options.dampening = 0.25;
    run(make_sgd(options), -0.2, -0.275);
    options.momentum_mode = MomentumMode::Nesterov;
    options.dampening = 0;
    run(make_sgd(options), -0.24, -0.1775);
    run(make_momentum_sgd({options.learning_rate_schedule, 0.5, options.momentum_schedule}), -0.2, -0.25);
}

void test_decay() {
    for (bool biases : {false, true}) {
        AdamWOptions options;
        options.learning_rate_schedule = [](std::size_t) { return 0.1; };
        options.weight_decay = 7; // A configured schedule takes precedence.
        options.decay_biases = biases;
        options.weight_decay_schedule = TwoValues{0, 0.5};
        CAdamWOptions legacy;
        legacy.learning_rate_schedule = options.learning_rate_schedule;
        legacy.decay_biases = biases;
        legacy.weight_decay_schedule = options.weight_decay_schedule;
        for (const auto& spec : {make_adamw(options), with_cautious(make_adamw(options)), make_cadamw(legacy)}) {
            check(spec.traits.supports_weight_decay_schedule && !spec.traits.supports_momentum_schedule,
                  "AdamW schedule capabilities");
            auto optimizer = spec.make();
            const auto* decay = optimizer->schedule(schedules::weight_decay);
            check(decay && decay->target<TwoValues>(), "Missing live weight-decay callback");
            auto baseline_options = options;
            baseline_options.weight_decay = 0;
            baseline_options.weight_decay_schedule = {};
            auto reference_spec = make_adamw(baseline_options);
            auto reference = (spec.cautious() ? with_cautious(reference_spec) : reference_spec).make();
            auto network = linear();
            network.layers[0].weights[0] = network.layers[0].biases[0] = 2;
            auto baseline = network;
            optimizer->reset(network);
            reference->reset(baseline);
            for (double g : {1.0, -0.1}) {
                step(*optimizer, network, g);
                step(*reference, baseline, g);
            }
            // On step two cautious variants mask both coordinates, but decay still applies.
            near(network.layers[0].weights[0], 0.95 * baseline.layers[0].weights[0], "Decoupled scheduled decay");
            near(network.layers[0].biases[0], (biases ? 0.95 : 1) * baseline.layers[0].biases[0], "Bias decay policy");
            check(decay->target<TwoValues>()->indices == std::vector<std::size_t>{0, 1}, "Decay evaluated twice");
        }
    }
}

template<class Options, class Factory>
void check_invalid_and_retry(Options options, Factory make, Schedule<double> Options::*member,
                             const std::vector<double>& invalid) {
    std::vector<std::size_t> calls;
    double value = 0.5;
    bool fail = false;
    options.learning_rate_schedule = [](std::size_t i) { return 0.1 * (i + 1); };
    options.*member = [&](std::size_t index) {
        calls.push_back(index);
        if (fail) throw std::domain_error("Schedule failed");
        return value;
    };
    auto optimizer = make(options).make();
    auto network = linear();
    optimizer->reset(network);
    step(*optimizer, network, 2);
    const auto first = network.layers[0];
    const auto check_rejection = [&] {
        check(network.layers[0].weights == first.weights && network.layers[0].biases == first.biases,
              "Invalid coefficient changed parameters");
        check(optimizer->properties().completed_steps == 1 && optimizer->properties().current_step_size == 0.1 &&
              calls.back() == 1, "Invalid coefficient changed accepted state");
    };
    for (double bad : invalid) {
        value = bad;
        try {
            step(*optimizer, network, -1);
            throw std::runtime_error("Invalid scheduled coefficient accepted");
        } catch (const std::invalid_argument&) {}
        check_rejection();
    }
    fail = true;
    try {
        step(*optimizer, network, -1);
        throw std::runtime_error("Schedule exception swallowed");
    } catch (const std::domain_error&) {}
    check_rejection();
    fail = false;
    value = 0.75;
    step(*optimizer, network, -1);
    check(calls.back() == 1 && optimizer->properties().current_step_size == 0.2, "Wrong retry index or rate");
    options.*member = [](std::size_t i) { return i == 0 ? 0.5 : 0.75; };
    auto reference = make(options).make();
    auto expected = linear();
    reference->reset(expected);
    step(*reference, expected, 2);
    step(*reference, expected, -1);
    check(expected.layers[0].weights == network.layers[0].weights && expected.layers[0].biases == network.layers[0].biases,
          "Rejected coefficient changed momentum or moment buffers");
}

using BudgetSignature = std::size_t(std::size_t, double);
inline constexpr ScheduleKey<struct BudgetTag, BudgetSignature> budget{};
inline constexpr ScheduleKey<struct OtherBudgetTag, BudgetSignature> other_budget{};

class CustomOptimizer final : public Optimizer {
    std::function<BudgetSignature> budget_ = [calls = 0u](std::size_t, double loss) mutable {
        return loss > 0 ? ++calls : calls;
    };
    LearningRateSchedule rate_ = [](std::size_t) { return 0.25; };
    void query_schedules(ScheduleQuery& query) const noexcept override {
        query.match(budget, budget_);
        query.match(schedules::learning_rate, rate_);
    }
public:
    const char* name() const noexcept override { return "Custom"; }
    void reset(const MLP&) override {}
    TrainingStepResult step(OptimizerContext& ctx) override {
        const auto i = properties().completed_steps;
        TrainingStepResult result;
        result.effective_step_size = rate_(i) * budget_(i, ctx.current_loss);
        apply_gradient(ctx.network, ctx.current_gradient, *result.effective_step_size);
        result.updated = true;
        return result;
    }
};

void test_custom_keys() {
    const auto spec = make_custom_optimizer("Custom", OptimizerRequirement::MiniBatchCompatible,
        [] { return std::make_unique<CustomOptimizer>(); });
    auto optimizer = spec.make();
    const auto* callback = optimizer->schedule(budget);
    static_assert(std::is_same_v<decltype(callback), const std::function<BudgetSignature>*>);
    check(callback && optimizer->schedule(schedules::learning_rate) && !optimizer->schedule(other_budget) &&
          !optimizer->schedule(ScheduleKey<BudgetTag, std::size_t(std::size_t)>{}), "Custom key or signature mismatch");
    auto network = linear();
    optimizer->reset(network);
    check((*callback)(0, 1.0) == 1, "Custom lookup ran a callback");
    step(*optimizer, network, 1);
    near(*optimizer->properties().current_step_size, 0.5, "Custom step did not use the exposed callback");
}
} // namespace

int main() {
    try {
        test_live_learning_rates();
        test_momentum();
        test_decay();
        const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
        SGDOptions sgd;
        sgd.momentum_mode = MomentumMode::Nesterov;
        check_invalid_and_retry(sgd, make_sgd, &SGDOptions::momentum_schedule, {0, -0.1, 1, inf, nan});
        check_invalid_and_retry(AdamWOptions{}, make_adamw, &AdamWOptions::weight_decay_schedule, {-0.1, inf, nan});
        test_custom_keys();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
