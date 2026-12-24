#include <nablanet/nablanet.hpp>
#include "require_near.hpp"

#include <cmath>
#include <iostream>
#include <limits>

using namespace nablanet;
using test_support::require_near;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error = std::invalid_argument>
void reject(auto action) {
    try { action(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected group validation failure.");
}

DifferentiableObjective bowl() {
    return {
        [](const Values& p) {
            double loss = 0;
            for (double x : p) loss += x*x/2;
            return loss;
        },
        [](const Values& p) { return p; },
        [](const Values&, const Values& v) { return v; }
    };
}

OptimizationProblem pair_problem(Values& point, DifferentiableObjective objective = bowl()) {
    return make_problem(Parameters(ParameterLayout({{"x", {}, ParameterKind::Weights},
                                                   {"y", {}, ParameterKind::Biases}}), point),
                        std::move(objective));
}

void selections() {
    auto model = make_mlp({784, 128, 64, 10}, 42);
    const Dataset data{{Values(784), Values(10)}};
    auto training = make_problem(model, data, make_objective_config(make_mean_squared_error_objective()));
    auto& p = training.parameters();
    reject([&] { p.freeze({"layers.0.weights", "missing"}); });
    reject([&] { p.freeze({"layers.0.weights", "layers.0.weights"}); });
    check(p.frozen_count() == 0, "Partial freeze");
    training.add_group_if("features", [](const ParameterInfo& b) { return b.layer && *b.layer < 2; });
    training.freeze_group("features");
    check(p.total_count() == 109386 && p.trainable_count() == 650 && p.frozen_count() == 108736, "MLP counts");
    auto full = training.full_batch();
    training.unfreeze_group("features");
    check(!full.parameters().frozen_count(), "Full batch must share trainability");
    reject([&] { training.add_group("features", {"layers.2.weights"}); });
    reject([&] { training.add_group("overlap", ParameterKind::Biases); });
    reject([&] { training.add_group("default", {"layers.2.weights"}); });
    reject([&] { training.add_group("missing", {"bad"}); });
    reject([&] { training.add_group("empty", {}); });
    reject([&] { training.add_group("repeated", {"layers.2.weights", "layers.2.weights"}); });
    reject([&] { training.freeze_group("unknown"); });
    check(training.groups().size() == 1, "Invalid groups changed selection");
}

void invalid_settings() {
    Values p{1, 2};
    auto problem = pair_problem(p);
    auto& g = problem.add_group("g", {"x"});
    g.momentum = 0.5;
    for (auto spec : {make_sgd(), make_adam(), make_lbfgs(), make_newton_cg()})
        reject([&] { minimize(problem, spec); });
    g.momentum = 0;
    reject([&] { minimize(problem, make_sgd({.momentum_mode = MomentumMode::Nesterov})); });
    g.momentum.reset();
    g.weight_decay = 0;
    reject([&] { minimize(problem, make_adam()); });
    g.weight_decay_schedule = [](std::size_t) { return 0.01; };
    reject([&] { minimize(problem, make_adamw()); });
    g.weight_decay.reset();
    g.weight_decay_schedule = {};
    g.learning_rate = 0.1;
    reject([&] { minimize(problem, make_lbfgs()); });
    reject([&] { minimize(problem, make_newton_cg()); });
    g.learning_rate_schedule = [](std::size_t) { return 0.01; };
    reject([&] { minimize(problem, make_adagrad()); });
    g.learning_rate_schedule = {};
    g.learning_rate = -1;
    reject([&] { minimize(problem, make_sgd()); });
    g.learning_rate.reset();
    g.clipping.max_norm = -1;
    reject([&] { minimize(problem, make_sgd()); });
    check(p == Values{1, 2}, "Invalid settings updated parameters");
}

struct Counted {
    double base;
    std::vector<std::size_t> calls{};
    double operator()(std::size_t i) {
        calls.push_back(i);
        return base * (i + 1);
    }
};

void momentum_and_schedules() {
    Values p{1, 1, 1};
    auto problem = make_problem(Parameters(ParameterLayout({{"a", {}}, {"b", {}}, {"c", {}}}), p), bowl());
    auto& a = problem.add_group("fast", {"a"});
    a.learning_rate_schedule = Counted{0.2};
    a.momentum_schedule = Counted{0.25};
    problem.add_group("slow", {"b"});
    SGDOptions options;
    options.momentum_mode = MomentumMode::Classical;
    options.learning_rate_schedule = Counted{0.1};
    options.momentum_schedule = Counted{0.125};
    auto live = make_sgd(options).make();
    live->initialize(problem);
    const auto* fast = live->schedule("fast", schedules::learning_rate);
    const auto* slow = live->schedule("slow", schedules::learning_rate);
    const auto* mf = live->schedule("fast", schedules::momentum);
    check(slow == live->schedule(schedules::learning_rate) && fast && fast != slow && mf &&
          live->schedule("default", schedules::momentum) == live->schedule(schedules::momentum),
          "Inherited schedule identity");
    check(fast->target<Counted>()->calls.empty() && live->properties().groups().empty(), "Eager observation");
    check(live->group_configuration("fast").indices()[0] == 0, "Group configuration");
    reject([&] { (void)live->schedule("unknown", schedules::momentum); });
    live->advance(problem);
    const auto snapshot = live->properties();
    const auto next = live->advance(problem);
    require_near(p[0], 0.8 - 0.4*(0.8+0.5), 1e-14, "Fast momentum");
    require_near(p[1], 0.9 - 0.2*(0.9+0.25), 1e-14, "Slow momentum");
    require_near(p[2], p[1], 0, "Unassigned parameter inherits");
    const auto& state = live->properties();
    check(!next.effective_step_size && !state.current_step_size && !state.current_momentum &&
          !state.last_schedule_value(schedules::learning_rate) && state.completed_steps == 2,
          "Heterogeneous scalar observations");
    check(state.group("fast").current_step_size == 0.4 && state.group("fast").current_momentum == 0.5 &&
          snapshot.group("fast").current_momentum == 0.25 &&
          *state.group("slow").last_schedule_value(schedules::learning_rate) == 0.2,
          "Accepted group observations");
    for (const auto* fn : {fast, slow, mf, live->schedule(schedules::momentum)})
        check(fn->target<Counted>()->calls == std::vector<std::size_t>{0, 1}, "Schedule called twice");
    check(a.learning_rate_schedule.target<Counted>()->calls.empty(), "Configuration mutated by query");
}

void decay_and_clipping() {
    Values point{2, 3};
    auto constant = bowl();
    constant.gradient = [](const Values&) { return Values{0, 0}; };
    auto problem = pair_problem(point, constant);
    auto& weights = problem.add_group("weights", ParameterKind::Weights);
    weights.weight_decay_schedule = Counted{0.25};
    weights.learning_rate = 0.1;
    auto& biases = problem.add_group("biases", ParameterKind::Biases);
    biases.learning_rate = 0.2;
    biases.weight_decay = 0.0;
    AdamWOptions options;
    options.learning_rate_schedule = [](std::size_t) -> double { throw std::logic_error("Unused rate"); };
    options.weight_decay_schedule = [](std::size_t) -> double { throw std::logic_error("Unused decay"); };
    auto live = make_adamw(options).make();
    const auto report = minimize(problem, *live, {.max_iterations = 2});
    require_near(point[0], 2*0.975*0.95, 1e-14, "Scheduled weight decay");
    check(point[1] == 3 && !report.step_sizes.back() && !report.optimizer_properties.current_weight_decay &&
          live->properties().group("biases").current_weight_decay == 0.0 &&
          !live->schedule("biases", schedules::weight_decay) && !live->schedule("weights", schedules::learning_rate) &&
          live->schedule("weights", schedules::weight_decay)->target<Counted>()->calls.size() == 2,
          "Explicit zero and inactive schedules");
    biases.weight_decay = 0.5;
    minimize(problem, *live, {.max_iterations = 1});
    require_near(point[1], 2.7, 1e-14, "Explicit bias decay overrides inherited exemption");

    Values x{12, -3, 8, 1e100};
    auto clipped = make_problem(Parameters(ParameterLayout({{"a", {2}}, {"b", {}}, {"fixed", {}}}), x), bowl());
    clipped.parameters().freeze("fixed");
    clipped.add_group("a", {"a"}).clipping.max_norm = 5;
    auto sgd = make_sgd({.learning_rate_schedule = [](std::size_t) { return 1.0; }});
    OptimizationConfig config;
    config.max_iterations = 1;
    config.gradient_clipping = {.max_value = 6, .max_norm = 4};
    const auto r = minimize(clipped, sgd, config);
    const double group = 5/std::sqrt(45.0), global = 4/std::sqrt(61.0);
    require_near(x[0], 12 - 6*group*global, 1e-13, "Global value then group norm");
    require_near(x[2], 8 - 6*global, 1e-13, "Global norm last");
    require_near(r.final_gradient_norm, std::sqrt(217.0), 1e-13, "Raw projected norm");
    check(x[3] == 1e100, "Frozen block in clipping");
}

void freeze_and_resume() {
    for (const auto& spec : {make_momentum_sgd(), make_sgd({.momentum_mode = MomentumMode::Nesterov}),
                             make_adagrad(), make_rmsprop(), make_adam(), make_adamw()}) {
        Values point{3, 2}, control = point;
        auto problem = pair_problem(point);
        auto reference = pair_problem(control);
        auto live = spec.make();
        live->initialize(problem);
        live->advance(problem);
        const double held = point[0];
        problem.parameters().freeze("x");
        for (int i = 0; i < 3; ++i) live->advance(problem);
        check(point[0] == held && point[1] < 2, "Frozen adaptive or momentum parameter moved");
        problem.parameters().unfreeze("x");
        live->advance(problem);
        minimize(reference, spec, {.max_iterations = 2});
        require_near(point[0], control[0], 0, "Paused moments and bias correction");
    }
    Values p{2, 50};
    auto problem = pair_problem(p);
    problem.add_group("hold", {"y"}).learning_rate_schedule = [](std::size_t) -> double {
        throw std::logic_error("Frozen group ran a schedule");
    };
    problem.freeze_group("hold");
    auto live = with_cautious(make_sgd()).make();
    live->initialize(problem);
    live->advance(problem);
    require_near(p[0], 1.99, 1e-14, "Cautious numerator includes only trainable coordinates");
    check(!live->properties().group("hold").current_step_size, "Frozen group reported a step");
    problem.parameters().freeze("x");
    check(!live->advance(problem).updated && live->properties().completed_steps == 1, "All frozen manual step");
    auto r = minimize(problem, make_sgd());
    check(!r.steps && r.stop_reason == TrainingStopReason::GradientTolerance && !r.final_gradient_norm,
          "All frozen stopping");
}

void constrained_curvature() {
    for (const auto& spec : {make_newton_cg(), make_lbfgs()}) {
        Values p{3, -1};
        DifferentiableObjective coupled{
            [](const Values& x) {
                check(x[0] == 3, "Line search changed a frozen coordinate");
                return x[0]*x[0] + x[0]*x[1] + x[1]*x[1];
            },
            [](const Values& x) { return Values{2*x[0]+x[1], x[0]+2*x[1]}; },
            [](const Values&, const Values& v) {
                check(v[0] == 0, "Unprojected HVP input");
                return Values{2*v[0]+v[1], v[0]+2*v[1]};
            }
        };
        auto problem = pair_problem(p, coupled);
        problem.parameters().freeze("x");
        problem.add_group("free", {"y"}).clipping.max_norm = 1;
        check(problem.hessian_vector_product(p, {99, 1}) == Values{0, 2}, "Projected Hessian");
        const auto report = minimize(problem, spec, {.max_iterations = 10, .gradient_tolerance = 1e-9});
        require_near(p[1], -1.5, 1e-9, "Constrained minimum");
        check(p[0] == 3 && report.stop_reason == TrainingStopReason::GradientTolerance &&
              report.optimizer_properties.group("free").current_step_size ==
                  report.optimizer_properties.current_step_size, "Constrained Wolfe stopping");
    }
}

void mlp_proximal() {
    auto model = make_zero_network({2, 1});
    model.layer_activations = {Activations::Linear};
    model.layers[0].weights = {2, 3};
    model.layers[0].biases = {1};
    auto loss = make_objective_config(make_mean_squared_error_objective(), make_l2_regularization(0.5, true));
    loss.regularizers.push_back(make_l1_regularization(0.5, true, L1Method::Proximal));
    const Dataset data{{{0, 0}, {1}}};
    auto problem = make_problem(model, data, loss);
    problem.add_group("weights", ParameterKind::Weights).learning_rate = 0.1;
    problem.add_group("bias", ParameterKind::Biases).learning_rate = 0.2;
    auto report = train(problem, make_sgd());
    require_near(model.layers[0].weights[0], 1.75, 1e-14, "Weight rate and prox");
    require_near(model.layers[0].biases[0], 0.7, 1e-14, "Bias rate and prox");
    require_near(report.final_loss, objective_loss(model, data, loss), 0, "Grouped proximal loss");
    problem.freeze_group("weights");
    const auto weights = model.layers[0].weights;
    auto live = with_cautious(make_adamw()).make();
    train(problem, *live, {.max_epochs = 4});
    check(weights == model.layers[0].weights, "Frozen under regularization, decay and prox");
    problem.group("bias").clipping.max_norm = 1;
    TrainingConfig config;
    config.gradient_clipping.groups.push_back({{{0, ParameterKind::Biases}}, {.max_value = 1}});
    reject([&] { train(problem, *live, config); });
}

void changing_subspace() {
    // Before freezing, a secant pair couples x and y. After freezing,
    // the next direction must be the restricted steepest descent.
    Values p{2, -1};
    auto coupled = bowl();
    coupled.value = [](const Values& a) { return a[0]*a[0] + a[0]*a[1] + 2*a[1]*a[1]; };
    coupled.gradient = [](const Values& a) { return Values{2*a[0]+a[1], a[0]+4*a[1]}; };
    auto problem = pair_problem(p, coupled);
    problem.add_group("x", {"x"});
    LBFGSOptions options;
    options.line_search.maximum_step = 0.25;
    auto optimizer = make_lbfgs(options).make();
    optimizer->initialize(problem);
    check(optimizer->advance(problem).updated, "Initial coupled step");
    problem.freeze_group("x");
    const auto before = p;
    const auto gradient = problem.gradient(p);
    const auto result = optimizer->advance(problem);
    check(result.updated && p[0] == before[0], "Changed active set");
    require_near(p[1], before[1] - 0.25*gradient[1], 1e-14, "LBFGS restart after freeze");
    check(!optimizer->properties().group("x").current_step_size, "Stale frozen step");
    problem.unfreeze_group("x");
    const auto previous = p;
    const auto derivative = problem.gradient(p);
    const auto resumed = optimizer->advance(problem);
    check(resumed.updated && optimizer->properties().completed_steps == 3, "Unfreeze preserves global index");
    for (std::size_t i = 0; i < p.size(); ++i)
        require_near(p[i], previous[i] - *resumed.effective_step_size*derivative[i], 1e-14, "Restart after thaw");

    // The live coefficient is zero for an exempt bias. No active weight
    // needs the configured global decay while weights are frozen.
    problem.freeze_group("x");
    AdamWOptions adam;
    adam.weight_decay_schedule = [](std::size_t) -> double { throw std::logic_error("Inactive decay"); };
    const auto report = minimize(problem, make_adamw(adam), {.max_iterations = 1});
    check(report.optimizer_properties.group("default").current_weight_decay == 0, "Bias exemption");
}

void projected_mlp_and_capabilities() {
    auto model = make_zero_network({1, 1});
    model.layer_activations = {Activations::Linear};
    const Dataset data{{{1}, {2}}, {{2}, {4}}, {{3}, {6}}};
    auto loss = make_objective_config(make_mean_squared_error_objective(), make_l2_regularization(0.25, true));
    for (const auto& spec : {make_newton_cg(), make_lbfgs()}) {
        model.layers[0].weights[0] = 0;
        model.layers[0].biases[0] = 0.5;
        auto problem = make_problem(model, data, loss);
        problem.parameters().freeze("layers.0.biases");
        // Optimum of mean((x*w+0.5-2*x)^2) + 0.25*(w*w+0.25).
        const auto report = train(problem, spec, {.max_epochs = 20, .gradient_tolerance = 1e-8});
        require_near(model.layers[0].weights[0], (28.0/3 - 1)/(14.0/3 + 0.25), 1e-8, "MLP constrained weight");
        check(model.layers[0].biases[0] == 0.5 && report.steps > 0, "MLP constrained bias");
    }
    model.layer_activations[0].jvp = {};
    auto first_order = make_problem(model, data, loss);
    auto full = first_order.full_batch();
    check(!full.capabilities().curvature_products, "Missing activation JVP");
    reject([&] { train(first_order, make_newton_cg(), {.gradient_tolerance = 1e9}); });

    Values p{1, 2};
    auto objective = bowl();
    objective.proximal_update = [](Values& v, double) { v[0] += v[1]; };
    auto nonseparable = pair_problem(p, objective);
    nonseparable.parameters().freeze("y");
    reject([&] { minimize(nonseparable, make_sgd()); });
    nonseparable.parameters().unfreeze("y");
    nonseparable.add_group("fast", {"x"}).learning_rate = 0.2;
    reject([&] { minimize(nonseparable, make_sgd()); });
    check(p == Values{1, 2}, "Coupled proximal operator was incorrectly restricted");
}

void metric_proximal() {
    int calls = 0;
    // Solve prox of (x-y)^2/2. A coordinate with zero step stays fixed.
    auto joint = [&](Values& v, std::span<const double> rates) {
        ++calls;
        const double delta = (v[0]-v[1])/(1+rates[0]+rates[1]);
        v[0] -= rates[0]*delta;
        v[1] += rates[1]*delta;
    };
    auto objective = bowl();
    objective.metric_proximal_update = joint;
    auto p = make_problem(Parameters::own(ParameterLayout({{"x", {}}, {"y", {}}}), {1, 2}), objective);
    p.add_group("x", {"x"}).learning_rate = 0.2;
    p.add_group("y", {"y"}).learning_rate = 0.1;
    minimize(p, make_sgd(), {.max_iterations = 1});
    check(calls == 1, "Expected one joint proximal solve");
    require_near(p.parameters()["x"](), 0.8+0.2/1.3, 1e-14, "Joint proximal x");
    require_near(p.parameters()["y"](), 1.8-0.1/1.3, 1e-14, "Joint proximal y");

    auto model = make_zero_network({1, 1});
    model.layers[0].biases[0] = 2;
    auto term = make_l1_regularization(1.0, true);
    term.proximal = true;
    term.proximal_update = {};
    term.separable_proximal = false;
    term.add_gradient = {};
    term.value = [](const MLP& m) {
        const double d = m.layers[0].weights[0]-m.layers[0].biases[0];
        return d*d/2;
    };
    term.metric_proximal_update = joint;
    const Dataset data{{{0}, {2}}};
    auto training = make_problem(model, data, make_objective_config(make_mean_squared_error_objective(), term));
    training.parameters().freeze("layers.0.biases");
    training.add_group("w", ParameterKind::Weights).learning_rate = 0.25;
    train(training, make_sgd());
    check(calls == 2 && model.layers[0].biases[0] == 2, "Fixed joint coordinate");
    require_near(model.layers[0].weights[0], 0.4, 1e-14, "Constrained proximal update");
    auto owned = make_problem(Values{4}, bowl());
    minimize(owned, make_sgd(), {.max_iterations = 1});
    check(owned.parameters()[0][0] < 4, "Transferred vector lifetime");
}

void original_mlp_hooks() {
    struct Original final : Optimizer {
        const char* name() const noexcept override { return "Original"; }
        void reset(const MLP&) override {}
        TrainingStepResult step(OptimizerContext& ctx) override {
            apply_gradient(ctx.network, ctx.current_gradient, 0.1);
            ctx.network.layers[0].biases = Values{99}; // Simulate unmasked state or decay.
            TrainingStepResult result;
            result.updated = true;
            result.effective_step_size = 0.1;
            return result;
        }
    };
    auto model = make_zero_network({1, 1});
    model.layer_activations = {Activations::Linear};
    const Dataset data{{{1}, {2}}};
    auto training = make_problem(model, data, make_objective_config(make_mean_squared_error_objective()));
    training.parameters().freeze("layers.0.biases");
    auto& group = training.add_group("w", ParameterKind::Weights);
    group.learning_rate_schedule = [](std::size_t i) { return 0.25/(i+1); };
    group.clipping.max_norm = 1;
    auto full = training.full_batch();
    model.layers[0].weights = Values{0};
    Original optimizer;
    optimizer.initialize(full);
    optimizer.advance(full);
    const auto report = train(training, optimizer, {.max_epochs = 2});
    require_near(model.layers[0].weights[0], 0.625, 1e-14, "Legacy clipping and scheduled displacement");
    check(model.layers[0].biases[0] == 0 && report.steps == 2 &&
        report.optimizer_properties.group("w").current_step_size == 0.125, "Legacy group observations");
    require_near(report.final_loss, 1.375*1.375, 1e-14, "Projected legacy loss");
    auto spec = make_custom_optimizer("Original", OptimizerRequirement::MiniBatchCompatible,
        [] { return std::make_unique<Original>(); });
    train(training, spec);
    require_near(model.layers[0].weights[0], 0.875, 1e-14, "Legacy spec");
    auto flat = make_problem(Values{1}, bowl());
    reject([&] { optimizer.initialize(flat); });
}

void atomic_failure() {
    bool bad_rate = false, bad_loss = false, bad_prox = false;
    Values p{1, 2}, reference = p;
    auto objective = bowl();
    objective.value = [&](const Values& trial) {
        if (bad_loss && trial != p) throw std::domain_error("Rejected loss");
        return bowl().value(trial);
    };
    objective.proximal_update = [&](Values& trial, double rate) {
        trial[0] -= rate;
        if (bad_prox && rate == 0.2) throw std::domain_error("Rejected proximal update");
    };
    objective.separable_proximal = true;
    auto problem = pair_problem(p, objective);
    auto control = pair_problem(reference, objective);
    for (auto* target : {&problem, &control}) {
        target->add_group("first", {"x"}).learning_rate_schedule = Counted{0.01};
        target->add_group("last", {"y"}).learning_rate_schedule =
            [&](std::size_t) { return bad_rate ? -1.0 : 0.2; };
    }
    auto optimizer = make_adamw().make();
    optimizer->initialize(problem);
    optimizer->advance(problem);
    const auto accepted = p;
    const auto unchanged = [&] {
        check(p == accepted && optimizer->properties().completed_steps == 1 &&
              optimizer->properties().group("first").current_step_size == 0.01, "Partial group commit");
    };
    bad_rate = true;
    reject([&] { optimizer->advance(problem); });
    unchanged();
    bad_rate = false;
    bad_loss = true;
    reject<std::domain_error>([&] { optimizer->advance(problem); });
    unchanged();
    bad_loss = false;
    bad_prox = true;
    reject<std::domain_error>([&] { optimizer->advance(problem); });
    unchanged();
    bad_prox = false;
    optimizer->advance(problem);
    minimize(control, make_adamw(), {.max_iterations = 2});
    check(p == reference && optimizer->properties().completed_steps == 2, "Failed trial mutated optimizer buffers");
    check(optimizer->schedule("first", schedules::learning_rate)->target<Counted>()->calls ==
          std::vector<std::size_t>{0, 1, 1, 1, 1}, "Retry schedule indices");
}
} // namespace

int main() {
    try {
        selections();
        invalid_settings();
        momentum_and_schedules();
        decay_and_clipping();
        freeze_and_resume();
        constrained_curvature();
        mlp_proximal();
        changing_subspace();
        projected_mlp_and_capabilities();
        metric_proximal();
        original_mlp_hooks();
        atomic_failure();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
