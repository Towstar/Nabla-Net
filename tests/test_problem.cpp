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
    throw std::runtime_error("Expected problem validation failure.");
}

DifferentiableObjective rosenbrock() {
    return {
        [](const Values& p) {
            const double a = 1-p[0], b = p[1]-p[0]*p[0];
            return a*a + 100*b*b;
        },
        [](const Values& p) {
            const double x = p[0], b = p[1]-x*x;
            return Values{2*(x-1)-400*x*b, 200*b};
        },
        [](const Values& p, const Values& v) {
            const double x = p[0];
            return Values{(1200*x*x-400*p[1]+2)*v[0]-400*x*v[1], 200*v[1]-400*x*v[0]};
        }
    };
}

DifferentiableObjective quadratic() {
    return {
        [](const Values& p) { return 0.5*p[0]*p[0] + 2*p[1]*p[1]; },
        [](const Values& p) { return Values{p[0], 4*p[1]}; },
        [](const Values&, const Values& v) { return Values{v[0], 4*v[1]}; }
    };
}

void derivatives_and_solvers() {
    for (auto objective : {quadratic(), rosenbrock()}) {
        Values point{-1.2, 1.0};
        auto problem = make_problem(point, objective);
        const Values v{0.25, -0.8};
        const auto gradient = problem.gradient(point);
        const auto product = problem.hessian_vector_product(point, v);
        constexpr double h = 1e-5;
        auto plus = point, minus = point;
        for (std::size_t i = 0; i < point.size(); ++i) {
            plus[i] += h*v[i];
            minus[i] -= h*v[i];
        }
        require_near((problem.value(plus)-problem.value(minus))/(2*h),
                     gradient[0]*v[0]+gradient[1]*v[1], 1e-7, "Directional derivative");
        for (std::size_t i = 0; i < point.size(); ++i)
            require_near((problem.gradient(plus)[i]-problem.gradient(minus)[i])/(2*h),
                         product[i], 1e-7, "Directional HVP");
    }

    for (const auto& spec : {make_lbfgs(), make_newton_cg()}) {
        Values point{-1.2, 1};
        const auto report = minimize(point, rosenbrock(), spec, {.gradient_tolerance = 1e-8});
        require_near(point[0], 1, 1e-7, "Rosenbrock x");
        require_near(point[1], 1, 1e-7, "Rosenbrock y");
        require_near(report.final_loss, 0, 1e-14, "Rosenbrock minimum");
        check(report.stop_reason == TrainingStopReason::GradientTolerance, "Rosenbrock stopping");
    }

    for (const auto& spec : {make_sgd(), make_momentum_sgd(), make_sgd({.momentum_mode = MomentumMode::Nesterov}),
                             make_adagrad(), make_rmsprop(), make_adam(), make_adamw(), make_cadamw(),
                             make_newton_cg(), make_lbfgs()}) {
        Values point{1, -2};
        auto live = spec.make();
        const auto report = minimize(point, quadratic(), *live, {.max_iterations = 50, .gradient_tolerance = 1e-8});
        check(report.final_loss < report.initial_loss && report.steps == live->properties().completed_steps,
              "Quadratic progress and live counts");
        require_near(report.final_loss, quadratic().value(point), 0, "Reported quadratic loss");
    }
}

void mlp_equivalence() {
    const Dataset data{{{1}, {0}}, {{-2}, {0}}};
    const auto loss = make_objective_config(make_mean_squared_error_objective());
    // The MLP and the independent quadratic below both minimize mean (w*x+b)^2.
    DifferentiableObjective plain{
        [](const Values& p) { return 2.5*p[0]*p[0]-p[0]*p[1]+p[1]*p[1]; },
        [](const Values& p) { return Values{5*p[0]-p[1], 2*p[1]-p[0]}; },
        [](const Values&, const Values& v) { return Values{5*v[0]-v[1], 2*v[1]-v[0]}; }
    };
    for (const auto& spec : {make_sgd(), make_momentum_sgd(), make_adagrad(), make_rmsprop(),
                             make_adam(), make_adamw(), make_cadamw(), make_lbfgs(), make_newton_cg()}) {
        auto model = make_zero_network({1, 1});
        model.layer_activations = {Activations::Linear};
        Values point{1, -2};
        auto training = make_problem(model, data, loss);
        training.parameters().unflatten(point);
        auto reference = make_problem(Parameters(parameter_layout(model), point), plain);
        auto live = spec.make();
        const auto a = train(training, *live, {.max_epochs = 3});
        const auto b = minimize(reference, spec, {.max_iterations = 3});
        require_near(a.final_loss, b.final_loss, 1e-12, "MLP loss equivalence");
        const auto actual = training.parameters().flatten();
        for (std::size_t i = 0; i < 2; ++i) require_near(actual[i], point[i], 1e-10, "MLP iterate");
    }
}

void validate_and_reject() {
    Values point{2, 1};
    std::size_t calls = 0;
    auto invalid = quadratic();
    invalid.value = [&](const Values&) { ++calls; return 1.0; };
    invalid.hessian_vector_product = {};
    reject([&] { minimize(point, invalid, make_newton_cg()); });
    invalid.deterministic = false;
    reject([&] { minimize(point, invalid, make_lbfgs()); });
    invalid.supports_reevaluation = false;
    reject([&] { minimize(point, invalid, make_sgd()); });
    check(calls == 0, "Capability rejection must precede evaluation");
    reject([&] { make_problem(point, {}); });
    invalid = quadratic();
    invalid.gradient = [](const Values&) { return Values{1}; };
    reject([&] { minimize(point, invalid, make_adam()); });
    invalid = quadratic();
    invalid.hessian_vector_product = [](const Values&, const Values&) { return Values{1}; };
    reject([&] { minimize(point, invalid, make_newton_cg()); });
    check(point == Values{2, 1}, "Invalid callback mutated point");

    bool linear = false;
    auto objective = quadratic();
    auto accepted = point;
    objective.value = [&](const Values& p) {
        check(point == accepted, "Line search wrote a trial to accepted storage");
        return linear ? p[0] : quadratic().value(p);
    };
    objective.gradient = [&](const Values& p) {
        return linear ? Values{1, 0} : quadratic().gradient(p);
    };
    auto problem = make_problem(point, objective);
    auto live = make_lbfgs().make();
    live->initialize(problem);
    check(live->advance(problem).updated, "First Wolfe step");
    const auto state = live->properties();
    accepted = point;
    linear = true;
    const auto failure = live->advance(problem);
    check(!failure.updated && point == accepted && !failure.line_search.history.empty() &&
          live->properties().completed_steps == 1 && live->properties().current_step_size == state.current_step_size,
          "Rejected trial committed state");
    linear = false;
    check(live->advance(problem).updated, "Retry after line search");
    Values reference{2, 1};
    minimize(reference, quadratic(), make_lbfgs(), {.max_iterations = 2});
    check(reference == point, "Rejected search changed secant history");
    auto other = make_problem(Parameters(ParameterLayout({{"other", {2}}}), reference), quadratic());
    reject([&] { live->advance(other); });
}

struct ScientificModel {
    Values a{2}, b{1};
    Parameters parameters() {
        return {ParameterLayout({{"a", {}}, {"b", {}}}), {std::span(a), std::span(b)}};
    }
};

struct Custom final : Optimizer {
    Custom() : Optimizer(OptimizerTraits{.objective_reevaluation = ObjectiveReevaluation::PostUpdateLoss}) {}
    const char* name() const noexcept override { return "Custom"; }
    TrainingStepResult step_problem(ProblemContext& context) override {
        auto trial = context.point;
        for (std::size_t i = 0; i < trial.size(); ++i) trial[i] -= 0.25*context.current_gradient[i];
        return context.accept(std::move(trial), 0.25);
    }
};

void custom_problem() {
    ScientificModel model;
    auto problem = make_problem(model, quadratic());
    auto optimizer = make_custom_optimizer("Custom", OptimizerRequirement::MiniBatchCompatible,
                                          [] { return std::make_unique<Custom>(); });
    const auto report = minimize(problem, optimizer, {.max_iterations = 1});
    check(report.steps == 1 && model.a[0] == 1.5 && model.b[0] == 0, "Custom model and optimizer");
    optimizer.traits.requires_matrix_parameters = true;
    reject([&] { minimize(problem, optimizer); });
}
} // namespace

int main() {
    try {
        derivatives_and_solvers();
        mlp_equivalence();
        validate_and_reject();
        custom_problem();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
