#include <nablanet/nablanet.hpp>
#include "require_near.hpp"

#include <algorithm>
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
void reject(auto fn) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error("Missing generator error.");
}

void fields() {
    const auto heat = load_heat_equation();
    check(heat.kind == EquationKind::Heat1D && heat.observations.size() == 10000 &&
          heat.collocation.size() == 10000 && heat.initial.size() == 128 && heat.boundary.size() == 256 &&
          heat.reference.size() == 10201 && heat.reference_derivatives.size() == 10201, "Heat defaults");
    check(heat.sampling_seed == 42 && heat.process_seed == 43 && heat.noise_seed == 44 &&
          std::get<HeatParameters>(heat.parameters).mode == 1, "Heat metadata");
    for (const auto& c : heat.collocation)
        check(c.size() == 2 && c[0] > 0 && c[0] < 1 && c[1] > 0 && c[1] < 1, "Interior coordinates");
    for (const auto& row : heat.initial)
        require_near(row.target[0], std::sin(std::numbers::pi*row.input[0]), 1e-14, "Initial sine");
    for (const auto& row : heat.boundary)
        check((row.input[0] == 0 || row.input[0] == 1) && row.target[0] == 0, "Dirichlet data");
    const auto k = std::numbers::pi;
    const auto& ref = heat.reference[5050+25];
    const auto& d = heat.reference_derivatives[5050+25];
    const double expected = std::sqrt(0.5)*std::exp(-0.05*k*k);
    require_near(ref.target[0], expected, 1e-14, "Interior heat");
    require_near(*d.dx, k*expected, 1e-14, "Heat dx");
    require_near(*d.dxx, -k*k*expected, 1e-13, "Heat dxx");
    for (const auto& deriv : heat.derivatives)
        require_near(deriv.dt[0], 0.1 * *deriv.dxx, 1e-14, "Heat PDE");
    GenerationOptions options;
    options.sampling = FieldSampling{10, 5, 4, 3, 5, 3};
    const auto scaled = generate_equation(HeatParameters{0.2, 2, 2, 3}, options);
    check(scaled.reference.back().input == Values{2, 3}, "Scaled grid");
    require_near(scaled.reference[6].target[0], std::exp(-0.3*k*k), 1e-14, "Scaled sine mode");

    const BurgersParameters p{0.23, 1.3, -0.2, -0.11, 0.7};
    const auto wave = generate_equation(p, options);
    auto exact = [&](double x, double t) {
        // Equivalent logistic profile, independent of the tanh implementation.
        return -0.2 + 1.5/(1+std::exp(1.5*(x-0.55*t+0.11)/0.46));
    };
    check(wave.initial.size() == 4 && wave.boundary.size() == 6, "Wave conditions");
    for (const auto* rows : {&wave.initial, &wave.boundary, &wave.reference})
        for (const auto& row : *rows)
            require_near(row.target[0], exact(row.input[0], row.input[1]), 1e-14, "Wave constraint");
    for (std::size_t i = 0; i < wave.observations.size(); ++i) {
        const auto& r = wave.observations[i];
        const auto& deriv = wave.derivatives[i];
        const double x = r.input[0], t = r.input[1], h = 1e-4;
        require_near(*deriv.dx, (exact(x+h,t)-exact(x-h,t))/(2*h), 1e-7, "Wave dx");
        require_near(deriv.dt[0], (exact(x,t+h)-exact(x,t-h))/(2*h), 1e-7, "Wave dt");
        require_near(*deriv.dxx, (exact(x+h,t)-2*exact(x,t)+exact(x-h,t))/(h*h), 5e-7, "Wave dxx");
        require_near(deriv.dt[0]+r.target[0]* *deriv.dx, p.nu* *deriv.dxx, 1e-13, "Burgers PDE");
    }
    check(generate_equation(EquationKind::BurgersTravelingWave1D, options).kind ==
          EquationKind::BurgersTravelingWave1D, "Burgers selector");
}

void odes() {
    const auto decay = generate_equation(EquationKind::ExponentialDecayODE);
    check(decay.observations.size() == 1000 && decay.collocation.size() == 1000 &&
          decay.reference.size() == 1001 && decay.boundary.empty() && decay.initial.size() == 1 &&
          decay.initial[0].target == Values{1} && decay.trajectories.empty(), "Decay structure");
    require_near(decay.reference.back().target[0], std::exp(-5.0), 1e-15, "Decay");
    GenerationOptions options;
    options.sampling = TimeSampling{0, 0, 3};
    auto custom = generate_equation(DecayParameters{2, -3, 1}, options);
    check(custom.observations.empty() && custom.collocation.empty(), "Optional rows");
    require_near(custom.reference_derivatives[1].dt[0], 6/std::exp(1.0), 1e-14, "Decay derivative");
    auto osc = generate_equation(OscillatorParameters{5, 0.6, -2, 3, 2}, options);
    check(osc.initial.front().target == Values{-2, 3} && osc.state_names == std::vector<std::string>{"x","v"},
          "Oscillator initial conditions");
    auto position = [](double t) { return std::exp(-3*t)*(-2*std::cos(4*t)-0.75*std::sin(4*t)); };
    const double h = 1e-4;
    const auto& y = osc.reference[1].target;
    const auto& d = osc.reference_derivatives[1];
    require_near(y[0], position(1), 1e-14, "Oscillator x");
    require_near(y[1], (position(1+h)-position(1-h))/(2*h), 1e-7, "Oscillator velocity");
    require_near(d.dt[1], (position(1+h)-2*position(1)+position(1-h))/(h*h), 5e-7, "Acceleration");
    require_near(d.dt[1]+6*y[1]+25*y[0], 0, 1e-14, "Oscillator ODE");
    auto near_critical = generate_equation(OscillatorParameters{1, std::nextafter(1., 0.), 1, 0, 1}, options);
    require_near(near_critical.reference.back().target[0], 2/std::exp(1.0), 1e-14, "Critical limit");
}

struct Moments {
    double sum{}, squares{};
    int n{};
    void add(double x) { sum += x; squares += x*x; ++n; }
    void verify(double mean, double variance, double excess = 0) const {
        // Seven standard errors for sample mean and variance.
        require_near(sum/n, mean, 7*std::sqrt(variance/n), "Mean");
        require_near(squares/n-(sum/n)*(sum/n), variance,
                     7*variance*std::sqrt((excess+2)/n), "Variance");
    }
};

void paths() {
    auto ou = generate_equation(EquationKind::OrnsteinUhlenbeckSDE);
    check(ou.time_grid.size() == 201 && ou.trajectories.size() == 64 && ou.time_grid.front() == 0 &&
          ou.time_grid.back() == 5 && ou.collocation.empty() && ou.derivatives.empty() &&
          ou.trajectories[1].latent != ou.trajectories[0].latent, "Default OU paths");
    GenerationOptions options;
    options.sampling = TrajectorySampling{3, 11};
    auto no_process = generate_equation(OUParameters{2, -1, 0, 3, 1}, options);
    auto growth = generate_equation(GBMParameters{0.4, 0, 2, 1}, options);
    for (std::size_t i = 0; i < 11; ++i) {
        require_near(no_process.trajectories[0].latent[i], -1+4*std::exp(-0.2*i), 2e-14, "OU limit");
        require_near(growth.trajectories[1].latent[i], 2*std::exp(0.04*i), 2e-14, "GBM limit");
    }

    options.sampling = TrajectorySampling{12000, 3};
    const auto mean_reverting = generate_equation(OUParameters{0.8, 2, 0.7, -1, 1}, options);
    const auto gbm = generate_equation(EquationKind::GeometricBrownianMotionSDE, options);
    Moments conditional, second, increments;
    double covariance = 0;
    const double r = std::exp(-0.4), variance = 0.49*(1-r*r)/1.6;
    for (std::size_t i = 0; i < mean_reverting.trajectories.size(); ++i) {
        auto& path = mean_reverting.trajectories[i];
        check(path.id == i && path.latent == path.observed && path.latent[0] == -1, "OU path identity");
        conditional.add(path.latent[1]);
        const double innovation = path.latent[2] - (2+(path.latent[1]-2)*r);
        second.add(innovation);
        covariance += (path.latent[1]-(2-3*r))*innovation;
        auto& x = gbm.trajectories[i].latent;
        increments.add(std::log(x[2]/x[1]));
    }
    conditional.verify(2-3*r, variance);
    second.verify(0, variance);
    require_near(covariance/conditional.n, 0, 7*variance/std::sqrt(conditional.n), "OU innovations");
    increments.verify(0.015, 0.02);

    // Equal user seeds must not reuse the initial measurement draw as the
    // first process innovation. Pick coefficients with unit log increment.
    options.process_seed = options.noise_seed;
    options.observation_noise = Noise::builtin(NoiseKind::Gaussian, 1);
    options.sampling = TrajectorySampling{2, 2};
    auto independent = generate_equation(GBMParameters{0.5, 1, 1, 1}, options);
    const auto& first = independent.trajectories.front();
    check(std::abs(std::log(first.latent[1]) - (first.observed[0]-1)) > 1e-10, "Coincident RNG streams");
    options.observation_noise = Noise::none();
    options.sampling = TrajectorySampling{2, 4};
    auto small = generate_equation(GBMParameters{}, options);
    options.observation_noise = Noise::custom([i = 0](NoiseRng&) mutable { return -2.0 * ++i; });
    auto noisy = generate_equation(GBMParameters{}, options);
    check(small.trajectories[1].latent == noisy.trajectories[1].latent &&
          noisy.trajectories[1].observed[0] == -9 && noisy.trajectories[0].latent[0] == 1,
          "Initial measurement, path traversal or clipping");
    options.noise_seed++;
    options.sampling_seed++;
    check(generate_equation(GBMParameters{}, options).trajectories[1].latent == small.trajectories[1].latent,
          "Process stream interference");
    options.process_seed++;
    check(generate_equation(GBMParameters{}, options).trajectories[1].latent != small.trajectories[1].latent,
          "Ignored process seed");
}

void noise() {
    GenerationOptions opt;
    opt.sampling = TimeSampling{5, 2, 3};
    const auto kind = EquationKind::UnderdampedOscillatorODE;
    const auto clean = generate_equation(kind, opt);
    for (auto law : {NoiseKind::None, NoiseKind::Uniform, NoiseKind::Gaussian, NoiseKind::Laplace}) {
        opt.observation_noise = Noise::builtin(law, 0);
        const auto zero = generate_equation(kind, opt);
        check(zero.observations[2].target == clean.clean_targets[2], "Zero scale changed state");
    }
    opt.observation_noise = Noise::custom([i = 0](NoiseRng&) mutable { return 0.25 * ++i; });
    const auto first = generate_equation(kind, opt);
    const auto again = generate_equation(kind, opt);
    check(!first.observation_noise.stddev && first.observation_noise.kind == NoiseKind::Custom,
          "Unknown custom moments");
    for (std::size_t i = 0; i < 5; ++i) {
        for (std::size_t j = 0; j < 2; ++j)
            require_near(first.observations[i].target[j], clean.clean_targets[i][j]+0.25*(2*i+j+1),
                         1e-14, "One custom draw per component");
        check(first.observations[i].target == again.observations[i].target &&
              first.observations[i].input == clean.observations[i].input &&
              first.derivatives[i].dt == clean.derivatives[i].dt, "Custom state isolation");
    }
    opt.observation_noise = Noise::custom(std::student_t_distribution<double>{5});
    const auto student = generate_equation(kind, opt);
    check(student.observations[3].target == generate_equation(kind, opt).observations[3].target,
          "Distribution cache changed repeat");
    opt.noise_seed++;
    const auto changed = generate_equation(kind, opt);
    check(changed.observations[3].target != student.observations[3].target &&
          changed.clean_targets == clean.clean_targets && changed.collocation == clean.collocation &&
          changed.reference.back().target == clean.reference.back().target &&
          changed.initial.front().target == clean.initial.front().target, "Measurement stream leaked");

    opt.sampling = FieldSampling{2, 2, 2, 2, 3, 3};
    opt.observation_noise = Noise::custom([](NoiseRng&) { return 0.125; });
    auto biased = generate_equation(HeatParameters{}, opt);
    check(biased.observations[0].target[0] == biased.clean_targets[0][0]+0.125 &&
          biased.boundary[0].target[0] == 0, "Fixed error or boundary corruption");
    auto changed_coordinates = opt;
    changed_coordinates.sampling_seed++;
    check(generate_equation(HeatParameters{}, changed_coordinates).collocation != biased.collocation,
          "Ignored coordinate seed");

    opt.sampling = TimeSampling{10000, 0, 2};
    for (auto law : {NoiseKind::Uniform, NoiseKind::Gaussian, NoiseKind::Laplace}) {
        opt.observation_noise = Noise::builtin(law, 0.4);
        const auto dataset = generate_equation(kind, opt);
        Moments errors;
        for (std::size_t i = 0; i < dataset.observations.size(); ++i) {
            for (std::size_t j = 0; j < 2; ++j) {
                const double error = dataset.observations[i].target[j] - dataset.clean_targets[i][j];
                if (law == NoiseKind::Uniform) check(std::abs(error) <= 0.4*std::sqrt(3.), "Uniform bounds");
                errors.add(error);
            }
        }
        errors.verify(0, 0.16, law == NoiseKind::Laplace ? 3 : 0);
    }
}

void errors() {
    const auto inf = std::numeric_limits<double>::infinity();
    reject([] { generate_equation(HeatParameters{.mode = 0}); });
    reject([] { generate_equation(HeatParameters{.length = -1}); });
    reject([] { generate_equation(BurgersParameters{.nu = 0}); });
    reject([] { generate_equation(BurgersParameters{.u_right = 2}); });
    reject([] { generate_equation(DecayParameters{.rate = -1}); });
    reject([] { generate_equation(OscillatorParameters{.zeta = 1}); });
    reject([&] { generate_equation(OUParameters{.mu = inf}); });
    reject([] { generate_equation(OUParameters{.process_sigma = -1}); });
    reject([] { generate_equation(GBMParameters{.x0 = 0}); });
    reject([] { generate_equation(GBMParameters{.horizon = 0}); });
    reject([] { generate_equation(static_cast<EquationKind>(99)); });
    reject([] { Noise::builtin(NoiseKind::None, 1); });
    reject([] { Noise::builtin(NoiseKind::Gaussian, -1); });
    reject([&] { Noise::builtin(NoiseKind::Laplace, inf); });
    reject([] { Noise::builtin(NoiseKind::Custom, 0); });
    reject([] { Noise::builtin(static_cast<NoiseKind>(99), 0); });
    reject([] { Noise::custom({}); });

    GenerationOptions opt;
    opt.sampling = FieldSampling{.observations = -1};
    reject([&] { generate_equation(HeatParameters{}, opt); });
    reject([&] { generate_equation(OUParameters{}, opt); });
    opt.sampling = TimeSampling{.time_points = 1};
    reject([&] { generate_equation(DecayParameters{}, opt); });
    opt.sampling = TrajectorySampling{1, 1};
    reject([&] { generate_equation(OUParameters{}, opt); });
    opt.sampling = TrajectorySampling{10000000000LL, 10000000000LL};
    reject<std::length_error>([&] { generate_equation(GBMParameters{}, opt); });
    opt.sampling = TrajectorySampling{1, 2};
    reject<std::underflow_error>([&] { generate_equation(GBMParameters{-1000, 0}, opt); });
    reject<std::overflow_error>([&] { generate_equation(GBMParameters{1000, 0}, opt); });
    opt.observation_noise = Noise::custom([inf](NoiseRng&) { return inf; });
    reject<std::domain_error>([&] { generate_equation(OUParameters{}, opt); });
    const auto largest = std::numeric_limits<double>::max();
    opt.observation_noise = Noise::custom([largest](NoiseRng&) { return largest; });
    reject<std::domain_error>([&] { generate_equation(GBMParameters{.x0 = largest}, opt); });
    opt.observation_noise = Noise::custom([](NoiseRng&) -> double { throw std::range_error("custom"); });
    reject<std::range_error>([&] { generate_equation(OUParameters{}, opt); });
}
} // namespace

int main() {
    try {
        fields();
        odes();
        paths();
        noise();
        errors();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
