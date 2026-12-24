#include <nablanet/equations.hpp>
#include "detail/validation.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace nablanet {
namespace {

template<class Plan>
Plan sampling_plan(const GenerationOptions& options) {
    if (std::holds_alternative<std::monostate>(options.sampling)) return {};
    if (auto plan = std::get_if<Plan>(&options.sampling)) return *plan;
    throw std::invalid_argument("Sampling plan is incompatible with the selected equation.");
}

std::size_t count(std::int64_t n, const char* field, int minimum = 0) {
    if (n < minimum) throw std::invalid_argument(std::string(field) + " requires at least " +
                                                std::to_string(minimum) + " entries.");
    if (static_cast<std::uint64_t>(n) > std::vector<AnalyticDerivatives>{}.max_size())
        throw std::length_error(std::string(field) + " exceeds storage limits.");
    return static_cast<std::size_t>(n);
}

std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::vector<AnalyticDerivatives>{}.max_size() / b)
        throw std::length_error("Requested equation dimensions overflow storage limits.");
    return a*b;
}

double finite(double result, const char* field) {
    detail::require_finite<std::overflow_error>(result, field);
    return result;
}

double positive_result(double result, const char* field) {
    if (result == 0) throw std::underflow_error(std::string(field) + " underflowed.");
    return finite(result, field);
}

double grid(double lo, double hi, std::size_t i, std::size_t n) {
    return std::lerp(lo, hi, static_cast<double>(i) / static_cast<double>(n-1));
}

void check_grid(double lo, double hi, std::size_t n) {
    if (grid(lo, hi, 1, n) <= lo || grid(lo, hi, n-2, n) >= hi)
        throw std::invalid_argument("Grid spacing cannot be resolved in double precision.");
}

// Distinguish the streams even if a caller chooses the same seed for all
// three. Keep both halves of the caller's 64-bit seed.
enum class Stream : std::uint32_t { Coordinates, Process, Measurement };

NoiseRng engine(std::uint64_t seed, Stream domain) {
    std::seed_seq material{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32),
                           static_cast<std::uint32_t>(domain)};
    return NoiseRng(material);
}

class Measurements {
public:
    explicit Measurements(const GenerationOptions& options)
        : rng_(engine(options.noise_seed, Stream::Measurement)), sample_(options.observation_noise.make_sampler()) {}

    double operator()(double value, std::size_t row, std::size_t component) {
        if (!sample_) return value;
        const double error = sample_(rng_);
        const double observed = value + error;
        if (!std::isfinite(error) || !std::isfinite(observed))
            throw std::domain_error("Non-finite observation error or sum at row " + std::to_string(row) +
                                    ", component " + std::to_string(component) + ".");
        return observed;
    }

private:
    NoiseRng rng_;
    NoiseSampler sample_;
};

EquationDataset dataset(EquationKind kind, EquationParameters parameters, SamplingPlan sampling,
                        const GenerationOptions& options, const char* family,
                        std::vector<std::string> coordinates, std::vector<std::string> states) {
    EquationDataset data{};
    data.kind = kind;
    data.parameters = parameters;
    data.sampling = sampling;
    data.solution_family = family;
    data.coordinate_names = std::move(coordinates);
    data.state_names = std::move(states);
    data.sampling_seed = options.sampling_seed;
    data.process_seed = options.process_seed;
    data.noise_seed = options.noise_seed;
    data.observation_noise = options.observation_noise.info();
    return data;
}

struct Point {
    Values state;
    AnalyticDerivatives derivatives;

    Point(Values values, AnalyticDerivatives partials)
        : state(std::move(values)), derivatives(std::move(partials)) {
        detail::require_finite<std::overflow_error>(state, "Analytical state");
        detail::require_finite<std::overflow_error>(derivatives.dt, "Time derivative");
        if (derivatives.dx) finite(*derivatives.dx, "Space derivative");
        if (derivatives.dxx) finite(*derivatives.dxx, "Second space derivative");
    }
};

// A field uses (x,t), an ODE uses (t). Reference rows run in time-major order.
template<class Plan, class ParametersType, class Solution>
EquationDataset deterministic(EquationKind kind, ParametersType p, const GenerationOptions& options,
                              const char* family, std::vector<std::string> states,
                              double left, double right, Solution solve) {
    constexpr bool field = std::is_same_v<Plan, FieldSampling>;
    detail::require_positive(p.horizon, "Time horizon");
    const auto plan = sampling_plan<Plan>(options);
    const auto n = count(plan.observations, "Observations");
    const auto m = count(plan.collocation, "Collocation");
    const auto nt = count(plan.time_points, "Reference times", 2);
    check_grid(0, p.horizon, nt);
    std::size_t nx = 1, initial = 1, boundary = 0;
    if constexpr (field) {
        nx = count(plan.space_points, "Reference positions", 2);
        initial = count(plan.initial, "Initial constraints", 1);
        boundary = count(plan.boundary_per_end, "Boundary constraints", 1);
        check_grid(left, right, nx);
    }
    const auto size = product(nx, nt);
    product(size, states.size());
    product(n, states.size());
    product(m, field ? 2 : 1);
    product(boundary, 2);

    auto data = dataset(kind, p, plan, options, family, {"t"}, std::move(states));
    if constexpr (field) data.coordinate_names = {"x", "t"};
    data.observations.reserve(n);
    data.clean_targets.reserve(n);
    data.derivatives.reserve(n);
    data.collocation.reserve(m);
    data.initial.reserve(initial);
    data.boundary.reserve(2*boundary);
    data.reference.reserve(size);
    data.reference_derivatives.reserve(size);

    auto rng = engine(options.sampling_seed, Stream::Coordinates);
    Measurements measure(options);
    std::uniform_real_distribution<double> unit;
    auto interior = [&](double lo, double hi) {
        const double a = std::nextafter(lo, hi), b = std::nextafter(hi, lo);
        if (a > b) throw std::invalid_argument("No representable interior coordinate.");
        return std::clamp(std::lerp(lo, hi, unit(rng)), a, b);
    };
    auto coords = []([[maybe_unused]] double x, double t) {
        if constexpr (field) return Values{x, t};
        else return Values{t};
    };
    auto sample = [&]() {
        const double x = field ? interior(left, right) : 0;
        return coords(x, interior(0, p.horizon));
    };
    for (std::size_t i = 0; i < n; ++i) {
        auto input = sample();
        auto point = solve(input.front(), input.back());
        auto observed = point.state;
        for (std::size_t j = 0; j < observed.size(); ++j)
            observed[j] = measure(observed[j], i, j);
        data.observations.push_back({std::move(input), std::move(observed)});
        data.clean_targets.push_back(std::move(point.state));
        data.derivatives.push_back(std::move(point.derivatives));
    }
    for (std::size_t i = 0; i < m; ++i) data.collocation.push_back(sample());
    for (std::size_t i = 0; i < initial; ++i) {
        const double x = field ? interior(left, right) : 0;
        data.initial.push_back({coords(x, 0), solve(x, 0).state});
    }
    if constexpr (field) {
        for (double x : {left, right}) {
            for (std::size_t i = 0; i < boundary; ++i) {
                const double t = interior(0, p.horizon);
                data.boundary.push_back({coords(x, t), solve(x, t).state});
            }
        }
    }
    for (std::size_t i = 0; i < nt; ++i) {
        const double t = grid(0, p.horizon, i, nt);
        for (std::size_t j = 0; j < nx; ++j) {
            const double x = field ? grid(left, right, j, nx) : 0;
            auto point = solve(x, t);
            data.reference.push_back({coords(x, t), std::move(point.state)});
            data.reference_derivatives.push_back(std::move(point.derivatives));
        }
    }
    return data;
}

template<class ParametersType, class Transition>
EquationDataset stochastic(EquationKind kind, ParametersType p, const GenerationOptions& options,
                           const char* family, Transition transition) {
    detail::require_positive(p.horizon, "Time horizon");
    detail::require_nonnegative(p.process_sigma, "Process standard deviation coefficient");
    detail::require_finite(p.x0, "Initial state");
    const auto plan = sampling_plan<TrajectorySampling>(options);
    const auto paths = count(plan.paths, "Paths", 1);
    const auto times = count(plan.time_points, "Trajectory times", 2);
    product(paths, times); // One state component per grid point.
    check_grid(0, p.horizon, times);

    auto data = dataset(kind, p, plan, options, family, {"t"}, {"X"});
    data.initial.push_back({{0}, {p.x0}});
    data.time_grid.reserve(times);
    for (std::size_t i = 0; i < times; ++i) {
        const double t = grid(0, p.horizon, i, times);
        if (i && !(t > data.time_grid.back())) throw std::invalid_argument("Repeated trajectory time.");
        data.time_grid.push_back(t);
    }
    auto rng = engine(options.process_seed, Stream::Process);
    std::normal_distribution<double> innovation;
    Measurements measure(options);
    data.trajectories.reserve(paths);
    for (std::size_t id = 0; id < paths; ++id) {
        auto& path = data.trajectories.emplace_back(Trajectory{id, Values(times), Values(times)});
        double x = p.x0;
        for (std::size_t i = 0; i < times; ++i) {
            if (i) {
                const double h = data.time_grid[i] - data.time_grid[i-1];
                x = finite(transition(x, h, innovation(rng)), "Latent state");
            }
            path.latent[i] = x;
            path.observed[i] = measure(x, id*times+i, 0);
        }
    }
    return data;
}

} // namespace

EquationDataset generate_equation(HeatParameters p, const GenerationOptions& options) {
    detail::require_positive(p.alpha, "Thermal diffusivity");
    detail::require_positive(p.length, "Rod length");
    if (p.mode <= 0) throw std::invalid_argument("Heat mode must be positive.");
    const double k = positive_result(p.mode * std::numbers::pi / p.length, "Wave number");
    const double k2 = positive_result(k*k, "Squared wave number");
    const double rate = positive_result(p.alpha*k2, "Heat decay rate");
    return deterministic<FieldSampling>(EquationKind::Heat1D, p, options, "Heat sine mode", {"u"}, 0, p.length,
        [=](double x, double t) {
            const double amplitude = positive_result(std::exp(-rate*t), "Heat amplitude");
            const double u = x == 0 || x == p.length ? 0 : amplitude*std::sin(k*x);
            return Point{{u}, {{-rate*u}, k*amplitude*std::cos(k*x), -k2*u}};
        });
}

EquationDataset generate_equation(BurgersParameters p, const GenerationOptions& options) {
    detail::require_positive(p.nu, "Viscosity");
    detail::require_finite(p.u_left, "Left state");
    detail::require_finite(p.u_right, "Right state");
    detail::require_finite(p.center, "Wave center");
    if (p.u_left <= p.u_right) throw std::invalid_argument("Burgers requires u_left > u_right.");
    const double half = positive_result((p.u_left-p.u_right)/2, "Half jump");
    const double speed = std::midpoint(p.u_left, p.u_right);
    const double slope = positive_result(half/2/p.nu, "Wave slope");
    return deterministic<FieldSampling>(EquationKind::BurgersTravelingWave1D, p, options,
        "Viscous Burgers traveling wave", {"u"}, -1, 1, [=](double x, double t) {
            const double z = finite(slope*(x-speed*t-p.center), "Wave coordinate");
            const double tanh_z = std::tanh(z);
            // This form of sech^2 avoids cancellation in the tails.
            const double e = std::exp(-2*std::abs(z));
            const double dx = -half*slope*(4*e/((1+e)*(1+e)));
            return Point{{speed-half*tanh_z}, {{-speed*dx}, dx, -2*tanh_z*slope*dx}};
        });
}

EquationDataset generate_equation(DecayParameters p, const GenerationOptions& options) {
    detail::require_positive(p.rate, "Decay rate");
    detail::require_finite(p.y0, "Initial value");
    return deterministic<TimeSampling>(EquationKind::ExponentialDecayODE, p, options,
        "Exponential decay", {"y"}, 0, 0, [=](double, double t) {
            const double y = p.y0 * std::exp(-p.rate*t);
            if (p.y0 != 0 && y == 0) throw std::underflow_error("Decay state underflowed.");
            return Point{{y}, {{-p.rate*y}}};
        });
}

EquationDataset generate_equation(OscillatorParameters p, const GenerationOptions& options) {
    detail::require_positive(p.omega0, "Natural frequency");
    detail::require_finite(p.x0, "Initial position");
    detail::require_finite(p.v0, "Initial velocity");
    if (!(p.zeta >= 0 && p.zeta < 1)) throw std::invalid_argument("Damping ratio must be in [0,1).");
    const double a = p.zeta*p.omega0;
    const double w = positive_result(p.omega0*std::sqrt((1-p.zeta)*(1+p.zeta)), "Damped frequency");
    const double w2 = positive_result(p.omega0*p.omega0, "Squared frequency");
    return deterministic<TimeSampling>(EquationKind::UnderdampedOscillatorODE, p, options,
        "Underdamped harmonic oscillator", {"x", "v"}, 0, 0, [=](double, double t) {
            const double angle = finite(w*t, "Oscillator phase");
            const double sine = angle == 0 ? t : t*(std::sin(angle)/angle);
            const double cosine = std::cos(angle);
            const double envelope = positive_result(std::exp(-a*t), "Oscillator envelope");
            const double x = envelope*(p.x0*cosine + (p.v0+a*p.x0)*sine);
            const double v = envelope*(p.v0*cosine - (a*p.v0+w2*p.x0)*sine);
            return Point{{x, v}, {{v, -2*a*v-w2*x}}};
        });
}

EquationDataset generate_equation(OUParameters p, const GenerationOptions& options) {
    detail::require_positive(p.theta, "Mean reversion rate");
    detail::require_finite(p.mu, "Long-run mean");
    return stochastic(EquationKind::OrnsteinUhlenbeckSDE, p, options, "Exact Ornstein-Uhlenbeck transition",
        [=](double x, double h, double z) {
            const double d = p.theta*h;
            const double mean = d < 0.5 ? std::lerp(x, p.mu, -std::expm1(-d))
                                        : std::lerp(p.mu, x, std::exp(-d));
            if (p.process_sigma == 0) {
                if (x != 0 && p.mu == 0 && mean == 0) throw std::underflow_error("OU state underflowed.");
                return mean;
            }
            double variance_factor = h; // Limit as theta*h tends to zero.
            if (d > 0 && d < 0.5) variance_factor = h*(-std::expm1(-2*d)/(2*d));
            else if (d >= 0.5) variance_factor = -std::expm1(-2*d)*0.5/p.theta;
            const double sd = positive_result(p.process_sigma * std::sqrt(variance_factor), "OU transition scale");
            return mean + sd*z;
        });
}

EquationDataset generate_equation(GBMParameters p, const GenerationOptions& options) {
    detail::require_positive(p.x0, "GBM initial state");
    detail::require_finite(p.drift, "Drift");
    return stochastic(EquationKind::GeometricBrownianMotionSDE, p, options, "Exact geometric Brownian transition",
        [=](double x, double h, double z) {
            const double sd = p.process_sigma*std::sqrt(h);
            if (p.process_sigma != 0) positive_result(sd, "GBM transition scale");
            const double log_ratio = finite(p.drift*h - 0.5*sd*sd + sd*z, "GBM log increment");
            return positive_result(x*std::exp(log_ratio), "GBM state");
        });
}

EquationDataset generate_equation(EquationKind kind, const GenerationOptions& options) {
    switch (kind) {
    case EquationKind::Heat1D: return generate_equation(HeatParameters{}, options);
    case EquationKind::BurgersTravelingWave1D: return generate_equation(BurgersParameters{}, options);
    case EquationKind::ExponentialDecayODE: return generate_equation(DecayParameters{}, options);
    case EquationKind::UnderdampedOscillatorODE: return generate_equation(OscillatorParameters{}, options);
    case EquationKind::OrnsteinUhlenbeckSDE: return generate_equation(OUParameters{}, options);
    case EquationKind::GeometricBrownianMotionSDE: return generate_equation(GBMParameters{}, options);
    }
    throw std::invalid_argument("Unknown equation preset.");
}

EquationDataset load_heat_equation() {
    return generate_equation(EquationKind::Heat1D);
}

} // namespace nablanet
