#pragma once

#include "mlp.hpp"

#include <numbers>
#include <random>
#include <variant>

namespace nablanet {

enum class EquationKind {
    Heat1D, BurgersTravelingWave1D, ExponentialDecayODE, UnderdampedOscillatorODE,
    OrnsteinUhlenbeckSDE, GeometricBrownianMotionSDE
};

struct HeatParameters {
    double alpha{0.1}, length{1};
    int mode{1};
    double horizon{1};
};

struct BurgersParameters {
    double nu{0.05}, u_left{1}, u_right{0}, center{0}, horizon{1};
};

struct DecayParameters {
    double rate{1}, y0{1}, horizon{5};
};

struct OscillatorParameters {
    double omega0{2 * std::numbers::pi}, zeta{0.1}, x0{1}, v0{0}, horizon{5};
};

struct OUParameters {
    double theta{1}, mu{0}, process_sigma{0.3}, x0{1}, horizon{5};
};

struct GBMParameters {
    double drift{0.05}, process_sigma{0.2}, x0{1}, horizon{1};
};

using EquationParameters = std::variant<HeatParameters, BurgersParameters, DecayParameters,
                                        OscillatorParameters, OUParameters, GBMParameters>;

struct FieldSampling {
    std::int64_t observations{10000}, collocation{10000}, initial{128}, boundary_per_end{128};
    std::int64_t space_points{101}, time_points{101};
};

struct TimeSampling {
    std::int64_t observations{1000}, collocation{1000}, time_points{1001};
};

struct TrajectorySampling {
    std::int64_t paths{64}, time_points{201};
};

using SamplingPlan = std::variant<std::monostate, FieldSampling, TimeSampling, TrajectorySampling>;

enum class NoiseKind { None, Gaussian, Uniform, Laplace, Custom };
using NoiseRng = std::mt19937_64;
using NoiseSampler = std::function<double(NoiseRng&)>;

struct NoiseInfo {
    NoiseKind kind{NoiseKind::None};
    std::optional<double> stddev{0.0}; // Unknown for a custom law.
};

/// Stores an uninvoked prototype. Each generation gets its own mutable copy.
class Noise {
public:
    static Noise none() { return {}; }
    static Noise builtin(NoiseKind kind, double stddev);
    static Noise custom(NoiseSampler sampler);
    NoiseInfo info() const noexcept { return info_; }
    NoiseSampler make_sampler() const { return prototype_; }

private:
    Noise() = default;
    NoiseInfo info_;
    NoiseSampler prototype_;
};

struct GenerationOptions {
    SamplingPlan sampling{};
    Noise observation_noise{Noise::none()};
    std::uint64_t sampling_seed{42}, process_seed{43}, noise_seed{44};
};

struct AnalyticDerivatives {
    Values dt; // One derivative per state component.
    std::optional<double> dx{}, dxx{}; // Scalar fields only.
};

struct Trajectory {
    std::size_t id;
    Values latent, observed; // Scalar states aligned with time_grid, including t = 0.
};

struct EquationDataset {
    EquationKind kind;
    EquationParameters parameters;
    SamplingPlan sampling;
    std::string solution_family;
    std::vector<std::string> coordinate_names, state_names;
    std::uint64_t sampling_seed, process_seed, noise_seed;
    NoiseInfo observation_noise;

    // The deterministic rows belong to a single equation instance.
    Dataset observations;
    std::vector<Values> clean_targets;
    std::vector<AnalyticDerivatives> derivatives;
    Dataset initial, boundary;
    std::vector<Values> collocation;
    Dataset reference;
    std::vector<AnalyticDerivatives> reference_derivatives;

    // SDEs share the ordered grid and retain whole, independent paths.
    Values time_grid;
    std::vector<Trajectory> trajectories;
};

EquationDataset load_heat_equation();
EquationDataset generate_equation(EquationKind kind, const GenerationOptions& options = {});
EquationDataset generate_equation(HeatParameters parameters, const GenerationOptions& options = {});
EquationDataset generate_equation(BurgersParameters parameters, const GenerationOptions& options = {});
EquationDataset generate_equation(DecayParameters parameters, const GenerationOptions& options = {});
EquationDataset generate_equation(OscillatorParameters parameters, const GenerationOptions& options = {});
EquationDataset generate_equation(OUParameters parameters, const GenerationOptions& options = {});
EquationDataset generate_equation(GBMParameters parameters, const GenerationOptions& options = {});

} // namespace nablanet
