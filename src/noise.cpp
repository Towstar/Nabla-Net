#include <nablanet/equations.hpp>
#include "detail/validation.hpp"

#include <cmath>
#include <numbers>
#include <utility>

namespace nablanet {

Noise Noise::builtin(NoiseKind kind, double stddev) {
    detail::require_nonnegative(stddev, "Observation standard deviation");
    Noise noise;
    noise.info_ = {kind, stddev};
    switch (kind) {
    case NoiseKind::None:
        if (stddev != 0) throw std::invalid_argument("None requires zero standard deviation.");
        break;
    case NoiseKind::Gaussian:
        if (stddev > 0) noise.prototype_ = std::normal_distribution<double>(0, stddev);
        break;
    case NoiseKind::Uniform:
        // Draw a unit variate first so 2*sqrt(3)*stddev need not fit.
        if (stddev > 0) noise.prototype_ =
            [stddev, unit = std::uniform_real_distribution<double>(-1, 1)](NoiseRng& rng) mutable {
                return (std::numbers::sqrt3 * unit(rng)) * stddev;
            };
        break;
    case NoiseKind::Laplace:
        if (stddev > 0) noise.prototype_ =
            [stddev, magnitude = std::exponential_distribution<double>(1),
             positive = std::bernoulli_distribution(0.5)](NoiseRng& rng) mutable {
                const double error = (magnitude(rng) / std::numbers::sqrt2) * stddev;
                return positive(rng) ? error : -error;
            };
        break;
    default:
        throw std::invalid_argument("Expected a built-in noise kind. Use Noise::custom for a callable.");
    }
    return noise;
}

Noise Noise::custom(NoiseSampler sampler) {
    if (!sampler) throw std::invalid_argument("Custom observation sampler cannot be empty.");
    Noise noise;
    noise.info_ = {NoiseKind::Custom, std::nullopt};
    noise.prototype_ = std::move(sampler);
    return noise;
}

} // namespace nablanet
