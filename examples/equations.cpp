#include <nablanet/nablanet.hpp>

#include <iostream>
#include <random>

using namespace nablanet;

int main() {
    GenerationOptions options;
    options.noise_seed = 123;
    // The multiplier scales a Student-t draw. It does not specify its standard deviation.
    options.observation_noise = Noise::custom(
        [d = std::student_t_distribution<double>{5}](NoiseRng& rng) mutable { return 0.02*d(rng); });
    for (auto kind : {EquationKind::BurgersTravelingWave1D, EquationKind::ExponentialDecayODE,
                      EquationKind::UnderdampedOscillatorODE}) {
        const auto data = generate_equation(kind, options);
        std::cout << data.solution_family << " first clean/observed " << data.clean_targets[0][0]
                  << " / " << data.observations[0].target[0] << '\n';
    }

    options.sampling = TrajectorySampling{4, 21};
    options.observation_noise = Noise::builtin(NoiseKind::Gaussian, 0.02);
    auto ou = generate_equation(OUParameters{.process_sigma = 0.3}, options);
    for (const auto& path : ou.trajectories) {
        // Split by path.id before constructing training and test transitions.
        const double h = ou.time_grid[1]-ou.time_grid[0];
        Sample transition{{path.latent[0], h}, {path.latent[1]}};
        std::cout << "OU path " << path.id << " from (" << transition.input[0] << ", " << h
                  << ") to " << transition.target[0] << ", measured " << path.observed[1] << '\n';
    }

    auto gbm = generate_equation(EquationKind::GeometricBrownianMotionSDE, options);
    std::cout << "GBM latent endpoint " << gbm.trajectories.front().latent.back() << '\n';
}
