#include <nablanet/nablanet.hpp>

int main()
{
    const auto power = nablanet::load_power_plant();
    const auto letters = nablanet::load_letter_recognition();
    const auto heat = nablanet::load_heat_equation();
    nablanet::GenerationOptions generation;
    generation.sampling = nablanet::TimeSampling{2, 0, 3};
    generation.observation_noise = nablanet::Noise::custom(
        [n = 0](nablanet::NoiseRng&) mutable { return 0.25 * ++n; });
    const auto decay = nablanet::generate_equation(nablanet::DecayParameters{}, generation);
    if (power.samples.size() != 9568 || letters.samples.size() != 20000 ||
        heat.reference.size() != 10201 || decay.observations[1].target[0] != decay.clean_targets[1][0] + 0.5)
        return 1;

    const nablanet::MLP network = nablanet::make_zero_network({ 1, 1 });
    const nablanet::ObjectiveFunctions objective =
        nablanet::make_exponential_objective();

    nablanet::Values point{2.0};
    auto report = nablanet::minimize(point, {
        [](const auto& x) { return x[0]*x[0]; },
        [](const auto& x) { return nablanet::Values{2*x[0]}; }
    }, nablanet::make_sgd(), {.max_iterations = 1});
    if (report.steps != 1 || point[0] >= 2) return 1;
    nablanet::Parameters p(nablanet::ParameterLayout({{"x", {}}}), point);
    p.freeze("x");
    if (p.frozen_count() != 1) return 1;
    auto model = nablanet::make_zero_network({1, 1});
    const nablanet::Dataset rows{{{1}, {1}}};
    auto problem = nablanet::make_problem(model, rows,
        nablanet::make_objective_config(nablanet::make_mean_squared_error_objective()));
    nablanet::TrainingConfig config;
    bool observed = false;
    config.on_epoch_end = [&](const nablanet::EpochReport& e) { observed = e.epoch == 1; };
    nablanet::train(problem, nablanet::make_sgd(), config);
    auto scores = nablanet::evaluate(problem, rows, nablanet::Metrics::Regression);
    if (!observed || scores.get(nablanet::Metrics::MSE) != scores.loss.value()) return 1;
    return nablanet::parameters_of(network).total_count() == 2 && objective.sample_loss ? 0 : 1;
}
