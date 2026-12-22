#include <nablanet/nablanet.hpp>

int main()
{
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
    return nablanet::parameters_of(network).total_count() == 2 && objective.sample_loss ? 0 : 1;
}
