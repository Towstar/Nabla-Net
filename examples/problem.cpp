#include <nablanet/nablanet.hpp>

#include <iostream>

int main() {
    using namespace nablanet;
    DifferentiableObjective rosenbrock;
    rosenbrock.value = [](const Values& p) {
        const double a = 1 - p[0], b = p[1] - p[0] * p[0];
        return a * a + 100 * b * b;
    };
    rosenbrock.gradient = [](const Values& p) {
        const double x = p[0], b = p[1] - x * x;
        return Values{2 * (x - 1) - 400 * x * b, 200 * b};
    };
    rosenbrock.hessian_vector_product = [](const Values& p, const Values& v) {
        const double x = p[0], y = p[1];
        return Values{(1200*x*x - 400*y + 2)*v[0] - 400*x*v[1], -400*x*v[0] + 200*v[1]};
    };

    for (const auto& method : {make_lbfgs(), make_newton_cg()}) {
        Values point{-1.2, 1};
        const auto report = minimize(point, rosenbrock, method, {.gradient_tolerance = 1e-8});
        std::cout << method.name << " reached (" << point[0] << ", " << point[1] << ") in "
                  << report.steps << " steps with loss " << report.final_loss << '\n';
        if (!(report.final_loss < 1e-14)) return 1;
    }
}
