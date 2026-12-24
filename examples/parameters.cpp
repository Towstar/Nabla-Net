#include <nablanet/nablanet.hpp>
#include <iostream>

int main() {
    using namespace nablanet;
    auto network = make_mlp({784, 128, 64, 10}, 42);
    auto parameters = parameters_of(network);
    for (const auto& p : parameters) {
        std::cout << p.name() << " [";
        for (std::size_t i = 0; i < p.rank(); ++i)
            std::cout << (i ? ", " : "") << p.dimension(i);
        std::cout << "] at " << p.offset() << ", " << p.size() << " elements\n";
    }
    const auto original = parameters.flatten();
    parameters["layers.0.weights"](12, 5) = 0.25;
    parameters.unflatten(original);

    Values buffer(parameters.total_count());
    ParameterDirection direction = parameters.bind(buffer);
    direction["layers.2.biases"](0) = 1;
    return parameters.flatten() == original ? 0 : 1;
}
