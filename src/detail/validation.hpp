#pragma once

#include <nablanet/mlp.hpp>

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace nablanet::detail {

// The caller has already validated the reference network.
void validate_forward_cache(const MLP& network, const ForwardCache& cache);

inline void require_size(std::size_t actual, std::size_t expected, std::string_view field) {
    if (actual != expected) {
        throw std::invalid_argument(std::string(field) + " expected size " +
            std::to_string(expected) + ", got " + std::to_string(actual) + ".");
    }
}

inline void require_nonempty(std::size_t size, std::string_view field) {
    if (size == 0) {
        throw std::invalid_argument(std::string(field) + " must not be empty.");
    }
}

template<class Error = std::invalid_argument>
inline void require_finite(double value, std::string_view field) {
    if (!std::isfinite(value)) {
        throw Error(std::string(field) + " must be finite.");
    }
}

template<class Error = std::invalid_argument>
inline void require_finite(std::span<const double> values, std::string_view field) {
    for (double value : values) {
        require_finite<Error>(value, field);
    }
}

template<class Error = std::invalid_argument>
inline void require_vector(std::span<const double> values, std::size_t size, std::string_view field) {
    require_size(values.size(), size, field);
    require_finite<Error>(values, field);
}

inline bool is_positive_finite(double value) noexcept {
    return std::isfinite(value) && value > 0.0;
}

inline void require_positive(double value, std::string_view field) {
    if (!is_positive_finite(value)) {
        throw std::invalid_argument(std::string(field) + " must be positive and finite.");
    }
}

inline void require_positive_count(std::size_t value, std::string_view field) {
    if (value == 0) {
        throw std::invalid_argument(std::string(field) + " must be positive.");
    }
}

inline void require_nonnegative(double value, std::string_view field) {
    if (!std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument(std::string(field) + " must be non-negative and finite.");
    }
}

inline void require_open_unit_interval(double value, std::string_view field) {
    if (!(value > 0.0 && value < 1.0)) {
        throw std::invalid_argument(std::string(field) + " must be in (0, 1).");
    }
}

inline void require_closed_unit_interval(double value, std::string_view field) {
    if (!(value >= 0.0 && value <= 1.0)) {
        throw std::invalid_argument(std::string(field) + " must be in [0, 1].");
    }
}

// Both MLP and NetworkGradients store a weight vector and a bias vector per layer.
template<class Reference>
void require_gradient_shape(const NetworkGradients& gradient, const Reference& reference) {
    require_size(gradient.layers.size(), reference.layers.size(), "Gradient layers");
    for (std::size_t i = 0; i < gradient.layers.size(); ++i) {
        require_size(gradient.layers[i].weights.size(), reference.layers[i].weights.size(), "Gradient weights");
        require_size(gradient.layers[i].biases.size(), reference.layers[i].biases.size(), "Gradient biases");
    }
}

inline void require_finite(const NetworkGradients& gradient) {
    for (const auto& layer : gradient.layers) {
        require_finite(layer.weights, "Gradient weights");
        require_finite(layer.biases, "Gradient biases");
    }
}

} // namespace nablanet::detail
