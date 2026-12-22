#pragma once

#include "mlp.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace nablanet {

struct ClipLimits {
    std::optional<double> max_value{};
    std::optional<double> max_norm{};
    bool enabled() const noexcept { return max_value.has_value() || max_norm.has_value(); }
};

enum class ParameterKind { Weights, Biases };

struct ParameterBlock {
    std::size_t layer;
    ParameterKind kind;
};

struct GradientClipGroup {
    std::vector<ParameterBlock> blocks;
    ClipLimits limits;
};

struct GradientClipping {
    ClipLimits global{};
    std::vector<GradientClipGroup> groups{};
    bool enabled() const noexcept { return global.enabled() || !groups.empty(); }
};

/// Applies global value, disjoint group value and L2 limits, then global L2.
/// A zero limit zeros the selected coordinates. Invalid input leaves them intact.
void clip_gradients(NetworkGradients& gradient, const GradientClipping& clipping);

enum class DirectionConvention { Subtract, Add };

/// Keeps strictly descending coordinates and scales them by N / (active + epsilon).
/// Subtract denotes a gradient-like direction in p -= rate * direction.
void apply_cautious_mask(NetworkGradients& direction, const NetworkGradients& gradient,
                        double epsilon = 1.0,
                        DirectionConvention convention = DirectionConvention::Subtract);

} // namespace nablanet
