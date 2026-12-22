#pragma once

#include "parameters.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace nablanet {

enum class ValueClipMode { Clamp, Rescale };

struct ClipLimits {
    // max_value alone implies [-max_value, max_value]. Explicit bounds must
    // contain zero. A lone min_value leaves the upper end unbounded.
    std::optional<double> max_value{};
    std::optional<double> max_norm{}; // L2, always rescaled.
    std::optional<double> min_value{};
    ValueClipMode value_mode{ValueClipMode::Clamp};
    bool enabled() const noexcept { return max_value || min_value || max_norm; }
};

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
/// Rescale uses the largest common multiplier in [0,1] satisfying the bounds.
/// With symmetric bounds this is infinity-norm clipping. Invalid input leaves gradients intact.
void clip_gradients(NetworkGradients& gradient, const GradientClipping& clipping);

/// Clip all blocks together, without flattening.
void clip_gradients(const ParameterGradients& gradient, const ClipLimits& limits);

enum class DirectionConvention { Subtract, Add };

/// Keeps strictly descending coordinates and scales them by N / (active + epsilon).
/// Subtract denotes a gradient-like direction in p -= rate * direction.
void apply_cautious_mask(NetworkGradients& direction, const NetworkGradients& gradient,
                        double epsilon = 1.0,
                        DirectionConvention convention = DirectionConvention::Subtract);


void apply_cautious_mask(const ParameterDirection& direction, const ConstParameters& gradient,
                        double epsilon = 1.0,
                        DirectionConvention convention = DirectionConvention::Subtract);

void apply_cautious_mask(const ParameterDirection& direction, const ParameterGradients& gradient,
                        double epsilon = 1.0,
                        DirectionConvention convention = DirectionConvention::Subtract);

} // namespace nablanet
