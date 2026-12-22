#include "detail/gradient_transforms.hpp"
#include "detail/validation.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <span>
#include <stdexcept>

namespace nablanet {
namespace {

using Blocks = std::vector<std::span<double>>;

void check_limits(const ClipLimits& limits) {
    if (limits.max_value) detail::require_nonnegative(*limits.max_value, "Clipping value limit");
    if (limits.max_norm) detail::require_nonnegative(*limits.max_norm, "Clipping norm limit");
}

// Represent the sum of squares as scale^2 * sum. Neither squaring a large
// coordinate nor forming a tiny reciprocal is necessary to clip the vector.
struct ScaledSquares {
    double scale{};
    double sum{};

    void add(std::span<const double> values) {
        for (double value : values) {
            const double magnitude = std::abs(value);
            if (magnitude > scale) {
                const double ratio = scale / magnitude;
                sum = 1.0 + sum * ratio * ratio;
                scale = magnitude;
            } else if (magnitude > 0.0) {
                const double ratio = magnitude / scale;
                sum += ratio * ratio;
            }
        }
    }
};

void clip_value(const Blocks& blocks, const std::optional<double>& limit) {
    if (!limit) return;
    for (auto block : blocks)
        for (double& value : block)
            value = std::clamp(value, -*limit, *limit);
}

void clip_norm(const Blocks& blocks, const std::optional<double>& limit) {
    if (!limit) return;
    ScaledSquares squares;
    for (auto block : blocks) squares.add(block);
    if (squares.scale == 0.0) return;
    const double root = std::sqrt(squares.sum);
    const double relative_limit = *limit / squares.scale;
    if (relative_limit >= root) return;
    // Only take the normalized-coordinate path when the common scale might
    // underflow. The ordinary path preserves small coordinates when it can.
    const double factor = relative_limit / root;
    for (auto block : blocks)
        for (double& value : block)
            value = std::isnormal(factor) ? value * factor
                                          : ((value / squares.scale) / root) * *limit;
}

bool agrees(double direction, double gradient, DirectionConvention convention) {
    if (convention == DirectionConvention::Add) direction = -direction;
    return (direction > 0.0 && gradient > 0.0) || (direction < 0.0 && gradient < 0.0);
}

} // namespace

void detail::validate_clipping(const GradientClipping& clipping, std::optional<std::size_t> layer_count) {
    check_limits(clipping.global);
    if (clipping.groups.empty()) return;
    std::set<std::pair<std::size_t, ParameterKind>> used;
    for (const auto& group : clipping.groups) {
        require_nonempty(group.blocks.size(), "Clipping group");
        if (!group.limits.enabled()) throw std::invalid_argument("Clipping group needs a limit.");
        check_limits(group.limits);
        for (auto block : group.blocks) {
            if (layer_count && block.layer >= *layer_count) throw std::invalid_argument("Clipping layer index is out of range.");
            if (block.kind != ParameterKind::Weights && block.kind != ParameterKind::Biases)
                throw std::invalid_argument("Unknown clipping parameter kind.");
            if (!used.emplace(block.layer, block.kind).second)
                throw std::invalid_argument("A parameter block occurs twice in clipping groups.");
        }
    }
}

double detail::scaled_gradient_norm(const NetworkGradients& gradient) {
    ScaledSquares squares;
    for (const auto& layer : gradient.layers) {
        squares.add(layer.weights);
        squares.add(layer.biases);
    }
    return squares.scale * std::sqrt(squares.sum);
}

void clip_gradients(NetworkGradients& gradient, const GradientClipping& clipping) {
    detail::validate_clipping(clipping, gradient.layers.size());
    detail::require_finite(gradient);
    if (!clipping.enabled()) return;

    Blocks all;
    for (auto& layer : gradient.layers) {
        all.emplace_back(layer.weights);
        all.emplace_back(layer.biases);
    }
    std::vector<Blocks> groups(clipping.groups.size());
    for (std::size_t i = 0; i < groups.size(); ++i) {
        for (auto block : clipping.groups[i].blocks) {
            auto& layer = gradient.layers[block.layer];
            groups[i].emplace_back(block.kind == ParameterKind::Weights ? layer.weights : layer.biases);
        }
    }
    clip_value(all, clipping.global.max_value);
    for (std::size_t i = 0; i < groups.size(); ++i) {
        clip_value(groups[i], clipping.groups[i].limits.max_value);
        clip_norm(groups[i], clipping.groups[i].limits.max_norm);
    }
    clip_norm(all, clipping.global.max_norm);
}

void apply_cautious_mask(NetworkGradients& direction, const NetworkGradients& gradient,
                        double epsilon, DirectionConvention convention) {
    detail::require_positive(epsilon, "Cautious epsilon");
    if (convention != DirectionConvention::Add && convention != DirectionConvention::Subtract)
        throw std::invalid_argument("Unknown cautious direction convention.");
    detail::require_gradient_shape(direction, gradient);
    detail::require_finite(direction);
    detail::require_finite(gradient);

    std::size_t total = 0, active = 0;
    double largest_active = 0.0;
    const auto visit = [&](const auto& coordinate) {
        for (std::size_t l = 0; l < direction.layers.size(); ++l) {
            for (auto member : {&LayerGradients::weights, &LayerGradients::biases}) {
                auto& d = direction.layers[l].*member;
                const auto& g = gradient.layers[l].*member;
                for (std::size_t i = 0; i < d.size(); ++i)
                    coordinate(d[i], agrees(d[i], g[i], convention));
            }
        }
    };
    visit([&](double value, bool keep) {
        ++total;
        if (keep) {
            ++active;
            largest_active = std::max(largest_active, std::abs(value));
        }
    });
    const double scale = active ? static_cast<double>(total) / (static_cast<double>(active) + epsilon) : 0.0;
    detail::require_finite<std::overflow_error>(largest_active * scale, "Cautious direction");
    visit([&](double& value, bool keep) { value = keep ? value * scale : 0.0; });
}

} // namespace nablanet
