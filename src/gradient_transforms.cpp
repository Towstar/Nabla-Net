#include "detail/gradient_transforms.hpp"
#include "detail/validation.hpp"
#include "detail/problem.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>

namespace nablanet {
namespace {

using Blocks = std::vector<std::span<double>>;

void check_limits(const ClipLimits& limits) {
    if (limits.max_value) detail::require_nonnegative(*limits.max_value, "Clipping value limit");
    if (limits.min_value && (!std::isfinite(*limits.min_value) || *limits.min_value > 0))
        throw std::invalid_argument("Clipping minimum must be finite and nonpositive.");
    if (limits.value_mode != ValueClipMode::Clamp && limits.value_mode != ValueClipMode::Rescale)
        throw std::invalid_argument("Unknown value clipping mode.");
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

void clip_value(const Blocks& blocks, const ClipLimits& limits) {
    if (!limits.min_value && !limits.max_value) return;
    const double upper = limits.max_value.value_or(std::numeric_limits<double>::max());
    const double lower = limits.min_value.value_or(-upper);
    if (limits.value_mode == ValueClipMode::Clamp) {
        for (auto block : blocks)
            for (double& value : block)
                value = std::clamp(value, lower, upper);
        return;
    }

    // Compare ratios as mantissa/exponent pairs. A cap divided by an
    // extreme coordinate can underflow even when the scaled result fits.
    double fraction = 0.5;
    int exponent = 1;
    const auto constrain = [&](double magnitude, double bound) {
        if (magnitude <= bound) return;
        int bound_exp, magnitude_exp, ratio_exp;
        const double ratio = std::frexp(bound, &bound_exp) / std::frexp(magnitude, &magnitude_exp);
        const double mantissa = std::frexp(ratio, &ratio_exp);
        const int power = bound_exp - magnitude_exp + ratio_exp;
        if (bound == 0 || power < exponent || (power == exponent && mantissa < fraction)) {
            fraction = mantissa;
            exponent = power;
        }
    };
    double positive = 0, negative = 0;
    for (auto block : blocks) {
        for (double value : block) {
            positive = std::max(positive, value);
            negative = std::max(negative, -value);
        }
    }
    constrain(positive, upper);
    if (fraction != 0) constrain(negative, -lower);
    if (exponent == 1 && fraction != 0) return;
    const double factor = std::ldexp(fraction, exponent);
    for (auto block : blocks)
        for (double& value : block) {
            const double scaled = std::isnormal(factor) ? value * factor : std::ldexp(value * fraction, exponent);
            value = std::clamp(scaled, lower, upper);
        }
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

double detail::gradient_norm(const Values& gradient, bool clipped) {
    if (clipped) {
        ScaledSquares squares;
        squares.add(gradient);
        return squares.scale * std::sqrt(squares.sum);
    }
    double sum = 0.0;
    for (double g : gradient) sum += g * g;
    detail::require_finite<std::overflow_error>(sum, "Gradient L2 norm");
    return std::sqrt(sum);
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
    clip_value(all, clipping.global);
    for (std::size_t i = 0; i < groups.size(); ++i) {
        clip_value(groups[i], clipping.groups[i].limits);
        clip_norm(groups[i], clipping.groups[i].limits.max_norm);
    }
    clip_norm(all, clipping.global.max_norm);
}

void detail::clip_groups(const ParameterGradients& gradient, std::span<const ParameterGroup> groups,
                         const ClipLimits& global) {
    check_limits(global);
    Blocks all;
    all.reserve(gradient.size());
    for (const auto& block : gradient) {
        require_finite(block.values(), "Gradient");
        if (block.trainable()) all.push_back(block.values());
    }
    std::vector<Blocks> selected(groups.size());
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto& group = groups[i];
        if (!group.clipping.enabled()) continue;
        check_limits(group.clipping);
        for (auto index : group.indices())
            if (gradient[index].trainable()) selected[i].push_back(gradient[index].values());
    }
    clip_value(all, global);
    for (std::size_t i = 0; i < groups.size(); ++i) {
        clip_value(selected[i], groups[i].clipping);
        clip_norm(selected[i], groups[i].clipping.max_norm);
    }
    clip_norm(all, global.max_norm);
}

void clip_gradients(const ParameterGradients& gradient, const ClipLimits& limits) {
    detail::clip_groups(gradient, {}, limits);
}

namespace {
template<class Visit>
void mask_coordinates(const Visit& visit, double epsilon, DirectionConvention convention) {
    detail::require_positive(epsilon, "Cautious epsilon");
    if (convention != DirectionConvention::Add && convention != DirectionConvention::Subtract)
        throw std::invalid_argument("Unknown cautious direction convention.");
    std::size_t total = 0, active = 0;
    double largest_active = 0.0;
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

} // namespace

void apply_cautious_mask(NetworkGradients& direction, const NetworkGradients& gradient,
                        double epsilon, DirectionConvention convention) {
    detail::require_gradient_shape(direction, gradient);
    detail::require_finite(direction);
    detail::require_finite(gradient);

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
    mask_coordinates(visit, epsilon, convention);
}

namespace {
template<class T>
void mask_blocks(const ParameterDirection& direction, const BasicParameters<T>& gradient,
                 double epsilon, DirectionConvention convention) {
    direction.layout().require_compatible(gradient.layout());
    for (std::size_t b = 0; b < direction.size(); ++b) {
        if (direction[b].trainable() != gradient[b].trainable())
            throw std::invalid_argument("Cautious masking requires the same trainable coordinates.");
        detail::require_finite(direction[b].values(), "Direction");
        detail::require_finite(gradient[b].values(), "Gradient");
    }
    const auto visit = [&](const auto& coordinate) {
        for (std::size_t b = 0; b < direction.size(); ++b) {
            if (!direction[b].trainable()) continue;
            auto d = direction[b].values();
            auto g = gradient[b].values();
            for (std::size_t i = 0; i < d.size(); ++i)
                coordinate(d[i], agrees(d[i], g[i], convention));
        }
    };
    mask_coordinates(visit, epsilon, convention);
    for (const auto& block : direction)
        if (!block.trainable()) std::fill(block.values().begin(), block.values().end(), 0.0);
}

} // namespace

void apply_cautious_mask(const ParameterDirection& direction, const ConstParameters& gradient,
                         double epsilon, DirectionConvention convention) {
    mask_blocks(direction, gradient, epsilon, convention);
}

void apply_cautious_mask(const ParameterDirection& direction, const ParameterGradients& gradient,
                         double epsilon, DirectionConvention convention) {
    mask_blocks(direction, gradient, epsilon, convention);
}

} // namespace nablanet
