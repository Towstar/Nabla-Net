#pragma once

#include <nablanet/gradient_transforms.hpp>

namespace nablanet::detail {

void validate_clipping(const GradientClipping& clipping, std::optional<std::size_t> layer_count = {});
double gradient_norm(const Values& gradient, bool clipped);
double scaled_gradient_norm(const NetworkGradients& gradient);

} // namespace nablanet::detail
