#pragma once

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace test_support {

inline void require_near(double actual, double expected, double tolerance, std::string_view message) {
    // A check for error > tolerance alone silently accepts NaN.
    if (std::isfinite(actual) && std::isfinite(expected) && std::abs(actual - expected) <= tolerance)
        return;

    std::ostringstream details;
    details << std::setprecision(std::numeric_limits<double>::max_digits10)
            << message << " (actual=" << actual << ", expected=" << expected
            << ", tolerance=" << tolerance << ")";
    throw std::runtime_error(details.str());
}

} // namespace test_support
