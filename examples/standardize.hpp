#pragma once

#include <nablanet/nablanet.hpp>

#include <cmath>

namespace examples {

// Fit each column on the training rows only. Constant columns map to zero.
struct Standardizer {
    nablanet::Values mean, scale;

    Standardizer(const nablanet::Dataset& training, nablanet::Values nablanet::Sample::* member)
        : mean((training.at(0).*member).size()), scale(mean.size()) {
        double n = 0;
        for (const auto& row : training) {
            ++n;
            const auto& values = row.*member;
            for (std::size_t j = 0; j < mean.size(); ++j) {
                const double delta = values[j]-mean[j];
                mean[j] += delta/n;
                scale[j] += delta*(values[j]-mean[j]);
            }
        }
        for (double& s : scale) s = s > 0 ? std::sqrt(s/n) : 1;
    }

    void transform(nablanet::Values& x) const {
        for (std::size_t j = 0; j < mean.size(); ++j) x[j] = (x[j]-mean[j])/scale[j];
    }

    double original(double standardized, std::size_t column = 0) const {
        return standardized*scale.at(column)+mean.at(column);
    }
};

} // namespace examples
