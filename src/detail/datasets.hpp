#pragma once

#include <nablanet/datasets.hpp>

#include <string_view>

namespace nablanet::detail {

TabularDataset parse_power_plant(std::string_view data);
TabularDataset parse_letter_recognition(std::string_view data);

} // namespace nablanet::detail
