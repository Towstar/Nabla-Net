#pragma once

#include "mlp.hpp"

namespace nablanet {

/// Half-open source row ranges [0, test_begin) and [test_begin, samples.size()).
struct SourceSplit {
    std::size_t test_begin;
};

struct TabularDataset {
    Dataset samples;
    std::vector<std::string> feature_names;
    std::vector<std::string> feature_descriptions;
    std::vector<std::string> target_names;
    std::vector<std::string> class_names;
    std::optional<SourceSplit> source_split;
    std::string source;
    std::string license;
};

/// Raw [AT, V, AP, RH] -> [PE] in the first worksheet's original order.
TabularDataset load_power_plant();

/// Raw 16-feature vectors -> [class ID], with A = 0 and Z = 25.
TabularDataset load_letter_recognition();

/// Expand single class IDs at the training boundary. Validates before conversion.
void one_hot_targets(Dataset& samples, std::size_t classes);

} // namespace nablanet
