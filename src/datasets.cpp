#include "detail/datasets.hpp"

#include <charconv>
#include <cmath>
#include <stdexcept>

namespace nablanet {
namespace {

[[noreturn]] void malformed(std::size_t row, std::string_view reason) {
    throw std::invalid_argument("Dataset row " + std::to_string(row) + ": " + std::string(reason));
}

std::string_view next_line(std::string_view& text, std::size_t row) {
    const auto end = text.find('\n');
    if (end == std::string_view::npos) malformed(row, "missing or truncated row");
    auto line = text.substr(0, end);
    text.remove_prefix(end + 1);
    return line;
}

template<class Number>
Number field(std::string_view& line, std::size_t row, bool last = false) {
    const auto end = line.find(',');
    if ((end == std::string_view::npos) != last) malformed(row, "wrong field count");
    const auto token = line.substr(0, end);
    Number value{};
    const auto finish = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), finish, value);
    if (parsed.ec != std::errc{} || parsed.ptr != finish || !std::isfinite(value))
        malformed(row, "invalid numeric field");
    if (!last) line.remove_prefix(end + 1);
    return value;
}

constexpr auto license = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)";

} // namespace

TabularDataset detail::parse_power_plant(std::string_view data) {
    TabularDataset table;
    table.source = "https://doi.org/10.24432/C5002N";
    table.license = license;
    table.feature_names = {"AT", "V", "AP", "RH"};
    table.feature_descriptions = {"Ambient temperature (degrees C)", "Exhaust vacuum (cm Hg)",
                                  "Ambient pressure (millibar)", "Relative humidity (percent)"};
    table.target_names = {"PE"};
    if (next_line(data, 1) != "AT,V,AP,RH,PE") malformed(1, "unexpected Power Plant header");
    table.samples.reserve(9568);
    for (std::size_t row = 2; row <= 9569; ++row) {
        auto line = next_line(data, row);
        auto& sample = table.samples.emplace_back();
        sample.input.resize(4);
        for (double& x : sample.input) x = field<double>(line, row);
        sample.target = {field<double>(line, row, true)};
    }
    if (!data.empty()) malformed(9570, "extra Power Plant data");
    return table;
}

TabularDataset detail::parse_letter_recognition(std::string_view data) {
    TabularDataset table;
    table.source = "https://doi.org/10.24432/C5ZP40";
    table.license = license;
    table.feature_names = {"x-box", "y-box", "width", "high", "onpix", "x-bar", "y-bar", "x2bar",
                           "y2bar", "xybar", "x2ybr", "xy2br", "x-ege", "xegvy", "y-ege", "yegvx"};
    table.feature_descriptions = {
        "Horizontal box position", "Vertical box position", "Box width", "Box height", "Lit pixels",
        "Mean x of lit pixels", "Mean y of lit pixels", "Mean x variance", "Mean y variance",
        "Mean x-y correlation", "Mean x squared times y", "Mean x times y squared",
        "Mean left-to-right edges", "Horizontal edge correlation with y",
        "Mean bottom-to-top edges", "Vertical edge correlation with x"
    };
    table.target_names = {"lettr"};
    for (char label = 'A'; label <= 'Z'; ++label) table.class_names.emplace_back(1, label);
    table.source_split = SourceSplit{16000};
    table.samples.reserve(20000);
    for (std::size_t row = 1; row <= 20000; ++row) {
        auto line = next_line(data, row);
        if (line.size() < 2 || line[1] != ',' || line[0] < 'A' || line[0] > 'Z')
            malformed(row, "expected one A-Z label first");
        auto& sample = table.samples.emplace_back();
        sample.target = {static_cast<double>(line[0] - 'A')};
        line.remove_prefix(2);
        sample.input.reserve(16);
        for (int j = 0; j < 16; ++j) {
            const auto x = field<int>(line, row, j == 15);
            if (x < 0 || x > 15) malformed(row, "letter feature outside [0,15]");
            sample.input.push_back(x);
        }
    }
    if (!data.empty()) malformed(20001, "extra Letter Recognition data");
    return table;
}

void one_hot_targets(Dataset& samples, std::size_t classes) {
    if (!classes || classes > Values{}.max_size()) throw std::invalid_argument("Invalid class count.");
    for (const auto& sample : samples) {
        const auto& y = sample.target;
        if (y.size() != 1 || !(y[0] >= 0 && y[0] < static_cast<double>(classes)) || y[0] != std::floor(y[0]))
            throw std::invalid_argument("Expected a single integer class ID in range.");
    }
    for (auto& sample : samples) {
        const auto id = static_cast<std::size_t>(sample.target[0]);
        sample.target.assign(classes, 0.0);
        sample.target[id] = 1.0;
    }
}

} // namespace nablanet
