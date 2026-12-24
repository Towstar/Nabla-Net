#include <nablanet/nablanet.hpp>
#include "../src/detail/datasets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <stdexcept>

using namespace nablanet;

namespace {
void check(bool valid, const char* what) {
    if (!valid) throw std::runtime_error(what);
}

void rejects(auto fn, std::string_view reason = {}) {
    try { fn(); }
    catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find(reason) != std::string_view::npos, "Unexpected parse error");
        return;
    }
    throw std::runtime_error("Expected a malformed data error.");
}

void power_plant() {
    auto power = load_power_plant();
    auto& rows = power.samples;
    check(rows.size() == 9568 && !power.source_split && power.feature_names ==
          std::vector<std::string>{"AT","V","AP","RH"} && power.target_names[0] == "PE", "Power schema");
    check(rows.front().input == Values{14.96,41.76,1024.07,73.17} &&
          rows.front().target == Values{463.26}, "Sheet1 row 2");
    check(rows.back().input == Values{21.6,62.52,1017.23,67.87} &&
          rows.back().target == Values{453.28}, "Sheet1 row 9569");
    std::set<Values> distinct;
    double humidity = 0;
    for (const auto& row : rows) {
        check(row.input.size() == 4 && row.target.size() == 1, "Power width");
        auto all = row.input;
        all.push_back(row.target.front());
        for (double x : all) check(std::isfinite(x), "Power finite");
        distinct.insert(all);
        humidity = std::max(humidity, row.input[3]);
    }
    check(distinct.size() == 9527 && humidity == 100.16, "Power duplicates or humidity lost");
    rows.front().input[0] = 0;
    check(load_power_plant().samples.front().input[0] == 14.96, "Shared power storage");
    rejects([] { detail::parse_power_plant("AT,V,AP,RH,PE\n1,2,3,4,NaN\n"); }, "invalid numeric field");
    rejects([] { detail::parse_power_plant("AT,V,AP,RH,PE\n1,2,3,4,5\n"); }, "missing or truncated row");
    for (auto bad : {"AT,V,AP,RH,PE\n1,2,3,4,5x\n",
                     "AT,V,AP,RH,PE\n1,2,3,4\n", "AT,V,AP,RH,PE\n1,2,3,4,5", "bad header\n"})
        rejects([&] { detail::parse_power_plant(bad); });
}

void letters() {
    auto table = load_letter_recognition();
    auto& rows = table.samples;
    check(rows.size() == 20000 && table.source_split->test_begin == 16000 &&
          table.feature_names.size() == 16 && table.feature_descriptions.size() == 16 &&
          table.class_names.size() == 26, "Letter schema");
    check(rows[0].target == Values{19} && rows[0].input == Values{2,8,3,5,1,8,13,0,6,6,10,8,0,8,0,8},
          "Source first row");
    check(rows[15999].target == Values{2} && rows[16000].target == Values{20} &&
          rows[16000].input == Values{4,10,6,7,9,9,6,4,3,6,7,7,9,8,5,6} &&
          rows.back().target == Values{0}, "Source split endpoints");
    std::array<int,26> counts{};
    for (const auto& row : rows) {
        check(row.input.size() == 16 && row.target.size() == 1, "Letter width");
        for (double x : row.input) check(x >= 0 && x <= 15 && x == std::floor(x), "Letter feature");
        const double y = row.target.front();
        check(y >= 0 && y <= 25 && y == std::floor(y), "Letter ID");
        const auto id = static_cast<std::size_t>(y);
        check(table.class_names[id] == std::string(1, static_cast<char>('A'+id)), "Class name");
        ++counts[id];
    }
    check(counts == std::array<int,26>{789,766,736,805,768,775,773,734,755,747,739,761,792,
          783,753,803,783,758,748,796,813,764,752,787,786,734}, "Source class counts");
    one_hot_targets(rows, 26);
    check(rows[0].target.size() == 26 && rows[0].target[19] == 1 && rows[0].target[0] == 0 &&
          load_letter_recognition().samples[0].target == Values{19}, "Independent one-hot conversion");
    rejects([] { detail::parse_letter_recognition("A,16,0\n"); }, "outside [0,15]");
    rejects([] { detail::parse_letter_recognition("B,1.5,0\n"); }, "invalid numeric field");
    for (auto bad : {"?,1\n", "A,0,0\n", "A,0,0"})
        rejects([&] { detail::parse_letter_recognition(bad); });
    Dataset bad{{{0}, {0}}, {{0}, {1.5}}};
    rejects([&] { one_hot_targets(bad, 2); });
    check(bad[0].target == Values{0}, "Partial conversion");
}
} // namespace

int main() {
    power_plant();
    letters();
}
