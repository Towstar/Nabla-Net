#pragma once

#include "problem.hpp"

#include <concepts>
#include <functional>
#include <initializer_list>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace nablanet {

using PredictionFunction = std::function<Values(const Values&)>;

/// One fresh accumulator per evaluation. Updates run in dataset order on
/// the calling thread, even if predictions are computed on several workers.
struct Metric {
    virtual ~Metric() = default;
    virtual void update(const Values& prediction, const Values& target) = 0;
    virtual double result() const = 0;
};

using MetricFactory = std::function<std::unique_ptr<Metric>()>;
struct MetricSpec {
    enum class Kind { Accuracy, Precision, Recall, F1, ConfusionMatrix, TopK, MSE, RMSE, MAE, R2, Custom };
    Kind kind;
    std::string name;
    std::size_t k{};
    MetricFactory make{};
};

MetricSpec make_top_k_accuracy(std::size_t k);
MetricSpec make_custom_metric(std::string name, MetricFactory factory);
/// A simple per-row score averaged over the dataset.
MetricSpec make_mean_metric(std::string name, SampleLossFunction score);

struct EvaluationConfig {
    std::vector<MetricSpec> metrics{};
    std::size_t batch_size{128};
    bool include_loss{true}; // If the problem or prediction adapter supplies a loss.
    bool include_regularization{false};
    bool store_predictions{false};
    BatchExecutionOptions execution{};
    // Default 0 for logits, 0.5 for activated outputs and plain predictors.
    std::optional<double> binary_threshold{};
};

namespace Metrics {
inline const MetricSpec Accuracy{MetricSpec::Kind::Accuracy, "accuracy"};
inline const MetricSpec Precision{MetricSpec::Kind::Precision, "precision"};
inline const MetricSpec Recall{MetricSpec::Kind::Recall, "recall"};
inline const MetricSpec F1{MetricSpec::Kind::F1, "f1"};
inline const MetricSpec ConfusionMatrix{MetricSpec::Kind::ConfusionMatrix, "confusion_matrix"};
inline const MetricSpec MSE{MetricSpec::Kind::MSE, "mse"};
inline const MetricSpec RMSE{MetricSpec::Kind::RMSE, "rmse"};
inline const MetricSpec MAE{MetricSpec::Kind::MAE, "mae"};
inline const MetricSpec R2{MetricSpec::Kind::R2, "r2"};

inline const EvaluationConfig MulticlassClassification{.metrics = {Accuracy, Precision, Recall, F1}};
inline const EvaluationConfig Regression{.metrics = {MSE, RMSE, MAE, R2}};
} // namespace Metrics

struct EvaluationReport {
    std::size_t sample_count{};
    std::optional<double> loss{};
    std::vector<std::pair<std::string, double>> metrics;
    // Populated only when requested. Rows are actual classes, columns predicted.
    std::vector<std::vector<std::size_t>> confusion_matrix;
    std::vector<Values> predictions;

    double get(std::string_view name) const;
    double get(const MetricSpec& metric) const { return get(metric.name); }
    void print(std::string_view label = {}) const;
    void print(std::ostream& stream, std::string_view label = {}) const;
};

std::ostream& operator<<(std::ostream& stream, const EvaluationReport& report);

/// Reuse the MLP and its loss domain (logits or activations). Rows may be
/// held-out data. Neither evaluation nor prediction changes optimizer state.
EvaluationReport evaluate(const TrainingProblem& problem, const Dataset& rows,
                          const EvaluationConfig& config = {});
/// A standalone MLP supplies activated predictions and no implicit loss.
EvaluationReport evaluate(const MLP& model, const Dataset& rows, const EvaluationConfig& config);

namespace detail {
struct EvaluationRow {
    Values prediction;
    const Values& target;
};
EvaluationReport evaluate_rows(std::size_t count, const std::function<EvaluationRow(std::size_t)>& row,
                               const EvaluationConfig& config, const SampleLossFunction& loss);
} // namespace detail

/// Adapt any predictor that returns a vector of scores. Rows may have
/// architecture-specific inputs and must expose stable Values targets.
template<class Predict, class Rows>
requires requires(const Predict& predict, const Rows& rows, std::size_t i) {
    { rows.size() } -> std::convertible_to<std::size_t>;
    { std::invoke(predict, rows[i].input) } -> std::convertible_to<Values>;
    requires std::is_lvalue_reference_v<decltype(rows[i])>;
    requires std::same_as<std::remove_cvref_t<decltype(rows[i].target)>, Values>;
}
EvaluationReport evaluate(const Predict& predict, const Rows& rows, const EvaluationConfig& config,
                          const SampleLossFunction& loss = {}) {
    return detail::evaluate_rows(rows.size(), [&](std::size_t i) {
        const auto& row = rows[i];
        return detail::EvaluationRow{std::invoke(predict, row.input), row.target};
    }, config, loss);
}

template<class Model, class Rows>
EvaluationReport evaluate(const Model& model, const Rows& rows, std::initializer_list<MetricSpec> metrics) {
    return evaluate(model, rows, EvaluationConfig{.metrics = metrics});
}

} // namespace nablanet
