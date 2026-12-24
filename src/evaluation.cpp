#include <nablanet/evaluation.hpp>
#include "detail/execution.hpp"
#include "detail/validation.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace nablanet {
namespace {
using Kind = MetricSpec::Kind;

struct MeanMetric final : Metric {
    explicit MeanMetric(SampleLossFunction f) : score(std::move(f)) {}
    void update(const Values& prediction, const Values& target) override {
        const double value = score(prediction, target);
        detail::require_finite(value, "Metric score");
        mean = std::lerp(mean, value, 1.0 / static_cast<double>(++count));
    }
    double result() const override { return mean; }

    SampleLossFunction score;
    std::size_t count{};
    double mean{};
};

std::size_t class_index(const Values& target, std::size_t classes) {
    if (target.size() == 1) {
        const double id = target.front();
        if (id < 0 || id >= static_cast<double>(classes) || std::trunc(id) != id)
            throw std::invalid_argument("Class ID outside the prediction range.");
        return static_cast<std::size_t>(id);
    }
    detail::require_size(target.size(), classes, "One-hot target");
    const auto hot = std::find(target.begin(), target.end(), 1.0);
    if (hot == target.end() || std::count(target.begin(), target.end(), 0.0) !=
                               static_cast<std::ptrdiff_t>(classes - 1))
        throw std::invalid_argument("Expected a class ID or one-hot target.");
    return static_cast<std::size_t>(hot - target.begin());
}

struct Classification {
    std::vector<std::size_t> actual, predicted, hits;
    std::size_t correct{};

    void initialize(std::size_t classes) {
        actual.resize(classes);
        predicted.resize(classes);
        hits.resize(classes);
    }

    // Macro average over represented classes. For a single binary output
    // report the positive class. Undefined per-class ratios contribute zero.
    double score(Kind kind, bool binary) const {
        double sum = 0;
        std::size_t used = 0;
        for (std::size_t c = binary ? 1 : 0; c < actual.size(); ++c) {
            if (actual[c] == 0 && predicted[c] == 0) continue;
            ++used;
            if (!hits[c]) continue;
            const double tp = static_cast<double>(hits[c]);
            if (kind == Kind::Precision) sum += tp / predicted[c];
            else if (kind == Kind::Recall) sum += tp / actual[c];
            else sum += 2 * tp / (static_cast<double>(actual[c]) + predicted[c]);
        }
        return used ? sum / used : 0.0;
    }
};

struct Regression {
    double absolute{}, squared{};
    Values mean, variance, residual;

    void update(const Values& prediction, const Values& target, std::size_t n) {
        detail::require_size(target.size(), prediction.size(), "Regression target");
        for (std::size_t i = 0; i < prediction.size(); ++i) {
            const double error = prediction[i] - target[i];
            absolute += std::abs(error);
            squared += error * error;
            if (mean.empty()) continue;
            const double delta = target[i] - mean[i];
            mean[i] += delta / static_cast<double>(n);
            variance[i] += delta * (target[i] - mean[i]);
            residual[i] += error * error;
        }
    }

    double r2() const {
        double sum = 0;
        for (std::size_t i = 0; i < mean.size(); ++i) {
            detail::require_finite(variance[i], "Target variation");
            detail::require_finite(residual[i], "Squared residual");
            sum += variance[i] > 0 ? 1.0 - residual[i] / variance[i] : (residual[i] == 0 ? 1.0 : 0.0);
        }
        return sum / static_cast<double>(mean.size());
    }
};

// All metrics share predictions, class counts and regression sums. Only the
// predictor runs on workers. Reducing in row order also supports stateful metrics.
class Evaluation {
public:
    Evaluation(const EvaluationConfig& options, const SampleLossFunction& loss, std::size_t count)
        : config(options), loss_fn(loss), custom(options.metrics.size()), top_hits(options.metrics.size()) {
        detail::require_nonempty(count, "Evaluation dataset");
        detail::require_positive_count(config.batch_size, "Evaluation batch size");
        detail::validate_execution_options(config.execution);
        if (config.binary_threshold) detail::require_finite(*config.binary_threshold, "Binary threshold");
        if (config.store_predictions) report.predictions.reserve(count);
        if (config.include_loss && loss_fn) report.loss = 0.0;
        if (!report.loss && config.metrics.empty() && !config.store_predictions)
            throw std::invalid_argument("Request metrics, predictions or a loss for evaluation.");

        for (std::size_t i = 0; i < config.metrics.size(); ++i) {
            const auto& metric = config.metrics[i];
            detail::require_nonempty(metric.name.size(), "Metric name");
            for (std::size_t j = 0; j < i; ++j)
                if (config.metrics[j].name == metric.name)
                    throw std::invalid_argument("Duplicate metric: " + metric.name);
            switch (metric.kind) {
            case Kind::ConfusionMatrix: matrix = true; classify = true; break;
            case Kind::TopK:
                detail::require_positive_count(metric.k, "Top-k");
                rank = classify = true;
                break;
            case Kind::Accuracy: case Kind::Precision: case Kind::Recall: case Kind::F1:
                classify = true;
                break;
            case Kind::R2: with_r2 = regress = true; break;
            case Kind::MSE: case Kind::RMSE: case Kind::MAE: regress = true; break;
            case Kind::Custom:
                if (!metric.make || !(custom[i] = metric.make()))
                    throw std::invalid_argument("Expected a fresh metric accumulator.");
                break;
            default: throw std::invalid_argument("Unknown metric kind.");
            }
        }
    }

    void update(detail::EvaluationRow row) {
        const auto& prediction = row.prediction;
        const auto& target = row.target;
        if (!report.sample_count) initialize(prediction.size());
        detail::require_vector(prediction, width, "Prediction");
        detail::require_finite(target, "Evaluation target");
        ++report.sample_count;
        Values encoded;
        if (classify) {
            const auto label = class_index(target, classes.actual.size());
            update_classes(prediction, label);
            if (report.loss && width > 1 && target.size() == 1) {
                encoded.assign(width, 0.0);
                encoded[label] = 1.0;
            } else if (report.loss && width == 1 && target.size() == 2) {
                // A single binary logit expects the positive-class target.
                encoded = {target[1]};
            }
        }
        if (report.loss) {
            const double value = loss_fn(prediction, encoded.empty() ? target : encoded);
            detail::require_finite(value, "Sample loss");
            *report.loss += value;
        }
        if (regress) regression.update(prediction, target, report.sample_count);
        for (auto& metric : custom)
            if (metric) metric->update(prediction, target);
        if (config.store_predictions) report.predictions.push_back(std::move(row.prediction));
    }

    EvaluationReport finish() {
        const double n = static_cast<double>(report.sample_count);
        if (report.loss) {
            *report.loss /= n;
            detail::require_finite(*report.loss, "Mean loss");
        }
        const double coordinates = n * static_cast<double>(width);
        for (std::size_t i = 0; i < config.metrics.size(); ++i) {
            const auto& metric = config.metrics[i];
            double value{};
            switch (metric.kind) {
            case Kind::Accuracy: value = classes.correct / n; break;
            case Kind::Precision: case Kind::Recall: case Kind::F1:
                value = classes.score(metric.kind, width == 1);
                break;
            case Kind::ConfusionMatrix: continue;
            case Kind::TopK: value = top_hits[i] / n; break;
            case Kind::MSE: value = regression.squared / coordinates; break;
            case Kind::RMSE: value = std::sqrt(regression.squared / coordinates); break;
            case Kind::MAE: value = regression.absolute / coordinates; break;
            case Kind::R2: value = regression.r2(); break;
            case Kind::Custom: value = custom[i]->result(); break;
            }
            detail::require_finite(value, metric.name);
            report.metrics.emplace_back(metric.name, value);
        }
        return std::move(report);
    }

private:
    void initialize(std::size_t outputs) {
        detail::require_nonempty(outputs, "Prediction");
        width = outputs;
        if (classify) {
            const auto count = width == 1 ? 2 : width;
            for (const auto& metric : config.metrics)
                if (metric.kind == Kind::TopK && (width == 1 || metric.k > width))
                    throw std::invalid_argument("Top-k needs at least k multiclass scores.");
            classes.initialize(count);
            if (matrix) report.confusion_matrix.assign(count, std::vector<std::size_t>(count));
        }
        if (with_r2) {
            regression.mean.resize(width);
            regression.variance.resize(width);
            regression.residual.resize(width);
        }
    }

    void update_classes(const Values& scores, std::size_t label) {
        const auto guess = width == 1
            ? static_cast<std::size_t>(scores[0] >= config.binary_threshold.value_or(0.5))
            : static_cast<std::size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
        ++classes.actual[label];
        ++classes.predicted[guess];
        if (label == guess) {
            ++classes.hits[label];
            ++classes.correct;
        }
        if (matrix) ++report.confusion_matrix[label][guess];
        if (!rank) return;
        // Ties use the lower class index, matching max_element for top-1.
        std::size_t ahead = 0;
        for (std::size_t i = 0; i < width; ++i)
            if (scores[i] > scores[label] || (scores[i] == scores[label] && i < label)) ++ahead;
        for (std::size_t i = 0; i < config.metrics.size(); ++i)
            if (config.metrics[i].kind == Kind::TopK && ahead < config.metrics[i].k) ++top_hits[i];
    }

    const EvaluationConfig& config;
    const SampleLossFunction& loss_fn;
    std::vector<std::unique_ptr<Metric>> custom;
    std::vector<std::size_t> top_hits;
    bool classify{}, matrix{}, rank{}, regress{}, with_r2{};
    std::size_t width{};
    Classification classes;
    Regression regression;
    EvaluationReport report;
};

EvaluationReport run(std::size_t count, const std::function<detail::EvaluationRow(std::size_t)>& predict,
                     const EvaluationConfig& config, const SampleLossFunction& loss) {
    Evaluation evaluation(config, loss, count);
    if (detail::effective_worker_count(config.execution, count) == 1) {
        for (std::size_t i = 0; i < count; ++i) evaluation.update(predict(i));
    } else {
        for (std::size_t base = 0; base < count;) {
            const auto n = std::min(config.batch_size, count - base);
            std::vector<std::optional<detail::EvaluationRow>> batch(n);
            detail::parallel_sample_ranges(n, config.execution, [&](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin; i < end; ++i) batch[i].emplace(predict(base + i));
            });
            for (auto& row : batch) evaluation.update(std::move(*row));
            base += n;
        }
    }
    return evaluation.finish();
}
} // namespace

MetricSpec make_top_k_accuracy(std::size_t k) {
    detail::require_positive_count(k, "Top-k");
    return {Kind::TopK, "top_" + std::to_string(k) + "_accuracy", k};
}

MetricSpec make_custom_metric(std::string name, MetricFactory factory) {
    if (!factory) throw std::invalid_argument("Missing metric factory.");
    return {Kind::Custom, std::move(name), 0, std::move(factory)};
}

MetricSpec make_mean_metric(std::string name, SampleLossFunction score) {
    if (!score) throw std::invalid_argument("Missing metric score.");
    return make_custom_metric(std::move(name), [score = std::move(score)] {
        return std::make_unique<MeanMetric>(score);
    });
}

EvaluationReport detail::evaluate_rows(std::size_t count, const std::function<EvaluationRow(std::size_t)>& row,
                                       const EvaluationConfig& config, const SampleLossFunction& loss) {
    if (config.include_regularization)
        throw std::invalid_argument("Regularization requires a training problem.");
    return run(count, row, config, loss);
}

EvaluationReport evaluate(const MLP& model, const Dataset& rows, const EvaluationConfig& config) {
    return evaluate([&model](const Values& input) {
        auto cache = forward_pass(model, input);
        return std::move(cache.activations.back());
    }, rows, config);
}

EvaluationReport evaluate(const TrainingProblem& problem, const Dataset& rows, const EvaluationConfig& config) {
    const auto& objective = problem.objective();
    const auto& data = objective.data_objective;
    if (config.include_regularization && !config.include_loss)
        throw std::invalid_argument("Regularization requires include_loss.");
    const bool logits = data.input_domain == ObjectiveInputDomain::PreActivation;
    auto options = config;
    if (logits && !options.binary_threshold) options.binary_threshold = 0.0;
    auto report = run(rows.size(), [&](std::size_t i) {
        auto cache = forward_pass(problem.model(), rows[i].input);
        auto& output = logits ? cache.pre_activations.back() : cache.activations.back();
        return detail::EvaluationRow{std::move(output), rows[i].target};
    }, options, data.sample_loss);
    if (options.include_regularization) {
        *report.loss += regularization_loss(problem.model(), objective);
        detail::require_finite(*report.loss, "Regularized loss");
    }
    return report;
}

double EvaluationReport::get(std::string_view name) const {
    for (const auto& [key, value] : metrics)
        if (key == name) return value;
    throw std::out_of_range("No scalar metric named " + std::string(name));
}

std::ostream& operator<<(std::ostream& stream, const EvaluationReport& report) {
    stream << "n=" << report.sample_count;
    if (report.loss) stream << "  loss=" << *report.loss;
    for (const auto& [key, value] : report.metrics) stream << "  " << key << '=' << value;
    return stream;
}

void EvaluationReport::print(std::ostream& stream, std::string_view label) const {
    if (!label.empty()) stream << label << "  ";
    stream << *this << '\n';
}

void EvaluationReport::print(std::string_view label) const { print(std::cout, label); }

} // namespace nablanet
