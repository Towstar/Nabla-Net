#include <nablanet/nablanet.hpp>

#include <atomic>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

using namespace nablanet;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double actual, double expected, const char* message) {
    check(std::abs(actual - expected) < 1e-12, message);
}

void invalid(auto action) {
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid evaluation accepted");
}

MLP identity(std::size_t width) {
    auto model = make_zero_network({width, width});
    model.layer_activations = {Activations::Linear};
    for (std::size_t i = 0; i < width; ++i) model.layers[0].weight(i, i) = 1;
    return model;
}

void multiclass() {
    auto model = identity(3);
    std::atomic<std::size_t> calls{};
    // Make the activated output differ from the logits.
    model.layer_activations.front().forward = [&](const Values& v) {
        ++calls;
        return Values(v.size(), 0.0);
    };
    const Dataset test{{{4, 1, 2}, {0}}, {{0, 2, 4}, {1}}, {{0, 1, 3}, {2}}, {{1, 4, 3}, {2}}};
    Dataset encoded = test;
    one_hot_targets(encoded, 3);
    const auto objective = make_objective_config(make_softmax_cross_entropy_objective(),
                                                 make_l2_regularization(0.2));
    const auto problem = make_problem(model, encoded, objective);
    const auto baseline = problem.parameters().flatten();
    const auto top2 = make_top_k_accuracy(2);
    auto config = Metrics::MulticlassClassification;
    config.metrics.push_back(top2);
    config.metrics.push_back(Metrics::ConfusionMatrix);
    config.store_predictions = true;
    config.execution.max_workers = 3;
    config.batch_size = 3;
    const auto report = evaluate(problem, test, config);
    check(calls == test.size() && report.sample_count == test.size(), "Expected one forward pass per row");
    for (std::size_t i = 0; i < test.size(); ++i)
        check(report.predictions.at(i) == test[i].input, "Ordered logits");
    near(report.loss.value(), batch_loss(model, encoded, objective.data_objective), "Data loss");
    near(report.get(Metrics::Accuracy), 0.5, "Accuracy");
    near(report.get(Metrics::Precision), 0.5, "Macro precision");
    near(report.get(Metrics::Recall), 0.5, "Macro recall");
    near(report.get(Metrics::F1), 0.5, "Macro F1");
    near(report.get(top2), 1.0, "Top two");
    check(report.confusion_matrix == std::vector<std::vector<std::size_t>>{
        {1, 0, 0}, {0, 0, 1}, {0, 1, 1}}, "Confusion matrix");
    check(test[0].target.size() == 1 && baseline == problem.parameters().flatten(), "Mutation");

    auto basic = evaluate(problem, encoded, Metrics::MulticlassClassification);
    check(basic.loss == report.loss && basic.get("accuracy") == report.get(Metrics::Accuracy) &&
          basic.predictions.empty() && basic.confusion_matrix.empty(), "Preset or serial parity");
    auto with_penalty = evaluate(problem, encoded, {.include_regularization = true});
    near(with_penalty.loss.value(), objective_loss(model, encoded, objective), "Include penalty once");
    auto compact = evaluate(problem, test, {Metrics::Accuracy});
    check(compact.loss == basic.loss && compact.metrics.size() == 1, "List overload");
    std::ostringstream out;
    compact.print(out, "Validation");
    check(out.str().find("Validation  n=4") == 0 && out.str().find("accuracy=0.5") != std::string::npos,
          "Report formatting");
    try { compact.get(Metrics::MAE); throw std::runtime_error("Missing metric"); }
    catch (const std::out_of_range&) {}
}

void binary() {
    auto model = identity(1);
    model.layer_activations = {Activations::Sigmoid};
    const Dataset rows{{{-1}, {0}}, {{0}, {1}}, {{0.25}, {0}}, {{-2}, {1}}, {{3}, {1}}};
    auto problem = make_problem(model, rows, make_objective_config(make_binary_cross_entropy_objective()));
    auto config = Metrics::MulticlassClassification;
    config.metrics.push_back(Metrics::ConfusionMatrix);
    auto result = evaluate(problem, rows, config);
    near(result.get(Metrics::Accuracy), 0.6, "Logit threshold");
    near(result.get(Metrics::F1), 2.0/3, "Positive-class F1");
    check(result.confusion_matrix[0][0] == 1 && result.confusion_matrix[1][1] == 2, "Binary matrix");
    Dataset encoded = rows;
    one_hot_targets(encoded, 2);
    const auto one_hot = evaluate(problem, encoded, config);
    check(one_hot.loss == result.loss && one_hot.metrics == result.metrics &&
          one_hot.confusion_matrix == result.confusion_matrix, "Binary one-hot evaluation differs from IDs");
    near(evaluate(model, rows, {Metrics::Accuracy}).get(Metrics::Accuracy), 0.6, "Activated threshold");
    config.binary_threshold = 0.2;
    config.include_loss = false;
    result = evaluate(problem, rows, config);
    check(!result.loss, "Loss disabled");
    near(result.get(Metrics::Accuracy), 0.4, "Custom threshold");

    const Dataset ties{{{1, 1, 1}, {0}}, {{1, 1, 1}, {1}}, {{1, 1, 1}, {2}}};
    auto scores = evaluate(identity(3), ties, {Metrics::Accuracy, make_top_k_accuracy(2)});
    near(scores.get(Metrics::Accuracy), 1.0/3, "Top-one ties");
    near(scores.get(make_top_k_accuracy(2)), 2.0/3, "Top-k ties");
}

void regression() {
    const Dataset rows{{{1, 1}, {0, 1}}, {{1, 1}, {2, 1}}};
    auto model = identity(2);
    model.layer_activations = {Activations::ReLU};
    const auto problem = make_problem(model, rows, make_objective_config(make_mean_squared_error_objective()));
    const auto scores = evaluate(problem, rows, Metrics::Regression);
    near(scores.loss.value(), 0.5, "Regression loss");
    near(scores.get(Metrics::MAE), 0.5, "MAE");
    near(scores.get(Metrics::MSE), 0.5, "MSE");
    near(scores.get(Metrics::RMSE), std::sqrt(0.5), "RMSE");
    near(scores.get(Metrics::R2), 0.5, "R2 with a constant target");
    const Dataset negative{{{-1, -2}, {0, 1}}};
    near(evaluate(problem, negative).loss.value(), 0.5, "MSE uses activated outputs");
}

void custom_prediction_and_metrics() {
    struct Row { int input; Values target; };
    const std::vector<Row> rows{{3, {1}}, {2, {1}}, {1, {1}}};
    std::atomic<int> calls{};
    auto predict = [&](int x) { ++calls; return Values{double(x)}; };
    struct Digits final : Metric {
        double value{};
        const std::thread::id caller = std::this_thread::get_id();
        void update(const Values& output, const Values&) override {
            check(caller == std::this_thread::get_id(), "Metric evaluated in worker");
            value = 10*value + output[0];
        }
        double result() const override { return value; }
    };
    const auto digits = make_custom_metric("digits", [] { return std::make_unique<Digits>(); });
    const auto bias = make_mean_metric("bias", [](const Values& p, const Values& y) { return p[0] - y[0]; });
    EvaluationConfig config{.metrics = {digits, bias}, .batch_size = 2, .execution = {.max_workers = 2}};
    for (int i = 0; i < 2; ++i) {
        auto result = evaluate(predict, rows, config, make_mean_squared_error_objective().sample_loss);
        near(result.get(digits), 321.0, "Metric order or reset");
        near(result.get(bias), 1.0, "Mean metric");
        near(result.loss.value(), 5.0/3, "Custom predictor loss");
    }
    check(calls == 6, "Prediction count");
    auto fail = [](int i) -> Values {
        if (i == 2) throw std::domain_error("Worker failure");
        return Values{1};
    };
    try { evaluate(fail, rows, config); throw std::runtime_error("Worker failure swallowed"); }
    catch (const std::domain_error&) {}
    check(!evaluate(predict, rows, config).loss, "Invented loss");
}

void validation() {
    const auto model = identity(2);
    const Dataset rows{{{1, 0}, {0}}};
    invalid([&] { evaluate(model, Dataset{}, {Metrics::Accuracy}); });
    invalid([&] { evaluate(model, rows, {Metrics::Accuracy, Metrics::Accuracy}); });
    invalid([&] { evaluate(model, rows, {make_top_k_accuracy(3)}); });
    invalid([&] { evaluate(model, rows, {.metrics = {Metrics::Accuracy}, .batch_size = 0}); });
    invalid([&] { evaluate(model, rows, {.metrics = {Metrics::Accuracy}, .execution = {.max_workers = 0}}); });
    invalid([&] { evaluate(model, rows, {.include_regularization = true}); });
    invalid([&] { evaluate(model, rows, {Metrics::RMSE}); });
    invalid([&] { evaluate(model, Dataset{{{0, 1}, {2}}}, {Metrics::Accuracy}); });
    invalid([&] { evaluate(model, Dataset{{{0, 1}, {0.5, 0.5}}}, {Metrics::Accuracy}); });
    invalid([&] { evaluate([](const Values&) { return Values{std::numeric_limits<double>::infinity()}; },
                           rows, {Metrics::Accuracy}); });
}
} // namespace

int main() {
    try {
        multiclass();
        binary();
        regression();
        custom_prediction_and_metrics();
        validation();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
