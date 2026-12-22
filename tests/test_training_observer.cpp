#include <nablanet/train.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nablanet;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

MLP linear() {
    auto network = make_zero_network({1, 1});
    network.layer_activations = {Activations::Linear};
    return network;
}

const Dataset data{{{1}, {1}}, {{2}, {2}}, {{3}, {3}}};
const auto mse = make_objective_config(make_mean_squared_error_objective());

struct Trace final : TrainingObserver {
    std::string events;
    std::vector<OptimizerProperties> before;
    std::vector<double> losses;
    TrainingReport final_report;

    void on_training_begin() override { events += "begin "; }

    void on_step_begin(const OptimizerProperties& state) override {
        events += "attempt ";
        before.push_back(state);
    }

    void on_step_end(const TrainingStepResult& result) override {
        events += result.updated ? "accepted " : "rejected ";
        losses.push_back(result.new_loss);
    }

    void on_training_end(const TrainingReport& report) override {
        events += "end";
        final_report = report;
    }
};

void test_observer_without_history() {
    auto network = linear();
    Trace trace;
    TrainingConfig config;
    config.batch_mode = BatchMode::MiniBatch;
    config.batch_size = 2;
    config.record_history = false;
    config.observer = &trace;
    std::size_t calls = 0;
    SGDOptions options;
    options.learning_rate_schedule = [&](std::size_t index) {
        check(index == calls, "Unexpected schedule index");
        ++calls;
        return 0.1;
    };
    const auto report = train(network, data, with_cautious(make_sgd(options)), config, mse);
    check(trace.events == "begin attempt accepted attempt accepted end", "Observer order");
    check(calls == 2 && report.steps == 2 && report.losses.empty(), "Observer changed history or schedules");
    const auto& first = trace.before.at(0);
    const auto& second = trace.before.at(1);
    check(first.cautious && first.batch_mode == BatchMode::MiniBatch && !first.batch_size &&
          !first.current_step_size && first.completed_steps == 0, "Initial properties");
    check(second.batch_size == 2 && second.completed_steps == 1 && second.current_step_size == 0.1,
          "Properties before the tail batch");
    check(trace.final_report.completed && trace.final_report.stop_reason == TrainingStopReason::MaxEpochs &&
          trace.final_report.epochs_completed == 1 && trace.final_report.optimizer_properties.batch_size == 1 &&
          trace.final_report.steps == report.steps && trace.losses.back() == report.final_loss, "Final report");
}

void test_stops() {
    auto network = linear();
    const Dataset solved{{{1}, {0}}};
    TrainingConfig config;
    Trace trace;
    config.observer = &trace;
    config.gradient_tolerance = 0;
    train(network, solved, make_sgd(), config, mse);
    check(trace.events == "begin end" && trace.final_report.stop_reason == TrainingStopReason::GradientTolerance,
          "Stopping before an attempt must skip step callbacks");

    trace = {};
    config.gradient_tolerance.reset();
    train(network, solved, make_lbfgs(), config, mse);
    check(trace.events == "begin attempt rejected end" && trace.final_report.steps == 0 &&
          trace.final_report.stop_reason == TrainingStopReason::OptimizerStopped &&
          trace.final_report.losses.empty(), "Rejected attempt counted as an update");

    trace = {};
    config.max_iterations = 1;
    config.max_epochs.reset();
    train(network, data, make_lbfgs(), config, mse);
    check(trace.events == "begin attempt accepted end" && trace.final_report.stop_reason == TrainingStopReason::MaxIterations,
          "Line-search trials generated extra events");
}

void test_proximal_loss() {
    auto network = linear();
    network.layers[0].weights[0] = 1;
    const auto objective = make_objective_config(make_mean_squared_error_objective(),
                                                 make_l1_regularization_Proximal(0.5));
    Trace trace;
    TrainingConfig config;
    config.observer = &trace;
    config.parameter_change_tolerance = 1.0;
    const Dataset batch{{{0}, {0}}};
    train(network, batch, make_sgd(), config, objective);
    check(trace.final_report.stop_reason == TrainingStopReason::ParameterChangeTolerance &&
          trace.losses == trace.final_report.losses && trace.losses.at(0) == objective_loss(network, batch, objective) &&
          std::abs(trace.losses[0] - 0.4975) < 1e-12, "Observer missed post-proximal loss");
}

void test_exceptions() {
    struct Interrupt final : TrainingObserver {
        bool began{}, ended{};
        void on_training_begin() override { began = true; }
        void on_step_begin(const OptimizerProperties&) override { throw std::domain_error("Interrupted"); }
        void on_training_end(const TrainingReport&) override { ended = true; }
    } interrupt;
    TrainingConfig config;
    config.observer = &interrupt;
    auto network = linear();
    try {
        train(network, {}, make_sgd(), config, mse);
        throw std::runtime_error("Empty dataset accepted");
    } catch (const std::invalid_argument&) {}
    check(!interrupt.began, "Observer called before validation");
    try {
        train(network, data, make_sgd(), config, mse);
        throw std::runtime_error("Swallowed observer exception");
    } catch (const std::domain_error&) {}
    check(interrupt.began && !interrupt.ended && network.layers[0].weights[0] == 0,
          "Training continued after observer exception");

    struct StopAfterUpdate final : TrainingObserver {
        bool ended{};
        void on_step_end(const TrainingStepResult&) override { throw std::domain_error("After update"); }
        void on_training_end(const TrainingReport&) override { ended = true; }
    } after;
    auto reference = linear();
    train(reference, data, make_sgd(), {}, mse);
    config.observer = &after;
    config.max_epochs = 3;
    try {
        train(network, data, make_sgd(), config, mse);
        throw std::runtime_error("Swallowed post-update observer exception");
    } catch (const std::domain_error&) {}
    check(!after.ended && network.layers[0].weights == reference.layers[0].weights &&
          network.layers[0].biases == reference.layers[0].biases, "Expected exactly one committed update");
}
} // namespace

int main() {
    try {
        test_observer_without_history();
        test_stops();
        test_proximal_loss();
        test_exceptions();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
