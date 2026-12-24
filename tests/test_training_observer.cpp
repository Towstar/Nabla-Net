#include <nablanet/train.hpp>

#include <cmath>
#include <iostream>
#include <sstream>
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

void test_epoch_events_and_callbacks() {
    struct EpochTrace final : TrainingObserver {
        std::string events;
        void on_epoch_begin(const EpochInfo& info) override {
            check(info.sample_count == 3 && info.steps_per_epoch == 2 &&
                  info.max_epochs == 2, "Wrong epoch parameters");
            events += "B";
        }
        void on_epoch_end(const EpochReport& report) override {
            check(report.steps == 2 && report.sample_count == 3, "Wrong epoch size");
            events += "E";
        }
        void on_step_end(const TrainingStepResult&) override { events += "S"; }
    } trace;

    TrainingConfig config{.batch_mode = BatchMode::MiniBatch, .batch_size = 2, .max_epochs = 2};
    check(config.observer_enabled, "Observers should start enabled");
    config.observer = &trace;
    config.record_history = false;
    std::vector<double> losses;
    std::vector<EpochReport> epochs;
    config.on_training_begin = [&] { trace.events += "t"; };
    config.on_epoch_begin = [&](const EpochInfo& e) {
        trace.events += "b";
        check(e.epoch == epochs.size() + 1, "Epoch index");
    };
    config.on_step_begin = [&](const OptimizerProperties& p) {
        check(p.completed_steps == losses.size(), "Wrong pre-update state");
        trace.events += "a";
    };
    config.on_step_end = [&](const TrainingStepResult& s) {
        trace.events += "s";
        losses.push_back(s.new_loss);
    };
    config.on_epoch_end = [&](const EpochReport& e) {
        trace.events += "e";
        epochs.push_back(e);
    };
    config.on_training_end = [&](const TrainingReport& r) {
        check(r.epochs_completed == epochs.size(), "Completed epochs");
        trace.events += "f";
    };
    auto network = linear();
    const auto result = train(network, data, make_sgd(), config, mse);
    check(trace.events == "tBbaSsaSsEeBbaSsaSsEef", "Virtual and direct callback order");
    check(epochs.size() == 2 && losses.size() == 4 && result.losses.empty(), "History dependency");
    for (std::size_t i = 0; i < epochs.size(); ++i) {
        const auto& e = epochs[i];
        const double expected = (2 * losses[2*i] + losses[2*i+1]) / 3;
        check(e.epoch == i + 1 && e.optimizer_properties.completed_steps == 2*(i+1) &&
              std::abs(expected - e.average_loss) < 1e-12, "Tail-weighted epoch loss or state");
    }

    trace.events.clear();
    config.observer_enabled = false;
    auto quiet = linear();
    const auto same = train(quiet, data, make_sgd(), config, mse);
    check(trace.events.empty() && same.steps == result.steps &&
          same.final_loss == result.final_loss && quiet.layers[0].weights == network.layers[0].weights &&
          quiet.layers[0].biases == network.layers[0].biases, "Disabling observers changed training");
}

void test_epoch_boundaries() {
    auto network = linear();
    TrainingConfig config{.batch_mode = BatchMode::Stochastic, .max_iterations = 4, .max_epochs = 3};
    std::size_t begins = 0, ends = 0, steps = 0;
    config.on_epoch_begin = [&](const EpochInfo&) { ++begins; };
    config.on_epoch_end = [&](const EpochReport&) { ++ends; };
    config.on_step_end = [&](const TrainingStepResult&) { ++steps; };
    auto run = train(network, data, make_adam(), config, mse);
    check(begins == 2 && ends == 1 && steps == 4 && run.epochs_completed == ends, "Partial epoch reported");

    network = linear();
    const Dataset solved{{{1}, {0}}};
    config.batch_mode = BatchMode::FullBatch;
    config.gradient_tolerance = 0;
    train(network, solved, make_sgd(), config, mse);
    check(begins == 3 && ends == 1 && steps == 4, "Initial convergence emitted an update");
    config.gradient_tolerance.reset();
    train(network, solved, make_lbfgs(), config, mse);
    check(begins == 4 && ends == 1 && steps == 5, "Rejected step completed an epoch");

    struct OnlyEpochs final : TrainingObserver {
        void on_epoch_begin(const EpochInfo&) override { throw std::runtime_error("Epoch in minimize"); }
        void on_epoch_end(const EpochReport&) override { throw std::runtime_error("Epoch in minimize"); }
    } observer;
    Values x{1};
    minimize(x, {[](const Values& v) { return v[0]*v[0]; },
                 [](const Values& v) { return Values{2*v[0]}; }},
             make_sgd(), {.max_iterations = 2, .observer = &observer});

    config.on_epoch_begin = [](const EpochInfo&) { throw std::domain_error("Stop"); };
    try {
        train(network, data, make_sgd(), config, mse);
        throw std::runtime_error("Swallowed begin exception");
    } catch (const std::domain_error&) {}
    check(steps == 5, "Step after throwing callback");
}

void test_epoch_logger() {
    std::ostringstream out;
    try {
        epoch_logger(out, 0);
        throw std::runtime_error("Accepted zero interval");
    } catch (const std::invalid_argument&) {}
    auto model = linear();
    auto problem = make_problem(model, data, mse);
    problem.add_group("weights", ParameterKind::Weights).learning_rate = 0.02;
    TrainingConfig config{.max_epochs = 3};
    config.on_epoch_end = epoch_logger(out, 2);
    train(problem, make_adamw(), config);
    const auto log = out.str();
    check(log.find("Epoch 1/") == std::string::npos && log.find("Epoch 2/3") != std::string::npos &&
          log.find("Epoch 3/3") != std::string::npos && log.find("weights lr=0.02") != std::string::npos &&
          log.find("default lr=") != std::string::npos, "Missing grouped or final epoch log");
}

void test_custom_epoch_logger() {
    std::ostringstream out;
    TrainingConfig config{.batch_mode = BatchMode::MiniBatch, .batch_size = 2, .max_epochs = 5};
    {
        EpochFormatter format = [](std::ostream& stream, const EpochReport& epoch) {
            stream << epoch.epoch << ',' << epoch.optimizer_properties.completed_steps << '|';
        };
        config.on_epoch_end = epoch_logger(format, out, 2);
    }
    auto model = linear();
    train(model, data, make_sgd(), config, mse);
    check(out.str() == "2,4|4,8|5,10|", "Custom formatting, interval or final epoch");

    config.observer_enabled = false;
    train(model, data, make_sgd(), config, mse);
    check(out.str() == "2,4|4,8|5,10|", "Disabled formatter ran");

    auto format = [](std::ostream& stream, const EpochReport& epoch) {
        stream << epoch.average_loss << '\n';
    };
    auto log = epoch_logger(format, out);
    log(EpochReport{.epoch = 1, .average_loss = 0.25});
    check(out.str() == "2,4|4,8|5,10|0.25\n", "Custom logger default interval");
    try {
        epoch_logger(format, out, 0);
        throw std::runtime_error("Accepted zero interval with custom formatter");
    } catch (const std::invalid_argument&) {}
    try {
        epoch_logger(EpochFormatter{}, out);
        throw std::runtime_error("Accepted empty formatter");
    } catch (const std::invalid_argument&) {}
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
        test_epoch_events_and_callbacks();
        test_epoch_boundaries();
        test_epoch_logger();
        test_custom_epoch_logger();
        test_proximal_loss();
        test_exceptions();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
