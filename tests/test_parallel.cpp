#include <nablanet/nablanet.hpp>

#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

using namespace nablanet;

namespace {

void require(const bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void same(const double expected, const double actual) {
    require(std::isfinite(expected) && std::isfinite(actual), "Comparison must be finite");
    require(std::bit_cast<std::uint64_t>(expected) == std::bit_cast<std::uint64_t>(actual),
        "Parallel result must be bitwise identical to serial");
}

void same(const Values& expected, const Values& actual) {
    require(expected.size() == actual.size(), "Vector sizes must match");
    for (std::size_t i = 0; i < expected.size(); ++i) same(expected[i], actual[i]);
}

void same(const NetworkGradients& expected, const NetworkGradients& actual) {
    require(expected.layers.size() == actual.layers.size(), "Layer counts must match");
    for (std::size_t i = 0; i < expected.layers.size(); ++i) {
        same(expected.layers[i].weights, actual.layers[i].weights);
        same(expected.layers[i].biases, actual.layers[i].biases);
    }
}

void same(const MLP& expected, const MLP& actual) {
    require(expected.layer_sizes == actual.layer_sizes, "Network shapes must match");
    for (std::size_t i = 0; i < expected.layers.size(); ++i) {
        same(expected.layers[i].weights, actual.layers[i].weights);
        same(expected.layers[i].biases, actual.layers[i].biases);
    }
}

template<class Exception, class Action>
void throws(Action&& action) {
    try { action(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("Expected exception was not propagated");
}

struct Fixture {
    MLP network = make_mlp({2, 4, 2}, 727);
    NetworkTangent direction = make_zero_gradients_like(network);
    Dataset batch;
    Fixture(const std::size_t count = 65) {
        network.layer_activations = {Activations::SoLU, Activations::SoLU};
        for (std::size_t i = 0; i < count; ++i) {
            const double x = static_cast<double>(i) / static_cast<double>(count);
            const double t = static_cast<double>(i % 3) / 2.0;
            batch.push_back({{x - 0.3, 0.6 - x}, {t, 1.0 - t}});
        }
        double value = 0.01;
        for (auto& layer : direction.layers) {
            for (double& x : layer.weights) { x = value; value -= 0.001; }
            for (double& x : layer.biases) { x = value; value -= 0.002; }
        }
    }
};

struct ThreadIds {
    std::mutex mutex;
    std::set<std::thread::id> ids;
    void record() { std::lock_guard lock(mutex); ids.insert(std::this_thread::get_id()); }
    std::set<std::thread::id> take() {
        std::lock_guard lock(mutex);
        auto result = ids;
        ids.clear();
        return result;
    }
};

ObjectiveFunctions observed_objective(ThreadIds& loss_ids, ThreadIds& gradient_ids, ThreadIds& hvp_ids) {
    auto objective = make_mean_squared_error_objective();
    objective.sample_loss = [base = objective.sample_loss, &loss_ids](const Values& x, const Values& t) {
        loss_ids.record(); return base(x, t);
    };
    objective.sample_loss_gradient = [base = objective.sample_loss_gradient, &gradient_ids](const Values& x, const Values& t) {
        gradient_ids.record(); return base(x, t);
    };
    objective.sample_loss_hessian_vector_product =
        [base = objective.sample_loss_hessian_vector_product, &hvp_ids](const Values& x, const Values& t, const Values& v) {
            hvp_ids.record(); return base(x, t, v);
        };
    return objective;
}

void test_equivalence_and_limits() {
    for (const std::size_t count : {1u, 7u, 35u, 65u}) {
        const Fixture f(count);
        const MLP before = f.network;
        for (const ObjectiveFunctions& data : {make_mean_squared_error_objective(),
                 make_binary_cross_entropy_objective(), make_softmax_cross_entropy_objective()}) {
            const auto objective = make_objective_config(data, make_l2_regularization(0.03, true));
            const double loss = batch_loss(f.network, f.batch, data);
            const double total_loss = objective_loss(f.network, f.batch, objective);
            const auto gradient = batch_gradients(f.network, f.batch, data);
            const auto total_gradient = objective_gradients(f.network, f.batch, objective);
            const auto hvp = objective_hessian_vector_product(f.network, f.batch, f.direction, objective);
            for (const std::size_t workers : {1u, 2u, 3u, 4u, 20u, 64u}) {
                const BatchExecutionOptions execution{workers};
                for (int repeat = 0; repeat < 2; ++repeat) {
                    same(loss, batch_loss(f.network, f.batch, data, execution));
                    same(total_loss, objective_loss(f.network, f.batch, objective, execution));
                    same(gradient, batch_gradients(f.network, f.batch, data, execution));
                    same(total_gradient, objective_gradients(f.network, f.batch, objective, execution));
                    same(hvp, objective_hessian_vector_product(f.network, f.batch, f.direction, objective, execution));
                }
            }
        }
        same(before, f.network);
    }
}

void test_implicit_pool_caller_thread_exit() {
    const Fixture f(35);
    const auto data = make_mean_squared_error_objective();
    const auto objective = make_objective_config(data);
    const auto loss = batch_loss(f.network, f.batch, data);
    const auto gradient = batch_gradients(f.network, f.batch, data);
    const auto hvp = objective_hessian_vector_product(f.network, f.batch, f.direction, objective);
    // Caller exit must not join cached workers from a TLS destructor. Exercise
    // both cache creation on a child thread and reuse after that thread exits.
    for (int repeat = 0; repeat < 3; ++repeat) {
        auto caller = std::async(std::launch::async, [&] {
            same(loss, batch_loss(f.network, f.batch, data, {3}));
            same(gradient, batch_gradients(f.network, f.batch, data, {3}));
            same(hvp, objective_hessian_vector_product(f.network, f.batch, f.direction, objective, {3}));
        });
        caller.get();
    }
}

void test_reduction_order_under_cancellation() {
    MLP network = make_zero_network({1, 1});
    network.layer_activations = {Activations::Linear};
    network.layers[0].weights[0] = 1.0;
    auto direction = make_zero_gradients_like(network);
    direction.layers[0].weights[0] = 1.0;
    auto data = make_mean_squared_error_objective();
    data.sample_loss = [](const Values& x, const Values& t) { return 0.5 * t[0] * x[0] * x[0]; };
    data.sample_loss_gradient = [](const Values& x, const Values& t) { return Values{t[0] * x[0]}; };
    data.sample_loss_hessian_vector_product = [](const Values&, const Values& t, const Values& v) { return Values{t[0] * v[0]}; };
    Dataset batch;
    const double coefficients[]{1e16, 1.0, -1e16, 1.0};
    for (std::size_t i = 0; i < 97; ++i) batch.push_back({{1.0}, {coefficients[i % 4]}});
    const auto objective = make_objective_config(data);
    const double loss = batch_loss(network, batch, data);
    const auto gradient = batch_gradients(network, batch, data);
    const auto hvp = objective_hessian_vector_product(network, batch, direction, objective);
    for (const std::size_t workers : {2u, 3u, 8u, 40u}) {
        same(loss, batch_loss(network, batch, data, {workers}));
        same(gradient, batch_gradients(network, batch, data, {workers}));
        same(hvp, objective_hessian_vector_product(network, batch, direction, objective, {workers}));
    }
}

void test_pool_reuse_and_serial_defaults() {
    const Fixture f(35);
    ThreadIds loss_ids, gradient_ids, hvp_ids;
    auto data = observed_objective(loss_ids, gradient_ids, hvp_ids);
    const auto objective = make_objective_config(data);
    const auto caller = std::this_thread::get_id();
    auto pool = std::make_shared<BatchExecutor>(4);
    require(pool->max_workers() == 4, "Executor must retain its configured capacity");
    const BatchExecutionOptions execution{4, pool};
    batch_loss(f.network, f.batch, data);
    require(loss_ids.take() == std::set<std::thread::id>{caller}, "Default loss must stay on caller");
    batch_gradients(f.network, f.batch, data);
    require(gradient_ids.take() == std::set<std::thread::id>{caller}, "Default gradient must stay on caller");
    objective_hessian_vector_product(f.network, f.batch, f.direction, objective);
    require(hvp_ids.take() == std::set<std::thread::id>{caller}, "Default HVP must stay on caller");
    gradient_ids.take();

    batch_loss(f.network, f.batch, data, execution);
    const auto workers = loss_ids.take();
    require(workers.size() == 4 && !workers.contains(caller), "Loss must use the requested pool workers");
    batch_gradients(f.network, f.batch, data, execution);
    require(gradient_ids.take() == workers, "Gradient must reuse the loss workers");
    objective_hessian_vector_product(f.network, f.batch, f.direction, objective, execution);
    require(hvp_ids.take() == workers, "HVP must reuse the same workers");
    gradient_ids.take();
    batch_loss(f.network, f.batch, data, {2, pool});
    require(loss_ids.take().size() == 2, "A smaller per-call budget must limit pool use");
    batch_loss(f.network, f.batch, data, {20, pool});
    require(loss_ids.take() == workers, "A budget above capacity must be clamped");
    batch_loss(f.network, f.batch, data, {1, pool});
    require(loss_ids.take() == std::set<std::thread::id>{caller}, "One worker must select serial execution");
    auto serial_pool = std::make_shared<BatchExecutor>(1);
    batch_loss(f.network, f.batch, data, {8, serial_pool});
    require(loss_ids.take() == std::set<std::thread::id>{caller}, "Capacity-one executor must run serially");

    // The convenience options also retain a pool between API calls.
    batch_loss(f.network, f.batch, data, {3});
    const auto cached_workers = loss_ids.take();
    batch_gradients(f.network, f.batch, data, {3});
    require(gradient_ids.take() == cached_workers, "Implicit executor must be reused across APIs");

    auto mutable_data = make_mean_squared_error_objective();
    mutable_data.sample_loss = [counter = 0](const Values&, const Values&) mutable { return static_cast<double>(++counter); };
    const double expected = (static_cast<double>(f.batch.size()) + 1.0) / 2.0;
    same(expected, batch_loss(f.network, f.batch, mutable_data));
    same(expected, batch_loss(f.network, f.batch, mutable_data, {1, pool}));
    same(expected, batch_loss(f.network, f.batch, mutable_data));
}

struct WorkerFailure : std::runtime_error { WorkerFailure() : std::runtime_error("worker failure") {} };
struct PayloadFailure : std::exception {
    std::shared_ptr<int> payload;
    explicit PayloadFailure(std::shared_ptr<int> value) : payload(std::move(value)) {}
};
struct ActiveCall {
    std::atomic<int>& active;
    explicit ActiveCall(std::atomic<int>& count) : active(count) { ++active; }
    ~ActiveCall() { --active; }
};

void test_failures_and_recovery() {
    const Fixture f;
    const auto data = make_mean_squared_error_objective();
    const auto objective = make_objective_config(data);
    const BatchExecutionOptions execution{4, std::make_shared<BatchExecutor>(4)};
    std::atomic<int> active{0};
    auto failing = data;
    failing.sample_loss = [base = data.sample_loss, &active](const Values& x, const Values& t) {
        ActiveCall call(active);
        if (t[0] == 1.0) throw WorkerFailure();
        return base(x, t);
    };
    throws<WorkerFailure>([&] { batch_loss(f.network, f.batch, failing, execution); });
    require(active == 0, "Every loss worker must finish before rethrow");
    failing = data;
    failing.sample_loss_gradient = [base = data.sample_loss_gradient, &active](const Values& x, const Values& t) {
        ActiveCall call(active);
        if (t[0] == 1.0) throw WorkerFailure();
        return base(x, t);
    };
    throws<WorkerFailure>([&] { batch_gradients(f.network, f.batch, failing, execution); });
    require(active == 0, "Every gradient worker must finish before rethrow");
    failing = data;
    failing.sample_loss_hessian_vector_product = [base = data.sample_loss_hessian_vector_product, &active](const Values& x, const Values& t, const Values& v) {
        ActiveCall call(active);
        if (t[0] == 1.0) throw WorkerFailure();
        return base(x, t, v);
    };
    throws<WorkerFailure>([&] { objective_hessian_vector_product(f.network, f.batch, f.direction, make_objective_config(failing), execution); });
    require(active == 0, "Every HVP worker must finish before rethrow");
    same(batch_loss(f.network, f.batch, data), batch_loss(f.network, f.batch, data, execution));
    same(batch_gradients(f.network, f.batch, data), batch_gradients(f.network, f.batch, data, execution));
    same(objective_hessian_vector_product(f.network, f.batch, f.direction, objective),
        objective_hessian_vector_product(f.network, f.batch, f.direction, objective, execution));
}

void test_exception_payloads_are_released() {
    const Fixture f(7);
    const auto pool = std::make_shared<BatchExecutor>(3);
    for (const bool explicit_pool : {false, true}) {
        const BatchExecutionOptions execution{3, explicit_pool ? pool : nullptr};
        for (int operation = 0; operation < 3; ++operation) {
            auto owner = std::make_shared<int>(42);
            const std::weak_ptr<int> observed = owner;
            auto data = make_mean_squared_error_objective();
            if (operation == 0) {
                data.sample_loss = [observed](const Values&, const Values&) -> double {
                    throw PayloadFailure(observed.lock());
                };
            } else if (operation == 1) {
                data.sample_loss_gradient = [observed](const Values&, const Values&) -> Values {
                    throw PayloadFailure(observed.lock());
                };
            } else {
                data.sample_loss_hessian_vector_product =
                    [observed](const Values&, const Values&, const Values&) -> Values {
                        throw PayloadFailure(observed.lock());
                    };
            }
            throws<PayloadFailure>([&] {
                if (operation == 0) batch_loss(f.network, f.batch, data, execution);
                else if (operation == 1) batch_gradients(f.network, f.batch, data, execution);
                else objective_hessian_vector_product(
                    f.network, f.batch, f.direction, make_objective_config(data), execution);
            });
            owner.reset();
            require(observed.expired(), "Completed failed dispatch must release exception payloads");
        }
    }
}

void test_validation_and_overflow() {
    const Fixture f;
    const auto data = make_mean_squared_error_objective();
    const auto objective = make_objective_config(data);
    throws<std::invalid_argument>([] { BatchExecutor invalid(0); });
    throws<std::invalid_argument>([&] { batch_loss(f.network, f.batch, data, {0}); });
    throws<std::invalid_argument>([&] { batch_gradients(f.network, f.batch, data, {0}); });
    throws<std::invalid_argument>([&] { objective_loss(f.network, f.batch, objective, {0}); });
    throws<std::invalid_argument>([&] { objective_gradients(f.network, f.batch, objective, {0}); });
    throws<std::invalid_argument>([&] { objective_hessian_vector_product(f.network, f.batch, f.direction, objective, {0}); });
    TrainingConfig config;
    config.execution.max_workers = 0;
    throws<std::invalid_argument>([&] { validate_training_config(config); });
    for (const std::size_t workers : {1u, 3u}) {
        throws<std::invalid_argument>([&] { batch_loss(f.network, {}, data, {workers}); });
        throws<std::invalid_argument>([&] { batch_gradients(f.network, {}, data, {workers}); });
        throws<std::invalid_argument>([&] { objective_hessian_vector_product(f.network, {}, f.direction, objective, {workers}); });
        auto malformed = f.batch;
        malformed.back().input.clear();
        throws<std::invalid_argument>([&] { batch_loss(f.network, malformed, data, {workers}); });
        throws<std::invalid_argument>([&] { batch_gradients(f.network, malformed, data, {workers}); });
        throws<std::invalid_argument>([&] { objective_hessian_vector_product(f.network, malformed, f.direction, objective, {workers}); });
    }
    MLP linear = make_zero_network({1, 1});
    linear.layer_activations = {Activations::Linear};
    auto direction = make_zero_gradients_like(linear);
    direction.layers[0].weights[0] = 1.0;
    const Dataset two{{{1.0}, {0.0}}, {{1.0}, {0.0}}};
    auto enormous = data;
    enormous.sample_loss = [](const Values&, const Values&) { return std::numeric_limits<double>::max(); };
    enormous.sample_loss_gradient = [](const Values&, const Values&) { return Values{std::numeric_limits<double>::max()}; };
    enormous.sample_loss_hessian_vector_product = [](const Values&, const Values&, const Values&) { return Values{std::numeric_limits<double>::max()}; };
    for (const std::size_t workers : {1u, 3u}) {
        throws<std::overflow_error>([&] { batch_loss(linear, two, enormous, {workers}); });
        throws<std::overflow_error>([&] { batch_gradients(linear, two, enormous, {workers}); });
        // Keep the primal gradient small so only the HVP sum overflows.
        auto hvp_data = data;
        hvp_data.sample_loss_hessian_vector_product = enormous.sample_loss_hessian_vector_product;
        throws<std::overflow_error>([&] { objective_hessian_vector_product(linear, two, direction, make_objective_config(hvp_data), {workers}); });
    }
}

void test_regularization_runs_once_on_caller() {
    const Fixture f;
    const auto data = make_mean_squared_error_objective();
    auto term = make_l2_regularization(0.1, true);
    const auto reference = make_objective_config(data, term);
    const auto caller = std::this_thread::get_id();
    int loss_calls = 0, gradient_calls = 0, hvp_calls = 0;
    term.value = [base = term.value, caller, &loss_calls](const MLP& network) {
        require(std::this_thread::get_id() == caller, "Regularization loss must run on caller");
        ++loss_calls; return base(network);
    };
    term.add_gradient = [base = term.add_gradient, caller, &gradient_calls](const MLP& network, NetworkGradients& gradient) {
        require(std::this_thread::get_id() == caller, "Regularization gradient must run on caller");
        ++gradient_calls; base(network, gradient);
    };
    term.add_hessian_vector_product = [base = term.add_hessian_vector_product, caller, &hvp_calls](const MLP& network, const NetworkTangent& tangent, NetworkGradients& hvp) {
        require(std::this_thread::get_id() == caller, "Regularization HVP must run on caller");
        ++hvp_calls; base(network, tangent, hvp);
    };
    const auto observed = make_objective_config(data, term);
    same(objective_loss(f.network, f.batch, reference), objective_loss(f.network, f.batch, observed, {4}));
    same(objective_gradients(f.network, f.batch, reference), objective_gradients(f.network, f.batch, observed, {4}));
    same(objective_hessian_vector_product(f.network, f.batch, f.direction, reference),
        objective_hessian_vector_product(f.network, f.batch, f.direction, observed, {4}));
    require(loss_calls == 1 && gradient_calls == 1 && hvp_calls == 1,
        "Regularization must be applied once after averaging samples");
}

void test_shared_executor_and_nested_calls() {
    const Fixture f(35);
    const auto data = make_mean_squared_error_objective();
    const auto objective = make_objective_config(data);
    const BatchExecutionOptions execution{4, std::make_shared<BatchExecutor>(4)};
    auto loss = std::async(std::launch::async, [&] { return batch_loss(f.network, f.batch, data, execution); });
    auto hvp = std::async(std::launch::async, [&] { return objective_hessian_vector_product(f.network, f.batch, f.direction, objective, execution); });
    same(batch_loss(f.network, f.batch, data), loss.get());
    same(objective_hessian_vector_product(f.network, f.batch, f.direction, objective), hvp.get());
    const Dataset inner{f.batch.begin(), f.batch.begin() + 7};
    auto nested = data;
    nested.sample_loss = [&](const Values&, const Values&) { return batch_loss(f.network, inner, data, execution); };
    same(batch_loss(f.network, f.batch, nested), batch_loss(f.network, f.batch, nested, execution));
}

void test_observer_preserves_parallel_training() {
    struct Observer final : TrainingObserver {
        std::thread::id caller = std::this_thread::get_id();
        Values losses;
        void on_step_begin(const OptimizerProperties& previous) override {
            require(std::this_thread::get_id() == caller, "Step began on a batch worker");
            require(previous.completed_steps == losses.size(), "Observer saw an incorrect schedule index");
        }
        void on_step_end(const TrainingStepResult& step) override {
            require(std::this_thread::get_id() == caller, "Step ended on a batch worker");
            if (step.updated) losses.push_back(step.new_loss);
        }
    };

    const Fixture f(15);
    const auto objective = make_objective_config(make_mean_squared_error_objective(), make_l2_regularization(0.01));
    const auto pool = std::make_shared<BatchExecutor>(3);
    for (const auto& spec : {make_momentum_sgd(), make_adamw(), make_lbfgs(), make_newton_cg()}) {
        auto serial = f.network, parallel = f.network;
        TrainingConfig config;
        config.max_epochs = 2;
        if (spec.supports_batch_mode(BatchMode::MiniBatch)) {
            config.batch_mode = BatchMode::MiniBatch;
            config.batch_size = 7; // Includes a one-sample tail.
            config.shuffle = true;
            config.shuffle_seed = 23;
        }
        config.gradient_clipping.global = {.max_value = 0.1, .max_norm = 0.2};
        config.gradient_clipping.groups.push_back({
            {{0, ParameterKind::Weights}, {1, ParameterKind::Biases}}, {.max_norm = 0.1}
        });
        const auto optimizer = with_cautious(spec);
        const auto expected = train(serial, f.batch, optimizer, config, objective);

        Observer observer;
        config.observer = &observer;
        config.record_history = false;
        config.execution = {3, pool};
        const auto actual = train(parallel, f.batch, optimizer, config, objective);
        same(serial, parallel);
        same(expected.losses, observer.losses);
        same(expected.final_loss, actual.final_loss);
        require(actual.losses.empty() && expected.steps == actual.steps && expected.stop_reason == actual.stop_reason,
                "Parallel observation changed training decisions or enabled history");
        require(expected.optimizer_properties.current_step_size == actual.optimizer_properties.current_step_size &&
                expected.optimizer_properties.batch_size == actual.optimizer_properties.batch_size,
                "Parallel observation changed the last accepted properties");
    }
}

void test_training_and_optimizer_propagation() {
    const Fixture f(35);
    const auto base_data = make_mean_squared_error_objective();
    const auto reference = make_objective_config(base_data, make_l2_regularization(0.01));
    NewtonCGOptions newton;
    newton.maximum_cg_iterations = 8;
    newton.line_search.maximum_trials = 12;
    LBFGSOptions lbfgs;
    lbfgs.line_search_policy = LBFGSLineSearchPolicy::ArmijoFallbackWithoutHistory;
    const OptimizerSpec optimizers[]{make_sgd(), make_adamw(), make_newton_cg(newton), make_lbfgs(lbfgs)};
    const BatchExecutionOptions execution{3, std::make_shared<BatchExecutor>(3)};
    for (std::size_t index = 0; index < 4; ++index) {
        MLP serial = f.network, parallel = serial;
        TrainingConfig config;
        config.max_iterations = 4;
        config.max_epochs.reset();
        const auto first = train(serial, f.batch, optimizers[index], config, reference);
        config.execution = execution;
        const auto second = train(parallel, f.batch, optimizers[index], config, reference);
        same(serial, parallel);
        same(first.initial_loss, second.initial_loss);
        same(first.final_loss, second.final_loss);
        same(first.losses, second.losses);
        same(first.gradient_norms, second.gradient_norms);
        same(first.parameter_changes, second.parameter_changes);
        require(first.steps == second.steps && first.stop_reason == second.stop_reason,
            "Serial and parallel training decisions must match");

        // Direct optimizer steps isolate candidate/line-search/HVP execution
        // from the trainer's initial objective evaluation.
        ThreadIds loss_ids, gradient_ids, hvp_ids;
        const auto observed = make_objective_config(observed_objective(loss_ids, gradient_ids, hvp_ids));
        const auto direct_reference = make_objective_config(base_data);
        MLP candidate = f.network;
        auto optimizer = optimizers[index].make();
        optimizer->reset(candidate);
        OptimizerContext context{candidate, f.batch, observed,
            objective_loss(candidate, f.batch, direct_reference),
            objective_gradients(candidate, f.batch, direct_reference), execution};
        optimizer->step(context);
        const auto workers = loss_ids.take();
        require(!workers.empty() && !workers.contains(std::this_thread::get_id()),
            "Candidate objective evaluations must inherit execution options");
        if (index >= 2) {
            const auto gradient_workers = gradient_ids.take();
            require(!gradient_workers.empty() && !gradient_workers.contains(std::this_thread::get_id()),
                "Line-search gradients must inherit execution options");
        }
        if (index == 2) require(!hvp_ids.take().empty(), "Newton-CG must evaluate sample HVPs on workers");
    }
    MLP serial = f.network, parallel = serial;
    TrainingConfig mini;
    mini.batch_mode = BatchMode::MiniBatch;
    mini.batch_size = 7;
    mini.shuffle = true;
    mini.shuffle_seed = 2026;
    mini.max_iterations = 7;
    mini.max_epochs.reset();
    const auto first = train(serial, f.batch, make_adamw(), mini, reference);
    mini.execution = execution;
    const auto second = train(parallel, f.batch, make_adamw(), mini, reference);
    same(serial, parallel);
    same(first.losses, second.losses);
}

} // namespace

int main() {
    try {
        test_implicit_pool_caller_thread_exit();
        test_equivalence_and_limits();
        test_reduction_order_under_cancellation();
        test_pool_reuse_and_serial_defaults();
        test_failures_and_recovery();
        test_exception_payloads_are_released();
        test_validation_and_overflow();
        test_regularization_runs_once_on_caller();
        test_shared_executor_and_nested_calls();
        test_training_and_optimizer_propagation();
        test_observer_preserves_parallel_training();
        std::cout << "[PASS] reusable batch workers, exact reductions, failures, and training\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
