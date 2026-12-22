#include <nablanet/nablanet.hpp>

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace nablanet;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double actual, double expected, const char* message) {
    check(std::abs(actual - expected) < 1e-11, message);
}

MLP linear() {
    auto network = make_zero_network({1, 1});
    network.layer_activations = {Activations::Linear};
    return network;
}

const Dataset sample{{{1}, {1}}};
const auto mse = make_objective_config(make_mean_squared_error_objective());

void test_training_order() {
    const Dataset batch{{{1}, {5}}, {{1}, {-3}}};
    SGDOptions options;
    options.learning_rate_schedule = [](std::size_t) { return 0.1; };
    TrainingConfig config;
    config.gradient_clipping.global.max_value = 1;
    config.gradient_tolerance = 1.5;
    auto network = linear();
    const auto report = train(network, batch, make_sgd(options), config, mse);
    // Per-sample clipping would cancel the two gradients. The raw mean is (-2,-2).
    check(report.steps == 1, "Stopping must use the raw norm");
    near(network.layers[0].weights[0], 0.1, "Clip after averaging");
    near(network.layers[0].biases[0], 0.1, "Bias clip");
    near(report.gradient_norms[0], std::sqrt(8.0), "Report raw norm");

    network = linear();
    network.layers[0].weights[0] = 2;
    const Dataset zero_input{{{0}, {0}}};
    auto regularized = make_objective_config(make_mean_squared_error_objective(), make_l2_regularization(1));
    regularized.regularizers.push_back(make_l1_regularization(0.5, false, L1Method::Proximal));
    const auto reg = train(network, zero_input, make_sgd(options), config, regularized);
    // L2 gives g=4. SGD subtracts 0.1 * clip(4); prox then subtracts 0.05.
    near(network.layers[0].weights[0], 1.85, "Regularization, clipping and proximal order");
    near(reg.final_loss, objective_loss(network, zero_input, regularized), "Post-proximal loss");
}

void test_batch_and_step_queries() {
    std::size_t calls = 0;
    SGDOptions options;
    options.learning_rate_schedule = [&](std::size_t index) { ++calls; return 0.1 * (1 + index); };
    const auto plain = make_sgd(options);
    const auto spec = with_cautious(plain, 0.5);
    check(spec.traits.supports_cautious_masking && spec.cautious() && !plain.cautious(), "Cautious spec copy");
    check(spec.configuration<SGDOptions>() && calls == 0, "Options query evaluated schedule");
    const Dataset batch{{{1}, {1}}, {{1}, {1}}, {{1}, {1}}};
    for (auto mode : {BatchMode::FullBatch, BatchMode::MiniBatch, BatchMode::Stochastic}) {
        TrainingConfig config;
        config.batch_mode = mode;
        config.batch_size = mode == BatchMode::MiniBatch ? 2 : 0;
        auto network = linear();
        const auto before = calls;
        const auto report = train(network, batch, spec, config, mse);
        const auto& p = report.optimizer_properties;
        check(p.cautious && p.cautious_epsilon == 0.5 && p.batch_mode == mode, "Configured properties");
        check(p.batch_size == (mode == BatchMode::FullBatch ? 3u : 1u), "Tail batch size");
        check(p.completed_steps == report.steps && calls - before == report.steps, "Schedule count");
        check(p.current_step_size == report.step_sizes.back() && report.step_sizes.size() == report.steps,
              "Accepted rates in history");
        near(*p.current_step_size, 0.1 * report.steps, "Last scheduled rate");
    }
    auto network = linear();
    TrainingConfig config;
    config.record_history = false;
    const auto no_history = train(network, batch, spec, config, mse);
    check(no_history.step_sizes.empty() && no_history.optimizer_properties.current_step_size == 0.1,
          "Live rate without history");
    config.gradient_tolerance = 100;
    const auto stopped = train(network, batch, spec, config, mse);
    check(stopped.steps == 0 && stopped.optimizer_properties.cautious &&
          stopped.optimizer_properties.batch_mode == BatchMode::FullBatch &&
          !stopped.optimizer_properties.current_step_size, "No rate before first acceptance");
}

void test_first_order_masks() {
    // All coordinates agree on the first step. Two parameters / (two active + one).
    for (const auto& spec : {make_sgd(), make_momentum_sgd(), make_sgd({.momentum_mode = MomentumMode::Nesterov}),
                             make_adagrad(), make_rmsprop(), make_adam(), make_adamw()}) {
        auto run = [&](const OptimizerSpec& variant) {
            auto network = linear();
            auto opt = variant.make();
            opt->reset(network);
            OptimizerContext context{network, sample, mse, 1, objective_gradients(network, sample, mse)};
            check(opt->step(context).updated, "First-order update");
            return network.layers[0].weights[0];
        };
        near(run(with_cautious(spec)), (2.0 / 3.0) * run(spec), "First-order direction ignored masking");
    }
}

void test_cadamw_compatibility() {
    CAdamWOptions old;
    old.learning_rate_schedule = [](std::size_t) { return 0.1; };
    old.weight_decay = 0.3;
    old.decay_biases = true;
    old.cautious_epsilon = 0.75;
    AdamWOptions ordinary{old.learning_rate_schedule, old.beta1, old.beta2, old.epsilon, old.weight_decay, true};
    const auto legacy = make_cadamw(old);
    check(legacy.cautious() && legacy.configuration<CAdamWOptions>()->cautious_epsilon == 0.75, "Legacy options");
    const auto changed = with_cautious(legacy, 0.25);
    check(changed.configuration<CAdamWOptions>()->cautious_epsilon == 0.25 && changed.cautious_epsilon() == 0.25 &&
          legacy.cautious_epsilon() == 0.75, "Reconfigured CAdamW snapshot");
    const auto generic = with_cautious(make_adamw(ordinary), 0.75);
    const auto run = [&](const OptimizerSpec& spec) {
        auto network = linear();
        network.layers[0].weights[0] = network.layers[0].biases[0] = 2;
        auto instance = spec.make();
        instance->reset(network);
        OptimizerContext ctx{network, sample, mse, 0, {{{{1}, {1}}}}};
        instance->step(ctx);
        const double weight = network.layers[0].weights[0];
        const double bias = network.layers[0].biases[0];
        ctx.current_gradient = {{{{-0.1}, {0}}}};
        instance->step(ctx);
        near(network.layers[0].weights[0], weight * 0.97, "Masked weight still decays");
        near(network.layers[0].biases[0], bias * 0.97, "Masked bias still decays");
        ctx.current_gradient = {{{{1}, {-1}}}};
        instance->step(ctx);
        return network.layers[0];
    };
    const auto a = run(legacy), b = run(generic);
    check(a.weights == b.weights && a.biases == b.biases, "Legacy and composed AdamW diverged");
}

void test_line_search() {
    for (const auto& base : {make_lbfgs(), make_newton_cg()}) {
        check(base.supports_batch_mode(BatchMode::FullBatch) && !base.supports_batch_mode(BatchMode::MiniBatch) &&
              !base.supports_batch_mode(BatchMode::Stochastic), "Deterministic batch support");
        const auto run = [&](const OptimizerSpec& spec) {
            auto network = linear();
            const auto raw = objective_gradients(network, sample, mse);
            OptimizerContext ctx{network, sample, mse, 1, raw, {}, BatchMode::FullBatch, &raw};
            clip_gradients(ctx.current_gradient, {{.max_value = 1}, {}});
            auto instance = spec.make();
            instance->reset(network);
            const auto step = instance->step(ctx);
            check(step.updated && step.effective_step_size == step.line_search.step_size, "Line-search acceptance");
            const double size = *step.effective_step_size;
            const double dw = network.layers[0].weights[0] / size, db = network.layers[0].biases[0] / size;
            near(step.line_search.initial_directional_derivative,
                 raw.layers[0].weights[0] * dw + raw.layers[0].biases[0] * db, "Wolfe slope at accepted direction");
            ctx.current_gradient = make_zero_gradients_like(network);
            check(!instance->step(ctx).updated && instance->properties().current_step_size == size &&
                  instance->properties().completed_steps == 1, "Rejected step changed live properties");
            instance->reset(network);
            check(!instance->properties().current_step_size && instance->properties().completed_steps == 0 &&
                  instance->properties().cautious == spec.cautious(), "Reset live properties");
            return dw;
        };
        near(run(with_cautious(base)), (2.0 / 3.0) * run(base), "Mask before Wolfe trials");
    }
}

class CustomDirection final : public Optimizer {
public:
    const char* name() const noexcept override { return "Custom"; }
private:
    void reset_impl(const MLP& network) override { validate_network(network); }
    TrainingStepResult step_impl(OptimizerContext& ctx) override {
        auto direction = ctx.current_gradient;
        direction.layers[0].weights[0] *= -1;
        mask_direction(direction, ctx.current_gradient);
        apply_gradient(ctx.network, direction, 0.1);
        TrainingStepResult result;
        result.updated = true;
        return result; // Custom methods may omit an effective size.
    }
};

void test_direct_optimizer() {
    CustomDirection optimizer;
    auto network = linear();
    optimizer.reset(network);
    OptimizerContext ctx{network, sample, mse, 1, objective_gradients(network, sample, mse)};
    ctx.batch_mode = BatchMode::Stochastic;
    const auto& state = optimizer.properties();
    optimizer.step(ctx);
    check(state.completed_steps == 1 && state.batch_mode == BatchMode::Stochastic && state.batch_size == 1,
          "Directly constructed optimizer did not publish its step");
    try {
        optimizer.reset(MLP{});
        throw std::runtime_error("Expected reset failure");
    } catch (const std::invalid_argument&) {}
    check(state.completed_steps == 1 && state.batch_size == 1, "Failed reset discarded accepted observations");
    optimizer.reset(network);
    check(state.completed_steps == 0 && !state.batch_mode && !state.batch_size, "Direct reset retained observations");
}

void test_original_optimizer_overrides() {
    // This class uses the public virtual signatures from before the introduction
    // of reset_impl/step_impl. It must see the same state as its caller.
    struct Original final : Optimizer {
        const char* name() const noexcept override { return "Original"; }
        void reset(const MLP& network) override { validate_network(network); }
        TrainingStepResult step(OptimizerContext& ctx) override {
            if (ctx.batch.empty()) throw std::invalid_argument("No batch");
            TrainingStepResult result;
            result.updated = ctx.current_loss > 0;
            result.new_loss = ctx.current_loss;
            const auto index = properties().completed_steps;
            result.effective_step_size = 0.25 / (1 + index);
            result.record_schedule_value(schedules::learning_rate, *result.effective_step_size);
            return result;
        }
    };

    auto network = linear();
    OptimizerContext ctx{network, sample, mse, 1, objective_gradients(network, sample, mse)};
    ctx.batch_mode = BatchMode::Stochastic;
    Original original;
    original.reset(network);
    check(original.step(ctx).updated, "Original concrete calls must still work");
    Optimizer& base = original;
    void (Optimizer::*reset)(const MLP&) = &Optimizer::reset;
    (base.*reset)(network);
    const auto& live = base.properties();
    check(std::invoke(&Optimizer::step, base, ctx).updated && live.completed_steps == 1 &&
          live.current_step_size == 0.25 && live.batch_mode == BatchMode::Stochastic && live.batch_size == 1,
          "Original step was not recorded once");
    ctx.current_loss = 0;
    check(!base.step(ctx).updated && live.completed_steps == 1 && live.current_step_size == 0.25,
          "Rejected original step changed observations");
    try {
        const Dataset empty;
        OptimizerContext invalid{network, empty, mse, 1, {}};
        base.step(invalid);
        throw std::runtime_error("Original step exception was swallowed");
    } catch (const std::invalid_argument&) {}
    try {
        base.reset(MLP{});
        throw std::runtime_error("Original reset exception was swallowed");
    } catch (const std::invalid_argument&) {}
    ctx.current_loss = 1;
    check(base.step(ctx).updated && live.completed_steps == 2 && live.current_step_size == 0.125,
          "Retry after original override failure used the wrong index");
    base.reset(network);
    check(!live.completed_steps && !live.current_step_size && !live.last_schedule_value(schedules::learning_rate),
          "Original reset retained accepted values");

    const auto spec = make_custom_optimizer("Original", OptimizerRequirement::MiniBatchCompatible,
        [] { return std::make_unique<Original>(); });
    TrainingConfig config;
    config.max_iterations = 2;
    config.max_epochs = 3;
    const auto report = train(network, sample, spec, config, mse);
    const auto* rate = report.optimizer_properties.last_schedule_value(schedules::learning_rate);
    check(report.stop_reason == TrainingStopReason::MaxIterations && report.steps == 2 &&
          report.step_sizes.size() == 2 && report.step_sizes[0] == 0.25 && report.step_sizes[1] == 0.125 &&
          rate && *rate == 0.125, "Original optimizer lost accepted steps during training");
}

void test_missing_optimizer_hooks() {
    struct Incomplete final : Optimizer {
        const char* name() const noexcept override { return "Incomplete"; }
    } instance;
    auto network = linear();
    OptimizerContext ctx{network, sample, mse, 1, objective_gradients(network, sample, mse)};
    try {
        instance.reset(network);
        throw std::runtime_error("Missing reset hook silently accepted");
    } catch (const std::logic_error&) {}
    try {
        instance.step(ctx);
        throw std::runtime_error("Missing step hook silently accepted");
    } catch (const std::logic_error&) {}
    check(instance.properties().completed_steps == 0, "Missing hooks changed accepted state");
}

void test_custom_policy() {
    OptimizerTraits traits;
    traits.supports_cautious_masking = true;
    traits.batch_modes = {false, true, false};
    auto spec = with_cautious(make_custom_optimizer("Custom", OptimizerRequirement::MiniBatchCompatible,
        [] { return std::make_unique<CustomDirection>(); }, false, traits));
    TrainingConfig config;
    auto network = linear();
    try {
        train(network, sample, spec, config, mse);
        throw std::runtime_error("Custom mode restrictions ignored");
    } catch (const std::invalid_argument&) {}
    config.batch_mode = BatchMode::MiniBatch;
    config.batch_size = 1;
    const auto report = train(network, sample, spec, config, mse);
    near(network.layers[0].weights[0], 0, "Custom contrary coordinate");
    near(network.layers[0].biases[0], 0.2, "Custom agreeing coordinate");
    check(report.optimizer_properties.batch_mode == BatchMode::MiniBatch &&
          !report.optimizer_properties.current_step_size && !report.step_sizes.front(), "Unknown custom rate");
    traits.supports_cautious_masking = false;
    try {
        with_cautious(make_custom_optimizer("Opaque", OptimizerRequirement::MiniBatchCompatible,
            [] { return std::make_unique<CustomDirection>(); }, false, traits));
        throw std::runtime_error("Undeclared custom masking silently accepted");
    } catch (const std::invalid_argument&) {}
}

void test_large_raw_wolfe_derivative() {
    auto functions = make_mean_squared_error_objective();
    functions.sample_loss = [](const Values& output, const Values&) { return 1e175 * output[0]; };
    functions.sample_loss_gradient = [](const Values&, const Values&) { return Values{1e175}; };
    const auto objective = make_objective_config(functions);
    LBFGSOptions options;
    options.line_search_policy = LBFGSLineSearchPolicy::ArmijoFallbackWithoutHistory;
    options.line_search.maximum_trials = 1;
    TrainingConfig config;
    config.gradient_clipping.global.max_value = 2;
    auto network = linear();
    const Dataset intercept{{{0}, {0}}};
    const auto report = train(network, intercept, with_cautious(make_lbfgs(options)), config, objective);
    check(report.steps == 1 && report.final_gradient_norm == 1e175, "Clipped Wolfe step with large raw norm");
    near(network.layers[0].biases[0], -2, "Large raw Wolfe direction");
}

void test_clipped_secant_pair() {
    auto network = linear();
    const Dataset intercept{{{0}, {1}}};
    LBFGSOptions options;
    options.line_search.maximum_step = 0.5;
    TrainingConfig config;
    config.max_epochs = 2;
    config.gradient_clipping.global.max_value = 1;
    const auto report = train(network, intercept, with_cautious(make_lbfgs(options)), config, mse);
    // First bias displacement is 0.5. The true derivative changes from -2 to -1,
    // so the second inverse-Hessian scale is 0.5. Two clipped gradients would
    // have yielded a zero secant difference.
    check(report.steps == 2, "Second clipped L-BFGS step");
    near(network.layers[0].biases[0], 0.75, "L-BFGS history must use true derivative differences");
}

void test_zero_masked_search_direction() {
    for (const auto& spec : {make_lbfgs(), make_newton_cg()}) {
        auto network = linear();
        const Dataset tiny{{{0}, {1e-100}}};
        const auto report = train(network, tiny, with_cautious(spec, std::numeric_limits<double>::max()), {}, mse);
        check(report.steps == 0 && report.stop_reason == TrainingStopReason::OptimizerStopped &&
              !report.optimizer_properties.current_step_size, "A zero search direction must stop before a trial");
    }
}

void test_lbfgs_restart_preserves_count() {
    auto network = linear();
    const Dataset batch{{{1}, {1.5}}, {{3}, {0.5}}};
    LBFGSOptions options;
    options.line_search.maximum_step = 0.25;
    auto optimizer = make_lbfgs(options).make();
    optimizer->reset(network);
    const auto update = [&](ParameterKind disabled) {
        const auto raw = objective_gradients(network, batch, mse);
        OptimizerContext ctx{network, batch, mse, objective_loss(network, batch, mse), raw, {}, BatchMode::FullBatch, &raw};
        GradientClipping clip;
        clip.groups.push_back({{{0, disabled}}, {.max_value = 0}});
        clip_gradients(ctx.current_gradient, clip);
        check(optimizer->step(ctx).updated, "Expected a Wolfe update");
    };
    // The first secant pair is s=(0,0.5), y=(2,1). Applying its inverse
    // approximation to (1,0) gives (0.1,-0.2), uphill for the true (-1,-1)
    // gradient. The solver must restart from (1,0) without resetting the run.
    update(ParameterKind::Weights);
    update(ParameterKind::Biases);
    // Along the restarted direction the loss is 0.5 - a + 5a^2, so the
    // initial trial at a=0.25 increases the loss. Backtracking accepts 0.125.
    near(network.layers[0].weights[0], 0.125, "Restarted weight displacement");
    near(network.layers[0].biases[0], 0.5, "Restarted bias displacement");
    check(optimizer->properties().completed_steps == 2, "L-BFGS history restart erased accepted steps");
}
} // namespace

int main() {
    try {
        test_training_order();
        test_batch_and_step_queries();
        test_first_order_masks();
        test_cadamw_compatibility();
        test_line_search();
        test_large_raw_wolfe_derivative();
        test_clipped_secant_pair();
        test_lbfgs_restart_preserves_count();
        test_zero_masked_search_direction();
        test_direct_optimizer();
        test_original_optimizer_overrides();
        test_missing_optimizer_hooks();
        test_custom_policy();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
