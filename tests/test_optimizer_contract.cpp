#include <nablanet/nablanet.hpp>

#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nablanet;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check_parameters(const MLP& network, double weight, double bias) {
    require(std::abs(network.layers[0].weights[0] - weight) < 1e-12, "Incorrect SGD weight");
    require(std::abs(network.layers[0].biases[0] - bias) < 1e-12, "Incorrect SGD bias");
}

void test_steps(MomentumMode mode, double dampening, double w1, double b1, double w2, double b2) {
    std::vector<std::size_t> indices;
    SGDOptions options;
    options.momentum_mode = mode;
    options.momentum = 0.5;
    options.dampening = dampening;
    options.learning_rate_schedule = [&](std::size_t index) {
        indices.push_back(index);
        return index == 0 ? 0.1 : 0.2;
    };
    const auto spec = make_sgd(options);
    auto optimizer = spec.make();
    MLP network = make_zero_network({1, 1});
    const Dataset batch{{{1.0}, {0.0}}};
    bool reject_candidate = false;
    auto objective = make_objective_config();
    const auto loss = objective.data_objective.sample_loss;
    objective.data_objective.sample_loss = [&](const Values& output, const Values& target) {
        if (reject_candidate) throw std::domain_error("Rejected trial");
        return loss(output, target);
    };
    OptimizerContext context{network, batch, objective, 0.0, make_zero_gradients_like(network)};
    auto& gradient = context.current_gradient.layers[0];
    optimizer->reset(network);
    gradient.weights = {2.0};
    gradient.biases = {-4.0};
    auto first = optimizer->step(context);
    require(first.updated && first.effective_step_size == 0.1, "First step size");
    check_parameters(network, w1, b1);
    gradient.weights = {-1.0};
    gradient.biases = {3.0};
    context.current_loss = first.new_loss;
    reject_candidate = true;
    try {
        optimizer->step(context);
        throw std::runtime_error("Expected failure during candidate evaluation");
    } catch (const std::domain_error&) {}
    check_parameters(network, w1, b1);
    require(optimizer->properties().current_step_size == 0.1 && optimizer->properties().completed_steps == 1 &&
            !optimizer->properties().batch_mode, "Failed trial changed accepted state or inferred a batch mode");
    reject_candidate = false;
    const auto second = optimizer->step(context);
    require(second.updated && second.effective_step_size == 0.2, "Second step size");
    check_parameters(network, w2, b2);
    network = make_zero_network({1, 1});
    optimizer->reset(network);
    gradient.weights = {2.0};
    gradient.biases = {-4.0};
    optimizer->step(context);
    check_parameters(network, w1, b1);
    require(indices == std::vector<std::size_t>{0, 1, 1, 0}, "Schedule index after failure/reset");
}

void test_traits() {
    for (const auto* spec : {&Optimizers::SGD, &Optimizers::MomentumSGD, &Optimizers::AdaGrad,
                             &Optimizers::RMSProp, &Optimizers::Adam, &Optimizers::AdamW, &Optimizers::CAdamW}) {
        const auto& traits = spec->traits;
        require(traits.requires_gradients && !traits.requires_matrix_parameters &&
                !traits.requires_curvature_products && !traits.requires_smooth_regularizers, "First-order requirements");
        require(traits.requires_objective_reevaluation() && !traits.requires_trial_evaluations() &&
                traits.objective_reevaluation == ObjectiveReevaluation::PostUpdateLoss, "First-order evaluations");
        require(traits.supports_learning_rate_schedule && spec->supports_proximal &&
                spec->requirement == OptimizerRequirement::MiniBatchCompatible, "Scheduled step support");
        const bool sgd = spec == &Optimizers::SGD || spec == &Optimizers::MomentumSGD;
        require(traits.supports_classical_momentum == sgd && traits.supports_nesterov_momentum == sgd &&
                traits.supports_dampening == sgd, "Momentum capabilities");
        require(traits.supports_decoupled_weight_decay == (spec == &Optimizers::AdamW || spec == &Optimizers::CAdamW),
                "Weight decay capability");
    }
    for (const auto* spec : {&Optimizers::NewtonCG, &Optimizers::LBFGS}) {
        const auto& traits = spec->traits;
        require(traits.requires_gradients && !traits.requires_matrix_parameters &&
                traits.requires_smooth_regularizers && traits.requires_objective_reevaluation(), "Line-search requirements");
        require(traits.requires_trial_evaluations() && traits.objective_reevaluation == ObjectiveReevaluation::LineSearch &&
                traits.requires_curvature_products == (spec == &Optimizers::NewtonCG), "Exact HVP requirement");
        require(!traits.supports_learning_rate_schedule && !spec->supports_proximal &&
                spec->requirement == OptimizerRequirement::DeterministicFullBatch, "Line-search training support");
    }
}

void test_configuration() {
    require(Optimizers::SGD.configuration<SGDOptions>()->momentum_mode == MomentumMode::None, "Default SGD mode");
    const auto* legacy = Optimizers::MomentumSGD.configuration<SGDOptions>();
    require(legacy && legacy->momentum_mode == MomentumMode::Classical &&
            legacy->momentum == 0.5 && legacy->dampening == 0.0, "Legacy SGD configuration");
    unsigned calls = 0;
    SGDOptions options;
    options.learning_rate_schedule = [&](std::size_t) { ++calls; return 0.2; };
    options.momentum_mode = MomentumMode::Nesterov;
    options.momentum = 0.75;
    const auto spec = make_sgd(options);
    options.momentum = 0.25;
    const auto* configured = spec.configuration<SGDOptions>();
    require(configured && configured->momentum_mode == MomentumMode::Nesterov &&
            configured->momentum == 0.75 && calls == 0, "SGD option snapshot");
    require(!spec.configuration<AdamOptions>(), "Wrong option type should be absent");
    require(spec.name == spec.make()->name(), "Factory and instance names must agree");
    AdamWOptions decay;
    decay.weight_decay = 0.0;
    decay.decay_biases = true;
    auto adamw = make_adamw(decay);
    require(adamw.traits.supports_decoupled_weight_decay && adamw.configuration<AdamWOptions>()->weight_decay == 0.0 &&
            adamw.configuration<AdamWOptions>()->decay_biases, "Disabled weight decay still supported");

    require(Optimizers::AdaGrad.configuration<AdaGradOptions>() && Optimizers::RMSProp.configuration<RMSPropOptions>() &&
            Optimizers::Adam.configuration<AdamOptions>() && Optimizers::CAdamW.configuration<CAdamWOptions>() &&
            Optimizers::NewtonCG.configuration<NewtonCGOptions>() && Optimizers::LBFGS.configuration<LBFGSOptions>(),
            "Every built-in must expose its options");

    struct CustomOptions { int budget; };
    OptimizerTraits custom_traits{.requires_gradients = false, .requires_matrix_parameters = true};
    ConfiguredOptimizerFactory<CustomOptions> factory{
        {17}, [&](const CustomOptions&) { ++calls; return make_sgd().make(); }
    };
    const auto custom = make_custom_optimizer("Custom", OptimizerRequirement::MiniBatchCompatible, factory, false, custom_traits);
    require(!custom.traits.requires_gradients && custom.traits.requires_matrix_parameters &&
            !custom.traits.requires_objective_reevaluation(), "Custom declarations");
    require(custom.configuration<CustomOptions>()->budget == 17 && calls == 0, "Query must not invoke custom factory");
    const auto opaque = make_custom_optimizer("Legacy custom", OptimizerRequirement::MiniBatchCompatible,
        [] { return make_sgd().make(); });
    require(!opaque.configuration<CustomOptions>(), "Opaque custom factory has no inspectable options");
}

void test_invalid_sgd() {
    const auto invalid = [](MomentumMode mode, double momentum, double dampening) {
        SGDOptions options;
        options.momentum_mode = mode;
        options.momentum = momentum;
        options.dampening = dampening;
        try {
            make_sgd(options);
        } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Invalid SGD options accepted");
    };
    invalid(static_cast<MomentumMode>(-1), 0.5, 0.0);
    invalid(MomentumMode::None, 0.5, 0.1);
    invalid(MomentumMode::Nesterov, 0.5, 0.1);
    invalid(MomentumMode::Nesterov, 0.0, 0.0);
    invalid(MomentumMode::Classical, 1.0, 0.0);
    invalid(MomentumMode::Classical, std::numeric_limits<double>::quiet_NaN(), 0.0);
    for (double value : {-0.1, 1.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        invalid(MomentumMode::Classical, 0.5, value);
    }
}

void test_failed_gradient_norm() {
    std::vector<std::size_t> indices;
    AdaGradOptions options;
    options.learning_rate_schedule = [&](std::size_t index) {
        indices.push_back(index);
        return 0.1;
    };
    auto optimizer = make_adagrad(options).make();
    auto network = make_zero_network({1, 1});
    const Dataset batch{{{1.0}, {0.0}}};
    const auto objective = make_objective_config();
    OptimizerContext context{network, batch, objective, 0.0, make_zero_gradients_like(network)};
    optimizer->reset(network);
    auto& gradient = context.current_gradient.layers.front();
    // Each square fits in an accumulator. Their sum overflows the reported norm.
    gradient.weights = {1e154};
    gradient.biases = {1e154};
    try {
        optimizer->step(context);
        throw std::runtime_error("Expected gradient norm overflow");
    } catch (const std::overflow_error&) {}
    check_parameters(network, 0.0, 0.0);
    gradient.weights = {1.0};
    gradient.biases = {1.0};
    optimizer->step(context);
    const double first_update = -0.1 / (1.0 + options.epsilon);
    check_parameters(network, first_update, first_update);
    require(indices == std::vector<std::size_t>{0, 0}, "Failed step must preserve accumulator and index");
}
} // namespace

int main() {
    try {
        test_steps(MomentumMode::None, 0.0, -0.2, 0.4, 0.0, -0.2);
        test_steps(MomentumMode::Classical, 0.0, -0.2, 0.4, -0.2, 0.2);
        test_steps(MomentumMode::Classical, 0.25, -0.2, 0.4, -0.25, 0.35);
        test_steps(MomentumMode::Classical, 1.0, -0.2, 0.4, -0.4, 0.8);
        test_steps(MomentumMode::Nesterov, 0.0, -0.3, 0.6, -0.1, -0.1);
        test_traits();
        test_configuration();
        test_invalid_sgd();
        test_failed_gradient_norm();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
