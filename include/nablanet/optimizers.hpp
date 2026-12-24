#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <iosfwd>
#include <utility>
#include <vector>

#include "gradient_transforms.hpp"
#include "objective_functions.hpp"
#include "problem.hpp"
#include "schedules.hpp"

namespace nablanet {

enum class OptimizerRequirement {
    MiniBatchCompatible,
    DeterministicFullBatch
};

enum class BatchMode { FullBatch, MiniBatch, Stochastic };

struct BatchModeSupport {
    bool full_batch{true};
    bool mini_batch{true};
    bool stochastic{true};
};

/// Live observations. Coefficients belong to the last accepted update.
struct OptimizerProperties {
    bool cautious{};
    std::optional<double> cautious_epsilon{};
    std::optional<BatchMode> batch_mode{};
    std::optional<std::size_t> batch_size{};
    std::size_t completed_steps{};
    std::optional<double> current_step_size{};
    std::optional<double> current_momentum{};
    std::optional<double> current_weight_decay{};
    detail::AdditionalScheduleValues additional_schedule_values{};
    std::vector<GroupProperties> group_values{};
    std::span<const GroupProperties> groups() const noexcept { return group_values; }
    const GroupProperties& group(std::string_view name) const;

    /// Borrow a reported value from this snapshot. Missing values return nullptr.
    template<class Tag, class Signature>
    [[nodiscard]] const typename ScheduleKey<Tag, Signature>::value_type*
    last_schedule_value(ScheduleKey<Tag, Signature> key) const noexcept {
        if constexpr (std::is_same_v<decltype(key), ScheduleKey<schedules::MomentumTag>>)
            return current_momentum ? &*current_momentum : nullptr;
        else if constexpr (std::is_same_v<decltype(key), ScheduleKey<schedules::WeightDecayTag>>)
            return current_weight_decay ? &*current_weight_decay : nullptr;
        else
            return additional_schedule_values.find(key);
    }
};

struct OptimizerSpec;
namespace detail { struct CautiousFactory; }

/// <summary>
/// Direct data members of <c>OptimizerContext</c>:
/// <para><c>network</c> (<c>MLP</c>).</para>
/// <para><c>batch</c> (<c>const Dataset</c>).</para>
/// <para><c>objective</c> (<c>const ObjectiveConfig</c>).</para>
/// <para><c>current_loss</c> (<c>double</c>).</para>
/// <para><c>current_gradient</c> (<c>NetworkGradients</c>).</para>
/// <para><c>execution</c> (<c>BatchExecutionOptions</c>).</para>
/// </summary>
struct OptimizerContext {
    MLP& network;
    const Dataset& batch;
    const ObjectiveConfig& objective;
    double current_loss{};
    NetworkGradients current_gradient;
    BatchExecutionOptions execution{};
    std::optional<BatchMode> batch_mode{};
    // When clipping is active, the true derivative used for Wolfe tests and secant pairs.
    const NetworkGradients* unclipped_gradient{};

    const NetworkGradients& objective_gradient() const noexcept {
        return unclipped_gradient ? *unclipped_gradient : current_gradient;
    }
};

/// Objective evaluations performed by step() after receiving the current loss
/// and gradient. LineSearch uses trial evaluations to select an update.
enum class ObjectiveReevaluation { None, PostUpdateLoss, LineSearch };

/// Method requirements and optional features, independent of the options
/// chosen for a particular run. Batching and proximal support are on the spec.
struct OptimizerTraits {
    bool requires_gradients{true};
    ObjectiveReevaluation objective_reevaluation{ObjectiveReevaluation::None};
    bool requires_matrix_parameters{};
    bool requires_curvature_products{};
    bool requires_smooth_regularizers{};
    bool supports_learning_rate_schedule{};
    bool supports_classical_momentum{};
    bool supports_nesterov_momentum{};
    bool supports_dampening{};
    bool supports_decoupled_weight_decay{};
    bool supports_cautious_masking{};
    BatchModeSupport batch_modes{};
    bool supports_momentum_schedule{};
    bool supports_weight_decay_schedule{};
    bool supports_parameter_groups{};

    bool requires_objective_reevaluation() const noexcept {
        return objective_reevaluation != ObjectiveReevaluation::None;
    }

    bool requires_trial_evaluations() const noexcept {
        return objective_reevaluation == ObjectiveReevaluation::LineSearch;
    }
};

/// Borrowed for one optimizer attempt. All vectors follow problem.layout().
/// The gradient may be clipped. Use objective_gradient() for line search.
struct ProblemContext {
    OptimizationProblem& problem;
    const Values& point;
    double current_loss;
    const Values& current_gradient;
    const Values* unclipped_gradient{};
    std::optional<BatchMode> batch_mode{};
    std::optional<std::size_t> batch_size{};
    const MLP* report_model{};

    // Filled by the optimizer for one attempt. Indices follow layout order.
    std::span<const GroupProperties> groups{};
    std::span<const std::size_t> membership{};
    std::span<const std::size_t> active_steps{};
    bool mask_changed{};

    const GroupProperties& group_for(std::size_t block) const {
        if (block >= membership.size()) throw std::out_of_range("No such parameter block.");
        return groups[membership[block]];
    }

    const Values& objective_gradient() const noexcept {
        return unclipped_gradient ? *unclipped_gradient : current_gradient;
    }
    /// Evaluate before committing the candidate. Publish private buffers only after success.
    TrainingStepResult accept(Values candidate, double step_size) const;
};

enum class MomentumMode { None, Classical, Nesterov };

class Optimizer;

namespace detail {

// Keep the original virtual signatures available to existing subclasses.
// New subclasses override the _impl hooks instead. The defaults dispatch
// to the original virtuals without going back through the public entry points.
class OptimizerHooks {
protected:
    virtual void reset_impl(const MLP& network) { reset(network); }
    virtual TrainingStepResult step_impl(OptimizerContext& context) { return step(context); }

private:
    virtual void reset(const MLP&) {
        throw std::logic_error("Optimizer must implement reset_impl or reset.");
    }
    virtual TrainingStepResult step(OptimizerContext&) {
        throw std::logic_error("Optimizer must implement step_impl or step.");
    }
};

// A separate name scope lets Optimizer expose nonvirtual calls with the
// same signatures as the old overrides. This base is public for member
// pointers like &Optimizer::step, but only Optimizer can construct it.
class OptimizerCalls {
    friend class nablanet::Optimizer;
    OptimizerCalls() = default;
    ~OptimizerCalls() = default;
    void reset(const MLP& network);
    TrainingStepResult step(OptimizerContext& context);
};

} // namespace detail

class Optimizer : private detail::OptimizerHooks, public detail::OptimizerCalls {
public:
    /// <summary>
    /// Destroys an optimizer through its polymorphic interface.
    /// </summary>
    virtual ~Optimizer() = default;

    /// <summary>
    /// Returns the optimizer's stable display name.
    /// </summary>
    virtual const char* name() const noexcept = 0;

    /// Reset algorithm state, then clear observations while retaining configuration.
    using detail::OptimizerCalls::reset;

    /// Publish the result only when the algorithm accepts the update.
    using detail::OptimizerCalls::step;

    const OptimizerProperties& properties() const noexcept { return properties_; }

    /// General problem entry points keep pointers to the original step/reset unambiguous.
    bool supports_problems() const noexcept { return traits_.has_value(); }
    const OptimizerTraits& traits() const;
    OptimizerRequirement requirement() const noexcept { return requirement_; }
    bool supports_proximal() const noexcept { return proximal_; }
    void initialize(OptimizationProblem& problem);
    TrainingStepResult advance(OptimizationProblem& problem, const ClipLimits& clipping = {});
    TrainingStepResult apply(ProblemContext& context);

    /// Configuration is snapshotted at initialization. Group callback pointers
    /// remain valid until the next successful reset or initialization.
    std::span<const ParameterGroup> group_configurations() const noexcept { return groups_; }
    const ParameterGroup& group_configuration(std::string_view name) const;
    template<class Tag, class Signature>
    [[nodiscard]] const std::function<Signature>* schedule(
            std::string_view name, ScheduleKey<Tag, Signature> key) const {
        const auto& group = group_configuration(name);
        if constexpr (std::is_same_v<decltype(key), ScheduleKey<schedules::LearningRateTag>>) {
            if (group.learning_rate) return nullptr;
            if (group.learning_rate_schedule) return &group.learning_rate_schedule;
        } else if constexpr (std::is_same_v<decltype(key), ScheduleKey<schedules::MomentumTag>>) {
            if (group.momentum) return nullptr;
            if (group.momentum_schedule) return &group.momentum_schedule;
        } else if constexpr (std::is_same_v<decltype(key), ScheduleKey<schedules::WeightDecayTag>>) {
            if (group.weight_decay) return nullptr;
            if (group.weight_decay_schedule) return &group.weight_decay_schedule;
            if (bias_only(group) && !group_defaults().decay_biases) return nullptr;
        }
        return schedule(key);
    }

    /// Borrows the live callback without evaluating it. A missing or inactive
    /// schedule returns nullptr. Built-in references remain valid across reset.
    template<class Tag, class Signature>
    [[nodiscard]] const std::function<Signature>* schedule(ScheduleKey<Tag, Signature> key) const noexcept {
        ScheduleQuery query(typeid(key));
        query_schedules(query);
        return static_cast<const std::function<Signature>*>(query.callback_);
    }

protected:
    // The MLP bridge applies proximal updates outside the custom callback.
    Optimizer() : proximal_(true) {}
    explicit Optimizer(OptimizerTraits traits, bool supports_proximal = false,
                       OptimizerRequirement requirement = OptimizerRequirement::MiniBatchCompatible)
        : traits_(traits), requirement_(requirement), proximal_(supports_proximal) {}

    /// General subclasses pass traits to the constructor and override these hooks.
    struct GroupDefaults {
        MomentumMode mode{MomentumMode::None};
        double momentum{};
        std::optional<double> weight_decay{};
        bool decay_biases{};
    };
    virtual GroupDefaults group_defaults() const noexcept { return {}; }

    /// Stateless legacy MLP calls may step before an explicit reset.
    virtual bool requires_buffers() const noexcept { return false; }
    virtual void reset_problem(const ParameterLayout&) {}
    virtual TrainingStepResult step_problem(ProblemContext&);

    void reset_impl(const MLP& network) override;
    TrainingStepResult step_impl(OptimizerContext& context) override;

    void mask_direction(Values& direction, const ProblemContext& context,
                        DirectionConvention convention = DirectionConvention::Subtract) const;

    /// Match each active key with the same stored callable used for updates.
    virtual void query_schedules(ScheduleQuery&) const noexcept {}

    /// Apply to the proposed direction before trial evaluations, decay, or committing state.
    void mask_direction(NetworkGradients& direction, const NetworkGradients& gradient,
                        DirectionConvention convention = DirectionConvention::Subtract) const {
        if (properties_.cautious_epsilon)
            apply_cautious_mask(direction, gradient, *properties_.cautious_epsilon, convention);
    }

private:
    friend class detail::OptimizerCalls;
    friend struct detail::CautiousFactory;
    void reset_mlp(OptimizationProblem& problem);
    void configure(ParameterLayout layout, const std::deque<ParameterGroup>& groups);
    bool bias_only(const ParameterGroup& group) const;
    TrainingStepResult grouped_step(ProblemContext& context);
    TrainingStepResult perform(ProblemContext& context);
    void clear_observations();
    void publish(const TrainingStepResult& result, std::optional<BatchMode> mode,
                 std::optional<std::size_t> batch_size);
    std::optional<OptimizerTraits> traits_;
    OptimizerRequirement requirement_{OptimizerRequirement::MiniBatchCompatible};
    bool proximal_{};
    std::optional<ParameterLayout> layout_;
    std::vector<ParameterGroup> groups_;
    std::vector<std::size_t> membership_;
    std::vector<std::size_t> active_steps_;
    std::vector<bool> last_trainable_;
    OptimizerProperties properties_{};
};

// stores a function that creates a new optimizer instance
using OptimizerFactory = std::function<std::unique_ptr<Optimizer>()>;

namespace detail {
// Only cautious specs need to set a policy on the freshly created optimizer.
struct CautiousFactory {
    OptimizerFactory create;
    double epsilon;
    std::unique_ptr<Optimizer> operator()() const;
};
} // namespace detail

/// Keeps the inspectable options and the options used for construction in
/// one place. Custom optimizers can use this with their own options type.
template<class Options>
class ConfiguredOptimizerFactory {
public:
    using Create = std::function<std::unique_ptr<Optimizer>(const Options&)>;

    ConfiguredOptimizerFactory(Options options, Create create)
        : options_(std::move(options)), create_(std::move(create)) {
        if (!create_) throw std::invalid_argument("Optimizer factory cannot be empty.");
    }

    const Options& options() const noexcept { return options_; }
    std::unique_ptr<Optimizer> operator()() const { return create_(options_); }

private:
    friend OptimizerSpec with_cautious(OptimizerSpec, double);
    Options options_;
    Create create_;
};

/// <summary>
/// Direct data members of <c>OptimizerSpec</c>:
/// <para><c>name</c> (<c>std::string</c>).</para>
/// <para><c>requirement</c> (<c>OptimizerRequirement</c>).</para>
/// <para><c>make</c> (<c>OptimizerFactory</c>).</para>
/// <para><c>supports_proximal</c> (<c>bool</c>).</para>
/// </summary>
struct OptimizerSpec {
    std::string name;
    OptimizerRequirement requirement{
        OptimizerRequirement::MiniBatchCompatible
    };
    OptimizerFactory make;
    bool supports_proximal{ false };
    OptimizerTraits traits{};

    bool supports_batch_mode(BatchMode mode) const noexcept;
    std::optional<double> cautious_epsilon() const noexcept {
        if (const auto* factory = make.target<detail::CautiousFactory>()) return factory->epsilon;
        return std::nullopt;
    }
    bool cautious() const noexcept { return cautious_epsilon().has_value(); }

    /// Returns the factory's options without creating an optimizer or calling
    /// a schedule. Returns nullptr for another type or an opaque custom factory.
    template<class Options>
    const Options* configuration() const noexcept {
        const auto* policy = make.target<detail::CautiousFactory>();
        const auto& create = policy ? policy->create : make;
        const auto* factory = create.target<ConfiguredOptimizerFactory<Options>>();
        return factory ? &factory->options() : nullptr;
    }
};

/// Returns a copy with cautious masking enabled. The original spec is unaffected.
OptimizerSpec with_cautious(OptimizerSpec optimizer, double epsilon = 1.0);

/// With momentum, the first buffer is the full gradient. Subsequent buffers
/// are momentum * previous + (1 - dampening) * gradient. Classical SGD uses
/// the buffer directly. Nesterov uses gradient + momentum * buffer.
struct SGDOptions {
    LearningRateSchedule learning_rate_schedule{
        [](std::size_t) {
            return 0.01;
        }
    };
    MomentumMode momentum_mode{MomentumMode::None};
    double momentum{0.5};  // Used by Classical and Nesterov.
    double dampening{0.0}; // [0, 1] for Classical. Must be zero otherwise.
    Schedule<double> momentum_schedule{}; // Overrides momentum for active momentum modes.
};

/// <summary>
/// Direct data members of <c>MomentumSGDOptions</c>:
/// <para><c>learning_rate_schedule</c> (<c>LearningRateSchedule</c>).</para>
/// <para><c>momentum</c> (<c>double</c>).</para>
/// </summary>
struct MomentumSGDOptions {
    LearningRateSchedule learning_rate_schedule{
        [](std::size_t) {
            return 0.01;
        }
    };

    double momentum{ 0.5 };
    Schedule<double> momentum_schedule{};
};

/// <summary>
/// Direct data members of <c>AdaGradOptions</c>:
/// <para><c>learning_rate_schedule</c> (<c>LearningRateSchedule</c>).</para>
/// <para><c>epsilon</c> (<c>double</c>).</para>
/// </summary>
struct AdaGradOptions {
    LearningRateSchedule learning_rate_schedule{
        [](std::size_t) {
            return 0.01;
        }
    };

    double epsilon{ 1e-8 };
};

/// <summary>
/// Direct data members of <c>RMSPropOptions</c>:
/// <para><c>learning_rate_schedule</c> (<c>LearningRateSchedule</c>).</para>
/// <para><c>decay</c> (<c>double</c>).</para>
/// <para><c>epsilon</c> (<c>double</c>).</para>
/// </summary>
struct RMSPropOptions {
    LearningRateSchedule learning_rate_schedule{
        [](std::size_t) {return 0.01; }
    };
    double decay = 0.99;
    double epsilon = 1e-8;
};


/// <summary>
/// Direct data members of <c>AdamOptions</c>:
/// <para><c>learning_rate_schedule</c> (<c>LearningRateSchedule</c>).</para>
/// <para><c>beta1</c> (<c>double</c>).</para>
/// <para><c>beta2</c> (<c>double</c>).</para>
/// <para><c>epsilon</c> (<c>double</c>).</para>
/// </summary>
struct AdamOptions {
    // Default options as suggested in the original paper.
    LearningRateSchedule learning_rate_schedule{
        [](std::size_t) {return 0.001; }
    };
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
};

/// <summary>
/// Direct data members of <c>AdamWOptions</c>:
/// <para><c>learning_rate_schedule</c> (<c>LearningRateSchedule</c>).</para>
/// <para><c>beta1</c> (<c>double</c>).</para>
/// <para><c>beta2</c> (<c>double</c>).</para>
/// <para><c>epsilon</c> (<c>double</c>).</para>
/// <para><c>weight_decay</c> (<c>double</c>).</para>
/// <para><c>decay_biases</c> (<c>bool</c>).</para>
/// </summary>
struct AdamWOptions {
    LearningRateSchedule learning_rate_schedule{
        [](std::size_t) {
            return 0.001;
        }
    };

    double beta1{ 0.9 };
    double beta2{ 0.999 };
    double epsilon{ 1e-8 };

    double weight_decay{ 0.01 };
    bool decay_biases{ false };
    Schedule<double> weight_decay_schedule{}; // Overrides weight_decay when supplied.
};

/// <summary>
/// Direct data members of <c>CAdamWOptions</c>:
/// <para><c>learning_rate_schedule</c> (<c>LearningRateSchedule</c>).</para>
/// <para><c>beta1</c> (<c>double</c>).</para>
/// <para><c>beta2</c> (<c>double</c>).</para>
/// <para><c>epsilon</c> (<c>double</c>).</para>
/// <para><c>weight_decay</c> (<c>double</c>).</para>
/// <para><c>decay_biases</c> (<c>bool</c>).</para>
/// <para><c>cautious_epsilon</c> (<c>double</c>).</para>
/// </summary>
struct CAdamWOptions {
    LearningRateSchedule learning_rate_schedule{
        [](std::size_t) {
            return 0.001;
        }
    };

    double beta1{ 0.9 };
    double beta2{ 0.999 };
    double epsilon{ 1e-8 };
    double weight_decay{ 0.01 };
    bool decay_biases{ false };
    double cautious_epsilon{ 1.0 };
    Schedule<double> weight_decay_schedule{};
};

/// Selects how L-BFGS handles an Armijo-only line-search result.
enum class LBFGSLineSearchPolicy {
    StrongWolfeRequired,
    ArmijoFallbackWithoutHistory
};

/// Options for the exact-curvature damped Newton--CG reference optimizer.
/// It solves (H + damping I)p = -gradient through Hessian-vector products.
struct NewtonCGOptions {
    double damping{ 1e-3 };
    std::size_t maximum_cg_iterations{ 50 };
    double absolute_residual_tolerance{ 1e-10 };
    double relative_residual_tolerance{ 1e-4 };
    double negative_curvature_tolerance{ 1e-12 };
    WolfeParameters line_search{};
};

/// Options for deterministic full-batch L-BFGS.
struct LBFGSOptions {
    std::size_t history_size{ 10 };
    double curvature_tolerance{ 1e-10 };
    WolfeParameters line_search{};
    LBFGSLineSearchPolicy line_search_policy{LBFGSLineSearchPolicy::StrongWolfeRequired};
};

/// <summary>
/// Creates a stochastic-gradient-descent optimizer specification.
/// </summary>
OptimizerSpec make_sgd(
    SGDOptions options = {}
);

/// <summary>
/// Compatibility entry point for classical SGD with zero dampening.
/// </summary>
OptimizerSpec make_momentum_sgd(MomentumSGDOptions options = {});

/// <summary>
/// Creates an AdaGrad optimizer specification.
/// </summary>
OptimizerSpec make_adagrad(AdaGradOptions = {});

/// <summary>
/// Creates an RMSProp optimizer specification.
/// </summary>
OptimizerSpec make_rmsprop(RMSPropOptions options = {});

/// <summary>
/// Creates an Adam optimizer specification.
/// </summary>
OptimizerSpec make_adam(AdamOptions options = {});

/// <summary>
/// Creates an AdamW optimizer specification.
/// </summary>
OptimizerSpec make_adamw(AdamWOptions options = {});

/// <summary>
/// Creates a cautious AdamW optimizer specification.
/// </summary>
OptimizerSpec make_cadamw(CAdamWOptions options = {});

/// <summary>
/// Creates a damped Newton--CG optimizer specification.
/// </summary>
OptimizerSpec make_newton_cg(NewtonCGOptions options = {});

/// <summary>
/// Creates an L-BFGS optimizer specification.
/// </summary>
OptimizerSpec make_lbfgs(LBFGSOptions options = {});

namespace Optimizers {
    extern const OptimizerSpec SGD;
    extern const OptimizerSpec MomentumSGD;
    extern const OptimizerSpec AdaGrad;
    extern const OptimizerSpec RMSProp;
    extern const OptimizerSpec Adam;
    extern const OptimizerSpec AdamW;
    extern const OptimizerSpec CAdamW;
    extern const OptimizerSpec NewtonCG;
    extern const OptimizerSpec LBFGS;
}

enum class TrainingStopReason {
    NotStarted,
    MaxIterations,
    MaxEpochs,
    GradientTolerance,
    ParameterChangeTolerance,
    OptimizerStopped
};

class TrainingObserver;
struct TrainingReport;

/// Epochs are numbered from one. The last batch can have fewer samples.
struct EpochInfo {
    std::size_t epoch{};
    std::optional<std::size_t> max_epochs{};
    std::size_t sample_count{};
    std::size_t steps_per_epoch{};
};

/// Only complete passes produce a report. Loss is the sample-weighted mean
/// of accepted post-update batch losses, including any regularization.
struct EpochReport {
    std::size_t epoch{};
    std::optional<std::size_t> max_epochs{};
    std::size_t sample_count{};
    std::size_t steps{};
    double average_loss{};
    OptimizerProperties optimizer_properties{};
};

/// <summary>
/// <para>BatchMode : FullBatch, MiniBatch, or Stochastic</para>
/// <para>Batch Size : Size of Training Batch</para>
/// <para>Max Iterations (Optional) : Maximum Number of Training Iterations</para>
/// <para>Max Epochs (Optional, Default 1) : Maxmimum Number of Training Epochs (Full Passes Through Dataset)</para>
/// <para>Gradient Tolerance (Optional) : Threshold for the batch objective gradient L2 norm before clipping.</para>
/// <para>Parameter Change Tolerance (Optional) : Epsilon for Infinity Norm of Step</para>
/// <para>Shuffle (Default False) : To Shuffle Dataset or Not</para>
/// <para>Shuffle Seed (Default 0) : Seed for Shuffling</para>
/// <para>Record History (Default True) : T/F Whether to record history or not</para>
/// <para>Execution: serial by default; shared by built-in objective evaluations.</para>
/// </summary>
struct TrainingConfig {
    BatchMode batch_mode{ BatchMode::FullBatch };
    std::size_t batch_size{};

    // At least one limit must be enabled. The default is one epoch, which
    // preserves the behavior of the original training scaffold.
    std::optional<std::size_t> max_iterations{};
    std::optional<std::size_t> max_epochs{ 1 };

    std::optional<double> gradient_tolerance{};
    std::optional<double> parameter_change_tolerance{};

    bool shuffle{ false };
    std::uint32_t shuffle_seed{ 0 };
    bool record_history{ true };
    // Passed through all built-in optimizer, line-search, and HVP evaluations.
    BatchExecutionOptions execution{};
    GradientClipping gradient_clipping{};
    // Optional, borrowed for the synchronous duration of train(). See train.hpp.
    TrainingObserver* observer{};
    // One switch gates both the borrowed observer and all six direct hooks.
    bool observer_enabled{true};
    // Optional callbacks run after the corresponding observer method.
    std::function<void()> on_training_begin{};
    std::function<void(const EpochInfo&)> on_epoch_begin{};
    std::function<void(const OptimizerProperties&)> on_step_begin{};
    std::function<void(const TrainingStepResult&)> on_step_end{};
    std::function<void(const EpochReport&)> on_epoch_end{};
    std::function<void(const TrainingReport&)> on_training_end{};
};

/// <summary>
/// <para>Completed: T/F did training complete?</para>
/// <para>Stop Reason: TrainingStopReason</para>
/// <para>Optimizer Name: String associated with Optimizer</para>
/// <para>Epochs Completed: Number of epochs completed</para>
/// <para>Steps: Number of steps taken</para>
/// <para>Initial Loss: The initial loss</para>
/// <para>Final Loss: The final loss after training</para>
/// <para>Final Gradient Norm: The L2 norm of the last batch gradient, measured before clipping.</para>
/// <para>Final Parameter Change: The final change in parameter</para>
/// <para>Losses: One post-update batch loss per accepted step when history is enabled.</para>
/// <para>Gradient Norms: Vector of the Gradient Norms</para>
/// <para>Parameter Changes: Vector of the Parameter Changes</para>
/// </summary>
struct TrainingReport {
    bool completed{};
    TrainingStopReason stop_reason{ TrainingStopReason::NotStarted };
    std::string optimizer_name;
    std::size_t epochs_completed{};
    std::size_t steps{};

    double initial_loss{};
    double final_loss{};
    double final_gradient_norm{};
    double final_parameter_change{};

    std::vector<double> losses;
    std::vector<double> gradient_norms;
    std::vector<double> parameter_changes;
    OptimizerProperties optimizer_properties{};
    std::vector<std::optional<double>> step_sizes;
};

/// <summary>
/// Creates a validated specification for a caller-provided optimizer factory.
/// </summary>
OptimizerSpec make_custom_optimizer(
    std::string name,
    OptimizerRequirement requirement,
    OptimizerFactory factory,
    bool supports_proximal = false,
    OptimizerTraits traits = {}
);

/// <summary>
/// Validates an optimizer specification and its factory callback.
/// </summary>
void validate_optimizer_spec(
    const OptimizerSpec& optimizer
);

/// <summary>
/// Validates the stopping, batching, and shuffle settings for training.
/// </summary>
void validate_training_config(
    const TrainingConfig& config
);

/// <summary>
/// Writes a human-readable training report to an output stream.
/// </summary>
std::ostream& operator<<(std::ostream& output, const TrainingReport& report);

/// <summary>
/// Converts a training stop reason to a display string.
/// </summary>
std::string trainingStopReasonToString(TrainingStopReason reason);

} // namespace nablanet
