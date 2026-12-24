# NablaNet

NablaNet is a dependency-free C++20 optimization and multilayer-perceptron library written
from first principles. The code uses the MIT license. The public API and
test suite are designed to make model construction, objectives,
optimization, and curvature methods inspectable.

The initial `0.x` series is static-library only. It provides dense MLPs,
configurable activations and initializers, binary/softmax objectives, MSE,
regularization, SGD through AdamW/CAdamW, deterministic training, exact
Hessian-vector products, Newton-CG, and L-BFGS.

## Bundled datasets

All three calls work offline from any directory, including after installation.
Link `NablaNet::NablaNet` and include the public umbrella header.

```cpp
#include <nablanet/nablanet.hpp>

int main() {
    using namespace nablanet;
    auto power = load_power_plant();
    auto letters = load_letter_recognition();
    auto heat = load_heat_equation();
}
```

| Dataset | Contents | Runnable example |
| --- | --- | --- |
| Power Plant | 9,568 rows, 4 inputs, electrical output in MW | [Regression](examples/power_plant.cpp) |
| Letter Recognition | 20,000 rows, 16 inputs, 26 classes | [Classification](examples/letter_recognition.cpp) |
| Heat | 10,000 supervised points plus conditions, collocation points and a clean grid | [Supervised field regression](examples/heat_equation.cpp) |
| Generated equations | Analytical `Heat1D`, `BurgersTravelingWave1D`, `ExponentialDecayODE`, `UnderdampedOscillatorODE` and exact grid transitions for `OrnsteinUhlenbeckSDE` and `GeometricBrownianMotionSDE` | [Presets, paths and noise](examples/equations.cpp) |

The two tables return `TabularDataset` with raw `.samples` in source order.
Heat returns `EquationDataset` with trainable `.observations` and a separate
`.reference` grid. Choose a preset or pass its physical parameters directly.

```cpp
#include <nablanet/nablanet.hpp>
#include <random>

int main() {
    using namespace nablanet;
    GenerationOptions options;
    options.noise_seed = 123;
    options.observation_noise = Noise::builtin(NoiseKind::Gaussian, 0.02);
    auto wave = generate_equation(EquationKind::BurgersTravelingWave1D, options);

    options.observation_noise = Noise::custom(
        [d = std::student_t_distribution<double>{5}](NoiseRng& rng) mutable -> double {
            return 0.02 * d(rng);
        });
    auto heat = generate_equation(HeatParameters{.alpha = 0.2}, options);
}
```

A custom law needs only a copyable callable returning the final additive error.
It requires no metadata, subclass, registration, enum change or library edit.
Here `0.02` is the Gaussian standard deviation and a scale multiplier for
Student-t. [The dataset guide](docs/datasets.md) covers sampling, splitting,
training-only preprocessing, process noise and measurement noise.

**Data credits.** Pınar Tüfekci and Heysem Kaya created
[Combined Cycle Power Plant](https://doi.org/10.24432/C5002N). NablaNet
converts one complete worksheet to CSV. David Slate created
[Letter Recognition](https://doi.org/10.24432/C5ZP40). Its original table
is embedded unchanged and the loader encodes A–Z as 0–25. Both datasets
come from the UCI Machine Learning Repository under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See [dataset credits and modification notices](DATASET_CREDITS.md).
The equation benchmarks are generated independently from the models in the guide.

## Requirements

- CMake 3.21 or newer (CTest is distributed with CMake).
- A C++20 compiler. On Windows, Visual Studio 2026 with the Desktop
  development with C++ workload is supported.
- No third-party C++ dependencies.

## Build and test

Run these commands from the repository root.

### Windows and Visual Studio 2026

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 `
  -DBUILD_TESTING=ON `
  -DNABLANET_BUILD_EXAMPLES=ON

cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

### Linux, macOS, or another single-configuration generator

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON \
  -DNABLANET_BUILD_EXAMPLES=ON

cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Focused objective checks are available with:

```sh
ctest --test-dir build -L Objectives --output-on-failure
```

### Check multiple compilers

Run these commands from the repository root. The first builds and links
everything. The second also runs CTest and an application that uses the
installed library. Tests run by default if you omit `-DRUN_TESTS`.

```sh
cmake -DRUN_TESTS=OFF -P cmake/CheckCompilers.cmake
cmake -DRUN_TESTS=ON -P cmake/CheckCompilers.cmake
```

The default run requires GCC (Release), Clang (Debug) and Ninja. On Windows
it also checks MSVC (x64 Release) when the Visual Studio C++ tools are
detected. Each compiler has its own directory under `build/compilers/`.

Use `-DONLY=msvc`, `-DONLY=gcc` or `-DONLY=clang` to require just one
compiler. For example, to run the MSVC tests in regular PowerShell with
Visual Studio or Build Tools and the Desktop development with C++ workload,
use a CMake version that supports the installed Visual Studio generator.

```powershell
cmake -DONLY=msvc -DRUN_TESTS=ON -P cmake/CheckCompilers.cmake
```

You can supply compiler paths before `-P`. In a Visual Studio Developer
PowerShell session you can also select `cl.exe` directly using Ninja.

```powershell
cmake "-DGXX=C:/Tools/bin/g++.exe" "-DCLANGXX=C:/Tools/bin/clang++.exe" -DRUN_TESTS=ON -P cmake/CheckCompilers.cmake
cmake -DONLY=msvc "-DMSVC_CXX=$((Get-Command cl.exe).Source)" -DRUN_TESTS=ON -P cmake/CheckCompilers.cmake
```

### Serial performance baseline

With `NABLANET_BUILD_EXAMPLES=ON`, the `nablanet_concurrency_benchmark` target
measures serial `batch_loss` on a fixed-seed `{16, 32, 1}` network and 8,192
generated samples. Each sample has 16 inputs in `[-1, 1]` and one binary target.
Before timing, it also checks that combining four equal ranges or three
unequal ranges matches the serial batch loss within `1e-12`. These checks
evaluate the ranges sequentially. Network construction, sample generation,
partition checks, and three warmup calls are outside the measured region;
only the following 20 loss calls and checksum accumulation are timed.

After configuring the build as shown above, build and run on Windows with
the Visual Studio generator:

```powershell
cmake --build build --config Release --target nablanet_concurrency_benchmark
.\build\Release\nablanet_concurrency_benchmark.exe
```

For a single-configuration Release build:

```sh
cmake --build build --target nablanet_concurrency_benchmark
./build/nablanet_concurrency_benchmark
```

The output includes average milliseconds per call, the batch loss, and the
sum of the 20 timed losses. Compare later parallel versions using the same
network, samples, compiler, build configuration, and machine. Fixed seeds
reproduce inputs and parameters within the same toolchain; standard-library
random distributions can differ between toolchains. Timing varies with
system load, so the measured average is a baseline rather than a pass/fail
threshold. The benchmark uses synthetic data and does not train the network.

## Use from CMake

Install the static library to a prefix:

```powershell
cmake --install build --config Release --prefix "$PWD/install"
```

Then consume the exported package from another CMake project:

```cmake
find_package(NablaNet CONFIG REQUIRED)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE NablaNet::NablaNet)
```

The public umbrella header is `<nablanet/nablanet.hpp>`, and all public C++
symbols live in `namespace nablanet`:

```cpp
#include <nablanet/nablanet.hpp>

const nablanet::MLP network = nablanet::make_mlp({2, 3, 1}, 7);
```

## Training events and evaluation

For a classification problem with one-hot training targets, pass your existing
model and dataset to `make_problem`. The [letter example](examples/letter_recognition.cpp)
also shows how to prepare the inputs and evaluate the original integer labels.

```cpp
using namespace nablanet;
auto problem = make_problem(model, training,
    make_objective_config(make_softmax_cross_entropy_objective()));

TrainingConfig config;
config.batch_mode = BatchMode::MiniBatch;
config.batch_size = 128;
config.max_epochs = 20;
config.shuffle = true;
config.shuffle_seed = 42;
config.on_epoch_end = epoch_logger(std::cout);

const auto training_report = train(problem, make_adamw(), config);
const auto scores = evaluate(problem, test, Metrics::MulticlassClassification);
scores.print("Test");
const double accuracy = scores.get(Metrics::Accuracy); // Fraction in [0, 1]
```

### Callbacks and observers

Observation is enabled by default and silent until you register a callback
or observer. Set `config.observer_enabled = false` to silence both for a run
without clearing them or changing `record_history`. The logger prints the
sample-weighted mean of accepted post-update batch losses and the last
accepted rate and decay for each active group. Use `epoch_logger(std::cout, 5)`
to print every fifth epoch and the configured final epoch.

For custom output, pass a formatter first. It receives the selected stream
and the complete epoch report. This example prints CSV rows for the epoch,
total accepted steps and mean loss.

```cpp
auto csv = [](std::ostream& out, const nablanet::EpochReport& epoch) {
    out << epoch.epoch << ','
        << epoch.optimizer_properties.completed_steps << ','
        << epoch.average_loss << '\n';
};
config.on_epoch_end = nablanet::epoch_logger(csv, std::cout, 5);
```

Both overloads default to every epoch and always include the configured
final epoch. The formatter supplies its own separators and line ending.
You can use a lambda, a function or a named `nablanet::EpochFormatter`.
The logger stores the callable by value and borrows the stream. Keep the
stream and any referenced captures alive through training.

```cpp
config.on_step_end = [](const TrainingStepResult& step) {
    if (step.updated) std::cout << step.new_loss << '\n';
};

// Replace the logger with validation at each completed epoch.
// Reserve the test set for final evaluation.
config.on_epoch_end = [&](const EpochReport& epoch) {
    const auto scores = evaluate(problem, validation, {Metrics::Accuracy});
    std::cout << epoch.epoch << "  " << epoch.average_loss
              << "  validation accuracy " << scores.get(Metrics::Accuracy) << '\n';
};
```

| TrainingConfig hook | Argument | When it runs |
|---|---|---|
| `on_training_begin` | None | After validation and optimizer initialization |
| `on_epoch_begin` | `const EpochInfo&` | Before each dataset pass, numbered from 1 |
| `on_step_begin` | `const OptimizerProperties&` | Just before an optimizer attempt |
| `on_step_end` | `const TrainingStepResult&` | After each attempt, including rejections |
| `on_epoch_end` | `const EpochReport&` | After the final accepted batch in a pass |
| `on_training_end` | `const TrainingReport&` | At normal completion, including early stops |

`EpochReport::average_loss` uses each batch's size, so a short final batch has
proportionally less influence. Use `evaluate` to measure the whole dataset at
one fixed set of parameters. A partial epoch produces no end event.
`minimize` has no dataset passes and emits no epoch events.

Existing `TrainingObserver` subclasses can override the same six events.
Set `config.observer = &observer` to use one. When both are registered the
virtual method runs first, followed by the direct callback. Both run
synchronously on the caller thread. Keep referenced streams, observers and
captures alive through training. Exceptions propagate, and accepted updates
remain committed. Rebuild apps and the library together after upgrading.

### Evaluation and custom metrics

```cpp
EvaluationConfig evaluation{
    .metrics = {Metrics::Accuracy, Metrics::Precision, Metrics::Recall,
                Metrics::F1, Metrics::ConfusionMatrix, make_top_k_accuracy(5)},
    .batch_size = 128,
    .include_loss = true,
    .include_regularization = false,
    .store_predictions = false,
    .execution = {.max_workers = 4}
};
auto report = evaluate(problem, test, evaluation);
std::cout << report << '\n';
const auto& counts = report.confusion_matrix; // [actual][predicted]
```

- `evaluate(problem, rows)` returns the mean data loss. All metrics share
  the same forward pass per row. Scores and optional stored predictions use
  the objective's input domain, for example logits for cross-entropy or
  activated outputs for mean squared error. Regularization is opt-in and
  added once. `evaluate(model, rows, {Metrics::Accuracy})` uses the MLP's
  activated outputs with no implicit loss.
- `Metrics::MulticlassClassification` selects accuracy, precision, recall and
  F1. When a classification metric is selected, evaluation accepts one-hot
  targets or integer class IDs. For loss computation it expands multiclass
  IDs and uses the positive-class entry of a binary one-hot target for a
  single output. For loss-only evaluation, supply targets in the format
  expected by the objective. Ties favor the lower index. Multiclass
  precision, recall and F1 are macro averages over classes present in targets
  or predictions, with undefined ratios set to zero. A single output uses
  positive-class scores and a threshold of 0 for logits or 0.5 for activated
  outputs. Override it with `binary_threshold`.
- `Metrics::Regression` selects MSE, RMSE, MAE and R². Errors are averaged
  across all coordinates. R² averages per-output scores, assigning constant
  targets 1 for perfect prediction and 0 otherwise.
- Report values are available via `get` for scalar metrics, `confusion_matrix`
  for counts and `predictions` for optional outputs in input order.
  `print("Test")` and stream insertion summarize the scalar results.

Use a prediction callable for other model types or to convert normalized
outputs back to the original units, as in the [power plant example](examples/power_plant.cpp).
Rows can have arbitrary inputs and must expose stable `Values` targets.

```cpp
auto bias = make_mean_metric("bias", [](const Values& prediction, const Values& target) {
    return prediction.at(0) - target.at(0);
});
auto predict = [&](const auto& input) { return my_model.predict(input); };
auto scores = evaluate(predict, rows, {Metrics::MAE, bias});
```

A predictor returns a `Values` vector. To supply a loss, use
`evaluate(predict, rows, evaluation, sample_loss)`. Parallel prediction
requires thread-safe callbacks. Metric updates and loss reduction follow
row order on the caller thread. For a stateful metric, implement
`Metric::update` and `Metric::result`, then pass a factory returning a fresh
`std::unique_ptr<Metric>` to `make_custom_metric(name, factory)`.

## Named parameters

```cpp
using namespace nablanet;
auto net = make_mlp({3, 2, 1}, 42);
auto p = parameters_of(net);
Values saved = p.flatten();
p["layers.0.weights"](1, 2) = 0.25;
p.unflatten(saved);

Values buffer(p.total_count());
ParameterTangent tangent = p.bind(buffer);
tangent["layers.1.biases"](0) = 1.0;
```

`ParameterLayout` owns names, shapes, kinds, optional layer indices and
trainability flags. Blocks follow declaration order with contiguous logical
offsets. The last axis varies fastest. An empty shape is a scalar. Dimensions
must be positive and counts must fit in `size_t`. Compatibility compares names,
shapes, kinds and layers in order. Trainability does not change storage.

```cpp
ParameterLayout layout({{"field", {2, 3, 4}}, {"scale", {}}});
Values field(24), scale{1};
Parameters variables(layout, {std::span(field), std::span(scale)});
variables["field"](1, 2, 3) = variables["scale"]();
```

Vector and MLP bindings follow reallocations and same-shape replacements.
Keep the bound object alive. A changed shape or count fails on access.
Explicit spans and spans returned by `values()` require stable addresses.
Use `Parameters::own(layout, std::move(values))` or `make_problem(Values{1, 2}, objective)`
to transfer ownership. A copied block retains owned storage. Like a span,
a const handle can still reference writable values. Use `ConstParameters`, a const model or a const buffer for read-only
access. Each block is contiguous and the blocks must be disjoint. The MLP
adapter walks the separate weights (output by input) and biases of each layer.
`parameters_of(net, gradient)` uses that order for existing MLP derivatives.

`flatten()` returns an independent vector. `flatten_into(span)` reuses a buffer.
`unflatten(span)` validates length and finiteness before restoring every block,
including frozen values. Partial buffer overlap is rejected. Use `bind` for
zero-copy access to flat gradients, directions or tangents. The layout is
shared. `parameter_norm` passes one snapshot to the norm callback. Named
clipping and cautious masking work directly on the spans. See
[the parameter example](examples/parameters.cpp).

## Differentiable problems

```cpp
using namespace nablanet;
Values point{2, -1};
DifferentiableObjective bowl{
    [](const Values& p) { return p[0]*p[0] + 3*p[1]*p[1]; },
    [](const Values& p) { return Values{2*p[0], 6*p[1]}; },
    [](const Values&, const Values& v) { return Values{2*v[0], 6*v[1]}; }
};
auto result = minimize(point, bowl, make_newton_cg(), {.gradient_tolerance = 1e-9});
```

The [Rosenbrock example](examples/problem.cpp) runs L-BFGS and Newton-CG
from the same initial point. Every built-in uses the same optimizer and
training loop for functions, custom models and MLPs. A bare vector has one
block named `point`. To retain structure, pass a `Parameters` view or a model
with a `Parameters parameters()` method to `make_problem(model, bowl)`.
Capture a layout by value and bind `ConstParameters(layout, p)` inside a
callback to read the candidate by name.

```cpp
Values start{2, -1};
auto problem = make_problem(start, bowl);
auto optimizer = make_adam().make();
optimizer->initialize(problem);
auto step = optimizer->advance(problem);
auto steps = optimizer->properties().completed_steps;
```

`initialize` resets buffers and accepted observations. `advance` continues
from that state. The high-level `minimize` and `train` calls initialize a new
run, including when given a live instance. `OptimizationConfig` controls the
iteration budget, tolerances, history, clipping and observer. The report uses
the existing pre-update gradient norm and post-update loss convention.

`make_problem(mlp, dataset, objective_config)` borrows a model and dataset and
owns the configuration. Use `train(problem, spec_or_instance, training_config)`
for batches or `auto full = problem.full_batch()` for manual steps. A full
batch view owns a scratch model. Rebuild the problem if the architecture,
activations or storage change. Evaluations of the same adapter are synchronous.
Batch execution options still govern parallelism within a single evaluation.

Callbacks must evaluate the supplied candidate, return finite values with the
declared layout and leave accepted storage untouched. Declare nondeterministic
or nonrepeatable evaluations using `deterministic` and `supports_reevaluation`.
`capabilities()` reports support for gradient and curvature products,
reevaluation, matrix blocks and regularization. Newton-CG requires the
Hessian-vector callback before the first evaluation. MLPs also need the
corresponding activation and regularizer derivatives. L-BFGS and Newton-CG
require deterministic full batches. Their trial derivatives are unclipped.
If a strict L-BFGS history direction achieves only sufficient decrease,
the solver can retry from steepest descent. Each direction uses the configured
trial budget. Only a strong-Wolfe acceptance can replace that history.

For a custom general optimizer, pass `OptimizerTraits` to the protected
`Optimizer` constructor and implement `step_problem(ProblemContext&)`.
Override `reset_problem(const ParameterLayout&)` for persistent buffers.
`context.accept(candidate, rate)` applies any proximal update, evaluates the
loss and scatters the accepted point. Commit private buffers after success.
See [the custom optimizer and model tests](tests/test_problem.cpp).
MLP-only subclasses using either original override style remain usable through
the existing optimizer specification and MLP training entry points.

## SGD and momentum

`make_sgd()` uses plain SGD. Select a momentum mode through `SGDOptions`.

```cpp
using namespace nablanet;

SGDOptions options;
options.learning_rate_schedule = [](std::size_t) { return 0.01; };
options.momentum_mode = MomentumMode::Nesterov;
options.momentum = 0.9;
const OptimizerSpec optimizer = make_sgd(options);
```

Let `g` be the supplied batch gradient, `mu` the momentum coefficient, and
`d` the dampening. After each reset the first momentum buffer is the full
gradient, `v = g`. On subsequent steps, `v = mu * v_previous + (1 - d) * g`.
The buffer stores gradients independently of the learning rate.

| Mode | Direction used for the update | Dampening |
| --- | --- | --- |
| `None` (default) | `g` | Zero |
| `Classical` | `v` | Any value in `[0, 1]`, default zero |
| `Nesterov` | `g + mu * v` | Zero |

All three modes subtract the current scheduled rate times the direction from
each weight and bias. The schedule starts at index zero and advances after a
successful update. The coefficient defaults to `0.5` and must be in `[0, 1)`.
It is inactive in plain SGD. Nesterov requires a positive coefficient and uses
the gradient at the current parameters. A rejected step preserves the
parameters, momentum buffer, and schedule index.

`make_momentum_sgd()` and `Optimizers::MomentumSGD` select classical momentum
with zero dampening and retain the `MomentumSGD` report name.

## Inspecting an optimizer

`OptimizerSpec::traits` describes the method. `configuration<T>()` returns
a read-only pointer to the options its factory uses. For example, plain SGD
advertises Nesterov support even when its selected mode is `None`.

```cpp
const auto spec = nablanet::make_sgd();
const bool can_use_nesterov = spec.traits.supports_nesterov_momentum;
const auto* options = spec.configuration<nablanet::SGDOptions>();
const auto active_mode = options->momentum_mode;  // MomentumMode::None
```

| Built-in methods | Objective reevaluation in a step | Requires curvature products | Batching | Proximal updates |
| --- | --- | --- | --- | --- |
| SGD modes, AdaGrad, RMSProp, Adam, AdamW, CAdamW | Loss at the updated parameters for reporting | No | Full, mini-batch, or stochastic | Supported |
| L-BFGS | Trial points in a line search | No | Deterministic full batch | Unsupported |
| Newton-CG | Trial points in a line search | Yes, exact Hessian-vector products | Deterministic full batch | Unsupported |

All built-ins require gradients. Each accepts the network's per-layer
coordinates without requiring matrix-shaped parameter blocks. Both line-search
methods report `requires_trial_evaluations()` and require smooth regularizers.
The scheduled methods advertise learning-rate
schedule support. AdamW and CAdamW advertise decoupled weight decay even when
the configured coefficient is zero. The existing `requirement` and
`supports_proximal` fields expose the batching and proximal contracts.

Configuration queries neither construct an optimizer nor evaluate a schedule.
Use each built-in's options type, including `SGDOptions` for the legacy
momentum factory. A mismatched type or an opaque custom factory returns
`nullptr`. The pointer is valid while the spec and its factory are in place.
Custom optimizers can pass their traits to `make_custom_optimizer` and wrap
their factory in `ConfiguredOptimizerFactory<MyOptions>` to expose their
own options. Traits describe the optimizer step. The trainer also computes
gradients for its reports and stopping conditions.

### Live schedules

`instance->schedule(key)` borrows the callable that `step()` uses. Lookup never
evaluates it. `instance->properties().current_step_size` holds the scalar from
the last accepted update. An explicit call through the pointer can advance a
stateful callback and affect later updates. Each built-in instance owns its
callable objects, and their addresses remain valid across reset until destruction.

```cpp
using namespace nablanet;

SGDOptions options;
options.momentum_mode = MomentumMode::Nesterov;
options.learning_rate_schedule = [](std::size_t i) { return 0.1 / (1.0 + i); };
options.momentum_schedule = [](std::size_t i) { return i < 10 ? 0.5 : 0.9; };
auto instance = make_sgd(options).make();
const LearningRateSchedule* rate = instance->schedule(schedules::learning_rate);
const Schedule<double>* momentum = instance->schedule(schedules::momentum);

AdamWOptions adamw;
adamw.weight_decay_schedule = [](std::size_t i) { return i < 10 ? 0.0 : 0.01; };
auto cautious = with_cautious(make_adamw(adamw)).make();
const auto* decay = cautious->schedule(schedules::weight_decay);
```

| Key | Active on | Valid callback result |
| --- | --- | --- |
| `schedules::learning_rate` | Scheduled first-order methods | Positive and finite |
| `schedules::momentum` | Classical or Nesterov SGD with a momentum callback | Classical `[0, 1)`, Nesterov `(0, 1)` |
| `schedules::weight_decay` | AdamW or CAdamW with a weight-decay callback | Nonnegative and finite |

A coefficient callback overrides its fixed scalar. A fixed coefficient or an
unsupported key returns `nullptr`. Plain SGD leaves momentum inactive. Wolfe
methods choose the step by line search and return `nullptr` for the learning-rate
key. The spec flags `supports_learning_rate_schedule`, `supports_momentum_schedule`,
and `supports_weight_decay_schedule` describe the method's capabilities.

Built-ins evaluate the learning rate first and then the active coefficient,
once each per attempted update that reaches them. Both receive the same
zero-based update index. Nesterov reuses that momentum for the buffer and
the lookahead term. AdamW applies that decay to the updated weights and any
enabled biases, including coordinates suppressed by cautious masking. A
callback exception or invalid value leaves parameters, optimizer buffers,
the accepted size, and the index intact. A retry uses the same index. Reset
restarts the index at zero. Callback captures retain their own state.

Custom optimizers can publish a key in a shared header using a distinct tag
and the full function signature. For example, an integer schedule for a solver's
iteration budget uses the same lookup as a learning rate. Custom signatures
can also take inputs such as the current loss.

```cpp
namespace solver {
struct IterationBudgetTag;
inline constexpr nablanet::ScheduleKey<IterationBudgetTag, std::size_t(std::size_t)> iteration_budget{};
}

// Members of an Optimizer subclass. Its step() calls budget_(update_index).
nablanet::Schedule<std::size_t> budget_ = [](std::size_t i) { return i < 10 ? 4u : 8u; };
void query_schedules(nablanet::ScheduleQuery& query) const noexcept override {
    query.match(solver::iteration_budget, budget_);
}

// On a live instance, including one returned by make_custom_optimizer.
const auto* budget = instance->schedule(solver::iteration_budget);
```

### Values used by the last accepted step

`properties().current_momentum` and `properties().current_weight_decay` are
optional scalars like `current_step_size`. Both fixed coefficients and values
from callbacks are captured. A coefficient of zero is present. Plain SGD
leaves momentum empty, and plain Adam leaves weight decay empty.

```cpp
const auto& state = instance->properties();
const auto momentum_used = state.current_momentum;
const auto decay_used = state.current_weight_decay;
const auto* rate_used = state.last_schedule_value(schedules::learning_rate);
```

These queries read the accepted step's values without calling any schedule.
Before the first acceptance and after reset, the values are empty. A rejected
or throwing attempt preserves the previous accepted values. An accepted step
replaces them, so a value omitted by that step becomes empty. The training
report exposes the same queries on `report.optimizer_properties` even with
`record_history = false`.

Custom optimizers report the value they used on their `TrainingStepResult`.
For example, a solver can record its integer budget before committing the
parameter update.

```cpp
// Inside the custom step, use budget_used for the solve.
const auto budget_used = budget_(update_index);
result.record_schedule_value(solver::iteration_budget, budget_used);

// After the step, this is a const std::size_t*.
const auto* used = instance->properties().last_schedule_value(solver::iteration_budget);
```

Use the same reporting call with `schedules::momentum` or
`schedules::weight_decay` to populate the named fields. Built-in scheduled
methods also report `schedules::learning_rate`. A custom method that scales a
scheduled rate can report the original rate under that key and put the final
multiplier in `effective_step_size`. A Wolfe step reports its accepted step
size and leaves the learning-rate key empty. Typed lookups return `nullptr`
for an absent key. A pointer borrows from its properties snapshot. Copy the
properties to keep that snapshot across later updates or reset.

## Freezing and parameter groups

The [group example](examples/groups.cpp) fits the last layer of an MLP.
The same operations work on a named mathematical problem.

```cpp
using namespace nablanet;
auto problem = make_problem(model, dataset, objective);
problem.add_group_if("features", [](const ParameterInfo& p) { return p.layer == 0; });
problem.freeze_group("features");
auto& head = problem.add_group("head", {"layers.1.weights"});
head.learning_rate_schedule = [](std::size_t i) { return 0.01 / (1.0 + 0.01*i); };
head.weight_decay = 0.005;
head.clipping.max_norm = 1.0;
auto& bias = problem.add_group("bias", {"layers.1.biases"});
bias.learning_rate = 0.001;
bias.weight_decay = 0.0;

auto optimizer = with_cautious(make_adamw()).make();
TrainingConfig config;
config.max_epochs = 5;
config.gradient_clipping.global.max_norm = 2.0;
auto report = train(problem, *optimizer, config);
const auto* callback = optimizer->schedule("head", schedules::learning_rate);
const auto& used = optimizer->properties().group("head");
auto rate = used.current_step_size;
auto decay = used.current_weight_decay;
```

### Selection and configuration

- Freeze a block with `problem.parameters().freeze("layers.0.weights")`
  or pass a list of names. `unfreeze` accepts the same selections. The
  counts `total_count()`, `trainable_count()` and `frozen_count()` measure
  scalar coordinates. Freeze flags belong to the borrowed parameter
  collection, shared by copies, bound buffers and the training problem's
  full-batch view. A fresh `parameters_of(model)` starts fully trainable.
- Use `add_group(name, {"x", "y"})`, `add_group(name, ParameterKind::Biases)`
  or `add_group_if(name, predicate)`. Membership is resolved once in layout
  order. Use `freeze_group(name)` and `unfreeze_group(name)` between manual
  steps or runs. Invalid names, empty selections, repeated names or members
  and overlapping groups are errors, even for frozen members. The reserved
  name `default` covers unassigned blocks on the live optimizer.
- `problem.group(name)` exposes editable options. Initialization snapshots
  them into `optimizer->group_configuration(name)`. Reinitialize after
  configuration changes. Trainability can change between steps without
  reinitializing. Keep the same model and storage throughout a run.
- A group inherits each omitted coefficient. A group constant replaces the
  global callback for that quantity. Supplying both a constant and a schedule
  in one group is an error. Explicit AdamW decay overrides the inherited bias
  exemption for that group. A group containing only exempt trainable biases
  uses zero inherited decay. Mixed groups report the coefficient and
  `decay_biases` policy separately.

| Method | Group learning rate | Group momentum | Group decay | Freeze and clip |
| --- | --- | --- | --- | --- |
| Plain SGD, AdaGrad, RMSProp, Adam | Yes | No | No | Yes |
| Classical or Nesterov SGD | Yes | Yes | No | Yes |
| AdamW and CAdamW | Yes | No | Yes | Yes |
| L-BFGS and Newton-CG | Shared line search | No | No | Yes |

Each supported coefficient accepts a constant or a schedule. Validation uses
the same ranges as the optimizer defaults. Unsupported combinations fail
before the first evaluation. A custom general optimizer must opt into
`supports_parameter_groups` in its live and specification traits and implement
the corresponding update semantics using `context.group_for(block)`.
Original MLP overrides can train directly, via a specification, or through
`initialize` and `advance` on `training.full_batch()`. The adapter projects
gradients, clips groups and restores frozen values on a private proposal.
For first-order methods reporting a positive `effective_step_size`, a group
rate multiplies the proposed displacement by the group-to-base rate ratio.
Use `step_problem` for rate-dependent internal state, per-group momentum,
decay or line searches. The adapter cannot roll back private callback state.

### Execution and state

1. Reduce the batch and include regularization once. The objective value still
   includes the fixed coordinates. Project derivatives onto the trainable
   coordinates before stopping, clipping or cautious masking. Curvature
   products are restricted on both sides, giving `P H P v` for the diagonal
   trainability projection `P`. No active parameters means no update.
2. Apply global value clipping, group value and L2 limits, then global L2.
   Named clipping and legacy layer-based clipping groups cannot both be active.
   Accumulate before clipping. An accumulation or trial evaluation never
   advances schedules. No separate microbatch accumulator is required by
   this API.
3. Evaluate each needed global schedule once and each active override once at
   `completed_steps`, starting at zero. Fully frozen groups skip schedules.
   Form directions and apply the cautious rule across trainable coordinates.
   First-order buffers pause while frozen. Dampening and Adam bias correction
   use each block's count of active updates. L-BFGS drops old secant pairs
   on the first accepted update in a changed trainable subspace.
4. Apply the step, decoupled decay and any proximal terms before publishing
   the accepted state. Built-in L1 and elastic-net thresholding use each
   block's rate. A coupled penalty can supply `metric_proximal_update`
   on either `DifferentiableObjective` or `RegularizationTerm`. It receives
   `(Values& candidate, std::span<const double> rates)` for one joint solve
   in flat order. Rate zero means a fixed coordinate. A scalar callback
   alone supports unequal rates or freezing only when explicitly marked
   `separable_proximal`. It runs on separate copies for each active rate.
5. Accepted parameters, buffers, coefficients and counts advance together.
   Rejections and exceptions during a proposal preserve the previous accepted
   state. Side effects in user callbacks cannot be rolled back. An observer
   throwing after acceptance leaves that step committed.

`optimizer->schedule(name, key)` borrows the actual override or inherited
callable without invoking it. A constant or inactive option returns
`nullptr`. Unknown names throw. Reacquire pointers after reset or initialization.
`properties().groups()` and `properties().group(name)` report the last
accepted values. They are empty before acceptance, and a fully frozen group
has no effective coefficients. Copy properties to keep a snapshot. If active
groups differ in a coefficient, its optimizer-wide optional is empty. This
also applies to step-size history. Wolfe methods report their accepted
multiplier without a learning-rate callback.

## Clipping and cautious updates

Clipping bounds the batch gradient. Cautious masking acts later, on the
optimizer's proposed direction. Both are optional. For example, this run
uses cautious AdamW with a global L2 bound and a tighter bound on the first
layer's weights.

```cpp
using namespace nablanet;

TrainingConfig config;
config.batch_mode = BatchMode::MiniBatch;
config.batch_size = 32;
config.gradient_clipping.global = {.max_value = 2.0, .max_norm = 1.0};
config.gradient_clipping.groups.push_back({
    {{0, ParameterKind::Weights}}, {.max_norm = 0.25}
});

const auto optimizer = with_cautious(make_adamw());
const auto report = train(network, dataset, optimizer, config, objective);
const auto& state = report.optimizer_properties;
// state.cautious, state.batch_mode, state.batch_size, state.current_step_size
```

Each update uses this order.

1. Accumulate the samples in the selected batch, average their data gradients,
   and add the objective's regularization gradient once. Gradient-tolerance
   stopping uses the L2 norm of the trainable coordinates at this point.
2. Clamp each coordinate to the global absolute-value limit. Within each group,
   apply its value limit, then rescale all its coordinates together to satisfy
   its L2 bound. Apply the global L2 bound last, across trainable coordinates.
3. The optimizer uses the transformed gradient to construct its direction,
   including any momentum, moments, preconditioning, or Newton-CG solve.
   If cautious mode is enabled, mask the direction before selecting or applying
   the step size. The optimizer commits its pending state on an accepted update.
4. Apply the scaled direction. AdamW applies decoupled decay to the resulting
   weights and, if configured, biases. Proximal regularizers then use the
   applicable step sizes and the trainer records the resulting loss.

A group can combine weight and bias blocks from several zero-indexed layers.
Blocks must be disjoint. Unlisted blocks receive the global limits. An omitted
limit is disabled. A limit of zero sets the selected coordinates to zero. Limits must be
finite and nonnegative. For a manually accumulated gradient, call
`clip_gradients(gradient, limits)` once after the final reduction.

The cautious rule keeps coordinates where a proposed move strictly descends
along the current gradient coordinate. For a direction subtracted from the
parameters, the signs must agree. A zero gradient or direction is inactive.
Survivors are multiplied by `N / (active + epsilon)`, counting all trainable
coordinates together. The positive `epsilon` defaults to `1.0`. This scales
even a fully active direction by `N / (N + epsilon)`. With zero survivors,
the direction is zero. Momentum and moments still use every clipped trainable
coordinate. Decay and proximal terms can still move a masked coordinate.
`make_cadamw()` retains its name, options, and behavior and uses this same rule.

L-BFGS and Newton-CG search along the masked direction. Wolfe slopes use the
true objective gradients at the original and trial points. L-BFGS forms secant
pairs from accepted displacements and true gradient differences. Newton-CG uses
the clipped gradient as its right-hand side and the objective's actual HVP.
The training report records the raw pre-update L2 norm when clipping is enabled.
A raw norm larger than a `double` can represent is reported as positive infinity.

### Capabilities, configuration, and accepted steps

| Question | Query |
| --- | --- |
| Can this method use cautious masking or a given batch mode? | `spec.traits.supports_cautious_masking`, `spec.supports_batch_mode(mode)` |
| Is masking enabled on this spec, and with which epsilon? | `spec.cautious()`, `spec.cautious_epsilon()` |
| Which mode did training use, and how many samples were in the last accepted batch? | `report.optimizer_properties.batch_mode`, `.batch_size` |
| What step size actually ran? | `instance->properties().current_step_size` or `report.optimizer_properties.current_step_size` |
| How many updates succeeded, and which sizes were used? | `instance->properties().completed_steps`, `report.step_sizes` |

The step size is the last accepted scheduled rate or line-search multiplier.
It is empty before the first update, after reset, when group rates differ,
or when the last accepted custom step supplied no size. Failed attempts preserve the previous accepted
state. Queries never call a schedule. The report keeps the latest properties
even when `record_history` is off. With history enabled, it stores one optional
size per accepted step.

Batch mode comes from `TrainingConfig`. A final one-sample mini-batch still
reports `MiniBatch` with size one. When stepping manually, supply
`OptimizerContext::batch_mode` if the mode is known. Reset clears the live
batch observations while retaining the cautious configuration.

Custom optimizers can declare supported modes through `OptimizerTraits::batch_modes`.
To support cautious updates, set `supports_cautious_masking` and call the protected
`mask_direction(direction, context.current_gradient)` before trial evaluation,
decay, or state commitment. Pass `DirectionConvention::Add` for a displacement
added to the parameters. `context.objective_gradient()` supplies the derivative
for line-search tests. The standalone `apply_cautious_mask` is also available
from `<nablanet/gradient_transforms.hpp>`.

## Standalone norms

`<nablanet/norms.hpp>` (also included by the umbrella header) provides read-only
norm diagnostics independently of objectives and regularizers:

```cpp
const auto l2 = nablanet::make_lp_norm(2.0);
const double length = nablanet::vector_norm({3.0, 4.0}, l2); // 5, not 25
const double parameters = nablanet::network_norm(network, l2); // with biases
const double weights = nablanet::network_norm(network, l2, false);
const auto gradients = nablanet::make_zero_gradients_like(network);
const double gradient_length = nablanet::network_norm(gradients, l2);
```

The factory accepts any finite real `p >= 1`, including fractional values, or
`std::numeric_limits<double>::infinity()` for the maximum absolute component.
It computes `(sum(abs(x)^p))^(1/p)` using maximum-magnitude scaling. Empty and
zero vectors return zero. An L2 norm is the square root of a sum of squares;
the existing L2 regularizer uses a squared penalty. Norms do not add losses,
gradients, proximal updates, or change optimizer/stopping behavior.

`NormFunction` holds a display `name` and an `evaluate(const Values&)` callback.
Use the helpers to validate custom evaluations. They require a nonempty name,
a callback, and finite inputs. Negative/NaN results throw `std::invalid_argument`;
positive infinite results throw `std::overflow_error`. Factory input errors
also throw `std::invalid_argument`; unrepresentable norms throw
`std::overflow_error`. Other callback exceptions propagate. Empty input returns
zero without invoking the callback; custom callbacks must obey the norm axioms
on nonempty inputs, which runtime validation cannot prove.

For example, a caller can supply a weighted L1 norm:

```cpp
const nablanet::NormFunction weighted_l1{
    "weighted L1", [](const nablanet::Values& values) {
        double result = 0.0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            result += static_cast<double>(i + 1) * std::abs(values[i]);
        }
        return result;
    }
}; // include <cmath> for std::abs
```

`network_norm` is overloaded for `MLP` parameters and `NetworkGradients`.
Both overloads evaluate one global vector in layer order:
weights, then selected biases, in their stored order. Biases are included by
default. Parameters require a valid network (including finite excluded biases);
the gradient overload requires only finite selected components, not a reference
network. These are entrywise vector norms, not induced matrix/operator norms.
The existing `gradient_l2_norm` and `maximum_absolute_gradient` APIs are unchanged.

## Conan 2

The repository contains a Conan 2 recipe for the static package
`nablanet/0.1.0`. Validate it locally with Conan 2:

```sh
conan profile detect --force
conan create . -s build_type=Release -s compiler.cppstd=20
conan create . -s build_type=Debug -s compiler.cppstd=20
```

The recipe uses the CMake install rules and its `test_package` builds and runs
an independent consumer linked through `NablaNet::NablaNet`. The project is
Conan-ready; publishing to a remote is an explicit later release action.

## Compatibility and releases

NablaNet follows semantic versioning. Before `1.0.0`, source and API changes
may occur in minor releases; patch releases are reserved for compatible fixes.
Each release must update `VERSION` and `CHANGELOG.md`, pass the CTest suite,
verify the installed CMake consumer, and pass `conan create .` for the
supported configurations.

The [MIT license](LICENSE.txt) covers the code. The two bundled UCI tables
are [licensed separately under CC BY 4.0](DATASET_CREDITS.md).
