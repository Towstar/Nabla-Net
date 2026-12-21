# NablaNet

NablaNet is a dependency-free C++20 multilayer-perceptron library written
from first principles. It is an MIT-licensed educational project: the public
API and test suite are designed to make model construction, objectives,
optimization, and curvature methods inspectable.

The initial `0.x` series is static-library only. It provides dense MLPs,
configurable activations and initializers, binary/softmax objectives, MSE,
regularization, SGD through AdamW/CAdamW, deterministic training, exact
Hessian-vector products, Newton-CG, and L-BFGS.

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

See [LICENSE.txt](LICENSE.txt) for the MIT license.
