# Changelog

All notable changes to NablaNet are documented here. The project follows
semantic versioning; pre-1.0 minor releases may contain source-compatible
breaking changes.

## Unreleased

- Added evaluation reports for classification, regression and custom metrics.
  Evaluation supports held-out data, independent prediction functions and
  optional ordered predictions and confusion matrices.
- Added training callbacks and epoch observers with sample-weighted loss,
  per-group optimizer settings and configurable logging intervals and formats.
  Rebuild the library and applications together after updating.
- Bundled the UCI Combined Cycle Power Plant and Letter Recognition tables
  with CC BY 4.0 credits, offline CMake resources and a verification script.
  Added six generated equation benchmarks with clean references, analytical
  derivatives or exact stochastic transitions and customizable measurement noise.
- Extended original MLP callbacks to grouped training and manual MLP steps.
  Added joint metric proximal updates, owning parameter bindings and checked
  vector and model rebinding across reallocations.
- Added block and group freezing, projected derivatives and curvature,
  per-group clipping, learning rates, momentum and decoupled decay. Live
  optimizers expose inherited and overridden schedules and report accepted
  group coefficients atomically. First-order state pauses for frozen blocks.
- Unified built-in optimizers and training around differentiable problems,
  including custom models, callable objectives, manual steps and optional
  Hessian-vector products. Added a steepest-descent retry for strict L-BFGS
  when a history direction satisfies only sufficient decrease.
- Added validated parameter layouts, mutable and read-only block views,
  MLP and derivative adapters, reversible flattening, norms and transforms.
- Optimizers manage accepted-step properties and schedule indices directly.
  Existing `reset` and `step` overrides remain supported. New subclasses can
  implement `reset_impl` and `step_impl` for automatic tracking on direct calls.
- Added `cmake -P cmake/CheckCompilers.cmake` for GCC, Clang and Windows MSVC
  builds, tests and installed-package checks locally and in CI. Set
  `-DRUN_TESTS=OFF` before `-P` to compile and link without running tests.
- Added optional `TrainingObserver` callbacks for training and optimizer
  attempts, including early stops and rejected updates, independent of history.
- Optimizer properties and training reports expose the momentum and weight
  decay used by the last accepted step. Custom optimizers can report values
  under typed schedule keys for lookup without evaluating their callbacks.
- Added typed lookup of live optimizer schedule callables, including custom
  keys and signatures. SGD momentum and AdamW/CAdamW weight decay now
  accept per-update schedules alongside the existing scalar options.
- Added global and group gradient clipping, applied after batch reduction.
  Every built-in supports cautious direction masking, including the existing
  CAdamW entry point. Optimizers expose batching capabilities, active cautious
  settings, accepted step sizes, batch sizes, and completed update counts.
- Unified plain, classical-momentum, and Nesterov SGD. Optimizer specifications
  expose their step requirements, supported features, and configured options.
- Shared input validation across networks, objectives, optimizers, and training
  now reports expected and actual sizes for shape mismatches.
- Added an extensible, standalone norm contract with `vector_norm` and
  `network_norm` overloads for parameters and gradients, plus stable L-p
  evaluation for real p >= 1 and infinity.
  Norm diagnostics are independent of regularization and training behavior.

## 0.1.0 - 2026-08-27

- Established the `nablanet` C++ namespace, `<nablanet/...>` public headers,
  and `NablaNet::NablaNet` exported CMake target.
- Added verified exponential and hinge binary objectives with signed-target
  documentation, finite-difference curvature coverage, and deterministic
  training checks.
- Marked hinge loss as first-order only; it no longer advertises an invalid
  Hessian-vector product.
- Added CMake install-consumer coverage and Conan 2 static-package support
  with an executable test package.
- Added cross-platform CI and sanitizer validation.
