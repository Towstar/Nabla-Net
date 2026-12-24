#pragma once

// Stable high-level umbrella include for consumers of the installed library.
// It exposes datasets, models, norms, objectives, optimizers and training. CSV
// helpers and line-search implementation mechanics intentionally remain
// source-private implementation details.
#include "datasets.hpp"
#include "equations.hpp"
#include "evaluation.hpp"
#include "execution.hpp"
#include "gradient_transforms.hpp"
#include "groups.hpp"
#include "mlp.hpp"
#include "norms.hpp"
#include "objective_functions.hpp"
#include "optimizers.hpp"
#include "parameters.hpp"
#include "problem.hpp"
#include "schedules.hpp"
#include "train.hpp"
