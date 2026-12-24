# Bundled datasets and equation benchmarks

The [quick start](../README.md#bundled-datasets) uses `<nablanet/nablanet.hpp>`
and namespace `nablanet`. The [table API](../include/nablanet/datasets.hpp) and
[equation API](../include/nablanet/equations.hpp) also work as standalone includes.
Build with `NABLANET_BUILD_EXAMPLES=ON` to run the examples below. Every loader
returns an independent object. No path, download or Python runtime is needed.

## Reading the two tables

`TabularDataset::samples` is the existing `Dataset` of `Sample{input, target}`
with `double` values. `feature_names`, `feature_descriptions`, `target_names`,
`class_names`, `source`, `license` and the optional `source_split` describe it.
The rows retain source order and scale. A successful parse establishes schema
and finiteness. Independence, representativeness and population assumptions remain
unknown. See [data credits and modifications](../DATASET_CREDITS.md).

### Combined Cycle Power Plant

`load_power_plant()` returns 9,568 observations from Sheet1. In column order
the inputs are ambient temperature AT (°C), exhaust vacuum V (cm Hg), ambient
pressure AP (millibar) and relative humidity RH (%). The target is electrical
power PE (MW). The first row maps `[14.96, 41.76, 1024.07, 73.17]` to `[463.26]`.
All 9,527 distinct rows and their repetitions are present. Measured humidity
reaches 100.16%. There is no default split.

[The regression example](../examples/power_plant.cpp) groups equal predictor
vectors, shuffles whole groups with seed 42, then fills roughly 70% training,
15% validation and 15% test. It fits a [column standardizer](../examples/standardize.hpp)
only to training inputs and targets, inverts predicted target scaling, and
reports RMSE and MAE in MW. This measures performance on held-out observations
from the same plant. The table lacks timestamps and plant IDs needed to evaluate
future-time or new-plant prediction.

### Letter Recognition

`load_letter_recognition()` returns 20,000 rows. The original first field is the
class letter. `target[0]` stores its integer ID in the range 0–25, and
`class_names[id]` recovers A–Z. The input holds 16 integer-valued features in
the range 0–15. Here is their order.

| Fields | Meaning |
| --- | --- |
| `x-box`, `y-box`, `width`, `high` | Box position and dimensions |
| `onpix`, `x-bar`, `y-bar` | Lit pixel count and mean coordinates |
| `x2bar`, `y2bar`, `xybar`, `x2ybr`, `xy2br` | Variances, correlation and mixed moments |
| `x-ege`, `xegvy`, `y-ege`, `yegvx` | Horizontal and vertical edge counts and position correlations |

`source_split->test_begin` is 16,000. Use rows [0, 16000) for fitting and
validation, and [16000, 20000) for the final test. [The classifier](../examples/letter_recognition.cpp)
fits its standardizer to the training pool, calls `one_hot_targets(training, 26)`
on that copy for softmax cross-entropy, and reports test accuracy and correct
counts by class. Reserve any validation rows before fitting preprocessing.

## Generated data

`generate_equation(EquationKind, options)` uses preset physics. Passing one
of the parameter structs selects that family and changes just its coefficients.
`load_heat_equation()` is the default `Heat1D` call. All times run from 0 to
`horizon` inclusive. All physical parameters must be finite and all horizons
positive. The state is scalar except for the oscillator.

| Selector and type | Defaults | Parameter domain and construction |
| --- | --- | --- |
| `Heat1D`, `HeatParameters` | `alpha=0.1, length=1, mode=1, horizon=1` | Positive diffusivity, length and integer mode. Sine mode on [0, length]. |
| `BurgersTravelingWave1D`, `BurgersParameters` | `nu=0.05, u_left=1, u_right=0, center=0, horizon=1` | Positive viscosity, left state greater than right. Viscous traveling wave on [−1, 1]. |
| `ExponentialDecayODE`, `DecayParameters` | `rate=1, y0=1, horizon=5` | Positive rate. Exponential solution. |
| `UnderdampedOscillatorODE`, `OscillatorParameters` | `omega0=2π, zeta=0.1, x0=1, v0=0, horizon=5` | Positive frequency, damping ratio in [0, 1). Analytical position and velocity. |
| `OrnsteinUhlenbeckSDE`, `OUParameters` | `theta=1, mu=0, process_sigma=0.3, x0=1, horizon=5` | Positive mean reversion rate and nonnegative diffusion. Exact Gaussian transitions. |
| `GeometricBrownianMotionSDE`, `GBMParameters` | `drift=0.05, process_sigma=0.2, x0=1, horizon=1` | Positive initial state and nonnegative diffusion. Exact lognormal transitions. |

The result retains `kind`, `solution_family`, typed `parameters`, resolved
`sampling`, `coordinate_names`, `state_names`, three seeds and `observation_noise`.
For example `std::get<OUParameters>(ou.parameters).process_sigma` recovers the
diffusion coefficient. The [generator demonstration](../examples/equations.cpp)
compares clean and measured values and constructs a latent transition.

### Sampling and shapes

Leave `GenerationOptions::sampling` unset for the defaults or assign one plan.
An incompatible plan, negative counts, products exceeding storage limits, or
an unresolved grid cause an exception. Optional observation and collocation
counts may be zero. Each grid axis requires at least two points. Initial,
per-end boundary and path counts must be positive. Size and memory grow with
the requested counts. No numerical grid is stored in the library.

| Plan | Defaults and ordering |
| --- | --- |
| `FieldSampling` | `observations=10000`, `collocation=10000`, `initial=128`, `boundary_per_end=128`, `space_points=101`, `time_points=101`. Inputs [x, t], targets [u]. Reference index is time index × space_points + position index. |
| `TimeSampling` | `observations=1000`, `collocation=1000`, `time_points=1001`. Input [t], target [y] or [x, v]. One prescribed initial state and no boundary. |
| `TrajectorySampling` | `paths=64`, `time_points=201`. A common increasing `time_grid` includes both endpoints. Each trajectory has one scalar latent and one measured value per time. |

Deterministic observations and unlabeled `collocation` vectors are sampled
uniformly in the interior. All rows describe **one equation instance**.
`observations` is a training-ready `Dataset`. The corresponding `clean_targets`
and `derivatives` are aligned by row. Derivatives contain `dt` for each state
and optional `dx`, `dxx` for scalar fields. `initial` and `boundary` are exact
labeled constraints. Fields use uniform initial positions and uniform times
at each endpoint, with left rows first. A separate regular, endpoint-inclusive
`reference` grid and `reference_derivatives` remain clean.

### Analytical solutions and physics losses

- **Heat.** With $k=n\pi/L$, $u=e^{-\alpha k^2t}\sin(kx)$ has
  $u_t=-\alpha k^2u$, $u_x=k e^{-\alpha k^2t}\cos(kx)$ and $u_{xx}=-k^2u$.
  Both endpoint values are exactly zero. See the [heat formulation](https://deepxde.readthedocs.io/en/stable/demos/pinn_forward/heat.html).
- **Burgers.** Set $\Delta=u_L-u_R$, $s=(u_L+u_R)/2$ and
  $z=\Delta(x-st-c)/(4\nu)$. Then $u=s-(\Delta/2)\tanh z$,
  $u_x=-\Delta^2\operatorname{sech}^2(z)/(8\nu)$, $u_t=-s u_x$ and
  $u_{xx}=-(\Delta/(2\nu))\tanh(z)u_x$. The residual is
  $u_t+u u_x-\nu u_{xx}$. The same formula supplies the initial profile and
  time-dependent values at both finite endpoints. Resolve the narrow layer
  with more points when viscosity is small. See the [BYU ACME traveling wave](https://labs.acme.byu.edu/Volume4/WaveEquation/WaveEquation.html).
- **Decay.** $y=y_0 e^{-\lambda t}$ and $y'=-\lambda y$.
- **Oscillator.** Let $a=\zeta\omega_0$, $w=\omega_0\sqrt{1-\zeta^2}$,
  $C=\cos(wt)$ and $S=t\,\mathrm{sinc}(wt)$ with $\mathrm{sinc}(q)=\sin(q)/q$
  and value 1 at zero. Then $x=e^{-at}(x_0 C+(v_0+a x_0)S)$ and
  $v=e^{-at}(v_0 C-(a v_0+\omega_0^2 x_0)S)$. The derivatives are
  $x'=v$ and $v'=-2av-\omega_0^2x$. See the [Cornell oscillator benchmark](https://cvw.cac.cornell.edu/SciML/pinns/pinns-damped-harmonic-oscillator).

[The heat example](../examples/heat_equation.cpp) trains on supervised
observations and evaluates on the separate clean grid. A [physics-informed
loss](https://maziarraissi.github.io/PINNs/) would combine initial and
boundary errors with the model residual $u_t-\alpha u_{xx}$ at unlabeled
collocation points. The current parameter JVP and objective HVP APIs do not
supply the model's input derivatives and mixed parameter derivatives
$\partial_\theta u_t$ and $\partial_\theta u_{xx}$ needed to train that
strong-form residual. Analytical solution derivatives are for verification.
The suite implements these prescribed families only.

### Stochastic paths

Both Itô processes use exact conditional distributions on the requested grid,
subject to floating-point arithmetic and pseudorandom draws. For each interval
$h=t_{k+1}-t_k$ draw a fresh standard normal $Z$. Each step starts from the
preceding latent state.

- [Ornstein–Uhlenbeck](https://cran.r-project.org/web/packages/StochSimR/refman/StochSimR.html)
  uses $r=e^{-\theta h}$ and
  $X_{k+1}=\mu+(X_k-\mu)r+\sigma\sqrt{(1-r^2)/(2\theta)}Z$.
  The variance uses `expm1` to avoid cancellation at small steps.
- [Geometric Brownian motion](https://www.math.ntu.edu.tw/`chern/notes/finance.pdf)
  (Chern, §2.8) uses $X_{k+1}=X_k\exp((\mu-\sigma^2/2)h+\sigma\sqrt{h}Z)$.

`initial` records the exact latent initial state. `trajectories[id].latent`
and `.observed` include time zero. There are no path derivatives, deterministic
residuals or collocation rows. Keep each `id` together when evaluating on new
paths. Within-path observations are dependent. A time-only squared-error
regressor estimates a mean across paths. For a transition model, use
$(X_k,h)\mapsto X_{k+1}$ and preserve the path ID. Noisy observations generally
have a different transition law. This API does not interpolate a continuous
Brownian path or train a stochastic PINN.

## Observation noise and repeatability

`GenerationOptions` uses three local `std::mt19937_64` streams.
`sampling_seed=42` controls coordinates, `process_seed=43` drives SDE
innovations and `noise_seed=44` drives measurements. Each stream mixes both
halves of its seed with a distinct identifier using `std::seed_seq`, so equal
seed numbers still select different streams. Changing measurement
settings preserves coordinates, analytical values, derivatives, exact
constraints, reference grids and latent paths. Turning measurements off
leaves `process_sigma` in effect.

`Noise::none()` is the default. For `Noise::builtin(kind, s)`, `s` must be a
finite nonnegative standard deviation. Zero preserves clean values. `None`
requires zero. Gaussian variance is $s^2$, [uniform](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3662.htm)
bounds are $\pm\sqrt{3}s$, and the [Laplace](https://www.itl.nist.gov/div898/handbook/eda/section3/eda366c.htm)
scale is $s/\sqrt{2}$. Each uses zero mean. The same scale applies in each
component's units, with independent draws per scalar.

`Noise::custom(callable)` owns a copyable `double(NoiseRng&)` sampler.
The return value is added once in output units without centering, clipping
or rescaling. A direct `std::student_t_distribution<double>{5}` also works.
`NoiseInfo::kind` is `Custom` and `stddev` is empty. Mean, variance and
independence are unknown. Keep the callable code to reproduce its law.

Each generation copies the uninvoked sampler once and calls that copy
serially in row/component or path/time/component order. There is no reset
between paths. The initial measurement may be noisy, and measured GBM can
be negative. Non-finite errors or sums raise an exception with a zero-based
row and component. SDE rows use `id*time_points + time_index`. Callback
exceptions propagate. Mutable value captures keep their local state, including
distribution caches. Reference captures, shared state and external RNGs
remain the caller's responsibility. Repeatability assumes the same implementation
and initial state. Standard distributions can differ across platforms.
A different grid does not preserve a coupled Brownian realization.

## Maintenance and packaging

The [manifest](../data/manifest.json) records the UTC retrieval dates, URLs,
archive and selected-member hashes, conversion rules, byte sizes and canonical
SHA-256 hashes. Power Plant uses the first worksheet's exact numeric strings
and header `AT,V,AP,RH,PE` with LF endings. Letters retains its original
headerless LF bytes. [CMake](../cmake/EmbedTables.cmake) verifies each checksum
at configure time and embeds immutable text in two separate translation units.
The static linker can omit unused tables. CMake installation and Conan include
credits, the [notice](../data/NOTICE.txt) and the manifest under
`share/licenses/NablaNet` with the separate code license.

The [maintainer script](../tools/import_datasets.py) uses only the Python
standard library. Run from the checkout root.

```sh
# Offline verification of the committed tables
python tools/import_datasets.py
# Fetch the public archives and compare all hashes and converted bytes
python tools/import_datasets.py --archives build/uci --download
# Only for an intentional refresh after reviewing upstream changes and terms
python tools/import_datasets.py --archives build/uci --refresh
```

The archive directory uses local names `power.zip` and `letters.zip`.
The refresh records each downloaded archive's UTC modification date. Preserve
the download timestamp when reusing archives. Review and commit the manifest,
canonical tables, credits and any affected tests together.
