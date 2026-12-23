# Whole-Project Dual-Runner Fuzzing Design (`arbtest` + `cargo-fuzz`)

- **Date**: 2026-12-23
- **Status**: Draft (awaiting user approval)
- **Scope**: End-to-end structure-aware, differential, metamorphic, zero-allocation, and wire-deserialization fuzzing across all 6 subsystem layers (all 51 `.rs` files in [`src/`](../../../src/lib.rs)) of `rslmfit`.

---

## 1. Intent and Why

`rslmfit` is a 46.6k-LOC pure-Rust nonlinear model-fitting, autodiff, ODE/PDE, 2D deconvolution, Gaussian Process, optimization, and statistical inference library with **zero `unsafe` blocks in `src/`** (the only `unsafe` in the repository is `CountingAlloc` in [`tests/zero_alloc.rs`](../../../tests/zero_alloc.rs)) and **no custom binary or text DSL parser**.

Because memory-corruption fuzzing over raw `&[u8]` slices would only reach `serde` deserializers, fuzzing the entire project requires **structure-aware input generation (`arbitrary::Unstructured`) paired with mathematical, differential, totality, and allocation oracles**. The goal is to find and prevent four concrete classes of defects across every subsystem:

1. **Panics and index out-of-bounds failures**: slice length mismatches, CSR sparse matrix indexing, radix-2 FFT padding boundaries, B-spline knot boundary lookups, and matrix factorization unwraps.
2. **Non-termination and pathological stalls**: adaptive `Dopri5` / `StiffTrBdf2` step rejection loops, trust-region / line-search cycling under `NaN` or subnormal gradients, Venzon–Moolgavkar profile root-finding loops, and NUTS leapfrog tree doubling under divergent Hamiltonians.
3. **Deserialization and `pub`-field invariant bypasses**: types deriving `serde::Deserialize` with public fields (such as `Parameter` in [`src/params.rs`](../../../src/params.rs), `OdeConfig` in [`src/ode.rs`](../../../src/ode.rs), `Pde1DConfig` / `Pde2DConfig` in [`src/pde.rs`](../../../src/pde.rs), and `Objective` in [`src/objective.rs`](../../../src/objective.rs)) can be constructed with `min > max`, `!(max - min).is_finite()`, `vary == true && tie.is_some()`, `rtol <= 0.0`, or `max_steps == 0` without passing through builder validation methods.
4. **Silent mathematical, compiler, or performance regressions**: discrepancies between forward autodiff (`Dual` / `Jet2`) and finite differences, DAG Common Subexpression Elimination (CSE) register aliasing in [`src/tape.rs`](../../../src/tape.rs), unsound `ParamLinearity` classification feeding `VarPro`, divergence between sparse/Schur/FITC fast paths and dense reference paths, and unexpected heap allocations inside `CompiledModel` hot loops.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals

- **100% subsystem and module coverage**: Exercise every public module and major algorithm across all 6 architectural layers mapped in [`docs/architecture.md`](../../architecture.md).
- **Single-source dual-runner execution**: Write each structured generator and oracle **once** over `arbitrary::Unstructured`, running both:
  1. **Stable `cargo test`** via `arbtest` (deterministic/seeded fast property fuzzing on every local and CI test run without requiring nightly Rust), and
  2. **Nightly `cargo-fuzz` (`libFuzzer`)** via thin `fuzz_target!` wrappers for coverage-guided SanitizerCoverage exploration, corpus accumulation, and crash minimization.
- **Zero crates.io runtime pollution**: Keep the root `rslmfit` crate's published `[dependencies]`, default features, public trait implementations, and `cargo package` verification clean of fuzzing dependencies, adding only an opt-in zero-dependency `fuzz-internals = []` Cargo feature gating a `#[doc(hidden)] pub mod __fuzz_internals` white-box hook module.
- **Bug-fix policy ( Design Call )**: Whenever a fuzz target uncovers a panic, hang, silent `NaN` inside `Ok(...)`, deserialization invariant hole, or mathematical discrepancy in `rslmfit` during bring-up, fix the library bug (or harden validation to return a typed `Err(FitError::*)`) and commit a deterministic regression test alongside the harness.

### Non-Goals

- Fuzzing upstream third-party crates (`nalgebra`, `statrs`, `libm`, `serde_json`, `rayon`) in isolation rather than through `rslmfit` entrypoints.
- Proving global optimality on arbitrary multimodal non-convex problems (nonlinear solvers are only required to satisfy totality/bound invariants on adversarial inputs, and convergence/equivalence oracles on controlled well-conditioned synthetic problems).
- Expanding `rslmfit`'s documented public API or public trait implementations (for example, adding `Serialize`/`Deserialize` derives to structs that do not currently implement them); the only library addition outside defensive validation fixes is the opt-in `#[cfg(feature = "fuzz-internals")] #[doc(hidden)] pub mod __fuzz_internals` hook chosen for white-box derivative/linearity oracles.

### Anti-Goals (Failure Conditions Even If It Technically Runs)

- **Flaky numerical tolerances**: Naive tolerances (e.g., asserting `|ad - fd| < 1e-8` near poles, branch cuts, overflow boundaries, spline knot kinks, or ill-conditioned matrices) that generate false-positive failures in `cargo test` or `cargo-fuzz`.
- **Slow per-iteration execution**: Unbounded grid dimensions, data lengths, or solver iterations that drop `libFuzzer` throughput below ~100 exec/s or cause 60-second `libFuzzer` timeout aborts.
- **Duplicated oracle logic**: Maintaining separate `proptest` strategies and `cargo-fuzz` targets that drift out of sync.

---

## 3. Constraints

- **Rust Edition & Toolchain**: Workspace uses Rust `edition = "2024"`. `cargo test --workspace` and `cargo clippy --workspace --all-targets` MUST pass with zero warnings on **stable** Rust (`stable-x86_64-unknown-linux-gnu`). Nightly (`nightly-x86_64-unknown-linux-gnu`) is required only when invoking `cargo +nightly fuzz`.
- **Strict Workspace Lints**: Root [`Cargo.toml`](../../../Cargo.toml) enforces `clippy::{complexity, correctness, nursery, perf, style, suspicious} = "deny"` and `missing_docs = "deny"`. Any member crate inside the root Cargo workspace either inherits or explicitly configures compatible lints cleanly without weakening `rslmfit` library lints.
- **Zero-Allocation Global Allocator Isolation**: Only one `#[global_allocator]` may exist per compiled test or fuzz binary. Allocation-counting fuzz harnesses must live in their own dedicated integration test binary and dedicated `fuzz_target` binary.
- **Per-Execution Budget**:
  - Single fuzz iteration target runtime: **< 10 ms** typical, **< 250 ms** worst-case adversarial cap.
  - Default `arbtest` budget during `cargo test`: **200 ms per target** (~2.4 seconds total across all 12 targets), configurable upward via `ARBTEST_BUDGET_MS` environment variable for deeper CI/pre-release sweeps.
- **Architecture Documentation Sync**: Per repository rules, adding workspace/fuzz crates and test infrastructure requires updating [`docs/architecture.md`](../../architecture.md) and [`docs/architecture/batch-and-tests.md`](../../architecture/batch-and-tests.md) with validated links and Mermaid diagrams.

---

## 4. Approaches Considered

| Approach | Description | Trade-offs | Decision |
|---|---|---|---|
| **1. Dual-Runner Shared `arbitrary` Crate (`arbtest` + `cargo-fuzz`)** | Place all structured generators and oracles in a non-published workspace member crate `crates/rslmfit-fuzz-harnesses` (`publish = false`) that runs `arbtest` tests under stable `cargo test --workspace`, while an excluded `fuzz/` crate (`cargo-fuzz`) calls the exact same harness functions under nightly `libFuzzer`. | + Single source of truth for generators and oracles.<br>+ Runs automatically in `cargo test` on stable AND supports coverage-guided `libFuzzer` on nightly.<br>+ Keeps root `rslmfit` `Cargo.toml` dependencies untouched and `cargo package`-clean.<br>- Slightly more initial Cargo plumbing (two small Cargo manifests). | **Selected** (explicitly chosen by user). |
| **2. `proptest` Suites in `tests/` Only** | Implement property tests inside `tests/` using `proptest` strategies on stable Rust. | + Great shrinking and zero nightly requirement.<br>- Blind random generation (no LLVM SanitizerCoverage feedback to discover narrow branch thresholds like `0.46875` in `erfcx` or specific graph topologies). | Rejected. |
| **3. Standalone `cargo-fuzz` (`fuzz/`) Only** | Put all generators and assertions directly inside `fuzz/fuzz_targets/*.rs` using `libfuzzer-sys`. | + Full coverage-guided fuzzing.<br>- Requires nightly Rust; never runs during normal `cargo test --workspace`, allowing regressions to slip in between manual fuzz runs. | Rejected. |

---

## 5. Architecture & Workspace Layout

```mermaid
flowchart TD
    subgraph ROOT["Root Workspace (stable cargo test & clippy)"]
        LIB["rslmfit (root library crate · 0 fuzz deps · exclude crates/ & fuzz/)"]
        HARN["crates/rslmfit-fuzz-harnesses (publish = false · arbitrary generators + 12 target oracles)"]
        ARB["crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs (stable seeded arbtest runner)"]
        ZAF["crates/rslmfit-fuzz-harnesses/tests/zero_alloc_fuzz.rs (dedicated CountingAlloc runner)"]
    end

    subgraph NIGHTLY["Excluded Nightly Runner (fuzz/ standalone workspace)"]
        CF["fuzz/fuzz_targets/target_01..12.rs (5-line libfuzzer-sys wrappers + tape_zero_alloc)"]
        CORP["fuzz/corpus/ & fuzz/artifacts/ (gitignored runtime corpora; minimized regression seeds promoted to tests)"]
    end

    LIB --> HARN
    HARN --> ARB
    HARN --> ZAF
    HARN --> CF
    CF --> CORP
```

### Cargo Manifest & White-Box Hook Wiring ( User-Approved & Design Calls )

1. **Root [`Cargo.toml`](../../../Cargo.toml) & [`src/lib.rs`](../../../src/lib.rs)**:
   - Add `[workspace]` with `members = [".", "crates/rslmfit-fuzz-harnesses"]` and `exclude = ["fuzz"]`.
   - Add `exclude = ["crates/", "fuzz/", "docs/"]` to `[package]` so `cargo package` for `rslmfit` remains self-contained and unaffected.
   - **White-box hook feature ( User Decision )**: Add a zero-dependency opt-in feature `fuzz-internals = []` in root `Cargo.toml` (not enabled in `default`), gating `#[cfg(feature = "fuzz-internals")] #[doc(hidden)] pub mod __fuzz_internals` in `src/lib.rs`. Because it carries `#[doc(hidden)]`, `docs.rs` (`all-features = true`) omits it from rendered documentation while both `arbtest` and nightly `cargo-fuzz` can directly test `pub(crate)` math/compiler internals:
     - `is_jointly_linear(compiled, param_indices)` -> `CompiledModel::is_jointly_linear` ([`src/tape.rs`](../../../src/tape.rs))
     - `log_jacobian_det(mapping, phi)` & `log_jacobian_det_and_grad(mapping, phi, grad_out)` -> `ParamMapping` ([`src/params.rs`](../../../src/params.rs))
     - `eval_priors_cost`, `add_priors_cost_and_grad`, `add_priors_normal_equations`, `add_priors_covariance_hessian` ([`src/prior.rs`](../../../src/prior.rs))
     - `wstat_bin_profile`, `neg_log_phi_and_mills`, `eval_problem_cost`, `eval_problem_cost_and_grad`, `assemble_problem_weighted_system` ([`src/solvers/common.rs`](../../../src/solvers/common.rs))
   - `rslmfit`'s `[dependencies]` and `[dev-dependencies]` remain unchanged.
2. **`crates/rslmfit-fuzz-harnesses/Cargo.toml`**:
   - `publish = false`, `edition = "2024"`.
   - Forwards optional features `default = ["parallel", "serde"]`, `parallel = ["rslmfit/parallel"]`, `serde = ["rslmfit/serde", "dep:serde", "dep:serde_json"]`.
   - Dependencies: `rslmfit = { path = "../..", default-features = false, features = ["fuzz-internals"] }`, `arbitrary = { version = "1", features = ["derive"] }`, `nalgebra = "0.35"`.
   - Dev-dependencies: `arbtest = "0.3"`.
3. **`fuzz/Cargo.toml`**:
   - Contains an empty `[workspace]` table so Cargo treats `fuzz/` as an independent nightly workspace.
   - `[package.metadata] cargo-fuzz = true`.
   - Dependencies: `libfuzzer-sys = "0.4"`, `arbitrary = "1"`, `rslmfit-fuzz-harnesses = { path = "../crates/rslmfit-fuzz-harnesses" }`.
   - Defines 12 `[[bin]]` targets under `fuzz/fuzz_targets/`.
   - `.gitignore` excludes `fuzz/target/`, `fuzz/corpus/`, and `fuzz/artifacts/` (minimized bug-triggering inputs are converted into permanent deterministic unit/integration regression tests).

---

## 6. Two-Regime Input Generation & Numerical Tolerance Policy

To prevent false positives while still testing extreme IEEE-754 bit patterns, every target separates inputs into two explicit regimes chosen by a leading byte from `Unstructured`:

### Regime A — Adversarial / Unrestricted Totality (`~40%` of draws)

- **Float generator**: Unrestricted `u64::arbitrary(u).map(f64::from_bits)` mixed with targeted edge-value table (`0.0`, `-0.0`, `f64::NAN`, `f64::INFINITY`, `f64::NEG_INFINITY`, `f64::MIN_POSITIVE`, `5e-324` subnormal, `f64::MAX`, `f64::MIN`, `1.0 - f64::EPSILON`, branch thresholds `0.46875`, `4.0`, `-26.628`).
- **Structural edge cases**: Empty slices (`len = 0`), singletons (`len = 1`), mismatched `x`/`y`/`weights` lengths, `n_points < n_free`, unsorted/duplicate coordinates, cyclic/self-referential `Tie` graphs, inverted/overflowing bounds (`min > max`, `min = -1e308` & `max = 1e308`), non-SPD `Weights::Covariance` matrices, zero/negative solver tolerances and step limits.
- **Permitted outcomes & invariants**:
  1. **Never panic, abort, index-OOB, or exceed iteration/step caps.**
  2. Must return either `Err(FitError::*)` or a valid `Ok(output)`.
  3. Whenever `Ok(FitReport)` (or `GlobalFitReport`, `OdrReport`, `FittedGp`, `Deconv2DReport`, `McmcChain`) is returned:
     - All estimated physical parameters `theta` are `.is_finite()` (no silent `NaN`/`±Inf` leakage into `Ok`).
     - Every free bounded parameter satisfies `min - 1e-12 * (1.0 + min.abs()) <= theta <= max + 1e-12 * (1.0 + max.abs())`.
     - Fixed parameters exactly retain their fixed value; tied parameters match `Tie` evaluation within `1e-11 * (1.0 + theta.abs())`.
     - Output vector/matrix shapes match (`residuals.len() == n`, `covariance` is `p x p` when `Some`, `effective_dof` is finite and `>= 0.0`).

### Regime B — Well-Conditioned Differential & Metamorphic Oracles (`~60%` of draws)

- **Float generator**: Bounded smooth physical intervals away from poles, branch cuts, and non-differentiable kinks:
  - Coordinates `x`, `y_coord`: `[-8.0, 8.0]` (sorted and deduplicated with minimum spacing `>= 1e-3` where spline knots, PCHIP, ODE times, or GP Cholesky require distinct points).
  - Positive scale/width/rate parameters (`sigma`, `gamma`, `tau`, `nu`, `alpha`, length-scales): `[0.25, 4.0]`.
  - Amplitudes/offsets/slopes: `[-10.0, 10.0]`.
  - Interior parameter margin from box bounds and piecewise kinks (e.g., `SplitGaussian` center, `CrystalBall` join threshold, B-spline interior knots) `>= 5e-2` whenever evaluating 1st/2nd derivative FD checks.
- **Finite-Difference & Differential Comparison Policy ( Design Call )**:
  - **1st derivatives (`Dual` vs 4-point central FD)**: step `h = 1e-6 * (1.0 + x.abs())`; pass when `|ad - fd| <= 1e-6 + 1e-5 * ad.abs().max(fd.abs())` (skipping points where intermediate primal or perturbed evaluations overflow `1e150` or become non-finite).
  - **2nd directional derivatives (`Jet2` vs `Dual`)**:
    - `(Jet2.val, Jet2.v)` must match `(Dual.val, Dual.eps)` within `1e-12 * (1.0 + Dual.val.abs().max(Dual.eps.abs()))`.
    - `Jet2.a` must match central `Dual` directional difference `(Dual(x + h*v).eps - Dual(x - h*v).eps) / (2*h)` with `h = 1e-5 * (1.0 + x.abs())` within `1e-4 + 1e-4 * jet_a.abs().max(fd_a.abs())`.
  - **Exact algebraic / CSE / CSR equivalence**: `|lhs - rhs| <= 1e-12 * (1.0 + lhs.abs().max(rhs.abs()))`.
  - **Condition-number guard for inverse/solver parameter comparisons**: Cross-solver parameter vector comparisons (`SparseLm` vs `TrustRegionLm`, `VarPro` vs `TrustRegionLm`, `GlobalFit` Schur vs stacked dense) check minimum singular value `sigma_min / sigma_max >= 1e-5` (or add a small quadratic `Prior::Gaussian` ridge) before comparing converged parameter vectors; otherwise compare optimal objective cost values.

---

## 7. The 12 Fuzz Targets Across All 6 Architectural Layers

Every `.rs` file in [`src/`](../../../src/lib.rs) maps to at least one of the 12 targets below. Hard resource caps keep every target fast enough for continuous `libFuzzer` and `arbtest` execution.

### Layer 1 — Special Math & Forward Autodiff

#### Target 01: `special_and_autodiff`
- **Modules covered**: [`src/special.rs`](../../../src/special.rs), [`src/autodiff.rs`](../../../src/autodiff.rs).
- **Generators**:
  - Arbitrary `f64` pairs `(x, y)` (Regime A bit-level + boundary dictionary around `0.46875`, `4.0`, `-26.628`; Regime B smooth bounded domains).
  - Random depth-bounded (`depth <= 5`) algebraic `Scalar` expression trees over all `Scalar` methods (`+`, `-`, `*`, `/`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `exp`, `exp_m1`, `ln`, `ln_1p`, `sqrt`, `cbrt`, `powf`, `powi`, `hypot`, `abs`, `min`, `max`, `clamp`, `erf`, `erfc`, `erfcx`, `ln_gamma`, `digamma`, and mixed `f64` binary ops) plus `faddeeva_w(x, y)`.
- **Oracles**:
  - Regime A: Zero panics; IEEE-754 `min`/`max`/`clamp` `NaN` handling consistency across `f64`, `Dual`, and `Jet2`.
  - Regime B:
    - `erfcx(x)` matches `(x * x).exp() * erfc(x)` for `x in [-3.0, 15.0]` within `1e-13 * erfcx(x)`.
    - `erf_deriv`, `erfcx_deriv`, `erfcx_deriv2`, and `faddeeva_w` Cauchy–Riemann partial derivatives (`du/dx == dv/dy`, `du/dy == -dv/dx` for `y > 0.05`) match central FD.
    - Every generated `Scalar` expression satisfies `f64 == Dual.val == Jet2.val`, `Dual.eps == Jet2.v`, `Dual` vs central FD, and `Jet2.a` vs `Dual` central FD.

---

### Layer 2 — Wire Deserialization, Parameters, Ties, Priors & Constraints

#### Target 02: `serde_wire_fuzz` (requires `serde` feature)
- **Modules covered**: All existing `Serialize` / `Deserialize` types across `params`, `prior`, `objective`, `expr` (`BinaryOp`, `GaussOrder`), `component` (`ParamLinearity`, `Extrapolation`), `ode`, `pde`, `deconv2d` (`EdgePadding`, `Deconv2DReport`), `gp`, `smoothing`, `confidence`, `bootstrap` (`BootstrapMethod`, `BootstrapParamSummary`, `BootstrapResult`), `mcmc`, `nuts`, `model_selection` (`CvStrategy`, `CvReport`, `ModelComparison`), `batch` (`BatchConfig`), `report`.
  - *Scope note ( User Decision )*: `RlDeconvConfig`, `FistaDeconvConfig`, `BootstrapConfig`, and `CvConfig` do not implement `Serialize`/`Deserialize` in `rslmfit` today; their public trait impls remain untouched and their `pub` fields are fuzzed directly via `Arbitrary` struct constructors in Targets 10 and 12.
- **Generators**:
  - Branch 1 (Raw wire bytes): Feed `Unstructured` slices directly to `serde_json::from_slice::<T>` across an enum dispatch of all existing serializable public structs/enums.
  - Branch 2 (Valid-then-mutated round-trip): Construct arbitrary structs (including adversarial `f64` fields), round-trip through `serde_json::to_string` -> `serde_json::from_str`, and pass deserialized configs (`Parameters`, `Parameter`, `Prior`, `Objective`, `Weights`, `Loss`, `OdeConfig`, `Pde1DConfig`, `Pde2DConfig`, `GpConfig`, `AutoSmoothConfig`, `ProfileOptions`, `McmcConfig`, `NutsConfig`, `BatchConfig`) into their downstream consumers (`compile`, `validate`, `FitBuilder::run`, ODE/PDE/GP/batch entrypoints).
- **Oracles**:
  - Deserialization + downstream execution never panics or hangs (any out-of-domain deserialized field is caught cleanly via `FitError` or clamped/validated).
  - Valid finite configurations round-trip identically under `Serialize -> Deserialize`.

#### Target 03: `params_ties_priors_constraints`
- **Modules covered**: [`src/params.rs`](../../../src/params.rs), [`src/prior.rs`](../../../src/prior.rs), [`src/constraints.rs`](../../../src/constraints.rs), [`src/error.rs`](../../../src/error.rs).
- **Generators**:
  - `Parameters` sets (`1..=10` parameters) with mixed `vary`, one-sided and two-sided box bounds, adversarial bounds, and directed `Tie` graphs (`Alias`, `Scale`, `Affine`, `LinearComb`, and `tie_expr!` / `ScalarTieKernel` nonlinear ties, intentionally including multi-hop chains, diamonds, self-loops, and cycles).
  - All `Prior` variants (`Gaussian`, `HalfNormal`, `LogNormal`, `StudentT`, `Laplace`, `Uniform`, `SmoothnessL2`, `SmoothnessGrid2D`, and `prior_expr!` custom kernels) and `Constraint` (`Leq`, `Eq`, linear & `constraint_expr!`).
- **Oracles**:
  - Cyclic ties, unknown targets, and invalid bounds always return `Err(FitError::{CyclicTie, UnknownParameter, InvalidBounds, ...})` and never stack-overflow or infinite-loop.
  - For valid `ParamMapping`:
    - `phi -> theta -> phi` bijection round-trip holds for interior `phi in [-6.0, 6.0]^p`, and `theta` strictly respects `[min, max]` for arbitrary `phi in [-1e6, 1e6]^p`.
    - Analytic `ParamMapping` Jacobian `d(theta)/d(phi)`, `Jet2` second-order chain rule through multi-hop nonlinear ties, and `log_jacobian_det_and_grad` match central FD.
    - `Prior` cost, latent gradient, IRLS pseudo-residual normal equations (for quadratic priors), and covariance Hessian contributions match central FD.

---

### Layer 3 — Built-In Models, Expression DAG, 1D/2D Operators & Bytecode Tape

#### Target 04: `models_and_components`
- **Modules covered**: [`src/component.rs`](../../../src/component.rs) (`AnalyticKernel`, `DualComponent`, `FdComponent`, `FdMode::{Forward, Central, Ridders}`, `MapDomain`, `FixedCurve`, `Extrapolation`) and all 11 model families in [`src/models/`](../../../src/models/mod.rs):
  - `bortel` (`Bortel`), `gaussian` (`Gaussian`, `SplitGaussian`, `SkewedGaussian`, `Gaussian2D`), `kinetics` (`Hill`, `MichaelisMenten`, `StretchedExponential`, `Planck`, `FermiDirac`, `BoseEinstein`), `lorentzian` (`Lorentzian`, `PseudoVoigt`), `periodic` (`Sine`, `DampedSine`), `physics` (`Exponential`, `BiExponential`, `PowerLaw`, `LogPolynomial`, `ResolutionCurve`), `polynomial` (`Constant`, `Linear`, `Quadratic`, `Polynomial` deg `0..=6`, `Chebyshev` deg `0..=6`), `spectroscopy` (`DoniachSunjic`, `Fano`, `PearsonVII`, `StudentsTPeak`, `Moffat`, `CrystalBall`, `Hypermet`), `spline` (`BSpline` deg `0..=3`, `TensorBSpline2D`), `step` (`ErfcStep`, `LogisticStep`), `voigt` (`Voigt`).
- **Oracles**:
  - Regime A (`n <= 32` points, unrestricted `x` & `theta`): No panics in `eval_into`, `eval_and_jacobian_into`, `eval_jet2_into`, `eval_x_deriv_into`, or `bound_derived_specs` (including `BSpline` / `TensorBSpline2D` outside knot domains and `FixedCurve` across all `Extrapolation` modes).
  - Regime B: For every built-in component and derived quantity (`fwhm`, `area`, `height`, etc.), analytic/autodiff `eval_and_jacobian_into`, `eval_jet2_into`, `eval_x_deriv_into`, and derived value/gradient match `FdMode::Ridders` / central FD; B-spline partition-of-unity holds inside the knot span (`sum_j B_j(x) == 1.0` when all weights are `1.0`).

#### Target 05: `dag_tape_and_operators`
- **Modules covered**: [`src/expr.rs`](../../../src/expr.rs), [`src/tape.rs`](../../../src/tape.rs).
- **Generators**:
  - Random 1D (`Model<f64>`) and 2D (`Model<(f64, f64)>`) expression DAGs (`depth <= 4`, `leaves <= 6`, `n_points <= 32`) using `+`, `-`, `*`, `/`, unary `-`, scalar `+ - * /`, `Iterator::sum`, `convolve` & `convolve_grid`, `convolve_2d` & `convolve_grid_2d`, `integrate_bins` & `integrate_bins_2d` (`GaussOrder`), `bin_intervals` / `bin_intervals_2d`, and `warp_x`.
  - **Explicit DAG aliasing**: With probability `0.5`, binary nodes reuse a previously constructed `Model` clone (sharing `Arc<ExprNode>`) across multiple branches to exercise `cse_slots` and `TapeOp::Copy` register recycling.
- **Oracles**:
  - **Differential CSE oracle**: Compile the shared-`Arc` DAG (`compiled_cse`) AND compile a structurally identical unshared deep-rebuilt tree (`compiled_tree`, where every leaf/operator allocates a fresh `Arc<ExprNode>` so `n_cse == 0`). `eval`, `eval_and_jacobian`, and `eval_directional_d2` outputs must match within `1e-12 * (1.0 + |val|)`.
  - **Tape AD vs FD**: `CompiledModel::eval_and_jacobian` and `eval_directional_d2` match central FD over latent `phi`.
  - **`ParamLinearity` soundness oracle**: For every compiled model where `VarPro` linearity classification marks a subset of parameters linear, evaluate the Jacobian at two distinct random settings of those linear parameters (holding nonlinear parameters fixed) and assert the linear Jacobian columns are invariant within `1e-11`!
  - **Convolution consistency**: On uniform 1D/2D grids with compact interior kernels, FFT `convolve_grid` / `convolve_grid_2d` agrees with quadrature `convolve` / `convolve_2d` on interior points.

#### Target 06: `tape_zero_alloc` (isolated allocator binary)
- **Modules covered**: [`src/tape.rs`](../../../src/tape.rs), [`src/params.rs`](../../../src/params.rs), [`src/expr.rs`](../../../src/expr.rs).
- **Binary isolation**: Runs in dedicated `crates/rslmfit-fuzz-harnesses/tests/zero_alloc_fuzz.rs` and dedicated `fuzz/fuzz_targets/tape_zero_alloc.rs`, each installing a thread-local / atomic `#[global_allocator] CountingAlloc`.
- **Oracles**:
  - For arbitrary compiled DAGs (including CSE, multi-hop nonlinear `Tie`s, derived specs, and all zero-alloc leaves) and arbitrary `x` lengths (`1..=64`), after `EvalScratch::new(&compiled, x.len())` and one warm-up call, repeated `eval`, `eval_and_jacobian`, and `eval_directional_d2` calls perform **exactly 0 heap allocations**.

---

### Layer 4 — Statistical Objectives, Auto-Smoothing & All 12+1 Solvers

#### Target 07: `objectives_and_common`
- **Modules covered**: [`src/objective.rs`](../../../src/objective.rs), [`src/solver.rs`](../../../src/solver.rs), [`src/solvers/common.rs`](../../../src/solvers/common.rs).
- **Generators**:
  - All 8 `Objective` variants (`LeastSquares`, `PoissonCash`, `PoissonWStat`, `StudentT`, `NegativeBinomial`, `Binomial`, `PoissonGaussianBg`, `CensoredNormal`), all 5 `Weights` (`Unweighted`, `Sigma`, `Direct`, `PoissonNeyman`, `Covariance` GLS), all 5 `Loss` M-estimators (`Linear`, `SoftL1`, `Huber`, `Cauchy`, `Arctan`), and `Prior` lists (`n_points <= 24`).
- **Oracles**:
  - Regime A: `Objective::validate`, `Weights` whitening/Cholesky validation, `wstat_bin_profile`, `neg_log_phi_and_mills`, and cost/gradient assembly never panic on extreme values (`y = 0`, huge `z`, non-SPD GLS covariance).
  - Regime B: Analytic gradient in `eval_problem_cost_and_grad` (and GLS `_gls` path) matches central FD of `eval_problem_cost` across every supported `(Objective, Weights, Loss, Prior)` combination!

#### Target 08: `solvers_and_smoothing`
- **Modules covered**: [`src/solvers/trust_region_lm.rs`](../../../src/solvers/trust_region_lm.rs), [`src/solvers/trf.rs`](../../../src/solvers/trf.rs), [`src/solvers/poisson_fisher.rs`](../../../src/solvers/poisson_fisher.rs), [`src/solvers/sparse.rs`](../../../src/solvers/sparse.rs), [`src/solvers/varpro.rs`](../../../src/solvers/varpro.rs), [`src/solvers/nnls_lasso.rs`](../../../src/solvers/nnls_lasso.rs), [`src/solvers/lbfgs.rs`](../../../src/solvers/lbfgs.rs), [`src/solvers/nelder_mead.rs`](../../../src/solvers/nelder_mead.rs), [`src/solvers/diff_evol.rs`](../../../src/solvers/diff_evol.rs), [`src/solvers/multistart.rs`](../../../src/solvers/multistart.rs), [`src/constraints.rs`](../../../src/constraints.rs) (`AugmentedLagrangian`), [`src/smoothing.rs`](../../../src/smoothing.rs) (`fit_auto_smooth`).
- **Resource caps**: `n_points <= 24`, `n_free <= 6`, `max_iter <= 20`, `MultiStart` `n_starts <= 4`, `BasinHopping` `n_hops <= 3`, `DifferentialEvolution` `pop_size <= 8` & `max_gen <= 6`, `AutoSmoothConfig` `max_outer_iter <= 8`.
- **Oracles**:
  - **Regime A (All 12 solvers + `AugmentedLagrangian` + `fit_auto_smooth`)**: Totality (no panics, no hangs, incompatible `(Solver, Objective, Prior, Loss)` pairs cleanly return `Err(FitError::{IncompatibleObjective, InvalidConfig, ...})`, every `Ok(FitReport)` has finite `theta` within bounds, valid `CallbackAction::Stop` early-exit works cleanly).
  - **Regime B (Structured differential checks)**:
    - `SparseJacobian` CSR `matvec`, `t_matvec`, `gram_matrix`, and distance-2 column-colored FD Jacobian match dense Jacobian products and `SparseLm` step matches dense `TrustRegionLm` on sparse block problems.
    - `VarPro` final cost <= initial cost and matches `TrustRegionLm` optimal cost on well-conditioned separable `Gaussian + Linear` problems (including GLS and quadratic priors).
    - `NnlsLasso` produces exact `0.0` active-set non-negativity/sparsity compliance and satisfies KKT complementarity within solver tolerance on linear basis unmixing problems.
    - `PoissonFisher` (`PoissonCash` & `PoissonWStat`) decreases deviance from perturbed positive rate starts and agrees with `Lbfgs` / `TrustRegionLm` optimum on synthetic count spectra.

---

### Layer 5 — ODEs/PDEs, 2D Deconvolution, Baselines, GPs & Multi-Dataset Fits

#### Target 09: `ode_and_pde`
- **Modules covered**: [`src/ode.rs`](../../../src/ode.rs), [`src/pde.rs`](../../../src/pde.rs).
- **Resource caps**: ODE `D in 1..=3`, `n_times <= 16`, `max_steps <= 200`; `Pde1DComponent` `nx in 4..=12`, `nt in 2..=12`; `Pde2DComponent` `nx, ny in 4..=8`, `nt in 2..=8`.
- **Oracles**:
  - Regime A: Unsorted, duplicate, negative-span, or single-point time/space queries and adversarial `OdeConfig` / `Pde1DConfig` / `Pde2DConfig` values (`rtol <= 0`, `atol <= 0`, `max_steps = 0`) never panic or loop infinitely.
  - Regime B:
    - `OdeMethod::Dopri5` and `OdeMethod::StiffTrBdf2` trajectories agree within tolerance (`1e-4`) on smooth linear/decay/oscillator IVPs, and both single-channel and `ChannelPoint` multi-channel `Dual` & `Jet2` sensitivities match central FD.
    - `Pde1DComponent` (Rannacher Crank–Nicolson) and `Pde2DComponent` (Peaceman–Rachford ADI) across `Dirichlet`, `Neumann`, and `Robin` boundaries satisfy `Dual` & `Jet2` sensitivity agreement with central FD, plus mass conservation under zero-flux homogeneous Neumann + zero reaction (`sum(u) == const` within `1e-11`).

#### Target 10: `deconv2d_and_baseline`
- **Modules covered**: [`src/deconv2d.rs`](../../../src/deconv2d.rs), [`src/baseline.rs`](../../../src/baseline.rs).
- **Resource caps**: 1D baseline length `0..=64`, `max_iter <= 20`; 2D image sizes `0..=16 x 0..=16` (explicitly covering non-powers-of-two, primes like `7x11`, `1x1`, rectangular grids) and PSF sizes `0..=7 x 0..=7`, `max_iter <= 15`, all `EdgePadding` variants.
- **Oracles**:
  - Regime A: Zero/empty/oversized PSFs, negative pixels, non-finite inputs, or zero noise/lambda configs return `Err(FitError::*)` without panicking.
  - Regime B:
    - `baseline::snip` and `baseline::arpls` return finite vectors of length `y.len()`, and on non-negative peak-plus-smooth-baseline signals `snip` stays bounded by local signal envelopes.
    - `richardson_lucy_2d` (with and without Biggs–Andrews acceleration / TV): output pixels remain strictly non-negative (`>= 0.0`), and unregularized RL (`tv_weight == 0.0`, normalized PSF, periodic/zero-flux interior) conserves total image flux (`sum(est) == sum(obs)` within `1e-9 * sum(obs)`).
    - `fista_deconv_2d` (with non-negativity + L1 + Huber-TV) monotonically reduces or bounds objective cost vs initial image, and `wiener_deconv_2d` approximately inverts noiseless periodic convolution as `nsr -> 1e-10`.

#### Target 11: `gaussian_process`
- **Modules covered**: [`src/gp.rs`](../../../src/gp.rs).
- **Resource caps**: Dimension `D in {1, 2}`, `n_train <= 18`, `n_query <= 12`, `n_inducing <= 12`, hyperparameter optimization `max_iter <= 12`.
- **Oracles**:
  - Regime A: Duplicate training coordinates, collinear `GpMean::Linear` / `Quadratic` Universal Kriging design matrices, `n_train == 0`, mismatched inducing point dimensions, and extreme kernel hyperparameters never panic.
  - Regime B:
    - Kernel matrix `K(X, X)` for arbitrary `GpKernel` algebra combinations (`Rbf`, `Matern12`, `Matern32`, `Matern52`, `RationalQuadratic`, `Periodic`, `Linear`, `WhiteNoise`, `+`, `*`, anisotropic ARD) is symmetric (`|K_ij - K_ji| <= 1e-13`) and positive semi-definite, with predictive variance strictly `>= 0.0`.
    - `FittedGp::analytic_loo_cv` matches explicit brute-force `N`-fold leave-one-out refits (with fixed hyperparameters) within `1e-7`.
    - `GpApproximation::Fitc` with inducing points equal to all distinct training points matches `GpApproximation::Exact` posterior mean within jitter tolerance.
    - `FixedGpComponent` and `fit_semiparametric` GLS preserve finite predictions and parameter sensitivities.

#### Target 12: `global_multioutput_odr_batch_and_inference`
- **Modules covered**:
  - Multi-dataset/channel adapters: [`src/global.rs`](../../../src/global.rs), [`src/multi_output.rs`](../../../src/multi_output.rs), [`src/odr.rs`](../../../src/odr.rs), [`src/batch.rs`](../../../src/batch.rs).
  - Post-fit inference & selection: [`src/report.rs`](../../../src/report.rs), [`src/confidence.rs`](../../../src/confidence.rs), [`src/bootstrap.rs`](../../../src/bootstrap.rs), [`src/mcmc.rs`](../../../src/mcmc.rs), [`src/nuts.rs`](../../../src/nuts.rs), [`src/model_selection.rs`](../../../src/model_selection.rs).
- **Resource caps**: `2..=3` datasets/channels of `<= 16` points, batch size `<= 8`, profile `max_steps <= 12` & contour grid `<= 4x4`, bootstrap `n_resamples <= 10`, MCMC `n_walkers <= 8` & `n_steps <= 10`, NUTS `n_chains <= 2`, `n_warmup <= 8`, `n_samples <= 8`, `max_tree_depth <= 4`, CV `K <= 4`.
- **Oracles**:
  - **Sub-dispatch A (`GlobalFit` Schur vs Stacked Dense)**: For well-conditioned 2–3 dataset global fits (shared + local parameters + local priors), `GlobalFit` Schur-complement converged cost and parameter estimates match an equivalent single concatenated problem solved with `TrustRegionLm`.
  - **Sub-dispatch B (`MultiOutputModel` / `ComplexModel` / `OdrBuilder` / `Batch`)**:
    - `MultiOutputModel` / `ComplexModel` per-channel residuals and `r_squared` match individual channel evaluations.
    - On affine linear models `y = a * x + b` with diagonal `(sigma_x, sigma_y)`, `OdrMethod::ExactOdr` and `OdrMethod::EffectiveVariance` agree identically!
    - `CompiledModel::fit_batch`, `fit_batch_heterogeneous`, and `Model::fit_batch_with_params` (with `parallel` `rayon` thread-local `EvalScratch`) match sequential single-dataset solves within `1e-12`.
  - **Sub-dispatch C (`FitReport`, Profile Likelihood, Bootstrap, MCMC, NUTS, Selection)**:
    - Rank-deficient and constrained `FitReport` methods (`sandwich_covariance_hc` `HC0..HC3`, `prediction_band`, `confidence_band`, `f_test`, `likelihood_ratio_test`, `kaastra_gof`, `derived`) never panic; `effective_dof` is finite and bounded.
    - `profile_confidence_interval`, `profile_derived_interval`, `covariance_contour`, and `profile_contour_grid` terminate within `max_steps` and produce intervals bracketing or containing the MLE when converged.
    - All 5 `BootstrapMethod`s (`Pairs`, `Residual`, `Wild`, `ParametricNormal`, `ParametricPoisson` incl. `PoissonWStat`) + BCa intervals, `EnsembleSampler`, `NutsSampler` (including divergent trajectories and singular `cov_phi` fallback), `compare_models` (AIC/AICc/BIC weights summing to `1.0`), and `cross_validate` (`KFold` & `LeaveOneOut`) terminate cleanly with finite summaries or typed `FitError`.

---

## 8. Execution Workflows

1. **Routine local & CI verification (stable Rust, ~3s overhead)**:
   ```bash
   cargo test --workspace
   cargo clippy --workspace --all-targets
   ```
2. **Extended deterministic property sweep on stable Rust**:
   ```bash
   ARBTEST_BUDGET_MS=5000 cargo test -p rslmfit-fuzz-harnesses
   ```
3. **Coverage-guided `libFuzzer` + AddressSanitizer campaign (nightly Rust)**:
   ```bash
   cd fuzz && cargo +nightly fuzz run dag_tape_and_operators -- -max_total_time=300
   ```
4. **Crash reproduction & promotion**:
   - Reproduce any `arbtest` seed (`ARBTEST_SEED=0x... cargo test -p rslmfit-fuzz-harnesses`) or `cargo-fuzz` artifact (`cargo +nightly fuzz fmt <target> fuzz/artifacts/<target>/crash-...`), minimize via `cargo +nightly fuzz tmin`, fix the underlying `rslmfit` defect, and commit a permanent deterministic regression test in `tests/`.

---

## 9. What Is Left to the Builder

- Exact module organization inside `crates/rslmfit-fuzz-harnesses/src/` (e.g., `generators/`, `oracles/`, `targets/t01_special_autodiff.rs` .. `t12_global_inference.rs`).
- Exact byte-consumption encoding of `Unstructured` generators (provided they cover all variants and respect the hard resource caps in Section 7 and the Two-Regime split in Section 6).
- Tuning individual per-component Regime B parameter domain intervals if a specific spectroscopy or kinetic formula has a known physical domain restriction (e.g., `Planck` / `BoseEinstein` temperature `T > 0` and photon energy `x > 0`), while keeping Regime A unrestricted across all `f64` bit patterns.
- Updating [`docs/architecture.md`](../../architecture.md) and [`docs/architecture/batch-and-tests.md`](../../architecture/batch-and-tests.md) once the workspace member and fuzz runner are implemented.
