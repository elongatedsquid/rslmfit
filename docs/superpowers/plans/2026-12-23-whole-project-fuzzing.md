# Whole-Project Dual-Runner Fuzzing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single-source, dual-runner (`arbtest` on stable `cargo test` + `cargo-fuzz` / `libFuzzer` on nightly) structure-aware and differential fuzzing suite covering all 6 architectural layers (all 52 `.rs` modules) of `rslmfit`, fixing any library defects uncovered during bring-up.

**Architecture:** An opt-in zero-dependency `fuzz-internals` Cargo feature in `rslmfit` exposes a `#[doc(hidden)] pub mod __fuzz_internals` white-box math hook, consumed by a non-published workspace crate `crates/rslmfit-fuzz-harnesses` (`publish = false`) that defines Two-Regime (`40%` adversarial totality / `60%` smooth interior differential) `arbitrary::Unstructured` generators and 12 target functions. Those 12 functions execute automatically under stable `cargo test --workspace` via `arbtest` (with an isolated `#[global_allocator]` binary for zero-allocation tape checks) and via thin 5-line `libfuzzer-sys` wrappers in an excluded standalone `fuzz/` workspace on nightly Rust.

**Tech Stack:** Rust `edition = "2024"`, `rslmfit` (`parallel`, `serde`, `fuzz-internals`), `arbitrary` 1, `arbtest` 0.3, `libfuzzer-sys` 0.4 (`cargo-fuzz`), `nalgebra` 0.35, `serde_json` 1.

**Spec:** [`docs/superpowers/specs/2026-12-23-whole-project-fuzzing-design.md`](../specs/2026-12-23-whole-project-fuzzing-design.md)

## Global Constraints

- Workspace uses Rust `edition = "2024"`; `cargo test --workspace` and `cargo clippy --workspace --all-targets` MUST pass with zero warnings on stable Rust (`stable-x86_64-unknown-linux-gnu`).
- Root [`Cargo.toml`](../../../Cargo.toml) `[dependencies]` and `[dev-dependencies]` remain unchanged; `[package]` adds `exclude = ["crates/", "fuzz/", "docs/"]` and `fuzz-internals = []` (not in `default`).
- Root [`Cargo.toml`](../../../Cargo.toml) enforces `missing_docs = "deny"` and `clippy::{complexity, correctness, nursery, perf, style, suspicious} = "deny"`; `crates/rslmfit-fuzz-harnesses` must pass `cargo clippy --workspace --all-targets` cleanly without weakening `rslmfit` lints.
- Only one `#[global_allocator]` may exist per binary: allocation-counting fuzz checks live exclusively in `crates/rslmfit-fuzz-harnesses/tests/zero_alloc_fuzz.rs` and `fuzz/fuzz_targets/tape_zero_alloc.rs`.
- Single fuzz execution budget: `< 10 ms` typical, `< 250 ms` worst-case cap; default `arbtest` budget is `200 ms` per target, overridable via `ARBTEST_BUDGET_MS`.
- Two-Regime split: ~40% Regime A (adversarial IEEE-754 bit patterns & invalid shapes -> never panic, never hang, return `Err(FitError::*)` or finite/in-bounds `Ok`) and ~60% Regime B (smooth interior domains -> differential AD vs 4-point central FD, CSE equivalence, cross-solver equivalence).
- Derivative tolerances in Regime B: 1st derivative step `h = 1e-6 * (1.0 + x.abs())`, tol `|ad - fd| <= 1e-6 + 1e-5 * ad.abs().max(fd.abs())`; `Jet2` `(val, v)` vs `Dual` `(re, eps)` tol `1e-12 * (1.0 + scale)`; `Jet2` `d2` vs central `Dual` difference (`h = 1e-5 * (1.0 + x.abs())`) tol `1e-4 + 1e-4 * scale`; algebraic/CSE/CSR equivalence tol `1e-12 * (1.0 + scale)`.
- Whenever a fuzz target uncovers a panic, hang, silent `NaN` inside `Ok(...)`, deserialization hole, or mathematical bug in `rslmfit`, fix `rslmfit` (returning a typed `FitError` where invalid) and add a deterministic regression test in the same task.
- Commit atomically at the end of each task with Conventional Commits (`feat(fuzz): ...`, `fix(...): ...`, `docs(architecture): ...`) and never push to a remote.

## Review Focus

- Empty and truncated byte slices (`&[]`, `&[0]`, `&[0xFF; 2]`): `libFuzzer` always starts an empty corpus with `0` bytes; every `fuzz_*(&mut Unstructured<'_>)` entrypoint must return `Ok(())` or `Err(arbitrary::Error::*)` and never panic on empty slice choices or inverted integer ranges (pinned in Task 1 & Task 6).
- `--no-default-features` build of `rslmfit-fuzz-harnesses` (both `serde` and `parallel` disabled): `fuzz_serde_wire` and batch/parallel targets must compile cleanly and pass `cargo test -p rslmfit-fuzz-harnesses --no-default-features` without gated import or unused-variable warnings (pinned in Task 2).
- Deserialized or struct-literal `Parameter` bypassing `.bounds()` (`min > max`, `!(max - min).is_finite()`, `value = NaN`, or `vary == true && tie.is_some()`): passing directly into `ParamMapping::compile` / `Model::compile` must return `Err(FitError::*)` (or deterministically treat `tie.is_some()` as tied) and never panic or emit `NaN` in `initial_phi()` (pinned in Task 2).
- `EvalScratch` reuse across shrinking and equal data lengths (`m = 64 -> m = 17 -> m = 1 -> m = 64`): after initial allocation at `max_m = 64` and one warm-up pass, evaluating smaller or equal slices must perform `0` heap allocations (pinned in Task 3).
- Mismatched `phi` / `grad_out` lengths or out-of-bounds `param_indices` (`usize::MAX`) passed to `rslmfit::__fuzz_internals`: every white-box wrapper must validate slice lengths and return `Err(FitError::LengthMismatch { .. })` (or `false` for `is_jointly_linear`) rather than panicking on internal slice indexing (pinned in Task 1).

---

## File Map

- **Modified in `rslmfit` root**:
  - [`Cargo.toml`](../../../Cargo.toml): `[workspace]` (`members = [".", "crates/rslmfit-fuzz-harnesses"]`, `exclude = ["fuzz"]`), `[package] exclude = ["crates/", "fuzz/", "docs/"]`, `[features] fuzz-internals = []`.
  - `.gitignore` (created at repo root): ignore `/fuzz/target/`, `/fuzz/corpus/`, `/fuzz/artifacts/`.
  - [`src/lib.rs`](../../../src/lib.rs) + new `src/fuzz_internals.rs`: `#[cfg(feature = "fuzz-internals")] #[doc(hidden)] pub mod __fuzz_internals;`.
- **Created in `crates/rslmfit-fuzz-harnesses/`**:
  - `Cargo.toml`: `publish = false`, optional `parallel` & `serde` forwarded to `rslmfit`, always enables `rslmfit/fuzz-internals`.
  - `src/lib.rs`: exports `arbtest_budget() -> std::time::Duration` and all 12 `pub fn fuzz_<target>(...)` entrypoints + `ALL_TARGETS` slice.
  - `src/rng.rs`: `Regime` (`Adversarial` ~40% / `Smooth` ~60%), IEEE-754 edge dictionary, bounded smooth float/grid samplers, 4-point central finite-difference helpers, and report totality assertion helper `assert_fit_report_invariants`.
  - `src/model_gen.rs`: reusable 1D and 2D built-in leaf, `Parameters`, `Tie`, `Prior`, and shared-`Arc` DAG builders (introduced in Task 3, reused by Tasks 4–6).
  - `src/targets/mod.rs` + `src/targets/t01_special_autodiff.rs` .. `src/targets/t12_global_inference.rs`: one focused file per target.
  - `tests/arbtest_suite.rs`: runs Targets 01–05 and 07–12 under `arbtest` + deterministic smoke tests.
  - `tests/zero_alloc_fuzz.rs`: dedicated `#[global_allocator] CountingAlloc` binary running Target 06 (`fuzz_tape_zero_alloc`).
- **Created in `fuzz/` (excluded nightly `cargo-fuzz` workspace)**:
  - `fuzz/Cargo.toml`: standalone `[workspace]`, `[package.metadata] cargo-fuzz = true`, 12 `[[bin]]` entries.
  - `fuzz/fuzz_targets/<target_name>.rs` (12 5-line `libfuzzer-sys` wrappers; `tape_zero_alloc.rs` installs `CountingAlloc` and resets delta per hot-loop check).
- **Updated in Task 6**:
  - [`docs/architecture.md`](../../architecture.md) and [`docs/architecture/batch-and-tests.md`](../../architecture/batch-and-tests.md).

---

### Task 1: Workspace Plumbing, `__fuzz_internals` Hook, Two-Regime Primitives & Target 01 (`special_and_autodiff`)

**Files:**
- Modify: `Cargo.toml`
- Create/Modify: `.gitignore`
- Modify: `src/lib.rs`
- Create: `src/fuzz_internals.rs`
- Create: `crates/rslmfit-fuzz-harnesses/Cargo.toml`
- Create: `crates/rslmfit-fuzz-harnesses/src/lib.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/rng.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/mod.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t01_special_autodiff.rs`
- Create: `crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs`
- Create: `fuzz/Cargo.toml`
- Create: `fuzz/fuzz_targets/special_and_autodiff.rs`

**Interfaces:**
- Consumes: `rslmfit::special::{erf, erfc, erfcx, erf_deriv, erfcx_deriv, erfcx_deriv2, faddeeva_w}`, `rslmfit::{Dual, Jet2, Scalar}`.
- Produces:
  - In `rslmfit::__fuzz_internals` (gated on `#[cfg(feature = "fuzz-internals")]`, `#[doc(hidden)]`):
    ```rust
    pub fn is_jointly_linear<X: Copy + Send + Sync + 'static>(compiled: &CompiledModel<X>, param_indices: &[usize]) -> bool;
    pub fn log_jacobian_det(mapping: &ParamMapping, phi: &[f64]) -> Result<f64>;
    pub fn log_jacobian_det_and_grad(mapping: &ParamMapping, phi: &[f64], grad_out: &mut [f64]) -> Result<f64>;
    pub fn eval_priors_cost_at_phi(priors: &[Prior], mapping: &ParamMapping, phi: &[f64]) -> Result<f64>;
    pub fn eval_priors_cost_and_grad_at_phi(priors: &[Prior], mapping: &ParamMapping, phi: &[f64], grad_out: &mut [f64]) -> Result<f64>;
    pub fn eval_priors_normal_equations_at_phi(priors: &[Prior], mapping: &ParamMapping, phi: &[f64], for_covariance: bool) -> Result<(f64, nalgebra::DMatrix<f64>, nalgebra::DVector<f64>)>;
    pub fn wstat_bin_profile(si: f64, yi: f64, bi: f64, alpha: f64) -> Result<(f64, f64, f64)>;
    pub fn neg_log_phi_and_mills(z: f64) -> (f64, f64);
    pub fn eval_problem_cost_at_phi<X: Copy + Send + Sync + 'static>(compiled: &CompiledModel<X>, problem: &FitProblem<'_, X>, scratch: &mut EvalScratch, phi: &[f64]) -> Result<f64>;
    pub fn eval_problem_cost_and_grad_at_phi<X: Copy + Send + Sync + 'static>(compiled: &CompiledModel<X>, problem: &FitProblem<'_, X>, scratch: &mut EvalScratch, phi: &[f64], grad_out: &mut [f64]) -> Result<f64>;
    ```
  - In `rslmfit_fuzz_harnesses::rng`:
    ```rust
    pub enum Regime { Adversarial, Smooth }
    pub fn draw_regime(u: &mut Unstructured<'_>) -> arbitrary::Result<Regime>;
    pub fn draw_adversarial_f64(u: &mut Unstructured<'_>) -> arbitrary::Result<f64>;
    pub fn draw_smooth_f64(u: &mut Unstructured<'_>, lo: f64, hi: f64) -> arbitrary::Result<f64>;
    pub fn draw_sorted_grid(u: &mut Unstructured<'_>, n: usize, lo: f64, hi: f64, min_dx: f64) -> arbitrary::Result<Vec<f64>>;
    pub fn central_fd_4pt(f: impl Fn(f64) -> f64, x: f64) -> Option<f64>; // h = 1e-6 * (1.0 + x.abs()); None if any eval non-finite or |val| > 1e150
    pub fn assert_close_1st_deriv(ad: f64, fd: f64, ctx: &str);
    pub fn assert_fit_report_invariants<X: Copy + Send + Sync + 'static>(report: &FitReport<X>, params: &Parameters, n_points: usize);
    ```
  - In `rslmfit_fuzz_harnesses`:
    ```rust
    pub fn arbtest_budget() -> std::time::Duration; // reads ARBTEST_BUDGET_MS, defaults to 200ms
    pub fn fuzz_special_and_autodiff(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
    ```

- [x] **Step 1: Scaffold workspace manifests and write failing tests in `crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs`**

Update root `Cargo.toml` (`[workspace]` with `members = [".", "crates/rslmfit-fuzz-harnesses"]`, `exclude = ["fuzz"]`; `[package] exclude = ["crates/", "fuzz/", "docs/"]`; `[features] fuzz-internals = []`), `.gitignore`, `crates/rslmfit-fuzz-harnesses/Cargo.toml`, and `fuzz/Cargo.toml`. Write `tests/arbtest_suite.rs` containing:
1. `test_fuzz_internals_rejects_mismatched_lengths_and_oob_indices` asserting `is_jointly_linear(&compiled, &[usize::MAX]) == false`, `log_jacobian_det_and_grad(compiled.mapping(), &[], &mut [])` returns `Err(FitError::LengthMismatch { .. })`, and `eval_priors_cost_and_grad_at_phi(&[], compiled.mapping(), &[], &mut [0.0; 99])` returns `Err(FitError::LengthMismatch { .. })`.
2. `test_target01_empty_and_short_slices` running `fuzz_special_and_autodiff` on `&[]`, `&[0]`, `&[0xFF; 3]`.
3. `arbtest_t01_special_and_autodiff` running `arbtest::arbtest(fuzz_special_and_autodiff).budget(arbtest_budget())`.

- [x] **Step 2: Run `cargo test -p rslmfit-fuzz-harnesses` to verify compilation fails before implementation**

Run: `cargo test -p rslmfit-fuzz-harnesses`
Expected: FAIL (`__fuzz_internals` and `fuzz_special_and_autodiff` not yet implemented).

- [x] **Step 3: Implement `src/fuzz_internals.rs`, `crates/rslmfit-fuzz-harnesses/src/{rng.rs, targets/t01_special_autodiff.rs, lib.rs}`, and `fuzz/fuzz_targets/special_and_autodiff.rs`**

In `src/fuzz_internals.rs`, validate `phi.len() == mapping.n_free()` and `grad_out.len() == mapping.n_free()` (returning `FitError::LengthMismatch`) in every `_at_phi` and `log_jacobian_*` wrapper, and allocate/decode a temporary `EvalScratch`-sized `(theta, m_jac, tie_f64, tie_dual)` buffer inside `eval_priors_*_at_phi` so callers never read uninitialized `scratch.theta`.
In `t01_special_autodiff.rs`, implement Regime A (IEEE-754 bit patterns + Cody `0.46875`, `4.0`, `-26.628` dictionary across `special::*` and depth-`<= 5` `Scalar` expression trees checking `f64`/`Dual`/`Jet2` primal parity and `min`/`max`/`clamp` `NaN` parity) and Regime B (`erfcx(x)` vs `(x*x).exp() * erfc(x)` on `[-3.0, 15.0]` within `1e-13 * erfcx(x)`, `erf_deriv`/`erfcx_deriv`/`erfcx_deriv2`, `faddeeva_w` Cauchy–Riemann equations for `y in [0.05, 6.0]`, and `Scalar` expression trees comparing `Dual` vs `central_fd_4pt` and `Jet2` `(val, d1, d2)` vs `Dual`).

- [x] **Step 4: Verify tests, clippy, and nightly `fuzz` binary check pass**

Run: `cargo test --workspace && cargo clippy --workspace --all-targets && cargo +nightly check --manifest-path fuzz/Cargo.toml --bins`
Expected: All unit, integration, `arbtest`, clippy, and nightly `libFuzzer` binary checks PASS with 0 warnings.

- [x] **Step 5: Commit**

```bash
git add Cargo.toml .gitignore src/lib.rs src/fuzz_internals.rs crates/rslmfit-fuzz-harnesses fuzz
git commit -m "feat(fuzz): add dual-runner workspace, white-box hooks, and Target 01 autodiff fuzzer"
```

---

### Task 2: Layer 2 — Wire Deserialization (`serde_wire_fuzz`) & Parameter/Tie/Prior/Constraint Graphs (`params_ties_priors_constraints`)

**Files:**
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t02_serde_wire.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t03_params_ties_priors.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/targets/mod.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/lib.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs`
- Modify: `fuzz/Cargo.toml`
- Create: `fuzz/fuzz_targets/serde_wire_fuzz.rs`
- Create: `fuzz/fuzz_targets/params_ties_priors_constraints.rs`
- Modify (if invariant gaps found): `src/params.rs`, `src/prior.rs`, `src/objective.rs`, `src/ode.rs`, `src/pde.rs`, `src/gp.rs`

**Interfaces:**
- Consumes: `rslmfit_fuzz_harnesses::rng::*`, `rslmfit::__fuzz_internals::{log_jacobian_det, log_jacobian_det_and_grad, eval_priors_cost_at_phi, eval_priors_cost_and_grad_at_phi, eval_priors_normal_equations_at_phi}`.
- Produces:
  ```rust
  pub fn fuzz_serde_wire(u: &mut Unstructured<'_>) -> arbitrary::Result<()>; // full JSON wire + mutated config fuzzer under #[cfg(feature = "serde")]; consumes 0 bytes and returns Ok(()) when serde disabled
  pub fn fuzz_params_ties_priors_constraints(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
  ```

- [x] **Step 1: Add failing tests to `crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs`**

Add:
1. `test_deserialized_adversarial_parameter_invariants` (`#[cfg(feature = "serde")]`): deserialize JSON `Parameter` values with `min > max`, `min = -1e308` & `max = 1e308` (`!(max - min).is_finite()`), `value: NaN` (via struct mutation post-deserialize), and `vary: true` paired with a cyclic `Tie::Alias`, pass into `ParamMapping::compile` / `Model::compile`, and assert `Err(FitError::*)` with zero panics and zero `NaN` entries in `initial_phi()` whenever `Ok`.
2. `test_serde_target_compiles_and_runs_under_current_features`: calls `fuzz_serde_wire(&mut Unstructured::new(b"{\"name\":\"p\",\"value\":1.0}"))`.
3. `arbtest_t02_serde_wire` and `arbtest_t03_params_ties_priors_constraints`.

- [x] **Step 2: Run `cargo test -p rslmfit-fuzz-harnesses` to verify failure**

Run: `cargo test -p rslmfit-fuzz-harnesses`
Expected: FAIL (`fuzz_serde_wire` and `fuzz_params_ties_priors_constraints` missing).

- [x] **Step 3: Implement `t02_serde_wire.rs`, `t03_params_ties_priors.rs`, and `fuzz` binaries (fixing any `rslmfit` validation gaps)**

- `t02_serde_wire.rs`: Under `#[cfg(feature = "serde")]`, Branch 1 dispatches raw byte slices to `serde_json::from_slice` across all existing `Deserialize` types (`ParamId`, `DerivedId`, `Parameter`, `Parameters`, `Prior`, `GridAxis`, `Objective`, `Weights`, `Loss`, `BinaryOp`, `GaussOrder`, `ParamLinearity`, `Extrapolation`, `OdeMethod`, `OdeConfig`, `Pde1DConfig`, `Pde2DConfig`, `EdgePadding`, `Deconv2DReport`, `GpKernel<1>`, `GpKernel<2>`, `GpMean`, `GpApproximation<1>`, `GpConfig<1>`, `GpPrediction`, `GpLooReport`, `SmoothCriterion`, `AutoSmoothConfig`, `ProfileOptions`, `ConfidenceContour2D`, `ProfileInterval`, `ProfileContourGrid2D`, `BootstrapMethod`, `BootstrapParamSummary`, `BootstrapResult`, `McmcConfig`, `McmcChain`, `NutsConfig`, `NutsDiagnostics`, `CvStrategy`, `CvReport`, `ModelComparison`, `BatchConfig`, `SandwichKind`, `TerminationReason`, `DerivedValue`, `FTestResult`, `LrtResult`, `KaastraGof`, `FitDiagnostics`, `FitSummary`); Branch 2 mutates deserialized configs and executes `compile` / `validate` / short 2-step `FitBuilder::run` / `OdeComponent` / `Pde1DComponent` / `GaussianProcess::fit` to verify zero panics/hangs. Fix any `rslmfit` consumer that panics on bypassed `pub` fields (e.g., `OdeConfig` / `Pde*Config` non-positive tolerances or `ParamMapping::compile` unvalidated bounds).
- `t03_params_ties_priors.rs`: Generates `1..=10` parameters with mixed bounds and directed `Tie` graphs (`Alias`, `Scale`, `Affine`, `LinearComb`, `tie_expr!`, including multi-hop diamonds, self-loops, and cycles), all `Prior` variants (incl. `SmoothnessL2`, `SmoothnessGrid2D`, `prior_expr!`), and `Constraint` (`Leq`, `Eq`). Asserts cycle/invalid rejection in Regime A; in Regime B asserts `phi -> theta -> phi` round-trip on `[-6.0, 6.0]^p`, bound compliance on `[-1e6, 1e6]^p`, `decode_values_and_jacobian` & `decode_jet2` vs central FD, `log_jacobian_det_and_grad` vs central FD of `log_jacobian_det`, and `eval_priors_cost_and_grad_at_phi` / `eval_priors_normal_equations_at_phi` vs central FD of `eval_priors_cost_at_phi`.

- [x] **Step 4: Verify default features, `--no-default-features`, clippy, and nightly `fuzz` check**

Run: `cargo test --workspace && cargo test -p rslmfit-fuzz-harnesses --no-default-features && cargo clippy --workspace --all-targets && cargo +nightly check --manifest-path fuzz/Cargo.toml --bins`
Expected: PASS with 0 warnings across both feature configurations.

- [x] **Step 5: Commit**

```bash
git add Cargo.toml src crates/rslmfit-fuzz-harnesses fuzz tests
git commit -m "feat(fuzz): add Layer 2 serde wire and parameter/tie/prior graph fuzz targets"
```

---

### Task 3: Layer 3 — Built-In Models (`models_and_components`), DAG/Tape CSE & Operators (`dag_tape_and_operators`), and Isolated Zero-Alloc Fuzzing (`tape_zero_alloc`)

**Files:**
- Create: `crates/rslmfit-fuzz-harnesses/src/model_gen.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t04_models_components.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t05_dag_tape_operators.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t06_tape_zero_alloc.rs`
- Create: `crates/rslmfit-fuzz-harnesses/tests/zero_alloc_fuzz.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/targets/mod.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/lib.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs`
- Modify: `fuzz/Cargo.toml`
- Create: `fuzz/fuzz_targets/models_and_components.rs`
- Create: `fuzz/fuzz_targets/dag_tape_and_operators.rs`
- Create: `fuzz/fuzz_targets/tape_zero_alloc.rs`

**Interfaces:**
- Consumes: `rslmfit::models::*` (all 11 families), `rslmfit::{Component, DualComponent, FdComponent, FdMode, FixedCurve, Extrapolation, MapDomain, Model, CompiledModel, EvalScratch, GaussOrder, bin_intervals, bin_intervals_2d}`, `rslmfit::__fuzz_internals::is_jointly_linear`.
- Produces:
  - In `rslmfit_fuzz_harnesses::model_gen`:
    ```rust
    pub struct GeneratedDag1D {
        pub shared_dag: Model<f64>,   // reuses Arc<ExprNode> subtrees (n_cse >= 0)
        pub unshared_tree: Model<f64>, // deep-rebuilt structural clone with distinct Arcs (n_cse == 0)
        pub params: Parameters,
    }
    pub fn draw_builtin_leaf_1d(u: &mut Unstructured<'_>, prefix: &str, regime: Regime) -> arbitrary::Result<(Model<f64>, Vec<(String, f64)>)>;
    pub fn draw_dag_1d(u: &mut Unstructured<'_>, max_depth: usize, max_leaves: usize, regime: Regime) -> arbitrary::Result<GeneratedDag1D>;
    ```
  - In `rslmfit_fuzz_harnesses`:
    ```rust
    pub fn fuzz_models_and_components(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
    pub fn fuzz_dag_tape_and_operators(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
    pub fn fuzz_tape_zero_alloc(u: &mut Unstructured<'_>, alloc_counter: &dyn Fn() -> usize) -> arbitrary::Result<()>;
    ```

- [x] **Step 1: Write failing tests in `tests/arbtest_suite.rs` and `tests/zero_alloc_fuzz.rs`**

In `tests/zero_alloc_fuzz.rs`, install `#[global_allocator] static GLOBAL: CountingAlloc` using a `thread_local!` or single-threaded `--test-threads=1` / per-thread `Cell<usize>` counter so parallel threads never pollute each other's allocation deltas:
```rust
thread_local! {
    static THREAD_ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
```
Add `test_zero_alloc_across_shrinking_and_equal_slice_lengths` (evaluating a CSE DAG with nonlinear `tie_expr!` at `m = 64`, then checking `0` allocations across `m = 64, 17, 1, 64`) and `arbtest_t06_tape_zero_alloc`.
In `tests/arbtest_suite.rs`, add `arbtest_t04_models_and_components` and `arbtest_t05_dag_tape_and_operators`.

- [x] **Step 2: Run `cargo test -p rslmfit-fuzz-harnesses` to verify failure**

Run: `cargo test -p rslmfit-fuzz-harnesses`
Expected: FAIL (`model_gen` and Targets 04–06 not yet defined).

- [x] **Step 3: Implement `model_gen.rs`, Targets 04–06, and `fuzz` wrappers**

- `t04_models_components.rs`: Covers every struct across all 11 modules in `src/models/*` (including `Gaussian2D` and `TensorBSpline2D` on `(f64, f64)` coordinates) plus `DualComponent`, `FdComponent` (`Forward`, `Central`, `Ridders`), `MapDomain`, and PCHIP `FixedCurve` (`Extrapolation` variants). Checks Regime A no-panic across `eval_into`, `eval_and_jacobian_into`, `eval_jet2_into`, `eval_x_deriv_into`, `bound_derived_specs`; checks Regime B analytic derivatives and derived gradients vs 4-point central FD (respecting positive domains `T > 0.25, x > 0.25` for `Planck`/`FermiDirac`/`BoseEinstein`/`PowerLaw`/`LogPolynomial`) and `BSpline` partition-of-unity (`sum == 1.0` within `1e-12`).
- `t05_dag_tape_operators.rs`: Generates `GeneratedDag1D` (`depth <= 4`, `leaves <= 6`, `n <= 32`) plus 2D operator trees (`convolve_2d`, `convolve_grid_2d`, `integrate_bins_2d`). Checks: (1) CSE `shared_dag` vs `unshared_tree` `eval`, `eval_and_jacobian`, and `eval_directional_d2` match within `1e-12 * (1.0 + scale)`; (2) tape AD vs central FD over `phi`; (3) for every parameter subset marked linear by `is_jointly_linear`, evaluating `eval_and_jacobian` at two distinct settings of those linear parameters yields identical Jacobian columns within `1e-11`; (4) uniform-grid interior agreement between `convolve_grid` and `convolve` (and 2D counterparts).
- `t06_tape_zero_alloc.rs` & `fuzz/fuzz_targets/tape_zero_alloc.rs`: Compiles arbitrary CSE DAGs + `Tie` graphs, warms up `EvalScratch`, and asserts `alloc_counter()` delta is `0` across `eval`, `eval_and_jacobian`, and `eval_directional_d2`. Fix any accidental heap allocation in `rslmfit` hot paths if discovered!

- [x] **Step 4: Run full workspace tests, clippy, and nightly `fuzz` check**

Run: `cargo test --workspace && cargo clippy --workspace --all-targets && cargo +nightly check --manifest-path fuzz/Cargo.toml --bins`
Expected: PASS (`0` heap allocations in `zero_alloc_fuzz`, `0` warnings).

- [x] **Step 5: Commit**

```bash
git add src crates/rslmfit-fuzz-harnesses fuzz tests
git commit -m "feat(fuzz): add Layer 3 model, DAG/CSE tape, and zero-allocation fuzz targets"
```

---

### Task 4: Layer 4 — Statistical Objectives (`objectives_and_common`) & All 12+1 Solvers + Auto-Smoothing (`solvers_and_smoothing`)

**Files:**
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t07_objectives_common.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t08_solvers_smoothing.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/targets/mod.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/lib.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs`
- Modify: `fuzz/Cargo.toml`
- Create: `fuzz/fuzz_targets/objectives_and_common.rs`
- Create: `fuzz/fuzz_targets/solvers_and_smoothing.rs`

**Interfaces:**
- Consumes: `rslmfit_fuzz_harnesses::{rng::*, model_gen::*}`, `rslmfit::{Objective, Weights, Loss, FitProblem, FitBuilder, TrustRegionLm, Trf, PoissonFisher, SparseLm, SparseJacobian, VarPro, NnlsLasso, Lbfgs, LbfgsB, NelderMead, DifferentialEvolution, MultiStart, BasinHopping, SamplingStrategy, AugmentedLagrangian, Constraint, AutoSmoothConfig, SmoothCriterion, CallbackAction}`, `rslmfit::__fuzz_internals::{wstat_bin_profile, neg_log_phi_and_mills, eval_problem_cost_at_phi, eval_problem_cost_and_grad_at_phi}`.
- Produces:
  ```rust
  pub fn fuzz_objectives_and_common(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
  pub fn fuzz_solvers_and_smoothing(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
  ```

- [x] **Step 1: Add failing `arbtest_t07_objectives_and_common` and `arbtest_t08_solvers_and_smoothing` tests in `tests/arbtest_suite.rs`**

Include a deterministic smoke test `test_all_solvers_handle_callback_early_stop_and_singular_inputs` exercising all 12 solvers + `AugmentedLagrangian` with `CallbackAction::Stop` at iteration 1 and rank-deficient data.

- [x] **Step 2: Run `cargo test -p rslmfit-fuzz-harnesses` to verify failure**

Run: `cargo test -p rslmfit-fuzz-harnesses`
Expected: FAIL (`fuzz_objectives_and_common` and `fuzz_solvers_and_smoothing` undefined).

- [x] **Step 3: Implement `t07_objectives_common.rs`, `t08_solvers_smoothing.rs`, and `fuzz` binaries**

- `t07_objectives_common.rs` (`n <= 24`): Regime A tests `Objective::validate`, `Weights` (including non-symmetric / indefinite `Weights::Covariance`), `wstat_bin_profile`, and `neg_log_phi_and_mills` across extreme `z in [-1e6, 1e6]` and counts. Regime B constructs valid `(Objective, Weights, Loss, Vec<Prior>)` problems (strictly positive model predictions for `PoissonCash`, `PoissonWStat`, `NegativeBinomial`, `PoissonGaussianBg`; `(0.05, 0.95)` predictions for `Binomial`; SPD `L * L^T + 0.1 * I` for GLS `Weights::Covariance`) and verifies `eval_problem_cost_and_grad_at_phi` matches 4-point central FD of `eval_problem_cost_at_phi` across every variant!
- `t08_solvers_smoothing.rs` (`n <= 24`, `n_free <= 6`, `max_iter <= 20`, `MultiStart` `n_starts <= 4`, `BasinHopping` `n_hops <= 3`, `DifferentialEvolution` `pop_size <= 8, max_gen <= 6`, `AutoSmoothConfig` `max_outer_iter <= 8`):
  - Regime A routes arbitrary problems into all 12 solvers + `AugmentedLagrangian` + `fit_auto_smooth` (`RemlFellnerSchall`, `Gcv`, `Aicc`), asserting bounded termination and `assert_fit_report_invariants` on every `Ok(FitReport)`.
  - Regime B runs 4 structured differential checks (guarding converged parameter-vector comparisons with `sigma_min / sigma_max >= 1e-5` or a small `Prior::Gaussian` ridge, otherwise comparing optimal objective cost): (a) `SparseJacobian::from_dense` CSR `matvec`, `t_matvec`, `gram_matrix`, and `SparseLm` colored-FD vs dense `J*v`, `J^T*u`, `J^T*J`, and dense `TrustRegionLm`; (b) `VarPro` vs `TrustRegionLm` optimal cost on well-conditioned `Gaussian + Linear` problems with optional GLS / quadratic priors; (c) `NnlsLasso` active-set non-negativity (`>= 0.0`) and KKT optimality on positive basis unmixing; (d) `PoissonFisher` deviance decrease on `PoissonCash` and `PoissonWStat` synthetic spectra.

- [x] **Step 4: Run tests, clippy, and nightly `fuzz` check**

Run: `cargo test --workspace && cargo clippy --workspace --all-targets && cargo +nightly check --manifest-path fuzz/Cargo.toml --bins`
Expected: PASS with 0 warnings.

- [x] **Step 5: Commit**

```bash
git add src crates/rslmfit-fuzz-harnesses fuzz tests
git commit -m "feat(fuzz): add Layer 4 statistical objectives and 12-solver differential fuzzers"
```

---

### Task 5: Layer 5 — ODE/PDE Integrators (`ode_and_pde`), 2D Deconvolution & Baselines (`deconv2d_and_baseline`), and Gaussian Processes (`gaussian_process`)

**Files:**
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t09_ode_pde.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t10_deconv2d_baseline.rs`
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t11_gaussian_process.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/targets/mod.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/lib.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs`
- Modify: `fuzz/Cargo.toml`
- Create: `fuzz/fuzz_targets/ode_and_pde.rs`
- Create: `fuzz/fuzz_targets/deconv2d_and_baseline.rs`
- Create: `fuzz/fuzz_targets/gaussian_process.rs`

**Interfaces:**
- Consumes: `rslmfit::{OdeComponent, OdeConfig, OdeMethod, OdeSystem, Pde1DComponent, Pde1DConfig, Pde2DComponent, Pde2DConfig, PdeBoundary, ChannelPoint}`, `rslmfit::baseline::{snip, arpls}`, `rslmfit::deconv2d::{EdgePadding, RlDeconvConfig, FistaDeconvConfig, richardson_lucy_2d, fista_deconv_2d, wiener_deconv_2d}`, `rslmfit::gp::{GaussianProcess, GpApproximation, GpConfig, GpKernel, GpMean}`.
- Produces:
  ```rust
  pub fn fuzz_ode_and_pde(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
  pub fn fuzz_deconv2d_and_baseline(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
  pub fn fuzz_gaussian_process(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
  ```

- [ ] **Step 1: Add failing `arbtest_t09_ode_and_pde`, `arbtest_t10_deconv2d_and_baseline`, and `arbtest_t11_gaussian_process` tests in `tests/arbtest_suite.rs`**

Include deterministic edge checks for `OdeConfig { max_steps: 0, rtol: -1.0, atol: 0.0, .. }`, prime-sized `7x11` `richardson_lucy_2d` flux conservation, and duplicate-coordinate `GaussianProcess::fit`.

- [ ] **Step 2: Run `cargo test -p rslmfit-fuzz-harnesses` to verify failure**

Run: `cargo test -p rslmfit-fuzz-harnesses`
Expected: FAIL (Targets 09–11 undefined).

- [ ] **Step 3: Implement `t09_ode_pde.rs`, `t10_deconv2d_baseline.rs`, `t11_gaussian_process.rs`, and `fuzz` wrappers**

- `t09_ode_pde.rs` (ODE `D in 1..=2`, `n_times <= 16`, `max_steps <= 200`; 1D PDE `nx in 4..=12, nt in 2..=12`; 2D PDE `nx, ny in 4..=8, nt in 2..=8`): Regime A tests unsorted/duplicate/negative-span times and invalid `OdeConfig`/`Pde*Config`. Regime B checks `Dopri5` vs `StiffTrBdf2` trajectory agreement (`<= 1e-4`) on smooth 2-state decay/oscillator systems, single-channel & `ChannelPoint` `Dual`/`Jet2` sensitivities vs central FD, 1D Crank–Nicolson & 2D ADI PDE `Dual`/`Jet2` sensitivities vs central FD across `Dirichlet`/`Neumann`/`Robin`/`Periodic` BCs, and 1D/2D homogeneous zero-flux Neumann + zero-reaction discrete integral conservation (`<= 1e-11`).
- `t10_deconv2d_baseline.rs` (1D `len <= 64, max_iter <= 20`; 2D `0..=16 x 0..=16`, PSF `0..=7 x 0..=7`, `max_iter <= 15`): Regime A tests `snip`, `arpls`, and direct `pub`-field mutations of `RlDeconvConfig` / `FistaDeconvConfig` + `wiener_deconv_2d` on empty/oversized/negative/non-finite inputs. Regime B checks `richardson_lucy_2d` pixel non-negativity (`>= 0.0`) and `EdgePadding::Periodic` unregularized (`tv_lambda == 0.0`, `background: None`) flux conservation (`|sum(est) - sum(obs)| <= 1e-9 * sum(obs)`), `fista_deconv_2d` non-negativity and cost reduction, and noiseless periodic `wiener_deconv_2d` inversion.
- `t11_gaussian_process.rs` (`D in {1, 2}`, `n_train <= 18`, `n_query <= 12`, `n_inducing <= 12`, `max_iter <= 12`): Regime A tests duplicate points, collinear `GpMean::{Linear, Quadratic}`, `n_train == 0`, and adversarial `GpConfig`. Regime B verifies `GpKernel` algebra (`+`, `*`, ARD, `Periodic`, `RationalQuadratic`, `Matern*`, `Linear`, `WhiteNoise`) symmetry (`<= 1e-13`) and predictive variance `>= 0.0`, `FittedGp::analytic_loo_cv` vs explicit `N`-fold LOO refits with fixed hyperparameters (`<= 1e-7`), `GpApproximation::fitc_points(x_train)` vs `Exact` posterior mean, and `FixedGpComponent` / `fit_semiparametric`.

- [ ] **Step 4: Run tests, clippy, and nightly `fuzz` check**

Run: `cargo test --workspace && cargo clippy --workspace --all-targets && cargo +nightly check --manifest-path fuzz/Cargo.toml --bins`
Expected: PASS with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src crates/rslmfit-fuzz-harnesses fuzz tests
git commit -m "feat(fuzz): add Layer 5 ODE/PDE, 2D deconvolution/baseline, and GP fuzz targets"
```

---

### Task 6: Layer 6 — Multi-Dataset/ODR/Batch & Inference/Samplers (`global_multioutput_odr_batch_and_inference`), Extended Sweep & Architecture Docs

**Files:**
- Create: `crates/rslmfit-fuzz-harnesses/src/targets/t12_global_inference.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/targets/mod.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/src/lib.rs`
- Modify: `crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs`
- Modify: `fuzz/Cargo.toml`
- Create: `fuzz/fuzz_targets/global_multioutput_odr_batch_and_inference.rs`
- Modify: `docs/architecture.md`
- Modify: `docs/architecture/batch-and-tests.md`

**Interfaces:**
- Consumes: `rslmfit::{GlobalFit, GlobalDataset, MultiOutputModel, ComplexModel, ChannelPoint, OdrBuilder, OdrMethod, BatchConfig, SandwichKind, ProfileOptions, BootstrapConfig, BootstrapMethod, EnsembleSampler, McmcConfig, NutsSampler, NutsConfig, CvConfig, CvStrategy, compare_models, cross_validate}`.
- Produces:
  ```rust
  pub fn fuzz_global_multioutput_odr_batch_and_inference(u: &mut Unstructured<'_>) -> arbitrary::Result<()>;
  pub const ALL_TARGETS: &[(&str, fn(&mut Unstructured<'_>) -> arbitrary::Result<()>)]; // all 11 standard Unstructured targets (Targets 01-05, 07-12)
  ```

- [ ] **Step 1: Add failing `arbtest_t12_global_inference` and `test_all_targets_handle_empty_and_short_byte_slices` to `tests/arbtest_suite.rs`**

`test_all_targets_handle_empty_and_short_byte_slices` iterates over every `(name, fn_ptr)` in `ALL_TARGETS` (plus `fuzz_tape_zero_alloc` in `zero_alloc_fuzz.rs`) and feeds `&[]`, `&[0]`, `&[1, 2]`, and `&[0xFF; 8]`, asserting zero panics across all 12 targets.

- [ ] **Step 2: Run `cargo test -p rslmfit-fuzz-harnesses` to verify failure**

Run: `cargo test -p rslmfit-fuzz-harnesses`
Expected: FAIL (`fuzz_global_multioutput_odr_batch_and_inference` and `ALL_TARGETS` undefined).

- [ ] **Step 3: Implement `t12_global_inference.rs`, `ALL_TARGETS`, and `fuzz` binary**

Cap dimensions strictly (`2..=3` datasets/channels of `<= 16` points, batch `<= 8`, profile `max_steps <= 12` & `4x4` grid, `BootstrapConfig` `n_samples <= 10`, `McmcConfig` `n_walkers <= 8, n_steps <= 10`, `NutsConfig` `n_chains <= 2, n_warmup <= 8, n_samples <= 8, max_tree_depth <= 4`, `CvConfig` `k <= 4`). Implement the 3 sub-dispatches from Section 7 Target 12 of the spec:
- Sub-dispatch A: `GlobalFit` (shared + local params + local priors, regularized with a small `Prior::Gaussian` ridge or `sigma_min / sigma_max >= 1e-5` guard when comparing parameter vectors) Schur-complement solution vs single concatenated `MultiOutputModel` / indicator-weighted `TrustRegionLm` problem in Regime B; mismatched/underdetermined datasets in Regime A.
- Sub-dispatch B: `MultiOutputModel`/`ComplexModel` channel residuals & `r_squared`; `OdrMethod::ExactOdr` vs `OdrMethod::EffectiveVariance` identity on affine linear `y = a*x + b` with diagonal `(sigma_x, sigma_y)` (and adversarial `2x2` `cov_xy` in Regime A); `CompiledModel::fit_batch`, `fit_batch_heterogeneous`, and `Model::fit_batch_with_params` parity with sequential fits within `1e-12`.
- Sub-dispatch C: `FitReport` methods (`sandwich_covariance_hc` `HC0..HC3`, `prediction_band`, `confidence_band`, `f_test`, `likelihood_ratio_test`, `kaastra_gof`, `diagnostics`, `eval_derived`) under rank-deficient Jacobians; 1D/2D/derived profile likelihoods; direct `pub`-field mutations of `BootstrapConfig` across all 5 `BootstrapMethod`s + BCa; `EnsembleSampler` & `NutsSampler` (including singular `cov_phi`); `compare_models` (AIC/AICc/BIC weight sums `== 1.0` within `1e-12`) and `cross_validate` (`KFold` & `LeaveOneOut` with direct `pub`-field mutations of `CvConfig`).

- [ ] **Step 4: Run extended multi-second verification sweep, `cargo package --list`, and short nightly `cargo fuzz` build/smoke**

Run:
```bash
ARBTEST_BUDGET_MS=1500 cargo test --workspace
cargo test --workspace --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
cargo clippy --workspace --all-targets --all-features
cargo package -p rslmfit --list --allow-dirty
cargo +nightly check --manifest-path fuzz/Cargo.toml --bins
```
Expected: All 12 `arbtest` targets pass 1.5s sweeps each (~18s total), `--no-default-features` passes, `rustdoc` has 0 warnings (confirming `__fuzz_internals` is hidden cleanly), `cargo package -p rslmfit --list` contains zero `crates/` or `fuzz/` files, and all 12 nightly `fuzz` binaries compile cleanly.

- [ ] **Step 5: Update `docs/architecture.md` and `docs/architecture/batch-and-tests.md` and validate links/Mermaid**

Update [`docs/architecture.md`](../../architecture.md) and [`docs/architecture/batch-and-tests.md`](../../architecture/batch-and-tests.md) to include `crates/rslmfit-fuzz-harnesses` (`arbtest` dual-runner + 12 targets) and `fuzz/` (`cargo-fuzz` nightly runner) without raw `<T>` tags or unquoted special characters in Mermaid labels, and run a link/fence/Mermaid validator across `docs/`.

- [ ] **Step 6: Commit implementation and architecture docs**

```bash
git add src crates/rslmfit-fuzz-harnesses fuzz tests
git commit -m "feat(fuzz): add Layer 6 global/ODR/batch/inference fuzz target and complete 12-target suite"
git add docs/architecture.md docs/architecture/batch-and-tests.md
git commit -m "docs(architecture): document dual-runner fuzzing workspace and 12 target layers"
```
