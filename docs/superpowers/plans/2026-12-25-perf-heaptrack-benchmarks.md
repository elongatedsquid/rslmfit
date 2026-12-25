# Whole-Project `perf` & `heaptrack` Benchmark and Zero-Allocation Stress Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a zero-dependency, 6-target `harness = false` benchmark and zero-allocation verification suite covering every module of `rslmfit`, plus a `scripts/profile.sh` runner for Linux `perf` and `heaptrack` and synchronized architecture documentation.

**Architecture:** Six standalone `[[bench]]` binaries share deterministic RNG, CLI parsing, timing, and synthetic dataset generators in `benches/common/mod.rs`. `zero_alloc_stress` installs a `CountingAlloc` `GlobalAlloc` to enforce 0-allocation hot-loop invariants and audit ODE/PDE/operator allocations, while the other five targets use the default system allocator so `perf` and `heaptrack` capture unpolluted CPU and heap profiles across all five crate layers.

**Tech Stack:** Rust 2024, `rslmfit` (all default features), `nalgebra`, Linux `perf`, `heaptrack` / `heaptrack_print`, Bash + Python 3 (stdlib only for JSON parsing in `scripts/profile.sh`).

**Spec:** `docs/superpowers/specs/2026-12-25-perf-heaptrack-benchmarks-design.md`

## Global Constraints

- Zero new crates added to `Cargo.toml` (`std` + existing `rslmfit` / `nalgebra` only).
- All bench files must compile cleanly under `rslmfit`'s strict `[lints.clippy]` and `[lints.rust]` (verified with `cargo clippy --benches --all-targets`).
- `[profile.profiling]` inherits `release` with `debug = true`; `benches/` and `scripts/` added to `package.exclude`.
- `scripts/profile.sh` builds with `RUSTFLAGS="-C force-frame-pointers=yes"` and defaults `perf` to `-e cpu-clock` for `perf_event_paranoid = 2` compatibility (overridable via `--perf-event` / `PERF_EVENT`).
- `docs/architecture.md` and `docs/architecture/batch-and-tests.md` updated and validated for relative links and Mermaid syntax.

## Review Focus

- Unknown `--scenario` name or invalid `--scale` / `--iters` CLI argument should fail with a clear error message and non-zero exit code (not silently run 0 scenarios or panic).
- `zero_alloc_stress` must distinguish hard zero-alloc invariants (must be 0 allocs/iter, failing non-zero if violated) from audit-only paths (printing exact `allocs/iter` and `bytes/iter`) without false failures from stdout/formatting inside the measured window.
- Every solver/fit scenario must validate finiteness / non-error outcomes (no silent `.ok()` swallowing failures that would benchmark an early-exit error path instead of real work).
- `scripts/profile.sh` must handle both `.zst` and `.gz` `heaptrack` outputs and cleanly report if `perf` fails due to kernel permissions rather than aborting silently.
- All `benches/*.rs` targets must run cleanly under `cargo bench --bench <name> -- --scale small` (fast smoke mode) as well as `--scale medium` for profiling.

---

### Task 1: Cargo Configuration & Shared Benchmark Harness (`benches/common/mod.rs`)

**Files:**
- Modify: `Cargo.toml`
- Create: `benches/common/mod.rs`

**Interfaces:**
- Produces in `benches/common/mod.rs`:
  - `pub enum Scale { Small, Medium, Large }`
  - `pub struct BenchConfig { pub scenarios: Vec<String>, pub scale: Scale, pub iters_override: Option<usize>, pub warmup: usize, pub list_only: bool, pub strict: bool }`
  - `pub fn parse_args(bin_name: &str) -> BenchConfig`
  - `pub struct Rng` (`new(seed: u64)`, `next_f64()`, `normal(mean, std)`, `poisson(lambda)`)
  - `pub struct BenchRunner` (`new(config: BenchConfig)`, `run<F>(&mut self, name: &str, default_iters: usize, f: F)`, `finish() -> !` or `Result`)
  - Deterministic dataset helpers (`make_spectrum_1d`, `make_poisson_spectrum`, `make_grid_2d`, `make_gp_points`).

- [ ] **Step 1:** Update `Cargo.toml` to add `benches/` and `scripts/` to `package.exclude`, add `[profile.profiling]`, and declare all 6 `[[bench]]` entries with `harness = false` (or add each `[[bench]]` entry as its file is created so every commit builds cleanly — add `[profile.profiling]` and `exclude` now, and add each `[[bench]]` with its task!).
- [ ] **Step 2:** Create `benches/common/mod.rs` implementing `Scale`, `BenchConfig`, `parse_args` (including `--list`, `--scenario`, `--scale`, `--iters`, `--warmup`, `--strict`, and rejecting unknown flags/scenarios cleanly), `Rng`, `BenchRunner`, and synthetic dataset generators.
- [ ] **Step 3:** Commit `Cargo.toml` + `benches/common/mod.rs` once Task 2 compiles against it (or keep Task 1 + Task 2 together so `benches/common/mod.rs` is compiled and verified immediately).

### Task 2: `benches/zero_alloc_stress.rs` (Zero-Allocation Verification & Allocation Audit)

**Files:**
- Create: `benches/zero_alloc_stress.rs`
- Modify: `Cargo.toml` (add `[[bench]] name = "zero_alloc_stress" harness = false`)

**Interfaces:**
- Consumes: `common::{BenchConfig, Scale, parse_args, Rng, ...}`
- Produces: standalone zero-alloc stress binary with `CountingAlloc` `GlobalAlloc`.

- [ ] **Step 1:** Implement `CountingAlloc` tracking `(alloc_count, alloc_bytes)` with atomic counters and a `measure_allocs(|| ...)` helper that performs zero formatting/printing inside the measured block.
- [ ] **Step 2:** Add hard zero-alloc scenarios (`assert!(allocs == 0)` after warmup) covering:
  - `composite_tied_bounded` (`Gaussian + Lorentzian + Voigt + Bortel + Hypermet + Linear` with `Tie::alias`, `tie_expr!`, bounds) for `eval`, `eval_and_jacobian`, `eval_directional_d2`.
  - `all_peak_and_spectroscopy_models` (`PseudoVoigt`, `SkewedGaussian`, `SplitGaussian`, `CrystalBall`, `DoniachSunjic`, `Fano`, `Moffat`, `PearsonVII`, `StudentsTPeak`).
  - `physics_kinetics_periodic_step_poly` (`Exponential`, `BiExponential`, `PowerLaw`, `LogPolynomial`, `ResolutionCurve`, `Sine`, `DampedSine`, `Hill`, `MichaelisMenten`, `StretchedExponential`, `Planck`, `FermiDirac`, `BoseEinstein`, `ErfcStep`, `LogisticStep`, `Constant`, `Quadratic`, `Polynomial`, `Chebyshev`).
  - `splines_1d_2d` (`BSpline`, `TensorBSpline2D`, `Gaussian2D`).
  - `dag_operators_1d_2d` (`warp_x`, `integrate_bins`, `integrate_bins_2d`, `convolve`, `convolve_grid`, `convolve_2d`, `convolve_grid_2d`, `FixedCurve`).
  - `special_and_autodiff` (`erf`, `erfc`, `erfcx`, `faddeeva_w`, `Dual`, `Jet2`).
- [ ] **Step 3:** Add allocation-audit scenarios (`ode_dormand_prince`, `ode_trbdf2`, `pde_1d`, `pde_2d`) that print exact `allocs/iter` and `bytes/iter` (failing only under `--strict` if > 0, or promoted to hard zero-alloc if they are already 0!).
- [ ] **Step 4:** Verify with `cargo clippy --bench zero_alloc_stress` and `cargo bench --bench zero_alloc_stress -- --scale small`.
- [ ] **Step 5:** Commit `Cargo.toml`, `benches/common/mod.rs`, `benches/zero_alloc_stress.rs`.

### Task 3: `benches/models_and_operators.rs`

**Files:**
- Create: `benches/models_and_operators.rs`
- Modify: `Cargo.toml` (add `[[bench]] name = "models_and_operators" harness = false`)

- [ ] **Step 1:** Implement scenarios: `compile_large_dag_cse`, `eval_all_11_families`, `special_and_autodiff`, `splines_1d_2d`, `operators_1d_2d`, `baselines_snip_arpls`.
- [ ] **Step 2:** Verify with `cargo clippy --bench models_and_operators` and `cargo bench --bench models_and_operators -- --scale small`.
- [ ] **Step 3:** Commit.

### Task 4: `benches/solvers_and_smoothing.rs`

**Files:**
- Create: `benches/solvers_and_smoothing.rs`
- Modify: `Cargo.toml` (add `[[bench]] name = "solvers_and_smoothing" harness = false`)

- [ ] **Step 1:** Implement scenarios covering all 8 objectives, robust losses, GLS, all 12 solvers (`TrustRegionLm`, `Trf`, `PoissonFisher`, `SparseLm`, `NnlsLasso`, `VarPro`, `Lbfgs`, `LbfgsB`, `NelderMead`, `DifferentialEvolution`, `MultiStart`, `BasinHopping`), `AugmentedLagrangian` (constraints + priors), and `fit_auto_smooth` (`REML`, `GCV`, `AICc`).
- [ ] **Step 2:** Verify with `cargo clippy --bench solvers_and_smoothing` and `cargo bench --bench solvers_and_smoothing -- --scale small`.
- [ ] **Step 3:** Commit.

### Task 5: `benches/ode_pde_deconv_gp.rs`

**Files:**
- Create: `benches/ode_pde_deconv_gp.rs`
- Modify: `Cargo.toml` (add `[[bench]] name = "ode_pde_deconv_gp" harness = false`)

- [ ] **Step 1:** Implement scenarios: `ode_dormand_prince`, `ode_stiff_trbdf2`, `pde_1d_cn`, `pde_2d_adi`, `deconv2d_all` (`richardson_lucy_2d` RL + RL-TV, `fista_deconv_2d`, `wiener_deconv_2d`), `gp_exact_and_kriging` (`GaussianProcess`, Universal Kriging, `analytic_loo_cv`, `FixedGpComponent`), `gp_fitc_and_semiparametric`.
- [ ] **Step 2:** Verify with `cargo clippy --bench ode_pde_deconv_gp` and `cargo bench --bench ode_pde_deconv_gp -- --scale small`.
- [ ] **Step 3:** Commit.

### Task 6: `benches/specialized_fits.rs`

**Files:**
- Create: `benches/specialized_fits.rs`
- Modify: `Cargo.toml` (add `[[bench]] name = "specialized_fits" harness = false`)

- [ ] **Step 1:** Implement scenarios: `global_fit_schur`, `multi_output_and_complex`, `odr_exact_and_effvar`, `batch_homogeneous`, `batch_heterogeneous`.
- [ ] **Step 2:** Verify with `cargo clippy --bench specialized_fits` and `cargo bench --bench specialized_fits -- --scale small`.
- [ ] **Step 3:** Commit.

### Task 7: `benches/inference_and_sampling.rs`

**Files:**
- Create: `benches/inference_and_sampling.rs`
- Modify: `Cargo.toml` (add `[[bench]] name = "inference_and_sampling" harness = false`)

- [ ] **Step 1:** Implement scenarios: `report_diagnostics_and_sandwich`, `profile_likelihood_1d_2d_derived`, `bootstrap_all_modes`, `mcmc_ensemble`, `nuts_hmc`, `model_selection_cv`.
- [ ] **Step 2:** Verify with `cargo clippy --bench inference_and_sampling` and `cargo bench --bench inference_and_sampling -- --scale small`.
- [ ] **Step 3:** Commit.

### Task 8: Profiling Runner (`scripts/profile.sh`), Architecture Docs, & End-to-End Verification

**Files:**
- Create: `scripts/profile.sh`
- Modify: `docs/architecture.md`
- Modify: `docs/architecture/batch-and-tests.md`

- [ ] **Step 1:** Create executable `scripts/profile.sh` supporting `--mode <all|bench|zero-alloc|perf|heaptrack>`, `--target <name|all>`, `--scenario <name|all>`, `--scale <small|medium|large>`, `--perf-event <event>`, and writing per-target `perf` & `heaptrack` reports plus `target/profiling/SUMMARY.md`.
- [ ] **Step 2:** Run `scripts/profile.sh --mode all --scale small` (or `medium`) to verify `zero_alloc_stress`, `perf`, and `heaptrack` end-to-end across all 6 targets, and capture the baseline hotspot & allocation findings!
- [ ] **Step 3:** Update `docs/architecture.md` and `docs/architecture/batch-and-tests.md` to document the 6-target benchmark & profiling suite and validate relative links + Mermaid syntax.
- [ ] **Step 4:** Run full verification (`cargo clippy --all-targets`, `cargo test --lib`, `cargo bench --no-run`) and commit.
