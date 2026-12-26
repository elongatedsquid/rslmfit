# Explicit Moré–Sorensen Trust-Region Engine & HPGe `Hypermet` Doublets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a shared Moré–Sorensen explicit trust-region subproblem engine and `TrustRegionScale` / `TrustRegionStep` controls to `rslmfit` (`Trf` default, `TrustRegionLm` opt-in) and upgrade IAEA 1995 `ADD*` HPGe doublets in `bench_rslmfit` to tied-shape `Hypermet` doublets.

**Architecture:** Extract a safeguarded 1D Newton Moré–Sorensen secular-equation solver into `src/solvers/common.rs` with thin-SVD and symmetric-eigen wrappers factored once per outer iteration. Upgrade `Trf` to default to explicit trust-region radius + `Isotropic` scaling (preserving `NielsenDamping` via builder) and add opt-in `MoreSorensen` / `Isotropic` support to `TrustRegionLm` while keeping its `NielsenDamping` + `Jacobian` defaults unchanged. In `bench_rslmfit`, fit IAEA 1995 `ADD*` HPGe doublets using two tied-shape `Hypermet` peaks + linear continuum under `PoissonCash` + `PoissonFisher`.

**Tech Stack:** Rust 2024, `nalgebra`, `serde` (optional), `rslmfit-fuzz-harnesses` (`arbtest`), `bench_rslmfit`, Python/SciPy (Dolan–Moré profiles), Typst.

**Spec:** `docs/superpowers/specs/2026-12-26-explicit-trust-region-trf-lm-design.md`

## Global Constraints

- Rust 2024 edition, zero new crate dependencies.
- Passes `cargo test --workspace`, `cargo test --no-default-features`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo clippy --all-targets --no-default-features -- -D warnings`, and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`.
- New public enums (`TrustRegionScale`, `TrustRegionStep`) derive `Debug, Clone, Copy, PartialEq, Eq, Default` and `#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]`.
- Maintain architecture docs (`docs/architecture.md`, `docs/architecture/objectives-and-solvers.md`, `docs/architecture/flows/solver-dispatch-and-meta.md`) in sync with code.
- Atomic, scoped Conventional Commits; never push or publish without explicit user request.

## Review Focus

- Zero-gradient, rank-deficient, singular, and near-overflowing Jacobians in `solve_more_sorensen_from_spectrum` (must never divide by zero, NaN, or loop infinitely).
- Active-bound Coleman–Li curvature (`cl_curv > 0`) and `TrustRegionLm` bound-transform curvature (`bound_curv > 0`) in the `MoreSorensen` path.
- `initial_radius` validation (non-finite or $\le 0$ falls back safely to auto radius).
- `no-default-features` compilation (no accidental `serde` or `rayon` usage outside feature gates).
- Zero regressions on `nist` (54/54), `bounded_nlls` (20/20), and `zero_alloc_stress` (18/18).

---

### Task 1: Shared Moré–Sorensen Solver & Public Config Enums (`rslmfit`)

**Files:**
- Modify: `src/solvers/common.rs`, `src/solvers/mod.rs`, `src/lib.rs`

- [ ] Add `TrustRegionScale` (`Jacobian`, `Isotropic`) and `TrustRegionStep` (`NielsenDamping`, `MoreSorensen`) enums in `src/solvers/common.rs` with full rustdoc and `serde` derives, and re-export from `src/solvers/mod.rs` and `src/lib.rs`.
- [ ] Write unit tests in `src/solvers/common.rs` covering interior step ($\|p_0\| \le \Delta$), active boundary step ($\|p(\alpha)\| = \Delta$ within $10^{-3}$), rank-deficient/singular Jacobian, zero gradient, and symmetric-eigen wrapper.
- [ ] Implement `MoreSorensenStep`, `MoreSorensenFactor`, `solve_more_sorensen_from_spectrum`, `factor_more_sorensen_svd`, and `factor_more_sorensen_sym` in `src/solvers/common.rs` so outer iterations factor once and inner radius reductions run $O(p)$ scalar secular iterations.
- [ ] Run `cargo test --lib solvers::common` and `cargo clippy --lib -- -D warnings`.
- [ ] Commit: `feat(solvers): add TrustRegionScale, TrustRegionStep, and Moré-Sorensen subproblem solver`.

### Task 2: Explicit Branch–Coleman–Li Trust-Region `Trf` (`rslmfit`)

**Files:**
- Modify: `src/solvers/trf.rs`

- [ ] Add `scale: TrustRegionScale` (default `Isotropic`), `step_strategy: TrustRegionStep` (default `MoreSorensen`), and `initial_radius: Option<f64>` (default `None`) fields + `with_scale`, `with_step_strategy`, `with_initial_radius` builders to `Trf`.
- [ ] Write unit tests in `src/solvers/trf.rs` for `Chebyquad[10x]`, `Chebyquad[100x]`, `Meyer[100x]`, `PowellSingular`, and bounded `BrownDennis_lower_x1`.
- [ ] Implement the `TrustRegionStep::MoreSorensen` loop in `Trf::solve` (factor once per outer iteration via `factor_more_sorensen_svd` or `factor_more_sorensen_sym` when `cl_curv > 0` or non-quadratic priors; projected + reflected + Cauchy feasible candidates; Moré $\Delta$ radius update) while preserving the `NielsenDamping` path.
- [ ] Run `cargo test --lib solvers::trf` and verify `bench_rslmfit --suite mgh` & `--suite bounded`.
- [ ] Commit: `feat(trf): add explicit Moré-Sorensen trust-region radius and TrustRegionScale`.

### Task 3: Opt-in `MoreSorensen` Mode in `TrustRegionLm` (`rslmfit`)

**Files:**
- Modify: `src/solvers/trust_region_lm.rs`

- [ ] Add `scale: TrustRegionScale` (default `Jacobian`), `step_strategy: TrustRegionStep` (default `NielsenDamping`), and `initial_radius: Option<f64>` (default `None`) fields + builders (`with_scale`, `with_step_strategy`, `with_initial_radius`) to `TrustRegionLm`.
- [ ] Write unit tests in `src/solvers/trust_region_lm.rs` verifying `MoreSorensen` + `Isotropic` on `Chebyquad[10x]` and `MoreSorensen` + `Jacobian` on bounded `BrownDennis_lower_x1`.
- [ ] Implement the `TrustRegionStep::MoreSorensen` inner loop in `TrustRegionLm::solve` (factor once per outer iteration; `clip_step_to_boundary`; `is_step_converged`; Moré $\Delta$ update) and honor `self.scale` in both step strategies.
- [ ] Run `cargo test --lib solvers::trust_region_lm` and `cargo test --workspace`.
- [ ] Commit: `feat(lm): add opt-in Moré-Sorensen step strategy and TrustRegionScale`.

### Task 4: Architecture Docs, README & Full `rslmfit` Verification

**Files:**
- Modify: `docs/architecture.md`, `docs/architecture/objectives-and-solvers.md`, `docs/architecture/flows/solver-dispatch-and-meta.md`, `README.md`, `src/lib.rs`

- [ ] Update architecture docs, `README.md`, and `src/lib.rs` to document `TrustRegionScale`, `TrustRegionStep`, explicit Moré–Sorensen `Trf`, and opt-in `TrustRegionLm` `MoreSorensen` mode.
- [ ] Run `cargo test --workspace`, `cargo test --no-default-features`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo clippy --all-targets --no-default-features -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`, and `cargo bench --bench zero_alloc_stress`.
- [ ] Commit: `docs: sync architecture maps and README for explicit Moré-Sorensen trust-region engine`.

### Task 5: HPGe `Hypermet` Doublets for IAEA 1995 `ADD*` (`bench_rslmfit`)

**Files:**
- Modify: `bench_rslmfit/src/adapter.rs`, `bench_rslmfit/src/suites/gamma.rs`

- [ ] Add `fit_hypermet_doublet_known_separation` in `bench_rslmfit/src/adapter.rs` (two `Hypermet` peaks sharing $\sigma$, `tail_frac`, $\tau$ with `mu2 = mu1 + sep` + linear continuum under `PoissonCash` + `PoissonFisher`).
- [ ] Use `fit_hypermet_doublet_known_separation` for IAEA 1995 `ADD*` HPGe spectra in `bench_rslmfit/src/suites/gamma.rs`.
- [ ] Run `cargo run --release -- --suite gamma` and verify `ADD10N1` and `ADD1N1` pass with zero regressions on all other `ADD*` and gamma cases.
- [ ] Commit: `feat(gamma): model IAEA 1995 ADD* HPGe doublets with tied-shape Hypermet peaks`.

### Task 6: Full Benchmark Run, Dolan–Moré Profiles & Study Refresh (`bench_rslmfit`)

**Files:**
- Modify: `bench_rslmfit/report/study.typ`, `bench_rslmfit/report/fig_mgh_profile_time.svg`, `bench_rslmfit/report/fig_mgh_profile_nfev.svg`, `bench_rslmfit/report/study.pdf`

- [ ] Run full `bench_rslmfit` suite (`cargo run --release -- --json /tmp/rslmfit_general.json`) and regenerate Dolan–Moré SVG profiles via `py/plot_performance_profiles.py`.
- [ ] Update `report/study.typ` with the new MGH-35 `Trf` numbers, `iaea_1995` `ADD*` results, and overall pass rate, and recompile `report/study.pdf`.
- [ ] Commit: `docs(report): refresh MGH-35 profiles and study for Moré-Sorensen Trf and Hypermet doublets`.
