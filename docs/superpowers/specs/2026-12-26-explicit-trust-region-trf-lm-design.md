# Explicit Moré–Sorensen Trust-Region Engine (`Trf` & `TrustRegionLm`) and HPGe `Hypermet` Doublets

**Date:** 2026-12-26
**Target Release:** `rslmfit` v0.6.0 (+ `bench_rslmfit` study update)
**Status:** Approved

## Intent & Why

In the v0.5.0 validation study (`bench_rslmfit`), `rslmfit` achieved 100% on NIST StRD (54/54), `bounded_nlls` (20/20), `varpro` (18/18), `robust` (19/19), `bates_watts` (10/10), `global_opt` (9/9), `augmented_lagrangian` (5/5), `ode` (4/4), `gp_smooth` (6/6), `sparse_nlls` (10/10), `inference` (5/5), ODR (6/6), and MCMC (12/12). Two remaining benchmark gaps stood out:

1. **MGH-35 vs. SciPy `trf` (86/104 vs. 90/105):** Both `Trf` and `TrustRegionLm` use Nielsen $\lambda$-damping with Jacobian column-norm scaling. On stretched starts with steep polynomial or exponential curvature (`Chebyquad[10x]`/`[100x]`, `10_Meyer[100x]`, `Beale[100x]`, `Box3D[10x]`/`[100x]`, `Gaussian[100x]`), $\lambda$-damping lacks an explicit step-norm bound $\Delta$, and Jacobian scaling over-damps large-norm coordinates while letting small-norm coordinates overshoot. SciPy's `trf` avoids this via an explicit trust-region radius $\Delta$ solved by the exact Moré–Sorensen secular equation with isotropic default scaling (`x_scale = 1.0`).
2. **IAEA 1995 `ADD10N1` & `ADD1N1` HPGe doublets (2 of 9 gamma failures):** `bench_rslmfit` currently fits these shifted sums of `STRAIGHT.ASC` with two pure `Gaussian`s, even though `STRAIGHT.ASC` has a documented HPGe low-energy tail. Omitting the tail biases the 10:1 doublet's minor peak (`|z| = 3.25`) and leaves `sys = 2.38%` on the 1:1 doublet.

## Goals, Non-Goals, and Anti-Goals

### Goals
1. **Shared Moré–Sorensen Trust-Region Subproblem Solver:** Implement a clean, allocation-light, exact Moré–Sorensen secular-equation solver in `src/solvers/common.rs` supporting both thin-SVD ($J_s = U \Sigma V^T$) and symmetric-eigen ($H_s = Q \Lambda Q^T$) factorizations.
2. **True Branch–Coleman–Li Explicit Trust-Region `Trf`:** Upgrade `Trf`'s default step strategy to explicit trust-region radius $\Delta$ + Moré–Sorensen subproblem + projected/reflected/Cauchy feasible candidate selection, with configurable `TrustRegionScale` (`Isotropic` default, matching SciPy `trf`, or `Jacobian`).
3. **Opt-in Explicit Trust-Region Mode in `TrustRegionLm`:** Expose `TrustRegionStep` and `TrustRegionScale` on `TrustRegionLm`, keeping `NielsenDamping` + `Jacobian` as the default (zero regressions on NIST, `bounded_nlls`, gamma, ODE, etc.) while allowing users to opt into `MoreSorensen` and/or `Isotropic` scaling.
4. **Match or Exceed SciPy `trf` on MGH-35 while Staying ~100× Faster:** Close the MGH-35 solve-rate gap for `rslmfit::Trf` (target $\ge 90 / 105$) without regressing `bounded_nlls` (20/20) or `rslmfit`'s runtime advantage.
5. **Physically Accurate HPGe `Hypermet` Doublets in `bench_rslmfit`:** Fit IAEA 1995 `ADD*` HPGe doublets with two tied-shape `Hypermet` peaks (shared $\sigma$, `tail_frac`, $\tau$) + linear continuum under `PoissonCash` + `PoissonFisher`.

### Non-Goals
- Changing `TrustRegionLm::default()` away from `NielsenDamping` + `Jacobian` (it is already 54/54 on NIST and 20/20 on `bounded_nlls` in ~22 ms).
- Adding external linear-algebra dependencies (pure `nalgebra` + `std` only).
- Chasing the ~15 MGH-35 secondary local minima that require global optimization (`MultiStart` / `DifferentialEvolution` / `BasinHopping`), or tuning the remaining 7 physical-mismatch gamma ROIs.

### Anti-Goals
- Per-problem heuristics or benchmark-specific hacks in `rslmfit`.
- Panics or non-finite outputs on singular, rank-deficient, zero-gradient, or overflowing inputs (must pass all `rslmfit-fuzz-harnesses` `arbtest` targets and `--no-default-features`).
- Breaking existing 0.5.0 public APIs (all new fields/builders are additive).

## Constraints

- **Edition & Lints:** Rust 2024 edition, zero new crate dependencies, passes `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `--no-default-features`, and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`.
- **Serde & Feature Gates:** New public config enums (`TrustRegionScale`, `TrustRegionStep`) derive `Debug, Clone, Copy, PartialEq, Eq` and `#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]`.
- **Architecture Maintenance:** Update `docs/architecture.md`, `docs/architecture/objectives-and-solvers.md`, and `docs/architecture/flows/solver-dispatch-and-meta.md` in sync with code changes.

## Approaches Considered

| Approach | Summary | Tradeoffs | Decision |
|---|---|---|---|
| **A. Explicit Moré–Sorensen in `Trf` only** | Replace `Trf`'s Nielsen loop with explicit $\Delta$ + Moré–Sorensen SVD/sym subproblem and `TrustRegionScale`. Leave `TrustRegionLm` unchanged. | Minimal API surface, closes `Trf` MGH-35 gap, but users of `TrustRegionLm` cannot opt into explicit trust-region steps or isotropic scaling. | Rejected — misses reuse in `TrustRegionLm`. |
| **B. Shared Moré–Sorensen Engine Across Both `Trf` and `TrustRegionLm`** | Implement `solve_more_sorensen_svd` & `solve_more_sorensen_sym` in `solvers/common.rs`; default `Trf` to `MoreSorensen` + `Isotropic`; expose opt-in `TrustRegionStep` & `TrustRegionScale` on both `Trf` and `TrustRegionLm` (keeping `TrustRegionLm` default `NielsenDamping` + `Jacobian`). | Single source of truth for the secular equation, textbook TRF by default, opt-in explicit trust-region steps in `TrustRegionLm`, zero default regressions. Slightly broader test matrix. | **Selected** |
| **C. Scaling Knob Only (Keep Nielsen $\lambda$-Damping)** | Add `TrustRegionScale` to `Trf` without an explicit radius $\Delta$. | Smallest diff, but lacks a hard step-norm cap $\Delta$ so stretched starts (`10_Meyer[100x]`, `Chebyquad[10x]`) still overshoot or stall. | Rejected — does not fix the root cause. |

## Detailed Design

### 1. Public API (`src/solvers/common.rs`, `src/solvers/trf.rs`, `src/solvers/trust_region_lm.rs`, `src/lib.rs`)

```rust
/// Diagonal variable-scaling policy for trust-region subproblems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrustRegionScale {
    /// Adaptive Jacobian column-norm scaling (Moré monotone scaling, tracked in
    /// physical units for bounded latent transforms).
    #[default]
    Jacobian,
    /// Unit (isotropic) scaling $D = I$. Prevents large-norm polynomial/exponential
    /// coordinates from being over-damped on stretched starting vectors.
    Isotropic,
}

/// Trust-region step computation strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrustRegionStep {
    /// Continuous Nielsen $\lambda$-damping on the augmented Jacobian / normal equations.
    #[default]
    NielsenDamping,
    /// Explicit trust-region radius $\Delta$ solved via the exact Moré–Sorensen
    /// secular equation (thin SVD / symmetric eigendecomposition).
    MoreSorensen,
}
```

- **`Trf` additions:**
  - `pub scale: TrustRegionScale` (default `TrustRegionScale::Isotropic`)
  - `pub step_strategy: TrustRegionStep` (default `TrustRegionStep::MoreSorensen`)
  - `pub initial_radius: Option<f64>` (default `None` → auto `||D x0||_2.max(1.0)`)
  - Builders: `with_scale`, `with_step_strategy`, `with_initial_radius`
- **`TrustRegionLm` additions:**
  - `pub scale: TrustRegionScale` (default `TrustRegionScale::Jacobian`)
  - `pub step_strategy: TrustRegionStep` (default `TrustRegionStep::NielsenDamping`)
  - `pub initial_radius: Option<f64>` (default `None` → auto `||D phi0||_2.max(1.0)`)
  - Builders: `with_scale`, `with_step_strategy`, `with_initial_radius`
- Re-export `TrustRegionScale` and `TrustRegionStep` from `crate::solvers` and crate root `crate`.

### 2. Shared Moré–Sorensen Secular Equation Solver (`src/solvers/common.rs`)

Two internal helpers sharing the same safeguarded 1D Newton secular solver:

- `solve_more_sorensen_from_spectrum(eigvals: &[f64], rhs_proj: &[f64], delta: f64, tol: f64) -> (f64, Vec<f64>, bool)`:
  - Solves $\min_{\|p\|_2 \le \Delta} \frac{1}{2} \sum_i \lambda_i p_i^2 - \sum_i b_i p_i$ in the spectral basis where $\lambda_i \ge 0$ (either $\sigma_i^2$ from thin SVD or clamped non-negative eigenvalues of symmetric $H_s$).
  - Unconstrained step: $p_{0,i} = b_i / \lambda_i$ for $\lambda_i > \epsilon_{\text{tol}} \lambda_{\max}$, else $0$.
  - If $\|p_0\|_2 \le \Delta$: returns `alpha = 0.0`, `p_0`, `on_boundary = false`.
  - Otherwise, solves $\phi(\alpha) = \frac{1}{\|p(\alpha)\|_2} - \frac{1}{\Delta} = 0$ on $(0, \infty)$ using safeguarded Newton:
    - $\alpha_L = 0.0$, $\alpha_U = \|b\|_2 / \Delta$, initial $\alpha = \max(\alpha_L, 0.01 \alpha_U)$ (or warm-started from previous inner iteration).
    - Each iteration computes $\|p(\alpha)\|_2^2 = \sum_i \frac{b_i^2}{(\lambda_i + \alpha)^2}$ and $\sum_i \frac{b_i^2}{(\lambda_i + \alpha)^3}$, updates bracket $(\alpha_L, \alpha_U)$, takes Newton step $\alpha_{\text{new}} = \alpha + \frac{\|p\|^2}{\sum b_i^2 / (\lambda_i + \alpha)^3} \frac{\|p\| - \Delta}{\Delta}$, and falls back to $\sqrt{\alpha_L \alpha_U}$ if outside $(\alpha_L, \alpha_U)$.
    - Converges in 3–6 scalar iterations (capped at 32) to $\big|\|p(\alpha)\|_2 - \Delta\big| \le 10^{-3}\Delta$.
- `solve_more_sorensen_svd(jw_scaled, rw, delta)` and `solve_more_sorensen_sym(h_scaled, g_scaled, delta)` wrap the spectral helper, project back to parameter coordinates ($V p_{\text{spec}}$ or $Q p_{\text{spec}}$), and return `(step, alpha, on_boundary, pred_red)`.
- Note: The SVD / eigendecomposition is computed **once per outer iteration**; inner radius reductions ($\Delta \leftarrow 0.25 \Delta$) only re-run the $O(p)$ scalar secular loop with **zero matrix refactorizations**.

### 3. Explicit Trust-Region `Trf` Loop (`src/solvers/trf.rs`)

When `self.step_strategy == TrustRegionStep::MoreSorensen`:
- Compute scaling vector $s_j$ (`Isotropic`: $1.0$; `Jacobian`: Moré monotone column norm with `1e6` lag cap) and Coleman–Li boundary scaling $v_{\text{cl}}, J_{v,\text{cl}}$ from `coleman_li_scaling`.
- Effective column scale: `eff_scale[j] = v_cl[j].clamp(1e-2, 1.0).sqrt() / s_j`.
- Factor once per outer iteration:
  - If `quad_priors` and all `cl_curv == 0.0` (unconstrained or interior): thin SVD of `jw_scaled` (avoids squaring condition number).
  - Otherwise (active Coleman–Li curvature or non-quadratic priors): symmetric eigendecomposition of `h_scaled + diag(cl_curv)`.
- Inner trust-region loop (up to 64 reductions, **zero re-factorizations**):
  - Solve Moré–Sorensen step at radius $\Delta$, unscale by `eff_scale`.
  - Evaluate projected candidate `x_proj` (and reflected candidate `x_refl` if a bound is crossed; also consider the feasible Cauchy step along `eff_scale^2 * grad` when the primary candidate is rejected near a bound).
  - Compute exact quadratic predicted reduction $\text{pred} = g^T s - \frac{1}{2} s^T H s$ along actual feasible step $s = x_{\text{best}} - x$.
  - Accept when $\rho = \text{actual\_red} / \text{pred} > 0$ (or `actual_red > 0 && pred > 0`):
    - Update $\Delta$: if $\rho < 0.25$, $\Delta \leftarrow 0.25 \|D s\|_2$; else if $\rho > 0.75$ and `on_boundary`, $\Delta \leftarrow \max(\Delta, 2.0 \|D s\|_2)$.
    - Check `CostTolerance` (`actual_red <= ftol * cost && pred <= ftol * cost && rho <= 2.0`).
  - On rejection: $\Delta \leftarrow 0.25 \min(\Delta, \|D s\|_2)$ (or $0.25 \Delta$ if $\|D s\|_2 = 0$), breaking with `StepTolerance` / `Stagnated` if $\Delta$ underflows below `xtol * max(1, ||D x||)`.

### 4. Opt-in `MoreSorensen` Mode in `TrustRegionLm` (`src/solvers/trust_region_lm.rs`)

- When `self.step_strategy == TrustRegionStep::NielsenDamping`: existing code path runs unchanged (respecting `self.scale`: `Jacobian` = current physical-unit Moré scaling; `Isotropic` = `1.0`).
- When `self.step_strategy == TrustRegionStep::MoreSorensen`:
  - Factors once per outer iteration (thin SVD when `use_qr` and no `bound_curv`, else symmetric eigendecomposition of `H_s + diag(bound_curv)`).
  - Runs the same $O(p)$ inner secular loop with `clip_step_to_boundary`, `is_step_converged`, and standard $\Delta$ update.

### 5. `bench_rslmfit` HPGe `Hypermet` Doublets (`src/adapter.rs`, `src/suites/gamma.rs`)

- Add `fit_hypermet_doublet_known_separation` in `bench_rslmfit/src/adapter.rs`:
  - Two `Hypermet` components (`p1_`, `p2_`) + `Linear` background on centered ROI coordinates `xc = x - x0`.
  - Ties: `p2.center = p1.center + sep`, `p2.sigma = p1.sigma`, `p2.tail_frac = p1.tail_frac`, `p2.tau = p1.tau` (physically identical detector response for two peaks 3 channels apart at 351.86 keV), with `p1.step` free and `p2.step` fixed to 0 (single shared step-shelf across the 3-channel doublet, or tied proportionally to area).
  - Fitted under `Objective::PoissonCash` + `PoissonFisher::default()`.
- Use `fit_hypermet_doublet_known_separation` for IAEA 1995 `ADD*` spectra (`ADD1N1`, `ADD3N1`, `ADD10N1`, `ADD1N3`, `ADD1N100`).

## Verification & Success Criteria

1. **Unit tests in `rslmfit`:**
   - Secular equation accuracy: interior unconstrained step, active boundary step ($\|p(\alpha)\|_2 = \Delta$ to $10^{-3}$), rank-deficient/singular Jacobian, zero gradient, and extreme-magnitude inputs (no panic / no NaN).
   - `Trf` (`MoreSorensen` + `Isotropic`) converges on `Chebyquad[10x]`, `Chebyquad[100x]`, `Meyer[100x]`, `PowellSingular`, and bounded `BrownDennis_lower_x1`.
   - `TrustRegionLm` with `.with_step_strategy(TrustRegionStep::MoreSorensen).with_scale(TrustRegionScale::Isotropic)` converges on `Chebyquad[10x]` and bounded `BrownDennis_lower_x1`.
2. **Full workspace verification:**
   - `cargo test --workspace` (including all `rslmfit-fuzz-harnesses` `arbtest` & `zero_alloc_fuzz` targets)
   - `cargo test --no-default-features`
   - `cargo clippy --workspace --all-targets --all-features -- -D warnings` & `--no-default-features`
   - `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`
   - `cargo bench --bench zero_alloc_stress` (18/18 `STRICT=0` PASS)
3. **`bench_rslmfit` benchmark verification:**
   - `mgh35`: `rslmfit::Trf` reaches $\ge 90 / 105$ (matching/beating SciPy `trf` at ~100× faster speed), with zero regression on `bounded_nlls` (20/20) or `nist` (54/54).
   - `iaea_1995`: `ADD10N1` & `ADD1N1` pass with `Hypermet` doublets (bringing overall `bench_rslmfit` pass rate from 415/443 to $\ge 417 / 443$).
   - Regenerate Dolan–Moré SVG profiles (`fig_mgh_profile_time.svg`, `fig_mgh_profile_nfev.svg`) and recompile `report/study.pdf`.

## Left to the Builder

- Exact choice of `p2.step` handling in `fit_hypermet_doublet_known_separation` (fixed 0 vs. tied to `p1.step * p2.area / p1.area` — pick whichever is better conditioned and cleaner on all 5 `ADD*` spectra).
- Internal workspace buffer reuse inside `Trf` / `TrustRegionLm` to minimize per-iteration heap allocations in the `MoreSorensen` path.
- Exact `serde` wire-test coverage in `crates/rslmfit-fuzz-harnesses` for the new `TrustRegionScale` and `TrustRegionStep` enums.
