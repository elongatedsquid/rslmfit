# Whole-Project `perf` & `heaptrack` Benchmark and Zero-Allocation Stress Suite

**Date:** 2026-12-25
**Status:** Approved

## Intent & Why

`rslmfit` is a pure-Rust nonlinear model-fitting, optimization, and statistical inference library whose core value proposition includes a **zero-allocation compiled bytecode tape** (`CompiledModel` + `EvalScratch`) and high-throughput numerical solvers. To systematically verify zero-allocation invariants and surface CPU and heap-allocation bottlenecks across the entire crate, we need a comprehensive, low-overhead benchmark and profiling suite tailored specifically for Linux `perf` and `heaptrack`.

## Goals, Non-Goals, and Anti-Goals

### Goals
1. **Complete Subsystem Coverage**: Stress-test every public layer and module of `rslmfit` (all 11 model families, baselines, DAG operators, `special`/`autodiff`/`tape`, all 8 objectives, all 12 solvers + `AugmentedLagrangian` + `fit_auto_smooth`, ODEs, 1D/2D PDEs, 2D deconvolution, GPs/Kriging, global/multi-output/ODR/batch fits, and inference/profile-likelihood/bootstrap/MCMC/NUTS/model-selection).
2. **Exact Zero-Allocation Verification**: Verify with an exact `GlobalAlloc` counter that hot-loop compiled tape evaluation (`eval`, `eval_and_jacobian`, `eval_directional_d2`) and `EvalScratch` reuse perform **zero heap allocations** across model families, ties, bounds, and operators, while also reporting exact `allocs/iter` and `bytes/iter` for heavier paths (ODE/PDE/2D FFT) so any hidden allocation is surfaced immediately.
3. **Unpolluted `perf` & `heaptrack` Profiles**: Keep benchmark binaries free of heavy harness/framework allocations so `heaptrack` traces reflect `rslmfit` itself and `perf` samples reflect actual numerical hotspots.
4. **Reproducible, Scalable Workloads**: Deterministic synthetic data generators with `--scale <small|medium|large>`, `--iters <n>`, `--scenario <name|all>`, and `--list` so runs can target either quick smoke verification or heavy profiling stress.
5. **Automated Profiling Runner**: A `scripts/profile.sh` driver that builds with full debug symbols + frame pointers, runs `perf` and `heaptrack` per target (or across all targets), and writes summarized hotspot reports under `target/profiling/`.

### Non-Goals
- Statistical CI regression tracking or HTML plotting (e.g., Criterion reports).
- Optimizing discovered bottlenecks within this initial implementation (this suite establishes the measurement and verification harness and produces the baseline findings).

### Anti-Goals
- Adding external benchmark or CLI dependencies to `Cargo.toml` (zero new dependencies).
- Using tiny toy problem sizes that finish in microseconds and fail to collect meaningful `perf` samples or realistic memory pressure.
- Non-deterministic random seeds or poorly conditioned synthetic problems that cause flaky convergence.
- Leaving any `rslmfit` solver, operator, or inference subsystem uncovered.

## Constraints

- **Edition & Dependencies**: Rust 2024 edition, zero new crates added to `Cargo.toml`. Only `std` + `rslmfit` (and `nalgebra` where public APIs take `DMatrix`/`DVector`).
- **Strict Lints**: All bench code must pass `cargo clippy --benches --all-targets` under `rslmfit`'s strict `[lints.clippy]` and `[lints.rust]` (including `missing_docs = "deny"` and `clippy::perf = "deny"`).
- **Profiling Profile**: Add `[profile.profiling]` in `Cargo.toml` (`inherits = "release"`, `debug = true`) so `perf` and `heaptrack` resolve full symbols and line numbers at release optimization levels. `scripts/profile.sh` sets `RUSTFLAGS="-C force-frame-pointers=yes"` for reliable call-graph unwinding.
- **Linux `perf_event_paranoid = 2`**: Default `perf record` uses `-e cpu-clock -F 997 --call-graph dwarf` so it runs cleanly without root privileges, while allowing `PERF_EVENT=cycles` (or any PMU event) via flag/env override when hardware counters are permitted.
- **Packaging**: Add `benches/` and `scripts/` to `package.exclude` in `Cargo.toml` so published crate archives stay minimal.
- **Documentation Maintenance**: Update `docs/architecture.md` and `docs/architecture/batch-and-tests.md` to reflect the new benchmark and profiling suite.

## Approaches Considered

| Approach | Summary | Tradeoffs | Decision |
|---|---|---|---|
| **A. Zero-dependency `harness = false` Cargo benches (`benches/`) + `[profile.profiling]` + `scripts/profile.sh`** | 6 focused `[[bench]]` targets sharing `benches/common/mod.rs`, with a dedicated `CountingAlloc` zero-alloc verifier and 5 system-allocator targets for clean `perf`/`heaptrack` profiling. | Zero new deps, zero harness noise in `perf`/`heaptrack`, standard `cargo bench` UX. No Criterion statistical plots. | **Selected** — cleanest `perf`/`heaptrack` signal and native `cargo bench` integration. |
| **B. Criterion suite (`benches/`) + separate zero-alloc test** | Add `criterion` dev-dependency with benchmark groups across subsystems. | Built-in statistical regression tracking, but Criterion's harness/plotting/serde allocations pollute `heaptrack` output and add ~40 transitive dev-deps. | Rejected — conflicts with clean `heaptrack` / zero-alloc profiling goal. |
| **C. Separate workspace crate (`crates/rslmfit-bench`)** | `publish = false` workspace member mirroring `crates/rslmfit-fuzz-harnesses` with unified CLI binaries. | Keeps root `Cargo.toml` untouched, but requires `cargo run -p rslmfit-bench` instead of `cargo bench`. | Rejected — Approach A achieves equivalent cleanliness while keeping `cargo bench` native. |

## Suite Architecture

### Shared Harness (`benches/common/mod.rs`)
- **Deterministic PRNG**: Self-contained `SplitMix64` with uniform, Box–Muller normal, and Knuth/ratio-of-uniforms Poisson generators (zero external crates).
- **CLI Parsing**: Supports `--scenario <name|all>` (repeatable or comma-separated), `--scale <small|medium|large>` (default `medium`), `--iters <n>` (override default iteration count), `--warmup <n>`, and `--list`.
- **Execution Helper (`BenchRunner`)**: Runs warmup iterations, executes timed iterations wrapped in `std::hint::black_box`, validates convergence/finiteness where applicable, and prints an aligned summary table (`scenario | scale | iters | total_ms | per_iter_us`).
- **Synthetic Workload Fixtures**: Deterministic generators for 1D multi-peak spectra, Poisson count spectra, 2D PSF/image grids, multi-dataset global spectra, ODR noisy `(x, y)` datasets, and spatial GP datasets, parameterized by `Scale` (`Small`, `Medium`, `Large`).

### 6 Benchmark Targets (`harness = false`)

1. **`benches/zero_alloc_stress.rs`** *(custom `CountingAlloc` wrapping `std::alloc::System`)*
   - Measures exact `(alloc_count, alloc_bytes)` per iteration in addition to wall-clock time.
   - **Hard zero-alloc assertions (`allocs == 0`)** after `EvalScratch` initialization and warmup for:
     - `CompiledModel::eval`, `eval_and_jacobian`, `eval_directional_d2` on:
       - Composite multi-peak spectroscopy model with `Tie::alias`, `tie_expr!`, and box bounds (`Gaussian + Lorentzian + Voigt + Bortel + Hypermet + Linear`).
       - Broad model-family sweeps covering all 11 families (`PseudoVoigt`, `SkewedGaussian`, `SplitGaussian`, `Gaussian2D`, `CrystalBall`, `DoniachSunjic`, `Fano`, `Moffat`, `PearsonVII`, `StudentsTPeak`, `Exponential`, `BiExponential`, `PowerLaw`, `LogPolynomial`, `ResolutionCurve`, `Sine`, `DampedSine`, `Hill`, `MichaelisMenten`, `StretchedExponential`, `Planck`, `FermiDirac`, `BoseEinstein`, `ErfcStep`, `LogisticStep`, `Constant`, `Quadratic`, `Polynomial`, `Chebyshev`, `BSpline`, `TensorBSpline2D`).
       - DAG operators: `warp_x`, `integrate_bins`, `integrate_bins_2d`, `convolve` (1D quadrature), `convolve_grid` (1D FFT), `convolve_2d`, `convolve_grid_2d`, `FixedCurve` (PCHIP).
       - Direct `special` (`erf`, `erfc`, `erfcx`, `faddeeva_w`) and `autodiff` (`Dual`, `Jet2`) hot loops.
   - **Allocation audit scenarios** (reports exact `allocs/iter` and `bytes/iter`, failing only if `--strict` is passed or if a documented zero-alloc path allocates):
     - `OdeComponent` (`DormandPrince`, `TrBdf2`), `Pde1DComponent`, `Pde2DComponent`, and `CompiledModel::eval` reuse across multiple grids/parameter vectors.
   - Exits non-zero if any hard zero-alloc invariant is violated.

2. **`benches/models_and_operators.rs`** *(System allocator — clean `perf` & `heaptrack`)*
   - `compile_large_dag_cse`: compiling large composite models (20–100 components with shared subexpressions and ties).
   - `eval_all_11_families`: sustained `eval` + `eval_and_jacobian` across all 11 model families at large `N` (e.g., `Small=256`, `Medium=2048`, `Large=16384`).
   - `special_and_autodiff`: `faddeeva_w`, `erfcx`, `Dual`, `Jet2` throughput.
   - `splines_1d_2d`: `BSpline` and `TensorBSpline2D` evaluation and Jacobian stress.
   - `operators_1d_2d`: `convolve`, `convolve_grid` (FFT), `convolve_2d`, `convolve_grid_2d`, `integrate_bins`, `integrate_bins_2d`, `warp_x`, `FixedCurve`.
   - `baselines`: `baseline::snip` and `baseline::arpls` on long spectra.

3. **`benches/solvers_and_smoothing.rs`** *(System allocator — clean `perf` & `heaptrack`)*
   - `trust_region_lm_variants`: `TrustRegionLm` (standard, geodesic acceleration, Broyden/NL2SOL) on multi-peak nonlinear least squares.
   - `trf_bounded`: `Trf` with tight box bounds and ties.
   - `objectives_and_losses`: `Weights::Covariance` (GLS), robust `Loss` (`Huber`, `SoftL1`, `Cauchy`, `Arctan`), `Objective::PoissonCash`, `Objective::PoissonWStat`, `Objective::LogLikelihood`.
   - `poisson_fisher`: `PoissonFisher` on `PoissonCash` and `PoissonWStat`.
   - `sparse_lm`: `SparseLm` on large block-structured multi-peak problems.
   - `nnls_lasso`: `NnlsLasso` sparse spectral unmixing.
   - `varpro`: `VarPro` separable nonlinear least squares (with and without bounds/priors).
   - `lbfgs_and_lbfgsb`: `Lbfgs` and `LbfgsB` on smooth high-dimensional models.
   - `derivative_free_and_global`: `NelderMead`, `DifferentialEvolution`, `MultiStart`, `BasinHopping`.
   - `augmented_lagrangian`: `AugmentedLagrangian` with nonlinear `Constraint`s and MAP `Prior`s.
   - `auto_smoothing`: `FitBuilder::fit_auto_smooth` with `REML`, `GCV`, and `AICc` on penalized `BSpline` / `TensorBSpline2D`.

4. **`benches/ode_pde_deconv_gp.rs`** *(System allocator — clean `perf` & `heaptrack`)*
   - `ode_dormand_prince`: `OdeComponent` (`OdeMethod::DormandPrince`) forward-sensitivity fit.
   - `ode_stiff_trbdf2`: `OdeComponent` (`OdeMethod::TrBdf2`) stiff chemical kinetics fit.
   - `pde_1d_cn`: `Pde1DComponent` Rannacher Crank–Nicolson diffusion-reaction fit.
   - `pde_2d_adi`: `Pde2DComponent` Peaceman–Rachford ADI 2D spatial PDE fit.
   - `deconv2d_all`: `richardson_lucy_2d` (RL and RL-TV), `fista_deconv_2d` (L1/TV), `wiener_deconv_2d` on 2D images (e.g., 64×64 / 128×128 / 256×256).
   - `gp_exact_and_kriging`: `GaussianProcess` exact fit, Universal Kriging, `analytic_loo_cv`, and `FixedGpComponent`.
   - `gp_fitc_and_semiparametric`: `GpApproximation::Fitc` sparse GP and `fit_semiparametric` GLS fit.

5. **`benches/specialized_fits.rs`** *(System allocator — clean `perf` & `heaptrack`)*
   - `global_fit_schur`: `GlobalFit` across many datasets with shared + local parameters and local priors.
   - `multi_output_and_complex`: `MultiOutputModel` and `ComplexModel` coupled fits.
   - `odr_exact_and_effvar`: `OdrBuilder` with `OdrMethod::ExactOdr` (2×2 covariance) and `OdrMethod::EffectiveVariance`.
   - `batch_homogeneous`: `batch::fit_batch` across hundreds/thousands of spectra (parallel `rayon` thread-local `EvalScratch`).
   - `batch_heterogeneous`: `batch::fit_batch_heterogeneous` with varied models/datasets.

6. **`benches/inference_and_sampling.rs`** *(System allocator — clean `perf` & `heaptrack`)*
   - `report_diagnostics_and_sandwich`: `FitReport` covariance, `SandwichKind` (`HC0`..`HC3`), `DerivedValue`, `KaastraGof`, `FTestResult`/`LrtResult`.
   - `profile_likelihood_1d_2d_derived`: `profile_confidence_interval`, `profile_derived_interval`, and `profile_contour_grid`.
   - `bootstrap_all_modes`: `Pairs`, `Residual`, `Wild`, `ParametricNormal`, `ParametricPoisson` (+ BCa).
   - `mcmc_ensemble`: `EnsembleSampler` (Goodman–Weare stretch move).
   - `nuts_hmc`: `NutsSampler` (dynamic HMC with dual averaging and dense mass matrix).
   - `model_selection_cv`: `compare_models` (AIC/AICc/BIC) and `cross_validate` (K-Fold & LOO).

### Profiling Runner (`scripts/profile.sh`)
- Builds all (or selected) bench targets once via `RUSTFLAGS="-C force-frame-pointers=yes" cargo bench --profile profiling --no-run --message-format=json` and extracts exact executable paths (with a tiny inline python3 or jq/awk parser).
- Modes:
  - `zero-alloc`: runs `zero_alloc_stress` directly and fails immediately on any hard zero-alloc violation.
  - `perf`: runs `perf record -e "${PERF_EVENT:-cpu-clock}" -F 997 --call-graph dwarf -o "$OUT/$target.perf.data" -- "$BIN" ...` and generates `$OUT/$target.perf.txt` via `perf report --stdio --no-children --sort=overhead,symbol`.
  - `heaptrack`: runs `heaptrack -o "$OUT/$target.heaptrack" "$BIN" ...` and generates `$OUT/$target.heaptrack.txt` via `heaptrack_print -a -T -p -l` (auto-detecting `.zst`/`.gz` output).
  - `all` (default): runs `zero-alloc`, then `perf` and `heaptrack` across all 6 targets, and writes `target/profiling/SUMMARY.md` aggregating top CPU symbols, total allocations, temporary allocations, and peak heap per target.

## What's Left to the Builder
- Exact default iteration counts per scenario and scale (`Small`/`Medium`/`Large`) tuned so `Small` completes in a few seconds (fast verification) and `Medium` runs ~2–5 seconds per target (rich `perf` sampling without sluggish runs).
- Exact synthetic parameter values and bounds for each model/solver/ODE/PDE/GP scenario so every fit converges deterministically.
- Confirming which operator/ODE/PDE paths are currently strictly zero-alloc vs. allocating, marking genuinely zero-alloc paths as hard assertions in `zero_alloc_stress` and reporting any allocating hot paths clearly in the audit output.
