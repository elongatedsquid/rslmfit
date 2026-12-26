# Batch Execution, Integration Test Suites, Fuzzing & Profiling — Subsystem Map

Covers `batch.rs` (high-throughput parallel fitting via `rayon` with thread-local `EvalScratch` reuse), the 36 deterministic integration test suites under `tests/`, the single-source dual-runner (`arbtest` on stable `cargo test` + `cargo-fuzz` / `libFuzzer` on nightly) structure-aware and differential fuzzing workspace (`src/fuzz_internals.rs`, `crates/rslmfit-fuzz-harnesses`, and `fuzz/`), and the 6-target `perf`/`heaptrack` benchmark and zero-allocation verification suite (`benches/` + `scripts/profile.sh`).

```mermaid
flowchart TD
    subgraph BATCH["Parallel Batch Execution (src/batch.rs)"]
        CFG["BatchConfig"]
        FB["CompiledModel::fit_batch (shared compiled tape · rayon::map_init per-thread EvalScratch)"]
        FBH["CompiledModel::fit_batch_heterogeneous (per-dataset x/y/weights · shared tape)"]
        FBP["Model::fit_batch_with_params (per-dataset Parameters compilation)"]
    end

    subgraph CORE["Core Library & White-Box Hooks"]
        TAPE["CompiledModel + EvalScratch (zero heap alloc per eval)"]
        SLV["S: Solver + Sync"]
        HOOK["src/fuzz_internals.rs (opt-in fuzz-internals hidden white-box math hooks)"]
    end

    subgraph TESTS["36 Integration Test Suites (tests/)"]
        T_CORE["pass1_suite.rs · zero_alloc.rs · audit_regressions.rs · audit2_core_fixes.rs · audit2_core_features.rs · v04_milestone1_core_regressions.rs · v04_milestone3_expr_and_operators.rs · v04_2d_operators_and_tensor_spline.rs"]
        T_SLV["phase1_solvers.rs · phase2_solvers.rs · phase2_objectives_and_multioutput.rs · latent_bound_steps.rs · poisson_fisher_bounds.rs · audit2_priors_and_constraints.rs · audit2_solvers.rs · audit2_solver_features.rs · v04_milestone2_solvers_and_inference.rs · v04_milestone4_wstat_and_kaastra.rs · v06_new_solvers.rs"]
        T_ADV["phase3_global_sparse_constraints.rs · phase3_models.rs · phase4_odr.rs · audit2_workflows.rs · audit2_models.rs · audit2_new_models.rs · v04_milestone5_hypermet_and_baseline.rs · v04_milestone6_auto_smoothing.rs · v04_milestone7_ode_lasso_and_varpro.rs · v04_deconv2d_and_spatial_pdes.rs"]
        T_INF["phase5_inference_and_sampling.rs · phase6_splines.rs · statistical_inference.rs · audit2_inference.rs · v04_milestone8_profile_and_nuts.rs · v04_subclause_completions.rs · v04_gaussian_process_and_kriging.rs"]
    end

    subgraph FUZZ["Dual-Runner Fuzzing Workspace (crates/rslmfit-fuzz-harnesses & fuzz/)"]
        RNG["rng.rs (Two-Regime 40% Adversarial / 60% Smooth generators · 4-pt central FD · FitReport invariants)"]
        MGEN["model_gen.rs (35 1D built-in leaf & shared-Arc CSE DAG generator · C1 kink coords)"]
        L1["Layer 1: t01_special_autodiff (special::* · depth-5 Scalar f64/Dual/Jet2 parity & FD)"]
        L2["Layer 2: t02_serde_wire (all 57 Deserialize wire types & consumers) · t03_params_ties_priors (Tie DAGs · bijections · Prior AD/Hessian)"]
        L3["Layer 3: t04_models_components (all 37 models & adapters) · t05_dag_tape_operators (CSE · 1D/2D conv/bin/warp · linearity) · t06_tape_zero_alloc"]
        L4["Layer 4: t07_objectives_common (8 Objectives x 5 Weights x 5 Losses x Priors · analytic grad vs 4-pt FD · W-stat / Mills helpers) · t08_solvers_smoothing (19 solvers + AugmentedLagrangian + fit_auto_smooth totality · SparseJacobian/SparseLm, VarPro, NnlsLasso KKT, PoissonFisher differential checks)"]
        L5["Layer 5: t09_ode_pde (Dopri5 vs StiffTrBdf2 · 1D/2D PDE AD vs FD & Neumann conservation) · t10_deconv2d_baseline (SNIP/arPLS · RL flux & non-negativity · FISTA · Wiener) · t11_gaussian_process (kernel algebra · analytic LOO-CV vs N-fold · FITC vs Exact · semiparametric)"]
        L6["Layer 6: t12_global_inference (GlobalFit Schur vs stacked · MultiOutput/Complex · ExactOdr vs EffectiveVariance · Batch parity · FitReport HC0-HC3/bands/F-test/LRT/Kaastra · 1D/2D/derived profiles · 5 Bootstrap methods + BCa · EnsembleSampler · NutsSampler · compare_models · cross_validate)"]
        ARB["Stable Runner: crates/rslmfit-fuzz-harnesses/tests/arbtest_suite.rs (cargo test --workspace · ALL_TARGETS short-slice totality)"]
        ZAF["Isolated Zero-Alloc Runners: tests/zero_alloc_fuzz.rs & fuzz/fuzz_targets/tape_zero_alloc.rs (CountingAlloc)"]
        LIBF["Nightly Runner: fuzz/fuzz_targets/*.rs (12 excluded cargo-fuzz / libFuzzer binaries)"]
    end

    subgraph PROF["Profiling & Zero-Allocation Stress Suite (benches/ & scripts/profile.sh)"]
        BCOM["benches/common/mod.rs (SplitMix64 RNG · Scale CLI · BenchRunner · synthetic fixtures)"]
        BZA["zero_alloc_stress (CountingAlloc STRICT=0 tape/model/operator guards + ODE/PDE/FFT audit)"]
        BMOD["models_and_operators · solvers_and_smoothing · ode_pde_deconv_gp · specialized_fits · inference_and_sampling"]
        PSH["scripts/profile.sh (profile=profiling + frame-pointers · perf record/report · heaptrack + heaptrack_print · target/profiling-reports/SUMMARY.md)"]
    end

    CFG --> FB --> TAPE
    CFG --> FBH --> TAPE
    CFG --> FBP --> TAPE
    FB --> SLV
    FBH --> SLV
    FBP --> SLV

    BCOM --> BZA
    BCOM --> BMOD
    BZA -.->|"audits zero-alloc"| TAPE
    BMOD -.->|"stresses CPU & heap"| SLV
    PSH --> BZA
    PSH --> BMOD

    T_CORE -.->|"verifies"| TAPE
    T_SLV -.->|"verifies"| SLV
    T_ADV -.->|"verifies"| SLV
    T_INF -.->|"verifies"| SLV

    TAPE --> HOOK
    SLV --> HOOK
    HOOK --> L1
    HOOK --> L2
    HOOK --> L3
    HOOK --> L4
    RNG --> L1
    RNG --> L2
    RNG --> MGEN --> L3
    MGEN --> L4
    RNG --> L5
    RNG --> L6
    L1 --> ARB
    L2 --> ARB
    L3 --> ARB
    L4 --> ARB
    L5 --> ARB
    L6 --> ARB
    L3 --> ZAF
    L1 --> LIBF
    L2 --> LIBF
    L3 --> LIBF
    L4 --> LIBF
    L5 --> LIBF
    L6 --> LIBF
```

> **Coverage Status**: All 6 layers (12 targets, `t01`–`t12`) are implemented and active under both stable `cargo test --workspace` (`arbtest` + isolated `zero_alloc_fuzz`) and nightly `cargo +nightly fuzz`; see [`../superpowers/plans/2026-12-23-whole-project-fuzzing.md`](../superpowers/plans/2026-12-23-whole-project-fuzzing.md).
