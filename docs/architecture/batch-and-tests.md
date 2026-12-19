# Batch Execution & Integration Test Suites — Subsystem Map

Covers `batch.rs` (high-throughput parallel fitting via `rayon` with thread-local `EvalScratch` reuse) and the 33 integration test suites under `tests/`.

```mermaid
flowchart TD
    subgraph BATCH["Parallel Batch Execution (src/batch.rs)"]
        CFG["BatchConfig"]
        FB["CompiledModel::fit_batch (shared compiled tape · rayon::map_init per-thread EvalScratch)"]
        FBH["CompiledModel::fit_batch_heterogeneous (per-dataset x/y/weights · shared tape)"]
        FBP["Model::fit_batch_with_params (per-dataset Parameters compilation)"]
    end

    subgraph CORE["Hot-Loop Targets"]
        TAPE["CompiledModel + EvalScratch (zero heap alloc per eval)"]
        SLV["S: Solver + Sync"]
    end

    subgraph TESTS["33 Integration Test Suites (tests/)"]
        T_CORE["pass1_suite.rs · zero_alloc.rs · audit_regressions.rs · audit2_core_fixes.rs · audit2_core_features.rs · v04_milestone1_core_regressions.rs · v04_milestone3_expr_and_operators.rs · v04_2d_operators_and_tensor_spline.rs"]
        T_SLV["phase1_solvers.rs · phase2_solvers.rs · phase2_objectives_and_multioutput.rs · audit2_priors_and_constraints.rs · audit2_solvers.rs · audit2_solver_features.rs · v04_milestone2_solvers_and_inference.rs · v04_milestone4_wstat_and_kaastra.rs"]
        T_ADV["phase3_global_sparse_constraints.rs · phase3_models.rs · phase4_odr.rs · audit2_workflows.rs · audit2_models.rs · audit2_new_models.rs · v04_milestone5_hypermet_and_baseline.rs · v04_milestone6_auto_smoothing.rs · v04_milestone7_ode_lasso_and_varpro.rs · v04_deconv2d_and_spatial_pdes.rs"]
        T_INF["phase5_inference_and_sampling.rs · phase6_splines.rs · statistical_inference.rs · audit2_inference.rs · v04_milestone8_profile_and_nuts.rs · v04_subclause_completions.rs · v04_gaussian_process_and_kriging.rs"]
    end

    CFG --> FB --> TAPE
    CFG --> FBH --> TAPE
    CFG --> FBP --> TAPE
    FB --> SLV
    FBH --> SLV
    FBP --> SLV

    T_CORE -.->|"verifies"| TAPE
    T_SLV -.->|"verifies"| SLV
    T_ADV -.->|"verifies"| SLV
    T_INF -.->|"verifies"| SLV
```
