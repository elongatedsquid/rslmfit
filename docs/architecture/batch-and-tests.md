# Batch Execution & Integration Test Suites — Subsystem Map

Covers `batch.rs` (high-throughput parallel fitting via `rayon` with thread-local `EvalScratch` reuse) and the 20 integration test suites under `tests/`.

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

    subgraph TESTS["20 Integration Test Suites (tests/)"]
        T_CORE["pass1_suite.rs · zero_alloc.rs · audit_regressions.rs · audit2_core_fixes.rs · audit2_core_features.rs"]
        T_SLV["phase1_solvers.rs · phase2_solvers.rs · phase2_objectives_and_multioutput.rs · audit2_priors_and_constraints.rs · audit2_solvers.rs · audit2_solver_features.rs"]
        T_ADV["phase3_global_sparse_constraints.rs · phase3_models.rs · phase4_odr.rs · audit2_workflows.rs · audit2_models.rs · audit2_new_models.rs"]
        T_INF["phase5_inference_and_sampling.rs · phase6_splines.rs · statistical_inference.rs · audit2_inference.rs"]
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
