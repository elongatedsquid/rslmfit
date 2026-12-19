# End-to-End Flow: Specialized Fits (Global · Multi-Output · ODR · Parallel Batch)

Shows how `rslmfit`'s four higher-level fitting modes reuse `CompiledModel`, `EvalScratch`, and the core solvers without duplicating optimization logic.

```mermaid
flowchart TD
    subgraph GLOBAL["1. Global Multi-Dataset Fit (global.rs)"]
        G_IN["N GlobalDatasets (shared global_params + per-dataset local_params & local_priors)"]
        G_COMP["Compile N CompiledModels + joint parameter index map"]
        G_LOOP["Block-angular Schur-complement LM / Fisher equations (+ callbacks & cost_history)"]
        G_OUT["GlobalFitReport (shared + per-dataset parameters, local SEs & diagnostics)"]
        G_IN --> G_COMP --> G_LOOP --> G_OUT
    end

    subgraph MULTI["2. Multi-Output, Complex & Multi-Compartment ODE Fit (multi_output.rs · ode.rs)"]
        M_IN["MultiOutputModel (D models), ComplexModel (Re + Im), or OdeComponent on ChannelPoint"]
        M_WRAP["Wrap channels via internal ChannelLeaf into single Model of ChannelPoint"]
        M_SOLVE["Standard FitBuilder::run() -> any Solver"]
        M_OUT["FitReport"]
        M_IN --> M_WRAP --> M_SOLVE --> M_OUT
    end

    subgraph ODR_SUB["3. Orthogonal Distance Regression (odr.rs)"]
        O_IN["OdrBuilder (x, y, sx, sy, 2x2 cov_xy, Priors, callbacks, OdrMethod)"]
        O_METH{"OdrMethod"}
        O_EV["EffectiveVariance: iteratively update scale-aware effective sigma_y^2 = sy^2 + (f'(x) * sx)^2 -> TrustRegionLm"]
        O_EX["ExactOdr: joint Boggs-Byrd-Schnabel optimization + 2D Mahalanobis robust covariance -> TrustRegionLm"]
        O_OUT["OdrReport"]
        O_IN --> O_METH
        O_METH -->|"EffectiveVariance"| O_EV
        O_EV --> O_OUT
        O_METH -->|"ExactOdr"| O_EX
        O_EX --> O_OUT
    end

    subgraph BATCH["4. Parallel Zero-Alloc Batch Fitting (batch.rs)"]
        B_IN["CompiledModel::fit_batch / fit_batch_heterogeneous / fit_batch_with_params"]
        B_PAR["rayon::par_iter + map_init(|| EvalScratch::new(&compiled)) (1 reusable slab per worker thread)"]
        B_SOLVE["solver.solve(&compiled, &problem_i, &mut thread_scratch)"]
        B_OUT["Vec of Result(FitReport)"]
        B_IN --> B_PAR --> B_SOLVE --> B_OUT
    end
```
