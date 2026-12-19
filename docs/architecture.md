# `rslmfit` — Complete System Architecture Map

Every module, compiler layer, solver backend, statistical inference engine, and runtime execution flow in `rslmfit`, graphed end-to-end.

## Per-Subsystem Architecture Maps

| Subsystem | Architecture Map |
|---|---|
| Parameters, Ties, Constraints & Priors | [params-constraints-priors.md](architecture/params-constraints-priors.md) — `params`, `constraints`, `prior`, `error` |
| Autodiff, ODEs, Operators & Bytecode Tape | [autodiff-and-tape.md](architecture/autodiff-and-tape.md) — `special`, `autodiff`, `component`, `ode`, `expr`, `tape` |
| Models, Baselines, Multi-Output, Global & ODR | [models-multioutput-global.md](architecture/models-multioutput-global.md) — 11 `models/*`, `baseline`, `ode`, `multi_output`, `global`, `odr` |
| Objectives, Auto-Smoothing & 12 Solver Backends | [objectives-and-solvers.md](architecture/objectives-and-solvers.md) — `objective`, `smoothing`, `solver`, `solvers/common`, 12 solvers |
| Inference, Profile Likelihood, MCMC/NUTS & Selection | [inference-sampling-selection.md](architecture/inference-sampling-selection.md) — `report`, `confidence`, `bootstrap`, `mcmc`, `nuts`, `model_selection` |
| Batch Execution & Test Suites | [batch-and-tests.md](architecture/batch-and-tests.md) — `batch` (`rayon` thread-local `EvalScratch`) & 30 integration suites |

## End-to-End Runtime Execution Flows

| Workflow | Flow Diagram |
|---|---|
| **Compose → Compile → Solve → Report** | [compose-compile-solve.md](architecture/flows/compose-compile-solve.md) — DAG flattening, topological `ParamMapping`, zero-alloc `EvalScratch`, SVD covariance |
| **Solver Dispatch, Auto-Smoothing, Meta-Solvers & Constraints** | [solver-dispatch-and-meta.md](architecture/flows/solver-dispatch-and-meta.md) — `FitBuilder` defaults, `fit_auto_smooth`, `VarPro` fallback, `NnlsLasso`, `AugmentedLagrangian`, `MultiStart`, `BasinHopping`, `DifferentialEvolution` |
| **Uncertainty, Derived Profiles, Bootstrap, MCMC/NUTS & CV** | [uncertainty-and-sampling.md](architecture/flows/uncertainty-and-sampling.md) — 1D/2D & derived profile likelihood, 5 bootstrap modes, Goodman-Weare MCMC, dynamic NUTS HMC, K-Fold/LOO CV |
| **Specialized Fits (Global · Multi-Output · ODR · Batch)** | [specialized-fits.md](architecture/flows/specialized-fits.md) — Shared/local datasets + local priors, `ChannelLeaf`, `ExactOdr`/`EffectiveVariance`, `rayon::map_init` |

---

## Whole-Crate Layered Architecture

```mermaid
flowchart TD
    subgraph API["1. Modeling, Baselines, ODEs & Parameterization"]
        MOD["models/* (11 families incl. Hypermet & BSpline) + baseline.rs (snip · arpls) + ode.rs (OdeComponent / ode_component!) + PCHIP FixedCurve"]
        EXPR["expr.rs (Model DAG: + - * / scalar ops · convolve / convolve_grid FFT · integrate_bins · warp_x · sum)"]
        PAR["params.rs (Parameters · Tie / tie_expr! · BoundTransform · ParamMapping + log_jacobian_det_and_grad)"]
        CON["prior.rs (serializable Prior variants / prior_expr!) + constraints.rs (Constraint / constraint_expr! · AugmentedLagrangian)"]
    end

    subgraph COMP["2. Zero-Allocation Compilation & Differentiation"]
        SPEC["special.rs (erf · erfc · erfcx · faddeeva_w)"]
        AD["autodiff.rs (Scalar IEEE-754 math · Dual 1st-order · Jet2 2nd-order · mixed f64 ops)"]
        TAPE["tape.rs (CompiledModel bytecode tape with DAG CSE + reusable EvalScratch slab)"]
    end

    subgraph SOLVE["3. Objectives, Auto-Smoothing & Optimization Engine"]
        OBJ["objective.rs (8 Objective variants incl. PoissonCash & PoissonWStat · Weights / GLS · Loss)"]
        FBLD["solver.rs (FitBuilder · FitProblem · Solver trait · IterationCallback) + smoothing.rs (fit_auto_smooth REML / GCV / AICc)"]
        COM["solvers/common.rs (cost/grad · normal eqs · Poisson/W-stat Fisher · penalized EDF · SVD/Gram build_report)"]
        SLVS["solvers/* (TrustRegionLm · Trf · PoissonFisher · SparseLm · NnlsLasso · VarPro · Lbfgs · LbfgsB · NelderMead · DiffEvol · MultiStart · BasinHopping)"]
    end

    subgraph SPECIAL["4. Multi-Dataset, Multi-Output, ODR & Batch Wrappers"]
        MULTI["multi_output.rs (MultiOutputModel · ComplexModel · ChannelLeaf)"]
        GLOB["global.rs (GlobalFit · GlobalDataset · shared + local params & local priors · Schur complement)"]
        ODR["odr.rs (OdrBuilder · ExactOdr 2x2 cov_xy · EffectiveVariance)"]
        BAT["batch.rs (fit_batch · fit_batch_heterogeneous · rayon thread-local EvalScratch)"]
    end

    subgraph INFER["5. Reports, Uncertainty, Sampling & Model Selection"]
        REP["report.rs (FitReport · penalized effective_dof & leverages · SandwichKind HC0-HC3 · DerivedValue · Bonamente KaastraGof)"]
        CONF["confidence.rs (Venzon-Moolgavkar ProfileInterval · profile_derived_interval · 2D ProfileContourGrid2D)"]
        BOOT["bootstrap.rs (Pairs · Residual · Wild · ParametricNormal · joint W-stat ParametricPoisson · BCa)"]
        MCMC["mcmc.rs (EnsembleSampler) + nuts.rs (NutsSampler dynamic HMC · dual-averaging + dense mass Cholesky)"]
        MSEL["model_selection.rs (compare_models AIC/AICc/BIC · deviance-aware cross_validate KFold/LOO)"]
    end

    subgraph DEPS["External Dependencies"]
        EXT["nalgebra · statrs · libm · thiserror · optional rayon (parallel) · optional serde"]
    end

    MOD --> EXPR
    EXPR --> TAPE
    PAR --> TAPE
    SPEC --> AD --> TAPE

    TAPE --> FBLD
    OBJ --> FBLD
    CON --> FBLD
    FBLD --> SLVS
    SLVS --> COM
    COM --> REP

    EXPR --> MULTI --> FBLD
    TAPE --> GLOB --> COM
    TAPE --> ODR --> SLVS
    TAPE --> BAT --> SLVS

    REP --> CONF --> FBLD
    REP --> BOOT --> SLVS
    REP --> MCMC --> COM
    REP --> MSEL --> SLVS

    SLVS --- EXT
    AD --- EXT
```
