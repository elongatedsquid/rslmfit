# `rslmfit` — Complete System Architecture Map

Every module, compiler layer, solver backend, statistical inference engine, and runtime execution flow in `rslmfit`, graphed end-to-end.

## Per-Subsystem Architecture Maps

| Subsystem | Architecture Map |
|---|---|
| Parameters, Ties, Constraints & Priors | [params-constraints-priors.md](architecture/params-constraints-priors.md) — `params`, `constraints`, `prior`, `error` |
| Autodiff, Special Math & Bytecode Tape | [autodiff-and-tape.md](architecture/autodiff-and-tape.md) — `special`, `autodiff`, `component`, `expr`, `tape` |
| Models, Multi-Output, Global & ODR | [models-multioutput-global.md](architecture/models-multioutput-global.md) — 11 `models/*`, `multi_output`, `global`, `odr` |
| Objectives & 11 Solver Backends | [objectives-and-solvers.md](architecture/objectives-and-solvers.md) — `objective`, `solver`, `solvers/common`, 11 solvers |
| Inference, Sampling & Model Selection | [inference-sampling-selection.md](architecture/inference-sampling-selection.md) — `report`, `confidence`, `bootstrap`, `mcmc`, `model_selection` |
| Batch Execution & Test Suites | [batch-and-tests.md](architecture/batch-and-tests.md) — `batch` (`rayon` thread-local `EvalScratch`) & 20 integration suites |

## End-to-End Runtime Execution Flows

| Workflow | Flow Diagram |
|---|---|
| **Compose → Compile → Solve → Report** | [compose-compile-solve.md](architecture/flows/compose-compile-solve.md) — DAG flattening, topological `ParamMapping`, zero-alloc `EvalScratch`, SVD covariance |
| **Solver Dispatch, Meta-Solvers & Constraints** | [solver-dispatch-and-meta.md](architecture/flows/solver-dispatch-and-meta.md) — `FitBuilder` defaults, `VarPro` fallback, `AugmentedLagrangian`, `MultiStart`, `BasinHopping`, `DifferentialEvolution` |
| **Uncertainty, Bootstrap, MCMC & CV** | [uncertainty-and-sampling.md](architecture/flows/uncertainty-and-sampling.md) — 1D/2D profile likelihood, 4 bootstrap modes, Goodman-Weare red-black MCMC, K-Fold/LOO CV |
| **Specialized Fits (Global · Multi-Output · ODR · Batch)** | [specialized-fits.md](architecture/flows/specialized-fits.md) — Shared/local datasets, `ChannelLeaf`, `ExactOdr`/`EffectiveVariance`, `rayon::map_init` |

---

## Whole-Crate Layered Architecture

```mermaid
flowchart TD
    subgraph API["1. Modeling & Parameterization"]
        MOD["models/* (11 built-in families) + Component / DualComponent / FdComponent / FixedCurve"]
        EXPR["expr.rs (Model algebraic DAG: + - * / scalar ops · convolve · sum)"]
        PAR["params.rs (Parameters · Tie / tie_expr! · BoundTransform · ParamMapping)"]
        CON["prior.rs (Prior / prior_expr!) + constraints.rs (Constraint / constraint_expr! · AugmentedLagrangian)"]
    end

    subgraph COMP["2. Zero-Allocation Compilation & Differentiation"]
        SPEC["special.rs (erf · erfc · erfcx · faddeeva_w)"]
        AD["autodiff.rs (Scalar extended math · Dual 1st-order · Jet2 2nd-order · mixed f64 ops)"]
        TAPE["tape.rs (CompiledModel bytecode tape with DAG CSE + reusable EvalScratch slab)"]
    end

    subgraph SOLVE["3. Objectives & Optimization Engine"]
        OBJ["objective.rs (Objective · Weights / GLS · Loss)"]
        FBLD["solver.rs (FitBuilder · FitProblem · Solver trait)"]
        COM["solvers/common.rs (cost/grad · normal eqs · Poisson Fisher · SVD build_report)"]
        SLVS["solvers/* (TrustRegionLm · Trf · PoissonFisher · Lbfgs · LbfgsB · NelderMead · DiffEvol · MultiStart · BasinHopping · SparseLm · VarPro)"]
    end

    subgraph SPECIAL["4. Multi-Dataset, Multi-Output, ODR & Batch Wrappers"]
        MULTI["multi_output.rs (MultiOutputModel · ComplexModel · ChannelLeaf)"]
        GLOB["global.rs (GlobalFit · GlobalDataset · shared + local params)"]
        ODR["odr.rs (OdrBuilder · ExactOdr · EffectiveVariance)"]
        BAT["batch.rs (fit_batch · fit_batch_heterogeneous · rayon thread-local EvalScratch)"]
    end

    subgraph INFER["5. Reports, Uncertainty, Sampling & Model Selection"]
        REP["report.rs (FitReport · effective_dof · SandwichKind HC0-HC3 · DerivedValue · F-test · LRT · Kaastra GOF)"]
        CONF["confidence.rs (1D ProfileInterval · 2D ConfidenceContour2D / ProfileContourGrid2D)"]
        BOOT["bootstrap.rs (Pairs · Residual · Wild · ParametricNormal · ParametricPoisson · BCa)"]
        MCMC["mcmc.rs (EnsembleSampler · Goodman-Weare stretch · marginalize_sigma · eval_derived)"]
        MSEL["model_selection.rs (compare_models AIC/AICc/BIC · cross_validate KFold/LOO)"]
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
