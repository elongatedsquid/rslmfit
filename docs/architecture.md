# `rslmfit` — Complete System Architecture Map

Every module, compiler layer, solver backend, statistical inference engine, and runtime execution flow in `rslmfit`, graphed end-to-end.

## Per-Subsystem Architecture Maps

| Subsystem | Architecture Map |
|---|---|
| Parameters, Ties, Constraints & Priors | [params-constraints-priors.md](architecture/params-constraints-priors.md) — `params`, `constraints`, `prior`, `error` |
| Autodiff, ODEs/PDEs, Operators & Bytecode Tape | [autodiff-and-tape.md](architecture/autodiff-and-tape.md) — `special`, `autodiff`, `component`, `ode`, `pde`, `expr`, `tape` |
| Models, Baselines, 2D Deconv, GPs, Global & ODR | [models-multioutput-global.md](architecture/models-multioutput-global.md) — 11 `models/*`, `baseline`, `ode`, `pde`, `deconv2d`, `gp`, `multi_output`, `global`, `odr` |
| Objectives, Auto-Smoothing & 19 Solver Backends | [objectives-and-solvers.md](architecture/objectives-and-solvers.md) — `objective`, `smoothing`, `solver`, `solvers/common`, 19 solvers |
| Inference, Profile Likelihood, MCMC/NUTS & Selection | [inference-sampling-selection.md](architecture/inference-sampling-selection.md) — `report`, `confidence`, `bootstrap`, `mcmc`, `nuts`, `model_selection` |
| Batch Execution, Tests, Fuzzing & Profiling | [batch-and-tests.md](architecture/batch-and-tests.md) — `batch` (`rayon` thread-local `EvalScratch`), 36 integration suites, dual-runner fuzzing (`crates/rslmfit-fuzz-harnesses` + `fuzz/`), & 6-target `perf`/`heaptrack` stress benchmarks (`benches/` + `scripts/profile.sh`) |

## End-to-End Runtime Execution Flows

| Workflow | Flow Diagram |
|---|---|
| **Compose → Compile → Solve → Report** | [compose-compile-solve.md](architecture/flows/compose-compile-solve.md) — DAG flattening, topological `ParamMapping`, zero-alloc `EvalScratch`, SVD covariance |
| **Solver Dispatch, Auto-Smoothing, Meta-Solvers & Constraints** | [solver-dispatch-and-meta.md](architecture/flows/solver-dispatch-and-meta.md) — `FitBuilder` defaults, `fit_auto_smooth`, `VarPro` fallback, `Dogbox`, `CubicRegularization`, `DfoLs`, `Sqp`, `NnlsLasso`, `AugmentedLagrangian`, `MultiStart`, `BasinHopping`, `DifferentialEvolution`, `CmaEs`, `DualAnnealing`, `BayesOpt` |
| **Uncertainty, Derived Profiles, Bootstrap, MCMC/NUTS & CV** | [uncertainty-and-sampling.md](architecture/flows/uncertainty-and-sampling.md) — 1D/2D & derived profile likelihood, 5 bootstrap modes, Goodman-Weare MCMC, dynamic NUTS HMC, K-Fold/LOO CV |
| **Specialized Fits (Global · Multi-Output · ODR · Batch · 2D Deconv · GP/Kriging)** | [specialized-fits.md](architecture/flows/specialized-fits.md) — Shared/local datasets + local priors, `ChannelLeaf`, `ExactOdr`/`EffectiveVariance`, `rayon::map_init`, 2D PSF restoration, Universal Kriging & `FITC` GPs |

---

## Whole-Crate Layered Architecture

```mermaid
flowchart TD
    subgraph API["1. Modeling, Baselines, ODEs/PDEs, GPs & Parameterization"]
        MOD["models/* (11 families incl. Hypermet · BilateralHypermet · BSpline · TensorBSpline2D) + baseline.rs + ode.rs + pde.rs (Pde1D & Pde2D) + gp.rs (FixedGpComponent) + PCHIP FixedCurve"]
        EXPR["expr.rs (Model DAG: + - * / scalar ops · 1D & 2D convolve / convolve_grid FFT · 1D & 2D integrate_bins · warp_x · sum)"]
        PAR["params.rs (Parameters · Tie / tie_expr! · BoundTransform · ParamMapping + log_jacobian_det_and_grad)"]
        CON["prior.rs (serializable Prior variants incl. SmoothnessL2 & SmoothnessGrid2D / prior_expr!) + constraints.rs (Constraint · AugmentedLagrangian)"]
    end

    subgraph COMP["2. Zero-Allocation Compilation & Differentiation"]
        SPEC["special.rs (erf · erfc · erfcx · faddeeva_w)"]
        AD["autodiff.rs (Scalar IEEE-754 math · Dual 1st-order · Jet2 2nd-order · mixed f64 ops)"]
        TAPE["tape.rs (CompiledModel bytecode tape with DAG CSE + reusable EvalScratch slab)"]
    end

    subgraph SOLVE["3. Objectives, Auto-Smoothing & Optimization Engine"]
        OBJ["objective.rs (8 Objective variants incl. PoissonCash & PoissonWStat · Weights / GLS · Loss)"]
        FBLD["solver.rs (FitBuilder · FitProblem · Solver trait · IterationCallback) + smoothing.rs (fit_auto_smooth REML / GCV / AICc)"]
        COM["solvers/common.rs (cost/grad · normal eqs · Moré-Sorensen equilibrated Chan R-SVD/sym/indefinite cubic secular solver · dnrm2 scaled_l2_norm · unsquared Poisson/W-stat Fisher · penalized EDF · Cholesky/SVD build_report)"]
        SLVS["solvers/* (TrustRegionLm · Trf · Dogbox · CubicRegularization · PoissonFisher · SparseLm · NnlsLasso · VarPro · Lbfgs · LbfgsB · NelderMead · DfoLs · Sqp · DiffEvol · CmaEs · DualAnnealing · BayesOpt · MultiStart · BasinHopping)"]
    end

    subgraph SPECIAL["4. Multi-Dataset, Multi-Output, ODR, 2D Deconv, GPs & Batch"]
        MULTI["multi_output.rs (MultiOutputModel · ComplexModel · ChannelLeaf)"]
        GLOB["global.rs (GlobalFit · GlobalDataset · shared + local params & local priors · Schur complement)"]
        ODR["odr.rs (OdrBuilder · ExactOdr 2x2 cov_xy · EffectiveVariance)"]
        BAT["batch.rs (fit_batch · fit_batch_heterogeneous · rayon thread-local EvalScratch)"]
        DECONV["deconv2d.rs (richardson_lucy_2d RL/RL-TV · fista_deconv_2d L1/TV · wiener_deconv_2d · radix2_fft_2d)"]
        GPMOD["gp.rs (GaussianProcess · GpKernel algebra · Universal Kriging · FITC exact O(N M^2) grads + rayon restarts · analytic_loo_cv · fit_semiparametric GLS)"]
    end

    subgraph INFER["5. Reports, Uncertainty, Sampling & Model Selection"]
        REP["report.rs (FitReport · penalized effective_dof & leverages · SandwichKind HC0-HC3 · DerivedValue · Bonamente KaastraGof)"]
        CONF["confidence.rs (Venzon-Moolgavkar ProfileInterval · profile_derived_interval · 2D ProfileContourGrid2D)"]
        BOOT["bootstrap.rs (Pairs · Residual · Wild · ParametricNormal · joint W-stat ParametricPoisson · BCa)"]
        MCMC["mcmc.rs (EnsembleSampler) + nuts.rs (NutsSampler dynamic HMC · dual-averaging + dense mass Cholesky)"]
        MSEL["model_selection.rs (compare_models AIC/AICc/BIC · deviance-aware cross_validate KFold/LOO)"]
    end

    subgraph FUZZ["6. Dual-Runner Verification, Fuzzing & Profiling"]
        FHOOK["fuzz_internals.rs (opt-in fuzz-internals hidden white-box math hooks)"]
        FHARN["crates/rslmfit-fuzz-harnesses (Two-Regime Unstructured targets t01..t12 across Layers 1-6 · ALL_TARGETS · model_gen · stable arbtest & isolated zero_alloc_fuzz)"]
        FCFUZZ["fuzz/ (excluded nightly cargo-fuzz / libFuzzer 12-binary workspace incl. isolated tape_zero_alloc)"]
        BENCH["benches/ + scripts/profile.sh (6 harness=false profiling targets · zero_alloc_stress CountingAlloc · perf & heaptrack runner)"]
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
    EXPR --> DECONV
    TAPE --> GPMOD --> FBLD

    REP --> CONF --> FBLD
    REP --> BOOT --> SLVS
    REP --> MCMC --> COM
    REP --> MSEL --> SLVS

    SLVS --- EXT
    AD --- EXT

    AD --> FHOOK
    TAPE --> FHOOK
    PAR --> FHOOK
    CON --> FHOOK
    COM --> FHOOK
    FHOOK --> FHARN --> FCFUZZ
```
