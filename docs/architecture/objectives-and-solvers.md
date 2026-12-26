# Objectives, Auto-Smoothing & 12 Solver Backends — Subsystem Map

Covers `objective.rs`, `smoothing.rs`, `solver.rs`, `solvers/common.rs`, and all 12 solver implementations in `src/solvers/` (plus `AugmentedLagrangian` in `src/constraints.rs`).

```mermaid
flowchart TD
    subgraph OBJ["Objectives, Weights & Losses (objective.rs)"]
        O_ENUM["Objective (LeastSquares · PoissonCash · PoissonWStat + wstat_bin_profile · StudentT · NegativeBinomial · Binomial · PoissonGaussianBg · CensoredNormal)"]
        W_ENUM["Weights (Unweighted · Sigma · Direct · PoissonNeyman · GLS Covariance -> ResolvedWeights Diag/Cholesky)"]
        L_ENUM["Loss (Linear · SoftL1 · Huber · Cauchy · Arctan)"]
    end

    subgraph FRONT["Solver Contract, Builder & Auto-Smoothing (solver.rs · smoothing.rs)"]
        PROB["FitProblem (x · y · sqrt_weights · cov_cholesky · loss · objective · priors · scale_covar · callback · record_history)"]
        BLD["FitBuilder::run() (validates · resolves whitening · picks PoissonFisher for Cash/WStat else TrustRegionLm · applies CovarianceMode)"]
        SMOOTH["smoothing.rs :: FitBuilder::fit_auto_smooth (RemlFellnerSchall · Gcv · Aicc · CompiledModel/EvalScratch reuse · Cholesky log-det -> AutoSmoothReport)"]
        TRAIT["Solver trait (solve(&CompiledModel, &FitProblem, &mut EvalScratch) -> FitReport · supports_unconstrained_covariance)"]
    end

    subgraph COMMON["Shared Assembly & Diagnostics (solvers/common.rs)"]
        COST["eval_scalar_cost & _gls · eval_problem_cost & _and_grad · cash_deviance · wstat_deviance"]
        ASM["assemble_problem_weighted_system · assemble_normal_equations · assemble_poisson_fisher (Cash & Schur WStat) · prior normal eqs"]
        STOP["MoreSorensenFactor (SVD/sym secular solver · TrustRegionScale · TrustRegionStep) · scaled_gradient_cos_norm · is_step_converged · project_active_free_columns_covariance · build_report & _with_gram (SPD Cholesky fast path · penalized EDF · AIC/AICc/BIC)"]
    end

    subgraph LOCAL["Local & Structured Solvers"]
        LM["trust_region_lm.rs (TrustRegionLm · physical-unit Moré scaling · opt-in MoreSorensen & TrustRegionScale · KKT bound projection & clipping · PSD bound curvature · Jet2 accel · Broyden · NL2SOL)"]
        TRF["trf.rs (Trf · physical theta · explicit MoreSorensen SVD/sym trust-region radius · TrustRegionScale · Coleman-Li scaling · all MAP priors · active-bound covar projection)"]
        PF["poisson_fisher.rs (PoissonFisher · Cash & WStat damped Fisher scoring + MAP priors · physical-unit Moré scaling · fraction-to-boundary latent step clipping)"]
        LASSO["nnls_lasso.rs (NnlsLasso · backtracking FISTA + adaptive restart + active-set Gauss-Newton · exact L1/NNLS zeros)"]
        LBFGS["lbfgs.rs (Lbfgs in latent phi · LbfgsB active-set in physical theta + active-bound covar projection)"]
        NM["nelder_mead.rs (NelderMead · derivative-free Gao-Han simplex)"]
        VP["varpro.rs (VarPro · Golub-Pereyra/Kaufman SVD projection · GLS · quadratic priors · O'Leary-Rust bounded BVLS covar)"]
        SP["sparse.rs (SparseLm · CSR SparseJacobian · O(p b^2) banded Cholesky · CSR Gram Cholesky p <= 192 · adaptive Jacobi-PCG · KKT bound check · colored FD)"]
    end

    subgraph GLOBAL["Global & Meta-Solvers"]
        DE["diff_evol.rs (DifferentialEvolution · DE/current-to-best/1/bin · rayon pop eval · LM/Fisher polish)"]
        MS["multistart.rs (MultiStart · Sobol / LatinHypercube · rayon parallel)"]
        BH["multistart.rs (BasinHopping · Metropolis hops)"]
        AL["constraints.rs (AugmentedLagrangian wrapping inner S: Solver)"]
    end

    O_ENUM --> PROB
    W_ENUM --> PROB
    L_ENUM --> PROB
    PROB --> BLD --> TRAIT
    BLD --> SMOOTH --> TRAIT

    TRAIT --- LM
    TRAIT --- TRF
    TRAIT --- PF
    TRAIT --- LASSO
    TRAIT --- LBFGS
    TRAIT --- NM
    TRAIT --- VP
    TRAIT --- SP
    TRAIT --- DE
    TRAIT --- MS
    TRAIT --- BH
    TRAIT --- AL

    LM --> COMMON
    TRF --> COMMON
    PF --> COMMON
    LASSO --> COMMON
    LBFGS --> COMMON
    NM --> COMMON
    VP --> COMMON
    VP -.->|"fallback"| LM
    SP --> COMMON
    DE -.->|"polish"| LM
    DE -.->|"polish"| PF
    MS --> TRAIT
    BH --> TRAIT
    AL --> TRAIT
```
