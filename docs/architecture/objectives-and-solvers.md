# Objectives, Auto-Smoothing & 19 Solver Backends — Subsystem Map

Covers `objective.rs`, `smoothing.rs`, `solver.rs`, `solvers/common.rs`, and all 19 solver implementations in `src/solvers/` (plus `AugmentedLagrangian` in `src/constraints.rs`).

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
        STOP["MoreSorensenFactor (equilibrated Chan R-SVD/sym trust-region · O(p) solve_lambda · damped geodesic solve · indefinite ARC solve_cubic · TrustRegionScale · TrustRegionStep) · scaled_l2_norm (dnrm2) · scaled_gradient_cos_norm · is_step_converged · project_active_free_columns_covariance · build_report & _with_gram (SPD Cholesky fast path · penalized EDF · AIC/AICc/BIC)"]
    end

    subgraph LOCAL["Local, Derivative-Free & Structured Solvers"]
        LM["trust_region_lm.rs (TrustRegionLm · physical-unit Moré scaling · opt-in MoreSorensen & TrustRegionScale · KKT bound projection & clipping · PSD bound curvature · Jet2 accel · Broyden · NL2SOL)"]
        TRF["trf.rs (Trf · physical theta · explicit MoreSorensen equilibrated SVD/sym trust-region · dnrm2 overflow-free norm · Jet2 boundary geodesic accel · TrustRegionScale · Coleman-Li scaling · all MAP priors · active-bound covar projection)"]
        DOG["dogbox.rs (Dogbox · Voglis-Lagaris rectangular L_inf dogleg in physical theta · Cholesky-first GN + SVD fallback · active-bound covar projection)"]
        ARC["arc.rs (CubicRegularization · Cartis-Gould-Toint ARC · indefinite hard-case saddle escape · optional NL2SOL curvature)"]
        PF["poisson_fisher.rs (PoissonFisher · unsquared Chan R-SVD Fisher scoring via MoreSorensenFactor::solve_lambda · Cash & WStat + MAP priors · KKT active-bound projection · physical-unit Moré scaling · fraction-to-boundary latent step clipping)"]
        LASSO["nnls_lasso.rs (NnlsLasso · backtracking FISTA + adaptive restart + active-set Gauss-Newton · exact L1/NNLS zeros)"]
        LBFGS["lbfgs.rs (Lbfgs in latent phi · LbfgsB active-set in physical theta + active-bound covar projection)"]
        NM["nelder_mead.rs (NelderMead · derivative-free Gao-Han simplex)"]
        DFO["dfo_ls.rs (DfoLs · Cartis-Roberts derivative-free poised linear interpolation + MoreSorensen GN · 0 Jacobians in opt)"]
        SQP["sqp.rs (Sqp · Powell-damped BFGS Lagrangian · Cholesky SPD check · active-set SVD KKT · l1 merit + SOC · active-constraint covar projection)"]
        VP["varpro.rs (VarPro · Golub-Pereyra/Kaufman SVD projection · GLS · quadratic priors · O'Leary-Rust bounded BVLS covar)"]
        SP["sparse.rs (SparseLm · CSR SparseJacobian · O(p b^2) banded Cholesky · CSR Gram Cholesky p <= 192 · adaptive Jacobi-PCG · KKT bound check · colored FD)"]
    end

    subgraph GLOBAL["Global & Meta-Solvers"]
        DE["diff_evol.rs (DifferentialEvolution · DE/current-to-best/1/bin · rayon pop eval · LM/Fisher polish)"]
        CMA["cma_es.rs (CmaEs · Hansen rank-1 + rank-mu covariance adaptation · CSA · rayon pop eval · LM/Fisher polish)"]
        DA["dual_annealing.rs (DualAnnealing · Tsallis-Stariolo GSA · re-annealing · box-aware latent reflection · LM/Fisher polish)"]
        BO["bayes_opt.rs (BayesOpt · Matern-5/2 GP surrogate · Acquisition EI / LCB · multi-basin LM/Fisher polish)"]
        MS["multistart.rs (MultiStart · Sobol / LatinHypercube · rayon parallel)"]
        BH["multistart.rs (BasinHopping · Metropolis hops)"]
        AL["constraints.rs (AugmentedLagrangian wrapping inner S: Solver + shared project_active_constraints_covariance)"]
    end

    O_ENUM --> PROB
    W_ENUM --> PROB
    L_ENUM --> PROB
    PROB --> BLD --> TRAIT
    BLD --> SMOOTH --> TRAIT

    TRAIT --- LM
    TRAIT --- TRF
    TRAIT --- DOG
    TRAIT --- ARC
    TRAIT --- PF
    TRAIT --- LASSO
    TRAIT --- LBFGS
    TRAIT --- NM
    TRAIT --- DFO
    TRAIT --- SQP
    TRAIT --- VP
    TRAIT --- SP
    TRAIT --- DE
    TRAIT --- CMA
    TRAIT --- DA
    TRAIT --- BO
    TRAIT --- MS
    TRAIT --- BH
    TRAIT --- AL

    LM --> COMMON
    TRF --> COMMON
    DOG --> COMMON
    ARC --> COMMON
    PF --> COMMON
    LASSO --> COMMON
    LBFGS --> COMMON
    NM --> COMMON
    DFO --> COMMON
    SQP --> COMMON
    VP --> COMMON
    VP -.->|"fallback"| LM
    SP --> COMMON
    DE -.->|"polish"| LM
    DE -.->|"polish"| PF
    CMA -.->|"polish"| LM
    CMA -.->|"polish"| PF
    DA -.->|"polish"| LM
    DA -.->|"polish"| PF
    BO -.->|"polish"| LM
    BO -.->|"polish"| PF
    MS --> TRAIT
    BH --> TRAIT
    AL --> TRAIT
```
