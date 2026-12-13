# Objectives & 11 Solver Backends — Subsystem Map

Covers `objective.rs`, `solver.rs`, `solvers/common.rs`, and all 11 solver implementations in `src/solvers/`.

```mermaid
flowchart TD
    subgraph OBJ["Objectives, Weights & Losses (objective.rs)"]
        O_ENUM["Objective (LeastSquares · PoissonCash · StudentT · NegativeBinomial)"]
        W_ENUM["Weights (Unweighted · Sigma · Direct · PoissonNeyman · GLS Covariance -> ResolvedWeights Diag/Cholesky)"]
        L_ENUM["Loss (Linear · SoftL1 · Huber · Cauchy · Arctan)"]
    end

    subgraph FRONT["Solver Contract & Builder (solver.rs)"]
        PROB["FitProblem (x · y · sqrt_weights · cov_cholesky · loss · objective · priors · scale_covar)"]
        BLD["FitBuilder::run() (validates · resolves whitening · picks PoissonFisher for Cash else TrustRegionLm)"]
        TRAIT["Solver trait (solve(&CompiledModel, &FitProblem, &mut EvalScratch) -> FitReport)"]
    end

    subgraph COMMON["Shared Assembly & Diagnostics (solvers/common.rs)"]
        COST["eval_scalar_cost[_gls] · eval_problem_cost[_and_grad] · cash_deviance"]
        ASM["assemble_problem_weighted_system · assemble_normal_equations · assemble_poisson_fisher · add_priors_to_normal_eqs"]
        STOP["scaled_gradient_cos_norm · is_step_converged · build_report (equilibrated thin SVD -> cov_phi -> covariance · AIC/AICc/BIC/R2)"]
    end

    subgraph LOCAL["Local & Structured Solvers"]
        LM["trust_region_lm.rs (TrustRegionLm · Nielsen damping · Jet2 geodesic accel · optional NL2SOL)"]
        TRF["trf.rs (Trf · physical theta · Coleman-Li scaling · bound reflection)"]
        PF["poisson_fisher.rs (PoissonFisher · damped Fisher scoring)"]
        LBFGS["lbfgs.rs (Lbfgs in latent phi · LbfgsB active-set in physical theta)"]
        NM["nelder_mead.rs (NelderMead · derivative-free Gao-Han simplex)"]
        VP["varpro.rs (VarPro · Golub-Pereyra/Kaufman SVD projection · fallback to TrustRegionLm)"]
        SP["sparse.rs (SparseLm · SparseJacobian CSR · Jacobi-preconditioned CG)"]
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

    TRAIT --- LM
    TRAIT --- TRF
    TRAIT --- PF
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
    LBFGS --> COMMON
    NM --> COMMON
    VP --> COMMON
    VP -. "fallback" .-> LM
    SP --> COMMON
    DE -. "polish" .-> LM
    DE -. "polish" .-> PF
    MS --> TRAIT
    BH --> TRAIT
    AL --> TRAIT
```
