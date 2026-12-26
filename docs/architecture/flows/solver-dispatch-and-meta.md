# End-to-End Flow: Solver Dispatch, Auto-Smoothing, Meta-Solvers & Constraints

Shows how `FitBuilder` selects default backends, how `FitBuilder::fit_auto_smooth` optimizes smoothing hyperparameters in an outer loop, how `VarPro` decides between projection and fallback, and how meta-solvers (`AugmentedLagrangian`, `MultiStart`, `BasinHopping`, `DifferentialEvolution`) wrap inner local solvers.

```mermaid
flowchart TD
    START["FitBuilder::run() or fit_auto_smooth(AutoSmoothConfig)"]
    SMOOTH{"fit_auto_smooth?"}
    SM_LOOP["Outer Fellner-Schall REML / Nelder-Mead GCV or AICc loop (reusing CompiledModel/EvalScratch + Cholesky log-det)"]
    EXP{"Explicit solver set?"}
    OBJ_CHK{"Objective == PoissonCash or PoissonWStat?"}

    DEF_PF["Default: PoissonFisher (Cash / Schur-profiled W-stat Fisher scoring)"]
    DEF_LM["Default: TrustRegionLm (Nielsen damping + Jet2 accel + optional Broyden)"]

    subgraph META["Outer Meta-Solvers & Constraint Wrappers"]
        AL["AugmentedLagrangian: adapts Constraint Leq/Eq -> Prior::Custom -> inner S::solve -> update multipliers, rho & active q_rank covar"]
        MS["MultiStart: Sobol / LatinHypercube points -> rayon parallel inner S::solve -> best FitReport"]
        BH["BasinHopping: random perturbation -> inner S::solve -> Metropolis accept/reject"]
        DE["DifferentialEvolution: DE/current-to-best/1/bin (rayon pop eval) -> optional polish (PoissonFisher or TrustRegionLm)"]
    end

    subgraph LOCAL["Inner / Direct Local Solvers"]
        LM_C{"TrustRegionLm: PoissonCash/WStat & no priors?"}
        VP["VarPro: split Linear vs Nonlinear params -> Golub-Pereyra/Kaufman SVD + O'Leary-Rust BVLS covar"]
        VP_OK{"Jointly linear local params, Linear loss, LeastSquares (OLS/WLS/GLS), quadratic priors & non-empty split?"}
        LASSO["NnlsLasso (FISTA + adaptive restart + active-set Gauss-Newton · exact L1/NNLS zeros)"]
        TRF["Trf (Coleman-Li physical theta bounds · explicit MoreSorensen SVD/sym trust-region radius · TrustRegionScale · all MAP priors)"]
        LBFGS["Lbfgs (phi) / LbfgsB (projected active-set theta)"]
        NM["NelderMead (derivative-free simplex in phi)"]
        SP["SparseLm (CSR SparseJacobian · banded Cholesky · CSR Gram Cholesky p <= 192 · adaptive Jacobi-PCG · colored FD)"]
    end

    REP["solvers/common::build_report / build_report_with_gram -> FitReport / AutoSmoothReport"]

    START --> SMOOTH
    SMOOTH -->|"Yes"| SM_LOOP --> EXP
    SMOOTH -->|"No"| EXP

    EXP -->|"No"| OBJ_CHK
    OBJ_CHK -->|"Yes"| DEF_PF
    DEF_PF --> REP
    OBJ_CHK -->|"No"| DEF_LM
    DEF_LM --> REP

    EXP -->|"Yes"| META
    EXP -->|"Yes"| LOCAL

    AL --> LOCAL
    MS --> LOCAL
    BH --> LOCAL
    DE -.->|"polish"| DEF_PF
    DE -.->|"polish"| DEF_LM

    LM_C -->|"Yes (delegate)"| DEF_PF
    LM_C -->|"No"| DEF_LM

    VP --> VP_OK
    VP_OK -->|"Yes"| REP
    VP_OK -->|"No (fallback)"| DEF_LM

    LASSO --> REP
    TRF --> REP
    LBFGS --> REP
    NM --> REP
    SP --> REP
```
