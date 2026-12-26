# End-to-End Flow: Solver Dispatch, Auto-Smoothing, Meta-Solvers & Constraints

Shows how `FitBuilder` selects default backends, how `FitBuilder::fit_auto_smooth` optimizes smoothing hyperparameters in an outer loop, how `VarPro` decides between projection and fallback, and how global/meta-solvers (`AugmentedLagrangian`, `MultiStart`, `BasinHopping`, `DifferentialEvolution`, `CmaEs`, `DualAnnealing`, `BayesOpt`) coordinate with local solvers (`TrustRegionLm`, `Trf`, `Dogbox`, `CubicRegularization`, `DfoLs`, `Sqp`, `PoissonFisher`, `NnlsLasso`, `Lbfgs`/`LbfgsB`, `NelderMead`, `SparseLm`).

```mermaid
flowchart TD
    START["FitBuilder::run() or fit_auto_smooth(AutoSmoothConfig)"]
    SMOOTH{"fit_auto_smooth?"}
    SM_LOOP["Outer Fellner-Schall REML / Nelder-Mead GCV or AICc loop (reusing CompiledModel/EvalScratch + Cholesky log-det)"]
    EXP{"Explicit solver set?"}
    OBJ_CHK{"Objective == PoissonCash or PoissonWStat?"}

    DEF_PF["Default: PoissonFisher (Cash / Schur-profiled W-stat Fisher scoring)"]
    DEF_LM["Default: TrustRegionLm (Nielsen damping + Jet2 accel + optional Broyden)"]

    subgraph META["Outer Meta-Solvers, Global Optimizers & Constraint Wrappers"]
        AL["AugmentedLagrangian: adapts Constraint Leq/Eq -> Prior::Custom -> inner S::solve -> update multipliers, rho & active q_rank covar"]
        MS["MultiStart: Sobol / LatinHypercube points -> rayon parallel inner S::solve -> best FitReport"]
        BH["BasinHopping: random perturbation -> inner S::solve -> Metropolis accept/reject"]
        DE["DifferentialEvolution: DE/current-to-best/1/bin (rayon pop eval) -> optional polish (PoissonFisher or TrustRegionLm)"]
        CMA["CmaEs: rank-1 + rank-mu covariance adaptation & CSA (rayon pop eval) -> optional polish (PoissonFisher or TrustRegionLm)"]
        DA["DualAnnealing: Tsallis-Stariolo GSA + re-annealing -> periodic & final polish (PoissonFisher or TrustRegionLm)"]
        BO["BayesOpt: Halton design + Matern-5/2 GP surrogate (EI / LCB) -> multi-basin polish (PoissonFisher or TrustRegionLm)"]
    end

    subgraph LOCAL["Inner / Direct Local, Derivative-Free & Constrained Solvers"]
        LM_C{"TrustRegionLm: PoissonCash/WStat & no priors?"}
        VP["VarPro: split Linear vs Nonlinear params -> Golub-Pereyra/Kaufman SVD + O'Leary-Rust BVLS covar"]
        VP_OK{"Jointly linear local params, Linear loss, LeastSquares (OLS/WLS/GLS), quadratic priors & non-empty split?"}
        LASSO["NnlsLasso (FISTA + adaptive restart + active-set Gauss-Newton · exact L1/NNLS zeros)"]
        TRF["Trf (Coleman-Li physical theta bounds · explicit MoreSorensen SVD/sym trust-region radius · Jet2 boundary geodesic accel · TrustRegionScale · all MAP priors)"]
        DOG["Dogbox (Voglis-Lagaris rectangular L_inf dogleg in physical theta · Cholesky-first GN + SVD fallback)"]
        ARC["CubicRegularization (Cartis-Gould-Toint ARC · indefinite hard-case saddle escape · optional NL2SOL)"]
        SQP["Sqp (Powell-damped BFGS Lagrangian · active-set SVD KKT · l1 merit + SOC · active q_rank covar)"]
        LBFGS["Lbfgs (phi) / LbfgsB (projected active-set theta)"]
        NM["NelderMead (derivative-free simplex in phi)"]
        DFO["DfoLs (Cartis-Roberts derivative-free poised interpolation + MoreSorensen GN · 0 Jacobians in opt)"]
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
    CMA -.->|"polish"| DEF_PF
    CMA -.->|"polish"| DEF_LM
    DA -.->|"polish"| DEF_PF
    DA -.->|"polish"| DEF_LM
    BO -.->|"polish"| DEF_PF
    BO -.->|"polish"| DEF_LM

    LM_C -->|"Yes (delegate)"| DEF_PF
    LM_C -->|"No"| DEF_LM

    VP --> VP_OK
    VP_OK -->|"Yes"| REP
    VP_OK -->|"No (fallback)"| DEF_LM

    LASSO --> REP
    TRF --> REP
    DOG --> REP
    ARC --> REP
    SQP --> REP
    LBFGS --> REP
    NM --> REP
    DFO --> REP
    SP --> REP
```
