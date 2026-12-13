# End-to-End Flow: Solver Dispatch, Meta-Solvers & Constraints

Shows how `FitBuilder` selects default backends, how `VarPro` decides between projection and fallback, and how meta-solvers (`AugmentedLagrangian`, `MultiStart`, `BasinHopping`, `DifferentialEvolution`) wrap inner local solvers.

```mermaid
flowchart TD
    START["FitBuilder::run()"]
    EXP{"Explicit solver set?"}
    OBJ_CHK{"Objective == PoissonCash?"}

    DEF_PF["Default: PoissonFisher (damped Fisher scoring)"]
    DEF_LM["Default: TrustRegionLm (Nielsen damping + Jet2 geodesic accel)"]

    subgraph META["Outer Meta-Solvers & Constraint Wrappers"]
        AL["AugmentedLagrangian: adapts Constraint Leq/Eq -> Prior::Custom -> inner S::solve loop -> update multipliers & rho"]
        MS["MultiStart: Sobol / LatinHypercube points -> rayon parallel inner S::solve -> best FitReport"]
        BH["BasinHopping: random perturbation -> inner S::solve -> Metropolis accept/reject"]
        DE["DifferentialEvolution: DE/current-to-best/1/bin (rayon pop eval) -> optional polish (PoissonFisher or TrustRegionLm)"]
    end

    subgraph LOCAL["Inner / Direct Local Solvers"]
        LM_C{"TrustRegionLm: PoissonCash & no priors?"}
        VP["VarPro: split Linear vs Nonlinear params -> Golub-Pereyra/Kaufman SVD projection"]
        VP_OK{"Additive, Linear loss, OLS, no GLS/priors & non-empty split?"}
        TRF["Trf (Coleman-Li physical theta bounds)"]
        LBFGS["Lbfgs (phi) / LbfgsB (projected active-set theta)"]
        NM["NelderMead (derivative-free simplex in phi)"]
        SP["SparseLm (CSR SparseJacobian + Jacobi-PCG)"]
    end

    REP["solvers/common::build_report() -> FitReport"]

    START --> EXP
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

    TRF --> REP
    LBFGS --> REP
    NM --> REP
    SP --> REP
```
