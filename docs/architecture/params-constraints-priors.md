# Parameters, Ties, Constraints & Priors — Subsystem Map

Covers `params.rs`, `prior.rs`, `constraints.rs`, and `error.rs`: how physical parameters, box bounds, topological tie graphs, Bayesian/regularization priors, and inequality/equality constraints compile into latent unconstrained coordinates (`phi`).

```mermaid
flowchart TD
    subgraph PARAMS["Parameterization & Ties (params.rs)"]
        PID["ParamKey · ParamId · DerivedId"]
        PARAM["Parameter (initial value · bounds · vary · role)"]
        TIE["Tie (alias · linear · NonlinearTie via ScalarTieKernel)"]
        PSET["Parameters (registry of free · fixed · tied params)"]
        MAP["ParamMapping (topological CompiledTie order · BoundTransform · latent phi <-> physical theta · Jacobian M & log_jacobian_det)"]
    end

    subgraph PRIORS["Priors & Regularization (prior.rs)"]
        PR["Prior (Gaussian · SmoothnessL2 · log_normal · half_normal · student_t · laplace · uniform · Custom / prior_expr!)"]
        PREVAL["eval_priors_cost · add_priors_cost_and_grad · add_priors_normal_equations · append_quadratic_prior_rows"]
    end

    subgraph CONST["Constrained Optimization (constraints.rs)"]
        CENUM["Constraint (Leq / Eq NonlinearTie · constraint_expr!)"]
        KERN["LinearConstraintKernel · AlPenaltyKernel (implement ScalarTieKernel)"]
        AL["AugmentedLagrangian (add_constraint · outer multiplier/penalty updates · constrained covariance)"]
    end

    subgraph ERR["Errors & AD"]
        FERR["error.rs (FitError · Result)"]
        AD["autodiff.rs (Dual · Jet2)"]
    end

    PID --> PARAM --> PSET
    TIE --> PSET
    PSET -->|"compile()"| MAP
    AD --> MAP
    PSET -.->|"validation"| FERR

    PR --> PREVAL
    MAP --> PREVAL
    AD --> PREVAL

    CENUM --> KERN
    KERN -->|"adapts into Prior::Custom"| PR
    AL -->|"delegates inner solves to S: Solver"| PREVAL
```
