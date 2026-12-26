# Parameters, Ties, Constraints & Priors — Subsystem Map

Covers `params.rs`, `prior.rs`, `constraints.rs`, and `error.rs`: how physical parameters, box bounds, topological tie graphs, Bayesian/regularization priors, and inequality/equality constraints compile into latent unconstrained coordinates (`phi`).

```mermaid
flowchart TD
    subgraph PARAMS["Parameterization & Ties (params.rs)"]
        PID["ParamKey · ParamId · DerivedId"]
        PARAM["Parameter (initial value · bounds · vary · role)"]
        TIE["Tie (alias · linear · NonlinearTie via ScalarTieKernel · named, slice & runtime-capture tie_expr!)"]
        PSET["Parameters (registry of free · fixed · tied params)"]
        MAP["ParamMapping (topological CompiledTie order · BoundTransform · latent phi ↔ physical theta · Jacobian M · log_jacobian_det_and_grad · is_free_active_bound_kkt · free_bound_curvature_ratio · clip_step_to_boundary)"]
    end

    subgraph PRIORS["Priors & Regularization (prior.rs)"]
        PR["Prior (serializable Gaussian · HalfNormal · LogNormal · StudentT · Laplace · Uniform · SmoothnessL2 · SmoothnessGrid2D + GridAxis · Custom / prior_expr!)"]
        PREVAL["Prior::validate · eval_priors_cost · add_priors_cost_and_grad · add_priors_normal_equations (IRLS) · add_priors_covariance_hessian"]
    end

    subgraph CONST["Constrained Optimization (constraints.rs)"]
        CENUM["Constraint (Leq / Eq NonlinearTie · named, slice & runtime-capture constraint_expr!)"]
        KERN["LinearConstraintKernel · non-negative AlPenaltyKernel (implement ScalarTieKernel)"]
        AL["AugmentedLagrangian (add_constraint · outer multiplier/penalty updates · active q_rank DOF & constrained covariance)"]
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
