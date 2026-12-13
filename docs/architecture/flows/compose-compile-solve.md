# End-to-End Flow: Compose → Compile → Solve → Report

Traces the core zero-allocation `rslmfit` fitting pipeline from algebraic model composition through bytecode tape compilation, iterative optimization, and SVD covariance reporting.

```mermaid
sequenceDiagram
    participant USER as Caller
    participant MOD as Model (expr.rs)
    participant PARAMS as Parameters (params.rs)
    participant TAPE as CompiledModel + EvalScratch (tape.rs)
    participant BLD as FitBuilder (solver.rs)
    participant SLV as Solver (e.g. TrustRegionLm)
    participant COM as solvers/common.rs

    Note over USER,COM: 1. Compose & Parameterize
    USER->>MOD: Combine built-in or custom Components (+ - * / sum)
    USER->>PARAMS: model.make_params() · set values, bounds, vary, Tie constraints
    USER->>BLD: model.fit(&params, &x, &y).weights(...).loss(...).priors(...).solver(...)

    Note over USER,COM: 2. Compile Bytecode Tape & Validate
    BLD->>PARAMS: Compile ParamMapping (topological CompiledTie order + BoundTransform)
    BLD->>TAPE: Model::compile(&params) -> flat CompiledLeaves + TapeOps (Send + Sync)
    BLD->>TAPE: Allocate single reusable EvalScratch slab
    BLD->>BLD: Validate x/y/priors + Weights::resolve_whitening (Diag or GLS Cholesky)

    Note over USER,COM: 3. Hot-Loop Zero-Allocation Optimization
    BLD->>SLV: solver.solve(&compiled, &problem, &mut scratch)
    loop Until step / gradient / cost converged or max_iter
        SLV->>TAPE: eval_value / eval_jacobian (Dual) / eval_jet2 (Jet2) into EvalScratch
        SLV->>COM: eval_problem_cost[_and_grad] + assemble_problem_weighted_system (+ Priors)
        SLV->>SLV: Compute trust-region / Fisher / L-BFGS trial step in phi or theta
    end

    Note over USER,COM: 4. Equilibrated SVD Covariance & Report Assembly
    SLV->>COM: build_report(&compiled, &problem, phi, termination)
    COM->>COM: Equilibrated thin SVD of weighted J -> cov_phi -> covariance = M * cov_phi * M^T
    COM->>COM: Delta-method DerivedValues + chi2 / AIC / AICc / BIC / R2 / Kaastra GOF
    COM-->>USER: FitReport
```
