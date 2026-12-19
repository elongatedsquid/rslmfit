# Autodiff, Special Math, ODEs, Operators & Bytecode Tape — Subsystem Map

Covers `special.rs`, `autodiff.rs`, `component.rs`, `ode.rs`, `expr.rs`, and `tape.rs`: how algebraic model trees, ODE sensitivity integrators, and integral/warping operators compile into a `Send + Sync` flat bytecode tape paired with a zero-allocation `EvalScratch` slab.

```mermaid
flowchart TD
    subgraph MATH["Special Math & Forward Autodiff"]
        SP["special.rs (erf · erfc · erfcx · erf_deriv · erfcx_deriv · erfcx_deriv2 · faddeeva_w)"]
        SC["autodiff.rs :: Scalar trait (f64 · Dual · Jet2 · IEEE-754 min/max/clamp · ln_gamma · digamma · atan2 · hypot · mixed f64 ops)"]
        DUAL["Dual (1st-order forward AD for exact Jacobians)"]
        JET2["Jet2 (2nd-order directional jet for geodesic acceleration)"]
    end

    subgraph COMP["Component Traits, ODEs & Adapters (component.rs · ode.rs)"]
        SPEC["ParamSpec · DerivedSpec · BoundDerivedSpec · ParamLinearity (Linear vs Nonlinear for VarPro)"]
        CT["Component trait (eval_f64 · eval_dual · eval_jet2 · eval_x_deriv_into · param_specs · bound_derived_specs)"]
        AK["AnalyticKernel trait + DualComponent adapter (auto-generates Dual & Jet2)"]
        FD["FdComponent + FdMode (Forward / Central / Ridders FD) + PCHIP FixedCurve::from_xy (Extrapolation)"]
        ODE["ode.rs :: OdeSystem + OdeComponent / ode_component! (OdeMethod Dopri5 & L-stable StiffTrBdf2 · Dual & Jet2 sensitivities)"]
        MD["MapDomain (domain coordinate adapter X -> U)"]
    end

    subgraph DAG["Algebraic Expression DAG (expr.rs)"]
        NODE["ExprNode (Leaf Component · Neg · BinaryOp + - * / · Convolve1D quadrature & radix-2 FFT · BinIntegrate1D Gauss-Legendre · WarpX)"]
        MODEL["Model (operators + - * / f64 ops · convolve / convolve_grid · integrate_bins · warp_x · sum · memoized collect_leaves · compile · fit)"]
    end

    subgraph TAPE["Compiled Bytecode Tape (tape.rs)"]
        LEAF["CompiledLeaf (bound component + deduplicated parameter slot indices)"]
        OP["TapeOp (flat post-order bytecode + Copy for Arc::as_ptr DAG CSE)"]
        CMOD["CompiledModel (Send + Sync · ParamMapping · CompiledLeaves · TapeOps · are_local_params_jointly_linear · zero-alloc eval)"]
        SCR["EvalScratch (reusable per-thread heap slab: value · derivative · leaf buffers)"]
    end

    SP --> SC
    SC --- DUAL
    SC --- JET2

    SPEC --> CT
    AK --> CT
    DUAL --> AK
    JET2 --> AK
    FD --> CT
    ODE --> CT
    DUAL --> ODE
    JET2 --> ODE
    MD --> CT

    CT --> NODE --> MODEL
    MODEL -->|"Model::compile(&Parameters)"| CMOD
    CMOD --> LEAF
    CMOD --> OP
    CMOD <--> SCR
```
