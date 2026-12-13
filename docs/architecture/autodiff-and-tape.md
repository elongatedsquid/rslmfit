# Autodiff, Special Math, Components & Bytecode Tape — Subsystem Map

Covers `special.rs`, `autodiff.rs`, `component.rs`, `expr.rs`, and `tape.rs`: how algebraic model trees compile into a `Send + Sync` flat bytecode tape paired with a zero-allocation `EvalScratch` slab.

```mermaid
flowchart TD
    subgraph MATH["Special Math & Forward Autodiff"]
        SP["special.rs (erf · erfc · erfcx · erf_deriv · erfcx_deriv · erfcx_deriv2 · faddeeva_w)"]
        SC["autodiff.rs :: Scalar trait (f64 · Dual · Jet2)"]
        DUAL["Dual (1st-order forward AD for exact Jacobians)"]
        JET2["Jet2 (2nd-order directional jet for geodesic acceleration)"]
    end

    subgraph COMP["Component Traits & Adapters (component.rs)"]
        SPEC["ParamSpec · DerivedSpec · ParamLinearity (Linear vs Nonlinear for VarPro)"]
        CT["Component trait (eval_f64 · eval_dual · eval_jet2 · param_specs · derived_specs)"]
        AK["AnalyticKernel trait + DualComponent adapter (auto-generates Dual & Jet2)"]
        FD["FdComponent + FdMode (finite-difference wrapper for black-box f64 functions)"]
        MD["MapDomain (domain coordinate adapter X -> U)"]
    end

    subgraph DAG["Algebraic Expression DAG (expr.rs)"]
        NODE["ExprNode (Leaf Component · Neg · BinaryOp + - * /)"]
        MODEL["Model (operator overloading + - * / += Iterator::sum · make_params · compile · fit)"]
    end

    subgraph TAPE["Compiled Bytecode Tape (tape.rs)"]
        LEAF["CompiledLeaf (bound component + parameter slot indices)"]
        OP["TapeOp (flat post-order bytecode instructions)"]
        CMOD["CompiledModel (Send + Sync · ParamMapping · CompiledLeaves · TapeOps · zero-alloc eval_value / eval_jacobian / eval_jet2)"]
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
    MD --> CT

    CT --> NODE --> MODEL
    MODEL -- "Model::compile(&Parameters)" --> CMOD
    CMOD --> LEAF
    CMOD --> OP
    CMOD <--> SCR
```
