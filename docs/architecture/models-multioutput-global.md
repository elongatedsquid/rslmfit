# Models, Multi-Output, Global Fits & ODR — Subsystem Map

Covers all 9 built-in model families (`models/*`) plus the three higher-level fitting adapters (`multi_output.rs`, `global.rs`, `odr.rs`).

```mermaid
flowchart TD
    subgraph BUILTIN["Built-In Model Families (src/models/)"]
        M_PEAK["Peak Shapes: gaussian.rs · lorentzian.rs · voigt.rs · bortel.rs"]
        M_BKG["Baselines & Steps: polynomial.rs (Constant · Linear · Quadratic · Polynomial) · step.rs"]
        M_PHYS["Physics & Periodic: physics.rs · periodic.rs"]
        M_SPL["Splines: spline.rs (B-Spline / P-Spline basis)"]
    end

    subgraph CORE_M["Core Composition"]
        COMP["component.rs (Component · AnalyticKernel · DualComponent)"]
        MODEL["expr.rs (Model) -> tape.rs (CompiledModel + EvalScratch)"]
    end

    subgraph ADAPT["High-Level Fitting Adapters"]
        MO["multi_output.rs: MultiOutputModel (const D) · ComplexModel (D=2) · ChannelPoint · internal ChannelLeaf -> FitBuilder"]
        GL["global.rs: GlobalFit · GlobalDataset (shared global_params + per-dataset local_params) -> GlobalFitReport"]
        ODR["odr.rs: OdrBuilder · OdrMethod (ExactOdr · EffectiveVariance) -> OdrReport"]
    end

    subgraph SOLVE["Solver Infrastructure"]
        FBLD["solver.rs (FitBuilder · FitProblem)"]
        TRLM["solvers/trust_region_lm.rs (TrustRegionLm)"]
        COM["solvers/common.rs (assemble_normal_equations · eval_scalar_cost)"]
    end

    M_PEAK --> COMP
    M_BKG --> COMP
    M_PHYS --> COMP
    M_SPL --> COMP
    COMP --> MODEL

    MODEL --> MO --> FBLD
    MODEL --> GL --> COM
    MODEL --> ODR --> TRLM
    ODR --> COM
```
