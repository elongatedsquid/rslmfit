# Models, Multi-Output, Global Fits & ODR — Subsystem Map

Covers all 11 built-in model families (`models/*`) plus the three higher-level fitting adapters (`multi_output.rs`, `global.rs`, `odr.rs`).

```mermaid
flowchart TD
    subgraph BUILTIN["Built-In Model Families (src/models/)"]
        M_PEAK["Peak Shapes: gaussian.rs · lorentzian.rs · voigt.rs · bortel.rs"]
        M_SPEC["Spectroscopy: spectroscopy.rs (DoniachSunjic · Fano · PearsonVII · StudentsTPeak · Moffat · CrystalBall)"]
        M_BKG["Baselines & Steps: polynomial.rs (Constant · Linear · Quadratic · Polynomial · Chebyshev) · step.rs"]
        M_PHYS["Physics, Kinetics & Periodic: physics.rs · kinetics.rs (Hill · MichaelisMenten · StretchedExp · Planck · FermiDirac · BoseEinstein) · periodic.rs"]
        M_SPL["Splines: spline.rs (B-Spline / P-Spline basis)"]
    end

    subgraph CORE_M["Core Composition"]
        COMP["component.rs (Component · AnalyticKernel · DualComponent)"]
        MODEL["expr.rs (Model) -> tape.rs (CompiledModel + EvalScratch)"]
    end

    subgraph ADAPT["High-Level Fitting Adapters"]
        MO["multi_output.rs: MultiOutputModel (const D) · ComplexModel (D=2) · ChannelPoint · stack_sigmas/weights · channel_residuals/r_squared"]
        GL["global.rs: GlobalFit · GlobalDataset (shared + local params · Schur complement · local SEs · Objective/Prior/GLS) -> GlobalFitReport"]
        ODR["odr.rs: OdrBuilder · OdrMethod (ExactOdr 2x2 cov_xy + Priors · EffectiveVariance) -> OdrReport"]
    end

    subgraph SOLVE["Solver Infrastructure"]
        FBLD["solver.rs (FitBuilder · FitProblem)"]
        TRLM["solvers/trust_region_lm.rs (TrustRegionLm)"]
        COM["solvers/common.rs (assemble_normal_equations · eval_scalar_cost)"]
    end

    M_PEAK --> COMP
    M_SPEC --> COMP
    M_BKG --> COMP
    M_PHYS --> COMP
    M_SPL --> COMP
    COMP --> MODEL

    MODEL --> MO --> FBLD
    MODEL --> GL --> COM
    MODEL --> ODR --> TRLM
    ODR --> COM
```
