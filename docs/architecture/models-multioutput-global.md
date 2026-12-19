# Models, Baselines, ODEs, Multi-Output, Global Fits & ODR — Subsystem Map

Covers all 11 built-in model families (`models/*`), spectroscopic baseline estimators (`baseline.rs`), dynamical ODE components (`ode.rs`), and the three higher-level fitting adapters (`multi_output.rs`, `global.rs`, `odr.rs`).

```mermaid
flowchart TD
    subgraph BUILTIN["Built-In Model Families, Baselines & ODEs"]
        M_PEAK["Peak Shapes: gaussian.rs (Gaussian · SplitGaussian · erfc-stabilized SkewedGaussian · Gaussian2D) · lorentzian.rs · voigt.rs · bortel.rs"]
        M_SPEC["Spectroscopy: spectroscopy.rs (DoniachSunjic · Fano · PearsonVII · StudentsTPeak · Moffat · CrystalBall · Phillips-Marlow Hypermet)"]
        M_BKG["Baselines & Steps: polynomial.rs · step.rs · baseline.rs (Ryan-Morhac snip · Baek arpls pentadiagonal Whittaker)"]
        M_PHYS["Physics, Kinetics & Periodic: physics.rs · kinetics.rs · periodic.rs · ode.rs (OdeComponent 1D & multi-compartment ChannelPoint)"]
        M_SPL["Splines: spline.rs (Cox-de Boor BSpline · BoundaryMode Zero/Clamp · guess_baseline · P-Spline basis)"]
    end

    subgraph CORE_M["Core Composition"]
        COMP["component.rs (Component · AnalyticKernel · DualComponent · PCHIP FixedCurve)"]
        MODEL["expr.rs (Model + convolve_grid + integrate_bins + warp_x) -> tape.rs (CompiledModel + EvalScratch)"]
    end

    subgraph ADAPT["High-Level Fitting Adapters"]
        MO["multi_output.rs: MultiOutputModel (const D) · ComplexModel (D=2) · ChannelPoint · stack_sigmas/weights · channel_residuals/r_squared"]
        GL["global.rs: GlobalFit · GlobalDataset (shared + local params · local_priors · Schur complement · penalized effective_dof · callbacks/history) -> GlobalFitReport"]
        ODR["odr.rs: OdrBuilder · OdrMethod (ExactOdr 2x2 cov_xy + exact eval_x_deriv + 2D Mahalanobis robust cov + Priors · EffectiveVariance) -> OdrReport"]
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
