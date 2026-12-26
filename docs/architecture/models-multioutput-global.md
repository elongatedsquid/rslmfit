# Models, Baselines, ODEs/PDEs, 2D Deconvolution, GPs, Global Fits & ODR — Subsystem Map

Covers all 11 built-in model families (`models/*`, including `TensorBSpline2D`), spectroscopic baseline estimators (`baseline.rs`), dynamical ODE & 1D/2D spatial PDE components (`ode.rs`, `pde.rs`), 2D FFT PSF deconvolution (`deconv2d.rs`), non-parametric Gaussian Processes / Kriging (`gp.rs`), and the three higher-level fitting adapters (`multi_output.rs`, `global.rs`, `odr.rs`).

```mermaid
flowchart TD
    subgraph BUILTIN["Built-In Model Families, Baselines, ODEs & Spatial PDEs"]
        M_PEAK["Peak Shapes: gaussian.rs (Gaussian · SplitGaussian · erfc-stabilized SkewedGaussian · Gaussian2D) · lorentzian.rs · voigt.rs · bortel.rs"]
        M_SPEC["Spectroscopy: spectroscopy.rs (DoniachSunjic · Fano · PearsonVII · StudentsTPeak · Moffat · CrystalBall · Phillips-Marlow Hypermet & BilateralHypermet)"]
        M_BKG["Baselines & Steps: polynomial.rs · step.rs · baseline.rs (Ryan-Morhac snip · Baek arpls pentadiagonal Whittaker)"]
        M_PHYS["Physics, Kinetics, Periodic & ODEs/PDEs: physics.rs · kinetics.rs · periodic.rs · ode.rs (OdeComponent) · pde.rs (Pde1DComponent · Pde2DComponent)"]
        M_SPL["Splines: spline.rs (1D Cox-de Boor BSpline + guess_baseline · 2D anisotropic TensorBSpline2D + SmoothnessGrid2D P-Splines)"]
    end

    subgraph CORE_M["Core Composition"]
        COMP["component.rs (Component · AnalyticKernel · DualComponent · PCHIP FixedCurve · FixedGpComponent)"]
        MODEL["expr.rs (Model + 1D/2D convolve_grid + 1D/2D integrate_bins + warp_x) -> tape.rs (CompiledModel + EvalScratch)"]
    end

    subgraph ADAPT["High-Level Fitting, Deconvolution & GP/Kriging Engines"]
        MO["multi_output.rs: MultiOutputModel (const D) · ComplexModel (D=2) · ChannelPoint · stack_sigmas/weights · channel_residuals/r_squared"]
        GL["global.rs: GlobalFit · GlobalDataset (shared + local params · local_priors · Schur complement · penalized effective_dof · callbacks/history) -> GlobalFitReport"]
        ODR["odr.rs: OdrBuilder · OdrMethod (ExactOdr 2x2 cov_xy + exact eval_x_deriv + 2D Mahalanobis robust cov + Priors · EffectiveVariance) -> OdrReport"]
        DEC["deconv2d.rs: richardson_lucy_2d (RL / Dey RL-TV + Biggs-Andrews accel) · fista_deconv_2d (L1 + Huber-TV + restart) · wiener_deconv_2d"]
        GPK["gp.rs: GaussianProcess (GpKernel algebra · Simple/Ordinary/Universal Kriging · Exact & FITC exact O(N M^2) grads + rayon restarts · analytic_loo_cv · fit_semiparametric GLS)"]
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
    MODEL --> DEC
    MODEL --> GPK --> FBLD
    GPK --> COMP
```
