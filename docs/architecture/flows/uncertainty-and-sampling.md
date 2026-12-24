# End-to-End Flow: Uncertainty, Profile Likelihood, Bootstrap, MCMC/NUTS & Cross-Validation

Traces all post-fit statistical inference and model-selection workflows built on top of a converged `FitReport`.

```mermaid
sequenceDiagram
    participant USER as Caller
    participant REP as FitReport (report.rs)
    participant CONF as confidence.rs
    participant BOOT as bootstrap.rs
    participant MCMC as mcmc.rs / nuts.rs
    participant MSEL as model_selection.rs
    participant SLV as Solver / FitBuilder (rayon)

    Note over USER,SLV: 1. Analytic Uncertainty & Diagnostics (instant)
    USER->>REP: covariance / sandwich_covariance / eval_derived / prediction_band / f_test / lrt / kaastra_gof[_weighted]
    REP-->>USER: DerivedValue · FTestResult · LrtResult · Bonamente KaastraGof · penalized FitDiagnostics

    Note over USER,SLV: 2. Venzon-Moolgavkar 1D/2D & Chen-Jennrich Derived Profile Likelihood
    USER->>CONF: profile_confidence_interval(...) / profile_derived_interval(Tie, ...) / profile_contour_grid(...)
    loop Tangent predictor continuation + sqrt-dS secant (or AL equality constraint / 2D rayon grid)
        CONF->>SLV: Refit nuisance params via FitBuilder (inheriting loss, priors & scale_covar)
        SLV-->>CONF: Profiled delta-chi2 / delta-deviance
    end
    CONF-->>USER: ProfileInterval / ProfileContourGrid2D

    Note over USER,SLV: 3. Parallel Bootstrap Resampling (+ BCa)
    USER->>BOOT: report.bootstrap(BootstrapConfig, solver)
    loop B replicates in parallel via rayon
        BOOT->>BOOT: Resample via Pairs / Residual / Wild / ParametricNormal / Cash or joint W-stat ParametricPoisson
        BOOT->>SLV: Warm-start compiled.with_initial_phi(&report.phi) -> solver.solve(...)
    end
    BOOT-->>USER: BootstrapResult (distributions · percentile & BCa CIs · BootstrapParamSummary)

    Note over USER,SLV: 4. Bayesian Goodman-Weare Ensemble MCMC & Dynamic NUTS HMC
    USER->>MCMC: EnsembleSampler::sample_report(&report, &x, &y, &weights) or NutsSampler::sample_report(&report, &x, &y, &weights)
    MCMC->>MCMC: Initialize walkers or dense Cholesky mass matrix from report.phi + cov_phi
    loop Goodman-Weare red-black stretch moves OR NUTS dual-averaging + Betancourt multinomial leapfrog trees
        MCMC->>MCMC: Evaluate exact log-posterior (+ exact gradient & log_jacobian_det_and_grad for NUTS)
    end
    MCMC-->>USER: McmcChain (burn-in · thinning · split R-hat / ESS · eval_derived) + NutsDiagnostics

    Note over USER,SLV: 5. Model Comparison & Deviance-Aware Cross-Validation
    USER->>MSEL: compare_models(&reports) / cross_validate(&model, &params, &x, &y, CvConfig, solver)
    MSEL->>SLV: Compile once · solve KFold or LeaveOneOut folds in parallel via rayon (verifying fold convergence)
    MSEL-->>USER: ModelComparison (AIC/AICc/BIC weights) · CvReport (rmse · mae · mean_deviance)
```
