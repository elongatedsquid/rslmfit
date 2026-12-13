# End-to-End Flow: Uncertainty, Profile Likelihood, Bootstrap, MCMC & Cross-Validation

Traces all post-fit statistical inference and model-selection workflows built on top of a converged `FitReport`.

```mermaid
sequenceDiagram
    participant USER as Caller
    participant REP as FitReport (report.rs)
    participant CONF as confidence.rs
    participant BOOT as bootstrap.rs
    participant MCMC as EnsembleSampler (mcmc.rs)
    participant MSEL as model_selection.rs
    participant SLV as Solver / FitBuilder (rayon)

    Note over USER,SLV: 1. Analytic Uncertainty & Diagnostics (instant)
    USER->>REP: covariance / correlation / derived() / prediction_band / f_test / lrt / kaastra_gof
    REP-->>USER: DerivedValue · FTestResult · LrtResult · KaastraGof · FitDiagnostics

    Note over USER,SLV: 2. Asymmetric 1D/2D Profile Likelihood
    USER->>CONF: report.profile_confidence_interval(...) / profile_contour_grid(...)
    loop For each scanned target parameter value (2D grid in parallel via rayon)
        CONF->>SLV: Fix target param(s) + refit nuisance params via FitBuilder (PoissonFisher / TrustRegionLm)
        SLV-->>CONF: Profiled delta-chi2 / delta-deviance
    end
    CONF-->>USER: ProfileInterval / ProfileContourGrid2D

    Note over USER,SLV: 3. Parallel Bootstrap Resampling
    USER->>BOOT: report.bootstrap(BootstrapConfig, solver)
    loop B replicates in parallel via rayon
        BOOT->>BOOT: Resample via Pairs / Residual / ParametricNormal / ParametricPoisson + subset_weights
        BOOT->>SLV: Warm-start compiled.with_initial_phi(&report.phi) -> solver.solve(...)
    end
    BOOT-->>USER: BootstrapResult (distributions · percentile CI · BootstrapParamSummary)

    Note over USER,SLV: 4. Bayesian Goodman-Weare Ensemble MCMC
    USER->>MCMC: EnsembleSampler::sample(&report, &problem, &config)
    MCMC->>MCMC: Initialize walkers from report.phi + cov_phi
    loop Steps (red-black walker half-splits in parallel via rayon)
        MCMC->>MCMC: Propose stretch move -> score eval_scalar_cost_gls + eval_priors_cost + log_jacobian_det
        MCMC->>MCMC: Metropolis-Hastings accept/reject
    end
    MCMC-->>USER: McmcChain (burn-in · thinning · R-hat / ESS · McmcParamSummary)

    Note over USER,SLV: 5. Model Comparison & Cross-Validation
    USER->>MSEL: compare_models(&reports) / cross_validate(&model, &params, &x, &y, CvConfig, solver)
    MSEL->>SLV: Compile once · solve KFold or LeaveOneOut folds in parallel via rayon
    MSEL-->>USER: ModelComparison (AIC/AICc/BIC weights) · CvReport
```
