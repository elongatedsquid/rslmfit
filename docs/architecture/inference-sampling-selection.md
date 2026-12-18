# Inference, Sampling & Model Selection — Subsystem Map

Covers `report.rs`, `confidence.rs`, `bootstrap.rs`, `mcmc.rs`, and `model_selection.rs`: everything computed from a converged `FitReport`.

```mermaid
flowchart TD
    subgraph REPORT["Fit Report & Diagnostics (report.rs)"]
        REP["FitReport (compiled · phi · cov_phi · params · covariance · effective_dof · cost_history · derived · GOF · TerminationReason)"]
        STATS["FitSummary · DerivedValue · SandwichKind (HC0-HC3) · FTestResult · LrtResult · KaastraGof · FitDiagnostics"]
        BANDS["prediction / confidence bands (with_sigma) · sandwich_covariance_hc · f_test · likelihood_ratio_test · kaastra_gof"]
    end

    subgraph CONF["Profile Likelihood & Contours (confidence.rs)"]
        PI["profile_confidence_interval (ProfileOptions -> ProfileInterval)"]
        C2D["covariance_contour (ConfidenceContour2D ellipse) · profile_contour_grid (ProfileContourGrid2D · rayon)"]
    end

    subgraph BOOT["Bootstrap Resampling (bootstrap.rs)"]
        BM["BootstrapMethod (Pairs · Residual · Wild · ParametricNormal · ParametricPoisson)"]
        BR["FitReport::bootstrap (BootstrapConfig -> BootstrapResult · percentile + BCa intervals · rayon parallel)"]
    end

    subgraph MCMC_SUB["Bayesian MCMC Sampling (mcmc.rs)"]
        ES["EnsembleSampler (McmcConfig · marginalize_sigma · Goodman-Weare stretch moves · rayon parallel)"]
        CH["McmcChain (eval_derived · split R-hat / ESS) · McmcParamSummary"]
    end

    subgraph MSEL["Model Selection & Cross-Validation (model_selection.rs)"]
        CMP["compare_models (AIC / AICc / BIC weights -> ModelComparison)"]
        CV["cross_validate (CvConfig · CvStrategy KFold / LeaveOneOut -> CvReport · subset_weights · rayon)"]
    end

    REP --> STATS
    REP --> BANDS

    REP --> PI
    REP --> C2D
    PI -->|"fix target + refit nuisance via FitBuilder (LM / PoissonFisher)"| FBLD["solver.rs (FitBuilder)"]
    C2D -->|"grid refits"| FBLD

    REP --> BR
    BM --> BR
    BR -->|"warm-start compiled.with_initial_phi + subset_weights"| SLV["Solver::solve"]
    MSEL -->|"subset_weights"| BR

    REP --> ES --> CH
    ES -->|"log-posterior"| COM["solvers/common.rs + prior.rs + ParamMapping"]

    REP --> CMP
    CV -->|"compile once + fold solves"| SLV
```
