# Inference, Profile Likelihood, MCMC/NUTS & Model Selection — Subsystem Map

Covers `report.rs`, `confidence.rs`, `bootstrap.rs`, `mcmc.rs`, `nuts.rs`, and `model_selection.rs`: everything computed from a converged `FitReport`.

```mermaid
flowchart TD
    subgraph REPORT["Fit Report & Diagnostics (report.rs)"]
        REP["FitReport (compiled · phi · cov_phi · params · covariance · covariance_mode · penalized effective_dof · at_boundary · cost_history · derived · GOF)"]
        STATS["FitSummary · DerivedValue · penalized SandwichKind (HC0-HC3) · FTestResult · LrtResult · Bonamente KaastraGof · FitDiagnostics"]
        BANDS["prediction / confidence bands · sandwich_covariance_hc · f_test · likelihood_ratio_test · kaastra_gof & kaastra_gof_weighted"]
    end

    subgraph CONF["Profile Likelihood & Contours (confidence.rs)"]
        PI["profile_confidence_interval (ProfileOptions::confidence · Venzon-Moolgavkar tangent predictor + sqrt-dS secant -> ProfileInterval)"]
        PDI["profile_derived_interval & profile_derived_spec_interval (Chen-Jennrich AL equality profiling over Tie & DerivedId)"]
        C2D["covariance_contour (ConfidenceContour2D ellipse) · profile_contour_grid (ProfileContourGrid2D · rayon)"]
    end

    subgraph BOOT["Bootstrap Resampling (bootstrap.rs)"]
        BM["BootstrapMethod (Pairs · Residual · Wild · ParametricNormal · Cash & joint WStat ParametricPoisson)"]
        BR["FitReport::bootstrap (BootstrapConfig + ProgressCallback -> BootstrapResult · percentile + BCa intervals · rayon)"]
    end

    subgraph MCMC_SUB["Bayesian MCMC & NUTS HMC Sampling (mcmc.rs · nuts.rs)"]
        ES["EnsembleSampler (McmcConfig · ProgressCallback · sample_report · marginalize_sigma · Goodman-Weare stretch · rayon)"]
        NUTS["NutsSampler (NutsConfig · ProgressCallback · Hoffman-Gelman dual averaging · Betancourt multinomial · dense cov_phi Cholesky)"]
        CH["McmcChain (eval_derived · split R-hat / ESS · stopped_early) · McmcParamSummary"]
    end

    subgraph MSEL["Model Selection & Cross-Validation (model_selection.rs)"]
        CMP["compare_models (AIC / AICc / BIC weights -> ModelComparison)"]
        CV["cross_validate (CvConfig · KFold / LeaveOneOut -> CvReport with rmse · weighted_rmse · mean_deviance · rayon)"]
    end

    REP --> STATS
    REP --> BANDS

    REP --> PI
    REP --> PDI
    REP --> C2D
    PI -->|"fix target + refit nuisance via FitBuilder"| FBLD["solver.rs (FitBuilder)"]
    PDI -->|"AL equality-constrained refits"| FBLD
    C2D -->|"grid refits"| FBLD

    REP --> BR
    BM --> BR
    BR -->|"warm-start compiled.with_initial_phi + subset_weights"| SLV["Solver::solve"]
    MSEL -->|"subset_weights"| BR

    REP --> ES --> CH
    REP --> NUTS --> CH
    ES -->|"log-posterior"| COM["solvers/common.rs + prior.rs + ParamMapping"]
    NUTS -->|"log-posterior & exact grad"| COM

    REP --> CMP
    CV -->|"compile once + fold solves"| SLV
```
