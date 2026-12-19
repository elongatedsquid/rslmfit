//! Milestone 2 regression and capability tests:
//! - Penalized continuous `effective_dof`, Hurvich-Simonoff-Tsai `aicc`, and penalized hat-matrix
//!   leverages (`SandwichKind::Hc3` and `diagnostics` Cook's distance) for $p = N - 1$ and $p > N$.
//! - Universal `FitBuilder::{callback, record_history}`, prior-aware `NotEnoughData`, and `Trf`
//!   non-quadratic priors (`Prior::Laplace`, `Prior::StudentT`).
//! - `TrustRegionLm` scale-invariant geodesic acceleration, GLS/prior geodesic acceleration,
//!   and Transtrum-Sethna (2012) Broyden rank-1 Jacobian updates.
//! - `SparseLm` multi-point sparsity analysis (incidental zero amplitude) and `.with_colored_fd(true)`.
//! - `OdrBuilder` `objective_cost` factor-of-2, micro-scale $x \sim 10^{-9}$ `eval_df_dx`, and
//!   2D Mahalanobis robust `Loss` covariance; `GlobalFit::add_dataset_with_priors` and
//!   `Objective::StudentT` Fisher covariance parity; `ProfileOptions`/`BootstrapConfig` inheritance,
//!   invalid count-bootstrap rejection, boundary-hit `Trf` profile/bootstrap/MCMC `sample_report`,
//!   and `cross_validate` `mean_deviance` + non-converged fold rejection.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nalgebra::DMatrix;
use rslmfit::models::{BSpline, Constant, Exponential, Gaussian, Linear};
use rslmfit::solvers::{
    DifferentialEvolution, Lbfgs, LbfgsB, NelderMead, PoissonFisher, SparseLm, Trf,
    TrustRegionLm, VarPro,
};
use rslmfit::{
    BootstrapConfig, BootstrapMethod, CallbackAction, CvConfig, EnsembleSampler, FitError,
    GlobalFit, Loss, McmcConfig, Model, Objective, Parameter, Parameters, Prior, ProfileOptions,
    SandwichKind, TerminationReason, Weights, cross_validate,
};

#[test]
fn penalized_edf_continuity_and_penalized_hc3_and_cooks_distance() {
    let n_data = 24;
    let x: Vec<f64> = (0..n_data)
        .map(|i| (i as f64) / ((n_data - 1) as f64))
        .collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let noise = 0.02 * ((i as f64) * 1.7).sin();
            (std::f64::consts::PI * xi).sin() + noise
        })
        .collect();

    // Compare p = N - 1 (23) vs p = N (24) vs p = N + 4 (28) with strong smoothness penalty:
    // reduced_chisq, uncertainties, HC3 sandwich, and Cook's distance must vary smoothly
    // with zero blow-up across p = N - 1 -> p >= N!
    let mut rchi_vals = Vec::new();
    for &p in &[23_usize, 24, 28] {
        let sp = BSpline::uniform("s_", 0.0, 1.0, p, 3).unwrap();
        let coeff_names: Vec<String> = sp.coeffs().iter().map(|c| c.to_string()).collect();
        let model = Model::from(sp);
        let params = model.make_params().unwrap();
        let rep = model
            .fit(&params, &x, &y)
            .prior(Prior::smoothness_l2(coeff_names, 2, 12.0))
            .run()
            .unwrap();
        assert!(rep.converged());
        assert!(rep.effective_dof > 1.5 && rep.effective_dof < 10.0);
        assert!(rep.aicc.is_some(), "expected penalized Hurvich-Simonoff-Tsai AICc for p={p}");
        let rchi = rep.reduced_chisq.expect("expected penalized reduced_chisq");
        rchi_vals.push(rchi);

        // HC3 sandwich covariance must remain well-scaled (not 1e24x blown up!)
        let cov_hc0 = rep
            .sandwich_covariance_hc(&x, &y, &Weights::Unweighted, Loss::Linear, SandwichKind::Hc0)
            .unwrap();
        let cov_hc3 = rep
            .sandwich_covariance_hc(&x, &y, &Weights::Unweighted, Loss::Linear, SandwichKind::Hc3)
            .unwrap();
        let ratio = cov_hc3[(5, 5)] / cov_hc0[(5, 5)].max(1e-30);
        assert!(
            (1.0..20.0).contains(&ratio),
            "expected well-calibrated penalized HC3/HC0 ratio for p={p}, got {ratio:e}"
        );

        // Diagnostics leverages must sum to ~EDF and Cook's distance must stay O(1) (not 1e30!)
        let diag = rep.diagnostics(&x, &y, &Weights::Unweighted).unwrap();
        let lev_sum: f64 = diag.leverage.iter().sum();
        assert!(
            (lev_sum - rep.effective_dof).abs() < 1e-6,
            "sum(h_ii)={lev_sum} should equal effective_dof={}",
            rep.effective_dof
        );
        assert!(
            diag.cooks_distance.iter().all(|&d| d.is_finite() && d < 5.0),
            "Cook's distance blew up for p={p}: {:?}",
            diag.cooks_distance
        );
    }
    // Check continuity between p = N - 1 (23) and p = N (24)
    let rel_jump = (rchi_vals[0] - rchi_vals[1]).abs() / rchi_vals[1];
    assert!(
        rel_jump < 0.15,
        "expected smooth reduced_chisq across p=N-1 -> p=N, got {:?}",
        rchi_vals
    );
}

#[test]
fn universal_callbacks_cost_history_and_prior_aware_trf() {
    let x: Vec<f64> = (0..30).map(|i| (i as f64) * 0.2).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 4.0f64.mul_add((-0.4 * xi).exp(), 1.0))
        .collect();

    let exp_m = Exponential::new("e_");
    let cst = Constant::new("c_");
    let model = exp_m.clone() + cst.clone();
    let mut params = model.make_params().unwrap();
    params.set(exp_m.amplitude(), 2.0).unwrap().min(0.0).unwrap();
    params.set(exp_m.decay(), 1.2).unwrap().bounds(0.05, 5.0).unwrap();
    params.set(cst.c0(), 0.2).unwrap();

    // Verify universal record_history + early-stop callback across diverse solvers
    let test_early_stop = |make_fit: &dyn Fn() -> rslmfit::FitReport<f64>, label: &str| {
        let rep = make_fit();
        assert_eq!(
            rep.termination,
            TerminationReason::UserStopped,
            "{label} did not honor universal callback stop"
        );
        assert!(
            !rep.cost_history.is_empty(),
            "{label} did not populate cost_history"
        );
    };

    test_early_stop(
        &|| {
            let hits = Arc::new(AtomicUsize::new(0));
            let h2 = Arc::clone(&hits);
            model
                .fit(&params, &x, &y)
                .record_history(true)
                .callback(move |_| {
                    if h2.fetch_add(1, Ordering::SeqCst) >= 1 {
                        CallbackAction::Stop
                    } else {
                        CallbackAction::Continue
                    }
                })
                .solver(Trf::default())
                .run()
                .unwrap()
        },
        "Trf",
    );

    test_early_stop(
        &|| {
            model
                .fit(&params, &x, &y)
                .record_history(true)
                .callback(|info| {
                    if info.iter >= 1 {
                        CallbackAction::Stop
                    } else {
                        CallbackAction::Continue
                    }
                })
                .solver(VarPro::default())
                .run()
                .unwrap()
        },
        "VarPro",
    );

    test_early_stop(
        &|| {
            model
                .fit(&params, &x, &y)
                .record_history(true)
                .callback(|_| CallbackAction::Stop)
                .solver(Lbfgs::default())
                .run()
                .unwrap()
        },
        "Lbfgs",
    );

    test_early_stop(
        &|| {
            model
                .fit(&params, &x, &y)
                .record_history(true)
                .callback(|_| CallbackAction::Stop)
                .solver(LbfgsB::default())
                .run()
                .unwrap()
        },
        "LbfgsB",
    );

    test_early_stop(
        &|| {
            model
                .fit(&params, &x, &y)
                .record_history(true)
                .callback(|_| CallbackAction::Stop)
                .solver(NelderMead::default())
                .run()
                .unwrap()
        },
        "NelderMead",
    );

    test_early_stop(
        &|| {
            model
                .fit(&params, &x, &y)
                .record_history(true)
                .callback(|_| CallbackAction::Stop)
                .solver(SparseLm::default())
                .run()
                .unwrap()
        },
        "SparseLm",
    );

    test_early_stop(
        &|| {
            model
                .fit(&params, &x, &y)
                .record_history(true)
                .callback(|_| CallbackAction::Stop)
                .solver(DifferentialEvolution::default().with_max_generations(10))
                .run()
                .unwrap()
        },
        "DifferentialEvolution",
    );

    let y_pois: Vec<f64> = y.iter().map(|&v| (10.0 * v).round()).collect();
    test_early_stop(
        &|| {
            model
                .fit(&params, &x, &y_pois)
                .objective(Objective::PoissonCash)
                .record_history(true)
                .callback(|_| CallbackAction::Stop)
                .solver(PoissonFisher::default())
                .run()
                .unwrap()
        },
        "PoissonFisher",
    );

    // Prior-aware NotEnoughData (m = 2 < p = 3) + non-quadratic Prior::Laplace in Trf & TrustRegionLm!
    let x_small = [0.0, 1.0];
    let y_small = [5.0, 3.5];
    let rep_trf_laplace = model
        .fit(&params, &x_small, &y_small)
        .prior(Prior::laplace(cst.c0(), 1.0, 0.5))
        .prior(Prior::student_t(exp_m.decay(), 0.4, 0.5, 4.0))
        .solver(Trf::default())
        .run()
        .unwrap();
    assert!(rep_trf_laplace.converged());

    let rep_lm_laplace = model
        .fit(&params, &x_small, &y_small)
        .prior(Prior::laplace(cst.c0(), 1.0, 0.5))
        .prior(Prior::student_t(exp_m.decay(), 0.4, 0.5, 4.0))
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(rep_lm_laplace.converged());
}

#[test]
fn trust_region_lm_broyden_updates_and_gls_geodesic() {
    let x: Vec<f64> = (0..40).map(|i| 0.2f64.mul_add(i as f64, -4.0)).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 8.0f64.mul_add((-0.5 * ((xi - 0.35) / 0.9).powi(2)).exp(), 0.5))
        .collect();

    let g = Gaussian::new("g_");
    let c = Constant::new("c_");
    let model = g.clone() + c.clone();
    let mut params = model.make_params().unwrap();
    params.set(g.amplitude(), 5.0).unwrap();
    params.set(g.center(), -0.1).unwrap();
    params.set(g.sigma(), 1.4).unwrap();
    params.set(c.c0(), 0.1).unwrap();

    let rep_exact = model
        .fit(&params, &x, &y)
        .solver(TrustRegionLm::default().with_broyden_updates(false))
        .run()
        .unwrap();
    let rep_broyden = model
        .fit(&params, &x, &y)
        .solver(TrustRegionLm::default().with_broyden_updates(true))
        .run()
        .unwrap();
    assert!(rep_exact.converged());
    assert!(rep_broyden.converged());
    assert!(
        rep_broyden.njev < rep_exact.njev,
        "expected Broyden updates to reduce njev ({} vs {})",
        rep_broyden.njev,
        rep_exact.njev
    );
    assert!(
        (rep_broyden.value(g.center()).unwrap() - 0.35).abs() < 1e-8,
        "center={}",
        rep_broyden.value(g.center()).unwrap()
    );

    // GLS geodesic acceleration with correlated covariance + quadratic prior
    let m = x.len();
    let mut cov = DMatrix::<f64>::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            cov[(i, j)] = 0.01 * (0.3_f64).powi((i.abs_diff(j)) as i32);
        }
    }
    let rep_gls = model
        .fit(&params, &x, &y)
        .weights(Weights::Covariance(cov))
        .prior(Prior::gaussian(c.c0(), 0.5, 1.0))
        .solver(TrustRegionLm::default().with_geodesic_acceleration(true))
        .run()
        .unwrap();
    assert!(rep_gls.converged());
    assert!((rep_gls.value(g.center()).unwrap() - 0.35).abs() < 1e-7);
}

#[test]
fn sparse_lm_multipoint_sparsity_zero_init_amplitude_and_colored_fd() {
    let x: Vec<f64> = (0..60).map(|i| i as f64 * 0.5).collect();
    let p1 = Gaussian::new("p1_");
    let p2 = Gaussian::new("p2_");
    let model = p1.clone() + p2.clone();

    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            15.0f64.mul_add(
                (-0.5 * ((xi - 22.0) / 1.5).powi(2)).exp(),
                10.0 * (-0.5 * ((xi - 7.0) / 1.2).powi(2)).exp(),
            )
        })
        .collect();

    // Initialize p1 amplitude to 0.0 (where d/d(center) and d/d(sigma) are identically 0 at phi0!)
    let mut params = model.make_params().unwrap();
    params.set(p1.amplitude(), 0.0).unwrap();
    params.set(p1.center(), 7.2).unwrap();
    params.set(p1.sigma(), 1.3).unwrap();
    params.set(p2.amplitude(), 12.0).unwrap();
    params.set(p2.center(), 21.8).unwrap();
    params.set(p2.sigma(), 1.4).unwrap();

    let compiled = model.compile(&params).unwrap();
    let (pattern, n_colors, _) = SparseLm::analyze_sparsity(&compiled, &x).unwrap();
    // Multi-point jitter union must retain structural non-zeros for ALL 6 columns!
    for col in 0..6 {
        assert!(
            pattern.col_idx.contains(&col),
            "column {col} missing from sparsity pattern due to incidental zero!"
        );
    }
    assert!(n_colors <= 6);

    // Solve with colored_fd = true after giving non-zero initial amplitude
    params.set(p1.amplitude(), 8.0).unwrap();
    let rep_cfd = model
        .fit(&params, &x, &y)
        .prior(Prior::gaussian(p1.center(), 7.0, 5.0))
        .solver(SparseLm::default().with_colored_fd(true))
        .run()
        .unwrap();
    let rep_ad = model
        .fit(&params, &x, &y)
        .prior(Prior::gaussian(p1.center(), 7.0, 5.0))
        .solver(SparseLm::default().with_colored_fd(false))
        .run()
        .unwrap();
    assert!(rep_cfd.converged());
    assert!((rep_cfd.value(p1.center()).unwrap() - 7.0).abs() < 1e-6);
    assert!(
        (rep_cfd.stderr(p1.center()).unwrap() - rep_ad.stderr(p1.center()).unwrap()).abs() < 1e-5
    );
}

#[test]
fn odr_nanometer_scale_objective_cost_and_global_fit_local_priors_and_student_t() {
    // 1. ODR on nanometer-scale x ~ 1e-9 m
    let x_nm: Vec<f64> = (0..20).map(|i| (i as f64) * 1e-10).collect();
    let slope_true = 2.5e9_f64;
    let intercept_true = 1.2_f64;
    let y_nm: Vec<f64> = x_nm
        .iter()
        .map(|&xi| slope_true.mul_add(xi, intercept_true))
        .collect();
    let sx = vec![1e-11; 20];
    let sy = vec![0.05; 20];

    let lin = Linear::new("l_");
    let model = Model::from(lin.clone());
    let mut params = model.make_params().unwrap();
    params.set(lin.slope(), 2.0e9).unwrap();
    params.set(lin.intercept(), 1.0).unwrap();

    let odr_rep = model
        .fit_odr(&params, &x_nm, &y_nm, &sx, &sy)
        .record_history(true)
        .run()
        .unwrap();
    assert!(odr_rep.report.converged());
    assert!(!odr_rep.report.cost_history.is_empty());
    assert!((odr_rep.report.value(lin.slope()).unwrap() - slope_true).abs() / slope_true < 1e-7);
    assert!(
        (odr_rep.report.objective_cost() - odr_rep.odr_chisq).abs() < 1e-12,
        "objective_cost={} vs odr_chisq={}",
        odr_rep.report.objective_cost(),
        odr_rep.odr_chisq
    );

    // 2. GlobalFit StudentT Fisher covariance parity with single-dataset FitBuilder + local_priors
    let x_g: Vec<f64> = (0..25).map(|i| i as f64 * 0.4).collect();
    let y_g: Vec<f64> = x_g.iter().map(|&xi| 2.0f64.mul_add(xi, 3.0)).collect();
    let sig_g = vec![0.5; 25];

    let mut p_single = model.make_params().unwrap();
    p_single.set(lin.slope(), 1.8).unwrap();
    p_single.set(lin.intercept(), 2.5).unwrap();
    let single_rep = model
        .fit(&p_single, &x_g, &y_g)
        .weights(Weights::Sigma(sig_g.clone()))
        .objective(Objective::StudentT { nu: 4.0 })
        .prior(Prior::gaussian(lin.intercept(), 3.0, 2.0))
        .run()
        .unwrap();

    let mut g_params = Parameters::new();
    g_params.insert(Parameter::new("l_slope", 1.8)).unwrap();
    let mut l_params = Parameters::new();
    l_params.insert(Parameter::new("l_intercept", 2.5)).unwrap();
    let global_rep = GlobalFit::new(g_params)
        .objective(Objective::StudentT { nu: 4.0 })
        .record_history(true)
        .add_dataset_with_priors(
            model,
            l_params,
            &x_g,
            &y_g,
            Weights::Sigma(sig_g),
            [Prior::gaussian("l_intercept", 3.0, 2.0)],
        )
        .run()
        .unwrap();
    assert!(global_rep.converged());
    assert!(!global_rep.cost_history.is_empty());
    assert!(
        (global_rep.global_stderr("l_slope").unwrap()
            - single_rep.stderr(lin.slope()).unwrap())
        .abs()
            < 1e-8
    );
    assert!(
        (global_rep.local_stderr(0, "l_intercept").unwrap()
            - single_rep.stderr(lin.intercept()).unwrap())
        .abs()
            < 1e-8
    );
}

#[test]
fn inference_inheritance_invalid_bootstrap_rejection_and_boundary_trf_pipeline() {
    let x: Vec<f64> = (0..30).map(|i| i as f64 * 0.3).collect();
    // True slope is negative (-0.5), constrained to slope >= 0 -> Trf pins slope == 0.0!
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 0.05f64.mul_add(((i as f64) * 1.3).cos(), (-0.4f64).mul_add(xi, 5.0)))
        .collect();

    let lin = Linear::new("l_");
    let model = Model::from(lin.clone());
    let mut params = model.make_params().unwrap();
    params.set(lin.slope(), 0.2).unwrap().min(0.0).unwrap();
    params.set(lin.intercept(), 4.0).unwrap();

    let rep_trf = model
        .fit(&params, &x, &y)
        .loss(Loss::Huber(1.5))
        .prior(Prior::gaussian(lin.intercept(), 4.5, 5.0))
        .solver(Trf::default())
        .run()
        .unwrap();
    assert!(rep_trf.converged());
    assert!(rep_trf.value(lin.slope()).unwrap().abs() < 1e-12);

    // 1. ProfileOptions::default() inherits Huber loss and nudges boundary-pinned slope!
    let ci = rep_trf
        .profile_confidence_interval(lin.intercept(), &x, &y, &ProfileOptions::default())
        .unwrap();
    assert!(ci.lower < ci.best && ci.best < ci.upper);

    // 2. BootstrapConfig::default() inherits Huber loss & Gaussian prior and works from boundary Trf!
    let bs = rep_trf
        .bootstrap(
            &x,
            &y,
            &Weights::Unweighted,
            &TrustRegionLm::default(),
            &BootstrapConfig::default().with_n_samples(16),
        )
        .unwrap();
    assert!(bs.n_converged >= 10);

    // 3. EnsembleSampler::sample_report works directly on boundary-pinned Trf report!
    let chain = EnsembleSampler::new(
        McmcConfig::default()
            .with_n_walkers(12)
            .with_n_steps(80)
            .with_burn_in(20),
    )
    .sample_report(&rep_trf, &x, &y, &Weights::Unweighted)
    .unwrap();
    assert!(!chain.samples.is_empty());

    // 4. PoissonCash fit: ProfileOptions::default() inherits PoissonCash; Wild bootstrap rejected!
    let y_counts: Vec<f64> = x
        .iter()
        .map(|&xi| 2.0f64.mul_add(xi, 8.0).round())
        .collect();
    let mut p_pois = model.make_params().unwrap();
    p_pois.set(lin.slope(), 1.5).unwrap().min(0.0).unwrap();
    p_pois.set(lin.intercept(), 6.0).unwrap().min(0.1).unwrap();
    let rep_cash = model
        .fit(&p_pois, &x, &y_counts)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();
    let ci_cash = rep_cash
        .profile_confidence_interval(lin.slope(), &x, &y_counts, &ProfileOptions::default())
        .unwrap();
    assert!(ci_cash.lower < ci_cash.best && ci_cash.best < ci_cash.upper);

    let err_wild = rep_cash.bootstrap(
        &x,
        &y_counts,
        &Weights::Unweighted,
        &PoissonFisher::default(),
        &BootstrapConfig::default().with_method(BootstrapMethod::Wild),
    );
    assert!(matches!(err_wild, Err(FitError::InvalidConfig(_))));

    // 5. cross_validate mean_deviance under PoissonCash
    let cv = cross_validate(
        &model,
        &p_pois,
        &x,
        &y_counts,
        &Weights::Unweighted,
        &PoissonFisher::default(),
        &CvConfig::k_fold(5, 42).with_objective(Objective::PoissonCash),
    )
    .unwrap();
    assert_eq!(cv.n_failed_folds, 0);
    assert!(cv.mean_deviance.is_finite() && cv.mean_deviance >= 0.0);
}
