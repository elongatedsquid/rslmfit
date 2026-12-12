//! Integration tests for Phase 5: Huber-White sandwich covariance, Kaastra (2017)
//! low-count Poisson GoF, cross-component autodiff `eval_derived`, residual & influence
//! diagnostics, `compare_models`, `cross_validate`, `bootstrap`, and `EnsembleSampler` MCMC.

#![allow(clippy::suboptimal_flops)]

use rslmfit::models::{Constant, Gaussian, Linear, Polynomial};
use rslmfit::{
    BootstrapConfig, BootstrapMethod, CvConfig, EnsembleSampler, Loss, McmcConfig, Model,
    Objective, PoissonFisher, Prior, Tie, TrustRegionLm, Weights, compare_models, cross_validate,
    tie_expr,
};

/// Deterministic LCG-based normal noise generator for reproducible tests.
fn det_normal(seed: &mut u64) -> f64 {
    let mut next_u = || {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64)
    };
    let u1 = next_u().clamp(1e-15, 1.0 - 1e-15);
    let u2 = next_u();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[test]
fn sandwich_covariance_detects_heteroscedasticity_and_supports_robust_loss() {
    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());

    let n = 120;
    let x: Vec<f64> = (0..n).map(|i| -5.0 + 10.0 * (i as f64) / ((n - 1) as f64)).collect();
    let mut seed = 42_u64;
    // Strong heteroscedasticity: noise grows quadratically with |x| so endpoints
    // have huge variance relative to the center.
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let sigma = 0.1 + 0.4 * xi * xi;
            2.5 * xi - 1.0 + sigma * det_normal(&mut seed)
        })
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 1.0).unwrap();
    params.set(line.intercept(), 0.0).unwrap();

    let report = model
        .fit(&params, &x, &y)
        .weights(Weights::Unweighted)
        .loss(Loss::Linear)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();

    let sw_se = report
        .sandwich_stderr(&x, &y, &Weights::Unweighted, Loss::Linear)
        .unwrap();
    let ols_slope_se = report.stderr(line.slope()).unwrap();
    let sw_slope_se = sw_se[line.slope().as_str()];

    // Because variance is largest at high-leverage endpoints, naive OLS underestimates
    // slope uncertainty compared to the heteroscedasticity-consistent sandwich SE.
    assert!(
        sw_slope_se > 1.2 * ols_slope_se,
        "expected sandwich slope SE ({sw_slope_se}) > 1.2 * OLS SE ({ols_slope_se})"
    );

    // Also verify robust Huber loss sandwich covariance is finite and positive definite.
    let sw_huber = report
        .sandwich_covariance(&x, &y, &Weights::Unweighted, Loss::Huber(1.5))
        .unwrap();
    assert!(sw_huber[(0, 0)] > 0.0 && sw_huber[(1, 1)] > 0.0);
    assert!((sw_huber[(0, 1)] - sw_huber[(1, 0)]).abs() < 1e-12);
}

#[test]
fn kaastra_gof_low_count_poisson_calibration() {
    let c = Constant::new("c_");
    let model = Model::leaf(c.clone());

    // Low-count Poisson dataset (true mu = 0.1 per bin, 200 bins):
    // Classical chi2 expects C ~ dof = 199, whereas Kaastra's exact C_e(0.1) ~ 0.453 * 200 ~ 90.6.
    let n = 200;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut seed = 1337_u64;
    let mu_true = 0.1_f64;
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let l = (-mu_true).exp();
        let mut k = 0_u64;
        let mut p = 1.0_f64;
        loop {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = ((((z ^ (z >> 31)) >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64);
            k += 1;
            p *= u;
            if p <= l {
                break;
            }
        }
        y.push((k - 1) as f64);
    }

    let mut params = model.make_params().unwrap();
    params.set(c.c0(), 1.0).unwrap().min(1e-6).unwrap();

    let report = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .solver(PoissonFisher::default())
        .run()
        .unwrap();

    let gof = report.kaastra_gof(&x).unwrap();
    assert!(
        gof.expected_c < 0.8 * (n as f64),
        "low-count expected_c ({}) should be well below N={n}",
        gof.expected_c
    );
    assert!(gof.variance_c > 0.0);
    assert!(
        gof.z_score.abs() < 3.0,
        "true Poisson data should have |z_score| < 3, got {}",
        gof.z_score
    );
    assert!(gof.p_value > 0.01 && gof.p_value < 0.99);
}

#[test]
fn eval_derived_propagates_cross_component_uncertainty_exactly() {
    let p1 = Gaussian::new("p1_");
    let p2 = Gaussian::new("p2_");
    let model = p1.clone() + p2.clone();

    let x: Vec<f64> = (0..100).map(|i| -10.0 + 0.2 * (i as f64)).collect();
    let mut seed = 777_u64;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let g1 = 10.0 * (-0.5 * ((xi + 3.0) / 1.0).powi(2)).exp();
            let g2 = 4.0 * (-0.5 * ((xi - 3.0) / 1.0).powi(2)).exp();
            g1 + g2 + 0.1 * det_normal(&mut seed)
        })
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(p1.amplitude(), 9.0).unwrap();
    params.set(p1.center(), -2.8).unwrap();
    params.set(p1.sigma(), 1.1).unwrap().min(0.1).unwrap();
    params.set(p2.amplitude(), 4.5).unwrap();
    params.set(p2.center(), 3.2).unwrap();
    params.set(p2.sigma(), 0.9).unwrap().min(0.1).unwrap();

    let report = model
        .fit(&params, &x, &y)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();

    let ratio_expr = tie_expr!([p1.amplitude(), p2.amplitude()], |v| v[0] / v[1]);
    let ratio = report.eval_derived(&ratio_expr).unwrap();

    let a1 = report.value(p1.amplitude()).unwrap();
    let a2 = report.value(p2.amplitude()).unwrap();
    let i1 = report
        .param_names
        .iter()
        .position(|n| n == p1.amplitude().as_str())
        .unwrap();
    let i2 = report
        .param_names
        .iter()
        .position(|n| n == p2.amplitude().as_str())
        .unwrap();
    let v11 = report.covariance[(i1, i1)];
    let v22 = report.covariance[(i2, i2)];
    let v12 = report.covariance[(i1, i2)];

    let g1 = 1.0 / a2;
    let g2 = -a1 / (a2 * a2);
    let expected_se = (g1 * g1 * v11 + g2 * g2 * v22 + 2.0 * g1 * g2 * v12).sqrt();

    assert!((ratio.value - a1 / a2).abs() < 1e-12);
    assert!(
        (ratio.stderr - expected_se).abs() < 1e-12,
        "ratio stderr={} vs exact={expected_se}",
        ratio.stderr
    );

    // Also test a linear combination tie.
    let diff_expr = Tie::linear_comb([(p1.center(), 1.0), (p2.center(), -1.0)], 0.0);
    let diff = report.eval_derived(&diff_expr).unwrap();
    assert!((diff.value - (report.value(p1.center()).unwrap() - report.value(p2.center()).unwrap())).abs() < 1e-12);
    assert!(diff.stderr > 0.0);
}

#[test]
fn diagnostics_leverage_cooks_durbin_watson_and_runs() {
    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());

    let n = 40;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut seed = 101_u64;
    let mut y: Vec<f64> = x
        .iter()
        .map(|&xi| 2.0 * xi + 1.0 + 0.5 * det_normal(&mut seed))
        .collect();
    // Inject a massive high-leverage outlier at the last point.
    y[n - 1] += 25.0;

    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 1.0).unwrap();
    params.set(line.intercept(), 0.0).unwrap();

    let report = model
        .fit(&params, &x, &y)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();

    let diag = report.diagnostics(&x, &y, &Weights::Unweighted).unwrap();
    assert_eq!(diag.leverage.len(), n);

    // Trace of hat matrix equals number of free parameters (p = 2).
    let sum_h: f64 = diag.leverage.iter().sum();
    assert!((sum_h - 2.0).abs() < 1e-10, "sum(h_ii) = {sum_h}, expected 2.0");

    // The injected endpoint outlier must have the largest Cook's distance.
    let max_cook_idx = diag
        .cooks_distance
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(max_cook_idx, n - 1);
    assert!(diag.cooks_distance[n - 1] > 1.0);

    // Strongly autocorrelated (sinusoidal) residuals must give DW << 1.0 and runs_p < 0.01.
    let y_corr: Vec<f64> = x
        .iter()
        .map(|&xi| 2.0 * xi + 1.0 + 3.0 * (0.25 * xi).sin())
        .collect();
    let rep_corr = model
        .fit(&params, &x, &y_corr)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    let diag_corr = rep_corr
        .diagnostics(&x, &y_corr, &Weights::Unweighted)
        .unwrap();
    assert!(
        diag_corr.durbin_watson < 0.5,
        "expected DW < 0.5 for sinusoidal residuals, got {}",
        diag_corr.durbin_watson
    );
    assert!(
        diag_corr.runs_p_value < 0.01,
        "expected runs p < 0.01, got {}",
        diag_corr.runs_p_value
    );
    assert!(diag_corr.anderson_darling.is_finite());
}

#[test]
fn compare_models_and_cross_validate_select_true_degree() {
    let n = 60;
    let x: Vec<f64> = (0..n).map(|i| -3.0 + 6.0 * (i as f64) / ((n - 1) as f64)).collect();
    let mut seed = 2025_u64;
    // True quadratic signal + Gaussian noise.
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 1.5 - 0.8 * xi + 0.6 * xi * xi + 0.25 * det_normal(&mut seed))
        .collect();

    let m1 = Model::leaf(Polynomial::new("p1_", 1));
    let m2 = Model::leaf(Polynomial::new("p2_", 2));
    let m6 = Model::leaf(Polynomial::new("p6_", 6));

    let p1 = m1.make_params().unwrap();
    let p2 = m2.make_params().unwrap();
    let p6 = m6.make_params().unwrap();

    let r1 = m1.fit(&p1, &x, &y).solver(TrustRegionLm::default()).run().unwrap();
    let r2 = m2.fit(&p2, &x, &y).solver(TrustRegionLm::default()).run().unwrap();
    let r6 = m6.fit(&p6, &x, &y).solver(TrustRegionLm::default()).run().unwrap();

    let cmp = compare_models(&[("deg1", &r1), ("deg2", &r2), ("deg6", &r6)]).unwrap();
    assert_eq!(cmp[0].name, "deg2", "AIC should rank true deg2 model first");
    let sum_w_aic: f64 = cmp.iter().map(|c| c.akaike_weight).sum();
    let sum_w_bic: f64 = cmp.iter().map(|c| c.bic_weight).sum();
    assert!((sum_w_aic - 1.0).abs() < 1e-12);
    assert!((sum_w_bic - 1.0).abs() < 1e-12);
    assert!((cmp[0].delta_aic).abs() < 1e-12);
    assert!((cmp[0].aic_evidence_ratio - 1.0).abs() < 1e-12);

    // 5-fold CV should also prefer deg2 over deg1 and deg6.
    let cv_cfg = CvConfig::k_fold(5, 99);
    let cv1 = cross_validate(&m1, &p1, &x, &y, &Weights::Unweighted, &TrustRegionLm::default(), &cv_cfg).unwrap();
    let cv2 = cross_validate(&m2, &p2, &x, &y, &Weights::Unweighted, &TrustRegionLm::default(), &cv_cfg).unwrap();
    let cv6 = cross_validate(&m6, &p6, &x, &y, &Weights::Unweighted, &TrustRegionLm::default(), &cv_cfg).unwrap();
    assert_eq!(cv2.n_failed_folds, 0);
    assert!(cv2.rmse < cv1.rmse, "deg2 RMSE ({}) should beat deg1 ({})", cv2.rmse, cv1.rmse);
    assert!(cv2.rmse <= cv6.rmse * 1.15, "deg2 RMSE ({}) should be competitive with deg6 ({})", cv2.rmse, cv6.rmse);

    // Leave-one-out CV smoke check.
    let loo = cross_validate(
        &m2,
        &p2,
        &x[..20],
        &y[..20],
        &Weights::Unweighted,
        &TrustRegionLm::default(),
        &CvConfig::leave_one_out(),
    )
    .unwrap();
    assert_eq!(loo.fold_mse.len(), 20);
    assert_eq!(loo.n_failed_folds, 0);
}

#[test]
fn bootstrap_matches_analytical_stderrs() {
    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());

    let n = 80;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1).collect();
    let mut seed = 555_u64;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 3.0 * xi + 1.2 + 0.4 * det_normal(&mut seed))
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 2.0).unwrap();
    params.set(line.intercept(), 0.0).unwrap();

    let report = model
        .fit(&params, &x, &y)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();

    let boot = report
        .bootstrap(
            &x,
            &y,
            &Weights::Unweighted,
            &TrustRegionLm::default(),
            &BootstrapConfig::default()
                .with_n_samples(150)
                .with_method(BootstrapMethod::Residual)
                .with_seed(12345),
        )
        .unwrap();

    assert_eq!(boot.n_converged, 150);
    assert!((boot.convergence_rate - 1.0).abs() < 1e-12);

    let s_boot = boot.summary(line.slope()).unwrap();
    let s_analytic = report.stderr(line.slope()).unwrap();
    assert!(
        (s_boot.std - s_analytic).abs() / s_analytic < 0.25,
        "bootstrap slope std ({}) should match analytical SE ({s_analytic})",
        s_boot.std
    );
    assert!(s_boot.ci_lower < report.value(line.slope()).unwrap());
    assert!(s_boot.ci_upper > report.value(line.slope()).unwrap());
    assert!(s_boot.bias_corrected_ci_lower < s_boot.bias_corrected_ci_upper);

    // Also smoke-test Pairs and ParametricNormal.
    let boot_pairs = report
        .bootstrap(
            &x,
            &y,
            &Weights::Unweighted,
            &TrustRegionLm::default(),
            &BootstrapConfig::default()
                .with_n_samples(40)
                .with_method(BootstrapMethod::Pairs),
        )
        .unwrap();
    assert_eq!(boot_pairs.n_converged, 40);

    let boot_param = report
        .bootstrap(
            &x,
            &y,
            &Weights::Unweighted,
            &TrustRegionLm::default(),
            &BootstrapConfig::default()
                .with_n_samples(40)
                .with_method(BootstrapMethod::ParametricNormal),
        )
        .unwrap();
    assert_eq!(boot_param.n_converged, 40);
}

#[test]
fn ensemble_sampler_recovers_exact_gaussian_posterior_and_priors() {
    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());

    let n = 50;
    let x: Vec<f64> = (0..n).map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64)).collect();
    let sigma = 0.5_f64;
    let mut seed = 9999_u64;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 2.0 * xi - 0.5 + sigma * det_normal(&mut seed))
        .collect();
    let sigmas = vec![sigma; n];

    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 1.5).unwrap().bounds(0.0, 10.0).unwrap();
    params.set(line.intercept(), 0.0).unwrap();

    let prior = Prior::gaussian(line.slope(), 2.0, 1.0);

    let report = model
        .fit(&params, &x, &y)
        .weights(Weights::Sigma(sigmas.clone()))
        .scale_covar(false)
        .prior(prior.clone())
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();

    let sampler = EnsembleSampler::new(
        McmcConfig::default()
            .with_n_walkers(16)
            .with_n_steps(2000)
            .with_burn_in(400)
            .with_init_scale(0.5)
            .with_seed(2026),
    );
    let chain = sampler
        .sample(
            &report,
            &x,
            &y,
            &Weights::Sigma(sigmas),
            Loss::Linear,
            &[prior],
        )
        .unwrap();

    assert!(
        chain.acceptance_fraction > 0.25 && chain.acceptance_fraction < 0.80,
        "unexpected acceptance fraction: {}",
        chain.acceptance_fraction
    );

    let s_slope = chain.summary(line.slope()).unwrap();
    let s_int = chain.summary(line.intercept()).unwrap();

    let map_slope = report.value(line.slope()).unwrap();
    let map_slope_se = report.stderr(line.slope()).unwrap();
    let map_int = report.value(line.intercept()).unwrap();
    let map_int_se = report.stderr(line.intercept()).unwrap();

    assert!(
        (s_slope.mean - map_slope).abs() < 0.3 * map_slope_se,
        "MCMC slope mean ({}) vs MAP ({map_slope})",
        s_slope.mean
    );
    assert!(
        (s_slope.std - map_slope_se).abs() / map_slope_se < 0.20,
        "MCMC slope std ({}) vs Laplace SE ({map_slope_se})",
        s_slope.std
    );
    assert!(
        (s_int.mean - map_int).abs() < 0.3 * map_int_se,
        "MCMC intercept mean ({}) vs MAP ({map_int})",
        s_int.mean
    );
    assert!(
        (s_int.std - map_int_se).abs() / map_int_se < 0.20,
        "MCMC intercept std ({}) vs Laplace SE ({map_int_se})",
        s_int.std
    );
    assert!(
        s_slope.r_hat < 1.05 && s_int.r_hat < 1.05,
        "expected converged R-hat < 1.05, got slope={}, intercept={}",
        s_slope.r_hat,
        s_int.r_hat
    );
    assert!(s_slope.ess > 50.0, "expected ESS > 50, got {}", s_slope.ess);

    let q50 = chain.quantile(line.slope(), 0.5).unwrap();
    assert!((q50 - s_slope.median).abs() < 1e-12);
    let cov = chain.covariance();
    assert_eq!(cov.nrows(), 2);
}
