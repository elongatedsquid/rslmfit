//! Integration tests for Gaussian Process regression, Universal Kriging, `FITC` sparse GPs,
//! analytical LOO-CV, `FixedGpComponent`, and Kennedy–O'Hagan semiparametric calibration (`src/gp.rs`).

use rslmfit::models::Gaussian;
use rslmfit::{
    EvalScratch, GaussianProcess, GpApproximation, GpKernel, GpMean, Model, VarPro,
};

#[test]
fn gp_1d_kernel_algebra_posterior_gradient_and_sampling() {
    // Quasi-periodic + local roughness signal learned via composite kernel algebra
    let x_train: Vec<f64> = (0..36).map(|i| (i as f64) * 0.2).collect();
    let true_fn = |x: f64| (1.6 * x).sin().mul_add((-0.12 * x).exp() * 2.2, 0.35 * (0.5 * x).cos());
    let y_train: Vec<f64> = x_train
        .iter()
        .enumerate()
        .map(|(i, &x)| ((i as f64) * 2.13).sin().mul_add(0.03, true_fn(x)))
        .collect();

    let kernel =
        GpKernel::rbf(1.0, 2.5) * GpKernel::periodic(1.0, 1.2, 3.8) + GpKernel::matern32(0.3, 1.5);
    let gp = GaussianProcess::new(kernel)
        .with_noise(1e-3, true)
        .with_optimizer_budget(100, 1);

    let fitted = gp.fit(&x_train, &y_train).unwrap();
    assert!(fitted.log_marginal_likelihood.is_finite());

    let x_test: Vec<f64> = (0..50).map(|i| (i as f64) * 0.14).collect();
    let pred = fitted.predict(&x_test);
    let mut sq_err = 0.0_f64;
    let mut covered = 0_usize;
    for (i, &xt) in x_test.iter().enumerate() {
        let yt = true_fn(xt);
        let err = pred.mean[i] - yt;
        sq_err = err.mul_add(err, sq_err);
        // Expand check by 1.5x obs stderr for deterministic pseudo-noise margin
        let band = 2.5 * pred.obs_variance[i].sqrt();
        if (yt - pred.mean[i]).abs() <= band {
            covered += 1;
        }
    }
    let rmse = (sq_err / (x_test.len() as f64)).sqrt();
    assert!(rmse < 0.08, "1D composite GP RMSE too large: {rmse}");
    assert!(
        covered >= 45,
        "credible bands should cover >= 90% of true curve, covered {covered}/50"
    );

    // Joint covariance diagonal must match latent_variance
    let cov = fitted.predict_covariance(&x_test[..12]);
    for i in 0..12 {
        assert!(
            (cov[(i, i)] - pred.latent_variance[i]).abs() < 1e-10,
            "predict_covariance diagonal mismatch at {i}"
        );
    }

    // Analytical spatial gradient must match central FD of posterior mean
    let grads = fitted.predict_gradient(&x_test[..10]);
    let h = 1e-6_f64;
    for (i, &xt) in x_test[..10].iter().enumerate() {
        let p_hi = fitted.predict(&[xt + h]).mean[0];
        let p_lo = fitted.predict(&[xt - h]).mean[0];
        let fd = (p_hi - p_lo) / (2.0 * h);
        assert!(
            (grads[i][0] - fd).abs() <= 1e-6 * fd.abs().max(1.0),
            "1D GP gradient mismatch at {i}: analytic={}, fd={fd}",
            grads[i][0]
        );
    }

    // Posterior sample ensemble mean & variance consistency
    let draws = fitted.sample_posterior(&x_test[..8], 400, 42).unwrap();
    assert_eq!(draws.len(), 400);
    for j in 0..8 {
        let sample_mean = draws.iter().map(|d| d[j]).sum::<f64>() / 400.0;
        assert!(
            (sample_mean - pred.mean[j]).abs() <= 4.0 * (pred.latent_variance[j].sqrt() / 20.0 + 1e-3),
            "posterior sample mean mismatch at {j}: sample={sample_mean}, exact={}",
            pred.mean[j]
        );
    }
}

#[test]
fn gp_2d_ard_universal_kriging_discovers_anisotropy_and_planar_drift() {
    // Rapid variation along x (length scale ~0.4), slow variation along y (length scale ~2.4),
    // plus strong planar trend 4.0 + 1.8*x - 0.9*y
    let field = |x: f64, y: f64| {
        let trend = 1.8f64.mul_add(x, (-0.9f64).mul_add(y, 4.0));
        let wave = (2.6 * x).sin() * (0.45 * y).cos();
        1.4f64.mul_add(wave, trend)
    };

    let mut x_train = Vec::new();
    let mut y_train = Vec::new();
    for iy in 0..7 {
        let y = (iy as f64) * 0.55;
        for ix in 0..7 {
            let x = (ix as f64) * 0.35;
            x_train.push([x, y]);
            let jitter_noise = (((ix * 5 + iy * 11) as f64) * 1.31).sin() * 0.015;
            y_train.push(field(x, y) + jitter_noise);
        }
    }

    let gp = GaussianProcess::new(GpKernel::ard_matern52(1.0, [1.0, 1.0]))
        .with_mean(GpMean::LinearTrend)
        .with_noise(1e-3, true)
        .with_optimizer_budget(120, 2);

    let fitted = gp.fit(&x_train, &y_train).unwrap();
    assert_eq!(fitted.mean_coeffs.len(), 3);

    if let GpKernel::ArdMatern52 { length_scales, .. } = &fitted.kernel {
        assert!(
            length_scales[1] > 1.8 * length_scales[0],
            "ARD should learn longer y length scale than x: {:?}",
            length_scales
        );
    } else {
        panic!("expected ArdMatern52 kernel");
    }

    let test_pts = vec![[0.52, 0.80], [1.15, 1.65], [1.72, 2.35], [0.88, 2.90]];
    let pred = fitted.predict(&test_pts);
    for (pt, &mu) in test_pts.iter().zip(pred.mean.iter()) {
        let truth = field(pt[0], pt[1]);
        assert!(
            (mu - truth).abs() < 0.12,
            "2D Universal Kriging prediction error at {pt:?}: got {mu}, truth {truth}"
        );
    }

    // Verify 2D spatial gradient against central FD
    let grads = fitted.predict_gradient(&test_pts);
    let h = 1e-6_f64;
    for (pt, g) in test_pts.iter().zip(grads.iter()) {
        let px_hi = fitted.predict(&[[pt[0] + h, pt[1]]]).mean[0];
        let px_lo = fitted.predict(&[[pt[0] - h, pt[1]]]).mean[0];
        let py_hi = fitted.predict(&[[pt[0], pt[1] + h]]).mean[0];
        let py_lo = fitted.predict(&[[pt[0], pt[1] - h]]).mean[0];
        let fdx = (px_hi - px_lo) / (2.0 * h);
        let fdy = (py_hi - py_lo) / (2.0 * h);
        assert!((g[0] - fdx).abs() < 1e-5);
        assert!((g[1] - fdy).abs() < 1e-5);
    }
}

#[test]
fn analytic_loo_cv_matches_brute_force_leave_one_out_across_all_kriging_means() {
    let x: Vec<f64> = (0..14).map(|i| (i as f64) * 0.35).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 0.5f64.mul_add(xi, (1.4 * xi).sin()) + 1.2)
        .collect();

    for mean in [GpMean::Zero, GpMean::Constant, GpMean::LinearTrend] {
        let fixed_gp = GaussianProcess::new(GpKernel::matern52(1.3, 0.85))
            .with_mean(mean)
            .with_noise(0.025, false)
            .with_optimize_hyperparams(false)
            .with_jitter(1e-11);

        let full = fixed_gp.fit(&x, &y).unwrap();
        let loo = full.analytic_loo_cv().unwrap();

        for leave_out in 0..x.len() {
            let x_sub: Vec<f64> = x
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (i != leave_out).then_some(v))
                .collect();
            let y_sub: Vec<f64> = y
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (i != leave_out).then_some(v))
                .collect();
            let sub_fit = fixed_gp.fit(&x_sub, &y_sub).unwrap();
            let sub_pred = sub_fit.predict(&[x[leave_out]]);

            assert!(
                (loo.loo_mean[leave_out] - sub_pred.mean[0]).abs() < 1e-9,
                "LOO mean mismatch for {mean:?} at {leave_out}: analytic={}, brute={}",
                loo.loo_mean[leave_out],
                sub_pred.mean[0]
            );
            assert!(
                (loo.loo_variance[leave_out] - sub_pred.obs_variance[0]).abs() < 1e-9,
                "LOO obs variance mismatch for {mean:?} at {leave_out}: analytic={}, brute={}",
                loo.loo_variance[leave_out],
                sub_pred.obs_variance[0]
            );
        }
    }
}

#[test]
fn fitc_sparse_gp_matches_exact_at_full_rank_and_scales_accurately_with_few_inducing_points() {
    // 1. Algebraic equivalence check: when U == X, FITC == Exact GP
    let x_small: Vec<f64> = (0..15).map(|i| (i as f64) * 0.3).collect();
    let y_small: Vec<f64> = x_small
        .iter()
        .map(|&v| 0.3f64.mul_add(v, (1.2 * v).cos()))
        .collect();
    let u_exact: Vec<[f64; 1]> = x_small.iter().map(|&v| [v]).collect();

    let k_fixed = GpKernel::rbf(1.4, 0.75);
    let exact = GaussianProcess::new(k_fixed.clone())
        .with_mean(GpMean::Constant)
        .with_noise(0.03, false)
        .with_optimize_hyperparams(false)
        .with_jitter(1e-12)
        .fit(&x_small, &y_small)
        .unwrap();
    let fitc_full = GaussianProcess::new(k_fixed)
        .with_mean(GpMean::Constant)
        .with_approximation(GpApproximation::fitc_points(u_exact))
        .with_noise(0.03, false)
        .with_optimize_hyperparams(false)
        .with_jitter(1e-12)
        .fit(&x_small, &y_small)
        .unwrap();

    assert!(
        (exact.log_marginal_likelihood - fitc_full.log_marginal_likelihood).abs() < 1e-6,
        "full-inducing FITC LML={} vs Exact LML={}",
        fitc_full.log_marginal_likelihood,
        exact.log_marginal_likelihood
    );
    let q_pts = vec![0.15, 1.33, 2.78, 4.10, 8.0];
    let p_ex = exact.predict(&q_pts);
    let p_fi = fitc_full.predict(&q_pts);
    for i in 0..q_pts.len() {
        assert!((p_ex.mean[i] - p_fi.mean[i]).abs() < 1e-6);
        assert!((p_ex.latent_variance[i] - p_fi.latent_variance[i]).abs() < 1e-6);
    }

    // 2. Sparse FITC with M = 24 inducing points on N = 240 noisy samples
    let n_large = 240_usize;
    let x_large: Vec<f64> = (0..n_large).map(|i| (i as f64) * 0.04).collect();
    let signal = |x: f64| 0.45f64.mul_add((2.7 * x).cos(), (1.3 * x).sin());
    let y_large: Vec<f64> = x_large
        .iter()
        .enumerate()
        .map(|(i, &x)| ((i as f64) * 1.97).sin().mul_add(0.05, signal(x)))
        .collect();

    let fitc_sparse = GaussianProcess::new(GpKernel::matern52(1.0, 1.0))
        .with_approximation(GpApproximation::Fitc { n_inducing: 24 })
        .with_noise(1e-2, true)
        .with_optimizer_budget(60, 1)
        .fit(&x_large, &y_large)
        .unwrap();
    assert_eq!(fitc_sparse.inducing_points().unwrap().len(), 24);

    let x_eval: Vec<f64> = (0..40).map(|i| (i as f64).mul_add(0.22, 0.1)).collect();
    let pred_sparse = fitc_sparse.predict(&x_eval);
    let rmse = (pred_sparse
        .mean
        .iter()
        .zip(x_eval.iter())
        .map(|(&m, &x)| {
            let d = m - signal(x);
            d * d
        })
        .sum::<f64>()
        / (x_eval.len() as f64))
        .sqrt();
    assert!(rmse < 0.06, "FITC sparse GP RMSE too large: {rmse}");

    // Far-field FITC predictive variance must return smoothly to prior variance (no variance starvation)
    let far_pred = fitc_sparse.predict(&[50.0]);
    if let GpKernel::Matern52 { variance, .. } = fitc_sparse.kernel {
        assert!(
            far_pred.latent_variance[0] > 0.9 * variance,
            "FITC far-field variance should recover prior variance: got {}, prior {variance}",
            far_pred.latent_variance[0]
        );
    }
}

#[test]
fn heteroscedastic_gp_and_fixed_gp_component_compose_with_varpro_and_x_deriv() {
    let x: Vec<f64> = (0..32).map(|i| (i as f64) * 0.25).collect();
    let bg_fn = |v: f64| 3.0f64.mul_add((-0.25 * v).exp(), 0.8 * (0.9 * v).sin());
    // Low measurement noise on [0, 4), 10x larger measurement noise on [4, 8)
    let sigma_y: Vec<f64> = x.iter().map(|&v| if v < 4.0 { 0.015 } else { 0.18 }).collect();
    let y: Vec<f64> = x.iter().map(|&v| bg_fn(v)).collect();

    let gp_het = GaussianProcess::new(GpKernel::rbf(2.0, 1.4))
        .with_noise(1e-6, false)
        .fit_heteroscedastic(&x, &y, &sigma_y)
        .unwrap();

    let p_low_noise = gp_het.predict(&[1.62]);
    let p_high_noise = gp_het.predict(&[6.12]);
    assert!(
        p_low_noise.stderr[0] < 0.35 * p_high_noise.stderr[0],
        "heteroscedastic GP should yield tighter uncertainty in low-noise region: {} vs {}",
        p_low_noise.stderr[0],
        p_high_noise.stderr[0]
    );

    // Wrap fitted GP template as a scaled linear component alongside a Gaussian peak and solve via VarPro
    let gp_comp = gp_het.into_scaled_component("gp_");
    let gp_amp = gp_comp.amplitude().unwrap();
    let peak = Gaussian::new("pk_");
    let composite = Model::from(peak.clone()) + gp_comp.into_model();

    let x_spec: Vec<f64> = (0..60).map(|i| (i as f64) * 0.12).collect();
    let y_spec: Vec<f64> = x_spec
        .iter()
        .map(|&xi| {
            let pk = 12.0 * (-0.5 * ((xi - 3.4) / 0.32).powi(2)).exp();
            2.3f64.mul_add(bg_fn(xi), pk)
        })
        .collect();

    let mut params = composite.make_params().unwrap();
    params.set(peak.center(), 3.2).unwrap().bounds(2.5, 4.5).unwrap();
    params.set(peak.sigma(), 0.45).unwrap().bounds(0.1, 1.5).unwrap();

    let rep = composite
        .fit(&params, &x_spec, &y_spec)
        .solver(VarPro::default())
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(&gp_amp).unwrap() - 2.3).abs() < 0.03);
    assert!((rep.value(peak.center()).unwrap() - 3.4).abs() < 0.01);

    // Verify exact analytical 1D eval_x_deriv on compiled FixedGpComponent tape
    let compiled = composite.compile(&params).unwrap();
    let phi = compiled.initial_phi().to_vec();
    let mut scratch = EvalScratch::new(&compiled, x_spec.len());
    let mut dfdx_out = vec![0.0_f64; x_spec.len()];
    compiled
        .eval_x_deriv(&mut scratch, &x_spec, &phi, &mut dfdx_out)
        .unwrap();
    let h = 1e-6_f64;
    let x_hi: Vec<f64> = x_spec.iter().map(|&v| v + h).collect();
    let x_lo: Vec<f64> = x_spec.iter().map(|&v| v - h).collect();
    let y_hi = compiled.eval(&mut scratch, &x_hi, &phi).unwrap().to_vec();
    let y_lo = compiled.eval(&mut scratch, &x_lo, &phi).unwrap().to_vec();
    for i in 0..x_spec.len() {
        let fd = (y_hi[i] - y_lo[i]) / (2.0 * h);
        assert!(
            (dfdx_out[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
            "FixedGpComponent eval_x_deriv mismatch at {i}: analytic={}, fd={fd}",
            dfdx_out[i]
        );
    }

    #[cfg(feature = "serde")]
    {
        let k_ser: GpKernel<2> =
            GpKernel::ard_rbf(1.5, [0.4, 1.2]) + GpKernel::periodic(0.7, 0.9, 2.0);
        let json = serde_json::to_string(&k_ser).unwrap();
        let k_back: GpKernel<2> = serde_json::from_str(&json).unwrap();
        assert_eq!(k_ser, k_back);
    }
}

#[test]
fn kennedy_ohagan_semiparametric_calibration_separates_physical_peak_from_correlated_discrepancy() {
    // Physical Gaussian peak (amp = 45.0, center = 5.0, sigma = 0.42) sitting on a large,
    // non-polynomial correlated background discrepancy delta(x) with length scale ~ 2.5
    // (much broader than the narrow physical peak sigma = 0.42!).
    let peak = Gaussian::new("pk_");
    let model = Model::from(peak.clone());

    let x: Vec<f64> = (0..75).map(|i| (i as f64) * 0.14).collect();
    let true_amp = 45.0_f64;
    let true_ctr = 5.0_f64;
    let true_sig = 0.42_f64;
    let discrepancy = |xi: f64| 6.5f64.mul_add((0.55 * xi).sin(), 3.2 * (0.35 * xi).cos()) + 4.0;

    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let pk = true_amp * (-0.5 * ((xi - true_ctr) / true_sig).powi(2)).exp();
            let noise = ((i as f64) * 2.41).cos() * 0.08;
            pk + discrepancy(xi) + noise
        })
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(peak.amplitude(), 35.0).unwrap().bounds(5.0, 200.0).unwrap();
    params.set(peak.center(), 4.8).unwrap().bounds(3.5, 6.5).unwrap();
    params.set(peak.sigma(), 0.50).unwrap().bounds(0.15, 1.0).unwrap();

    // Discrepancy GP initialized at broad continuum scale so GLS cleanly separates peak vs continuum
    let gp = GaussianProcess::new(GpKernel::rbf(25.0, 2.6))
        .with_noise(0.01, true)
        .with_optimizer_budget(80, 0);

    let semi = model
        .fit_gp_semiparametric(&params, &x, &y, &gp, None)
        .unwrap();
    assert!(semi.parametric_report.converged());

    let est_amp = semi.parametric_report.value(peak.amplitude()).unwrap();
    let est_ctr = semi.parametric_report.value(peak.center()).unwrap();
    let est_sig = semi.parametric_report.value(peak.sigma()).unwrap();
    assert!(
        (est_ctr - true_ctr).abs() < 0.03,
        "semiparametric peak center got {est_ctr}, expected {true_ctr}"
    );
    assert!(
        (est_sig - true_sig).abs() < 0.04,
        "semiparametric peak sigma got {est_sig}, expected {true_sig}"
    );
    assert!(
        (est_amp - true_amp).abs() < 2.5,
        "semiparametric peak amplitude got {est_amp}, expected {true_amp}"
    );

    // Parameter standard errors must be finite and strictly positive under GLS Covariance(K_y)
    let se_ctr = semi.parametric_report.stderr(peak.center()).unwrap();
    assert!(se_ctr.is_finite() && se_ctr > 0.0);

    // Joint semiparametric prediction f(x*) + delta(x*) should track total signal closely
    let joint_pred = semi.predict(&x, &x).unwrap();
    let joint_rmse = (joint_pred
        .mean
        .iter()
        .zip(y.iter())
        .map(|(&m, &yi)| (m - yi) * (m - yi))
        .sum::<f64>()
        / (x.len() as f64))
        .sqrt();
    assert!(
        joint_rmse < 0.25,
        "joint semiparametric RMSE too large: {joint_rmse}"
    );
}
