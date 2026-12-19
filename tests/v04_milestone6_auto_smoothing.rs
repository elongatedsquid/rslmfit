//! Integration tests for v0.4.0 Milestone 6:
//! - Wood & Fasiolo (2017) Generalized Fellner–Schall automatic `REML` smoothing (`RemlFellnerSchall`)
//! - Generalized Cross-Validation (`Gcv`, Eilers & Marx 1996) and Hurvich–Simonoff–Tsai `Aicc`
//! - Overparameterized $p > N$ P-splines, starting-value invariance across 12 orders of magnitude,
//!   semiparametric `BSpline + Gaussian` under `PoissonCash`, and multi-penalty ($K = 2$) GAMs

#![allow(clippy::suboptimal_flops)]

use rslmfit::models::{BSpline, Gaussian};
use rslmfit::{AutoSmoothConfig, MapDomain, Model, Objective, Prior, SmoothCriterion};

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

fn det_poisson(mean: f64, seed: &mut u64) -> f64 {
    if mean <= 0.0 {
        return 0.0;
    }
    let l = (-mean).exp();
    let mut k = 0_u64;
    let mut p = 1.0_f64;
    loop {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = ((((z ^ (z >> 31)) >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64);
        k += 1;
        p *= u;
        if p <= l {
            break;
        }
    }
    (k - 1) as f64
}

#[test]
fn fellner_schall_reml_gcv_and_aicc_on_overparameterized_p_greater_than_n_pspline() {
    // Overparameterized P-spline: N = 30 data points, p = 36 cubic B-spline basis functions!
    let n = 30;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
    let y_true: Vec<f64> = x
        .iter()
        .map(|&t| (std::f64::consts::TAU * t).sin() + 0.5 * t)
        .collect();
    let mut seed = 2017_2026_u64;
    let y: Vec<f64> = y_true
        .iter()
        .map(|&yt| yt + 0.18 * det_normal(&mut seed))
        .collect();

    let sp = BSpline::cubic_uniform("s_", 0.0, 1.0, 36).unwrap();
    let model = Model::leaf(sp.clone());
    let params = model.make_params().unwrap();

    // 1. Fellner-Schall REML from tiny initial lambda (1e-6) vs huge initial lambda (1e6)
    // must converge to the same optimal lambda!
    let cfg_reml = AutoSmoothConfig::default().with_tol_log_lambda(1e-4);
    let reml_from_lo = model
        .fit(&params, &x, &y)
        .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1e-6))
        .fit_auto_smooth(&cfg_reml)
        .unwrap();
    let reml_from_hi = model
        .fit(&params, &x, &y)
        .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1e6))
        .fit_auto_smooth(&cfg_reml)
        .unwrap();

    assert!(reml_from_lo.report.converged());
    assert!(reml_from_hi.report.converged());
    let lam_lo = reml_from_lo.lambdas[0];
    let lam_hi = reml_from_hi.lambdas[0];
    assert!(
        (lam_lo.ln() - lam_hi.ln()).abs() < 1e-2,
        "Fellner-Schall REML should be starting-value invariant: from 1e-6 -> {lam_lo}, from 1e6 -> {lam_hi}"
    );
    let edf = reml_from_lo.report.effective_dof;
    assert!(
        edf > 3.0 && edf < 15.0,
        "expected smooth interior EDF in (3, 15) for p=36 > N=30, got {edf}"
    );

    // Compare true-signal RMSE against undersmoothed (1e-7) and oversmoothed (1e7)
    let rep_under = model
        .fit(&params, &x, &y)
        .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1e-7))
        .run()
        .unwrap();
    let rep_over = model
        .fit(&params, &x, &y)
        .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1e7))
        .run()
        .unwrap();

    let rmse = |fitted: &[f64]| -> f64 {
        (fitted
            .iter()
            .zip(y_true.iter())
            .map(|(&f, &t)| (f - t) * (f - t))
            .sum::<f64>()
            / (n as f64))
            .sqrt()
    };
    let rmse_reml = rmse(&reml_from_lo.report.eval(&x).unwrap());
    let rmse_under = rmse(&rep_under.eval(&x).unwrap());
    let rmse_over = rmse(&rep_over.eval(&x).unwrap());
    assert!(
        rmse_reml < rmse_under && rmse_reml < rmse_over,
        "REML RMSE ({rmse_reml}) must beat undersmoothed ({rmse_under}) and oversmoothed ({rmse_over})"
    );

    // 2. GCV and AICc automatic selection also find interior optimal lambdas beating extremes
    let gcv_res = model
        .fit(&params, &x, &y)
        .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1.0))
        .fit_auto_smooth(&AutoSmoothConfig::default().with_criterion(SmoothCriterion::Gcv))
        .unwrap();
    let rmse_gcv = rmse(&gcv_res.report.eval(&x).unwrap());
    assert!(rmse_gcv < rmse_under && rmse_gcv < rmse_over);

    let aicc_res = model
        .fit(&params, &x, &y)
        .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1.0))
        .fit_auto_smooth(&AutoSmoothConfig::default().with_criterion(SmoothCriterion::Aicc))
        .unwrap();
    let rmse_aicc = rmse(&aicc_res.report.eval(&x).unwrap());
    assert!(rmse_aicc < rmse_under && rmse_aicc < rmse_over);
}

#[test]
fn fellner_schall_semiparametric_poisson_peak_and_multi_penalty_gam() {
    // 1. Semiparametric PoissonCash fit: narrow Gaussian peak + unknown curved P-spline background
    let n = 80;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut seed = 77_331_u64;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let bg = 18.0 + 10.0 * (xi / 25.0).cos();
            let pk = 65.0 * (-0.5 * ((xi - 42.0) / 2.6).powi(2)).exp();
            det_poisson(bg + pk, &mut seed)
        })
        .collect();

    let sp = BSpline::cubic_uniform("bg_", 0.0, (n - 1) as f64, 16).unwrap();
    let pk = Gaussian::new("pk_");
    let model = sp.clone() + pk.clone();
    let mut params = model.make_params().unwrap();
    for cid in sp.coeffs() {
        params.set(cid, 18.0).unwrap().min(0.5).unwrap();
    }
    params.set(pk.amplitude(), 50.0).unwrap().min(0.0).unwrap();
    params
        .set(pk.center(), 41.0)
        .unwrap()
        .bounds(20.0, 60.0)
        .unwrap();
    params
        .set(pk.sigma(), 3.0)
        .unwrap()
        .bounds(0.8, 10.0)
        .unwrap();

    let auto_pois = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1.0))
        .fit_auto_smooth(&AutoSmoothConfig::default())
        .unwrap();
    assert!(auto_pois.report.converged());
    assert!((auto_pois.report.value(pk.center()).unwrap() - 42.0).abs() < 0.6);
    assert!((auto_pois.report.value(pk.sigma()).unwrap() - 2.6).abs() < 0.6);
    assert!(auto_pois.lambdas[0] > 1e-4);

    // 2. Multi-penalty additive GAM (K = 2 independent SmoothnessL2 penalties on a 2D input (u, v)):
    // f(u, v) = g_linear(u) + g_wiggly(v), where g_linear(u) = 1.5 * u has zero 2nd derivative
    // (so optimal lambda_u should be VERY LARGE) while g_wiggly(v) = sin(2*pi*v) has large
    // curvature (so optimal lambda_v should be MUCH SMALLER: lambda_u >> lambda_v)!
    let m = 64;
    let mut uv = Vec::with_capacity(m);
    let mut y_gam = Vec::with_capacity(m);
    let mut s2 = 909_101_u64;
    for i in 0..8 {
        for j in 0..8 {
            let u = (i as f64) / 7.0;
            let v = (j as f64) / 7.0;
            uv.push((u, v));
            y_gam.push(
                1.5 * u + (std::f64::consts::TAU * v).sin() + 0.08 * det_normal(&mut s2),
            );
        }
    }

    let sp_u = BSpline::cubic_uniform("su_", 0.0, 1.0, 10).unwrap();
    let sp_v = BSpline::cubic_uniform("sv_", 0.0, 1.0, 12).unwrap();
    let gam = Model::leaf(MapDomain::new(sp_u.clone(), |(u, _v): (f64, f64)| u))
        + Model::leaf(MapDomain::new(sp_v.clone(), |(_u, v): (f64, f64)| v));
    let mut gam_params = gam.make_params().unwrap();
    // Fix sv_c0 = 0 to remove the additive constant identifiability gauge between the two splines
    gam_params.set(sp_v.coeff(0), 0.0).unwrap().vary(false);

    let auto_gam = gam
        .fit(&gam_params, &uv, &y_gam)
        .prior(Prior::smoothness_l2(sp_u.coeffs(), 2, 1.0))
        .prior(Prior::smoothness_l2(sp_v.coeffs(), 2, 1.0))
        .fit_auto_smooth(&AutoSmoothConfig::default())
        .unwrap();
    assert!(auto_gam.report.converged());
    assert_eq!(auto_gam.lambdas.len(), 2);
    let lam_linear = auto_gam.lambdas[0];
    let lam_wiggly = auto_gam.lambdas[1];
    assert!(
        lam_linear > 50.0 * lam_wiggly,
        "expected linear coordinate lambda ({lam_linear}) >> wiggly coordinate lambda ({lam_wiggly})"
    );
}
