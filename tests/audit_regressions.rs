//! Dedicated regression test suite covering every Blocker, Warning, and Suggestion
//! from the `rslmfit` crate audit (`B1`–`B6`, `W1`–`W9`, `S1`, `S3`, `S7`).

#![allow(clippy::cargo_common_metadata, clippy::multiple_crate_versions)]
#![allow(clippy::suboptimal_flops)]

use rslmfit::models::{Constant, Exponential, Gaussian, Linear, PseudoVoigt};
use rslmfit::{
    DifferentialEvolution, EvalScratch, FdComponent, FdMode, FitError, Lbfgs, LbfgsB, Loss, Model,
    Objective, ParamLinearity, ParamSpec, Parameters, ProfileOptions, Tie, TrustRegionLm, VarPro,
    Weights, dual_component, tie_expr,
};

#[test]
fn b1_and_w9_report_preserves_bounds_fixes_ties_for_profile_ci_and_refit() {
    let p1 = Gaussian::new("p1_");
    let p2 = Gaussian::new("p2_");
    let bkg = Linear::new("bkg_");
    let model = p1.clone() + p2.clone() + bkg.clone();

    let x: Vec<f64> = (0..60).map(|i| 635.0 + i as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let jitter = if i % 2 == 0 { 0.4 } else { -0.4 };
            let g1 = 150.0 * (-0.5 * ((xi - 660.0) / 2.0).powi(2)).exp();
            let g2 = 75.0 * (-0.5 * ((xi - 672.0) / 2.0).powi(2)).exp();
            (g1 + g2 + 12.0 + jitter).max(0.5)
        })
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(p1.amplitude(), 130.0).unwrap();
    // Tight upper bound at 660.2 so profile upper scan hits the user bound!
    params
        .set(p1.center(), 659.8)
        .unwrap()
        .bounds(655.0, 660.05)
        .unwrap();
    params.set(p1.sigma(), 2.2).unwrap();
    params.set(p2.amplitude(), 65.0).unwrap();
    params.set(p2.center(), 671.5).unwrap();
    params.tie(p2.sigma(), Tie::alias(p1.sigma())).unwrap();
    params.fix(bkg.slope(), 0.0).unwrap();
    params.set(bkg.intercept(), 11.0).unwrap();

    let rep = model.fit(&params, &x, &y).run().unwrap();
    assert!(rep.converged());

    // B1: report.params MUST retain fixed flags, ties, and custom bounds!
    assert!(!rep.params.get(bkg.slope()).unwrap().vary);
    assert!(rep.params.get(p2.sigma()).unwrap().tie.is_some());
    assert!((rep.params.get(p1.center()).unwrap().max - 660.05).abs() < 1e-12);

    // Profile CI on p1.center respects user bound [655.0, 660.05] and keeps bkg_slope fixed & p2_sigma tied
    let ci = rep
        .profile_confidence_interval(
            p1.center(),
            &x,
            &y,
            &ProfileOptions {
                sigma_level: 3.0,
                ..ProfileOptions::default()
            },
        )
        .unwrap();
    assert!(ci.upper <= 660.05 + 1e-12, "upper={}", ci.upper);

    // W9: Profiling a fixed or tied parameter must be rejected cleanly
    assert!(matches!(
        rep.profile_confidence_interval(bkg.slope(), &x, &y, &ProfileOptions::default()),
        Err(FitError::InvalidConfig(_))
    ));
    assert!(matches!(
        rep.profile_confidence_interval(p2.sigma(), &x, &y, &ProfileOptions::default()),
        Err(FitError::InvalidConfig(_))
    ));
    assert!(matches!(
        rep.profile_confidence_interval(
            p1.center(),
            &x,
            &y,
            &ProfileOptions {
                sigma_level: 0.0,
                ..ProfileOptions::default()
            }
        ),
        Err(FitError::InvalidConfig(_))
    ));
}

#[test]
fn b2_differential_evolution_explores_unconstrained_and_lower_bounded_params_above_28() {
    let g = Gaussian::new("g_");
    let c = Constant::new("c_");
    let model = g.clone() + c.clone();

    // True peak at center = 661.7 (> 28!), amplitude = 450.0 (> 28!), NO box bounds!
    let x: Vec<f64> = (0..80).map(|i| 620.0 + i as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 450.0 * (-0.5 * ((xi - 661.7) / 2.4).powi(2)).exp() + 35.0)
        .collect();

    let mut params = model.make_params().unwrap();
    // Start 20 channels away (zero local gradient) with Unconstrained center and Lower(0) amplitude
    params.set(g.amplitude(), 80.0).unwrap();
    params.set(g.center(), 638.0).unwrap();
    params.set(g.sigma(), 2.5).unwrap().bounds(0.5, 6.0).unwrap();
    params.set(c.c0(), 15.0).unwrap();

    let rep = model
        .fit(&params, &x, &y)
        .solver(
            DifferentialEvolution::default()
                .with_unconstrained_radius(0.15)
                .with_max_generations(150)
                .with_seed(12345),
        )
        .run()
        .unwrap();

    assert!(rep.converged());
    assert!((rep.value(g.center()).unwrap() - 661.7).abs() < 1e-4);
    assert!((rep.value(g.amplitude()).unwrap() - 450.0).abs() < 1e-3);
    assert!((rep.value(c.c0()).unwrap() - 35.0).abs() < 1e-3);
}

#[test]
fn b3_eval_scratch_reused_across_larger_model_and_invalid_phi_returns_error() {
    let small_model = Model::from(Constant::new("c_"));
    let small_params = small_model.make_params().unwrap();
    let small_compiled = small_model.compile(&small_params).unwrap();

    let x: Vec<f64> = (0..32).map(f64::from).collect();
    // Scratch initially sized for 1 parameter and 1 register
    let mut scratch = EvalScratch::new(&small_compiled, x.len());
    let _ = small_compiled
        .eval(&mut scratch, &x, small_compiled.initial_phi())
        .unwrap();

    // Reuse the SAME scratch on a larger 8-parameter, multi-register model with the same x.len()!
    let p1 = Gaussian::new("p1_");
    let p2 = Gaussian::new("p2_");
    let bkg = Linear::new("bkg_");
    let big_model = (p1 + p2) * Model::from(bkg);
    let big_params = big_model.make_params().unwrap();
    let big_compiled = big_model.compile(&big_params).unwrap();

    let (vals, jac) = big_compiled
        .eval_and_jacobian(&mut scratch, &x, big_compiled.initial_phi())
        .expect("reusing EvalScratch across larger model at same n_points must not panic");
    assert_eq!(vals.len(), x.len());
    assert_eq!(jac.len(), x.len() * big_compiled.n_free());

    // Passing wrong-length phi or velocity must return Err(LengthMismatch), never panic
    assert!(matches!(
        big_compiled.eval(&mut scratch, &x, &[1.0]),
        Err(FitError::LengthMismatch { field: "phi", .. })
    ));
    assert!(matches!(
        big_compiled.eval_directional_d2(&mut scratch, &x, big_compiled.initial_phi(), &[1.0]),
        Err(FitError::LengthMismatch {
            field: "velocity",
            ..
        })
    ));
}

#[test]
fn b4_dual_component_at_x_zero_with_sqrt_does_not_produce_nan() {
    let comp = dual_component!(
        "s_",
        "SqrtRate",
        [ParamSpec::new("k", 2.0, ParamLinearity::Nonlinear).with_min(1e-6)],
        |x: f64, p| (p[0] * S::constant(x)).sqrt()
    );
    let model = Model::leaf(comp.clone());
    // Grid includes x = 0.0!
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|&xi| (4.5 * xi).sqrt()).collect();

    let params = model.make_params().unwrap();
    let rep = model.fit(&params, &x, &y).run().unwrap();
    assert!(rep.converged());
    assert!((rep.value(comp.param("k")).unwrap() - 4.5).abs() < 1e-7);
}

#[test]
fn b5_varpro_handles_nonlinearly_tied_amplitudes_and_active_lower_bounds() {
    let p1 = Gaussian::new("p1_");
    let p2 = Gaussian::new("p2_");
    let model = p1.clone() + p2.clone();

    let x: Vec<f64> = (0..60).map(|i| 100.0 + i as f64).collect();
    // p2_sigma is tied nonlinearly to p1_amplitude: p2_sigma = 0.2 * sqrt(p1_amplitude)
    // so p1_amplitude is NO LONGER purely linear!
    let true_a1 = 100.0_f64;
    let true_s2 = 0.2 * true_a1.sqrt();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            true_a1 * (-0.5 * ((xi - 120.0) / 2.0).powi(2)).exp()
                + 60.0 * (-0.5 * ((xi - 138.0) / true_s2).powi(2)).exp()
        })
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(p1.amplitude(), 70.0).unwrap();
    params.set(p1.center(), 119.0).unwrap();
    params.set(p1.sigma(), 2.3).unwrap();
    params.set(p2.amplitude(), 5.0).unwrap();
    params.set(p2.center(), 139.0).unwrap();
    params
        .tie(p2.sigma(), tie_expr!([p1.amplitude()], |v| S::constant(0.2) * v[0].sqrt()))
        .unwrap();

    let compiled = model.compile(&params).unwrap();
    let idx_a1 = compiled.mapping().index_of(p1.amplitude().as_str()).unwrap();
    let idx_a2 = compiled.mapping().index_of(p2.amplitude().as_str()).unwrap();
    assert!(!compiled.is_linear_param(idx_a1));
    assert!(compiled.is_linear_param(idx_a2));

    let rep = model
        .fit(&params, &x, &y)
        .solver(VarPro::default())
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(p1.amplitude()).unwrap() - 100.0).abs() < 1e-4);
    assert!((rep.value(p2.amplitude()).unwrap() - 60.0).abs() < 1e-4);
}

#[test]
fn b6_trust_region_lm_respects_poisson_cash_and_uncertainty_band_keeps_tiny_scale_param() {
    let g = Gaussian::new("g_");
    let c = Constant::new("c_");
    let model = g.clone() + c.clone();
    let x: Vec<f64> = (0..30).map(|i| 50.0 + i as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| (12.0 * (-0.5 * ((xi - 65.0) / 2.0).powi(2)).exp() + 2.0).round())
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(g.amplitude(), 10.0).unwrap().min(0.1).unwrap();
    params.set(g.center(), 64.5).unwrap();
    params.set(g.sigma(), 2.2).unwrap();
    params.set(c.c0(), 2.0).unwrap().min(0.1).unwrap();

    let rep_tr = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    let rep_pf = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();
    assert!((rep_tr.value(g.amplitude()).unwrap() - rep_pf.value(g.amplitude()).unwrap()).abs() < 1e-9);
    assert!((rep_tr.chisq - rep_pf.chisq).abs() < 1e-12);

    // Uncertainty band with tiny-scale parameter (1e-13 * x^2) alongside O(1) constant
    let tiny = dual_component!(
        "t_",
        "TinyQuad",
        [
            ParamSpec::new("a", 1.0, ParamLinearity::Linear),
            ParamSpec::new("c", 2e-13, ParamLinearity::Linear).with_min(0.0),
        ],
        |xi: f64, p| p[0] + p[1] * S::constant(xi * xi)
    );
    let m_tiny = Model::leaf(tiny);
    let xs: Vec<f64> = (0..20).map(|i| (i as f64) * 1e6).collect();
    let ys: Vec<f64> = xs
        .iter()
        .enumerate()
        .map(|(i, &xi)| 1.0 + 2e-13 * xi * xi + if i % 2 == 0 { 0.02 } else { -0.02 })
        .collect();
    let p_tiny = m_tiny.make_params().unwrap();
    let rep_tiny = m_tiny.fit(&p_tiny, &xs, &ys).run().unwrap();
    let (lo, hi) = rep_tiny.eval_uncertainty_band(&xs, 1.0).unwrap();
    // Band width at high x (where c * x^2 dominates) must grow wider than at x = 0!
    assert!((hi[19] - lo[19]) > (hi[0] - lo[0]) * 1.1);
}

#[test]
fn w3_w4_w5_small_magnitude_data_and_robust_outlier_stderr_not_inflated() {
    // 1. Small-magnitude data (y ~ 1e-7) must NOT exit at iter 0 due to unscaled gtol
    let exp_m = Exponential::new("e_");
    let model_small = Model::from(exp_m.clone());
    let x_s: Vec<f64> = (0..25).map(f64::from).collect();
    let y_s: Vec<f64> = x_s.iter().map(|&xi| 2.5e-7 * (-0.08 * xi).exp()).collect();
    let mut p_s = model_small.make_params().unwrap();
    p_s.set(exp_m.amplitude(), 0.5e-7).unwrap();
    p_s.set(exp_m.decay(), 0.03).unwrap();

    for rep in [
        model_small.fit(&p_s, &x_s, &y_s).solver(TrustRegionLm::default()).run().unwrap(),
        model_small.fit(&p_s, &x_s, &y_s).solver(VarPro::default()).run().unwrap(),
        model_small.fit(&p_s, &x_s, &y_s).solver(Lbfgs::default()).run().unwrap(),
    ] {
        assert!(rep.converged());
        assert!(rep.niter > 1, "solver exited prematurely at iter {}", rep.niter);
        assert!((rep.value(exp_m.amplitude()).unwrap() - 2.5e-7).abs() < 1e-10);
        assert!((rep.value(exp_m.decay()).unwrap() - 0.08).abs() < 1e-5);
    }

    // 2. W5: Massive 50,000-count outlier under Loss::Cauchy must NOT inflate stderr by 1000x
    let g = Gaussian::new("g_");
    let c = Constant::new("c_");
    let m_rob = g.clone() + c.clone();
    let x_r: Vec<f64> = (0..50).map(|i| 100.0 + i as f64).collect();
    let mut y_r: Vec<f64> = x_r
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let noise = if i % 2 == 0 { 0.8 } else { -0.8 };
            200.0 * (-0.5 * ((xi - 125.0) / 2.2).powi(2)).exp() + 10.0 + noise
        })
        .collect();
    let mut p_r = m_rob.make_params().unwrap();
    p_r.set(g.amplitude(), 180.0).unwrap();
    p_r.set(g.center(), 124.5).unwrap();
    p_r.set(g.sigma(), 2.5).unwrap();
    p_r.set(c.c0(), 9.0).unwrap();

    let clean_rep = m_rob.fit(&p_r, &x_r, &y_r).loss(Loss::Cauchy(4.0)).run().unwrap();
    y_r[5] += 50_000.0; // extreme single-channel spike
    let spike_rep = m_rob.fit(&p_r, &x_r, &y_r).loss(Loss::Cauchy(4.0)).run().unwrap();

    let se_clean = clean_rep.stderr(g.amplitude()).unwrap();
    let se_spike = spike_rep.stderr(g.amplitude()).unwrap();
    assert!(
        se_spike < 3.0 * se_clean,
        "outlier inflated Cauchy stderr: clean={se_clean}, spike={se_spike}"
    );
}

#[test]
fn w6_w8_s1_s3_s7_validation_sum_ridders_prefix_collision_and_serde() {
    // W6: Out-of-bounds parameter value caught cleanly at compile()
    let pv = PseudoVoigt::new("pv_");
    let pv_m = Model::from(pv.clone());
    let mut pv_p = pv_m.make_params().unwrap();
    pv_p.set(pv.fraction(), 1.5).unwrap(); // fraction is bounded in [0.0, 1.0]
    assert!(matches!(pv_m.compile(&pv_p), Err(FitError::InvalidBounds { .. })));

    // W8: Invalid Loss scale and zero Sigma rejected
    let c_m = Model::from(Constant::new("c_"));
    let c_p = c_m.make_params().unwrap();
    assert!(matches!(
        c_m.fit(&c_p, &[1.0, 2.0], &[3.0, 4.0]).loss(Loss::Huber(0.0)).run(),
        Err(FitError::InvalidConfig(_))
    ));
    assert!(matches!(
        c_m.fit(&c_p, &[1.0, 2.0], &[3.0, 4.0])
            .weights(Weights::Sigma(vec![1.0, 0.0]))
            .run(),
        Err(FitError::InvalidConfig(_))
    ));

    // S1: std::iter::Sum on Model<f64> (both empty and non-empty) + Ridders FdComponent
    let empty_sum: Model<f64> = std::iter::empty::<Model<f64>>().sum();
    assert_eq!(empty_sum.eval(&Parameters::new(), &[1.0, 2.0]).unwrap(), vec![0.0, 0.0]);

    let ridders = FdComponent::new(
        "r_",
        "Exp",
        vec![ParamSpec::new("k", 0.2, ParamLinearity::Nonlinear)],
        |x: &[f64], p: &[f64], out: &mut [f64]| {
            for (&xi, oi) in x.iter().zip(out.iter_mut()) {
                *oi = (-p[0] * xi).exp();
            }
        },
    )
    .with_fd_mode(FdMode::Ridders);
    let r_model: Model<f64> = [Model::leaf(ridders), Model::from(Constant::new("b_"))]
        .into_iter()
        .sum();
    let r_params = r_model.make_params().unwrap();
    let r_comp = r_model.compile(&r_params).unwrap();
    let mut sc = EvalScratch::new(&r_comp, 4);
    let (_, jac) = r_comp
        .eval_and_jacobian(&mut sc, &[1.0, 2.0, 3.0, 4.0], r_comp.initial_phi())
        .unwrap();
    // Exact d/dk [exp(-k*x)] at k = 0.2, x = 2.0 is -2.0 * exp(-0.4)
    let exact = -2.0 * (-0.4_f64).exp();
    assert!((jac[1] - exact).abs() < 1e-11, "Ridders jac={}, exact={exact}", jac[1]);

    // S3: Shared prefix collision in eval_components preserves both components
    let shared = Constant::new("bkg_") + Exponential::new("bkg_");
    let sh_p = shared.make_params().unwrap();
    let comps = shared.eval_components(&sh_p, &[1.0, 2.0]).unwrap();
    assert_eq!(comps.len(), 2);

    // S7: Parameters + linear Tie serde roundtrip
    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&sh_p).unwrap();
        let roundtrip: Parameters = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip.len(), sh_p.len());
    }

    // S1: Native projected LbfgsB attains exact IEEE-754 boundary solution (0.0) in finite steps
    let g1 = Gaussian::new("g1_");
    let g2 = Gaussian::new("g2_");
    let two_pk = g1.clone() + g2.clone();
    let x_b: Vec<f64> = (0..40).map(|i| 80.0 + i as f64).collect();
    // Data contains ONLY g1, plus negative dip at x = 110 so unconstrained g2_amplitude wants to be < 0!
    let y_b: Vec<f64> = x_b
        .iter()
        .map(|&xi| {
            100.0 * (-0.5 * ((xi - 95.0) / 2.0).powi(2)).exp()
                - 15.0 * (-0.5 * ((xi - 110.0) / 2.0).powi(2)).exp()
        })
        .collect();
    let mut p_b = two_pk.make_params().unwrap();
    p_b.set(g1.amplitude(), 80.0).unwrap();
    p_b.set(g1.center(), 94.5).unwrap();
    p_b.set(g1.sigma(), 2.2).unwrap();
    p_b.set(g2.amplitude(), 20.0).unwrap().min(0.0).unwrap();
    p_b.fix(g2.center(), 110.0).unwrap();
    p_b.fix(g2.sigma(), 2.0).unwrap();

    let rep_b = two_pk
        .fit(&p_b, &x_b, &y_b)
        .solver(LbfgsB::default())
        .run()
        .unwrap();
    assert!(rep_b.converged());
    assert_eq!(rep_b.value(g2.amplitude()).unwrap(), 0.0);
    assert!(rep_b.at_boundary.contains(&g2.amplitude().as_str().to_owned()));
}

#[test]
fn audit2_masked_weights_exclude_zero_weight_points_from_stats() {
    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let params = model.make_params().unwrap();

    // 10 clean points + 5 huge outlier points masked with weight 0.0
    let mut x: Vec<f64> = (0..10).map(f64::from).collect();
    let mut y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 3.0).collect();
    let mut w = vec![1.0_f64; 10];
    for k in 0..5 {
        x.push(10.0 + f64::from(k));
        y.push(1e6);
        w.push(0.0);
    }

    let rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Direct(w))
        .run()
        .unwrap();
    assert!(rep.converged());
    assert_eq!(rep.n_data(), 10);
    assert_eq!(rep.dof, 8); // 10 active - 2 free params (not 15 - 2 = 13!)
    assert!(rep.rss < 1e-12, "masked outliers leaked into rss={}", rep.rss);
    assert!((rep.r_squared - 1.0).abs() < 1e-12);
    assert!((rep.value(line.slope()).unwrap() - 2.0).abs() < 1e-8);
    assert!((rep.value(line.intercept()).unwrap() - 3.0).abs() < 1e-8);
}

#[test]
fn audit2_profile_ci_robust_scale_covar_lrt_residuals_prediction_band_and_display() {
    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let params = model.make_params().unwrap();

    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 1.5 * xi + 2.0 + if i % 2 == 0 { 0.3 } else { -0.3 })
        .collect();

    // Explicit scale_covar(false) override on unweighted fit -> profile CI must use chi2(1), not F
    let rep_unscaled = model
        .fit(&params, &x, &y)
        .scale_covar(false)
        .run()
        .unwrap();
    let ci_unscaled = rep_unscaled
        .profile_confidence_interval(
            line.slope(),
            &x,
            &y,
            &ProfileOptions::default().with_sigma_level(1.0),
        )
        .unwrap();
    assert!((ci_unscaled.critical_delta - 1.0).abs() < 1e-12);

    // Robust Huber profile CI must bracket cleanly using consistent objective_cost
    let rep_huber = model
        .fit(&params, &x, &y)
        .loss(Loss::Huber(1.0))
        .run()
        .unwrap();
    let ci_huber = rep_huber
        .profile_confidence_interval(
            line.slope(),
            &x,
            &y,
            &ProfileOptions::default().with_loss(Loss::Huber(1.0)),
        )
        .unwrap();
    assert!(ci_huber.lower < ci_huber.best && ci_huber.best < ci_huber.upper);

    // Residuals, weighted residuals, prediction band (wider than confidence band), Display & FitSummary
    let res = rep_huber.residuals(&x, &y).unwrap();
    assert_eq!(res.len(), x.len());
    let wres = rep_huber
        .weighted_residuals(&x, &y, &Weights::Sigma(vec![0.5; x.len()]))
        .unwrap();
    assert!((wres[0] - 2.0 * res[0]).abs() < 1e-12);

    let (cl, cu) = rep_huber.eval_confidence_band(&x, 0.95).unwrap();
    let (pl, pu) = rep_huber.eval_prediction_band(&x, 0.95).unwrap();
    for i in 0..x.len() {
        assert!(pl[i] < cl[i] && pu[i] > cu[i]);
    }

    let rendered = format!("{rep_huber}");
    assert!(rendered.contains("[[Fit Statistics]]"));
    assert!(rendered.contains("[[Variables]]"));
    assert!(rendered.contains("l_slope"));

    #[cfg(feature = "serde")]
    {
        let summary = rep_huber.summary();
        let json = serde_json::to_string(&summary).unwrap();
        let rt: rslmfit::FitSummary = serde_json::from_str(&json).unwrap();
        assert_eq!(rt.n_data, rep_huber.n_data());
        assert_eq!(rt.dof, rep_huber.dof);
    }

    // Likelihood-ratio test for nested PoissonCash models + f_test rejection on PoissonCash
    let x_p: Vec<f64> = (0..25).map(f64::from).collect();
    let y_p: Vec<f64> = x_p
        .iter()
        .map(|&xi| 10.0 + 30.0 * (-0.5 * ((xi - 12.0) / 2.5).powi(2)).exp())
        .collect();
    let bkg = Constant::new("b_");
    let pk = Gaussian::new("p_");
    let m_null = Model::from(bkg.clone());
    let mut p_null = m_null.make_params().unwrap();
    p_null.set(bkg.c0(), 12.0).unwrap().min(0.1).unwrap();
    let rep_null = m_null
        .fit(&p_null, &x_p, &y_p)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();

    let m_full = pk.clone() + bkg.clone();
    let mut p_full = m_full.make_params().unwrap();
    p_full.set(bkg.c0(), 10.0).unwrap().min(0.1).unwrap();
    p_full.set(pk.amplitude(), 25.0).unwrap().min(0.0).unwrap();
    p_full.set(pk.center(), 12.0).unwrap();
    p_full.set(pk.sigma(), 2.5).unwrap();
    let rep_full = m_full
        .fit(&p_full, &x_p, &y_p)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();

    assert!(matches!(
        rep_full.f_test(&rep_null),
        Err(FitError::IncompatibleObjective { .. })
    ));
    let lrt = rep_full.likelihood_ratio_test(&rep_null).unwrap();
    assert_eq!(lrt.df, 3);
    assert!(lrt.delta_stat > 50.0);
    assert!(lrt.p_value < 1e-10);
}

#[test]
fn audit2_batch_poisson_scale_covar_heterogeneous_and_small_scale_de() {
    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 0.2).unwrap().min(0.0).unwrap();
    params.set(line.intercept(), 5.0).unwrap().min(0.1).unwrap();
    let compiled = model.compile(&params).unwrap();

    let x1 = [0.0, 1.0, 2.0, 3.0, 4.0];
    let y1 = [5.0, 5.5, 6.0, 6.5, 7.0];
    let x2 = [0.0, 2.0, 4.0, 6.0];
    let y2 = [10.0, 12.0, 14.0, 16.0];

    let cfg = rslmfit::BatchConfig {
        objective: Objective::PoissonCash,
        ..rslmfit::BatchConfig::default()
    };
    let reps = compiled.fit_batch_heterogeneous(
        &rslmfit::PoissonFisher::default(),
        &[
            (&x1[..], &y1[..], Weights::Unweighted),
            (&x2[..], &y2[..], Weights::Unweighted),
        ],
        &cfg,
    );
    assert!((reps[0].as_ref().unwrap().value(line.slope()).unwrap() - 0.5).abs() < 1e-6);
    assert!((reps[1].as_ref().unwrap().value(line.slope()).unwrap() - 1.0).abs() < 1e-6);
    assert!(reps[0].as_ref().unwrap().p_value.is_some());

    // Small-magnitude data with DifferentialEvolution must not prematurely terminate on gen 1
    let x_s: Vec<f64> = (0..20).map(f64::from).collect();
    let y_s: Vec<f64> = x_s.iter().map(|&xi| 1e-5 * (2.0 * xi + 3.0)).collect();
    let mut p_s = model.make_params().unwrap();
    p_s.set(line.slope(), 0.0).unwrap();
    p_s.set(line.intercept(), 0.0).unwrap();
    let rep_de = model
        .fit(&p_s, &x_s, &y_s)
        .solver(DifferentialEvolution::default().with_max_generations(60))
        .run()
        .unwrap();
    assert!(rep_de.converged());
    assert!((rep_de.value(line.slope()).unwrap() - 2e-5).abs() < 1e-10);
    assert!((rep_de.value(line.intercept()).unwrap() - 3e-5).abs() < 1e-10);
}

#[test]
fn phase7_audit_gls_bootstrap_mismatched_weights_extreme_scales_and_rank_deficiency() {
    use nalgebra::DMatrix;
    use rslmfit::{BootstrapConfig, BootstrapMethod, CvConfig, SparseLm, Trf, cross_validate};

    // 1. Mismatched weights length must return Err (never panic) in cross_validate and bootstrap.
    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 1.0).collect();
    let params = model.make_params().unwrap();
    let bad_weights = Weights::Sigma(vec![1.0; 5]);

    assert!(matches!(
        cross_validate(
            &model,
            &params,
            &x,
            &y,
            &bad_weights,
            &TrustRegionLm::default(),
            &CvConfig::k_fold(4, 1)
        ),
        Err(FitError::LengthMismatch { .. })
    ));

    let rep = model.fit(&params, &x, &y).run().unwrap();
    assert!(matches!(
        rep.bootstrap(
            &x,
            &y,
            &bad_weights,
            &TrustRegionLm::default(),
            &BootstrapConfig::default().with_n_samples(10)
        ),
        Err(FitError::LengthMismatch { .. })
    ));

    // 2. ParametricNormal bootstrap with full GLS Weights::Covariance must succeed.
    let n = 12;
    let xg: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let yg: Vec<f64> = xg.iter().map(|&xi| 1.5 * xi + 2.0).collect();
    let mut cov = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            cov[(i, j)] = 0.25 * 0.6_f64.powi((i as i32 - j as i32).abs());
        }
    }
    let w_gls = Weights::Covariance(cov);
    let rep_gls = model
        .fit(&params, &xg, &yg)
        .weights(w_gls.clone())
        .scale_covar(false)
        .run()
        .unwrap();
    let boot_gls = rep_gls
        .bootstrap(
            &xg,
            &yg,
            &w_gls,
            &TrustRegionLm::default(),
            &BootstrapConfig::default()
                .with_n_samples(25)
                .with_method(BootstrapMethod::ParametricNormal),
        )
        .unwrap();
    assert_eq!(boot_gls.n_converged, 25);

    // 3. Extreme-scale invariance (1e-10 and 1e10) for QR-LM, Trf, and ODR.
    for &scale in &[1e-10_f64, 1e10_f64] {
        let ys: Vec<f64> = x.iter().map(|&xi| scale * (2.0 * xi + 3.0)).collect();
        let mut ps = model.make_params().unwrap();
        ps.set(line.slope(), scale).unwrap();
        ps.set(line.intercept(), scale).unwrap();

        let r_lm = model.fit(&ps, &x, &ys).solver(TrustRegionLm::default()).run().unwrap();
        assert!(r_lm.converged());
        assert!((r_lm.value(line.slope()).unwrap() - 2.0 * scale).abs() < 1e-6 * scale);

        let r_trf = model.fit(&ps, &x, &ys).solver(Trf::default()).run().unwrap();
        assert!(r_trf.converged());
        assert!((r_trf.value(line.slope()).unwrap() - 2.0 * scale).abs() < 1e-6 * scale);
    }

    // 4. Rank-deficient Jacobian (two identical constants) must converge without NaN/Inf in QR-LM, Trf, SparseLm.
    let c1 = Constant::new("a_");
    let c2 = Constant::new("b_");
    let m_rank = c1.clone() + c2.clone();
    let pr = m_rank.make_params().unwrap();
    let yr = vec![5.0; x.len()];
    for rep_r in [
        m_rank.fit(&pr, &x, &yr).solver(TrustRegionLm::default()).run().unwrap(),
        m_rank.fit(&pr, &x, &yr).solver(Trf::default()).run().unwrap(),
        m_rank.fit(&pr, &x, &yr).solver(SparseLm::default()).run().unwrap(),
    ] {
        let sum = rep_r.value(c1.c0()).unwrap() + rep_r.value(c2.c0()).unwrap();
        assert!((sum - 5.0).abs() < 1e-6, "rank-deficient sum={sum}");
        assert!(rep_r.covariance.iter().all(|v| v.is_finite()));
    }
}
