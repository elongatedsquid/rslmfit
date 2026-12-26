//! Audit 2 Milestone 3 tests: Trf, LbfgsB, VarPro, NelderMead, Lbfgs, and DifferentialEvolution.

use nalgebra::DMatrix;
use rslmfit::bootstrap::{BootstrapConfig, BootstrapMethod};
use rslmfit::mcmc::{EnsembleSampler, McmcConfig};
use rslmfit::models::{BSpline, Constant, Exponential, Gaussian, Linear, Lorentzian};
use rslmfit::{
    CovarianceMode, DifferentialEvolution, FitBuilder, FitError, Lbfgs, LbfgsB, Loss, Model,
    NelderMead, Objective, Prior, Trf, TrustRegionLm, VarPro, Weights,
};

/// B5 (T12): Trf and LbfgsB active-bound covariance zeroing and bound preservation
/// in downstream MCMC and bootstrap.
#[test]
fn b5_trf_and_lbfgsb_active_bound_covariance_and_downstream_bounds() {
    let x: Vec<f64> = (0..30).map(|i| f64::from(i) * 0.2).collect();
    // True signal has slope = -0.5, intercept = 2.0, but we bound slope >= 0.0
    // so slope MUST pin at exact 0.0.
    let y: Vec<f64> = x.iter().map(|&xi| (-0.5_f64).mul_add(xi, 2.0)).collect();

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 0.5).unwrap();
    params.get_mut(line.slope()).unwrap().min(0.0).unwrap();
    params.set(line.intercept(), 1.0).unwrap();

    for (name, rep) in [
        (
            "Trf",
            FitBuilder::new(model.clone(), &params, &x, &y)
                .solver(Trf::default())
                .covariance_mode(CovarianceMode::Conditional)
                .run()
                .unwrap(),
        ),
        (
            "LbfgsB",
            FitBuilder::new(model, &params, &x, &y)
                .solver(LbfgsB::default())
                .covariance_mode(CovarianceMode::Conditional)
                .run()
                .unwrap(),
        ),
    ] {
        assert!(
            rep.value(line.slope()).unwrap().abs() <= 1e-12,
            "{name} should pin slope at exact 0.0, got {}",
            rep.value(line.slope()).unwrap()
        );
        assert!(
            rep.at_boundary.iter().any(|n| n == line.slope().as_str()),
            "{name} should report slope in at_boundary"
        );
        assert!(
            rep.stderr(line.slope()).unwrap() <= 1e-12,
            "{name} active-bound slope stderr should be 0.0, got {}",
            rep.stderr(line.slope()).unwrap()
        );
        // Downstream MCMC MUST respect slope >= 0.0!
        let sampler = EnsembleSampler::new(
            McmcConfig::default()
                .with_n_walkers(12)
                .with_burn_in(30)
                .with_n_steps(40)
                .with_seed(42),
        );
        let chain = sampler
            .sample(&rep, &x, &y, &Weights::Unweighted, Loss::Linear, &[])
            .unwrap();
        let slope_idx = chain
            .param_names
            .iter()
            .position(|n| n == line.slope().as_str())
            .unwrap();
        assert!(
            chain.samples.iter().all(|row| row[slope_idx] >= 0.0),
            "{name} -> MCMC violated lower bound slope >= 0.0! min={}",
            chain
                .samples
                .iter()
                .map(|r| r[slope_idx])
                .fold(f64::INFINITY, f64::min)
        );

        // Downstream Bootstrap MUST respect slope >= 0.0!
        let bs = rep
            .bootstrap(
                &x,
                &y,
                &Weights::Unweighted,
                &TrustRegionLm::default(),
                &BootstrapConfig {
                    n_samples: 12,
                    method: BootstrapMethod::Residual,
                    confidence: 0.95,
                    seed: 7,
                    ..BootstrapConfig::default()
                },
            )
            .unwrap();
        let lo = bs.summaries[line.slope().as_str()].ci_lower;
        assert!(
            lo >= -1e-12,
            "{name} -> Bootstrap violated lower bound slope >= 0.0! lo={lo}"
        );
    }
}

/// W1 & F5 (T13): VarPro with subtree separability `(env * peak) + bkg`,
/// GLS `Weights::Covariance`, quadratic `Prior`s, and linear param starting at bound.
#[test]
fn w1_f5_varpro_subtree_gls_priors_and_bound_start() {
    let x: Vec<f64> = (0..80)
        .map(|i| 0.1_f64.mul_add(f64::from(i), -4.0))
        .collect();

    // 1. Subtree separability: (exp * lorentzian) + constant (identifiable!)
    let env = Exponential::new("e_");
    let peak = Lorentzian::new("l_");
    let bkg = Constant::new("b_");
    let model = (Model::leaf(env.clone()) * Model::leaf(peak.clone())) + Model::leaf(bkg.clone());
    let mut p_true = model.make_params().unwrap();
    p_true.set(env.amplitude(), 1.0).unwrap();
    p_true.get_mut(env.amplitude()).unwrap().vary(false);
    p_true.set(env.decay(), 0.2).unwrap();
    p_true.set(peak.amplitude(), 8.0).unwrap();
    p_true.set(peak.center(), 0.5).unwrap();
    p_true.set(peak.gamma(), 0.7).unwrap();
    p_true.set(bkg.c0(), 1.5).unwrap();
    let y = model.eval(&p_true, &x).unwrap();

    // Check that compiled model detects peak.amplitude and bkg.c0 as linear even with Mul!
    let mut p0 = p_true.clone();
    p0.set(peak.amplitude(), 1e-10).unwrap();
    p0.get_mut(peak.amplitude()).unwrap().min(0.0).unwrap(); // terrible near-bound start!
    p0.set(bkg.c0(), -100.0).unwrap();
    p0.set(peak.center(), 0.2).unwrap();
    p0.set(peak.gamma(), 1.0).unwrap();
    p0.set(env.decay(), 0.1).unwrap();

    let compiled = model.compile(&p0).unwrap();
    let peak_amp_idx = compiled
        .mapping()
        .index_of(peak.amplitude().as_str())
        .unwrap();
    let bkg_c_idx = compiled.mapping().index_of(bkg.c0().as_str()).unwrap();
    assert!(
        compiled.is_linear_param(peak_amp_idx),
        "peak.amplitude should be detected as linear in (env * peak) + bkg"
    );
    assert!(
        compiled.is_linear_param(bkg_c_idx),
        "bkg.c should be detected as linear in (env * peak) + bkg"
    );

    let rep = FitBuilder::new(model, &p0, &x, &y)
        .solver(VarPro::default())
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!(
        (rep.value(peak.amplitude()).unwrap() - 8.0).abs() < 1e-5,
        "amp={} bkg={} center={} gamma={} decay={} cost={} term={:?}",
        rep.value(peak.amplitude()).unwrap(),
        rep.value(bkg.c0()).unwrap(),
        rep.value(peak.center()).unwrap(),
        rep.value(peak.gamma()).unwrap(),
        rep.value(env.decay()).unwrap(),
        rep.objective_cost(),
        rep.termination
    );
    assert!((rep.value(bkg.c0()).unwrap() - 1.5).abs() < 1e-5);
    assert!((rep.value(peak.center()).unwrap() - 0.5).abs() < 1e-5);

    // 2. VarPro with GLS covariance and SmoothnessL2 + Gaussian priors matches TrustRegionLm
    let spline = BSpline::uniform("s_", -4.0, 4.0, 5, 3).unwrap();
    let peak2 = Gaussian::new("p_");
    let m2 = Model::leaf(spline.clone()) + Model::leaf(peak2.clone());
    let mut p2_true = m2.make_params().unwrap();
    for (j, cid) in spline.coeffs().iter().enumerate() {
        p2_true
            .set(cid.as_str(), 0.1_f64.mul_add(j as f64, 1.0))
            .unwrap();
    }
    p2_true.set(peak2.amplitude(), 5.0).unwrap();
    p2_true.set(peak2.center(), 0.3).unwrap();
    p2_true.set(peak2.sigma(), 0.6).unwrap();
    let y2 = m2.eval(&p2_true, &x).unwrap();

    // Build non-diagonal SPD covariance matrix
    let n = x.len();
    let mut cov = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            cov[(i, j)] = 0.04 * (0.3_f64).powi((i as i32 - j as i32).abs());
        }
    }
    let priors = vec![
        Prior::SmoothnessL2 {
            params: spline
                .coeffs()
                .iter()
                .map(|id| id.as_str().to_string())
                .collect(),
            order: 2,
            lambda: 10.0,
        },
        Prior::Gaussian {
            param: peak2.center().as_str().to_string(),
            mean: 0.3,
            sigma: 0.5,
        },
    ];

    let mut p2_init = p2_true.clone();
    for cid in spline.coeffs() {
        p2_init.set(cid, 50.0).unwrap();
    }
    p2_init.set(peak2.amplitude(), 0.01).unwrap();
    p2_init
        .get_mut(peak2.amplitude())
        .unwrap()
        .min(0.0)
        .unwrap();
    p2_init.set(peak2.center(), 0.0).unwrap();
    p2_init.set(peak2.sigma(), 1.0).unwrap();

    let rep_vp = FitBuilder::new(m2.clone(), &p2_init, &x, &y2)
        .weights(Weights::Covariance(cov.clone()))
        .priors(priors.clone())
        .solver(VarPro::default())
        .run()
        .unwrap();
    // Compare VarPro (from terrible 50.0/0.01 start) against TrustRegionLm (from a mild start)
    let mut p2_mild = p2_true.clone();
    p2_mild.set(peak2.center(), 0.2).unwrap();
    p2_mild.set(peak2.sigma(), 0.8).unwrap();
    let rep_lm = FitBuilder::new(m2, &p2_mild, &x, &y2)
        .weights(Weights::Covariance(cov))
        .priors(priors)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();

    assert!(rep_vp.converged());
    assert!(
        (rep_vp.objective_cost() - rep_lm.objective_cost()).abs() < 1e-6,
        "VarPro with GLS + priors cost ({}) should match TrustRegionLm ({})",
        rep_vp.objective_cost(),
        rep_lm.objective_cost()
    );
}

/// W3 (T17): 1D Nelder-Mead must not collapse its simplex on shrink (`sigma != 0`).
#[test]
fn w3_nelder_mead_1d_converges_without_collapse() {
    let x: Vec<f64> = (0..25).map(|i| f64::from(i) * 0.2).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 3.7_f64.mul_add(xi, 1.0)).collect();

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let mut params = model.make_params().unwrap();
    // Single free parameter: p == 1!
    params.set(line.slope(), 0.0).unwrap();
    params.set(line.intercept(), 1.0).unwrap();
    params.get_mut(line.intercept()).unwrap().vary(false);

    let rep = FitBuilder::new(model, &params, &x, &y)
        .solver(NelderMead::default().with_tolerances(1e-12, 1e-10))
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!(
        (rep.value(line.slope()).unwrap() - 3.7).abs() < 1e-6,
        "1D NelderMead failed to converge: got {}",
        rep.value(line.slope()).unwrap()
    );
}

/// W18 (T18): Lbfgs/LbfgsB with GLS, extended objectives, and zero-weight masking on Poisson.
#[test]
fn w18_lbfgs_gls_and_zero_weight_masking_on_count_objectives() {
    let x: Vec<f64> = (0..12).map(f64::from).collect();
    let mut y: Vec<f64> = x.iter().map(|&xi| 10.0 * (-xi / 5.0).exp()).collect();
    // Corrupt index 5 with a massive outlier and mask it with weight = 0.0
    y[5] = 1e6;
    let mut w = vec![1.0; x.len()];
    w[5] = 0.0;

    let c = Exponential::new("e_");
    let model = Model::leaf(c.clone());
    let mut params = model.make_params().unwrap();
    params.set(c.amplitude(), 5.0).unwrap();
    params.get_mut(c.amplitude()).unwrap().min(1e-3).unwrap();
    params.set(c.decay(), 3.0).unwrap();

    let rep_pois = FitBuilder::new(model, &params, &x, &y)
        .weights(Weights::Direct(w))
        .objective(Objective::PoissonCash)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(rep_pois.converged());
    assert!(
        (rep_pois.value(c.amplitude()).unwrap() - 10.0).abs() < 1e-3,
        "Masked PoissonCash should ignore weight=0 outlier, got amp={}",
        rep_pois.value(c.amplitude()).unwrap()
    );

    // Lbfgs on GLS with correlated covariance
    let n = 10_u32;
    let xl: Vec<f64> = (0..n).map(f64::from).collect();
    let yl: Vec<f64> = xl.iter().map(|&xi| 2.0_f64.mul_add(xi, 1.0)).collect();
    let n_u = n as usize;
    let mut cov = DMatrix::<f64>::zeros(n_u, n_u);
    for i in 0..n_u {
        for j in 0..n_u {
            cov[(i, j)] = (0.5_f64).powi((i as i32 - j as i32).abs());
        }
    }
    let line = Linear::new("l_");
    let ml = Model::leaf(line.clone());
    let mut pl = ml.make_params().unwrap();
    pl.set(line.slope(), 0.5).unwrap();
    pl.set(line.intercept(), 0.0).unwrap();
    let rep_lbfgs = FitBuilder::new(ml, &pl, &xl, &yl)
        .weights(Weights::Covariance(cov))
        .solver(Lbfgs::default())
        .run()
        .unwrap();
    assert!(rep_lbfgs.converged());
    assert!((rep_lbfgs.value(line.slope()).unwrap() - 2.0).abs() < 1e-5);
}

/// M9: DifferentialEvolution validates hyperparameters.
#[test]
fn m9_diff_evol_validates_hyperparameters() {
    let x = [0.0, 1.0, 2.0, 3.0];
    let y = [1.0, 3.0, 5.0, 7.0];
    let line = Linear::new("l_");
    let model = Model::leaf(line);
    let params = model.make_params().unwrap();

    let bad_f = DifferentialEvolution {
        mutation_factor: -0.5,
        ..DifferentialEvolution::default()
    };
    let err = FitBuilder::new(model.clone(), &params, &x, &y)
        .solver(bad_f)
        .run()
        .unwrap_err();
    assert!(matches!(err, FitError::InvalidConfig(_)));

    let bad_cr = DifferentialEvolution {
        crossover_prob: 1.5,
        ..DifferentialEvolution::default()
    };
    let err = FitBuilder::new(model, &params, &x, &y)
        .solver(bad_cr)
        .run()
        .unwrap_err();
    assert!(matches!(err, FitError::InvalidConfig(_)));
}

#[test]
fn covariance_mode_unconstrained_vs_conditional_at_and_away_from_bounds() {
    let x: Vec<f64> = (0..30).map(|i| f64::from(i) * 0.2).collect();
    // True slope is -0.5, bounded >= 0.0 -> pins at 0.0.
    let y: Vec<f64> = x.iter().map(|&xi| (-0.5_f64).mul_add(xi, 2.0)).collect();

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 0.5).unwrap().min(0.0).unwrap();
    params.set(line.intercept(), 1.0).unwrap();

    let rep_unc = FitBuilder::new(model.clone(), &params, &x, &y)
        .solver(Trf::default())
        .run()
        .unwrap();
    let rep_cond = FitBuilder::new(model.clone(), &params, &x, &y)
        .solver(Trf::default())
        .covariance_mode(CovarianceMode::Conditional)
        .run()
        .unwrap();

    assert_eq!(rep_unc.covariance_mode(), CovarianceMode::Unconstrained);
    assert_eq!(rep_cond.covariance_mode(), CovarianceMode::Conditional);
    assert!(
        rep_unc
            .at_boundary
            .iter()
            .any(|n| n == line.slope().as_str())
    );
    assert_eq!(rep_unc.params.get(line.slope()).unwrap().min, 0.0);
    assert!(rep_unc.stderr(line.slope()).unwrap() > 1e-3);
    assert!(rep_cond.stderr(line.slope()).unwrap() <= 1e-12);
    assert!(
        rep_unc.stderr(line.intercept()).unwrap() > rep_cond.stderr(line.intercept()).unwrap(),
        "unconstrained mode should widen correlated intercept stderr"
    );

    // Downstream MCMC on an unconstrained-covariance report still respects original bounds.
    let chain = EnsembleSampler::new(
        McmcConfig::default()
            .with_n_walkers(12)
            .with_burn_in(20)
            .with_n_steps(40)
            .with_seed(42),
    )
    .sample(&rep_unc, &x, &y, &Weights::Unweighted, Loss::Linear, &[])
    .unwrap();
    let slope_idx = chain
        .param_names
        .iter()
        .position(|n| n == line.slope().as_str())
        .unwrap();
    assert!(chain.samples.iter().all(|row| row[slope_idx] >= 0.0));

    // Away from bounds, Unconstrained and Conditional agree.
    let y_pos: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 0.8_f64.mul_add(xi, 1.5) + if i % 2 == 0 { 0.05 } else { -0.05 })
        .collect();
    let rep_int_unc = FitBuilder::new(model.clone(), &params, &x, &y_pos)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    let rep_int_cond = FitBuilder::new(model, &params, &x, &y_pos)
        .solver(TrustRegionLm::default())
        .covariance_mode(CovarianceMode::Conditional)
        .run()
        .unwrap();
    for id in [line.slope(), line.intercept()] {
        let a = rep_int_unc.stderr(&id).unwrap();
        let b = rep_int_cond.stderr(&id).unwrap();
        assert!(
            (a - b).abs() <= 1e-10 * a.max(1.0),
            "interior mismatch: {a} vs {b}"
        );
    }
}

#[test]
fn unconstrained_covariance_report_value_matches_eval_when_bound_snapped() {
    let x: Vec<f64> = (0..30).map(|i| f64::from(i) * 0.2).collect();
    // True slope is -0.5, bounded >= 0.0 -> latent LM approaches 0.0 asymptotically and
    // unconstrained_covariance_report snaps slope to 0.0 in `raw.phi`.
    let y: Vec<f64> = x.iter().map(|&xi| (-0.5_f64).mul_add(xi, 2.0)).collect();

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 0.5).unwrap().min(0.0).unwrap();
    params.set(line.intercept(), 1.0).unwrap();

    let rep = FitBuilder::new(model, &params, &x, &y)
        .solver(TrustRegionLm::default())
        .covariance_mode(CovarianceMode::Unconstrained)
        .run()
        .unwrap();

    assert_eq!(rep.params.get(line.slope()).unwrap().min, 0.0);
    let m = rep.value(line.slope()).unwrap();
    let c = rep.value(line.intercept()).unwrap();
    assert_eq!(m, 0.0, "snapped bound value must be reflected in report.value()");
    let eval = rep.eval(&x).unwrap();
    for (&xi, &fi) in x.iter().zip(&eval) {
        let direct = m.mul_add(xi, c);
        assert!(
            (fi - direct).abs() <= 1e-14 * fi.abs().max(1.0),
            "report.eval(x)={fi} must match direct eval at report.value()={direct}"
        );
    }
}
