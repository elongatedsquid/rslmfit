//! Audit 2 Milestone 4 tests: MultiOutputModel, OdrBuilder, and GlobalFit.

use nalgebra::DMatrix;
use rslmfit::global::GlobalFit;
use rslmfit::models::{Constant, Exponential, Linear};
use rslmfit::multi_output::MultiOutputModel;
use rslmfit::odr::{OdrBuilder, OdrMethod};
use rslmfit::{FitError, Loss, Model, Objective, Parameter, Parameters, Prior, TrustRegionLm, Weights};

/// B4 & F8 (T9): MultiOutputModel with division in one channel must not produce
/// `0/0 = NaN` on other channels, and exposes stack_sigmas / channel_residuals / channel_r_squared.
#[test]
fn b4_f8_multi_output_division_no_nan_and_per_channel_helpers() {
    let x: Vec<f64> = (1..=20).map(|i| f64::from(i) * 0.5).collect();

    // Channel 0: rational expression a / (b + x) = Constant / Linear
    let num = Constant::new("n_");
    let den = Linear::new("d_");
    let ch0 = Model::leaf(num.clone()) / Model::leaf(den.clone());

    // Channel 1: simple linear model sharing den_intercept via tie or separate
    let l1 = Linear::new("c1_");
    let ch1 = Model::leaf(l1.clone());

    let mo = MultiOutputModel::new([ch0, ch1]);
    let mut p_true = mo.make_params().unwrap();
    p_true.set(num.c0(), 10.0).unwrap();
    p_true.set(den.slope(), 1.0).unwrap();
    p_true.get_mut(den.slope()).unwrap().vary(false);
    p_true.set(den.intercept(), 2.0).unwrap();
    p_true.set(l1.slope(), 0.5).unwrap();
    p_true.set(l1.intercept(), -1.0).unwrap();

    // Evaluating MultiOutputModel MUST NOT return NonFiniteEvaluation (0/0 = NaN)!
    let y_pairs = mo.eval(&p_true, &x).unwrap();
    let (xs, ys) = MultiOutputModel::stack_data(&x, &y_pairs).unwrap();

    let sigmas: Vec<[f64; 2]> = vec![[0.1, 0.2]; x.len()];
    let w = MultiOutputModel::<f64, 2>::stack_sigmas(&sigmas);

    let mut p0 = p_true.clone();
    p0.set(num.c0(), 6.0).unwrap();
    p0.set(den.intercept(), 4.0).unwrap();
    p0.set(l1.slope(), 0.1).unwrap();
    p0.set(l1.intercept(), 0.0).unwrap();

    let rep = mo
        .fit(&p0, &xs, &ys)
        .weights(w)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(num.c0()).unwrap() - 10.0).abs() < 1e-6);
    assert!((rep.value(den.intercept()).unwrap() - 2.0).abs() < 1e-6);
    assert!((rep.value(l1.slope()).unwrap() - 0.5).abs() < 1e-6);

    let ch_res = mo.channel_residuals(&rep, &xs, &ys).unwrap();
    assert_eq!(ch_res[0].len(), x.len());
    assert_eq!(ch_res[1].len(), x.len());
    let ch_r2 = mo.channel_r_squared(&rep, &xs, &ys).unwrap();
    assert!((ch_r2[0] - 1.0).abs() < 1e-10);
    assert!((ch_r2[1] - 1.0).abs() < 1e-10);
}

/// B10, M10, F7 (T15): ExactOdr must NOT exit at iter=0 when initialized at the OLS
/// solution, validates cov_xy, supports cov_xy in ExactOdr, and supports Priors + Loss.
#[test]
fn b10_m10_f7_odr_ols_init_cov_xy_and_priors() {
    // Noisy linear data with large x-errors so OLS is severely attenuated, while ODR is unbiased.
    let x = [0.8, 1.2, 1.9, 2.3, 2.8, 3.4, 3.9, 4.2, 5.1, 5.4];
    let y = [2.1, 2.8, 4.9, 5.2, 6.9, 7.6, 9.0, 9.8, 11.1, 12.4];
    let sx = [0.35; 10];
    let sy = [0.25; 10];

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let p_init = model.make_params().unwrap();

    // First compute exact OLS solution
    let ols_rep = model
        .fit(&p_init, &x, &y)
        .weights(Weights::Sigma(sy.to_vec()))
        .run()
        .unwrap();
    let ols_slope = ols_rep.value(line.slope()).unwrap();

    // Start ExactOdr RIGHT AT the OLS solution! It MUST take ODR steps (not exit at iter 1 with delta=0).
    let odr_rep = OdrBuilder::new(model.clone(), &ols_rep.params, &x, &y, &sx, &sy)
        .method(OdrMethod::ExactOdr)
        .scale_covar(true)
        .run()
        .unwrap();
    assert!(odr_rep.report.converged());
    let odr_slope = odr_rep.report.value(line.slope()).unwrap();
    assert!(
        (odr_slope - ols_slope).abs() > 1e-3,
        "ExactOdr started at OLS exited early without shifting slope! ols={ols_slope}, odr={odr_slope}"
    );
    assert!(
        odr_rep.delta_x.iter().any(|&d| d.abs() > 1e-3),
        "ExactOdr delta_x should be non-zero"
    );
    // Synced objective_cost == odr_chisq (2 * total_cost, matching FitReport::objective_cost)
    assert!((odr_rep.report.objective_cost() - odr_rep.odr_chisq).abs() < 1e-9);

    // M10: Invalid cov_xy violating Cauchy-Schwarz must be rejected
    let bad_cov = [0.5; 10]; // 0.5 > 0.35 * 0.25 = 0.0875
    let err = OdrBuilder::new(model.clone(), &p_init, &x, &y, &sx, &sy)
        .cov_xy(&bad_cov)
        .run()
        .unwrap_err();
    assert!(matches!(err, FitError::InvalidConfig(_)));

    // F7: Valid cov_xy in ExactOdr + Prior + robust Loss
    let good_cov = [0.03; 10];
    let odr_cov = OdrBuilder::new(model, &p_init, &x, &y, &sx, &sy)
        .method(OdrMethod::ExactOdr)
        .cov_xy(&good_cov)
        .prior(Prior::Gaussian {
            param: line.slope().as_str().to_string(),
            mean: 2.0,
            sigma: 1.0,
        })
        .loss(Loss::Huber(1.5))
        .run()
        .unwrap();
    assert!(odr_cov.report.converged());
}

/// W17 & F6 (T16): GlobalFit rejects global/local name collision, computes local
/// uncertainties, upserts auto-defaulted local params, and supports Objective/Prior/GLS.
#[test]
fn w17_f6_global_fit_collision_local_stderrs_priors_and_poisson() {
    let x: Vec<f64> = (0..15).map(f64::from).collect();
    let e = Exponential::new("e_");
    let model = Model::leaf(e.clone());

    // 1. Name collision between global_params and local_params must return DuplicateParameter
    let mut gp = Parameters::new();
    gp.upsert(Parameter::new(e.decay().as_str(), 0.2));
    let mut bad_lp = Parameters::new();
    bad_lp.upsert(Parameter::new(e.decay().as_str(), 0.5));
    bad_lp.upsert(Parameter::new(e.amplitude().as_str(), 5.0));
    let y0: Vec<f64> = x.iter().map(|&xi| 5.0 * (-0.2 * xi).exp()).collect();
    let err = GlobalFit::new(gp.clone())
        .add_dataset(model.clone(), bad_lp, &x, &y0, Weights::Unweighted)
        .run()
        .unwrap_err();
    assert!(matches!(err, FitError::DuplicateParameter(_)));

    // 2. Auto-defaulted local params (empty local_params) + local_uncertainties + Prior + GLS
    let y1: Vec<f64> = x.iter().map(|&xi| 10.0 * (-0.25 * xi).exp()).collect();
    let y2: Vec<f64> = x.iter().map(|&xi| 4.0 * (-0.25 * xi).exp()).collect();
    let n = x.len();
    let mut cov = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            cov[(i, j)] = 0.01 * (0.2_f64).powi((i as i32 - j as i32).abs());
        }
    }

    let rep = GlobalFit::new(gp.clone())
        .add_dataset(
            model.clone(),
            Parameters::new(), // auto-defaulted local amplitude!
            &x,
            &y1,
            Weights::Covariance(cov.clone()),
        )
        .add_dataset(
            model.clone(),
            Parameters::new(),
            &x,
            &y2,
            Weights::Covariance(cov),
        )
        .prior(Prior::Gaussian {
            param: e.decay().as_str().to_string(),
            mean: 0.25,
            sigma: 0.5,
        })
        .run()
        .unwrap();

    assert!(rep.converged());
    assert!((rep.global_value(e.decay()).unwrap() - 0.25).abs() < 1e-5);
    // Auto-defaulted local parameter MUST be populated in local_params AND local_uncertainties!
    assert!((rep.local_value(0, e.amplitude()).unwrap() - 10.0).abs() < 1e-4);
    assert!((rep.local_value(1, e.amplitude()).unwrap() - 4.0).abs() < 1e-4);
    assert!(rep.local_stderr(0, e.amplitude()).unwrap() > 0.0);
    assert!(rep.local_stderr(1, e.amplitude()).unwrap() > 0.0);

    // 3. GlobalFit with Objective::PoissonCash
    let rep_pois = GlobalFit::new(gp)
        .objective(Objective::PoissonCash)
        .add_dataset(model.clone(), Parameters::new(), &x, &y1, Weights::Unweighted)
        .add_dataset(model, Parameters::new(), &x, &y2, Weights::Unweighted)
        .run()
        .unwrap();
    assert!(rep_pois.converged());
    assert!((rep_pois.global_value(e.decay()).unwrap() - 0.25).abs() < 1e-4);
}
