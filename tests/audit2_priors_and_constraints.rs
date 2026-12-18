//! Regression & unit tests for Milestone 2:
//! B2 (TrustRegionLm mixed Custom+Gaussian priors + GLS/likelihood),
//! B3 (batch.rs prior validation), B9 (PoissonFisher + priors & incompatible objective),
//! W4 (AugmentedLagrangian convergence, cost, nullspace covariance, Prior::Custom),
//! W16 (NL2SOL + priors), M8 (all-zero weights & non-LS robust loss rejection).

#![allow(clippy::suboptimal_flops)]

use nalgebra::DMatrix;
use rslmfit::models::{Constant, Gaussian, Linear};
use rslmfit::{
    AugmentedLagrangian, BatchConfig, Constraint, FitError, Loss, Model, Objective, PoissonFisher,
    Prior, TrustRegionLm, Weights, tie_expr,
};

#[test]
fn b2_trust_region_lm_mixed_custom_and_gaussian_priors_with_gls_and_poisson() {
    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let params = model.make_params().unwrap();
    let x: Vec<f64> = (0..12).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 3.0).collect();

    let cov = DMatrix::<f64>::identity(x.len(), x.len()) * 0.25;
    let p_gauss = Prior::gaussian(line.slope(), 2.0, 0.5);
    let custom_tie = tie_expr!([line.intercept()], |v| {
        let d = v[0] - S::constant(3.0);
        S::constant(0.5) * d * d
    });
    let rslmfit::Tie::Expr(nl) = custom_tie else {
        unreachable!()
    };
    let p_custom = Prior::Custom(nl);

    // Must not panic out-of-bounds or fail with InvalidConfig!
    let rep_gls = model
        .fit(&params, &x, &y)
        .weights(Weights::Covariance(cov))
        .priors([p_gauss.clone(), p_custom.clone()])
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(rep_gls.converged());
    assert!((rep_gls.value(line.slope()).unwrap() - 2.0).abs() < 1e-6);
    assert!((rep_gls.value(line.intercept()).unwrap() - 3.0).abs() < 1e-6);

    // Also works with PoissonCash + Prior::Custom
    let y_pos: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 5.0).collect();
    let mut p_pos = model.make_params().unwrap();
    p_pos.set(line.slope(), 1.5).unwrap().min(0.0).unwrap();
    p_pos.set(line.intercept(), 4.0).unwrap().min(0.1).unwrap();
    let rep_pois = model
        .fit(&p_pos, &x, &y_pos)
        .objective(Objective::PoissonCash)
        .priors([p_gauss, p_custom])
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(rep_pois.converged());
}

#[test]
fn b3_batch_validates_priors_without_panicking() {
    let model = Model::from(Gaussian::new("g_")) + Model::from(Constant::new("c_"));
    let params = model.make_params().unwrap();
    let compiled = model.compile(&params).unwrap();
    let x: Vec<f64> = (0..10).map(f64::from).collect();
    let y = [5.0; 10];

    let bad_cfg = BatchConfig {
        priors: vec![Prior::smoothness_l2(
            ["g_amplitude", "g_center", "g_sigma", "c_c0"],
            3, // invalid order 3 used to panic OOB!
            1.0,
        )],
        ..BatchConfig::default()
    };
    let res = compiled.fit_batch(
        &TrustRegionLm::default(),
        &x,
        &[(&y[..], Weights::Unweighted)],
        &bad_cfg,
    );
    assert!(matches!(res[0], Err(FitError::InvalidConfig(_))));
}

#[test]
fn b9_poisson_fisher_honors_priors_and_rejects_non_poisson_objective() {
    let c = Constant::new("c_");
    let model = Model::from(c.clone());
    let mut params = model.make_params().unwrap();
    params.set(c.c0(), 5.0).unwrap().min(0.1).unwrap();

    // 4 bins with y = 10 -> unregularized Poisson MLE = 10.0
    let x = [0.0, 1.0, 2.0, 3.0];
    let y = [10.0, 10.0, 10.0, 10.0];
    let prior = Prior::gaussian(c.c0(), 2.0, 1.0);

    // Default FitBuilder (PoissonFisher) and TrustRegionLm must agree on the MAP estimate (< 10.0)!
    let rep_default = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .prior(prior.clone())
        .run()
        .unwrap();
    let rep_lm = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .prior(prior)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    let v_def = rep_default.value(c.c0()).unwrap();
    let v_lm = rep_lm.value(c.c0()).unwrap();
    assert!(v_def < 8.0, "PoissonFisher ignored prior: v_def={v_def}");
    assert!((v_def - v_lm).abs() < 1e-6, "v_def={v_def} vs v_lm={v_lm}");

    // PoissonFisher must reject LeastSquares objective
    let bad = model
        .fit(&params, &x, &y)
        .objective(Objective::LeastSquares)
        .solver(PoissonFisher::default())
        .run();
    assert!(matches!(bad, Err(FitError::IncompatibleObjective { .. })));
}

#[test]
fn w4_augmented_lagrangian_trust_region_infeasible_and_constrained_covariance() {
    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let params = model.make_params().unwrap();
    let x: Vec<f64> = (0..15).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 2.0 * xi + 3.0 + if i % 2 == 0 { 0.3 } else { -0.3 })
        .collect();

    // Equality constraint m + b == 4.0 with TrustRegionLm inner solver
    let c_eq = Constraint::linear_eq([(line.slope(), 1.0), (line.intercept(), 1.0)], -4.0);
    let rep = model
        .fit(&params, &x, &y)
        .solver(AugmentedLagrangian::new(
            TrustRegionLm::default(),
            vec![c_eq],
        ))
        .run()
        .unwrap();
    assert!(rep.converged());
    let m_val = rep.value(line.slope()).unwrap();
    let b_val = rep.value(line.intercept()).unwrap();
    assert!((m_val + b_val - 4.0).abs() < 1e-5);

    // Constrained covariance must satisfy Var(m + b) == 0!
    let sum_expr = rslmfit::Tie::linear_comb([(line.slope(), 1.0), (line.intercept(), 1.0)], 0.0);
    let sum_dv = rep.eval_derived(&sum_expr).unwrap();
    assert!(
        sum_dv.stderr < 1e-6,
        "Var(m+b) should be 0 under m+b=4, got stderr={}",
        sum_dv.stderr
    );

    // Contradictory infeasible constraints (m <= 1.0 AND m >= 3.0) must NOT report converged() == true!
    let c1 = Constraint::linear_leq([(line.slope(), 1.0)], -1.0);
    let c2 = Constraint::linear_leq([(line.slope(), -1.0)], 3.0);
    let rep_inf = model
        .fit(&params, &x, &y)
        .solver(AugmentedLagrangian::new(
            TrustRegionLm::default(),
            vec![c1, c2],
        ))
        .run()
        .unwrap();
    assert!(
        !rep_inf.converged(),
        "infeasible constraints must not report converged"
    );
}

#[test]
fn w16_m8_nl2sol_with_priors_and_fitbuilder_validation() {
    // W16: NL2SOL large_residual + Gaussian prior
    let c = Constant::new("c_");
    let model = Model::from(c.clone());
    let params = model.make_params().unwrap();
    let x = [0.0, 1.0, 2.0, 3.0];
    let y = [8.0, 12.0, 9.0, 11.0];
    let rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Sigma(vec![2.0; 4]))
        .prior(Prior::gaussian(c.c0(), 4.0, 1.0))
        .solver(TrustRegionLm::default().with_large_residual(true))
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(c.c0()).unwrap() - 7.0).abs() < 1e-6);

    // M8: All-zero Weights::Direct rejected with NotEnoughData
    let zero_w = model
        .fit(&params, &x, &y)
        .weights(Weights::Direct(vec![0.0; 4]))
        .run();
    assert!(matches!(zero_w, Err(FitError::NotEnoughData { .. })));

    // M8: Robust loss rejected on PoissonCash
    let bad_loss = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .loss(Loss::Huber(1.0))
        .run();
    assert!(matches!(bad_loss, Err(FitError::InvalidConfig(_))));
}
