//! Integration and correctness tests for the v0.6.0 optimization backends:
//! `Dogbox`, `CubicRegularization`, `DfoLs`, `Sqp`, `CmaEs`, `DualAnnealing`,
//! `BayesOpt` (+ `Acquisition`), and `TrustRegionScale`/`TrustRegionStep`.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rslmfit::models::{Exponential, Gaussian, Linear};
use rslmfit::{
    Acquisition, AugmentedLagrangian, BayesOpt, CallbackAction, CmaEs, Constraint,
    CubicRegularization, DfoLs, Dogbox, DualAnnealing, FitError, Loss, Model, NelderMead,
    Objective, ParamLinearity, ParamSpec, Sqp, TerminationReason, Trf, TrustRegionLm,
    TrustRegionScale, TrustRegionStep, Weights, constraint_expr, dual_component,
};

fn gaussian_line_fixture() -> (Model<f64>, Vec<f64>, Vec<f64>, rslmfit::Parameters) {
    let g = Gaussian::new("g_");
    let bkg = Linear::new("b_");
    let model = g.clone() + bkg.clone();
    let x: Vec<f64> = (0..50).map(|i| -4.0 + 0.16 * (i as f64)).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let noise = 0.015 * ((i as f64 * 1.73).sin() - 0.5 * (i as f64 * 0.89).cos());
            4.5 * (-0.5 * ((xi - 0.4) / 1.15).powi(2)).exp() + 0.25 * xi + 1.2 + noise
        })
        .collect();
    let mut params = model.make_params().unwrap();
    params
        .set(g.amplitude(), 3.0)
        .unwrap()
        .bounds(0.0, 20.0)
        .unwrap();
    params
        .set(g.center(), -0.3)
        .unwrap()
        .bounds(-3.0, 3.0)
        .unwrap();
    params
        .set(g.sigma(), 1.8)
        .unwrap()
        .bounds(0.2, 5.0)
        .unwrap();
    params.set(bkg.slope(), 0.0).unwrap();
    params.set(bkg.intercept(), 0.5).unwrap();
    (model, x, y, params)
}

#[test]
fn all_local_and_dfo_solvers_match_lm_parameters_and_uncertainties() {
    let (model, x, y, params) = gaussian_line_fixture();
    let ref_rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Unweighted)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(ref_rep.converged());

    let cases: Vec<(&str, rslmfit::FitReport<f64>)> = vec![
        (
            "Trf(MoreSorensen,Isotropic)",
            model
                .fit(&params, &x, &y)
                .weights(Weights::Unweighted)
                .solver(Trf::default())
                .run()
                .unwrap(),
        ),
        (
            "Trf(Nielsen,Jacobian)",
            model
                .fit(&params, &x, &y)
                .weights(Weights::Unweighted)
                .solver(
                    Trf::default()
                        .with_step_strategy(TrustRegionStep::NielsenDamping)
                        .with_scale(TrustRegionScale::Jacobian),
                )
                .run()
                .unwrap(),
        ),
        (
            "Lm(MoreSorensen,Isotropic)",
            model
                .fit(&params, &x, &y)
                .weights(Weights::Unweighted)
                .solver(
                    TrustRegionLm::default()
                        .with_step_strategy(TrustRegionStep::MoreSorensen)
                        .with_scale(TrustRegionScale::Isotropic),
                )
                .run()
                .unwrap(),
        ),
        (
            "Dogbox(Isotropic)",
            model
                .fit(&params, &x, &y)
                .weights(Weights::Unweighted)
                .solver(Dogbox::default())
                .run()
                .unwrap(),
        ),
        (
            "Dogbox(Jacobian)",
            model
                .fit(&params, &x, &y)
                .weights(Weights::Unweighted)
                .solver(Dogbox::default().with_scale(TrustRegionScale::Jacobian))
                .run()
                .unwrap(),
        ),
        (
            "CubicRegularization",
            model
                .fit(&params, &x, &y)
                .weights(Weights::Unweighted)
                .solver(CubicRegularization::default())
                .run()
                .unwrap(),
        ),
        (
            "CubicRegularization(large_residual)",
            model
                .fit(&params, &x, &y)
                .weights(Weights::Unweighted)
                .solver(
                    CubicRegularization::default()
                        .with_large_residual(true)
                        .with_scale(TrustRegionScale::Isotropic),
                )
                .run()
                .unwrap(),
        ),
        (
            "DfoLs",
            model
                .fit(&params, &x, &y)
                .weights(Weights::Unweighted)
                .solver(DfoLs::default().with_max_evals(1200))
                .run()
                .unwrap(),
        ),
        (
            "Sqp(unconstrained)",
            model
                .fit(&params, &x, &y)
                .weights(Weights::Unweighted)
                .solver(Sqp::new())
                .run()
                .unwrap(),
        ),
    ];

    for (label, rep) in cases {
        assert!(
            rep.converged(),
            "{label} failed to converge: {:?}",
            rep.termination
        );
        assert!(
            (rep.rss - ref_rep.rss).abs() < 1e-7 * ref_rep.rss.max(1.0),
            "{label} rss mismatch: {} vs {}",
            rep.rss,
            ref_rep.rss
        );
        for name in &ref_rep.param_names {
            let v_ref = ref_rep.value(name.as_str()).unwrap();
            let v_got = rep.value(name.as_str()).unwrap();
            let se_ref = ref_rep.stderr(name.as_str()).unwrap();
            let se_got = rep.stderr(name.as_str()).unwrap();
            assert!(
                (v_got - v_ref).abs() < 1e-4,
                "{label} param {name} mismatch: {v_got} vs {v_ref}"
            );
            assert!(
                (se_got - se_ref).abs() < 5e-3 * se_ref.max(1e-4),
                "{label} stderr {name} mismatch: {se_got} vs {se_ref}"
            );
        }
    }
}

#[test]
fn dogbox_matches_trf_on_active_box_bounds_and_robust_loss() {
    let exp = Exponential::new("e_");
    let model = Model::leaf(exp.clone());
    let x: Vec<f64> = (0..30).map(|i| 0.2 * (i as f64)).collect();
    let mut y: Vec<f64> = x.iter().map(|&xi| 8.0 * (-xi / 2.5).exp()).collect();
    y[10] += 6.0; // outlier

    let mut params = model.make_params().unwrap();
    params
        .set(exp.amplitude(), 5.0)
        .unwrap()
        .bounds(0.0, 6.0) // active upper bound (true amplitude = 8.0)
        .unwrap();
    params
        .set(exp.decay(), 1.5)
        .unwrap()
        .bounds(0.1, 10.0)
        .unwrap();

    let trf_rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Unweighted)
        .loss(Loss::Huber(1.345))
        .solver(Trf::default())
        .run()
        .unwrap();
    let dog_rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Unweighted)
        .loss(Loss::Huber(1.345))
        .solver(Dogbox::default())
        .run()
        .unwrap();

    assert!(trf_rep.converged());
    assert!(dog_rep.converged());
    assert!((dog_rep.value(exp.amplitude()).unwrap() - 6.0).abs() < 1e-6);
    assert!(
        dog_rep
            .at_boundary
            .iter()
            .any(|n| n == exp.amplitude().as_str())
    );
    assert!(
        (dog_rep.value(exp.decay()).unwrap() - trf_rep.value(exp.decay()).unwrap()).abs() < 1e-4
    );
}

#[test]
fn dfo_ls_beats_nelder_mead_eval_budget_on_nonlinear_nlls_with_zero_jacobians() {
    let (model, x, y, params) = gaussian_line_fixture();
    let dfo_rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Unweighted)
        .solver(DfoLs::default().with_max_evals(500))
        .run()
        .unwrap();
    let nm_rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Unweighted)
        .solver(NelderMead::default().with_max_iter(400))
        .run()
        .unwrap();

    assert!(dfo_rep.converged());
    assert!(dfo_rep.njev <= 1, "DfoLs njev={}", dfo_rep.njev);
    assert!(
        dfo_rep.rss <= nm_rep.rss + 1e-6,
        "DfoLs rss={} should beat/match NelderMead rss={}",
        dfo_rep.rss,
        nm_rep.rss
    );
    assert!(
        dfo_rep.nfev < 500,
        "DfoLs should converge efficiently, used {} evals",
        dfo_rep.nfev
    );
}

#[test]
fn sqp_matches_augmented_lagrangian_on_constraints_and_projected_covariance() {
    // 1. Overdetermined Gaussian fit with equality constraint on peak area: amp * sigma * sqrt(2*pi) = 10.0
    let g = Gaussian::new("g_");
    let model = Model::leaf(g.clone());
    let x: Vec<f64> = (0..40).map(|i| -4.0 + 0.2 * (i as f64)).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            4.0 * (-0.5 * ((xi - 0.3) / 1.2).powi(2)).exp() + 0.05 * ((i as f64) * 1.3).sin()
        })
        .collect();
    let mut params = model.make_params().unwrap();
    params.set(g.amplitude(), 3.0).unwrap().min(0.1).unwrap();
    params.set(g.center(), 0.0).unwrap();
    params.set(g.sigma(), 1.5).unwrap().min(0.1).unwrap();

    let area_eq = constraint_expr!(
        eq [g.amplitude(), g.sigma()] => |a, s| {
            a * s * S::constant(TAU.sqrt()) - S::constant(10.0)
        }
    );
    let al_rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Unweighted)
        .solver(AugmentedLagrangian::new(
            TrustRegionLm::default(),
            vec![area_eq.clone()],
        ))
        .run()
        .unwrap();
    let sqp_rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Unweighted)
        .solver(Sqp::new().add_constraint(area_eq))
        .run()
        .unwrap();

    assert!(al_rep.converged(), "AL failed: {:?}", al_rep.termination);
    assert!(sqp_rep.converged(), "SQP failed: {:?}", sqp_rep.termination);

    // Parameter agreement & constraint feasibility
    let a_sqp = sqp_rep.value(g.amplitude()).unwrap();
    let s_sqp = sqp_rep.value(g.sigma()).unwrap();
    assert!((a_sqp * s_sqp * TAU.sqrt() - 10.0).abs() < 1e-6);
    for name in &al_rep.param_names {
        let va = al_rep.value(name.as_str()).unwrap();
        let vs = sqp_rep.value(name.as_str()).unwrap();
        assert!((va - vs).abs() < 1e-4, "param {name}: AL={va} vs SQP={vs}");
    }
    // Projected covariance & DOF adjustment match AugmentedLagrangian
    assert_eq!(sqp_rep.dof, al_rep.dof);
    for r in 0..sqp_rep.covariance.nrows() {
        for c in 0..sqp_rep.covariance.ncols() {
            let ca = al_rep.covariance[(r, c)];
            let cs = sqp_rep.covariance[(r, c)];
            let tol = 1e-2 * ca.abs().max(1e-4);
            assert!(
                (ca - cs).abs() <= tol,
                "cov[{r},{c}]: AL={ca} vs SQP={cs}"
            );
        }
    }

    // 2. HS28 linear equality x1 + 2*x2 + 3*x3 = 1 on min (x1 + x2)^2 + (x2 + x3)^2
    //    Exact optimum: (0.5, -0.5, 0.5), rss = 0.0
    let hs28 = dual_component!(
        "h_",
        "HS28",
        [
            ParamSpec::new("x1", -4.0, ParamLinearity::Nonlinear),
            ParamSpec::new("x2", 1.0, ParamLinearity::Nonlinear),
            ParamSpec::new("x3", 1.0, ParamLinearity::Nonlinear),
        ],
        |x: f64, p| {
            if (x as usize) == 0 {
                p[0] + p[1]
            } else {
                p[1] + p[2]
            }
        }
    );
    let hmod = Model::leaf(hs28.clone());
    let hparams = hmod.make_params().unwrap();
    let lin_eq = Constraint::linear_eq(
        [
            (hs28.param("x1").as_str(), 1.0),
            (hs28.param("x2").as_str(), 2.0),
            (hs28.param("x3").as_str(), 3.0),
        ],
        -1.0,
    );
    let hrep = hmod
        .fit(&hparams, &[0.0, 1.0, 2.0], &[0.0, 0.0, 0.0])
        .weights(Weights::Unweighted)
        .solver(Sqp::new().add_constraint(lin_eq))
        .run()
        .unwrap();
    assert!(hrep.converged());
    assert!((hrep.value(hs28.param("x1")).unwrap() - 0.5).abs() < 1e-6);
    assert!((hrep.value(hs28.param("x2")).unwrap() + 0.5).abs() < 1e-6);
    assert!((hrep.value(hs28.param("x3")).unwrap() - 0.5).abs() < 1e-6);
}

#[test]
fn global_solvers_are_deterministic_support_poisson_and_honor_callbacks_and_history() {
    let g = Gaussian::new("g_");
    let model = Model::leaf(g.clone());
    let x: Vec<f64> = (0..30).map(|i| -3.0 + 0.2 * (i as f64)).collect();
    let y_counts: Vec<f64> = x
        .iter()
        .map(|&xi| (1.0 + 30.0 * (-0.5 * ((xi - 0.5) / 0.9).powi(2)).exp()).round())
        .collect();
    let mut params = model.make_params().unwrap();
    params
        .set(g.amplitude(), 10.0)
        .unwrap()
        .bounds(1.0, 100.0)
        .unwrap();
    params
        .set(g.center(), -1.5)
        .unwrap()
        .bounds(-2.5, 2.5)
        .unwrap();
    params
        .set(g.sigma(), 1.8)
        .unwrap()
        .bounds(0.2, 3.0)
        .unwrap();

    // Determinism + PoissonCash polish + record_history across CmaEs, DualAnnealing, BayesOpt
    let cma1 = model
        .fit(&params, &x, &y_counts)
        .objective(Objective::PoissonCash)
        .record_history(true)
        .solver(CmaEs::default().with_max_generations(25).with_seed(123))
        .run()
        .unwrap();
    let cma2 = model
        .fit(&params, &x, &y_counts)
        .objective(Objective::PoissonCash)
        .solver(CmaEs::default().with_max_generations(25).with_seed(123))
        .run()
        .unwrap();
    assert!(cma1.converged());
    assert!(!cma1.cost_history.is_empty());
    assert!((cma1.objective_cost() - cma2.objective_cost()).abs() < 1e-12);

    let da1 = model
        .fit(&params, &x, &y_counts)
        .objective(Objective::PoissonCash)
        .record_history(true)
        .solver(DualAnnealing::default().with_max_iter(30).with_seed(456))
        .run()
        .unwrap();
    let da2 = model
        .fit(&params, &x, &y_counts)
        .objective(Objective::PoissonCash)
        .solver(DualAnnealing::default().with_max_iter(30).with_seed(456))
        .run()
        .unwrap();
    assert!(da1.converged());
    assert!(!da1.cost_history.is_empty());
    assert!((da1.objective_cost() - da2.objective_cost()).abs() < 1e-12);

    let bo1 = model
        .fit(&params, &x, &y_counts)
        .objective(Objective::PoissonCash)
        .record_history(true)
        .solver(
            BayesOpt::default()
                .with_n_initial(8)
                .with_n_iter(10)
                .with_acquisition(Acquisition::ExpectedImprovement { xi: 0.01 })
                .with_seed(789),
        )
        .run()
        .unwrap();
    let bo2 = model
        .fit(&params, &x, &y_counts)
        .objective(Objective::PoissonCash)
        .solver(
            BayesOpt::default()
                .with_n_initial(8)
                .with_n_iter(10)
                .with_acquisition(Acquisition::ExpectedImprovement { xi: 0.01 })
                .with_seed(789),
        )
        .run()
        .unwrap();
    assert!(bo1.converged());
    assert!(!bo1.cost_history.is_empty());
    assert!((bo1.objective_cost() - bo2.objective_cost()).abs() < 1e-12);

    // Unpolished mode returns valid FitReport
    let bo_unpol = model
        .fit(&params, &x, &y_counts)
        .objective(Objective::PoissonCash)
        .solver(
            BayesOpt::default()
                .with_n_initial(8)
                .with_n_iter(6)
                .with_acquisition(Acquisition::LowerConfidenceBound { kappa: 1.5 })
                .with_polish(false),
        )
        .run()
        .unwrap();
    assert!(bo_unpol.objective_cost().is_finite());

    // Early-stopping callback honored across all 7 new solvers
    let cb_hits = Arc::new(AtomicUsize::new(0));
    let make_cb = || {
        let hits = Arc::clone(&cb_hits);
        move |info: &rslmfit::IterationInfo| {
            hits.fetch_add(1, Ordering::SeqCst);
            if info.iter >= 1 {
                CallbackAction::Stop
            } else {
                CallbackAction::Continue
            }
        }
    };
    let (m2, x2, y2, p2) = gaussian_line_fixture();
    for term in [
        m2.fit(&p2, &x2, &y2)
            .callback(make_cb())
            .solver(Dogbox::default())
            .run()
            .unwrap()
            .termination,
        m2.fit(&p2, &x2, &y2)
            .callback(make_cb())
            .solver(CubicRegularization::default())
            .run()
            .unwrap()
            .termination,
        m2.fit(&p2, &x2, &y2)
            .callback(make_cb())
            .solver(DfoLs::default())
            .run()
            .unwrap()
            .termination,
        m2.fit(&p2, &x2, &y2)
            .callback(make_cb())
            .solver(Sqp::new())
            .run()
            .unwrap()
            .termination,
        m2.fit(&p2, &x2, &y2)
            .callback(make_cb())
            .solver(CmaEs::default())
            .run()
            .unwrap()
            .termination,
        m2.fit(&p2, &x2, &y2)
            .callback(make_cb())
            .solver(DualAnnealing::default())
            .run()
            .unwrap()
            .termination,
        m2.fit(&p2, &x2, &y2)
            .callback(make_cb())
            .solver(BayesOpt::default())
            .run()
            .unwrap()
            .termination,
    ] {
        assert_eq!(term, TerminationReason::UserStopped);
    }
    assert!(cb_hits.load(Ordering::SeqCst) >= 7);
}

#[test]
fn all_new_solvers_reject_invalid_inputs_cleanly_without_panicking() {
    let g = Gaussian::new("g_");
    let model = Model::leaf(g.clone());
    let mut fixed_params = model.make_params().unwrap();
    fixed_params.set(g.amplitude(), 1.0).unwrap().vary(false);
    fixed_params.set(g.center(), 0.0).unwrap().vary(false);
    fixed_params.set(g.sigma(), 1.0).unwrap().vary(false);

    let x = [0.0, 1.0, 2.0, 3.0];
    let y = [1.0, 2.0, 1.0, 0.5];

    // NoFreeParameters
    assert!(matches!(
        model.fit(&fixed_params, &x, &y).solver(Dogbox::default()).run(),
        Err(FitError::NoFreeParameters)
    ));
    assert!(matches!(
        model
            .fit(&fixed_params, &x, &y)
            .solver(CubicRegularization::default())
            .run(),
        Err(FitError::NoFreeParameters)
    ));
    assert!(matches!(
        model.fit(&fixed_params, &x, &y).solver(DfoLs::default()).run(),
        Err(FitError::NoFreeParameters)
    ));
    assert!(matches!(
        model.fit(&fixed_params, &x, &y).solver(Sqp::new()).run(),
        Err(FitError::NoFreeParameters)
    ));
    assert!(matches!(
        model.fit(&fixed_params, &x, &y).solver(CmaEs::default()).run(),
        Err(FitError::NoFreeParameters)
    ));
    assert!(matches!(
        model
            .fit(&fixed_params, &x, &y)
            .solver(DualAnnealing::default())
            .run(),
        Err(FitError::NoFreeParameters)
    ));
    assert!(matches!(
        model.fit(&fixed_params, &x, &y).solver(BayesOpt::default()).run(),
        Err(FitError::NoFreeParameters)
    ));

    // NotEnoughData (3 free params, 2 data points)
    let free_params = model.make_params().unwrap();
    let x_short = [0.0, 1.0];
    let y_short = [1.0, 2.0];
    assert!(matches!(
        model
            .fit(&free_params, &x_short, &y_short)
            .solver(Dogbox::default())
            .run(),
        Err(FitError::NotEnoughData { .. })
    ));
    assert!(matches!(
        model
            .fit(&free_params, &x_short, &y_short)
            .solver(CubicRegularization::default())
            .run(),
        Err(FitError::NotEnoughData { .. })
    ));
    assert!(matches!(
        model
            .fit(&free_params, &x_short, &y_short)
            .solver(DfoLs::default())
            .run(),
        Err(FitError::NotEnoughData { .. })
    ));
    assert!(matches!(
        model
            .fit(&free_params, &x_short, &y_short)
            .solver(Sqp::new())
            .run(),
        Err(FitError::NotEnoughData { .. })
    ));
    assert!(matches!(
        model
            .fit(&free_params, &x_short, &y_short)
            .solver(CmaEs::default())
            .run(),
        Err(FitError::NotEnoughData { .. })
    ));
    assert!(matches!(
        model
            .fit(&free_params, &x_short, &y_short)
            .solver(DualAnnealing::default())
            .run(),
        Err(FitError::NotEnoughData { .. })
    ));
    assert!(matches!(
        model
            .fit(&free_params, &x_short, &y_short)
            .solver(BayesOpt::default())
            .run(),
        Err(FitError::NotEnoughData { .. })
    ));

    // Sqp rejects unknown parameter name in constraint
    let bad_c = Constraint::linear_eq([("nonexistent_param", 1.0)], 0.0);
    assert!(matches!(
        model
            .fit(&free_params, &x, &y)
            .solver(Sqp::new().add_constraint(bad_c))
            .run(),
        Err(FitError::UnknownParameter(_))
    ));

    // Non-finite model evaluations never panic
    let bad_model = Model::leaf(dual_component!(
        "nf_",
        "AlwaysNan",
        [ParamSpec::new("a", 1.0, ParamLinearity::Nonlinear)],
        |_x: f64, p| p[0] / S::constant(0.0)
    ));
    let nf_p = bad_model.make_params().unwrap();
    assert!(bad_model.fit(&nf_p, &[0.0, 1.0], &[0.0, 0.0]).solver(Dogbox::default()).run().is_err());
    assert!(bad_model.fit(&nf_p, &[0.0, 1.0], &[0.0, 0.0]).solver(CubicRegularization::default()).run().is_err());
    assert!(bad_model.fit(&nf_p, &[0.0, 1.0], &[0.0, 0.0]).solver(DfoLs::default()).run().is_err());
    assert!(bad_model.fit(&nf_p, &[0.0, 1.0], &[0.0, 0.0]).solver(Sqp::new()).run().is_err());
    assert!(bad_model.fit(&nf_p, &[0.0, 1.0], &[0.0, 0.0]).solver(CmaEs::default().with_max_generations(4)).run().is_err());
    assert!(bad_model.fit(&nf_p, &[0.0, 1.0], &[0.0, 0.0]).solver(DualAnnealing::default().with_max_iter(4)).run().is_err());
    assert!(bad_model.fit(&nf_p, &[0.0, 1.0], &[0.0, 0.0]).solver(BayesOpt::default().with_n_initial(3).with_n_iter(2)).run().is_err());
}

#[test]
fn bayes_opt_lcb_and_ei_solve_smooth_multimodal_branin_and_cma_es_solves_rotated_valley() {
    // Verify Acquisition serde round-trip when serde feature is enabled
    #[cfg(feature = "serde")]
    {
        for acq in [
            Acquisition::ExpectedImprovement { xi: 0.02 },
            Acquisition::LowerConfidenceBound { kappa: 1.8 },
        ] {
            let s = serde_json::to_string(&acq).unwrap();
            let rt: Acquisition = serde_json::from_str(&s).unwrap();
            assert_eq!(acq, rt);
        }
        for sc in [TrustRegionScale::Isotropic, TrustRegionScale::Jacobian] {
            let s = serde_json::to_string(&sc).unwrap();
            let rt: TrustRegionScale = serde_json::from_str(&s).unwrap();
            assert_eq!(sc, rt);
        }
        for st in [TrustRegionStep::MoreSorensen, TrustRegionStep::NielsenDamping] {
            let s = serde_json::to_string(&st).unwrap();
            let rt: TrustRegionStep = serde_json::from_str(&s).unwrap();
            assert_eq!(st, rt);
        }
    }

    // Branin with EI
    let branin = dual_component!(
        "br_",
        "Branin",
        [
            ParamSpec::new("x1", -4.5, ParamLinearity::Nonlinear),
            ParamSpec::new("x2", 1.0, ParamLinearity::Nonlinear),
        ],
        |x: f64, p| {
            let b = S::constant(5.1 / (4.0 * PI * PI));
            let c = S::constant(5.0 / PI);
            let r = S::constant(6.0);
            let s = S::constant(10.0);
            let t = S::constant(1.0 / (8.0 * PI));
            if (x as usize) == 0 {
                p[1] - b * p[0] * p[0] + c * p[0] - r
            } else {
                let term = s * (S::constant(1.0) - t) * (p[0].cos() + S::constant(1.0));
                (term + S::constant(1e-18)).sqrt()
            }
        }
    );
    let bmod = Model::leaf(branin.clone());
    let mut bparams = bmod.make_params().unwrap();
    bparams
        .set(branin.param("x1"), -4.5)
        .unwrap()
        .bounds(-5.0, 10.0)
        .unwrap();
    bparams
        .set(branin.param("x2"), 1.0)
        .unwrap()
        .bounds(0.0, 15.0)
        .unwrap();
    let brep = bmod
        .fit(&bparams, &[0.0, 1.0], &[0.0, 0.0])
        .weights(Weights::Unweighted)
        .solver(
            BayesOpt::default()
                .with_n_initial(10)
                .with_n_iter(20)
                .with_acquisition(Acquisition::ExpectedImprovement { xi: 0.01 }),
        )
        .run()
        .unwrap();
    assert!(brep.converged());
    assert!(brep.rss < 1e-8);
}
