//! Integration tests for v0.4.0 Milestone 7:
//! - `OdeComponent` / `ode_component!` Dormand–Prince 5(4) forward-sensitivity & `Jet2` ODE fitting
//!   (single-channel Bateman analytical benchmark + multi-compartment `ChannelPoint` Lotka–Volterra fit)
//! - `NnlsLasso` FISTA + active-set Gauss–Newton sparse non-negative dictionary unfolding
//!   (OLS and `PoissonCash`, selective `with_penalized_params`, exact `0.0` sparsity & covariance projection)
//! - O'Leary & Rust (2013) bounded `VarPro` exact boundary values, `at_boundary`, and projected covariance

#![allow(clippy::suboptimal_flops)]

use rslmfit::models::{Constant, Gaussian};
use rslmfit::solvers::{NnlsLasso, Trf, TrustRegionLm, VarPro};
use rslmfit::{
    ChannelPoint, Component, CovarianceMode, Extrapolation, FixedCurve, Model, Objective,
    OdeConfig, ParamLinearity, ParamSpec, Weights, ode_component,
};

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
fn ode_component_dopri5_matches_bateman_analytical_and_fits_multichannel_lotka_volterra() {
    // 1. Sequential decay A -> B -> C (states: [A, B, C]) observing intermediate B(t) (state 1)
    let bateman = ode_component!(
        prefix: "kin_",
        name: "BatemanABC",
        states: 3,
        t0: 0.0,
        params: [
            ParamSpec::new("a0", 10.0, ParamLinearity::Linear).with_min(0.0),
            ParamSpec::new("k1", 0.8, ParamLinearity::Nonlinear).with_min(1e-5),
            ParamSpec::new("k2", 0.3, ParamLinearity::Nonlinear).with_min(1e-5),
        ],
        init: |p| [p[0], S::constant(0.0), S::constant(0.0)],
        rhs: |_t, y, p| [
            -p[1] * y[0],
            p[1] * y[0] - p[2] * y[1],
            p[2] * y[1],
        ],
    )
    .with_output_state(1)
    .with_config(OdeConfig::default().with_tolerances(1e-10, 1e-12));

    // Unsorted time points to test arbitrary dense-output ordering
    let t_unsorted = vec![2.5, 0.0, 0.7, 4.2, 1.3, 0.25, 6.0];
    let p_true = [12.5, 0.85, 0.28];
    let mut b_num = vec![0.0; t_unsorted.len()];
    let mut jac = vec![0.0; t_unsorted.len() * 3];
    assert!(Component::<f64>::eval_and_jacobian_into(
        &bateman,
        &t_unsorted,
        &p_true,
        &mut b_num,
        &mut jac,
    ));

    for (i, &t) in t_unsorted.iter().enumerate() {
        let b_exact = p_true[0]
            * (p_true[1] / (p_true[2] - p_true[1]))
            * ((-p_true[1] * t).exp() - (-p_true[2] * t).exp());
        assert!(
            (b_num[i] - b_exact).abs() < 1e-8,
            "DOPRI5 dense output at t={t}: got {}, exact {b_exact}",
            b_num[i]
        );
    }

    // Verify forward-mode Dual sensitivities against central finite differences
    for j in 0..3 {
        let eps = 1e-6;
        let mut pp = p_true;
        let mut pm = p_true;
        pp[j] += eps;
        pm[j] -= eps;
        let mut vp = vec![0.0; t_unsorted.len()];
        let mut vm = vec![0.0; t_unsorted.len()];
        Component::<f64>::eval_into(&bateman, &t_unsorted, &pp, &mut vp);
        Component::<f64>::eval_into(&bateman, &t_unsorted, &pm, &mut vm);
        for i in 0..t_unsorted.len() {
            let fd = (vp[i] - vm[i]) / (2.0 * eps);
            assert!(
                (jac[j * t_unsorted.len() + i] - fd).abs() < 1e-6,
                "ODE sensitivity col {j} row {i}: dual {} != fd {fd}",
                jac[j * t_unsorted.len() + i]
            );
        }
    }

    // 2. Nonlinear coupled Lotka-Volterra predator-prey system fit across BOTH channels
    // simultaneously with unknown initial prey x0 and Geodesic Acceleration (Jet2)!
    let lv_comp = ode_component!(
        prefix: "lv_",
        name: "LotkaVolterra",
        states: 2,
        t0: 0.0,
        params: [
            ParamSpec::new("alpha", 1.0, ParamLinearity::Nonlinear).with_min(0.05),
            ParamSpec::new("beta", 0.4, ParamLinearity::Nonlinear).with_min(0.05),
            ParamSpec::new("delta", 0.2, ParamLinearity::Nonlinear).with_min(0.05),
            ParamSpec::new("gamma", 0.6, ParamLinearity::Nonlinear).with_min(0.05),
            ParamSpec::new("prey0", 2.0, ParamLinearity::Nonlinear).with_min(0.1),
        ],
        init: |p| [p[4], S::constant(1.2)],
        rhs: |_t, y, p| [
            p[0] * y[0] - p[1] * y[0] * y[1],
            p[2] * y[0] * y[1] - p[3] * y[1],
        ],
    );
    let p_alpha = lv_comp.param("alpha");
    let p_beta = lv_comp.param("beta");
    let p_delta = lv_comp.param("delta");
    let p_gamma = lv_comp.param("gamma");
    let p_prey0 = lv_comp.param("prey0");

    let lv_model = lv_comp.into_channel_model();
    let mut true_lv = lv_model.make_params().unwrap();
    true_lv.set(&p_alpha, 1.15).unwrap();
    true_lv.set(&p_beta, 0.45).unwrap();
    true_lv.set(&p_delta, 0.25).unwrap();
    true_lv.set(&p_gamma, 0.75).unwrap();
    true_lv.set(&p_prey0, 2.4).unwrap();

    let mut pts = Vec::new();
    for i in 0..35 {
        let t = 0.2 * (i as f64);
        pts.push(ChannelPoint::new(t, 0));
        pts.push(ChannelPoint::new(t, 1));
    }
    let y_clean = lv_model.eval(&true_lv, &pts).unwrap();
    let mut seed = 198_045_u64;
    let y_noisy: Vec<f64> = y_clean
        .iter()
        .map(|&v| v + 0.025 * det_normal(&mut seed))
        .collect();

    let mut init_lv = lv_model.make_params().unwrap();
    init_lv.set(&p_alpha, 0.9).unwrap();
    init_lv.set(&p_beta, 0.35).unwrap();
    init_lv.set(&p_delta, 0.32).unwrap();
    init_lv.set(&p_gamma, 0.6).unwrap();
    init_lv.set(&p_prey0, 2.0).unwrap();

    let rep = lv_model
        .fit(&init_lv, &pts, &y_noisy)
        .solver(TrustRegionLm::default().with_geodesic_acceleration(true))
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(&p_alpha).unwrap() - 1.15).abs() < 0.04);
    assert!((rep.value(&p_beta).unwrap() - 0.45).abs() < 0.04);
    assert!((rep.value(&p_delta).unwrap() - 0.25).abs() < 0.03);
    assert!((rep.value(&p_gamma).unwrap() - 0.75).abs() < 0.04);
    assert!((rep.value(&p_prey0).unwrap() - 2.4).abs() < 0.05);
}

#[test]
fn nnls_lasso_recovers_exact_sparse_isotope_dictionary_and_poisson_unfolding() {
    // Build a 20-component overlapping Gaussian template dictionary + unpenalized Constant background.
    // Only templates 3 (amp = 18.0), 9 (amp = 32.0), and 15 (amp = 14.0) are truly active!
    let n = 120;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let k_dict = 20_usize;

    let bg = Constant::new("bg_");
    let mut model = Model::leaf(bg.clone());
    let mut amp_ids = Vec::with_capacity(k_dict);

    for k in 0..k_dict {
        let center = 10.0 + 5.2 * (k as f64);
        let curve: Vec<f64> = x
            .iter()
            .map(|&xi| (-0.5 * ((xi - center) / 3.0).powi(2)).exp())
            .collect();
        let amp = Constant::new(format!("iso{k:02}_"));
        let fc =
            FixedCurve::from_xy(format!("tpl{k:02}_"), &x, &curve, Extrapolation::Clamp).unwrap();
        amp_ids.push(amp.c0());
        model += Model::leaf(amp) * Model::leaf(fc);
    }

    let mut true_p = model.make_params().unwrap();
    true_p.set(bg.c0(), 5.0).unwrap().min(0.0).unwrap();
    for (k, aid) in amp_ids.iter().enumerate() {
        let v = match k {
            3 => 18.0,
            9 => 32.0,
            15 => 14.0,
            _ => 0.0,
        };
        true_p.set(aid, v).unwrap().min(0.0).unwrap();
    }
    let y_clean = model.eval(&true_p, &x).unwrap();
    let mut seed = 2009_2015_u64;
    let y_ols: Vec<f64> = y_clean
        .iter()
        .map(|&v| v + 0.35 * det_normal(&mut seed))
        .collect();

    let mut init_p = model.make_params().unwrap();
    init_p.set(bg.c0(), 2.0).unwrap().min(0.0).unwrap();
    for aid in &amp_ids {
        init_p.set(aid, 1.0).unwrap().min(0.0).unwrap();
    }

    let solver = NnlsLasso::new(3.0).with_penalized_params(amp_ids.clone());
    let rep = model.fit(&init_p, &x, &y_ols).solver(solver).run().unwrap();
    assert!(rep.converged());

    // Unpenalized background recovered accurately
    assert!((rep.value(bg.c0()).unwrap() - 5.0).abs() < 0.25);

    // Active templates recovered accurately with positive standard errors
    for (idx, expected) in [(3_usize, 18.0), (9, 32.0), (15, 14.0)] {
        let v = rep.value(&amp_ids[idx]).unwrap();
        let se = rep.stderr(&amp_ids[idx]).unwrap();
        assert!(
            (v - expected).abs() < 1.8,
            "active template {idx}: got {v}, expected {expected}"
        );
        assert!(se > 0.0);
    }

    // Absent templates shrink to EXACT floating-point 0.0 with projected stderr == 0.0!
    let mut zero_count = 0_usize;
    for (k, aid) in amp_ids.iter().enumerate() {
        if !matches!(k, 3 | 9 | 15) {
            let v = rep.value(aid).unwrap();
            if v == 0.0 {
                zero_count += 1;
                assert_eq!(rep.stderr(aid).unwrap(), 0.0);
            }
        }
    }
    assert!(
        zero_count >= 16,
        "expected at least 16 of 17 absent templates to be exact 0.0, got {zero_count}"
    );

    // Also verify NnlsLasso works directly on Objective::PoissonCash count spectra!
    let y_pois: Vec<f64> = y_clean.iter().map(|&v| det_poisson(v, &mut seed)).collect();
    let rep_pois = model
        .fit(&init_p, &x, &y_pois)
        .objective(Objective::PoissonCash)
        .solver(NnlsLasso::new(1.8).with_penalized_params(amp_ids.clone()))
        .run()
        .unwrap();
    assert!(rep_pois.converged());
    assert!(rep_pois.value(&amp_ids[9]).unwrap() > 20.0);
    let pois_zeros = (0..k_dict)
        .filter(|&k| !matches!(k, 3 | 9 | 15) && rep_pois.value(&amp_ids[k]).unwrap() == 0.0)
        .count();
    assert!(pois_zeros >= 14);
}

#[test]
fn oleary_rust_bounded_varpro_records_active_bounds_and_projects_covariance() {
    // Two Gaussians where peak 1 is strong (+15) and peak 2 sits over a slight dip (-2),
    // so peak 2's non-negativity bound `amplitude >= 0` is strictly KKT-active!
    let x: Vec<f64> = (0..80).map(|i| -10.0 + 0.25 * (i as f64)).collect();
    let g1 = Gaussian::new("g1_");
    let g2 = Gaussian::new("g2_");
    let model = g1.clone() + g2.clone();

    let mut seed = 201_354_u64;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let p1 = 15.0 * (-0.5 * ((xi + 2.5) / 1.2).powi(2)).exp();
            let dip = -2.0 * (-0.5 * ((xi - 3.0) / 1.4).powi(2)).exp();
            p1 + dip + 0.1 * det_normal(&mut seed)
        })
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(g1.amplitude(), 12.0).unwrap().min(0.0).unwrap();
    params.set(g1.center(), -2.3).unwrap();
    params.set(g1.sigma(), 1.0).unwrap().min(0.1).unwrap();

    params.set(g2.amplitude(), 1.0).unwrap().min(0.0).unwrap();
    params.set(g2.center(), 3.0).unwrap().vary(false);
    params.set(g2.sigma(), 1.4).unwrap().vary(false);

    let weights = Weights::Sigma(vec![0.1; x.len()]);
    let rep_vp = model
        .fit(&params, &x, &y)
        .weights(weights.clone())
        .solver(VarPro::default())
        .covariance_mode(CovarianceMode::Conditional)
        .run()
        .unwrap();
    let rep_trf = model
        .fit(&params, &x, &y)
        .weights(weights.clone())
        .solver(Trf::default())
        .covariance_mode(CovarianceMode::Conditional)
        .run()
        .unwrap();

    // Ground-truth reduced active-subspace 1-peak model (with g2 fixed out completely)
    let g1_only = Model::leaf(g1.clone());
    let mut p1_only = g1_only.make_params().unwrap();
    p1_only.set(g1.amplitude(), 12.0).unwrap().min(0.0).unwrap();
    p1_only.set(g1.center(), -2.3).unwrap();
    p1_only.set(g1.sigma(), 1.0).unwrap().min(0.1).unwrap();
    let rep_sub = g1_only
        .fit(&p1_only, &x, &y)
        .weights(weights)
        .run()
        .unwrap();

    assert!(rep_vp.converged());
    assert!(rep_trf.converged());
    assert!(rep_sub.converged());

    // Exact 0.0 physical value (zero softplus round-trip drift), recorded in at_boundary, zero stderr!
    assert_eq!(rep_vp.value(g2.amplitude()).unwrap(), 0.0);
    assert!(
        rep_vp
            .at_boundary
            .iter()
            .any(|n| n == g2.amplitude().as_str())
    );
    assert_eq!(rep_vp.stderr(g2.amplitude()).unwrap(), 0.0);
    assert_eq!(rep_vp.derived(g2.area()).unwrap().stderr, 0.0);

    // Original bound metadata [0, +inf) is preserved on report.params!
    assert_eq!(rep_vp.params.get(g2.amplitude().as_str()).unwrap().min, 0.0);

    // O'Leary & Rust (2013) Schur-projected active-subspace covariance matches the reduced
    // 1-peak model (J_1^T W J_1)^{-1} and Trf!
    assert!(
        (rep_vp.value(g1.amplitude()).unwrap() - rep_sub.value(g1.amplitude()).unwrap()).abs()
            < 1e-4
    );
    assert!(
        (rep_vp.stderr(g1.amplitude()).unwrap() - rep_sub.stderr(g1.amplitude()).unwrap()).abs()
            < 1e-6
    );
    assert!(
        (rep_vp.stderr(g1.center()).unwrap() - rep_sub.stderr(g1.center()).unwrap()).abs() < 1e-6
    );
    assert!(
        (rep_vp.stderr(g1.sigma()).unwrap() - rep_sub.stderr(g1.sigma()).unwrap()).abs() < 1e-6
    );
    assert!(
        (rep_vp.value(g1.amplitude()).unwrap() - rep_trf.value(g1.amplitude()).unwrap()).abs()
            < 1e-3
    );
    assert!(
        (rep_vp.stderr(g1.amplitude()).unwrap() - rep_trf.stderr(g1.amplitude()).unwrap()).abs()
            < 1e-5
    );
}
