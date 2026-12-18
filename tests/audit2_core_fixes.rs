//! Regression & unit test suite for Milestone 1 core engine fixes:
//! B1, B6, B7, B8, W1 (Model::eval & to_latent), W2, M1-M7, M12 (EvalScratch), M14, M15, F4.

#![allow(clippy::suboptimal_flops)]

use rslmfit::models::{Constant, Gaussian, Linear, PowerLaw, PseudoVoigt};
use rslmfit::{
    Component, Dual, EvalScratch, FdComponent, FdMode, FitError, Jet2, Model, ParamLinearity,
    ParamSpec, Scalar, Tie, dual_component, special, tie_expr,
};

#[test]
fn b6_m2_faddeeva_w_near_real_stokes_strip_and_extreme_args() {
    // Near-real Stokes strip: |x| + y >= 7 with tiny y > 0 must include exp(-x^2) core!
    // At z = 7.0 + 1e-30 i, Re[w(z)] = exp(-49) + O(1e-32) = 5.242885663363464e-22.
    let (re_tiny, _) = special::faddeeva_w(7.0, 1e-30);
    let exact_core = (-49.0_f64).exp();
    assert!(
        (re_tiny - exact_core).abs() / exact_core < 1e-10,
        "faddeeva_w(7.0, 1e-30) lost Stokes core: got={re_tiny:e}, expected={exact_core:e}"
    );
    // Continuity at y = 0 vs y = 1e-30 (where Gaussian core dominates) across x = 7..10
    for &x in &[7.0_f64, 8.0, 9.0, 10.0] {
        let (re0, _) = special::faddeeva_w(x, 0.0);
        let (re1, _) = special::faddeeva_w(x, 1e-30);
        let expected = re0 + (1e-30 / (std::f64::consts::PI.sqrt() * x * x)) * (1.0 + 1.5 / (x * x));
        assert!(
            re1 > 0.0 && re1.is_finite(),
            "faddeeva_w({x}, 1e-30) non-positive: {re1}"
        );
        assert!(
            (re1 - expected).abs() <= 1e-2 * expected,
            "mismatch at x={x}: re1={re1:e}, expected={expected:e}"
        );
    }

    // M2: Negative imaginary axis overflow at x = 0, y = -30 must NOT return NaN im
    let (re_neg, im_neg) = special::faddeeva_w(0.0, -30.0);
    assert!(re_neg.is_infinite() && re_neg > 0.0);
    assert_eq!(im_neg, 0.0, "expected im=0.0 at (0,-30), got {im_neg}");

    // M2: Extreme |z| = 1e200 and +inf must remain well-defined
    let (re_big, im_big) = special::faddeeva_w(1e200, 1.0);
    let expected_im = (1.0 / std::f64::consts::PI.sqrt()) / 1e200;
    assert!(re_big.is_finite() && re_big >= 0.0);
    assert!(
        (im_big - expected_im).abs() / expected_im < 1e-12,
        "faddeeva_w(1e200, 1.0) im={im_big:e} vs {expected_im:e}"
    );
    let (re_inf, im_inf) = special::faddeeva_w(f64::INFINITY, 1.0);
    assert_eq!(re_inf, 0.0);
    assert_eq!(im_inf, 0.0);

    // erfcx_deriv2 continuity across x = 20.0
    let d2_lo = special::erfcx_deriv2(19.9999);
    let d2_hi = special::erfcx_deriv2(20.0001);
    assert!(
        (d2_lo - d2_hi).abs() / d2_lo.abs() < 1e-4,
        "erfcx_deriv2 jump at 20: lo={d2_lo}, hi={d2_hi}"
    );
}

#[test]
fn b7_m1_dual_jet2_pow_at_zero_primal_ord_and_extreme_guards() {
    // B7a: 0.0^p where p is differentiable (p = 2.0) must NOT produce NaN derivatives
    let d = Dual::constant(0.0).pow(Dual::variable(2.0));
    assert_eq!(d.re, 0.0);
    assert_eq!(d.eps, 0.0);
    let j = Jet2::constant(0.0).pow(Jet2::new(2.0, 1.0, 0.0));
    assert_eq!(j.val, 0.0);
    assert_eq!(j.d1, 0.0);
    assert_eq!(j.d2, 0.0);

    // B7b: Primal-only PartialEq / PartialOrd so AD kernels take identical branches to f64
    let guard = dual_component!(
        "g_",
        "Guard",
        [ParamSpec::new("a", 0.0, ParamLinearity::Nonlinear)],
        |_x: f64, p| {
            if p[0] <= S::constant(0.0) {
                S::constant(1.0)
            } else {
                p[0].ln()
            }
        }
    );
    let model = Model::leaf(guard);
    let params = model.make_params().unwrap();
    let compiled = model.compile(&params).unwrap();
    let mut sc = EvalScratch::new(&compiled, 2);
    let v = compiled
        .eval(&mut sc, &[1.0, 2.0], compiled.initial_phi())
        .unwrap()
        .to_vec();
    let (vj, jac) = compiled
        .eval_and_jacobian(&mut sc, &[1.0, 2.0], compiled.initial_phi())
        .unwrap();
    assert_eq!(v, vec![1.0, 1.0]);
    assert_eq!(vj, &[1.0, 1.0]);
    assert_eq!(jac, &[0.0, 0.0]);

    // M1: powi(i32::MIN) must not panic or wrap
    let d_min = Dual::variable(2.0).powi(i32::MIN);
    assert_eq!(d_min.re, 0.0);
    assert_eq!(d_min.eps, 0.0);
    let j_min = Jet2::new(2.0, 1.0, 0.0).powi(i32::MIN);
    assert_eq!(j_min.val, 0.0);
    assert_eq!(j_min.d1, 0.0);
    assert_eq!(j_min.d2, 0.0);

    // M1: Jet2 erf/erfc/atan at 1e308 must not produce 0 * inf = NaN
    let j_big = Jet2::new(1e308, 1.0, 0.0);
    assert!(j_big.erf().d2.is_finite());
    assert!(j_big.erfc().d2.is_finite());
    assert!(j_big.atan().d2.is_finite());

    // M1: abs(NaN) must preserve NaN derivative
    assert!(Dual::variable(f64::NAN).abs().eps.is_nan());
    assert!(Jet2::new(f64::NAN, 1.0, 0.0).abs().d1.is_nan());
}

#[test]
fn b8_superset_parameters_do_not_pollute_restricted_model_dof_or_ftest() {
    let p1 = Gaussian::new("p1_");
    let p2 = Gaussian::new("p2_");
    let bkg = Constant::new("bkg_");

    let full_model = p1.clone() + p2.clone() + bkg.clone();
    let restricted_model = p1.clone() + bkg.clone();

    let x: Vec<f64> = (0..40).map(|i| 80.0 + f64::from(i)).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let noise = if i % 2 == 0 { 0.3 } else { -0.3 };
            100.0 * (-0.5 * ((xi - 100.0) / 2.5).powi(2)).exp() + 10.0 + noise
        })
        .collect();

    let mut shared_params = full_model.make_params().unwrap();
    shared_params.set(p1.amplitude(), 90.0).unwrap();
    shared_params.set(p1.center(), 99.5).unwrap();
    shared_params.set(p1.sigma(), 2.8).unwrap();
    shared_params.set(p2.amplitude(), 5.0).unwrap();
    shared_params.set(p2.center(), 110.0).unwrap();
    shared_params.set(p2.sigma(), 2.0).unwrap();
    shared_params.set(bkg.c0(), 10.0).unwrap();

    // Passing the superset `shared_params` to `restricted_model` must ONLY compile p1 + bkg (4 free params), NOT p2!
    let rep_rest = restricted_model.fit(&shared_params, &x, &y).run().unwrap();
    assert_eq!(rep_rest.param_names.len(), 4);
    assert_eq!(rep_rest.dof, 36);
    assert!(rep_rest.condition_number.is_finite());

    let rep_full = full_model.fit(&shared_params, &x, &y).run().unwrap();
    assert_eq!(rep_full.dof, 33);
    let ft = rep_full.f_test(&rep_rest).unwrap();
    assert_eq!(ft.df_num, 3);
}

#[test]
fn w1_w2_m3_m4_m5_m6_m7_m14_tape_expr_params_fd_and_error_fixes() {
    // W1: Model::eval must evaluate exact physical parameter values even at exact bounds or < 1e-12
    let pv = PseudoVoigt::new("pv_");
    let pv_m = Model::from(pv.clone());
    let mut pv_p = pv_m.make_params().unwrap();
    pv_p.set(pv.amplitude(), 10.0).unwrap();
    pv_p.set(pv.center(), 0.0).unwrap();
    let gamma = (2.0_f64 * 2.0_f64.ln()).sqrt();
    pv_p.set(pv.hwhm(), gamma).unwrap();
    pv_p.set(pv.fraction(), 0.0).unwrap(); // exact lower bound of Box [0, 1]
    let y_pv = pv_m.eval(&pv_p, &[0.0, 2.0]).unwrap();
    let expected_g = 10.0 * (-0.5 * 4.0_f64).exp();
    assert!(
        (y_pv[1] - expected_g).abs() < 1e-13,
        "Model::eval distorted exact-bound fraction=0.0: got={}, expected={expected_g}",
        y_pv[1]
    );

    // W2: eval_directional_d2 must return Err(NonFiniteEvaluation) when jet.val is NaN (e.g. PowerLaw at x = -1)
    let pw = Model::from(PowerLaw::new("pw_"));
    let pw_p = pw.make_params().unwrap();
    let pw_c = pw.compile(&pw_p).unwrap();
    let mut sc = EvalScratch::new(&pw_c, 2);
    let d2_res = pw_c.eval_directional_d2(&mut sc, &[-1.0, 2.0], pw_c.initial_phi(), &[0.1, 0.1]);
    assert!(matches!(d2_res, Err(FitError::NonFiniteEvaluation)));

    // M3: BinaryOp::Div with ui = 0.0 and subnormal vi = 1e-310 must not produce NaN in eval_and_jacobian
    let num = Constant::new("n_");
    let den = Constant::new("d_");
    let div_m = Model::from(num.clone()) / Model::from(den.clone());
    let mut div_p = div_m.make_params().unwrap();
    div_p.fix(num.c0(), 0.0).unwrap();
    div_p.set(den.c0(), 1e-310).unwrap();
    let div_c = div_m.compile(&div_p).unwrap();
    let mut sc_d = EvalScratch::new(&div_c, 1);
    let (dv, _) = div_c
        .eval_and_jacobian(&mut sc_d, &[1.0], div_c.initial_phi())
        .unwrap();
    assert_eq!(dv[0], 0.0);

    // M4: Shared-Arc DAG expression `sig.clone() / (sig + bkg)` must succeed in make_params() and eval()
    let sig = Model::from(Gaussian::new("s_"));
    let bkg = Model::from(Constant::new("b_"));
    let dag = sig.clone() / (sig + bkg);
    let dag_p = dag.make_params().unwrap();
    assert_eq!(dag_p.len(), 4);
    let dag_y = dag.eval(&dag_p, &[0.0, 1.0]).unwrap();
    assert!(dag_y.iter().all(|v| v.is_finite()));

    // M5: FdComponent (Forward, Central, Ridders) must respect ParamSpec::min = 0.0 without stepping < 0
    for mode in [FdMode::Forward, FdMode::Central, FdMode::Ridders] {
        let fd = FdComponent::new(
            "f_",
            "SqrtSafe",
            vec![ParamSpec::new("k", 1e-4, ParamLinearity::Nonlinear).with_min(0.0)],
            move |xs: &[f64], p: &[f64], out: &mut [f64]| {
                for (&xi, oi) in xs.iter().zip(out.iter_mut()) {
                    assert!(p[0] >= 0.0, "FdComponent ({mode:?}) stepped below min=0.0: {}", p[0]);
                    *oi = (p[0] * xi).sqrt();
                }
            },
        )
        .with_fd_mode(mode);
        // Verify physical local Jacobian directly via Component::eval_and_jacobian_into
        let mut out_v = vec![0.0; 3];
        let mut jac_v = vec![0.0; 3];
        assert!(fd.eval_and_jacobian_into(&[1.0, 4.0, 9.0], &[1e-4], &mut out_v, &mut jac_v));
        // d/dk sqrt(k * x) = 0.5 * sqrt(x / k); at k=1e-4, x=4.0 => 0.5 * 200 = 100.0
        assert!(
            (jac_v[1] - 100.0).abs() < 1e-2,
            "mode={mode:?}, jac[1]={} vs 100.0",
            jac_v[1]
        );
    }

    // M6: is_linear_param queried directly on a nonlinearly-tied parameter must return false
    let c1 = Constant::new("a_");
    let c2 = Constant::new("b_");
    let m_nl = Model::from(c1.clone()) + Model::from(c2.clone());
    let mut p_nl = m_nl.make_params().unwrap();
    p_nl.set(c1.c0(), 4.0).unwrap();
    p_nl.tie(c2.c0(), tie_expr!([c1.c0()], |v| v[0].sqrt())).unwrap();
    let c_nl = m_nl.compile(&p_nl).unwrap();
    let idx_b = c_nl.mapping().index_of(c2.c0().as_str()).unwrap();
    assert!(!c_nl.is_linear_param(idx_b));

    // M7 + F4: vary(true) clears tie, untie() works, bounds overflow rejected, ParamSpec::with_max works
    let line = Linear::new("l_");
    let m_l = Model::from(line.clone());
    let mut p_l = m_l.make_params().unwrap();
    p_l.tie(line.intercept(), Tie::alias(line.slope())).unwrap();
    p_l.get_mut(line.intercept()).unwrap().vary(true);
    assert!(p_l.get(line.intercept()).unwrap().tie.is_none());
    p_l.tie(line.intercept(), Tie::alias(line.slope())).unwrap();
    p_l.untie(line.intercept()).unwrap();
    assert!(p_l.get(line.intercept()).unwrap().vary);
    assert!(p_l.get(line.intercept()).unwrap().tie.is_none());

    let overflow_res = p_l.get_mut(line.slope()).unwrap().bounds(-1e308, 1e308);
    assert!(matches!(overflow_res, Err(FitError::InvalidBounds { .. })));

    let spec = ParamSpec::new("x", 0.0, ParamLinearity::Linear).with_max(10.0);
    assert_eq!(spec.max, 10.0);

    // M14: FitError implements Clone + PartialEq
    let e1 = FitError::NoFreeParameters;
    let e2 = e1.clone();
    assert_eq!(e1, e2);
}
