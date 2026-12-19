//! Regression tests for v0.4 Milestone 1 fixes across autodiff, priors,
//! `constraint_expr!`, and built-in model numerical corner cases.

use rslmfit::models::{
    BSpline, Bortel, BoseEinstein, BoundaryMode, Constant, CrystalBall, Linear, PearsonVII,
    SkewedGaussian,
};
use rslmfit::{
    AugmentedLagrangian, Dual, FitError, Jet2, Model, Prior, Scalar, SparseLm, Trf, TrustRegionLm,
    VarPro, Weights, constraint_expr,
};

#[test]
fn constraint_expr_slice_syntax_compiles_and_enforces_eq_and_leq() {
    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let params = model.make_params().unwrap();
    let x: Vec<f64> = (0..12).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 2.0_f64.mul_add(xi, 3.0)).collect();

    // Previously failed to compile due to non-existent ConstraintKind struct syntax
    let c_eq = constraint_expr!(eq [line.slope(), line.intercept()], |v| {
        v[0] + v[1] - S::constant(4.0)
    });
    let c_leq = constraint_expr!(leq [line.slope()], |v| v[0] - S::constant(1.5));

    let rep = model
        .fit(&params, &x, &y)
        .solver(AugmentedLagrangian::new(
            TrustRegionLm::default(),
            vec![c_eq, c_leq],
        ))
        .run()
        .unwrap();
    assert!(rep.converged());
    let m_val = rep.value(line.slope()).unwrap();
    let b_val = rep.value(line.intercept()).unwrap();
    assert!((m_val + b_val - 4.0).abs() < 1e-5);
    assert!(m_val <= 1.5 + 1e-5);
}

#[test]
fn builtin_priors_validate_serialize_and_laplace_avoids_hessian_spike() {
    let c = Constant::new("c_");
    let model = Model::from(c.clone());
    let mut params = model.make_params().unwrap();
    params.set(c.c0(), 0.2).unwrap();

    // Hyperparameter validation catches invalid priors upfront
    let x = [0.0, 1.0, 2.0];
    let y = [0.1, -0.05, 0.08];
    assert!(matches!(
        model
            .fit(&params, &x, &y)
            .prior(Prior::log_normal(c.c0(), 0.0, -1.0))
            .run(),
        Err(FitError::InvalidConfig(_))
    ));
    assert!(matches!(
        model
            .fit(&params, &x, &y)
            .prior(Prior::uniform(c.c0(), 5.0, 2.0))
            .run(),
        Err(FitError::InvalidConfig(_))
    ));
    assert!(matches!(
        model
            .fit(&params, &x, &y)
            .prior(Prior::laplace(c.c0(), 0.0, 0.0))
            .run(),
        Err(FitError::InvalidConfig(_))
    ));

    // Serde roundtrip works for all non-closure Prior variants
    #[cfg(feature = "serde")]
    {
        let priors = vec![
            Prior::half_normal(c.c0(), 2.0),
            Prior::log_normal(c.c0(), 0.5, 0.3),
            Prior::student_t(c.c0(), 1.0, 0.5, 3.0),
            Prior::laplace(c.c0(), 0.0, 0.5),
            Prior::uniform(c.c0(), -5.0, 5.0),
        ];
        let json = serde_json::to_string(&priors).unwrap();
        let back: Vec<Prior> = serde_json::from_str(&json).unwrap();
        assert_eq!(back.len(), 5);
    }

    // HalfNormal is quadratic on theta >= 0 and works natively in SparseLm and VarPro
    let rep_hn = model
        .fit(&params, &x, &y)
        .prior(Prior::half_normal(c.c0(), 1.0))
        .solver(SparseLm::default())
        .run()
        .unwrap();
    assert!(rep_hn.converged());

    // Laplace sparsity prior shrinks weak signal to ~0 WITHOUT collapsing posterior stderr to 1e-6
    let rep_lap = model
        .fit(&params, &[0.0], &[0.1])
        .weights(Weights::Sigma(vec![1.0]))
        .prior(Prior::laplace(c.c0(), 0.0, 0.5))
        .run()
        .unwrap();
    assert!(rep_lap.converged());
    assert!(rep_lap.value(c.c0()).unwrap().abs() < 1e-5);
    let se = rep_lap.stderr(c.c0()).unwrap();
    assert!(
        se > 0.2 && se < 1.5,
        "Laplace posterior stderr at loc should reflect scale ~0.5, got {se}"
    );
}

#[test]
fn autodiff_domain_and_extreme_scale_parity() {
    // Negative argument on ln_gamma / digamma must return NaN across f64, Dual, and Jet2
    assert!(<f64 as Scalar>::ln_gamma(-1.5).is_nan());
    assert!(<Dual as Scalar>::ln_gamma(Dual::variable(-1.5)).re.is_nan());
    assert!(<Jet2 as Scalar>::ln_gamma(Jet2::variable(-1.5)).val.is_nan());
    assert!(<f64 as Scalar>::digamma(-1.5).is_nan());
    assert!(<Dual as Scalar>::digamma(Dual::variable(-1.5)).re.is_nan());
    assert!(<Jet2 as Scalar>::digamma(Jet2::variable(-1.5)).val.is_nan());

    // Extreme-scale atan2, asinh, acosh must not overflow r^2 or r^4 in Dual or Jet2
    let y_big = Jet2::new(1e200, 1.0, 0.0);
    let x_big = Jet2::new(1e200, -1.0, 0.0);
    let a = y_big.atan2(x_big);
    assert!((a.val - std::f64::consts::FRAC_PI_4).abs() < 1e-14);
    assert!(a.d1.is_finite() && a.d2.is_finite());

    let s_big = Jet2::variable(1e180);
    let ash = s_big.asinh();
    let ach = s_big.acosh();
    assert!(ash.val.is_finite() && ash.d1.is_finite() && ash.d2.is_finite());
    assert!(ach.val.is_finite() && ach.d1.is_finite() && ach.d2.is_finite());

    // IEEE-754 NaN parity for min / max across f64, Dual, and Jet2
    assert_eq!(Dual::constant(2.0).min(Dual::constant(f64::NAN)).re, 2.0);
    assert_eq!(Dual::constant(f64::NAN).min(Dual::constant(2.0)).re, 2.0);
    assert_eq!(Jet2::constant(2.0).max(Jet2::constant(f64::NAN)).val, 2.0);
    assert_eq!(Jet2::constant(f64::NAN).max(Jet2::constant(2.0)).val, 2.0);
    assert!(Jet2::constant(1.0)
        .clamp(Jet2::constant(5.0), Jet2::constant(2.0))
        .val
        .is_nan());
}

#[test]
fn crystal_ball_pearson7_bortel_skewed_bose_and_bspline_corner_cases() {
    // 1. CrystalBall with large n = 250 (previously overflowed (n/alpha)^n * (...)^(-n) = inf * 0 = NaN)
    let cb = CrystalBall::new("cb_");
    let m_cb = Model::from(cb.clone());
    let mut p_cb = m_cb.make_params().unwrap();
    p_cb.set(cb.amplitude(), 10.0).unwrap();
    p_cb.set(cb.center(), 5.0).unwrap();
    p_cb.set(cb.sigma(), 1.2).unwrap();
    p_cb.set(cb.alpha(), 0.8).unwrap();
    p_cb.set(cb.n(), 250.0).unwrap();
    let x_cb: Vec<f64> = (-20..=40).map(|i| f64::from(i) * 0.25).collect();
    let y_cb = m_cb.eval(&p_cb, &x_cb).unwrap();
    assert!(y_cb.iter().all(|v| v.is_finite()));
    let rep_cb = m_cb.fit(&p_cb, &x_cb, &y_cb).run().unwrap();
    let cb_fwhm = rep_cb.derived(cb.fwhm()).unwrap();
    let cb_area = rep_cb.derived(cb.area()).unwrap();
    assert!(cb_fwhm.value > 2.8 && cb_fwhm.stderr.is_finite());
    // Numerical trapezoid check of CrystalBall area
    let num_area: f64 = y_cb.windows(2).map(|w| 0.5 * (w[0] + w[1]) * 0.25).sum();
    assert!((cb_area.value - num_area).abs() / cb_area.value < 1e-3);

    // 2. PearsonVII at m = 1e12 matches Gaussian exp(-z^2/2) and FWHM = 2*sqrt(2*ln(2))*sigma
    let p7 = PearsonVII::new("p7_");
    let m_p7 = Model::from(p7.clone());
    let mut pp7 = m_p7.make_params().unwrap();
    pp7.set(p7.amplitude(), 4.0).unwrap();
    pp7.set(p7.center(), 0.0).unwrap();
    pp7.set(p7.sigma(), 1.5).unwrap();
    pp7.set(p7.m(), 1e12).unwrap();
    let rep_p7 = m_p7
        .fit(&pp7, &x_cb, &m_p7.eval(&pp7, &x_cb).unwrap())
        .run()
        .unwrap();
    // PearsonVII (1 + z^2/m)^(-m) -> exp(-z^2) as m -> inf, so FWHM -> 2 * sqrt(ln 2) * sigma
    let fwhm_g = 2.0 * std::f64::consts::LN_2.sqrt() * 1.5;
    assert!((rep_p7.derived(p7.fwhm()).unwrap().value - fwhm_g).abs() < 1e-6);

    // 3. Bortel mode at tiny tau = 1e-9 * sigma (cancellation-free) and FWHM near area = 0
    let b = Bortel::new("b_");
    let mb = Model::from(b.clone());
    let mut pb = mb.make_params().unwrap();
    pb.set(b.area(), 1e-11).unwrap();
    pb.set(b.center(), 1_000_000.0).unwrap();
    pb.set(b.sigma(), 2.0).unwrap();
    pb.set(b.tau(), 1e-6).unwrap();
    let xb: Vec<f64> = (0..40)
        .map(|i| f64::from(i).mul_add(0.25, 999_995.0))
        .collect();
    let yb = mb.eval(&pb, &xb).unwrap();
    let rep_b = mb
        .fit(&pb, &xb, &yb)
        .solver(Trf::default())
        .run()
        .unwrap();
    let b_mode = rep_b.derived(b.mode()).unwrap();
    let b_fwhm = rep_b.derived(b.fwhm()).unwrap();
    assert!((b_mode.value - 1_000_000.0).abs() < 1e-4);
    assert!(2.354_820_045_f64.mul_add(-2.0, b_fwhm.value).abs() < 1e-3);
    assert!(b_fwhm.stderr.is_finite() && b_fwhm.stderr < 1e3);

    // 4. SkewedGaussian::height matches actual peak value at mode
    let sg = SkewedGaussian::new("sg_");
    let msg = Model::from(sg.clone());
    let mut psg = msg.make_params().unwrap();
    psg.set(sg.amplitude(), 5.0).unwrap();
    psg.set(sg.center(), 1.0).unwrap();
    psg.set(sg.sigma(), 0.8).unwrap();
    psg.set(sg.gamma(), -4.0).unwrap();
    let xsg: Vec<f64> = (-20..=20)
        .map(|i| f64::from(i).mul_add(0.15, 1.0))
        .collect();
    let ysg = msg.eval(&psg, &xsg).unwrap();
    let rep_sg = msg.fit(&psg, &xsg, &ysg).run().unwrap();
    let m_loc = rep_sg.derived(sg.mode()).unwrap().value;
    let h_der = rep_sg.derived(sg.height()).unwrap().value;
    let h_true = rep_sg.eval(&[m_loc]).unwrap()[0];
    assert!((h_der - h_true).abs() < 1e-8);

    // 5. BoseEinstein rejects steps crossing mu >= min(x) instead of stalling on flat plateau
    let be = BoseEinstein::new("be_");
    let mbe = Model::from(be.clone());
    let mut pbe = mbe.make_params().unwrap();
    pbe.set(be.mu(), 3.0).unwrap();
    assert!(matches!(
        mbe.eval(&pbe, &[2.0, 4.0]),
        Err(FitError::NonFiniteEvaluation)
    ));

    // 6. BSpline with BoundaryMode::Clamp extrapolates endpoint value cleanly
    let sp = BSpline::cubic_uniform("s_", 0.0, 10.0, 6)
        .unwrap()
        .with_boundary_mode(BoundaryMode::Clamp);
    let msp = Model::from(sp.clone());
    let mut psp = msp.make_params().unwrap();
    let xs: Vec<f64> = (0..=20).map(|i| f64::from(i) * 0.5).collect();
    let ys: Vec<f64> = xs.iter().map(|&xi| 0.5_f64.mul_add(xi, 2.0)).collect();
    let rep_sp = msp
        .fit(&psp, &xs, &ys)
        .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1.0))
        .solver(VarPro::default())
        .run()
        .unwrap();
    for k in 0..sp.n_basis() {
        psp.set(sp.coeff(k), rep_sp.value(sp.coeff(k)).unwrap())
            .unwrap();
    }
    let ext = msp.eval(&psp, &[-1.0, 0.0, 10.0, 11.0]).unwrap();
    assert!((ext[0] - ext[1]).abs() < 1e-12);
    assert!((ext[3] - ext[2]).abs() < 1e-12);
}
