//! Audit 2 Milestone 6 tests: periodic/physics/step guess fixes, Chebyshev/BSpline guards,
//! and derived quantities (Voigt::height, Bortel::height/mode/fwhm, SkewedGaussian::mode/fwhm).

use rslmfit::models::{
    BSpline, BiExponential, Bortel, Chebyshev, DampedSine, ErfcStep, Sine, SkewedGaussian, Voigt,
};
use rslmfit::{Component, FitError, Model};

/// W19: Sine & DampedSine guess frequency (not off by 2x, strict crossings),
/// BiExponential small-scale guess, and order-independent ErfcStep guess.
#[test]
fn w19_periodic_biexp_and_step_guess_fixes() {
    // 1. Sine with omega = 2*pi * 3 / 10 = 1.88495... (3 full cycles over [0, 10])
    let x: Vec<f64> = (0..201).map(|i| f64::from(i) * 0.05).collect();
    let omega_true = 3.0 * std::f64::consts::TAU / 10.0;
    let y_sin: Vec<f64> = x.iter().map(|&xi| 4.0 * (omega_true * xi).sin()).collect();

    let s = Sine::new("s_");
    let ms = Model::leaf(s.clone());
    let mut ps = ms.make_params().unwrap();
    s.guess(&x, &y_sin, &mut ps);
    let freq_guess = ps.value(s.frequency()).unwrap();
    assert!(
        (freq_guess - omega_true).abs() / omega_true < 0.25,
        "Sine::guess frequency off! expected ~{omega_true}, got {freq_guess}"
    );

    // 2. DampedSine
    let y_ds: Vec<f64> = x
        .iter()
        .map(|&xi| 4.0 * (-0.1 * xi).exp() * (omega_true * xi).sin())
        .collect();
    let ds = DampedSine::new("d_");
    let mds = Model::leaf(ds.clone());
    let mut pds = mds.make_params().unwrap();
    ds.guess(&x, &y_ds, &mut pds);
    let ds_freq = pds.value(ds.frequency()).unwrap();
    assert!(
        (ds_freq - omega_true).abs() / omega_true < 0.25,
        "DampedSine::guess frequency off! expected ~{omega_true}, got {ds_freq}"
    );

    // 3. BiExponential on small-magnitude data (y ~ 1e-4)
    let x_small: Vec<f64> = (0..20).map(|i| f64::from(i) * 0.01).collect();
    let y_small: Vec<f64> = x_small
        .iter()
        .map(|&xi| 5e-5_f64.mul_add((-xi).exp(), 1e-4 * (-5.0 * xi).exp()))
        .collect();
    let be = BiExponential::new("b_");
    let mbe = Model::leaf(be.clone());
    let mut pbe = mbe.make_params().unwrap();
    be.guess(&x_small, &y_small, &mut pbe);
    assert!(
        pbe.value(be.amplitude_1()).unwrap() < 1e-3,
        "BiExponential::guess should respect small y scale, got {}",
        pbe.value(be.amplitude_1()).unwrap()
    );

    // 4. ErfcStep guess must be invariant to x ordering (reversed x)
    let x_asc: Vec<f64> = (0..40).map(|i| f64::from(i) * 0.25).collect();
    let y_asc: Vec<f64> = x_asc.iter().map(|&xi| if xi < 5.0 { 10.0 } else { 2.0 }).collect();
    let x_rev: Vec<f64> = x_asc.iter().copied().rev().collect();
    let y_rev: Vec<f64> = y_asc.iter().copied().rev().collect();

    let st = ErfcStep::new("st_");
    let mst = Model::leaf(st.clone());
    let mut p_asc = mst.make_params().unwrap();
    let mut p_rev = mst.make_params().unwrap();
    st.guess(&x_asc, &y_asc, &mut p_asc);
    st.guess(&x_rev, &y_rev, &mut p_rev);
    assert!(
        (p_asc.value(st.step()).unwrap() - p_rev.value(st.step()).unwrap()).abs() < 1e-12,
        "ErfcStep::guess should be order-independent: asc={}, rev={}",
        p_asc.value(st.step()).unwrap(),
        p_rev.value(st.step()).unwrap()
    );
}

/// M11: Chebyshev::try_with_window validation and BSpline knot multiplicity & try_coeff.
#[test]
fn m11_chebyshev_and_bspline_validation() {
    let ch = Chebyshev::new("c_", 3);
    assert!(matches!(
        ch.clone().try_with_window(5.0, 5.0),
        Err(FitError::InvalidConfig(_))
    ));
    assert!(matches!(
        ch.try_with_window(5.0, 2.0),
        Err(FitError::InvalidConfig(_))
    ));

    // BSpline with knot multiplicity > degree + 1 must be rejected!
    // degree = 2 => max multiplicity = 3, here 0.5 appears 4 times.
    let bad_knots = vec![0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0];
    let err = BSpline::new("s_", bad_knots, 2).unwrap_err();
    assert!(matches!(err, FitError::InvalidConfig(_)));

    let sp = BSpline::cubic_uniform("s_", 0.0, 1.0, 5).unwrap();
    assert!(sp.try_coeff(0).is_some());
    assert!(sp.try_coeff(4).is_some());
    assert!(sp.try_coeff(5).is_none());
}

/// F18: Derived height/mode/fwhm on Voigt, Bortel, and SkewedGaussian with accurate gradients.
#[test]
fn f18_voigt_bortel_skewed_gaussian_derived_quantities() {
    let x: Vec<f64> = (0..121).map(|i| 0.1_f64.mul_add(f64::from(i), -6.0)).collect();

    // 1. Voigt::height
    let v = Voigt::new("v_");
    let mv = Model::leaf(v.clone());
    let mut pv = mv.make_params().unwrap();
    pv.set(v.area(), 20.0).unwrap();
    pv.set(v.center(), 0.5).unwrap();
    pv.set(v.sigma(), 0.8).unwrap();
    pv.set(v.gamma(), 0.4).unwrap();
    let yv = mv.eval(&pv, &x).unwrap();
    let rep_v = mv.fit(&pv, &x, &yv).run().unwrap();
    let peak_v = mv.eval(&pv, &[0.5]).unwrap()[0];
    let dv_h = rep_v.derived(v.height()).unwrap();
    assert!(
        (dv_h.value - peak_v).abs() < 1e-8,
        "Voigt::height mismatch: derived={}, exact={}",
        dv_h.value,
        peak_v
    );

    // 2. Bortel::mode, Bortel::height, Bortel::fwhm
    let b = Bortel::new("b_");
    let mb = Model::leaf(b.clone());
    let mut pb = mb.make_params().unwrap();
    pb.set(b.area(), 50.0).unwrap();
    pb.set(b.center(), 1.0).unwrap();
    pb.set(b.sigma(), 0.5).unwrap();
    pb.set(b.tau(), 0.8).unwrap();
    let yb = mb.eval(&pb, &x).unwrap();
    let rep_b = mb.fit(&pb, &x, &yb).run().unwrap();
    let b_mode = rep_b.derived(b.mode()).unwrap();
    let b_height = rep_b.derived(b.height()).unwrap();
    let b_fwhm = rep_b.derived(b.fwhm()).unwrap();
    // Mode of low-energy tailed Bortel must be strictly < center (1.0)
    assert!(b_mode.value < 1.0 && b_mode.value > 0.0);
    let exact_h = mb.eval(&pb, &[b_mode.value]).unwrap()[0];
    assert!((b_height.value - exact_h).abs() < 1e-8);
    assert!(b_fwhm.value > 2.35 * 0.5);

    // 3. SkewedGaussian::mode, SkewedGaussian::fwhm
    let sg = SkewedGaussian::new("sg_");
    let msg = Model::leaf(sg.clone());
    let mut psg = msg.make_params().unwrap();
    psg.set(sg.amplitude(), 5.0).unwrap();
    psg.set(sg.center(), 0.0).unwrap();
    psg.set(sg.sigma(), 1.0).unwrap();
    psg.set(sg.gamma(), 2.0).unwrap();
    let ysg = msg.eval(&psg, &x).unwrap();
    let rep_sg = msg.fit(&psg, &x, &ysg).run().unwrap();
    let sg_mode = rep_sg.derived(sg.mode()).unwrap();
    let sg_fwhm = rep_sg.derived(sg.fwhm()).unwrap();
    // Positive gamma skews right => mode > center (0.0)
    assert!(sg_mode.value > 0.0 && sg_mode.value < 2.0);
    assert!(sg_fwhm.value > 0.5 && sg_fwhm.value < 4.0);
}
