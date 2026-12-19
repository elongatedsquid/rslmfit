//! Milestone 3 tests:
//! - Depth-40 shared-subtree DAG memoization in `leaves()`, `make_params()`, `guess()`, `compile()`.
//! - `Model::convolve` & `Model::convolve_grid` radix-2 FFT fast path parity with direct quadrature,
//!   `Jet2` geodesic acceleration (`eval_directional_d2`), and `VarPro` signal-linearity projection
//!   even with free nonlinear kernel parameters.
//! - `FixedCurve::from_xy` Fritsch-Carlson (1980) monotone PCHIP interpolation, monotonicity
//!   preservation, `Extrapolation::{Clamp, Zero, Linear}`, and analytical coordinate derivatives.
//! - Baker & Cousins (1984) `Model::integrate_bins` and `Model::integrate_bin_edges` (`GaussOrder`
//!   degree-13 exactness, narrow-peak bin-width bias elimination, and variable-width Poisson counts).
//! - `Model::warp_x` parametric energy-calibration warping on analytical peaks and PCHIP reference
//!   templates with `VarPro` and `Jet2` directional second derivatives.

use rslmfit::models::{Constant, Gaussian, Linear, Polynomial};
use rslmfit::solvers::{TrustRegionLm, VarPro};
use rslmfit::tape::EvalScratch;
use rslmfit::{
    Extrapolation, FixedCurve, GaussOrder, Model, Objective, bin_intervals, dual_component,
};

#[test]
fn deep_shared_dag_memoizes_leaves_make_params_and_compile_in_linear_time() {
    let lin = Linear::new("l_");
    let mut dag = Model::from(lin.clone());
    // Depth 42 shared DAG has > 4.3e12 tree paths; unmemoized collect_leaves would hang/OOM!
    for _ in 0..42 {
        dag = (dag.clone() + dag) * 0.5;
    }
    let leaves = dag.leaves();
    assert_eq!(leaves.len(), 43); // 1 Linear + 42 FixedScalar(0.5)
    let mut params = dag.make_params().unwrap();
    let x = [0.0, 1.0, 2.0, 3.0];
    let y = [1.0, 3.0, 5.0, 7.0];
    dag.guess(&x, &y, &mut params);
    let compiled = dag.compile(&params).unwrap();
    let mut sc = EvalScratch::new(&compiled, x.len());
    let vals = compiled.eval(&mut sc, &x, compiled.initial_phi()).unwrap();
    for (&vi, &yi) in vals.iter().zip(y.iter()) {
        assert!((vi - yi).abs() < 1e-10);
    }
    assert!((params.value(lin.slope()).unwrap() - 2.0).abs() < 1e-10);
}

#[test]
fn convolve_fft_matches_direct_quadrature_supports_jet2_and_varpro() {
    let p1 = Gaussian::new("p1_");
    let bkg = Linear::new("b_");
    let irf = Gaussian::new("irf_");

    let sig = p1.clone() + bkg.clone();
    let ker = Model::from(irf.clone());
    let dx = 0.25_f64;
    let conv = sig.convolve_grid(ker, dx, 24).unwrap();

    let mut params = conv.make_params().unwrap();
    params.set(p1.amplitude(), 12.0).unwrap();
    params.set(p1.center(), 5.3).unwrap();
    params.set(p1.sigma(), 0.7).unwrap();
    params.set(bkg.slope(), 0.15).unwrap();
    params.set(bkg.intercept(), 1.0).unwrap();
    // Fix kernel amplitude so total scale is identifiable while keeping irf_sigma FREE!
    params.fix(irf.amplitude(), 1.0 / (std::f64::consts::TAU.sqrt() * 0.4)).unwrap();
    params.fix(irf.center(), 0.0).unwrap();
    params.set(irf.sigma(), 0.4).unwrap();

    // 1. Uniform grid triggers radix-2 FFT fast path; breaking uniformity on point 0 by 1e-6
    // forces direct quadrature. Both value and Jacobian must agree!
    let x_uni: Vec<f64> = (0..48).map(|i| (i as f64) * dx).collect();
    let mut x_pert = x_uni.clone();
    x_pert[0] += 1e-4; // breaks uniform spacing check; compare points 1..48!

    let compiled = conv.compile(&params).unwrap();
    let mut sc1 = EvalScratch::new(&compiled, x_uni.len());
    let mut sc2 = EvalScratch::new(&compiled, x_pert.len());
    let phi0 = compiled.initial_phi().to_vec();
    let (v_fft_s, j_fft_s) = compiled.eval_and_jacobian(&mut sc1, &x_uni, &phi0).unwrap();
    let v_fft = v_fft_s.to_vec();
    let j_fft = j_fft_s.to_vec();
    let (v_dir, j_dir) = compiled.eval_and_jacobian(&mut sc2, &x_pert, &phi0).unwrap();
    let m = x_uni.len();
    let p = compiled.n_free();
    for i in 1..m {
        assert!(
            (v_fft[i] - v_dir[i]).abs() < 1e-11,
            "value mismatch at {i}: {} vs {}",
            v_fft[i],
            v_dir[i]
        );
        for c in 0..p {
            assert!(
                (j_fft[c * m + i] - j_dir[c * m + i]).abs() < 1e-10,
                "jac mismatch at ({i}, {c}): {} vs {}",
                j_fft[c * m + i],
                j_dir[c * m + i]
            );
        }
    }

    // 2. Jet2 directional second derivative matches central FD
    let vel: Vec<f64> = (0..p).map(|j| 0.05 * ((j + 1) as f64)).collect();
    let d2_opt = compiled
        .eval_directional_d2(&mut sc1, &x_uni, &phi0, &vel)
        .unwrap();
    let d2 = d2_opt.expect("Convolve1D should support eval_jet2_into").to_vec();
    let h = 1e-4_f64;
    let phi_p: Vec<f64> = phi0.iter().zip(&vel).map(|(&a, &v)| h.mul_add(v, a)).collect();
    let phi_m: Vec<f64> = phi0.iter().zip(&vel).map(|(&a, &v)| (-h).mul_add(v, a)).collect();
    let vp = compiled.eval(&mut sc1, &x_uni, &phi_p).unwrap().to_vec();
    let vm = compiled.eval(&mut sc1, &x_uni, &phi_m).unwrap().to_vec();
    for i in 0..m {
        let fd_d2 = 2.0f64.mul_add(-v_fft[i], vp[i] + vm[i]) / (h * h);
        assert!(
            (d2[i] - fd_d2).abs() < 1e-5 * fd_d2.abs().max(1.0),
            "Jet2 d2 mismatch at {i}: {} vs {fd_d2}",
            d2[i]
        );
    }

    // 3. VarPro analytically projects linear signal params (p1_amplitude, b_slope, b_intercept)
    // even while nonlinear p1_center, p1_sigma, and irf_sigma are free!
    let y_target = v_fft;
    let mut fit_params = params.clone();
    // Perturb linear parameters wildly (amplitude = 0.0!) and nonlinear parameters moderately
    fit_params.set(p1.amplitude(), 0.0).unwrap();
    fit_params.set(bkg.slope(), -2.0).unwrap();
    fit_params.set(bkg.intercept(), 10.0).unwrap();
    fit_params.set(p1.center(), 5.0).unwrap();
    fit_params.set(p1.sigma(), 0.85).unwrap();
    fit_params.set(irf.sigma(), 0.32).unwrap();

    let fit_compiled = conv.compile(&fit_params).unwrap();
    let idx_amp = fit_compiled.mapping().index_of(p1.amplitude().as_str()).unwrap();
    assert!(
        fit_compiled.is_linear_param(idx_amp),
        "signal amplitude must remain linear in Convolve1D for VarPro!"
    );

    let rep = conv
        .fit(&fit_params, &x_uni, &y_target)
        .solver(VarPro::default())
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(p1.amplitude()).unwrap() - 12.0).abs() < 1e-6);
    assert!((rep.value(p1.center()).unwrap() - 5.3).abs() < 1e-6);
    assert!((rep.value(irf.sigma()).unwrap() - 0.4).abs() < 1e-6);
}

#[test]
fn fixed_curve_from_xy_pchip_monotonicity_extrapolation_and_derivatives() {
    // Monotone step-like data where cubic spline would overshoot/ring, PCHIP stays in [0, 1]!
    let xr = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let yr = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];

    let fc_clamp = FixedCurve::from_xy("t_", &xr, &yr, Extrapolation::Clamp).unwrap();
    let fc_zero = FixedCurve::from_xy("z_", &xr, &yr, Extrapolation::Zero).unwrap();
    let fc_lin = FixedCurve::from_xy("l_", &xr, &yr, Extrapolation::Linear).unwrap();

    let m_clamp = Model::leaf(fc_clamp);
    let p_empty = m_clamp.make_params().unwrap();
    let probe: Vec<f64> = (0..=50).map(|i| (i as f64) * 0.1).collect();
    let vals = m_clamp.eval(&p_empty, &probe).unwrap();
    for w in vals.windows(2) {
        assert!(
            w[1] >= w[0] - 1e-15 && (0.0..=1.0).contains(&w[1]),
            "PCHIP violated monotonicity/bounds: {} -> {}",
            w[0],
            w[1]
        );
    }

    // Check extrapolation modes
    let ext_x = [-1.0, 6.0];
    assert_eq!(m_clamp.eval(&p_empty, &ext_x).unwrap(), vec![0.0, 1.0]);
    assert_eq!(
        Model::leaf(fc_zero).eval(&p_empty, &ext_x).unwrap(),
        vec![0.0, 0.0]
    );

    // Check exact analytical 1st and 2nd derivatives against central FD on smooth cubic data
    let xr2 = [0.0_f64, 1.0, 2.5, 4.0];
    let yr2: Vec<f64> = xr2.iter().map(|&u| u.mul_add(u, 2.0 * u)).collect();
    let fc2 = FixedCurve::from_xy("q_", &xr2, &yr2, Extrapolation::Linear).unwrap();
    let u_test = 1.73_f64;
    let (v0, d1, d2) = fc2.eval_pchip_derivatives(u_test).unwrap();
    let h = 1e-4_f64;
    let vp = fc2.eval_pchip_derivatives(u_test + h).unwrap().0;
    let vm = fc2.eval_pchip_derivatives(u_test - h).unwrap().0;
    assert!(((vp - vm) / (2.0 * h) - d1).abs() < 1e-7);
    assert!((2.0f64.mul_add(-v0, vp + vm) / (h * h) - d2).abs() < 1e-6);
    assert_eq!(Model::leaf(fc_lin).eval(&p_empty, &ext_x).unwrap(), vec![0.0, 1.0]);
}

#[test]
fn baker_cousins_bin_integration_exact_degree13_and_eliminates_narrow_peak_bias() {
    // 1. 7-point Gauss-Legendre integrates u^12 over [-1, 1] (average = 1/13) to machine precision!
    let poly12 = dual_component!(
        "p_",
        "Deg12",
        [rslmfit::ParamSpec::new("c", 1.0, rslmfit::ParamLinearity::Linear)],
        |x: f64, p| {
            let u = S::constant(x);
            let u2 = u * u;
            let u4 = u2 * u2;
            p[0] * u4 * u4 * u4
        }
    );
    let m_int = Model::leaf(poly12)
        .integrate_bins(2.0, GaussOrder::Seven)
        .unwrap();
    let p_int = m_int.make_params().unwrap();
    let val = m_int.eval(&p_int, &[0.0]).unwrap()[0];
    assert!(
        (val - (1.0 / 13.0)).abs() < 1e-14,
        "7-pt Gauss-Legendre average of x^12 on [-1, 1] should be 1/13, got {val}"
    );

    // 2. Narrow Gaussian peak (sigma = 0.35 < bin width dx = 1.0):
    // True histogram counts are exact integrals over [x_i - 0.5, x_i + 0.5].
    // Point-evaluated model overestimates sigma by ~sqrt(0.35^2 + 1/12) = 0.453 (+30% bias!),
    // while `integrate_bins(1.0, GaussOrder::Five)` recovers sigma = 0.35 exactly!
    let true_amp = 500.0_f64;
    let true_mu = 4.2_f64;
    let true_sig = 0.35_f64;
    let dx = 1.0_f64;
    let centers: Vec<f64> = (0..10).map(f64::from).collect();
    let y_binned: Vec<f64> = centers
        .iter()
        .map(|&xc| {
            // Exact analytical average of A * exp(-0.5 * ((u - mu)/sig)^2) over [xc - 0.5, xc + 0.5]
            let a = (xc - 0.5 - true_mu) / (std::f64::consts::SQRT_2 * true_sig);
            let b = (xc + 0.5 - true_mu) / (std::f64::consts::SQRT_2 * true_sig);
            true_amp
                * (0.5 * std::f64::consts::TAU).sqrt()
                * true_sig
                * (rslmfit::special::erf(b) - rslmfit::special::erf(a))
                / dx
        })
        .collect();

    let g = Gaussian::new("g_");
    let point_model = Model::from(g.clone());
    let binned_model = point_model
        .clone()
        .integrate_bins(dx, GaussOrder::Five)
        .unwrap();

    let mut init = binned_model.make_params().unwrap();
    init.set(g.amplitude(), 300.0).unwrap();
    init.set(g.center(), 4.0).unwrap();
    init.set(g.sigma(), 0.6).unwrap();

    let rep_point = point_model.fit(&init, &centers, &y_binned).run().unwrap();
    let rep_binned = binned_model
        .fit(&init, &centers, &y_binned)
        .solver(VarPro::default())
        .run()
        .unwrap();

    let err_point = (rep_point.value(g.sigma()).unwrap() - true_sig).abs();
    let err_binned = (rep_binned.value(g.sigma()).unwrap() - true_sig).abs();
    assert!(
        err_point > 0.08,
        "point evaluation should exhibit finite-bin-width sigma bias, got {err_point}"
    );
    assert!(
        err_binned < 2e-4,
        "bin-integrated model should eliminate narrow-peak bias, got err={err_binned}"
    );

    // 3. Variable-width bin edges with total counts (`average = false`) under PoissonCash
    let edges = [0.0, 1.5, 3.0, 3.8, 4.2, 4.6, 5.5, 7.5, 10.0];
    let intervals = bin_intervals(&edges).unwrap();
    let var_bin_model = Model::from(g.clone())
        .integrate_bin_edges(GaussOrder::Seven, false)
        .unwrap();
    let mut true_p = var_bin_model.make_params().unwrap();
    true_p.set(g.amplitude(), 200.0).unwrap();
    true_p.set(g.center(), 4.15).unwrap();
    true_p.set(g.sigma(), 0.45).unwrap();
    let y_var = var_bin_model.eval(&true_p, &intervals).unwrap();

    let rep_var = var_bin_model
        .fit(&init, &intervals, &y_var)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();
    assert!(rep_var.converged());
    assert!((rep_var.value(g.center()).unwrap() - 4.15).abs() < 1e-6);
    assert!((rep_var.value(g.sigma()).unwrap() - 0.45).abs() < 1e-6);
}

#[test]
fn warp_x_recovers_quadratic_energy_calibration_and_pchip_template_amplitude() {
    // Reference template spectrum on true energy grid E in [0, 20]
    let e_ref: Vec<f64> = (0..=200).map(|i| (i as f64) * 0.1).collect();
    let y_ref: Vec<f64> = e_ref
        .iter()
        .map(|&e| {
            10.0f64.mul_add(
                (-0.5 * ((e - 6.5) / 0.8).powi(2)).exp(),
                6.0 * (-0.5 * ((e - 13.0) / 1.1).powi(2)).exp(),
            )
        })
        .collect();

    let tmpl = FixedCurve::from_xy("ref_", &e_ref, &y_ref, Extrapolation::Clamp).unwrap();
    let scale_c = Constant::new("amp_");
    let bkg = Constant::new("bkg_");
    // Outer model in true energy E: amp * ref(E) + bkg
    let outer = Model::from(scale_c.clone()) * Model::leaf(tmpl) + Model::from(bkg.clone());

    // Channel-to-energy quadratic calibration: E(ch) = c0 + c1 * ch + c2 * ch^2
    let cal = Polynomial::new("cal_", 2);
    let warped = outer.warp_x(Model::from(cal.clone())).unwrap();

    let channels: Vec<f64> = (0..80).map(f64::from).collect();
    let mut true_params = warped.make_params().unwrap();
    true_params.set(scale_c.c0(), 3.5).unwrap();
    true_params.set(bkg.c0(), 1.2).unwrap();
    true_params.set(cal.coeff(0), 0.4).unwrap();
    true_params.set(cal.coeff(1), 0.22).unwrap();
    true_params.set(cal.coeff(2), 0.0003).unwrap();
    let y_obs = warped.eval(&true_params, &channels).unwrap();

    // Perturb initial guess (including setting linear amplitude to 0.5 and offset/gain off by >10%)
    let mut guess = warped.make_params().unwrap();
    guess.set(scale_c.c0(), 0.5).unwrap();
    guess.set(bkg.c0(), 0.0).unwrap();
    guess.set(cal.coeff(0), 0.0).unwrap();
    guess.set(cal.coeff(1), 0.245).unwrap();
    guess.set(cal.coeff(2), 0.0).unwrap();

    // Verify VarPro recognizes amp_c0 and bkg_c0 as jointly linear through warp_x!
    let compiled = warped.compile(&guess).unwrap();
    let idx_amp = compiled.mapping().index_of(scale_c.c0().as_str()).unwrap();
    assert!(compiled.is_linear_param(idx_amp));

    let rep_vp = warped
        .fit(&guess, &channels, &y_obs)
        .solver(VarPro::default())
        .run()
        .unwrap();
    assert!(rep_vp.converged());
    assert!((rep_vp.value(scale_c.c0()).unwrap() - 3.5).abs() < 1e-5);
    assert!((rep_vp.value(bkg.c0()).unwrap() - 1.2).abs() < 1e-5);
    assert!((rep_vp.value(cal.coeff(0)).unwrap() - 0.4).abs() < 1e-5);
    assert!((rep_vp.value(cal.coeff(1)).unwrap() - 0.22).abs() < 1e-5);
    assert!((rep_vp.value(cal.coeff(2)).unwrap() - 0.0003).abs() < 1e-6);

    // Also verify Jet2 geodesic acceleration works cleanly on smooth warped models
    let g_peak = Gaussian::new("gp_");
    let smooth_warped = Model::from(g_peak.clone())
        .warp_x(Model::from(cal.clone()))
        .unwrap();
    let mut sp = smooth_warped.make_params().unwrap();
    sp.fix(g_peak.center(), 10.0).unwrap();
    sp.fix(g_peak.sigma(), 1.2).unwrap();
    sp.set(g_peak.amplitude(), 8.0).unwrap();
    sp.set(cal.coeff(0), 0.3).unwrap();
    sp.set(cal.coeff(1), 0.23).unwrap();
    sp.fix(cal.coeff(2), 0.0).unwrap();
    let y_sw = smooth_warped.eval(&sp, &channels).unwrap();
    sp.set(cal.coeff(0), 0.0).unwrap();
    sp.set(cal.coeff(1), 0.25).unwrap();
    let rep_geo = smooth_warped
        .fit(&sp, &channels, &y_sw)
        .solver(TrustRegionLm::default().with_geodesic_acceleration(true))
        .run()
        .unwrap();
    assert!(rep_geo.converged());
    assert!((rep_geo.value(cal.coeff(0)).unwrap() - 0.3).abs() < 1e-7);
}
