//! Integration tests for Phase 6: arbitrary-degree `BSpline` and penalized P-splines
//! (`Prior::smoothness_l2`) composed with nonlinear peaks and `VarPro`.

#![allow(clippy::suboptimal_flops)]

use rslmfit::models::{BSpline, Gaussian};
use rslmfit::{EvalScratch, Model, Prior, TrustRegionLm, VarPro};

#[test]
fn bspline_partition_of_unity_and_exact_jacobian() {
    let spline = BSpline::cubic_uniform("s_", 0.0, 10.0, 10).unwrap();
    assert_eq!(spline.n_basis(), 10);
    assert_eq!(spline.degree(), 3);

    // Partition of unity: sum_k B_{k,d}(x) == 1.0 everywhere on [0, 10] including endpoints.
    let mut row = vec![0.0; spline.n_basis()];
    for i in 0..=100 {
        let x = 0.1 * (i as f64);
        spline.eval_basis(x, &mut row);
        let sum: f64 = row.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-13,
            "partition of unity violated at x={x}: sum={sum}"
        );
        assert!(row.iter().all(|&b| (-1e-15..=1.0 + 1e-15).contains(&b)));
    }

    // Outside support returns 0.
    spline.eval_basis(-0.5, &mut row);
    assert!(row.iter().all(|&b| b == 0.0));
    spline.eval_basis(10.5, &mut row);
    assert!(row.iter().all(|&b| b == 0.0));

    // Verify analytical Jacobian against central finite differences.
    let model = Model::leaf(spline.clone());
    let mut params = model.make_params().unwrap();
    for k in 0..spline.n_basis() {
        params.set(spline.coeff(k), 0.5 + 0.3 * (k as f64)).unwrap();
    }
    let compiled = model.compile(&params).unwrap();
    let x: Vec<f64> = (0..25).map(|i| 0.4 * (i as f64)).collect();
    let phi = compiled.mapping().initial_phi().to_vec();
    let mut scratch = EvalScratch::new(&compiled, x.len());
    let (_, jac_slice) = compiled.eval_and_jacobian(&mut scratch, &x, &phi).unwrap();
    let jac = jac_slice.to_vec();

    let h = 1e-6;
    for c in 0..compiled.n_free() {
        let mut phi_p = phi.clone();
        let mut phi_m = phi.clone();
        phi_p[c] += h;
        phi_m[c] -= h;
        let vp = compiled.eval(&mut scratch, &x, &phi_p).unwrap().to_vec();
        let vm = compiled.eval(&mut scratch, &x, &phi_m).unwrap().to_vec();
        for i in 0..x.len() {
            let fd = (vp[i] - vm[i]) / (2.0 * h);
            let exact = jac[c * x.len() + i];
            assert!(
                (fd - exact).abs() < 1e-8,
                "Jacobian mismatch at col={c}, i={i}: fd={fd}, exact={exact}"
            );
        }
    }
}

#[test]
fn pspline_baseline_plus_gaussian_peak_with_varpro_and_smoothness_prior() {
    let peak = Gaussian::new("pk_");
    let bg = BSpline::cubic_uniform("bg_", 0.0, 10.0, 14).unwrap();
    let model = peak.clone() + bg.clone();

    let n = 120;
    let x: Vec<f64> = (0..n).map(|i| 10.0 * (i as f64) / ((n - 1) as f64)).collect();
    // Smooth nonlinear curved baseline + sharp Gaussian peak at x = 5.2.
    let baseline_true = |xi: f64| 15.0 + 4.0 * (0.4 * xi).sin() + 0.12 * (xi - 5.0).powi(2);
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let g = 25.0 * (-0.5 * ((xi - 5.2) / 0.45).powi(2)).exp();
            g + baseline_true(xi)
        })
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(peak.amplitude(), 10.0).unwrap().min(0.0).unwrap();
    params.set(peak.center(), 5.5).unwrap().bounds(3.0, 7.0).unwrap();
    params.set(peak.sigma(), 0.7).unwrap().bounds(0.1, 2.0).unwrap();

    // Penalized P-spline prior (2nd-order finite difference penalty on B-spline control weights).
    let pspline_prior = Prior::smoothness_l2(bg.coeffs(), 2, 10.0);

    // 1. TrustRegionLm + P-spline prior.
    let rep_lm = model
        .fit(&params, &x, &y)
        .prior(pspline_prior.clone())
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(rep_lm.converged());
    assert!(
        (rep_lm.value(peak.center()).unwrap() - 5.2).abs() < 1e-2,
        "LM center={} amp={} sigma={}",
        rep_lm.value(peak.center()).unwrap(),
        rep_lm.value(peak.amplitude()).unwrap(),
        rep_lm.value(peak.sigma()).unwrap()
    );
    assert!((rep_lm.value(peak.amplitude()).unwrap() - 25.0).abs() < 0.5);
    assert!((rep_lm.value(peak.sigma()).unwrap() - 0.45).abs() < 2e-2);

    // 2. VarPro projects all 14 BSpline linear weights + peak amplitude automatically!
    let rep_vp = model
        .fit(&params, &x, &y)
        .prior(pspline_prior)
        .solver(VarPro::default())
        .run()
        .unwrap();
    assert!(rep_vp.converged());
    assert!(
        (rep_vp.value(peak.center()).unwrap() - 5.2).abs() < 1e-2,
        "VarPro center={} amp={} sigma={}",
        rep_vp.value(peak.center()).unwrap(),
        rep_vp.value(peak.amplitude()).unwrap(),
        rep_vp.value(peak.sigma()).unwrap()
    );
    assert!((rep_vp.value(peak.amplitude()).unwrap() - 25.0).abs() < 0.5);
}

#[test]
fn bspline_guess_initializes_close_to_smooth_curve() {
    let bg = BSpline::cubic_uniform("bg_", -2.0, 2.0, 10).unwrap();
    let model = Model::leaf(bg);
    let x: Vec<f64> = (0..50).map(|i| -2.0 + 4.0 * (i as f64) / 49.0).collect();
    let y: Vec<f64> = x.iter().map(|&xi| (xi).cos() + 0.5 * xi).collect();

    let mut params = model.make_params().unwrap();
    model.guess(&x, &y, &mut params);
    let compiled = model.compile(&params).unwrap();
    let mut scratch = EvalScratch::new(&compiled, x.len());
    let init_eval = compiled
        .eval(&mut scratch, &x, compiled.mapping().initial_phi())
        .unwrap();
    let max_err = init_eval
        .iter()
        .zip(y.iter())
        .map(|(&f, &yi)| (f - yi).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-3, "BSpline guess max error = {max_err}");
}
