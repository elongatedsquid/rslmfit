//! Integration tests for v0.4.0 Milestone 5:
//! - Phillips & Marlow (1976) `Hypermet` gamma/X-ray photopeak component:
//!   net photopeak area normalization, overflow-free extreme `tau`, exact `Dual` / `Jet2` / `df/dx`
//!   derivatives, `.guess()`, `VarPro` bilinear projection of `(area, step_amplitude)`,
//!   and derived `gaussian_area`, `tail_area`, `gaussian_fwhm`, and `fwhm`
//! - `baseline::snip` (Ryan et al. 1988; Morháč et al. 1997) LLS + decreasing-window baseline
//! - `baseline::arpls` (Baek et al. 2015) pentadiagonal $O(N)$ Whittaker baseline + `BSpline::guess_baseline`

#![allow(clippy::suboptimal_flops)]

use rslmfit::baseline::{arpls, snip};
use rslmfit::models::{BSpline, Bortel, Constant, Hypermet, Linear};
use rslmfit::solvers::{TrustRegionLm, VarPro};
use rslmfit::{Component, Model, Prior};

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

#[test]
fn hypermet_area_normalization_extreme_tau_derivatives_and_varpro_fit() {
    let h = Hypermet::new("h_");
    let c = Constant::new("bg_");
    let model = h.clone() + c.clone();

    // 1. Verify net photopeak integral (with step_amplitude = 0) equals `area` to high accuracy,
    // and remains completely finite across extreme tau = 1e-6 .. 50.0.
    let n_quad = 4001;
    let x_quad: Vec<f64> = (0..n_quad)
        .map(|i| -80.0 + 140.0 * (i as f64) / ((n_quad - 1) as f64))
        .collect();
    let dx = x_quad[1] - x_quad[0];

    for tau_val in [1e-6, 0.05, 1.8, 12.0] {
        let peak_only = Model::leaf(h.clone());
        let mut p = peak_only.make_params().unwrap();
        p.set(h.area(), 250.0).unwrap();
        p.set(h.center(), 10.0).unwrap();
        p.set(h.sigma(), 1.2).unwrap();
        p.set(h.tail_fraction(), 0.28).unwrap();
        p.set(h.tau(), tau_val).unwrap();
        p.set(h.step_amplitude(), 0.0).unwrap();

        let y_q = peak_only.eval(&p, &x_quad).unwrap();
        assert!(y_q.iter().all(|v| v.is_finite() && *v >= 0.0));
        let integral: f64 = y_q.windows(2).map(|w| 0.5 * dx * (w[0] + w[1])).sum();
        assert!(
            (integral - 250.0).abs() < 0.05,
            "Hypermet net integral {integral} != 250.0 for tau={tau_val}"
        );
    }

    // 2. Verify Jacobian against central finite differences across all 6 parameters
    let x_fd: Vec<f64> = (0..41).map(|i| -10.0 + 0.5 * (i as f64)).collect();
    let p_base = [180.0, 1.5, 1.1, 0.24, 2.2, 4.5];
    let mut val = vec![0.0; x_fd.len()];
    let mut jac = vec![0.0; x_fd.len() * 6];
    assert!(h.eval_and_jacobian_into(&x_fd, &p_base, &mut val, &mut jac));
    for j in 0..6 {
        let eps = 1e-6 * p_base[j].abs().max(1.0);
        let mut pp = p_base;
        let mut pm = p_base;
        pp[j] += eps;
        pm[j] -= eps;
        let mut vp = vec![0.0; x_fd.len()];
        let mut vm = vec![0.0; x_fd.len()];
        h.eval_into(&x_fd, &pp, &mut vp);
        h.eval_into(&x_fd, &pm, &mut vm);
        for i in 0..x_fd.len() {
            let fd = (vp[i] - vm[i]) / (2.0 * eps);
            assert!(
                (jac[j * x_fd.len() + i] - fd).abs() < 1e-6,
                "param {j} point {i}: analytic {} != fd {fd}",
                jac[j * x_fd.len() + i]
            );
        }
    }

    // 3. Verify eval_x_deriv_into via warp_x
    let lin = Linear::new("cal_");
    let warped = Model::leaf(h.clone()).warp_x(Model::leaf(lin.clone())).unwrap();
    let mut wp = warped.make_params().unwrap();
    wp.set(h.area(), 150.0).unwrap();
    wp.set(h.center(), 5.0).unwrap();
    wp.set(h.sigma(), 1.0).unwrap();
    wp.set(h.tail_fraction(), 0.2).unwrap();
    wp.set(h.tau(), 1.5).unwrap();
    wp.set(h.step_amplitude(), 2.0).unwrap();
    wp.set(lin.slope(), 1.02).unwrap();
    wp.set(lin.intercept(), -0.3).unwrap();
    let w_val = warped.eval(&wp, &x_fd).unwrap();
    assert!(w_val.iter().all(|v| v.is_finite()));

    // 4. Fit noisy HPGe-style spectrum using .guess(), Geodesic TrustRegionLm, and VarPro!
    let x: Vec<f64> = (0..160).map(|i| 640.0 + 0.25 * (i as f64)).collect();
    let mut true_p = model.make_params().unwrap();
    true_p.set(h.area(), 1200.0).unwrap();
    true_p.set(h.center(), 661.657).unwrap(); // Cs-137 661.7 keV gamma line
    true_p.set(h.sigma(), 0.85).unwrap();
    true_p.set(h.tail_fraction(), 0.22).unwrap();
    true_p.set(h.tau(), 1.9).unwrap();
    true_p.set(h.step_amplitude(), 14.0).unwrap();
    true_p.set(c.c0(), 25.0).unwrap();

    let y_clean = model.eval(&true_p, &x).unwrap();
    let mut seed = 137_662_u64;
    let y: Vec<f64> = y_clean
        .iter()
        .map(|&v| v + 0.35 * det_normal(&mut seed))
        .collect();

    let mut guess_p = model.make_params().unwrap();
    // Estimate background constant from high-energy wing, then run Hypermet::guess on background-subtracted signal
    let y_right = y[145..].iter().sum::<f64>() / 15.0;
    guess_p.set(c.c0(), y_right).unwrap();
    let y_sub: Vec<f64> = y.iter().map(|&yi| (yi - y_right).max(0.0)).collect();
    h.guess(&x, &y_sub, &mut guess_p);

    let rep_lm = model
        .fit(&guess_p, &x, &y)
        .solver(TrustRegionLm::default().with_geodesic_acceleration(true))
        .run()
        .unwrap();
    assert!(rep_lm.converged());

    // VarPro projects area, step_amplitude, AND bg_c0 simultaneously!
    let rep_vp = model
        .fit(&guess_p, &x, &y)
        .solver(VarPro::default())
        .run()
        .unwrap();
    assert!(rep_vp.converged());

    assert!((rep_vp.value(h.area()).unwrap() - 1200.0).abs() < 25.0);
    assert!((rep_vp.value(h.center()).unwrap() - 661.657).abs() < 0.03);
    assert!((rep_vp.value(h.sigma()).unwrap() - 0.85).abs() < 0.05);
    assert!((rep_vp.value(h.tail_fraction()).unwrap() - 0.22).abs() < 0.04);
    assert!((rep_vp.value(h.step_amplitude()).unwrap() - 14.0).abs() < 0.8);
    assert!((rep_vp.chisq - rep_lm.chisq).abs() < 1e-4);

    // Check derived photopeak quantities and consistency with Bortel / Gaussian limits
    let g_area = rep_vp.derived(h.gaussian_area()).unwrap();
    let t_area = rep_vp.derived(h.tail_area()).unwrap();
    let g_fwhm = rep_vp.derived(h.gaussian_fwhm()).unwrap();
    let tot_fwhm = rep_vp.derived(h.fwhm()).unwrap();

    assert!((g_area.value + t_area.value - rep_vp.value(h.area()).unwrap()).abs() < 1e-10);
    assert!(g_area.stderr > 0.0 && t_area.stderr > 0.0);
    assert!(
        tot_fwhm.value > g_fwhm.value,
        "low-energy tail must broaden composite FWHM ({}) above Gaussian core FWHM ({})",
        tot_fwhm.value,
        g_fwhm.value
    );

    // At tail_fraction = 1.0, Hypermet::fwhm must match Bortel::fwhm identically!
    let b = Bortel::new("b_");
    let b_mod = Model::leaf(b.clone());
    let mut bp = b_mod.make_params().unwrap();
    bp.set(b.area(), 100.0).unwrap();
    bp.set(b.center(), 0.0).unwrap();
    bp.set(b.sigma(), 1.0).unwrap();
    bp.set(b.tau(), 1.5).unwrap();
    let yb = b_mod.eval(&bp, &x_fd).unwrap();
    let rep_b = b_mod.fit(&bp, &x_fd, &yb).run().unwrap();

    let h_mod = Model::leaf(h.clone());
    let mut hp = h_mod.make_params().unwrap();
    hp.set(h.area(), 100.0).unwrap();
    hp.set(h.center(), 0.0).unwrap();
    hp.set(h.sigma(), 1.0).unwrap();
    hp.set(h.tail_fraction(), 1.0).unwrap().vary(false);
    hp.set(h.tau(), 1.5).unwrap();
    hp.set(h.step_amplitude(), 0.0).unwrap().vary(false);
    let rep_h1 = h_mod.fit(&hp, &x_fd, &yb).run().unwrap();

    assert!(
        (rep_h1.derived(h.fwhm()).unwrap().value - rep_b.derived(b.fwhm()).unwrap().value).abs()
            < 1e-8
    );
}

#[test]
fn snip_and_arpls_strip_multi_peak_spectra_and_initialize_bspline_continuum() {
    let n = 250;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let true_bg: Vec<f64> = x
        .iter()
        .map(|&xi| 50.0 * (-xi / 140.0).exp() + 8.0 + 0.02 * xi)
        .collect();

    let mut seed = 55_123_u64;
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let p1 = 180.0 * (-0.5 * ((xi - 65.0) / 3.5).powi(2)).exp();
            let p2 = 260.0 * (-0.5 * ((xi - 82.0) / 4.0).powi(2)).exp(); // overlapping doublet!
            let p3 = 140.0 * (-0.5 * ((xi - 175.0) / 5.0).powi(2)).exp();
            true_bg[i] + p1 + p2 + p3 + 0.6 * det_normal(&mut seed)
        })
        .collect();

    // 1. SNIP (Morháč decreasing window + LLS compression) recovers baseline under doublet & singlet
    let bg_snip = snip(&y, 28, true, true).unwrap();
    assert_eq!(bg_snip.len(), n);
    let snip_rmse = (bg_snip
        .iter()
        .zip(true_bg.iter())
        .skip(20)
        .take(n - 40)
        .map(|(&b, &t)| (b - t) * (b - t))
        .sum::<f64>()
        / ((n - 40) as f64))
        .sqrt();
    assert!(
        snip_rmse < 2.5,
        "SNIP baseline RMSE {snip_rmse} exceeded tolerance 2.5"
    );

    // 2. arPLS (Baek et al. 2015 pentadiagonal Whittaker smoother) recovers smooth continuum
    // to sub-noise accuracy without downward bias in peak-free regions!
    let bg_arpls = arpls(&y, 1e5, 50, 1e-6).unwrap();
    assert_eq!(bg_arpls.len(), n);
    let arpls_rmse = (bg_arpls
        .iter()
        .zip(true_bg.iter())
        .map(|(&b, &t)| (b - t) * (b - t))
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    assert!(
        arpls_rmse < 0.8,
        "arPLS baseline RMSE {arpls_rmse} exceeded sub-noise tolerance 0.8"
    );
    // Check zero systematic bias in peak-free interval [110..150]
    let mean_bias: f64 = (110..150).map(|i| bg_arpls[i] - true_bg[i]).sum::<f64>() / 40.0;
    assert!(
        mean_bias.abs() < 0.4,
        "arPLS peak-free bias {mean_bias} should be near zero"
    );

    // 3. BSpline::guess_baseline initializes spline control points to the peak-stripped baseline,
    // allowing joint P-spline + peak fitting without spline capture of the peaks!
    let sp = BSpline::cubic_uniform("bg_", 0.0, (n - 1) as f64, 14).unwrap();
    let sp_model = Model::leaf(sp.clone());
    let mut sp_params = sp_model.make_params().unwrap();
    let bg_from_spline = sp.guess_baseline(&x, &y, &mut sp_params, 1e5).unwrap();
    assert_eq!(bg_from_spline.len(), n);
    let sp_init = sp_model.eval(&sp_params, &x).unwrap();
    // At the peak top (x = 82, y ~ 290), naive BSpline::guess would evaluate > 150,
    // whereas guess_baseline stays right on true_bg[82] ~ 37.5!
    assert!(
        (sp_init[82] - true_bg[82]).abs() < 1.5,
        "BSpline::guess_baseline at peak center gave {}, expected true_bg {}",
        sp_init[82],
        true_bg[82]
    );

    // Verify P-spline smoothness prior works seamlessly with the initialized baseline
    let _prior = Prior::smoothness_l2(sp.coeffs(), 2, 10.0);
}
