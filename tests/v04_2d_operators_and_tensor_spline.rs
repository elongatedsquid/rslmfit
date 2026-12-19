//! Integration tests for 2D spatial operators and 2D anisotropic tensor P-splines:
//! - `Model<[f64; 2]>::convolve_2d` & `convolve_grid_2d` (2D radix-2 FFT vs scattered 2D
//!   quadrature parity, analytical 2D Gaussian convolution, `VarPro` linearity, and `volume`
//!   `DerivedSpec` propagation),
//! - `Model<[f64; 2]>::integrate_bins_2d` & `integrate_bin_edges_2d` (`bin_intervals_2d`),
//! - `TensorBSpline2D` + `Prior::SmoothnessGrid2D` + `FitBuilder::fit_auto_smooth`
//!   (`RemlFellnerSchall` & `Gcv` anisotropic $(\hat{\lambda}_x, \hat{\lambda}_y)$ recovery)
//!   + `SparseLm`!

use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

use rslmfit::models::{Gaussian2D, TensorBSpline2D};
use rslmfit::special::erf;
use rslmfit::{
    AutoSmoothConfig, EvalScratch, GaussOrder, GridAxis, Model, SmoothCriterion, SparseLm, VarPro,
    bin_intervals_2d,
};

#[test]
fn convolve_grid_2d_fft_matches_scattered_quadrature_analytic_gaussian_and_varpro() {
    let sig = Gaussian2D::new("s_");
    let psf = Gaussian2D::new("k_");
    let dx = 0.25;
    let dy = 0.25;
    let model = Model::from(sig.clone())
        .convolve_grid_2d(Model::from(psf.clone()), dx, dy, 16, 16)
        .unwrap();

    let kx = 0.7;
    let ky = 0.6;
    let mut params = model.make_params().unwrap();
    params.set(sig.amplitude(), 80.0).unwrap();
    params.set(sig.center_x(), 1.2).unwrap();
    params.set(sig.center_y(), -0.6).unwrap();
    params.set(sig.sigma_x(), 1.1).unwrap();
    params.set(sig.sigma_y(), 0.9).unwrap();
    params.fix(sig.theta(), 0.0).unwrap();
    // Unit-integral 2D Gaussian PSF: integral = 2 * pi * A_k * kx * ky = 1
    params.fix(psf.amplitude(), 1.0 / (TAU * kx * ky)).unwrap();
    params.fix(psf.center_x(), 0.0).unwrap();
    params.fix(psf.center_y(), 0.0).unwrap();
    params.fix(psf.sigma_x(), kx).unwrap();
    params.fix(psf.sigma_y(), ky).unwrap();
    params.fix(psf.theta(), 0.0).unwrap();

    // Build a 17 x 15 row-major regular grid -> triggers 2D radix-2 FFT fast path!
    let nx = 17_usize;
    let ny = 15_usize;
    let mut xy_grid = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let y = dy.mul_add(iy as f64, -2.25);
        for ix in 0..nx {
            xy_grid.push([dx.mul_add(ix as f64, -1.0), y]);
        }
    }

    let compiled = model.compile(&params).unwrap();
    let mut sc_fft = EvalScratch::new(&compiled, xy_grid.len());
    let (v_fft_s, j_fft_s) = compiled
        .eval_and_jacobian(&mut sc_fft, &xy_grid, compiled.initial_phi())
        .unwrap();
    let v_fft = v_fft_s.to_vec();
    let j_fft = j_fft_s.to_vec();

    // Reverse coordinate order -> breaks uniform grid structure -> forces 2D quadrature path!
    let mut xy_scat = xy_grid.clone();
    xy_scat.reverse();
    let mut sc_quad = EvalScratch::new(&compiled, xy_scat.len());
    let (v_quad_s, j_quad_s) = compiled
        .eval_and_jacobian(&mut sc_quad, &xy_scat, compiled.initial_phi())
        .unwrap();
    let m = xy_grid.len();
    let p = compiled.n_free();
    for i in 0..m {
        let rev_i = m - 1 - i;
        assert!(
            (v_fft[i] - v_quad_s[rev_i]).abs() < 1e-11,
            "2D FFT vs quadrature value mismatch at {i}: {} vs {}",
            v_fft[i],
            v_quad_s[rev_i]
        );
        for c in 0..p {
            assert!(
                (j_fft[c * m + i] - j_quad_s[c * m + rev_i]).abs() < 1e-10,
                "2D FFT vs quadrature Jacobian mismatch col={c} i={i}"
            );
        }
    }

    // Compare against closed-form analytical 2D Gaussian convolution!
    let sx = 1.1_f64;
    let sy = 0.9_f64;
    let tx = sx.hypot(kx);
    let ty = sy.hypot(ky);
    let amp_eff = 80.0 * (sx * sy) / (tx * ty);
    for (i, &[x, y]) in xy_grid.iter().enumerate() {
        let zx = (x - 1.2) / tx;
        let zy = (y - (-0.6)) / ty;
        let analytic = amp_eff * (-0.5 * zx.mul_add(zx, zy * zy)).exp();
        assert!(
            (v_fft[i] - analytic).abs() < 1e-3,
            "2D FFT convolution vs analytic Gaussian mismatch at {i}: got={} analytic={analytic}",
            v_fft[i]
        );
    }

    // Fit perturbed parameters via VarPro (amplitude is linear; centers & widths nonlinear)
    let mut fit_p = params;
    fit_p.set(sig.amplitude(), 40.0).unwrap();
    fit_p.set(sig.center_x(), 0.9).unwrap();
    fit_p.set(sig.center_y(), -0.3).unwrap();
    fit_p.set(sig.sigma_x(), 1.35).unwrap();
    fit_p.set(sig.sigma_y(), 0.75).unwrap();

    let rep = model
        .fit(&fit_p, &xy_grid, &v_fft)
        .solver(VarPro::default())
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(sig.amplitude()).unwrap() - 80.0).abs() < 1e-4);
    assert!((rep.value(sig.center_x()).unwrap() - 1.2).abs() < 1e-5);
    assert!((rep.value(sig.center_y()).unwrap() - (-0.6)).abs() < 1e-5);
    assert!((rep.value(sig.sigma_x()).unwrap() - 1.1).abs() < 1e-5);
    assert!((rep.value(sig.sigma_y()).unwrap() - 0.9).abs() < 1e-5);
    // Verify nested Gaussian2D `volume` DerivedSpec propagated through Convolve2D!
    let vol = rep.derived(sig.volume()).unwrap();
    let expected_vol = TAU * 80.0 * 1.1 * 0.9;
    assert!((vol.value - expected_vol).abs() < 1e-3);
}

#[test]
fn integrate_bins_2d_eliminates_subpixel_sheppard_bias_and_integrates_variable_pixels() {
    // True sub-pixel 2D Gaussian on coarse 1.0 x 1.0 pixels
    let true_amp = 200.0;
    let true_cx = 0.23;
    let true_cy = -0.17;
    let true_sx = 0.48;
    let true_sy = 0.52;

    let mut pixels = Vec::new();
    let mut pixel_avgs = Vec::new();
    let s2_x = 1.0 / (true_sx / FRAC_1_SQRT_2);
    let s2_y = 1.0 / (true_sy / FRAC_1_SQRT_2);
    for iy in -4..=4 {
        let yc = iy as f64;
        let iy_val = 0.5
            * (TAU.sqrt() * true_sy)
            * 0.5
            * (erf(((yc + 0.5) - true_cy) * s2_y) - erf(((yc - 0.5) - true_cy) * s2_y));
        // Exact integral of exp(-0.5*((y - cy)/sy)^2) over [yc - 0.5, yc + 0.5] is
        // sqrt(pi / 2) * sy * (erf((y_hi - cy)/(sqrt(2)*sy)) - erf((y_lo - cy)/(sqrt(2)*sy)))
        let _ = iy_val;
        let int_y = (0.5 * PI).sqrt()
            * true_sy
            * (erf(((yc + 0.5) - true_cy) * FRAC_1_SQRT_2 / true_sy)
                - erf(((yc - 0.5) - true_cy) * FRAC_1_SQRT_2 / true_sy));
        for ix in -4..=4 {
            let xc = ix as f64;
            let int_x = (0.5 * PI).sqrt()
                * true_sx
                * (erf(((xc + 0.5) - true_cx) * FRAC_1_SQRT_2 / true_sx)
                    - erf(((xc - 0.5) - true_cx) * FRAC_1_SQRT_2 / true_sx));
            pixels.push([xc, yc]);
            pixel_avgs.push(true_amp * int_x * int_y); // dx = dy = 1.0 -> area = 1.0
        }
    }
    let _ = (s2_x, s2_y);

    let g = Gaussian2D::new("g_");
    let mut init = Model::from(g.clone()).make_params().unwrap();
    init.set(g.amplitude(), 150.0).unwrap();
    init.set(g.center_x(), 0.1).unwrap();
    init.set(g.center_y(), 0.0).unwrap();
    init.set(g.sigma_x(), 0.7).unwrap();
    init.set(g.sigma_y(), 0.7).unwrap();
    init.fix(g.theta(), 0.0).unwrap();

    // Naive pixel-center fit suffers severe Sheppard width inflation
    let rep_naive = Model::from(g.clone())
        .fit(&init, &pixels, &pixel_avgs)
        .run()
        .unwrap();
    let naive_sx_err = (rep_naive.value(g.sigma_x()).unwrap() - true_sx).abs();
    assert!(naive_sx_err > 0.06, "expected Sheppard bias on naive 2D fit");

    // 5x5 Gauss-Legendre pixel-integrated 2D fit recovers true sub-pixel widths accurately!
    let binned_2d = Model::from(g.clone())
        .integrate_bins_2d(1.0, 1.0, GaussOrder::Five)
        .unwrap();
    let rep_int = binned_2d.fit(&init, &pixels, &pixel_avgs).run().unwrap();
    assert!(rep_int.converged());
    assert!((rep_int.value(g.amplitude()).unwrap() - true_amp).abs() < 5e-2);
    assert!((rep_int.value(g.center_x()).unwrap() - true_cx).abs() < 1e-4);
    assert!((rep_int.value(g.center_y()).unwrap() - true_cy).abs() < 1e-4);
    assert!((rep_int.value(g.sigma_x()).unwrap() - true_sx).abs() < 2e-4);
    assert!((rep_int.value(g.sigma_y()).unwrap() - true_sy).abs() < 2e-4);

    // Variable-size 2D pixel boxes (`bin_intervals_2d` + `integrate_bin_edges_2d(..., average=false)`)
    let x_edges = [-4.0, -1.5, -0.3, 0.2, 0.8, 1.7, 4.0];
    let y_edges = [-4.0, -1.2, -0.2, 0.5, 1.5, 4.0];
    let boxes = bin_intervals_2d(&x_edges, &y_edges).unwrap();
    let edge_model = Model::from(g)
        .integrate_bin_edges_2d(GaussOrder::Seven, false)
        .unwrap();
    let comp_edge = edge_model.compile(&rep_int.params).unwrap();
    let mut sc_e = EvalScratch::new(&comp_edge, boxes.len());
    let counts = comp_edge
        .eval(&mut sc_e, &boxes, comp_edge.initial_phi())
        .unwrap();
    let total_sum: f64 = counts.iter().sum();
    let exact_vol = TAU * true_amp * true_sx * true_sy;
    assert!((total_sum - exact_vol).abs() < 2e-2);
}

#[test]
fn tensor_bspline_2d_anisotropic_auto_smooth_reml_and_sparse_lm() {
    // Surface oscillating along x and linear along y: z(x, y) = sin(2*pi*x) + 0.4*y + 1.0
    let nx_data = 13_usize;
    let ny_data = 13_usize;
    let mut xy = Vec::with_capacity(nx_data * ny_data);
    let mut z_clean = Vec::with_capacity(nx_data * ny_data);
    let mut z_noisy = Vec::with_capacity(nx_data * ny_data);
    for iy in 0..ny_data {
        let y = (iy as f64) / ((ny_data - 1) as f64);
        for ix in 0..nx_data {
            let x = (ix as f64) / ((nx_data - 1) as f64);
            let clean = 0.4f64.mul_add(y, (TAU * x).sin() + 1.0);
            let idx = iy * nx_data + ix;
            let noise = 0.05 * (((idx * 17 + 5) % 13) as f64 - 6.0) / 6.0;
            xy.push([x, y]);
            z_clean.push(clean);
            z_noisy.push(clean + noise);
        }
    }

    let surf = TensorBSpline2D::cubic_uniform("tp_", 0.0, 1.0, 8, 0.0, 1.0, 7).unwrap();
    let priors = surf.smoothness_priors(2, 1.0, 1.0);

    // Verify serde round-trip on Prior::SmoothnessGrid2D when serde is enabled
    #[cfg(feature = "serde")]
    {
        use rslmfit::Prior;
        let js = serde_json::to_string(&priors[0]).unwrap();
        let back: Prior = serde_json::from_str(&js).unwrap();
        assert!(matches!(
            back,
            Prior::SmoothnessGrid2D {
                axis: GridAxis::X,
                nx: 8,
                ny: 7,
                ..
            }
        ));
    }
    let _ = GridAxis::Y;

    let model = Model::from(surf.clone());
    let params = model.make_params().unwrap();

    // Automatic Fellner-Schall REML simultaneously tunes (lambda_x, lambda_y)!
    let auto_reml = model
        .fit(&params, &xy, &z_noisy)
        .priors(priors)
        .fit_auto_smooth(
            &AutoSmoothConfig::default().with_criterion(SmoothCriterion::RemlFellnerSchall),
        )
        .unwrap();
    assert!(auto_reml.report.converged());
    assert_eq!(auto_reml.lambdas.len(), 2);
    // y is purely linear (Delta^2_y c ~ 0), while x has strong sin(2*pi*x) curvature -> lambda_y >> lambda_x!
    assert!(
        auto_reml.lambdas[1] > 10.0 * auto_reml.lambdas[0],
        "expected anisotropic REML lambda_y >> lambda_x, got {:?}",
        auto_reml.lambdas
    );

    let fitted = auto_reml.report.eval(&xy).unwrap();
    let rmse_clean = (fitted
        .iter()
        .zip(z_clean.iter())
        .map(|(&f, &c)| (f - c) * (f - c))
        .sum::<f64>()
        / (xy.len() as f64))
        .sqrt();
    assert!(
        rmse_clean < 0.04,
        "2D anisotropic P-spline REML clean RMSE too high: {rmse_clean}"
    );

    // Also verify SparseLm solves 2D TensorBSpline2D + SmoothnessGrid2D identically to QR LM!
    let sp_priors = surf.smoothness_priors(2, 0.2, 15.0);
    let rep_qr = model
        .fit(&params, &xy, &z_noisy)
        .priors(sp_priors.clone())
        .run()
        .unwrap();
    let rep_sparse = model
        .fit(&params, &xy, &z_noisy)
        .priors(sp_priors)
        .solver(SparseLm::default())
        .run()
        .unwrap();
    assert!(rep_sparse.converged());
    let fitted_qr = rep_qr.eval(&xy).unwrap();
    let fitted_sp = rep_sparse.eval(&xy).unwrap();
    for (a, b) in fitted_qr.iter().zip(fitted_sp.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
}
