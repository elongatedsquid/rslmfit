//! Integration tests for 2D FFT PSF deconvolution (`src/deconv2d.rs`) and
//! 1D / 2D forward-differentiable spatial PDE components (`src/pde.rs`).

use std::f64::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rslmfit::{
    CallbackAction, Component, EdgePadding, EvalScratch, FistaDeconvConfig, Jet2, ParamLinearity,
    ParamSpec, Pde1DComponent, Pde1DConfig, Pde1DSystem, Pde2DConfig, PdeBoundary, RlDeconvConfig,
    Scalar, TerminationReason, TrustRegionLm, fista_deconv_2d, pde_1d_component, pde_2d_component,
    richardson_lucy_2d, wiener_deconv_2d,
};

fn make_gaussian_psf_2d(ky: usize, kx: usize, sigma_y: f64, sigma_x: f64) -> Vec<f64> {
    let cy = (ky / 2) as f64;
    let cx = (kx / 2) as f64;
    let mut psf = Vec::with_capacity(ky * kx);
    let mut sum = 0.0_f64;
    for iy in 0..ky {
        let dy = ((iy as f64) - cy) / sigma_y;
        for ix in 0..kx {
            let dx = ((ix as f64) - cx) / sigma_x;
            let v = (-0.5 * dy.mul_add(dy, dx * dx)).exp();
            psf.push(v);
            sum += v;
        }
    }
    for v in &mut psf {
        *v /= sum;
    }
    psf
}

fn convolve_clamp_ref(img: &[f64], ny: usize, nx: usize, psf: &[f64], ky: usize, kx: usize) -> Vec<f64> {
    let hy = (ky / 2) as isize;
    let hx = (kx / 2) as isize;
    let mut out = vec![0.0_f64; ny * nx];
    for iy in 0..ny {
        for ix in 0..nx {
            let mut acc = 0.0_f64;
            for qy in 0..ky {
                let sy = ((iy as isize) + (qy as isize) - hy).clamp(0, (ny - 1) as isize) as usize;
                for qx in 0..kx {
                    let sx =
                        ((ix as isize) + (qx as isize) - hx).clamp(0, (nx - 1) as isize) as usize;
                    acc = psf[qy * kx + qx].mul_add(img[sy * nx + sx], acc);
                }
            }
            out[iy * nx + ix] = acc;
        }
    }
    out
}

#[test]
fn richardson_lucy_2d_restores_poisson_sources_with_background_and_tv() {
    let ny = 24_usize;
    let nx = 24_usize;
    let n = ny * nx;
    let psf = make_gaussian_psf_2d(7, 7, 1.35, 1.15);

    let mut truth = vec![0.0_f64; n];
    truth[7 * nx + 8] = 1_200.0;
    truth[15 * nx + 16] = 850.0;
    // Extended square plateau
    for iy in 10..14 {
        for ix in 4..8 {
            truth[iy * nx + ix] = 160.0;
        }
    }

    let bg = vec![25.0_f64; n];
    let blurred_sig = convolve_clamp_ref(&truth, ny, nx, &psf, 7, 7);
    let observed: Vec<f64> = blurred_sig
        .iter()
        .zip(bg.iter())
        .map(|(&s, &b)| s + b)
        .collect();

    // 1. Pure accelerated RL with additive background map: exact flux conservation & sharpening
    let cfg = RlDeconvConfig::default()
        .with_max_iter(500)
        .with_ftol(1e-5)
        .with_background(bg.clone())
        .with_padding(EdgePadding::Clamp)
        .with_record_history(true);

    let rep = richardson_lucy_2d(&observed, ny, nx, &psf, 7, 7, &cfg).unwrap();
    assert!(rep.converged());
    assert!(!rep.cost_history.is_empty());
    assert!(rep.objective_cost < 0.02 * rep.cost_history[0]);

    let true_det_flux: f64 = blurred_sig.iter().sum();
    let est_det_flux: f64 = rep
        .reblurred
        .iter()
        .zip(bg.iter())
        .map(|(&m, &b)| m - b)
        .sum();
    assert!(
        (est_det_flux - true_det_flux).abs() <= 0.005 * true_det_flux,
        "detector flux mismatch: est={est_det_flux}, truth={true_det_flux}"
    );
    let true_flux: f64 = truth.iter().sum();
    let est_flux: f64 = rep.image.iter().sum();
    assert!(
        (est_flux - true_flux).abs() <= 0.01 * true_flux,
        "source flux mismatch: est={est_flux}, truth={true_flux}"
    );

    let blurred_peak1 = blurred_sig[7 * nx + 8];
    assert!(
        rep.image[7 * nx + 8] > 2.5 * blurred_peak1,
        "RL should sharpen peak 1: got {}, blurred {}",
        rep.image[7 * nx + 8],
        blurred_peak1
    );
    assert!(rep.image[15 * nx + 16] > 2.5 * blurred_sig[15 * nx + 16]);

    // 2. Dey et al. (2006) RL-TV regularization on noisy counts converges monotonically
    let noisy_obs: Vec<f64> = observed
        .iter()
        .enumerate()
        .map(|(i, &v)| ((i as f64) * 1.73).sin().mul_add(2.5, v).max(0.0))
        .collect();
    let tv_cfg = RlDeconvConfig::default()
        .with_max_iter(400)
        .with_ftol(1e-6)
        .with_tv(2e-2, 5e-2)
        .with_background(bg)
        .with_record_history(true);
    let rep_tv = richardson_lucy_2d(&noisy_obs, ny, nx, &psf, 7, 7, &tv_cfg).unwrap();
    assert!(rep_tv.converged());
    for w in rep_tv.cost_history.windows(2) {
        assert!(
            w[1] <= 1e-9f64.mul_add(w[0].abs().max(1.0), w[0]),
            "RL-TV objective should decrease monotonically: {} -> {}",
            w[0],
            w[1]
        );
    }

    // Test early user cancellation callback
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = Arc::clone(&hits);
    let stop_cfg = RlDeconvConfig::default()
        .with_max_iter(100)
        .with_callback(move |iter| {
            hits_cb.fetch_add(1, Ordering::SeqCst);
            if iter >= 3 {
                CallbackAction::Stop
            } else {
                CallbackAction::Continue
            }
        });
    let stopped = richardson_lucy_2d(&observed, ny, nx, &psf, 7, 7, &stop_cfg).unwrap();
    assert_eq!(stopped.termination, TerminationReason::UserStopped);
    assert_eq!(stopped.niter, 3);
    assert_eq!(hits.load(Ordering::SeqCst), 3);
}

#[test]
fn fista_deconv_2d_recovers_sparse_point_sources_and_tv_edges() {
    let ny = 20_usize;
    let nx = 20_usize;
    let n = ny * nx;
    let psf = make_gaussian_psf_2d(7, 7, 1.25, 1.25);

    // 1. Exact sparse 2D point-source unmixing with L1 + non-negativity
    let mut sparse_truth = vec![0.0_f64; n];
    sparse_truth[5 * nx + 6] = 50.0;
    sparse_truth[13 * nx + 14] = 35.0;
    sparse_truth[10 * nx + 9] = 22.0;

    let obs_sparse = convolve_clamp_ref(&sparse_truth, ny, nx, &psf, 7, 7);
    let fista_l1_cfg = FistaDeconvConfig::default()
        .with_max_iter(500)
        .with_tolerances(1e-12, 1e-10)
        .with_non_negative(true)
        .with_l1(1e-3)
        .with_padding(EdgePadding::Clamp)
        .with_record_history(true);
    let rep_sparse = fista_deconv_2d(&obs_sparse, ny, nx, &psf, 7, 7, &fista_l1_cfg).unwrap();
    assert!(rep_sparse.converged());
    assert!((rep_sparse.image[5 * nx + 6] - 50.0).abs() < 0.6);
    assert!((rep_sparse.image[13 * nx + 14] - 35.0).abs() < 0.6);
    assert!((rep_sparse.image[10 * nx + 9] - 22.0).abs() < 0.6);
    let nnz = rep_sparse.image.iter().filter(|&&v| v > 0.25).count();
    assert_eq!(nnz, 3, "FISTA L1 should localize the 3 point sources cleanly, got nnz={nnz}");

    // 2. Weighted Huber-TV restoration of a noisy blurred box
    let mut box_truth = vec![10.0_f64; n];
    for iy in 6..14 {
        for ix in 6..14 {
            box_truth[iy * nx + ix] = 90.0;
        }
    }
    let blurred_box = convolve_clamp_ref(&box_truth, ny, nx, &psf, 7, 7);
    let noisy_box: Vec<f64> = blurred_box
        .iter()
        .enumerate()
        .map(|(i, &v)| ((i as f64) * 1.91).sin().mul_add(1.2, v))
        .collect();
    let weights = vec![1.0_f64; n];
    let tv_cfg = FistaDeconvConfig::default()
        .with_max_iter(250)
        .with_tv(0.15, 0.5)
        .with_weights(weights);
    let rep_tv = fista_deconv_2d(&noisy_box, ny, nx, &psf, 7, 7, &tv_cfg).unwrap();
    let mse_blur: f64 = noisy_box
        .iter()
        .zip(box_truth.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        / (n as f64);
    let mse_tv: f64 = rep_tv
        .image
        .iter()
        .zip(box_truth.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        / (n as f64);
    assert!(
        mse_tv < 0.35 * mse_blur,
        "FISTA TV should reduce MSE significantly: mse_tv={mse_tv}, mse_blur={mse_blur}"
    );
}

#[test]
fn wiener_deconv_2d_sharpens_blurred_image_with_laplacian_regularization() {
    let ny = 32_usize;
    let nx = 32_usize;
    let n = ny * nx;
    let psf = make_gaussian_psf_2d(7, 7, 1.4, 1.4);

    let mut truth = vec![5.0_f64; n];
    for iy in 0..ny {
        let dy = (iy as f64) - 15.5;
        for ix in 0..nx {
            let dx = (ix as f64) - 15.5;
            let r2 = dy.mul_add(dy, dx * dx);
            truth[iy * nx + ix] = 80.0f64.mul_add((-r2 / 14.0).exp(), truth[iy * nx + ix]);
        }
    }
    let blurred = convolve_clamp_ref(&truth, ny, nx, &psf, 7, 7);
    let noisy: Vec<f64> = blurred
        .iter()
        .enumerate()
        .map(|(i, &v)| ((i as f64) * 2.37).cos().mul_add(0.35, v))
        .collect();

    let restored = wiener_deconv_2d(&noisy, ny, nx, &psf, 7, 7, 1e-3, 5e-4).unwrap();
    let mse_in: f64 = noisy
        .iter()
        .zip(truth.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        / (n as f64);
    let mse_out: f64 = restored
        .iter()
        .zip(truth.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        / (n as f64);
    assert!(
        mse_out < 0.25 * mse_in,
        "Wiener restoration should sharply reduce MSE: mse_out={mse_out}, mse_in={mse_in}"
    );
}

#[derive(Debug)]
struct HeatDecayDirichlet1D;

impl Pde1DSystem for HeatDecayDirichlet1D {
    fn x_domain(&self) -> (f64, f64) {
        (0.0, 1.0)
    }

    fn initial_condition<S: Scalar>(&self, x: f64, params: &[S]) -> S {
        let profile = 0.75f64.mul_add((2.0 * PI * x).sin(), (PI * x).sin());
        params[2] * S::constant(profile)
    }

    fn diffusivity<S: Scalar>(&self, params: &[S]) -> S {
        params[0]
    }

    fn boundaries<S: Scalar>(&self, _t: S, _params: &[S]) -> (PdeBoundary<S>, PdeBoundary<S>) {
        (
            PdeBoundary::Dirichlet(S::constant(0.0)),
            PdeBoundary::Dirichlet(S::constant(0.0)),
        )
    }

    fn reaction<S: Scalar>(&self, _x: f64, _t: S, u: S, params: &[S]) -> S {
        -(params[1] * u)
    }
}

#[test]
fn pde_1d_matches_analytic_dirichlet_neumann_and_periodic_solutions_and_recovers_params() {
    // 1. Dirichlet heat-decay u(x, t) = A * exp(-(D * pi^2 + k) * t) * sin(pi * x)
    let d_true = 0.08_f64;
    let k_true = 0.35_f64;
    let a_true = 2.4_f64;

    let comp = Pde1DComponent::new(
        "hd_",
        "HeatDecay1D",
        vec![
            ParamSpec::new("d", 0.05, ParamLinearity::Nonlinear).with_bounds(1e-4, 1.0),
            ParamSpec::new("k", 0.20, ParamLinearity::Nonlinear).with_bounds(0.0, 5.0),
            ParamSpec::new("amp", 2.0, ParamLinearity::Nonlinear).with_bounds(0.1, 10.0),
        ],
        HeatDecayDirichlet1D,
    )
    .with_config(Pde1DConfig::new(81, 2.5e-3));

    let p_d = comp.param(0);
    let p_k = comp.param(1);
    let p_a = comp.param(2);

    let mut pts = Vec::new();
    let mut y_exact = Vec::new();
    for &t in &[0.0, 0.08, 0.18, 0.32, 0.55] {
        for &x in &[0.13, 0.29, 0.5, 0.68, 0.87] {
            pts.push([x, t]);
            let decay1 = (-d_true.mul_add(PI * PI, k_true) * t).exp();
            let decay2 = (-(4.0 * d_true).mul_add(PI * PI, k_true) * t).exp();
            let val = a_true
                * decay1.mul_add((PI * x).sin(), 0.75 * decay2 * (2.0 * PI * x).sin());
            y_exact.push(val);
        }
    }

    let model = comp.into_model();
    let mut true_params = model.make_params().unwrap();
    true_params.set(&p_d, d_true).unwrap();
    true_params.set(&p_k, k_true).unwrap();
    true_params.set(&p_a, a_true).unwrap();
    let compiled = model.compile(&true_params).unwrap();
    let mut scratch = EvalScratch::new(&compiled, pts.len());
    let y_num = compiled
        .eval(&mut scratch, &pts, compiled.initial_phi())
        .unwrap()
        .to_vec();
    for (&yn, &ye) in y_num.iter().zip(y_exact.iter()) {
        assert!(
            (yn - ye).abs() < 1e-3,
            "1D Dirichlet PDE mismatch: num={yn}, exact={ye}"
        );
    }

    let guess_params = model.make_params().unwrap();
    let rep = model
        .fit(&guess_params, &pts, &y_exact)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(&p_d).unwrap() - d_true).abs() < 1e-3);
    assert!((rep.value(&p_k).unwrap() - k_true).abs() < 3e-3);
    assert!((rep.value(&p_a).unwrap() - a_true).abs() < 1e-3);

    // 1b. Homogeneous Neumann u(x, t) = exp(-D * pi^2 * t) * cos(pi * x)
    let neu_comp = pde_1d_component!(
        prefix: "neu_",
        name: "NeumannHeat1D",
        x_domain: (0.0, 1.0),
        t0: 0.0,
        params: [ParamSpec::new("d", 0.03, ParamLinearity::Nonlinear).with_bounds(1e-4, 1.0)],
        init: |x, _p| S::constant((PI * x).cos()),
        diffusivity: |p| p[0],
        advection: |_p| S::constant(0.0),
        boundaries: |_t, _p| (
            PdeBoundary::Neumann(S::constant(0.0)),
            PdeBoundary::Neumann(S::constant(0.0)),
        ),
        reaction: |_x, _t, _u, _p| S::constant(0.0),
    )
    .with_config(Pde1DConfig::new(81, 2.5e-3));
    let (xg_neu, ug_neu) = neu_comp.eval_grid(0.25, &[0.06]);
    for (&xv, &uv) in xg_neu.iter().zip(ug_neu.iter()) {
        let exact = (-0.06 * PI * PI * 0.25).exp() * (PI * xv).cos();
        assert!(
            (uv - exact).abs() < 3e-4,
            "1D Neumann PDE mismatch at x={xv}: got {uv}, exact {exact}"
        );
    }

    // 2. Periodic advection-diffusion u(x, t) = exp(-4 * pi^2 * D * t) * sin(2 * pi * (x - v * t))
    let per_comp = pde_1d_component!(
        prefix: "adv_",
        name: "PeriodicAdvDiff",
        x_domain: (0.0, 1.0),
        t0: 0.0,
        params: [
            ParamSpec::new("d", 0.02, ParamLinearity::Nonlinear).with_bounds(1e-4, 0.5),
            ParamSpec::new("v", 0.40, ParamLinearity::Nonlinear).with_bounds(-3.0, 3.0),
        ],
        init: |x, _p| S::constant((2.0 * PI * x).sin()),
        diffusivity: |p| p[0],
        advection: |p| p[1],
        boundaries: |_t, _p| (PdeBoundary::Periodic, PdeBoundary::Periodic),
        reaction: |_x, _t, _u, _p| S::constant(0.0),
    )
    .with_config(Pde1DConfig::new(96, 2e-3).with_rannacher_steps(0));

    let pd_per = per_comp.param(0);
    let pv_per = per_comp.param(1);
    let d_per = 0.015_f64;
    let v_per = 0.65_f64;

    let mut per_pts = Vec::new();
    let mut per_y = Vec::new();
    for &t in &[0.08, 0.21, 0.36, 0.5] {
        for &x in &[0.05, 0.23, 0.47, 0.71, 0.93] {
            per_pts.push([x, t]);
            let val = (-4.0 * PI * PI * d_per * t).exp() * (2.0 * PI * (-v_per).mul_add(t, x)).sin();
            per_y.push(val);
        }
    }
    let per_model = per_comp.into_model();
    let per_init = per_model.make_params().unwrap();
    let per_rep = per_model
        .fit(&per_init, &per_pts, &per_y)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(per_rep.converged());
    assert!((per_rep.value(&pd_per).unwrap() - d_per).abs() < 8e-4);
    assert!((per_rep.value(&pv_per).unwrap() - v_per).abs() < 2e-3);
}

#[test]
fn pde_1d_fisher_kpp_dual_and_jet2_match_finite_differences() {
    // Nonlinear Fisher-KPP reaction-diffusion with Robin right boundary and zero-flux Neumann left boundary
    let fkpp = pde_1d_component!(
        prefix: "fk_",
        name: "FisherKpp1D",
        x_domain: (0.0, 1.0),
        t0: 0.0,
        params: [
            ParamSpec::new("d", 0.06, ParamLinearity::Nonlinear),
            ParamSpec::new("r", 1.4, ParamLinearity::Nonlinear),
            ParamSpec::new("alpha_bc", 0.5, ParamLinearity::Nonlinear),
        ],
        init: |x, _p| S::constant(0.6 * (-12.0 * x * x).exp()),
        diffusivity: |p| p[0],
        advection: |_p| S::constant(0.1),
        boundaries: |_t, p| (
            PdeBoundary::Neumann(S::constant(0.0)),
            PdeBoundary::Robin {
                alpha: p[2],
                beta: S::constant(0.0),
            },
        ),
        reaction: |_x, _t, u, p| p[1] * u * (S::constant(1.0) - u),
    )
    .with_config(Pde1DConfig::new(41, 1e-2));

    let queries = vec![[0.0, 0.15], [0.28, 0.22], [0.64, 0.35], [1.0, 0.35]];
    let m = queries.len();
    let p0 = [0.06_f64, 1.4_f64, 0.5_f64];

    let mut out = vec![0.0_f64; m];
    let mut jac = vec![0.0_f64; m * 3];
    assert!(fkpp.eval_and_jacobian_into(&queries, &p0, &mut out, &mut jac));

    let eps = 1e-6_f64;
    for j in 0..3 {
        let mut pp = p0;
        let mut pm = p0;
        pp[j] += eps;
        pm[j] -= eps;
        let mut yp = vec![0.0_f64; m];
        let mut ym = vec![0.0_f64; m];
        fkpp.eval_into(&queries, &pp, &mut yp);
        fkpp.eval_into(&queries, &pm, &mut ym);
        for i in 0..m {
            let fd = (yp[i] - ym[i]) / (2.0 * eps);
            let ad = jac[j * m + i];
            assert!(
                (ad - fd).abs() <= 1e-6 * fd.abs().max(1.0),
                "1D PDE Dual vs FD mismatch at param {j}, pt {i}: ad={ad}, fd={fd}"
            );
        }
    }

    // Directional Jet2 second derivative verification along v = [0.02, -0.35, 0.15]
    let v = [0.02_f64, -0.35_f64, 0.15_f64];
    let jets: Vec<Jet2> = p0
        .iter()
        .zip(v.iter())
        .map(|(&pi, &vi)| Jet2::new(pi, vi, 0.0))
        .collect();
    let mut jet_out = vec![Jet2::constant(0.0); m];
    assert!(fkpp.eval_jet2_into(&queries, &jets, &mut jet_out));

    let h = 1e-4_f64;
    let pp: [f64; 3] = std::array::from_fn(|j| h.mul_add(v[j], p0[j]));
    let pm: [f64; 3] = std::array::from_fn(|j| (-h).mul_add(v[j], p0[j]));
    let mut yp = vec![0.0_f64; m];
    let mut ym = vec![0.0_f64; m];
    fkpp.eval_into(&queries, &pp, &mut yp);
    fkpp.eval_into(&queries, &pm, &mut ym);
    for i in 0..m {
        let fd2 = (-2.0f64).mul_add(out[i], yp[i] + ym[i]) / (h * h);
        assert!(
            (jet_out[i].d2 - fd2).abs() <= 1e-5 * fd2.abs().max(1.0),
            "1D PDE Jet2 vs FD2 mismatch at pt {i}: jet2={}, fd2={fd2}",
            jet_out[i].d2
        );
    }
}

#[test]
fn pde_2d_adi_matches_analytic_anisotropic_heat_decay_and_recovers_params_with_exact_autodiff() {
    let dx_true = 0.07_f64;
    let dy_true = 0.035_f64;
    let k_true = 0.25_f64;

    let comp2d = pde_2d_component!(
        prefix: "p2_",
        name: "AnisoHeatDecay2D",
        domain: ((0.0, 1.0), (0.0, 1.0)),
        t0: 0.0,
        params: [
            ParamSpec::new("dx", 0.045, ParamLinearity::Nonlinear).with_bounds(1e-4, 0.5),
            ParamSpec::new("dy", 0.060, ParamLinearity::Nonlinear).with_bounds(1e-4, 0.5),
            ParamSpec::new("k", 0.10, ParamLinearity::Nonlinear).with_bounds(0.0, 3.0),
        ],
        init: |x, y, _p| S::constant(3.0 * (PI * x).sin() * (PI * y).sin()),
        diffusivity: |p| (p[0], p[1]),
        advection: |_p| (S::constant(0.0), S::constant(0.0)),
        x_boundaries: |_y, _t, _p| (
            PdeBoundary::Dirichlet(S::constant(0.0)),
            PdeBoundary::Dirichlet(S::constant(0.0)),
        ),
        y_boundaries: |_x, _t, _p| (
            PdeBoundary::Dirichlet(S::constant(0.0)),
            PdeBoundary::Dirichlet(S::constant(0.0)),
        ),
        reaction: |_x, _y, _t, u, p| -(p[2] * u),
    )
    .with_config(Pde2DConfig::new(33, 33, 5e-3));

    // Verify analytical accuracy on sin(pi*x)*sin(pi*y), then fit a multi-mode initial condition
    // sin(pi*x)*sin(pi*y) + 1.5*sin(2*pi*x)*sin(pi*y) + 0.8*sin(pi*x)*sin(2*pi*y)!
    let mut check_pts = Vec::new();
    let mut check_exact = Vec::new();
    for &t in &[0.0, 0.10, 0.25, 0.40] {
        for &(x, y) in &[(0.25, 0.25), (0.5, 0.5), (0.31, 0.67), (0.73, 0.42)] {
            check_pts.push([x, y, t]);
            let rate = (dx_true + dy_true).mul_add(PI * PI, k_true);
            check_exact.push(3.0 * (-rate * t).exp() * (PI * x).sin() * (PI * y).sin());
        }
    }
    let mut check_num = vec![0.0_f64; check_pts.len()];
    comp2d.eval_into(&check_pts, &[dx_true, dy_true, k_true], &mut check_num);
    for (&yn, &ye) in check_num.iter().zip(check_exact.iter()) {
        assert!(
            (yn - ye).abs() < 2e-3,
            "2D ADI analytical mismatch: num={yn}, exact={ye}"
        );
    }

    // Verify Dual & Jet2 on 2D PDE against central FD
    let p_test = [0.055_f64, 0.042_f64, 0.30_f64];
    let m_chk = check_pts.len();
    let mut out0 = vec![0.0_f64; m_chk];
    let mut jac = vec![0.0_f64; m_chk * 3];
    assert!(comp2d.eval_and_jacobian_into(&check_pts, &p_test, &mut out0, &mut jac));
    let eps = 1e-6_f64;
    for j in 0..3 {
        let mut pp = p_test;
        let mut pm = p_test;
        pp[j] += eps;
        pm[j] -= eps;
        let mut yp = vec![0.0_f64; m_chk];
        let mut ym = vec![0.0_f64; m_chk];
        comp2d.eval_into(&check_pts, &pp, &mut yp);
        comp2d.eval_into(&check_pts, &pm, &mut ym);
        for i in 0..m_chk {
            let fd = (yp[i] - ym[i]) / (2.0 * eps);
            let ad = jac[j * m_chk + i];
            assert!(
                (ad - fd).abs() <= 1e-6 * fd.abs().max(1.0),
                "2D ADI Dual vs FD mismatch at param {j}, pt {i}: ad={ad}, fd={fd}"
            );
        }
    }

    let v = [0.015_f64, -0.012_f64, 0.2_f64];
    let jets: Vec<Jet2> = p_test
        .iter()
        .zip(v.iter())
        .map(|(&pi, &vi)| Jet2::new(pi, vi, 0.0))
        .collect();
    let mut jet_out = vec![Jet2::constant(0.0); m_chk];
    assert!(comp2d.eval_jet2_into(&check_pts, &jets, &mut jet_out));
    let h = 1e-4_f64;
    let pp: [f64; 3] = std::array::from_fn(|j| h.mul_add(v[j], p_test[j]));
    let pm: [f64; 3] = std::array::from_fn(|j| (-h).mul_add(v[j], p_test[j]));
    let mut yp = vec![0.0_f64; m_chk];
    let mut ym = vec![0.0_f64; m_chk];
    comp2d.eval_into(&check_pts, &pp, &mut yp);
    comp2d.eval_into(&check_pts, &pm, &mut ym);
    for i in 0..m_chk {
        let fd2 = (-2.0f64).mul_add(out0[i], yp[i] + ym[i]) / (h * h);
        assert!(
            (jet_out[i].d2 - fd2).abs() <= 1e-5 * fd2.abs().max(1.0),
            "2D ADI Jet2 vs FD2 mismatch at pt {i}: jet2={}, fd2={fd2}",
            jet_out[i].d2
        );
    }

    // Multi-harmonic identifiable 2D anisotropic inverse problem recovering (dx, dy, k) jointly
    let fit_comp = pde_2d_component!(
        prefix: "fit2_",
        name: "MultiModeHeat2D",
        domain: ((0.0, 1.0), (0.0, 1.0)),
        t0: 0.0,
        params: [
            ParamSpec::new("dx", 0.045, ParamLinearity::Nonlinear).with_bounds(1e-4, 0.5),
            ParamSpec::new("dy", 0.060, ParamLinearity::Nonlinear).with_bounds(1e-4, 0.5),
            ParamSpec::new("k", 0.12, ParamLinearity::Nonlinear).with_bounds(0.0, 3.0),
        ],
        init: |x, y, _p| {
            let m11 = (PI * x).sin() * (PI * y).sin();
            let m21 = (2.0 * PI * x).sin() * (PI * y).sin();
            let m12 = (PI * x).sin() * (2.0 * PI * y).sin();
            S::constant(2.0f64.mul_add(m11, 1.5f64.mul_add(m21, 1.2 * m12)))
        },
        diffusivity: |p| (p[0], p[1]),
        advection: |_p| (S::constant(0.0), S::constant(0.0)),
        x_boundaries: |_y, _t, _p| (
            PdeBoundary::Dirichlet(S::constant(0.0)),
            PdeBoundary::Dirichlet(S::constant(0.0)),
        ),
        y_boundaries: |_x, _t, _p| (
            PdeBoundary::Dirichlet(S::constant(0.0)),
            PdeBoundary::Dirichlet(S::constant(0.0)),
        ),
        reaction: |_x, _y, _t, u, p| -(p[2] * u),
    )
    .with_config(Pde2DConfig::new(41, 41, 4e-3));

    let f_dx = fit_comp.param(0);
    let f_dy = fit_comp.param(1);
    let f_k = fit_comp.param(2);

    let mut fit_pts = Vec::new();
    let mut fit_y = Vec::new();
    for &t in &[0.0, 0.06, 0.14, 0.24, 0.36] {
        for &(x, y) in &[
            (0.22, 0.27),
            (0.74, 0.29),
            (0.31, 0.72),
            (0.50, 0.50),
            (0.68, 0.66),
        ] {
            fit_pts.push([x, y, t]);
            let r11 = (dx_true + dy_true).mul_add(PI * PI, k_true);
            let r21 = (4.0f64.mul_add(dx_true, dy_true)).mul_add(PI * PI, k_true);
            let r12 = (4.0f64.mul_add(dy_true, dx_true)).mul_add(PI * PI, k_true);
            let e11 = (-r11 * t).exp() * (PI * x).sin() * (PI * y).sin();
            let e21 = (-r21 * t).exp() * (2.0 * PI * x).sin() * (PI * y).sin();
            let e12 = (-r12 * t).exp() * (PI * x).sin() * (2.0 * PI * y).sin();
            let val = 2.0f64.mul_add(e11, 1.5f64.mul_add(e21, 1.2 * e12));
            fit_y.push(val);
        }
    }

    let model2d = fit_comp.into_model();
    let init2d = model2d.make_params().unwrap();
    let rep2d = model2d
        .fit(&init2d, &fit_pts, &fit_y)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(rep2d.converged());
    assert!(
        (rep2d.value(&f_dx).unwrap() - dx_true).abs() < 1.5e-3,
        "dx got {}, expected {dx_true}",
        rep2d.value(&f_dx).unwrap()
    );
    assert!(
        (rep2d.value(&f_dy).unwrap() - dy_true).abs() < 1.5e-3,
        "dy got {}, expected {dy_true}",
        rep2d.value(&f_dy).unwrap()
    );
    assert!(
        (rep2d.value(&f_k).unwrap() - k_true).abs() < 3e-3,
        "k got {}, expected {k_true}",
        rep2d.value(&f_k).unwrap()
    );
}
