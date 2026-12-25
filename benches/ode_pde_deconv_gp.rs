//! Stress benchmark for dynamical systems, spatial PDEs, 2D PSF deconvolution,
//! and Gaussian Processes / Universal Kriging / `FITC` sparse GPs.

#![allow(
    clippy::cargo_common_metadata,
    clippy::multiple_crate_versions,
    clippy::suboptimal_flops
)]

mod common;

use common::{BenchRunner, Rng, make_gaussian_psf_2d, parse_args};
use rslmfit::models::Gaussian;
use rslmfit::{
    EdgePadding, FistaDeconvConfig, GaussianProcess, GpApproximation, GpKernel, GpMean, Model,
    OdeConfig, OdeMethod, ParamLinearity, ParamSpec, Pde1DConfig, Pde2DConfig, PdeBoundary,
    RlDeconvConfig, TrustRegionLm, fista_deconv_2d, ode_component, pde_1d_component,
    pde_2d_component, richardson_lucy_2d, wiener_deconv_2d,
};

fn convolve_clamp_2d(
    img: &[f64],
    ny: usize,
    nx: usize,
    psf: &[f64],
    ky: usize,
    kx: usize,
) -> Vec<f64> {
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

fn main() {
    let config = parse_args("ode_pde_deconv_gp");
    let scale = config.scale;
    let mut runner = BenchRunner::new(config);

    // 1. ODE Dormand-Prince forward-sensitivity fit (Bateman decay chain)
    {
        let n_t = scale.pick(40_usize, 100, 250);
        let t: Vec<f64> = (0..n_t)
            .map(|i| 6.0 * (i as f64) / ((n_t - 1) as f64))
            .collect();

        let bateman = ode_component!(
            prefix: "kin_",
            name: "BatemanABC",
            states: 3,
            t0: 0.0,
            params: [
                ParamSpec::new("a0", 12.0, ParamLinearity::Linear).with_min(0.0),
                ParamSpec::new("k1", 0.85, ParamLinearity::Nonlinear).with_min(1e-4),
                ParamSpec::new("k2", 0.28, ParamLinearity::Nonlinear).with_min(1e-4),
            ],
            init: |p| [p[0], S::constant(0.0), S::constant(0.0)],
            rhs: |_t, y, p| [-p[1] * y[0], p[1] * y[0] - p[2] * y[1], p[2] * y[1]],
        )
        .with_output_state(1)
        .with_config(
            OdeConfig::default()
                .with_method(OdeMethod::Dopri5)
                .with_tolerances(1e-8, 1e-10),
        );
        let m = Model::leaf(bateman);
        let p_true = m.make_params().unwrap();
        let mut rng = Rng::new(0x0DE1_0001);
        let y: Vec<f64> = m
            .eval(&p_true, &t)
            .unwrap()
            .into_iter()
            .map(|v| v + rng.normal(0.0, 0.05))
            .collect();

        let mut p_init = p_true;
        p_init.set("kin_a0", 10.0).unwrap();
        p_init.set("kin_k1", 0.65).unwrap();
        p_init.set("kin_k2", 0.4).unwrap();

        runner.run("ode_dormand_prince", scale.pick(4, 12, 24), || {
            let rep = m
                .fit(&p_init, &t, &y)
                .solver(TrustRegionLm::default())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 2. Stiff ODE TR-BDF2 forward-sensitivity fit
    {
        let n_t = scale.pick(25_usize, 60, 120);
        let t: Vec<f64> = (0..n_t)
            .map(|i| 4.0 * (i as f64) / ((n_t - 1) as f64))
            .collect();

        let stiff = ode_component!(
            prefix: "st_",
            name: "StiffDecay",
            states: 2,
            t0: 0.0,
            params: [
                ParamSpec::new("a0", 5.0, ParamLinearity::Linear).with_min(0.0),
                ParamSpec::new("k_fast", 40.0, ParamLinearity::Nonlinear).with_min(1e-2),
                ParamSpec::new("k_slow", 0.4, ParamLinearity::Nonlinear).with_min(1e-3),
            ],
            init: |p| [p[0], S::constant(0.0)],
            rhs: |_t, y, p| [-p[1] * y[0], p[1] * y[0] - p[2] * y[1]],
        )
        .with_output_state(1)
        .with_config(
            OdeConfig::default()
                .with_method(OdeMethod::StiffTrBdf2)
                .with_tolerances(1e-6, 1e-8),
        );
        let m = Model::leaf(stiff);
        let p_true = m.make_params().unwrap();
        let mut rng = Rng::new(0x0DE2_0002);
        let y: Vec<f64> = m
            .eval(&p_true, &t)
            .unwrap()
            .into_iter()
            .map(|v| v + rng.normal(0.0, 0.02))
            .collect();

        let mut p_init = p_true;
        p_init.set("st_a0", 4.5).unwrap();
        p_init.set("st_k_fast", 25.0).unwrap();
        p_init.set("st_k_slow", 0.55).unwrap();

        runner.run("ode_stiff_trbdf2", scale.pick(1, 3, 6), || {
            let rep = m
                .fit(&p_init, &t, &y)
                .solver(TrustRegionLm::default())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 3. 1D Spatial PDE (Rannacher Crank-Nicolson) fit
    {
        let pde1 = pde_1d_component!(
            prefix: "p1_",
            name: "Heat1D",
            x_domain: (0.0, 1.0),
            t0: 0.0,
            params: [
                ParamSpec::new("diff", 0.08, ParamLinearity::Nonlinear).with_min(1e-4),
                ParamSpec::new("amp", 2.0, ParamLinearity::Linear).with_min(0.0),
            ],
            init: |x, p| p[1] * S::constant((std::f64::consts::PI * x).sin()),
            diffusivity: |p| p[0],
            advection: |_p| S::constant(0.0),
            boundaries: |_t, _p| (
                PdeBoundary::Dirichlet(S::constant(0.0)),
                PdeBoundary::Dirichlet(S::constant(0.0)),
            ),
            reaction: |_x, _t, _u, _p| S::constant(0.0),
        )
        .with_config(Pde1DConfig {
            nx: scale.pick(25, 49, 81),
            dt_max: scale.pick(0.05, 0.025, 0.015),
            ..Pde1DConfig::default()
        });
        let m = Model::leaf(pde1);
        let p_true = m.make_params().unwrap();
        let mut xt = Vec::new();
        for it in 1..=6 {
            for ix in 1..=5 {
                xt.push([0.15 * (ix as f64), 0.1 * (it as f64)]);
            }
        }
        let mut rng = Rng::new(0x9DE1_0001);
        let y: Vec<f64> = m
            .eval(&p_true, &xt)
            .unwrap()
            .into_iter()
            .map(|v| v + rng.normal(0.0, 0.01))
            .collect();
        let mut p_init = p_true;
        p_init.set("p1_diff", 0.05).unwrap();
        p_init.set("p1_amp", 1.6).unwrap();

        runner.run("pde_1d_cn", scale.pick(3, 8, 16), || {
            let rep = m
                .fit(&p_init, &xt, &y)
                .solver(TrustRegionLm::default())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 4. 2D Spatial PDE (Peaceman-Rachford ADI) fit
    {
        let grid_n = scale.pick(11_usize, 17, 25);
        let pde2 = pde_2d_component!(
            prefix: "p2_",
            name: "Heat2D",
            domain: ((0.0, 1.0), (0.0, 1.0)),
            t0: 0.0,
            params: [
                ParamSpec::new("diff", 0.06, ParamLinearity::Nonlinear).with_min(1e-4),
                ParamSpec::new("amp", 1.5, ParamLinearity::Linear).with_min(0.0),
            ],
            init: |x, y, p| {
                p[1] * S::constant(
                    (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin(),
                )
            },
            diffusivity: |p| (p[0], p[0]),
            advection: |_p| (S::constant(0.0), S::constant(0.0)),
            x_boundaries: |_y, _t, _p| (
                PdeBoundary::Dirichlet(S::constant(0.0)),
                PdeBoundary::Dirichlet(S::constant(0.0)),
            ),
            y_boundaries: |_x, _t, _p| (
                PdeBoundary::Dirichlet(S::constant(0.0)),
                PdeBoundary::Dirichlet(S::constant(0.0)),
            ),
            reaction: |_x, _y, _t, _u, _p| S::constant(0.0),
        )
        .with_config(Pde2DConfig {
            nx: grid_n,
            ny: grid_n,
            dt_max: scale.pick(0.05, 0.03, 0.02),
            ..Pde2DConfig::default()
        });
        let m = Model::leaf(pde2);
        let p_true = m.make_params().unwrap();
        let mut xyt = Vec::new();
        for it in 1..=4 {
            for iy in 1..=3 {
                for ix in 1..=3 {
                    xyt.push([0.25 * (ix as f64), 0.25 * (iy as f64), 0.08 * (it as f64)]);
                }
            }
        }
        let mut rng = Rng::new(0x9DE2_0002);
        let y: Vec<f64> = m
            .eval(&p_true, &xyt)
            .unwrap()
            .into_iter()
            .map(|v| v + rng.normal(0.0, 0.005))
            .collect();
        let mut p_init = p_true;
        p_init.set("p2_diff", 0.04).unwrap();
        p_init.set("p2_amp", 1.2).unwrap();

        runner.run("pde_2d_adi", scale.pick(2, 5, 10), || {
            let rep = m
                .fit(&p_init, &xyt, &y)
                .solver(TrustRegionLm::default())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 5. 2D PSF Deconvolution: Richardson-Lucy (RL & RL-TV), FISTA (L1/TV), Wiener
    {
        let ny = scale.pick(32_usize, 64, 128);
        let nx = scale.pick(32_usize, 64, 128);
        let psf = make_gaussian_psf_2d(7, 7, 1.3, 1.1);
        let mut truth = vec![5.0_f64; ny * nx];
        truth[(ny / 3) * nx + (nx / 3)] = 1000.0;
        truth[(2 * ny / 3) * nx + (2 * nx / 3)] = 750.0;
        for iy in (ny / 2 - 3)..(ny / 2 + 3) {
            for ix in (nx / 2 - 3)..(nx / 2 + 3) {
                truth[iy * nx + ix] = 180.0;
            }
        }
        let blurred = convolve_clamp_2d(&truth, ny, nx, &psf, 7, 7);
        let mut rng = Rng::new(0xDEC0_2D01);
        let obs: Vec<f64> = blurred
            .iter()
            .map(|&v| (v + rng.normal(0.0, 2.0)).max(0.1))
            .collect();

        let rl_cfg = RlDeconvConfig::default()
            .with_max_iter(scale.pick(30, 60, 100))
            .with_padding(EdgePadding::Clamp);
        let rltv_cfg = RlDeconvConfig::default()
            .with_max_iter(scale.pick(25, 50, 80))
            .with_tv(1e-2, 5e-2);
        let fista_cfg = FistaDeconvConfig::default()
            .with_max_iter(scale.pick(30, 60, 100))
            .with_l1(0.05)
            .with_tv(0.02, 0.05);

        runner.run("deconv2d_all", scale.pick(2, 5, 10), || {
            let r1 = richardson_lucy_2d(&obs, ny, nx, &psf, 7, 7, &rl_cfg).unwrap();
            let r2 = richardson_lucy_2d(&obs, ny, nx, &psf, 7, 7, &rltv_cfg).unwrap();
            let r3 = fista_deconv_2d(&obs, ny, nx, &psf, 7, 7, &fista_cfg).unwrap();
            let r4 = wiener_deconv_2d(&obs, ny, nx, &psf, 7, 7, 1e-2, 1e-3).unwrap();
            let s = r1.image[0] + r2.image[0] + r3.image[0] + r4[0];
            assert!(s.is_finite());
            s
        });
    }

    // 6. Exact GP, Universal Kriging, analytic_loo_cv, and FixedGpComponent
    {
        let n_gp = scale.pick(36_usize, 72, 120);
        let mut rng = Rng::new(0x6901_0001);
        let x_tr: Vec<f64> = (0..n_gp)
            .map(|i| 8.0 * (i as f64) / ((n_gp - 1) as f64))
            .collect();
        let y_tr: Vec<f64> = x_tr
            .iter()
            .map(|&x| (1.4 * x).sin() + 0.3 * x + rng.normal(0.0, 0.05))
            .collect();
        let x_te: Vec<f64> = (0..64).map(|i| 8.0 * (i as f64) / 63.0).collect();

        let gp = GaussianProcess::new(GpKernel::matern52(1.0, 1.5) + GpKernel::rbf(0.5, 2.5))
            .with_mean(GpMean::LinearTrend)
            .with_noise(1e-2, true)
            .with_optimizer_budget(scale.pick(30, 60, 100), 1);

        runner.run("gp_exact_kriging_loo", scale.pick(2, 5, 10), || {
            let fitted = gp.fit(&x_tr, &y_tr).unwrap();
            let pred = fitted.predict(&x_te);
            let grads = fitted.predict_gradient(&x_te[..16]);
            let loo = fitted.analytic_loo_cv().unwrap();
            let comp = fitted.into_component("gp_");
            let m = Model::leaf(comp);
            let p = m.make_params().unwrap();
            let ev = m.eval(&p, &x_te).unwrap();
            let s = pred.mean[0] + grads[0][0] + loo.rmse + ev[0];
            assert!(s.is_finite());
            s
        });
    }

    // 7. FITC sparse GP & semiparametric GLS calibration
    {
        let n_fitc = scale.pick(120_usize, 300, 600);
        let m_ind = scale.pick(16_usize, 32, 48);
        let mut rng = Rng::new(0x6902_0002);
        let x_f: Vec<f64> = (0..n_fitc)
            .map(|i| 10.0 * (i as f64) / ((n_fitc - 1) as f64))
            .collect();
        let y_f: Vec<f64> = x_f
            .iter()
            .map(|&x| {
                4.0 * (-0.5 * ((x - 5.0) / 1.1).powi(2)).exp()
                    + 0.4 * (1.2 * x).sin()
                    + rng.normal(0.0, 0.05)
            })
            .collect();

        let gp_fitc = GaussianProcess::new(GpKernel::rbf(1.0, 1.5))
            .with_approximation(GpApproximation::Fitc { n_inducing: m_ind })
            .with_noise(1e-2, true)
            .with_optimizer_budget(scale.pick(25, 50, 80), 1);

        let n_semi = scale.pick(40_usize, 80, 140);
        let x_s: Vec<f64> = (0..n_semi)
            .map(|i| 10.0 * (i as f64) / ((n_semi - 1) as f64))
            .collect();
        let y_s: Vec<f64> = x_s
            .iter()
            .map(|&x| {
                4.0 * (-0.5 * ((x - 5.0) / 1.1).powi(2)).exp()
                    + 0.3 * (1.1 * x).sin()
                    + rng.normal(0.0, 0.05)
            })
            .collect();
        let g = Gaussian::new("g_");
        let m_semi = Model::leaf(g.clone());
        let mut p_semi = m_semi.make_params().unwrap();
        p_semi.set(g.amplitude(), 3.5).unwrap();
        p_semi.set(g.center(), 4.7).unwrap();
        p_semi.set(g.sigma(), 1.3).unwrap();
        let gp_semi = GaussianProcess::new(GpKernel::matern32(0.3, 1.5))
            .with_noise(1e-2, true)
            .with_optimizer_budget(scale.pick(20, 40, 60), 1);

        runner.run("gp_fitc_and_semiparametric", scale.pick(2, 5, 10), || {
            let f1 = gp_fitc.fit(&x_f, &y_f).unwrap();
            let p1 = f1.predict(&x_f[..32]);
            let semi = gp_semi
                .fit_semiparametric(&m_semi, &p_semi, &x_s, &y_s, None)
                .unwrap();
            let s = p1.mean[0] + semi.parametric_report.chisq;
            assert!(s.is_finite());
            s
        });
    }

    runner.finish();
}
