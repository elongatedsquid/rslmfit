//! Stress benchmark for Layer 1 & 2: model DAG compilation (with CSE),
//! all 11 built-in model families, `special` & `autodiff` (`Dual`/`Jet2`),
//! 1D & 2D splines, 1D & 2D convolution / bin-integration / `warp_x` / `FixedCurve`
//! operators, and `baseline::snip` / `baseline::arpls`.

#![allow(
    clippy::cargo_common_metadata,
    clippy::multiple_crate_versions,
    clippy::suboptimal_flops
)]

mod common;

use std::f64::consts::TAU;

use common::{BenchRunner, Rng, make_grid_2d, parse_args};
use rslmfit::baseline::{arpls, snip};
use rslmfit::models::{
    BSpline, BiExponential, Bortel, BoseEinstein, Chebyshev, Constant, CrystalBall, DampedSine,
    DoniachSunjic, ErfcStep, Exponential, Fano, FermiDirac, Gaussian, Gaussian2D, Hill, Hypermet,
    Linear, LogPolynomial, LogisticStep, Lorentzian, MichaelisMenten, Moffat, PearsonVII, Planck,
    Polynomial, PowerLaw, PseudoVoigt, Quadratic, ResolutionCurve, Sine, SkewedGaussian,
    SplitGaussian, StretchedExponential, StudentsTPeak, TensorBSpline2D, Voigt,
};
use rslmfit::special::{erf, erfc, erfcx, faddeeva_w};
use rslmfit::{
    Dual, EvalScratch, Extrapolation, FixedCurve, GaussOrder, Jet2, Model, Scalar, Tie,
    bin_intervals, bin_intervals_2d, tie_expr,
};

fn main() {
    let config = parse_args("models_and_operators");
    let scale = config.scale;
    let mut runner = BenchRunner::new(config);

    // 1. Large DAG compilation & CSE stress
    {
        let n_peaks = scale.pick(16_usize, 48, 96);
        let shared = Gaussian::new("shared_");
        let shared_model = Model::leaf(shared.clone());
        let mut model = Model::leaf(Linear::new("bg_"));
        let mut gaussians = Vec::with_capacity(n_peaks);
        for k in 0..n_peaks {
            let g = Gaussian::new(format!("g{k}_"));
            // Reuse `shared_model` repeatedly to exercise DAG CSE
            model += Model::leaf(g.clone()) + shared_model.clone() * 0.05;
            gaussians.push(g);
        }
        let mut params = model.make_params().unwrap();
        params
            .set(shared.sigma(), 2.0)
            .unwrap()
            .bounds(0.1, 20.0)
            .unwrap();
        for (k, g) in gaussians.iter().enumerate() {
            params.set(g.center(), 5.0 + (k as f64) * 2.0).unwrap();
            if k % 3 == 0 {
                params.tie(g.sigma(), Tie::alias(shared.sigma())).unwrap();
            } else if k % 3 == 1 {
                params
                    .tie(g.sigma(), tie_expr!([shared.sigma()], |v| v[0] * 1.1 + 0.1))
                    .unwrap();
            }
        }

        runner.run("compile_large_dag_cse", scale.pick(40, 120, 250), || {
            let c = model.compile(&params).unwrap();
            c.n_free()
        });
    }

    // 2. All 11 model families sustained eval + Jacobian + directional d2
    let n1d = scale.pick(512_usize, 2048, 8192);
    let x1d: Vec<f64> = (0..n1d)
        .map(|i| 0.5 + 99.5 * (i as f64) / ((n1d - 1) as f64))
        .collect();
    {
        let model = Gaussian::new("g_")
            + SkewedGaussian::new("sg_")
            + SplitGaussian::new("sp_")
            + Lorentzian::new("l_")
            + PseudoVoigt::new("pv_")
            + Voigt::new("v_")
            + Bortel::new("b_")
            + Hypermet::new("h_")
            + CrystalBall::new("cb_")
            + DoniachSunjic::new("ds_")
            + Fano::new("fn_")
            + Moffat::new("mf_")
            + PearsonVII::new("p7_")
            + StudentsTPeak::new("st_")
            + Exponential::new("ex_")
            + BiExponential::new("bi_")
            + PowerLaw::new("pw_")
            + LogPolynomial::new("lp_", 3)
            + ResolutionCurve::new("rc_")
            + Sine::new("sn_")
            + DampedSine::new("dm_")
            + Hill::new("hl_")
            + MichaelisMenten::new("mm_")
            + StretchedExponential::new("se_")
            + Planck::new("pl_")
            + FermiDirac::new("fd_")
            + BoseEinstein::new("be_")
            + ErfcStep::new("es_")
            + LogisticStep::new("ls_")
            + Constant::new("c0_")
            + Linear::new("ln_")
            + Quadratic::new("qd_")
            + Polynomial::new("po_", 4)
            + Chebyshev::new("ch_", 4);
        let params = model.make_params().unwrap();
        let compiled = model.compile(&params).unwrap();
        let phi = compiled.initial_phi().to_vec();
        let vel = vec![0.01_f64; compiled.n_free()];
        let mut scratch = EvalScratch::new(&compiled, x1d.len());

        runner.run("eval_all_11_families", scale.pick(8, 20, 40), || {
            let v = compiled.eval(&mut scratch, &x1d, &phi).unwrap();
            let s0 = v[0];
            let (vj, j) = compiled.eval_and_jacobian(&mut scratch, &x1d, &phi).unwrap();
            let s1 = vj[0] + j[0];
            let s2 = compiled
                .eval_directional_d2(&mut scratch, &x1d, &phi, &vel)
                .unwrap()
                .map_or(0.0, |d2| d2[0]);
            s0 + s1 + s2
        });
    }

    // 3. Special functions & autodiff throughput
    {
        let n_sp = scale.pick(4096_usize, 16_384, 65_536);
        runner.run("special_and_autodiff", scale.pick(20, 60, 120), || {
            let mut acc = 0.0_f64;
            for i in 0..n_sp {
                let t = -5.0 + 10.0 * (i as f64) / (n_sp as f64);
                let (wr, wi) = faddeeva_w(t, 0.45);
                let d = (Dual::variable(t).sin() + Dual::constant(2.0)).ln();
                let j = Jet2::new(t, 1.0, 0.2).exp() / (Jet2::new(t, 0.3, -0.1) * Jet2::new(t, 0.3, -0.1) + Jet2::constant(1.0));
                acc += erf(t) + erfc(t) + erfcx(t.abs()) + wr + wi + d.eps + j.d2;
            }
            acc
        });
    }

    // 4. 1D BSpline & 2D TensorBSpline2D + Gaussian2D
    {
        let bs = BSpline::uniform("bs_", 0.5, 100.0, 32, 3).unwrap();
        let m1 = Model::leaf(bs);
        let p1 = m1.make_params().unwrap();
        let c1 = m1.compile(&p1).unwrap();
        let phi1 = c1.initial_phi().to_vec();
        let mut sc1 = EvalScratch::new(&c1, x1d.len());

        let nx = scale.pick(24_usize, 48, 96);
        let ny = scale.pick(24_usize, 48, 96);
        let xy = make_grid_2d(nx, ny, -3.0, -3.0, 6.0 / (nx as f64), 6.0 / (ny as f64));
        let tbs = TensorBSpline2D::uniform("tb_", -3.0, 3.0, 10, 3, -3.0, 3.0, 10, 3).unwrap();
        let m2 = Model::leaf(tbs) + Model::leaf(Gaussian2D::new("g2_"));
        let p2 = m2.make_params().unwrap();
        let c2 = m2.compile(&p2).unwrap();
        let phi2 = c2.initial_phi().to_vec();
        let mut sc2 = EvalScratch::new(&c2, xy.len());

        runner.run("splines_1d_2d", scale.pick(10, 25, 50), || {
            let (v1, j1) = c1.eval_and_jacobian(&mut sc1, &x1d, &phi1).unwrap();
            let (v2, j2) = c2.eval_and_jacobian(&mut sc2, &xy, &phi2).unwrap();
            v1[0] + j1[0] + v2[0] + j2[0]
        });
    }

    // 5. 1D & 2D operators: warp_x, FixedCurve, integrate_bins (1D/2D), convolve (1D/2D FFT & quad)
    {
        let dx = x1d[1] - x1d[0];
        let curve_y: Vec<f64> = x1d.iter().map(|&v| (0.1 * v).sin() + 1.5).collect();
        let m_warp = Model::leaf(Gaussian::new("wg_"))
            .warp_x(Model::leaf(Linear::new("wc_")))
            .unwrap()
            + Model::leaf(FixedCurve::from_xy("fc_", &x1d, &curve_y, Extrapolation::Clamp).unwrap());
        let p_warp = m_warp.make_params().unwrap();
        let c_warp = m_warp.compile(&p_warp).unwrap();
        let phi_warp = c_warp.initial_phi().to_vec();
        let mut sc_warp = EvalScratch::new(&c_warp, x1d.len());

        let m_bins1 = Model::leaf(Voigt::new("bv_"))
            .integrate_bin_edges(GaussOrder::Five, true)
            .unwrap();
        let p_bins1 = m_bins1.make_params().unwrap();
        let c_bins1 = m_bins1.compile(&p_bins1).unwrap();
        let phi_bins1 = c_bins1.initial_phi().to_vec();
        let edges1: Vec<f64> = (0..=n1d)
            .map(|i| 0.5 + 99.5 * (i as f64) / (n1d as f64))
            .collect();
        let bins1 = bin_intervals(&edges1).unwrap();
        let mut sc_bins1 = EvalScratch::new(&c_bins1, bins1.len());

        let sig1 = Gaussian::new("cs1_");
        let kern1 = Gaussian::new("ck1_");
        let m_fft1 = Model::leaf(sig1.clone())
            .convolve_grid(Model::leaf(kern1.clone()), dx, 24)
            .unwrap();
        let mut p_fft1 = m_fft1.make_params().unwrap();
        p_fft1.set(sig1.center(), 50.0).unwrap();
        p_fft1.fix(kern1.center(), 0.0).unwrap();
        let c_fft1 = m_fft1.compile(&p_fft1).unwrap();
        let phi_fft1 = c_fft1.initial_phi().to_vec();
        let mut sc_fft1 = EvalScratch::new(&c_fft1, x1d.len());

        let nx2 = scale.pick(16_usize, 28, 48);
        let ny2 = scale.pick(16_usize, 28, 48);
        let dx2 = 0.2;
        let dy2 = 0.2;
        let xy2 = make_grid_2d(nx2, ny2, -1.6, -1.6, dx2, dy2);
        let sig2 = Gaussian2D::new("s2_");
        let psf2 = Gaussian2D::new("k2_");
        let m_fft2 = Model::leaf(sig2)
            .convolve_grid_2d(Model::leaf(psf2.clone()), dx2, dy2, 10, 10)
            .unwrap();
        let mut p_fft2 = m_fft2.make_params().unwrap();
        p_fft2.fix(psf2.amplitude(), 1.0 / (TAU * 0.5 * 0.5)).unwrap();
        p_fft2.fix(psf2.center_x(), 0.0).unwrap();
        p_fft2.fix(psf2.center_y(), 0.0).unwrap();
        p_fft2.fix(psf2.sigma_x(), 0.5).unwrap();
        p_fft2.fix(psf2.sigma_y(), 0.5).unwrap();
        p_fft2.fix(psf2.theta(), 0.0).unwrap();
        let c_fft2 = m_fft2.compile(&p_fft2).unwrap();
        let phi_fft2 = c_fft2.initial_phi().to_vec();
        let mut sc_fft2 = EvalScratch::new(&c_fft2, xy2.len());

        let m_bins2 = Model::leaf(Gaussian2D::new("b2_"))
            .integrate_bin_edges_2d(GaussOrder::Three, true)
            .unwrap();
        let p_bins2 = m_bins2.make_params().unwrap();
        let c_bins2 = m_bins2.compile(&p_bins2).unwrap();
        let phi_bins2 = c_bins2.initial_phi().to_vec();
        let ex2: Vec<f64> = (0..=nx2).map(|i| dx2.mul_add(i as f64, -1.6)).collect();
        let ey2: Vec<f64> = (0..=ny2).map(|i| dy2.mul_add(i as f64, -1.6)).collect();
        let bins2 = bin_intervals_2d(&ex2, &ey2).unwrap();
        let mut sc_bins2 = EvalScratch::new(&c_bins2, bins2.len());

        runner.run("operators_1d_2d", scale.pick(5, 12, 24), || {
            let (v0, _) = c_warp.eval_and_jacobian(&mut sc_warp, &x1d, &phi_warp).unwrap();
            let (v1, _) = c_bins1
                .eval_and_jacobian(&mut sc_bins1, &bins1, &phi_bins1)
                .unwrap();
            let (v2, _) = c_fft1.eval_and_jacobian(&mut sc_fft1, &x1d, &phi_fft1).unwrap();
            let (v3, _) = c_fft2.eval_and_jacobian(&mut sc_fft2, &xy2, &phi_fft2).unwrap();
            let (v4, _) = c_bins2
                .eval_and_jacobian(&mut sc_bins2, &bins2, &phi_bins2)
                .unwrap();
            v0[0] + v1[0] + v2[0] + v3[0] + v4[0]
        });
    }

    // 6. Baselines: SNIP & arPLS on long spectra
    {
        let n_base = scale.pick(2048_usize, 8192, 32_768);
        let mut rng = Rng::new(0xBA5E_11AE);
        let y_spec: Vec<f64> = (0..n_base)
            .map(|i| {
                let t = (i as f64) / (n_base as f64);
                let bg = 200.0 * (-2.5 * t).exp() + 25.0;
                let pk = 450.0 * (-0.5 * ((t - 0.35) / 0.012).powi(2)).exp()
                    + 300.0 * (-0.5 * ((t - 0.68) / 0.018).powi(2)).exp();
                (bg + pk + rng.normal(0.0, 4.0)).max(0.1)
            })
            .collect();

        runner.run("baselines_snip_arpls", scale.pick(10, 25, 50), || {
            let b1 = snip(&y_spec, 32, true, true).unwrap();
            let b2 = arpls(&y_spec, 1e5, 30, 1e-4).unwrap();
            b1[0] + b2[0]
        });
    }

    runner.finish();
}
