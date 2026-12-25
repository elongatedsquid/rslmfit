//! Stress benchmark for Layer 4 specialized fits:
//! - `GlobalFit` multi-dataset Schur-complement fitting with shared + local params & priors,
//! - `MultiOutputModel` & `ComplexModel` coupled multi-channel fits,
//! - `OdrBuilder` (`ExactOdr` with 2x2 covariance & `EffectiveVariance`),
//! - `CompiledModel::fit_batch` and `CompiledModel::fit_batch_heterogeneous`
//!   (parallel `rayon` thread-local `EvalScratch` reuse).

#![allow(
    clippy::cargo_common_metadata,
    clippy::multiple_crate_versions,
    clippy::suboptimal_flops
)]

mod common;

use common::{BenchRunner, Rng, make_multi_gaussian_spectrum, parse_args};
use rslmfit::models::{Constant, DampedSine, Exponential, Gaussian, Linear, Lorentzian, Sine};
use rslmfit::{
    BatchConfig, ComplexModel, GlobalFit, Model, MultiOutputModel, OdrMethod, Parameter,
    Parameters, Prior, Tie, TrustRegionLm, Weights,
};

fn main() {
    let config = parse_args("specialized_fits");
    let scale = config.scale;
    let mut runner = BenchRunner::new(config);

    // 1. GlobalFit Schur-complement across many datasets with shared + local parameters & priors
    {
        let n_ds = scale.pick(12_usize, 32, 64);
        let n_x = scale.pick(40_usize, 80, 160);
        let x: Vec<f64> = (0..n_x).map(|i| 0.25 * (i as f64)).collect();
        let k_true = 0.32_f64;

        let mut global_params = Parameters::new();
        let mut kp = Parameter::new("e_decay", 0.18);
        kp.min(1e-4).unwrap();
        global_params.insert(kp).unwrap();

        let mut rng = Rng::new(0x610B_0001);
        let mut ys = Vec::with_capacity(n_ds);
        for d in 0..n_ds {
            let amp = 15.0 + 3.0 * (d as f64);
            let bg = 2.0 + 0.3 * (d as f64);
            let yd: Vec<f64> = x
                .iter()
                .map(|&xi| amp * (-k_true * xi).exp() + bg + rng.normal(0.0, 0.15))
                .collect();
            ys.push(yd);
        }

        runner.run("global_fit_schur", scale.pick(3, 8, 16), || {
            let mut gfit = GlobalFit::new(global_params.clone())
                .prior(Prior::gaussian("e_decay", 0.3, 0.2));
            for (d, yd) in ys.iter().enumerate() {
                let model = Exponential::new("e_") + Constant::new("b_");
                let mut local = Parameters::new();
                local.insert(Parameter::new("e_amplitude", 12.0 + 2.5 * (d as f64))).unwrap();
                local.insert(Parameter::new("b_c0", 1.5 + 0.25 * (d as f64))).unwrap();
                gfit = gfit.add_dataset(model, local, &x, yd, Weights::Unweighted);
            }
            let rep = gfit.run().unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 2. MultiOutputModel (3 channels) & ComplexModel (Re/Im) coupled fits
    {
        let n_m = scale.pick(60_usize, 180, 400);
        let x_m: Vec<f64> = (0..n_m)
            .map(|i| 20.0 * (i as f64) / ((n_m - 1) as f64))
            .collect();

        // 3-channel coupled model sharing peak center
        let c0 = Gaussian::new("c0_");
        let c1 = Lorentzian::new("c1_");
        let c2 = Gaussian::new("c2_");
        let multi = MultiOutputModel::new([
            Model::leaf(c0.clone()),
            Model::leaf(c1.clone()),
            Model::leaf(c2.clone()),
        ]);
        let mut p_true = multi.make_params().unwrap();
        p_true.set(c0.amplitude(), 80.0).unwrap();
        p_true.set(c0.center(), 10.0).unwrap();
        p_true.set(c0.sigma(), 1.5).unwrap();
        p_true.set(c1.amplitude(), 55.0).unwrap();
        p_true.tie(c1.center(), Tie::alias(c0.center())).unwrap();
        p_true.set(c1.gamma(), 1.8).unwrap();
        p_true.set(c2.amplitude(), 40.0).unwrap();
        p_true.tie(c2.center(), Tie::alias(c0.center())).unwrap();
        p_true.set(c2.sigma(), 2.2).unwrap();

        let clean_multi = multi.eval(&p_true, &x_m).unwrap();
        let mut rng = Rng::new(0xAA01_7101);
        let noisy_multi: Vec<[f64; 3]> = clean_multi
            .into_iter()
            .map(|row| {
                [
                    row[0] + rng.normal(0.0, 0.4),
                    row[1] + rng.normal(0.0, 0.4),
                    row[2] + rng.normal(0.0, 0.4),
                ]
            })
            .collect();
        let (x_stack, y_stack) = MultiOutputModel::stack_data(&x_m, &noisy_multi).unwrap();
        let mut p_init = p_true;
        p_init.set(c0.center(), 9.2).unwrap();
        p_init.set(c0.sigma(), 1.9).unwrap();

        // ComplexModel (real damped cosine + imaginary sine)
        let re_c = DampedSine::new("re_");
        let im_c = Sine::new("im_");
        let complex = ComplexModel::from_re_im(Model::leaf(re_c.clone()), Model::leaf(im_c.clone()));
        let mut pc_true = complex.make_params().unwrap();
        pc_true.set(re_c.amplitude(), 5.0).unwrap();
        pc_true.set(re_c.frequency(), 1.1).unwrap();
        pc_true.set(re_c.decay(), 0.12).unwrap();
        pc_true.set(im_c.amplitude(), 3.0).unwrap();
        pc_true
            .tie(im_c.frequency(), Tie::alias(re_c.frequency()))
            .unwrap();
        let clean_c: Vec<(f64, f64)> = complex
            .eval(&pc_true, &x_m)
            .unwrap()
            .into_iter()
            .map(|[r, i]| (r + rng.normal(0.0, 0.05), i + rng.normal(0.0, 0.05)))
            .collect();
        let (xc_stack, yc_stack) = ComplexModel::stack_complex(&x_m, &clean_c).unwrap();
        let mut pc_init = pc_true;
        pc_init.set(re_c.frequency(), 1.0).unwrap();
        pc_init.set(re_c.decay(), 0.18).unwrap();

        runner.run("multi_output_and_complex", scale.pick(5, 15, 30), || {
            let r1 = multi
                .fit(&p_init, &x_stack, &y_stack)
                .solver(TrustRegionLm::default())
                .run()
                .unwrap();
            let r2 = complex
                .fit(&pc_init, &xc_stack, &yc_stack)
                .solver(TrustRegionLm::default())
                .run()
                .unwrap();
            assert!(r1.chisq.is_finite() && r2.chisq.is_finite());
            r1.chisq + r2.chisq
        });
    }

    // 3. OdrBuilder: ExactOdr (with 2x2 cov_xy) & EffectiveVariance
    {
        let n_odr = scale.pick(60_usize, 180, 400);
        let g = Gaussian::new("g_");
        let bg = Linear::new("bg_");
        let m_odr = g.clone() + bg;
        let mut p_true = m_odr.make_params().unwrap();
        p_true.set(g.amplitude(), 40.0).unwrap();
        p_true.set(g.center(), 10.0).unwrap();
        p_true.set(g.sigma(), 2.0).unwrap();
        p_true.set("bg_slope", 0.3).unwrap();
        p_true.set("bg_intercept", 2.0).unwrap();

        let x_true: Vec<f64> = (0..n_odr)
            .map(|i| 20.0 * (i as f64) / ((n_odr - 1) as f64))
            .collect();
        let y_true = m_odr.eval(&p_true, &x_true).unwrap();
        let mut rng = Rng::new(0x0D20_0001);
        let sx = vec![0.12_f64; n_odr];
        let sy = vec![0.35_f64; n_odr];
        let cov_xy = vec![0.01_f64; n_odr];
        let x_obs: Vec<f64> = x_true
            .iter()
            .zip(sx.iter())
            .map(|(&xt, &s)| xt + rng.normal(0.0, s))
            .collect();
        let y_obs: Vec<f64> = y_true
            .iter()
            .zip(sy.iter())
            .map(|(&yt, &s)| yt + rng.normal(0.0, s))
            .collect();

        let mut p_init = p_true;
        p_init.set(g.center(), 9.4).unwrap();
        p_init.set(g.sigma(), 2.4).unwrap();

        runner.run("odr_exact_and_effvar", scale.pick(4, 12, 24), || {
            let r1 = m_odr
                .fit_odr(&p_init, &x_obs, &y_obs, &sx, &sy)
                .cov_xy(&cov_xy)
                .method(OdrMethod::ExactOdr)
                .run()
                .unwrap();
            let r2 = m_odr
                .fit_odr(&p_init, &x_obs, &y_obs, &sx, &sy)
                .method(OdrMethod::EffectiveVariance)
                .run()
                .unwrap();
            assert!(r1.odr_chisq.is_finite() && r2.odr_chisq.is_finite());
            r1.odr_chisq + r2.odr_chisq
        });
    }

    // 4. Batch homogeneous fitting (rayon thread-local EvalScratch)
    {
        let n_pts = scale.pick(128_usize, 256, 512);
        let n_spectra = scale.pick(64_usize, 256, 768);
        let (model, init_params, x, y_base) = make_multi_gaussian_spectrum(n_pts, 3, 0.6, 0xBA7C_0001);
        let compiled = model.compile(&init_params).unwrap();
        let mut rng = Rng::new(0xBA7C_0002);
        let ys: Vec<Vec<f64>> = (0..n_spectra)
            .map(|_| {
                y_base
                    .iter()
                    .map(|&v| v + rng.normal(0.0, 0.5))
                    .collect::<Vec<f64>>()
            })
            .collect();
        let datasets: Vec<(&[f64], Weights)> = ys
            .iter()
            .map(|yk| (yk.as_slice(), Weights::Unweighted))
            .collect();
        let solver = TrustRegionLm::default();
        let bcfg = BatchConfig::default();

        runner.run("batch_homogeneous", scale.pick(2, 5, 10), || {
            let reps = compiled.fit_batch(&solver, &x, &datasets, &bcfg);
            let mut sum = 0.0_f64;
            for r in reps {
                sum += r.unwrap().chisq;
            }
            assert!(sum.is_finite());
            sum
        });
    }

    // 5. Batch heterogeneous fitting (varying x lengths & grids)
    {
        let n_spectra = scale.pick(48_usize, 160, 480);
        let (model, init_params, _, _) = make_multi_gaussian_spectrum(120, 2, 0.5, 0xBA7C_1001);
        let compiled = model.compile(&init_params).unwrap();
        let mut rng = Rng::new(0xBA7C_1002);

        let mut xs = Vec::with_capacity(n_spectra);
        let mut ys = Vec::with_capacity(n_spectra);
        for k in 0..n_spectra {
            let len = 80 + (k % 5) * 24;
            let xk: Vec<f64> = (0..len)
                .map(|i| 100.0 * (i as f64) / ((len - 1) as f64))
                .collect();
            let clean = model.eval(&init_params, &xk).unwrap();
            let yk: Vec<f64> = clean
                .into_iter()
                .map(|v| v + rng.normal(0.0, 0.5))
                .collect();
            xs.push(xk);
            ys.push(yk);
        }
        let datasets: Vec<(&[f64], &[f64], Weights)> = xs
            .iter()
            .zip(ys.iter())
            .map(|(xk, yk)| (xk.as_slice(), yk.as_slice(), Weights::Unweighted))
            .collect();
        let solver = TrustRegionLm::default();
        let bcfg = BatchConfig::default();

        runner.run("batch_heterogeneous", scale.pick(2, 5, 10), || {
            let reps = compiled.fit_batch_heterogeneous(&solver, &datasets, &bcfg);
            let mut sum = 0.0_f64;
            for r in reps {
                sum += r.unwrap().chisq;
            }
            assert!(sum.is_finite());
            sum
        });
    }

    runner.finish();
}
