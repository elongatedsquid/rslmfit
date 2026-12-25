//! Stress benchmark for Layer 5: `FitReport` diagnostics & HC0–HC3 sandwich
//! covariances, Bonamente-corrected `KaastraGof`, 1D/2D/derived profile likelihood,
//! all 5 bootstrap modes (+ BCa), Goodman–Weare `EnsembleSampler` MCMC, dynamic
//! `NutsSampler` HMC, and `compare_models` / `cross_validate` (K-Fold & LOO).

#![allow(
    clippy::cargo_common_metadata,
    clippy::multiple_crate_versions,
    clippy::suboptimal_flops
)]

mod common;

use common::{BenchRunner, Rng, parse_args};
use rslmfit::models::{Gaussian, Linear, Quadratic};
use rslmfit::{
    BootstrapConfig, BootstrapMethod, CvConfig, CvStrategy, EnsembleSampler, Loss, McmcConfig,
    Model, NutsConfig, NutsSampler, Objective, PoissonFisher, ProfileOptions, SandwichKind,
    TrustRegionLm, Weights, compare_models, cross_validate, tie_expr,
};

fn main() {
    let config = parse_args("inference_and_sampling");
    let scale = config.scale;
    let mut runner = BenchRunner::new(config);

    // Base synthetic dataset: single Gaussian + Linear baseline
    let n_pts = scale.pick(80_usize, 180, 360);
    let x: Vec<f64> = (0..n_pts)
        .map(|i| 40.0 * (i as f64) / ((n_pts - 1) as f64))
        .collect();
    let g = Gaussian::new("g_");
    let bg = Linear::new("bg_");
    let model = g.clone() + bg.clone();
    let mut p_true = model.make_params().unwrap();
    p_true.set(g.amplitude(), 85.0).unwrap();
    p_true.set(g.center(), 20.0).unwrap();
    p_true.set(g.sigma(), 2.5).unwrap();
    p_true.set(bg.slope(), 0.15).unwrap();
    p_true.set(bg.intercept(), 8.0).unwrap();

    let clean = model.eval(&p_true, &x).unwrap();
    let mut rng = Rng::new(0x1AFE_0001);
    let y: Vec<f64> = clean.iter().map(|&v| v + rng.normal(0.0, 1.2)).collect();
    let y_pois: Vec<f64> = clean.iter().map(|&v| rng.poisson(v.max(1.0))).collect();

    let mut p_init = p_true;
    p_init.set(g.amplitude(), 70.0).unwrap().min(0.0).unwrap();
    p_init.set(g.center(), 19.2).unwrap().bounds(5.0, 35.0).unwrap();
    p_init.set(g.sigma(), 3.0).unwrap().bounds(0.3, 10.0).unwrap();

    let base_report = model
        .fit(&p_init, &x, &y)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    let pois_report = model
        .fit(&p_init, &x, &y_pois)
        .objective(Objective::PoissonCash)
        .solver(PoissonFisher::default())
        .run()
        .unwrap();

    // Restricted (background-only) model for nested F-test
    let bg_only = Model::leaf(bg);
    let bg_params = bg_only.make_params().unwrap();
    let bg_report = bg_only.fit(&bg_params, &x, &y).run().unwrap();

    // Derived expression: Gaussian area = amplitude * sigma * sqrt(2*pi)
    let area_expr = tie_expr!(
        [g.amplitude(), g.sigma()],
        |v| v[0] * v[1] * S::constant(std::f64::consts::TAU.sqrt())
    );

    // 1. Report diagnostics: HC0..HC3 sandwich covariances, DerivedValue, KaastraGoF, F-test
    {
        runner.run("report_diagnostics_sandwich", scale.pick(15, 50, 120), || {
            let mut sum = 0.0_f64;
            for kind in [
                SandwichKind::Hc0,
                SandwichKind::Hc1,
                SandwichKind::Hc2,
                SandwichKind::Hc3,
            ] {
                let cov = base_report
                    .sandwich_covariance_hc(&x, &y, &Weights::Unweighted, Loss::Linear, kind)
                    .unwrap();
                sum += cov[(0, 0)];
            }
            let dv = base_report.eval_derived(&area_expr).unwrap();
            let kg = pois_report.kaastra_gof(&x).unwrap();
            let ft = base_report.f_test(&bg_report).unwrap();
            sum += dv.stderr + kg.expected_c + ft.f_stat;
            assert!(sum.is_finite());
            sum
        });
    }

    // 2. Profile likelihood: 1D param, 1D derived, and 2D contour grid
    {
        let opts = ProfileOptions::from_report(&base_report, Weights::Unweighted);
        let grid_n = scale.pick(5_usize, 9, 15);
        let cx_best = base_report.value(g.center()).unwrap();
        let sx_best = base_report.value(g.sigma()).unwrap();
        let grid_x: Vec<f64> = (0..grid_n)
            .map(|i| cx_best - 0.3 + 0.6 * (i as f64) / ((grid_n - 1) as f64))
            .collect();
        let grid_y: Vec<f64> = (0..grid_n)
            .map(|i| sx_best - 0.25 + 0.5 * (i as f64) / ((grid_n - 1) as f64))
            .collect();
        runner.run("profile_likelihood_1d_2d_derived", scale.pick(1, 3, 6), || {
            let ci = base_report
                .profile_confidence_interval(g.center(), &x, &y, &opts)
                .unwrap();
            let dci = base_report
                .profile_derived_interval("area", &area_expr, &x, &y, &opts)
                .unwrap();
            let grid = base_report
                .profile_contour_grid(g.center(), g.sigma(), &x, &y, &grid_x, &grid_y, &opts)
                .unwrap();
            let s = (ci.upper - ci.lower) + (dci.upper - dci.lower) + grid.delta_stat[0][0];
            assert!(s.is_finite());
            s
        });
    }

    // 3. Bootstrap across all 5 resampling modes (+ BCa)
    {
        let n_resamples = scale.pick(24_usize, 64, 160);
        let solver = TrustRegionLm::default();
        runner.run("bootstrap_all_modes", scale.pick(1, 3, 6), || {
            let mut sum = 0.0_f64;
            for method in [
                BootstrapMethod::Pairs,
                BootstrapMethod::Residual,
                BootstrapMethod::Wild,
                BootstrapMethod::ParametricNormal,
            ] {
                let mut bcfg = BootstrapConfig::from_report(&base_report);
                bcfg.n_samples = n_resamples;
                bcfg.method = method;
                bcfg.seed = 42;
                let res = base_report
                    .bootstrap(&x, &y, &Weights::Unweighted, &solver, &bcfg)
                    .unwrap();
                let sm = res.summary(g.center()).unwrap();
                sum += sm.std;
            }
            let mut pcfg = BootstrapConfig::from_report(&pois_report);
            pcfg.n_samples = n_resamples;
            pcfg.method = BootstrapMethod::ParametricPoisson;
            pcfg.seed = 42;
            let pres = pois_report
                .bootstrap(
                    &x,
                    &y_pois,
                    &Weights::Unweighted,
                    &PoissonFisher::default(),
                    &pcfg,
                )
                .unwrap();
            sum += pres.summary(g.center()).unwrap().std;
            assert!(sum.is_finite());
            sum
        });
    }

    // 4. Goodman-Weare EnsembleSampler MCMC
    {
        let mcfg = McmcConfig {
            n_walkers: scale.pick(16, 24, 36),
            n_steps: scale.pick(80, 200, 500),
            burn_in: scale.pick(20, 50, 100),
            seed: 42,
            ..McmcConfig::default()
        };
        runner.run("mcmc_ensemble", scale.pick(1, 3, 6), || {
            let chain = EnsembleSampler::new(mcfg)
                .sample_report(&base_report, &x, &y, &Weights::Unweighted)
                .unwrap();
            let sm = chain.summary(g.center()).unwrap();
            let dv = chain.eval_derived(&area_expr).unwrap();
            let s = sm.median + dv.median;
            assert!(s.is_finite());
            s
        });
    }

    // 5. Dynamic NUTS Hamiltonian Monte Carlo
    {
        let ncfg = NutsConfig {
            n_chains: scale.pick(2, 4, 4),
            n_warmup: scale.pick(40, 100, 200),
            n_draws_per_chain: scale.pick(60, 150, 300),
            seed: 42,
            ..NutsConfig::default()
        };
        runner.run("nuts_hmc", scale.pick(1, 2, 4), || {
            let chain = NutsSampler::new(ncfg)
                .sample_report(&base_report, &x, &y, &Weights::Unweighted)
                .unwrap();
            let sm = chain.summary(g.center()).unwrap();
            assert!(sm.median.is_finite());
            sm.median
        });
    }

    // 6. Model selection: compare_models (AIC/AICc/BIC) & cross_validate (K-Fold + LOO)
    {
        let q_model = g + Quadratic::new("q_");
        let mut q_init = q_model.make_params().unwrap();
        q_init.set("g_amplitude", 70.0).unwrap();
        q_init.set("g_center", 19.2).unwrap();
        q_init.set("g_sigma", 3.0).unwrap();
        let q_report = q_model
            .fit(&q_init, &x, &y)
            .solver(TrustRegionLm::default())
            .run()
            .unwrap();

        let n_cv = scale.pick(24_usize, 48, 80);
        let x_cv = &x[..n_cv];
        let y_cv = &y[..n_cv];
        let solver = TrustRegionLm::default();

        runner.run("model_selection_cv", scale.pick(2, 5, 10), || {
            let cmp = compare_models(&[
                ("gauss_lin", &base_report),
                ("gauss_quad", &q_report),
                ("lin_only", &bg_report),
            ])
            .unwrap();
            let kf = cross_validate(
                &model,
                &p_init,
                &x,
                &y,
                &Weights::Unweighted,
                &solver,
                &CvConfig {
                    strategy: CvStrategy::KFold { k: 5, seed: 42 },
                    ..CvConfig::default()
                },
            )
            .unwrap();
            let loo = cross_validate(
                &bg_only,
                &bg_params,
                x_cv,
                y_cv,
                &Weights::Unweighted,
                &solver,
                &CvConfig {
                    strategy: CvStrategy::LeaveOneOut,
                    ..CvConfig::default()
                },
            )
            .unwrap();
            let s = cmp[0].aicc.unwrap_or(0.0) + kf.mean_mse + loo.mean_mse;
            assert!(s.is_finite());
            s
        });
    }

    runner.finish();
}
