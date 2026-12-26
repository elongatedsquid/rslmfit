//! Stress benchmark for Layer 3: all 8 `Objective` variants, robust `Loss`
//! functions, GLS `Weights::Covariance`, all 19 built-in `Solver` backends,
//! `AugmentedLagrangian` & `Sqp` (nonlinear `Constraint`s + `Prior`s), and
//! `FitBuilder::fit_auto_smooth` (`REML`, `GCV`, `AICc`).

#![allow(
    clippy::cargo_common_metadata,
    clippy::multiple_crate_versions,
    clippy::suboptimal_flops
)]

mod common;

use common::{BenchRunner, Rng, make_multi_gaussian_spectrum, parse_args};
use nalgebra::DMatrix;
use rslmfit::models::{BSpline, Constant, Gaussian, Linear, LogisticStep};
use rslmfit::solvers::{
    BasinHopping, BayesOpt, CmaEs, CubicRegularization, DfoLs, DifferentialEvolution, Dogbox,
    DualAnnealing, Lbfgs, LbfgsB, MultiStart, NelderMead, NnlsLasso, PoissonFisher, SparseLm, Sqp,
    Trf, TrustRegionLm, VarPro,
};
use rslmfit::{
    AutoSmoothConfig, AugmentedLagrangian, Constraint, Loss, Model, Objective, Prior,
    SmoothCriterion, Weights, constraint_expr,
};

fn main() {
    let config = parse_args("solvers_and_smoothing");
    let scale = config.scale;
    let mut runner = BenchRunner::new(config);

    let n_pts = scale.pick(160_usize, 512, 1536);
    let n_peaks = scale.pick(4_usize, 6, 10);
    let (model, init_params, x, y) = make_multi_gaussian_spectrum(n_pts, n_peaks, 0.8, 0x5017_0001);

    // 1. TrustRegionLm (standard, geodesic acceleration, Broyden/NL2SOL)
    {
        let lm_std = TrustRegionLm::default();
        let mut lm_geo = TrustRegionLm::default();
        lm_geo.geodesic_acceleration = true;
        let mut lm_broy = TrustRegionLm::default();
        lm_broy.broyden_updates = true;
        runner.run("trust_region_lm_variants", scale.pick(4, 12, 24), || {
            let r1 = model.fit(&init_params, &x, &y).solver(lm_std.clone()).run().unwrap();
            let r2 = model.fit(&init_params, &x, &y).solver(lm_geo.clone()).run().unwrap();
            let r3 = model.fit(&init_params, &x, &y).solver(lm_broy.clone()).run().unwrap();
            assert!(r1.chisq.is_finite() && r2.chisq.is_finite() && r3.chisq.is_finite());
            r1.chisq + r2.chisq + r3.chisq
        });
    }

    // 2. Trf, Dogbox & CubicRegularization (bounded multi-peak spectrum head-to-head)
    {
        runner.run("trf_bounded", scale.pick(5, 15, 30), || {
            let rep = model
                .fit(&init_params, &x, &y)
                .solver(Trf::default())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
        runner.run("dogbox_bounded", scale.pick(5, 15, 30), || {
            let rep = model
                .fit(&init_params, &x, &y)
                .solver(Dogbox::default())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
        runner.run("cubic_regularization", scale.pick(5, 15, 30), || {
            let rep = model
                .fit(&init_params, &x, &y)
                .solver(CubicRegularization::default())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 3. Objectives & Losses: GLS Covariance, Huber/SoftL1/Cauchy/Arctan, StudentT,
    //    NegativeBinomial, Binomial, PoissonCash, PoissonGaussianBg, PoissonWStat, CensoredNormal
    {
        let n_obj = scale.pick(80_usize, 180, 360);
        let (m_obj, p_obj, x_obj, y_obj) = make_multi_gaussian_spectrum(n_obj, 2, 0.5, 0x0B1E_C701);

        // Build tridiagonal positive-definite covariance matrix for GLS
        let mut cov = DMatrix::zeros(n_obj, n_obj);
        for i in 0..n_obj {
            cov[(i, i)] = 1.0;
            if i + 1 < n_obj {
                cov[(i, i + 1)] = 0.2;
                cov[(i + 1, i)] = 0.2;
            }
        }
        let gls_weights = Weights::Covariance(cov);

        // Positive count spectrum for Poisson / NB / PG-stat / W-stat
        let mut rng = Rng::new(0xC00A_7501);
        let y_pos: Vec<f64> = y_obj.iter().map(|&v| rng.poisson(v.max(1.0))).collect();
        let bg_counts: Vec<f64> = (0..n_obj).map(|_| rng.poisson(12.0)).collect();
        let bg_sigma = vec![3.5_f64; n_obj];
        let upper_limit: Vec<bool> = (0..n_obj).map(|i| i % 10 == 0).collect();

        // Binomial model (probabilities in (0, 1))
        let st = LogisticStep::new("st_");
        let step_m = Model::leaf(st.clone());
        let mut step_p = step_m.make_params().unwrap();
        step_p.set(st.step(), 0.85).unwrap().bounds(0.1, 0.99).unwrap();
        step_p.set(st.center(), 50.0).unwrap().bounds(10.0, 90.0).unwrap();
        step_p.set(st.width(), 8.0).unwrap().bounds(0.5, 30.0).unwrap();
        let y_binom: Vec<f64> = step_m
            .eval(&step_p, &x_obj)
            .unwrap()
            .into_iter()
            .map(|v| (v + 0.05).clamp(0.02, 0.98))
            .collect();
        let trials = vec![20.0_f64; n_obj];

        runner.run("objectives_and_losses", scale.pick(2, 6, 12), || {
            let mut sum = 0.0_f64;
            // GLS
            let r_gls = m_obj
                .fit(&p_obj, &x_obj, &y_obj)
                .weights(gls_weights.clone())
                .solver(TrustRegionLm::default())
                .run()
                .unwrap();
            sum += r_gls.chisq;

            // Robust losses
            for loss in [
                Loss::Huber(1.5),
                Loss::SoftL1(1.5),
                Loss::Cauchy(2.0),
                Loss::Arctan(2.0),
            ] {
                let r = m_obj
                    .fit(&p_obj, &x_obj, &y_obj)
                    .loss(loss)
                    .solver(TrustRegionLm::default())
                    .run()
                    .unwrap();
                sum += r.chisq;
            }

            // StudentT, NegativeBinomial, PoissonCash, PG-stat, W-stat, CensoredNormal
            for obj in [
                Objective::StudentT { nu: 4.0 },
                Objective::NegativeBinomial { alpha: 0.1 },
                Objective::PoissonCash,
                Objective::PoissonGaussianBg {
                    bg: bg_counts.clone(),
                    bg_sigma: bg_sigma.clone(),
                },
                Objective::PoissonWStat {
                    bg_counts: bg_counts.clone(),
                    exposure_ratio: 0.5,
                },
                Objective::CensoredNormal {
                    upper_limit: upper_limit.clone(),
                },
            ] {
                let r = m_obj
                    .fit(&p_obj, &x_obj, &y_pos)
                    .objective(obj)
                    .solver(LbfgsB::default())
                    .run()
                    .unwrap();
                sum += r.chisq;
            }

            // Binomial
            let r_bin = step_m
                .fit(&step_p, &x_obj, &y_binom)
                .weights(Weights::Direct(trials.clone()))
                .objective(Objective::Binomial)
                .solver(LbfgsB::default())
                .run()
                .unwrap();
            sum += r_bin.chisq;
            assert!(sum.is_finite());
            sum
        });
    }

    // 4. PoissonFisher on PoissonCash & PoissonWStat
    {
        let mut rng = Rng::new(0xF154_E201);
        let y_counts: Vec<f64> = y.iter().map(|&v| rng.poisson(v.max(1.0))).collect();
        let bg_counts: Vec<f64> = (0..n_pts).map(|_| rng.poisson(15.0)).collect();

        runner.run("poisson_fisher", scale.pick(5, 15, 30), || {
            let r1 = model
                .fit(&init_params, &x, &y_counts)
                .objective(Objective::PoissonCash)
                .solver(PoissonFisher::default())
                .run()
                .unwrap();
            let r2 = model
                .fit(&init_params, &x, &y_counts)
                .objective(Objective::PoissonWStat {
                    bg_counts: bg_counts.clone(),
                    exposure_ratio: 0.25,
                })
                .solver(PoissonFisher::default())
                .run()
                .unwrap();
            assert!(r1.chisq.is_finite() && r2.chisq.is_finite());
            r1.chisq + r2.chisq
        });
    }

    // 5. SparseLm on block-structured multi-peak spectrum
    {
        let n_sp_peaks = scale.pick(12_usize, 24, 40);
        let n_sp_pts = scale.pick(300_usize, 800, 1600);
        let (m_sp, p_sp, x_sp, y_sp) =
            make_multi_gaussian_spectrum(n_sp_pts, n_sp_peaks, 0.5, 0x5A25_E001);

        runner.run("sparse_lm", scale.pick(3, 8, 16), || {
            let rep = m_sp
                .fit(&p_sp, &x_sp, &y_sp)
                .solver(SparseLm::default())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 6. NnlsLasso sparse spectral unmixing (basis dictionary of fixed-center Gaussians)
    {
        let n_basis = scale.pick(20_usize, 40, 80);
        let n_u = scale.pick(160_usize, 400, 800);
        let x_u: Vec<f64> = (0..n_u)
            .map(|i| 100.0 * (i as f64) / ((n_u - 1) as f64))
            .collect();
        let mut dict_model = Model::leaf(Constant::new("bg_"));
        let mut comps = Vec::with_capacity(n_basis);
        for k in 0..n_basis {
            let g = Gaussian::new(format!("d{k}_"));
            dict_model += Model::leaf(g.clone());
            comps.push(g);
        }
        let mut true_p = dict_model.make_params().unwrap();
        true_p.set("bg_c0", 5.0).unwrap().min(0.0).unwrap();
        for (k, g) in comps.iter().enumerate() {
            let center = 5.0 + 90.0 * (k as f64) / (n_basis as f64);
            let amp = if k % 7 == 2 { 60.0 } else { 0.0 };
            true_p.set(g.amplitude(), amp).unwrap().min(0.0).unwrap();
            true_p.fix(g.center(), center).unwrap();
            true_p.fix(g.sigma(), 2.0).unwrap();
        }
        let mut rng = Rng::new(0x1A55_0001);
        let y_u: Vec<f64> = dict_model
            .eval(&true_p, &x_u)
            .unwrap()
            .into_iter()
            .map(|v| (v + rng.normal(0.0, 0.6)).max(0.0))
            .collect();

        let mut init_u = true_p;
        for g in &comps {
            init_u.set(g.amplitude(), 5.0).unwrap().min(0.0).unwrap();
        }
        let solver = NnlsLasso {
            l1_lambda: 0.5,
            ..NnlsLasso::default()
        };

        runner.run("nnls_lasso", scale.pick(5, 15, 30), || {
            let rep = dict_model
                .fit(&init_u, &x_u, &y_u)
                .solver(solver.clone())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 7. VarPro separable nonlinear least squares
    {
        runner.run("varpro", scale.pick(5, 15, 30), || {
            let rep = model
                .fit(&init_params, &x, &y)
                .solver(VarPro::default())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 8. Lbfgs & LbfgsB
    {
        let mut unbounded = init_params.clone();
        let names: Vec<String> = unbounded.iter().map(|(k, _)| k.to_owned()).collect();
        for name in names {
            if let Ok(param) = unbounded.get_mut(&name) {
                param.min = f64::NEG_INFINITY;
                param.max = f64::INFINITY;
            }
        }
        runner.run("lbfgs_and_lbfgsb", scale.pick(4, 12, 24), || {
            let r1 = model
                .fit(&unbounded, &x, &y)
                .solver(Lbfgs::default())
                .run()
                .unwrap();
            let r2 = model
                .fit(&init_params, &x, &y)
                .solver(LbfgsB::default())
                .run()
                .unwrap();
            assert!(r1.chisq.is_finite() && r2.chisq.is_finite());
            r1.chisq + r2.chisq
        });
    }

    // 9. Derivative-free & global meta-solvers: NelderMead, DfoLs, DifferentialEvolution,
    //    CmaEs, DualAnnealing, BayesOpt, MultiStart, BasinHopping
    {
        let (m_small, p_small, x_small, y_small) =
            make_multi_gaussian_spectrum(scale.pick(60, 120, 240), 2, 0.5, 0x610B_A101);

        let nm = NelderMead {
            max_iter: scale.pick(200, 500, 1000),
            ..NelderMead::default()
        };
        let dfo = DfoLs::default().with_max_evals(scale.pick(200, 500, 800));
        let de = DifferentialEvolution {
            max_generations: scale.pick(20, 50, 100),
            seed: 42,
            ..DifferentialEvolution::default()
        };
        let cma = CmaEs::default()
            .with_max_generations(scale.pick(20, 40, 80))
            .with_seed(42);
        let da = DualAnnealing::default()
            .with_max_iter(scale.pick(20, 40, 80))
            .with_seed(42);
        let bo = BayesOpt::default()
            .with_n_initial(scale.pick(8, 12, 16))
            .with_n_iter(scale.pick(12, 20, 30))
            .with_seed(42);
        let ms = MultiStart::new(TrustRegionLm::default(), scale.pick(4, 8, 16));
        let bh = BasinHopping::new(TrustRegionLm::default(), scale.pick(4, 8, 16));

        runner.run("derivative_free_and_global", scale.pick(2, 5, 10), || {
            let r1 = m_small.fit(&p_small, &x_small, &y_small).solver(nm.clone()).run().unwrap();
            let r2 = m_small.fit(&p_small, &x_small, &y_small).solver(de.clone()).run().unwrap();
            let r3 = m_small.fit(&p_small, &x_small, &y_small).solver(ms.clone()).run().unwrap();
            let r4 = m_small.fit(&p_small, &x_small, &y_small).solver(bh.clone()).run().unwrap();
            let total = r1.chisq + r2.chisq + r3.chisq + r4.chisq;
            assert!(total.is_finite());
            total
        });

        runner.run("v06_dfo_and_global_solvers", scale.pick(2, 5, 10), || {
            let r1 = m_small.fit(&p_small, &x_small, &y_small).solver(dfo.clone()).run().unwrap();
            let r2 = m_small.fit(&p_small, &x_small, &y_small).solver(cma.clone()).run().unwrap();
            let r3 = m_small.fit(&p_small, &x_small, &y_small).solver(da.clone()).run().unwrap();
            let r4 = m_small.fit(&p_small, &x_small, &y_small).solver(bo.clone()).run().unwrap();
            let total = r1.chisq + r2.chisq + r3.chisq + r4.chisq;
            assert!(total.is_finite());
            total
        });
    }

    // 10. AugmentedLagrangian & Sqp with nonlinear Constraint + MAP Prior
    {
        let g1 = Gaussian::new("a_");
        let g2 = Gaussian::new("b_");
        let bg = Linear::new("bg_");
        let m_con = g1.clone() + g2.clone() + bg;
        let x_c: Vec<f64> = (0..scale.pick(80, 200, 500))
            .map(|i| (i as f64) * 0.5)
            .collect();
        let mut p_c = m_con.make_params().unwrap();
        p_c.set(g1.amplitude(), 90.0).unwrap().min(0.0).unwrap();
        p_c.set(g1.center(), 15.0).unwrap().bounds(5.0, 35.0).unwrap();
        p_c.set(g1.sigma(), 2.0).unwrap().bounds(0.3, 8.0).unwrap();
        p_c.set(g2.amplitude(), 60.0).unwrap().min(0.0).unwrap();
        p_c.set(g2.center(), 25.0).unwrap().bounds(5.0, 35.0).unwrap();
        p_c.set(g2.sigma(), 2.2).unwrap().bounds(0.3, 8.0).unwrap();
        let y_c = m_con.eval(&p_c, &x_c).unwrap();

        p_c.set(g1.center(), 13.5).unwrap();
        p_c.set(g2.center(), 27.0).unwrap();
        let sigma_prior = Prior::gaussian(g1.sigma(), 2.0, 0.5);

        // Inequality constraint: center_b - center_a >= 8.0  =>  8.0 - (center_b - center_a) <= 0
        let sep_constraint: Constraint =
            constraint_expr!(leq [g1.center(), g2.center()], |v| S::constant(8.0) - (v[1] - v[0]));
        let aug_lag = AugmentedLagrangian::new(Lbfgs::default(), vec![sep_constraint.clone()]);
        let sqp = Sqp::new().add_constraint(sep_constraint);

        runner.run("augmented_lagrangian", scale.pick(4, 12, 24), || {
            let rep = m_con
                .fit(&p_c, &x_c, &y_c)
                .prior(sigma_prior.clone())
                .solver(aug_lag.clone())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });

        runner.run("sqp_constrained", scale.pick(4, 12, 24), || {
            let rep = m_con
                .fit(&p_c, &x_c, &y_c)
                .prior(sigma_prior.clone())
                .solver(sqp.clone())
                .run()
                .unwrap();
            assert!(rep.chisq.is_finite());
            rep.chisq
        });
    }

    // 11. Automatic smoothing: fit_auto_smooth (REML, GCV, AICc) on penalized BSpline
    {
        let n_sm = scale.pick(120_usize, 300, 600);
        let x_sm: Vec<f64> = (0..n_sm)
            .map(|i| 10.0 * (i as f64) / ((n_sm - 1) as f64))
            .collect();
        let mut rng = Rng::new(0x5A00_7401);
        let y_sm: Vec<f64> = x_sm
            .iter()
            .map(|&xi| (0.8 * xi).sin() + 0.4 * (1.7 * xi).cos() + rng.normal(0.0, 0.15))
            .collect();

        let bs = BSpline::uniform("bs_", 0.0, 10.0, 24, 3).unwrap();
        let m_sm = Model::leaf(bs.clone());
        let p_sm = m_sm.make_params().unwrap();
        let smooth_prior = Prior::smoothness_l2(bs.coeffs().to_vec(), 2, 1.0);

        runner.run("auto_smoothing_reml_gcv_aicc", scale.pick(2, 6, 12), || {
            let r_reml = m_sm
                .fit(&p_sm, &x_sm, &y_sm)
                .prior(smooth_prior.clone())
                .fit_auto_smooth(&AutoSmoothConfig {
                    criterion: SmoothCriterion::RemlFellnerSchall,
                    ..AutoSmoothConfig::default()
                })
                .unwrap();
            let r_gcv = m_sm
                .fit(&p_sm, &x_sm, &y_sm)
                .prior(smooth_prior.clone())
                .fit_auto_smooth(&AutoSmoothConfig {
                    criterion: SmoothCriterion::Gcv,
                    ..AutoSmoothConfig::default()
                })
                .unwrap();
            let r_aicc = m_sm
                .fit(&p_sm, &x_sm, &y_sm)
                .prior(smooth_prior.clone())
                .fit_auto_smooth(&AutoSmoothConfig {
                    criterion: SmoothCriterion::Aicc,
                    ..AutoSmoothConfig::default()
                })
                .unwrap();
            let total = r_reml.report.chisq + r_gcv.report.chisq + r_aicc.report.chisq;
            assert!(total.is_finite());
            total
        });
    }

    runner.finish();
}
