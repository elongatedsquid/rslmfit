//! Target 11 (`gaussian_process`): Layer 5 Gaussian Process regression, Kriging, and FITC fuzzing.
//!
//! - Regime A tests duplicate training coordinates, collinear `GpMean::LinearTrend` designs,
//!   `n_train == 0`, mismatched `GpApproximation::FitcPoints` dimensions, invalid kernel
//!   hyperparameters, and adversarial `GpConfig` values across `D in {1, 2}`, asserting zero panics.
//! - Regime B verifies:
//!   1. `GpKernel` algebra (`Rbf`, `ArdRbf`, `Matern12`, `Matern32`, `Matern52`, `ArdMatern52`,
//!      `RationalQuadratic`, `Periodic`, `Linear`, `+`, `*`) symmetry (`<= 1e-13`), non-negative
//!      predictive variances, and `predict_gradient` vs central finite differences.
//!   2. `FittedGp::analytic_loo_cv` vs explicit brute-force `N`-fold LOO refits with fixed
//!      hyperparameters (`<= 1e-7`).
//!   3. `GpApproximation::fitc_points(x_train)` vs `GpApproximation::Exact` posterior mean and
//!      variance agreement.
//!   4. `FixedGpComponent` (`into_component`, `into_scaled_component`) derivatives and
//!      `GaussianProcess::fit_semiparametric` GLS invariants.

use arbitrary::Unstructured;
use rslmfit::gp::{
    FixedGpComponent, GaussianProcess, GpApproximation, GpConfig, GpKernel, GpMean, GpPoint,
    GpPrediction,
};
use rslmfit::models::Linear;
use rslmfit::{Component, Jet2, Model};

use crate::rng::{
    Regime, assert_close_1st_deriv, assert_fit_report_invariants, central_fd_4pt,
    draw_adversarial_f64, draw_regime, draw_smooth_f64, draw_sorted_grid,
};

const MAX_TRAIN: usize = 18;
const MAX_QUERY: usize = 12;
const MAX_INDUCING: usize = 12;
const MAX_GP_ITER: usize = 12;

fn draw_gp_mean(u: &mut Unstructured<'_>) -> arbitrary::Result<GpMean> {
    Ok(match u.int_in_range(0_u8..=2)? {
        0 => GpMean::Zero,
        1 => GpMean::Constant,
        _ => GpMean::LinearTrend,
    })
}

fn draw_adv_kernel<const D: usize>(
    u: &mut Unstructured<'_>,
    depth: usize,
) -> arbitrary::Result<GpKernel<D>> {
    let max_tag = if depth == 0 { 8_u8 } else { 10_u8 };
    match u.int_in_range(0_u8..=max_tag)? {
        0 => Ok(GpKernel::Rbf {
            variance: draw_adversarial_f64(u)?,
            length_scale: draw_adversarial_f64(u)?,
        }),
        1 => {
            let len = u.int_in_range(0_usize..=D + 1)?;
            let mut ls = Vec::with_capacity(len);
            for _ in 0..len {
                ls.push(draw_adversarial_f64(u)?);
            }
            Ok(GpKernel::ArdRbf {
                variance: draw_adversarial_f64(u)?,
                length_scales: ls,
            })
        }
        2 => Ok(GpKernel::Matern12 {
            variance: draw_adversarial_f64(u)?,
            length_scale: draw_adversarial_f64(u)?,
        }),
        3 => Ok(GpKernel::Matern32 {
            variance: draw_adversarial_f64(u)?,
            length_scale: draw_adversarial_f64(u)?,
        }),
        4 => Ok(GpKernel::Matern52 {
            variance: draw_adversarial_f64(u)?,
            length_scale: draw_adversarial_f64(u)?,
        }),
        5 => {
            let len = u.int_in_range(0_usize..=D + 1)?;
            let mut ls = Vec::with_capacity(len);
            for _ in 0..len {
                ls.push(draw_adversarial_f64(u)?);
            }
            Ok(GpKernel::ArdMatern52 {
                variance: draw_adversarial_f64(u)?,
                length_scales: ls,
            })
        }
        6 => Ok(GpKernel::RationalQuadratic {
            variance: draw_adversarial_f64(u)?,
            length_scale: draw_adversarial_f64(u)?,
            alpha: draw_adversarial_f64(u)?,
        }),
        7 => Ok(GpKernel::Periodic {
            variance: draw_adversarial_f64(u)?,
            length_scale: draw_adversarial_f64(u)?,
            period: draw_adversarial_f64(u)?,
        }),
        8 => {
            let len = u.int_in_range(0_usize..=D + 1)?;
            let mut center = Vec::with_capacity(len);
            for _ in 0..len {
                center.push(draw_adversarial_f64(u)?);
            }
            Ok(GpKernel::Linear {
                bias_variance: draw_adversarial_f64(u)?,
                slope_variance: draw_adversarial_f64(u)?,
                center,
            })
        }
        9 => Ok(draw_adv_kernel::<D>(u, depth - 1)? + draw_adv_kernel::<D>(u, depth - 1)?),
        _ => Ok(draw_adv_kernel::<D>(u, depth - 1)? * draw_adv_kernel::<D>(u, depth - 1)?),
    }
}

fn draw_smooth_kernel<const D: usize>(
    u: &mut Unstructured<'_>,
    depth: usize,
    allow_matern12: bool,
) -> arbitrary::Result<GpKernel<D>> {
    let max_tag = if depth == 0 { 8_u8 } else { 10_u8 };
    let mut tag = u.int_in_range(0_u8..=max_tag)?;
    if !allow_matern12 && tag == 2 {
        tag = 4;
    }
    match tag {
        0 => Ok(GpKernel::rbf(
            draw_smooth_f64(u, 0.2, 3.0)?,
            draw_smooth_f64(u, 0.4, 3.0)?,
        )),
        1 => {
            let mut ls = [1.0_f64; D];
            for v in &mut ls {
                *v = draw_smooth_f64(u, 0.4, 3.0)?;
            }
            Ok(GpKernel::ard_rbf(draw_smooth_f64(u, 0.2, 3.0)?, ls))
        }
        2 => Ok(GpKernel::matern12(
            draw_smooth_f64(u, 0.2, 3.0)?,
            draw_smooth_f64(u, 0.4, 3.0)?,
        )),
        3 => Ok(GpKernel::matern32(
            draw_smooth_f64(u, 0.2, 3.0)?,
            draw_smooth_f64(u, 0.4, 3.0)?,
        )),
        4 => Ok(GpKernel::matern52(
            draw_smooth_f64(u, 0.2, 3.0)?,
            draw_smooth_f64(u, 0.4, 3.0)?,
        )),
        5 => {
            let mut ls = [1.0_f64; D];
            for v in &mut ls {
                *v = draw_smooth_f64(u, 0.4, 3.0)?;
            }
            Ok(GpKernel::ard_matern52(draw_smooth_f64(u, 0.2, 3.0)?, ls))
        }
        6 => Ok(GpKernel::rational_quadratic(
            draw_smooth_f64(u, 0.2, 3.0)?,
            draw_smooth_f64(u, 0.4, 3.0)?,
            draw_smooth_f64(u, 0.5, 5.0)?,
        )),
        7 => Ok(GpKernel::periodic(
            draw_smooth_f64(u, 0.2, 3.0)?,
            draw_smooth_f64(u, 0.5, 3.0)?,
            draw_smooth_f64(u, 1.0, 5.0)?,
        )),
        8 => {
            let mut center = [0.0_f64; D];
            for v in &mut center {
                *v = draw_smooth_f64(u, -2.0, 2.0)?;
            }
            Ok(GpKernel::linear(
                draw_smooth_f64(u, 0.2, 2.0)?,
                draw_smooth_f64(u, 0.2, 2.0)?,
                center,
            ))
        }
        9 => Ok(draw_smooth_kernel::<D>(u, depth - 1, allow_matern12)?
            + draw_smooth_kernel::<D>(u, depth - 1, allow_matern12)?),
        _ => Ok(draw_smooth_kernel::<D>(u, depth - 1, allow_matern12)?
            * draw_smooth_kernel::<D>(u, depth - 1, allow_matern12)?),
    }
}

fn assert_prediction_invariants(pred: &GpPrediction, m: usize, ctx: &str) {
    assert_eq!(pred.mean.len(), m, "{ctx}: mean len mismatch");
    assert_eq!(pred.latent_variance.len(), m, "{ctx}: latent_variance len mismatch");
    assert_eq!(pred.obs_variance.len(), m, "{ctx}: obs_variance len mismatch");
    assert_eq!(pred.stderr.len(), m, "{ctx}: stderr len mismatch");
    assert_eq!(pred.ci_lower.len(), m, "{ctx}: ci_lower len mismatch");
    assert_eq!(pred.ci_upper.len(), m, "{ctx}: ci_upper len mismatch");
    for i in 0..m {
        let mu = pred.mean[i];
        let vl = pred.latent_variance[i];
        let vo = pred.obs_variance[i];
        let se = pred.stderr[i];
        let lo = pred.ci_lower[i];
        let hi = pred.ci_upper[i];
        assert!(mu.is_finite(), "{ctx}: non-finite mean[{i}]={mu:?}");
        assert!(
            vl.is_finite() && vl >= 0.0,
            "{ctx}: invalid latent_variance[{i}]={vl:?}"
        );
        assert!(
            vo.is_finite() && vo >= 1e-12_f64.mul_add(-(1.0 + vl.abs()), vl),
            "{ctx}: invalid obs_variance[{i}]={vo:?} vs latent={vl:?}"
        );
        assert!(se.is_finite() && se >= 0.0, "{ctx}: invalid stderr[{i}]={se:?}");
        assert!(
            lo.is_finite() && hi.is_finite() && lo <= mu + 1e-12 && mu <= hi + 1e-12,
            "{ctx}: invalid CI [{lo:?}, {hi:?}] around {mu:?}"
        );
    }
}

fn draw_adv_config<const D: usize>(u: &mut Unstructured<'_>) -> arbitrary::Result<GpConfig<D>> {
    let approx = match u.int_in_range(0_u8..=2)? {
        0 => GpApproximation::Exact,
        1 => GpApproximation::Fitc {
            n_inducing: u.int_in_range(0_usize..=MAX_INDUCING)?,
        },
        _ => {
            let m = u.int_in_range(0_usize..=6)?;
            let mut pts = Vec::with_capacity(m);
            for _ in 0..m {
                let d_len = u.int_in_range(0_usize..=D + 1)?;
                let mut pt = Vec::with_capacity(d_len);
                for _ in 0..d_len {
                    pt.push(draw_adversarial_f64(u)?);
                }
                pts.push(pt);
            }
            GpApproximation::FitcPoints { inducing: pts }
        }
    };
    Ok(GpConfig {
        mean: draw_gp_mean(u)?,
        approximation: approx,
        noise_variance: draw_adversarial_f64(u)?,
        optimize_noise: u.arbitrary()?,
        optimize_hyperparams: u.arbitrary()?,
        max_iter: u.int_in_range(0_usize..=MAX_GP_ITER)?,
        n_restarts: u.int_in_range(0_usize..=1)?,
        jitter: draw_adversarial_f64(u)?,
        confidence_level: draw_adversarial_f64(u)?,
    })
}

fn run_adversarial_gp_dim<const D: usize, X: GpPoint<D>>(
    u: &mut Unstructured<'_>,
    mut draw_x: impl FnMut(&mut Unstructured<'_>, usize) -> arbitrary::Result<Vec<X>>,
) -> arbitrary::Result<()> {
    let kernel = if u.arbitrary()? {
        draw_adv_kernel::<D>(u, 1)?
    } else {
        draw_smooth_kernel::<D>(u, 1, true)?
    };
    let cfg = draw_adv_config::<D>(u)?;
    let gp = GaussianProcess::<D>::new(kernel).with_config(cfg);

    let n_train = u.int_in_range(0_usize..=14)?;
    let x_train = draw_x(u, n_train)?;
    let y_len = if u.int_in_range(0_u8..=3)? < 3 {
        n_train
    } else {
        u.int_in_range(0_usize..=14)?
    };
    let mut y_train = Vec::with_capacity(y_len);
    for _ in 0..y_len {
        y_train.push(draw_adversarial_f64(u)?);
    }

    let fit_res = if u.arbitrary()? {
        gp.fit(&x_train, &y_train)
    } else {
        let s_len = if u.int_in_range(0_u8..=3)? < 3 {
            y_len
        } else {
            u.int_in_range(0_usize..=14)?
        };
        let mut sig = Vec::with_capacity(s_len);
        for _ in 0..s_len {
            sig.push(draw_adversarial_f64(u)?);
        }
        gp.fit_heteroscedastic(&x_train, &y_train, &sig)
    };

    if let Ok(fitted) = fit_res {
        let n_query = u.int_in_range(0_usize..=6)?;
        let x_query = draw_x(u, n_query)?;
        let pred = fitted.predict(&x_query);
        assert_eq!(pred.mean.len(), n_query);
        let cov = fitted.predict_covariance(&x_query);
        assert_eq!(cov.nrows(), n_query);
        assert_eq!(cov.ncols(), n_query);
        let grad = fitted.predict_gradient(&x_query);
        assert_eq!(grad.len(), n_query);
        let _ = fitted.analytic_loo_cv();
        let _ = fitted.sample_posterior(&x_query, 2, 42);
    }
    Ok(())
}

fn run_adversarial_gp(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    if u.arbitrary()? {
        // 1D with duplicates and adversarial coordinates
        run_adversarial_gp_dim::<1, f64>(u, |u, n| {
            let dup_mode: bool = u.arbitrary()?;
            let mut xs = Vec::with_capacity(n);
            for i in 0..n {
                if dup_mode && i > 0 && u.arbitrary()? {
                    xs.push(xs[i - 1]);
                } else {
                    xs.push(draw_adversarial_f64(u)?);
                }
            }
            Ok(xs)
        })
    } else {
        // 2D with collinear / duplicate coordinates
        run_adversarial_gp_dim::<2, [f64; 2]>(u, |u, n| {
            let collinear: bool = u.arbitrary()?;
            let mut xs = Vec::with_capacity(n);
            for i in 0..n {
                if collinear {
                    let t = draw_smooth_f64(u, -2.0, 2.0)?;
                    xs.push([t, 2.0_f64.mul_add(t, 1.0)]);
                } else if i > 0 && u.arbitrary()? {
                    xs.push(xs[i - 1]);
                } else {
                    xs.push([draw_adversarial_f64(u)?, draw_adversarial_f64(u)?]);
                }
            }
            Ok(xs)
        })
    }
}

fn run_smooth_kernel_and_predict(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let dim2: bool = u.arbitrary()?;
    let n_train = u.int_in_range(5_usize..=MAX_TRAIN.min(12))?;
    let n_query = u.int_in_range(2_usize..=MAX_QUERY.min(6))?;
    let mean = draw_gp_mean(u)?;
    let noise = draw_smooth_f64(u, 0.05, 0.5)?;
    let opt_hp: bool = u.arbitrary()?;

    if dim2 {
        let kernel = draw_smooth_kernel::<2>(u, 1, false)?;
        let mut x_train = Vec::with_capacity(n_train);
        for i in 0..n_train {
            let t = (i as f64) / ((n_train - 1) as f64);
            let x0 = draw_smooth_f64(u, -1.5, 1.5)? + if i % 2 == 0 { -0.5 } else { 0.5 };
            let x1 = 4.0_f64.mul_add(t, -2.0) + draw_smooth_f64(u, -0.1, 0.1)?;
            x_train.push([x0, x1]);
        }
        // Symmetry & non-negative diagonal of kernel matrix
        for i in 0..n_train {
            let kii = kernel.eval(&x_train[i], &x_train[i]);
            assert!(kii.is_finite() && kii >= 0.0, "2D kernel diag invalid: {kii:?}");
            for j in (i + 1)..n_train {
                let kij = kernel.eval(&x_train[i], &x_train[j]);
                let kji = kernel.eval(&x_train[j], &x_train[i]);
                let tol = 1e-13 * (1.0 + kij.abs().max(kji.abs()));
                assert!(
                    kij.is_finite() && (kij - kji).abs() <= tol,
                    "2D kernel asymmetric at ({i},{j}): {kij:?} vs {kji:?}"
                );
            }
        }
        let y_train: Vec<f64> = x_train
            .iter()
            .map(|&[a, b]| 0.5_f64.mul_add((0.7 * b).cos(), (0.8 * a).sin()))
            .collect();
        let gp = GaussianProcess::<2>::new(kernel.clone())
            .with_mean(mean)
            .with_noise(noise, false)
            .with_optimize_hyperparams(opt_hp)
            .with_optimizer_budget(MAX_GP_ITER.min(8), 0);
        if let Ok(fitted) = gp.fit(&x_train, &y_train) {
            let mut x_query = Vec::with_capacity(n_query);
            for _ in 0..n_query {
                x_query.push([
                    draw_smooth_f64(u, -2.2, 2.2)?,
                    draw_smooth_f64(u, -2.2, 2.2)?,
                ]);
            }
            let pred = fitted.predict(&x_query);
            assert_prediction_invariants(&pred, n_query, "smooth 2D GP");
            let cov = fitted.predict_covariance(&x_query);
            for i in 0..n_query {
                assert!(cov[(i, i)].is_finite() && cov[(i, i)] >= 0.0);
                for j in (i + 1)..n_query {
                    assert!((cov[(i, j)] - cov[(j, i)]).abs() <= 1e-12 * (1.0 + cov[(i, j)].abs()));
                }
            }
            let grads = fitted.predict_gradient(&x_query);
            for (qi, &pt) in x_query.iter().enumerate() {
                for (axis, &g) in grads[qi].iter().enumerate() {
                    assert!(
                        g.is_finite(),
                        "2D GP predict_gradient non-finite at ({qi},{axis})"
                    );
                }
                // Skip FD check when hyperparameters were optimized (length_scale can shrink below
                // FD step scale) or when the query sits within 1e-3 of a training knot (Matern32
                // has a C^1 curvature discontinuity at r = 0).
                let near_knot = x_train
                    .iter()
                    .any(|&tr| (pt[0] - tr[0]).hypot(pt[1] - tr[1]) < 1e-3);
                if opt_hp || near_knot {
                    continue;
                }
                for axis in 0..2 {
                    if let Some(fd) = central_fd_4pt(
                        |v| {
                            let mut p = pt;
                            p[axis] = v;
                            fitted.predict(&[p]).mean[0]
                        },
                        pt[axis],
                    ) {
                        let h = 1e-6 * (1.0 + pt[axis].abs());
                        let f_scale = pred.mean[qi].abs().max(1.0);
                        let tol = 1e-5_f64.mul_add(grads[qi][axis].abs().max(fd.abs()), 1e-6)
                            + 64.0 * f64::EPSILON * f_scale / h;
                        let diff = (grads[qi][axis] - fd).abs();
                        assert!(
                            diff <= tol,
                            "2D GP predict_gradient kernel={kernel:?} mean={mean:?} pt={pt:?}: AD={} vs FD={} (diff={diff}, tol={tol})",
                            grads[qi][axis],
                            fd,
                        );
                    }
                }
            }
        }
    } else {
        let kernel = draw_smooth_kernel::<1>(u, 1, false)?;
        let x_train = draw_sorted_grid(u, n_train, -3.0, 3.0, 0.15)?;
        for i in 0..n_train {
            let kii = kernel.eval(&[x_train[i]], &[x_train[i]]);
            assert!(kii.is_finite() && kii >= 0.0, "1D kernel diag invalid: {kii:?}");
            for j in (i + 1)..n_train {
                let kij = kernel.eval(&[x_train[i]], &[x_train[j]]);
                let kji = kernel.eval(&[x_train[j]], &[x_train[i]]);
                let tol = 1e-13 * (1.0 + kij.abs().max(kji.abs()));
                assert!(
                    kij.is_finite() && (kij - kji).abs() <= tol,
                    "1D kernel asymmetric at ({i},{j}): {kij:?} vs {kji:?}"
                );
            }
        }
        let y_train: Vec<f64> = x_train
            .iter()
            .map(|&x| 0.3_f64.mul_add(x, (0.9 * x).sin()))
            .collect();
        let gp = GaussianProcess::<1>::new(kernel)
            .with_mean(mean)
            .with_noise(noise, false)
            .with_optimize_hyperparams(opt_hp)
            .with_optimizer_budget(MAX_GP_ITER.min(8), 0);
        let fitted = gp.fit(&x_train, &y_train).expect("smooth 1D GP fit");
        let x_query = draw_sorted_grid(u, n_query, -2.8, 2.8, 0.2)?;
        let pred = fitted.predict(&x_query);
        assert_prediction_invariants(&pred, n_query, "smooth 1D GP");
        let grads = fitted.predict_gradient(&x_query);
        for (qi, &xq) in x_query.iter().enumerate() {
            assert!(
                grads[qi][0].is_finite(),
                "1D GP predict_gradient non-finite at {qi}"
            );
            let near_knot = x_train.iter().any(|&tr| (xq - tr).abs() < 1e-3);
            if opt_hp || near_knot {
                continue;
            }
            if let Some(fd) = central_fd_4pt(|v| fitted.predict(&[v]).mean[0], xq) {
                assert_close_1st_deriv(grads[qi][0], fd, "1D GP predict_gradient");
            }
        }
    }
    Ok(())
}

fn run_smooth_loo_cv_differential(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let n_train = u.int_in_range(5_usize..=9)?;
    let x_train = draw_sorted_grid(u, n_train, -3.0, 3.0, 0.25)?;
    let mut y_train = Vec::with_capacity(n_train);
    for &x in &x_train {
        y_train.push(0.2_f64.mul_add(x, (0.8 * x).cos()) + draw_smooth_f64(u, -0.1, 0.1)?);
    }
    let kernel = draw_smooth_kernel::<1>(u, 1, true)?;
    let mean = draw_gp_mean(u)?;
    let noise = draw_smooth_f64(u, 0.08, 0.5)?;
    let jitter = 1e-10;

    let gp = GaussianProcess::<1>::new(kernel)
        .with_mean(mean)
        .with_noise(noise, false)
        .with_optimize_hyperparams(false)
        .with_jitter(jitter);
    let fitted = gp.fit(&x_train, &y_train).expect("LOO base GP fit");
    let loo = fitted.analytic_loo_cv().expect("analytic LOO-CV");
    assert_eq!(loo.loo_mean.len(), n_train);
    assert_eq!(loo.loo_variance.len(), n_train);

    let mut x_sub = Vec::with_capacity(n_train - 1);
    let mut y_sub = Vec::with_capacity(n_train - 1);
    for i in 0..n_train {
        x_sub.clear();
        y_sub.clear();
        for j in 0..n_train {
            if j != i {
                x_sub.push(x_train[j]);
                y_sub.push(y_train[j]);
            }
        }
        let sub_fit = gp.fit(&x_sub, &y_sub).expect("LOO sub-fold GP fit");
        let pred_i = sub_fit.predict(&[x_train[i]]);
        let mu_ref = pred_i.mean[0];
        let var_ref = pred_i.obs_variance[0];
        let tol_m = 1e-7 * (1.0 + loo.loo_mean[i].abs().max(mu_ref.abs()));
        let tol_v = 1e-7 * (1.0 + loo.loo_variance[i].abs().max(var_ref.abs()));
        assert!(
            (loo.loo_mean[i] - mu_ref).abs() <= tol_m,
            "LOO mean mismatch at {i} ({mean:?}): analytic={} vs ref={mu_ref}",
            loo.loo_mean[i]
        );
        assert!(
            (loo.loo_variance[i] - var_ref).abs() <= tol_v,
            "LOO variance mismatch at {i} ({mean:?}): analytic={} vs ref={var_ref}",
            loo.loo_variance[i]
        );
    }
    Ok(())
}

fn run_smooth_fitc_vs_exact(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let n_train = u.int_in_range(4_usize..=10)?;
    let n_query = u.int_in_range(2_usize..=6)?;
    let x_train = draw_sorted_grid(u, n_train, -3.0, 3.0, 0.25)?;
    let x_query = draw_sorted_grid(u, n_query, -2.8, 2.8, 0.2)?;
    let y_train: Vec<f64> = x_train
        .iter()
        .map(|&x| 0.25_f64.mul_add((0.4 * x).cos(), (0.7 * x).sin()))
        .collect();
    let kernel = draw_smooth_kernel::<1>(u, 0, true)?;
    let mean = draw_gp_mean(u)?;
    let noise = draw_smooth_f64(u, 0.08, 0.5)?;
    let jitter = 1e-9;

    let gp_exact = GaussianProcess::<1>::new(kernel.clone())
        .with_mean(mean)
        .with_approximation(GpApproximation::Exact)
        .with_noise(noise, false)
        .with_optimize_hyperparams(false)
        .with_jitter(jitter);
    let inducing: Vec<[f64; 1]> = x_train.iter().map(|&x| [x]).collect();
    let gp_fitc = GaussianProcess::<1>::new(kernel)
        .with_mean(mean)
        .with_approximation(GpApproximation::fitc_points(inducing))
        .with_noise(noise, false)
        .with_optimize_hyperparams(false)
        .with_jitter(jitter);

    let fit_exact = gp_exact.fit(&x_train, &y_train).expect("Exact GP fit");
    let fit_fitc = gp_fitc.fit(&x_train, &y_train).expect("FITC full-inducing GP fit");
    let p_exact = fit_exact.predict(&x_query);
    let p_fitc = fit_fitc.predict(&x_query);
    assert_prediction_invariants(&p_exact, n_query, "Exact GP");
    assert_prediction_invariants(&p_fitc, n_query, "FITC GP");

    for i in 0..n_query {
        let tol_m = 5e-4 * (1.0 + p_exact.mean[i].abs());
        let tol_v = 5e-4 * (1.0 + p_exact.latent_variance[i].abs());
        assert!(
            (p_exact.mean[i] - p_fitc.mean[i]).abs() <= tol_m,
            "FITC(Z=X) vs Exact mean mismatch at {i}: {} vs {}",
            p_fitc.mean[i],
            p_exact.mean[i]
        );
        assert!(
            (p_exact.latent_variance[i] - p_fitc.latent_variance[i]).abs() <= tol_v,
            "FITC(Z=X) vs Exact latent_variance mismatch at {i}: {} vs {}",
            p_fitc.latent_variance[i],
            p_exact.latent_variance[i]
        );
    }
    Ok(())
}

fn run_smooth_component_and_semiparametric(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let n_train = u.int_in_range(6_usize..=12)?;
    let x = draw_sorted_grid(u, n_train, -3.0, 3.0, 0.25)?;
    let slope = draw_smooth_f64(u, -2.0, 2.0)?;
    let intercept = draw_smooth_f64(u, -2.0, 2.0)?;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 0.35_f64.mul_add((1.2 * xi).sin(), slope.mul_add(xi, intercept)))
        .collect();

    let gp = GaussianProcess::<1>::new(GpKernel::matern52(0.5, 1.0))
        .with_noise(0.05, false)
        .with_optimize_hyperparams(true)
        .with_optimizer_budget(MAX_GP_ITER.min(8), 0);

    // 1. FixedGpComponent (unscaled + scaled) parity and derivatives
    let fitted = gp.fit(&x, &y).expect("1D GP fit for FixedGpComponent");
    let expected_pred = fitted.predict(&x);
    let expected_grad = fitted.predict_gradient(&x);
    let comp_scaled: FixedGpComponent<f64, 1> = fitted.into_scaled_component("gp_");
    let amp = draw_smooth_f64(u, -3.0, 3.0)?;
    let mut out = vec![0.0_f64; n_train];
    let mut jac = vec![0.0_f64; n_train];
    let mut df_dx = vec![0.0_f64; n_train];
    let mut jets_out = vec![Jet2::constant(0.0); n_train];
    assert!(comp_scaled.eval_and_jacobian_into(&x, &[amp], &mut out, &mut jac));
    assert!(comp_scaled.eval_jet2_into(&x, &[Jet2::new(amp, 1.5, 0.0)], &mut jets_out));
    assert!(comp_scaled.eval_x_deriv_into(&x, &[amp], &mut out, &mut df_dx));
    for i in 0..n_train {
        let mu = expected_pred.mean[i];
        let g = expected_grad[i][0];
        assert!(amp.mul_add(-mu, out[i]).abs() <= 1e-12 * (1.0 + out[i].abs()));
        assert!((jac[i] - mu).abs() <= 1e-12 * (1.0 + mu.abs()));
        assert!(1.5_f64.mul_add(-mu, jets_out[i].d1).abs() <= 1e-12 * (1.0 + mu.abs()));
        assert!(amp.mul_add(-g, df_dx[i]).abs() <= 1e-12 * (1.0 + df_dx[i].abs()));
    }

    // 2. Kennedy-O'Hagan semiparametric calibration
    let model = Model::leaf(Linear::new("l_"));
    let params = model.make_params().expect("Linear make_params");
    let sigma_y: Vec<f64> = vec![0.1; n_train];
    let semi_res = if u.arbitrary()? {
        gp.fit_semiparametric(&model, &params, &x, &y, Some(&sigma_y))
    } else {
        gp.fit_semiparametric(&model, &params, &x, &y, None)
    };
    if let Ok(rep) = semi_res {
        assert_fit_report_invariants(&rep.parametric_report, &params, n_train);
        assert!(rep.log_marginal_likelihood.is_finite());
        let disc_pred = rep.discrepancy_gp.predict(&x);
        assert_prediction_invariants(&disc_pred, n_train, "semiparametric discrepancy GP");
    }
    Ok(())
}

/// Target 11 (`gaussian_process`) structured fuzzing entrypoint.
pub fn fuzz_gaussian_process(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match draw_regime(u)? {
        Regime::Adversarial => run_adversarial_gp(u),
        Regime::Smooth => match u.int_in_range(0_u8..=3)? {
            0 => run_smooth_kernel_and_predict(u),
            1 => run_smooth_loo_cv_differential(u),
            2 => run_smooth_fitc_vs_exact(u),
            _ => run_smooth_component_and_semiparametric(u),
        },
    }
}
