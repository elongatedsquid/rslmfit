//! Target 07 (`objectives_and_common`): Layer 4 statistical objective fuzzing.
//!
//! Covers all 8 `Objective` variants (`LeastSquares`, `PoissonCash`, `PoissonWStat`, `StudentT`,
//! `NegativeBinomial`, `Binomial`, `PoissonGaussianBg`, `CensoredNormal`), all 5 `Weights`
//! (`Unweighted`, `Sigma`, `Direct`, `PoissonNeyman`, `Covariance` GLS), all 5 `Loss`
//! M-estimators, `Prior` lists, and the `solvers::common` helpers `wstat_bin_profile` and
//! `neg_log_phi_and_mills`.
//!
//! - Regime A: `Objective::validate`, `Loss`, `Weights` whitening (including non-symmetric and
//!   indefinite `Weights::Covariance`), `wstat_bin_profile`, `neg_log_phi_and_mills`, and
//!   problem cost/gradient assembly never panic and never leak non-finite values into `Ok`.
//! - Regime B: the analytic gradient of `eval_problem_cost_and_grad_at_phi` matches the 4-point
//!   central finite difference of `eval_problem_cost_at_phi` across every
//!   `(Objective, Weights, Loss, Prior)` combination.

use std::cell::RefCell;

use arbitrary::Unstructured;
use nalgebra::{DMatrix, DVector};
use rslmfit::__fuzz_internals::{
    eval_problem_cost_and_grad_at_phi, eval_problem_cost_at_phi, neg_log_phi_and_mills,
    wstat_bin_profile,
};
use rslmfit::models::{Constant, Exponential, Gaussian, Linear};
use rslmfit::{
    CompiledModel, EvalScratch, FitProblem, Loss, Model, Objective, Parameter, Parameters, Prior,
    TrustRegionLm, Weights, prior_expr,
};

use crate::rng::{
    Regime, assert_fit_report_invariants, central_fd_4pt, draw_adversarial_f64, draw_regime,
    draw_smooth_f64, draw_sorted_grid,
};

/// Maximum number of data points drawn per execution.
const MAX_POINTS: usize = 24;

pub(crate) fn draw_adv_vec(u: &mut Unstructured<'_>, n: usize) -> arbitrary::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(draw_adversarial_f64(u)?);
    }
    Ok(out)
}

fn draw_smooth_vec(
    u: &mut Unstructured<'_>,
    n: usize,
    lo: f64,
    hi: f64,
) -> arbitrary::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(draw_smooth_f64(u, lo, hi)?);
    }
    Ok(out)
}

/// Draw a length near `n` (`n - 1`, `n`, or `n + 1`) to exercise length-mismatch validation.
pub(crate) fn draw_near_len(u: &mut Unstructured<'_>, n: usize) -> arbitrary::Result<usize> {
    Ok(match u.int_in_range(0_u8..=5)? {
        0 => n.saturating_sub(1),
        1 => n + 1,
        _ => n,
    })
}

/// Assert first-order AD-vs-FD gradient parity with an IEEE-754 cancellation floor
/// `64 * eps * |cost| / h` accounting for the 4-point stencil's round-off in `cost`.
fn assert_grad_close(ad: f64, fd: f64, cost: f64, phi_k: f64, ctx: &str) {
    let h = 1e-6 * (1.0 + phi_k.abs());
    let ulp_floor = 64.0 * f64::EPSILON * cost.abs() / h;
    let scale = ad.abs().max(fd.abs());
    let tol = 1e-5_f64.mul_add(scale, 1e-6) + ulp_floor;
    let diff = (ad - fd).abs();
    assert!(
        ad.is_finite() && fd.is_finite() && diff <= tol,
        "{ctx}: AD={ad:?} vs FD={fd:?} (diff={diff:?}, tol={tol:?}, cost={cost:?})"
    );
}

// ---------------------------------------------------------------------------------------------
// Regime A: adversarial totality
// ---------------------------------------------------------------------------------------------

pub(crate) fn draw_adversarial_loss(u: &mut Unstructured<'_>) -> arbitrary::Result<Loss> {
    let c = draw_adversarial_f64(u)?;
    Ok(match u.int_in_range(0_u8..=4)? {
        0 => Loss::Linear,
        1 => Loss::SoftL1(c),
        2 => Loss::Huber(c),
        3 => Loss::Cauchy(c),
        _ => Loss::Arctan(c),
    })
}

pub(crate) fn draw_adversarial_objective(
    u: &mut Unstructured<'_>,
    n: usize,
) -> arbitrary::Result<Objective> {
    Ok(match u.int_in_range(0_u8..=7)? {
        0 => Objective::LeastSquares,
        1 => Objective::PoissonCash,
        2 => Objective::StudentT {
            nu: draw_adversarial_f64(u)?,
        },
        3 => Objective::NegativeBinomial {
            alpha: draw_adversarial_f64(u)?,
        },
        4 => Objective::Binomial,
        5 => {
            let nb = draw_near_len(u, n)?;
            let ns = draw_near_len(u, n)?;
            Objective::PoissonGaussianBg {
                bg: draw_adv_vec(u, nb)?,
                bg_sigma: draw_adv_vec(u, ns)?,
            }
        }
        6 => {
            let nb = draw_near_len(u, n)?;
            Objective::PoissonWStat {
                bg_counts: draw_adv_vec(u, nb)?,
                exposure_ratio: draw_adversarial_f64(u)?,
            }
        }
        _ => {
            let nl = draw_near_len(u, n)?;
            let mut flags = Vec::with_capacity(nl);
            for _ in 0..nl {
                flags.push(u.arbitrary::<bool>()?);
            }
            Objective::CensoredNormal { upper_limit: flags }
        }
    })
}

/// Draw an adversarial covariance: raw bit patterns, non-symmetric, symmetric indefinite,
/// valid SPD, or mis-shaped.
fn draw_adversarial_covariance(
    u: &mut Unstructured<'_>,
    n: usize,
) -> arbitrary::Result<DMatrix<f64>> {
    let mode = u.int_in_range(0_u8..=4)?;
    let dim = if mode == 4 { draw_near_len(u, n)? } else { n };
    let mut mat = DMatrix::<f64>::zeros(dim, dim);
    match mode {
        0 => {
            for v in mat.iter_mut() {
                *v = draw_adversarial_f64(u)?;
            }
        }
        1 => {
            // Non-symmetric smooth entries.
            for v in mat.iter_mut() {
                *v = draw_smooth_f64(u, -2.0, 2.0)?;
            }
            for i in 0..dim {
                mat[(i, i)] += 4.0;
            }
        }
        2 => {
            // Symmetric indefinite (negative diagonal entries).
            for i in 0..dim {
                for j in 0..=i {
                    let v = draw_smooth_f64(u, -1.0, 1.0)?;
                    mat[(i, j)] = v;
                    mat[(j, i)] = v;
                }
                mat[(i, i)] = draw_smooth_f64(u, -3.0, 0.5)?;
            }
        }
        _ => {
            // Valid SPD `L L^T + 0.1 I` (or mis-shaped when mode == 4).
            let l = DMatrix::from_fn(dim, dim, |i, j| if j <= i { 0.3 } else { 0.0 });
            mat = &l * l.transpose() + DMatrix::<f64>::identity(dim, dim) * 0.1;
            if u.arbitrary::<bool>()? && dim > 0 {
                mat[(0, 0)] = draw_adversarial_f64(u)?;
            }
        }
    }
    Ok(mat)
}

pub(crate) fn draw_adversarial_weights(
    u: &mut Unstructured<'_>,
    n: usize,
) -> arbitrary::Result<Weights> {
    Ok(match u.int_in_range(0_u8..=4)? {
        0 => Weights::Unweighted,
        1 => {
            let k = draw_near_len(u, n)?;
            Weights::Sigma(draw_adv_vec(u, k)?)
        }
        2 => {
            let k = draw_near_len(u, n)?;
            Weights::Direct(draw_adv_vec(u, k)?)
        }
        3 => Weights::PoissonNeyman {
            floor: draw_adversarial_f64(u)?,
        },
        _ => Weights::Covariance(draw_adversarial_covariance(u, n)?),
    })
}

pub(crate) fn draw_adversarial_priors(
    u: &mut Unstructured<'_>,
    names: &[String],
) -> arbitrary::Result<Vec<Prior>> {
    let n_priors = u.int_in_range(0_usize..=3)?;
    let mut priors = Vec::with_capacity(n_priors);
    for _ in 0..n_priors {
        let name = if names.is_empty() || u.int_in_range(0_u8..=7)? == 0 {
            "__unknown_param".to_owned()
        } else {
            names[u.int_in_range(0..=names.len() - 1)?].clone()
        };
        let prior = match u.int_in_range(0_u8..=7)? {
            0 => Prior::gaussian(&name, draw_adversarial_f64(u)?, draw_adversarial_f64(u)?),
            1 => Prior::half_normal(&name, draw_adversarial_f64(u)?),
            2 => Prior::log_normal(&name, draw_adversarial_f64(u)?, draw_adversarial_f64(u)?),
            3 => Prior::student_t(
                &name,
                draw_adversarial_f64(u)?,
                draw_adversarial_f64(u)?,
                draw_adversarial_f64(u)?,
            ),
            4 => Prior::laplace(&name, draw_adversarial_f64(u)?, draw_adversarial_f64(u)?),
            5 => Prior::uniform(&name, draw_adversarial_f64(u)?, draw_adversarial_f64(u)?),
            6 => {
                let order = u.int_in_range(0_usize..=3)?;
                Prior::smoothness_l2(names.to_vec(), order, draw_adversarial_f64(u)?)
            }
            _ => prior_expr!([name.as_str()], |v| (v[0] * v[0]).ln()),
        };
        priors.push(prior);
    }
    Ok(priors)
}

/// Exercise `neg_log_phi_and_mills` on adversarial and extreme `z in [-1e6, 1e6]`.
fn exercise_neg_log_phi_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    for _ in 0..4 {
        let z = if u.arbitrary::<bool>()? {
            draw_adversarial_f64(u)?
        } else {
            draw_smooth_f64(u, -1e6, 1e6)?
        };
        let (nll, mills) = neg_log_phi_and_mills(z);
        if z.is_nan() {
            continue;
        }
        assert!(
            !nll.is_nan() && !mills.is_nan(),
            "NaN for z={z:?}: ({nll:?}, {mills:?})"
        );
        assert!(
            nll >= 0.0 && mills >= 0.0,
            "negative for z={z:?}: ({nll:?}, {mills:?})"
        );
        if z.abs() <= 1e6 {
            assert!(
                nll.is_finite() && mills.is_finite(),
                "non-finite for z={z:?}: ({nll:?}, {mills:?})"
            );
        }
    }
    Ok(())
}

/// Exercise `wstat_bin_profile` on adversarial `(s, y, B, alpha)` and assert profile invariants.
fn exercise_wstat_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    for _ in 0..4 {
        let si = draw_adversarial_f64(u)?;
        let yi = draw_adversarial_f64(u)?;
        let bi = draw_adversarial_f64(u)?;
        let alpha = draw_adversarial_f64(u)?;
        if let Ok((cost, mu_s, b_hat)) = wstat_bin_profile(si, yi, bi, alpha) {
            assert!(
                cost.is_finite() && cost >= 0.0,
                "W-stat cost {cost:?} for (s={si:?}, y={yi:?}, B={bi:?}, a={alpha:?})"
            );
            assert!(
                b_hat.is_finite() && b_hat >= 0.0,
                "W-stat b_hat {b_hat:?} for (s={si:?}, y={yi:?}, B={bi:?}, a={alpha:?})"
            );
            assert!(
                mu_s.is_finite() && mu_s >= si,
                "W-stat mu_s {mu_s:?} < s for (s={si:?}, y={yi:?}, B={bi:?}, a={alpha:?})"
            );
        }
    }
    Ok(())
}

/// Exercise `Loss::{validate, eval_rho_and_deriv, eval_rho_d1_d2}` and cross-check consistency.
fn exercise_loss_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let loss = draw_adversarial_loss(u)?;
    let valid = loss.validate().is_ok();
    for _ in 0..3 {
        let s = if u.arbitrary::<bool>()? {
            draw_adversarial_f64(u)?
        } else {
            draw_smooth_f64(u, 0.0, 1e6)?
        };
        let (rho_a, d1_a) = loss.eval_rho_and_deriv(s);
        let (rho_b, d1_b, _d2) = loss.eval_rho_d1_d2(s);
        if valid && s.is_finite() && s >= 0.0 {
            for (lhs, rhs, what) in [(rho_a, rho_b, "rho"), (d1_a, d1_b, "rho'")] {
                if lhs.is_finite() && rhs.is_finite() {
                    let tol = 1e-12 * (1.0 + lhs.abs().max(rhs.abs()));
                    assert!(
                        (lhs - rhs).abs() <= tol,
                        "{loss:?} {what} mismatch at s={s:?}: {lhs:?} vs {rhs:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

fn build_small_model(u: &mut Unstructured<'_>) -> arbitrary::Result<Model<f64>> {
    Ok(match u.int_in_range(0_u8..=2)? {
        0 => Model::leaf(Gaussian::new("g_")) + Model::leaf(Constant::new("c_")),
        1 => Model::leaf(Exponential::new("e_")) + Model::leaf(Linear::new("l_")),
        _ => Model::leaf(Linear::new("l_")),
    })
}

fn run_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    exercise_neg_log_phi_adversarial(u)?;
    exercise_wstat_adversarial(u)?;
    exercise_loss_adversarial(u)?;

    let n = u.int_in_range(0_usize..=MAX_POINTS)?;
    for _ in 0..2 {
        let _ = draw_adversarial_objective(u, n)?.validate(n);
    }

    let model = build_small_model(u)?;
    let Ok(mut params) = model.make_params() else {
        return Ok(());
    };
    let names = params.names();
    for name in &names {
        if u.arbitrary::<bool>()? {
            let _ = params.set(name.as_str(), draw_adversarial_f64(u)?);
        }
    }

    let x = if u.arbitrary::<bool>()? {
        draw_adv_vec(u, n)?
    } else {
        draw_sorted_grid(u, n, -8.0, 8.0, 1e-3)?
    };
    let ny = draw_near_len(u, n)?;
    let y = draw_adv_vec(u, ny)?;
    let objective = draw_adversarial_objective(u, n)?;
    let loss = draw_adversarial_loss(u)?;
    let priors = draw_adversarial_priors(u, &names)?;

    // Direct white-box cost / gradient assembly with arbitrary sqrt_weights and Cholesky factors.
    if let Ok(compiled) = model.compile(&params) {
        let sw = if u.arbitrary::<bool>()? {
            let k = draw_near_len(u, n)?;
            Some(draw_adv_vec(u, k)?)
        } else {
            None
        };
        let chol = if u.int_in_range(0_u8..=3)? == 0 {
            let dim = draw_near_len(u, n)?;
            let mut l = DMatrix::<f64>::zeros(dim, dim);
            for i in 0..dim {
                for j in 0..=i {
                    l[(i, j)] = draw_adversarial_f64(u)?;
                }
            }
            Some(l)
        } else {
            None
        };
        let problem = FitProblem {
            x: &x,
            y: &y,
            sqrt_weights: sw.as_deref(),
            cov_cholesky: chol.as_ref(),
            loss,
            objective: objective.clone(),
            priors: &priors,
            scale_covar: u.arbitrary()?,
            callback: None,
            record_history: false,
        };
        let p = compiled.n_free();
        let phi = if u.arbitrary::<bool>()? {
            compiled.initial_phi().to_vec()
        } else {
            let k = draw_near_len(u, p)?;
            draw_adv_vec(u, k)?
        };
        let mut scratch = EvalScratch::new(&compiled, x.len());
        if let Ok(c) = eval_problem_cost_at_phi(&compiled, &problem, &mut scratch, &phi) {
            assert!(c.is_finite(), "non-finite Ok cost {c:?}");
        }
        let glen = draw_near_len(u, p)?;
        let mut grad = vec![0.0_f64; glen];
        if let Ok(c) =
            eval_problem_cost_and_grad_at_phi(&compiled, &problem, &mut scratch, &phi, &mut grad)
        {
            assert!(c.is_finite(), "non-finite Ok cost {c:?}");
            assert!(
                grad.iter().all(|g| g.is_finite()),
                "non-finite Ok grad {grad:?}"
            );
        }
    }

    // End-to-end Weights whitening (incl. non-symmetric / indefinite Covariance) via FitBuilder.
    let weights = draw_adversarial_weights(u, n)?;
    let mut solver = TrustRegionLm::default();
    solver.max_iter = u.int_in_range(0_usize..=5)?;
    let y_fit: Vec<f64> = if y.len() == x.len() {
        y
    } else {
        vec![0.0; x.len()]
    };
    if let Ok(rep) = model
        .fit(&params, &x, &y_fit)
        .weights(weights)
        .objective(objective)
        .loss(loss)
        .priors(priors)
        .solver(solver)
        .run()
    {
        assert_fit_report_invariants(&rep, &params, x.len());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Regime B: smooth analytic-gradient vs finite-difference oracles
// ---------------------------------------------------------------------------------------------

/// Smooth model family used in Regime B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SmoothFamily {
    /// Strictly positive rates `>= 0.5` (count objectives).
    Positive,
    /// Probabilities inside `(0.05, 0.95)` (`Binomial`).
    Probability,
    /// Arbitrary-sign smooth curves (Gaussian-noise objectives).
    Signed,
}

fn insert_param(params: &mut Parameters, name: &str, value: f64) {
    params
        .insert(Parameter::new(name, value))
        .expect("Regime B parameter names are distinct");
}

/// Build a smooth model + unbounded parameter table for `family`.
fn build_smooth_model(
    u: &mut Unstructured<'_>,
    family: SmoothFamily,
) -> arbitrary::Result<(Model<f64>, Parameters)> {
    let mut params = Parameters::new();
    let model = match family {
        SmoothFamily::Positive => {
            if u.arbitrary::<bool>()? {
                insert_param(&mut params, "g_amplitude", draw_smooth_f64(u, 0.5, 10.0)?);
                insert_param(&mut params, "g_center", draw_smooth_f64(u, -4.0, 4.0)?);
                insert_param(&mut params, "g_sigma", draw_smooth_f64(u, 0.5, 3.0)?);
                insert_param(&mut params, "c_c0", draw_smooth_f64(u, 0.5, 5.0)?);
                Model::leaf(Gaussian::new("g_")) + Model::leaf(Constant::new("c_"))
            } else {
                insert_param(&mut params, "e_amplitude", draw_smooth_f64(u, 0.5, 5.0)?);
                insert_param(&mut params, "e_decay", draw_smooth_f64(u, -0.25, 0.25)?);
                insert_param(&mut params, "c_c0", draw_smooth_f64(u, 0.5, 5.0)?);
                Model::leaf(Exponential::new("e_")) + Model::leaf(Constant::new("c_"))
            }
        }
        SmoothFamily::Probability => {
            insert_param(&mut params, "g_amplitude", draw_smooth_f64(u, 0.0, 0.3)?);
            insert_param(&mut params, "g_center", draw_smooth_f64(u, -4.0, 4.0)?);
            insert_param(&mut params, "g_sigma", draw_smooth_f64(u, 0.5, 3.0)?);
            insert_param(&mut params, "c_c0", draw_smooth_f64(u, 0.3, 0.6)?);
            Model::leaf(Gaussian::new("g_")) + Model::leaf(Constant::new("c_"))
        }
        SmoothFamily::Signed => match u.int_in_range(0_u8..=2)? {
            0 => {
                insert_param(&mut params, "g_amplitude", draw_smooth_f64(u, -10.0, 10.0)?);
                insert_param(&mut params, "g_center", draw_smooth_f64(u, -4.0, 4.0)?);
                insert_param(&mut params, "g_sigma", draw_smooth_f64(u, 0.5, 3.0)?);
                insert_param(&mut params, "l_slope", draw_smooth_f64(u, -2.0, 2.0)?);
                insert_param(&mut params, "l_intercept", draw_smooth_f64(u, -5.0, 5.0)?);
                Model::leaf(Gaussian::new("g_")) + Model::leaf(Linear::new("l_"))
            }
            1 => {
                insert_param(&mut params, "e_amplitude", draw_smooth_f64(u, -5.0, 5.0)?);
                insert_param(&mut params, "e_decay", draw_smooth_f64(u, -0.25, 0.25)?);
                insert_param(&mut params, "l_slope", draw_smooth_f64(u, -2.0, 2.0)?);
                insert_param(&mut params, "l_intercept", draw_smooth_f64(u, -5.0, 5.0)?);
                Model::leaf(Exponential::new("e_")) + Model::leaf(Linear::new("l_"))
            }
            _ => {
                insert_param(&mut params, "g_amplitude", draw_smooth_f64(u, -10.0, 10.0)?);
                insert_param(&mut params, "g_center", draw_smooth_f64(u, -4.0, 0.0)?);
                insert_param(&mut params, "g_sigma", draw_smooth_f64(u, 0.5, 3.0)?);
                insert_param(&mut params, "h_amplitude", draw_smooth_f64(u, -10.0, 10.0)?);
                insert_param(&mut params, "h_center", draw_smooth_f64(u, 0.5, 4.0)?);
                insert_param(&mut params, "h_sigma", draw_smooth_f64(u, 0.5, 3.0)?);
                Model::leaf(Gaussian::new("g_")) + Model::leaf(Gaussian::new("h_"))
            }
        },
    };

    // Optionally exercise smooth bound bijections with a >= 0.5 interior margin.
    for name in params.names() {
        if u.int_in_range(0_u8..=3)? == 0 {
            let val = params.value(name.as_str()).expect("present");
            let lo = val - draw_smooth_f64(u, 0.5, 3.0)?;
            let hi = val + draw_smooth_f64(u, 0.5, 3.0)?;
            let p = params.get_mut(name.as_str()).expect("present");
            let _ = match u.int_in_range(0_u8..=2)? {
                0 => p.bounds(lo, hi),
                1 => p.min(lo),
                _ => p.max(hi),
            };
        }
    }
    Ok((model, params))
}

/// Draw smooth priors with interior margins from every kink (`Laplace`) and support
/// boundary (`Uniform`, `HalfNormal`, `LogNormal`).
fn draw_smooth_priors(
    u: &mut Unstructured<'_>,
    params: &Parameters,
) -> arbitrary::Result<Vec<Prior>> {
    let names = params.names();
    let n_priors = u.int_in_range(0_usize..=3)?;
    let mut priors = Vec::with_capacity(n_priors);
    for _ in 0..n_priors {
        let idx = u.int_in_range(0..=names.len() - 1)?;
        let pname = names[idx].as_str();
        let cur = params.value(pname).expect("present");
        let prior = match u.int_in_range(0_u8..=7)? {
            0 => Prior::gaussian(
                pname,
                draw_smooth_f64(u, -3.0, 3.0)?,
                draw_smooth_f64(u, 0.3, 2.5)?,
            ),
            1 if cur > 0.15 => Prior::half_normal(pname, draw_smooth_f64(u, 0.3, 2.5)?),
            2 if cur > 0.15 => Prior::log_normal(
                pname,
                draw_smooth_f64(u, -1.0, 1.5)?,
                draw_smooth_f64(u, 0.3, 2.0)?,
            ),
            3 => Prior::student_t(
                pname,
                draw_smooth_f64(u, -3.0, 3.0)?,
                draw_smooth_f64(u, 0.3, 2.5)?,
                draw_smooth_f64(u, 0.8, 8.0)?,
            ),
            4 => {
                let shift = draw_smooth_f64(u, 0.2, 2.0)?;
                let loc = if u.arbitrary::<bool>()? {
                    cur + shift
                } else {
                    cur - shift
                };
                Prior::laplace(pname, loc, draw_smooth_f64(u, 0.3, 2.5)?)
            }
            5 => {
                let lo = cur - draw_smooth_f64(u, 0.3, 2.5)?;
                let hi = cur + draw_smooth_f64(u, 0.3, 2.5)?;
                Prior::uniform(pname, lo, hi)
            }
            6 => {
                let order = if u.arbitrary::<bool>()? {
                    1_usize
                } else {
                    2_usize
                };
                let len = u.int_in_range((order + 1)..=(order + 3))?;
                let seq: Vec<String> = (0..len)
                    .map(|k| names[(idx + k) % names.len()].clone())
                    .collect();
                Prior::smoothness_l2(seq, order, draw_smooth_f64(u, 0.0, 2.5)?)
            }
            _ => prior_expr!([pname], |v| {
                let d = v[0] - S::constant(0.5);
                S::constant(0.25) * d * d
            }),
        };
        priors.push(prior);
    }
    Ok(priors)
}

/// Draw a strictly-positive integer-valued Poisson-like count near `rate`.
fn draw_count_near(u: &mut Unstructured<'_>, rate: f64) -> arbitrary::Result<f64> {
    if u.int_in_range(0_u8..=7)? == 0 {
        return Ok(0.0);
    }
    Ok((rate * draw_smooth_f64(u, 0.5, 1.5)?).round().max(0.0))
}

/// Fully-specified Regime B problem data (owned storage for a [`FitProblem`]).
#[derive(Debug)]
struct SmoothCase {
    x: Vec<f64>,
    y: Vec<f64>,
    sqrt_weights: Option<Vec<f64>>,
    cov_cholesky: Option<DMatrix<f64>>,
    loss: Loss,
    objective: Objective,
    priors: Vec<Prior>,
}

/// Draw SPD `L L^T + 0.1 I` and return its lower Cholesky factor.
pub(crate) fn draw_spd_cholesky(
    u: &mut Unstructured<'_>,
    n: usize,
) -> arbitrary::Result<DMatrix<f64>> {
    let mut l = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            l[(i, j)] = draw_smooth_f64(u, -0.5, 0.5)?;
        }
    }
    let cov = &l * l.transpose() + DMatrix::<f64>::identity(n, n) * 0.1;
    Ok(cov
        .cholesky()
        .expect("L L^T + 0.1 I is symmetric positive definite")
        .l())
}

/// Draw diagonal sqrt-weights mirroring `Weights::{Unweighted, Sigma, Direct, PoissonNeyman}`.
fn draw_smooth_sqrt_weights(
    u: &mut Unstructured<'_>,
    y: &[f64],
    allow_mask: bool,
) -> arbitrary::Result<Option<Vec<f64>>> {
    let n = y.len();
    Ok(match u.int_in_range(0_u8..=3)? {
        0 => None,
        1 => Some(
            draw_smooth_vec(u, n, 0.25, 4.0)?
                .into_iter()
                .map(|s| 1.0 / s)
                .collect(),
        ),
        2 => {
            let mut w = draw_smooth_vec(u, n, 0.1, 4.0)?;
            if allow_mask {
                for wi in &mut w {
                    if u.int_in_range(0_u8..=7)? == 0 {
                        *wi = 0.0;
                    }
                }
            }
            Some(w.into_iter().map(f64::sqrt).collect())
        }
        _ => {
            let floor = draw_smooth_f64(u, 0.5, 2.0)?;
            Some(y.iter().map(|&yi| 1.0 / yi.max(floor).sqrt()).collect())
        }
    })
}

/// Return whitened residuals `L^{-1}(y - f)` or `sw * (y - f)`.
fn whitened_residuals(
    vals: &[f64],
    y: &[f64],
    sw: Option<&[f64]>,
    chol: Option<&DMatrix<f64>>,
) -> Vec<f64> {
    let diff: Vec<f64> = y.iter().zip(vals).map(|(&yi, &fi)| yi - fi).collect();
    if let Some(l) = chol {
        let d = DVector::from_vec(diff);
        return l
            .solve_lower_triangular(&d)
            .map_or_else(Vec::new, |z| z.iter().copied().collect());
    }
    match sw {
        Some(s) => diff.iter().zip(s).map(|(&d, &w)| w * d).collect(),
        None => diff,
    }
}

#[allow(clippy::too_many_lines)]
fn draw_smooth_case(
    u: &mut Unstructured<'_>,
    vals: &[f64],
    x: Vec<f64>,
    obj_tag: u8,
) -> arbitrary::Result<SmoothCase> {
    let n = x.len();
    let mut loss = Loss::Linear;
    let mut cov_cholesky = None;
    let (y, sqrt_weights, objective) = match obj_tag {
        0 | 1 | 7 => {
            let noise = draw_smooth_vec(u, n, -2.0, 2.0)?;
            let y: Vec<f64> = vals.iter().zip(&noise).map(|(&f, &e)| f + e).collect();
            let use_gls = obj_tag != 7 && u.int_in_range(0_u8..=3)? == 0;
            let sw = if use_gls {
                cov_cholesky = Some(draw_spd_cholesky(u, n)?);
                None
            } else {
                draw_smooth_sqrt_weights(u, &y, true)?
            };
            let objective = match obj_tag {
                0 => {
                    let c = draw_smooth_f64(u, 0.25, 4.0)?;
                    loss = match u.int_in_range(0_u8..=4)? {
                        0 => Loss::Linear,
                        1 => Loss::SoftL1(c),
                        2 => Loss::Huber(c),
                        3 => Loss::Cauchy(c),
                        _ => Loss::Arctan(c),
                    };
                    Objective::LeastSquares
                }
                1 => Objective::StudentT {
                    nu: draw_smooth_f64(u, 0.5, 30.0)?,
                },
                _ => {
                    let mut flags = Vec::with_capacity(n);
                    for _ in 0..n {
                        flags.push(u.arbitrary::<bool>()?);
                    }
                    Objective::CensoredNormal { upper_limit: flags }
                }
            };
            (y, sw, objective)
        }
        2 | 3 => {
            let mut y = Vec::with_capacity(n);
            for &f in vals {
                y.push(draw_count_near(u, f)?);
            }
            let sw = draw_smooth_sqrt_weights(u, &y, true)?;
            let objective = if obj_tag == 2 {
                Objective::PoissonCash
            } else {
                Objective::NegativeBinomial {
                    alpha: draw_smooth_f64(u, 0.05, 2.0)?,
                }
            };
            (y, sw, objective)
        }
        4 => {
            let mut y = Vec::with_capacity(n);
            let mut trials = Vec::with_capacity(n);
            for &f in vals {
                let t = f64::from(u.int_in_range(1_u8..=20)?);
                let k = (f * t * draw_smooth_f64(u, 0.5, 1.5)?)
                    .round()
                    .clamp(0.0, t);
                y.push(k / t);
                trials.push(t);
            }
            let sw = if u.arbitrary::<bool>()? {
                Some(trials.into_iter().map(f64::sqrt).collect())
            } else {
                None
            };
            (y, sw, Objective::Binomial)
        }
        5 => {
            let mut y = Vec::with_capacity(n);
            let mut bg = Vec::with_capacity(n);
            let mut bg_sigma = Vec::with_capacity(n);
            for &f in vals {
                let s = draw_smooth_f64(u, 0.5, 2.0)?;
                // Keep `bg > sigma^2` so the profiled background stays strictly interior (C^inf).
                let b = s.mul_add(s, draw_smooth_f64(u, 0.1, 5.0)?);
                y.push(draw_count_near(u, f + b)?);
                bg.push(b);
                bg_sigma.push(s);
            }
            let sw = draw_smooth_sqrt_weights(u, &y, true)?;
            (y, sw, Objective::PoissonGaussianBg { bg, bg_sigma })
        }
        _ => {
            let alpha = draw_smooth_f64(u, 0.1, 3.0)?;
            let mut y = Vec::with_capacity(n);
            let mut bgc = Vec::with_capacity(n);
            for &f in vals {
                let b = f64::from(u.int_in_range(0_u8..=10)?);
                let yi = draw_count_near(u, alpha.mul_add(b, f))?;
                // `B == 0` profiles `b_hat = max(0, ...)`: keep away from the clamp threshold.
                let b = if b == 0.0
                    && alpha.mul_add(-yi, (1.0 + alpha) * f).abs() < 0.05 * alpha.mul_add(yi, 1.0)
                {
                    1.0
                } else {
                    b
                };
                y.push(yi);
                bgc.push(b);
            }
            let sw = draw_smooth_sqrt_weights(u, &y, true)?;
            (
                y,
                sw,
                Objective::PoissonWStat {
                    bg_counts: bgc,
                    exposure_ratio: alpha,
                },
            )
        }
    };
    Ok(SmoothCase {
        x,
        y,
        sqrt_weights,
        cov_cholesky,
        loss,
        objective,
        priors: Vec::new(),
    })
}

/// Return `false` if any whitened residual sits within 2% of the Huber transition `|r| = c`.
fn huber_away_from_kink(case: &SmoothCase, vals: &[f64]) -> bool {
    let Loss::Huber(c) = case.loss else {
        return true;
    };
    let r = whitened_residuals(
        vals,
        &case.y,
        case.sqrt_weights.as_deref(),
        case.cov_cholesky.as_ref(),
    );
    r.iter().all(|&ri| (ri.abs() - c).abs() > 0.02 * c)
}

fn check_gradient_vs_fd(compiled: &CompiledModel<f64>, case: &SmoothCase, ctx: &str) {
    let problem = FitProblem {
        x: &case.x,
        y: &case.y,
        sqrt_weights: case.sqrt_weights.as_deref(),
        cov_cholesky: case.cov_cholesky.as_ref(),
        loss: case.loss,
        objective: case.objective.clone(),
        priors: &case.priors,
        scale_covar: false,
        callback: None,
        record_history: false,
    };
    let phi0 = compiled.initial_phi().to_vec();
    let p = phi0.len();
    let scratch = RefCell::new(EvalScratch::new(compiled, case.x.len()));
    let mut grad = vec![0.0_f64; p];
    let cost_g = eval_problem_cost_and_grad_at_phi(
        compiled,
        &problem,
        &mut scratch.borrow_mut(),
        &phi0,
        &mut grad,
    )
    .unwrap_or_else(|e| panic!("{ctx}: smooth cost+grad failed: {e:?} (case={case:?})"));
    let cost = eval_problem_cost_at_phi(compiled, &problem, &mut scratch.borrow_mut(), &phi0)
        .unwrap_or_else(|e| panic!("{ctx}: smooth cost failed: {e:?} (case={case:?})"));
    let tol = 1e-12 * (1.0 + cost.abs().max(cost_g.abs()));
    assert!(
        (cost - cost_g).abs() <= tol,
        "{ctx}: cost paths disagree: {cost:?} vs {cost_g:?} (case={case:?})"
    );

    for k in 0..p {
        let f = |t: f64| {
            let mut ph = phi0.clone();
            ph[k] = t;
            eval_problem_cost_at_phi(compiled, &problem, &mut scratch.borrow_mut(), &ph)
                .unwrap_or(f64::NAN)
        };
        let fd = central_fd_4pt(f, phi0[k]).unwrap_or_else(|| {
            panic!("{ctx}: non-finite FD stencil for phi[{k}] (phi={phi0:?}, case={case:?})")
        });
        assert_grad_close(
            grad[k],
            fd,
            cost,
            phi0[k],
            &format!("{ctx} d/dphi[{k}] (phi={phi0:?}, case={case:?})"),
        );
    }
}

/// Smooth checks on `neg_log_phi_and_mills` (FD identity, Mills ratio bound) and
/// `wstat_bin_profile` (profile optimality of `b_hat`).
fn check_common_helpers_smooth(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let z = draw_smooth_f64(u, -30.0, 8.0)?;
    let (nll, mills) = neg_log_phi_and_mills(z);
    assert!(nll.is_finite() && nll >= 0.0, "-ln Phi({z:?}) = {nll:?}");
    assert!(
        mills.is_finite() && mills >= (-z).max(0.0) * (1.0 - 1e-12),
        "Mills ratio {mills:?} violates phi/Phi > max(0, -z) at z={z:?}"
    );
    if let Some(fd) = central_fd_4pt(|t| neg_log_phi_and_mills(t).0, z) {
        assert_grad_close(-mills, fd, nll, z, &format!("d/dz(-ln Phi) at z={z:?}"));
    }

    let si = draw_smooth_f64(u, 0.0, 20.0)?;
    let yi = f64::from(u.int_in_range(0_u8..=30)?);
    let bi = f64::from(u.int_in_range(0_u8..=30)?);
    let alpha = draw_smooth_f64(u, 0.05, 5.0)?;
    let (cost, mu_s, b_hat) = wstat_bin_profile(si, yi, bi, alpha)
        .unwrap_or_else(|e| panic!("W-stat failed at (s={si}, y={yi}, B={bi}, a={alpha}): {e:?}"));
    assert!(cost >= 0.0 && b_hat >= 0.0 && mu_s >= si);
    let half_dev = |b: f64| {
        let mu = alpha.mul_add(b, si);
        let ps = if yi > 0.0 {
            yi.mul_add(-(mu.max(1e-300) / yi).ln(), mu - yi)
        } else {
            mu
        };
        let pb = if bi > 0.0 {
            bi.mul_add(-(b.max(1e-300) / bi).ln(), b - bi)
        } else {
            b
        };
        ps + pb
    };
    let at_hat = half_dev(b_hat);
    let tol = 1e-9 * (1.0 + at_hat.abs());
    assert!(
        (cost - at_hat.max(0.0)).abs() <= tol,
        "W-stat cost {cost:?} != independent half-deviance {at_hat:?} at b_hat={b_hat:?}"
    );
    for factor in [0.5, 0.9, 0.999, 1.001, 1.1, 2.0] {
        let b = (b_hat * factor).max(0.0);
        let alt = half_dev(b);
        assert!(
            at_hat <= alt + tol,
            "W-stat b_hat={b_hat:?} not optimal: D(b_hat)={at_hat:?} > D({b:?})={alt:?} \
             (s={si}, y={yi}, B={bi}, a={alpha})"
        );
    }
    Ok(())
}

fn run_smooth(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    check_common_helpers_smooth(u)?;

    let obj_tag = u.int_in_range(0_u8..=7)?;
    let family = match obj_tag {
        0 | 1 | 7 => {
            if u.arbitrary::<bool>()? {
                SmoothFamily::Signed
            } else {
                SmoothFamily::Positive
            }
        }
        4 => SmoothFamily::Probability,
        _ => SmoothFamily::Positive,
    };
    let (model, params) = build_smooth_model(u, family)?;
    let n = u.int_in_range(1_usize..=MAX_POINTS)?;
    let x = draw_sorted_grid(u, n, -8.0, 8.0, 1e-3)?;
    let compiled = model
        .compile(&params)
        .unwrap_or_else(|e| panic!("Regime B model must compile: {e:?}"));
    let mut scratch = EvalScratch::new(&compiled, x.len());
    let vals: Vec<f64> = compiled
        .eval(&mut scratch, &x, compiled.initial_phi())
        .unwrap_or_else(|e| panic!("Regime B model must evaluate: {e:?}"))
        .to_vec();
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "non-finite smooth model values {vals:?}"
    );
    match family {
        SmoothFamily::Positive => assert!(vals.iter().all(|&v| v >= 0.05), "{vals:?}"),
        SmoothFamily::Probability => {
            assert!(vals.iter().all(|&v| v > 0.05 && v < 0.95), "{vals:?}");
        }
        SmoothFamily::Signed => {}
    }

    let mut case = draw_smooth_case(u, &vals, x, obj_tag)?;
    case.priors = draw_smooth_priors(u, &params)?;
    if !huber_away_from_kink(&case, &vals) {
        case.loss = Loss::Linear;
    }
    check_gradient_vs_fd(&compiled, &case, case.objective.name());
    Ok(())
}

/// Fuzz entrypoint for Target 07 (`objectives_and_common`).
pub fn fuzz_objectives_and_common(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match draw_regime(u)? {
        Regime::Adversarial => run_adversarial(u),
        Regime::Smooth => run_smooth(u),
    }
}
