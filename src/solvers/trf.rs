//! Trust-Region Reflective (`Trf`) solver with native Coleman–Li (1996)
//! box-constrained scaling and direct thin-QR augmented-Jacobian steps.
//!
//! Unlike smooth bijection-based [`TrustRegionLm`](crate::solvers::TrustRegionLm),
//! `Trf` optimizes directly in physical bounded space $\theta \in [l, u]$ so
//! parameters attain exact active-set boundary solutions (e.g., $\theta_j = 0$)
//! without vanishing bijection derivatives, while supporting all fixed parameters
//! and linear/nonlinear ties.

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{FitProblem, Solver};
use crate::solvers::common::{
    POISSON_MODEL_FLOOR, assemble_weighted_system, build_report, cash_deviance, eval_scalar_cost,
    is_step_converged,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Coleman–Li Trust-Region Reflective (`TRF`) box-constrained nonlinear optimizer.
#[derive(Debug, Clone)]
pub struct Trf {
    /// Maximum number of outer trust-region iterations (default `300`).
    pub max_iter: usize,
    /// Relative cost change stopping tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// KKT projected-gradient cosine-norm stopping tolerance (default `1e-10`).
    pub gtol: f64,
    /// Initial damping parameter $\lambda_0$ (default `1e-3`).
    pub initial_lambda: f64,
    /// Maximum allowed damping parameter before reporting [`TerminationReason::Stagnated`] (default `1e16`).
    pub max_lambda: f64,
}

impl Default for Trf {
    fn default() -> Self {
        Self {
            max_iter: 300,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            initial_lambda: 1e-3,
            max_lambda: 1e16,
        }
    }
}

impl Trf {
    /// Set the maximum number of outer trust-region iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the relative cost (`ftol`), step (`xtol`), and KKT gradient (`gtol`) stopping tolerances.
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64, gtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self.gtol = gtol;
        self
    }
}

/// Compute Coleman–Li scaling vector `v` and its derivative indicator `jv`
/// for minimization gradient `g_min = -grad_ascent` at `x` inside `[lo, hi]`.
fn coleman_li_scaling(
    x: &[f64],
    g_min: &[f64],
    lo: &[f64],
    hi: &[f64],
    v_out: &mut [f64],
    jv_out: &mut [f64],
) {
    for j in 0..x.len() {
        if g_min[j] < 0.0 && hi[j].is_finite() {
            v_out[j] = (hi[j] - x[j]).max(0.0);
            jv_out[j] = -1.0;
        } else if g_min[j] > 0.0 && lo[j].is_finite() {
            v_out[j] = (x[j] - lo[j]).max(0.0);
            jv_out[j] = 1.0;
        } else {
            v_out[j] = 1.0;
            jv_out[j] = 0.0;
        }
    }
}

/// Reflect a trial point `x + d` once off any crossed finite bound `[lo, hi]`,
/// then clamp to `[lo, hi]`.
fn reflect_into_box(x: &[f64], d: &[f64], lo: &[f64], hi: &[f64], out: &mut [f64]) {
    for j in 0..x.len() {
        let mut cand = x[j] + d[j];
        if lo[j].is_finite() && cand < lo[j] {
            cand = 2.0f64.mul_add(lo[j], -cand);
        } else if hi[j].is_finite() && cand > hi[j] {
            cand = 2.0f64.mul_add(hi[j], -cand);
        }
        out[j] = cand.clamp(lo[j], hi[j]);
    }
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for Trf {
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        _scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        let m = problem.x.len();
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        if m < p {
            return Err(FitError::NotEnoughData {
                data_points: m,
                free_params: p,
            });
        }

        // Build unconstrained tape over the exact same free parameters & ties,
        // handling [lo, hi] natively in physical coordinates.
        let orig_params = compiled.source_params();
        let mut raw_params = orig_params.clone();
        let mut lo = Vec::with_capacity(p);
        let mut hi = Vec::with_capacity(p);
        let mut x = Vec::with_capacity(p);
        let mut free_names = Vec::with_capacity(p);

        for &param_idx in &compiled.mapping.free_to_param {
            let name = &compiled.mapping.names[param_idx];
            let entry = raw_params
                .get_mut(name.as_str())
                .map_err(|_| FitError::UnknownParameter(name.clone()))?;
            lo.push(entry.min);
            hi.push(entry.max);
            x.push(entry.value.clamp(entry.min, entry.max));
            free_names.push(name.clone());
            entry.min = f64::NEG_INFINITY;
            entry.max = f64::INFINITY;
        }

        let raw_compiled = compiled.source_model.compile(&raw_params)?;
        let mut raw_scratch = EvalScratch::new(&raw_compiled, m);

        let mut x_proj = vec![0.0_f64; p];
        let mut x_refl = vec![0.0_f64; p];
        let mut step_buf = vec![0.0_f64; p];
        let mut diag_scale = vec![1.0_f64; p];
        let mut v_cl = vec![1.0_f64; p];
        let mut jv_cl = vec![0.0_f64; p];
        let mut g_min = vec![0.0_f64; p];

        let mut jw_mat = DMatrix::<f64>::zeros(m, p);
        let mut rw_vec = DVector::<f64>::zeros(m);
        let mut aug_mat = DMatrix::<f64>::zeros(m + p, p);
        let mut aug_rhs = DVector::<f64>::zeros(m + p);

        let mut lambda = self.initial_lambda;
        let mut nu = 2.0_f64;
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;

        for iter in 0..self.max_iter {
            niter = iter + 1;

            let (vals, jac) = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &x)?;
            nfev += 1;
            njev += 1;

            let cost = match problem.objective {
                Objective::LeastSquares => assemble_weighted_system(
                    vals,
                    jac,
                    problem.y,
                    problem.sqrt_weights,
                    problem.loss,
                    &mut jw_mat,
                    &mut rw_vec,
                ),
                Objective::PoissonCash => {
                    let dev = cash_deviance(vals, problem.y)?;
                    for i in 0..m {
                        let inv_sqrt_f = 1.0 / vals[i].max(POISSON_MODEL_FLOOR).sqrt();
                        rw_vec[i] = (problem.y[i] - vals[i]) * inv_sqrt_f;
                        for c in 0..p {
                            jw_mat[(i, c)] = jac[c * m + i] * inv_sqrt_f;
                        }
                    }
                    0.5 * dev
                }
            };

            // Descent RHS grad = J_w^T r_w = -nabla E(x)
            let grad = jw_mat.transpose() * &rw_vec;
            for j in 0..p {
                g_min[j] = -grad[j];
            }

            // Column norms and KKT projected-gradient cosine optimality check
            let r_norm = if cost > 1e-300 {
                (2.0 * cost).sqrt()
            } else {
                0.0
            };
            let mut max_kkt_cos = 0.0_f64;
            for j in 0..p {
                let col_norm = jw_mat.column(j).norm();
                if iter == 0 {
                    diag_scale[j] = if col_norm > 1e-30 { col_norm } else { 1.0 };
                } else {
                    diag_scale[j] = diag_scale[j].max(col_norm);
                }
                let at_lo = lo[j].is_finite()
                    && x[j] <= 1e-15f64.mul_add(lo[j].abs().max(1.0), lo[j])
                    && g_min[j] >= 0.0;
                let at_hi = hi[j].is_finite()
                    && x[j] >= 1e-15f64.mul_add(-hi[j].abs().max(1.0), hi[j])
                    && g_min[j] <= 0.0;
                if !(at_lo || at_hi) && cost > 1e-300 && col_norm > 1e-300 {
                    max_kkt_cos = max_kkt_cos.max(grad[j].abs() / (col_norm * r_norm));
                }
            }
            if max_kkt_cos <= self.gtol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            coleman_li_scaling(&x, &g_min, &lo, &hi, &mut v_cl, &mut jv_cl);

            let mut accepted = false;
            for _inner in 0..64 {
                if lambda > self.max_lambda {
                    break;
                }

                // Coleman-Li scaled augmented Jacobian:
                // Use a bounded floor on v_cl so the Gauss-Newton step can cross and hit
                // exact active bounds in finite steps (rather than stalling at 1e-20).
                let mut eff_scale = vec![1.0_f64; p];
                for j in 0..p {
                    let s_cl = v_cl[j].clamp(1e-2, 1.0).sqrt();
                    eff_scale[j] = s_cl / diag_scale[j];
                }

                let sqrt_lam = lambda.sqrt();
                for c in 0..p {
                    let sc = eff_scale[c];
                    for i in 0..m {
                        aug_mat[(i, c)] = jw_mat[(i, c)] * sc;
                    }
                    // Include Coleman-Li curvature term |g_c| * |jv_c| in diagonal damping
                    let cl_curv = (g_min[c].abs() * jv_cl[c].abs())
                        / (diag_scale[c] * diag_scale[c]).max(1e-60);
                    let diag_damp = lambda.mul_add(1.0, cl_curv).max(0.0).sqrt().max(sqrt_lam);
                    for r in 0..p {
                        aug_mat[(m + r, c)] = if r == c { diag_damp } else { 0.0 };
                    }
                }
                for i in 0..m {
                    aug_rhs[i] = rw_vec[i];
                }
                for r in 0..p {
                    aug_rhs[m + r] = 0.0;
                }

                let qr = aug_mat.clone().qr();
                let r_tri = qr.r();
                let mut qt_rhs = aug_rhs.clone();
                qr.q_tr_mul(&mut qt_rhs);
                let qt_top = qt_rhs.rows(0, p).into_owned();
                let Some(mut d_hat) = r_tri
                    .solve_upper_triangular(&qt_top)
                    .filter(|v| v.iter().all(|z| z.is_finite()))
                else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                for j in 0..p {
                    d_hat[j] *= eff_scale[j];
                }

                // Evaluate projected trial step and (if any bound crossed) reflected trial step
                let mut crossed = false;
                for j in 0..p {
                    let raw = x[j] + d_hat[j];
                    let clamped = raw.clamp(lo[j], hi[j]);
                    if (raw - clamped).abs() > 0.0 {
                        crossed = true;
                    }
                    x_proj[j] = clamped;
                }

                let eval_cand = |cand: &[f64], sc: &mut EvalScratch, nfev: &mut usize| -> Option<f64> {
                    *nfev += 1;
                    let vals_try = raw_compiled.eval(sc, problem.x, cand).ok()?;
                    eval_scalar_cost(
                        vals_try,
                        problem.y,
                        problem.sqrt_weights,
                        problem.loss,
                        problem.objective,
                    )
                    .ok()
                };

                let cost_proj = eval_cand(&x_proj, &mut raw_scratch, &mut nfev);
                let (best_cand, best_cost) = if crossed {
                    reflect_into_box(&x, d_hat.as_slice(), &lo, &hi, &mut x_refl);
                    let cost_refl = eval_cand(&x_refl, &mut raw_scratch, &mut nfev);
                    match (cost_proj, cost_refl) {
                        (Some(cp), Some(cr)) if cr < cp => (&x_refl[..], Some(cr)),
                        (Some(cp), _) => (&x_proj[..], Some(cp)),
                        (None, Some(cr)) => (&x_refl[..], Some(cr)),
                        (None, None) => (&x_proj[..], None),
                    }
                } else {
                    (&x_proj[..], cost_proj)
                };

                for j in 0..p {
                    step_buf[j] = best_cand[j] - x[j];
                }

                if is_step_converged(&step_buf, &x, self.xtol) {
                    if let Some(c_try) = best_cost
                        && c_try < cost
                    {
                        x.copy_from_slice(best_cand);
                    }
                    termination = TerminationReason::StepTolerance;
                    accepted = true;
                    break;
                }

                let Some(cost_try) = best_cost else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };

                let actual_red = cost - cost_try;
                // Quadratic model predicted reduction along actual feasible step `step_buf`:
                // m(0) - m(s) = grad^T s - 0.5 ||J_w s||^2
                let s_vec = DVector::from_column_slice(&step_buf);
                let js = &jw_mat * &s_vec;
                let pred_red = 0.5f64.mul_add(-js.norm_squared(), grad.dot(&s_vec));

                if actual_red > 0.0 {
                    let rho = if pred_red > 0.0 {
                        actual_red / pred_red
                    } else {
                        1.0
                    };
                    x.copy_from_slice(best_cand);
                    let factor = (1.0 - 2.0f64.mul_add(rho, -1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-15);
                    nu = 2.0;
                    accepted = true;

                    let tol_scale = cost.max(1e-30);
                    if actual_red <= self.ftol * tol_scale
                        && pred_red.abs() <= self.ftol * tol_scale
                        && rho <= 2.0
                    {
                        termination = TerminationReason::CostTolerance;
                    }
                    break;
                }

                lambda *= nu;
                nu *= 2.0;
            }

            if !accepted {
                termination = TerminationReason::Stagnated;
                break;
            }
            if termination.is_converged() {
                break;
            }
        }

        let mut report = build_report(
            &raw_compiled,
            problem,
            &mut raw_scratch,
            x.clone(),
            niter,
            nfev,
            njev,
            termination,
        )?;

        // Restore original min/max bound metadata on report.params and populate exact boundary hits
        let mut pinned = Vec::new();
        for (j, name) in free_names.iter().enumerate() {
            if let Ok(entry) = report.params.get_mut(name.as_str()) {
                entry.min = lo[j];
                entry.max = hi[j];
            }
            let hit_lo = lo[j].is_finite() && (x[j] - lo[j]).abs() <= 1e-12 * lo[j].abs().max(1.0);
            let hit_hi = hi[j].is_finite() && (hi[j] - x[j]).abs() <= 1e-12 * hi[j].abs().max(1.0);
            if hit_lo || hit_hi {
                pinned.push(name.clone());
            }
        }
        report.at_boundary = pinned;

        Ok(report)
    }
}
