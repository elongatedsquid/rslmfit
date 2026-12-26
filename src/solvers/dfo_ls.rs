//! Derivative-Free Trust-Region Gauss–Newton (`DfoLs`, Cartis & Roberts 2019/2023) solver.
//!
//! Solves nonlinear least-squares problems **without computing any derivatives**
//! (`njev = 0` during optimization) by maintaining a poised linear interpolation set of
//! $p + 1$ points for the full weighted residual vector $r(\phi) \in \mathbb{R}^m$ and
//! solving exact Moré–Sorensen trust-region subproblems over the interpolated Jacobian
//! $J_{\text{interp}}$. Unlike scalar simplex methods ([`NelderMead`](crate::solvers::NelderMead)),
//! `DfoLs` exploits the sum-of-squares structure of all $m$ residuals, achieving much
//! faster convergence on noisy, black-box, or non-smooth models.
//!
//! ## References
//! - Cartis, C., & Roberts, L. (2019). *"A derivative-free Gauss–Newton method."*
//!   Math. Program. Comput. 11(4), 631–674 (<https://doi.org/10.1007/s12532-019-00161-7>).
//! - Cartis, C., Fiala, J., Marteau, B., & Roberts, L. (2019). *"Improving the flexibility
//!   and robustness of model-based derivative-free optimization solvers."* ACM Trans. Math.
//!   Softw. 45(3), Article 32 (<https://doi.org/10.1145/3338517>).

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{
    MoreSorensenFactor, build_report, eval_problem_cost, is_step_converged,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Minimum fraction of current distance to a finite bound preserved per step.
const BOUNDARY_STEP_ETA: f64 = 0.1;

/// Derivative-Free Trust-Region Gauss–Newton (`DFO-LS`) optimizer.
#[derive(Debug, Clone)]
pub struct DfoLs {
    /// Maximum number of model evaluations (default `1000`).
    pub max_evals: usize,
    /// Initial trust-region radius $\Delta_0 > 0$ in latent coordinates (default `0.5`).
    pub initial_radius: f64,
    /// Minimum trust-region radius $\rho_{\text{end}} > 0$ stopping tolerance (default `1e-8`).
    pub min_radius: f64,
    /// Relative cost change stopping tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
}

impl Default for DfoLs {
    fn default() -> Self {
        Self {
            max_evals: 1000,
            initial_radius: 0.5,
            min_radius: 1e-8,
            ftol: 1e-10,
            xtol: 1e-10,
        }
    }
}

impl DfoLs {
    /// Set the maximum number of model function evaluations.
    pub const fn with_max_evals(mut self, max_evals: usize) -> Self {
        self.max_evals = max_evals;
        self
    }

    /// Set the initial trust-region radius $\Delta_0 > 0$.
    pub const fn with_initial_radius(mut self, radius: f64) -> Self {
        self.initial_radius = radius;
        self
    }

    /// Set the minimum trust-region radius $\rho_{\text{end}} > 0$ stopping tolerance.
    pub const fn with_min_radius(mut self, min_radius: f64) -> Self {
        self.min_radius = min_radius;
        self
    }

    /// Set the relative cost (`ftol`) and step (`xtol`) stopping tolerances.
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self
    }
}

/// Evaluate the weighted model prediction vector $w \odot f(\phi)$ (or GLS whitened
/// $L^{-1} f(\phi)$) into preallocated `pred_out` and return total objective cost without
/// computing any derivatives.
fn eval_weighted_pred_and_cost_into<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    problem: &FitProblem<'_, X>,
    scratch: &mut EvalScratch,
    phi: &[f64],
    pred_out: &mut DVector<f64>,
) -> Option<f64> {
    let m = problem.x.len();
    compiled.eval(scratch, problem.x, phi).ok()?;
    let cost = eval_problem_cost(&scratch.reg_vals[..m], problem, compiled, scratch).ok()?;
    if !cost.is_finite() {
        return None;
    }
    let vals = &scratch.reg_vals[..m];
    if let Some(l) = problem.cov_cholesky {
        pred_out.copy_from_slice(vals);
        if !l.solve_lower_triangular_mut(pred_out) {
            return None;
        }
    } else if let Some(sw) = problem.sqrt_weights {
        for i in 0..m {
            pred_out[i] = sw[i] * vals[i];
        }
    } else {
        pred_out.copy_from_slice(vals);
    }
    if !pred_out.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(cost)
}

/// Compute weighted observation vector $w \odot y$ (or $L^{-1} y$ under GLS).
fn weighted_target<X: Copy + Send + Sync + 'static>(
    problem: &FitProblem<'_, X>,
) -> Option<DVector<f64>> {
    let m = problem.y.len();
    problem.cov_cholesky.map_or_else(
        || {
            Some(DVector::from_iterator(
                m,
                (0..m).map(|i| {
                    let sw = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                    sw * problem.y[i]
                }),
            ))
        },
        |l| {
            let y_vec = DVector::from_column_slice(problem.y);
            l.solve_lower_triangular(&y_vec)
        },
    )
}

/// Build the linear interpolation Jacobian $J \in \mathbb{R}^{m \times p}$ from $p+1$ points
/// around `base_idx` into reusable workspace matrices `s_mat` and `df_mat`, returning
/// `(J, smallest_sv_ratio, worst_dir)`.
fn build_interp_jacobian(
    pts: &[Vec<f64>],
    preds: &[DVector<f64>],
    base_idx: usize,
    s_mat: &mut DMatrix<f64>,
    df_mat: &mut DMatrix<f64>,
    inv_sv: &mut DVector<f64>,
) -> Option<(DMatrix<f64>, f64, DVector<f64>)> {
    let m = df_mat.nrows();
    let p = s_mat.ncols();
    let base_phi = &pts[base_idx];
    let base_pred = &preds[base_idx];

    let mut col = 0_usize;
    for idx in 0..=p {
        if idx == base_idx {
            continue;
        }
        for r in 0..p {
            s_mat[(r, col)] = pts[idx][r] - base_phi[r];
        }
        for i in 0..m {
            df_mat[(i, col)] = preds[idx][i] - base_pred[i];
        }
        col += 1;
    }

    if !s_mat.iter().all(|v| v.is_finite()) || !df_mat.iter().all(|v| v.is_finite()) {
        return None;
    }

    // Solve J * S = dF  <=>  S^T * J^T = dF^T via SVD of S = U * diag(sv) * V^T:
    // J = dF * V * diag(1/sv) * U^T
    let svd = s_mat.clone().svd(true, true);
    let u = svd.u?;
    let vt = svd.v_t?;
    let sv = &svd.singular_values;
    let s_max = sv.iter().copied().fold(0.0_f64, f64::max);
    let s_min = sv.iter().copied().fold(f64::INFINITY, f64::min);
    if !s_max.is_finite() || s_max <= 1e-300 {
        return None;
    }
    let ratio = s_min / s_max;
    let tol = s_max * 1e-12;
    for i in 0..p {
        inv_sv[i] = if sv[i] > tol { 1.0 / sv[i] } else { 0.0 };
    }
    // Right-scale V by inv_sv in-place (avoids p x p diagonal matrix allocation)
    let mut v_scaled = vt.transpose();
    for c in 0..p {
        let s_inv = inv_sv[c];
        for r in 0..p {
            v_scaled[(r, c)] *= s_inv;
        }
    }
    let j_mat = (&*df_mat * v_scaled) * u.transpose();
    if !j_mat.iter().all(|v| v.is_finite()) {
        return None;
    }
    // Direction of smallest singular value (column of U corresponding to s_min) for geometry fix
    let min_col = sv
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    let worst_dir = u.column(min_col).into_owned();
    Some((j_mat, ratio, worst_dir))
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for DfoLs {
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        let m = problem.x.len();
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        let n_eff_priors = count_effective_prior_terms(problem.priors);
        if m == 0 || m + n_eff_priors < p {
            return Err(FitError::NotEnoughData {
                data_points: m,
                free_params: p,
            });
        }

        let w_y = weighted_target(problem).ok_or(FitError::NonFiniteEvaluation)?;
        let max_evals = self.max_evals.max(p + 2);
        let mut delta = if self.initial_radius.is_finite() && self.initial_radius > 0.0 {
            self.initial_radius
        } else {
            0.5
        };
        let min_radius = if self.min_radius.is_finite() && self.min_radius > 0.0 {
            self.min_radius
        } else {
            1e-8
        };

        let phi0 = compiled.initial_phi().to_vec();
        let mut pred0 = DVector::<f64>::zeros(m);
        let cost0 = eval_weighted_pred_and_cost_into(compiled, problem, scratch, &phi0, &mut pred0)
            .ok_or(FitError::NonFiniteEvaluation)?;
        let mut nfev = 1_usize;

        // Initialize p+1 poised simplex around phi0 along coordinate axes at step delta
        let mut pts: Vec<Vec<f64>> = Vec::with_capacity(p + 1);
        let mut preds: Vec<DVector<f64>> = Vec::with_capacity(p + 1);
        let mut costs: Vec<f64> = Vec::with_capacity(p + 1);
        pts.push(phi0.clone());
        preds.push(pred0);
        costs.push(cost0);

        for j in 0..p {
            let step = delta * phi0[j].abs().max(1.0);
            let mut pj = phi0.clone();
            let mut pred_j = DVector::<f64>::zeros(m);
            pj[j] += step;
            let cost_j = eval_weighted_pred_and_cost_into(compiled, problem, scratch, &pj, &mut pred_j)
                .or_else(|| {
                    pj[j] = phi0[j] - step;
                    eval_weighted_pred_and_cost_into(compiled, problem, scratch, &pj, &mut pred_j)
                })
                .or_else(|| {
                    pj[j] = phi0[j] + 0.1 * step;
                    eval_weighted_pred_and_cost_into(compiled, problem, scratch, &pj, &mut pred_j)
                })
                .ok_or(FitError::NonFiniteEvaluation)?;
            nfev += 1;
            pts.push(pj);
            preds.push(pred_j);
            costs.push(cost_j);
        }

        let mut base_idx = costs
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);

        let mut niter = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();
        let mut step_buf = vec![0.0_f64; p];
        let mut phi_try = vec![0.0_f64; p];
        let mut s_vec = DVector::<f64>::zeros(p);
        let mut js_buf = DVector::<f64>::zeros(m);
        let mut rw_buf = DVector::<f64>::zeros(m);
        let mut pred_try_buf = DVector::<f64>::zeros(m);
        let mut s_mat = DMatrix::<f64>::zeros(p, p);
        let mut df_mat = DMatrix::<f64>::zeros(m, p);
        let mut inv_sv = DVector::<f64>::zeros(p);

        while nfev < max_evals {
            niter += 1;
            let base_cost = costs[base_idx];

            if problem.record_history {
                cost_history.push(base_cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost: base_cost,
                    grad_norm: delta,
                    lambda: delta,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }

            if delta <= min_radius {
                termination = TerminationReason::StepTolerance;
                break;
            }

            // Build linear interpolation Jacobian J around base_idx using reusable workspace
            let Some((j_mat, sv_ratio, worst_dir)) =
                build_interp_jacobian(&pts, &preds, base_idx, &mut s_mat, &mut df_mat, &mut inv_sv)
            else {
                // Rebuild fresh coordinate simplex around base_idx at current delta
                let base_phi = pts[base_idx].clone();
                let mut rebuilt = true;
                for j in 0..p {
                    if nfev >= max_evals {
                        rebuilt = false;
                        break;
                    }
                    let slot = if j < base_idx { j } else { j + 1 };
                    phi_try.copy_from_slice(&base_phi);
                    phi_try[j] += delta;
                    nfev += 1;
                    if let Some(c) = eval_weighted_pred_and_cost_into(
                        compiled,
                        problem,
                        scratch,
                        &phi_try,
                        &mut pred_try_buf,
                    ) {
                        pts[slot].copy_from_slice(&phi_try);
                        std::mem::swap(&mut preds[slot], &mut pred_try_buf);
                        costs[slot] = c;
                    } else {
                        rebuilt = false;
                        break;
                    }
                }
                if !rebuilt {
                    termination = TerminationReason::Stagnated;
                    break;
                }
                base_idx = costs
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(base_idx, |(i, _)| i);
                continue;
            };

            // Weighted residual r = w_y - w_pred(base) (zero alloc)
            for i in 0..m {
                rw_buf[i] = w_y[i] - preds[base_idx][i];
            }
            let Some(factor) = MoreSorensenFactor::from_svd(&j_mat, &rw_buf) else {
                delta *= 0.5;
                continue;
            };
            let ms = factor.solve(delta);
            step_buf.copy_from_slice(ms.step.as_slice());
            let _ = compiled.mapping().clip_step_to_boundary(
                &pts[base_idx],
                &mut step_buf,
                BOUNDARY_STEP_ETA,
            );

            let step_norm = step_buf.iter().map(|s| s * s).sum::<f64>().sqrt();
            if is_step_converged(&step_buf, &pts[base_idx], self.xtol)
                && delta <= min_radius * 100.0
            {
                termination = TerminationReason::StepTolerance;
                break;
            }

            if step_norm <= 1e-14 * delta.max(1.0) {
                delta *= 0.5;
                continue;
            }

            for j in 0..p {
                phi_try[j] = pts[base_idx][j] + step_buf[j];
            }
            nfev += 1;
            let trial_cost = eval_weighted_pred_and_cost_into(
                compiled,
                problem,
                scratch,
                &phi_try,
                &mut pred_try_buf,
            );

            // Identify farthest interpolation point from base_idx for replacement
            let mut far_idx = if base_idx == 0 { 1 } else { 0 };
            let mut max_dist_sq = -1.0_f64;
            for (idx, pt) in pts.iter().enumerate() {
                if idx == base_idx {
                    continue;
                }
                let d2: f64 = pt
                    .iter()
                    .zip(pts[base_idx].iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                if d2 > max_dist_sq {
                    max_dist_sq = d2;
                    far_idx = idx;
                }
            }
            let max_dist = max_dist_sq.max(0.0).sqrt();

            if let Some(cost_try) = trial_cost {
                let actual_red = base_cost - cost_try;
                s_vec.copy_from_slice(&step_buf);
                j_mat.mul_to(&s_vec, &mut js_buf);
                let pred_red = (rw_buf.dot(&js_buf) - 0.5 * js_buf.norm_squared()).max(0.0);

                if actual_red > 0.0 {
                    // Accept trial step into interpolation set (zero-alloc swap into farthest slot)
                    let rho = if pred_red > 1e-300 {
                        actual_red / pred_red
                    } else {
                        1.0
                    };
                    pts[far_idx].copy_from_slice(&phi_try);
                    std::mem::swap(&mut preds[far_idx], &mut pred_try_buf);
                    costs[far_idx] = cost_try;
                    base_idx = far_idx;

                    if rho >= 0.75 && ms.on_boundary {
                        delta = (2.0 * delta).min(1e6);
                    } else if rho < 0.1 {
                        delta = (0.5 * delta).max(min_radius * 0.5);
                    }

                    let tol_scale = base_cost.max(1e-30);
                    if actual_red <= self.ftol * tol_scale
                        && pred_red <= self.ftol * tol_scale
                        && delta <= 1e-3
                    {
                        termination = TerminationReason::CostTolerance;
                        break;
                    }
                    continue;
                }

                // Rejected step: still insert if it improves geometry (closer than farthest point)
                if step_norm < max_dist && max_dist > 2.0 * delta {
                    pts[far_idx].copy_from_slice(&phi_try);
                    std::mem::swap(&mut preds[far_idx], &mut pred_try_buf);
                    costs[far_idx] = cost_try;
                }
            }

            // Geometry improvement step when interpolation set is stale or ill-poised
            if (max_dist > 2.0 * delta || sv_ratio < 1e-6) && nfev < max_evals {
                let dir_norm = worst_dir.norm();
                if dir_norm > 1e-12 {
                    for j in 0..p {
                        phi_try[j] = pts[base_idx][j] + delta * (worst_dir[j] / dir_norm);
                    }
                    nfev += 1;
                    if let Some(c) = eval_weighted_pred_and_cost_into(
                        compiled,
                        problem,
                        scratch,
                        &phi_try,
                        &mut pred_try_buf,
                    ) {
                        pts[far_idx].copy_from_slice(&phi_try);
                        std::mem::swap(&mut preds[far_idx], &mut pred_try_buf);
                        costs[far_idx] = c;
                        if c < costs[base_idx] {
                            base_idx = far_idx;
                        }
                        continue;
                    }
                }
            }

            delta *= 0.5;
        }

        let best_phi = pts[base_idx].clone();
        let mut report = build_report(
            compiled,
            problem,
            scratch,
            best_phi,
            niter,
            nfev,
            0,
            termination,
        )?;
        report.cost_history = cost_history;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Gaussian, Linear};
    use crate::{Model, ParamLinearity, ParamSpec, Weights, dual_component};

    #[test]
    fn dfo_ls_recovers_gaussian_and_rosenbrock_with_zero_jacobian_evals() {
        let g = Gaussian::new("g_");
        let bkg = Linear::new("b_");
        let model = g.clone() + bkg.clone();
        let x: Vec<f64> = (0..40).map(|i| -4.0 + 0.2 * (i as f64)).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| 5.0 * (-0.5 * ((xi - 0.6) / 1.1).powi(2)).exp() + 0.2 * xi + 1.0)
            .collect();
        let mut params = model.make_params().unwrap();
        params.set(g.amplitude(), 3.0).unwrap().min(0.0).unwrap();
        params.set(g.center(), -0.3).unwrap();
        params.set(g.sigma(), 1.8).unwrap().min(0.2).unwrap();
        params.set(bkg.intercept(), 0.5).unwrap();
        params.set(bkg.slope(), 0.0).unwrap();

        let rep = model
            .fit(&params, &x, &y)
            .weights(Weights::Unweighted)
            .solver(DfoLs::default())
            .run()
            .unwrap();
        assert!(rep.converged(), "dfo_ls gaussian failed: {:?}", rep.termination);
        assert!(rep.njev <= 1, "DfoLs uses zero Jacobian evaluations during optimization (only 1 in build_report for covariance), got {}", rep.njev);
        assert!((rep.value(g.amplitude()).unwrap() - 5.0).abs() < 1e-5);
        assert!((rep.value(g.center()).unwrap() - 0.6).abs() < 1e-5);
        assert!((rep.value(g.sigma()).unwrap() - 1.1).abs() < 1e-5);

        // Rosenbrock without derivatives
        let rosen = dual_component!(
            "r_",
            "Rosenbrock",
            [
                ParamSpec::new("x1", -1.2, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 1.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                if (x as usize) == 0 {
                    S::constant(10.0) * (p[1] - p[0] * p[0])
                } else {
                    S::constant(1.0) - p[0]
                }
            }
        );
        let rmod = Model::leaf(rosen);
        let rparams = rmod.make_params().unwrap();
        let rrep = rmod
            .fit(&rparams, &[0.0, 1.0], &[0.0, 0.0])
            .weights(Weights::Unweighted)
            .solver(DfoLs::default().with_max_evals(500))
            .run()
            .unwrap();
        assert!(rrep.converged(), "dfo_ls rosenbrock failed: {:?}", rrep.termination);
        assert!(rrep.njev <= 1);
        assert!(rrep.rss < 1e-10, "dfo_ls rosenbrock rss={:e}", rrep.rss);
    }
}
