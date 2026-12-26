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
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{
    MoreSorensenFactor, TrustRegionScale, TrustRegionStep, add_priors_to_normal_eqs,
    assemble_problem_weighted_system, build_report, eval_linear_ls_norm, eval_problem_cost,
    eval_problem_cost_and_grad, finalize_box_constrained_report, is_step_converged,
    prior_row_count, priors_are_quadratic, scaled_l2_norm,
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
    /// Initial damping parameter $\lambda_0$ for [`TrustRegionStep::NielsenDamping`] (default `1e-3`).
    pub initial_lambda: f64,
    /// Maximum allowed damping parameter before reporting [`TerminationReason::Stagnated`] (default `1e16`).
    pub max_lambda: f64,
    /// Diagonal variable-scaling policy (default [`TrustRegionScale::Isotropic`]).
    pub scale: TrustRegionScale,
    /// Trust-region step strategy (default [`TrustRegionStep::MoreSorensen`]).
    pub step_strategy: TrustRegionStep,
    /// Optional explicit initial trust-region radius $\Delta_0$ for [`TrustRegionStep::MoreSorensen`].
    /// When `None`, initialized automatically to $\max(\|D x_0\|_2, 1.0)$.
    pub initial_radius: Option<f64>,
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
            scale: TrustRegionScale::Isotropic,
            step_strategy: TrustRegionStep::MoreSorensen,
            initial_radius: None,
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

    /// Set the diagonal variable-scaling policy ([`TrustRegionScale::Isotropic`] or [`TrustRegionScale::Jacobian`]).
    pub const fn with_scale(mut self, scale: TrustRegionScale) -> Self {
        self.scale = scale;
        self
    }

    /// Set the trust-region step computation strategy ([`TrustRegionStep::MoreSorensen`] or [`TrustRegionStep::NielsenDamping`]).
    pub const fn with_step_strategy(mut self, step_strategy: TrustRegionStep) -> Self {
        self.step_strategy = step_strategy;
        self
    }

    /// Set an explicit initial trust-region radius $\Delta_0 > 0$ for [`TrustRegionStep::MoreSorensen`].
    pub const fn with_initial_radius(mut self, radius: f64) -> Self {
        self.initial_radius = Some(radius);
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
            cand = 2.0f64 * lo[j] + -cand;
        } else if hi[j].is_finite() && cand > hi[j] {
            cand = 2.0f64 * hi[j] + -cand;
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
        let n_eff_priors = count_effective_prior_terms(problem.priors);
        if m + n_eff_priors < p {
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

        let quad_priors = priors_are_quadratic(problem.priors);
        let n_prior_rows = if quad_priors {
            prior_row_count(problem.priors)
        } else {
            0
        };
        let n_rows = m + n_prior_rows;

        let mut jw_mat = DMatrix::<f64>::zeros(n_rows, p);
        let mut rw_vec = DVector::<f64>::zeros(n_rows);
        let mut aug_mat = if quad_priors {
            DMatrix::<f64>::zeros(n_rows + p, p)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let mut aug_rhs = if quad_priors {
            DVector::<f64>::zeros(n_rows + p)
        } else {
            DVector::<f64>::zeros(0)
        };
        let mut h_mat = DMatrix::<f64>::zeros(p, p);
        let mut a_mat = DMatrix::<f64>::zeros(p, p);
        let mut scaled_rhs = DVector::<f64>::zeros(p);

        let mut lambda = self.initial_lambda;
        let mut nu = 2.0_f64;
        let mut delta: Option<f64> = self
            .initial_radius
            .filter(|r| r.is_finite() && *r > 0.0);
        let mut jw_scaled = if self.step_strategy == TrustRegionStep::MoreSorensen && quad_priors {
            DMatrix::<f64>::zeros(n_rows, p)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let geodesic_eligible = quad_priors
            && problem.objective == Objective::LeastSquares
            && problem.loss.is_linear()
            && problem.priors.is_empty();
        let linear_ls_norm_mode =
            geodesic_eligible && problem.cov_cholesky.is_none();
        let mut r_pred_buf = if self.step_strategy == TrustRegionStep::MoreSorensen
            && linear_ls_norm_mode
        {
            vec![0.0_f64; n_rows]
        } else {
            Vec::new()
        };
        let mut ra_vec = if self.step_strategy == TrustRegionStep::MoreSorensen && geodesic_eligible
        {
            DVector::<f64>::zeros(n_rows)
        } else {
            DVector::<f64>::zeros(0)
        };
        let mut ga_rhs = if self.step_strategy == TrustRegionStep::MoreSorensen && geodesic_eligible
        {
            DVector::<f64>::zeros(p)
        } else {
            DVector::<f64>::zeros(0)
        };
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut init_grad_norm: Option<f64> = None;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        for iter in 0..self.max_iter {
            niter = iter + 1;

            let _ = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &x)?;
            nfev += 1;
            njev += 1;

            let (cost, grad, large_scale, r_norm_exact, j_max_scale) = if quad_priors {
                let c = assemble_problem_weighted_system(
                    &raw_scratch.reg_vals[..m],
                    &raw_scratch.reg_jacs[..m * p],
                    problem,
                    &raw_compiled,
                    &raw_scratch,
                    &mut jw_mat,
                    &mut rw_vec,
                )?;
                let j_max = jw_mat
                    .iter()
                    .copied()
                    .map(f64::abs)
                    .fold(0.0_f64, f64::max);
                let r_max = rw_vec
                    .iter()
                    .copied()
                    .map(f64::abs)
                    .fold(0.0_f64, f64::max);
                if !j_max.is_finite() || !r_max.is_finite() {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let use_scaled_norm = self.step_strategy == TrustRegionStep::MoreSorensen
                    && linear_ls_norm_mode
                    && (!c.is_finite() || c > 1e280 || j_max > 1e140 || r_max > 1e140);
                if use_scaled_norm {
                    let rn = scaled_l2_norm(rw_vec.as_slice());
                    if !rn.is_finite() {
                        return Err(FitError::NonFiniteEvaluation);
                    }
                    let inv_j = if j_max > 0.0 { 1.0 / j_max } else { 0.0 };
                    let inv_r = if rn > 0.0 { 1.0 / rn } else { 0.0 };
                    let mut g_unit = DVector::<f64>::zeros(p);
                    for col in 0..p {
                        let mut dot = 0.0_f64;
                        for i in 0..n_rows {
                            dot += (jw_mat[(i, col)] * inv_j) * (rw_vec[i] * inv_r);
                        }
                        g_unit[col] = dot;
                    }
                    (c, g_unit, true, rn, j_max)
                } else {
                    let g = jw_mat.transpose() * &rw_vec;
                    let rn = if c > 1e-300 { (2.0 * c).sqrt() } else { 0.0 };
                    (c, g, false, rn, 1.0)
                }
            } else {
                let no_prior_problem = FitProblem {
                    priors: &[],
                    ..problem.clone()
                };
                let mut c = assemble_problem_weighted_system(
                    &raw_scratch.reg_vals[..m],
                    &raw_scratch.reg_jacs[..m * p],
                    &no_prior_problem,
                    &raw_compiled,
                    &raw_scratch,
                    &mut jw_mat,
                    &mut rw_vec,
                )?;
                h_mat = jw_mat.transpose() * &jw_mat;
                let mut g = jw_mat.transpose() * &rw_vec;
                c += add_priors_to_normal_eqs(
                    problem.priors,
                    &raw_compiled,
                    &raw_scratch,
                    &mut h_mat,
                    &mut g,
                )?;
                let rn = if c > 1e-300 { (2.0 * c).sqrt() } else { 0.0 };
                (c, g, false, rn, 1.0)
            };

            // Descent RHS grad = -nabla E(x) (or unit-scaled descent direction in large_scale mode)
            for j in 0..p {
                g_min[j] = -grad[j];
            }

            // Column norms and KKT projected-gradient cosine optimality check
            let r_norm = r_norm_exact;
            let mut max_kkt_cos = 0.0_f64;
            let mut max_kkt_grad = 0.0_f64;
            for j in 0..p {
                let col_norm = if large_scale {
                    scaled_l2_norm(jw_mat.column(j).as_slice())
                } else if quad_priors {
                    jw_mat.column(j).norm()
                } else {
                    h_mat[(j, j)].max(0.0).sqrt()
                };
                match self.scale {
                    TrustRegionScale::Isotropic => {
                        diag_scale[j] = 1.0;
                    }
                    TrustRegionScale::Jacobian => {
                        if iter == 0 {
                            diag_scale[j] = if col_norm > 1e-30 { col_norm } else { 1.0 };
                        } else if col_norm > 1e-30 {
                            diag_scale[j] = diag_scale[j].max(col_norm).min(col_norm * 1e6);
                        }
                    }
                }
                let at_lo = lo[j].is_finite()
                    && x[j] <= 1e-15f64 * lo[j].abs().max(1.0) + lo[j]
                    && g_min[j] >= 0.0;
                let at_hi = hi[j].is_finite()
                    && x[j] >= 1e-15f64 * -hi[j].abs().max(1.0) + hi[j]
                    && g_min[j] <= 0.0;
                if !(at_lo || at_hi) {
                    if !large_scale {
                        max_kkt_grad = max_kkt_grad.max(grad[j].abs());
                        if cost > 1e-300 && col_norm > 1e-300 {
                            max_kkt_cos = max_kkt_cos.max(grad[j].abs() / (col_norm * r_norm));
                        }
                    } else if r_norm > 0.0 && col_norm > 0.0 && j_max_scale > 0.0 {
                        let col_unit = col_norm / j_max_scale;
                        if col_unit > 0.0 {
                            max_kkt_cos = max_kkt_cos.max(grad[j].abs() / col_unit);
                        }
                    }
                }
            }
            let g0_scale = if !large_scale {
                *init_grad_norm.get_or_insert(max_kkt_grad)
            } else {
                1.0
            };
            let cost_display = if cost.is_finite() { cost } else { f64::MAX };
            if problem.record_history {
                cost_history.push(cost_display);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost: cost_display,
                    grad_norm: max_kkt_cos,
                    lambda,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if max_kkt_cos <= self.gtol
                || (!large_scale && iter > 0 && max_kkt_grad <= self.gtol * g0_scale.min(1.0))
            {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            coleman_li_scaling(&x, &g_min, &lo, &hi, &mut v_cl, &mut jv_cl);

            let mut eff_scale = vec![1.0_f64; p];
            for j in 0..p {
                let at_lo = lo[j].is_finite()
                    && x[j] <= 1e-15f64 * lo[j].abs().max(1.0) + lo[j]
                    && g_min[j] >= 0.0;
                let at_hi = hi[j].is_finite()
                    && x[j] >= 1e-15f64 * -hi[j].abs().max(1.0) + hi[j]
                    && g_min[j] <= 0.0;
                if at_lo || at_hi {
                    eff_scale[j] = 0.0;
                } else {
                    let s_cl = v_cl[j].clamp(1e-2, 1.0).sqrt();
                    eff_scale[j] = s_cl / diag_scale[j];
                }
            }

            let mut accepted = false;
            if self.step_strategy == TrustRegionStep::MoreSorensen {
                // Initialize trust-region radius on first iteration: max(||D x0||_2, 1.0)
                let cur_delta = delta.get_or_insert_with(|| {
                    let x_norm = (0..p)
                        .map(|j| (diag_scale[j] * x[j]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    if x_norm.is_finite() && x_norm > 0.0 {
                        x_norm
                    } else {
                        1.0
                    }
                });

                let mut has_cl_curv = false;
                let mut cl_curv = vec![0.0_f64; p];
                for j in 0..p {
                    // Exact derivative of v_eff = v_cl.clamp(1e-2, 1.0) is nonzero only
                    // inside the transition band (1e-2, 1.0) next to a finite bound.
                    if !large_scale && v_cl[j] > 1e-2 && v_cl[j] < 1.0 {
                        let cc = (g_min[j].abs() * jv_cl[j].abs())
                            / (diag_scale[j] * diag_scale[j]).max(1e-60);
                        if cc > 0.0 {
                            has_cl_curv = true;
                            cl_curv[j] = cc;
                        }
                    }
                }

                // Factor once per outer iteration; inner radius reductions run O(p) scalar solves.
                let factor = if quad_priors && !has_cl_curv {
                    for c in 0..p {
                        let sc = eff_scale[c];
                        for i in 0..n_rows {
                            jw_scaled[(i, c)] = jw_mat[(i, c)] * sc;
                        }
                    }
                    MoreSorensenFactor::from_svd(&jw_scaled, &rw_vec)
                } else {
                    if quad_priors {
                        h_mat = jw_mat.transpose() * &jw_mat;
                    }
                    for r in 0..p {
                        let sr = eff_scale[r];
                        scaled_rhs[r] = grad[r] * sr;
                        for c in 0..p {
                            a_mat[(r, c)] = h_mat[(r, c)] * sr * eff_scale[c];
                        }
                        a_mat[(r, r)] += cl_curv[r];
                    }
                    MoreSorensenFactor::from_symmetric(&a_mat, &scaled_rhs)
                }
                .ok_or(FitError::NonFiniteEvaluation)?;

                let mut d_hat = DVector::<f64>::zeros(p);
                for _inner in 0..64 {
                    if !cur_delta.is_finite() || *cur_delta <= 1e-30 {
                        break;
                    }
                    let ms = factor.solve(*cur_delta);
                    for j in 0..p {
                        d_hat[j] = ms.step[j] * eff_scale[j];
                    }

                    // Transtrum–Sethna (2012) geodesic acceleration along curved canyons:
                    // cancel the exact second-order directional derivative 0.5 * f_vv using
                    // the existing Moré–Sorensen factorization at zero refactorization cost.
                    let mut used_geodesic = false;
                    if geodesic_eligible && ms.on_boundary {
                        let v_norm = ms.step.norm();
                        if v_norm > 0.0
                            && let Ok(Some(_)) = raw_compiled.eval_directional_d2(
                                &mut raw_scratch,
                                problem.x,
                                &x,
                                d_hat.as_slice(),
                            )
                        {
                            nfev += 1;
                            let f_vv = &raw_scratch.fd_plus[..m];
                            let rhs_ok = if let Some(l) = problem.cov_cholesky {
                                let fvv_vec = DVector::from_column_slice(f_vv);
                                l.solve_lower_triangular(&fvv_vec).is_some_and(|z_vv| {
                                    for i in 0..m {
                                        ra_vec[i] = -0.5 * z_vv[i];
                                    }
                                    true
                                })
                            } else {
                                for i in 0..m {
                                    let swi = problem.sqrt_weights.map_or(1.0, |sw| sw[i]);
                                    ra_vec[i] = -0.5 * swi * f_vv[i];
                                }
                                true
                            };
                            if rhs_ok {
                                for i in m..n_rows {
                                    ra_vec[i] = 0.0;
                                }
                                let a_scaled = if !has_cl_curv {
                                    factor.solve_damped_residual(ms.alpha_norm, &ra_vec)
                                } else {
                                    ga_rhs.gemv_tr(1.0, &jw_mat, &ra_vec, 0.0);
                                    for j in 0..p {
                                        ga_rhs[j] *= eff_scale[j];
                                    }
                                    factor.solve_damped_rhs(ms.alpha_norm, &ga_rhs)
                                };
                                if let Some(a_s) = a_scaled {
                                    let a_norm = a_s.norm();
                                    if a_norm.is_finite() && a_norm <= 0.75 * v_norm {
                                        for j in 0..p {
                                            d_hat[j] += a_s[j] * eff_scale[j];
                                        }
                                        used_geodesic = true;
                                    }
                                }
                            }
                        }
                    }

                    let mut crossed = false;
                    for j in 0..p {
                        let raw = x[j] + d_hat[j];
                        let clamped = raw.clamp(lo[j], hi[j]);
                        if (raw - clamped).abs() > 0.0 {
                            crossed = true;
                        }
                        x_proj[j] = clamped;
                    }

                    let eval_cand =
                        |cand: &[f64], sc: &mut EvalScratch, nfev: &mut usize| -> Option<f64> {
                            *nfev += 1;
                            let _ = raw_compiled.eval(sc, problem.x, cand).ok()?;
                            if large_scale {
                                eval_linear_ls_norm(
                                    &sc.reg_vals[..m],
                                    problem.y,
                                    problem.sqrt_weights,
                                )
                                .ok()
                            } else {
                                eval_problem_cost(&sc.reg_vals[..m], problem, &raw_compiled, sc)
                                    .ok()
                            }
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
                        let cur_metric = if large_scale { r_norm } else { cost };
                        if let Some(c_try) = best_cost
                            && c_try < cur_metric
                        {
                            x.copy_from_slice(best_cand);
                        }
                        termination = TerminationReason::StepTolerance;
                        accepted = true;
                        break;
                    }

                    let s_scaled_norm = if crossed {
                        (0..p)
                            .map(|j| {
                                let sc = eff_scale[j];
                                if sc > 1e-300 {
                                    (step_buf[j] / sc).powi(2)
                                } else {
                                    0.0
                                }
                            })
                            .sum::<f64>()
                            .sqrt()
                    } else {
                        ms.step.norm()
                    };

                    let Some(cost_try) = best_cost else {
                        *cur_delta = (0.25 * cur_delta.min(s_scaled_norm.max(1e-30))).max(1e-30);
                        continue;
                    };

                    if large_scale {
                        // Overflow-free relative reduction on ||r||_2 instead of ||r||_2^2.
                        if cost_try < r_norm && r_norm > 0.0 {
                            let r_ratio = cost_try / r_norm;
                            let actual_rel = (1.0 - r_ratio) * (1.0 + r_ratio);
                            let inv_rn = 1.0 / r_norm;
                            for i in 0..n_rows {
                                let mut js_i = 0.0_f64;
                                for c in 0..p {
                                    js_i += (jw_mat[(i, c)] * inv_rn) * step_buf[c];
                                }
                                r_pred_buf[i] = rw_vec[i] * inv_rn - js_i;
                            }
                            let pred_ratio = scaled_l2_norm(&r_pred_buf);
                            let pred_rel = if pred_ratio.is_finite() {
                                (1.0 - pred_ratio) * (1.0 + pred_ratio)
                            } else {
                                0.0
                            };
                            let rho = if pred_rel > 0.0 {
                                actual_rel / pred_rel
                            } else {
                                1.0
                            };
                            x.copy_from_slice(best_cand);
                            if rho < 0.25 {
                                *cur_delta = (0.25 * s_scaled_norm).max(1e-30);
                            } else if rho > 0.75 && ms.on_boundary {
                                *cur_delta = cur_delta.max(2.0 * s_scaled_norm).min(1e100);
                            }
                            accepted = true;

                            if actual_rel <= self.ftol
                                && pred_rel.abs() <= self.ftol
                                && rho <= 2.0
                            {
                                termination = TerminationReason::CostTolerance;
                            }
                            break;
                        }
                    } else {
                        let actual_red = cost - cost_try;
                        let pred_red = if used_geodesic && !crossed && ms.pred_red > 0.0 {
                            ms.pred_red
                        } else {
                            let s_vec = DVector::from_column_slice(&step_buf);
                            let quad_term = if quad_priors {
                                let js = &jw_mat * &s_vec;
                                js.norm_squared()
                            } else {
                                s_vec.dot(&(&h_mat * &s_vec))
                            };
                            0.5f64 * -quad_term + grad.dot(&s_vec)
                        };

                        if actual_red > 0.0 {
                            let rho = if pred_red > 0.0 {
                                actual_red / pred_red
                            } else {
                                1.0
                            };
                            x.copy_from_slice(best_cand);
                            if rho < 0.25 {
                                *cur_delta = (0.25 * s_scaled_norm).max(1e-30);
                            } else if rho > 0.75 && ms.on_boundary {
                                *cur_delta = cur_delta.max(2.0 * s_scaled_norm).min(1e100);
                            }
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
                    }

                    *cur_delta = (0.25 * cur_delta.min(s_scaled_norm.max(1e-30))).max(1e-30);
                }
            } else {
            for _inner in 0..64 {
                if lambda > self.max_lambda {
                    break;
                }

                let mut d_hat = if quad_priors {
                    let sqrt_lam = lambda.sqrt();
                    for c in 0..p {
                        let sc = eff_scale[c];
                        for i in 0..n_rows {
                            aug_mat[(i, c)] = jw_mat[(i, c)] * sc;
                        }
                        let cl_curv = (g_min[c].abs() * jv_cl[c].abs())
                            / (diag_scale[c] * diag_scale[c]).max(1e-60);
                        let diag_damp = (lambda + cl_curv).max(0.0).sqrt().max(sqrt_lam);
                        for r in 0..p {
                            aug_mat[(n_rows + r, c)] = if r == c { diag_damp } else { 0.0 };
                        }
                    }
                    for i in 0..n_rows {
                        aug_rhs[i] = rw_vec[i];
                    }
                    for r in 0..p {
                        aug_rhs[n_rows + r] = 0.0;
                    }

                    let qr = aug_mat.clone().qr();
                    let r_tri = qr.r();
                    let mut qt_rhs = aug_rhs.clone();
                    qr.q_tr_mul(&mut qt_rhs);
                    let qt_top = qt_rhs.rows(0, p).into_owned();
                    let Some(dh) = r_tri
                        .solve_upper_triangular(&qt_top)
                        .filter(|v| v.iter().all(|z| z.is_finite()))
                    else {
                        lambda *= nu;
                        nu *= 2.0;
                        continue;
                    };
                    dh
                } else {
                    for r in 0..p {
                        let sr = eff_scale[r];
                        scaled_rhs[r] = grad[r] * sr;
                        for c in 0..p {
                            a_mat[(r, c)] = h_mat[(r, c)] * sr * eff_scale[c];
                        }
                        let cl_curv = (g_min[r].abs() * jv_cl[r].abs())
                            / (diag_scale[r] * diag_scale[r]).max(1e-60);
                        a_mat[(r, r)] += (lambda + cl_curv).max(lambda);
                    }
                    if !a_mat.iter().all(|v| v.is_finite()) {
                        return Err(FitError::NonFiniteEvaluation);
                    }
                    let svd = a_mat.clone().svd(true, true);
                    let Ok(dh) = svd.solve(&scaled_rhs, 1e-14) else {
                        lambda *= nu;
                        nu *= 2.0;
                        continue;
                    };
                    dh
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
                    let _ = raw_compiled.eval(sc, problem.x, cand).ok()?;
                    eval_problem_cost(&sc.reg_vals[..m], problem, &raw_compiled, sc).ok()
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
                // m(0) - m(s) = grad^T s - 0.5 s^T H s
                let s_vec = DVector::from_column_slice(&step_buf);
                let quad_term = if quad_priors {
                    let js = &jw_mat * &s_vec;
                    js.norm_squared()
                } else {
                    s_vec.dot(&(&h_mat * &s_vec))
                };
                let pred_red = 0.5f64 * -quad_term + grad.dot(&s_vec);

                if actual_red > 0.0 {
                    let rho = if pred_red > 0.0 {
                        actual_red / pred_red
                    } else {
                        1.0
                    };
                    x.copy_from_slice(best_cand);
                    let factor = (1.0 - (2.0f64 * rho + -1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-30);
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

        // Recompute exact minimization gradient at final x for KKT active-bound covariance projection
        drop(eval_problem_cost_and_grad(
            &raw_scratch.reg_vals[..m],
            &raw_scratch.reg_jacs[..m * p],
            problem,
            &raw_compiled,
            &raw_scratch,
            &mut g_min,
        ));
        finalize_box_constrained_report(
            &mut report,
            &free_names,
            &lo,
            &hi,
            &x,
            &g_min,
            &raw_scratch,
        );
        report.cost_history = cost_history;

        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use crate::expr::Model;
    use crate::models::Linear;
    use crate::params::{Parameter, Parameters};
    use crate::prior::Prior;

    use super::Trf;

    /// Regression: huge coordinates near `1e188` overflow the normal matrix `J^T J` to `inf`
    /// on the non-quadratic-prior path so the damped scaled TRF system contains non-finite
    /// entries; TRF must return `Err(FitError::NonFiniteEvaluation)` instead of panicking inside
    /// nalgebra's SVD.
    #[test]
    fn overflowing_damped_system_returns_error_instead_of_panicking() {
        let x = [1.0, 2.0, -6.0e187, 5.0e187];
        let y = [1.0, 2.0, 3.0, 4.0];
        let model = Model::leaf(Linear::new("l_"));
        let mut params = Parameters::new();
        let mut slope = Parameter::new("l_slope", 0.0);
        slope.bounds(-10.0, 10.0).expect("valid bounds");
        let mut intercept = Parameter::new("l_intercept", 1.0);
        intercept.bounds(-10.0, 10.0).expect("valid bounds");
        params.insert(slope).expect("distinct");
        params.insert(intercept).expect("distinct");

        let solver = Trf {
            max_iter: 5,
            ..Trf::default()
        };
        let res = model
            .fit(&params, &x, &y)
            .prior(Prior::StudentT {
                param: "l_intercept".into(),
                mean: 1.0,
                scale: 1.0,
                nu: 3.0,
            })
            .solver(solver)
            .run();
        assert!(
            matches!(res, Err(crate::error::FitError::NonFiniteEvaluation)),
            "expected NonFiniteEvaluation on overflowing TRF damped system, got {res:?}"
        );
    }

    #[test]
    fn powell_singular_converges_without_stalling_at_singular_jacobian() {
        use crate::{ParamLinearity, ParamSpec, dual_component};

        // Powell Singular (MGH #13): Jacobian is rank-deficient at the global optimum x* = 0.
        let comp = dual_component!(
            "ps_",
            "PowellSingular",
            [
                ParamSpec::new("x1", 3.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", -1.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x3", 0.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x4", 1.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let idx = x as usize;
                match idx {
                    0 => p[0] + S::constant(10.0) * p[1],
                    1 => S::constant(5.0_f64.sqrt()) * (p[2] - p[3]),
                    2 => {
                        let d = p[1] - S::constant(2.0) * p[2];
                        d * d
                    }
                    _ => {
                        let d = p[0] - p[3];
                        S::constant(10.0_f64.sqrt()) * d * d
                    }
                }
            }
        );
        let model = Model::leaf(comp);
        let params = model.make_params().unwrap();
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [0.0; 4];

        let rep = model
            .fit(&params, &x, &y)
            .solver(Trf::default().with_max_iter(500))
            .run()
            .unwrap();
        assert!(
            rep.converged(),
            "expected Trf to converge on PowellSingular, got {:?} (niter={}, rss={:e})",
            rep.termination,
            rep.niter,
            rep.rss
        );
        assert!(rep.rss < 1e-12, "expected rss < 1e-12, got {:e}", rep.rss);
    }

    #[test]
    fn trf_more_sorensen_isotropic_solves_chebyquad_10x_and_bounded_brown_dennis() {
        use crate::{ParamLinearity, ParamSpec, dual_component};

        // 1. Chebyquad (MGH #35, n=m=8) from 10x stretched start (f* ~ 3.5169e-3)
        let cheby = dual_component!(
            "cq_",
            "Chebyquad8",
            [
                ParamSpec::new("x1", 10.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 20.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x3", 30.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x4", 40.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x5", 50.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x6", 60.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x7", 70.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x8", 80.0 / 9.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
            let idx = x as usize;
            let deg = idx + 1;
            let mut sum = S::constant(0.0);
            for &pj in p {
                let z = S::constant(2.0) * pj - S::constant(1.0);
                let mut t_prev = S::constant(1.0);
                let mut t_curr = z;
                for _ in 1..deg {
                    let next = S::constant(2.0) * z * t_curr - t_prev;
                    t_prev = t_curr;
                    t_curr = next;
                }
                sum += t_curr;
            }
            let integral = if deg.is_multiple_of(2) {
                -1.0 / ((deg * deg - 1) as f64)
            } else {
                0.0
            };
            sum / S::constant(8.0) - S::constant(integral)
        });
        let cheby_model = Model::leaf(cheby);
        let cheby_params = cheby_model.make_params().unwrap();
        let cx: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let cy = vec![0.0; 8];
        let crep = cheby_model
            .fit(&cheby_params, &cx, &cy)
            .solver(Trf::default().with_max_iter(500))
            .run()
            .unwrap();
        assert!(crep.converged(), "Chebyquad[10x] failed: {:?}", crep.termination);
        assert!(
            (crep.rss - 3.516_873_725_68e-3).abs() < 1e-6,
            "Chebyquad[10x] rss={:e}",
            crep.rss
        );

        // 2. Bounded Brown-Dennis (MGH #16, x1 >= 0 active, f* ~ 2.1096e5)
        let bd = dual_component!(
            "bd_",
            "BrownDennis",
            [
                ParamSpec::new("x1", 25.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 5.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x3", -5.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x4", -1.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let t = (x + 1.0) / 5.0;
                let a = p[0] + p[1] * S::constant(t) - S::constant(t.exp());
                let b = p[2] + p[3] * S::constant(t.sin()) - S::constant(t.cos());
                a * a + b * b
            }
        );
        let bd_model = Model::leaf(bd.clone());
        let mut bd_params = bd_model.make_params().unwrap();
        bd_params.set(bd.param("x1"), 25.0).unwrap().bounds(0.0, 50.0).unwrap();
        bd_params.set(bd.param("x2"), 5.0).unwrap().bounds(-50.0, 50.0).unwrap();
        bd_params.set(bd.param("x3"), -5.0).unwrap().bounds(-50.0, 50.0).unwrap();
        bd_params.set(bd.param("x4"), -1.0).unwrap().bounds(-50.0, 50.0).unwrap();
        let bx: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let by = vec![0.0; 20];
        let brep = bd_model
            .fit(&bd_params, &bx, &by)
            .solver(Trf::default().with_max_iter(500))
            .run()
            .unwrap();
        assert!(brep.converged(), "BrownDennis bounded failed: {:?}", brep.termination);
        assert!(brep.rss <= 2.11e5, "BrownDennis bounded rss={:e}", brep.rss);
        assert!(brep.at_boundary.iter().any(|n| n == "bd_x1"));
    }

    #[test]
    fn trf_geodesic_acceleration_solves_bard_100x_and_powell_badly_scaled_100x() {
        use crate::{ParamLinearity, ParamSpec, dual_component};

        // Bard (MGH #08) from 100x stretched start (f* ~ 8.214877e-3)
        const BARD_Y: [f64; 15] = [
            0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96, 1.34, 2.10,
            4.39,
        ];
        let bard = dual_component!(
            "bd8_",
            "Bard",
            [
                ParamSpec::new("x1", 100.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 100.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x3", 100.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let u = x + 1.0;
                let v = 16.0 - u;
                let w = u.min(v);
                p[0] + S::constant(u) / (S::constant(v) * p[1] + S::constant(w) * p[2])
            }
        );
        let bmod = Model::leaf(bard);
        let bparams = bmod.make_params().unwrap();
        let bx: Vec<f64> = (0..15).map(|i| i as f64).collect();
        let brep = bmod
            .fit(&bparams, &bx, &BARD_Y)
            .solver(Trf::default().with_max_iter(500))
            .run()
            .unwrap();
        assert!(brep.converged(), "Bard[100x] failed: {:?}", brep.termination);
        assert!(
            (brep.rss - 8.214_877_306_58e-3).abs() < 1e-6,
            "Bard[100x] rss={:e}",
            brep.rss
        );

        // Powell Badly Scaled (MGH #03) from 100x start [0.0, 100.0]
        let pbs = dual_component!(
            "pbs_",
            "PowellBadlyScaled",
            [
                ParamSpec::new("x1", 0.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 100.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                if (x as usize) == 0 {
                    S::constant(1.0e4) * p[0] * p[1] - S::constant(1.0)
                } else {
                    (-p[0]).exp() + (-p[1]).exp() - S::constant(1.0001)
                }
            }
        );
        let pmod = Model::leaf(pbs);
        let pparams = pmod.make_params().unwrap();
        let prep = pmod
            .fit(&pparams, &[0.0, 1.0], &[0.0, 0.0])
            .solver(Trf::default().with_max_iter(500))
            .run()
            .unwrap();
        assert!(
            prep.converged() && prep.rss < 1e-7,
            "PowellBadlyScaled[100x] failed: term={:?}, rss={:e}",
            prep.termination,
            prep.rss
        );
    }

    #[test]
    fn trf_dnrm2_scaling_solves_jennrich_sampson_100x_without_squaring_overflow() {
        use crate::{ParamLinearity, ParamSpec, dual_component};

        // Jennrich-Sampson (MGH #06) from 100x start [30, 40]: initial |r_10| = exp(400) ~ 5.2e173,
        // whose square overflows f64::MAX, yet all residuals and Jacobian entries are finite f64.
        let js = dual_component!(
            "js_",
            "JennrichSampson",
            [
                ParamSpec::new("x1", 30.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 40.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let i = x + 1.0;
                S::constant(2.0 + 2.0 * i) - (S::constant(i) * p[0]).exp() - (S::constant(i) * p[1]).exp()
            }
        );
        let model = Model::leaf(js);
        let params = model.make_params().unwrap();
        let x: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let y = vec![0.0; 10];
        let rep = model
            .fit(&params, &x, &y)
            .record_history(true)
            .solver(Trf::default().with_max_iter(600))
            .run()
            .unwrap();
        assert!(rep.converged(), "JennrichSampson[100x] failed: {:?}", rep.termination);
        assert!(
            (rep.rss - 124.362_182_355_614_74).abs() < 1e-4,
            "JennrichSampson[100x] rss={:e}",
            rep.rss
        );
        assert!(
            rep.cost_history.iter().all(|c| c.is_finite()),
            "cost_history must remain finite even across large_scale iterations"
        );
    }
}
