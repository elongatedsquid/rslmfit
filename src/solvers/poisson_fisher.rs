//! Damped Fisher-Scoring Trust-Region solver for exact Poisson Cash deviance
//! ($C$-statistic):
//!
//! $$C(\theta) = 2 \sum_{i=1}^m \left[f_i(\theta) - y_i - y_i \ln\!\left(\frac{f_i(\theta)}{y_i}\right)\right]$$
//!
//! Eliminates Neyman $\chi^2$ downward net-area bias on low-count spectra
//! (0–10 counts/bin) while converging at Gauss-Newton speed using the expected
//! Fisher Information Matrix $\mathbf{F} = \mathbf{J}^T \operatorname{diag}(1/f_i)\mathbf{J}$.

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{
    MoreSorensenFactor, add_priors_to_normal_eqs, assemble_poisson_fisher_masked,
    assemble_problem_weighted_system, assemble_wstat_fisher_masked, build_report,
    cash_deviance_masked, is_step_converged, prior_row_count, priors_are_quadratic,
    scaled_gradient_cos_norm, wstat_deviance_masked,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Minimum fraction of the current distance to a finite bound that one step must preserve.
const BOUNDARY_STEP_ETA: f64 = 0.1;

/// Damped Fisher-scoring trust-region solver for [`Objective::PoissonCash`] and [`Objective::PoissonWStat`].
#[derive(Debug, Clone)]
pub struct PoissonFisher {
    /// Maximum number of outer Fisher-scoring iterations (default `300`).
    pub max_iter: usize,
    /// Relative deviance change stopping tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// Scaled gradient cosine-norm stopping tolerance (default `1e-10`).
    pub gtol: f64,
    /// Initial Levenberg-Marquardt damping factor $\lambda_0$ (default `1e-3`).
    pub initial_lambda: f64,
    /// Maximum allowed damping factor before reporting [`TerminationReason::Stagnated`] (default `1e16`).
    pub max_lambda: f64,
}

impl Default for PoissonFisher {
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

impl PoissonFisher {
    /// Set the maximum number of outer iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the relative deviance (`ftol`), step (`xtol`), and gradient (`gtol`) stopping tolerances.
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64, gtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self.gtol = gtol;
        self
    }

    pub(crate) fn solve_from_phi<X: Copy + Send + Sync + 'static>(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
        initial_phi: &[f64],
    ) -> Result<FitReport<X>> {
        if !matches!(
            problem.objective,
            Objective::PoissonCash | Objective::PoissonWStat { .. }
        ) {
            return Err(FitError::IncompatibleObjective {
                solver: "PoissonFisher",
                objective: problem.objective.name(),
            });
        }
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

        let quad_priors = priors_are_quadratic(problem.priors);
        let n_prior_rows = if quad_priors {
            prior_row_count(problem.priors)
        } else {
            0
        };
        let n_rows = m + n_prior_rows;

        let mut phi = initial_phi.to_vec();
        let mut phi_try = vec![0.0_f64; p];
        let mut diag_scale = vec![0.0_f64; p];
        let mut phys_scale = vec![0.0_f64; p];
        let mut dtheta_dphi = vec![1.0_f64; p];
        let mut jw_mat = if quad_priors {
            DMatrix::<f64>::zeros(n_rows, p)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let mut rw_vec = if quad_priors {
            DVector::<f64>::zeros(n_rows)
        } else {
            DVector::<f64>::zeros(0)
        };
        let mut jw_scaled = if quad_priors {
            DMatrix::<f64>::zeros(n_rows, p)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let mut f_mat = if quad_priors {
            DMatrix::<f64>::zeros(0, 0)
        } else {
            DMatrix::<f64>::zeros(p, p)
        };
        let mut a_mat = if quad_priors {
            DMatrix::<f64>::zeros(0, 0)
        } else {
            DMatrix::<f64>::zeros(p, p)
        };
        let mut score = DVector::<f64>::zeros(p);
        let mut scaled_score = DVector::<f64>::zeros(p);
        let mut dphi = DVector::<f64>::zeros(p);

        let mut lambda = self.initial_lambda;
        let mut nu = 2.0_f64;
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        for iter in 0..self.max_iter {
            niter = iter + 1;

            let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
            nfev += 1;
            njev += 1;

            let cost = if quad_priors {
                let c = assemble_problem_weighted_system(
                    &scratch.reg_vals[..m],
                    &scratch.reg_jacs[..m * p],
                    problem,
                    compiled,
                    scratch,
                    &mut jw_mat,
                    &mut rw_vec,
                )?;
                score.gemv_tr(1.0, &jw_mat, &rw_vec, 0.0);
                c
            } else {
                let mut c = match &problem.objective {
                    Objective::PoissonWStat {
                        bg_counts,
                        exposure_ratio,
                    } => assemble_wstat_fisher_masked(
                        &scratch.reg_vals[..m],
                        &scratch.reg_jacs[..m * p],
                        problem.y,
                        bg_counts,
                        *exposure_ratio,
                        problem.sqrt_weights,
                        &mut f_mat,
                        &mut score,
                    )?,
                    _ => assemble_poisson_fisher_masked(
                        &scratch.reg_vals[..m],
                        &scratch.reg_jacs[..m * p],
                        problem.y,
                        problem.sqrt_weights,
                        &mut f_mat,
                        &mut score,
                    )?,
                };
                if !problem.priors.is_empty() {
                    c += add_priors_to_normal_eqs(
                        problem.priors,
                        compiled,
                        scratch,
                        &mut f_mat,
                        &mut score,
                    )?;
                }
                c
            };

            if !cost.is_finite() || !score.iter().all(|v| v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }

            compiled
                .mapping()
                .latent_jacobian_diag(&phi, &mut dtheta_dphi);
            let r_norm = if cost > 1e-300 {
                (2.0 * cost).sqrt()
            } else {
                0.0
            };
            let mut g_cos = 0.0_f64;
            for j in 0..p {
                // Moré monotone scaling, tracked in *physical* units and mapped to latent units
                // with the current `d theta / d phi`. Latent column norms shrink exponentially as
                // a parameter approaches a bound (softplus / logistic saturation); a stale latent
                // maximum would then let `lambda * d^2` dominate and freeze the parameter, giving
                // only harmonic (1/k) progress towards a boundary optimum. Unconstrained
                // parameters (`d theta / d phi = 1`) are scaled exactly as before.
                let col_norm = if quad_priors {
                    jw_mat.column(j).norm()
                } else {
                    f_mat[(j, j)].max(0.0).sqrt()
                };
                let jac = dtheta_dphi[j];
                let phys = if jac > 1e-300 { col_norm / jac } else { 0.0 };
                if iter == 0 || phys_scale[j] <= 0.0 {
                    phys_scale[j] = phys;
                } else {
                    phys_scale[j] = phys_scale[j].max(phys);
                }
                let d = phys_scale[j] * jac;
                diag_scale[j] = if d.is_finite() && d > 1e-30 {
                    d
                } else if col_norm > 1e-30 {
                    col_norm
                } else {
                    1.0
                };
                if quad_priors
                    && cost > 1e-300
                    && col_norm > 1e-300
                    && !compiled
                        .mapping()
                        .is_free_active_bound_kkt(j, phi[j], score[j])
                {
                    g_cos = g_cos.max(score[j].abs() / (col_norm * r_norm));
                }
            }
            if !quad_priors {
                g_cos = scaled_gradient_cos_norm(score.as_slice(), &f_mat, cost);
            }
            if problem.record_history {
                cost_history.push(cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost,
                    grad_norm: g_cos,
                    lambda,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if g_cos <= self.gtol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            let svd_factor = if quad_priors {
                // Factor the unsquared scaled weighted Fisher Jacobian ONCE per outer iteration
                // via equilibrated thin SVD: never squares condition number and truncates exact
                // rank-deficient nullspaces cleanly while serving inner lambda trials in O(p).
                for c in 0..p {
                    let inv_dc = 1.0 / diag_scale[c];
                    for i in 0..n_rows {
                        jw_scaled[(i, c)] = jw_mat[(i, c)] * inv_dc;
                    }
                }
                Some(
                    MoreSorensenFactor::from_svd(&jw_scaled, &rw_vec)
                        .ok_or(FitError::NonFiniteEvaluation)?,
                )
            } else {
                for j in 0..p {
                    scaled_score[j] = score[j] / diag_scale[j];
                }
                None
            };

            let mut accepted = false;
            for _inner in 0..64 {
                if lambda > self.max_lambda {
                    break;
                }
                if let Some(ref factor) = svd_factor {
                    let Some(sol) = factor.solve_lambda(lambda) else {
                        lambda *= nu;
                        nu *= 2.0;
                        continue;
                    };
                    dphi.copy_from(&sol);
                } else {
                    for r in 0..p {
                        let inv_dr = 1.0 / diag_scale[r];
                        for c in 0..p {
                            a_mat[(r, c)] = f_mat[(r, c)] * inv_dr / diag_scale[c];
                        }
                        a_mat[(r, r)] += lambda;
                    }

                    if !a_mat.iter().all(|v| v.is_finite()) {
                        return Err(FitError::NonFiniteEvaluation);
                    }
                    let svd = a_mat.clone().svd(true, true);
                    let Ok(sol) = svd.solve(&scaled_score, 1e-14) else {
                        lambda *= nu;
                        nu *= 2.0;
                        continue;
                    };
                    dphi.copy_from(&sol);
                }
                for j in 0..p {
                    dphi[j] /= diag_scale[j];
                }

                // Fraction-to-the-boundary: never jump into the saturated tail of a bound
                // transform, where d theta / d phi underflows and the parameter is lost.
                let truncated = compiled.mapping().clip_step_to_boundary(
                    &phi,
                    dphi.as_mut_slice(),
                    BOUNDARY_STEP_ETA,
                );

                if is_step_converged(dphi.as_slice(), &phi, self.xtol) {
                    termination = TerminationReason::StepTolerance;
                    accepted = true;
                    break;
                }

                for j in 0..p {
                    phi_try[j] = phi[j] + dphi[j];
                }

                let Ok(_) = compiled.eval(scratch, problem.x, &phi_try) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                nfev += 1;

                // Reject steps that violate Poisson domain constraints (f_i <= 0 for Cash, f_i < 0 for W-stat)
                let dev_res = match &problem.objective {
                    Objective::PoissonWStat {
                        bg_counts,
                        exposure_ratio,
                    } => wstat_deviance_masked(
                        &scratch.reg_vals[..m],
                        problem.y,
                        bg_counts,
                        *exposure_ratio,
                        problem.sqrt_weights,
                    ),
                    _ => cash_deviance_masked(
                        &scratch.reg_vals[..m],
                        problem.y,
                        problem.sqrt_weights,
                    ),
                };
                let Ok(deviance_try) = dev_res else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                let prior_try = if problem.priors.is_empty() {
                    0.0
                } else {
                    let Ok(pc) =
                        crate::prior::eval_priors_cost(problem.priors, compiled.mapping(), scratch)
                    else {
                        lambda *= nu;
                        nu *= 2.0;
                        continue;
                    };
                    pc
                };
                let cost_try = 0.5f64 * deviance_try + prior_try;
                let actual_red = cost - cost_try;

                let mut pred_red = 0.0_f64;
                if truncated {
                    // Exact quadratic-model reduction `score.d - d.F.d / 2` for a step that is
                    // no longer the damped-system solution.
                    let g_dot_d: f64 = (0..p).map(|j| score[j] * dphi[j]).sum();
                    let j_d_sq = if quad_priors {
                        let jd = &jw_mat * &dphi;
                        jd.norm_squared()
                    } else {
                        let fd = &f_mat * &dphi;
                        dphi.dot(&fd)
                    };
                    pred_red = g_dot_d - 0.5 * j_d_sq;
                    if pred_red <= 0.0 && g_dot_d > 0.0 {
                        pred_red = 0.5 * g_dot_d;
                    }
                } else {
                    for j in 0..p {
                        let d2 = (diag_scale[j] * diag_scale[j]).max(1e-60);
                        pred_red += dphi[j] * (lambda * d2 * dphi[j] + score[j]);
                    }
                    pred_red *= 0.5;
                }

                if actual_red > 0.0 && pred_red > 0.0 {
                    let rho = actual_red / pred_red;
                    phi.copy_from_slice(&phi_try);
                    let factor = (1.0 - (2.0f64 * rho + -1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-15);
                    nu = 2.0;
                    accepted = true;

                    let tol_scale = cost.max(1e-30);
                    if actual_red <= self.ftol * tol_scale
                        && pred_red <= self.ftol * tol_scale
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

        // Ensure report uses unscaled Fisher covariance while preserving PoissonCash / PoissonWStat
        let mut fisher_problem = problem.clone();
        fisher_problem.scale_covar = false;
        let mut report = build_report(
            compiled,
            &fisher_problem,
            scratch,
            phi,
            niter,
            nfev,
            njev,
            termination,
        )?;
        report.cost_history = cost_history;
        Ok(report)
    }
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for PoissonFisher {
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        self.solve_from_phi(compiled, problem, scratch, compiled.initial_phi())
    }
}

#[cfg(test)]
mod tests {
    use crate::expr::Model;
    use crate::models::Linear;
    use crate::objective::Objective;
    use crate::params::{Parameter, Parameters};

    use super::PoissonFisher;

    /// Regression (fuzz Target 07): coordinates near `1e188` overflowed the Fisher information
    /// to `inf`, and the damped scaled system `F / (d_r d_c) + lambda I` turned into NaN, which
    /// panicked inside nalgebra's SVD ("Singular value was NaN").
    #[test]
    fn overflowing_fisher_information_returns_error_instead_of_panicking() {
        let x = [
            2.252_526_342_575_774e-23,
            2.252_526_342_575_774e-23,
            -6.069_616_696_717_807_5e187,
            -4.982_415_967_251_949e187,
            7.291_122_019_556_397e-304,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let y = [0.0; 9];
        let model = Model::leaf(Linear::new("l_"));
        let mut params = Parameters::new();
        params
            .insert(Parameter::new("l_intercept", 2.252_526_342_575_774e-23))
            .expect("distinct");
        params.insert(Parameter::new("l_slope", 0.0)).expect("distinct");
        let solver = PoissonFisher {
            max_iter: 5,
            ..PoissonFisher::default()
        };
        if let Ok(rep) = model
            .fit(&params, &x, &y)
            .objective(Objective::PoissonCash)
            .solver(solver)
            .run()
        {
            assert!(rep.objective_cost().is_finite());
            assert!(rep.params.iter().all(|(_, p)| p.value.is_finite()));
        }
    }

    /// Regression: high-channel uncentered linear continuum (`x = 3335..3375`) plus correlated
    /// Hypermet peak parameters previously stalled under squared normal equations (`C/dof = 5.87`,
    /// `step = 0`). Unsquared Chan R-SVD Fisher scoring reaches the exact global MLE (`C/dof < 1.0`).
    #[test]
    fn poisson_fisher_rsvd_solves_high_channel_hypermet_mle() {
        use crate::models::spectroscopy::Hypermet;
        use crate::solvers::Trf;

        let x: Vec<f64> = (3335..=3375).map(|i| i as f64).collect();
        let y: Vec<f64> = vec![
            115.0, 107.0, 119.0, 102.0, 117.0, 113.0, 131.0, 126.0, 132.0, 143.0, 156.0, 201.0,
            273.0, 396.0, 558.0, 941.0, 1632.0, 2866.0, 4761.0, 6984.0, 8050.0, 7401.0, 5366.0,
            3053.0, 1341.0, 453.0, 170.0, 88.0, 79.0, 81.0, 72.0, 76.0, 52.0, 75.0, 58.0, 67.0,
            69.0, 56.0, 67.0, 59.0, 88.0,
        ];
        let hm = Hypermet::new("hm_");
        let bkg = Linear::new("bkg_");
        let model = hm.clone() + bkg.clone();
        let mut params = model.make_params().expect("valid params");
        let init_area = (8050.0 - 52.0) * 1.5 * (2.0 * std::f64::consts::PI).sqrt();
        params
            .set(hm.area(), init_area)
            .expect("area")
            .bounds(0.0, f64::INFINITY)
            .expect("bounds");
        params
            .set(hm.center(), 3355.0)
            .expect("center")
            .bounds(3335.0, 3375.0)
            .expect("bounds");
        params
            .set(hm.sigma(), 1.5)
            .expect("sigma")
            .bounds(0.3, 20.0)
            .expect("bounds");
        params
            .set(hm.tail_fraction(), 0.05)
            .expect("tf")
            .bounds(0.0, 0.5)
            .expect("bounds");
        params
            .set(hm.tau(), 1.5)
            .expect("tau")
            .bounds(0.5, 15.0)
            .expect("bounds");
        params
            .set(hm.step_amplitude(), 27.0)
            .expect("step")
            .bounds(0.0, f64::INFINITY)
            .expect("bounds");
        params.set(bkg.intercept(), 52.0).expect("b0");
        params.set(bkg.slope(), 0.0).expect("b1");

        let r_pf = model
            .fit(&params, &x, &y)
            .objective(Objective::PoissonCash)
            .solver(PoissonFisher::default())
            .run()
            .expect("PoissonFisher converged");
        let r_trf = model
            .fit(&params, &x, &y)
            .objective(Objective::PoissonCash)
            .solver(Trf::default())
            .run()
            .expect("Trf converged");

        let pf_cdof = r_pf.objective_cost() / 33.0;
        let trf_cdof = r_trf.objective_cost() / 33.0;
        assert!(r_pf.converged());
        assert!(
            pf_cdof < 1.2 && (pf_cdof - trf_cdof).abs() < 1e-4,
            "PoissonFisher C/dof={pf_cdof:.4} vs Trf C/dof={trf_cdof:.4}"
        );
        assert!(r_pf.value(hm.step_amplitude()).expect("step") > 20.0);
        assert!(r_pf.value(hm.tail_fraction()).expect("tf") > 0.25);
    }
}
