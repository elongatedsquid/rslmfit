//! Automatic smoothing-parameter ($\lambda$) selection for penalized P-splines and
//! semiparametric additive models (`BSpline + Peak`, multi-spline GAMs, etc.):
//! - [`SmoothCriterion::RemlFellnerSchall`]: Wood & Fasiolo (2017) Generalized Fellner–Schall
//!   Restricted Maximum Likelihood (`REML`) fixed-point iteration supporting single or multiple
//!   simultaneous [`Prior::SmoothnessL2`] penalties across Gaussian OLS/WLS/GLS, robust M-estimation,
//!   and generalized count/binomial likelihoods (`PoissonCash`, `PoissonWStat`, `NegativeBinomial`, `Binomial`).
//! - [`SmoothCriterion::Gcv`]: Generalized Cross-Validation (Craven & Wahba 1979; Eilers & Marx 1996)
//!   optimized via bracketed Brent golden-section + parabolic interpolation in $\ln \lambda$.
//! - [`SmoothCriterion::Aicc`]: Hurvich–Simonoff–Tsai small-sample corrected AIC for nonparametric
//!   smoothers (Hurvich, Simonoff & Tsai 1998) using continuous effective degrees of freedom (`EDF`).

use nalgebra::DMatrix;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::error::{FitError, Result};
use crate::objective::{Objective, ResolvedWeights};
use crate::prior::{Prior, count_effective_prior_terms};
use crate::report::FitReport;
use crate::solver::{FitBuilder, FitProblem, Solver};
use crate::solvers::{PoissonFisher, TrustRegionLm};
use crate::tape::EvalScratch;

/// Criterion optimized by [`FitBuilder::fit_auto_smooth`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum SmoothCriterion {
    /// Generalized Fellner–Schall Restricted Maximum Likelihood (`REML`) fixed-point update.
    ///
    /// Simultaneous multi-penalty $O(1)$-evals-per-step update resistant to GCV undersmoothing
    /// at finite sample sizes.
    ///
    /// # References
    /// - Wood, S. N., & Fasiolo, M. (2017), *"A generalized Fellner-Schall method for smoothing
    ///   parameter optimization with application to Tweedie location, scale and shape models"*,
    ///   *Biometrics* 73(4), 1071–1081 (<https://doi.org/10.1111/biom.12666>).
    #[default]
    RemlFellnerSchall,
    /// Generalized Cross-Validation:
    /// $\operatorname{GCV}(\boldsymbol{\lambda}) = \frac{N \cdot D(\hat{\theta})}{(N - \operatorname{EDF})^2}$.
    ///
    /// # References
    /// - Eilers, P. H. C., & Marx, B. D. (1996), *"Flexible smoothing with B-splines and penalties"*,
    ///   *Stat. Sci.* 11(2), 89–121 (<https://doi.org/10.1214/ss/1038425655>).
    Gcv,
    /// Hurvich–Simonoff–Tsai corrected Akaike Information Criterion (`AICc`) using continuous
    /// effective degrees of freedom `EDF`.
    ///
    /// # References
    /// - Hurvich, C. M., Simonoff, J. S., & Tsai, C.-L. (1998), *"Smoothing parameter selection in
    ///   nonparametric regression using an improved Akaike information criterion"*,
    ///   *J. R. Stat. Soc. Ser. B* 60(2), 271–293 (<https://doi.org/10.1111/1467-9868.00125>).
    Aicc,
}

/// Configuration for automatic smoothing-parameter selection via [`FitBuilder::fit_auto_smooth`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AutoSmoothConfig {
    /// Selection criterion (default: [`SmoothCriterion::RemlFellnerSchall`]).
    pub criterion: SmoothCriterion,
    /// Minimum allowed penalty weight $\lambda_{\min} > 0$ (default: `1e-8`).
    pub min_lambda: f64,
    /// Maximum allowed penalty weight $\lambda_{\max} > \lambda_{\min}$ (default: `1e11`).
    pub max_lambda: f64,
    /// Maximum number of outer smoothing updates or Brent evaluations (default: `40`).
    pub max_outer_iter: usize,
    /// Convergence tolerance on $|\Delta \ln \lambda_k|$ (default: `1e-3`, i.e., `~0.1%` in $\lambda$).
    pub tol_log_lambda: f64,
}

impl Default for AutoSmoothConfig {
    fn default() -> Self {
        Self {
            criterion: SmoothCriterion::RemlFellnerSchall,
            min_lambda: 1e-8,
            max_lambda: 1e11,
            max_outer_iter: 40,
            tol_log_lambda: 1e-3,
        }
    }
}

impl AutoSmoothConfig {
    /// Select the smoothing criterion (`RemlFellnerSchall`, `Gcv`, or `Aicc`).
    #[must_use]
    pub const fn with_criterion(mut self, criterion: SmoothCriterion) -> Self {
        self.criterion = criterion;
        self
    }

    /// Set the admissible $[\lambda_{\min}, \lambda_{\max}]$ search bounds.
    #[must_use]
    pub const fn with_lambda_bounds(mut self, min_lambda: f64, max_lambda: f64) -> Self {
        self.min_lambda = min_lambda;
        self.max_lambda = max_lambda;
        self
    }

    /// Set the maximum outer iteration / evaluation budget.
    #[must_use]
    pub const fn with_max_outer_iter(mut self, max_outer_iter: usize) -> Self {
        self.max_outer_iter = max_outer_iter;
        self
    }

    /// Set the log-smoothing convergence tolerance $|\Delta \ln \lambda|$.
    #[must_use]
    pub const fn with_tol_log_lambda(mut self, tol_log_lambda: f64) -> Self {
        self.tol_log_lambda = tol_log_lambda;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.min_lambda.is_finite()
            || !self.max_lambda.is_finite()
            || self.min_lambda <= 0.0
            || self.max_lambda <= self.min_lambda
        {
            return Err(FitError::InvalidConfig(
                "AutoSmoothConfig requires finite 0 < min_lambda < max_lambda",
            ));
        }
        if self.max_outer_iter == 0 {
            return Err(FitError::InvalidConfig(
                "AutoSmoothConfig requires max_outer_iter >= 1",
            ));
        }
        if !self.tol_log_lambda.is_finite() || self.tol_log_lambda <= 0.0 {
            return Err(FitError::InvalidConfig(
                "AutoSmoothConfig requires finite tol_log_lambda > 0",
            ));
        }
        Ok(())
    }
}

/// Outcome of automatic smoothing-parameter optimization via [`FitBuilder::fit_auto_smooth`].
#[derive(Debug, Clone)]
pub struct AutoSmoothReport<X: Copy + Send + Sync + 'static = f64> {
    /// Final converged [`FitReport`] evaluated at the optimal smoothing weights `lambdas`.
    pub report: FitReport<X>,
    /// Selected smoothing parameter $\hat{\lambda}_k > 0$ for each attached [`Prior::SmoothnessL2`]
    /// in order of attachment.
    pub lambdas: Vec<f64>,
    /// Optimal value of the selected [`SmoothCriterion`] (`-2 ln L_REML`, `GCV`, or `AICc`).
    pub criterion_value: f64,
    /// Number of outer smoothing-parameter evaluations / fixed-point iterations performed.
    pub outer_iters: usize,
}

/// Metadata for a single `Prior::SmoothnessL2` or `Prior::SmoothnessGrid2D` term inside `priors`.
struct SmoothTermSpec {
    prior_idx: usize,
    lines: Vec<Vec<usize>>,
    order: usize,
}

impl SmoothTermSpec {
    /// Build unscaled difference Jacobian $B_k = D_k M \in \mathbb{R}^{r_k \times p}$ in latent
    /// free-parameter space and evaluate $\|D_k \hat{\theta}\|_2^2$.
    fn assemble_latent_diff(
        &self,
        theta: &[f64],
        m_jac: &[f64],
        n_total: usize,
        p: usize,
    ) -> (DMatrix<f64>, f64, f64) {
        let n_rows: usize = self
            .lines
            .iter()
            .map(|line| line.len().saturating_sub(self.order))
            .sum();
        let mut b_mat = DMatrix::<f64>::zeros(n_rows, p);
        let mut quad = 0.0_f64;
        let mut r = 0_usize;

        for line in &self.lines {
            match self.order {
                1 => {
                    for w in line.windows(2) {
                        let d = theta[w[1]] - theta[w[0]];
                        quad += d * d;
                        for c in 0..p {
                            let off = c * n_total;
                            b_mat[(r, c)] = m_jac[off + w[1]] - m_jac[off + w[0]];
                        }
                        r += 1;
                    }
                }
                _ => {
                    for w in line.windows(3) {
                        let d = (-2.0_f64) * theta[w[1]] + theta[w[2]] + theta[w[0]];
                        quad += d * d;
                        for c in 0..p {
                            let off = c * n_total;
                            b_mat[(r, c)] = (-2.0_f64) * m_jac[off + w[1]] + m_jac[off + w[2]] + m_jac[off + w[0]];
                        }
                        r += 1;
                    }
                }
            }
        }

        let svd = b_mat.clone().svd(false, false);
        let s_max = svd
            .singular_values
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        let tol = s_max * 1e-11;
        let rank = svd.singular_values.iter().filter(|&&s| s > tol).count() as f64;
        (b_mat, quad, rank)
    }
}

/// Evaluate the Laplace-approximated `-2 ln L_REML` marginal deviance and compute the
/// Wood & Fasiolo (2017) Fellner–Schall updated `lambdas`.
fn fellner_schall_step<X: Copy + Send + Sync + 'static>(
    report: &FitReport<X>,
    terms: &[SmoothTermSpec],
    cur_lambdas: &[f64],
    config: &AutoSmoothConfig,
) -> (f64, Vec<f64>) {
    let p = report.compiled.n_free();
    let n_total = report.compiled.n_total_params();
    let mut theta = vec![0.0_f64; n_total];
    let mut m_jac = vec![0.0_f64; n_total * p];
    let mut tie_dual = vec![crate::autodiff::Dual::constant(0.0); report.compiled.mapping.max_tie_arity.max(1)];
    report.compiled.mapping.decode_values_and_jacobian(
        &report.phi,
        &mut theta,
        &mut m_jac,
        &mut tie_dual,
    );

    // Recover unscaled inverse penalized Hessian H_unscaled^{-1} = cov_phi / var_scale.
    let v_scale = report.var_scale.max(1e-30);
    let h_inv = if (v_scale - 1.0).abs() > 1e-15 {
        &report.cov_phi / v_scale
    } else {
        report.cov_phi.clone()
    };

    let mut total_rank = 0.0_f64;
    let mut smooth_quad_cost = 0.0_f64;
    let mut rank_log_lam = 0.0_f64;
    let mut term_stats = Vec::with_capacity(terms.len());

    for (k, term) in terms.iter().enumerate() {
        let lam_k = cur_lambdas[k];
        let (b_mat, quad_k, rank_k) = term.assemble_latent_diff(&theta, &m_jac, n_total, p);
        // tr(H_unscaled^{-1} S_k) = tr(B_k H_unscaled^{-1} B_k^T)
        let bh = &b_mat * &h_inv;
        let mut tr_k = 0.0_f64;
        for r in 0..b_mat.nrows() {
            for c in 0..p {
                tr_k += bh[(r, c)] * b_mat[(r, c)];
            }
        }
        tr_k = tr_k.max(0.0);
        total_rank += rank_k;
        smooth_quad_cost += lam_k * quad_k;
        rank_log_lam += rank_k * lam_k.ln();
        term_stats.push((quad_k, rank_k, tr_k));
    }

    // Profiled REML dispersion sigma^2 (Wood & Fasiolo 2017 Eq. 5):
    // - For unknown-variance linear LeastSquares: (RSS + sum_k lambda_k ||D_k theta||^2) / (N - p_0),
    //   which is strictly positive even when p >= N and equals RSS / (N - EDF) at the REML fixed point!
    // - For robust M-estimation: MAD-based report.var_scale.
    // - For known-variance WLS/GLS and count/binomial likelihoods: 1.0.
    let p0 = ((p as f64) - total_rank).max(0.0);
    let n_minus_p0 = ((report.n_active as f64) - p0).max(1.0);
    let sigma2 = if report.objective == Objective::LeastSquares && report.scale_covar {
        if report.loss.is_linear() {
            ((report.chisq + smooth_quad_cost) / n_minus_p0).max(1e-30)
        } else {
            v_scale
        }
    } else {
        1.0
    };

    // Compute ln |H_unscaled| = -ln |H_unscaled^{-1}| via O(p^3/3) Cholesky when SPD,
    // falling back to symmetric eigendecomposition for rank-deficient / near-singular H^{-1}.
    let log_det_h = nalgebra::Cholesky::new(h_inv.clone()).map_or_else(
        || {
            let eig = h_inv.symmetric_eigen();
            let ev_max = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
            let ev_tol = ev_max * 1e-13;
            let mut ld = 0.0_f64;
            for &ev in &eig.eigenvalues {
                if ev > ev_tol {
                    ld -= ev.ln();
                }
            }
            ld
        },
        |chol| {
            let l_dirty = chol.l_dirty();
            let mut ld = 0.0_f64;
            for i in 0..p {
                ld += l_dirty[(i, i)].ln();
            }
            -2.0 * ld
        },
    );

    let reml_val = if report.objective == Objective::LeastSquares && report.scale_covar {
        let joint_stat = (report.objective_cost / n_minus_p0).max(1e-300);
        n_minus_p0 * joint_stat.ln() + log_det_h - rank_log_lam
    } else {
        report.objective_cost + log_det_h - rank_log_lam
    };

    let mut next_lambdas = Vec::with_capacity(terms.len());
    for (k, &(quad_k, rank_k, tr_k)) in term_stats.iter().enumerate() {
        let lam_k = cur_lambdas[k];
        if rank_k <= 0.0 {
            next_lambdas.push(lam_k);
            continue;
        }
        // Wood & Fasiolo (2017) Eq. 4:
        // lambda_new = (rank(S_k) - lambda * tr(H_unscaled^{-1} S_k)) / (||D_k theta||^2 / sigma^2)
        //            = lambda * (rank(S_k) - lambda * tr(H_unscaled^{-1} S_k)) / (lambda * ||D_k theta||^2 / sigma^2)
        let num = (lam_k * -tr_k + rank_k).clamp(1e-8 * rank_k, rank_k);
        let denom = (lam_k * quad_k / sigma2).max(1e-30);
        let ratio = (num / denom).clamp(1e-3, 1e3);
        let updated = (lam_k * ratio).clamp(config.min_lambda, config.max_lambda);
        next_lambdas.push(updated);
    }

    (reml_val, next_lambdas)
}

fn eval_criterion_from_report<X: Copy + Send + Sync + 'static>(
    report: &FitReport<X>,
    criterion: SmoothCriterion,
) -> f64 {
    match criterion {
        SmoothCriterion::Gcv => {
            let n = report.n_active as f64;
            let denom = n - report.effective_dof;
            if denom <= 1e-6 {
                f64::INFINITY
            } else {
                (n * report.chisq) / (denom * denom)
            }
        }
        SmoothCriterion::Aicc => report.aicc.unwrap_or(f64::INFINITY),
        SmoothCriterion::RemlFellnerSchall => report.aic,
    }
}

/// Brent's derivative-free 1D minimization on `[ax, bx]` with interior starting point `cx_init`,
/// strictly performing at most `max_evals` objective evaluations.
fn brent_minimize_1d<F>(
    ax: f64,
    bx: f64,
    cx_init: f64,
    tol: f64,
    max_evals: usize,
    mut f: F,
) -> (f64, f64, usize)
where
    F: FnMut(f64) -> f64,
{
    const CGOLD: f64 = 0.381_966_011_250_105_1; // (3 - sqrt(5)) / 2
    let mut a = ax.min(bx);
    let mut b = ax.max(bx);
    let mut x = cx_init.clamp(a, b);
    if max_evals == 0 {
        return (x, f64::INFINITY, 0);
    }
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;
    let mut evals = 1_usize;

    for _ in 1..max_evals {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-10;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= 0.5f64 * -(b - a) + tol2 {
            break;
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q + -(x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm >= x { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u);
        evals += 1;
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || (w - x).abs() <= f64::EPSILON {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || (v - x).abs() <= f64::EPSILON || (v - w).abs() <= f64::EPSILON {
                v = u;
                fv = fu;
            }
        }
    }
    (x, fx, evals)
}

pub(crate) fn run_auto_smooth<X: Copy + Send + Sync + 'static>(
    builder: FitBuilder<'_, X>,
    config: &AutoSmoothConfig,
) -> Result<AutoSmoothReport<X>> {
    config.validate()?;
    if builder.x.len() != builder.y.len() {
        return Err(FitError::LengthMismatch {
            field: "y",
            expected: builder.x.len(),
            got: builder.y.len(),
        });
    }
    if builder.y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("y"));
    }
    builder.loss.validate()?;
    if !builder.loss.is_linear() && builder.objective != Objective::LeastSquares {
        return Err(FitError::InvalidConfig(
            "non-linear robust Loss is only supported with Objective::LeastSquares",
        ));
    }
    builder.objective.validate(builder.y.len())?;

    let base_compiled = builder.model.compile(builder.params)?;
    let mut priors = builder.priors;
    for prior in &priors {
        prior.validate(base_compiled.mapping())?;
    }

    let mut terms = Vec::new();
    let mut lambdas = Vec::new();
    for (idx, prior) in priors.iter_mut().enumerate() {
        match prior {
            Prior::SmoothnessL2 {
                params,
                order,
                lambda,
            } => {
                let param_indices = params
                    .iter()
                    .map(|n| {
                        base_compiled
                            .mapping()
                            .index_of(n)
                            .ok_or_else(|| FitError::UnknownParameter(n.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let init_lam = if *lambda > 0.0 {
                    lambda.clamp(config.min_lambda, config.max_lambda)
                } else {
                    (0.5 * (config.min_lambda.ln() + config.max_lambda.ln()))
                        .exp()
                        .clamp(config.min_lambda, config.max_lambda)
                };
                *lambda = init_lam;
                terms.push(SmoothTermSpec {
                    prior_idx: idx,
                    lines: vec![param_indices],
                    order: *order,
                });
                lambdas.push(init_lam);
            }
            Prior::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } => {
                let lines = crate::prior::extract_grid_2d_index_lines(
                    params,
                    *nx,
                    *ny,
                    *axis,
                    base_compiled.mapping(),
                )?;
                let init_lam = if *lambda > 0.0 {
                    lambda.clamp(config.min_lambda, config.max_lambda)
                } else {
                    (0.5 * (config.min_lambda.ln() + config.max_lambda.ln()))
                        .exp()
                        .clamp(config.min_lambda, config.max_lambda)
                };
                *lambda = init_lam;
                terms.push(SmoothTermSpec {
                    prior_idx: idx,
                    lines,
                    order: *order,
                });
                lambdas.push(init_lam);
            }
            _ => {}
        }
    }
    if terms.is_empty() {
        return Err(FitError::InvalidConfig(
            "fit_auto_smooth requires at least one Prior::SmoothnessL2 or Prior::SmoothnessGrid2D attached to FitBuilder",
        ));
    }

    let n_free = base_compiled.n_free();
    if n_free == 0 {
        return Err(FitError::NoFreeParameters);
    }

    let resolved_w = builder.weights.resolve_whitening(builder.y)?;
    let n_active = match &resolved_w {
        ResolvedWeights::Diag(sw) => sw.iter().filter(|&&s| s > 0.0).count(),
        _ => builder.y.len(),
    };
    let n_prior_terms = count_effective_prior_terms(&priors);
    if n_active + n_prior_terms < n_free {
        return Err(FitError::NotEnoughData {
            data_points: n_active,
            free_params: n_free,
        });
    }
    let (sqrt_weights, cov_cholesky) = match &resolved_w {
        ResolvedWeights::Unweighted => (None, None),
        ResolvedWeights::Diag(sw) => (Some(sw.as_slice()), None),
        ResolvedWeights::Cholesky(l) => (None, Some(l)),
    };
    let scale_covar = builder.scale_covar.unwrap_or_else(|| {
        builder.objective == Objective::LeastSquares && builder.weights.default_scale_covar()
    });
    let solver: Box<dyn Solver<X>> =
        builder.solver.unwrap_or_else(|| match builder.objective {
            Objective::PoissonCash | Objective::PoissonWStat { .. } => {
                Box::new(PoissonFisher::default())
            }
            _ => Box::new(TrustRegionLm::default()),
        });

    let mut compiled = base_compiled;
    let mut scratch = EvalScratch::new(&compiled, builder.x.len());
    let init_phi = compiled.initial_phi().to_vec();

    let mut solve_at = |trial_lambdas: &[f64],
                        warm_phi: &[f64],
                        work_priors: &mut [Prior]|
     -> Result<FitReport<X>> {
        for (term, &lam) in terms.iter().zip(trial_lambdas.iter()) {
            match &mut work_priors[term.prior_idx] {
                Prior::SmoothnessL2 { lambda, .. }
                | Prior::SmoothnessGrid2D { lambda, .. } => {
                    *lambda = lam;
                }
                _ => {}
            }
        }
        compiled.mapping.initial_phi.copy_from_slice(warm_phi);
        let problem = FitProblem {
            x: builder.x,
            y: builder.y,
            sqrt_weights,
            cov_cholesky,
            loss: builder.loss,
            objective: builder.objective.clone(),
            priors: work_priors,
            scale_covar,
            callback: builder.callback.clone(),
            record_history: builder.record_history,
        };
        solver.solve(&compiled, &problem, &mut scratch)
    };

    match config.criterion {
        SmoothCriterion::RemlFellnerSchall => {
            let mut warm = init_phi;
            let mut cur_report = solve_at(&lambdas, &warm, &mut priors)?;
            warm.copy_from_slice(&cur_report.phi);
            let (mut cur_reml, mut proposed) =
                fellner_schall_step(&cur_report, &terms, &lambdas, config);
            let mut outer_iters = 1_usize;

            // When p is close to or exceeds N and initial lambdas are tiny, EDF -> N places
            // the joint (lambda, sigma^2) EM map on its T'(0) = 1 interpolation boundary plateau.
            // Probe geometric upward steps (accepting strictly only when -2 ln L_REML improves!)
            // to enter the interior contraction basin without harming genuinely noiseless fits.
            if cur_report.effective_dof > 0.9 * (cur_report.n_active as f64) {
                for mult in [1e2_f64, 1e4, 1e6] {
                    if outer_iters >= config.max_outer_iter {
                        break;
                    }
                    let probe_lams: Vec<f64> = lambdas
                        .iter()
                        .map(|&l| (l * mult).clamp(config.min_lambda, config.max_lambda))
                        .collect();
                    if let Ok(rep) = solve_at(&probe_lams, &warm, &mut priors) {
                        outer_iters += 1;
                        let (probe_reml, probe_next) =
                            fellner_schall_step(&rep, &terms, &probe_lams, config);
                        if probe_reml < cur_reml {
                            lambdas = probe_lams;
                            warm.copy_from_slice(&rep.phi);
                            let edf_now = rep.effective_dof;
                            let n_now = rep.n_active as f64;
                            cur_report = rep;
                            cur_reml = probe_reml;
                            proposed = probe_next;
                            if edf_now <= 0.85 * n_now {
                                break;
                            }
                        }
                    }
                }
            }

            for _ in 1..config.max_outer_iter {
                if outer_iters >= config.max_outer_iter {
                    break;
                }
                let max_dlog = lambdas
                    .iter()
                    .zip(proposed.iter())
                    .map(|(&a, &b)| (b.ln() - a.ln()).abs())
                    .fold(0.0_f64, f64::max);
                if max_dlog <= config.tol_log_lambda {
                    break;
                }

                // Backtrack in log-lambda space if a strongly nonlinear model increases REML NLL.
                let mut step_scale = 1.0_f64;
                let mut accepted = None;
                for _bt in 0..4 {
                    if outer_iters >= config.max_outer_iter {
                        break;
                    }
                    let cand_lams: Vec<f64> = lambdas
                        .iter()
                        .zip(proposed.iter())
                        .map(|(&old, &new_l)| {
                            let u = step_scale * (new_l.ln() - old.ln()) + old.ln();
                            u.exp().clamp(config.min_lambda, config.max_lambda)
                        })
                        .collect();
                    if let Ok(rep) = solve_at(&cand_lams, &warm, &mut priors) {
                        outer_iters += 1;
                        let (cand_reml, cand_next) =
                            fellner_schall_step(&rep, &terms, &cand_lams, config);
                        if cand_reml <= 1e-6f64 * cur_reml.abs().max(1.0) + cur_reml
                            || (_bt == 3 && outer_iters < config.max_outer_iter)
                        {
                            accepted = Some((cand_lams, rep, cand_reml, cand_next));
                            break;
                        }
                    }
                    step_scale *= 0.5;
                }

                let Some((new_lams, new_rep, new_reml, next_prop)) = accepted else {
                    break;
                };
                let step_dlog = lambdas
                    .iter()
                    .zip(new_lams.iter())
                    .map(|(&a, &b)| (b.ln() - a.ln()).abs())
                    .fold(0.0_f64, f64::max);
                lambdas = new_lams;
                warm.copy_from_slice(&new_rep.phi);
                cur_report = new_rep;
                cur_reml = new_reml;
                proposed = next_prop;

                if step_dlog <= config.tol_log_lambda || outer_iters >= config.max_outer_iter {
                    break;
                }
            }

            if lambdas.iter().any(|&lam| !lam.is_finite() || lam <= 0.0) || cur_reml.is_nan() {
                return Err(FitError::NonFiniteEvaluation);
            }
            Ok(AutoSmoothReport {
                report: cur_report,
                lambdas,
                criterion_value: cur_reml,
                outer_iters,
            })
        }
        SmoothCriterion::Gcv | SmoothCriterion::Aicc => {
            let ln_min = config.min_lambda.ln();
            let ln_max = config.max_lambda.ln();
            let mut outer_iters = 0_usize;
            let mut warm = init_phi;
            let mut best: Option<(FitReport<X>, Vec<f64>, f64)> = None;
            let mut last_err: Option<FitError> = None;

            // For multi-penalty models (K > 1), run up to 3 fast Fellner-Schall steps first
            // (strictly within `max_outer_iter`) to obtain a well-scaled starting point before
            // coordinate-wise Brent refinement.
            if terms.len() > 1 && outer_iters < config.max_outer_iter {
                match solve_at(&lambdas, &warm, &mut priors) {
                    Ok(mut rep) => {
                        outer_iters += 1;
                        let cv = eval_criterion_from_report(&rep, config.criterion);
                        warm.copy_from_slice(&rep.phi);
                        best = Some((rep.clone(), lambdas.clone(), cv));
                        for _ in 0..2 {
                            if outer_iters >= config.max_outer_iter {
                                break;
                            }
                            let (_, next_l) =
                                fellner_schall_step(&rep, &terms, &lambdas, config);
                            match solve_at(&next_l, &warm, &mut priors) {
                                Ok(r2) => {
                                    outer_iters += 1;
                                    let cv2 = eval_criterion_from_report(&r2, config.criterion);
                                    lambdas = next_l;
                                    warm.copy_from_slice(&r2.phi);
                                    if best.as_ref().is_none_or(|(_, _, bv)| cv2 < *bv) {
                                        best = Some((r2.clone(), lambdas.clone(), cv2));
                                    }
                                    rep = r2;
                                }
                                Err(e) => {
                                    last_err = Some(e);
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) => {
                        last_err = Some(e);
                    }
                }
            }

            let n_cycles = if terms.len() == 1 { 1 } else { 2 };
            'cycles: for _cycle in 0..n_cycles {
                for k in 0..terms.len() {
                    let remaining = config.max_outer_iter.saturating_sub(outer_iters);
                    if remaining == 0 {
                        break 'cycles;
                    }

                    // Coarse log-grid scan (up to 9 points, strictly bounded by remaining budget)
                    // to bracket the global valley reliably (avoiding boundary traps at EDF -> N
                    // where GCV/AICc diverge).
                    let n_grid = 9_usize.min(remaining);
                    let mut grid_u = Vec::with_capacity(n_grid);
                    let mut best_idx = 0_usize;
                    let mut best_v = f64::INFINITY;
                    let mut trial = lambdas.clone();

                    for g in 0..n_grid {
                        if outer_iters >= config.max_outer_iter {
                            break;
                        }
                        let frac = if n_grid == 1 {
                            0.5
                        } else {
                            (g as f64) / ((n_grid - 1) as f64)
                        };
                        let u = frac * (ln_max - ln_min) + ln_min;
                        trial[k] = u.exp().clamp(config.min_lambda, config.max_lambda);
                        match solve_at(&trial, &warm, &mut priors) {
                            Ok(rep) => {
                                outer_iters += 1;
                                let cv = eval_criterion_from_report(&rep, config.criterion);
                                if cv < best_v {
                                    best_v = cv;
                                    best_idx = g;
                                    warm.copy_from_slice(&rep.phi);
                                }
                                if best.as_ref().is_none_or(|(_, _, bv)| cv < *bv) {
                                    best = Some((rep, trial.clone(), cv));
                                }
                            }
                            Err(e) => {
                                last_err = Some(e);
                            }
                        }
                        grid_u.push(u);
                    }

                    if !grid_u.is_empty() {
                        lambdas[k] =
                            grid_u[best_idx].exp().clamp(config.min_lambda, config.max_lambda);
                    }

                    let rem_budget = config.max_outer_iter.saturating_sub(outer_iters).min(25);
                    if rem_budget == 0 || grid_u.is_empty() {
                        break 'cycles;
                    }

                    let lo_u = if best_idx > 0 {
                        grid_u[best_idx - 1]
                    } else {
                        ln_min
                    };
                    let hi_u = if best_idx + 1 < grid_u.len() {
                        grid_u[best_idx + 1]
                    } else {
                        ln_max
                    };
                    let mid_u = grid_u[best_idx];

                    let mut trial_brent = lambdas.clone();
                    let warm_ref = warm.clone();
                    let (opt_u, _, b_evals) = brent_minimize_1d(
                        lo_u,
                        hi_u,
                        mid_u,
                        config.tol_log_lambda,
                        rem_budget,
                        |u| {
                            trial_brent[k] = u.exp().clamp(config.min_lambda, config.max_lambda);
                            match solve_at(&trial_brent, &warm_ref, &mut priors) {
                                Ok(rep) => {
                                    let cv = eval_criterion_from_report(&rep, config.criterion);
                                    if best.as_ref().is_none_or(|(_, _, bv)| cv < *bv) {
                                        best = Some((rep, trial_brent.clone(), cv));
                                    }
                                    cv
                                }
                                Err(e) => {
                                    last_err = Some(e);
                                    f64::INFINITY
                                }
                            }
                        },
                    );
                    outer_iters += b_evals;
                    lambdas[k] = opt_u.exp().clamp(config.min_lambda, config.max_lambda);
                    if let Some((ref rep, _, _)) = best {
                        warm.copy_from_slice(&rep.phi);
                    }
                }
            }

            let Some((final_report, final_lambdas, criterion_value)) = best else {
                return Err(last_err.unwrap_or(FitError::NonFiniteEvaluation));
            };
            if final_lambdas
                .iter()
                .any(|&lam| !lam.is_finite() || lam <= 0.0)
                || criterion_value.is_nan()
            {
                return Err(FitError::NonFiniteEvaluation);
            }
            Ok(AutoSmoothReport {
                report: final_report,
                lambdas: final_lambdas,
                criterion_value,
                outer_iters,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AutoSmoothConfig, SmoothCriterion};
    use crate::models::BSpline;
    use crate::{Model, Prior};

    #[test]
    fn max_outer_iter_is_strict_cap_across_all_criteria() {
        let n = 20;
        let x: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &t)| (std::f64::consts::TAU * t).sin() + if i % 2 == 0 { 0.05 } else { -0.05 })
            .collect();
        let sp = BSpline::cubic_uniform("s_", 0.0, 1.0, 12).expect("bspline");
        let model = Model::leaf(sp.clone());
        let params = model.make_params().expect("params");

        for criterion in [
            SmoothCriterion::RemlFellnerSchall,
            SmoothCriterion::Gcv,
            SmoothCriterion::Aicc,
        ] {
            let zero_cfg = AutoSmoothConfig::default()
                .with_criterion(criterion)
                .with_max_outer_iter(0);
            assert!(
                model
                    .fit(&params, &x, &y)
                    .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1.0))
                    .fit_auto_smooth(&zero_cfg)
                    .is_err(),
                "{criterion:?}: max_outer_iter=0 must return Err"
            );

            for cap in [1_usize, 3, 5, 10] {
                let cfg = AutoSmoothConfig::default()
                    .with_criterion(criterion)
                    .with_max_outer_iter(cap);
                let rep = model
                    .fit(&params, &x, &y)
                    .prior(Prior::smoothness_l2(sp.coeffs(), 2, 1e-6))
                    .fit_auto_smooth(&cfg)
                    .expect("auto_smooth");
                assert!(
                    rep.outer_iters >= 1 && rep.outer_iters <= cap,
                    "{criterion:?} cap={cap}: outer_iters={}",
                    rep.outer_iters
                );
                assert!(rep.lambdas.iter().all(|l| l.is_finite() && *l > 0.0));
                assert!(!rep.criterion_value.is_nan());
            }
        }
    }
}
