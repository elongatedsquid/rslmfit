//! General differentiable inequality ($c(\theta) \le 0$) and equality
//! ($h(\theta) = 0$) constraints solved via the Powell–Hestenes–Rockafellar
//! **Augmented Lagrangian** method (`AugmentedLagrangian<S>`).

use std::sync::Arc;

use nalgebra::{DMatrix, DVector};

use crate::autodiff::{Dual, Jet2};
use crate::error::{FitError, Result};
use crate::params::{NonlinearTie, ParamKey, ScalarTieKernel};
use crate::prior::Prior;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{FitProblem, Solver};
use crate::solvers::common::build_report;
use crate::tape::{CompiledModel, EvalScratch};

/// Construct a differentiable [`Constraint`] (`eq` for $c(\theta) = 0$ or `leq` for $c(\theta) \le 0$)
/// from an inline expression generic over [`Scalar`](crate::autodiff::Scalar).
///
/// Supports slice syntax `constraint_expr!(eq [p1, p2], |v| ...)`, named-argument
/// syntax `constraint_expr!(eq [p1, p2] => |a, b| ...)`, and runtime-captured scalar constants
/// `constraint_expr!(leq [p1, p2], capture [cap = limit] => |a, b| a + b - cap)` (with `eq` or `leq`).
#[macro_export]
macro_rules! constraint_expr {
    (eq [$($dep:expr),+ $(,)?], |$v:ident| $body:expr) => {{
        let tie = $crate::tie_expr!([$($dep),+], |$v| $body);
        match tie {
            $crate::params::Tie::Expr(nl) => $crate::constraints::Constraint::Eq(nl),
            _ => unreachable!(),
        }
    }};
    (leq [$($dep:expr),+ $(,)?], |$v:ident| $body:expr) => {{
        let tie = $crate::tie_expr!([$($dep),+], |$v| $body);
        match tie {
            $crate::params::Tie::Expr(nl) => $crate::constraints::Constraint::Leq(nl),
            _ => unreachable!(),
        }
    }};
    (eq [$($dep:expr),+ $(,)?], capture [$($cap:ident = $cap_expr:expr),+ $(,)?] => |$($arg:ident),+ $(,)?| $body:expr) => {{
        let tie = $crate::tie_expr!([$($dep),+], capture [$($cap = $cap_expr),+] => |$($arg),+| $body);
        match tie {
            $crate::params::Tie::Expr(nl) => $crate::constraints::Constraint::Eq(nl),
            _ => unreachable!(),
        }
    }};
    (leq [$($dep:expr),+ $(,)?], capture [$($cap:ident = $cap_expr:expr),+ $(,)?] => |$($arg:ident),+ $(,)?| $body:expr) => {{
        let tie = $crate::tie_expr!([$($dep),+], capture [$($cap = $cap_expr),+] => |$($arg),+| $body);
        match tie {
            $crate::params::Tie::Expr(nl) => $crate::constraints::Constraint::Leq(nl),
            _ => unreachable!(),
        }
    }};
    (eq [$($dep:expr),+ $(,)?] => |$($arg:ident),+ $(,)?| $body:expr) => {{
        #[derive(Debug)]
        struct InlineConstraintKernel;
        impl $crate::params::ScalarTieKernel for InlineConstraintKernel {
            fn eval_f64(&self, __args: &[f64]) -> f64 {
                #[allow(dead_code)]
                type S = f64;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
            fn eval_dual(&self, __args: &[$crate::autodiff::Dual]) -> $crate::autodiff::Dual {
                #[allow(dead_code)]
                type S = $crate::autodiff::Dual;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
            fn eval_jet2(&self, __args: &[$crate::autodiff::Jet2]) -> $crate::autodiff::Jet2 {
                #[allow(dead_code)]
                type S = $crate::autodiff::Jet2;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
        }
        let deps: Vec<String> = vec![$($crate::params::ParamKey::as_param_name(&$dep).to_owned()),+];
        $crate::constraints::Constraint::eq(deps, InlineConstraintKernel)
    }};
    (leq [$($dep:expr),+ $(,)?] => |$($arg:ident),+ $(,)?| $body:expr) => {{
        #[derive(Debug)]
        struct InlineConstraintKernel;
        impl $crate::params::ScalarTieKernel for InlineConstraintKernel {
            fn eval_f64(&self, __args: &[f64]) -> f64 {
                #[allow(dead_code)]
                type S = f64;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
            fn eval_dual(&self, __args: &[$crate::autodiff::Dual]) -> $crate::autodiff::Dual {
                #[allow(dead_code)]
                type S = $crate::autodiff::Dual;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
            fn eval_jet2(&self, __args: &[$crate::autodiff::Jet2]) -> $crate::autodiff::Jet2 {
                #[allow(dead_code)]
                type S = $crate::autodiff::Jet2;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
        }
        let deps: Vec<String> = vec![$($crate::params::ParamKey::as_param_name(&$dep).to_owned()),+];
        $crate::constraints::Constraint::leq(deps, InlineConstraintKernel)
    }};
}

/// General differentiable parameter constraint.
#[derive(Debug, Clone)]
pub enum Constraint {
    /// Inequality constraint $c(\theta) \le 0$ (e.g., $\mu_1 - \mu_2 + 5 \le 0$).
    Leq(NonlinearTie),
    /// Equality constraint $h(\theta) = 0$ (e.g., $\sum_k w_k - 1 = 0$).
    Eq(NonlinearTie),
}

impl Constraint {
    /// Construct an inequality constraint $c(\theta) \le 0$ from a [`ScalarTieKernel`].
    pub fn leq<K: ParamKey>(
        inputs: impl IntoIterator<Item = K>,
        kernel: impl ScalarTieKernel,
    ) -> Self {
        Self::Leq(NonlinearTie {
            inputs: inputs
                .into_iter()
                .map(|k| k.as_param_name().to_owned())
                .collect(),
            kernel: Arc::new(kernel),
        })
    }

    /// Construct an equality constraint $h(\theta) = 0$ from a [`ScalarTieKernel`].
    pub fn eq<K: ParamKey>(
        inputs: impl IntoIterator<Item = K>,
        kernel: impl ScalarTieKernel,
    ) -> Self {
        Self::Eq(NonlinearTie {
            inputs: inputs
                .into_iter()
                .map(|k| k.as_param_name().to_owned())
                .collect(),
            kernel: Arc::new(kernel),
        })
    }

    /// Convenience linear inequality: $\sum c_i \theta_i + \text{offset} \le 0$.
    pub fn linear_leq<K: ParamKey>(terms: impl IntoIterator<Item = (K, f64)>, offset: f64) -> Self {
        let (inputs, coeffs): (Vec<String>, Vec<f64>) = terms
            .into_iter()
            .map(|(k, c)| (k.as_param_name().to_owned(), c))
            .unzip();
        Self::Leq(NonlinearTie {
            inputs,
            kernel: Arc::new(LinearConstraintKernel { coeffs, offset }),
        })
    }

    /// Convenience linear equality: $\sum c_i \theta_i + \text{offset} = 0$.
    pub fn linear_eq<K: ParamKey>(terms: impl IntoIterator<Item = (K, f64)>, offset: f64) -> Self {
        let (inputs, coeffs): (Vec<String>, Vec<f64>) = terms
            .into_iter()
            .map(|(k, c)| (k.as_param_name().to_owned(), c))
            .unzip();
        Self::Eq(NonlinearTie {
            inputs,
            kernel: Arc::new(LinearConstraintKernel { coeffs, offset }),
        })
    }

    const fn inner(&self) -> &NonlinearTie {
        match self {
            Self::Leq(t) | Self::Eq(t) => t,
        }
    }
}

#[derive(Debug)]
struct LinearConstraintKernel {
    coeffs: Vec<f64>,
    offset: f64,
}

impl ScalarTieKernel for LinearConstraintKernel {
    fn eval_f64(&self, inputs: &[f64]) -> f64 {
        let mut acc = self.offset;
        for (&c, &v) in self.coeffs.iter().zip(inputs.iter()) {
            acc += c * v;
        }
        acc
    }

    fn eval_dual(&self, inputs: &[Dual]) -> Dual {
        let mut acc = Dual::constant(self.offset);
        for (&c, &v) in self.coeffs.iter().zip(inputs.iter()) {
            acc += Dual::constant(c) * v;
        }
        acc
    }

    fn eval_jet2(&self, inputs: &[Jet2]) -> Jet2 {
        let mut acc = Jet2::constant(self.offset);
        for (&c, &v) in self.coeffs.iter().zip(inputs.iter()) {
            acc += Jet2::constant(c) * v;
        }
        acc
    }
}

/// Smooth Powell–Hestenes–Rockafellar penalty kernel for one constraint at fixed `(mult, rho)`.
#[derive(Debug)]
struct AlPenaltyKernel {
    inner: Arc<dyn ScalarTieKernel>,
    is_eq: bool,
    mult: f64,
    rho: f64,
}

impl ScalarTieKernel for AlPenaltyKernel {
    fn eval_f64(&self, inputs: &[f64]) -> f64 {
        let c = self.inner.eval_f64(inputs);
        let shifted = self.rho * c + self.mult;
        if self.is_eq || shifted > 0.0 {
            0.5 * (shifted * shifted) / self.rho
        } else {
            0.0
        }
    }

    fn eval_dual(&self, inputs: &[Dual]) -> Dual {
        let c = self.inner.eval_dual(inputs);
        let shifted = Dual::constant(self.mult) + Dual::constant(self.rho) * c;
        if self.is_eq || shifted.re > 0.0 {
            Dual::constant(0.5 / self.rho) * shifted * shifted
        } else {
            Dual::constant(0.0)
        }
    }

    fn eval_jet2(&self, inputs: &[Jet2]) -> Jet2 {
        let c = self.inner.eval_jet2(inputs);
        let shifted = Jet2::constant(self.mult) + Jet2::constant(self.rho) * c;
        if self.is_eq || shifted.val > 0.0 {
            Jet2::constant(0.5 / self.rho) * shifted * shifted
        } else {
            Jet2::constant(0.0)
        }
    }
}

/// Powell–Hestenes–Rockafellar **Augmented Lagrangian** solver.
///
/// Wraps any smooth inner [`Solver<X>`] (e.g., [`Lbfgs`](crate::solvers::Lbfgs),
/// [`LbfgsB`](crate::solvers::LbfgsB), or [`TrustRegionLm`](crate::solvers::TrustRegionLm))
/// to enforce general differentiable inequality ($c(\theta) \le 0$) and equality
/// ($h(\theta) = 0$) constraints.
#[derive(Debug, Clone)]
pub struct AugmentedLagrangian<S> {
    /// Inner smooth solver run at each outer multiplier update.
    pub inner: S,
    /// List of inequality and equality constraints to enforce.
    pub constraints: Vec<Constraint>,
    /// Maximum number of outer Augmented Lagrangian iterations (default `25`).
    pub max_outer_iter: usize,
    /// Initial penalty weight $\rho_0 > 0$ (default `10.0`).
    pub initial_rho: f64,
    /// Penalty growth factor when constraint violation decreases slowly (default `5.0`).
    pub rho_scale: f64,
    /// Maximum penalty weight $\rho_{\max}$ (default `1e10`).
    pub max_rho: f64,
    /// Primal constraint feasibility tolerance (default `1e-7`).
    pub tol: f64,
}

impl<S> AugmentedLagrangian<S> {
    /// Create a new [`AugmentedLagrangian`] solver wrapping `inner` with `constraints`.
    pub const fn new(inner: S, constraints: Vec<Constraint>) -> Self {
        Self {
            inner,
            constraints,
            max_outer_iter: 25,
            initial_rho: 10.0,
            rho_scale: 5.0,
            max_rho: 1e10,
            tol: 1e-7,
        }
    }

    /// Append an additional [`Constraint`] to this solver.
    pub fn add_constraint(mut self, constraint: Constraint) -> Self {
        self.constraints.push(constraint);
        self
    }

    /// Set the primal feasibility tolerance.
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set the initial penalty parameter $\rho_0$.
    pub const fn with_initial_rho(mut self, rho: f64) -> Self {
        self.initial_rho = rho;
        self
    }
}

impl<X: Copy + Send + Sync + 'static, S: Solver<X>> Solver<X> for AugmentedLagrangian<S> {
    /// The covariance is projected onto the active-constraint nullspace in latent
    /// coordinates, which a bound-free recompute would discard.
    fn supports_unconstrained_covariance(&self) -> bool {
        false
    }

    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        if self.constraints.is_empty() {
            return self.inner.solve(compiled, problem, scratch);
        }
        if self.max_outer_iter == 0
            || !self.initial_rho.is_finite()
            || self.initial_rho <= 0.0
            || !self.rho_scale.is_finite()
            || self.rho_scale <= 1.0
            || !self.max_rho.is_finite()
            || self.max_rho < self.initial_rho
            || !self.tol.is_finite()
            || self.tol < 0.0
        {
            return Err(FitError::InvalidConfig(
                "AugmentedLagrangian requires max_outer_iter > 0, initial_rho > 0, rho_scale > 1, max_rho >= initial_rho, tol >= 0",
            ));
        }
        // Validate all constraint parameter references
        for c in &self.constraints {
            for name in &c.inner().inputs {
                if compiled.mapping().index_of(name).is_none() {
                    return Err(FitError::UnknownParameter(name.clone()));
                }
            }
        }

        let mut mults = vec![0.0_f64; self.constraints.len()];
        let mut rho = self.initial_rho.max(1e-6);
        let mut current_compiled = compiled.clone();
        let mut prev_viol = f64::INFINITY;
        let mut last_max_viol = f64::INFINITY;
        let mut last_cv = vec![0.0_f64; self.constraints.len()];
        let mut total_niter = 0_usize;
        let mut total_nfev = 0_usize;
        let mut total_njev = 0_usize;
        let mut cost_history = Vec::new();
        let mut user_stopped = false;

        let mut last_report: Option<FitReport<X>> = None;
        let mut final_phi = compiled.initial_phi().to_vec();

        for _outer in 0..self.max_outer_iter {
            let mut priors = problem.priors.to_vec();
            for (idx, c) in self.constraints.iter().enumerate() {
                let nl = c.inner();
                priors.push(Prior::Custom(NonlinearTie {
                    inputs: nl.inputs.clone(),
                    kernel: Arc::new(AlPenaltyKernel {
                        inner: Arc::clone(&nl.kernel),
                        is_eq: matches!(c, Constraint::Eq(_)),
                        mult: mults[idx],
                        rho,
                    }),
                }));
            }

            let aug_problem = FitProblem {
                priors: &priors,
                ..problem.clone()
            };
            let rep = self.inner.solve(&current_compiled, &aug_problem, scratch)?;
            total_niter += rep.niter;
            total_nfev += rep.nfev;
            total_njev += rep.njev;
            if problem.record_history {
                cost_history.extend_from_slice(&rep.cost_history);
            }
            if rep.termination == TerminationReason::UserStopped {
                user_stopped = true;
            }

            // Evaluate primal constraint violations and update Lagrange multipliers
            let mut max_viol = 0.0_f64;
            for (idx, c) in self.constraints.iter().enumerate() {
                let nl = c.inner();
                let mut vals = Vec::with_capacity(nl.inputs.len());
                for name in &nl.inputs {
                    vals.push(rep.value(name.as_str())?);
                }
                let cv = nl.kernel.eval_f64(&vals);
                if !cv.is_finite() {
                    return Err(FitError::NonFiniteEvaluation);
                }
                last_cv[idx] = cv;
                match c {
                    Constraint::Eq(_) => {
                        max_viol = max_viol.max(cv.abs());
                        mults[idx] += rho * cv;
                    }
                    Constraint::Leq(_) => {
                        max_viol = max_viol.max(cv.max(0.0));
                        mults[idx] = (rho * cv + mults[idx]).max(0.0);
                    }
                }
            }
            last_max_viol = max_viol;

            // Warm-start next outer iteration from current solution
            let mut next_phi = Vec::with_capacity(compiled.n_free());
            for &param_idx in &compiled.mapping.free_to_param {
                let name = &compiled.mapping.names[param_idx];
                let v = rep.value(name.as_str())?;
                if let crate::params::ParamRole::Free { transform, .. } =
                    compiled.mapping.roles[param_idx]
                {
                    next_phi.push(transform.to_latent(v));
                }
            }
            if next_phi.len() == compiled.n_free() {
                final_phi.clone_from(&next_phi);
                current_compiled = compiled.with_initial_phi(&next_phi)?;
            }

            last_report = Some(rep);
            if user_stopped || max_viol <= self.tol {
                break;
            }
            if max_viol > 0.25 * prev_viol {
                rho = (rho * self.rho_scale).min(self.max_rho);
            }
            prev_viol = max_viol;
        }

        let inner_rep = last_report.ok_or(FitError::NonFiniteEvaluation)?;
        let term = if user_stopped {
            TerminationReason::UserStopped
        } else if last_max_viol <= self.tol {
            inner_rep.termination
        } else {
            TerminationReason::MaxIterations
        };

        // Rebuild report against the original `problem` (without artificial AL penalty terms).
        let mut final_rep = build_report(
            compiled,
            problem,
            scratch,
            final_phi,
            total_niter,
            total_nfev,
            total_njev,
            term,
        )?;
        final_rep.cost_history = cost_history;

        // Project covariance onto the tangent nullspace of active constraints:
        // Sigma_con = Sigma - Sigma * A^T * (A * Sigma * A^T)^+ * A * Sigma
        let p = compiled.n_free();
        let n_total = compiled.n_total_params();
        let mut active_rows: Vec<Vec<f64>> = Vec::new();
        for (idx, c) in self.constraints.iter().enumerate() {
            let is_active = match c {
                Constraint::Eq(_) => true,
                Constraint::Leq(_) => mults[idx] > 0.0 || last_cv[idx] >= -1e-6,
            };
            if !is_active {
                continue;
            }
            let nl = c.inner();
            let idxs: Vec<usize> = nl
                .inputs
                .iter()
                .map(|n| {
                    compiled
                        .mapping()
                        .index_of(n)
                        .ok_or_else(|| FitError::UnknownParameter(n.clone()))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut d_in = vec![Dual::constant(0.0); idxs.len()];
            let mut row = vec![0.0_f64; p];
            for (f, slot_f) in row.iter_mut().enumerate().take(p) {
                let col_off = f * n_total;
                for (slot, &ti) in idxs.iter().enumerate() {
                    d_in[slot] = Dual::new(scratch.theta[ti], scratch.m_jac[col_off + ti]);
                }
                let res = nl.kernel.eval_dual(&d_in);
                if res.eps.is_finite() {
                    *slot_f = res.eps;
                }
            }
            if row.iter().any(|&v| v.abs() > 0.0) {
                active_rows.push(row);
            }
        }

        if !active_rows.is_empty() && p > 0 {
            let q = active_rows.len();
            let mut a_mat = DMatrix::<f64>::zeros(q, p);
            for (r, row) in active_rows.iter().enumerate() {
                for (c_idx, &v) in row.iter().enumerate() {
                    a_mat[(r, c_idx)] = v;
                }
            }
            let s_a = &final_rep.cov_phi * a_mat.transpose();
            let asa = &a_mat * &s_a;
            if a_mat.iter().any(|v| !v.is_finite()) || asa.iter().any(|v| !v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }
            let eig = asa.symmetric_eigen();
            let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
            let tol = max_ev * 1e-13;
            let inv_ev = DVector::from_iterator(
                q,
                eig.eigenvalues
                    .iter()
                    .map(|&ev| if ev > tol { 1.0 / ev } else { 0.0 }),
            );
            let asa_inv =
                &eig.eigenvectors * DMatrix::from_diagonal(&inv_ev) * eig.eigenvectors.transpose();
            let mut cov_con = &final_rep.cov_phi - &s_a * asa_inv * s_a.transpose();

            // Determine independent active constraint rank from SVD of A so residual DOF
            // and scale_covar s^2 reflect the reduced parameter dimension (p - q_rank).
            let svd_a = a_mat.svd(false, false);
            let s_a_max = svd_a
                .singular_values
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            let q_rank = svd_a
                .singular_values
                .iter()
                .filter(|&&sv| sv > s_a_max * 1e-12)
                .count()
                .min(p);
            if q_rank > 0 {
                let penalized = !problem.priors.is_empty();
                let old_eff_dof = final_rep.effective_dof;
                let new_eff_dof = (old_eff_dof - (q_rank as f64)).max(0.0);
                let old_resid_dof = if penalized {
                    ((final_rep.n_active as f64) - old_eff_dof).max(0.0)
                } else {
                    final_rep.dof as f64
                };
                let new_resid_dof = if penalized {
                    ((final_rep.n_active as f64) - new_eff_dof).max(0.0)
                } else {
                    (final_rep.n_active.saturating_sub(p.saturating_sub(q_rank))) as f64
                };
                let new_dof = if penalized {
                    if new_resid_dof > 1e-6 {
                        (new_resid_dof.round() as usize).max(1)
                    } else {
                        0
                    }
                } else {
                    final_rep.n_active.saturating_sub(p.saturating_sub(q_rank))
                };
                if final_rep.scale_covar
                    && final_rep.objective == crate::objective::Objective::LeastSquares
                    && old_resid_dof > 1e-6
                    && new_resid_dof > 1e-6
                {
                    let ratio = old_resid_dof / new_resid_dof;
                    cov_con *= ratio;
                    final_rep.var_scale *= ratio;
                }
                final_rep.dof = new_dof;
                final_rep.effective_dof = new_eff_dof;
                final_rep.reduced_chisq =
                    (new_resid_dof > 1e-6).then(|| final_rep.chisq / new_resid_dof);
                final_rep.p_value = crate::report::compute_gof_p_value(
                    final_rep.chisq,
                    new_dof,
                    final_rep.scale_covar,
                    &final_rep.objective,
                    final_rep.loss,
                );
            }

            // Symmetrize and project onto PSD cone so nullspace cancellation never leaves negative variances
            for r in 0..p {
                for c_idx in 0..r {
                    let avg = 0.5 * (cov_con[(r, c_idx)] + cov_con[(c_idx, r)]);
                    cov_con[(r, c_idx)] = avg;
                    cov_con[(c_idx, r)] = avg;
                }
            }
            if cov_con.iter().any(|v| !v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }
            let eig_con = cov_con.symmetric_eigen();
            let pos_ev_con =
                DVector::from_iterator(p, eig_con.eigenvalues.iter().map(|&ev| ev.max(0.0)));
            let mut cov_psd = &eig_con.eigenvectors
                * DMatrix::from_diagonal(&pos_ev_con)
                * eig_con.eigenvectors.transpose();
            for r in 0..p {
                cov_psd[(r, r)] = cov_psd[(r, r)].max(0.0);
                for c_idx in 0..r {
                    let avg = 0.5 * (cov_psd[(r, c_idx)] + cov_psd[(c_idx, r)]);
                    cov_psd[(r, c_idx)] = avg;
                    cov_psd[(c_idx, r)] = avg;
                }
            }
            final_rep.cov_phi = cov_psd;

            let mut m_mat = DMatrix::<f64>::zeros(n_total, p);
            for c_idx in 0..p {
                for r in 0..n_total {
                    m_mat[(r, c_idx)] = scratch.m_jac[c_idx * n_total + r];
                }
            }
            let mut phys_cov = &m_mat * &final_rep.cov_phi * m_mat.transpose();
            for r in 0..n_total {
                phys_cov[(r, r)] = phys_cov[(r, r)].max(0.0);
                for c_idx in 0..r {
                    let avg = 0.5 * (phys_cov[(r, c_idx)] + phys_cov[(c_idx, r)]);
                    phys_cov[(r, c_idx)] = avg;
                    phys_cov[(c_idx, r)] = avg;
                }
            }
            final_rep.covariance = phys_cov;
            for i in 0..n_total {
                let si = final_rep.covariance[(i, i)].max(0.0).sqrt();
                final_rep
                    .uncertainties
                    .insert(final_rep.param_names[i].clone(), si);
                for j in 0..n_total {
                    let sj = final_rep.covariance[(j, j)].max(0.0).sqrt();
                    final_rep.correlation[(i, j)] = if si > 0.0 && sj > 0.0 {
                        (final_rep.covariance[(i, j)] / (si * sj)).clamp(-1.0, 1.0)
                    } else if i == j {
                        1.0
                    } else {
                        0.0
                    };
                }
            }
            // Recompute leaf & nested composite derived standard errors against constrained covariance
            final_rep.derived =
                compiled.compute_derived_values(&scratch.theta, &final_rep.covariance);
            if !final_rep.var_scale.is_finite()
                || final_rep.reduced_chisq.is_some_and(|v| !v.is_finite())
                || final_rep.p_value.is_some_and(|v| !v.is_finite())
                || final_rep.cov_phi.iter().any(|v| !v.is_finite())
                || final_rep.covariance.iter().any(|v| !v.is_finite())
                || final_rep.correlation.iter().any(|v| !v.is_finite())
                || final_rep
                    .derived
                    .values()
                    .any(|dv| !dv.value.is_finite() || !dv.stderr.is_finite())
            {
                return Err(FitError::NonFiniteEvaluation);
            }
        }

        Ok(final_rep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Model;
    use crate::models::Constant;
    use crate::params::Tie;
    use crate::solvers::TrustRegionLm;

    #[test]
    fn overflowing_tied_covariance_returns_error_instead_of_non_finite_report() {
        let c0 = Constant::new("p0_");
        let c1 = Constant::new("p1_");
        let n0 = c0.c0();
        let n1 = c1.c0();
        let model = Model::leaf(c0) + c1;
        let mut params = model.make_params().unwrap();
        params.set(&n0, 0.0).unwrap();
        params.tie(&n1, Tie::scale(&n0, 1e154)).unwrap();

        let x = [0.0_f64, 1.0, 2.0, 3.0];
        let y = [1e154_f64, -1e154, 1e154, -1e154];
        let res = model
            .fit(&params, &x, &y)
            .solver(TrustRegionLm::default().with_max_iter(1))
            .run();
        if let Ok(rep) = res {
            assert!(rep.covariance.iter().all(|v| v.is_finite()));
            assert!(rep.correlation.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn active_equality_constraint_on_collinear_sum_keeps_projected_covariance_psd() {
        let c0 = Constant::new("p0_");
        let c1 = Constant::new("p1_");
        let c2 = Constant::new("p2_");
        let n0 = c0.c0();
        let n1 = c1.c0();
        let model = Model::leaf(c0) + c1 + c2;
        let mut params = model.make_params().unwrap();
        params.set(&n0, 2.0).unwrap();
        params.tie(&n1, Tie::scale(&n0, -3.5)).unwrap();

        let con = Constraint::linear_eq([(&n0, 1.0)], -2.0);
        let mut al =
            AugmentedLagrangian::new(TrustRegionLm::default().with_max_iter(10), vec![con]);
        al.max_outer_iter = 4;
        let x = [0.0_f64, 1.0, 2.0, 3.0];
        let y = [100.0_f64, 105.0, 95.0, 100.0];
        let rep = model.fit(&params, &x, &y).solver(al).run().unwrap();
        for i in 0..rep.param_names.len() {
            assert!(rep.covariance[(i, i)] >= 0.0);
        }
    }
}
