//! General differentiable inequality ($c(\theta) \le 0$) and equality
//! ($h(\theta) = 0$) constraints solved via the Powell–Hestenes–Rockafellar
//! **Augmented Lagrangian** method (`AugmentedLagrangian<S>`).

use std::sync::Arc;

use crate::autodiff::{Dual, Jet2};
use crate::error::{FitError, Result};
use crate::params::{NonlinearTie, ParamKey, ScalarTieKernel};
use crate::prior::Prior;
use crate::report::FitReport;
use crate::solver::{FitProblem, Solver};
use crate::tape::{CompiledModel, EvalScratch};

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
    pub fn linear_leq<K: ParamKey>(
        terms: impl IntoIterator<Item = (K, f64)>,
        offset: f64,
    ) -> Self {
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
    pub fn linear_eq<K: ParamKey>(
        terms: impl IntoIterator<Item = (K, f64)>,
        offset: f64,
    ) -> Self {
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
            acc = c.mul_add(v, acc);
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
        if self.is_eq {
            (0.5 * self.rho).mul_add(c * c, self.mult * c)
        } else {
            let shifted = self.rho.mul_add(c, self.mult);
            if shifted > 0.0 {
                self.mult.mul_add(-self.mult, shifted * shifted) / (2.0 * self.rho)
            } else {
                -(self.mult * self.mult) / (2.0 * self.rho)
            }
        }
    }

    fn eval_dual(&self, inputs: &[Dual]) -> Dual {
        let c = self.inner.eval_dual(inputs);
        if self.is_eq {
            Dual::constant(self.mult) * c + Dual::constant(0.5 * self.rho) * c * c
        } else {
            let shifted = Dual::constant(self.mult) + Dual::constant(self.rho) * c;
            let inv_2rho = Dual::constant(1.0 / (2.0 * self.rho));
            let m2 = Dual::constant(self.mult * self.mult);
            if shifted.re > 0.0 {
                (shifted * shifted - m2) * inv_2rho
            } else {
                -m2 * inv_2rho
            }
        }
    }

    fn eval_jet2(&self, inputs: &[Jet2]) -> Jet2 {
        let c = self.inner.eval_jet2(inputs);
        if self.is_eq {
            Jet2::constant(self.mult) * c + Jet2::constant(0.5 * self.rho) * c * c
        } else {
            let shifted = Jet2::constant(self.mult) + Jet2::constant(self.rho) * c;
            let inv_2rho = Jet2::constant(1.0 / (2.0 * self.rho));
            let m2 = Jet2::constant(self.mult * self.mult);
            if shifted.val > 0.0 {
                (shifted * shifted - m2) * inv_2rho
            } else {
                -m2 * inv_2rho
            }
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
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        if self.constraints.is_empty() {
            return self.inner.solve(compiled, problem, scratch);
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
        let mut total_niter = 0_usize;
        let mut total_nfev = 0_usize;
        let mut total_njev = 0_usize;

        let mut last_report: Option<FitReport<X>> = None;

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

            // Evaluate primal constraint violations and update Lagrange multipliers
            let mut max_viol = 0.0_f64;
            for (idx, c) in self.constraints.iter().enumerate() {
                let nl = c.inner();
                let mut vals = Vec::with_capacity(nl.inputs.len());
                for name in &nl.inputs {
                    vals.push(rep.value(name.as_str())?);
                }
                let cv = nl.kernel.eval_f64(&vals);
                match c {
                    Constraint::Eq(_) => {
                        max_viol = max_viol.max(cv.abs());
                        mults[idx] = rho.mul_add(cv, mults[idx]);
                    }
                    Constraint::Leq(_) => {
                        max_viol = max_viol.max(cv.max(0.0));
                        mults[idx] = rho.mul_add(cv, mults[idx]).max(0.0);
                    }
                }
            }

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
                current_compiled = compiled.with_initial_phi(&next_phi)?;
            }

            last_report = Some(rep);
            if max_viol <= self.tol {
                break;
            }
            if max_viol > 0.25 * prev_viol {
                rho = (rho * self.rho_scale).min(self.max_rho);
            }
            prev_viol = max_viol;
        }

        let mut final_rep = last_report.ok_or(FitError::NonFiniteEvaluation)?;
        final_rep.niter = total_niter;
        final_rep.nfev = total_nfev;
        final_rep.njev = total_njev;
        Ok(final_rep)
    }
}
