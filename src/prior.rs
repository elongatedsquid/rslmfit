//! Composable Bayesian log-priors and Tikhonov/smoothness regularization penalties
//! for Maximum A Posteriori (MAP) estimation.
//!
//! Priors attach to any [`FitBuilder`](crate::solver::FitBuilder) via `.prior(...)`
//! or `.priors(...)`, contributing to the objective cost, exact gradient, Gauss-Newton /
//! Fisher information matrix, and posterior parameter covariance.

use nalgebra::{DMatrix, DVector};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::autodiff::{Dual, Jet2};
use crate::error::{FitError, Result};
use crate::params::{NonlinearTie, ParamKey, ParamMapping, ScalarTieKernel};
use crate::tape::EvalScratch;

/// Construct a custom differentiable [`Prior::Custom`] from an inline expression
/// generic over [`Scalar`](crate::autodiff::Scalar).
///
/// Supports either slice syntax `prior_expr!([p1, p2], |v| ...)` or named-argument
/// syntax `prior_expr!([p1, p2] => |a, b| ...)`.
#[macro_export]
macro_rules! prior_expr {
    ([$($dep:expr),+ $(,)?], |$v:ident| $body:expr) => {{
        #[derive(Debug)]
        struct InlinePriorKernel;
        impl $crate::params::ScalarTieKernel for InlinePriorKernel {
            fn eval_f64(&self, $v: &[f64]) -> f64 {
                #[allow(dead_code)]
                type S = f64;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $body
            }
            fn eval_dual(&self, $v: &[$crate::autodiff::Dual]) -> $crate::autodiff::Dual {
                #[allow(dead_code)]
                type S = $crate::autodiff::Dual;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $body
            }
            fn eval_jet2(&self, $v: &[$crate::autodiff::Jet2]) -> $crate::autodiff::Jet2 {
                #[allow(dead_code)]
                type S = $crate::autodiff::Jet2;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $body
            }
        }
        let deps: Vec<String> = vec![$($crate::params::ParamKey::as_param_name(&$dep).to_owned()),+];
        $crate::prior::Prior::custom(deps, InlinePriorKernel)
    }};
    ([$($dep:expr),+ $(,)?] => |$($arg:ident),+ $(,)?| $body:expr) => {{
        #[derive(Debug)]
        struct InlinePriorKernel;
        impl $crate::params::ScalarTieKernel for InlinePriorKernel {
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
        $crate::prior::Prior::custom(deps, InlinePriorKernel)
    }};
}

/// Differentiable negative log-prior / regularization penalty $U(\theta)$ added to
/// the scalar minimization objective ($\text{cost} \leftarrow \text{cost} + U(\theta)$).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Prior {
    /// Gaussian prior on a single parameter:
    /// $U(\theta) = \frac{1}{2}\left(\frac{\theta_j - \mu}{\sigma}\right)^2$.
    Gaussian {
        /// Name of the constrained parameter.
        param: String,
        /// Prior mean $\mu$.
        mean: f64,
        /// Prior standard deviation $\sigma > 0$.
        sigma: f64,
    },
    /// Finite-difference smoothness penalty (Tikhonov / P-spline roughness):
    /// $U(\theta) = \frac{\lambda}{2} \sum_k (\Delta^{\text{order}} \theta_k)^2$
    /// for `order` $\in \{1, 2\}$.
    SmoothnessL2 {
        /// Ordered parameter names along which finite differences are penalized.
        params: Vec<String>,
        /// Difference order (`1` for first differences $\theta_{k+1}-\theta_k$,
        /// `2` for second differences $\theta_{k+1}-2\theta_k+\theta_{k-1}$).
        order: usize,
        /// Penalty weight $\lambda \ge 0$.
        lambda: f64,
    },
    /// Arbitrary differentiable negative log-prior $U(\theta)$ evaluated over `f64`, `Dual`, and `Jet2`.
    Custom(NonlinearTie),
}

#[cfg(feature = "serde")]
#[derive(Serialize, Deserialize)]
enum SerializablePrior {
    Gaussian {
        param: String,
        mean: f64,
        sigma: f64,
    },
    SmoothnessL2 {
        params: Vec<String>,
        order: usize,
        lambda: f64,
    },
}

#[cfg(feature = "serde")]
impl Serialize for Prior {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let repr = match self {
            Self::Gaussian { param, mean, sigma } => SerializablePrior::Gaussian {
                param: param.clone(),
                mean: *mean,
                sigma: *sigma,
            },
            Self::SmoothnessL2 {
                params,
                order,
                lambda,
            } => SerializablePrior::SmoothnessL2 {
                params: params.clone(),
                order: *order,
                lambda: *lambda,
            },
            Self::Custom(_) => {
                return Err(serde::ser::Error::custom(
                    "Prior::Custom closures cannot be serialized",
                ));
            }
        };
        repr.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for Prior {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let repr = SerializablePrior::deserialize(deserializer)?;
        Ok(match repr {
            SerializablePrior::Gaussian { param, mean, sigma } => {
                Self::Gaussian { param, mean, sigma }
            }
            SerializablePrior::SmoothnessL2 {
                params,
                order,
                lambda,
            } => Self::SmoothnessL2 {
                params,
                order,
                lambda,
            },
        })
    }
}

impl Prior {
    /// Construct a Gaussian prior $\theta_j \sim \mathcal{N}(\mu, \sigma^2)$.
    pub fn gaussian(param: impl ParamKey, mean: f64, sigma: f64) -> Self {
        Self::Gaussian {
            param: param.as_param_name().to_owned(),
            mean,
            sigma,
        }
    }

    /// Construct a finite-difference L2 smoothness penalty (order `1` or `2`)
    /// with roughness weight `lambda >= 0` (used for P-splines and Tikhonov regularization).
    pub fn smoothness_l2<K: ParamKey>(
        params: impl IntoIterator<Item = K>,
        order: usize,
        lambda: f64,
    ) -> Self {
        Self::SmoothnessL2 {
            params: params
                .into_iter()
                .map(|k| k.as_param_name().to_owned())
                .collect(),
            order,
            lambda,
        }
    }

    /// Construct a custom differentiable negative log-prior $U(\theta)$.
    pub fn custom<K: ParamKey>(
        inputs: impl IntoIterator<Item = K>,
        kernel: impl ScalarTieKernel,
    ) -> Self {
        Self::Custom(NonlinearTie {
            inputs: inputs
                .into_iter()
                .map(|k| k.as_param_name().to_owned())
                .collect(),
            kernel: std::sync::Arc::new(kernel),
        })
    }

    /// Construct a Log-Normal prior $\ln \theta_j \sim \mathcal{N}(\mu, \sigma^2)$ for $\theta_j > 0$:
    /// $U(\theta_j) = \ln\theta_j + \frac{1}{2}\left(\frac{\ln\theta_j - \mu}{\sigma}\right)^2$.
    pub fn log_normal(param: impl ParamKey, mu: f64, sigma: f64) -> Self {
        #[derive(Debug)]
        struct LogNormalKernel {
            mu: f64,
            inv_sigma: f64,
        }
        impl ScalarTieKernel for LogNormalKernel {
            fn eval_f64(&self, args: &[f64]) -> f64 {
                if !self.mu.is_finite() || !self.inv_sigma.is_finite() || self.inv_sigma <= 0.0 {
                    return f64::NAN;
                }
                let x = args[0];
                if x <= 0.0 {
                    return f64::NAN;
                }
                let lx = x.ln();
                let z = (lx - self.mu) * self.inv_sigma;
                (0.5 * z).mul_add(z, lx)
            }
            fn eval_dual(&self, args: &[Dual]) -> Dual {
                let x = args[0];
                if x.re <= 0.0 {
                    return Dual::constant(f64::NAN);
                }
                let lx = crate::autodiff::Scalar::ln(x);
                let z = (lx - self.mu) * self.inv_sigma;
                lx + 0.5 * z * z
            }
            fn eval_jet2(&self, args: &[Jet2]) -> Jet2 {
                let x = args[0];
                if x.val <= 0.0 {
                    return Jet2::constant(f64::NAN);
                }
                let lx = crate::autodiff::Scalar::ln(x);
                let z = (lx - self.mu) * self.inv_sigma;
                lx + 0.5 * z * z
            }
        }
        Self::custom(
            [param],
            LogNormalKernel {
                mu,
                inv_sigma: if sigma > 0.0 { 1.0 / sigma } else { f64::NAN },
            },
        )
    }

    /// Construct a Half-Normal prior $\theta_j \sim \mathcal{N}_+(0, \sigma^2)$ for $\theta_j \ge 0$:
    /// $U(\theta_j) = \frac{1}{2}(\theta_j / \sigma)^2$ for $\theta_j \ge 0$.
    pub fn half_normal(param: impl ParamKey, sigma: f64) -> Self {
        #[derive(Debug)]
        struct HalfNormalKernel {
            inv_sigma: f64,
        }
        impl ScalarTieKernel for HalfNormalKernel {
            fn eval_f64(&self, args: &[f64]) -> f64 {
                if !self.inv_sigma.is_finite() || self.inv_sigma <= 0.0 || args[0] < 0.0 {
                    return f64::NAN;
                }
                let z = args[0] * self.inv_sigma;
                0.5 * z * z
            }
            fn eval_dual(&self, args: &[Dual]) -> Dual {
                if args[0].re < 0.0 {
                    return Dual::constant(f64::NAN);
                }
                let z = args[0] * self.inv_sigma;
                0.5 * z * z
            }
            fn eval_jet2(&self, args: &[Jet2]) -> Jet2 {
                if args[0].val < 0.0 {
                    return Jet2::constant(f64::NAN);
                }
                let z = args[0] * self.inv_sigma;
                0.5 * z * z
            }
        }
        Self::custom(
            [param],
            HalfNormalKernel {
                inv_sigma: if sigma > 0.0 { 1.0 / sigma } else { f64::NAN },
            },
        )
    }

    /// Construct a heavy-tailed Student-$t$ prior $\theta_j \sim t_\nu(\mu, s^2)$:
    /// $U(\theta_j) = \frac{\nu + 1}{2}\ln\!\left(1 + \frac{(\theta_j - \mu)^2}{\nu s^2}\right)$.
    pub fn student_t(param: impl ParamKey, mean: f64, scale: f64, nu: f64) -> Self {
        #[derive(Debug)]
        struct StudentTKernel {
            mean: f64,
            inv_scale: f64,
            nu: f64,
        }
        impl ScalarTieKernel for StudentTKernel {
            fn eval_f64(&self, args: &[f64]) -> f64 {
                if !self.mean.is_finite()
                    || !self.inv_scale.is_finite()
                    || self.inv_scale <= 0.0
                    || !self.nu.is_finite()
                    || self.nu <= 0.0
                {
                    return f64::NAN;
                }
                let z = (args[0] - self.mean) * self.inv_scale;
                0.5 * (self.nu + 1.0) * ((z * z) / self.nu).ln_1p()
            }
            fn eval_dual(&self, args: &[Dual]) -> Dual {
                let z = (args[0] - self.mean) * self.inv_scale;
                0.5 * (self.nu + 1.0) * crate::autodiff::Scalar::ln_1p((z * z) / self.nu)
            }
            fn eval_jet2(&self, args: &[Jet2]) -> Jet2 {
                let z = (args[0] - self.mean) * self.inv_scale;
                0.5 * (self.nu + 1.0) * crate::autodiff::Scalar::ln_1p((z * z) / self.nu)
            }
        }
        Self::custom(
            [param],
            StudentTKernel {
                mean,
                inv_scale: if scale > 0.0 { 1.0 / scale } else { f64::NAN },
                nu,
            },
        )
    }

    /// Construct a smooth Laplace ($L_1$ sparsity) prior $\theta_j \sim \text{Laplace}(\text{loc}, b)$:
    /// $U(\theta_j) = \frac{\sqrt{(\theta_j - \text{loc})^2 + \epsilon^2}}{b}$ with $\epsilon = 10^{-12} b$.
    pub fn laplace(param: impl ParamKey, loc: f64, scale: f64) -> Self {
        #[derive(Debug)]
        struct LaplaceKernel {
            loc: f64,
            inv_scale: f64,
            eps2: f64,
        }
        impl ScalarTieKernel for LaplaceKernel {
            fn eval_f64(&self, args: &[f64]) -> f64 {
                if !self.loc.is_finite() || !self.inv_scale.is_finite() || self.inv_scale <= 0.0 {
                    return f64::NAN;
                }
                let d = args[0] - self.loc;
                d.mul_add(d, self.eps2).sqrt() * self.inv_scale
            }
            fn eval_dual(&self, args: &[Dual]) -> Dual {
                let d = args[0] - self.loc;
                crate::autodiff::Scalar::sqrt(d * d + self.eps2) * self.inv_scale
            }
            fn eval_jet2(&self, args: &[Jet2]) -> Jet2 {
                let d = args[0] - self.loc;
                crate::autodiff::Scalar::sqrt(d * d + self.eps2) * self.inv_scale
            }
        }
        let eps = 1e-12 * scale.abs().max(1.0);
        Self::custom(
            [param],
            LaplaceKernel {
                loc,
                inv_scale: if scale > 0.0 { 1.0 / scale } else { f64::NAN },
                eps2: eps * eps,
            },
        )
    }

    /// Construct a flat Uniform box prior on `[min, max]` ($U = 0$ inside, non-finite outside).
    pub fn uniform(param: impl ParamKey, min: f64, max: f64) -> Self {
        #[derive(Debug)]
        struct UniformKernel {
            min: f64,
            max: f64,
        }
        impl ScalarTieKernel for UniformKernel {
            fn eval_f64(&self, args: &[f64]) -> f64 {
                if self.min.is_finite()
                    && self.max.is_finite()
                    && self.min < self.max
                    && args[0] >= self.min
                    && args[0] <= self.max
                {
                    0.0
                } else {
                    f64::NAN
                }
            }
            fn eval_dual(&self, args: &[Dual]) -> Dual {
                if args[0].re >= self.min && args[0].re <= self.max {
                    Dual::constant(0.0)
                } else {
                    Dual::constant(f64::NAN)
                }
            }
            fn eval_jet2(&self, args: &[Jet2]) -> Jet2 {
                if args[0].val >= self.min && args[0].val <= self.max {
                    Jet2::constant(0.0)
                } else {
                    Jet2::constant(f64::NAN)
                }
            }
        }
        Self::custom([param], UniformKernel { min, max })
    }

    /// Validate numerical parameters and parameter names against `mapping`.
    pub fn validate(&self, mapping: &ParamMapping) -> Result<()> {
        match self {
            Self::Gaussian { param, mean, sigma } => {
                if !mean.is_finite() || !sigma.is_finite() {
                    return Err(FitError::NonFiniteInput("prior gaussian"));
                }
                if *sigma <= 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Prior::Gaussian sigma must be strictly positive",
                    ));
                }
                if mapping.index_of(param).is_none() {
                    return Err(FitError::UnknownParameter(param.clone()));
                }
            }
            Self::SmoothnessL2 {
                params,
                order,
                lambda,
            } => {
                if !lambda.is_finite() {
                    return Err(FitError::NonFiniteInput("prior smoothness lambda"));
                }
                if *lambda < 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Prior::SmoothnessL2 lambda must be non-negative",
                    ));
                }
                if *order != 1 && *order != 2 {
                    return Err(FitError::InvalidConfig(
                        "Prior::SmoothnessL2 order must be 1 or 2",
                    ));
                }
                if params.len() <= *order {
                    return Err(FitError::InvalidConfig(
                        "Prior::SmoothnessL2 requires more parameters than difference order",
                    ));
                }
                for name in params {
                    if mapping.index_of(name).is_none() {
                        return Err(FitError::UnknownParameter(name.clone()));
                    }
                }
            }
            Self::Custom(nl) => {
                for name in &nl.inputs {
                    if mapping.index_of(name).is_none() {
                        return Err(FitError::UnknownParameter(name.clone()));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Evaluate total negative log-prior cost $U(\theta(\phi))$ using already-decoded `scratch.theta`.
pub(crate) fn eval_priors_cost(
    priors: &[Prior],
    mapping: &ParamMapping,
    scratch: &EvalScratch,
) -> Result<f64> {
    if priors.is_empty() {
        return Ok(0.0);
    }
    let theta = &scratch.theta;
    let mut total = 0.0_f64;
    for prior in priors {
        match prior {
            Prior::Gaussian { param, mean, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let z = (theta[idx] - mean) / sigma;
                total = 0.5f64.mul_add(z * z, total);
            }
            Prior::SmoothnessL2 {
                params,
                order,
                lambda,
            } => {
                if *lambda == 0.0 {
                    continue;
                }
                let idxs: Vec<usize> = params
                    .iter()
                    .map(|n| {
                        mapping
                            .index_of(n)
                            .ok_or_else(|| FitError::UnknownParameter(n.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut sum_sq = 0.0_f64;
                match *order {
                    1 => {
                        for w in idxs.windows(2) {
                            let d = theta[w[1]] - theta[w[0]];
                            sum_sq = d.mul_add(d, sum_sq);
                        }
                    }
                    2 => {
                        for w in idxs.windows(3) {
                            let d = (-2.0_f64).mul_add(theta[w[1]], theta[w[2]] + theta[w[0]]);
                            sum_sq = d.mul_add(d, sum_sq);
                        }
                    }
                    _ => {
                        return Err(FitError::InvalidConfig(
                            "Prior::SmoothnessL2 order must be 1 or 2",
                        ));
                    }
                }
                total = (0.5 * lambda).mul_add(sum_sq, total);
            }
            Prior::Custom(nl) => {
                let mut vals = Vec::with_capacity(nl.inputs.len());
                for name in &nl.inputs {
                    let idx = mapping
                        .index_of(name)
                        .ok_or_else(|| FitError::UnknownParameter(name.clone()))?;
                    vals.push(theta[idx]);
                }
                let u = nl.kernel.eval_f64(&vals);
                if !u.is_finite() {
                    return Err(FitError::NonFiniteEvaluation);
                }
                total += u;
            }
        }
    }
    if !total.is_finite() {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(total)
}

/// Add negative log-prior cost AND **minimization gradient** $\nabla_\phi U(\theta(\phi))$
/// (uphill direction) into `grad_out` using already-decoded `scratch.theta` and `scratch.m_jac`.
pub(crate) fn add_priors_cost_and_grad(
    priors: &[Prior],
    mapping: &ParamMapping,
    scratch: &EvalScratch,
    grad_out: &mut [f64],
) -> Result<f64> {
    if priors.is_empty() {
        return Ok(0.0);
    }
    let n_total = mapping.n_total();
    let p = grad_out.len();
    let theta = &scratch.theta;
    let m_jac = &scratch.m_jac;
    let mut total = 0.0_f64;

    for prior in priors {
        match prior {
            Prior::Gaussian { param, mean, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let inv_s = 1.0 / sigma;
                let z = (theta[idx] - mean) * inv_s;
                total = 0.5f64.mul_add(z * z, total);
                let du_dtheta = z * inv_s;
                for (f, g) in grad_out.iter_mut().enumerate() {
                    *g = du_dtheta.mul_add(m_jac[f * n_total + idx], *g);
                }
            }
            Prior::SmoothnessL2 {
                params,
                order,
                lambda,
            } => {
                if *lambda == 0.0 {
                    continue;
                }
                let idxs: Vec<usize> = params
                    .iter()
                    .map(|n| {
                        mapping
                            .index_of(n)
                            .ok_or_else(|| FitError::UnknownParameter(n.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut sum_sq = 0.0_f64;
                match *order {
                    1 => {
                        for w in idxs.windows(2) {
                            let d = theta[w[1]] - theta[w[0]];
                            sum_sq = d.mul_add(d, sum_sq);
                            let ld = lambda * d;
                            for (f, g) in grad_out.iter_mut().enumerate() {
                                let dm = m_jac[f * n_total + w[1]] - m_jac[f * n_total + w[0]];
                                *g = ld.mul_add(dm, *g);
                            }
                        }
                    }
                    2 => {
                        for w in idxs.windows(3) {
                            let d = (-2.0_f64).mul_add(theta[w[1]], theta[w[2]] + theta[w[0]]);
                            sum_sq = d.mul_add(d, sum_sq);
                            let ld = lambda * d;
                            for (f, g) in grad_out.iter_mut().enumerate() {
                                let dm = (-2.0_f64).mul_add(
                                    m_jac[f * n_total + w[1]],
                                    m_jac[f * n_total + w[2]] + m_jac[f * n_total + w[0]],
                                );
                                *g = ld.mul_add(dm, *g);
                            }
                        }
                    }
                    _ => {
                        return Err(FitError::InvalidConfig(
                            "Prior::SmoothnessL2 order must be 1 or 2",
                        ));
                    }
                }
                total = (0.5 * lambda).mul_add(sum_sq, total);
            }
            Prior::Custom(nl) => {
                let idxs: Vec<usize> = nl
                    .inputs
                    .iter()
                    .map(|n| {
                        mapping
                            .index_of(n)
                            .ok_or_else(|| FitError::UnknownParameter(n.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut d_in = vec![Dual::constant(0.0); idxs.len()];
                let mut u_val = 0.0_f64;
                for (f, g_slot) in grad_out.iter_mut().enumerate().take(p) {
                    let col_off = f * n_total;
                    for (slot, &ti) in idxs.iter().enumerate() {
                        d_in[slot] = Dual::new(theta[ti], m_jac[col_off + ti]);
                    }
                    let res = nl.kernel.eval_dual(&d_in);
                    if !res.re.is_finite() || !res.eps.is_finite() {
                        return Err(FitError::NonFiniteEvaluation);
                    }
                    if f == 0 {
                        u_val = res.re;
                    }
                    *g_slot += res.eps;
                }
                total += u_val;
            }
        }
    }
    Ok(total)
}

/// Add quadratic prior Hessian $H_{\text{prior}}$ and descent RHS $-\nabla_\phi U$ into
/// `(h_mat, rhs)` (and return prior cost $U$).
pub(crate) fn add_priors_normal_equations(
    priors: &[Prior],
    mapping: &ParamMapping,
    scratch: &EvalScratch,
    h_mat: &mut DMatrix<f64>,
    rhs: &mut DVector<f64>,
) -> Result<f64> {
    if priors.is_empty() {
        return Ok(0.0);
    }
    let n_total = mapping.n_total();
    let p = rhs.len();
    let theta = &scratch.theta;
    let m_jac = &scratch.m_jac;
    let mut total = 0.0_f64;

    for prior in priors {
        match prior {
            Prior::Gaussian { param, mean, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let inv_s = 1.0 / sigma;
                let r = (mean - theta[idx]) * inv_s; // pseudo-residual (target - model)/sigma
                total = 0.5f64.mul_add(r * r, total);
                for c in 0..p {
                    let jc = inv_s * m_jac[c * n_total + idx];
                    rhs[c] = jc.mul_add(r, rhs[c]);
                    for k in c..p {
                        let jk = inv_s * m_jac[k * n_total + idx];
                        let v = jc.mul_add(jk, h_mat[(c, k)]);
                        h_mat[(c, k)] = v;
                        h_mat[(k, c)] = v;
                    }
                }
            }
            Prior::SmoothnessL2 {
                params,
                order,
                lambda,
            } => {
                if *lambda == 0.0 {
                    continue;
                }
                let sqrt_l = lambda.sqrt();
                let idxs: Vec<usize> = params
                    .iter()
                    .map(|n| {
                        mapping
                            .index_of(n)
                            .ok_or_else(|| FitError::UnknownParameter(n.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut row_j = vec![0.0_f64; p];
                match *order {
                    1 => {
                        for w in idxs.windows(2) {
                            let r = -sqrt_l * (theta[w[1]] - theta[w[0]]);
                            total = 0.5f64.mul_add(r * r, total);
                            for (c, slot) in row_j.iter_mut().enumerate() {
                                *slot = sqrt_l
                                    * (m_jac[c * n_total + w[1]] - m_jac[c * n_total + w[0]]);
                            }
                            for c in 0..p {
                                rhs[c] = row_j[c].mul_add(r, rhs[c]);
                                for k in c..p {
                                    let v = row_j[c].mul_add(row_j[k], h_mat[(c, k)]);
                                    h_mat[(c, k)] = v;
                                    h_mat[(k, c)] = v;
                                }
                            }
                        }
                    }
                    2 => {
                        for w in idxs.windows(3) {
                            let d = (-2.0_f64).mul_add(theta[w[1]], theta[w[2]] + theta[w[0]]);
                            let r = -sqrt_l * d;
                            total = 0.5f64.mul_add(r * r, total);
                            for (c, slot) in row_j.iter_mut().enumerate() {
                                *slot = sqrt_l
                                    * (-2.0_f64).mul_add(
                                        m_jac[c * n_total + w[1]],
                                        m_jac[c * n_total + w[2]] + m_jac[c * n_total + w[0]],
                                    );
                            }
                            for c in 0..p {
                                rhs[c] = row_j[c].mul_add(r, rhs[c]);
                                for k in c..p {
                                    let v = row_j[c].mul_add(row_j[k], h_mat[(c, k)]);
                                    h_mat[(c, k)] = v;
                                    h_mat[(k, c)] = v;
                                }
                            }
                        }
                    }
                    _ => {
                        return Err(FitError::InvalidConfig(
                            "Prior::SmoothnessL2 order must be 1 or 2",
                        ));
                    }
                }
            }
            Prior::Custom(nl) => {
                // Exact gradient + full p x p Jet2-polarized Hessian (PSD-projected)
                let idxs: Vec<usize> = nl
                    .inputs
                    .iter()
                    .map(|n| {
                        mapping
                            .index_of(n)
                            .ok_or_else(|| FitError::UnknownParameter(n.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut j_in = vec![Jet2::constant(0.0); idxs.len()];
                let mut u_val = 0.0_f64;
                let mut diag_d2 = vec![0.0_f64; p];
                let mut h_prior = DMatrix::<f64>::zeros(p, p);

                for c in 0..p {
                    let col_off = c * n_total;
                    for (slot, &ti) in idxs.iter().enumerate() {
                        j_in[slot] = Jet2::new(theta[ti], m_jac[col_off + ti], 0.0);
                    }
                    let res = nl.kernel.eval_jet2(&j_in);
                    if !res.val.is_finite() || !res.d1.is_finite() {
                        return Err(FitError::NonFiniteEvaluation);
                    }
                    if c == 0 {
                        u_val = res.val;
                    }
                    rhs[c] -= res.d1;
                    let d2 = if res.d2.is_finite() { res.d2 } else { 0.0 };
                    diag_d2[c] = d2;
                    h_prior[(c, c)] = d2;
                }
                for c in 0..p {
                    let off_c = c * n_total;
                    for k in (c + 1)..p {
                        let off_k = k * n_total;
                        let mut any_both = false;
                        for (slot, &ti) in idxs.iter().enumerate() {
                            let dc = m_jac[off_c + ti];
                            let dk = m_jac[off_k + ti];
                            if dc != 0.0 || dk != 0.0 {
                                any_both = true;
                            }
                            j_in[slot] = Jet2::new(theta[ti], dc + dk, 0.0);
                        }
                        if !any_both {
                            continue;
                        }
                        let res = nl.kernel.eval_jet2(&j_in);
                        if res.d2.is_finite() {
                            let h_ck = 0.5 * (res.d2 - diag_d2[c] - diag_d2[k]);
                            h_prior[(c, k)] = h_ck;
                            h_prior[(k, c)] = h_ck;
                        }
                    }
                }
                // Project symmetric custom prior Hessian onto PSD cone so Gauss-Newton stays descent
                let eig = h_prior.symmetric_eigen();
                let pos_ev = DVector::from_iterator(
                    p,
                    eig.eigenvalues.iter().map(|&ev| ev.max(0.0)),
                );
                let h_psd = &eig.eigenvectors
                    * DMatrix::from_diagonal(&pos_ev)
                    * eig.eigenvectors.transpose();
                *h_mat += h_psd;
                total += u_val;
            }
        }
    }
    Ok(total)
}

/// Count how many quadratic pseudo-residual rows `priors` contribute (for direct QR augmentation).
pub(crate) fn count_quadratic_prior_rows(priors: &[Prior]) -> usize {
    let mut rows = 0_usize;
    for prior in priors {
        match prior {
            Prior::Gaussian { .. } => rows += 1,
            Prior::SmoothnessL2 {
                params,
                order,
                lambda,
            } if *lambda > 0.0 && params.len() > *order => {
                rows += params.len() - order;
            }
            _ => {}
        }
    }
    rows
}

/// Fill quadratic prior pseudo-residual rows into `jw_mat[row_start..]` and `rw_vec[row_start..]`.
/// Returns `Ok(prior_cost)` if all priors are quadratic, or `Err` if a `Prior::Custom` is present.
pub(crate) fn append_quadratic_prior_rows(
    priors: &[Prior],
    mapping: &ParamMapping,
    scratch: &EvalScratch,
    row_start: usize,
    jw_mat: &mut DMatrix<f64>,
    rw_vec: &mut DVector<f64>,
) -> Result<f64> {
    let n_total = mapping.n_total();
    let p = jw_mat.ncols();
    let theta = &scratch.theta;
    let m_jac = &scratch.m_jac;
    let mut row = row_start;
    let mut total = 0.0_f64;

    for prior in priors {
        match prior {
            Prior::Gaussian { param, mean, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let inv_s = 1.0 / sigma;
                let r = (mean - theta[idx]) * inv_s;
                rw_vec[row] = r;
                for c in 0..p {
                    jw_mat[(row, c)] = inv_s * m_jac[c * n_total + idx];
                }
                total = 0.5f64.mul_add(r * r, total);
                row += 1;
            }
            Prior::SmoothnessL2 {
                params,
                order,
                lambda,
            } => {
                if *lambda == 0.0 {
                    continue;
                }
                let sqrt_l = lambda.sqrt();
                let idxs: Vec<usize> = params
                    .iter()
                    .map(|n| {
                        mapping
                            .index_of(n)
                            .ok_or_else(|| FitError::UnknownParameter(n.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                match *order {
                    1 => {
                        for w in idxs.windows(2) {
                            let r = -sqrt_l * (theta[w[1]] - theta[w[0]]);
                            rw_vec[row] = r;
                            for c in 0..p {
                                jw_mat[(row, c)] = sqrt_l
                                    * (m_jac[c * n_total + w[1]] - m_jac[c * n_total + w[0]]);
                            }
                            total = 0.5f64.mul_add(r * r, total);
                            row += 1;
                        }
                    }
                    2 => {
                        for w in idxs.windows(3) {
                            let d = (-2.0_f64).mul_add(theta[w[1]], theta[w[2]] + theta[w[0]]);
                            let r = -sqrt_l * d;
                            rw_vec[row] = r;
                            for c in 0..p {
                                jw_mat[(row, c)] = sqrt_l
                                    * (-2.0_f64).mul_add(
                                        m_jac[c * n_total + w[1]],
                                        m_jac[c * n_total + w[2]] + m_jac[c * n_total + w[0]],
                                    );
                            }
                            total = 0.5f64.mul_add(r * r, total);
                            row += 1;
                        }
                    }
                    _ => {
                        return Err(FitError::InvalidConfig(
                            "Prior::SmoothnessL2 order must be 1 or 2",
                        ));
                    }
                }
            }
            Prior::Custom(_) => {
                return Err(FitError::InvalidConfig(
                    "Prior::Custom requires normal-equations or gradient-based solve",
                ));
            }
        }
    }
    Ok(total)
}
