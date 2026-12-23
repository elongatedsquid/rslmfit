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

/// Axis direction for a 2D tensor-grid finite-difference roughness penalty
/// ([`Prior::SmoothnessGrid2D`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum GridAxis {
    /// Differences along horizontal $x$ index (`0..nx`) for each fixed $y$ row (`0..ny`),
    /// assuming row-major layout `idx = iy * nx + ix`.
    X,
    /// Differences along vertical $y$ index (`0..ny`) for each fixed $x$ column (`0..nx`),
    /// assuming row-major layout `idx = iy * nx + ix`.
    Y,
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
    /// Half-Normal prior $\theta_j \sim \mathcal{N}_+(0, \sigma^2)$ for $\theta_j \ge 0$:
    /// $U(\theta) = \frac{1}{2}(\theta_j / \sigma)^2$ on $\theta_j \ge 0$ (non-finite for $\theta_j < 0$).
    HalfNormal {
        /// Name of the constrained parameter.
        param: String,
        /// Scale parameter $\sigma > 0$.
        sigma: f64,
    },
    /// Log-Normal prior $\ln \theta_j \sim \mathcal{N}(\mu, \sigma^2)$ for $\theta_j > 0$:
    /// $U(\theta) = \ln\theta_j + \frac{1}{2}\left(\frac{\ln\theta_j - \mu}{\sigma}\right)^2$.
    LogNormal {
        /// Name of the constrained parameter.
        param: String,
        /// Log-space mean $\mu$.
        mu: f64,
        /// Log-space standard deviation $\sigma > 0$.
        sigma: f64,
    },
    /// Heavy-tailed Student-$t$ prior $\theta_j \sim t_\nu(\mu, s^2)$:
    /// $U(\theta) = \frac{\nu + 1}{2}\ln\!\left(1 + \frac{(\theta_j - \mu)^2}{\nu s^2}\right)$.
    StudentT {
        /// Name of the constrained parameter.
        param: String,
        /// Location parameter $\mu$.
        mean: f64,
        /// Scale parameter $s > 0$.
        scale: f64,
        /// Degrees of freedom $\nu > 0$.
        nu: f64,
    },
    /// Smooth Laplace ($L_1$ sparsity) prior $\theta_j \sim \text{Laplace}(\text{loc}, b)$:
    /// $U(\theta) = \frac{\sqrt{(\theta_j - \text{loc})^2 + \epsilon^2}}{b}$ with $\epsilon = 10^{-8} b$
    /// and bounded Gauss–Newton curvature $\le 1 / b^2$.
    Laplace {
        /// Name of the constrained parameter.
        param: String,
        /// Sparsity target / location $\text{loc}$.
        loc: f64,
        /// Laplace scale $b > 0$.
        scale: f64,
    },
    /// Flat Uniform box prior on `[min, max]` ($U = 0$ inside `[min, max]`, non-finite outside).
    Uniform {
        /// Name of the constrained parameter.
        param: String,
        /// Lower bound (inclusive).
        min: f64,
        /// Upper bound (inclusive, `min < max`).
        max: f64,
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
    /// 2D tensor-grid finite-difference smoothness penalty (Eilers & Marx 2003; Wood 2006)
    /// summing 1st- or 2nd-order differences across all rows (`GridAxis::X`) or all columns
    /// (`GridAxis::Y`) of a row-major `ny x nx` parameter grid under a single directional
    /// smoothing parameter $\lambda \ge 0$ (optimized automatically by
    /// [`FitBuilder::fit_auto_smooth`](crate::solver::FitBuilder::fit_auto_smooth)).
    SmoothnessGrid2D {
        /// Row-major (`ny` rows of `nx` columns, length `nx * ny`) parameter names.
        params: Vec<String>,
        /// Grid column count along $x$.
        nx: usize,
        /// Grid row count along $y$.
        ny: usize,
        /// Difference direction (`GridAxis::X` or `GridAxis::Y`).
        axis: GridAxis,
        /// Difference order (`1` or `2`).
        order: usize,
        /// Directional roughness weight $\lambda \ge 0$.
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
    HalfNormal {
        param: String,
        sigma: f64,
    },
    LogNormal {
        param: String,
        mu: f64,
        sigma: f64,
    },
    StudentT {
        param: String,
        mean: f64,
        scale: f64,
        nu: f64,
    },
    Laplace {
        param: String,
        loc: f64,
        scale: f64,
    },
    Uniform {
        param: String,
        min: f64,
        max: f64,
    },
    SmoothnessL2 {
        params: Vec<String>,
        order: usize,
        lambda: f64,
    },
    SmoothnessGrid2D {
        params: Vec<String>,
        nx: usize,
        ny: usize,
        axis: GridAxis,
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
            Self::HalfNormal { param, sigma } => SerializablePrior::HalfNormal {
                param: param.clone(),
                sigma: *sigma,
            },
            Self::LogNormal { param, mu, sigma } => SerializablePrior::LogNormal {
                param: param.clone(),
                mu: *mu,
                sigma: *sigma,
            },
            Self::StudentT {
                param,
                mean,
                scale,
                nu,
            } => SerializablePrior::StudentT {
                param: param.clone(),
                mean: *mean,
                scale: *scale,
                nu: *nu,
            },
            Self::Laplace { param, loc, scale } => SerializablePrior::Laplace {
                param: param.clone(),
                loc: *loc,
                scale: *scale,
            },
            Self::Uniform { param, min, max } => SerializablePrior::Uniform {
                param: param.clone(),
                min: *min,
                max: *max,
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
            Self::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } => SerializablePrior::SmoothnessGrid2D {
                params: params.clone(),
                nx: *nx,
                ny: *ny,
                axis: *axis,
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
            SerializablePrior::HalfNormal { param, sigma } => Self::HalfNormal { param, sigma },
            SerializablePrior::LogNormal { param, mu, sigma } => {
                Self::LogNormal { param, mu, sigma }
            }
            SerializablePrior::StudentT {
                param,
                mean,
                scale,
                nu,
            } => Self::StudentT {
                param,
                mean,
                scale,
                nu,
            },
            SerializablePrior::Laplace { param, loc, scale } => {
                Self::Laplace { param, loc, scale }
            }
            SerializablePrior::Uniform { param, min, max } => Self::Uniform { param, min, max },
            SerializablePrior::SmoothnessL2 {
                params,
                order,
                lambda,
            } => Self::SmoothnessL2 {
                params,
                order,
                lambda,
            },
            SerializablePrior::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } => Self::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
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

    /// Construct a 2D tensor-grid directional L2 smoothness penalty (`GridAxis::X` or `GridAxis::Y`,
    /// order `1` or `2`) over a row-major `ny x nx` parameter grid (Eilers & Marx 2003; Wood 2006).
    pub fn smoothness_grid_2d<K: ParamKey>(
        params: impl IntoIterator<Item = K>,
        nx: usize,
        ny: usize,
        axis: GridAxis,
        order: usize,
        lambda: f64,
    ) -> Self {
        Self::SmoothnessGrid2D {
            params: params
                .into_iter()
                .map(|k| k.as_param_name().to_owned())
                .collect(),
            nx,
            ny,
            axis,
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
        Self::LogNormal {
            param: param.as_param_name().to_owned(),
            mu,
            sigma,
        }
    }

    /// Construct a Half-Normal prior $\theta_j \sim \mathcal{N}_+(0, \sigma^2)$ for $\theta_j \ge 0$:
    /// $U(\theta_j) = \frac{1}{2}(\theta_j / \sigma)^2$ for $\theta_j \ge 0$.
    pub fn half_normal(param: impl ParamKey, sigma: f64) -> Self {
        Self::HalfNormal {
            param: param.as_param_name().to_owned(),
            sigma,
        }
    }

    /// Construct a heavy-tailed Student-$t$ prior $\theta_j \sim t_\nu(\mu, s^2)$:
    /// $U(\theta_j) = \frac{\nu + 1}{2}\ln\!\left(1 + \frac{(\theta_j - \mu)^2}{\nu s^2}\right)$.
    pub fn student_t(param: impl ParamKey, mean: f64, scale: f64, nu: f64) -> Self {
        Self::StudentT {
            param: param.as_param_name().to_owned(),
            mean,
            scale,
            nu,
        }
    }

    /// Construct a smooth Laplace ($L_1$ sparsity) prior $\theta_j \sim \text{Laplace}(\text{loc}, b)$:
    /// $U(\theta_j) = \frac{\sqrt{(\theta_j - \text{loc})^2 + \epsilon^2}}{b}$ with $\epsilon = 10^{-8} b$.
    pub fn laplace(param: impl ParamKey, loc: f64, scale: f64) -> Self {
        Self::Laplace {
            param: param.as_param_name().to_owned(),
            loc,
            scale,
        }
    }

    /// Construct a flat Uniform box prior on `[min, max]` ($U = 0$ inside, non-finite outside).
    pub fn uniform(param: impl ParamKey, min: f64, max: f64) -> Self {
        Self::Uniform {
            param: param.as_param_name().to_owned(),
            min,
            max,
        }
    }

    /// Validate numerical parameters and parameter names against `mapping`.
    pub fn validate(&self, mapping: &ParamMapping) -> Result<()> {
        let check_param = |name: &str| -> Result<()> {
            if mapping.index_of(name).is_none() {
                Err(FitError::UnknownParameter(name.to_owned()))
            } else {
                Ok(())
            }
        };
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
                check_param(param)?;
            }
            Self::HalfNormal { param, sigma } => {
                if !sigma.is_finite() {
                    return Err(FitError::NonFiniteInput("prior half_normal"));
                }
                if *sigma <= 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Prior::HalfNormal sigma must be strictly positive",
                    ));
                }
                check_param(param)?;
            }
            Self::LogNormal { param, mu, sigma } => {
                if !mu.is_finite() || !sigma.is_finite() {
                    return Err(FitError::NonFiniteInput("prior log_normal"));
                }
                if *sigma <= 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Prior::LogNormal sigma must be strictly positive",
                    ));
                }
                check_param(param)?;
            }
            Self::StudentT {
                param,
                mean,
                scale,
                nu,
            } => {
                if !mean.is_finite() || !scale.is_finite() || !nu.is_finite() {
                    return Err(FitError::NonFiniteInput("prior student_t"));
                }
                if *scale <= 0.0 || *nu <= 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Prior::StudentT scale and nu must be strictly positive",
                    ));
                }
                check_param(param)?;
            }
            Self::Laplace { param, loc, scale } => {
                if !loc.is_finite() || !scale.is_finite() {
                    return Err(FitError::NonFiniteInput("prior laplace"));
                }
                if *scale <= 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Prior::Laplace scale must be strictly positive",
                    ));
                }
                check_param(param)?;
            }
            Self::Uniform { param, min, max } => {
                if !min.is_finite() || !max.is_finite() {
                    return Err(FitError::NonFiniteInput("prior uniform"));
                }
                if *min >= *max {
                    return Err(FitError::InvalidConfig(
                        "Prior::Uniform requires min < max",
                    ));
                }
                check_param(param)?;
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
                    check_param(name)?;
                }
            }
            Self::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } => {
                if !lambda.is_finite() {
                    return Err(FitError::NonFiniteInput("prior smoothness_grid_2d lambda"));
                }
                if *lambda < 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Prior::SmoothnessGrid2D lambda must be non-negative",
                    ));
                }
                if *order != 1 && *order != 2 {
                    return Err(FitError::InvalidConfig(
                        "Prior::SmoothnessGrid2D order must be 1 or 2",
                    ));
                }
                if *nx == 0 || *ny == 0 || params.len() != nx.saturating_mul(*ny) {
                    return Err(FitError::InvalidConfig(
                        "Prior::SmoothnessGrid2D requires params.len() == nx * ny with nx, ny >= 1",
                    ));
                }
                let line_len = match axis {
                    GridAxis::X => *nx,
                    GridAxis::Y => *ny,
                };
                if line_len <= *order {
                    return Err(FitError::InvalidConfig(
                        "Prior::SmoothnessGrid2D axis dimension must exceed difference order",
                    ));
                }
                for name in params {
                    check_param(name)?;
                }
            }
            Self::Custom(nl) => {
                for name in &nl.inputs {
                    check_param(name)?;
                }
            }
        }
        Ok(())
    }
}

/// Extract 1D ordered parameter-index lines along `axis` from a row-major `ny x nx` grid.
pub(crate) fn extract_grid_2d_index_lines(
    params: &[String],
    nx: usize,
    ny: usize,
    axis: GridAxis,
    mapping: &ParamMapping,
) -> Result<Vec<Vec<usize>>> {
    if nx == 0 || ny == 0 || params.len() != nx.saturating_mul(ny) {
        return Err(FitError::InvalidConfig(
            "Prior::SmoothnessGrid2D requires params.len() == nx * ny",
        ));
    }
    let flat: Vec<usize> = params
        .iter()
        .map(|n| {
            mapping
                .index_of(n)
                .ok_or_else(|| FitError::UnknownParameter(n.clone()))
        })
        .collect::<Result<Vec<_>>>()?;
    let lines = match axis {
        GridAxis::X => (0..ny)
            .map(|iy| flat[iy * nx..(iy + 1) * nx].to_vec())
            .collect(),
        GridAxis::Y => (0..nx)
            .map(|ix| (0..ny).map(|iy| flat[iy * nx + ix]).collect())
            .collect(),
    };
    Ok(lines)
}

#[inline]
const fn grid_2d_diff_rows(nx: usize, ny: usize, axis: GridAxis, order: usize) -> usize {
    match axis {
        GridAxis::X => {
            if nx > order {
                ny.saturating_mul(nx - order)
            } else {
                0
            }
        }
        GridAxis::Y => {
            if ny > order {
                nx.saturating_mul(ny - order)
            } else {
                0
            }
        }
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
            Prior::HalfNormal { param, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if x < 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let z = x / sigma;
                total = 0.5f64.mul_add(z * z, total);
            }
            Prior::LogNormal { param, mu, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if x <= 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let lx = x.ln();
                let z = (lx - mu) / sigma;
                total += (0.5 * z).mul_add(z, lx);
            }
            Prior::StudentT {
                param,
                mean,
                scale,
                nu,
            } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let z = (theta[idx] - mean) / scale;
                total = (0.5 * (nu + 1.0)).mul_add(((z * z) / nu).ln_1p(), total);
            }
            Prior::Laplace { param, loc, scale } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let eps = 1e-8 * scale;
                let d = theta[idx] - loc;
                total += d.hypot(eps) / scale;
            }
            Prior::Uniform { param, min, max } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if !x.is_finite() || !(*min..=*max).contains(&x) {
                    return Err(FitError::NonFiniteEvaluation);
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
            Prior::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } => {
                if *lambda == 0.0 {
                    continue;
                }
                let lines = extract_grid_2d_index_lines(params, *nx, *ny, *axis, mapping)?;
                let mut sum_sq = 0.0_f64;
                for idxs in &lines {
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
                                "Prior::SmoothnessGrid2D order must be 1 or 2",
                            ));
                        }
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
    let p = grad_out.len();
    if p == 0 {
        return eval_priors_cost(priors, mapping, scratch);
    }
    let n_total = mapping.n_total();
    let theta = &scratch.theta;
    let m_jac = &scratch.m_jac;
    let mut total = 0.0_f64;

    for prior in priors {
        match prior {
            Prior::Gaussian { param, mean, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let z = (theta[idx] - mean) / sigma;
                total = 0.5f64.mul_add(z * z, total);
                let du_dtheta = z / sigma;
                for (f, g) in grad_out.iter_mut().enumerate() {
                    let mj = m_jac[f * n_total + idx];
                    if mj != 0.0 {
                        *g = du_dtheta.mul_add(mj, *g);
                    }
                }
            }
            Prior::HalfNormal { param, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if x < 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let z = x / sigma;
                total = 0.5f64.mul_add(z * z, total);
                let du_dtheta = z / sigma;
                for (f, g) in grad_out.iter_mut().enumerate() {
                    let mj = m_jac[f * n_total + idx];
                    if mj != 0.0 {
                        *g = du_dtheta.mul_add(mj, *g);
                    }
                }
            }
            Prior::LogNormal { param, mu, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if x <= 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let lx = x.ln();
                let z = (lx - mu) / sigma;
                total += (0.5 * z).mul_add(z, lx);
                let du_dtheta = (1.0 + z / sigma) / x;
                for (f, g) in grad_out.iter_mut().enumerate() {
                    let mj = m_jac[f * n_total + idx];
                    if mj != 0.0 {
                        *g = du_dtheta.mul_add(mj, *g);
                    }
                }
            }
            Prior::StudentT {
                param,
                mean,
                scale,
                nu,
            } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let d = theta[idx] - mean;
                let z = d / scale;
                let z2_nu = (z * z) / nu;
                total = (0.5 * (nu + 1.0)).mul_add(z2_nu.ln_1p(), total);
                let du_dtheta = ((nu + 1.0) * (z / scale)) / (nu * (1.0 + z2_nu));
                for (f, g) in grad_out.iter_mut().enumerate() {
                    let mj = m_jac[f * n_total + idx];
                    if mj != 0.0 {
                        *g = du_dtheta.mul_add(mj, *g);
                    }
                }
            }
            Prior::Laplace { param, loc, scale } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let eps = 1e-8 * scale;
                let d = theta[idx] - loc;
                let r = d.hypot(eps);
                total += r / scale;
                let du_dtheta = if r > 0.0 { (d / r) / scale } else { 0.0 };
                for (f, g) in grad_out.iter_mut().enumerate() {
                    let mj = m_jac[f * n_total + idx];
                    if mj != 0.0 {
                        *g = du_dtheta.mul_add(mj, *g);
                    }
                }
            }
            Prior::Uniform { param, min, max } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if !x.is_finite() || !(*min..=*max).contains(&x) {
                    return Err(FitError::NonFiniteEvaluation);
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
            Prior::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } => {
                if *lambda == 0.0 {
                    continue;
                }
                let lines = extract_grid_2d_index_lines(params, *nx, *ny, *axis, mapping)?;
                let mut sum_sq = 0.0_f64;
                for idxs in &lines {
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
                                "Prior::SmoothnessGrid2D order must be 1 or 2",
                            ));
                        }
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
    if !total.is_finite() || grad_out.iter().any(|g| !g.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(total)
}

/// Add quadratic prior IRLS majorizer / Gauss-Newton Hessian $H_{\text{prior}}$ and descent RHS
/// $-\nabla_\phi U$ into `(h_mat, rhs)` for optimization steps (and return prior cost $U$).
pub(crate) fn add_priors_normal_equations(
    priors: &[Prior],
    mapping: &ParamMapping,
    scratch: &EvalScratch,
    h_mat: &mut DMatrix<f64>,
    rhs: &mut DVector<f64>,
) -> Result<f64> {
    add_priors_normal_equations_inner(priors, mapping, scratch, h_mat, rhs, false)
}

/// Add posterior covariance Hessian contribution $H_{\text{prior}}$ into `(h_mat, rhs)`
/// (capping smoothed `Prior::Laplace` corner curvature at $1 / b^2$ so the smoothing
/// parameter $\epsilon = 10^{-8} b$ never collapses posterior standard errors).
pub(crate) fn add_priors_covariance_hessian(
    priors: &[Prior],
    mapping: &ParamMapping,
    scratch: &EvalScratch,
    h_mat: &mut DMatrix<f64>,
    rhs: &mut DVector<f64>,
) -> Result<f64> {
    add_priors_normal_equations_inner(priors, mapping, scratch, h_mat, rhs, true)
}

fn add_priors_normal_equations_inner(
    priors: &[Prior],
    mapping: &ParamMapping,
    scratch: &EvalScratch,
    h_mat: &mut DMatrix<f64>,
    rhs: &mut DVector<f64>,
    for_covariance: bool,
) -> Result<f64> {
    if priors.is_empty() {
        return Ok(0.0);
    }
    let p = rhs.len();
    if p == 0 {
        return eval_priors_cost(priors, mapping, scratch);
    }
    let n_total = mapping.n_total();
    let theta = &scratch.theta;
    let m_jac = &scratch.m_jac;
    let mut total = 0.0_f64;

    for prior in priors {
        match prior {
            Prior::Gaussian { param, mean, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let r = (mean - theta[idx]) / sigma; // pseudo-residual (target - model)/sigma
                total = 0.5f64.mul_add(r * r, total);
                for c in 0..p {
                    let mc = m_jac[c * n_total + idx];
                    if mc == 0.0 {
                        continue;
                    }
                    let jc = mc / sigma;
                    rhs[c] = jc.mul_add(r, rhs[c]);
                    for k in c..p {
                        let mk = m_jac[k * n_total + idx];
                        if mk == 0.0 {
                            continue;
                        }
                        let jk = mk / sigma;
                        let v = jc.mul_add(jk, h_mat[(c, k)]);
                        h_mat[(c, k)] = v;
                        h_mat[(k, c)] = v;
                    }
                }
            }
            Prior::HalfNormal { param, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if x < 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let r = -x / sigma;
                total = 0.5f64.mul_add(r * r, total);
                for c in 0..p {
                    let mc = m_jac[c * n_total + idx];
                    if mc == 0.0 {
                        continue;
                    }
                    let jc = mc / sigma;
                    rhs[c] = jc.mul_add(r, rhs[c]);
                    for k in c..p {
                        let mk = m_jac[k * n_total + idx];
                        if mk == 0.0 {
                            continue;
                        }
                        let jk = mk / sigma;
                        let v = jc.mul_add(jk, h_mat[(c, k)]);
                        h_mat[(c, k)] = v;
                        h_mat[(k, c)] = v;
                    }
                }
            }
            Prior::LogNormal { param, mu, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if x <= 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let lx = x.ln();
                let inv_s = 1.0 / sigma;
                let inv_s2 = inv_s * inv_s;
                let z = (lx - mu) / sigma;
                total += (0.5 * z).mul_add(z, lx);
                let du = (1.0 + z / sigma) / x;
                // Exact PSD-clamped physical curvature d^2 U / d theta^2 = (1/sigma^2 - 1 - (ln x - mu)/sigma^2) / x^2
                let x2 = x * x;
                let d2u = ((inv_s2 - 1.0 - z / sigma) / x2).max((inv_s2 / x2) * 1e-6);
                for c in 0..p {
                    let mc = m_jac[c * n_total + idx];
                    if mc == 0.0 {
                        continue;
                    }
                    rhs[c] = (-du).mul_add(mc, rhs[c]);
                    for k in c..p {
                        let mk = m_jac[k * n_total + idx];
                        if mk == 0.0 {
                            continue;
                        }
                        let v = (d2u * mc).mul_add(mk, h_mat[(c, k)]);
                        h_mat[(c, k)] = v;
                        h_mat[(k, c)] = v;
                    }
                }
            }
            Prior::StudentT {
                param,
                mean,
                scale,
                nu,
            } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let inv_s = 1.0 / scale;
                let z = (theta[idx] - mean) / scale;
                let z2_nu = (z * z) / nu;
                let denom = 1.0 + z2_nu;
                total = (0.5 * (nu + 1.0)).mul_add(z2_nu.ln_1p(), total);
                let du = ((nu + 1.0) * (z / scale)) / (nu * denom);
                // IRLS majorizer weight (nu + 1) / (nu * s^2 * (1 + z^2 / nu)) is strictly > 0 everywhere
                let w_irls = ((nu + 1.0) * inv_s * inv_s) / (nu * denom);
                for c in 0..p {
                    let mc = m_jac[c * n_total + idx];
                    if mc == 0.0 {
                        continue;
                    }
                    rhs[c] = (-du).mul_add(mc, rhs[c]);
                    for k in c..p {
                        let mk = m_jac[k * n_total + idx];
                        if mk == 0.0 {
                            continue;
                        }
                        let v = (w_irls * mc).mul_add(mk, h_mat[(c, k)]);
                        h_mat[(c, k)] = v;
                        h_mat[(k, c)] = v;
                    }
                }
            }
            Prior::Laplace { param, loc, scale } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let eps = 1e-8 * scale;
                let inv_b = 1.0 / scale;
                let d = theta[idx] - loc;
                let r = d.hypot(eps);
                total += r / scale;
                let du = if r > 0.0 { (d / r) / scale } else { 0.0 };
                // During optimization, use the exact IRLS quadratic majorizer 1 / (b * r) so
                // steps contract monotonically to `loc` without zig-zagging across the L1 kink;
                // during covariance estimation, cap at global Laplace precision 1 / b^2.
                let d2u = if for_covariance {
                    let cap = inv_b * inv_b;
                    if r > 0.0 {
                        let ratio = eps / r;
                        ((ratio * ratio) * (1.0 / scale) / r).min(cap)
                    } else {
                        cap
                    }
                } else if r > 0.0 {
                    (1.0 / scale) / r
                } else {
                    f64::INFINITY
                };
                for c in 0..p {
                    let mc = m_jac[c * n_total + idx];
                    if mc == 0.0 {
                        continue;
                    }
                    rhs[c] = (-du).mul_add(mc, rhs[c]);
                    for k in c..p {
                        let mk = m_jac[k * n_total + idx];
                        if mk == 0.0 {
                            continue;
                        }
                        let v = (d2u * mc).mul_add(mk, h_mat[(c, k)]);
                        h_mat[(c, k)] = v;
                        h_mat[(k, c)] = v;
                    }
                }
            }
            Prior::Uniform { param, min, max } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if !x.is_finite() || !(*min..=*max).contains(&x) {
                    return Err(FitError::NonFiniteEvaluation);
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
            Prior::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } => {
                if *lambda == 0.0 {
                    continue;
                }
                let sqrt_l = lambda.sqrt();
                let lines = extract_grid_2d_index_lines(params, *nx, *ny, *axis, mapping)?;
                let mut row_j = vec![0.0_f64; p];
                for idxs in &lines {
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
                                "Prior::SmoothnessGrid2D order must be 1 or 2",
                            ));
                        }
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
                            if h_ck.is_finite() {
                                h_prior[(c, k)] = h_ck;
                                h_prior[(k, c)] = h_ck;
                            }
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
    if !total.is_finite()
        || h_mat.iter().any(|v| !v.is_finite())
        || rhs.iter().any(|v| !v.is_finite())
    {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(total)
}

/// Count how many quadratic pseudo-residual rows `priors` contribute (for direct QR augmentation).
pub(crate) fn count_quadratic_prior_rows(priors: &[Prior]) -> usize {
    let mut rows = 0_usize;
    for prior in priors {
        match prior {
            Prior::Gaussian { .. } | Prior::HalfNormal { .. } => rows += 1,
            Prior::SmoothnessL2 {
                params,
                order,
                lambda,
            } if *lambda > 0.0 && params.len() > *order => {
                rows += params.len() - order;
            }
            Prior::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } if *lambda > 0.0 && params.len() == nx.saturating_mul(*ny) => {
                rows += grid_2d_diff_rows(*nx, *ny, *axis, *order);
            }
            _ => {}
        }
    }
    rows
}

/// Count how many effective regularizing prior terms `priors` supply toward model identifiability
/// (used in `n_active + n_prior_terms < n_free` checks so non-quadratic priors like `LogNormal`,
/// `StudentT`, `Laplace`, and `Custom` are recognized alongside quadratic priors).
pub(crate) fn count_effective_prior_terms(priors: &[Prior]) -> usize {
    let mut terms = 0_usize;
    for prior in priors {
        match prior {
            Prior::Gaussian { .. }
            | Prior::HalfNormal { .. }
            | Prior::LogNormal { .. }
            | Prior::StudentT { .. }
            | Prior::Laplace { .. }
            | Prior::Custom(_) => terms += 1,
            Prior::SmoothnessL2 {
                params,
                order,
                lambda,
            } if *lambda > 0.0 && params.len() > *order => {
                terms += params.len() - order;
            }
            Prior::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } if *lambda > 0.0 && params.len() == nx.saturating_mul(*ny) => {
                terms += grid_2d_diff_rows(*nx, *ny, *axis, *order);
            }
            _ => {}
        }
    }
    terms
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
            Prior::HalfNormal { param, sigma } => {
                let idx = mapping
                    .index_of(param)
                    .ok_or_else(|| FitError::UnknownParameter(param.clone()))?;
                let x = theta[idx];
                if x < 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let inv_s = 1.0 / sigma;
                let r = -x * inv_s;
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
            Prior::SmoothnessGrid2D {
                params,
                nx,
                ny,
                axis,
                order,
                lambda,
            } => {
                if *lambda == 0.0 {
                    continue;
                }
                let sqrt_l = lambda.sqrt();
                let lines = extract_grid_2d_index_lines(params, *nx, *ny, *axis, mapping)?;
                for idxs in &lines {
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
                                "Prior::SmoothnessGrid2D order must be 1 or 2",
                            ));
                        }
                    }
                }
            }
            Prior::LogNormal { .. }
            | Prior::StudentT { .. }
            | Prior::Laplace { .. }
            | Prior::Uniform { .. }
            | Prior::Custom(_) => {
                return Err(FitError::InvalidConfig(
                    "non-quadratic Prior requires normal-equations or gradient-based solve",
                ));
            }
        }
    }
    if !total.is_finite() {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Model;
    use crate::models::Constant;

    #[test]
    fn laplace_prior_handles_subnormal_and_extreme_scales_without_nan() {
        let cst = Constant::new("c_");
        let p_name = cst.c0();
        let model = Model::leaf(cst);
        let mut params = model.make_params().unwrap();
        params.set(&p_name, 0.0).unwrap();
        let compiled = model.compile(&params).unwrap();
        let mapping = compiled.mapping();

        for (scale, phi) in [(1e-320, 0.0), (1e-200, 1e-190), (1e200, 0.0)] {
            let priors = [Prior::laplace(&p_name, 0.0, scale)];
            priors[0].validate(mapping).unwrap();
            let mut scratch = EvalScratch::new(&compiled, 0);
            mapping.decode_values_and_jacobian(
                &[phi],
                &mut scratch.theta,
                &mut scratch.m_jac,
                &mut scratch.tie_dual,
            );
            let mut grad = [0.0_f64; 1];
            let cost = add_priors_cost_and_grad(&priors, mapping, &scratch, &mut grad).unwrap();
            assert!(cost.is_finite() && grad[0].is_finite());

            let mut h_cov = DMatrix::<f64>::zeros(1, 1);
            let mut rhs = DVector::<f64>::zeros(1);
            if let Ok(c_cov) =
                add_priors_covariance_hessian(&priors, mapping, &scratch, &mut h_cov, &mut rhs)
            {
                assert!(c_cov.is_finite() && h_cov[(0, 0)].is_finite() && rhs[0].is_finite());
            }
        }
    }

    #[test]
    fn uniform_prior_rejects_nan_and_infinite_theta_across_all_evaluators() {
        let cst = Constant::new("c_");
        let p_name = cst.c0();
        let model = Model::leaf(cst);
        let params = model.make_params().unwrap();
        let compiled = model.compile(&params).unwrap();
        let mapping = compiled.mapping();
        let priors = [Prior::uniform(&p_name, -1.0, 1.0)];
        priors[0].validate(mapping).unwrap();

        let mut scratch = EvalScratch::new(&compiled, 0);
        mapping.decode_values_and_jacobian(
            &[0.25],
            &mut scratch.theta,
            &mut scratch.m_jac,
            &mut scratch.tie_dual,
        );
        assert_eq!(eval_priors_cost(&priors, mapping, &scratch).unwrap(), 0.0);

        for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            scratch.theta[0] = bad;
            assert!(
                matches!(
                    eval_priors_cost(&priors, mapping, &scratch),
                    Err(FitError::NonFiniteEvaluation)
                ),
                "eval_priors_cost accepted {bad:?}"
            );
            let mut grad = [0.0_f64; 1];
            assert!(
                matches!(
                    add_priors_cost_and_grad(&priors, mapping, &scratch, &mut grad),
                    Err(FitError::NonFiniteEvaluation)
                ),
                "add_priors_cost_and_grad accepted {bad:?}"
            );
            let mut h_mat = DMatrix::<f64>::zeros(1, 1);
            let mut rhs = DVector::<f64>::zeros(1);
            assert!(
                matches!(
                    add_priors_covariance_hessian(&priors, mapping, &scratch, &mut h_mat, &mut rhs),
                    Err(FitError::NonFiniteEvaluation)
                ),
                "add_priors_covariance_hessian accepted {bad:?}"
            );
        }
    }
}
