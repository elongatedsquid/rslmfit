//! Non-parametric Gaussian Process (`GP`) regression, Universal Kriging, and `FITC` sparse GPs.
//!
//! Provides composable $D$-dimensional Gaussian Process regression (`D >= 1`, supporting both scalar
//! `f64` and fixed-size spatial coordinate arrays `[f64; D]`) with empirical-Bayes marginal
//! log-likelihood / REML hyperparameter optimization:
//!
//! - **Composable Kernel Algebra** ([`GpKernel`]): isotropic & Automatic-Relevance-Determination
//!   (`ARD`) squared-exponential (`RBF`), Matérn $\nu \in \{1/2, 3/2, 5/2\}$ (`Matern12`,
//!   `Matern32`, `Matern52`, `ArdMatern52`), `RationalQuadratic`, `Periodic`, and `Linear` kernels
//!   closed under `+` (`Sum`) and `*` (`Product`) with exact analytical log-hyperparameter
//!   derivatives.
//! - **Simple, Ordinary, and Universal Kriging** ([`GpMean`]): zero prior mean, profiled constant
//!   mean (Ordinary Kriging), and profiled linear spatial drift $m(\mathbf{x}) = \beta_0 + \boldsymbol{\beta}^T \mathbf{x}$
//!   (Universal Kriging) with REML log-likelihood optimization and Matheron's exact drift-uncertainty
//!   variance inflation.
//! - **Exact & Sparse Inducing-Point Inference** ([`GpApproximation`]): exact $O(N^3)$ Cholesky
//!   inference (Rasmussen & Williams 2006, Algorithm 2.1) and $O(N M^2)$ Fully Independent Training
//!   Conditional (`FITC`, Snelson & Ghahramani 2006; Quiñonero-Candela & Rasmussen 2005) sparse
//!   pseudo-input approximation with farthest-point inducing selection.
//! - **Closed-Form $O(N^2)$ Leave-One-Out Cross-Validation** ([`FittedGp::analytic_loo_cv`],
//!   Dubrule 1983; Sundararajan & Keerthi 2001) and deterministic posterior path sampling
//!   ([`FittedGp::sample_posterior`]).
//! - **Kennedy–O'Hagan Semiparametric Calibration** ([`GaussianProcess::fit_semiparametric`]):
//!   jointly estimates physical [`Model`] parameters $\boldsymbol{\theta}$ under Generalized Least
//!   Squares `Weights::Covariance(K_y)` alongside a correlated GP systematic discrepancy / background
//!   $\delta(\mathbf{x}) \sim \mathcal{GP}(0, k_{\boldsymbol{\psi}})$, plus [`FittedGp::into_component`]
//!   and [`FittedGp::into_scaled_component`] to embed a fitted GP mean curve or surface inside any
//!   `rslmfit` [`Model`] expression DAG.
//!
//! # References
//! - Matheron, G. (1963), *"Principles of geostatistics"*, *Econ. Geol.* 58(8), 1246–1266
//!   (<https://doi.org/10.2113/gsecongeo.58.8.1246>).
//! - Dubrule, O. (1983), *"Cross validation of kriging in a unique neighborhood"*, *Math. Geol.*
//!   15(6), 687–699 (<https://doi.org/10.1007/BF01033232>).
//! - Stein, M. L. (1999), *Interpolation of Spatial Data: Some Theory for Kriging*, Springer Series
//!   in Statistics (<https://doi.org/10.1007/978-1-4612-1494-6>).
//! - Kennedy, M. C., & O'Hagan, A. (2001), *"Bayesian calibration of computer models"*,
//!   *J. R. Stat. Soc. B* 63(3), 425–464 (<https://doi.org/10.1111/1467-9868.00294>).
//! - Sundararajan, S., & Keerthi, S. S. (2001), *"Predictive approaches for choosing hyperparameters
//!   in Gaussian processes"*, *Neural Comput.* 13(5), 1103–1118
//!   (<https://doi.org/10.1162/08997660151134343>).
//! - Quiñonero-Candela, J., & Rasmussen, C. E. (2005), *"A unifying view of sparse approximate
//!   Gaussian process regression"*, *J. Mach. Learn. Res.* 6, 1939–1959
//!   (<https://jmlr.org/papers/v6/quinonero-candela05a.html>).
//! - Snelson, E., & Ghahramani, Z. (2006), *"Sparse Gaussian processes using pseudo-inputs"*,
//!   *Adv. Neural Inf. Process. Syst.* 18 (NIPS 2005), 1257–1264.
//! - Rasmussen, C. E., & Williams, C. K. I. (2006), *Gaussian Processes for Machine Learning*,
//!   MIT Press (<https://gaussianprocess.org/gpml/>).

use std::any::TypeId;
use std::f64::consts::{PI, TAU};
use std::marker::PhantomData;
use std::ops::{Add, Mul};
use std::sync::Arc;

use nalgebra::{Cholesky, DMatrix, DVector};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::autodiff::Jet2;
use crate::component::{Component, ParamLinearity, ParamSpec};
use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::objective::Weights;
use crate::params::{ParamId, Parameters};
use crate::report::FitReport;
use crate::solvers::TrustRegionLm;
use crate::tape::EvalScratch;

const SQRT_3: f64 = 1.732_050_807_568_877_2;
const SQRT_5: f64 = 2.236_067_977_499_79;
const LOG_HYPER_MIN: f64 = -18.0;
const LOG_HYPER_MAX: f64 = 18.0;

/// Coordinate conversion trait connecting 1D `f64` and $D$-dimensional `[f64; D]` inputs to [`GaussianProcess`].
pub trait GpPoint<const D: usize>: Copy + Send + Sync + std::fmt::Debug + 'static {
    /// Convert `self` into a fixed-size `[f64; D]` coordinate vector.
    fn to_coords(self) -> [f64; D];

    /// Reconstruct `Self` from a `[f64; D]` coordinate vector.
    fn from_coords(coords: [f64; D]) -> Self;
}

impl GpPoint<1> for f64 {
    #[inline]
    fn to_coords(self) -> [f64; 1] {
        [self]
    }

    #[inline]
    fn from_coords(coords: [f64; 1]) -> Self {
        coords[0]
    }
}

impl<const D: usize> GpPoint<D> for [f64; D] {
    #[inline]
    fn to_coords(self) -> [f64; D] {
        self
    }

    #[inline]
    fn from_coords(coords: [f64; D]) -> Self {
        coords
    }
}

/// Positive-definite covariance kernel over $\mathbb{R}^D$, closed under `+` and `*`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum GpKernel<const D: usize> {
    /// Isotropic squared-exponential (`RBF`) kernel
    /// $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\bigl(-\|\mathbf{x}-\mathbf{x}'\|^2 / (2\ell^2)\bigr)$.
    Rbf {
        /// Signal variance $\sigma_f^2 > 0$.
        variance: f64,
        /// Isotropic length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Automatic-Relevance-Determination (`ARD`) squared-exponential kernel
    /// $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\bigl(-\tfrac{1}{2}\sum_d (x_d - x'_d)^2 / \ell_d^2\bigr)$.
    ArdRbf {
        /// Signal variance $\sigma_f^2 > 0$.
        variance: f64,
        /// Per-axis length scales $\ell_d > 0$ (`len == D`).
        length_scales: Vec<f64>,
    },
    /// Isotropic Matérn $\nu = 1/2$ (Ornstein–Uhlenbeck / exponential) kernel
    /// $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp(-r)$, $r = \|\mathbf{x}-\mathbf{x}'\|/\ell$.
    Matern12 {
        /// Signal variance $\sigma_f^2 > 0$.
        variance: f64,
        /// Isotropic length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Isotropic Matérn $\nu = 3/2$ ($C^1$ differentiable) kernel
    /// $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 (1 + \sqrt{3} r)\exp(-\sqrt{3} r)$.
    Matern32 {
        /// Signal variance $\sigma_f^2 > 0$.
        variance: f64,
        /// Isotropic length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Isotropic Matérn $\nu = 5/2$ ($C^2$ differentiable; Stein 1999 default spatial prior) kernel
    /// $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 (1 + \sqrt{5} r + \tfrac{5}{3} r^2)\exp(-\sqrt{5} r)$.
    Matern52 {
        /// Signal variance $\sigma_f^2 > 0$.
        variance: f64,
        /// Isotropic length scale $\ell > 0$.
        length_scale: f64,
    },
    /// Anisotropic `ARD` Matérn $\nu = 5/2$ kernel with per-dimension length scales $\ell_d > 0$.
    ArdMatern52 {
        /// Signal variance $\sigma_f^2 > 0$.
        variance: f64,
        /// Per-axis length scales $\ell_d > 0$ (`len == D`).
        length_scales: Vec<f64>,
    },
    /// Rational Quadratic scale-mixture kernel
    /// $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \bigl(1 + \|\mathbf{x}-\mathbf{x}'\|^2 / (2\alpha\ell^2)\bigr)^{-\alpha}$.
    RationalQuadratic {
        /// Signal variance $\sigma_f^2 > 0$.
        variance: f64,
        /// Characteristic length scale $\ell > 0$.
        length_scale: f64,
        /// Scale-mixture shape parameter $\alpha > 0$ ($\alpha \to \infty$ recovers [`Rbf`](Self::Rbf)).
        alpha: f64,
    },
    /// MacKay periodic kernel
    /// $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\bigl(-\tfrac{2}{\ell^2}\sum_d \sin^2(\pi (x_d - x'_d)/p)\bigr)$.
    Periodic {
        /// Signal variance $\sigma_f^2 > 0$.
        variance: f64,
        /// Harmonic smoothness length scale $\ell > 0$.
        length_scale: f64,
        /// Fundamental period $p > 0$.
        period: f64,
    },
    /// Dot-product linear kernel
    /// $k(\mathbf{x}, \mathbf{x}') = \sigma_b^2 + \sigma_v^2 \sum_d (x_d - c_d)(x'_d - c_d)$.
    Linear {
        /// Constant offset variance $\sigma_b^2 > 0$.
        bias_variance: f64,
        /// Slope variance $\sigma_v^2 > 0$.
        slope_variance: f64,
        /// Fixed pivot center $\mathbf{c}$ (`len == D`).
        center: Vec<f64>,
    },
    /// Pointwise sum of two positive-definite kernels $(k_1 + k_2)(\mathbf{x}, \mathbf{x}')$.
    Sum(Box<Self>, Box<Self>),
    /// Pointwise Schur product of two positive-definite kernels $(k_1 \cdot k_2)(\mathbf{x}, \mathbf{x}')$.
    Product(Box<Self>, Box<Self>),
}

impl<const D: usize> Add for GpKernel<D> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::Sum(Box::new(self), Box::new(rhs))
    }
}

impl<const D: usize> Mul for GpKernel<D> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::Product(Box::new(self), Box::new(rhs))
    }
}

impl<const D: usize> GpKernel<D> {
    /// Construct an isotropic [`GpKernel::Rbf`] kernel.
    #[must_use]
    pub const fn rbf(variance: f64, length_scale: f64) -> Self {
        Self::Rbf {
            variance,
            length_scale,
        }
    }

    /// Construct an anisotropic [`GpKernel::ArdRbf`] kernel with one length scale per dimension.
    #[must_use]
    pub fn ard_rbf(variance: f64, length_scales: [f64; D]) -> Self {
        Self::ArdRbf {
            variance,
            length_scales: length_scales.to_vec(),
        }
    }

    /// Construct an isotropic [`GpKernel::Matern12`] kernel.
    #[must_use]
    pub const fn matern12(variance: f64, length_scale: f64) -> Self {
        Self::Matern12 {
            variance,
            length_scale,
        }
    }

    /// Construct an isotropic [`GpKernel::Matern32`] kernel.
    #[must_use]
    pub const fn matern32(variance: f64, length_scale: f64) -> Self {
        Self::Matern32 {
            variance,
            length_scale,
        }
    }

    /// Construct an isotropic [`GpKernel::Matern52`] kernel.
    #[must_use]
    pub const fn matern52(variance: f64, length_scale: f64) -> Self {
        Self::Matern52 {
            variance,
            length_scale,
        }
    }

    /// Construct an anisotropic [`GpKernel::ArdMatern52`] kernel with one length scale per axis.
    #[must_use]
    pub fn ard_matern52(variance: f64, length_scales: [f64; D]) -> Self {
        Self::ArdMatern52 {
            variance,
            length_scales: length_scales.to_vec(),
        }
    }

    /// Construct a [`GpKernel::RationalQuadratic`] scale-mixture kernel.
    #[must_use]
    pub const fn rational_quadratic(variance: f64, length_scale: f64, alpha: f64) -> Self {
        Self::RationalQuadratic {
            variance,
            length_scale,
            alpha,
        }
    }

    /// Construct a [`GpKernel::Periodic`] kernel.
    #[must_use]
    pub const fn periodic(variance: f64, length_scale: f64, period: f64) -> Self {
        Self::Periodic {
            variance,
            length_scale,
            period,
        }
    }

    /// Construct a centered [`GpKernel::Linear`] kernel.
    #[must_use]
    pub fn linear(bias_variance: f64, slope_variance: f64, center: [f64; D]) -> Self {
        Self::Linear {
            bias_variance,
            slope_variance,
            center: center.to_vec(),
        }
    }

    /// Validate that all hyperparameters are strictly positive and finite and ARD dimensions equal `D`.
    pub fn validate(&self) -> Result<()> {
        if D == 0 {
            return Err(FitError::InvalidConfig(
                "GpKernel requires spatial dimension D >= 1",
            ));
        }
        let check_pos = |v: f64, msg: &'static str| -> Result<()> {
            if !v.is_finite() || v <= 0.0 {
                Err(FitError::InvalidConfig(msg))
            } else {
                Ok(())
            }
        };
        match self {
            Self::Rbf {
                variance,
                length_scale,
            }
            | Self::Matern12 {
                variance,
                length_scale,
            }
            | Self::Matern32 {
                variance,
                length_scale,
            }
            | Self::Matern52 {
                variance,
                length_scale,
            } => {
                check_pos(*variance, "GpKernel variance must be finite and > 0")?;
                check_pos(*length_scale, "GpKernel length_scale must be finite and > 0")
            }
            Self::ArdRbf {
                variance,
                length_scales,
            }
            | Self::ArdMatern52 {
                variance,
                length_scales,
            } => {
                check_pos(*variance, "GpKernel ARD variance must be finite and > 0")?;
                if length_scales.len() != D {
                    return Err(FitError::LengthMismatch {
                        field: "length_scales",
                        expected: D,
                        got: length_scales.len(),
                    });
                }
                for &ls in length_scales {
                    check_pos(ls, "GpKernel ARD length_scales must be finite and > 0")?;
                }
                Ok(())
            }
            Self::RationalQuadratic {
                variance,
                length_scale,
                alpha,
            } => {
                check_pos(*variance, "RationalQuadratic variance must be finite and > 0")?;
                check_pos(
                    *length_scale,
                    "RationalQuadratic length_scale must be finite and > 0",
                )?;
                check_pos(*alpha, "RationalQuadratic alpha must be finite and > 0")
            }
            Self::Periodic {
                variance,
                length_scale,
                period,
            } => {
                check_pos(*variance, "Periodic variance must be finite and > 0")?;
                check_pos(*length_scale, "Periodic length_scale must be finite and > 0")?;
                check_pos(*period, "Periodic period must be finite and > 0")
            }
            Self::Linear {
                bias_variance,
                slope_variance,
                center,
            } => {
                check_pos(*bias_variance, "Linear bias_variance must be finite and > 0")?;
                check_pos(
                    *slope_variance,
                    "Linear slope_variance must be finite and > 0",
                )?;
                if center.len() != D {
                    return Err(FitError::LengthMismatch {
                        field: "center",
                        expected: D,
                        got: center.len(),
                    });
                }
                if center.iter().any(|c| !c.is_finite()) {
                    return Err(FitError::NonFiniteInput("Linear::center"));
                }
                Ok(())
            }
            Self::Sum(a, b) | Self::Product(a, b) => {
                a.validate()?;
                b.validate()
            }
        }
    }

    /// Number of free positive hyperparameters $\boldsymbol{\psi}$ in this kernel tree.
    #[must_use]
    pub fn num_hyperparams(&self) -> usize {
        match self {
            Self::Rbf { .. }
            | Self::Matern12 { .. }
            | Self::Matern32 { .. }
            | Self::Matern52 { .. }
            | Self::Linear { .. } => 2,
            Self::RationalQuadratic { .. } | Self::Periodic { .. } => 3,
            Self::ArdRbf { length_scales, .. } | Self::ArdMatern52 { length_scales, .. } => {
                1 + length_scales.len()
            }
            Self::Sum(a, b) | Self::Product(a, b) => a.num_hyperparams() + b.num_hyperparams(),
        }
    }

    /// Append log-hyperparameters $\ln \boldsymbol{\psi}$ into `out`.
    pub(crate) fn write_log_hyperparams(&self, out: &mut Vec<f64>) {
        match self {
            Self::Rbf {
                variance,
                length_scale,
            }
            | Self::Matern12 {
                variance,
                length_scale,
            }
            | Self::Matern32 {
                variance,
                length_scale,
            }
            | Self::Matern52 {
                variance,
                length_scale,
            } => {
                out.push(variance.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
                out.push(length_scale.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
            }
            Self::ArdRbf {
                variance,
                length_scales,
            }
            | Self::ArdMatern52 {
                variance,
                length_scales,
            } => {
                out.push(variance.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
                for &ls in length_scales {
                    out.push(ls.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
                }
            }
            Self::RationalQuadratic {
                variance,
                length_scale,
                alpha,
            } => {
                out.push(variance.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
                out.push(length_scale.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
                out.push(alpha.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
            }
            Self::Periodic {
                variance,
                length_scale,
                period,
            } => {
                out.push(variance.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
                out.push(length_scale.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
                out.push(period.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
            }
            Self::Linear {
                bias_variance,
                slope_variance,
                ..
            } => {
                out.push(bias_variance.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
                out.push(slope_variance.ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX));
            }
            Self::Sum(a, b) | Self::Product(a, b) => {
                a.write_log_hyperparams(out);
                b.write_log_hyperparams(out);
            }
        }
    }

    /// Update positive hyperparameters in-place from a log-hyperparameter slice, returning the consumed count.
    pub(crate) fn set_log_hyperparams(&mut self, eta: &[f64]) -> usize {
        let exp_clamped = |v: f64| v.clamp(LOG_HYPER_MIN, LOG_HYPER_MAX).exp();
        match self {
            Self::Rbf {
                variance,
                length_scale,
            }
            | Self::Matern12 {
                variance,
                length_scale,
            }
            | Self::Matern32 {
                variance,
                length_scale,
            }
            | Self::Matern52 {
                variance,
                length_scale,
            } => {
                *variance = exp_clamped(eta[0]);
                *length_scale = exp_clamped(eta[1]);
                2
            }
            Self::ArdRbf {
                variance,
                length_scales,
            }
            | Self::ArdMatern52 {
                variance,
                length_scales,
            } => {
                *variance = exp_clamped(eta[0]);
                for (k, ls) in length_scales.iter_mut().enumerate() {
                    *ls = exp_clamped(eta[1 + k]);
                }
                1 + length_scales.len()
            }
            Self::RationalQuadratic {
                variance,
                length_scale,
                alpha,
            } => {
                *variance = exp_clamped(eta[0]);
                *length_scale = exp_clamped(eta[1]);
                *alpha = exp_clamped(eta[2]);
                3
            }
            Self::Periodic {
                variance,
                length_scale,
                period,
            } => {
                *variance = exp_clamped(eta[0]);
                *length_scale = exp_clamped(eta[1]);
                *period = exp_clamped(eta[2]);
                3
            }
            Self::Linear {
                bias_variance,
                slope_variance,
                ..
            } => {
                *bias_variance = exp_clamped(eta[0]);
                *slope_variance = exp_clamped(eta[1]);
                2
            }
            Self::Sum(a, b) | Self::Product(a, b) => {
                let used_a = a.set_log_hyperparams(eta);
                let used_b = b.set_log_hyperparams(&eta[used_a..]);
                used_a + used_b
            }
        }
    }

    /// Evaluate $k(\mathbf{a}, \mathbf{b})$ at two coordinate vectors.
    #[must_use]
    pub fn eval(&self, a: &[f64; D], b: &[f64; D]) -> f64 {
        match self {
            Self::Rbf {
                variance,
                length_scale,
            } => {
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let q = sq_dist(a, b) * inv_l2;
                variance * (-0.5 * q).exp()
            }
            Self::ArdRbf {
                variance,
                length_scales,
            } => {
                let mut q = 0.0_f64;
                for ((&ai, &bi), &ls) in a.iter().zip(b.iter()).zip(length_scales.iter()) {
                    let d = (ai - bi) / ls;
                    q += d * d;
                }
                variance * (-0.5 * q).exp()
            }
            Self::Matern12 {
                variance,
                length_scale,
            } => {
                let r = sq_dist(a, b).sqrt() / length_scale;
                variance * (-r).exp()
            }
            Self::Matern32 {
                variance,
                length_scale,
            } => {
                let u = SQRT_3 * sq_dist(a, b).sqrt() / length_scale;
                variance * (1.0 + u) * (-u).exp()
            }
            Self::Matern52 {
                variance,
                length_scale,
            } => {
                let u = SQRT_5 * sq_dist(a, b).sqrt() / length_scale;
                let poly = (u * u) * 1.0 / 3.0 + 1.0 + u;
                variance * poly * (-u).exp()
            }
            Self::ArdMatern52 {
                variance,
                length_scales,
            } => {
                let mut r2 = 0.0_f64;
                for ((&ai, &bi), &ls) in a.iter().zip(b.iter()).zip(length_scales.iter()) {
                    let d = (ai - bi) / ls;
                    r2 += d * d;
                }
                let u = SQRT_5 * r2.sqrt();
                let poly = (u * u) * 1.0 / 3.0 + 1.0 + u;
                variance * poly * (-u).exp()
            }
            Self::RationalQuadratic {
                variance,
                length_scale,
                alpha,
            } => {
                let q = sq_dist(a, b) / (length_scale * length_scale);
                let t = q / (2.0 * alpha);
                variance * (-alpha * t.ln_1p()).exp()
            }
            Self::Periodic {
                variance,
                length_scale,
                period,
            } => {
                let mut s_sum = 0.0_f64;
                for (&ai, &bi) in a.iter().zip(b.iter()) {
                    let s = (PI * (ai - bi) / period).sin();
                    s_sum += s * s;
                }
                variance * (-2.0 * s_sum / (length_scale * length_scale)).exp()
            }
            Self::Linear {
                bias_variance,
                slope_variance,
                center,
            } => {
                let mut dot = 0.0_f64;
                for ((&ai, &bi), &ci) in a.iter().zip(b.iter()).zip(center.iter()) {
                    dot += (ai - ci) * (bi - ci);
                }
                slope_variance * dot + *bias_variance
            }
            Self::Sum(k1, k2) => k1.eval(a, b) + k2.eval(a, b),
            Self::Product(k1, k2) => k1.eval(a, b) * k2.eval(a, b),
        }
    }

    /// Evaluate $k(\mathbf{a}, \mathbf{b})$ and write exact log-hyperparameter derivatives
    /// $\frac{\partial k(\mathbf{a}, \mathbf{b})}{\partial \ln \psi_j}$ into `grad_out`.
    pub(crate) fn eval_with_hyper_grad(
        &self,
        a: &[f64; D],
        b: &[f64; D],
        grad_out: &mut [f64],
    ) -> f64 {
        match self {
            Self::Rbf {
                variance,
                length_scale,
            } => {
                let q = sq_dist(a, b) / (length_scale * length_scale);
                let k = variance * (-0.5 * q).exp();
                grad_out[0] = k;
                grad_out[1] = k * q;
                k
            }
            Self::ArdRbf {
                variance,
                length_scales,
            } => {
                let mut q = 0.0_f64;
                for (idx, ((&ai, &bi), &ls)) in
                    a.iter().zip(b.iter()).zip(length_scales.iter()).enumerate()
                {
                    let d = (ai - bi) / ls;
                    let qd = d * d;
                    grad_out[1 + idx] = qd;
                    q += qd;
                }
                let k = variance * (-0.5 * q).exp();
                grad_out[0] = k;
                for g in grad_out.iter_mut().take(1 + length_scales.len()).skip(1) {
                    *g *= k;
                }
                k
            }
            Self::Matern12 {
                variance,
                length_scale,
            } => {
                let r = sq_dist(a, b).sqrt() / length_scale;
                let k = variance * (-r).exp();
                grad_out[0] = k;
                grad_out[1] = k * r;
                k
            }
            Self::Matern32 {
                variance,
                length_scale,
            } => {
                let u = SQRT_3 * sq_dist(a, b).sqrt() / length_scale;
                let eu = (-u).exp();
                let k = variance * (1.0 + u) * eu;
                grad_out[0] = k;
                grad_out[1] = variance * (u * u) * eu;
                k
            }
            Self::Matern52 {
                variance,
                length_scale,
            } => {
                let u = SQRT_5 * sq_dist(a, b).sqrt() / length_scale;
                let eu = (-u).exp();
                let poly = (u * u) * 1.0 / 3.0 + 1.0 + u;
                let k = variance * poly * eu;
                grad_out[0] = k;
                grad_out[1] = variance * (u * u * (1.0 + u) / 3.0) * eu;
                k
            }
            Self::ArdMatern52 {
                variance,
                length_scales,
            } => {
                let mut r2 = 0.0_f64;
                for (idx, ((&ai, &bi), &ls)) in
                    a.iter().zip(b.iter()).zip(length_scales.iter()).enumerate()
                {
                    let d = (ai - bi) / ls;
                    let qd = d * d;
                    grad_out[1 + idx] = qd;
                    r2 += qd;
                }
                let u = SQRT_5 * r2.sqrt();
                let eu = (-u).exp();
                let poly = (u * u) * 1.0 / 3.0 + 1.0 + u;
                let k = variance * poly * eu;
                grad_out[0] = k;
                let factor = variance * (5.0 * (1.0 + u) / 3.0) * eu;
                for g in grad_out.iter_mut().take(1 + length_scales.len()).skip(1) {
                    *g *= factor;
                }
                k
            }
            Self::RationalQuadratic {
                variance,
                length_scale,
                alpha,
            } => {
                let q = sq_dist(a, b) / (length_scale * length_scale);
                let t = q / (2.0 * alpha);
                let ln1pt = t.ln_1p();
                let k = variance * (-alpha * ln1pt).exp();
                let one_pt = 1.0 + t;
                grad_out[0] = k;
                grad_out[1] = k * (q / one_pt);
                grad_out[2] = k * alpha * (t / one_pt - ln1pt);
                k
            }
            Self::Periodic {
                variance,
                length_scale,
                period,
            } => {
                let mut s_sum = 0.0_f64;
                let mut sc_delta = 0.0_f64;
                for (&ai, &bi) in a.iter().zip(b.iter()) {
                    let delta = PI * (ai - bi) / period;
                    let (s, c) = delta.sin_cos();
                    s_sum += s * s;
                    sc_delta += (s * c) * delta;
                }
                let inv_l2 = 1.0 / (length_scale * length_scale);
                let k = variance * (-2.0 * s_sum * inv_l2).exp();
                grad_out[0] = k;
                grad_out[1] = k * (4.0 * s_sum * inv_l2);
                grad_out[2] = k * (4.0 * sc_delta * inv_l2);
                k
            }
            Self::Linear {
                bias_variance,
                slope_variance,
                center,
            } => {
                let mut dot = 0.0_f64;
                for ((&ai, &bi), &ci) in a.iter().zip(b.iter()).zip(center.iter()) {
                    dot += (ai - ci) * (bi - ci);
                }
                grad_out[0] = *bias_variance;
                grad_out[1] = slope_variance * dot;
                slope_variance * dot + *bias_variance
            }
            Self::Sum(k1, k2) => {
                let n1 = k1.num_hyperparams();
                let (g1, g2) = grad_out.split_at_mut(n1);
                let v1 = k1.eval_with_hyper_grad(a, b, g1);
                let v2 = k2.eval_with_hyper_grad(a, b, g2);
                v1 + v2
            }
            Self::Product(k1, k2) => {
                let n1 = k1.num_hyperparams();
                let (g1, g2) = grad_out.split_at_mut(n1);
                let v1 = k1.eval_with_hyper_grad(a, b, g1);
                let v2 = k2.eval_with_hyper_grad(a, b, g2);
                for g in g1 {
                    *g *= v2;
                }
                for g in g2 {
                    *g *= v1;
                }
                v1 * v2
            }
        }
    }

    /// Analytical partial derivative $\frac{\partial k(\mathbf{a}, \mathbf{b})}{\partial a_{\text{axis}}}$
    /// with respect to coordinate `axis` (`0..D`) of the first argument $\mathbf{a}$.
    #[must_use]
    pub fn eval_d_dcoord(&self, a: &[f64; D], b: &[f64; D], axis: usize) -> f64 {
        let diff = a[axis] - b[axis];
        match self {
            Self::Rbf {
                variance,
                length_scale,
            } => {
                let l2 = length_scale * length_scale;
                let k = variance * (-0.5 * sq_dist(a, b) / l2).exp();
                -k * diff / l2
            }
            Self::ArdRbf {
                variance,
                length_scales,
            } => {
                let k = self.eval(a, b);
                let _ = variance;
                let ls2 = length_scales[axis].powi(2);
                -(k * diff) / ls2
            }
            Self::Matern12 {
                variance,
                length_scale,
            } => {
                let dist = sq_dist(a, b).sqrt();
                if dist <= 1e-15 {
                    0.0
                } else {
                    let r = dist / length_scale;
                    -variance * (-r).exp() * diff / (length_scale * dist)
                }
            }
            Self::Matern32 {
                variance,
                length_scale,
            } => {
                let u = SQRT_3 * sq_dist(a, b).sqrt() / length_scale;
                -3.0 * variance * diff * (-u).exp() / (length_scale * length_scale)
            }
            Self::Matern52 {
                variance,
                length_scale,
            } => {
                let l2 = length_scale * length_scale;
                let u = SQRT_5 * sq_dist(a, b).sqrt() / length_scale;
                -(5.0 / 3.0) * variance * (diff / l2) * (1.0 + u) * (-u).exp()
            }
            Self::ArdMatern52 {
                variance,
                length_scales,
            } => {
                let mut r2 = 0.0_f64;
                for ((&ai, &bi), &ls) in a.iter().zip(b.iter()).zip(length_scales.iter()) {
                    let d = (ai - bi) / ls;
                    r2 += d * d;
                }
                let u = SQRT_5 * r2.sqrt();
                let ls_ax = length_scales[axis];
                -(5.0 / 3.0) * variance * (diff / (ls_ax * ls_ax)) * (1.0 + u) * (-u).exp()
            }
            Self::RationalQuadratic {
                variance,
                length_scale,
                alpha,
            } => {
                let l2 = length_scale * length_scale;
                let t = sq_dist(a, b) / (2.0 * alpha * l2);
                let k = variance * (-alpha * t.ln_1p()).exp();
                -k * diff / (l2 * (1.0 + t))
            }
            Self::Periodic {
                length_scale,
                period,
                ..
            } => {
                let k = self.eval(a, b);
                let delta = PI * diff / period;
                let (s, c) = delta.sin_cos();
                let l2 = length_scale * length_scale;
                -k * (4.0 * PI * s * c) / (period * l2)
            }
            Self::Linear {
                slope_variance,
                center,
                ..
            } => slope_variance * (b[axis] - center[axis]),
            Self::Sum(k1, k2) => k1.eval_d_dcoord(a, b, axis) + k2.eval_d_dcoord(a, b, axis),
            Self::Product(k1, k2) => k1
                .eval_d_dcoord(a, b, axis) * k2.eval(a, b) + k1.eval(a, b) * k2.eval_d_dcoord(a, b, axis),
        }
    }
}

#[inline]
fn sq_dist<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    let mut s = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let d = ai - bi;
        s += d * d;
    }
    s
}

/// Kriging deterministic prior mean specification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum GpMean {
    /// Simple Kriging: zero prior mean $m(\mathbf{x}) = 0$ (default).
    #[default]
    Zero,
    /// Ordinary Kriging: unknown constant mean $m(\mathbf{x}) = \beta_0$ profiled via GLS / REML.
    Constant,
    /// Universal Kriging: unknown affine drift $m(\mathbf{x}) = \beta_0 + \sum_{d=1}^D \beta_d x_d$
    /// profiled via GLS / REML with exact Matheron drift-variance propagation.
    LinearTrend,
}

impl GpMean {
    const fn num_basis(self, dim: usize) -> usize {
        match self {
            Self::Zero => 0,
            Self::Constant => 1,
            Self::LinearTrend => 1 + dim,
        }
    }

    fn eval_basis<const D: usize>(self, pt: &[f64; D], out: &mut [f64]) {
        match self {
            Self::Zero => {}
            Self::Constant => {
                out[0] = 1.0;
            }
            Self::LinearTrend => {
                out[0] = 1.0;
                out[1..=D].copy_from_slice(pt);
            }
        }
    }
}

/// Exact or sparse inducing-point GP inference mode.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum GpApproximation<const D: usize> {
    /// Exact $O(N^3)$ Cholesky inference (Rasmussen & Williams 2006, Algorithm 2.1).
    #[default]
    Exact,
    /// $O(N M^2)$ Snelson & Ghahramani (2006) Fully Independent Training Conditional (`FITC`)
    /// sparse inducing-point GP selecting `n_inducing` pseudo-inputs via farthest-point seeding.
    Fitc {
        /// Number of inducing pseudo-inputs $M \ge 2$.
        n_inducing: usize,
    },
    /// $O(N M^2)$ `FITC` sparse GP using caller-supplied inducing coordinates (`each point len == D`).
    FitcPoints {
        /// Explicit pseudo-input coordinates (`len >= 2`, each inner vector `len == D`).
        inducing: Vec<Vec<f64>>,
    },
}

impl<const D: usize> GpApproximation<D> {
    /// Construct [`GpApproximation::FitcPoints`] from typed `[f64; D]` pseudo-input coordinates.
    #[must_use]
    pub fn fitc_points(inducing: Vec<[f64; D]>) -> Self {
        Self::FitcPoints {
            inducing: inducing.into_iter().map(|pt| pt.to_vec()).collect(),
        }
    }
}

/// Hyperparameter optimization and noise configuration for [`GaussianProcess`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GpConfig<const D: usize> {
    /// Prior mean / Kriging drift specification (default [`GpMean::Zero`]).
    pub mean: GpMean,
    /// Exact or `FITC` sparse inducing-point inference mode (default [`GpApproximation::Exact`]).
    pub approximation: GpApproximation<D>,
    /// Initial homoscedastic Gaussian noise variance $\sigma_n^2 \ge 0$ (default `1e-3`).
    pub noise_variance: f64,
    /// Optimize homoscedastic `noise_variance` jointly with kernel hyperparameters (default `true`).
    pub optimize_noise: bool,
    /// Optimize kernel hyperparameters via empirical-Bayes marginal log-likelihood / REML (default `true`).
    pub optimize_hyperparams: bool,
    /// Maximum L-BFGS iterations per hyperparameter optimization run (default `120`).
    pub max_iter: usize,
    /// Additional deterministic quasi-random multi-start restarts for multimodal marginal likelihoods (default `2`).
    pub n_restarts: usize,
    /// Diagonal Cholesky jitter floor $\epsilon_{\text{jitter}} > 0$ (default `1e-10`).
    pub jitter: f64,
    /// Confidence level $1 - \alpha \in (0, 1)$ used for [`GpPrediction::ci_lower`] / [`GpPrediction::ci_upper`] (default `0.95`).
    pub confidence_level: f64,
}

impl<const D: usize> Default for GpConfig<D> {
    fn default() -> Self {
        Self {
            mean: GpMean::Zero,
            approximation: GpApproximation::Exact,
            noise_variance: 1e-3,
            optimize_noise: true,
            optimize_hyperparams: true,
            max_iter: 120,
            n_restarts: 2,
            jitter: 1e-10,
            confidence_level: 0.95,
        }
    }
}

/// Posterior prediction summary at a batch of test inputs $X_*$.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GpPrediction {
    /// Posterior predictive mean $\mathbb{E}[f(\mathbf{x}_*) \mid \mathbf{y}]$.
    pub mean: Vec<f64>,
    /// Posterior latent function variance $\operatorname{Var}(f(\mathbf{x}_*) \mid \mathbf{y})$.
    pub latent_variance: Vec<f64>,
    /// Posterior observation variance $\operatorname{Var}(y_* \mid \mathbf{y}) = \operatorname{Var}(f_*) + \sigma_n^2$.
    pub obs_variance: Vec<f64>,
    /// Posterior latent standard error $\sqrt{\operatorname{Var}(f(\mathbf{x}_*) \mid \mathbf{y})}$.
    pub stderr: Vec<f64>,
    /// Lower credible bound for the latent function $f(\mathbf{x}_*)$ at `confidence_level`.
    pub ci_lower: Vec<f64>,
    /// Upper credible bound for the latent function $f(\mathbf{x}_*)$ at `confidence_level`.
    pub ci_upper: Vec<f64>,
}

/// Closed-form Leave-One-Out Cross-Validation (`LOO-CV`) diagnostics (Sundararajan & Keerthi 2001).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GpLooReport {
    /// Leave-one-out predictive means $\hat{\mu}_{-i} = y_i - \alpha_i / P_{ii}$.
    pub loo_mean: Vec<f64>,
    /// Leave-one-out predictive observation variances $\hat{\sigma}_{-i}^2 = 1 / P_{ii}$.
    pub loo_variance: Vec<f64>,
    /// Leave-one-out residuals $e_{-i} = y_i - \hat{\mu}_{-i}$.
    pub loo_residuals: Vec<f64>,
    /// Root-mean-square leave-one-out prediction error.
    pub rmse: f64,
    /// Total leave-one-out log predictive probability $\sum_{i=1}^N \ln p(y_i \mid X_{-i}, \mathbf{y}_{-i})$.
    pub log_pseudo_likelihood: f64,
}

/// Builder / estimator for $D$-dimensional Gaussian Process regression and Universal Kriging.
#[derive(Debug, Clone)]
pub struct GaussianProcess<const D: usize> {
    kernel: GpKernel<D>,
    config: GpConfig<D>,
}

impl<const D: usize> GaussianProcess<D> {
    /// Create a [`GaussianProcess`] with the specified covariance [`GpKernel`] and default [`GpConfig`].
    #[must_use]
    pub fn new(kernel: GpKernel<D>) -> Self {
        Self {
            kernel,
            config: GpConfig::default(),
        }
    }

    /// Set the Kriging deterministic mean / drift model ([`GpMean`]).
    #[must_use]
    pub const fn with_mean(mut self, mean: GpMean) -> Self {
        self.config.mean = mean;
        self
    }

    /// Select [`GpApproximation::Exact`] or sparse [`GpApproximation::Fitc`] inference.
    #[must_use]
    pub fn with_approximation(mut self, approximation: GpApproximation<D>) -> Self {
        self.config.approximation = approximation;
        self
    }

    /// Set initial homoscedastic noise variance $\sigma_n^2 \ge 0$ and whether to optimize it.
    #[must_use]
    pub const fn with_noise(mut self, noise_variance: f64, optimize_noise: bool) -> Self {
        self.config.noise_variance = noise_variance;
        self.config.optimize_noise = optimize_noise;
        self
    }

    /// Enable or disable empirical-Bayes marginal log-likelihood hyperparameter optimization.
    #[must_use]
    pub const fn with_optimize_hyperparams(mut self, enabled: bool) -> Self {
        self.config.optimize_hyperparams = enabled;
        self
    }

    /// Set maximum L-BFGS hyperparameter iterations and number of multi-start restarts.
    #[must_use]
    pub const fn with_optimizer_budget(mut self, max_iter: usize, n_restarts: usize) -> Self {
        self.config.max_iter = max_iter;
        self.config.n_restarts = n_restarts;
        self
    }

    /// Set the diagonal Cholesky jitter floor (`jitter > 0`).
    #[must_use]
    pub const fn with_jitter(mut self, jitter: f64) -> Self {
        self.config.jitter = jitter;
        self
    }

    /// Set the credible-interval confidence level (`(0, 1)`, default `0.95`).
    #[must_use]
    pub const fn with_confidence_level(mut self, level: f64) -> Self {
        self.config.confidence_level = level;
        self
    }

    /// Override the entire [`GpConfig`].
    #[must_use]
    pub fn with_config(mut self, config: GpConfig<D>) -> Self {
        self.config = config;
        self
    }

    /// Fit the Gaussian Process to observations `(x, y)` with homoscedastic Gaussian noise.
    pub fn fit<X: GpPoint<D>>(&self, x: &[X], y: &[f64]) -> Result<FittedGp<X, D>> {
        self.fit_internal(x, y, None)
    }

    /// Fit the Gaussian Process to heteroscedastic observations `(x, y)` with known per-point
    /// measurement standard deviations `sigma_y` ($\operatorname{Var}(\varepsilon_i) = \sigma_{y,i}^2 + \sigma_n^2$).
    pub fn fit_heteroscedastic<X: GpPoint<D>>(
        &self,
        x: &[X],
        y: &[f64],
        sigma_y: &[f64],
    ) -> Result<FittedGp<X, D>> {
        if sigma_y.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "sigma_y",
                expected: y.len(),
                got: sigma_y.len(),
            });
        }
        if sigma_y.iter().any(|&s| !s.is_finite() || s < 0.0) {
            return Err(FitError::InvalidConfig(
                "fit_heteroscedastic requires finite non-negative sigma_y",
            ));
        }
        let obs_var: Vec<f64> = sigma_y.iter().map(|&s| s * s).collect();
        self.fit_internal(x, y, Some(&obs_var))
    }

    /// Jointly calibrate a parametric [`Model`] $f(\mathbf{x}; \boldsymbol{\theta})$ and a
    /// correlated GP systematic discrepancy / background $\delta(\mathbf{x}) \sim \mathcal{GP}(0, k_{\boldsymbol{\psi}})$
    /// via Kennedy & O'Hagan (2001) Empirical-Bayes Generalized Least Squares.
    ///
    /// Propagates the full correlated GP covariance matrix $K_y(\hat{\boldsymbol{\psi}})$ into the
    /// parametric [`FitReport`] via `Weights::Covariance(K_y)` (`scale_covar(false)`), so parameter
    /// standard errors and derived quantities reflect structured background/discrepancy uncertainty.
    pub fn fit_semiparametric<X: GpPoint<D>>(
        &self,
        model: &Model<X>,
        params: &Parameters,
        x: &[X],
        y: &[f64],
        sigma_y: Option<&[f64]>,
    ) -> Result<SemiparametricGpReport<X, D>> {
        let n = x.len();
        if y.len() != n {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: n,
                got: y.len(),
            });
        }
        let obs_var: Option<Vec<f64>> = if let Some(sig) = sigma_y {
            if sig.len() != n {
                return Err(FitError::LengthMismatch {
                    field: "sigma_y",
                    expected: n,
                    got: sig.len(),
                });
            }
            if sig.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                return Err(FitError::InvalidConfig(
                    "fit_semiparametric requires finite strictly positive sigma_y",
                ));
            }
            Some(sig.iter().map(|&s| s * s).collect())
        } else {
            None
        };

        // Step 1: initial parametric fit under diagonal / unweighted WLS
        let init_weights =
            sigma_y.map_or(Weights::Unweighted, |sig| Weights::Sigma(sig.to_vec()));
        let mut param_rep = model
            .fit(params, x, y)
            .weights(init_weights)
            .solver(TrustRegionLm::default())
            .run()?;

        let mut gp_work = self.clone().with_mean(GpMean::Zero);
        let mut best_gp: Option<FittedGp<X, D>> = None;
        let mut prev_lml = f64::NEG_INFINITY;
        let mut outer_iters = 0_usize;
        let mut scratch = EvalScratch::new(&param_rep.compiled, n);

        for outer in 0..6 {
            outer_iters = outer + 1;
            let fitted_vals = param_rep
                .compiled
                .eval(&mut scratch, x, &param_rep.phi)?;
            let residuals: Vec<f64> = y
                .iter()
                .zip(fitted_vals.iter())
                .map(|(&yi, &fi)| yi - fi)
                .collect();

            let fitted_gp = gp_work.fit_internal(x, &residuals, obs_var.as_deref())?;
            let lml = fitted_gp.log_marginal_likelihood;
            let ky = fitted_gp.marginal_covariance_matrix();

            // Warm-start next outer iteration from current MAP parameters & GP hyperparameters
            gp_work.kernel = fitted_gp.kernel.clone();
            gp_work.config.noise_variance = fitted_gp.noise_variance;
            gp_work.config.n_restarts = 0;

            let next_param_rep = model
                .fit(&param_rep.params, x, y)
                .weights(Weights::Covariance(ky))
                .scale_covar(false)
                .solver(TrustRegionLm::default())
                .run()?;

            let max_phi_delta = next_param_rep
                .phi
                .iter()
                .zip(param_rep.phi.iter())
                .map(|(&vn, &vo)| (vn - vo).abs() / vn.abs().max(1.0))
                .fold(0.0_f64, f64::max);

            param_rep = next_param_rep;
            best_gp = Some(fitted_gp);

            if outer >= 1
                && (lml - prev_lml).abs() <= 1e-6 * lml.abs().max(1.0)
                && max_phi_delta <= 1e-6
            {
                break;
            }
            prev_lml = lml;
        }

        // Final discrepancy GP conditioning on the converged GLS parametric fit
        let final_fitted = param_rep
            .compiled
            .eval(&mut scratch, x, &param_rep.phi)?;
        let final_res: Vec<f64> = y
            .iter()
            .zip(final_fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let final_gp = if let Some(prev_gp) = best_gp {
            let fixed = Self {
                kernel: prev_gp.kernel,
                config: GpConfig {
                    optimize_hyperparams: false,
                    optimize_noise: false,
                    noise_variance: prev_gp.noise_variance,
                    mean: GpMean::Zero,
                    ..gp_work.config
                },
            };
            fixed.fit_internal(x, &final_res, obs_var.as_deref())?
        } else {
            gp_work.fit_internal(x, &final_res, obs_var.as_deref())?
        };

        let log_marginal_likelihood = final_gp.log_marginal_likelihood;
        Ok(SemiparametricGpReport {
            parametric_report: param_rep,
            discrepancy_gp: final_gp,
            log_marginal_likelihood,
            outer_iterations: outer_iters,
        })
    }

    #[expect(clippy::too_many_lines, reason = "validates inputs, runs multi-start L-BFGS empirical-Bayes hyperparameter optimization, and builds exact or FITC posterior state")]
    fn fit_internal<X: GpPoint<D>>(
        &self,
        x: &[X],
        y: &[f64],
        obs_var: Option<&[f64]>,
    ) -> Result<FittedGp<X, D>> {
        self.kernel.validate()?;
        let n = x.len();
        let n_basis = self.config.mean.num_basis(D);
        if n < n_basis.max(1) + usize::from(n_basis > 0) {
            return Err(FitError::NotEnoughData {
                data_points: n,
                free_params: n_basis.max(1) + usize::from(n_basis > 0),
            });
        }
        if y.len() != n {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: n,
                got: y.len(),
            });
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("y"));
        }
        if !self.config.noise_variance.is_finite() || self.config.noise_variance < 0.0 {
            return Err(FitError::InvalidConfig(
                "GpConfig::noise_variance must be finite and >= 0",
            ));
        }
        if !self.config.jitter.is_finite() || self.config.jitter <= 0.0 {
            return Err(FitError::InvalidConfig(
                "GpConfig::jitter must be finite and > 0",
            ));
        }
        if !self.config.confidence_level.is_finite()
            || self.config.confidence_level <= 0.0
            || self.config.confidence_level >= 1.0
        {
            return Err(FitError::InvalidConfig(
                "GpConfig::confidence_level must lie strictly in (0, 1)",
            ));
        }

        let coords: Vec<[f64; D]> = x.iter().map(|pt| pt.to_coords()).collect();
        if coords.iter().any(|c| c.iter().any(|v| !v.is_finite())) {
            return Err(FitError::NonFiniteInput("x"));
        }
        let extra_var: Vec<f64> = obs_var.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);

        let inducing_opt: Option<Vec<[f64; D]>> = match &self.config.approximation {
            GpApproximation::Exact => None,
            GpApproximation::Fitc { n_inducing } => {
                if *n_inducing < 2 {
                    return Err(FitError::InvalidConfig(
                        "GpApproximation::Fitc requires n_inducing >= 2",
                    ));
                }
                let m = (*n_inducing).min(n);
                Some(select_farthest_inducing(&coords, m))
            }
            GpApproximation::FitcPoints { inducing } => {
                if inducing.len() < 2 {
                    return Err(FitError::InvalidConfig(
                        "GpApproximation::FitcPoints requires at least 2 inducing points",
                    ));
                }
                let mut conv = Vec::with_capacity(inducing.len());
                for pt in inducing {
                    if pt.len() != D {
                        return Err(FitError::LengthMismatch {
                            field: "inducing_point",
                            expected: D,
                            got: pt.len(),
                        });
                    }
                    if pt.iter().any(|v| !v.is_finite()) {
                        return Err(FitError::NonFiniteInput("inducing"));
                    }
                    let mut arr = [0.0_f64; D];
                    arr.copy_from_slice(pt);
                    conv.push(arr);
                }
                Some(conv)
            }
        };

        let drift_mat = build_drift_matrix(&coords, self.config.mean);

        let mut work_kernel = self.kernel.clone();
        let mut best_noise = self.config.noise_variance;

        let n_k = work_kernel.num_hyperparams();
        let opt_k = self.config.optimize_hyperparams && n_k > 0;
        let opt_n = self.config.optimize_noise;

        if (opt_k || opt_n) && self.config.max_iter > 0 {
            let mut eta0 = Vec::with_capacity(n_k + 1);
            if opt_k {
                work_kernel.write_log_hyperparams(&mut eta0);
            }
            let fixed_log_noise = best_noise.max(1e-12).ln().clamp(LOG_HYPER_MIN, LOG_HYPER_MAX);
            if opt_n {
                eta0.push(fixed_log_noise);
            }

            // Build candidate starting points: user's initial hyperparams + deterministic data-scaled restarts
            let y_mean = y.iter().sum::<f64>() / (n as f64);
            let y_var = (y
                .iter()
                .map(|&v| (v - y_mean) * (v - y_mean))
                .sum::<f64>()
                / ((n.saturating_sub(1).max(1)) as f64))
                .max(1e-6);
            let coord_span = average_coord_span(&coords).max(1e-3);

            let total_starts = 1 + self.config.n_restarts;
            let starts: Vec<Vec<f64>> = (0..total_starts)
                .map(|start_idx| {
                    let mut start_eta = eta0.clone();
                    if start_idx > 0 {
                        for (j, val) in start_eta.iter_mut().enumerate() {
                            // Deterministic Roberts quasi-random sequence around data-scaled center
                            let phase =
                                ((start_idx * 7 + j * 13 + 3) as f64) * 1.324_717_957_244_746;
                            let shift = phase.sin() * 1.8;
                            let base = if opt_n && j + 1 == eta0.len() {
                                (0.05 * y_var / ((start_idx as f64) * 3.0 + 1.0)).ln()
                            } else if j == 0 {
                                y_var.ln()
                            } else {
                                (coord_span / ((start_idx as f64) * 2.0 + 1.0)).ln()
                            };
                            *val = (0.5f64 * (*val + base) + shift)
                                .clamp(LOG_HYPER_MIN + 1.0, LOG_HYPER_MAX - 1.0);
                        }
                    }
                    start_eta
                })
                .collect();

            let run_start = |start_eta: &Vec<f64>| -> Option<(Vec<f64>, f64)> {
                let mut exact_ws = ExactGpWorkspace::new(
                    n,
                    if inducing_opt.is_none() && opt_k {
                        n_k
                    } else {
                        0
                    },
                    y,
                );
                let mut eval_nlml = |eta: &[f64], grad_opt: Option<&mut [f64]>| -> Option<f64> {
                    let mut k_cand = self.kernel.clone();
                    let offset = if opt_k {
                        k_cand.set_log_hyperparams(&eta[..n_k]);
                        n_k
                    } else {
                        0_usize
                    };
                    let noise_cand = if opt_n {
                        eta[offset].clamp(LOG_HYPER_MIN, LOG_HYPER_MAX).exp()
                    } else {
                        self.config.noise_variance
                    };

                    if let Some(ref u_pts) = inducing_opt {
                        if let Some(grad) = grad_opt {
                            let mut g_n = 0.0_f64;
                            let f0 = eval_fitc_nlml_and_grad(
                                &k_cand,
                                &coords,
                                &exact_ws.y_vec,
                                &extra_var,
                                noise_cand,
                                self.config.jitter,
                                drift_mat.as_ref(),
                                u_pts,
                                opt_k.then(|| &mut grad[..n_k]),
                                opt_n.then_some(&mut g_n),
                            )?;
                            if opt_n {
                                grad[offset] = g_n;
                            }
                            Some(f0)
                        } else {
                            eval_fitc_nlml_and_grad(
                                &k_cand,
                                &coords,
                                &exact_ws.y_vec,
                                &extra_var,
                                noise_cand,
                                self.config.jitter,
                                drift_mat.as_ref(),
                                u_pts,
                                None,
                                None,
                            )
                        }
                    } else if let Some(grad) = grad_opt {
                        let mut g_n = 0.0_f64;
                        let f0 = eval_exact_nlml_and_grad_ws(
                            &k_cand,
                            &coords,
                            &extra_var,
                            noise_cand,
                            self.config.jitter,
                            drift_mat.as_ref(),
                            opt_k.then(|| &mut grad[..n_k]),
                            opt_n.then_some(&mut g_n),
                            &mut exact_ws,
                        )?;
                        if opt_n {
                            grad[offset] = g_n;
                        }
                        Some(f0)
                    } else {
                        eval_exact_nlml_and_grad_ws(
                            &k_cand,
                            &coords,
                            &extra_var,
                            noise_cand,
                            self.config.jitter,
                            drift_mat.as_ref(),
                            None,
                            None,
                            &mut exact_ws,
                        )
                    }
                };
                minimize_box_lbfgs(start_eta, self.config.max_iter, &mut eval_nlml)
            };

            #[cfg(feature = "parallel")]
            let results: Vec<Option<(Vec<f64>, f64)>> = if total_starts > 1 && n >= 24 {
                use rayon::prelude::*;
                starts.par_iter().map(run_start).collect()
            } else {
                starts.iter().map(run_start).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let results: Vec<Option<(Vec<f64>, f64)>> = starts.iter().map(run_start).collect();

            let mut best_eta = eta0;
            let mut best_f = f64::INFINITY;
            for (cand_eta, cand_f) in results.into_iter().flatten() {
                if cand_f < best_f {
                    best_f = cand_f;
                    best_eta = cand_eta;
                }
            }

            if best_f.is_finite() {
                let offset = if opt_k {
                    work_kernel.set_log_hyperparams(&best_eta[..n_k]);
                    n_k
                } else {
                    0_usize
                };
                if opt_n {
                    best_noise = best_eta[offset].clamp(LOG_HYPER_MIN, LOG_HYPER_MAX).exp();
                }
            }
        }

        // Assemble converged posterior state (Exact or FITC)
        let z_crit = normal_two_sided_quantile(self.config.confidence_level);
        if let Some(u_pts) = inducing_opt {
            build_fitted_fitc(
                work_kernel,
                self.config.mean,
                best_noise,
                self.config.jitter,
                z_crit,
                coords,
                y,
                extra_var,
                drift_mat.as_ref(),
                u_pts,
            )
        } else {
            build_fitted_exact(
                work_kernel,
                self.config.mean,
                best_noise,
                self.config.jitter,
                z_crit,
                coords,
                y,
                extra_var,
                drift_mat.as_ref(),
            )
        }
    }
}

/// Fitted $D$-dimensional Gaussian Process / Universal Kriging posterior.
#[derive(Debug, Clone)]
pub struct FittedGp<X: GpPoint<D>, const D: usize> {
    /// Optimized (or fixed) covariance kernel.
    pub kernel: GpKernel<D>,
    /// Active Kriging mean / drift specification.
    pub mean: GpMean,
    /// Fitted (or fixed) homoscedastic noise variance $\sigma_n^2$.
    pub noise_variance: f64,
    /// Diagonal Cholesky jitter $\epsilon_{\text{jitter}}$.
    pub jitter: f64,
    /// Profiled GLS drift coefficients $\hat{\boldsymbol{\beta}}$ (empty for [`GpMean::Zero`]).
    pub mean_coeffs: Vec<f64>,
    /// Maximized marginal (or REML) log-likelihood $\ln p(\mathbf{y} \mid X, \hat{\boldsymbol{\psi}})$.
    pub log_marginal_likelihood: f64,
    z_crit: f64,
    x_train: Vec<[f64; D]>,
    y_train: Vec<f64>,
    extra_var: Vec<f64>,
    backend: GpPosteriorBackend<D>,
    _marker: PhantomData<fn(X) -> X>,
}

#[derive(Debug, Clone)]
enum GpPosteriorBackend<const D: usize> {
    Exact {
        chol_ky: DMatrix<f64>,
        alpha: DVector<f64>,
        /// Optional drift Cholesky & $K_y^{-1} H$ for Universal Kriging variance & LOO-CV.
        drift_state: Option<ExactDriftState>,
    },
    Fitc {
        inducing: Vec<[f64; D]>,
        chol_kuu: DMatrix<f64>,
        chol_b: DMatrix<f64>,
        gamma_u: DVector<f64>,
        lambda_diag: Vec<f64>,
        v_mat: DMatrix<f64>,
        drift_state: Option<FitcDriftState>,
    },
}

#[derive(Debug, Clone)]
struct ExactDriftState {
    /// $K_y^{-1} H$ ($N \times P$).
    ky_inv_h: DMatrix<f64>,
    /// Lower Cholesky factor $L_A$ of $A = H^T K_y^{-1} H = L_A L_A^T$ ($P \times P$).
    chol_ht_ky_inv_h: DMatrix<f64>,
}

#[derive(Debug, Clone)]
struct FitcDriftState {
    /// $\Sigma_{\text{FITC}}^{-1} H$ ($N \times P$).
    sig_inv_h: DMatrix<f64>,
    /// $V (\Sigma_{\text{FITC}}^{-1} H)$ ($M \times P$) for $O(M P)$ test-point drift cross-covariance!
    v_sig_inv_h: DMatrix<f64>,
    /// Lower Cholesky factor of $H^T \Sigma_{\text{FITC}}^{-1} H$ ($P \times P$).
    chol_ht_sig_inv_h: DMatrix<f64>,
}

impl<X: GpPoint<D>, const D: usize> FittedGp<X, D> {
    /// Number of training observations $N$.
    #[must_use]
    pub const fn n_train(&self) -> usize {
        self.x_train.len()
    }

    /// Inducing pseudo-input coordinates when fitted with [`GpApproximation::Fitc`] or
    /// [`GpApproximation::FitcPoints`], or `None` for [`GpApproximation::Exact`].
    #[must_use]
    pub const fn inducing_points(&self) -> Option<&[[f64; D]]> {
        match &self.backend {
            GpPosteriorBackend::Exact { .. } => None,
            GpPosteriorBackend::Fitc { inducing, .. } => Some(inducing.as_slice()),
        }
    }

    /// Assemble the dense $N \times N$ marginal observation covariance matrix $K_y(\hat{\boldsymbol{\psi}})$
    /// (exact $K_{ff} + \operatorname{diag}(\sigma_n^2 + \sigma_{y,i}^2)$ or `FITC` $Q_{ff} + \Lambda$).
    #[must_use]
    pub fn marginal_covariance_matrix(&self) -> DMatrix<f64> {
        let n = self.x_train.len();
        match &self.backend {
            GpPosteriorBackend::Exact { .. } => {
                let mut ky = DMatrix::zeros(n, n);
                for i in 0..n {
                    let kii = self.kernel.eval(&self.x_train[i], &self.x_train[i])
                        + self.noise_variance
                        + self.extra_var[i]
                        + self.jitter;
                    ky[(i, i)] = kii;
                    for j in (i + 1)..n {
                        let kij = self.kernel.eval(&self.x_train[i], &self.x_train[j]);
                        ky[(i, j)] = kij;
                        ky[(j, i)] = kij;
                    }
                }
                ky
            }
            GpPosteriorBackend::Fitc {
                v_mat, lambda_diag, ..
            } => {
                let mut ky = v_mat.transpose() * v_mat;
                for (i, &lam) in lambda_diag.iter().enumerate() {
                    ky[(i, i)] += lam;
                }
                ky
            }
        }
    }

    /// Predict posterior mean, latent & observation variances, standard errors, and credible bands
    /// at test points `x_test`.
    #[must_use]
    pub fn predict(&self, x_test: &[X]) -> GpPrediction {
        let m = x_test.len();
        let mut mean = Vec::with_capacity(m);
        let mut latent_variance = Vec::with_capacity(m);
        let mut obs_variance = Vec::with_capacity(m);
        let mut stderr = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);

        let n_basis = self.mean.num_basis(D);
        let mut h_star = vec![0.0_f64; n_basis];

        match &self.backend {
            GpPosteriorBackend::Exact {
                chol_ky,
                alpha,
                drift_state,
            } => {
                let n = self.x_train.len();
                let mut k_star = DVector::zeros(n);
                for &pt in x_test {
                    let c = pt.to_coords();
                    for (i, xi) in self.x_train.iter().enumerate() {
                        k_star[i] = self.kernel.eval(xi, &c);
                    }
                    let mut mu = k_star.dot(alpha);
                    if n_basis > 0 {
                        self.mean.eval_basis(&c, &mut h_star);
                        for (&hj, &bj) in h_star.iter().zip(self.mean_coeffs.iter()) {
                            mu += hj * bj;
                        }
                    }

                    let v = chol_forward_vec(chol_ky, &k_star);
                    let k_ss = self.kernel.eval(&c, &c);
                    let mut var_lat = (k_ss - v.norm_squared()).max(0.0);

                    if let Some(ds) = drift_state {
                        // Matheron / Rasmussen & Williams Eq. (2.42) Universal Kriging drift variance:
                        // R_* = h_* - (K_y^{-1} H)^T k_*
                        let mut r_star = DVector::from_column_slice(&h_star);
                        r_star -= ds.ky_inv_h.transpose() * &k_star;
                        let w_drift = chol_forward_vec(&ds.chol_ht_ky_inv_h, &r_star);
                        var_lat += w_drift.norm_squared();
                    }

                    let var_obs = var_lat + self.noise_variance;
                    let se = var_lat.sqrt();
                    mean.push(mu);
                    latent_variance.push(var_lat);
                    obs_variance.push(var_obs);
                    stderr.push(se);
                    ci_lower.push((-self.z_crit) * se + mu);
                    ci_upper.push(self.z_crit * se + mu);
                }
            }
            GpPosteriorBackend::Fitc {
                inducing,
                chol_kuu,
                chol_b,
                gamma_u,
                drift_state,
                ..
            } => {
                let mu_len = inducing.len();
                let mut k_u_star = DVector::zeros(mu_len);
                for &pt in x_test {
                    let c = pt.to_coords();
                    for (j, uj) in inducing.iter().enumerate() {
                        k_u_star[j] = self.kernel.eval(uj, &c);
                    }
                    let mut mu = k_u_star.dot(gamma_u);
                    if n_basis > 0 {
                        self.mean.eval_basis(&c, &mut h_star);
                        for (&hj, &bj) in h_star.iter().zip(self.mean_coeffs.iter()) {
                            mu += hj * bj;
                        }
                    }

                    let v_star = chol_forward_vec(chol_kuu, &k_u_star);
                    let w_b = chol_forward_vec(chol_b, &v_star);
                    let k_ss = self.kernel.eval(&c, &c);
                    let mut var_lat = (k_ss - v_star.norm_squared() + w_b.norm_squared()).max(0.0);

                    if let Some(ds) = drift_state {
                        // Under FITC, k_{X, *} ≈ V^T v_*, so H^T Sigma^{-1} k_{X, *} = (V Sigma^{-1} H)^T v_*
                        let mut r_star = DVector::from_column_slice(&h_star);
                        r_star -= ds.v_sig_inv_h.transpose() * &v_star;
                        let w_drift = chol_forward_vec(&ds.chol_ht_sig_inv_h, &r_star);
                        var_lat += w_drift.norm_squared();
                    }

                    let var_obs = var_lat + self.noise_variance;
                    let se = var_lat.sqrt();
                    mean.push(mu);
                    latent_variance.push(var_lat);
                    obs_variance.push(var_obs);
                    stderr.push(se);
                    ci_lower.push((-self.z_crit) * se + mu);
                    ci_upper.push(self.z_crit * se + mu);
                }
            }
        }

        GpPrediction {
            mean,
            latent_variance,
            obs_variance,
            stderr,
            ci_lower,
            ci_upper,
        }
    }

    /// Compute the full joint posterior latent covariance matrix $\operatorname{Cov}(f(X_*), f(X_*) \mid \mathbf{y})$
    /// of dimension `x_test.len() x x_test.len()`.
    #[must_use]
    pub fn predict_covariance(&self, x_test: &[X]) -> DMatrix<f64> {
        let m = x_test.len();
        if m == 0 {
            return DMatrix::zeros(0, 0);
        }
        let test_coords: Vec<[f64; D]> = x_test.iter().map(|p| p.to_coords()).collect();
        let mut cov = DMatrix::zeros(m, m);
        for i in 0..m {
            cov[(i, i)] = self.kernel.eval(&test_coords[i], &test_coords[i]);
            for j in (i + 1)..m {
                let v = self.kernel.eval(&test_coords[i], &test_coords[j]);
                cov[(i, j)] = v;
                cov[(j, i)] = v;
            }
        }

        let n_basis = self.mean.num_basis(D);
        let h_star_mat = build_drift_matrix(&test_coords, self.mean);

        match &self.backend {
            GpPosteriorBackend::Exact {
                chol_ky,
                drift_state,
                ..
            } => {
                let n = self.x_train.len();
                let mut k_x_star = DMatrix::zeros(n, m);
                for j in 0..m {
                    for i in 0..n {
                        k_x_star[(i, j)] = self.kernel.eval(&self.x_train[i], &test_coords[j]);
                    }
                }
                let v_mat = chol_forward_mat(chol_ky, &k_x_star);
                cov -= v_mat.transpose() * v_mat;

                if let (Some(ds), Some(hs)) = (drift_state, h_star_mat) {
                    let _ = n_basis;
                    let r_mat = hs.transpose() - ds.ky_inv_h.transpose() * k_x_star;
                    let w_mat = chol_forward_mat(&ds.chol_ht_ky_inv_h, &r_mat);
                    cov += w_mat.transpose() * w_mat;
                }
            }
            GpPosteriorBackend::Fitc {
                inducing,
                chol_kuu,
                chol_b,
                drift_state,
                ..
            } => {
                let mu_len = inducing.len();
                let mut k_u_star = DMatrix::zeros(mu_len, m);
                for j in 0..m {
                    for i in 0..mu_len {
                        k_u_star[(i, j)] = self.kernel.eval(&inducing[i], &test_coords[j]);
                    }
                }
                let v_star = chol_forward_mat(chol_kuu, &k_u_star);
                let w_b = chol_forward_mat(chol_b, &v_star);
                cov -= v_star.transpose() * &v_star;
                cov += w_b.transpose() * w_b;

                if let (Some(ds), Some(hs)) = (drift_state, h_star_mat) {
                    let r_mat = hs.transpose() - ds.v_sig_inv_h.transpose() * v_star;
                    let w_mat = chol_forward_mat(&ds.chol_ht_sig_inv_h, &r_mat);
                    cov += w_mat.transpose() * w_mat;
                }
            }
        }

        // Symmetrize & clamp tiny negative roundoff on diagonal
        for i in 0..m {
            cov[(i, i)] = cov[(i, i)].max(0.0);
            for j in (i + 1)..m {
                let avg = 0.5 * (cov[(i, j)] + cov[(j, i)]);
                cov[(i, j)] = avg;
                cov[(j, i)] = avg;
            }
        }
        cov
    }

    /// Draw `n_samples` deterministic joint posterior function realizations $f^{(s)}(X_*)$
    /// using the given `seed`.
    pub fn sample_posterior(&self, x_test: &[X], n_samples: usize, seed: u64) -> Result<Vec<Vec<f64>>> {
        let m = x_test.len();
        if m == 0 || n_samples == 0 {
            return Ok(vec![Vec::new(); n_samples]);
        }
        let pred = self.predict(x_test);
        let mut cov = self.predict_covariance(x_test);
        let scale = cov.diagonal().iter().copied().fold(1.0_f64, f64::max);
        let mut l_post = None;
        let mut jit = 1e-12 * scale;
        for _ in 0..8 {
            let mut c_try = cov.clone();
            for i in 0..m {
                c_try[(i, i)] += jit;
            }
            if let Some(ch) = Cholesky::new(c_try) {
                l_post = Some(ch.unpack());
                break;
            }
            jit *= 10.0;
        }
        let l_mat = if let Some(mat) = l_post {
            mat
        } else {
            // Diagonal fallback if test points contain exact duplicates with singular kernel
            for i in 0..m {
                cov[(i, i)] = 1e-8f64 * scale + cov[(i, i)].max(0.0);
            }
            Cholesky::new(cov)
                .map(Cholesky::unpack)
                .ok_or(FitError::SingularCovariance)?
        };

        let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut draws = Vec::with_capacity(n_samples);
        let mut z = DVector::zeros(m);
        for _ in 0..n_samples {
            for zi in z.iter_mut() {
                *zi = rng.next_standard_normal();
            }
            let delta = &l_mat * &z;
            let sample: Vec<f64> = pred
                .mean
                .iter()
                .zip(delta.iter())
                .map(|(&mu, &d)| mu + d)
                .collect();
            draws.push(sample);
        }
        Ok(draws)
    }

    /// Closed-form $O(N^2)$ Leave-One-Out Cross-Validation (`LOO-CV`) diagnostics
    /// (Dubrule 1983; Sundararajan & Keerthi 2001).
    ///
    /// Exact for [`GpApproximation::Exact`] across [`GpMean::Zero`], [`GpMean::Constant`], and
    /// [`GpMean::LinearTrend`], and uses the Woodbury precision diagonal for [`GpApproximation::Fitc`].
    pub fn analytic_loo_cv(&self) -> Result<GpLooReport> {
        let n = self.x_train.len();
        let mut p_diag = vec![0.0_f64; n];
        let mut alpha_vec = vec![0.0_f64; n];

        match &self.backend {
            GpPosteriorBackend::Exact {
                chol_ky,
                alpha,
                drift_state,
            } => {
                alpha_vec.copy_from_slice(alpha.as_slice());
                // Compute K_y^{-1} via Cholesky solve on identity columns: diag(K_y^{-1})_i = ||L^{-T} e_i||^2
                let l_inv = chol_forward_mat(chol_ky, &DMatrix::identity(n, n));
                for i in 0..n {
                    let col_norm2: f64 = (0..n).map(|r| l_inv[(r, i)] * l_inv[(r, i)]).sum();
                    p_diag[i] = col_norm2;
                }
                if let Some(ds) = drift_state {
                    // P = K_y^{-1} - K_y^{-1} H (H^T K_y^{-1} H)^{-1} H^T K_y^{-1}
                    let w = chol_forward_mat(&ds.chol_ht_ky_inv_h, &ds.ky_inv_h.transpose());
                    for (i, pd) in p_diag.iter_mut().enumerate() {
                        let sub: f64 = (0..w.nrows()).map(|r| w[(r, i)] * w[(r, i)]).sum();
                        *pd = (*pd - sub).max(1e-30);
                    }
                }
            }
            GpPosteriorBackend::Fitc {
                chol_b,
                lambda_diag,
                v_mat,
                drift_state,
                ..
            } => {
                // Precision P = Sigma_FITC^{-1} (- drift projection), with
                // Sigma_FITC^{-1} = Lambda^{-1} - Lambda^{-1} V^T B^{-1} V Lambda^{-1}
                let w_b = chol_forward_mat(chol_b, v_mat);
                for i in 0..n {
                    let inv_lam = 1.0 / lambda_diag[i];
                    let wb_norm2: f64 = (0..w_b.nrows()).map(|r| w_b[(r, i)] * w_b[(r, i)]).sum();
                    p_diag[i] = ((inv_lam * inv_lam) * -wb_norm2 + inv_lam).max(1e-30);
                }
                if let Some(ds) = drift_state {
                    let w_d = chol_forward_mat(&ds.chol_ht_sig_inv_h, &ds.sig_inv_h.transpose());
                    for (i, pd) in p_diag.iter_mut().enumerate() {
                        let sub: f64 = (0..w_d.nrows()).map(|r| w_d[(r, i)] * w_d[(r, i)]).sum();
                        *pd = (*pd - sub).max(1e-30);
                    }
                }
                // Compute alpha = P * y
                let mut r_y = DVector::from_column_slice(&self.y_train);
                if !self.mean_coeffs.is_empty()
                    && let Some(h_mat) = build_drift_matrix(&self.x_train, self.mean)
                {
                    let beta = DVector::from_column_slice(&self.mean_coeffs);
                    r_y -= h_mat * beta;
                }
                let mut r_scaled = DVector::zeros(n);
                for i in 0..n {
                    r_scaled[i] = r_y[i] / lambda_diag[i];
                }
                let vr = v_mat * &r_scaled;
                let b_inv_vr = chol_solve_vec(chol_b, &vr);
                let corr = v_mat.transpose() * b_inv_vr;
                for i in 0..n {
                    alpha_vec[i] = (r_y[i] - corr[i]) / lambda_diag[i];
                }
            }
        }

        let mut loo_mean = Vec::with_capacity(n);
        let mut loo_variance = Vec::with_capacity(n);
        let mut loo_residuals = Vec::with_capacity(n);
        let mut sse = 0.0_f64;
        let mut lpl = 0.0_f64;
        let ln_2pi = TAU.ln();

        for i in 0..n {
            let pii = p_diag[i].max(1e-30);
            let var_i = 1.0 / pii;
            let res_i = alpha_vec[i] / pii;
            let mu_i = self.y_train[i] - res_i;
            sse += res_i * res_i;
            let term = ln_2pi + var_i.ln() + (res_i * res_i) / var_i;
            lpl += (-0.5f64) * term;
            loo_mean.push(mu_i);
            loo_variance.push(var_i);
            loo_residuals.push(res_i);
        }

        let rmse = (sse / (n as f64)).sqrt();
        if !rmse.is_finite()
            || !lpl.is_finite()
            || loo_mean.iter().any(|v| !v.is_finite())
            || loo_variance.iter().any(|&v| !v.is_finite() || v < 0.0)
            || loo_residuals.iter().any(|v| !v.is_finite())
        {
            return Err(FitError::NonFiniteEvaluation);
        }

        Ok(GpLooReport {
            loo_mean,
            loo_variance,
            loo_residuals,
            rmse,
            log_pseudo_likelihood: lpl,
        })
    }

    /// Wrap this fitted GP posterior mean as a zero-parameter [`FixedGpComponent`] ready to
    /// compose inside any `rslmfit` [`Model<X>`] expression tree.
    #[must_use]
    pub fn into_component(self, prefix: impl Into<String>) -> FixedGpComponent<X, D> {
        FixedGpComponent {
            prefix: prefix.into(),
            specs: Vec::new(),
            amp_id: None,
            gp: Arc::new(self),
        }
    }

    /// Evaluate the analytical spatial gradient $\nabla_{\mathbf{x}} \mathbb{E}[f(\mathbf{x}_*) \mid \mathbf{y}] \in \mathbb{R}^D$
    /// of the posterior mean at each test point in `x_test`.
    #[must_use]
    pub fn predict_gradient(&self, x_test: &[X]) -> Vec<[f64; D]> {
        let mut drift_grad = [0.0_f64; D];
        if self.mean == GpMean::LinearTrend {
            for (d, dg) in drift_grad.iter_mut().enumerate() {
                *dg = self.mean_coeffs.get(1 + d).copied().unwrap_or(0.0);
            }
        }
        let mut out = Vec::with_capacity(x_test.len());
        match &self.backend {
            GpPosteriorBackend::Exact { alpha, .. } => {
                for &pt in x_test {
                    let c = pt.to_coords();
                    let mut g = drift_grad;
                    for (axis, g_ax) in g.iter_mut().enumerate() {
                        for (xi, &ai) in self.x_train.iter().zip(alpha.iter()) {
                            *g_ax += self.kernel.eval_d_dcoord(&c, xi, axis) * ai;
                        }
                    }
                    out.push(g);
                }
            }
            GpPosteriorBackend::Fitc {
                inducing, gamma_u, ..
            } => {
                for &pt in x_test {
                    let c = pt.to_coords();
                    let mut g = drift_grad;
                    for (axis, g_ax) in g.iter_mut().enumerate() {
                        for (uj, &gj) in inducing.iter().zip(gamma_u.iter()) {
                            *g_ax += self.kernel.eval_d_dcoord(&c, uj, axis) * gj;
                        }
                    }
                    out.push(g);
                }
            }
        }
        out
    }

    /// Wrap this fitted GP posterior mean with a single linear `amplitude` scale parameter
    /// ($a \cdot \hat{\mu}_{\text{GP}}(\mathbf{x})$, defaulting to `1.0` and compatible with
    /// [`VarPro`](crate::solvers::VarPro)).
    #[must_use]
    pub fn into_scaled_component(self, prefix: impl Into<String>) -> FixedGpComponent<X, D> {
        let prefix = prefix.into();
        let amp_id = ParamId::new(format!("{prefix}amplitude"));
        FixedGpComponent {
            prefix,
            specs: vec![ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear)],
            amp_id: Some(amp_id),
            gp: Arc::new(self),
        }
    }
}

/// Composable [`Component`] wrapper around a [`FittedGp`] posterior mean function.
#[derive(Debug, Clone)]
pub struct FixedGpComponent<X: GpPoint<D>, const D: usize> {
    prefix: String,
    specs: Vec<ParamSpec>,
    amp_id: Option<ParamId>,
    gp: Arc<FittedGp<X, D>>,
}

impl<X: GpPoint<D>, const D: usize> FixedGpComponent<X, D> {
    /// Return the linear `amplitude` [`ParamId`] when created via [`FittedGp::into_scaled_component`].
    #[must_use]
    pub fn amplitude(&self) -> Option<ParamId> {
        self.amp_id.clone()
    }

    /// Access the underlying [`FittedGp`].
    #[must_use]
    pub fn fitted_gp(&self) -> &FittedGp<X, D> {
        &self.gp
    }

    /// Convert into a `Model<X>`.
    #[must_use]
    pub fn into_model(self) -> Model<X> {
        Model::leaf(self)
    }
}

impl<X: GpPoint<D>, const D: usize> From<FixedGpComponent<X, D>> for Model<X> {
    fn from(comp: FixedGpComponent<X, D>) -> Self {
        Self::leaf(comp)
    }
}

impl<X: GpPoint<D>, const D: usize> Component<X> for FixedGpComponent<X, D> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "FixedGp"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn eval_into(&self, x: &[X], local_params: &[f64], out: &mut [f64]) {
        let pred = self.gp.predict(x);
        let scale = local_params.first().copied().unwrap_or(1.0);
        for (o, &m) in out.iter_mut().zip(pred.mean.iter()) {
            *o = scale * m;
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[X],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let pred = self.gp.predict(x);
        if let Some(&amp) = local_params.first() {
            for ((o, j), &m) in out
                .iter_mut()
                .zip(jac_col_major.iter_mut())
                .zip(pred.mean.iter())
            {
                *o = amp * m;
                *j = m;
            }
        } else {
            out.copy_from_slice(&pred.mean);
        }
        true
    }

    fn eval_jet2_into(&self, x: &[X], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let pred = self.gp.predict(x);
        if let Some(&amp) = local_jets.first() {
            for (o, &m) in out.iter_mut().zip(pred.mean.iter()) {
                *o = amp * Jet2::constant(m);
            }
        } else {
            for (o, &m) in out.iter_mut().zip(pred.mean.iter()) {
                *o = Jet2::constant(m);
            }
        }
        true
    }

    fn eval_x_deriv_into(
        &self,
        x: &[X],
        local_params: &[f64],
        out: &mut [f64],
        df_dx_out: &mut [f64],
    ) -> bool {
        if D != 1 || TypeId::of::<X>() != TypeId::of::<f64>() {
            return false;
        }
        let pred = self.gp.predict(x);
        let grads = self.gp.predict_gradient(x);
        let scale = local_params.first().copied().unwrap_or(1.0);
        for ((o, d_out), (&m, g)) in out
            .iter_mut()
            .zip(df_dx_out.iter_mut())
            .zip(pred.mean.iter().zip(grads.iter()))
        {
            *o = scale * m;
            *d_out = scale * g[0];
        }
        true
    }
}

impl<X: Copy + Send + Sync + 'static> Model<X> {
    /// Jointly calibrate this parametric [`Model`] and a correlated [`GaussianProcess`]
    /// systematic discrepancy / background via Kennedy & O'Hagan (2001) Empirical-Bayes GLS.
    pub fn fit_gp_semiparametric<const D: usize>(
        &self,
        params: &Parameters,
        x: &[X],
        y: &[f64],
        gp: &GaussianProcess<D>,
        sigma_y: Option<&[f64]>,
    ) -> Result<SemiparametricGpReport<X, D>>
    where
        X: GpPoint<D>,
    {
        gp.fit_semiparametric(self, params, x, y, sigma_y)
    }
}

/// Result of Kennedy & O'Hagan (2001) semiparametric calibration
/// $y(\mathbf{x}) = f(\mathbf{x}; \boldsymbol{\theta}) + \delta(\mathbf{x}) + \varepsilon$.
#[derive(Debug, Clone)]
pub struct SemiparametricGpReport<X: GpPoint<D>, const D: usize> {
    /// Generalized-Least-Squares [`FitReport`] for the physical [`Model`], with parameter
    /// uncertainties propagated through the full GP covariance matrix $K_y(\hat{\boldsymbol{\psi}})$.
    pub parametric_report: FitReport<X>,
    /// Converged Gaussian Process posterior modeling the systematic discrepancy $\delta(\mathbf{x})$.
    pub discrepancy_gp: FittedGp<X, D>,
    /// Joint profile log marginal likelihood at convergence.
    pub log_marginal_likelihood: f64,
    /// Number of Empirical-Bayes / GLS outer iterations executed.
    pub outer_iterations: usize,
}

impl<X: GpPoint<D>, const D: usize> SemiparametricGpReport<X, D> {
    /// Predict the combined semiparametric response $f(\mathbf{x}_*; \hat{\boldsymbol{\theta}}) + \hat{\delta}(\mathbf{x}_*)$
    /// at `x_test`, propagating both conditional GP discrepancy variance and linearized
    /// Kennedy–O'Hagan parametric Jacobian uncertainty $\mathbf{R}_*^T \Sigma_{\boldsymbol{\phi}} \mathbf{R}_*$.
    pub fn predict(&self, x_train: &[X], x_test: &[X]) -> Result<GpPrediction> {
        let compiled = &self.parametric_report.compiled;
        let phi = &self.parametric_report.phi;
        let m_test = x_test.len();
        let n_train = x_train.len();
        let p_free = compiled.n_free();
        let mut scratch = EvalScratch::new(compiled, m_test.max(n_train));

        let (f_test_s, j_test_s) = compiled.eval_and_jacobian(&mut scratch, x_test, phi)?;
        let f_test = f_test_s.to_vec();
        let j_test = DMatrix::from_column_slice(m_test, p_free, j_test_s);

        let (_f_tr_s, j_tr_s) = compiled.eval_and_jacobian(&mut scratch, x_train, phi)?;
        let j_train = DMatrix::from_column_slice(n_train, p_free, j_tr_s);

        let mut gp_pred = self.discrepancy_gp.predict(x_test);
        for (mu, &ft) in gp_pred.mean.iter_mut().zip(f_test.iter()) {
            *mu += ft;
        }

        if p_free > 0 && self.parametric_report.cov_phi.nrows() == p_free {
            let cov_phi = &self.parametric_report.cov_phi;
            let test_coords: Vec<[f64; D]> = x_test.iter().map(|pt| pt.to_coords()).collect();

            match &self.discrepancy_gp.backend {
                GpPosteriorBackend::Exact { chol_ky, .. } => {
                    let ky_inv_j = chol_solve_mat(chol_ky, &j_train);
                    let mut k_star = DVector::zeros(n_train);
                    for i in 0..m_test {
                        for (r, xr) in self.discrepancy_gp.x_train.iter().enumerate() {
                            k_star[r] = self.discrepancy_gp.kernel.eval(xr, &test_coords[i]);
                        }
                        let j_row = j_test.row(i).transpose();
                        let r_vec = j_row - ky_inv_j.transpose() * &k_star;
                        let extra = r_vec.dot(&(cov_phi * &r_vec)).max(0.0);
                        gp_pred.latent_variance[i] += extra;
                    }
                }
                GpPosteriorBackend::Fitc {
                    inducing,
                    chol_kuu,
                    chol_b,
                    lambda_diag,
                    v_mat,
                    ..
                } => {
                    // Sigma_FITC^{-1} J_train
                    let mut j_scaled = j_train.clone();
                    for r in 0..n_train {
                        let inv_l = 1.0 / lambda_diag[r];
                        for c in 0..p_free {
                            j_scaled[(r, c)] *= inv_l;
                        }
                    }
                    let vj = v_mat * &j_scaled;
                    let b_inv_vj = chol_solve_mat(chol_b, &vj);
                    let corr = v_mat.transpose() * b_inv_vj;
                    let mut sig_inv_j = j_train;
                    for r in 0..n_train {
                        let inv_l = 1.0 / lambda_diag[r];
                        for c in 0..p_free {
                            sig_inv_j[(r, c)] = (sig_inv_j[(r, c)] - corr[(r, c)]) * inv_l;
                        }
                    }
                    let v_sig_inv_j = v_mat * sig_inv_j;
                    let mut k_u_star = DVector::zeros(inducing.len());
                    for i in 0..m_test {
                        for (r, ur) in inducing.iter().enumerate() {
                            k_u_star[r] = self.discrepancy_gp.kernel.eval(ur, &test_coords[i]);
                        }
                        let v_star = chol_forward_vec(chol_kuu, &k_u_star);
                        let j_row = j_test.row(i).transpose();
                        let r_vec = j_row - v_sig_inv_j.transpose() * v_star;
                        let extra = r_vec.dot(&(cov_phi * &r_vec)).max(0.0);
                        gp_pred.latent_variance[i] += extra;
                    }
                }
            }

            let z = self.discrepancy_gp.z_crit;
            for i in 0..m_test {
                let vl = gp_pred.latent_variance[i];
                let se = vl.sqrt();
                gp_pred.obs_variance[i] = vl + self.discrepancy_gp.noise_variance;
                gp_pred.stderr[i] = se;
                gp_pred.ci_lower[i] = (-z) * se + gp_pred.mean[i];
                gp_pred.ci_upper[i] = z * se + gp_pred.mean[i];
            }
        }

        Ok(gp_pred)
    }
}

// ============================================================================
// Internal linear algebra, exact/FITC marginal likelihood, and L-BFGS helpers
// ============================================================================

fn build_drift_matrix<const D: usize>(coords: &[[f64; D]], mean: GpMean) -> Option<DMatrix<f64>> {
    let p = mean.num_basis(D);
    if p == 0 {
        return None;
    }
    let n = coords.len();
    let mut h = DMatrix::zeros(n, p);
    let mut row_buf = vec![0.0_f64; p];
    for (i, pt) in coords.iter().enumerate() {
        mean.eval_basis(pt, &mut row_buf);
        for (j, &val) in row_buf.iter().enumerate() {
            h[(i, j)] = val;
        }
    }
    Some(h)
}

#[inline]
fn chol_forward_vec(l: &DMatrix<f64>, b: &DVector<f64>) -> DVector<f64> {
    l.solve_lower_triangular(b)
        .unwrap_or_else(|| DVector::zeros(b.len()))
}

#[inline]
fn chol_solve_vec(l: &DMatrix<f64>, b: &DVector<f64>) -> DVector<f64> {
    let y = chol_forward_vec(l, b);
    l.tr_solve_lower_triangular(&y)
        .unwrap_or_else(|| DVector::zeros(b.len()))
}

#[inline]
fn chol_forward_mat(l: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    l.solve_lower_triangular(b)
        .unwrap_or_else(|| DMatrix::zeros(b.nrows(), b.ncols()))
}

#[inline]
fn chol_solve_mat(l: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    let y = chol_forward_mat(l, b);
    l.tr_solve_lower_triangular(&y)
        .unwrap_or_else(|| DMatrix::zeros(b.nrows(), b.ncols()))
}

struct ExactGpWorkspace {
    y_vec: DVector<f64>,
    /// Upper-triangle kernel derivatives stored as `n_k` contiguous blocks of length `n*(n+1)/2`
    /// in column-major order (`c in 0..n`, `r in 0..=c`).
    dk_upper: Vec<f64>,
    g_buf: Vec<f64>,
}

impl ExactGpWorkspace {
    fn new(n: usize, n_k: usize, y: &[f64]) -> Self {
        let tri = n * (n + 1) / 2;
        Self {
            y_vec: DVector::from_column_slice(y),
            dk_upper: vec![0.0_f64; n_k * tri],
            g_buf: vec![0.0_f64; n_k],
        }
    }
}

/// Evaluate exact GP negative log marginal likelihood (or REML when `drift_mat` is `Some`)
/// and exact analytical log-hyperparameter gradients.
#[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
#[expect(clippy::too_many_arguments, reason = "internal kernel + noise + optional REML gradient kernel")]
fn eval_exact_nlml_and_grad<const D: usize>(
    kernel: &GpKernel<D>,
    coords: &[[f64; D]],
    y: &[f64],
    extra_var: &[f64],
    noise_var: f64,
    jitter: f64,
    drift_mat: Option<&DMatrix<f64>>,
    grad_kernel: Option<&mut [f64]>,
    grad_noise: Option<&mut f64>,
) -> Option<f64> {
    let n_k = if grad_kernel.is_some() {
        kernel.num_hyperparams()
    } else {
        0
    };
    let mut ws = ExactGpWorkspace::new(coords.len(), n_k, y);
    eval_exact_nlml_and_grad_ws(
        kernel,
        coords,
        extra_var,
        noise_var,
        jitter,
        drift_mat,
        grad_kernel,
        grad_noise,
        &mut ws,
    )
}

#[expect(clippy::too_many_arguments, reason = "internal workspace-backed exact NLML evaluator")]
fn eval_exact_nlml_and_grad_ws<const D: usize>(
    kernel: &GpKernel<D>,
    coords: &[[f64; D]],
    extra_var: &[f64],
    noise_var: f64,
    jitter: f64,
    drift_mat: Option<&DMatrix<f64>>,
    grad_kernel: Option<&mut [f64]>,
    grad_noise: Option<&mut f64>,
    ws: &mut ExactGpWorkspace,
) -> Option<f64> {
    let n = coords.len();
    let n_k = kernel.num_hyperparams();
    let need_k_grad = grad_kernel.is_some();
    let tri = n * (n + 1) / 2;

    if need_k_grad {
        if ws.dk_upper.len() < n_k * tri {
            ws.dk_upper.resize(n_k * tri, 0.0);
        }
        if ws.g_buf.len() < n_k {
            ws.g_buf.resize(n_k, 0.0);
        }
    }

    let mut ky = DMatrix::zeros(n, n);
    let mut tri_idx = 0_usize;
    for c in 0..n {
        let cc = &coords[c];
        for r in 0..c {
            let krc = if need_k_grad {
                let v = kernel.eval_with_hyper_grad(&coords[r], cc, &mut ws.g_buf[..n_k]);
                for m in 0..n_k {
                    ws.dk_upper[m * tri + tri_idx] = ws.g_buf[m];
                }
                v
            } else {
                kernel.eval(&coords[r], cc)
            };
            ky[(r, c)] = krc;
            ky[(c, r)] = krc;
            tri_idx += 1;
        }
        let kcc = if need_k_grad {
            let v = kernel.eval_with_hyper_grad(cc, cc, &mut ws.g_buf[..n_k]);
            for m in 0..n_k {
                ws.dk_upper[m * tri + tri_idx] = ws.g_buf[m];
            }
            v
        } else {
            kernel.eval(cc, cc)
        };
        ky[(c, c)] = kcc + noise_var + extra_var[c] + jitter;
        tri_idx += 1;
    }

    if ky.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let chol = Cholesky::new(ky)?;
    let l_dirty = chol.l_dirty();
    let mut log_det_ky = 0.0_f64;
    for i in 0..n {
        log_det_ky += l_dirty[(i, i)].ln();
    }
    log_det_ky *= 2.0;

    let y_vec = &ws.y_vec;
    let (alpha, log_det_reml, drift_proj, n_eff) = if let Some(h_mat) = drift_mat {
        let p = h_mat.ncols();
        let ky_inv_h = chol.solve(h_mat);
        let mut a_mat = h_mat.transpose() * &ky_inv_h;
        for d in 0..p {
            a_mat[(d, d)] += 1e-12;
        }
        let chol_a = Cholesky::new(a_mat)?;
        let la_dirty = chol_a.l_dirty();
        let mut ld_a = 0.0_f64;
        for d in 0..p {
            ld_a += la_dirty[(d, d)].ln();
        }
        ld_a *= 2.0;

        let ht_ky_inv_y = ky_inv_h.transpose() * y_vec;
        let beta = chol_a.solve(&ht_ky_inv_y);
        let r_vec = y_vec - h_mat * beta;
        let alpha_v = chol.solve(&r_vec);
        (alpha_v, ld_a, Some((ky_inv_h, chol_a)), n - p)
    } else {
        let alpha_v = chol.solve(y_vec);
        (alpha_v, 0.0, None, n)
    };

    let quad = y_vec.dot(&alpha);
    let nlml = 0.5 * ((n_eff as f64) * TAU.ln() + quad + log_det_ky + log_det_reml);

    if grad_kernel.is_some() || grad_noise.is_some() {
        // Projection / precision matrix P = K_y^{-1} (- K_y^{-1} H A^{-1} H^T K_y^{-1} for REML)
        let mut p_minus_aa = chol.inverse();
        if let Some((ky_inv_h, chol_a)) = drift_proj {
            let l_a = chol_a.unpack();
            let w = chol_forward_mat(&l_a, &ky_inv_h.transpose());
            p_minus_aa -= w.transpose() * w;
        }
        // Only the upper triangle (r <= c) is needed for symmetric trace & diagonal noise grad.
        for c in 0..n {
            let ac = alpha[c];
            for r in 0..=c {
                p_minus_aa[(r, c)] -= alpha[r] * ac;
            }
        }

        if let Some(gk) = grad_kernel {
            for (idx, gk_slot) in gk.iter_mut().enumerate().take(n_k) {
                let dk = &ws.dk_upper[idx * tri..(idx + 1) * tri];
                let mut tr_off = 0.0_f64;
                let mut tr_diag = 0.0_f64;
                let mut t = 0_usize;
                for c in 0..n {
                    let col = p_minus_aa.column(c);
                    for r in 0..c {
                        tr_off += col[r] * dk[t];
                        t += 1;
                    }
                    tr_diag += col[c] * dk[t];
                    t += 1;
                }
                *gk_slot = 0.5 * (2.0 * tr_off + tr_diag);
            }
        }
        if let Some(gn) = grad_noise {
            // dK_y / d(ln sigma_n^2) = sigma_n^2 * I
            let tr_diag: f64 = (0..n).map(|i| p_minus_aa[(i, i)]).sum();
            *gn = 0.5 * noise_var * tr_diag;
        }
    }

    nlml.is_finite().then_some(nlml)
}

/// Evaluate FITC sparse GP negative log marginal likelihood (or REML when `drift_mat` is `Some`)
/// and exact $O(N M^2)$ analytical log-hyperparameter gradients without forming any $N \times N$ matrix.
#[expect(clippy::too_many_arguments, reason = "internal FITC NLML + analytical gradient evaluator")]
fn eval_fitc_nlml_and_grad<const D: usize>(
    kernel: &GpKernel<D>,
    coords: &[[f64; D]],
    y_vec: &DVector<f64>,
    extra_var: &[f64],
    noise_var: f64,
    jitter: f64,
    drift_mat: Option<&DMatrix<f64>>,
    inducing: &[[f64; D]],
    grad_kernel: Option<&mut [f64]>,
    grad_noise: Option<&mut f64>,
) -> Option<f64> {
    let n = coords.len();
    let m = inducing.len();
    let n_k = kernel.num_hyperparams();
    let need_k_grad = grad_kernel.is_some();
    let need_any_grad = need_k_grad || grad_noise.is_some();

    let mut kuu = DMatrix::zeros(m, m);
    let mut tr_kuu = 0.0_f64;
    for i in 0..m {
        let kii = kernel.eval(&inducing[i], &inducing[i]);
        kuu[(i, i)] = kii;
        tr_kuu += kii;
        for j in (i + 1)..m {
            let kij = kernel.eval(&inducing[i], &inducing[j]);
            kuu[(i, j)] = kij;
            kuu[(j, i)] = kij;
        }
    }
    let u_jit = jitter.max(1e-10 * (tr_kuu / (m as f64)).max(1.0));
    for i in 0..m {
        kuu[(i, i)] += u_jit;
    }
    if kuu.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let l_u = Cholesky::new(kuu)?.unpack();

    let mut kuf = DMatrix::zeros(m, n);
    for j in 0..n {
        for i in 0..m {
            kuf[(i, j)] = kernel.eval(&inducing[i], &coords[j]);
        }
    }
    if kuf.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let v_mat = l_u.solve_lower_triangular(&kuf)?;

    let mut lambda_diag = Vec::with_capacity(n);
    let mut diag_active = Vec::with_capacity(n);
    let mut log_det_lam = 0.0_f64;
    for (j, pt) in coords.iter().enumerate() {
        let k_jj = kernel.eval(pt, pt);
        let col = v_mat.column(j);
        let q_jj: f64 = col.iter().map(|&v| v * v).sum();
        let diff = k_jj - q_jj;
        let active = diff > 0.0;
        let lam_j = if active { diff } else { 0.0 } + noise_var + extra_var[j] + jitter;
        log_det_lam += lam_j.ln();
        lambda_diag.push(lam_j);
        diag_active.push(active);
    }

    let mut v_tilde = v_mat.clone();
    for j in 0..n {
        let inv_sqrt = 1.0 / lambda_diag[j].sqrt();
        for r in 0..m {
            v_tilde[(r, j)] *= inv_sqrt;
        }
    }
    let mut b_mat = &v_tilde * v_tilde.transpose();
    for r in 0..m {
        b_mat[(r, r)] += 1.0;
    }
    if b_mat.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let l_b = Cholesky::new(b_mat)?.unpack();
    let mut log_det_b = 0.0_f64;
    for r in 0..m {
        log_det_b += l_b[(r, r)].ln();
    }
    log_det_b *= 2.0;

    let (alpha, quad, log_det_reml, u_h_opt, n_eff) = if let Some(h_mat) = drift_mat {
        let p = h_mat.ncols();
        let sig_inv_h = apply_fitc_inv_mat(&v_mat, &l_b, &lambda_diag, h_mat);
        let mut a_mat = h_mat.transpose() * &sig_inv_h;
        for d in 0..p {
            a_mat[(d, d)] += 1e-12;
        }
        let l_a = Cholesky::new(a_mat)?.unpack();
        let mut ld_a = 0.0_f64;
        for d in 0..p {
            ld_a += l_a[(d, d)].ln();
        }
        ld_a *= 2.0;
        let ht_sig_inv_y = sig_inv_h.transpose() * y_vec;
        let beta = chol_solve_vec(&l_a, &ht_sig_inv_y);
        let r_vec = y_vec - h_mat * beta;
        let alpha_v = apply_fitc_inv_vec(&v_mat, &l_b, &lambda_diag, &r_vec);
        let u_h = if need_any_grad {
            // U_H = (Sigma^{-1} H) L_A^{-T}  <=>  U_H^T = L_A^{-1} (Sigma^{-1} H)^T
            Some(chol_forward_mat(&l_a, &sig_inv_h.transpose()).transpose())
        } else {
            None
        };
        (alpha_v.clone(), r_vec.dot(&alpha_v), ld_a, u_h, n - p)
    } else {
        let alpha_v = apply_fitc_inv_vec(&v_mat, &l_b, &lambda_diag, y_vec);
        let q = y_vec.dot(&alpha_v);
        (alpha_v, q, 0.0, None, n)
    };

    let nlml = 0.5 * ((n_eff as f64) * TAU.ln() + quad + log_det_lam + log_det_b + log_det_reml);
    if !nlml.is_finite() {
        return None;
    }

    if need_any_grad {
        // T = L_B^{-1} (V * Lambda^{-1})  in R^{M x N}, so Sigma^{-1} = Lambda^{-1} - T^T T
        let mut v_lam_inv = v_mat.clone();
        for j in 0..n {
            let inv_lam = 1.0 / lambda_diag[j];
            for r in 0..m {
                v_lam_inv[(r, j)] *= inv_lam;
            }
        }
        let t_mat = chol_forward_mat(&l_b, &v_lam_inv);

        // Diagonal of W = P - alpha * alpha^T in O(N M)
        let mut w_diag = vec![0.0_f64; n];
        for j in 0..n {
            let t_col = t_mat.column(j);
            let t_sq: f64 = t_col.iter().map(|&v| v * v).sum();
            let uh_sq: f64 = u_h_opt
                .as_ref()
                .map_or(0.0, |uh| uh.row(j).iter().map(|&v| v * v).sum());
            w_diag[j] = 1.0 / lambda_diag[j] - t_sq - uh_sq - alpha[j] * alpha[j];
        }

        if let Some(gn) = grad_noise {
            let tr_diag: f64 = w_diag.iter().sum();
            *gn = 0.5 * noise_var * tr_diag;
        }

        if let Some(gk) = grad_kernel {
            // G = K_uu^{-1} K_uf = L_u^{-T} V  in R^{M x N}
            let g_mat = l_u.tr_solve_lower_triangular(&v_mat)?;

            // A = G * (W - diag(w_diag * diag_active)) in R^{M x N}, computed in O(N M^2):
            //   G * W = G * Lambda^{-1} - (G * T^T) * T - (G * U_H) * U_H^T - (G * alpha) * alpha^T
            let mut a_mat = g_mat.clone();
            for j in 0..n {
                let eff_diag = 1.0 / lambda_diag[j]
                    - if diag_active[j] { w_diag[j] } else { 0.0 };
                for r in 0..m {
                    a_mat[(r, j)] *= eff_diag;
                }
            }
            let gt_t = &g_mat * t_mat.transpose();
            a_mat -= gt_t * &t_mat;
            if let Some(ref u_h) = u_h_opt {
                let g_uh = &g_mat * u_h;
                a_mat -= g_uh * u_h.transpose();
            }
            let g_alpha = &g_mat * &alpha;
            for j in 0..n {
                let aj = alpha[j];
                for r in 0..m {
                    a_mat[(r, j)] -= g_alpha[r] * aj;
                }
            }

            // C = A * G^T in R^{M x M}
            let c_mat = &a_mat * g_mat.transpose();

            for slot in gk.iter_mut().take(n_k) {
                *slot = 0.0;
            }
            let mut g_buf = vec![0.0_f64; n_k];

            // 1. Diagonal kernel derivative contribution: sum_j (diag_active[j] ? w_diag[j] : 0) * dk_jj
            for (j, pt) in coords.iter().enumerate() {
                if diag_active[j] {
                    let _ = kernel.eval_with_hyper_grad(pt, pt, &mut g_buf);
                    let wj = w_diag[j];
                    for idx in 0..n_k {
                        gk[idx] += wj * g_buf[idx];
                    }
                }
            }
            // 2. Cross-covariance contribution: 2 * tr(A * dK_fu) = 2 * sum_{a,j} A[a,j] * dK_uf[a,j]
            for (j, xj) in coords.iter().enumerate() {
                for (a, ua) in inducing.iter().enumerate() {
                    let _ = kernel.eval_with_hyper_grad(ua, xj, &mut g_buf);
                    let w = 2.0 * a_mat[(a, j)];
                    for idx in 0..n_k {
                        gk[idx] += w * g_buf[idx];
                    }
                }
            }
            // 3. Inducing covariance contribution: -tr(C * dK_uu)
            for (a, ua) in inducing.iter().enumerate() {
                let _ = kernel.eval_with_hyper_grad(ua, ua, &mut g_buf);
                let caa = c_mat[(a, a)];
                for idx in 0..n_k {
                    gk[idx] -= caa * g_buf[idx];
                }
                for (b, ub) in inducing.iter().enumerate().skip(a + 1) {
                    let _ = kernel.eval_with_hyper_grad(ua, ub, &mut g_buf);
                    let cab = c_mat[(a, b)] + c_mat[(b, a)];
                    for idx in 0..n_k {
                        gk[idx] -= cab * g_buf[idx];
                    }
                }
            }
            for slot in gk.iter_mut().take(n_k) {
                *slot *= 0.5;
            }
        }
    }

    Some(nlml)
}

fn apply_fitc_inv_vec(
    v_mat: &DMatrix<f64>,
    l_b: &DMatrix<f64>,
    lambda_diag: &[f64],
    rhs: &DVector<f64>,
) -> DVector<f64> {
    let n = lambda_diag.len();
    let mut scaled = DVector::zeros(n);
    for i in 0..n {
        scaled[i] = rhs[i] / lambda_diag[i];
    }
    let vr = v_mat * &scaled;
    let b_inv_vr = chol_solve_vec(l_b, &vr);
    let corr = v_mat.transpose() * b_inv_vr;
    let mut out = DVector::zeros(n);
    for i in 0..n {
        out[i] = (rhs[i] - corr[i]) / lambda_diag[i];
    }
    out
}

fn apply_fitc_inv_mat(
    v_mat: &DMatrix<f64>,
    l_b: &DMatrix<f64>,
    lambda_diag: &[f64],
    rhs: &DMatrix<f64>,
) -> DMatrix<f64> {
    let n = lambda_diag.len();
    let p = rhs.ncols();
    let mut scaled = rhs.clone();
    for i in 0..n {
        let inv = 1.0 / lambda_diag[i];
        for c in 0..p {
            scaled[(i, c)] *= inv;
        }
    }
    let vr = v_mat * &scaled;
    let b_inv_vr = chol_solve_mat(l_b, &vr);
    let corr = v_mat.transpose() * b_inv_vr;
    let mut out = rhs.clone();
    for i in 0..n {
        let inv = 1.0 / lambda_diag[i];
        for c in 0..p {
            out[(i, c)] = (out[(i, c)] - corr[(i, c)]) * inv;
        }
    }
    out
}

#[expect(clippy::too_many_arguments, reason = "internal Exact GP state builder")]
fn build_fitted_exact<X: GpPoint<D>, const D: usize>(
    kernel: GpKernel<D>,
    mean: GpMean,
    noise_variance: f64,
    jitter: f64,
    z_crit: f64,
    x_train: Vec<[f64; D]>,
    y: &[f64],
    extra_var: Vec<f64>,
    drift_mat: Option<&DMatrix<f64>>,
) -> Result<FittedGp<X, D>> {
    let n = x_train.len();
    let mut ky = DMatrix::zeros(n, n);
    for i in 0..n {
        ky[(i, i)] =
            kernel.eval(&x_train[i], &x_train[i]) + noise_variance + extra_var[i] + jitter;
        for j in (i + 1)..n {
            let kij = kernel.eval(&x_train[i], &x_train[j]);
            ky[(i, j)] = kij;
            ky[(j, i)] = kij;
        }
    }
    if ky.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }
    let l_ky = Cholesky::new(ky)
        .ok_or(FitError::SingularCovariance)?
        .unpack();
    if l_ky.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }

    let mut log_det_ky = 0.0_f64;
    for i in 0..n {
        log_det_ky += l_ky[(i, i)].ln();
    }
    log_det_ky *= 2.0;

    let y_vec = DVector::from_column_slice(y);
    let (mean_coeffs, alpha, log_det_reml, drift_state, n_eff) = if let Some(h_mat) = drift_mat {
        let p = h_mat.ncols();
        let ky_inv_h = chol_solve_mat(&l_ky, h_mat);
        let mut a_mat = h_mat.transpose() * &ky_inv_h;
        for d in 0..p {
            a_mat[(d, d)] += 1e-12;
        }
        let l_a = Cholesky::new(a_mat)
            .ok_or(FitError::SingularCovariance)?
            .unpack();
        let mut ld_a = 0.0_f64;
        for d in 0..p {
            ld_a += l_a[(d, d)].ln();
        }
        ld_a *= 2.0;
        let beta = chol_solve_vec(&l_a, &(ky_inv_h.transpose() * &y_vec));
        let r_vec = &y_vec - h_mat * &beta;
        let alpha_v = chol_solve_vec(&l_ky, &r_vec);
        (
            beta.as_slice().to_vec(),
            alpha_v,
            ld_a,
            Some(ExactDriftState {
                ky_inv_h,
                chol_ht_ky_inv_h: l_a,
            }),
            n - p,
        )
    } else {
        let alpha_v = chol_solve_vec(&l_ky, &y_vec);
        (Vec::new(), alpha_v, 0.0, None, n)
    };

    let quad = y_vec.dot(&alpha);
    let lml = -0.5 * ((n_eff as f64) * TAU.ln() + quad + log_det_ky + log_det_reml);
    if !lml.is_finite()
        || alpha.iter().any(|v| !v.is_finite())
        || mean_coeffs.iter().any(|v| !v.is_finite())
    {
        return Err(FitError::NonFiniteEvaluation);
    }

    Ok(FittedGp {
        kernel,
        mean,
        noise_variance,
        jitter,
        mean_coeffs,
        log_marginal_likelihood: lml,
        z_crit,
        x_train,
        y_train: y.to_vec(),
        extra_var,
        backend: GpPosteriorBackend::Exact {
            chol_ky: l_ky,
            alpha,
            drift_state,
        },
        _marker: PhantomData,
    })
}

#[expect(clippy::too_many_arguments, reason = "internal FITC GP state builder")]
fn build_fitted_fitc<X: GpPoint<D>, const D: usize>(
    kernel: GpKernel<D>,
    mean: GpMean,
    noise_variance: f64,
    jitter: f64,
    z_crit: f64,
    x_train: Vec<[f64; D]>,
    y: &[f64],
    extra_var: Vec<f64>,
    drift_mat: Option<&DMatrix<f64>>,
    inducing: Vec<[f64; D]>,
) -> Result<FittedGp<X, D>> {
    let n = x_train.len();
    let m = inducing.len();

    let mut kuu = DMatrix::zeros(m, m);
    let mut tr_kuu = 0.0_f64;
    for i in 0..m {
        let kii = kernel.eval(&inducing[i], &inducing[i]);
        kuu[(i, i)] = kii;
        tr_kuu += kii;
        for j in (i + 1)..m {
            let kij = kernel.eval(&inducing[i], &inducing[j]);
            kuu[(i, j)] = kij;
            kuu[(j, i)] = kij;
        }
    }
    let u_jit = jitter.max(1e-10 * (tr_kuu / (m as f64)).max(1.0));
    for i in 0..m {
        kuu[(i, i)] += u_jit;
    }
    if kuu.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }
    let l_u = Cholesky::new(kuu)
        .ok_or(FitError::SingularCovariance)?
        .unpack();
    if l_u.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }

    let mut kuf = DMatrix::zeros(m, n);
    for j in 0..n {
        for i in 0..m {
            kuf[(i, j)] = kernel.eval(&inducing[i], &x_train[j]);
        }
    }
    if kuf.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }
    let v_mat = l_u
        .solve_lower_triangular(&kuf)
        .ok_or(FitError::SingularCovariance)?;

    let mut lambda_diag = Vec::with_capacity(n);
    let mut log_det_lam = 0.0_f64;
    for j in 0..n {
        let k_jj = kernel.eval(&x_train[j], &x_train[j]);
        let q_jj: f64 = (0..m).map(|r| v_mat[(r, j)] * v_mat[(r, j)]).sum();
        let lam_j = (k_jj - q_jj).max(0.0) + noise_variance + extra_var[j] + jitter;
        log_det_lam += lam_j.ln();
        lambda_diag.push(lam_j);
    }

    let mut v_tilde = v_mat.clone();
    for j in 0..n {
        let inv_sqrt = 1.0 / lambda_diag[j].sqrt();
        for r in 0..m {
            v_tilde[(r, j)] *= inv_sqrt;
        }
    }
    let mut b_mat = &v_tilde * v_tilde.transpose();
    for r in 0..m {
        b_mat[(r, r)] += 1.0;
    }
    if b_mat.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }
    let l_b = Cholesky::new(b_mat)
        .ok_or(FitError::SingularCovariance)?
        .unpack();
    if l_b.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }

    let mut log_det_b = 0.0_f64;
    for r in 0..m {
        log_det_b += l_b[(r, r)].ln();
    }
    log_det_b *= 2.0;

    let y_vec = DVector::from_column_slice(y);
    let (mean_coeffs, alpha, log_det_reml, drift_state, n_eff) = if let Some(h_mat) = drift_mat {
        let p = h_mat.ncols();
        let sig_inv_h = apply_fitc_inv_mat(&v_mat, &l_b, &lambda_diag, h_mat);
        let mut a_mat = h_mat.transpose() * &sig_inv_h;
        for d in 0..p {
            a_mat[(d, d)] += 1e-12;
        }
        let l_a = Cholesky::new(a_mat)
            .ok_or(FitError::SingularCovariance)?
            .unpack();
        let mut ld_a = 0.0_f64;
        for d in 0..p {
            ld_a += l_a[(d, d)].ln();
        }
        ld_a *= 2.0;
        let beta = chol_solve_vec(&l_a, &(sig_inv_h.transpose() * &y_vec));
        let r_vec = &y_vec - h_mat * &beta;
        let sig_inv_r = apply_fitc_inv_vec(&v_mat, &l_b, &lambda_diag, &r_vec);
        let v_sig_inv_h = &v_mat * &sig_inv_h;
        (
            beta.as_slice().to_vec(),
            sig_inv_r,
            ld_a,
            Some(FitcDriftState {
                sig_inv_h,
                v_sig_inv_h,
                chol_ht_sig_inv_h: l_a,
            }),
            n - p,
        )
    } else {
        let sig_inv_y = apply_fitc_inv_vec(&v_mat, &l_b, &lambda_diag, &y_vec);
        (Vec::new(), sig_inv_y, 0.0, None, n)
    };

    // gamma_u = K_uu^{-1} K_uf alpha = L_u^{-T} (V alpha)
    let v_alpha = &v_mat * &alpha;
    let gamma_u = l_u
        .tr_solve_lower_triangular(&v_alpha)
        .ok_or(FitError::SingularCovariance)?;

    let quad = y_vec.dot(&alpha);
    let lml =
        -0.5 * ((n_eff as f64) * TAU.ln() + quad + log_det_lam + log_det_b + log_det_reml);
    if !lml.is_finite()
        || gamma_u.iter().any(|v| !v.is_finite())
        || mean_coeffs.iter().any(|v| !v.is_finite())
    {
        return Err(FitError::NonFiniteEvaluation);
    }

    Ok(FittedGp {
        kernel,
        mean,
        noise_variance,
        jitter,
        mean_coeffs,
        log_marginal_likelihood: lml,
        z_crit,
        x_train,
        y_train: y.to_vec(),
        extra_var,
        backend: GpPosteriorBackend::Fitc {
            inducing,
            chol_kuu: l_u,
            chol_b: l_b,
            gamma_u,
            lambda_diag,
            v_mat,
            drift_state,
        },
        _marker: PhantomData,
    })
}

/// Deterministic farthest-point (Gonzalez $k$-center) selection of `m` well-spread inducing points.
fn select_farthest_inducing<const D: usize>(coords: &[[f64; D]], m: usize) -> Vec<[f64; D]> {
    let n = coords.len();
    if m >= n {
        return coords.to_vec();
    }
    // Start from the point closest to the dataset centroid
    let mut centroid = [0.0_f64; D];
    for pt in coords {
        for (c, &v) in centroid.iter_mut().zip(pt.iter()) {
            *c += v;
        }
    }
    for c in &mut centroid {
        *c /= n as f64;
    }
    let mut first = 0_usize;
    let mut best_c = f64::INFINITY;
    for (i, pt) in coords.iter().enumerate() {
        let d2 = sq_dist(pt, &centroid);
        if d2 < best_c {
            best_c = d2;
            first = i;
        }
    }

    let mut chosen = Vec::with_capacity(m);
    chosen.push(coords[first]);
    let mut min_d2: Vec<f64> = coords.iter().map(|pt| sq_dist(pt, &coords[first])).collect();

    for _ in 1..m {
        let mut far_idx = 0_usize;
        let mut max_dist = -1.0_f64;
        for (i, &d2) in min_d2.iter().enumerate() {
            if d2 > max_dist {
                max_dist = d2;
                far_idx = i;
            }
        }
        let next_pt = coords[far_idx];
        chosen.push(next_pt);
        for (d2_cur, pt) in min_d2.iter_mut().zip(coords.iter()) {
            let d2 = sq_dist(pt, &next_pt);
            if d2 < *d2_cur {
                *d2_cur = d2;
            }
        }
    }
    chosen
}

fn average_coord_span<const D: usize>(coords: &[[f64; D]]) -> f64 {
    if coords.is_empty() {
        return 1.0;
    }
    let mut sum_span = 0.0_f64;
    for d in 0..D {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for pt in coords {
            lo = lo.min(pt[d]);
            hi = hi.max(pt[d]);
        }
        sum_span += (hi - lo).max(0.0);
    }
    sum_span / (D as f64)
}

/// Self-contained projected L-BFGS minimizer over `[LOG_HYPER_MIN, LOG_HYPER_MAX]^p`.
///
/// `eval(x, Some(g))` evaluates both objective and gradient; `eval(x, None)` evaluates
/// objective only during backtracking steps so rejected line-search trials skip expensive
/// gradient computation ($K_y^{-1}$ / finite differences).
fn minimize_box_lbfgs<F>(x0: &[f64], max_iter: usize, eval: &mut F) -> Option<(Vec<f64>, f64)>
where
    F: FnMut(&[f64], Option<&mut [f64]>) -> Option<f64>,
{
    let p = x0.len();
    if p == 0 {
        return Some((Vec::new(), 0.0));
    }
    let mut x: Vec<f64> = x0
        .iter()
        .map(|&v| v.clamp(LOG_HYPER_MIN, LOG_HYPER_MAX))
        .collect();
    let mut g = vec![0.0_f64; p];
    let mut f = eval(&x, Some(&mut g))?;
    if !f.is_finite() || g.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let hist_cap = 8_usize;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(hist_cap);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(hist_cap);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(hist_cap);

    let mut x_try = vec![0.0_f64; p];
    let mut g_try = vec![0.0_f64; p];

    for _iter in 0..max_iter {
        // Projected gradient norm check
        let mut pg_inf = 0.0_f64;
        for (&xi, &gi) in x.iter().zip(g.iter()) {
            let pg = if (xi <= LOG_HYPER_MIN + 1e-12 && gi > 0.0)
                || (xi >= LOG_HYPER_MAX - 1e-12 && gi < 0.0)
            {
                0.0
            } else {
                gi.abs()
            };
            pg_inf = pg_inf.max(pg);
        }
        if pg_inf <= 1e-6 {
            break;
        }

        // L-BFGS two-loop recursion
        let mut q = g.clone();
        let m = s_hist.len();
        let mut alphas = vec![0.0_f64; m];
        for i in (0..m).rev() {
            let dot: f64 = s_hist[i].iter().zip(q.iter()).map(|(&si, &qi)| si * qi).sum();
            let a = rho_hist[i] * dot;
            alphas[i] = a;
            for (qj, &yj) in q.iter_mut().zip(y_hist[i].iter()) {
                *qj += (-a) * yj;
            }
        }
        if m > 0 {
            let last = m - 1;
            let sy: f64 = s_hist[last]
                .iter()
                .zip(y_hist[last].iter())
                .map(|(&si, &yi)| si * yi)
                .sum();
            let yy: f64 = y_hist[last].iter().map(|&yi| yi * yi).sum();
            let gamma = if yy > 1e-30 { (sy / yy).clamp(1e-4, 1e4) } else { 1.0 };
            for qj in &mut q {
                *qj *= gamma;
            }
        } else {
            let g_norm = g.iter().map(|&gi| gi * gi).sum::<f64>().sqrt().max(1.0);
            for qj in &mut q {
                *qj /= g_norm;
            }
        }
        for i in 0..m {
            let dot: f64 = y_hist[i].iter().zip(q.iter()).map(|(&yi, &qi)| yi * qi).sum();
            let beta = rho_hist[i] * dot;
            let diff = alphas[i] - beta;
            for (qj, &sj) in q.iter_mut().zip(s_hist[i].iter()) {
                *qj += diff * sj;
            }
        }

        let mut dir: Vec<f64> = q.iter().map(|&qj| -qj).collect();
        // Zero out components pushing outside active box bounds
        for ((di, &xi), &gi) in dir.iter_mut().zip(x.iter()).zip(g.iter()) {
            if (xi <= LOG_HYPER_MIN + 1e-12 && *di < 0.0)
                || (xi >= LOG_HYPER_MAX - 1e-12 && *di > 0.0)
            {
                *di = 0.0;
            } else if *di * gi > 0.0 {
                *di = -gi;
            }
        }
        let mut dg: f64 = dir.iter().zip(g.iter()).map(|(&di, &gi)| di * gi).sum();
        if dg >= -1e-20 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let g_norm = g.iter().map(|&gi| gi * gi).sum::<f64>().sqrt().max(1.0);
            for ((di, &xi), &gi) in dir.iter_mut().zip(x.iter()).zip(g.iter()) {
                let step = -gi / g_norm;
                *di = if (xi <= LOG_HYPER_MIN + 1e-12 && step < 0.0)
                    || (xi >= LOG_HYPER_MAX - 1e-12 && step > 0.0)
                {
                    0.0
                } else {
                    step
                };
            }
            dg = dir.iter().zip(g.iter()).map(|(&di, &gi)| di * gi).sum();
            if dg >= -1e-20 {
                break;
            }
        }

        // Cap initial step length to 2.5 in log-space so line search doesn't jump 12 orders of magnitude
        let d_inf = dir.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
        let mut step = if d_inf > 2.5 { 2.5 / d_inf } else { 1.0 };
        let mut accepted = false;
        let mut f_new = f;

        for bt in 0..20 {
            for ((xt, &xi), &di) in x_try.iter_mut().zip(x.iter()).zip(dir.iter()) {
                *xt = (step * di + xi).clamp(LOG_HYPER_MIN, LOG_HYPER_MAX);
            }
            if bt == 0 {
                if let Some(ft) = eval(&x_try, Some(&mut g_try))
                    && ft.is_finite()
                    && g_try.iter().all(|v| v.is_finite())
                    && ft <= (1e-4 * step) * dg + f
                {
                    f_new = ft;
                    accepted = true;
                    break;
                }
            } else if let Some(ft) = eval(&x_try, None)
                && ft.is_finite()
                && ft <= (1e-4 * step) * dg + f
                && let Some(fg) = eval(&x_try, Some(&mut g_try))
                && fg.is_finite()
                && g_try.iter().all(|v| v.is_finite())
            {
                f_new = fg;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }

        let s_vec: Vec<f64> = x_try.iter().zip(x.iter()).map(|(&xn, &xo)| xn - xo).collect();
        let y_vec: Vec<f64> = g_try.iter().zip(g.iter()).map(|(&gn, &go)| gn - go).collect();
        let sy: f64 = s_vec.iter().zip(y_vec.iter()).map(|(&si, &yi)| si * yi).sum();
        let s_max = s_vec.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
        let f_prev = f;

        x.copy_from_slice(&x_try);
        g.copy_from_slice(&g_try);
        f = f_new;

        if sy > 1e-14 {
            if s_hist.len() == hist_cap {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        if s_max <= 1e-8 || (f_prev - f).abs() <= 1e-10 * f_prev.abs().max(1.0) {
            break;
        }
    }

    Some((x, f))
}

/// Acklam's rational inverse normal CDF for two-sided confidence level $c \in (0, 1)$ ($p = (1 + c)/2$).
fn normal_two_sided_quantile(confidence_level: f64) -> f64 {
    let p = 0.5 * (1.0 + confidence_level.clamp(1e-12, 1.0 - 1e-12));
    // Beasley-Springer-Moro / Acklam rational approximation (< 1.15e-9 max error)
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];

    if p <= 0.97575 {
        let q = p - 0.5;
        let r = q * q;
        let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5])
            * q;
        let den = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0;
        num / den
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        -num / den
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn next_standard_normal(&mut self) -> f64 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        GaussianProcess, GpApproximation, GpKernel, GpMean, build_drift_matrix,
        eval_exact_nlml_and_grad,
    };

    #[test]
    fn exact_nlml_analytical_gradients_match_finite_differences_for_all_kernels_and_means() {
        let coords: Vec<[f64; 2]> = (0..12)
            .map(|i| {
                let t = i as f64;
                [(t * 0.37).sin() * 1.4 + t * 0.12, (t * 0.51).cos()]
            })
            .collect();
        let y: Vec<f64> = coords
            .iter()
            .map(|&[x0, x1]| 0.4f64 * x0 + (-0.3 * x1).exp() + (1.7 * x0).sin())
            .collect();
        let extra_var: Vec<f64> = (0..12).map(|i| (i as f64) * 0.002 + 0.005).collect();

        let kernels: Vec<GpKernel<2>> = vec![
            GpKernel::rbf(1.3, 0.8),
            GpKernel::ard_rbf(1.1, [0.7, 1.4]),
            GpKernel::matern12(0.9, 1.1),
            GpKernel::matern32(1.4, 0.75),
            GpKernel::matern52(1.2, 0.9),
            GpKernel::ard_matern52(1.5, [0.6, 1.3]),
            GpKernel::rational_quadratic(1.1, 0.85, 1.7),
            GpKernel::periodic(0.8, 0.9, 1.6),
            GpKernel::linear(0.5, 0.7, [0.2, -0.1]),
            GpKernel::rbf(1.1, 0.9) * GpKernel::periodic(0.8, 1.1, 1.5)
                + GpKernel::matern32(0.4, 0.5),
        ];

        for base_k in kernels {
            let n_k = base_k.num_hyperparams();
            let mut eta = Vec::new();
            base_k.write_log_hyperparams(&mut eta);
            let noise_var = 0.04_f64;

            for mean in [GpMean::Zero, GpMean::Constant, GpMean::LinearTrend] {
                let drift = build_drift_matrix(&coords, mean);
                let mut gk = vec![0.0_f64; n_k];
                let mut gn = 0.0_f64;
                let _f0 = eval_exact_nlml_and_grad(
                    &base_k,
                    &coords,
                    &y,
                    &extra_var,
                    noise_var,
                    1e-10,
                    drift.as_ref(),
                    Some(&mut gk),
                    Some(&mut gn),
                )
                .unwrap();

                let h = 1e-6_f64;
                for j in 0..n_k {
                    let mut ep = eta.clone();
                    let mut em = eta.clone();
                    ep[j] += h;
                    em[j] -= h;
                    let mut kp = base_k.clone();
                    let mut km = base_k.clone();
                    kp.set_log_hyperparams(&ep);
                    km.set_log_hyperparams(&em);
                    let fp = eval_exact_nlml_and_grad(
                        &kp,
                        &coords,
                        &y,
                        &extra_var,
                        noise_var,
                        1e-10,
                        drift.as_ref(),
                        None,
                        None,
                    )
                    .unwrap();
                    let fm = eval_exact_nlml_and_grad(
                        &km,
                        &coords,
                        &y,
                        &extra_var,
                        noise_var,
                        1e-10,
                        drift.as_ref(),
                        None,
                        None,
                    )
                    .unwrap();
                    let fd = (fp - fm) / (2.0 * h);
                    assert!(
                        (gk[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                        "NLML hyper-grad mismatch for {mean:?} param {j}: ad={}, fd={fd}",
                        gk[j]
                    );
                }

                // Noise log-variance derivative check
                let np = (noise_var.ln() + h).exp();
                let nm = (noise_var.ln() - h).exp();
                let fp = eval_exact_nlml_and_grad(
                    &base_k,
                    &coords,
                    &y,
                    &extra_var,
                    np,
                    1e-10,
                    drift.as_ref(),
                    None,
                    None,
                )
                .unwrap();
                let fm = eval_exact_nlml_and_grad(
                    &base_k,
                    &coords,
                    &y,
                    &extra_var,
                    nm,
                    1e-10,
                    drift.as_ref(),
                    None,
                    None,
                )
                .unwrap();
                let fd_n = (fp - fm) / (2.0 * h);
                assert!(
                    (gn - fd_n).abs() <= 1e-5 * fd_n.abs().max(1.0),
                    "NLML noise-grad mismatch for {mean:?}: ad={gn}, fd={fd_n}"
                );
            }
        }
    }

    #[test]
    fn fitc_nlml_analytical_gradients_match_finite_differences_for_all_kernels_and_means() {
        use super::eval_fitc_nlml_and_grad;
        let coords: Vec<[f64; 2]> = (0..18)
            .map(|i| {
                let t = (i as f64) * 0.23;
                [t, (t * 1.3).sin()]
            })
            .collect();
        let inducing: Vec<[f64; 2]> = (0..6).map(|i| coords[i * 3]).collect();
        let y: Vec<f64> = coords
            .iter()
            .map(|&[a, b]| (1.4 * a).cos() + 0.5 * b + 0.2 * a)
            .collect();
        let y_vec = nalgebra::DVector::from_column_slice(&y);
        let extra = vec![0.02; coords.len()];
        let noise_var = 0.15_f64;
        let jitter = 1e-8_f64;

        let kernels = vec![
            GpKernel::rbf(1.3, 0.9),
            GpKernel::matern52(1.1, 0.7),
            GpKernel::ard_rbf(1.2, [0.8, 1.4]),
            GpKernel::ard_matern52(0.9, [1.1, 0.6]),
        ];
        for kernel in kernels {
            let n_k = kernel.num_hyperparams();
            let mut eta = Vec::with_capacity(n_k);
            kernel.write_log_hyperparams(&mut eta);
            for mean in [GpMean::Zero, GpMean::Constant, GpMean::LinearTrend] {
                let drift = build_drift_matrix(&coords, mean);
                let mut gk = vec![0.0_f64; n_k];
                let mut gn = 0.0_f64;
                let _f0 = eval_fitc_nlml_and_grad(
                    &kernel,
                    &coords,
                    &y_vec,
                    &extra,
                    noise_var,
                    jitter,
                    drift.as_ref(),
                    &inducing,
                    Some(&mut gk),
                    Some(&mut gn),
                )
                .unwrap();

                let h = 1e-6_f64;
                for j in 0..n_k {
                    let mut ep = eta.clone();
                    ep[j] += h;
                    let mut kp = kernel.clone();
                    kp.set_log_hyperparams(&ep);
                    let fp = eval_fitc_nlml_and_grad(
                        &kp,
                        &coords,
                        &y_vec,
                        &extra,
                        noise_var,
                        jitter,
                        drift.as_ref(),
                        &inducing,
                        None,
                        None,
                    )
                    .unwrap();

                    let mut em = eta.clone();
                    em[j] -= h;
                    let mut km = kernel.clone();
                    km.set_log_hyperparams(&em);
                    let fm = eval_fitc_nlml_and_grad(
                        &km,
                        &coords,
                        &y_vec,
                        &extra,
                        noise_var,
                        jitter,
                        drift.as_ref(),
                        &inducing,
                        None,
                        None,
                    )
                    .unwrap();

                    let fd = (fp - fm) / (2.0 * h);
                    assert!(
                        (gk[j] - fd).abs() <= 1e-4 * fd.abs().max(1.0),
                        "FITC kernel-grad mismatch for {mean:?} idx={j}: ad={}, fd={fd}",
                        gk[j]
                    );
                }

                let fp = eval_fitc_nlml_and_grad(
                    &kernel,
                    &coords,
                    &y_vec,
                    &extra,
                    (noise_var.ln() + h).exp(),
                    jitter,
                    drift.as_ref(),
                    &inducing,
                    None,
                    None,
                )
                .unwrap();
                let fm = eval_fitc_nlml_and_grad(
                    &kernel,
                    &coords,
                    &y_vec,
                    &extra,
                    (noise_var.ln() - h).exp(),
                    jitter,
                    drift.as_ref(),
                    &inducing,
                    None,
                    None,
                )
                .unwrap();
                let fd_n = (fp - fm) / (2.0 * h);
                assert!(
                    (gn - fd_n).abs() <= 1e-4 * fd_n.abs().max(1.0),
                    "FITC noise-grad mismatch for {mean:?}: ad={gn}, fd={fd_n}"
                );
            }
        }
    }

    #[test]
    fn gp_fit_with_extreme_unoptimized_variance_returns_error_not_nan() {
        let gp = GaussianProcess::<1>::new(GpKernel::linear(1e308, 1e308, [0.0]))
            .with_optimize_hyperparams(false)
            .with_noise(1e308, false);
        let res = gp.fit(&[1.0_f64, 2.0, 3.0], &[1.0, 2.0, 3.0]);
        assert!(res.is_err());
    }

    #[test]
    fn gp_analytic_loo_cv_rejects_overflowing_residuals_instead_of_returning_non_finite_report() {
        let fitted_exact = GaussianProcess::<1>::new(GpKernel::rbf(1000.0, 1.0))
            .with_mean(GpMean::Zero)
            .with_optimize_hyperparams(false)
            .with_noise(1000.0, false)
            .fit(&[0.0_f64, 1.0, 2.0], &[1e155, -1e155, 1e155])
            .expect("Exact GP fit succeeds with finite NLML when variance scales down alpha");
        let fitted_fitc = GaussianProcess::<1>::new(GpKernel::rbf(1000.0, 1.0))
            .with_mean(GpMean::Zero)
            .with_approximation(GpApproximation::Fitc { n_inducing: 2 })
            .with_optimize_hyperparams(false)
            .with_noise(1000.0, false)
            .fit(&[0.0_f64, 1.0, 2.0], &[1e155, -1e155, 1e155])
            .expect("FITC GP fit succeeds with finite NLML when variance scales down alpha");
        for gp in [&fitted_exact, &fitted_fitc] {
            assert!(matches!(
                gp.analytic_loo_cv(),
                Err(crate::FitError::NonFiniteEvaluation)
            ));
        }
    }

    #[test]
    fn gp_noise_only_optimization_does_not_panic_for_exact_or_fitc() {
        let x = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = [0.1, 0.9, 1.8, 2.1, 1.4];
        // Kernel with >1 hyperparameters (3 params: variance, lengthscale, alpha) while
        // optimize_kernel = false and optimize_noise = true -> grad.len() == 1 < n_k.
        let kernel = GpKernel::rational_quadratic(1.0, 1.5, 2.0);
        let exact = GaussianProcess::<1>::new(kernel.clone())
            .with_optimize_hyperparams(false)
            .with_noise(0.5, true)
            .fit(&x, &y)
            .expect("Exact noise-only optimization must not panic");
        assert!(exact.noise_variance.is_finite() && exact.noise_variance > 0.0);

        let fitc = GaussianProcess::<1>::new(kernel)
            .with_approximation(GpApproximation::Fitc { n_inducing: 3 })
            .with_optimize_hyperparams(false)
            .with_noise(0.5, true)
            .fit(&x, &y)
            .expect("FITC noise-only optimization must not panic");
        assert!(fitc.noise_variance.is_finite() && fitc.noise_variance > 0.0);
    }
}
