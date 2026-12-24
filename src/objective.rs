//! Weighting schemes (including a dedicated unweighted OLS fast path) and
//! robust M-estimator loss functions.

use nalgebra::DMatrix;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::error::{FitError, Result};

/// Statistical objective minimized by a [`Solver`](crate::solver::Solver).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum Objective {
    /// Weighted or unweighted least squares with optional robust [`Loss`].
    #[default]
    LeastSquares,
    /// Exact Poisson maximum-likelihood Cash deviance ($C$-statistic):
    /// $C(\theta) = 2\sum_i \left[f_i - y_i - y_i \ln(f_i / y_i)\right]$.
    PoissonCash,
    /// Heavy-tailed Student-$t$ maximum-likelihood deviance with degrees of freedom $\nu > 0$:
    /// $D(\theta) = (\nu + 1) \sum_i \ln\!\left(1 + r_i^2 / \nu\right)$.
    StudentT {
        /// Student-$t$ degrees of freedom $\nu > 0$ (smaller $\nu$ = heavier tails).
        nu: f64,
    },
    /// Overdispersed Negative Binomial deviance with dispersion $\alpha > 0$
    /// ($\operatorname{Var}(y_i) = f_i + \alpha f_i^2$).
    NegativeBinomial {
        /// Overdispersion parameter $\alpha > 0$ ($\alpha \to 0$ recovers Poisson).
        alpha: f64,
    },
    /// Binomial log-likelihood deviance for proportions $y_i \in [0, 1]$ and
    /// model probabilities $f_i \in (0, 1)$ (supply trial counts $n_i$ via
    /// `Weights::Direct(trials)`, or leave unweighted for Bernoulli $n_i = 1$).
    Binomial,
    /// Poisson counts with Gaussian-uncertain background (`PG-stat`, Arnaud 1996):
    /// profiles out each bin's background $\hat{b}_i \ge 0$ analytically.
    PoissonGaussianBg {
        /// Measured background count estimate $b_i$ per bin.
        bg: Vec<f64>,
        /// Background standard deviation $\sigma_{b,i} > 0$ per bin.
        bg_sigma: Vec<f64>,
    },
    /// Joint source-plus-background Poisson profile likelihood (`W-stat` / Wachter–Cash):
    /// models source-region counts $y_i \sim \operatorname{Poisson}(f_i(\theta) + \alpha \beta_i)$
    /// and off-source background counts $B_i \sim \operatorname{Poisson}(\beta_i)$, profiling out
    /// each bin's nuisance background rate $\hat{\beta}_i \ge 0$ in closed form without
    /// Gaussian background approximation or negative net-count subtraction bias.
    ///
    /// Here $f_i(\theta) \ge 0$ is the predicted **net source counts** in the source exposure
    /// and $\alpha = \text{exposure\_ratio} = (t_{\text{src}} A_{\text{src}}) / (t_{\text{bg}} A_{\text{bg}}) > 0$
    /// scales background counts from the background spectrum into the source region.
    ///
    /// # References
    /// - Wachter, K., Leach, R., & Kellogg, E. (1979), *"Parameter estimation in X-ray
    ///   astronomy using maximum likelihood"*, *Astrophys. J.* 230, 274–287
    ///   (<https://doi.org/10.1086/157084>).
    /// - Cash, W. (1979), *"Parameter estimation in astronomy through application of the
    ///   likelihood ratio"*, *Astrophys. J.* 228, 939–947 (<https://doi.org/10.1086/156922>).
    /// - Barlow, R., & Beeston, C. (1993), *"Fitting using finite Monte Carlo samples"*,
    ///   *Comput. Phys. Commun.* 77(2), 219–228 (<https://doi.org/10.1016/0010-4655(93)90005-W>).
    PoissonWStat {
        /// Raw Poisson counts $B_i \ge 0$ measured in the background region/exposure per bin.
        bg_counts: Vec<f64>,
        /// Exposure and area ratio $\alpha = (t_{\text{src}} A_{\text{src}}) / (t_{\text{bg}} A_{\text{bg}}) > 0$.
        exposure_ratio: f64,
    },
    /// Tobit / left-censored Normal negative log-likelihood (scaled by 2) supporting
    /// upper-limit observations (`upper_limit[i] == true` means $Y_i \le y_i$).
    CensoredNormal {
        /// Per-point flag: `true` if `y[i]` is an upper limit, `false` if uncensored.
        upper_limit: Vec<bool>,
    },
}

impl Objective {
    /// Validate objective parameters against data length `n_points`.
    pub fn validate(&self, n_points: usize) -> Result<()> {
        match self {
            Self::LeastSquares | Self::PoissonCash | Self::Binomial => Ok(()),
            Self::StudentT { nu } => {
                if !nu.is_finite() || *nu <= 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Objective::StudentT requires finite nu > 0",
                    ));
                }
                Ok(())
            }
            Self::NegativeBinomial { alpha } => {
                if !alpha.is_finite() || *alpha <= 0.0 || !(1.0 / *alpha).is_finite() {
                    return Err(FitError::InvalidConfig(
                        "Objective::NegativeBinomial requires finite alpha > 0 with finite 1/alpha",
                    ));
                }
                Ok(())
            }
            Self::PoissonGaussianBg { bg, bg_sigma } => {
                if bg.len() != n_points {
                    return Err(FitError::LengthMismatch {
                        field: "bg",
                        expected: n_points,
                        got: bg.len(),
                    });
                }
                if bg_sigma.len() != n_points {
                    return Err(FitError::LengthMismatch {
                        field: "bg_sigma",
                        expected: n_points,
                        got: bg_sigma.len(),
                    });
                }
                if bg.iter().any(|v| !v.is_finite()) || bg_sigma.iter().any(|v| !v.is_finite()) {
                    return Err(FitError::NonFiniteInput("PoissonGaussianBg"));
                }
                if bg_sigma.iter().any(|&s| s <= 0.0) {
                    return Err(FitError::InvalidConfig(
                        "Objective::PoissonGaussianBg requires strictly positive bg_sigma",
                    ));
                }
                Ok(())
            }
            Self::PoissonWStat {
                bg_counts,
                exposure_ratio,
            } => {
                if bg_counts.len() != n_points {
                    return Err(FitError::LengthMismatch {
                        field: "bg_counts",
                        expected: n_points,
                        got: bg_counts.len(),
                    });
                }
                if !exposure_ratio.is_finite() || *exposure_ratio <= 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Objective::PoissonWStat requires finite exposure_ratio > 0",
                    ));
                }
                if bg_counts.iter().any(|v| !v.is_finite()) {
                    return Err(FitError::NonFiniteInput("PoissonWStat bg_counts"));
                }
                if bg_counts.iter().any(|&b| b < 0.0) {
                    return Err(FitError::InvalidConfig(
                        "Objective::PoissonWStat requires non-negative bg_counts",
                    ));
                }
                Ok(())
            }
            Self::CensoredNormal { upper_limit } => {
                if upper_limit.len() != n_points {
                    return Err(FitError::LengthMismatch {
                        field: "upper_limit",
                        expected: n_points,
                        got: upper_limit.len(),
                    });
                }
                Ok(())
            }
        }
    }

    /// Human-readable short name for error reporting and summary formatting.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::LeastSquares => "LeastSquares",
            Self::PoissonCash => "PoissonCash",
            Self::StudentT { .. } => "StudentT",
            Self::NegativeBinomial { .. } => "NegativeBinomial",
            Self::Binomial => "Binomial",
            Self::PoissonGaussianBg { .. } => "PoissonGaussianBg",
            Self::PoissonWStat { .. } => "PoissonWStat",
            Self::CensoredNormal { .. } => "CensoredNormal",
        }
    }
}

/// Resolved observation weighting: unweighted fast path, diagonal $\sqrt{w_i}$,
/// or lower Cholesky factor $L$ of a full observation covariance $\Sigma_y = L L^T$.
#[derive(Debug, Clone)]
pub(crate) enum ResolvedWeights {
    Unweighted,
    Diag(Vec<f64>),
    Cholesky(DMatrix<f64>),
}

/// Residual weighting mode for least-squares and likelihood objectives.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum Weights {
    /// Ordinary (unweighted) least squares: $w_i = 1$.
    /// Uses a dedicated fast path that skips weight multiplications and defaults
    /// `scale_covar = true` ($s^2 = \text{RSS}/\text{dof}$).
    #[default]
    Unweighted,
    /// Per-point standard deviations $\sigma_i > 0$ ($w_i = 1 / \sigma_i^2$).
    Sigma(Vec<f64>),
    /// Direct non-negative weights $w_i \ge 0$ ($\sqrt{w_i}$ applied to residuals; use `0.0` to mask points).
    Direct(Vec<f64>),
    /// Neyman Poisson weights: $w_i = 1 / \max(y_i, \text{floor})$.
    PoissonNeyman {
        /// Strictly positive variance floor preventing division by zero at low counts.
        floor: f64,
    },
    /// Full symmetric positive-definite observation covariance matrix $\Sigma_y$
    /// for Generalized Least Squares (GLS) via Cholesky whitening $L^{-1}(y - f)$.
    Covariance(DMatrix<f64>),
}

impl Weights {
    /// Resolve `sqrt(w_i)` values into a flat slice, or `None` for the
    /// unweighted OLS fast path.
    pub(crate) fn resolve_sqrt_weights(&self, y: &[f64]) -> Result<Option<Vec<f64>>> {
        match self {
            Self::Unweighted => Ok(None),
            Self::Sigma(sigmas) => {
                if sigmas.len() != y.len() {
                    return Err(FitError::LengthMismatch {
                        field: "sigma",
                        expected: y.len(),
                        got: sigmas.len(),
                    });
                }
                let mut out = Vec::with_capacity(y.len());
                for &s in sigmas {
                    if !s.is_finite() {
                        return Err(FitError::NonFiniteInput("sigma"));
                    }
                    if s <= 0.0 {
                        return Err(FitError::InvalidConfig(
                            "Weights::Sigma requires strictly positive sigmas (use Weights::Direct with 0.0 to mask points)",
                        ));
                    }
                    out.push(1.0 / s);
                }
                Ok(Some(out))
            }
            Self::Direct(ws) => {
                if ws.len() != y.len() {
                    return Err(FitError::LengthMismatch {
                        field: "weights",
                        expected: y.len(),
                        got: ws.len(),
                    });
                }
                let mut out = Vec::with_capacity(y.len());
                for &w in ws {
                    if !w.is_finite() {
                        return Err(FitError::NonFiniteInput("weights"));
                    }
                    if w < 0.0 {
                        return Err(FitError::InvalidConfig(
                            "Weights::Direct requires non-negative weights",
                        ));
                    }
                    out.push(w.sqrt());
                }
                Ok(Some(out))
            }
            Self::PoissonNeyman { floor } => {
                if !floor.is_finite() {
                    return Err(FitError::NonFiniteInput("poisson floor"));
                }
                if *floor <= 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Weights::PoissonNeyman floor must be strictly positive",
                    ));
                }
                Ok(Some(
                    y.iter().map(|&yi| 1.0 / yi.max(*floor).sqrt()).collect(),
                ))
            }
            Self::Covariance(_) => Err(FitError::InvalidConfig(
                "Weights::Covariance cannot be resolved as diagonal sqrt weights",
            )),
        }
    }

    /// Resolve weights into either unweighted, diagonal $\sqrt{w_i}$, or lower Cholesky
    /// whitening factor $L$ for [`Weights::Covariance`].
    pub(crate) fn resolve_whitening(&self, y: &[f64]) -> Result<ResolvedWeights> {
        match self {
            Self::Covariance(cov) => {
                let m = y.len();
                if cov.nrows() != m || cov.ncols() != m {
                    return Err(FitError::LengthMismatch {
                        field: "covariance",
                        expected: m,
                        got: cov.nrows().max(cov.ncols()),
                    });
                }
                if cov.iter().any(|v| !v.is_finite()) {
                    return Err(FitError::NonFiniteInput("covariance"));
                }
                let max_abs = cov.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
                for i in 0..m {
                    for j in (i + 1)..m {
                        if (cov[(i, j)] - cov[(j, i)]).abs() > 1e-6 * max_abs {
                            return Err(FitError::InvalidConfig(
                                "Weights::Covariance matrix must be symmetric",
                            ));
                        }
                    }
                }
                // Symmetrize floating-point rounding asymmetry without `cov + cov^T` overflow
                let sym = DMatrix::from_fn(m, m, |i, j| {
                    0.5_f64.mul_add(cov[(j, i)], 0.5 * cov[(i, j)])
                });
                let chol = sym.cholesky().ok_or(FitError::InvalidConfig(
                    "Weights::Covariance matrix must be symmetric positive definite",
                ))?;
                let l = chol.l();
                if l.iter().any(|v| !v.is_finite()) {
                    return Err(FitError::InvalidConfig(
                        "Weights::Covariance matrix must be symmetric positive definite",
                    ));
                }
                Ok(ResolvedWeights::Cholesky(l))
            }
            _ => Ok(self
                .resolve_sqrt_weights(y)?
                .map_or(ResolvedWeights::Unweighted, ResolvedWeights::Diag)),
        }
    }

    /// Default covariance scaling behavior: `true` for unweighted OLS, `false`
    /// when explicit statistical weights/sigmas are supplied.
    pub const fn default_scale_covar(&self) -> bool {
        matches!(self, Self::Unweighted)
    }
}

/// Robust M-estimator loss function applied to squared weighted residuals $s = r_i^2$.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum Loss {
    /// Standard quadratic loss $\rho(s) = s$.
    #[default]
    Linear,
    /// Smooth L1 approximation $\rho(s) = 2 c^2 (\sqrt{1 + s/c^2} - 1)$.
    SoftL1(f64),
    /// Huber loss: quadratic for $|r| \le c$, linear for $|r| > c$.
    Huber(f64),
    /// Heavy-tailed Lorentzian/Cauchy loss $\rho(s) = c^2 \ln(1 + s/c^2)$.
    Cauchy(f64),
    /// Redescending arctan loss $\rho(s) = c^2 \arctan(s/c^2)$.
    Arctan(f64),
}

impl Loss {
    /// Validate that any scale parameter `c` is finite and strictly positive.
    pub fn validate(self) -> Result<()> {
        let scale = match self {
            Self::Linear => return Ok(()),
            Self::SoftL1(c) | Self::Huber(c) | Self::Cauchy(c) | Self::Arctan(c) => c,
        };
        if !scale.is_finite() {
            return Err(FitError::NonFiniteInput("loss scale"));
        }
        if scale <= 0.0 {
            return Err(FitError::InvalidConfig(
                "robust Loss scale parameter must be strictly positive",
            ));
        }
        Ok(())
    }

    /// Evaluate `(rho(s), rho'(s))` for squared residual `s = r * r`.
    #[inline]
    pub fn eval_rho_and_deriv(self, s: f64) -> (f64, f64) {
        match self {
            Self::Linear => (s, 1.0),
            Self::SoftL1(c) => {
                let c2 = c * c;
                let t = (1.0 + s / c2).sqrt();
                // 2*c^2*(sqrt(1 + s/c^2) - 1) = 2*s / (sqrt(1 + s/c^2) + 1) avoids cancellation
                (2.0 * s / (t + 1.0), 1.0 / t)
            }
            Self::Huber(c) => {
                let c2 = c * c;
                if s <= c2 {
                    (s, 1.0)
                } else {
                    let r = s.sqrt();
                    (c2.mul_add(-1.0, 2.0 * c * r), c / r)
                }
            }
            Self::Cauchy(c) => {
                let c2 = c * c;
                let z = s / c2;
                (c2 * z.ln_1p(), 1.0 / (1.0 + z))
            }
            Self::Arctan(c) => {
                let c2 = c * c;
                let z = s / c2;
                (c2 * z.atan(), 1.0 / z.mul_add(z, 1.0))
            }
        }
    }

    /// Evaluate `(rho(s), rho'(s), rho''(s))` for squared residual `s = r * r`
    /// (used for Triggs Hessian and Huber–White sandwich covariance).
    #[inline]
    pub fn eval_rho_d1_d2(self, s: f64) -> (f64, f64, f64) {
        match self {
            Self::Linear => (s, 1.0, 0.0),
            Self::SoftL1(c) => {
                let c2 = c * c;
                let t = (1.0 + s / c2).sqrt();
                let d1 = 1.0 / t;
                let d2 = -0.5 / (c2 * t * t * t);
                (2.0 * s / (t + 1.0), d1, d2)
            }
            Self::Huber(c) => {
                let c2 = c * c;
                if s <= c2 {
                    (s, 1.0, 0.0)
                } else {
                    let r = s.sqrt();
                    (c2.mul_add(-1.0, 2.0 * c * r), c / r, -0.5 * c / (s * r))
                }
            }
            Self::Cauchy(c) => {
                let c2 = c * c;
                let z = s / c2;
                let inv = 1.0 / (1.0 + z);
                (c2 * z.ln_1p(), inv, -(inv * inv) / c2)
            }
            Self::Arctan(c) => {
                let c2 = c * c;
                let z = s / c2;
                let inv = 1.0 / z.mul_add(z, 1.0);
                (c2 * z.atan(), inv, -2.0 * z * inv * inv / c2)
            }
        }
    }

    /// Return `true` if this loss is standard quadratic least squares ([`Loss::Linear`]).
    #[inline]
    pub const fn is_linear(self) -> bool {
        matches!(self, Self::Linear)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covariance_weights_reject_near_max_singular_matrix_without_nan() {
        let singular_huge = DMatrix::from_row_slice(2, 2, &[1e308, 1e308, 1e308, 1e308]);
        assert!(matches!(
            Weights::Covariance(singular_huge).resolve_whitening(&[1.0, 2.0]),
            Err(FitError::InvalidConfig(_))
        ));

        let pd_huge = DMatrix::from_row_slice(2, 2, &[1e308, 0.0, 0.0, 1e308]);
        match Weights::Covariance(pd_huge).resolve_whitening(&[1.0, 2.0]) {
            Ok(ResolvedWeights::Cholesky(l)) => assert!(l.iter().all(|v| v.is_finite())),
            other => panic!("expected finite Cholesky factor, got {other:?}"),
        }
    }
}
