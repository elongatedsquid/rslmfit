//! Shared numerical helpers for all optimization backends:
//! objective/gradient evaluation, normal-equation assembly, equilibrated SVD
//! covariance estimation, and [`FitReport`] construction.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};

use nalgebra::{DMatrix, DVector, Dyn, QR};

use crate::error::{FitError, Result};
use crate::objective::{Loss, Objective};
use crate::prior::{
    Prior, add_priors_cost_and_grad, add_priors_normal_equations, append_quadratic_prior_rows,
    count_quadratic_prior_rows, eval_priors_cost,
};
use crate::report::{FitReport, TerminationReason};
use crate::solver::FitProblem;
use crate::special;
use crate::tape::{CompiledModel, EvalScratch};

/// Diagonal variable-scaling policy for trust-region subproblems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrustRegionScale {
    /// Adaptive Jacobian column-norm scaling (Moré monotone scaling, tracked in
    /// physical units for bounded latent transforms).
    #[default]
    Jacobian,
    /// Unit (isotropic) scaling $D = I$. Prevents large-norm polynomial or
    /// exponential coordinates from being over-damped on stretched starting vectors.
    Isotropic,
}

/// Trust-region step computation strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrustRegionStep {
    /// Continuous Nielsen $\lambda$-damping on the augmented Jacobian or normal equations.
    #[default]
    NielsenDamping,
    /// Explicit trust-region radius $\Delta$ solved via the exact Moré–Sorensen
    /// secular equation (thin SVD or symmetric eigendecomposition).
    MoreSorensen,
}

/// Solution returned by a single Moré–Sorensen trust-region subproblem solve.
#[derive(Debug, Clone)]
pub struct MoreSorensenStep {
    /// Step vector in scaled parameter coordinates ($\|p\|_2 \le \Delta$).
    pub step: DVector<f64>,
    /// Trust-region Lagrange multiplier $\alpha \ge 0$ (`0.0` for interior Gauss–Newton steps).
    #[allow(dead_code)]
    pub alpha: f64,
    /// Normalized Lagrange multiplier $\tilde{\alpha} = \alpha / \lambda_{\max} \ge 0$.
    pub alpha_norm: f64,
    /// `true` if the step reached the trust-region boundary ($\|p\|_2 \approx \Delta$).
    pub on_boundary: bool,
    /// Quadratic model predicted reduction $g^T p - \frac{1}{2} p^T H p \ge 0$.
    #[allow(dead_code)]
    pub pred_red: f64,
}

/// Compact left singular basis stored by [`MoreSorensenFactor::from_svd`].
///
/// For tall matrices ($m > 2 p$), Chan's R-SVD factors $J_s = Q R$ followed by a tiny
/// $p \times p$ SVD of $R = U_R \Sigma V^T$, avoiding $O(m p^2)$ Householder $U$-accumulation
/// while preserving exact unsquared conditioning and $O(m p)$ `U^T r` evaluation.
#[derive(Debug, Clone)]
enum LeftBasis {
    Direct(DMatrix<f64>),
    QrThenU {
        qr: QR<f64, Dyn, Dyn>,
        u_r: DMatrix<f64>,
        nrows: usize,
    },
}

/// Reusable spectral factorization for exact Moré–Sorensen trust-region subproblems.
///
/// Built once per outer iteration from either the thin SVD (or Chan R-SVD for tall
/// Jacobians) of the scaled Jacobian ($J_s = U \Sigma V^T$) or the symmetric
/// eigendecomposition of the scaled Hessian ($H_s = Q \Lambda Q^T$). Inner trust-region
/// radius or $\lambda$ trials only re-run $O(p)$ spectral solves with zero refactorizations.
#[derive(Debug, Clone)]
pub struct MoreSorensenFactor {
    /// Orthonormal columns $V \in \mathbb{R}^{p \times k}$ (right singular vectors or eigenvectors).
    basis: DMatrix<f64>,
    /// Left singular basis representation when factored via [`from_svd`](Self::from_svd).
    u_basis: Option<LeftBasis>,
    /// Normalized singular values $\tilde{\sigma}_i = \sigma_i / s_{\max} \in [0, 1]$ for SVD factors.
    sigmas_norm: Vec<f64>,
    /// Maximum singular value $s_{\max} > 0$ for SVD factors (`0.0` otherwise).
    s_max: f64,
    /// Normalized non-negative spectral curvature $\tilde{\lambda}_i = \lambda_i / \lambda_{\max} \in [0, 1]$.
    eigvals_norm: Vec<f64>,
    /// Normalized spectral RHS $\tilde{b}_i = b_i / \lambda_{\max}$ so unconstrained step is $\tilde{b}_i / \tilde{\lambda}_i$.
    rhs_norm: Vec<f64>,
    /// Maximum spectral curvature $\lambda_{\max} > 0$ (used to recover unnormalized $\alpha$ and `pred_red`).
    scale_max: f64,
    /// Relative eigenvalue truncation threshold (`1e-28` for SVD where $\tilde{\lambda}_i = \tilde{\sigma}_i^2$,
    /// `1e-14` for symmetric normal-equation eigendecomposition).
    eig_tol: f64,
    /// Parameter dimension $p$.
    p: usize,
}

impl MoreSorensenFactor {
    /// Factor a scaled Jacobian $J_s \in \mathbb{R}^{m \times p}$ and residual vector $r_w \in \mathbb{R}^m$
    /// via thin SVD without squaring the condition number or overflowing on large-magnitude entries.
    pub fn from_svd(jw_scaled: &DMatrix<f64>, rw: &DVector<f64>) -> Option<Self> {
        let p = jw_scaled.ncols();
        if jw_scaled.nrows() == 0
            || p == 0
            || rw.len() != jw_scaled.nrows()
            || !jw_scaled.iter().all(|v| v.is_finite())
            || !rw.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let j_max = jw_scaled
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        if !j_max.is_finite() {
            return None;
        }
        if j_max <= 1e-300 {
            return Some(Self {
                basis: DMatrix::zeros(p, 0),
                u_basis: None,
                sigmas_norm: Vec::new(),
                s_max: 0.0,
                eigvals_norm: Vec::new(),
                rhs_norm: Vec::new(),
                scale_max: 0.0,
                eig_tol: 1e-28,
                p,
            });
        }
        // Equilibrate J and r when entries exceed 1e100 or drop below 1e-100 so Householder
        // norms inside nalgebra's SVD never overflow or underflow to zero.
        let j_scale = if !(1e-100..=1e100).contains(&j_max) {
            j_max
        } else {
            1.0
        };
        let jw_work = if j_scale == 1.0 {
            jw_scaled.clone()
        } else {
            jw_scaled / j_scale
        };
        let r_max = rw.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
        let r_scale = if r_max > 0.0 && !(1e-100..=1e100).contains(&r_max) {
            r_max
        } else {
            1.0
        };

        let nrows = jw_scaled.nrows();
        let (left_basis, vt, s, uf) = if nrows >= 32 && nrows > 4 * p {
            // Chan's R-SVD: thin QR on tall (m x p) J_s, then tiny (p x p) SVD on R.
            let qr = jw_work.qr();
            let r_tri = qr.r();
            let r_top = r_tri.rows(0, p).into_owned();
            if !r_top.iter().all(|v| v.is_finite()) {
                return None;
            }
            let svd = r_top.svd(true, true);
            let u_r = svd.u?;
            let vt = svd.v_t?;
            let mut qtr = if r_scale == 1.0 {
                rw.clone()
            } else {
                rw / r_scale
            };
            qr.q_tr_mul(&mut qtr);
            let uf = u_r.transpose() * qtr.rows(0, p);
            (
                LeftBasis::QrThenU { qr, u_r, nrows },
                vt,
                svd.singular_values,
                uf,
            )
        } else {
            let svd = jw_work.svd(true, true);
            let u = svd.u?;
            let vt = svd.v_t?;
            let uf = if r_scale == 1.0 {
                u.transpose() * rw
            } else {
                u.transpose() * (rw / r_scale)
            };
            (LeftBasis::Direct(u), vt, svd.singular_values, uf)
        };

        let k = s.len();
        let s_max_work = s.iter().copied().fold(0.0_f64, f64::max);
        if !s_max_work.is_finite() {
            return None;
        }
        if s_max_work <= 1e-300 {
            return Some(Self {
                basis: DMatrix::zeros(p, 0),
                u_basis: None,
                sigmas_norm: Vec::new(),
                s_max: 0.0,
                eigvals_norm: Vec::new(),
                rhs_norm: Vec::new(),
                scale_max: 0.0,
                eig_tol: 1e-28,
                p,
            });
        }
        if !uf.iter().all(|v| v.is_finite()) {
            return None;
        }
        let inv_s_max_work = 1.0 / s_max_work;
        let rj_ratio = r_scale / j_scale;
        if !rj_ratio.is_finite() {
            return None;
        }
        let mut sigmas_norm = Vec::with_capacity(k);
        let mut eigvals_norm = Vec::with_capacity(k);
        let mut rhs_norm = Vec::with_capacity(k);
        for i in 0..k {
            let sn = s[i] * inv_s_max_work;
            let rhs_i = sn * ((uf[i] * inv_s_max_work) * rj_ratio);
            if !rhs_i.is_finite() {
                return None;
            }
            sigmas_norm.push(sn);
            eigvals_norm.push(sn * sn);
            rhs_norm.push(rhs_i);
        }
        let s_max_true = j_scale * s_max_work;
        let s_max = if s_max_true.is_finite() {
            s_max_true
        } else {
            f64::MAX
        };
        let scale_max = if s_max < 1e150 { s_max * s_max } else { f64::MAX };
        Some(Self {
            basis: vt.transpose(),
            u_basis: Some(left_basis),
            sigmas_norm,
            s_max,
            eigvals_norm,
            rhs_norm,
            scale_max,
            eig_tol: 1e-28,
            p,
        })
    }

    /// Factor a symmetric positive-semidefinite scaled Hessian $H_s \in \mathbb{R}^{p \times p}$
    /// and descent gradient $g_s \in \mathbb{R}^p$ via symmetric eigendecomposition.
    pub fn from_symmetric(h_scaled: &DMatrix<f64>, g_scaled: &DVector<f64>) -> Option<Self> {
        let p = h_scaled.ncols();
        if h_scaled.nrows() != p
            || p == 0
            || g_scaled.len() != p
            || !h_scaled.iter().all(|v| v.is_finite())
            || !g_scaled.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let eig = h_scaled.clone().symmetric_eigen();
        let ev_max = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        if !ev_max.is_finite() {
            return None;
        }
        if ev_max <= 1e-300 {
            return Some(Self {
                basis: DMatrix::zeros(p, 0),
                u_basis: None,
                sigmas_norm: Vec::new(),
                s_max: 0.0,
                eigvals_norm: Vec::new(),
                rhs_norm: Vec::new(),
                scale_max: 0.0,
                eig_tol: 1e-14,
                p,
            });
        }
        let qt_g = eig.eigenvectors.transpose() * g_scaled;
        if !qt_g.iter().all(|v| v.is_finite()) {
            return None;
        }
        let inv_ev = 1.0 / ev_max;
        let mut eigvals_norm = Vec::with_capacity(p);
        let mut rhs_norm = Vec::with_capacity(p);
        for i in 0..p {
            eigvals_norm.push((eig.eigenvalues[i] * inv_ev).max(0.0));
            rhs_norm.push(qt_g[i] * inv_ev);
        }
        Some(Self {
            basis: eig.eigenvectors,
            u_basis: None,
            sigmas_norm: Vec::new(),
            s_max: 0.0,
            eigvals_norm,
            rhs_norm,
            scale_max: ev_max,
            eig_tol: 1e-14,
            p,
        })
    }

    /// Factor a general (possibly indefinite) symmetric scaled Hessian $H_s \in \mathbb{R}^{p \times p}$
    /// and descent gradient $g_s \in \mathbb{R}^p$ via symmetric eigendecomposition, preserving
    /// negative eigenvalues for saddle-point escape in [`solve_cubic`](Self::solve_cubic).
    pub fn from_indefinite_symmetric(
        h_scaled: &DMatrix<f64>,
        g_scaled: &DVector<f64>,
    ) -> Option<Self> {
        let p = h_scaled.ncols();
        if h_scaled.nrows() != p
            || p == 0
            || g_scaled.len() != p
            || !h_scaled.iter().all(|v| v.is_finite())
            || !g_scaled.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let eig = h_scaled.clone().symmetric_eigen();
        let ev_abs_max = eig
            .eigenvalues
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        if !ev_abs_max.is_finite() {
            return None;
        }
        let g_norm = g_scaled.norm();
        if !g_norm.is_finite() {
            return None;
        }
        let scale_max = ev_abs_max.max(g_norm);
        if scale_max <= 1e-300 {
            return Some(Self {
                basis: DMatrix::zeros(p, 0),
                u_basis: None,
                sigmas_norm: Vec::new(),
                s_max: 0.0,
                eigvals_norm: Vec::new(),
                rhs_norm: Vec::new(),
                scale_max: 0.0,
                eig_tol: 1e-14,
                p,
            });
        }
        let qt_g = eig.eigenvectors.transpose() * g_scaled;
        if !qt_g.iter().all(|v| v.is_finite()) {
            return None;
        }
        let inv_s = 1.0 / scale_max;
        let mut eigvals_norm = Vec::with_capacity(p);
        let mut rhs_norm = Vec::with_capacity(p);
        for i in 0..p {
            eigvals_norm.push(eig.eigenvalues[i] * inv_s);
            rhs_norm.push(qt_g[i] * inv_s);
        }
        Some(Self {
            basis: eig.eigenvectors,
            u_basis: None,
            sigmas_norm: Vec::new(),
            s_max: 0.0,
            eigvals_norm,
            rhs_norm,
            scale_max,
            eig_tol: 1e-14,
            p,
        })
    }

    /// Solve the Adaptive Regularization with Cubics (ARC) subproblem
    /// $\min_{p} -g_s^T p + \frac{1}{2} p^T H_s p + \frac{\sigma}{3} \|p\|_2^3$
    /// for regularization weight `sigma > 0` (Cartis, Gould & Toint 2011).
    ///
    /// Handles both positive-definite and indefinite Hessians (including the hard case
    /// at exact saddle points where $g_s$ is orthogonal to the negative-curvature eigenvector).
    pub fn solve_cubic(&self, sigma: f64) -> MoreSorensenStep {
        let k = self.eigvals_norm.len();
        if k == 0 || !sigma.is_finite() || sigma <= 0.0 || self.scale_max <= 0.0 {
            return MoreSorensenStep {
                step: DVector::zeros(self.p),
                alpha: 0.0,
                alpha_norm: 0.0,
                on_boundary: false,
                pred_red: 0.0,
            };
        }
        let sigma_n = sigma / self.scale_max;
        if !sigma_n.is_finite() || sigma_n <= 0.0 {
            return MoreSorensenStep {
                step: DVector::zeros(self.p),
                alpha: 0.0,
                alpha_norm: 0.0,
                on_boundary: false,
                pred_red: 0.0,
            };
        }

        // Find minimum normalized eigenvalue (may be negative for indefinite H)
        let mut min_idx = 0_usize;
        let mut lam_min = self.eigvals_norm[0];
        for (i, &ev) in self.eigvals_norm.iter().enumerate() {
            if ev < lam_min {
                lam_min = ev;
                min_idx = i;
            }
        }
        let shift_floor = (-lam_min).max(0.0);
        let b_norm = self
            .rhs_norm
            .iter()
            .map(|b| b * b)
            .sum::<f64>()
            .sqrt();

        // Check hard case: lam_min < 0 and rhs orthogonal to the most negative eigenspace
        let mut hard_case_step: Option<(f64, Vec<f64>)> = None;
        if shift_floor > 1e-14 {
            let mut p_perp_sq = 0.0_f64;
            let mut p_spec = vec![0.0_f64; k];
            let mut has_min_rhs = false;
            for i in 0..k {
                let d = self.eigvals_norm[i] + shift_floor;
                if d <= 1e-13 * (1.0 + shift_floor) {
                    if self.rhs_norm[i].abs() > 1e-12 * b_norm.max(1e-30) {
                        has_min_rhs = true;
                        break;
                    }
                } else {
                    let pi = self.rhs_norm[i] / d;
                    p_spec[i] = pi;
                    p_perp_sq += pi * pi;
                }
            }
            if !has_min_rhs {
                let target_norm = shift_floor / sigma_n;
                if p_perp_sq <= target_norm * target_norm {
                    let tau = (target_norm * target_norm - p_perp_sq).max(0.0).sqrt();
                    p_spec[min_idx] += tau;
                    hard_case_step = Some((shift_floor, p_spec));
                }
            }
        }

        let (alpha_n, p_spec) = hard_case_step.unwrap_or_else(|| {
            // Solve strictly increasing secular equation psi(lam) = 1/||p(lam)|| - sigma_n/lam = 0
            // on (shift_floor, +inf). Upper bound: lam <= shift_floor + sqrt(sigma_n * b_norm).
            let mut lam_lo = shift_floor;
            let mut lam_hi = shift_floor + (sigma_n * b_norm).sqrt().max(1e-15);
            // Expand upper bound if needed so psi(lam_hi) >= 0 (i.e. sigma_n * ||p(lam_hi)|| <= lam_hi)
            for _ in 0..32 {
                let mut p_sq = 0.0_f64;
                for i in 0..k {
                    let d = self.eigvals_norm[i] + lam_hi;
                    if d > 0.0 {
                        let pi = self.rhs_norm[i] / d;
                        p_sq += pi * pi;
                    }
                }
                if sigma_n * p_sq.sqrt() <= lam_hi {
                    break;
                }
                lam_lo = lam_hi;
                lam_hi *= 4.0;
            }

            let mut lam = if lam_lo > 0.0 {
                (lam_lo * lam_hi).sqrt()
            } else {
                (0.5 * lam_hi).max(1e-300)
            };
            let mut p_spec = vec![0.0_f64; k];
            for _ in 0..48 {
                let mut p_sq = 0.0_f64;
                let mut dp_sum = 0.0_f64;
                for i in 0..k {
                    let d = self.eigvals_norm[i] + lam;
                    if d > 0.0 {
                        let pi = self.rhs_norm[i] / d;
                        p_spec[i] = pi;
                        p_sq += pi * pi;
                        dp_sum += (pi * pi) / d;
                    } else {
                        p_spec[i] = 0.0;
                    }
                }
                let p_norm = p_sq.sqrt();
                if !p_norm.is_finite() || p_norm <= 0.0 {
                    lam = if lam_lo > 0.0 {
                        (lam_lo * lam_hi).sqrt()
                    } else {
                        (1e-3 * lam_hi).max(1e-300)
                    };
                    continue;
                }
                let target = sigma_n * p_norm;
                if (lam - target).abs() <= 1e-4 * target.max(1e-30) {
                    break;
                }
                if target > lam {
                    lam_lo = lam_lo.max(lam);
                } else {
                    lam_hi = lam_hi.min(lam);
                }
                // Newton step on psi(lam) = 1/p_norm - sigma_n/lam = 0:
                // psi' = dp_sum / p_norm^3 + sigma_n / lam^2
                let psi = (1.0 / p_norm) - (sigma_n / lam);
                let psi_p = (dp_sum / (p_sq * p_norm)) + (sigma_n / (lam * lam));
                let cand = if psi_p > 0.0 { lam - psi / psi_p } else { f64::NAN };
                if cand.is_finite() && cand > lam_lo && cand < lam_hi {
                    lam = cand;
                } else if lam_lo > 0.0 {
                    lam = (lam_lo * lam_hi).sqrt();
                } else {
                    lam = (1e-3 * lam_hi).max(1e-300);
                }
                if (lam_hi - lam_lo) <= 1e-12 * lam_hi.max(1e-300) {
                    break;
                }
            }
            for i in 0..k {
                let d = self.eigvals_norm[i] + lam;
                p_spec[i] = if d > 0.0 { self.rhs_norm[i] / d } else { 0.0 };
            }
            (lam, p_spec)
        });

        let p_vec = DVector::from_vec(p_spec);
        let step = &self.basis * &p_vec;
        let p_norm = p_vec.norm();
        // Cubic model reduction: g^T p - 0.5 p^T H p - (sigma/3) ||p||^3
        let mut quad_red_n = 0.0_f64;
        for i in 0..k {
            let pi = p_vec[i];
            quad_red_n += self.rhs_norm[i] * pi - 0.5 * self.eigvals_norm[i] * pi * pi;
        }
        let cubic_red_n = quad_red_n - (sigma_n / 3.0) * p_norm * p_norm * p_norm;
        let pred_red = (cubic_red_n * self.scale_max).max(0.0);
        let alpha = if self.scale_max < f64::MAX {
            alpha_n * self.scale_max
        } else {
            alpha_n
        };
        MoreSorensenStep {
            step,
            alpha,
            alpha_norm: alpha_n,
            on_boundary: true,
            pred_red,
        }
    }

    /// Solve the trust-region subproblem $\min_{\|p\|_2 \le \Delta} \frac{1}{2} p^T H_s p - g_s^T p$
    /// for radius `delta > 0` in $O(p)$ time using safeguarded Newton on the secular equation.
    pub fn solve(&self, delta: f64) -> MoreSorensenStep {
        let k = self.eigvals_norm.len();
        if k == 0 || !delta.is_finite() || delta <= 0.0 || self.scale_max <= 0.0 {
            return MoreSorensenStep {
                step: DVector::zeros(self.p),
                alpha: 0.0,
                alpha_norm: 0.0,
                on_boundary: false,
                pred_red: 0.0,
            };
        }

        let (alpha_norm, p_spec, on_boundary) = solve_more_sorensen_from_spectrum(
            &self.eigvals_norm,
            &self.rhs_norm,
            delta,
            self.eig_tol,
        );

        let p_vec = DVector::from_vec(p_spec);
        let step = &self.basis * &p_vec;

        // Exact quadratic model reduction:
        // g^T p - 0.5 p^T H p = scale_max * sum_i (rhs_norm[i] * p_i - 0.5 * eigvals_norm[i] * p_i^2)
        let mut pred_norm = 0.0_f64;
        for i in 0..k {
            let pi = p_vec[i];
            pred_norm += self.rhs_norm[i] * pi - 0.5 * self.eigvals_norm[i] * pi * pi;
        }
        let pred_red = (pred_norm * self.scale_max).max(0.0);
        let alpha = if self.scale_max < f64::MAX {
            alpha_norm * self.scale_max
        } else {
            alpha_norm
        };

        MoreSorensenStep {
            step,
            alpha,
            alpha_norm,
            on_boundary,
            pred_red,
        }
    }

    /// Solve the Levenberg–Marquardt damped system $(H_s + \lambda I) p = g_s$ for an explicit
    /// damping parameter `lambda >= 0` in $O(p)$ time, reusing the existing equilibrated SVD
    /// or symmetric eigendecomposition without squaring the condition number.
    pub fn solve_lambda(&self, lambda: f64) -> Option<DVector<f64>> {
        let k = self.eigvals_norm.len();
        if k == 0 || !lambda.is_finite() || lambda < 0.0 || self.scale_max <= 0.0 {
            return Some(DVector::zeros(self.p));
        }
        let lam_norm = lambda / self.scale_max;
        if !lam_norm.is_finite() {
            return None;
        }
        let mut p_spec = DVector::<f64>::zeros(k);
        for i in 0..k {
            if self.eigvals_norm[i] <= self.eig_tol {
                continue;
            }
            let denom = self.eigvals_norm[i] + lam_norm;
            if denom > 0.0 {
                p_spec[i] = self.rhs_norm[i] / denom;
            }
        }
        let sol = &self.basis * &p_spec;
        sol.iter().all(|v| v.is_finite()).then_some(sol)
    }

    /// Solve the damped least-squares problem $\min_a \|J_s a - r_a\|_2^2 + \alpha \|a\|_2^2$
    /// reusing the existing SVD factorization without squaring the condition number.
    ///
    /// Used by Transtrum–Sethna geodesic acceleration on the same damping `alpha_norm`
    /// returned by [`solve`](Self::solve).
    pub fn solve_damped_residual(
        &self,
        alpha_norm: f64,
        rw_rhs: &DVector<f64>,
    ) -> Option<DVector<f64>> {
        let left = self.u_basis.as_ref()?;
        let expected_nrows = match left {
            LeftBasis::Direct(u) => u.nrows(),
            LeftBasis::QrThenU { nrows, .. } => *nrows,
        };
        let k = self.sigmas_norm.len();
        if k == 0
            || self.s_max <= 1e-300
            || !alpha_norm.is_finite()
            || alpha_norm < 0.0
            || rw_rhs.len() != expected_nrows
            || !rw_rhs.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let r_max = rw_rhs
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        if r_max == 0.0 {
            return Some(DVector::zeros(self.p));
        }
        let r_scale = if !(1e-100..=1e100).contains(&r_max) {
            r_max
        } else {
            1.0
        };
        let uf = match left {
            LeftBasis::Direct(u) => {
                if r_scale == 1.0 {
                    u.transpose() * rw_rhs
                } else {
                    u.transpose() * (rw_rhs / r_scale)
                }
            }
            LeftBasis::QrThenU { qr, u_r, .. } => {
                let mut qtr = if r_scale == 1.0 {
                    rw_rhs.clone()
                } else {
                    rw_rhs / r_scale
                };
                qr.q_tr_mul(&mut qtr);
                u_r.transpose() * qtr.rows(0, self.p)
            }
        };
        if !uf.iter().all(|v| v.is_finite()) {
            return None;
        }
        let ratio = r_scale / self.s_max;
        if !ratio.is_finite() {
            return None;
        }
        let mut p_spec = DVector::<f64>::zeros(k);
        for i in 0..k {
            let ui = uf[i] * ratio;
            if alpha_norm > 0.0 {
                let denom = self.eigvals_norm[i] + alpha_norm;
                if denom > 0.0 {
                    p_spec[i] = (self.sigmas_norm[i] * ui) / denom;
                }
            } else if self.eigvals_norm[i] > self.eig_tol {
                p_spec[i] = ui / self.sigmas_norm[i];
            }
        }
        let sol = &self.basis * &p_spec;
        sol.iter().all(|v| v.is_finite()).then_some(sol)
    }

    /// Solve $(H_s + \alpha I) a = b_s$ reusing the existing spectral factorization.
    pub fn solve_damped_rhs(
        &self,
        alpha_norm: f64,
        rhs_scaled: &DVector<f64>,
    ) -> Option<DVector<f64>> {
        let k = self.eigvals_norm.len();
        if k == 0
            || self.scale_max <= 1e-300
            || !alpha_norm.is_finite()
            || alpha_norm < 0.0
            || rhs_scaled.len() != self.p
            || !rhs_scaled.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let qt_b = self.basis.transpose() * rhs_scaled;
        if !qt_b.iter().all(|v| v.is_finite()) {
            return None;
        }
        let inv_s = 1.0 / self.scale_max;
        let mut p_spec = DVector::<f64>::zeros(k);
        for i in 0..k {
            let bi = qt_b[i] * inv_s;
            if alpha_norm > 0.0 {
                let denom = self.eigvals_norm[i] + alpha_norm;
                if denom > 0.0 {
                    p_spec[i] = bi / denom;
                }
            } else if self.eigvals_norm[i] > self.eig_tol {
                p_spec[i] = bi / self.eigvals_norm[i];
            }
        }
        let sol = &self.basis * &p_spec;
        sol.iter().all(|v| v.is_finite()).then_some(sol)
    }
}

/// Solve the 1D Moré–Sorensen secular equation $\phi(\alpha) = \|p(\alpha)\|_2^{-1} - \Delta^{-1} = 0$
/// in a normalized spectral basis ($\lambda_i \in [0, 1]$, unconstrained step $b_i / \lambda_i$).
///
/// Returns `(alpha_norm, p_spec, on_boundary)`.
pub fn solve_more_sorensen_from_spectrum(
    eigvals_norm: &[f64],
    rhs_norm: &[f64],
    delta: f64,
    eig_tol: f64,
) -> (f64, Vec<f64>, bool) {
    let k = eigvals_norm.len();
    let mut p_spec = vec![0.0_f64; k];

    // 1. Check unconstrained (minimum-norm pseudoinverse) Gauss-Newton step
    let mut norm_sq_0 = 0.0_f64;
    let mut rhs_norm_sq = 0.0_f64;
    for i in 0..k {
        let bi = rhs_norm[i];
        rhs_norm_sq += bi * bi;
        if eigvals_norm[i] > eig_tol {
            let pi = bi / eigvals_norm[i];
            p_spec[i] = pi;
            norm_sq_0 += pi * pi;
        }
    }
    if rhs_norm_sq <= 0.0 || !rhs_norm_sq.is_finite() {
        p_spec.fill(0.0);
        return (0.0, p_spec, false);
    }
    let norm_0 = norm_sq_0.sqrt();
    if norm_0.is_finite() && norm_0 <= delta {
        // Also ensure no significant component lies in the nullspace (eigvals <= eig_tol);
        // if nullspace has gradient, the step must expand to the trust-region boundary.
        let mut null_rhs_sq = 0.0_f64;
        for i in 0..k {
            if eigvals_norm[i] <= eig_tol {
                null_rhs_sq += rhs_norm[i] * rhs_norm[i];
            }
        }
        if null_rhs_sq <= 1e-26 * rhs_norm_sq {
            return (0.0, p_spec, false);
        }
    }

    // 2. Active boundary: safeguarded Newton on phi(alpha) = 1/||p(alpha)|| - 1/delta = 0
    //    which is strictly concave and monotone increasing on (0, +inf).
    let b_norm = rhs_norm_sq.sqrt();
    let mut alpha_lo = 0.0_f64;
    let mut alpha_hi = (b_norm / delta).max(1e-300);
    let mut alpha = (0.01 * alpha_hi).max(1e-300);

    for _ in 0..48 {
        let mut p_sq = 0.0_f64;
        let mut dp_sum = 0.0_f64;
        for i in 0..k {
            let denom = eigvals_norm[i] + alpha;
            if denom > 0.0 {
                let pi = rhs_norm[i] / denom;
                p_spec[i] = pi;
                p_sq += pi * pi;
                dp_sum += (pi * pi) / denom;
            } else {
                p_spec[i] = 0.0;
            }
        }
        let p_norm = p_sq.sqrt();
        if !p_norm.is_finite() || p_norm <= 0.0 {
            alpha = if alpha_lo > 0.0 {
                (alpha_lo * alpha_hi).sqrt()
            } else {
                (1e-3 * alpha_hi).max(1e-300)
            };
            continue;
        }
        if (p_norm - delta).abs() <= 1e-3 * delta {
            break;
        }
        if p_norm > delta {
            alpha_lo = alpha_lo.max(alpha);
        } else {
            alpha_hi = alpha_hi.min(alpha);
        }
        // Newton update for phi(alpha) = 1/p_norm - 1/delta:
        // phi'(alpha) = dp_sum / p_norm^3  =>  d_alpha = (p_sq / dp_sum) * (p_norm - delta) / delta
        let cand = if dp_sum > 0.0 {
            alpha + (p_sq / dp_sum) * ((p_norm - delta) / delta)
        } else {
            f64::NAN
        };
        if cand.is_finite() && cand > alpha_lo && cand < alpha_hi {
            alpha = cand;
        } else if alpha_lo > 0.0 {
            alpha = (alpha_lo * alpha_hi).sqrt();
        } else {
            alpha = (1e-3 * alpha_hi).max(1e-300);
        }
        if (alpha_hi - alpha_lo) <= 1e-12 * alpha_hi.max(1e-300) {
            break;
        }
    }

    // Final evaluation at converged alpha
    for i in 0..k {
        let denom = eigvals_norm[i] + alpha;
        p_spec[i] = if denom > 0.0 { rhs_norm[i] / denom } else { 0.0 };
    }
    (alpha, p_spec, true)
}

/// Minimum model prediction floor used in Poisson Cash deviance ($f_i > 0$).
pub const POISSON_MODEL_FLOOR: f64 = 1e-12;

/// Overflow- and underflow-free Euclidean norm $\|v\|_2 = s \sqrt{\sum (v_i / s)^2}$
/// where $s = \max_i |v_i|$ (LAPACK `dnrm2`-style scaling).
#[inline]
pub fn scaled_l2_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &x in v {
        if !x.is_finite() {
            return f64::NAN;
        }
        max_abs = max_abs.max(x.abs());
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let inv = 1.0 / max_abs;
    let sum_sq: f64 = v.iter().map(|&x| (x * inv) * (x * inv)).sum();
    max_abs * sum_sq.sqrt()
}

/// Overflow-free weighted Euclidean residual norm $\|w \odot (y - f)\|_2$ for linear least squares.
#[inline]
pub fn eval_linear_ls_norm(vals: &[f64], y: &[f64], sqrt_weights: Option<&[f64]>) -> Result<f64> {
    let mut max_abs = 0.0_f64;
    for i in 0..y.len() {
        let r = sqrt_weights.map_or(1.0, |sw| sw[i]) * (y[i] - vals[i]);
        if !r.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }
        max_abs = max_abs.max(r.abs());
    }
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let inv = 1.0 / max_abs;
    let mut sum_sq = 0.0_f64;
    for i in 0..y.len() {
        let r = sqrt_weights.map_or(1.0, |sw| sw[i]) * (y[i] - vals[i]);
        let t = r * inv;
        sum_sq += t * t;
    }
    let nrm = max_abs * sum_sq.sqrt();
    if nrm.is_finite() {
        Ok(nrm)
    } else {
        Err(FitError::NonFiniteEvaluation)
    }
}

/// Compute Poisson Cash deviance, skipping any bin masked with `sw[i] <= 0.0`.
#[inline]
pub fn cash_deviance_masked(vals: &[f64], y: &[f64], sqrt_weights: Option<&[f64]>) -> Result<f64> {
    let mut c = 0.0_f64;
    for i in 0..y.len() {
        if let Some(sw) = sqrt_weights
            && sw[i] <= 0.0
        {
            continue;
        }
        let f = vals[i];
        let yi = y[i];
        if yi < 0.0 {
            return Err(FitError::NonFiniteInput("negative count in PoissonCash"));
        }
        if !f.is_finite() || f <= 0.0 {
            return Err(FitError::NonFiniteEvaluation);
        }
        let term = if yi > 0.0 {
            yi * -(f / yi).ln() + f - yi
        } else {
            f
        };
        c += term;
    }
    Ok(2.0 * c)
}

/// Closed-form single-bin Wachter–Cash (`W-stat`) profile likelihood solution
/// (Wachter, Leach & Kellogg 1979, ApJ 230, 274, <https://doi.org/10.1086/157084>).
///
/// Given predicted net source counts `si` ($\ge 0$), observed source-region counts `yi` ($\ge 0$),
/// observed background-region counts `bi` ($\ge 0$), and exposure ratio `alpha` ($> 0$),
/// analytically maximizes
/// $\ell_i(s_i, \beta_i) = y_i \ln(s_i + \alpha \beta_i) - (s_i + \alpha \beta_i) + B_i \ln \beta_i - \beta_i$
/// over $\beta_i \ge 0$, returning `(half_deviance_cost_i, mu_s_hat_i, b_hat_i)` where
/// $\mu_{s,i} = s_i + \alpha \hat{\beta}_i$ and $2 \cdot \text{half\_deviance\_cost}_i = W_i \ge 0$.
#[inline]
pub fn wstat_bin_profile(si: f64, yi: f64, bi: f64, alpha: f64) -> Result<(f64, f64, f64)> {
    if yi < 0.0 || bi < 0.0 {
        return Err(FitError::NonFiniteInput("negative count in PoissonWStat"));
    }
    if !si.is_finite() || si < 0.0 {
        return Err(FitError::NonFiniteEvaluation);
    }
    let one_plus_a = 1.0 + alpha;
    let b_hat = if bi == 0.0 {
        let thresh = alpha * yi;
        let scaled_s = one_plus_a * si;
        if scaled_s >= thresh {
            0.0
        } else {
            (thresh - scaled_s) / (alpha * one_plus_a)
        }
    } else {
        // Quadratic: alpha*(1 + alpha)*b^2 + [(1 + alpha)*s - alpha*(y + B)]*b - B*s = 0.
        // Cancellation-free root selection for both signs of c1.
        let c1 = one_plus_a * si + -alpha * (yi + bi);
        let disc = (c1 * c1 + 4.0 * alpha * one_plus_a * bi * si).max(0.0);
        let sqrt_disc = disc.sqrt();
        if c1 <= 0.0 {
            (-c1 + sqrt_disc) / (2.0 * alpha * one_plus_a)
        } else {
            (2.0 * bi * si) / (c1 + sqrt_disc).max(1e-300)
        }
    };
    let mu_s = alpha * b_hat + si;
    let pois_s = if yi > 0.0 {
        yi * -(mu_s.max(1e-300) / yi).ln() + mu_s - yi
    } else {
        mu_s
    };
    let pois_b = if bi > 0.0 {
        bi * -(b_hat.max(1e-300) / bi).ln() + b_hat - bi
    } else {
        b_hat
    };
    Ok(((pois_s + pois_b).max(0.0), mu_s, b_hat))
}

/// Compute Wachter–Cash `W-stat` deviance ($W = 2 \sum_i -\Delta \ell_i$), skipping masked bins.
#[inline]
pub fn wstat_deviance_masked(
    vals: &[f64],
    y: &[f64],
    bg_counts: &[f64],
    exposure_ratio: f64,
    sqrt_weights: Option<&[f64]>,
) -> Result<f64> {
    let mut half_sum = 0.0_f64;
    for i in 0..y.len() {
        if let Some(sw) = sqrt_weights
            && sw[i] <= 0.0
        {
            continue;
        }
        let (cost_i, _, _) = wstat_bin_profile(vals[i], y[i], bg_counts[i], exposure_ratio)?;
        half_sum += cost_i;
    }
    Ok(2.0 * half_sum)
}

/// Overflow-free `(-ln Phi(z), phi(z)/Phi(z))` for standard Normal CDF $\Phi(z)$
/// (used in Tobit / left-censored Normal likelihood).
#[inline]
pub fn neg_log_phi_and_mills(z: f64) -> (f64, f64) {
    if z >= 0.0 {
        let phi_cdf = 0.5 * special::erfc(-z * FRAC_1_SQRT_2);
        let phi_pdf = (0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2) * (-0.5 * z * z).exp();
        (-phi_cdf.ln(), phi_pdf / phi_cdf)
    } else {
        // Phi(z) = 0.5 * exp(-z^2/2) * erfcx(-z/sqrt(2))
        let ex = special::erfcx(-z * FRAC_1_SQRT_2).max(1e-300);
        let nll = 0.5f64 * z * z + -(0.5 * ex).ln();
        // phi(z) / Phi(z) = sqrt(2/pi) / erfcx(-z/sqrt(2))
        let mills = (FRAC_2_SQRT_PI * FRAC_1_SQRT_2) / ex;
        (nll, mills)
    }
}

/// Evaluate exact scalar data-only objective value (without priors):
/// $\tfrac{1}{2}\sum \rho(r_i^2)$ for LeastSquares, or $\tfrac{1}{2} D(\theta)$ for likelihood objectives.
pub fn eval_scalar_cost(
    vals: &[f64],
    y: &[f64],
    sqrt_weights: Option<&[f64]>,
    loss: Loss,
    objective: &Objective,
) -> Result<f64> {
    eval_scalar_cost_gls(vals, y, sqrt_weights, None, loss, objective)
}

/// Evaluate exact scalar data-only objective value with optional GLS Cholesky whitening $L$.
pub fn eval_scalar_cost_gls(
    vals: &[f64],
    y: &[f64],
    sqrt_weights: Option<&[f64]>,
    cov_cholesky: Option<&DMatrix<f64>>,
    loss: Loss,
    objective: &Objective,
) -> Result<f64> {
    match objective {
        Objective::PoissonCash => Ok(0.5 * cash_deviance_masked(vals, y, sqrt_weights)?),
        Objective::LeastSquares => {
            if let Some(l) = cov_cholesky {
                let diff = DVector::from_iterator(
                    y.len(),
                    y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi),
                );
                let z = l
                    .solve_lower_triangular(&diff)
                    .ok_or(FitError::SingularCovariance)?;
                let sum: f64 = if loss.is_linear() {
                    z.iter().map(|&zi| zi * zi).sum()
                } else {
                    z.iter().map(|&zi| loss.eval_rho_and_deriv(zi * zi).0).sum()
                };
                return Ok(0.5 * sum);
            }
            let sum = match (sqrt_weights, loss.is_linear()) {
                (None, true) => vals
                    .iter()
                    .zip(y.iter())
                    .map(|(&f, &yi)| {
                        let r = yi - f;
                        r * r
                    })
                    .sum::<f64>(),
                (Some(sw), true) => vals
                    .iter()
                    .zip(y.iter())
                    .zip(sw.iter())
                    .map(|((&f, &yi), &swi)| {
                        let r = swi * (yi - f);
                        r * r
                    })
                    .sum::<f64>(),
                (None, false) => vals
                    .iter()
                    .zip(y.iter())
                    .map(|(&f, &yi)| {
                        let r = yi - f;
                        loss.eval_rho_and_deriv(r * r).0
                    })
                    .sum::<f64>(),
                (Some(sw), false) => vals
                    .iter()
                    .zip(y.iter())
                    .zip(sw.iter())
                    .map(|((&f, &yi), &swi)| {
                        let r = swi * (yi - f);
                        loss.eval_rho_and_deriv(r * r).0
                    })
                    .sum::<f64>(),
            };
            Ok(0.5 * sum)
        }
        Objective::StudentT { nu } => {
            let mut sum = 0.0_f64;
            if let Some(l) = cov_cholesky {
                let diff = DVector::from_iterator(
                    y.len(),
                    y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi),
                );
                let z = l
                    .solve_lower_triangular(&diff)
                    .ok_or(FitError::SingularCovariance)?;
                for &zi in z.iter() {
                    sum += ((zi * zi) / nu).ln_1p();
                }
            } else {
                for i in 0..y.len() {
                    let swi = sqrt_weights.map_or(1.0, |s| s[i]);
                    let r = swi * (y[i] - vals[i]);
                    sum += ((r * r) / nu).ln_1p();
                }
            }
            Ok(0.5 * (nu + 1.0) * sum)
        }
        Objective::NegativeBinomial { alpha } => {
            let mut sum = 0.0_f64;
            for i in 0..y.len() {
                if let Some(sw) = sqrt_weights
                    && sw[i] <= 0.0
                {
                    continue;
                }
                let f = vals[i];
                let yi = y[i];
                if yi < 0.0 {
                    return Err(FitError::NonFiniteInput(
                        "negative count in NegativeBinomial",
                    ));
                }
                if !f.is_finite() || f <= 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let t1 = if yi > 0.0 { yi * (yi / f).ln() } else { 0.0 };
                // ln((1 + a y) / (1 + a f)) = ln_1p(a (y - f) / (1 + a f)): avoids catastrophic
                // cancellation when `alpha` is tiny, and for |z| < 1e-8 evaluates (1/a) ln_1p(z)
                // as ((y - f) / (1 + a f)) * (1 - z/2) so subnormal `alpha` never overflows 1/a.
                let denom = alpha * f + 1.0;
                let delta = (yi - f) / denom;
                let z = alpha * delta;
                if !z.is_finite() {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let t2 = if z.abs() < 1e-8 {
                    let inv_a_ln1p = delta * ((-0.5_f64) * z + 1.0);
                    yi * z.ln_1p() + inv_a_ln1p
                } else {
                    (yi + 1.0 / alpha) * z.ln_1p()
                };
                let d = t1 - t2;
                if !d.is_finite() {
                    return Err(FitError::NonFiniteEvaluation);
                }
                // Each unit deviance is mathematically >= 0; clamp residual rounding noise.
                sum += d.max(0.0);
            }
            Ok(sum)
        }
        Objective::Binomial => {
            let mut sum = 0.0_f64;
            for i in 0..y.len() {
                if let Some(sw) = sqrt_weights
                    && sw[i] <= 0.0
                {
                    continue;
                }
                let yi = y[i];
                let fi = vals[i];
                if !(0.0..=1.0).contains(&yi) {
                    return Err(FitError::NonFiniteInput(
                        "proportion outside [0, 1] in Binomial",
                    ));
                }
                if !fi.is_finite() || fi <= 0.0 || fi >= 1.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let ni = sqrt_weights.map_or(1.0, |s| s[i] * s[i]);
                let t1 = if yi > 0.0 { yi * (yi / fi).ln() } else { 0.0 };
                let t2 = if yi < 1.0 {
                    (1.0 - yi) * ((1.0 - yi) / (1.0 - fi)).ln()
                } else {
                    0.0
                };
                sum += ni * (t1 + t2);
            }
            Ok(sum)
        }
        Objective::PoissonGaussianBg { bg, bg_sigma } => {
            let mut sum = 0.0_f64;
            for i in 0..y.len() {
                if let Some(sw) = sqrt_weights
                    && sw[i] <= 0.0
                {
                    continue;
                }
                let yi = y[i];
                let fi = vals[i];
                if yi < 0.0 {
                    return Err(FitError::NonFiniteInput(
                        "negative count in PoissonGaussianBg",
                    ));
                }
                if !fi.is_finite() || fi <= 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let s2 = bg_sigma[i] * bg_sigma[i];
                let d = bg[i] - s2 - fi;
                let disc = (d * d + 4.0 * (s2 * yi + fi * (bg[i] - s2)))
                    .max(0.0);
                let b_hat = (0.5 * (d + disc.sqrt())).max(0.0);
                let mu = (fi + b_hat).max(POISSON_MODEL_FLOOR);
                let pois = if yi > 0.0 {
                    yi * -(mu / yi).ln() + mu - yi
                } else {
                    mu
                };
                let db = b_hat - bg[i];
                sum += (0.5 / s2) * db * db + pois;
            }
            Ok(sum)
        }
        Objective::PoissonWStat {
            bg_counts,
            exposure_ratio,
        } => Ok(0.5 * wstat_deviance_masked(vals, y, bg_counts, *exposure_ratio, sqrt_weights)?),
        Objective::CensoredNormal { upper_limit } => {
            let mut sum = 0.0_f64;
            for i in 0..y.len() {
                let swi = sqrt_weights.map_or(1.0, |s| s[i]);
                if sqrt_weights.is_some() && swi <= 0.0 {
                    continue;
                }
                let r = swi * (y[i] - vals[i]);
                if upper_limit[i] {
                    sum += neg_log_phi_and_mills(r).0;
                } else {
                    sum += 0.5f64 * r * r;
                }
            }
            Ok(sum)
        }
    }
}

/// Evaluate total scalar cost (data objective + MAP priors) using already-decoded `scratch.theta`.
pub fn eval_problem_cost<X: Copy + Send + Sync + 'static>(
    vals: &[f64],
    problem: &FitProblem<'_, X>,
    compiled: &CompiledModel<X>,
    scratch: &EvalScratch,
) -> Result<f64> {
    let data_cost = eval_scalar_cost_gls(
        vals,
        problem.y,
        problem.sqrt_weights,
        problem.cov_cholesky,
        problem.loss,
        &problem.objective,
    )?;
    let prior_cost = eval_priors_cost(problem.priors, compiled.mapping(), scratch)?;
    Ok(data_cost + prior_cost)
}

/// Evaluate scalar cost AND **minimization gradient** with optional GLS Cholesky whitening.
#[allow(clippy::too_many_arguments)]
pub fn eval_scalar_cost_and_grad_gls(
    vals: &[f64],
    jac: &[f64],
    y: &[f64],
    sqrt_weights: Option<&[f64]>,
    cov_cholesky: Option<&DMatrix<f64>>,
    loss: Loss,
    objective: &Objective,
    grad_out: &mut [f64],
) -> Result<f64> {
    let m = y.len();
    let p = grad_out.len();
    grad_out.fill(0.0);

    match objective {
        Objective::PoissonCash => {
            let c_half = 0.5 * cash_deviance_masked(vals, y, sqrt_weights)?;
            for c in 0..p {
                let col = &jac[c * m..(c + 1) * m];
                let mut g = 0.0_f64;
                for i in 0..m {
                    if let Some(sw) = sqrt_weights
                        && sw[i] <= 0.0
                    {
                        continue;
                    }
                    let f_safe = vals[i].max(POISSON_MODEL_FLOOR);
                    g += col[i] * (1.0 - y[i] / f_safe);
                }
                grad_out[c] = g;
            }
            Ok(c_half)
        }
        Objective::LeastSquares => {
            if let Some(l) = cov_cholesky {
                let diff =
                    DVector::from_iterator(m, y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi));
                let z = l
                    .solve_lower_triangular(&diff)
                    .ok_or(FitError::SingularCovariance)?;
                let j_mat = DMatrix::from_column_slice(m, p, jac);
                let jw = l
                    .solve_lower_triangular(&j_mat)
                    .ok_or(FitError::SingularCovariance)?;
                let mut cost_sum = 0.0_f64;
                for i in 0..m {
                    let (rho, rho_p) = loss.eval_rho_and_deriv(z[i] * z[i]);
                    cost_sum += rho;
                    let factor = -rho_p * z[i];
                    for c in 0..p {
                        grad_out[c] += jw[(i, c)] * factor;
                    }
                }
                return Ok(0.5 * cost_sum);
            }
            let cost = eval_scalar_cost(vals, y, sqrt_weights, loss, objective)?;
            match (sqrt_weights, loss.is_linear()) {
                (None, true) => {
                    for c in 0..p {
                        let col = &jac[c * m..(c + 1) * m];
                        let mut g = 0.0_f64;
                        for ((&jci, &fi), &yi) in col.iter().zip(vals.iter()).zip(y.iter()) {
                            g += jci * (fi - yi);
                        }
                        grad_out[c] = g;
                    }
                }
                (Some(sw), true) => {
                    for c in 0..p {
                        let col = &jac[c * m..(c + 1) * m];
                        let mut g = 0.0_f64;
                        for i in 0..m {
                            let w = sw[i] * sw[i];
                            g += (col[i] * w) * (vals[i] - y[i]);
                        }
                        grad_out[c] = g;
                    }
                }
                _ => {
                    for i in 0..m {
                        let swi = sqrt_weights.map_or(1.0, |s| s[i]);
                        let r = swi * (y[i] - vals[i]);
                        let (_, rho_p) = loss.eval_rho_and_deriv(r * r);
                        let factor = swi * swi * rho_p * (vals[i] - y[i]);
                        for c in 0..p {
                            grad_out[c] += jac[c * m + i] * factor;
                        }
                    }
                }
            }
            Ok(cost)
        }
        Objective::StudentT { nu } => {
            if let Some(l) = cov_cholesky {
                let diff =
                    DVector::from_iterator(m, y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi));
                let z = l
                    .solve_lower_triangular(&diff)
                    .ok_or(FitError::SingularCovariance)?;
                let j_mat = DMatrix::from_column_slice(m, p, jac);
                let jw = l
                    .solve_lower_triangular(&j_mat)
                    .ok_or(FitError::SingularCovariance)?;
                let mut sum = 0.0_f64;
                for i in 0..m {
                    let z2 = z[i] * z[i];
                    sum += (z2 / nu).ln_1p();
                    let factor = -(nu + 1.0) * z[i] / (nu + z2);
                    for c in 0..p {
                        grad_out[c] += jw[(i, c)] * factor;
                    }
                }
                return Ok(0.5 * (nu + 1.0) * sum);
            }
            let cost = eval_scalar_cost(vals, y, sqrt_weights, loss, objective)?;
            for i in 0..m {
                let swi = sqrt_weights.map_or(1.0, |s| s[i]);
                let r = swi * (y[i] - vals[i]);
                let factor = swi * swi * ((nu + 1.0) / (nu + r * r)) * (vals[i] - y[i]);
                for c in 0..p {
                    grad_out[c] += jac[c * m + i] * factor;
                }
            }
            Ok(cost)
        }
        Objective::NegativeBinomial { alpha } => {
            let cost = eval_scalar_cost(vals, y, sqrt_weights, loss, objective)?;
            for i in 0..m {
                if let Some(sw) = sqrt_weights
                    && sw[i] <= 0.0
                {
                    continue;
                }
                let fi = vals[i].max(POISSON_MODEL_FLOOR);
                let factor = (fi - y[i]) / (fi * (alpha * fi + 1.0));
                for c in 0..p {
                    grad_out[c] += jac[c * m + i] * factor;
                }
            }
            Ok(cost)
        }
        Objective::Binomial => {
            let cost = eval_scalar_cost(vals, y, sqrt_weights, loss, objective)?;
            for i in 0..m {
                if let Some(sw) = sqrt_weights
                    && sw[i] <= 0.0
                {
                    continue;
                }
                let ni = sqrt_weights.map_or(1.0, |s| s[i] * s[i]);
                let fi = vals[i].clamp(1e-12, 1.0 - 1e-12);
                let factor = ni * (fi - y[i]) / (fi * (1.0 - fi));
                for c in 0..p {
                    grad_out[c] += jac[c * m + i] * factor;
                }
            }
            Ok(cost)
        }
        Objective::PoissonGaussianBg { bg, bg_sigma } => {
            let cost = eval_scalar_cost(vals, y, sqrt_weights, loss, objective)?;
            for i in 0..m {
                if let Some(sw) = sqrt_weights
                    && sw[i] <= 0.0
                {
                    continue;
                }
                let yi = y[i];
                let fi = vals[i];
                let s2 = bg_sigma[i] * bg_sigma[i];
                let d = bg[i] - s2 - fi;
                let disc = (d * d + 4.0 * (s2 * yi + fi * (bg[i] - s2)))
                    .max(0.0);
                let b_hat = (0.5 * (d + disc.sqrt())).max(0.0);
                let mu = (fi + b_hat).max(POISSON_MODEL_FLOOR);
                let factor = 1.0 - yi / mu;
                for c in 0..p {
                    grad_out[c] += jac[c * m + i] * factor;
                }
            }
            Ok(cost)
        }
        Objective::PoissonWStat {
            bg_counts,
            exposure_ratio,
        } => {
            let alpha = *exposure_ratio;
            let mut cost = 0.0_f64;
            for i in 0..m {
                if let Some(sw) = sqrt_weights
                    && sw[i] <= 0.0
                {
                    continue;
                }
                let yi = y[i];
                let (cost_i, mu_s, _) = wstat_bin_profile(vals[i], yi, bg_counts[i], alpha)?;
                cost += cost_i;
                let factor = if yi > 0.0 {
                    1.0 - yi / mu_s.max(1e-300)
                } else {
                    1.0
                };
                for c in 0..p {
                    grad_out[c] += jac[c * m + i] * factor;
                }
            }
            Ok(cost)
        }
        Objective::CensoredNormal { upper_limit } => {
            let cost = eval_scalar_cost(vals, y, sqrt_weights, loss, objective)?;
            for i in 0..m {
                let swi = sqrt_weights.map_or(1.0, |s| s[i]);
                if sqrt_weights.is_some() && swi <= 0.0 {
                    continue;
                }
                let r = swi * (y[i] - vals[i]);
                let factor = if upper_limit[i] {
                    swi * neg_log_phi_and_mills(r).1
                } else {
                    -swi * r
                };
                for c in 0..p {
                    grad_out[c] += jac[c * m + i] * factor;
                }
            }
            Ok(cost)
        }
    }
}

/// Evaluate total scalar cost AND minimization gradient (data objective + MAP priors).
pub fn eval_problem_cost_and_grad<X: Copy + Send + Sync + 'static>(
    vals: &[f64],
    jac: &[f64],
    problem: &FitProblem<'_, X>,
    compiled: &CompiledModel<X>,
    scratch: &EvalScratch,
    grad_out: &mut [f64],
) -> Result<f64> {
    let data_cost = eval_scalar_cost_and_grad_gls(
        vals,
        jac,
        problem.y,
        problem.sqrt_weights,
        problem.cov_cholesky,
        problem.loss,
        &problem.objective,
        grad_out,
    )?;
    let prior_cost =
        add_priors_cost_and_grad(problem.priors, compiled.mapping(), scratch, grad_out)?;
    Ok(data_cost + prior_cost)
}

/// Assemble generalized weighted Jacobian $J_w$ and descent residual $r_w$ for ANY
/// [`Objective`], optional GLS Cholesky factor, and quadratic [`Prior`]s (rows `m..m+n_prior`).
///
/// Guarantees $J_w^T r_w = -\nabla_\phi E(\phi)$ (exact descent gradient) and
/// $J_w^T J_w$ = Gauss-Newton / IRLS / expected Fisher information matrix!
pub fn assemble_problem_weighted_system<X: Copy + Send + Sync + 'static>(
    vals: &[f64],
    jac: &[f64],
    problem: &FitProblem<'_, X>,
    compiled: &CompiledModel<X>,
    scratch: &EvalScratch,
    jw_mat: &mut DMatrix<f64>,
    rw_vec: &mut DVector<f64>,
) -> Result<f64> {
    let m = problem.y.len();
    let p = jw_mat.ncols();

    let data_cost = match &problem.objective {
        Objective::LeastSquares => {
            if let Some(l) = problem.cov_cholesky {
                let diff = DVector::from_iterator(
                    m,
                    problem.y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi),
                );
                let z = l
                    .solve_lower_triangular(&diff)
                    .ok_or(FitError::SingularCovariance)?;
                let j_mat = DMatrix::from_column_slice(m, p, jac);
                let jw = l
                    .solve_lower_triangular(&j_mat)
                    .ok_or(FitError::SingularCovariance)?;
                let mut cost_sum = 0.0_f64;
                for i in 0..m {
                    let (rho, rho_p) = problem.loss.eval_rho_and_deriv(z[i] * z[i]);
                    cost_sum += rho;
                    let w_s = rho_p.max(0.0).sqrt();
                    rw_vec[i] = w_s * z[i];
                    for c in 0..p {
                        jw_mat[(i, c)] = w_s * jw[(i, c)];
                    }
                }
                0.5 * cost_sum
            } else {
                assemble_weighted_system(
                    vals,
                    jac,
                    problem.y,
                    problem.sqrt_weights,
                    problem.loss,
                    jw_mat,
                    rw_vec,
                )
            }
        }
        Objective::PoissonCash => {
            let dev = cash_deviance_masked(vals, problem.y, problem.sqrt_weights)?;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    rw_vec[i] = 0.0;
                    for c in 0..p {
                        jw_mat[(i, c)] = 0.0;
                    }
                    continue;
                }
                let inv_sqrt_f = 1.0 / vals[i].max(POISSON_MODEL_FLOOR).sqrt();
                rw_vec[i] = (problem.y[i] - vals[i]) * inv_sqrt_f;
                for c in 0..p {
                    jw_mat[(i, c)] = jac[c * m + i] * inv_sqrt_f;
                }
            }
            0.5 * dev
        }
        Objective::StudentT { nu } => {
            if let Some(l) = problem.cov_cholesky {
                let diff = DVector::from_iterator(
                    m,
                    problem.y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi),
                );
                let z = l
                    .solve_lower_triangular(&diff)
                    .ok_or(FitError::SingularCovariance)?;
                let j_mat = DMatrix::from_column_slice(m, p, jac);
                let jw = l
                    .solve_lower_triangular(&j_mat)
                    .ok_or(FitError::SingularCovariance)?;
                let mut sum = 0.0_f64;
                for i in 0..m {
                    let z2 = z[i] * z[i];
                    sum += (z2 / nu).ln_1p();
                    let w_s = ((nu + 1.0) / (nu + z2)).sqrt();
                    rw_vec[i] = w_s * z[i];
                    for c in 0..p {
                        jw_mat[(i, c)] = w_s * jw[(i, c)];
                    }
                }
                0.5 * (nu + 1.0) * sum
            } else {
                let cost = eval_scalar_cost(
                    vals,
                    problem.y,
                    problem.sqrt_weights,
                    problem.loss,
                    &problem.objective,
                )?;
                for i in 0..m {
                    let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                    let r = swi * (problem.y[i] - vals[i]);
                    let w_s = swi * ((nu + 1.0) / (nu + r * r)).sqrt();
                    rw_vec[i] = w_s * (problem.y[i] - vals[i]);
                    for c in 0..p {
                        jw_mat[(i, c)] = w_s * jac[c * m + i];
                    }
                }
                cost
            }
        }
        Objective::NegativeBinomial { alpha } => {
            let cost = eval_scalar_cost(
                vals,
                problem.y,
                problem.sqrt_weights,
                problem.loss,
                &problem.objective,
            )?;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    rw_vec[i] = 0.0;
                    for c in 0..p {
                        jw_mat[(i, c)] = 0.0;
                    }
                    continue;
                }
                let fi = vals[i].max(POISSON_MODEL_FLOOR);
                let inv_sqrt_v = 1.0 / (fi * (alpha * fi + 1.0)).sqrt();
                rw_vec[i] = (problem.y[i] - fi) * inv_sqrt_v;
                for c in 0..p {
                    jw_mat[(i, c)] = jac[c * m + i] * inv_sqrt_v;
                }
            }
            cost
        }
        Objective::Binomial => {
            let cost = eval_scalar_cost(
                vals,
                problem.y,
                problem.sqrt_weights,
                problem.loss,
                &problem.objective,
            )?;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    rw_vec[i] = 0.0;
                    for c in 0..p {
                        jw_mat[(i, c)] = 0.0;
                    }
                    continue;
                }
                let ni = problem.sqrt_weights.map_or(1.0, |s| s[i] * s[i]);
                let fi = vals[i].clamp(1e-12, 1.0 - 1e-12);
                let w_s = (ni / (fi * (1.0 - fi))).sqrt();
                rw_vec[i] = w_s * (problem.y[i] - fi);
                for c in 0..p {
                    jw_mat[(i, c)] = w_s * jac[c * m + i];
                }
            }
            cost
        }
        Objective::PoissonGaussianBg { bg, bg_sigma } => {
            let cost = eval_scalar_cost(
                vals,
                problem.y,
                problem.sqrt_weights,
                problem.loss,
                &problem.objective,
            )?;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    rw_vec[i] = 0.0;
                    for c in 0..p {
                        jw_mat[(i, c)] = 0.0;
                    }
                    continue;
                }
                let yi = problem.y[i];
                let fi = vals[i];
                let s2 = bg_sigma[i] * bg_sigma[i];
                let d = bg[i] - s2 - fi;
                let disc = (d * d + 4.0 * (s2 * yi + fi * (bg[i] - s2)))
                    .max(0.0);
                let b_hat = (0.5 * (d + disc.sqrt())).max(0.0);
                let mu = (fi + b_hat).max(POISSON_MODEL_FLOOR);
                let eff_var = if b_hat > 0.0 { mu + s2 } else { mu };
                let fisher_sqrt = 1.0 / eff_var.sqrt();
                rw_vec[i] = ((yi - mu) / mu) / fisher_sqrt;
                for c in 0..p {
                    jw_mat[(i, c)] = jac[c * m + i] * fisher_sqrt;
                }
            }
            cost
        }
        Objective::PoissonWStat {
            bg_counts,
            exposure_ratio,
        } => {
            let alpha = *exposure_ratio;
            let a2 = alpha * alpha;
            let mut cost = 0.0_f64;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    rw_vec[i] = 0.0;
                    for c in 0..p {
                        jw_mat[(i, c)] = 0.0;
                    }
                    continue;
                }
                let yi = problem.y[i];
                let (cost_i, mu_s, b_hat) = wstat_bin_profile(vals[i], yi, bg_counts[i], alpha)?;
                cost += cost_i;
                // Schur-complement profile expected Fisher weight: 1 / (mu_s + alpha^2 * b_hat).
                let eff_var = (a2 * b_hat + mu_s).max(POISSON_MODEL_FLOOR);
                let fisher_sqrt = 1.0 / eff_var.sqrt();
                let score_i = if yi > 0.0 {
                    (yi - mu_s) / mu_s.max(1e-300)
                } else {
                    -1.0
                };
                rw_vec[i] = score_i / fisher_sqrt;
                for c in 0..p {
                    jw_mat[(i, c)] = jac[c * m + i] * fisher_sqrt;
                }
            }
            cost
        }
        Objective::CensoredNormal { upper_limit } => {
            let cost = eval_scalar_cost(
                vals,
                problem.y,
                problem.sqrt_weights,
                problem.loss,
                &problem.objective,
            )?;
            for i in 0..m {
                let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                if problem.sqrt_weights.is_some() && swi <= 0.0 {
                    rw_vec[i] = 0.0;
                    for c in 0..p {
                        jw_mat[(i, c)] = 0.0;
                    }
                    continue;
                }
                let r = swi * (problem.y[i] - vals[i]);
                if upper_limit[i] {
                    let (_, mills) = neg_log_phi_and_mills(r);
                    let h_w = (mills * (mills + r)).max(1e-12);
                    let w_s = swi * h_w.sqrt();
                    rw_vec[i] = -mills / h_w.sqrt();
                    for c in 0..p {
                        jw_mat[(i, c)] = w_s * jac[c * m + i];
                    }
                } else {
                    rw_vec[i] = r;
                    for c in 0..p {
                        jw_mat[(i, c)] = swi * jac[c * m + i];
                    }
                }
            }
            cost
        }
    };

    let prior_cost = if problem.priors.is_empty() {
        0.0
    } else {
        append_quadratic_prior_rows(
            problem.priors,
            compiled.mapping(),
            scratch,
            m,
            jw_mat,
            rw_vec,
        )?
    };
    Ok(data_cost + prior_cost)
}

/// True if all priors in `priors` are quadratic pseudo-residuals (usable in direct QR).
pub fn priors_are_quadratic(priors: &[Prior]) -> bool {
    priors.iter().all(|p| {
        matches!(
            p,
            Prior::Gaussian { .. }
                | Prior::HalfNormal { .. }
                | Prior::SmoothnessL2 { .. }
                | Prior::SmoothnessGrid2D { .. }
        )
    })
}

/// Number of extra pseudo-residual rows for quadratic priors.
pub fn prior_row_count(priors: &[Prior]) -> usize {
    count_quadratic_prior_rows(priors)
}

/// Helper to add normal equations for priors (used in non-QR paths).
pub fn add_priors_to_normal_eqs<X: Copy + Send + Sync + 'static>(
    priors: &[Prior],
    compiled: &CompiledModel<X>,
    scratch: &EvalScratch,
    h_mat: &mut DMatrix<f64>,
    rhs: &mut DVector<f64>,
) -> Result<f64> {
    add_priors_normal_equations(priors, compiled.mapping(), scratch, h_mat, rhs)
}

/// Assemble weighted Jacobian $J_w = W_{\text{eff}}^{1/2} J$ and weighted residual
/// $r_w = W_{\text{eff}}^{1/2}(y - f)$ directly (without squaring condition number via $J^T W J$),
/// returning scalar cost `0.5 * sum(rho(r_i^2))`.
pub fn assemble_weighted_system(
    vals: &[f64],
    jac: &[f64],
    y: &[f64],
    sqrt_weights: Option<&[f64]>,
    loss: Loss,
    jw_mat: &mut DMatrix<f64>,
    rw_vec: &mut DVector<f64>,
) -> f64 {
    let m = y.len();
    let p = jw_mat.ncols();
    let mut cost_sum = 0.0_f64;

    match (sqrt_weights, loss.is_linear()) {
        (None, true) => {
            for i in 0..m {
                let r = y[i] - vals[i];
                rw_vec[i] = r;
                cost_sum += r * r;
            }
            for c in 0..p {
                let col_c = &jac[c * m..(c + 1) * m];
                for i in 0..m {
                    jw_mat[(i, c)] = col_c[i];
                }
            }
        }
        (Some(sw), true) => {
            for i in 0..m {
                let r = sw[i] * (y[i] - vals[i]);
                rw_vec[i] = r;
                cost_sum += r * r;
            }
            for c in 0..p {
                let col_c = &jac[c * m..(c + 1) * m];
                for i in 0..m {
                    jw_mat[(i, c)] = sw[i] * col_c[i];
                }
            }
        }
        _ => {
            for i in 0..m {
                let swi = sqrt_weights.map_or(1.0, |s| s[i]);
                let r = swi * (y[i] - vals[i]);
                let (rho, rho_p) = loss.eval_rho_and_deriv(r * r);
                cost_sum += rho;
                let w_sqrt = swi * rho_p.max(0.0).sqrt();
                rw_vec[i] = w_sqrt * (y[i] - vals[i]);
                for c in 0..p {
                    jw_mat[(i, c)] = w_sqrt * jac[c * m + i];
                }
            }
        }
    }

    0.5 * cost_sum
}

/// Assemble Gauss-Newton normal equations (`H = J^T W J`, `rhs = J^T W (y - f)`)
/// and return scalar cost `0.5 * sum(rho(r^2))`.
pub fn assemble_normal_equations(
    vals: &[f64],
    jac: &[f64],
    y: &[f64],
    sqrt_weights: Option<&[f64]>,
    loss: Loss,
    h_mat: &mut DMatrix<f64>,
    rhs: &mut DVector<f64>,
) -> f64 {
    let m = y.len();
    let p = rhs.len();
    h_mat.fill(0.0);
    rhs.fill(0.0);

    let mut cost_sum = 0.0_f64;

    match (sqrt_weights, loss.is_linear()) {
        // Dedicated unweighted OLS fast path (zero weight multiplications)
        (None, true) => {
            for i in 0..m {
                let r = y[i] - vals[i];
                cost_sum += r * r;
            }
            for c in 0..p {
                let col_c = &jac[c * m..(c + 1) * m];
                let mut g = 0.0;
                for ((&jci, &yi), &fi) in col_c.iter().zip(y.iter()).zip(vals.iter()) {
                    g += jci * (yi - fi);
                }
                rhs[c] = g;

                for k in c..p {
                    let col_k = &jac[k * m..(k + 1) * m];
                    let mut h = 0.0;
                    for (&jci, &jki) in col_c.iter().zip(col_k.iter()) {
                        h += jci * jki;
                    }
                    h_mat[(c, k)] = h;
                    h_mat[(k, c)] = h;
                }
            }
        }
        (Some(sw), true) => {
            for i in 0..m {
                let r = sw[i] * (y[i] - vals[i]);
                cost_sum += r * r;
            }
            for c in 0..p {
                let col_c = &jac[c * m..(c + 1) * m];
                let mut g = 0.0;
                for i in 0..m {
                    let w = sw[i] * sw[i];
                    g += (col_c[i] * w) * (y[i] - vals[i]);
                }
                rhs[c] = g;

                for k in c..p {
                    let col_k = &jac[k * m..(k + 1) * m];
                    let mut h = 0.0;
                    for i in 0..m {
                        let w = sw[i] * sw[i];
                        h += (col_c[i] * w) * col_k[i];
                    }
                    h_mat[(c, k)] = h;
                    h_mat[(k, c)] = h;
                }
            }
        }
        _ => {
            for i in 0..m {
                let swi = sqrt_weights.map_or(1.0, |s| s[i]);
                let r = swi * (y[i] - vals[i]);
                let (rho, rho_p) = loss.eval_rho_and_deriv(r * r);
                cost_sum += rho;
                let w_eff = swi * swi * rho_p;
                let wr = w_eff * (y[i] - vals[i]);

                for c in 0..p {
                    let jci = jac[c * m + i];
                    rhs[c] += jci * wr;
                    let jci_w = jci * w_eff;
                    for k in c..p {
                        h_mat[(c, k)] += jci_w * jac[k * m + i];
                    }
                }
            }
            for c in 0..p {
                for k in (c + 1)..p {
                    h_mat[(k, c)] = h_mat[(c, k)];
                }
            }
        }
    }

    0.5 * cost_sum
}

/// Assemble expected Fisher Information Matrix `F` and Poisson score vector,
/// skipping any bin masked with `sw[i] <= 0.0`.
pub fn assemble_poisson_fisher_masked(
    vals: &[f64],
    jac: &[f64],
    y: &[f64],
    sqrt_weights: Option<&[f64]>,
    f_mat: &mut DMatrix<f64>,
    score: &mut DVector<f64>,
) -> Result<f64> {
    let m = y.len();
    let p = score.len();
    let deviance = cash_deviance_masked(vals, y, sqrt_weights)?;
    f_mat.fill(0.0);
    score.fill(0.0);

    for c in 0..p {
        let col_c = &jac[c * m..(c + 1) * m];
        let mut g = 0.0_f64;
        for i in 0..m {
            if let Some(sw) = sqrt_weights
                && sw[i] <= 0.0
            {
                continue;
            }
            let inv_f = 1.0 / vals[i].max(POISSON_MODEL_FLOOR);
            g += (col_c[i] * inv_f) * (y[i] - vals[i]);
        }
        score[c] = g;

        for k in c..p {
            let col_k = &jac[k * m..(k + 1) * m];
            let mut h = 0.0_f64;
            for i in 0..m {
                if let Some(sw) = sqrt_weights
                    && sw[i] <= 0.0
                {
                    continue;
                }
                let inv_f = 1.0 / vals[i].max(POISSON_MODEL_FLOOR);
                h += (col_c[i] * inv_f) * col_k[i];
            }
            f_mat[(c, k)] = h;
            f_mat[(k, c)] = h;
        }
    }

    Ok(0.5 * deviance)
}

/// Assemble Schur-complement profile expected Fisher Information Matrix `F` and score
/// vector for [`Objective::PoissonWStat`], skipping any bin masked with `sw[i] <= 0.0`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_wstat_fisher_masked(
    vals: &[f64],
    jac: &[f64],
    y: &[f64],
    bg_counts: &[f64],
    exposure_ratio: f64,
    sqrt_weights: Option<&[f64]>,
    f_mat: &mut DMatrix<f64>,
    score: &mut DVector<f64>,
) -> Result<f64> {
    let m = y.len();
    let p = score.len();
    let a2 = exposure_ratio * exposure_ratio;
    f_mat.fill(0.0);
    score.fill(0.0);
    let mut cost = 0.0_f64;

    for i in 0..m {
        if let Some(sw) = sqrt_weights
            && sw[i] <= 0.0
        {
            continue;
        }
        let yi = y[i];
        let (cost_i, mu_s, b_hat) = wstat_bin_profile(vals[i], yi, bg_counts[i], exposure_ratio)?;
        cost += cost_i;
        let inv_eff_var = 1.0 / (a2 * b_hat + mu_s).max(POISSON_MODEL_FLOOR);
        let score_i = if yi > 0.0 {
            (yi - mu_s) / mu_s.max(1e-300)
        } else {
            -1.0
        };
        for c in 0..p {
            let jci = jac[c * m + i];
            score[c] += jci * score_i;
            let jci_w = jci * inv_eff_var;
            for k in c..p {
                f_mat[(c, k)] += jci_w * jac[k * m + i];
            }
        }
    }
    for c in 0..p {
        for k in (c + 1)..p {
            f_mat[(k, c)] = f_mat[(c, k)];
        }
    }

    Ok(cost)
}

/// Scale-invariant MINPACK gradient cosine infinity-norm:
/// $\max_j \frac{|g_j|}{\|J_{\cdot j}\|_2 \, \sqrt{2 \cdot \text{cost}}}$.
///
/// Invariant to arbitrary data and parameter rescalings ($10^{-15} \dots 10^{+15}$).
#[inline]
pub fn scaled_gradient_cos_norm(grad: &[f64], h_mat: &DMatrix<f64>, cost: f64) -> f64 {
    if cost <= 1e-300 {
        let mut max_g = 0.0_f64;
        for (j, &gj) in grad.iter().enumerate() {
            let col_norm = h_mat[(j, j)].max(0.0).sqrt().max(1.0);
            max_g = max_g.max(gj.abs() / col_norm);
        }
        return max_g;
    }
    let r_norm = (2.0 * cost).sqrt();
    let mut max_cos = 0.0_f64;
    for (j, &gj) in grad.iter().enumerate() {
        let col_norm = h_mat[(j, j)].max(0.0).sqrt();
        if col_norm > 1e-300 {
            let cos_j = gj.abs() / (col_norm * r_norm);
            max_cos = max_cos.max(cos_j);
        }
    }
    max_cos
}

/// Component-wise relative parameter step convergence test.
#[inline]
pub fn is_step_converged(dphi: &[f64], phi: &[f64], xtol: f64) -> bool {
    dphi.iter()
        .zip(phi.iter())
        .all(|(&dp, &pv)| dp.abs() <= xtol * (pv.abs() + xtol))
}

/// Robust residual variance scale factor ($s^2$) using the Median Absolute Deviation
/// ($s = 1.4826 \cdot \text{MAD}$ of weighted residuals) so gross outliers do not
/// inflate parameter standard errors under non-linear robust losses.
fn robust_variance_scale(
    vals: &[f64],
    y: &[f64],
    sqrt_weights: Option<&[f64]>,
    robust_cost: f64,
    resid_dof: f64,
) -> f64 {
    if resid_dof <= 0.0 {
        return 1.0;
    }
    let mut abs_res: Vec<f64> = sqrt_weights.map_or_else(
        || (0..y.len()).map(|i| (y[i] - vals[i]).abs()).collect(),
        |sw| {
            (0..y.len())
                .filter(|&i| sw[i] > 0.0)
                .map(|i| (sw[i] * (y[i] - vals[i])).abs())
                .collect()
        },
    );
    let n_active = abs_res.len();
    if n_active < 4 {
        return (2.0 * robust_cost) / resid_dof;
    }
    abs_res.sort_by(f64::total_cmp);
    let med = if n_active % 2 == 1 {
        abs_res[n_active / 2]
    } else {
        0.5 * (abs_res[n_active / 2 - 1] + abs_res[n_active / 2])
    };
    let sigma_mad = 1.482_602_218_505_602 * med;
    // Correct finite-sample degrees of freedom n_active / resid_dof
    let s2_mad = (sigma_mad * sigma_mad) * (n_active as f64) / resid_dof;
    if s2_mad > 0.0 {
        s2_mad
    } else {
        (2.0 * robust_cost) / resid_dof
    }
}

/// Precomputed $p \times p$ normal equations for sparse report construction without
/// allocating a dense $m \times p$ Jacobian matrix.
pub struct PrecomputedGram {
    /// Total normal matrix $H = J_{\text{data}}^T J_{\text{data}} + H_{\text{prior}}$.
    pub h_full: DMatrix<f64>,
    /// Data-only normal matrix $J_{\text{data}}^T J_{\text{data}}$ when priors are active.
    pub h_data: Option<DMatrix<f64>>,
    /// Total objective cost (data + priors) at the converged solution.
    pub total_cost: f64,
}

/// Build a complete [`FitReport<X>`] at converged latent vector `phi`,
/// computing equilibrated SVD covariance (either Gauss-Newton or Fisher Information),
/// correlation matrix, delta-method derived quantities, and AIC/AICc/BIC/$R^2$.
#[allow(clippy::too_many_arguments)]
pub fn build_report<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    problem: &FitProblem<'_, X>,
    scratch: &mut EvalScratch,
    phi: Vec<f64>,
    niter: usize,
    nfev: usize,
    njev: usize,
    termination: TerminationReason,
) -> Result<FitReport<X>> {
    build_report_with_gram(
        compiled,
        problem,
        scratch,
        phi,
        niter,
        nfev,
        njev,
        termination,
        None,
    )
}

/// Invert a diagonally equilibrated symmetric Gram matrix via $O(p^3/3)$ Cholesky when
/// well-conditioned SPD (`l_min > 1e-6`), falling back to symmetric eigendecomposition
/// (with `1e-13 * ev_max` truncation) when near-singular or rank-deficient.
fn invert_scaled_gram_fast(h_scaled: DMatrix<f64>, p: usize) -> (f64, DMatrix<f64>) {
    if let Some(chol) = nalgebra::Cholesky::new(h_scaled.clone()) {
        let l_dirty = chol.l_dirty();
        let mut l_min = f64::INFINITY;
        for i in 0..p {
            l_min = l_min.min(l_dirty[(i, i)]);
        }
        if l_min.is_finite() && l_min > 1e-6 {
            let c_inv = chol.inverse();
            if c_inv.iter().all(|v| v.is_finite()) {
                let norm_h = (0..p)
                    .map(|r| (0..p).map(|c| h_scaled[(r, c)].abs()).sum::<f64>())
                    .fold(0.0_f64, f64::max);
                let norm_inv = (0..p)
                    .map(|r| (0..p).map(|c| c_inv[(r, c)].abs()).sum::<f64>())
                    .fold(0.0_f64, f64::max);
                let cond_est = (norm_h * norm_inv).max(1.0).sqrt();
                return (cond_est, c_inv);
            }
        }
    }
    let eig = h_scaled.symmetric_eigen();
    let ev_max = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let ev_min = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let cond = if ev_min > 0.0 {
        (ev_max / ev_min).sqrt()
    } else {
        f64::INFINITY
    };
    let tol = ev_max * 1e-13;
    let inv_ev = DVector::from_iterator(
        p,
        eig.eigenvalues
            .iter()
            .map(|&ev| if ev > tol { 1.0 / ev } else { 0.0 }),
    );
    let c_mat = &eig.eigenvectors * DMatrix::from_diagonal(&inv_ev) * eig.eigenvectors.transpose();
    (cond, c_mat)
}

/// Build a [`FitReport<X>`] optionally reusing a precomputed $p \times p$ [`PrecomputedGram`]
/// (used by [`SparseLm`](crate::solvers::SparseLm) to avoid allocating any dense $m \times p$ matrix).
#[allow(clippy::too_many_arguments)]
pub fn build_report_with_gram<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    problem: &FitProblem<'_, X>,
    scratch: &mut EvalScratch,
    phi: Vec<f64>,
    niter: usize,
    nfev: usize,
    njev: usize,
    termination: TerminationReason,
    precomputed: Option<PrecomputedGram>,
) -> Result<FitReport<X>> {
    let m = problem.x.len();
    let p = compiled.n_free();
    let n_total = compiled.n_total_params();

    let (total_cost, h_data, condition_number, mut cov_phi) = if let Some(gram) = precomputed {
        // Evaluate model values and decode physical parameters + M_jac without touching reg_jacs.
        let _ = compiled.eval(scratch, problem.x, &phi)?;
        compiled.mapping.decode_values_and_jacobian(
            &phi,
            &mut scratch.theta[..n_total],
            &mut scratch.m_jac[..n_total * p],
            &mut scratch.tie_dual[..compiled.mapping.max_tie_arity.max(1)],
        );
        if !gram.h_full.iter().all(|v| v.is_finite()) {
            return Err(FitError::NonFiniteEvaluation);
        }
        let mut d_inv = vec![1.0_f64; p];
        for j in 0..p {
            let dj = gram.h_full[(j, j)].max(0.0).sqrt();
            if dj.is_finite() && dj > 1e-30 {
                d_inv[j] = 1.0 / dj;
            }
        }
        let mut h_scaled = gram.h_full;
        for r in 0..p {
            for c in 0..p {
                h_scaled[(r, c)] *= d_inv[r] * d_inv[c];
            }
        }
        if !h_scaled.iter().all(|v| v.is_finite()) {
            return Err(FitError::NonFiniteEvaluation);
        }
        let (cond, mut c_mat) = invert_scaled_gram_fast(h_scaled, p);
        for r in 0..p {
            for c in 0..p {
                c_mat[(r, c)] *= d_inv[r] * d_inv[c];
            }
        }
        (gram.total_cost, gram.h_data, cond, c_mat)
    } else {
        let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
        let vals = &scratch.reg_vals[..m];
        let jac = &scratch.reg_jacs[..m * p];

        let quad_priors = priors_are_quadratic(problem.priors);
        let n_prior_rows = if quad_priors {
            prior_row_count(problem.priors)
        } else {
            0
        };
        let mut jw_mat = DMatrix::<f64>::zeros(m + n_prior_rows, p);
        let mut rw_vec = DVector::<f64>::zeros(m + n_prior_rows);
        let tc = if quad_priors {
            assemble_problem_weighted_system(
                vals,
                jac,
                problem,
                compiled,
                scratch,
                &mut jw_mat,
                &mut rw_vec,
            )?
        } else {
            let no_prior_problem = FitProblem {
                priors: &[],
                ..problem.clone()
            };
            let c_data = assemble_problem_weighted_system(
                vals,
                jac,
                &no_prior_problem,
                compiled,
                scratch,
                &mut jw_mat,
                &mut rw_vec,
            )?;
            c_data + eval_priors_cost(problem.priors, compiled.mapping(), scratch)?
        };

        // W5: For StudentT { nu }, replace data rows 0..m of jw_mat with exact expected Fisher
        // information rows sqrt((nu + 1) / (nu + 3)) * J_w0 before inverting for covariance.
        if let Objective::StudentT { nu } = problem.objective {
            let fisher_scale = ((nu + 1.0) / (nu + 3.0)).sqrt();
            if let Some(l) = problem.cov_cholesky {
                let j_mat = DMatrix::from_column_slice(m, p, jac);
                if let Some(jw0) = l.solve_lower_triangular(&j_mat) {
                    for i in 0..m {
                        for c in 0..p {
                            jw_mat[(i, c)] = fisher_scale * jw0[(i, c)];
                        }
                    }
                }
            } else {
                for i in 0..m {
                    let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                    let w = fisher_scale * swi;
                    for c in 0..p {
                        jw_mat[(i, c)] = w * jac[c * m + i];
                    }
                }
            }
        }

        let hd = if problem.priors.is_empty() {
            None
        } else {
            let j_data = jw_mat.rows(0, m);
            Some(j_data.transpose() * j_data)
        };

        let (cond, c_phi) = if quad_priors {
            if !jw_mat.iter().all(|v| v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }
            let mut d_inv = vec![1.0_f64; p];
            let n_rows = jw_mat.nrows();
            for j in 0..p {
                let max_abs = (0..n_rows).fold(0.0_f64, |acc, i| acc.max(jw_mat[(i, j)].abs()));
                if max_abs > 0.0 {
                    let scaled_sq: f64 = (0..n_rows)
                        .map(|i| {
                            let t = jw_mat[(i, j)] / max_abs;
                            t * t
                        })
                        .sum();
                    let sqrt_sq = scaled_sq.sqrt();
                    let col_norm = max_abs * sqrt_sq;
                    if col_norm > 1e-30 {
                        d_inv[j] = if col_norm.is_finite() {
                            1.0 / col_norm
                        } else {
                            (1.0 / max_abs) / sqrt_sq
                        };
                        for i in 0..n_rows {
                            jw_mat[(i, j)] = (jw_mat[(i, j)] / max_abs) / sqrt_sq;
                        }
                    }
                }
            }
            if !jw_mat.iter().all(|v| v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }
            // Fast Cholesky inverse on equilibrated Gram matrix J^T J for medium/large well-conditioned
            // problems (p >= 12), falling back to thin SVD whenever near-singular (l_min <= 1e-5).
            let fast_chol = if p >= 12 {
                let h_scaled = jw_mat.transpose() * &jw_mat;
                nalgebra::Cholesky::new(h_scaled.clone()).and_then(|chol| {
                    let l_dirty = chol.l_dirty();
                    let mut l_min = f64::INFINITY;
                    for i in 0..p {
                        l_min = l_min.min(l_dirty[(i, i)]);
                    }
                    if l_min.is_finite() && l_min > 1e-5 {
                        let mut c_mat = chol.inverse();
                        if c_mat.iter().all(|v| v.is_finite()) {
                            let norm_h = (0..p)
                                .map(|r| (0..p).map(|c| h_scaled[(r, c)].abs()).sum::<f64>())
                                .fold(0.0_f64, f64::max);
                            let norm_inv = (0..p)
                                .map(|r| (0..p).map(|c| c_mat[(r, c)].abs()).sum::<f64>())
                                .fold(0.0_f64, f64::max);
                            let cond_est = (norm_h * norm_inv).max(1.0).sqrt();
                            for r in 0..p {
                                for c in 0..p {
                                    c_mat[(r, c)] *= d_inv[r] * d_inv[c];
                                }
                            }
                            return Some((cond_est, c_mat));
                        }
                    }
                    None
                })
            } else {
                None
            };
            if let Some((cond_est, c_mat)) = fast_chol {
                (cond_est, c_mat)
            } else {
                let svd = jw_mat.svd(false, true);
                let s = &svd.singular_values;
                let s_max = s.iter().copied().fold(0.0_f64, f64::max);
                let s_min = s.iter().copied().fold(f64::INFINITY, f64::min);
                let cond = if s_min > 0.0 {
                    s_max / s_min
                } else {
                    f64::INFINITY
                };

                let c_phi = if let Some(vt) = &svd.v_t {
                    let tol = s_max * 1e-13;
                    let s_inv2 = DVector::from_iterator(
                        s.len(),
                        s.iter()
                            .map(|&sv| if sv > tol { 1.0 / (sv * sv) } else { 0.0 }),
                    );
                    let mut c_mat = vt.transpose() * DMatrix::from_diagonal(&s_inv2) * vt;
                    for r in 0..p {
                        for c in 0..p {
                            c_mat[(r, c)] *= d_inv[r] * d_inv[c];
                        }
                    }
                    c_mat
                } else {
                    return Err(FitError::SingularCovariance);
                };
                (cond, c_phi)
            }
        } else {
            let mut h_full = jw_mat.transpose() * &jw_mat;
            let mut dummy_rhs = DVector::<f64>::zeros(p);
            let _ = crate::prior::add_priors_covariance_hessian(
                problem.priors,
                compiled.mapping(),
                scratch,
                &mut h_full,
                &mut dummy_rhs,
            )?;
            if !h_full.iter().all(|v| v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }
            let mut d_inv = vec![1.0_f64; p];
            for j in 0..p {
                let dj = h_full[(j, j)].max(0.0).sqrt();
                if dj.is_finite() && dj > 1e-30 {
                    d_inv[j] = 1.0 / dj;
                }
            }
            let mut h_scaled = h_full;
            for r in 0..p {
                for c in 0..p {
                    h_scaled[(r, c)] *= d_inv[r] * d_inv[c];
                }
            }
            if !h_scaled.iter().all(|v| v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }
            let eig = h_scaled.symmetric_eigen();
            let ev_max = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
            let ev_min = eig
                .eigenvalues
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let cond = if ev_min > 0.0 {
                (ev_max / ev_min).sqrt()
            } else {
                f64::INFINITY
            };
            let tol = ev_max * 1e-13;
            let inv_ev = DVector::from_iterator(
                p,
                eig.eigenvalues
                    .iter()
                    .map(|&ev| if ev > tol { 1.0 / ev } else { 0.0 }),
            );
            let mut c_mat =
                &eig.eigenvectors * DMatrix::from_diagonal(&inv_ev) * eig.eigenvectors.transpose();
            for r in 0..p {
                for c in 0..p {
                    c_mat[(r, c)] *= d_inv[r] * d_inv[c];
                }
            }
            (cond, c_mat)
        };
        (tc, hd, cond, c_phi)
    };
    let vals = &scratch.reg_vals[..m];
    let data_cost = eval_scalar_cost_gls(
        vals,
        problem.y,
        problem.sqrt_weights,
        problem.cov_cholesky,
        problem.loss,
        &problem.objective,
    )?;
    let stat_for_info = if matches!(problem.objective, Objective::LeastSquares) {
        None
    } else {
        Some(2.0 * data_cost)
    };

    // Raw RSS, weighted chi-square (or GLS quadratic form / likelihood deviance), and R^2
    let mut n_active = 0_usize;
    let mut y_sum = 0.0_f64;
    for i in 0..m {
        let is_active = problem.sqrt_weights.is_none_or(|s| s[i] > 0.0);
        if is_active {
            n_active += 1;
            y_sum += problem.y[i];
        }
    }
    let y_mean = if n_active > 0 {
        y_sum / (n_active as f64)
    } else {
        0.0
    };
    let mut rss = 0.0_f64;
    let mut chisq = 0.0_f64;
    let mut ss_tot = 0.0_f64;
    for i in 0..m {
        let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
        if problem.sqrt_weights.is_some() && swi <= 0.0 {
            continue;
        }
        let diff = problem.y[i] - vals[i];
        rss += diff * diff;
        let wr = swi * diff;
        chisq += wr * wr;
        let dy = problem.y[i] - y_mean;
        ss_tot += dy * dy;
    }
    if let Some(l) = problem.cov_cholesky {
        let diff = DVector::from_iterator(
            m,
            problem.y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi),
        );
        if let Some(z) = l.solve_lower_triangular(&diff) {
            chisq = z.norm_squared();
        }
    }

    let primary_stat = stat_for_info.unwrap_or(chisq);
    let objective_cost = 2.0 * total_cost;

    let effective_dof = h_data.as_ref().map_or(p as f64, |hd| {
        let mut tr = 0.0_f64;
        for r in 0..p {
            for c in 0..p {
                tr += cov_phi[(r, c)] * hd[(r, c)];
            }
        }
        tr.clamp(0.0, (p as f64).min(n_active as f64))
    });

    let penalized = !problem.priors.is_empty();
    let eff_resid_dof = if penalized {
        ((n_active as f64) - effective_dof).max(0.0)
    } else {
        (n_active.saturating_sub(p)) as f64
    };
    let has_resid_dof = if penalized {
        eff_resid_dof > 1e-6
    } else {
        n_active > p
    };
    let dof = if penalized {
        if has_resid_dof {
            (eff_resid_dof.round() as usize).max(1)
        } else {
            0
        }
    } else {
        n_active.saturating_sub(p)
    };
    let reduced_chisq = if has_resid_dof {
        Some(primary_stat / eff_resid_dof)
    } else {
        None
    };

    // For non-LeastSquares likelihood objectives, inverse Fisher information is already properly scaled.
    // Under MAP/smoothness priors, use continuous `eff_resid_dof = N - EDF` for all p (avoiding
    // any discontinuity between p = N - 1 and p >= N).
    let mut var_scale = 1.0_f64;
    if problem.objective == Objective::LeastSquares && problem.scale_covar && has_resid_dof {
        let s2 = if problem.loss.is_linear() {
            primary_stat / eff_resid_dof
        } else {
            robust_variance_scale(
                vals,
                problem.y,
                problem.sqrt_weights,
                data_cost,
                eff_resid_dof,
            )
        };
        var_scale = s2;
        cov_phi *= s2;
    }

    // Physical parameter covariance: Sigma_theta = M * Sigma_phi * M^T
    let mut m_mat = DMatrix::<f64>::zeros(n_total, p);
    for c in 0..p {
        for r in 0..n_total {
            m_mat[(r, c)] = scratch.m_jac[c * n_total + r];
        }
    }
    let mut covariance = &m_mat * &cov_phi * m_mat.transpose();
    for r in 0..n_total {
        covariance[(r, r)] = covariance[(r, r)].max(0.0);
        for c in 0..r {
            let avg = 0.5 * (covariance[(r, c)] + covariance[(c, r)]);
            covariance[(r, c)] = avg;
            covariance[(c, r)] = avg;
        }
    }

    let mut correlation = DMatrix::<f64>::zeros(n_total, n_total);
    for i in 0..n_total {
        let si = covariance[(i, i)].max(0.0).sqrt();
        for j in 0..n_total {
            let sj = covariance[(j, j)].max(0.0).sqrt();
            correlation[(i, j)] = if si > 0.0 && sj > 0.0 {
                (covariance[(i, j)] / (si * sj)).clamp(-1.0, 1.0)
            } else if i == j {
                1.0
            } else {
                0.0
            };
        }
    }

    let mut params = compiled.source_params.clone();
    let mut uncertainties = BTreeMap::new();
    for (idx, name) in compiled.mapping.names.iter().enumerate() {
        let val = scratch.theta[idx];
        let err = covariance[(idx, idx)].max(0.0).sqrt();
        if let Ok(entry) = params.get_mut(name.as_str()) {
            entry.value = val;
        } else {
            params.upsert(crate::params::Parameter::new(name.clone(), val));
        }
        uncertainties.insert(name.clone(), err);
    }

    let derived = compiled.compute_derived_values(&scratch.theta, &covariance);

    let mf = (n_active.max(1)) as f64;
    let edf = if penalized { effective_dof } else { p as f64 };
    let r_squared = if ss_tot > 0.0 {
        1.0 - (rss / ss_tot)
    } else {
        1.0
    };
    let adj_r_squared = if has_resid_dof && n_active > 1 {
        Some(1.0 - (1.0 - r_squared) * ((n_active - 1) as f64) / eff_resid_dof)
    } else {
        None
    };
    // Penalized / nonparametric information criteria use effective degrees of freedom `edf`
    // in place of raw parameter count `p`; see Eilers & Marx (1996, Stat. Sci. 11(2), 89-121,
    // https://doi.org/10.1214/ss/1038425655) and Hurvich, Simonoff & Tsai (1998, JRSS-B 60(2),
    // 271-293, https://doi.org/10.1111/1467-9868.00125).
    let (aic, bic, kf_info) = match problem.objective {
        Objective::LeastSquares if problem.scale_covar => {
            // Estimated residual variance adds 1 parameter (K = edf + 1).
            let kf = edf + 1.0;
            let safe_stat = (primary_stat / mf).max(1e-300);
            (
                mf * safe_stat.ln() + 2.0 * kf,
                mf * safe_stat.ln() + kf * mf.ln(),
                kf,
            )
        }
        Objective::LeastSquares => {
            // Known-variance WLS / GLS: -2 ln L = chi^2 + const (K = edf).
            (
                2.0f64 * edf + primary_stat,
                edf * mf.ln() + primary_stat,
                edf,
            )
        }
        Objective::StudentT { nu } => {
            // Include exact Student-t log-normalizing constant so AIC/BIC are comparable across nu.
            let log_norm = 0.5_f64 * (std::f64::consts::PI * nu).ln() + statrs::function::gamma::ln_gamma(0.5 * nu)
                    - statrs::function::gamma::ln_gamma(0.5 * (nu + 1.0));
            let neg2_ll = (2.0 * mf) * log_norm + primary_stat;
            (
                2.0f64 * edf + neg2_ll,
                edf * mf.ln() + neg2_ll,
                edf,
            )
        }
        _ => (
            2.0f64 * edf + primary_stat,
            edf * mf.ln() + primary_stat,
            edf,
        ),
    };
    let aicc = if (n_active as f64) > kf_info + 1.0 + 1e-9 {
        Some(aic + (2.0 * kf_info * (kf_info + 1.0)) / ((n_active as f64) - kf_info - 1.0))
    } else {
        None
    };

    let at_boundary = compiled.mapping.boundary_pinned_names(&phi);
    let p_value = crate::report::compute_gof_p_value(
        primary_stat,
        dof,
        problem.scale_covar,
        &problem.objective,
        problem.loss,
    );

    let active_mask = problem.sqrt_weights.and_then(|sw| {
        sw.iter()
            .any(|&w| w <= 0.0)
            .then(|| sw.iter().map(|&w| w > 0.0).collect())
    });

    if !total_cost.is_finite()
        || !data_cost.is_finite()
        || !objective_cost.is_finite()
        || !rss.is_finite()
        || !primary_stat.is_finite()
        || !effective_dof.is_finite()
        || !var_scale.is_finite()
        || condition_number.is_nan()
        || reduced_chisq.is_some_and(|v| !v.is_finite())
        || p_value.is_some_and(|v| !v.is_finite())
        || !r_squared.is_finite()
        || adj_r_squared.is_some_and(|v| !v.is_finite())
        || !aic.is_finite()
        || !bic.is_finite()
        || aicc.is_some_and(|v| !v.is_finite())
        || phi.iter().any(|v| !v.is_finite())
        || scratch.theta[..n_total].iter().any(|v| !v.is_finite())
        || scratch.m_jac[..n_total * p].iter().any(|v| !v.is_finite())
        || cov_phi.iter().any(|v| !v.is_finite())
        || covariance.iter().any(|v| !v.is_finite())
        || correlation.iter().any(|v| !v.is_finite())
        || derived
            .values()
            .any(|dv| !dv.value.is_finite() || !dv.stderr.is_finite())
    {
        return Err(FitError::NonFiniteEvaluation);
    }

    Ok(FitReport {
        compiled: compiled.clone(),
        phi,
        cov_phi,
        scale_covar: problem.scale_covar,
        var_scale,
        is_unweighted: problem.sqrt_weights.is_none() && problem.cov_cholesky.is_none(),
        loss: problem.loss,
        priors: problem.priors.to_vec(),
        objective: problem.objective.clone(),
        n_active,
        active_mask,
        objective_cost,
        params,
        param_names: compiled.mapping.names.clone(),
        uncertainties,
        derived,
        covariance,
        correlation,
        condition_number,
        rss,
        chisq: primary_stat,
        reduced_chisq,
        dof,
        effective_dof,
        p_value,
        r_squared,
        adj_r_squared,
        aic,
        aicc,
        bic,
        niter,
        nfev: nfev + 1,
        njev: njev + 1,
        termination,
        at_boundary,
        cost_history: Vec::new(),
        covariance_mode: crate::solver::CovarianceMode::Conditional,
    })
}

/// Relative distance to a bound below which [`unconstrained_covariance_report`] treats a
/// parameter as sitting exactly on it.
const BOUND_SNAP_RTOL: f64 = 1e-10;

/// Rebuild `report` on a bound-free tape at the same solution, so the covariance is the
/// inverse information matrix in physical parameter units (bounds ignored).
///
/// Returns `Ok(None)` when no free parameter has a finite bound (both modes coincide).
/// The returned report keeps the original `params` (with bounds), `at_boundary`,
/// iteration counts, termination reason and cost history; its tape, latent vector and
/// `cov_phi` are those of the bound-free tape, so prediction bands stay consistent.
pub fn unconstrained_covariance_report<X: Copy + Send + Sync + 'static>(
    report: &FitReport<X>,
    problem: &FitProblem<'_, X>,
) -> Result<Option<FitReport<X>>> {
    let mapping = &report.compiled.mapping;
    let mut any_bound = false;
    let mut phi = Vec::with_capacity(mapping.free_to_param.len());
    for &param_idx in &mapping.free_to_param {
        let name = &mapping.names[param_idx];
        let entry = report
            .params
            .get(name.as_str())
            .ok_or_else(|| FitError::UnknownParameter(name.clone()))?;
        any_bound |= entry.min.is_finite() || entry.max.is_finite();
        let mut value = entry.value;
        // Latent solvers approach a bound asymptotically (e.g. a tail fraction of 1e-30
        // for a bound at 0). Evaluate the information matrix exactly at the bound so that
        // parameters made unidentifiable by it (e.g. a tail slope when the tail fraction is
        // 0) give exactly-zero Jacobian columns and drop out of the pseudo-inverse instead
        // of being amplified from round-off-sized columns.
        for bound in [entry.min, entry.max] {
            if bound.is_finite() && (value - bound).abs() <= BOUND_SNAP_RTOL * bound.abs().max(1.0)
            {
                value = bound;
            }
        }
        phi.push(value);
    }
    if !any_bound {
        return Ok(None);
    }

    let raw_compiled = report.compiled.with_unbounded_free_params(phi.clone());

    let mut cov_problem = problem.clone();
    cov_problem.scale_covar = report.scale_covar;
    cov_problem.callback = None;
    cov_problem.record_history = false;
    let mut scratch = EvalScratch::new(&raw_compiled, problem.x.len());
    let mut raw = build_report(
        &raw_compiled,
        &cov_problem,
        &mut scratch,
        phi,
        report.niter,
        report.nfev,
        report.njev,
        report.termination,
    )?;
    // Restore original user bounds metadata while preserving the snapped parameter values
    // stored in `raw.phi` so `report.value(id)` and `report.eval(x)` stay identical to
    // machine precision.
    for (name, orig) in report.params.iter() {
        if let Ok(entry) = raw.params.get_mut(name) {
            entry.min = orig.min;
            entry.max = orig.max;
        }
    }
    raw.compiled.source_params = raw.params.clone();
    raw.nfev = report.nfev;
    raw.njev = report.njev;
    raw.at_boundary.clone_from(&report.at_boundary);
    raw.cost_history.clone_from(&report.cost_history);
    raw.covariance_mode = crate::solver::CovarianceMode::Unconstrained;
    Ok(Some(raw))
}

/// Finalize a [`FitReport`] produced by a physical-space box-constrained solver
/// ([`Trf`](crate::solvers::Trf) or [`LbfgsB`](crate::solvers::LbfgsB)):
/// 1. Restores original `min`/`max` bounds on `report.params` and `report.compiled.source_params`.
/// 2. Records exact boundary hits in `report.at_boundary`.
/// 3. Projects `report.cov_phi` onto the inactive-bound subspace for any KKT-active
///    box constraints (where a parameter is at `lo[j]` with `g_min[j] > 0` or at `hi[j]`
///    with `g_min[j] < 0`), then recomputes `covariance`, `uncertainties`, `correlation`,
///    and `derived` standard errors.
#[allow(clippy::too_many_arguments)]
pub fn finalize_box_constrained_report<X: Copy + Send + Sync + 'static>(
    report: &mut FitReport<X>,
    free_names: &[String],
    lo: &[f64],
    hi: &[f64],
    x: &[f64],
    g_min: &[f64],
    scratch: &EvalScratch,
) {
    let mut pinned = Vec::new();
    let mut active_cols = Vec::new();

    for (j, name) in free_names.iter().enumerate() {
        if let Ok(entry) = report.params.get_mut(name.as_str()) {
            entry.min = lo[j];
            entry.max = hi[j];
        }
        let hit_lo = lo[j].is_finite() && (x[j] - lo[j]).abs() <= 1e-12 * lo[j].abs().max(1.0);
        let hit_hi = hi[j].is_finite() && (hi[j] - x[j]).abs() <= 1e-12 * hi[j].abs().max(1.0);
        if hit_lo || hit_hi {
            pinned.push(name.clone());
        }
        if (hit_lo && g_min[j] > 0.0) || (hit_hi && g_min[j] < 0.0) {
            active_cols.push(j);
        }
    }
    report.at_boundary = pinned;
    report.compiled.source_params = report.params.clone();

    if active_cols.is_empty() {
        return;
    }
    project_active_free_columns_covariance(report, &active_cols, scratch);
}

/// Project `report.cov_phi` onto the nullspace of active coordinate constraints
/// $e_j^T \delta = 0$ for `j in active_cols`, zeroing active rows/columns and recomputing
/// physical `covariance`, `correlation`, `uncertainties`, and `derived` standard errors.
pub fn project_active_free_columns_covariance<X: Copy + Send + Sync + 'static>(
    report: &mut FitReport<X>,
    active_cols: &[usize],
    scratch: &EvalScratch,
) {
    if active_cols.is_empty() {
        return;
    }
    let p = report.cov_phi.nrows();
    // Sigma_proj = Sigma - Sigma A^T (A Sigma A^T)^+ A Sigma
    let k_act = active_cols.len();
    let mut a_mat = DMatrix::<f64>::zeros(k_act, p);
    for (r, &j) in active_cols.iter().enumerate() {
        a_mat[(r, j)] = 1.0;
    }
    let sigma = &report.cov_phi;
    let s_at = sigma * a_mat.transpose();
    let a_s_at = &a_mat * &s_at;
    if !a_s_at.iter().all(|v| v.is_finite()) {
        return;
    }
    let svd = a_s_at.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let mut cov_proj = if s_max > 0.0
        && s_max.is_finite()
        && let (Some(u), Some(v_t)) = (svd.u, svd.v_t)
    {
        // Scale by s_max to prevent intermediate overflow on extreme-scale covariances (e.g. 1e200)
        let tol = s_max * 1e-12;
        let inv_s_scaled = DVector::from_iterator(
            k_act,
            svd.singular_values
                .iter()
                .map(|&sv| if sv > tol { s_max / sv } else { 0.0 }),
        );
        let pinv_scaled = v_t.transpose() * DMatrix::from_diagonal(&inv_s_scaled) * u.transpose();
        let s_at_scaled = &s_at / s_max;
        let schur = (&s_at_scaled * pinv_scaled) * s_at.transpose();
        if schur.iter().all(|v| v.is_finite()) {
            sigma - schur
        } else {
            sigma.clone()
        }
    } else {
        sigma.clone()
    };
    if !cov_proj.iter().all(|v| v.is_finite()) {
        cov_proj = sigma.clone();
    }
    // Symmetrize and enforce exact zeros on active bound rows/cols
    for r in 0..p {
        for c in 0..=r {
            let avg = 0.5 * (cov_proj[(r, c)] + cov_proj[(c, r)]);
            cov_proj[(r, c)] = avg;
            cov_proj[(c, r)] = avg;
        }
    }
    for &j in active_cols {
        for r in 0..p {
            cov_proj[(r, j)] = 0.0;
            cov_proj[(j, r)] = 0.0;
        }
    }

    // Recompute physical covariance, correlation, uncertainties, and derived SEs
    let n_total = report.compiled.n_total_params();
    let mut m_mat = DMatrix::<f64>::zeros(n_total, p);
    for c in 0..p {
        for r in 0..n_total {
            m_mat[(r, c)] = scratch.m_jac[c * n_total + r];
        }
    }
    let mut covariance = &m_mat * &cov_proj * m_mat.transpose();
    for r in 0..n_total {
        covariance[(r, r)] = covariance[(r, r)].max(0.0);
        for c in 0..r {
            let avg = 0.5 * (covariance[(r, c)] + covariance[(c, r)]);
            covariance[(r, c)] = avg;
            covariance[(c, r)] = avg;
        }
    }
    if !cov_proj.iter().all(|v| v.is_finite()) || !covariance.iter().all(|v| v.is_finite()) {
        return;
    }
    let mut correlation = DMatrix::<f64>::zeros(n_total, n_total);
    for i in 0..n_total {
        let si = covariance[(i, i)].max(0.0).sqrt();
        for j in 0..n_total {
            let sj = covariance[(j, j)].max(0.0).sqrt();
            correlation[(i, j)] = if si > 0.0 && sj > 0.0 {
                (covariance[(i, j)] / (si * sj)).clamp(-1.0, 1.0)
            } else if i == j {
                1.0
            } else {
                0.0
            };
        }
    }
    let derived = report
        .compiled
        .compute_derived_values(&scratch.theta, &covariance);
    if !correlation.iter().all(|v| v.is_finite())
        || derived
            .values()
            .any(|dv| !dv.value.is_finite() || !dv.stderr.is_finite())
    {
        return;
    }

    report.cov_phi = cov_proj;
    for (idx, name) in report.compiled.mapping.names.iter().enumerate() {
        let err = covariance[(idx, idx)].max(0.0).sqrt();
        report.uncertainties.insert(name.clone(), err);
    }
    report.derived = derived;
    report.covariance = covariance;
    report.correlation = correlation;
}

#[cfg(test)]
mod tests {
    use crate::models::Linear;
    use crate::{FitBuilder, Model, TrustRegionLm, Weights};

    /// Regression (fuzz Target 07): for tiny dispersion `alpha` the Negative Binomial term
    /// `(y + 1/alpha) * ln((1 + alpha y) / (1 + alpha f))` cancelled catastrophically (both
    /// ratios rounded to `1`), returning a negative deviance inside `Ok(FitReport)`.
    #[test]
    fn negative_binomial_deviance_stays_nonnegative_and_reaches_poisson_limit() {
        use crate::objective::{Loss, Objective};
        let vals = [0.468_75, 0.937_5, 2.0, 5.5];
        let y = [0.468_75, 0.0, 3.0, 4.0];
        let cash = super::eval_scalar_cost(&vals, &y, None, Loss::Linear, &Objective::PoissonCash)
            .expect("cash");
        for alpha in [
            1e-310,
            2.252_526_342_575_774e-23,
            1e-300,
            1e-16,
            1e-8,
            1e-3,
            1.0,
            1e6,
        ] {
            let nb = super::eval_scalar_cost(
                &vals,
                &y,
                None,
                Loss::Linear,
                &Objective::NegativeBinomial { alpha },
            )
            .expect("nb");
            assert!(nb.is_finite() && nb >= 0.0, "alpha={alpha:e}: NB cost {nb}");
            if alpha <= 1e-16 {
                assert!(
                    (nb - cash).abs() <= 1e-12 * (1.0 + cash),
                    "alpha={alpha:e}: NB {nb} vs Poisson limit {cash}"
                );
            }
        }
        // `Objective::validate` rejects subnormal/tiny `alpha` whose reciprocal overflows.
        assert!(Objective::NegativeBinomial { alpha: 1e-310 }.validate(vals.len()).is_err());
        // Overflowing unit deviance (huge y, tiny f) must return Err rather than clamping NaN/-inf to 0.
        let overflow = super::eval_scalar_cost(
            &[1e-300],
            &[1e308],
            None,
            Loss::Linear,
            &Objective::NegativeBinomial { alpha: 0.5 },
        );
        assert!(
            overflow.is_err(),
            "expected Err for overflowing NB deviance, got {overflow:?}"
        );
    }

    #[test]
    fn build_report_extreme_weights_never_panics_in_svd() {
        let model = Model::leaf(Linear::new("l_"));
        let params = model.make_params().expect("make_params");
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [0.0, 1.0, 2.0, 3.0];
        // Tiny sigma (1e-308) makes w = 1/sigma = 1e308; zero initial residual converges immediately
        // into build_report_with_gram where w * jac overflows to +Inf and col_norm = +Inf.
        let res = FitBuilder::new(model, &params, &x, &y)
            .weights(Weights::Sigma(vec![1e-308; 4]))
            .solver(TrustRegionLm::default().with_max_iter(2))
            .run();
        if let Ok(report) = res {
            assert!(report.params.iter().all(|(_, p)| p.value.is_finite()));
        }
    }

    #[test]
    fn more_sorensen_svd_and_sym_match_interior_boundary_and_singular_cases() {
        use nalgebra::{DMatrix, DVector};

        // 1. Well-conditioned overdetermined system: check interior and boundary steps
        let j = DMatrix::from_row_slice(
            4,
            2,
            &[3.0, 0.5, -1.0, 2.0, 0.5, 1.5, 2.0, -1.0],
        );
        let r = DVector::from_vec(vec![1.2, -0.7, 0.8, 1.5]);
        let h = j.transpose() * &j;
        let g = j.transpose() * &r;

        let f_svd = super::MoreSorensenFactor::from_svd(&j, &r).expect("svd factor");
        let f_sym = super::MoreSorensenFactor::from_symmetric(&h, &g).expect("sym factor");

        // Large delta -> exact unconstrained Gauss-Newton interior step
        let s_int_svd = f_svd.solve(100.0);
        let s_int_sym = f_sym.solve(100.0);
        assert!(!s_int_svd.on_boundary);
        assert!(!s_int_sym.on_boundary);
        assert_eq!(s_int_svd.alpha, 0.0);
        assert!((&s_int_svd.step - &s_int_sym.step).norm() < 1e-12);
        let gn_ref = h.clone().cholesky().unwrap().solve(&g);
        assert!((&s_int_svd.step - &gn_ref).norm() < 1e-12);

        // Small delta -> active boundary step with ||p|| == delta and (H + alpha I) p == g
        let delta = 0.25 * gn_ref.norm();
        let s_bnd_svd = f_svd.solve(delta);
        let s_bnd_sym = f_sym.solve(delta);
        assert!(s_bnd_svd.on_boundary);
        assert!(s_bnd_sym.on_boundary);
        assert!(s_bnd_svd.alpha > 0.0);
        assert!((s_bnd_svd.step.norm() - delta).abs() <= 1e-3 * delta);
        assert!((s_bnd_sym.step.norm() - delta).abs() <= 1e-3 * delta);
        assert!((&s_bnd_svd.step - &s_bnd_sym.step).norm() < 1e-3 * delta);
        let lhs = (&h + DMatrix::identity(2, 2) * s_bnd_svd.alpha) * &s_bnd_svd.step;
        assert!((lhs - &g).norm() < 1e-2 * g.norm());
        assert!(s_bnd_svd.pred_red > 0.0);

        // 2. Rank-deficient Jacobian & zero gradient never panic or return NaN
        let j_sing = DMatrix::from_row_slice(3, 2, &[1.0, 2.0, 2.0, 4.0, -1.0, -2.0]);
        let r_sing = DVector::from_vec(vec![1.0, 2.0, -1.0]);
        let f_sing = super::MoreSorensenFactor::from_svd(&j_sing, &r_sing).expect("sing factor");
        let s_sing = f_sing.solve(0.5);
        assert!(s_sing.step.iter().all(|v| v.is_finite()));
        assert!(s_sing.step.norm() <= 0.5 + 1e-3);

        let r_zero = DVector::zeros(4);
        let f_zero = super::MoreSorensenFactor::from_svd(&j, &r_zero).expect("zero factor");
        let s_zero = f_zero.solve(1.0);
        assert_eq!(s_zero.step.norm(), 0.0);
        assert!(!s_zero.on_boundary);
    }
}
