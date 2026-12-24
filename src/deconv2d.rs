//! Two-dimensional FFT Point-Spread-Function (`PSF`) image deconvolution and restoration.
//!
//! Provides three complementary, literature-backed 2D image restoration algorithms accelerated by
//! $O(N_x N_y \log(N_x N_y))$ separable radix-2 2D FFTs with exact adjoint boundary handling
//! ([`EdgePadding`]):
//!
//! 1. [`richardson_lucy_2d`]: Poisson maximum-likelihood Richardson–Lucy (`RL`) expectation
//!    maximization with optional Poisson background map, Dey et al. (2006) Total-Variation (`RL-TV`)
//!    stabilization, and Biggs & Andrews (1997) deviance-guarded vector extrapolation.
//! 2. [`fista_deconv_2d`]: Gaussian/weighted least-squares Beck & Teboulle (2009) backtracking
//!    `FISTA` with O'Donoghue & Candès (2015) adaptive gradient restart, exact non-negativity
//!    ($u_{ij} \ge 0$), $L_1$ sparsity (point-source / hot-spot unmixing), and Huber-smoothed
//!    isotropic Total Variation (`TV`) edge-preserving regularization.
//! 3. [`wiener_deconv_2d`]: Closed-form single-shot frequency-domain Wiener / Hunt (1973)
//!    Tikhonov–Laplacian linear restoration under circular boundary conditions.
//!
//! # References
//! - Richardson, W. H. (1972), *"Bayesian-based iterative method of image restoration"*,
//!   *J. Opt. Soc. Am.* 62(1), 55–59 (<https://doi.org/10.1364/JOSA.62.000055>).
//! - Lucy, L. B. (1974), *"An iterative technique for the rectification of observed distributions"*,
//!   *Astron. J.* 79(6), 745–754 (<https://doi.org/10.1086/100462> / <https://doi.org/10.1086/111605>).
//! - Hunt, B. R. (1973), *"The application of constrained least squares estimation to image
//!   restoration by digital computer"*, *IEEE Trans. Comput.* C-22(9), 805–812
//!   (<https://doi.org/10.1109/TC.1973.5009169>).
//! - Biggs, D. S. C., & Andrews, M. (1997), *"Acceleration of iterative image restoration
//!   algorithms"*, *Appl. Opt.* 36(8), 1766–1775 (<https://doi.org/10.1364/AO.36.001766>).
//! - Dey, N., Blanc-Feraud, L., Zimmer, C., Roux, P., Kam, Z., Olivo-Marin, J.-C., & Zerubia, J.
//!   (2006), *"Richardson–Lucy algorithm with total variation regularization for 3D confocal
//!   microscope deconvolution"*, *Microsc. Res. Tech.* 69(4), 260–266
//!   (<https://doi.org/10.1002/jemt.20294>).
//! - Beck, A., & Teboulle, M. (2009), *"Fast gradient-based algorithms for constrained total
//!   variation image denoising and deblurring problems"*, *IEEE Trans. Image Process.* 18(11),
//!   2419–2434 (<https://doi.org/10.1109/TIP.2009.2028250>).
//! - O'Donoghue, B., & Candès, E. (2015), *"Adaptive restart for accelerated gradient schemes"*,
//!   *Found. Comput. Math.* 15(3), 715–732 (<https://doi.org/10.1007/s10208-013-9150-3>).

use std::f64::consts::TAU;
use std::fmt;
use std::sync::Arc;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::error::{FitError, Result};
use crate::expr::radix2_fft_2d;
use crate::report::TerminationReason;
use crate::solver::{CallbackAction, ProgressCallback};

/// Boundary padding convention for linear 2D PSF convolution $H$ and its exact adjoint $H^T$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum EdgePadding {
    /// Clamp out-of-frame pixels to the nearest border pixel (default; suppresses dark-border
    /// ringing on non-zero continuum backgrounds while preserving exact $\langle Hu, r\rangle = \langle u, H^T r\rangle$).
    #[default]
    Clamp,
    /// Zero-pad outside the image frame (compactly supported isolated sources on zero background).
    Zero,
}

/// Converged result of an iterative 2D PSF deconvolution ([`richardson_lucy_2d`] or [`fista_deconv_2d`]).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Deconv2DReport {
    /// Restored row-major `ny x nx` image.
    pub image: Vec<f64>,
    /// Forward-reblurred image $H \hat{u}$ (+ background for RL) of length `ny * nx`.
    pub reblurred: Vec<f64>,
    /// Image height (`ny`).
    pub ny: usize,
    /// Image width (`nx`).
    pub nx: usize,
    /// Final objective value (Poisson Cash deviance for RL, penalized objective for FISTA).
    pub objective_cost: f64,
    /// Number of iterations executed.
    pub niter: usize,
    /// Stopping reason.
    pub termination: TerminationReason,
    /// Per-iteration objective values when `record_history` is enabled.
    pub cost_history: Vec<f64>,
}

impl Deconv2DReport {
    /// Return `true` if deconvolution satisfied a convergence tolerance (`ftol` or `xtol`).
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.termination.is_converged()
    }
}

/// Configuration for [`richardson_lucy_2d`].
#[derive(Clone)]
pub struct RlDeconvConfig {
    /// Maximum Richardson–Lucy iterations (default `100`).
    pub max_iter: usize,
    /// Relative Cash deviance reduction stopping tolerance (default `1e-7`).
    pub ftol: f64,
    /// Relative pixel update stopping tolerance (default `1e-6`).
    pub xtol: f64,
    /// Dey et al. (2006) isotropic Total-Variation regularization weight $\lambda_{\text{TV}} \ge 0$ (default `0.0`).
    pub tv_lambda: f64,
    /// Huber corner smoothing $\epsilon > 0$ for Total Variation (default `1e-3`).
    pub tv_eps: f64,
    /// Enable Biggs & Andrews (1997) deviance-guarded vector extrapolation (default `true`).
    pub accelerate: bool,
    /// Optional known additive Poisson background rate map `bg` (`len == ny * nx`) or uniform floor.
    pub background: Option<Vec<f64>>,
    /// Border padding mode (default [`EdgePadding::Clamp`]).
    pub padding: EdgePadding,
    /// Record per-iteration Poisson Cash deviance in [`Deconv2DReport::cost_history`].
    pub record_history: bool,
    /// Optional progress / early-cancellation callback invoked with `iter` (`1..=max_iter`).
    pub callback: Option<ProgressCallback>,
}

impl fmt::Debug for RlDeconvConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RlDeconvConfig")
            .field("max_iter", &self.max_iter)
            .field("ftol", &self.ftol)
            .field("xtol", &self.xtol)
            .field("tv_lambda", &self.tv_lambda)
            .field("tv_eps", &self.tv_eps)
            .field("accelerate", &self.accelerate)
            .field("has_background", &self.background.is_some())
            .field("padding", &self.padding)
            .field("record_history", &self.record_history)
            .field("has_callback", &self.callback.is_some())
            .finish()
    }
}

impl Default for RlDeconvConfig {
    fn default() -> Self {
        Self {
            max_iter: 100,
            ftol: 1e-7,
            xtol: 1e-6,
            tv_lambda: 0.0,
            tv_eps: 1e-3,
            accelerate: true,
            background: None,
            padding: EdgePadding::Clamp,
            record_history: false,
            callback: None,
        }
    }
}

impl RlDeconvConfig {
    /// Set maximum Richardson–Lucy iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set relative Cash deviance stopping tolerance `ftol >= 0`.
    #[must_use]
    pub const fn with_ftol(mut self, ftol: f64) -> Self {
        self.ftol = ftol;
        self
    }

    /// Set relative pixel step stopping tolerance `xtol >= 0`.
    #[must_use]
    pub const fn with_xtol(mut self, xtol: f64) -> Self {
        self.xtol = xtol;
        self
    }

    /// Set Dey et al. (2006) Total-Variation regularization weight `tv_lambda >= 0`.
    #[must_use]
    pub const fn with_tv(mut self, tv_lambda: f64, tv_eps: f64) -> Self {
        self.tv_lambda = tv_lambda;
        self.tv_eps = tv_eps;
        self
    }

    /// Enable or disable Biggs & Andrews (1997) vector extrapolation.
    #[must_use]
    pub const fn with_acceleration(mut self, accelerate: bool) -> Self {
        self.accelerate = accelerate;
        self
    }

    /// Supply a known additive Poisson background map (`len == ny * nx`).
    #[must_use]
    pub fn with_background(mut self, background: Vec<f64>) -> Self {
        self.background = Some(background);
        self
    }

    /// Set the border padding convention.
    #[must_use]
    pub const fn with_padding(mut self, padding: EdgePadding) -> Self {
        self.padding = padding;
        self
    }

    /// Enable or disable recording per-iteration objective values.
    #[must_use]
    pub const fn with_record_history(mut self, enabled: bool) -> Self {
        self.record_history = enabled;
        self
    }

    /// Attach a progress / early-cancellation callback.
    #[must_use]
    pub fn with_callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(usize) -> CallbackAction + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(callback));
        self
    }
}

/// Configuration for [`fista_deconv_2d`].
#[derive(Clone)]
pub struct FistaDeconvConfig {
    /// Maximum FISTA iterations (default `300`).
    pub max_iter: usize,
    /// Relative objective reduction stopping tolerance (default `1e-9`).
    pub ftol: f64,
    /// Relative image step stopping tolerance (default `1e-8`).
    pub xtol: f64,
    /// Enforce pixel non-negativity $u_{ij} \ge 0$ (default `true`).
    pub non_negative: bool,
    /// $L_1$ sparsity weight $\lambda_1 \ge 0$ for point-source / hot-spot recovery (default `0.0`).
    pub l1_lambda: f64,
    /// Huber-smoothed isotropic Total-Variation weight $\lambda_{\text{TV}} \ge 0$ (default `0.0`).
    pub tv_lambda: f64,
    /// Huber smoothing threshold $\epsilon > 0$ for Total Variation (default `1e-3`).
    pub tv_eps: f64,
    /// Optional per-pixel inverse-variance weights $w_{ij} \ge 0$ (`len == ny * nx`).
    pub weights: Option<Vec<f64>>,
    /// Border padding mode (default [`EdgePadding::Clamp`]).
    pub padding: EdgePadding,
    /// Record per-iteration total cost in [`Deconv2DReport::cost_history`].
    pub record_history: bool,
    /// Optional progress / early-cancellation callback invoked with `iter` (`1..=max_iter`).
    pub callback: Option<ProgressCallback>,
}

impl fmt::Debug for FistaDeconvConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FistaDeconvConfig")
            .field("max_iter", &self.max_iter)
            .field("ftol", &self.ftol)
            .field("xtol", &self.xtol)
            .field("non_negative", &self.non_negative)
            .field("l1_lambda", &self.l1_lambda)
            .field("tv_lambda", &self.tv_lambda)
            .field("tv_eps", &self.tv_eps)
            .field("has_weights", &self.weights.is_some())
            .field("padding", &self.padding)
            .field("record_history", &self.record_history)
            .field("has_callback", &self.callback.is_some())
            .finish()
    }
}

impl Default for FistaDeconvConfig {
    fn default() -> Self {
        Self {
            max_iter: 300,
            ftol: 1e-9,
            xtol: 1e-8,
            non_negative: true,
            l1_lambda: 0.0,
            tv_lambda: 0.0,
            tv_eps: 1e-3,
            weights: None,
            padding: EdgePadding::Clamp,
            record_history: false,
            callback: None,
        }
    }
}

impl FistaDeconvConfig {
    /// Set maximum FISTA iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set relative cost (`ftol`) and step (`xtol`) tolerances.
    #[must_use]
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self
    }

    /// Enable or disable non-negativity projection $u_{ij} \ge 0$.
    #[must_use]
    pub const fn with_non_negative(mut self, non_negative: bool) -> Self {
        self.non_negative = non_negative;
        self
    }

    /// Set $L_1$ sparsity weight `l1_lambda >= 0`.
    #[must_use]
    pub const fn with_l1(mut self, l1_lambda: f64) -> Self {
        self.l1_lambda = l1_lambda;
        self
    }

    /// Set Huber-smoothed isotropic Total-Variation weight `tv_lambda >= 0` and corner `tv_eps > 0`.
    #[must_use]
    pub const fn with_tv(mut self, tv_lambda: f64, tv_eps: f64) -> Self {
        self.tv_lambda = tv_lambda;
        self.tv_eps = tv_eps;
        self
    }

    /// Attach per-pixel inverse-variance weights (`len == ny * nx`).
    #[must_use]
    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.weights = Some(weights);
        self
    }

    /// Set the border padding convention.
    #[must_use]
    pub const fn with_padding(mut self, padding: EdgePadding) -> Self {
        self.padding = padding;
        self
    }

    /// Enable or disable recording per-iteration objective values.
    #[must_use]
    pub const fn with_record_history(mut self, enabled: bool) -> Self {
        self.record_history = enabled;
        self
    }

    /// Attach a progress / early-cancellation callback.
    #[must_use]
    pub fn with_callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(usize) -> CallbackAction + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(callback));
        self
    }
}

/// Reusable 2D FFT linear-operator workspace implementing exact forward blur $H u$ and exact
/// adjoint correlation $H^T r$ ($\langle H u, r\rangle = \langle u, H^T r\rangle$ to machine precision).
pub(crate) struct Psf2DOperator {
    ny: usize,
    nx: usize,
    ky: usize,
    kx: usize,
    hy: usize,
    hx: usize,
    ly: usize,
    lx: usize,
    n_fft_y: usize,
    n_fft_x: usize,
    padding: EdgePadding,
    psf_hat: Vec<(f64, f64)>,
    psf_rev_hat: Vec<(f64, f64)>,
    work: Vec<(f64, f64)>,
    col_tmp: Vec<(f64, f64)>,
}

impl Psf2DOperator {
    pub(crate) fn new(
        ny: usize,
        nx: usize,
        psf: &[f64],
        ky: usize,
        kx: usize,
        padding: EdgePadding,
    ) -> Result<Self> {
        if ny < 2 || nx < 2 {
            return Err(FitError::InvalidConfig(
                "2D deconvolution requires image dimensions ny >= 2 and nx >= 2",
            ));
        }
        if ky == 0 || kx == 0 || ky.is_multiple_of(2) || kx.is_multiple_of(2) {
            return Err(FitError::InvalidConfig(
                "2D deconvolution requires odd positive PSF dimensions ky and kx",
            ));
        }
        if psf.len() != ky.saturating_mul(kx) {
            return Err(FitError::LengthMismatch {
                field: "psf",
                expected: ky * kx,
                got: psf.len(),
            });
        }
        if psf.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("psf"));
        }

        let hy = ky / 2;
        let hx = kx / 2;
        let ly = ny + 2 * hy;
        let lx = nx + 2 * hx;
        let n_fft_y = (ly + ky - 1).next_power_of_two().max(2);
        let n_fft_x = (lx + kx - 1).next_power_of_two().max(2);
        let n_tot = n_fft_y * n_fft_x;

        let mut psf_hat = vec![(0.0, 0.0); n_tot];
        let mut psf_rev_hat = vec![(0.0, 0.0); n_tot];
        for qy in 0..ky {
            for qx in 0..kx {
                let val = psf[qy * kx + qx];
                psf_hat[qy * n_fft_x + qx] = (val, 0.0);
                psf_rev_hat[(ky - 1 - qy) * n_fft_x + (kx - 1 - qx)] = (val, 0.0);
            }
        }
        let mut col_tmp = Vec::with_capacity(n_fft_y);
        radix2_fft_2d(&mut psf_hat, n_fft_y, n_fft_x, false, &mut col_tmp);
        radix2_fft_2d(&mut psf_rev_hat, n_fft_y, n_fft_x, false, &mut col_tmp);

        Ok(Self {
            ny,
            nx,
            ky,
            kx,
            hy,
            hx,
            ly,
            lx,
            n_fft_y,
            n_fft_x,
            padding,
            psf_hat,
            psf_rev_hat,
            work: vec![(0.0, 0.0); n_tot],
            col_tmp,
        })
    }

    /// Evaluate forward blur `out = H * u` (`u.len() == ny * nx`, `out.len() == ny * nx`).
    pub(crate) fn forward(&mut self, u: &[f64], out: &mut [f64]) {
        self.work.fill((0.0, 0.0));
        match self.padding {
            EdgePadding::Zero => {
                for iy in 0..self.ny {
                    let src = iy * self.nx;
                    let dst = (iy + self.hy) * self.n_fft_x + self.hx;
                    for ix in 0..self.nx {
                        self.work[dst + ix] = (u[src + ix], 0.0);
                    }
                }
            }
            EdgePadding::Clamp => {
                for ty in 0..self.ly {
                    let sy = (ty as isize - self.hy as isize).clamp(0, (self.ny - 1) as isize) as usize;
                    let dst = ty * self.n_fft_x;
                    let src_row = sy * self.nx;
                    for tx in 0..self.lx {
                        let sx = (tx as isize - self.hx as isize).clamp(0, (self.nx - 1) as isize) as usize;
                        self.work[dst + tx] = (u[src_row + sx], 0.0);
                    }
                }
            }
        }
        radix2_fft_2d(
            &mut self.work,
            self.n_fft_y,
            self.n_fft_x,
            false,
            &mut self.col_tmp,
        );
        for ((wr, wi), &(hr, hi)) in self.work.iter_mut().zip(self.psf_hat.iter()) {
            let nr = wr.mul_add(hr, -(*wi * hi));
            let ni = wr.mul_add(hi, *wi * hr);
            *wr = nr;
            *wi = ni;
        }
        radix2_fft_2d(
            &mut self.work,
            self.n_fft_y,
            self.n_fft_x,
            true,
            &mut self.col_tmp,
        );
        let oy = self.ky - 1;
        let ox = self.kx - 1;
        for iy in 0..self.ny {
            let src = (iy + oy) * self.n_fft_x + ox;
            let dst = iy * self.nx;
            for ix in 0..self.nx {
                out[dst + ix] = self.work[src + ix].0;
            }
        }
    }

    /// Evaluate exact adjoint `out = H^T * r` (`r.len() == ny * nx`, `out.len() == ny * nx`).
    pub(crate) fn adjoint(&mut self, r: &[f64], out: &mut [f64]) {
        self.work.fill((0.0, 0.0));
        for iy in 0..self.ny {
            let src = iy * self.nx;
            let dst = iy * self.n_fft_x;
            for ix in 0..self.nx {
                self.work[dst + ix] = (r[src + ix], 0.0);
            }
        }
        radix2_fft_2d(
            &mut self.work,
            self.n_fft_y,
            self.n_fft_x,
            false,
            &mut self.col_tmp,
        );
        for ((wr, wi), &(hr, hi)) in self.work.iter_mut().zip(self.psf_rev_hat.iter()) {
            let nr = wr.mul_add(hr, -(*wi * hi));
            let ni = wr.mul_add(hi, *wi * hr);
            *wr = nr;
            *wi = ni;
        }
        radix2_fft_2d(
            &mut self.work,
            self.n_fft_y,
            self.n_fft_x,
            true,
            &mut self.col_tmp,
        );
        out.fill(0.0);
        match self.padding {
            EdgePadding::Zero => {
                for iy in 0..self.ny {
                    let src = (iy + self.hy) * self.n_fft_x + self.hx;
                    let dst = iy * self.nx;
                    for ix in 0..self.nx {
                        out[dst + ix] = self.work[src + ix].0;
                    }
                }
            }
            EdgePadding::Clamp => {
                for ty in 0..self.ly {
                    let sy = (ty as isize - self.hy as isize).clamp(0, (self.ny - 1) as isize) as usize;
                    let src = ty * self.n_fft_x;
                    let dst_row = sy * self.nx;
                    for tx in 0..self.lx {
                        let sx = (tx as isize - self.hx as isize).clamp(0, (self.nx - 1) as isize) as usize;
                        out[dst_row + sx] += self.work[src + tx].0;
                    }
                }
            }
        }
    }
}

/// Evaluate Huber-smoothed isotropic Total Variation cost and gradient on a `ny x nx` image:
/// $\text{TV}_\epsilon(u) = \sum_{i,j} \phi_\epsilon(\sqrt{(u_{i,j+1}-u_{i,j})^2 + (u_{i+1,j}-u_{i,j})^2})$
/// where $\phi_\epsilon(t) = \frac{t^2}{2\epsilon}$ for $t \le \epsilon$ and $t - \frac{\epsilon}{2}$ for $t > \epsilon$.
fn add_huber_tv_cost_and_grad(
    u: &[f64],
    ny: usize,
    nx: usize,
    lambda: f64,
    eps: f64,
    grad_out: &mut [f64],
) -> f64 {
    if lambda <= 0.0 {
        return 0.0;
    }
    let eps_safe = eps.max(1e-12);
    let mut cost = 0.0_f64;
    for iy in 0..ny {
        let row = iy * nx;
        let has_down = iy + 1 < ny;
        for ix in 0..nx {
            let has_right = ix + 1 < nx;
            let u0 = u[row + ix];
            let gx = if has_right { u[row + ix + 1] - u0 } else { 0.0 };
            let gy = if has_down { u[(iy + 1) * nx + ix] - u0 } else { 0.0 };
            let mag = gx.hypot(gy);
            let (phi, weight) = if mag <= eps_safe {
                (0.5 * (mag * mag) / eps_safe, lambda / eps_safe)
            } else {
                (0.5f64.mul_add(-eps_safe, mag), lambda / mag)
            };
            cost = lambda.mul_add(phi, cost);
            if has_right {
                let fx = weight * gx;
                grad_out[row + ix] -= fx;
                grad_out[row + ix + 1] += fx;
            }
            if has_down {
                let fy = weight * gy;
                grad_out[row + ix] -= fy;
                grad_out[(iy + 1) * nx + ix] += fy;
            }
        }
    }
    cost
}

#[inline]
fn eval_huber_tv_cost(u: &[f64], ny: usize, nx: usize, lambda: f64, eps: f64) -> f64 {
    if lambda <= 0.0 {
        return 0.0;
    }
    let eps_safe = eps.max(1e-12);
    let mut cost = 0.0_f64;
    for iy in 0..ny {
        let row = iy * nx;
        let has_down = iy + 1 < ny;
        for ix in 0..nx {
            let has_right = ix + 1 < nx;
            let u0 = u[row + ix];
            let gx = if has_right { u[row + ix + 1] - u0 } else { 0.0 };
            let gy = if has_down { u[(iy + 1) * nx + ix] - u0 } else { 0.0 };
            let mag = gx.hypot(gy);
            let phi = if mag <= eps_safe {
                0.5 * (mag * mag) / eps_safe
            } else {
                0.5f64.mul_add(-eps_safe, mag)
            };
            cost = lambda.mul_add(phi, cost);
        }
    }
    cost
}

#[inline]
fn poisson_cash_deviance_2d(y: &[f64], mu: &[f64]) -> f64 {
    let mut dev = 0.0_f64;
    for (&yi, &mi) in y.iter().zip(mu.iter()) {
        let m_safe = mi.max(1e-30);
        let term = if yi > 0.0 {
            yi.mul_add((yi / m_safe).ln(), m_safe - yi)
        } else {
            m_safe
        };
        dev = 2.0f64.mul_add(term, dev);
    }
    dev
}

/// Deconvolve a 2D Poisson-count image via Richardson–Lucy (`RL` / `RL-TV`) expectation
/// maximization with optional Biggs & Andrews (1997) deviance-guarded vector acceleration.
pub fn richardson_lucy_2d(
    image: &[f64],
    ny: usize,
    nx: usize,
    psf: &[f64],
    ky: usize,
    kx: usize,
    config: &RlDeconvConfig,
) -> Result<Deconv2DReport> {
    let n = ny.saturating_mul(nx);
    if image.len() != n {
        return Err(FitError::LengthMismatch {
            field: "image",
            expected: n,
            got: image.len(),
        });
    }
    if image.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(FitError::InvalidConfig(
            "richardson_lucy_2d requires finite non-negative image counts",
        ));
    }
    if psf.iter().any(|&v| v < 0.0) || psf.iter().sum::<f64>() <= 0.0 {
        return Err(FitError::InvalidConfig(
            "richardson_lucy_2d requires a non-negative PSF with positive total sum",
        ));
    }
    if !config.tv_lambda.is_finite() || config.tv_lambda < 0.0 {
        return Err(FitError::InvalidConfig(
            "RlDeconvConfig::tv_lambda must be finite and >= 0",
        ));
    }
    if let Some(ref bg) = config.background {
        if bg.len() != n {
            return Err(FitError::LengthMismatch {
                field: "background",
                expected: n,
                got: bg.len(),
            });
        }
        if bg.iter().any(|&b| !b.is_finite() || b < 0.0) {
            return Err(FitError::InvalidConfig(
                "RlDeconvConfig::background must be finite and non-negative",
            ));
        }
    }

    let mut op = Psf2DOperator::new(ny, nx, psf, ky, kx, config.padding)?;

    // Exact pixel-wise flux sensitivity map s = H^T * 1
    let ones = vec![1.0_f64; n];
    let mut sens = vec![0.0_f64; n];
    op.adjoint(&ones, &mut sens);
    for sv in &mut sens {
        *sv = sv.max(1e-15);
    }

    let psf_sum: f64 = psf.iter().sum();
    let net_mean = (image
        .iter()
        .enumerate()
        .map(|(i, &yi)| {
            let bi = config.background.as_ref().map_or(0.0, |b| b[i]);
            (yi - bi).max(0.0)
        })
        .sum::<f64>()
        / ((n as f64) * psf_sum))
        .max(1e-6);

    let mut u = vec![net_mean; n];
    let mut u_prev = u.clone();
    let mut g_prev = vec![0.0_f64; n];
    let mut y_acc = u.clone();

    let mut mu = vec![0.0_f64; n];
    let mut ratio = vec![0.0_f64; n];
    let mut backproj = vec![0.0_f64; n];
    let mut tv_grad = vec![0.0_f64; n];
    let mut base_pt = vec![0.0_f64; n];
    let mut u_dir = vec![0.0_f64; n];
    let mut u_em = vec![0.0_f64; n];
    let mut mu_em = vec![0.0_f64; n];

    op.forward(&u, &mut mu);
    if let Some(ref bg) = config.background {
        for (mi, &bi) in mu.iter_mut().zip(bg.iter()) {
            *mi += bi;
        }
    }
    let mut cur_obj = 0.5f64.mul_add(
        poisson_cash_deviance_2d(image, &mu),
        eval_huber_tv_cost(&u, ny, nx, config.tv_lambda, config.tv_eps),
    );

    let mut cost_history = Vec::new();
    let mut termination = TerminationReason::MaxIterations;
    let mut niter = 0_usize;

    for iter in 0..config.max_iter {
        niter = iter + 1;
        let iter_start_obj = cur_obj;
        if config.record_history {
            cost_history.push(2.0 * iter_start_obj);
        }

        // Choose evaluation point: Biggs-Andrews vector-extrapolated y_acc if it strictly
        // lowers the penalized Cash objective, otherwise pure current u!
        let use_acc = if config.accelerate && iter >= 2 {
            op.forward(&y_acc, &mut mu_em);
            if let Some(ref bg) = config.background {
                for (mi, &bi) in mu_em.iter_mut().zip(bg.iter()) {
                    *mi += bi;
                }
            }
            let acc_obj = 0.5f64.mul_add(
                poisson_cash_deviance_2d(image, &mu_em),
                eval_huber_tv_cost(&y_acc, ny, nx, config.tv_lambda, config.tv_eps),
            );
            if acc_obj <= cur_obj {
                mu.copy_from_slice(&mu_em);
                cur_obj = acc_obj;
                true
            } else {
                false
            }
        } else {
            false
        };
        base_pt.copy_from_slice(if use_acc { &y_acc } else { &u });

        for i in 0..n {
            ratio[i] = image[i] / mu[i].max(1e-30);
        }
        op.adjoint(&ratio, &mut backproj);

        if config.tv_lambda > 0.0 {
            tv_grad.fill(0.0);
            add_huber_tv_cost_and_grad(
                &base_pt,
                ny,
                nx,
                config.tv_lambda,
                config.tv_eps,
                &mut tv_grad,
            );
            for i in 0..n {
                let denom = sens[i] + tv_grad[i];
                if denom > 0.1 * sens[i] {
                    u_dir[i] = (base_pt[i] * backproj[i].max(0.0) / denom).max(1e-18);
                } else {
                    // Fallback preconditioned negative gradient step when tv_grad is strongly negative
                    let step = base_pt[i] / sens[i];
                    u_dir[i] = step.mul_add(backproj[i] - denom, base_pt[i]).max(1e-18);
                }
            }
        } else {
            for i in 0..n {
                u_dir[i] = (base_pt[i] * backproj[i].max(0.0) / sens[i]).max(1e-18);
            }
        }

        // Monotone Armijo damping when TV regularization is active (pure RL with tv_lambda == 0
        // is guaranteed monotone by Csiszár I-divergence EM and always accepts eta = 1.0).
        let mut eta = 1.0_f64;
        let max_bt = if config.tv_lambda > 0.0 { 10 } else { 1 };
        let mut next_obj = f64::INFINITY;
        for _bt in 0..max_bt {
            if eta == 1.0 {
                u_em.copy_from_slice(&u_dir);
            } else {
                let one_m = 1.0 - eta;
                for i in 0..n {
                    u_em[i] = one_m.mul_add(base_pt[i], eta * u_dir[i]).max(1e-18);
                }
            }
            op.forward(&u_em, &mut mu_em);
            if let Some(ref bg) = config.background {
                for (mi, &bi) in mu_em.iter_mut().zip(bg.iter()) {
                    *mi += bi;
                }
            }
            next_obj = 0.5f64.mul_add(
                poisson_cash_deviance_2d(image, &mu_em),
                eval_huber_tv_cost(&u_em, ny, nx, config.tv_lambda, config.tv_eps),
            );
            if next_obj <= 1e-12f64.mul_add(cur_obj.abs().max(1.0), cur_obj) {
                break;
            }
            eta *= 0.5;
        }

        // Biggs & Andrews (1997) vector extrapolation alpha = (g_k . g_{k-1}) / (g_{k-1} . g_{k-1})
        let mut num_ba = 0.0_f64;
        let mut den_ba = 0.0_f64;
        for i in 0..n {
            let gi = u_em[i] - base_pt[i];
            num_ba = gi.mul_add(g_prev[i], num_ba);
            den_ba = g_prev[i].mul_add(g_prev[i], den_ba);
            g_prev[i] = gi;
        }
        let alpha = if config.accelerate && iter >= 1 && den_ba > 1e-30 {
            (num_ba / den_ba).clamp(0.0, 0.95)
        } else {
            0.0
        };

        let mut step_max_rel = 0.0_f64;
        for i in 0..n {
            let du = (u_em[i] - u[i]).abs() / u_em[i].abs().max(1.0);
            step_max_rel = step_max_rel.max(du);
        }

        u_prev.copy_from_slice(&u);
        u.copy_from_slice(&u_em);
        mu.copy_from_slice(&mu_em);
        if alpha > 0.0 {
            for i in 0..n {
                y_acc[i] = alpha.mul_add(u[i] - u_prev[i], u[i]).max(1e-18);
            }
        } else {
            y_acc.copy_from_slice(&u);
        }

        cur_obj = next_obj;

        if let Some(ref cb) = config.callback
            && cb(niter) == CallbackAction::Stop
        {
            termination = TerminationReason::UserStopped;
            break;
        }
        if step_max_rel <= config.xtol {
            termination = TerminationReason::StepTolerance;
            break;
        }
        if iter_start_obj >= cur_obj
            && (iter_start_obj - cur_obj) <= config.ftol * iter_start_obj.abs().max(1.0)
        {
            termination = TerminationReason::CostTolerance;
            break;
        }
    }

    let objective_cost = 2.0 * cur_obj;
    if !objective_cost.is_finite()
        || u.iter().any(|v| !v.is_finite())
        || mu.iter().any(|v| !v.is_finite())
        || cost_history.iter().any(|v| !v.is_finite())
    {
        return Err(FitError::NonFiniteEvaluation);
    }

    Ok(Deconv2DReport {
        image: u,
        reblurred: mu,
        ny,
        nx,
        objective_cost,
        niter,
        termination,
        cost_history,
    })
}

/// Deconvolve a 2D image under Gaussian/weighted least-squares noise with non-negativity,
/// $L_1$ sparsity, and Huber-smoothed Total Variation via backtracking `FISTA` with adaptive restart.
pub fn fista_deconv_2d(
    image: &[f64],
    ny: usize,
    nx: usize,
    psf: &[f64],
    ky: usize,
    kx: usize,
    config: &FistaDeconvConfig,
) -> Result<Deconv2DReport> {
    let n = ny.saturating_mul(nx);
    if image.len() != n {
        return Err(FitError::LengthMismatch {
            field: "image",
            expected: n,
            got: image.len(),
        });
    }
    if image.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("image"));
    }
    if !config.l1_lambda.is_finite()
        || config.l1_lambda < 0.0
        || !config.tv_lambda.is_finite()
        || config.tv_lambda < 0.0
    {
        return Err(FitError::InvalidConfig(
            "FistaDeconvConfig::l1_lambda and tv_lambda must be finite and >= 0",
        ));
    }
    if let Some(ref w) = config.weights {
        if w.len() != n {
            return Err(FitError::LengthMismatch {
                field: "weights",
                expected: n,
                got: w.len(),
            });
        }
        if w.iter().any(|&wi| !wi.is_finite() || wi < 0.0) {
            return Err(FitError::InvalidConfig(
                "FistaDeconvConfig::weights must be finite and non-negative",
            ));
        }
    }

    let mut op = Psf2DOperator::new(ny, nx, psf, ky, kx, config.padding)?;

    let mut x: Vec<f64> = image
        .iter()
        .map(|&v| if config.non_negative { v.max(0.0) } else { v })
        .collect();
    let mut y_mom = x.clone();
    let mut x_next = vec![0.0_f64; n];
    let mut hu = vec![0.0_f64; n];
    let mut res = vec![0.0_f64; n];
    let mut grad = vec![0.0_f64; n];
    let mut t_fista = 1.0_f64;

    let eval_smooth_and_grad =
        |op: &mut Psf2DOperator, pt: &[f64], hu_b: &mut [f64], res_b: &mut [f64], g_b: &mut [f64]| -> f64 {
            op.forward(pt, hu_b);
            let mut data_cost = 0.0_f64;
            if let Some(ref w) = config.weights {
                for i in 0..n {
                    let d = hu_b[i] - image[i];
                    res_b[i] = w[i] * d;
                    data_cost = (0.5 * w[i]).mul_add(d * d, data_cost);
                }
            } else {
                for i in 0..n {
                    let d = hu_b[i] - image[i];
                    res_b[i] = d;
                    data_cost = 0.5f64.mul_add(d * d, data_cost);
                }
            }
            op.adjoint(res_b, g_b);
            let tv_cost =
                add_huber_tv_cost_and_grad(pt, ny, nx, config.tv_lambda, config.tv_eps, g_b);
            data_cost + tv_cost
        };

    let eval_smooth_only = |op: &mut Psf2DOperator, pt: &[f64], hu_b: &mut [f64]| -> f64 {
        op.forward(pt, hu_b);
        let mut data_cost = 0.0_f64;
        if let Some(ref w) = config.weights {
            for i in 0..n {
                let d = hu_b[i] - image[i];
                data_cost = (0.5 * w[i]).mul_add(d * d, data_cost);
            }
        } else {
            for i in 0..n {
                let d = hu_b[i] - image[i];
                data_cost = 0.5f64.mul_add(d * d, data_cost);
            }
        }
        data_cost + eval_huber_tv_cost(pt, ny, nx, config.tv_lambda, config.tv_eps)
    };

    let prox_step = |pt: &[f64], g: &[f64], lip: f64, out_pt: &mut [f64]| -> f64 {
        let step = 1.0 / lip;
        let thresh = config.l1_lambda * step;
        let mut l1_sum = 0.0_f64;
        for i in 0..n {
            let z = (-step).mul_add(g[i], pt[i]);
            let shrunk = if thresh > 0.0 {
                if z > thresh {
                    z - thresh
                } else if z < -thresh {
                    z + thresh
                } else {
                    0.0
                }
            } else {
                z
            };
            let v = if config.non_negative {
                shrunk.max(0.0)
            } else {
                shrunk
            };
            out_pt[i] = if v == 0.0 { 0.0 } else { v };
            l1_sum += out_pt[i].abs();
        }
        config.l1_lambda * l1_sum
    };

    let psf_l1: f64 = psf.iter().map(|v| v.abs()).sum();
    let w_max = config
        .weights
        .as_ref()
        .map_or(1.0, |w| w.iter().copied().fold(1.0_f64, f64::max));
    let mut lip = (w_max * psf_l1)
        .mul_add(psf_l1, 8.0 * config.tv_lambda / config.tv_eps.max(1e-12))
        .max(1e-6)
        * 0.25;

    let mut cur_total = config.l1_lambda.mul_add(
        x.iter().map(|v| v.abs()).sum::<f64>(),
        eval_smooth_only(&mut op, &x, &mut hu),
    );
    let mut cost_history = Vec::new();
    let mut termination = TerminationReason::MaxIterations;
    let mut niter = 0_usize;

    for iter in 0..config.max_iter {
        niter = iter + 1;
        if config.record_history {
            cost_history.push(cur_total);
        }

        let f_y = eval_smooth_and_grad(&mut op, &y_mom, &mut hu, &mut res, &mut grad);
        let mut l1_next = 0.0_f64;
        let mut f_next = f64::INFINITY;
        for _bt in 0..32 {
            l1_next = prox_step(&y_mom, &grad, lip, &mut x_next);
            f_next = eval_smooth_only(&mut op, &x_next, &mut hu);
            let mut inner = 0.0_f64;
            let mut norm_sq = 0.0_f64;
            for i in 0..n {
                let d = x_next[i] - y_mom[i];
                inner = grad[i].mul_add(d, inner);
                norm_sq = d.mul_add(d, norm_sq);
            }
            let q_bound = (0.5 * lip).mul_add(norm_sq, f_y + inner);
            if f_next <= 1e-12f64.mul_add(f_y.abs().max(1.0), q_bound) {
                break;
            }
            lip *= 2.0;
        }

        let next_total = f_next + l1_next;

        // O'Donoghue & Candès (2015) gradient restart check: (y - x_next) . (x_next - x) > 0
        let mut restart_dot = 0.0_f64;
        let mut step_max_rel = 0.0_f64;
        for i in 0..n {
            let dx = x_next[i] - x[i];
            restart_dot = (y_mom[i] - x_next[i]).mul_add(dx, restart_dot);
            step_max_rel = step_max_rel.max(dx.abs() / x_next[i].abs().max(1.0));
        }

        if restart_dot > 0.0 || next_total > cur_total {
            t_fista = 1.0;
            y_mom.copy_from_slice(&x_next);
        } else {
            let t_next = 0.5 * (1.0 + 4.0f64.mul_add(t_fista * t_fista, 1.0).sqrt());
            let beta = (t_fista - 1.0) / t_next;
            for i in 0..n {
                let m_val = beta.mul_add(x_next[i] - x[i], x_next[i]);
                y_mom[i] = if config.non_negative {
                    m_val.max(0.0)
                } else {
                    m_val
                };
            }
            t_fista = t_next;
        }

        let prev_total = cur_total;
        x.copy_from_slice(&x_next);
        cur_total = next_total;
        lip = (lip * 0.9).max(1e-8);

        if let Some(ref cb) = config.callback
            && cb(niter) == CallbackAction::Stop
        {
            termination = TerminationReason::UserStopped;
            break;
        }
        if step_max_rel <= config.xtol {
            termination = TerminationReason::StepTolerance;
            break;
        }
        if iter >= 2
            && prev_total >= cur_total
            && (prev_total - cur_total) <= config.ftol * prev_total.abs().max(1e-12)
        {
            termination = TerminationReason::CostTolerance;
            break;
        }
    }

    op.forward(&x, &mut hu);
    if !cur_total.is_finite()
        || x.iter().any(|v| !v.is_finite())
        || hu.iter().any(|v| !v.is_finite())
        || cost_history.iter().any(|v| !v.is_finite())
    {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(Deconv2DReport {
        image: x,
        reblurred: hu,
        ny,
        nx,
        objective_cost: cur_total,
        niter,
        termination,
        cost_history,
    })
}

/// Closed-form frequency-domain 2D Wiener / Hunt (1973) regularized deconvolution.
///
/// Evaluates
/// $$\hat{U}(\omega_x, \omega_y) = \frac{\overline{H(\omega_x, \omega_y)} \, Y(\omega_x, \omega_y)}{|H(\omega_x, \omega_y)|^2 + \gamma_0 + \gamma_2 \bigl(4 - 2\cos\omega_x - 2\cos\omega_y\bigr)^2}$$
/// via zero-padded power-of-two 2D radix-2 FFTs with clamped border padding.
#[expect(
    clippy::too_many_arguments,
    reason = "matches (image, ny, nx, psf, ky, kx) 2D deconvolution signature plus two scalar regularizers"
)]
pub fn wiener_deconv_2d(
    image: &[f64],
    ny: usize,
    nx: usize,
    psf: &[f64],
    ky: usize,
    kx: usize,
    noise_to_signal: f64,
    laplacian_reg: f64,
) -> Result<Vec<f64>> {
    let n = ny.saturating_mul(nx);
    if image.len() != n {
        return Err(FitError::LengthMismatch {
            field: "image",
            expected: n,
            got: image.len(),
        });
    }
    if ny < 2 || nx < 2 {
        return Err(FitError::InvalidConfig(
            "wiener_deconv_2d requires ny >= 2 and nx >= 2",
        ));
    }
    if ky == 0 || kx == 0 || ky.is_multiple_of(2) || kx.is_multiple_of(2) {
        return Err(FitError::InvalidConfig(
            "wiener_deconv_2d requires odd positive PSF dimensions ky and kx",
        ));
    }
    if psf.len() != ky.saturating_mul(kx) {
        return Err(FitError::LengthMismatch {
            field: "psf",
            expected: ky * kx,
            got: psf.len(),
        });
    }
    if image.iter().any(|v| !v.is_finite()) || psf.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("image or psf"));
    }
    if !noise_to_signal.is_finite()
        || noise_to_signal < 0.0
        || !laplacian_reg.is_finite()
        || laplacian_reg < 0.0
        || (noise_to_signal == 0.0 && laplacian_reg == 0.0)
    {
        return Err(FitError::InvalidConfig(
            "wiener_deconv_2d requires finite non-negative regularization with noise_to_signal + laplacian_reg > 0",
        ));
    }

    let hy = ky / 2;
    let hx = kx / 2;
    let n_fft_y = (ny + 2 * ky).next_power_of_two().max(4);
    let n_fft_x = (nx + 2 * kx).next_power_of_two().max(4);
    let n_tot = n_fft_y * n_fft_x;

    // Clamped-edge padded image so circular FFT wrap-around happens smoothly in the pad zone
    let mut y_fft = vec![(0.0, 0.0); n_tot];
    for fy in 0..n_fft_y {
        let sy = if fy < ny {
            fy
        } else if fy - ny < (n_fft_y - ny) / 2 {
            ny - 1
        } else {
            0
        };
        for fx in 0..n_fft_x {
            let sx = if fx < nx {
                fx
            } else if fx - nx < (n_fft_x - nx) / 2 {
                nx - 1
            } else {
                0
            };
            y_fft[fy * n_fft_x + fx] = (image[sy * nx + sx], 0.0);
        }
    }

    // Wrap-centered PSF at origin (0, 0) so zero phase shift occurs!
    let mut h_fft = vec![(0.0, 0.0); n_tot];
    for qy in 0..ky {
        let fy = ((qy as isize - hy as isize).rem_euclid(n_fft_y as isize)) as usize;
        for qx in 0..kx {
            let fx = ((qx as isize - hx as isize).rem_euclid(n_fft_x as isize)) as usize;
            h_fft[fy * n_fft_x + fx] = (psf[qy * kx + qx], 0.0);
        }
    }

    let mut col_tmp = Vec::with_capacity(n_fft_y);
    radix2_fft_2d(&mut y_fft, n_fft_y, n_fft_x, false, &mut col_tmp);
    radix2_fft_2d(&mut h_fft, n_fft_y, n_fft_x, false, &mut col_tmp);

    let cos_x: Vec<f64> = (0..n_fft_x)
        .map(|fx| (TAU * (fx as f64) / (n_fft_x as f64)).cos())
        .collect();
    let cos_y: Vec<f64> = (0..n_fft_y)
        .map(|fy| (TAU * (fy as f64) / (n_fft_y as f64)).cos())
        .collect();

    for (fy, &cy) in cos_y.iter().enumerate() {
        let row = fy * n_fft_x;
        for (fx, &cx) in cos_x.iter().enumerate() {
            let (yr, yi) = y_fft[row + fx];
            let (hr, hi) = h_fft[row + fx];
            let h_mag2 = hr.mul_add(hr, hi * hi);
            let lap2 = 2.0f64.mul_add(-(cx + cy), 4.0);
            let denom = laplacian_reg.mul_add(lap2 * lap2, h_mag2 + noise_to_signal).max(1e-30);
            // conj(H) * Y = (hr - i hi) * (yr + i yi) = (hr*yr + hi*yi) + i (hr*yi - hi*yr)
            let nr = hr.mul_add(yr, hi * yi) / denom;
            let ni = hr.mul_add(yi, -(hi * yr)) / denom;
            if !nr.is_finite() || !ni.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            y_fft[row + fx] = (nr, ni);
        }
    }

    radix2_fft_2d(&mut y_fft, n_fft_y, n_fft_x, true, &mut col_tmp);

    let mut out = Vec::with_capacity(n);
    for iy in 0..ny {
        let row = iy * n_fft_x;
        for ix in 0..nx {
            let v = y_fft[row + ix].0;
            if !v.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            out.push(v);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use crate::error::FitError;

    use super::{
        EdgePadding, FistaDeconvConfig, Psf2DOperator, RlDeconvConfig, fista_deconv_2d,
        richardson_lucy_2d, wiener_deconv_2d,
    };

    #[test]
    fn deconv2d_solvers_reject_overflowing_inputs() {
        let image = [1e308, -1e308, 1e308, -1e308];
        let psf = [1e308];
        let res = wiener_deconv_2d(&image, 2, 2, &psf, 1, 1, 1.0, 0.0);
        assert!(
            matches!(res, Err(FitError::NonFiniteEvaluation)),
            "expected NonFiniteEvaluation on overflowing Wiener inputs, got {res:?}"
        );

        let pos_image = [1e308, 1e308, 1e308, 1e308];
        let unit_psf = [1.0];
        let rl_cfg = RlDeconvConfig {
            max_iter: 2,
            ..RlDeconvConfig::default()
        };
        assert!(
            matches!(
                richardson_lucy_2d(&pos_image, 2, 2, &unit_psf, 1, 1, &rl_cfg),
                Err(FitError::NonFiniteEvaluation)
            ),
            "expected NonFiniteEvaluation on overflowing RL inputs"
        );

        let fista_cfg = FistaDeconvConfig {
            max_iter: 2,
            ..FistaDeconvConfig::default()
        };
        assert!(
            matches!(
                fista_deconv_2d(&pos_image, 2, 2, &unit_psf, 1, 1, &fista_cfg),
                Err(FitError::NonFiniteEvaluation)
            ),
            "expected NonFiniteEvaluation on overflowing FISTA inputs"
        );
    }

    #[test]
    fn psf2d_operator_satisfies_exact_adjoint_identity_for_clamp_and_zero() {
        let ny = 19_usize;
        let nx = 23_usize;
        let ky = 5_usize;
        let kx = 7_usize;
        let n = ny * nx;
        // Intentionally asymmetric non-separable PSF to catch any flip/offset bug!
        let psf: Vec<f64> = (0..(ky * kx))
            .map(|i| (i as f64).mul_add(0.73, 0.4).sin().mul_add(0.4, 0.6))
            .collect();
        let u: Vec<f64> = (0..n)
            .map(|i| (i as f64).mul_add(1.17, 0.2).cos().mul_add(2.3, 1.1))
            .collect();
        let r: Vec<f64> = (0..n)
            .map(|i| (i as f64).mul_add(0.59, -0.8).sin().mul_add(1.7, -0.3))
            .collect();

        for padding in [EdgePadding::Zero, EdgePadding::Clamp] {
            let mut op = Psf2DOperator::new(ny, nx, &psf, ky, kx, padding).unwrap();
            let mut hu = vec![0.0_f64; n];
            let mut htr = vec![0.0_f64; n];
            op.forward(&u, &mut hu);
            op.adjoint(&r, &mut htr);
            let lhs: f64 = hu.iter().zip(r.iter()).map(|(&a, &b)| a * b).sum();
            let rhs: f64 = u.iter().zip(htr.iter()).map(|(&a, &b)| a * b).sum();
            assert!(
                (lhs - rhs).abs() <= 1e-11 * lhs.abs().max(1.0),
                "adjoint mismatch for {padding:?}: <Hu, r> = {lhs}, <u, H^T r> = {rhs}"
            );
        }
    }
}
