//! Ordinary Differential Equation (`ODE`) initial-value trajectory fitting.
//!
//! Integrates vector fields via either:
//! - [`OdeMethod::Dopri5`] (default): embedded explicit Dormand–Prince 5(4) (`DOPRI5`) with
//!   4th-order continuous dense output for non-stiff systems, or
//! - [`OdeMethod::StiffTrBdf2`]: $L$-stable implicit Trapezoidal–BDF2 (`TR-BDF2`, Hosea &
//!   Shampine 1996) with embedded 3rd-order stiff-filtered error control and $C^1$ cubic Hermite
//!   dense output for stiff reaction networks, Bateman decay chains, and pharmacokinetics.
//!
//! Both integrators propagate exact forward-mode [`Dual`] sensitivities and second-order
//! [`Jet2`] directional derivatives.
//!
//! Implement [`OdeSystem`] (or use [`ode_component!`](crate::ode_component) for inline closure
//! systems) and wrap it in [`OdeComponent`] to fit kinetic rate constants, compartmental models,
//! epidemic/population dynamics, or nonlinear oscillators with any `rslmfit` solver, objective,
//! prior, or sampler.
//!
//! Supports both:
//! - Single-channel time series (`Component<f64>`, observing a selected state index $0..D$), and
//! - Multi-channel simultaneous state trajectories (`Component<ChannelPoint<f64>>`, observing all
//!   measured compartments in a single forward integration pass).
//!
//! # References
//! - Dormand, J. R., & Prince, P. J. (1980), *"A family of embedded Runge-Kutta formulae"*,
//!   *J. Comput. Appl. Math.* 6(1), 19–26 (<https://doi.org/10.1016/0771-050X(80)90013-3>).
//! - Shampine, L. F. (1986), *"Some practical Runge-Kutta formulas"*, *Math. Comp.* 46(173),
//!   135–150 (<https://doi.org/10.1090/S0025-5718-1986-0815836-3>).
//! - Hosea, M. E., & Shampine, L. F. (1996), *"Analysis and implementation of TR-BDF2"*,
//!   *Appl. Numer. Math.* 20(1–2), 21–37 (<https://doi.org/10.1016/0168-9274(95)00115-8>).
//! - Hairer, E., & Wanner, G. (1996), *Solving Ordinary Differential Equations II: Stiff and
//!   Differential-Algebraic Problems*, 2nd ed., Springer (<https://doi.org/10.1007/978-3-642-05221-7>).

use std::any::TypeId;
use std::cell::RefCell;
use std::sync::Arc;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::autodiff::{Dual, Jet2, Scalar};
use crate::component::{Component, ParamSpec};
use crate::expr::Model;
use crate::multi_output::ChannelPoint;
use crate::params::ParamId;

/// Thread-local reusable buffers for [`OdeComponent`] evaluation so repeated
/// `eval`, `eval_and_jacobian`, and `eval_jet2` calls perform zero heap allocations.
struct OdeScratch {
    reqs: Vec<(f64, usize)>,
    fwd: Vec<(f64, usize, usize)>,
    bwd: Vec<(f64, usize, usize)>,
    trbdf2_params_val: Vec<f64>,
    trbdf2_params_dual: Vec<Dual>,
    sens_buf: Vec<f64>,
}

impl OdeScratch {
    const fn new() -> Self {
        Self {
            reqs: Vec::new(),
            fwd: Vec::new(),
            bwd: Vec::new(),
            trbdf2_params_val: Vec::new(),
            trbdf2_params_dual: Vec::new(),
            sens_buf: Vec::new(),
        }
    }
}

std::thread_local! {
    static ODE_SCRATCH: RefCell<OdeScratch> = const { RefCell::new(OdeScratch::new()) };
}

// Dormand & Prince (1980) RK5(4)7M Butcher tableau constants.
const C2: f64 = 1.0 / 5.0;
const C3: f64 = 3.0 / 10.0;
const C4: f64 = 4.0 / 5.0;
const C5: f64 = 8.0 / 9.0;

const A21: f64 = 1.0 / 5.0;

const A31: f64 = 3.0 / 40.0;
const A32: f64 = 9.0 / 40.0;

const A41: f64 = 44.0 / 45.0;
const A42: f64 = -56.0 / 15.0;
const A43: f64 = 32.0 / 9.0;

const A51: f64 = 19_372.0 / 6_561.0;
const A52: f64 = -25_360.0 / 2_187.0;
const A53: f64 = 64_448.0 / 6_561.0;
const A54: f64 = -212.0 / 729.0;

const A61: f64 = 9_017.0 / 3_168.0;
const A62: f64 = -355.0 / 33.0;
const A63: f64 = 46_732.0 / 5_247.0;
const A64: f64 = 49.0 / 176.0;
const A65: f64 = -5_103.0 / 18_656.0;

// 5th-order propagation weights (also row 7 for FSAL).
const B1: f64 = 35.0 / 384.0;
const B3: f64 = 500.0 / 1_113.0;
const B4: f64 = 125.0 / 192.0;
const B5: f64 = -2_187.0 / 6_784.0;
const B6: f64 = 11.0 / 84.0;

// Embedded 5th - 4th order error weights e_i = b_i - b_hat_i.
const E1: f64 = 71.0 / 57_600.0;
const E3: f64 = -71.0 / 16_695.0;
const E4: f64 = 71.0 / 1_920.0;
const E5: f64 = -17_253.0 / 339_200.0;
const E6: f64 = 22.0 / 525.0;
const E7: f64 = -1.0 / 40.0;

// 4th-order continuous dense-output coefficients (Hairer, Nørsett & Wanner, DOPRI5).
const D1: f64 = -12_715_105_075.0 / 11_282_082_432.0;
const D3: f64 = 87_487_479_700.0 / 32_700_410_799.0;
const D4: f64 = -10_690_763_975.0 / 1_880_347_072.0;
const D5: f64 = 701_980_252_875.0 / 199_316_789_632.0;
const D6: f64 = -1_453_857_185.0 / 822_651_844.0;
const D7: f64 = 69_997_945.0 / 29_380_423.0;

/// Time-stepping algorithm used by [`OdeComponent`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum OdeMethod {
    /// Explicit embedded Dormand–Prince 5(4) (`DOPRI5`) with 4th-order continuous dense output
    /// (default; fastest for non-stiff and mildly stiff systems).
    #[default]
    Dopri5,
    /// $L$-stable implicit Trapezoidal–BDF2 (`TR-BDF2`, Hosea & Shampine 1996) with embedded
    /// 3rd-order stiff-filtered error control and $C^1$ cubic Hermite dense output (recommended
    /// for stiff chemical kinetics, multi-scale Bateman decay chains, and stiff compartments).
    StiffTrBdf2,
}

/// Adaptive step-size and method configuration for [`OdeComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OdeConfig {
    /// Integration method ([`OdeMethod::Dopri5`] or [`OdeMethod::StiffTrBdf2`]).
    pub method: OdeMethod,
    /// Relative local error tolerance (default `1e-8`).
    pub rtol: f64,
    /// Absolute local error tolerance (default `1e-10`).
    pub atol: f64,
    /// Maximum accepted/rejected adaptive steps per directional pass (default `20_000`).
    pub max_steps: usize,
    /// Optional explicit initial step size $|h_0| > 0$ (`None` selects automatically).
    pub initial_step: Option<f64>,
}

impl Default for OdeConfig {
    fn default() -> Self {
        Self {
            method: OdeMethod::Dopri5,
            rtol: 1e-8,
            atol: 1e-10,
            max_steps: 20_000,
            initial_step: None,
        }
    }
}

impl OdeConfig {
    /// Construct an [`OdeConfig`] configured for $L$-stable stiff integration
    /// ([`OdeMethod::StiffTrBdf2`]) with sensible stiff default tolerances (`rtol = 1e-6`, `atol = 1e-9`).
    #[must_use]
    pub const fn stiff() -> Self {
        Self {
            method: OdeMethod::StiffTrBdf2,
            rtol: 1e-6,
            atol: 1e-9,
            max_steps: 20_000,
            initial_step: None,
        }
    }

    /// Select the ODE integration algorithm ([`OdeMethod::Dopri5`] or [`OdeMethod::StiffTrBdf2`]).
    #[must_use]
    pub const fn with_method(mut self, method: OdeMethod) -> Self {
        self.method = method;
        self
    }

    /// Set relative (`rtol > 0`) and absolute (`atol > 0`) local truncation tolerances.
    #[must_use]
    pub const fn with_tolerances(mut self, rtol: f64, atol: f64) -> Self {
        self.rtol = rtol;
        self.atol = atol;
        self
    }

    /// Set maximum allowed integration steps per trajectory evaluation.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Set an explicit initial step size $|h_0| > 0$.
    #[must_use]
    pub const fn with_initial_step(mut self, h0: f64) -> Self {
        self.initial_step = Some(h0);
        self
    }
}

/// `D`-dimensional ordinary differential equation system
/// $\frac{\mathrm{d}\mathbf{y}}{\mathrm{d}t} = \mathbf{f}(t, \mathbf{y}; \boldsymbol{\theta})$
/// generic over [`Scalar`] (`f64`, [`Dual`], and [`Jet2`]).
///
/// Both [`OdeSystem::initial_state`] and [`OdeSystem::rhs`] receive `&[S]`, so initial
/// conditions and kinetic rate constants alike propagate exact machine-precision first and
/// second derivatives automatically.
pub trait OdeSystem<const D: usize>: std::fmt::Debug + Send + Sync + 'static {
    /// Initial time $t_0$ at which [`OdeSystem::initial_state`] is specified (default `0.0`).
    fn t0(&self) -> f64 {
        0.0
    }

    /// Initial state vector $\mathbf{y}(t_0; \boldsymbol{\theta})$.
    fn initial_state<S: Scalar>(&self, params: &[S]) -> [S; D];

    /// Right-hand side vector field $\frac{\mathrm{d}\mathbf{y}}{\mathrm{d}t} = \mathbf{f}(t, \mathbf{y}; \boldsymbol{\theta})$.
    fn rhs<S: Scalar>(&self, t: S, y: &[S; D], params: &[S]) -> [S; D];
}

#[inline]
fn eval_dense_state<S: Scalar, const D: usize>(
    theta: f64,
    r1: &[S; D],
    r2: &[S; D],
    r3: &[S; D],
    r4: &[S; D],
    r5: &[S; D],
    channel: usize,
) -> S {
    let th = S::constant(theta);
    let th1 = S::constant(1.0 - theta);
    r1[channel] + th * (r2[channel] + th1 * (r3[channel] + th * (r4[channel] + th1 * r5[channel])))
}

/// Integrate `sys` in direction `dir` (`+1.0` forward or `-1.0` backward from `t0`) across
/// sorted target requests `(t_req, channel, out_slot)`.
///
/// Step size control depends strictly on primal `.value()` so `f64`, `Dual`, and `Jet2`
/// follow the exact same discrete step sequence (eliminating adaptive step-rejection jitter
/// from sensitivity Jacobians).
fn integrate_direction<S: Scalar, const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    params: &[S],
    t0: f64,
    dir: f64,
    targets: &[(f64, usize, usize)],
    cfg: &OdeConfig,
    out: &mut [S],
) -> bool {
    if targets.is_empty() {
        return true;
    }
    let rtol = cfg.rtol.max(1e-14);
    let atol = cfg.atol.max(1e-15);

    let mut y = sys.initial_state(params);
    if y.iter().any(|v| !v.value().is_finite()) {
        return false;
    }

    let mut idx = 0_usize;
    while idx < targets.len() && (targets[idx].0 - t0).abs() <= 1e-15 {
        let (_, ch, slot) = targets[idx];
        out[slot] = if ch < D { y[ch] } else { S::constant(f64::NAN) };
        idx += 1;
    }
    if idx >= targets.len() {
        return true;
    }

    let t_end = targets[targets.len() - 1].0;
    let total_span = (t_end - t0).abs();
    let mut k1 = sys.rhs(S::constant(t0), &y, params);
    if k1.iter().any(|v| !v.value().is_finite()) {
        return false;
    }

    // Hairer-Nørsett-Wanner starting step estimate based on primal norms.
    let mut h_mag = cfg.initial_step.map_or_else(
        || {
            let mut d0_sq = 0.0_f64;
            let mut d1_sq = 0.0_f64;
            for c in 0..D {
                let sc = rtol * y[c].value().abs() + atol;
                let r0 = y[c].value() / sc;
                let r1v = k1[c].value() / sc;
                d0_sq += r0 * r0;
                d1_sq += r1v * r1v;
            }
            let d0 = (d0_sq / (D as f64)).sqrt();
            let d1 = (d1_sq / (D as f64)).sqrt();
            let h0 = if d0 < 1e-5 || d1 < 1e-5 {
                1e-6
            } else {
                0.01 * (d0 / d1)
            };
            h0.clamp(1e-12, total_span.max(1e-12))
        },
        |h_init| h_init.abs().clamp(1e-12, total_span.max(1e-12)),
    );

    let mut t = t0;
    let zero = S::constant(0.0);
    let mut y_stage = [zero; D];
    let mut y_next = [zero; D];
    let mut r2 = [zero; D];
    let mut r3 = [zero; D];
    let mut r4 = [zero; D];
    let mut r5 = [zero; D];

    for _step in 0..cfg.max_steps {
        let rem = (t_end - t) * dir;
        if rem <= 1e-15 {
            while idx < targets.len() {
                let (_, ch, slot) = targets[idx];
                out[slot] = if ch < D { y[ch] } else { S::constant(f64::NAN) };
                idx += 1;
            }
            return true;
        }
        if h_mag > rem {
            h_mag = rem;
        }
        let h = dir * h_mag;
        let hs = S::constant(h);

        // Stage 2
        for c in 0..D {
            y_stage[c] = y[c] + hs * (S::constant(A21) * k1[c]);
        }
        let k2 = sys.rhs(S::constant(C2 * h + t), &y_stage, params);

        // Stage 3
        for c in 0..D {
            y_stage[c] = y[c] + hs * (S::constant(A31) * k1[c] + S::constant(A32) * k2[c]);
        }
        let k3 = sys.rhs(S::constant(C3 * h + t), &y_stage, params);

        // Stage 4
        for c in 0..D {
            y_stage[c] = y[c]
                + hs * (S::constant(A41) * k1[c]
                    + S::constant(A42) * k2[c]
                    + S::constant(A43) * k3[c]);
        }
        let k4 = sys.rhs(S::constant(C4 * h + t), &y_stage, params);

        // Stage 5
        for c in 0..D {
            y_stage[c] = y[c]
                + hs * (S::constant(A51) * k1[c]
                    + S::constant(A52) * k2[c]
                    + S::constant(A53) * k3[c]
                    + S::constant(A54) * k4[c]);
        }
        let k5 = sys.rhs(S::constant(C5 * h + t), &y_stage, params);

        // Stage 6
        for c in 0..D {
            y_stage[c] = y[c]
                + hs * (S::constant(A61) * k1[c]
                    + S::constant(A62) * k2[c]
                    + S::constant(A63) * k3[c]
                    + S::constant(A64) * k4[c]
                    + S::constant(A65) * k5[c]);
        }
        let t_next = t + h;
        let k6 = sys.rhs(S::constant(t_next), &y_stage, params);

        // 5th-order candidate y_next and FSAL stage 7
        for c in 0..D {
            y_next[c] = y[c]
                + hs * (S::constant(B1) * k1[c]
                    + S::constant(B3) * k3[c]
                    + S::constant(B4) * k4[c]
                    + S::constant(B5) * k5[c]
                    + S::constant(B6) * k6[c]);
        }
        if y_next.iter().any(|v| !v.value().is_finite()) {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }
        let k7 = sys.rhs(S::constant(t_next), &y_next, params);
        if k7.iter().any(|v| !v.value().is_finite()) {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }

        // Primal-only normalized error norm so Dual/Jet2 trajectories share exact step sequence!
        let mut err_sq = 0.0_f64;
        for c in 0..D {
            let e_sum = E7 * k7[c].value() + E6 * k6[c].value() + E5 * k5[c].value() + E4 * k4[c].value() + E3 * k3[c].value() + E1 * k1[c].value();
            let e_c = h * e_sum;
            let scale = rtol * y[c].value().abs().max(y_next[c].value().abs()) + atol;
            let ratio = e_c / scale;
            err_sq += ratio * ratio;
        }
        let err = (err_sq / (D as f64)).sqrt();

        if err <= 1.0 {
            // Accepted step: evaluate 4th-order dense output for all target points inside (t, t_next].
            if idx < targets.len() && (targets[idx].0 - t) * dir <= h_mag + 1e-15 {
                for c in 0..D {
                    r2[c] = y_next[c] - y[c];
                    r3[c] = hs * k1[c] - r2[c];
                    r4[c] = r2[c] - hs * k7[c] - r3[c];
                    r5[c] = hs
                        * (S::constant(D1) * k1[c]
                            + S::constant(D3) * k3[c]
                            + S::constant(D4) * k4[c]
                            + S::constant(D5) * k5[c]
                            + S::constant(D6) * k6[c]
                            + S::constant(D7) * k7[c]);
                }
                while idx < targets.len() {
                    let (t_req, ch, slot) = targets[idx];
                    let dist = (t_req - t) * dir;
                    if dist <= h_mag + 1e-14 {
                        let theta = if h_mag > 0.0 {
                            (dist / h_mag).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        out[slot] = if ch < D {
                            eval_dense_state(theta, &y, &r2, &r3, &r4, &r5, ch)
                        } else {
                            S::constant(f64::NAN)
                        };
                        idx += 1;
                    } else {
                        break;
                    }
                }
            }

            t = t_next;
            y = y_next;
            k1 = k7; // FSAL!

            if idx >= targets.len() {
                return true;
            }
            let fac = if err <= 1e-20 {
                5.0
            } else {
                (0.9 * err.powf(-0.2)).clamp(0.2, 5.0)
            };
            h_mag *= fac;
        } else {
            let fac = (0.9 * err.powf(-0.25)).clamp(0.1, 0.5);
            h_mag *= fac;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
        }
    }

    false
}

fn eval_hermite_state<S: Scalar, const D: usize>(
    theta: f64,
    h: f64,
    y0: &[S; D],
    f0: &[S; D],
    y1: &[S; D],
    f1: &[S; D],
    channel: usize,
) -> S {
    // 4th-order C1 cubic Hermite interpolant on [t_n, t_n + h]:
    //   H00(s) = (1 + 2s)(1 - s)^2,  H10(s) = s (1 - s)^2
    //   H01(s) = s^2 (3 - 2s),       H11(s) = s^2 (s - 1)
    let s = theta;
    let omt = 1.0 - s;
    let h00 = (2.0f64 * s + 1.0) * omt * omt;
    let h10 = s * omt * omt * h;
    let h01 = s * s * ((-2.0f64) * s + 3.0);
    let h11 = s * s * (s - 1.0) * h;
    S::constant(h00) * y0[channel]
        + S::constant(h10) * f0[channel]
        + S::constant(h01) * y1[channel]
        + S::constant(h11) * f1[channel]
}

/// Zero-allocation stack-resident LU factorization with partial pivoting for small
/// compile-time-sized ODE systems (`const D: usize`).
#[derive(Debug, Clone, Copy)]
struct StackLu<const D: usize> {
    lu: [[f64; D]; D],
    piv: [usize; D],
}

impl<const D: usize> StackLu<D> {
    fn factorize(mut a: [[f64; D]; D]) -> Option<Self> {
        let mut piv = [0_usize; D];
        for (i, slot) in piv.iter_mut().enumerate() {
            *slot = i;
        }
        for k in 0..D {
            let mut p_row = k;
            let mut max_val = a[k][k].abs();
            for (r, row) in a.iter().enumerate().skip(k + 1) {
                let v = row[k].abs();
                if v > max_val {
                    max_val = v;
                    p_row = r;
                }
            }
            if !max_val.is_finite() || max_val <= 1e-300 {
                return None;
            }
            if p_row != k {
                a.swap(k, p_row);
                piv.swap(k, p_row);
            }
            let pivot = a[k][k];
            for i in (k + 1)..D {
                let factor = a[i][k] / pivot;
                if !factor.is_finite() {
                    return None;
                }
                a[i][k] = factor;
                for j in (k + 1)..D {
                    a[i][j] -= factor * a[k][j];
                }
            }
        }
        Some(Self { lu: a, piv })
    }

    fn solve_f64(&self, rhs: &[f64; D]) -> Option<[f64; D]> {
        let mut x = [0.0_f64; D];
        for i in 0..D {
            let mut sum = rhs[self.piv[i]];
            for j in 0..i {
                sum -= self.lu[i][j] * x[j];
            }
            x[i] = sum;
        }
        for i in (0..D).rev() {
            let mut sum = x[i];
            for j in (i + 1)..D {
                sum -= self.lu[i][j] * x[j];
            }
            let xi = sum / self.lu[i][i];
            if !xi.is_finite() {
                return None;
            }
            x[i] = xi;
        }
        Some(x)
    }

    fn solve_scalar<S: Scalar>(&self, rhs: &[S; D]) -> Option<[S; D]> {
        let mut x = [S::constant(0.0); D];
        for i in 0..D {
            let mut sum = rhs[self.piv[i]];
            for j in 0..i {
                sum -= S::constant(self.lu[i][j]) * x[j];
            }
            x[i] = sum;
        }
        for i in (0..D).rev() {
            let mut sum = x[i];
            for j in (i + 1)..D {
                sum -= S::constant(self.lu[i][j]) * x[j];
            }
            let xi = sum / S::constant(self.lu[i][i]);
            if !xi.value().is_finite() {
                return None;
            }
            x[i] = xi;
        }
        Some(x)
    }
}

fn build_trbdf2_lu<const D: usize>(jy: &[[f64; D]; D], beta: f64) -> Option<StackLu<D>> {
    let mut m_mat = [[0.0_f64; D]; D];
    for r in 0..D {
        for c in 0..D {
            let diag = if r == c { 1.0 } else { 0.0 };
            m_mat[r][c] = diag - beta * jy[r][c];
        }
    }
    StackLu::factorize(m_mat)
}

fn compute_ode_state_jacobian<const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    t: f64,
    y: &[f64; D],
    params_dual: &[Dual],
) -> Option<[[f64; D]; D]> {
    let t_d = Dual::constant(t);
    let mut y_d = [Dual::constant(0.0); D];
    for c in 0..D {
        y_d[c] = Dual::constant(y[c]);
    }
    let mut jac = [[0.0_f64; D]; D];
    for col in 0..D {
        y_d[col] = Dual::variable(y[col]);
        let f_d = sys.rhs(t_d, &y_d, params_dual);
        y_d[col] = Dual::constant(y[col]);
        for row in 0..D {
            if !f_d[row].re.is_finite() || !f_d[row].eps.is_finite() {
                return None;
            }
            jac[row][col] = f_d[row].eps;
        }
    }
    Some(jac)
}

#[expect(
    clippy::too_many_arguments,
    reason = "implicit stage solver takes ODE system, stage time, step factor, RHS anchor, initial guess, tolerances, and cached LU"
)]
/// Solve the primal implicit stage equation $y - \beta f(t_{\text{stage}}, y, p) = r$
/// via modified Newton iteration with lazy Jacobian refresh.
fn solve_trbdf2_primal<const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    t_stage: f64,
    beta: f64,
    r_val: &[f64; D],
    y_guess: &[f64; D],
    params_val: &[f64],
    params_dual: &[Dual],
    rtol: f64,
    atol: f64,
    cached_lu: &mut Option<StackLu<D>>,
) -> Option<[f64; D]> {
    let mut y_cur = *y_guess;
    let mut jac_fresh = if cached_lu.is_none() {
        let jy = compute_ode_state_jacobian(sys, t_stage, &y_cur, params_dual)?;
        *cached_lu = Some(build_trbdf2_lu(&jy, beta)?);
        true
    } else {
        false
    };

    // `res_vec` and `delta` are normalized by `sc = rtol * |y| + atol`, so `newton_tol` is
    // dimensionless in units of `(rtol, atol)` (Hairer & Wanner, Solving ODEs II, Ch. IV.8).
    let newton_tol = (10.0 * f64::EPSILON / rtol).max(1e-4_f64.min(0.03 * rtol.sqrt()));
    let mut prev_norm = f64::INFINITY;
    let mut converged = false;
    let mut res_vec = [0.0_f64; D];

    for iter in 0..12 {
        let f_cur = sys.rhs(t_stage, &y_cur, params_val);
        if f_cur.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut res_scaled_sq = 0.0_f64;
        for c in 0..D {
            let g_c = (-beta) * f_cur[c] + y_cur[c] - r_val[c];
            res_vec[c] = g_c;
            let sc = rtol * y_cur[c].abs() + atol;
            let rn = g_c / sc;
            res_scaled_sq += rn * rn;
        }
        let res_norm = (res_scaled_sq / (D as f64)).sqrt();
        if iter > 0 && res_norm <= 0.1 * newton_tol {
            converged = true;
            break;
        }

        let delta = cached_lu.as_ref()?.solve_f64(&res_vec)?;
        let mut step_sq = 0.0_f64;
        for c in 0..D {
            let sc = rtol * y_cur[c].abs().max((y_cur[c] - delta[c]).abs()) + atol;
            let sn = delta[c] / sc;
            step_sq += sn * sn;
        }
        let step_norm = (step_sq / (D as f64)).sqrt();

        // Refresh Jacobian if cached matrix is converging too slowly.
        if iter >= 1 && !jac_fresh && step_norm > 0.35 * prev_norm {
            let jy = compute_ode_state_jacobian(sys, t_stage, &y_cur, params_dual)?;
            let fresh_lu = build_trbdf2_lu(&jy, beta)?;
            let fresh_delta = fresh_lu.solve_f64(&res_vec)?;
            let mut fresh_sq = 0.0_f64;
            for c in 0..D {
                y_cur[c] -= fresh_delta[c];
                let sc = rtol * y_cur[c].abs() + atol;
                let sn = fresh_delta[c] / sc;
                fresh_sq += sn * sn;
            }
            *cached_lu = Some(fresh_lu);
            jac_fresh = true;
            let fresh_norm = (fresh_sq / (D as f64)).sqrt();
            if fresh_norm <= newton_tol {
                converged = true;
                break;
            }
            prev_norm = fresh_norm;
            continue;
        }

        for c in 0..D {
            y_cur[c] -= delta[c];
        }
        if step_norm <= newton_tol {
            converged = true;
            break;
        }
        prev_norm = step_norm;
        jac_fresh = false;
    }

    converged.then_some(y_cur)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal TR-BDF2 stage solver passes state, Jacobian cache, and scalar scratch"
)]
fn solve_trbdf2_stage<S: Scalar + 'static, const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    t_stage: f64,
    beta: f64,
    r_stage: &[S; D],
    y_guess: &[f64; D],
    params: &[S],
    params_val: &[f64],
    params_dual: &[Dual],
    rtol: f64,
    atol: f64,
    cached_lu: &mut Option<StackLu<D>>,
) -> Option<[S; D]> {
    let mut r_val = [0.0_f64; D];
    for c in 0..D {
        r_val[c] = r_stage[c].value();
    }

    let y_cur = solve_trbdf2_primal(
        sys,
        t_stage,
        beta,
        &r_val,
        y_guess,
        params_val,
        params_dual,
        rtol,
        atol,
        cached_lu,
    )?;

    let mut y_s = [S::constant(0.0); D];
    for c in 0..D {
        y_s[c] = S::constant(y_cur[c]);
    }
    if TypeId::of::<S>() == TypeId::of::<f64>() {
        return Some(y_s);
    }

    // Exact Implicit-Function-Theorem lift for Dual (1 pass) and Jet2 (2 passes)
    // using the exact state Jacobian J_y(y_*) at the converged primal root y_*.
    let jy_exact = compute_ode_state_jacobian(sys, t_stage, &y_cur, params_dual)?;
    let lu_exact = build_trbdf2_lu(&jy_exact, beta)?;
    *cached_lu = Some(lu_exact);

    let n_lifts = if TypeId::of::<S>() == TypeId::of::<Jet2>() {
        2
    } else {
        1
    };
    let t_s = S::constant(t_stage);
    let beta_s = S::constant(beta);
    for _ in 0..n_lifts {
        let f_s = sys.rhs(t_s, &y_s, params);
        let mut g_s = [S::constant(0.0); D];
        for c in 0..D {
            g_s[c] = y_s[c] - beta_s * f_s[c] - r_stage[c];
        }
        let corr = lu_exact.solve_scalar(&g_s)?;
        for row in 0..D {
            y_s[row] -= corr[row];
        }
    }
    if y_s.iter().any(|v| !v.value().is_finite()) {
        return None;
    }
    Some(y_s)
}

/// Integrate `sys` with $L$-stable implicit `TR-BDF2` (Hosea & Shampine 1996) in direction `dir`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal TR-BDF2 integrator passes caller-owned scratch buffers to avoid allocations"
)]
fn integrate_direction_trbdf2<S: Scalar + 'static, const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    params: &[S],
    t0: f64,
    dir: f64,
    targets: &[(f64, usize, usize)],
    cfg: &OdeConfig,
    params_val: &mut Vec<f64>,
    params_dual: &mut Vec<Dual>,
    out: &mut [S],
) -> bool {
    if targets.is_empty() {
        return true;
    }
    let rtol = cfg.rtol.max(1e-13);
    let atol = cfg.atol.max(1e-15);

    params_val.clear();
    params_val.extend(params.iter().map(|p| p.value()));
    params_dual.clear();
    params_dual.extend(params_val.iter().map(|&v| Dual::constant(v)));

    let mut y = sys.initial_state(params);
    if y.iter().any(|v| !v.value().is_finite()) {
        return false;
    }

    let mut idx = 0_usize;
    while idx < targets.len() && (targets[idx].0 - t0).abs() <= 1e-15 {
        let (_, ch, slot) = targets[idx];
        out[slot] = if ch < D { y[ch] } else { S::constant(f64::NAN) };
        idx += 1;
    }
    if idx >= targets.len() {
        return true;
    }

    let t_end = targets[targets.len() - 1].0;
    let total_span = (t_end - t0).abs();
    let mut f_n = sys.rhs(S::constant(t0), &y, params);
    if f_n.iter().any(|v| !v.value().is_finite()) {
        return false;
    }

    let mut h_mag = cfg.initial_step.map_or_else(
        || {
            let mut d0_sq = 0.0_f64;
            let mut d1_sq = 0.0_f64;
            for c in 0..D {
                let sc = rtol * y[c].value().abs() + atol;
                let r0 = y[c].value() / sc;
                let r1v = f_n[c].value() / sc;
                d0_sq += r0 * r0;
                d1_sq += r1v * r1v;
            }
            let d0 = (d0_sq / (D as f64)).sqrt();
            let d1 = (d1_sq / (D as f64)).sqrt();
            let h0 = if d0 < 1e-5 || d1 < 1e-5 {
                1e-6
            } else {
                0.01 * (d0 / d1)
            };
            h0.clamp(1e-14, total_span.max(1e-14))
        },
        |h_init| h_init.abs().clamp(1e-14, total_span.max(1e-14)),
    );

    // Hosea & Shampine (1996) TR-BDF2 constants for gamma = 2 - sqrt(2).
    let gamma = 2.0 - std::f64::consts::SQRT_2;
    let d_coeff = 0.5f64 * -std::f64::consts::SQRT_2 + 1.0;
    let w_gamma = 0.5 * (1.0 + std::f64::consts::SQRT_2);
    let w_0 = 0.5 * (1.0 - std::f64::consts::SQRT_2);
    let b_gamma = 1.0 / (6.0 * gamma * (1.0 - gamma));
    let b_1 = (3.0f64 * -gamma + 2.0) / (6.0 * (1.0 - gamma));
    let b_0 = (3.0f64 * gamma + -1.0) / (6.0 * gamma);
    let half_omd = 0.5 * (1.0 - d_coeff);
    let e_k0 = half_omd - b_0;
    let e_kg = half_omd - b_gamma;
    let e_k1 = d_coeff - b_1;

    let mut t = t0;
    let zero = S::constant(0.0);
    let mut r1 = [zero; D];
    let mut r2 = [zero; D];
    let mut e_raw_vec = [0.0_f64; D];

    for _step in 0..cfg.max_steps {
        let rem = (t_end - t) * dir;
        if rem <= 1e-15 {
            while idx < targets.len() {
                let (_, ch, slot) = targets[idx];
                out[slot] = if ch < D { y[ch] } else { S::constant(f64::NAN) };
                idx += 1;
            }
            return true;
        }
        if h_mag > rem {
            h_mag = rem;
        }
        let h = dir * h_mag;
        let beta = d_coeff * h;
        let beta_s = S::constant(beta);

        // Stage 1 (Trapezoidal Rule to t_gamma = t + gamma * h):
        //   y_gamma - beta * f(t_gamma, y_gamma) = y + beta * f_n
        let t_gamma = gamma * h + t;
        let mut y_guess1 = [0.0_f64; D];
        for c in 0..D {
            r1[c] = y[c] + beta_s * f_n[c];
            y_guess1[c] = (gamma * h) * f_n[c].value() + y[c].value();
        }
        let mut stage_lu: Option<StackLu<D>> = None;
        let Some(y_gamma) = solve_trbdf2_stage(
            sys,
            t_gamma,
            beta,
            &r1,
            &y_guess1,
            params,
            params_val,
            params_dual,
            rtol,
            atol,
            &mut stage_lu,
        ) else {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        };
        let f_gamma = sys.rhs(S::constant(t_gamma), &y_gamma, params);
        if f_gamma.iter().any(|v| !v.value().is_finite()) {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }

        // Stage 2 (BDF2 to t_next = t + h, sharing the identical diagonal beta = d * h!):
        //   y_next - beta * f(t_next, y_next) = w_gamma * y_gamma + w_0 * y
        let t_next = t + h;
        let mut y_guess2 = [0.0_f64; D];
        let inv_gamma = 1.0 / gamma;
        for c in 0..D {
            r2[c] = S::constant(w_gamma) * y_gamma[c] + S::constant(w_0) * y[c];
            // Linear extrapolation from (t, y) through (t_gamma, y_gamma) to t_next
            y_guess2[c] = inv_gamma * (y_gamma[c].value() - y[c].value()) + y[c].value();
        }
        let Some(y_next) = solve_trbdf2_stage(
            sys,
            t_next,
            beta,
            &r2,
            &y_guess2,
            params,
            params_val,
            params_dual,
            rtol,
            atol,
            &mut stage_lu,
        ) else {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        };
        let f_next = sys.rhs(S::constant(t_next), &y_next, params);
        if f_next.iter().any(|v| !v.value().is_finite()) {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }

        // Hosea & Shampine (1996) stiff-filtered embedded 3rd-order error estimator:
        //   e_filt = (I - d * h * J_y)^{-1} * h * (e_k0 * f_n + e_kg * f_gamma + e_k1 * f_next)
        for c in 0..D {
            e_raw_vec[c] = h
                * (e_k0 * f_n[c].value() + e_kg * f_gamma[c].value() + e_k1 * f_next[c].value());
        }
        let e_filt = stage_lu
            .as_ref()
            .and_then(|lu| lu.solve_f64(&e_raw_vec))
            .unwrap_or(e_raw_vec);
        let mut err_sq = 0.0_f64;
        for c in 0..D {
            let scale = rtol * y[c].value().abs().max(y_next[c].value().abs()) + atol;
            let ratio = e_filt[c] / scale;
            err_sq += ratio * ratio;
        }
        let err = (err_sq / (D as f64)).sqrt();
        if !err.is_finite() {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }

        if err <= 1.0 {
            if idx < targets.len() && (targets[idx].0 - t) * dir <= h_mag + 1e-15 {
                while idx < targets.len() {
                    let (t_req, ch, slot) = targets[idx];
                    let dist = (t_req - t) * dir;
                    if dist <= h_mag + 1e-14 {
                        let theta = if h_mag > 0.0 {
                            (dist / h_mag).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        out[slot] = if ch < D {
                            eval_hermite_state(theta, h, &y, &f_n, &y_next, &f_next, ch)
                        } else {
                            S::constant(f64::NAN)
                        };
                        idx += 1;
                    } else {
                        break;
                    }
                }
            }

            t = t_next;
            y = y_next;
            f_n = f_next; // FSAL!

            if idx >= targets.len() {
                return true;
            }
            let fac = if err <= 1e-18 {
                5.0
            } else {
                (0.9 * err.powf(-1.0 / 3.0)).clamp(0.2, 5.0)
            };
            h_mag *= fac;
        } else {
            let fac = (0.9 * err.powf(-1.0 / 3.0)).clamp(0.1, 0.5);
            h_mag *= fac;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
        }
    }

    false
}

/// Integrate `sys` with `TR-BDF2` and simultaneously propagate exact forward sensitivities
/// $\partial y / \partial p_j$ for all $k$ parameters in a single primal pass, reusing each
/// stage's converged primal root, state Jacobian $J_y$, and LU factorization across all $k$
/// parameters (and skipping sensitivity work completely on rejected steps).
#[expect(
    clippy::too_many_arguments,
    reason = "internal simultaneous-sensitivity TR-BDF2 integrator passes caller-owned buffers"
)]
fn integrate_direction_trbdf2_with_jac<const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    params_val: &[f64],
    t0: f64,
    dir: f64,
    targets: &[(f64, usize, usize)],
    cfg: &OdeConfig,
    params_dual: &mut Vec<Dual>,
    sens_buf: &mut Vec<f64>,
    out: &mut [f64],
    jac_col_major: &mut [f64],
    m_total: usize,
) -> bool {
    if targets.is_empty() {
        return true;
    }
    let k = params_val.len();
    let kd = k * D;
    let rtol = cfg.rtol.max(1e-13);
    let atol = cfg.atol.max(1e-15);

    params_dual.clear();
    params_dual.extend(params_val.iter().map(|&v| Dual::constant(v)));

    let mut y = sys.initial_state(params_val);
    if y.iter().any(|v| !v.is_finite()) {
        return false;
    }
    sens_buf.clear();
    sens_buf.resize(5 * kd, 0.0);
    let (sy_buf, rest) = sens_buf.split_at_mut(kd);
    let (sf_n_buf, rest) = rest.split_at_mut(kd);
    let (sy_gamma_buf, rest) = rest.split_at_mut(kd);
    let (sy_next_buf, sf_next_buf) = rest.split_at_mut(kd);
    let mut sy = sy_buf;
    let mut sf_n = sf_n_buf;
    let mut sy_next = sy_next_buf;
    let mut sf_next = sf_next_buf;

    for j in 0..k {
        params_dual[j] = Dual::variable(params_val[j]);
        let y_d = sys.initial_state(params_dual);
        params_dual[j] = Dual::constant(params_val[j]);
        for c in 0..D {
            sy[j * D + c] = y_d[c].eps;
        }
    }

    let mut idx = 0_usize;
    while idx < targets.len() && (targets[idx].0 - t0).abs() <= 1e-15 {
        let (_, ch, slot) = targets[idx];
        out[slot] = if ch < D { y[ch] } else { f64::NAN };
        for j in 0..k {
            jac_col_major[j * m_total + slot] = if ch < D { sy[j * D + ch] } else { f64::NAN };
        }
        idx += 1;
    }
    if idx >= targets.len() {
        return true;
    }

    let t_end = targets[targets.len() - 1].0;
    let total_span = (t_end - t0).abs();
    let mut f_n = sys.rhs(t0, &y, params_val);
    if f_n.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let t0_d = Dual::constant(t0);
    for j in 0..k {
        let mut y_d = [Dual::constant(0.0); D];
        for c in 0..D {
            y_d[c] = Dual::new(y[c], sy[j * D + c]);
        }
        params_dual[j] = Dual::variable(params_val[j]);
        let f_d = sys.rhs(t0_d, &y_d, params_dual);
        params_dual[j] = Dual::constant(params_val[j]);
        for c in 0..D {
            sf_n[j * D + c] = f_d[c].eps;
        }
    }

    let mut h_mag = cfg.initial_step.map_or_else(
        || {
            let mut d0_sq = 0.0_f64;
            let mut d1_sq = 0.0_f64;
            for c in 0..D {
                let sc = rtol * y[c].abs() + atol;
                let r0 = y[c] / sc;
                let r1v = f_n[c] / sc;
                d0_sq += r0 * r0;
                d1_sq += r1v * r1v;
            }
            let d0 = (d0_sq / (D as f64)).sqrt();
            let d1 = (d1_sq / (D as f64)).sqrt();
            let h0 = if d0 < 1e-5 || d1 < 1e-5 {
                1e-6
            } else {
                0.01 * (d0 / d1)
            };
            h0.clamp(1e-14, total_span.max(1e-14))
        },
        |h_init| h_init.abs().clamp(1e-14, total_span.max(1e-14)),
    );

    let gamma = 2.0 - std::f64::consts::SQRT_2;
    let d_coeff = 0.5f64 * -std::f64::consts::SQRT_2 + 1.0;
    let w_gamma = 0.5 * (1.0 + std::f64::consts::SQRT_2);
    let w_0 = 0.5 * (1.0 - std::f64::consts::SQRT_2);
    let b_gamma = 1.0 / (6.0 * gamma * (1.0 - gamma));
    let b_1 = (3.0f64 * -gamma + 2.0) / (6.0 * (1.0 - gamma));
    let b_0 = (3.0f64 * gamma + -1.0) / (6.0 * gamma);
    let half_omd = 0.5 * (1.0 - d_coeff);
    let e_k0 = half_omd - b_0;
    let e_kg = half_omd - b_gamma;
    let e_k1 = d_coeff - b_1;

    let mut t = t0;
    let mut r1 = [0.0_f64; D];
    let mut r2 = [0.0_f64; D];
    let mut e_raw_vec = [0.0_f64; D];

    for _step in 0..cfg.max_steps {
        let rem = (t_end - t) * dir;
        if rem <= 1e-15 {
            while idx < targets.len() {
                let (_, ch, slot) = targets[idx];
                out[slot] = if ch < D { y[ch] } else { f64::NAN };
                for j in 0..k {
                    jac_col_major[j * m_total + slot] =
                        if ch < D { sy[j * D + ch] } else { f64::NAN };
                }
                idx += 1;
            }
            return true;
        }
        if h_mag > rem {
            h_mag = rem;
        }
        let h = dir * h_mag;
        let beta = d_coeff * h;

        let t_gamma = gamma * h + t;
        let mut y_guess1 = [0.0_f64; D];
        for c in 0..D {
            r1[c] = beta * f_n[c] + y[c];
            y_guess1[c] = (gamma * h) * f_n[c] + y[c];
        }
        let mut stage_lu: Option<StackLu<D>> = None;
        let Some(y_gamma) = solve_trbdf2_primal(
            sys,
            t_gamma,
            beta,
            &r1,
            &y_guess1,
            params_val,
            params_dual,
            rtol,
            atol,
            &mut stage_lu,
        ) else {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        };
        let f_gamma = sys.rhs(t_gamma, &y_gamma, params_val);
        if f_gamma.iter().any(|v| !v.is_finite()) {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }
        let Some(jy_1) = compute_ode_state_jacobian(sys, t_gamma, &y_gamma, params_dual) else {
            return false;
        };
        let Some(lu_1) = build_trbdf2_lu(&jy_1, beta) else {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        };
        stage_lu = Some(lu_1);

        let t_next = t + h;
        let mut y_guess2 = [0.0_f64; D];
        let inv_gamma = 1.0 / gamma;
        for c in 0..D {
            r2[c] = w_gamma * y_gamma[c] + w_0 * y[c];
            y_guess2[c] = inv_gamma * (y_gamma[c] - y[c]) + y[c];
        }
        let Some(y_next) = solve_trbdf2_primal(
            sys,
            t_next,
            beta,
            &r2,
            &y_guess2,
            params_val,
            params_dual,
            rtol,
            atol,
            &mut stage_lu,
        ) else {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        };
        let f_next = sys.rhs(t_next, &y_next, params_val);
        if f_next.iter().any(|v| !v.is_finite()) {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }
        let Some(jy_2) = compute_ode_state_jacobian(sys, t_next, &y_next, params_dual) else {
            return false;
        };
        let Some(lu_2) = build_trbdf2_lu(&jy_2, beta) else {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        };

        for c in 0..D {
            e_raw_vec[c] = h * (e_k0 * f_n[c] + e_kg * f_gamma[c] + e_k1 * f_next[c]);
        }
        let e_filt = lu_2.solve_f64(&e_raw_vec).unwrap_or(e_raw_vec);
        let mut err_sq = 0.0_f64;
        for c in 0..D {
            let scale = rtol * y[c].abs().max(y_next[c].abs()) + atol;
            let ratio = e_filt[c] / scale;
            err_sq += ratio * ratio;
        }
        let err = (err_sq / (D as f64)).sqrt();
        if !err.is_finite() {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }

        if err <= 1.0 {
            let mut yg_const = [Dual::constant(0.0); D];
            let mut yn_const = [Dual::constant(0.0); D];
            for c in 0..D {
                yg_const[c] = Dual::constant(y_gamma[c]);
                yn_const[c] = Dual::constant(y_next[c]);
            }
            let tg_d = Dual::constant(t_gamma);
            let tn_d = Dual::constant(t_next);
            let inv_beta = 1.0 / beta;

            for j in 0..k {
                let base = j * D;
                params_dual[j] = Dual::variable(params_val[j]);
                let df1 = sys.rhs(tg_d, &yg_const, params_dual);
                let df2 = sys.rhs(tn_d, &yn_const, params_dual);
                params_dual[j] = Dual::constant(params_val[j]);

                let mut rhs1 = [0.0_f64; D];
                for c in 0..D {
                    rhs1[c] = beta * (sf_n[base + c] + df1[c].eps) + sy[base + c];
                }
                let Some(s1) = lu_1.solve_f64(&rhs1) else {
                    return false;
                };
                sy_gamma_buf[base..base + D].copy_from_slice(&s1);

                let mut r2_s = [0.0_f64; D];
                let mut rhs2 = [0.0_f64; D];
                for c in 0..D {
                    let r2c = w_gamma * s1[c] + w_0 * sy[base + c];
                    r2_s[c] = r2c;
                    rhs2[c] = beta * df2[c].eps + r2c;
                }
                let Some(s2) = lu_2.solve_f64(&rhs2) else {
                    return false;
                };
                sy_next[base..base + D].copy_from_slice(&s2);
                for c in 0..D {
                    sf_next[base + c] = (s2[c] - r2_s[c]) * inv_beta;
                }
            }

            if idx < targets.len() && (targets[idx].0 - t) * dir <= h_mag + 1e-15 {
                while idx < targets.len() {
                    let (t_req, ch, slot) = targets[idx];
                    let dist = (t_req - t) * dir;
                    if dist <= h_mag + 1e-14 {
                        let theta = if h_mag > 0.0 {
                            (dist / h_mag).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        if ch < D {
                            out[slot] = eval_hermite_state(theta, h, &y, &f_n, &y_next, &f_next, ch);
                            let t2 = theta * theta;
                            let t3 = t2 * theta;
                            let h00 = (2.0 * t3 - 3.0 * t2) + 1.0;
                            let h10 = (t3 - 2.0 * t2 + theta) * h;
                            let h01 = -2.0 * t3 + 3.0 * t2;
                            let h11 = (t3 - t2) * h;
                            for j in 0..k {
                                let idx_c = j * D + ch;
                                jac_col_major[j * m_total + slot] = h00 * sy[idx_c]
                                    + h10 * sf_n[idx_c]
                                    + h01 * sy_next[idx_c]
                                    + h11 * sf_next[idx_c];
                            }
                        } else {
                            out[slot] = f64::NAN;
                            for j in 0..k {
                                jac_col_major[j * m_total + slot] = f64::NAN;
                            }
                        }
                        idx += 1;
                    } else {
                        break;
                    }
                }
            }

            t = t_next;
            y = y_next;
            f_n = f_next;
            std::mem::swap(&mut sy, &mut sy_next);
            std::mem::swap(&mut sf_n, &mut sf_next);

            if idx >= targets.len() {
                return true;
            }
            let fac = if err <= 1e-18 {
                5.0
            } else {
                (0.9 * err.powf(-1.0 / 3.0)).clamp(0.2, 5.0)
            };
            h_mag *= fac;
        } else {
            let fac = (0.9 * err.powf(-1.0 / 3.0)).clamp(0.1, 0.5);
            h_mag *= fac;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
        }
    }

    false
}

/// Integrate `sys` with `Dopri5` and simultaneously propagate exact forward sensitivities
/// $\partial y / \partial p_j$ for all $k$ parameters in a single primal pass, skipping
/// sensitivity work completely on rejected steps.
#[expect(
    clippy::too_many_arguments,
    reason = "internal simultaneous-sensitivity Dopri5 integrator passes caller-owned buffers"
)]
fn integrate_direction_dopri5_with_jac<const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    params_val: &[f64],
    t0: f64,
    dir: f64,
    targets: &[(f64, usize, usize)],
    cfg: &OdeConfig,
    params_dual: &mut Vec<Dual>,
    sens_buf: &mut Vec<f64>,
    out: &mut [f64],
    jac_col_major: &mut [f64],
    m_total: usize,
) -> bool {
    if targets.is_empty() {
        return true;
    }
    let k = params_val.len();
    let kd = k * D;
    let rtol = cfg.rtol.max(1e-14);
    let atol = cfg.atol.max(1e-15);

    params_dual.clear();
    params_dual.extend(params_val.iter().map(|&v| Dual::constant(v)));

    let mut y = sys.initial_state(params_val);
    if y.iter().any(|v| !v.is_finite()) {
        return false;
    }
    sens_buf.clear();
    sens_buf.resize(8 * kd, 0.0);
    let (sy_buf, rest) = sens_buf.split_at_mut(kd);
    let (sk1_buf, rest) = rest.split_at_mut(kd);
    let (sy_next_buf, rest) = rest.split_at_mut(kd);
    let (sk7_buf, rest) = rest.split_at_mut(kd);
    let (sr2, rest) = rest.split_at_mut(kd);
    let (sr3, rest) = rest.split_at_mut(kd);
    let (sr4, sr5) = rest.split_at_mut(kd);
    let mut sy = sy_buf;
    let mut sk1 = sk1_buf;
    let mut sy_next = sy_next_buf;
    let mut sk7 = sk7_buf;

    for j in 0..k {
        params_dual[j] = Dual::variable(params_val[j]);
        let y_d = sys.initial_state(params_dual);
        params_dual[j] = Dual::constant(params_val[j]);
        for c in 0..D {
            sy[j * D + c] = y_d[c].eps;
        }
    }

    let mut idx = 0_usize;
    while idx < targets.len() && (targets[idx].0 - t0).abs() <= 1e-15 {
        let (_, ch, slot) = targets[idx];
        out[slot] = if ch < D { y[ch] } else { f64::NAN };
        for j in 0..k {
            jac_col_major[j * m_total + slot] = if ch < D { sy[j * D + ch] } else { f64::NAN };
        }
        idx += 1;
    }
    if idx >= targets.len() {
        return true;
    }

    let t_end = targets[targets.len() - 1].0;
    let total_span = (t_end - t0).abs();
    let mut k1 = sys.rhs(t0, &y, params_val);
    if k1.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let t0_d = Dual::constant(t0);
    for j in 0..k {
        let mut y_d = [Dual::constant(0.0); D];
        for c in 0..D {
            y_d[c] = Dual::new(y[c], sy[j * D + c]);
        }
        params_dual[j] = Dual::variable(params_val[j]);
        let f_d = sys.rhs(t0_d, &y_d, params_dual);
        params_dual[j] = Dual::constant(params_val[j]);
        for c in 0..D {
            sk1[j * D + c] = f_d[c].eps;
        }
    }

    let mut h_mag = cfg.initial_step.map_or_else(
        || {
            let mut d0_sq = 0.0_f64;
            let mut d1_sq = 0.0_f64;
            for c in 0..D {
                let sc = rtol * y[c].abs() + atol;
                let r0 = y[c] / sc;
                let r1v = k1[c] / sc;
                d0_sq += r0 * r0;
                d1_sq += r1v * r1v;
            }
            let d0 = (d0_sq / (D as f64)).sqrt();
            let d1 = (d1_sq / (D as f64)).sqrt();
            let h0 = if d0 < 1e-5 || d1 < 1e-5 {
                1e-6
            } else {
                0.01 * (d0 / d1)
            };
            h0.clamp(1e-12, total_span.max(1e-12))
        },
        |h_init| h_init.abs().clamp(1e-12, total_span.max(1e-12)),
    );

    let mut t = t0;
    let mut y_s2 = [0.0_f64; D];
    let mut y_s3 = [0.0_f64; D];
    let mut y_s4 = [0.0_f64; D];
    let mut y_s5 = [0.0_f64; D];
    let mut y_s6 = [0.0_f64; D];
    let mut y_next = [0.0_f64; D];
    let mut r2 = [0.0_f64; D];
    let mut r3 = [0.0_f64; D];
    let mut r4 = [0.0_f64; D];
    let mut r5 = [0.0_f64; D];

    for _step in 0..cfg.max_steps {
        let rem = (t_end - t) * dir;
        if rem <= 1e-15 {
            while idx < targets.len() {
                let (_, ch, slot) = targets[idx];
                out[slot] = if ch < D { y[ch] } else { f64::NAN };
                for j in 0..k {
                    jac_col_major[j * m_total + slot] =
                        if ch < D { sy[j * D + ch] } else { f64::NAN };
                }
                idx += 1;
            }
            return true;
        }
        if h_mag > rem {
            h_mag = rem;
        }
        let h = dir * h_mag;

        for c in 0..D {
            y_s2[c] = y[c] + h * (A21 * k1[c]);
        }
        let t2 = C2 * h + t;
        let k2 = sys.rhs(t2, &y_s2, params_val);

        for c in 0..D {
            y_s3[c] = y[c] + h * (A31 * k1[c] + A32 * k2[c]);
        }
        let t3 = C3 * h + t;
        let k3 = sys.rhs(t3, &y_s3, params_val);

        for c in 0..D {
            y_s4[c] = y[c] + h * (A41 * k1[c] + A42 * k2[c] + A43 * k3[c]);
        }
        let t4 = C4 * h + t;
        let k4 = sys.rhs(t4, &y_s4, params_val);

        for c in 0..D {
            y_s5[c] = y[c] + h * (A51 * k1[c] + A52 * k2[c] + A53 * k3[c] + A54 * k4[c]);
        }
        let t5 = C5 * h + t;
        let k5 = sys.rhs(t5, &y_s5, params_val);

        for c in 0..D {
            y_s6[c] =
                y[c] + h * (A61 * k1[c] + A62 * k2[c] + A63 * k3[c] + A64 * k4[c] + A65 * k5[c]);
        }
        let t_next = t + h;
        let k6 = sys.rhs(t_next, &y_s6, params_val);

        for c in 0..D {
            y_next[c] = y[c] + h * (B1 * k1[c] + B3 * k3[c] + B4 * k4[c] + B5 * k5[c] + B6 * k6[c]);
        }
        if y_next.iter().any(|v| !v.is_finite()) {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }
        let k7 = sys.rhs(t_next, &y_next, params_val);
        if k7.iter().any(|v| !v.is_finite()) {
            h_mag *= 0.25;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
            continue;
        }

        let mut err_sq = 0.0_f64;
        for c in 0..D {
            let e_sum = E7 * k7[c] + E6 * k6[c] + E5 * k5[c] + E4 * k4[c] + E3 * k3[c] + E1 * k1[c];
            let e_c = h * e_sum;
            let scale = rtol * y[c].abs().max(y_next[c].abs()) + atol;
            let ratio = e_c / scale;
            err_sq += ratio * ratio;
        }
        let err = (err_sq / (D as f64)).sqrt();

        if err <= 1.0 {
            let has_targets = idx < targets.len() && (targets[idx].0 - t) * dir <= h_mag + 1e-15;
            let (t2_d, t3_d, t4_d, t5_d, tn_d) = (
                Dual::constant(t2),
                Dual::constant(t3),
                Dual::constant(t4),
                Dual::constant(t5),
                Dual::constant(t_next),
            );
            let mut y_d = [Dual::constant(0.0); D];

            for j in 0..k {
                let base = j * D;
                params_dual[j] = Dual::variable(params_val[j]);
                let syj = &sy[base..base + D];
                let sk1j = &sk1[base..base + D];

                for c in 0..D {
                    y_d[c] = Dual::new(y_s2[c], syj[c] + h * (A21 * sk1j[c]));
                }
                let f2 = sys.rhs(t2_d, &y_d, params_dual);

                for c in 0..D {
                    y_d[c] = Dual::new(y_s3[c], syj[c] + h * (A31 * sk1j[c] + A32 * f2[c].eps));
                }
                let f3 = sys.rhs(t3_d, &y_d, params_dual);

                for c in 0..D {
                    y_d[c] = Dual::new(
                        y_s4[c],
                        syj[c] + h * (A41 * sk1j[c] + A42 * f2[c].eps + A43 * f3[c].eps),
                    );
                }
                let f4 = sys.rhs(t4_d, &y_d, params_dual);

                for c in 0..D {
                    y_d[c] = Dual::new(
                        y_s5[c],
                        syj[c]
                            + h * (A51 * sk1j[c]
                                + A52 * f2[c].eps
                                + A53 * f3[c].eps
                                + A54 * f4[c].eps),
                    );
                }
                let f5 = sys.rhs(t5_d, &y_d, params_dual);

                for c in 0..D {
                    y_d[c] = Dual::new(
                        y_s6[c],
                        syj[c]
                            + h * (A61 * sk1j[c]
                                + A62 * f2[c].eps
                                + A63 * f3[c].eps
                                + A64 * f4[c].eps
                                + A65 * f5[c].eps),
                    );
                }
                let f6 = sys.rhs(tn_d, &y_d, params_dual);

                for c in 0..D {
                    let s_next_c = syj[c]
                        + h * (B1 * sk1j[c]
                            + B3 * f3[c].eps
                            + B4 * f4[c].eps
                            + B5 * f5[c].eps
                            + B6 * f6[c].eps);
                    sy_next[base + c] = s_next_c;
                    y_d[c] = Dual::new(y_next[c], s_next_c);
                }
                let f7 = sys.rhs(tn_d, &y_d, params_dual);
                params_dual[j] = Dual::constant(params_val[j]);

                for c in 0..D {
                    sk7[base + c] = f7[c].eps;
                }
                if has_targets {
                    for c in 0..D {
                        let r2c = sy_next[base + c] - syj[c];
                        let r3c = h * sk1j[c] - r2c;
                        sr2[base + c] = r2c;
                        sr3[base + c] = r3c;
                        sr4[base + c] = r2c - h * sk7[base + c] - r3c;
                        sr5[base + c] = h
                            * (D1 * sk1j[c]
                                + D3 * f3[c].eps
                                + D4 * f4[c].eps
                                + D5 * f5[c].eps
                                + D6 * f6[c].eps
                                + D7 * sk7[base + c]);
                    }
                }
            }

            if has_targets {
                for c in 0..D {
                    r2[c] = y_next[c] - y[c];
                    r3[c] = h * k1[c] - r2[c];
                    r4[c] = r2[c] - h * k7[c] - r3[c];
                    r5[c] =
                        h * (D1 * k1[c] + D3 * k3[c] + D4 * k4[c] + D5 * k5[c] + D6 * k6[c] + D7 * k7[c]);
                }
                while idx < targets.len() {
                    let (t_req, ch, slot) = targets[idx];
                    let dist = (t_req - t) * dir;
                    if dist <= h_mag + 1e-14 {
                        let theta = if h_mag > 0.0 {
                            (dist / h_mag).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        if ch < D {
                            out[slot] = eval_dense_state(theta, &y, &r2, &r3, &r4, &r5, ch);
                            let one_m = 1.0 - theta;
                            for j in 0..k {
                                let ic = j * D + ch;
                                jac_col_major[j * m_total + slot] = sy[ic]
                                    + theta
                                        * (sr2[ic]
                                            + one_m * (sr3[ic] + theta * (sr4[ic] + one_m * sr5[ic])));
                            }
                        } else {
                            out[slot] = f64::NAN;
                            for j in 0..k {
                                jac_col_major[j * m_total + slot] = f64::NAN;
                            }
                        }
                        idx += 1;
                    } else {
                        break;
                    }
                }
            }

            t = t_next;
            y = y_next;
            k1 = k7;
            std::mem::swap(&mut sy, &mut sy_next);
            std::mem::swap(&mut sk1, &mut sk7);

            if idx >= targets.len() {
                return true;
            }
            let fac = if err <= 1e-20 {
                5.0
            } else {
                (0.9 * err.powf(-0.2)).clamp(0.2, 5.0)
            };
            h_mag *= fac;
        } else {
            let fac = (0.9 * err.powf(-0.25)).clamp(0.1, 0.5);
            h_mag *= fac;
            if !h_mag.is_finite() || h_mag < 1e-15 {
                return false;
            }
        }
    }

    false
}

/// Evaluate `sys` at `requests` and simultaneously compute exact parameter sensitivities
/// for both [`OdeMethod::Dopri5`] and [`OdeMethod::StiffTrBdf2`] in a single primal pass.
#[expect(
    clippy::too_many_arguments,
    reason = "internal simultaneous-sensitivity ODE request dispatcher"
)]
fn eval_requests_with_jac<const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    params_val: &[f64],
    requests: &[(f64, usize)],
    cfg: &OdeConfig,
    fwd: &mut Vec<(f64, usize, usize)>,
    bwd: &mut Vec<(f64, usize, usize)>,
    params_dual: &mut Vec<Dual>,
    sens_buf: &mut Vec<f64>,
    out: &mut [f64],
    jac_col_major: &mut [f64],
) {
    if requests.is_empty() {
        return;
    }
    let m = requests.len();
    let t0 = sys.t0();
    if D == 0
        || !t0.is_finite()
        || !cfg.rtol.is_finite()
        || cfg.rtol <= 0.0
        || !cfg.atol.is_finite()
        || cfg.atol <= 0.0
        || cfg.max_steps == 0
        || params_val.iter().any(|v| !v.is_finite())
        || requests.iter().any(|&(t, ch)| !t.is_finite() || ch >= D)
    {
        out.fill(f64::NAN);
        jac_col_major.fill(f64::NAN);
        return;
    }
    fwd.clear();
    bwd.clear();
    let mut fwd_sorted = true;
    let mut prev_fwd = f64::NEG_INFINITY;
    for (slot, &(t, ch)) in requests.iter().enumerate() {
        if t >= t0 {
            if t < prev_fwd {
                fwd_sorted = false;
            }
            prev_fwd = t;
            fwd.push((t, ch, slot));
        } else {
            bwd.push((t, ch, slot));
        }
    }
    if !fwd_sorted {
        fwd.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    if !bwd.is_empty() {
        bwd.sort_by(|a, b| b.0.total_cmp(&a.0));
    }

    let (ok_f, ok_b) = match cfg.method {
        OdeMethod::Dopri5 => (
            integrate_direction_dopri5_with_jac(
                sys,
                params_val,
                t0,
                1.0,
                fwd,
                cfg,
                params_dual,
                sens_buf,
                out,
                jac_col_major,
                m,
            ),
            integrate_direction_dopri5_with_jac(
                sys,
                params_val,
                t0,
                -1.0,
                bwd,
                cfg,
                params_dual,
                sens_buf,
                out,
                jac_col_major,
                m,
            ),
        ),
        OdeMethod::StiffTrBdf2 => (
            integrate_direction_trbdf2_with_jac(
                sys,
                params_val,
                t0,
                1.0,
                fwd,
                cfg,
                params_dual,
                sens_buf,
                out,
                jac_col_major,
                m,
            ),
            integrate_direction_trbdf2_with_jac(
                sys,
                params_val,
                t0,
                -1.0,
                bwd,
                cfg,
                params_dual,
                sens_buf,
                out,
                jac_col_major,
                m,
            ),
        ),
    };
    if !ok_f || !ok_b {
        out.fill(f64::NAN);
        jac_col_major.fill(f64::NAN);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal ODE evaluator passes caller-owned scratch buffers to avoid allocations"
)]
fn eval_requests_scalar<S: Scalar + 'static, const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    params: &[S],
    requests: &[(f64, usize)],
    cfg: &OdeConfig,
    fwd: &mut Vec<(f64, usize, usize)>,
    bwd: &mut Vec<(f64, usize, usize)>,
    params_val: &mut Vec<f64>,
    params_dual: &mut Vec<Dual>,
    out: &mut [S],
) {
    if requests.is_empty() {
        return;
    }
    if D == 0 || requests.iter().any(|&(t, ch)| !t.is_finite() || ch >= D) {
        out.fill(S::constant(f64::NAN));
        return;
    }
    let t0 = sys.t0();
    if !t0.is_finite()
        || !cfg.rtol.is_finite()
        || cfg.rtol <= 0.0
        || !cfg.atol.is_finite()
        || cfg.atol <= 0.0
        || cfg.initial_step.is_some_and(|h0| !h0.is_finite() || h0 <= 0.0)
    {
        out.fill(S::constant(f64::NAN));
        return;
    }
    fwd.clear();
    bwd.clear();
    let mut fwd_sorted = true;
    let mut prev_fwd = t0;

    for (slot, &(t, ch)) in requests.iter().enumerate() {
        if t >= t0 {
            if t < prev_fwd {
                fwd_sorted = false;
            }
            prev_fwd = t;
            fwd.push((t, ch, slot));
        } else {
            bwd.push((t, ch, slot));
        }
    }
    if !fwd_sorted {
        fwd.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    if !bwd.is_empty() {
        bwd.sort_by(|a, b| b.0.total_cmp(&a.0));
    }

    let (ok_f, ok_b) = match cfg.method {
        OdeMethod::Dopri5 => (
            integrate_direction(sys, params, t0, 1.0, fwd, cfg, out),
            integrate_direction(sys, params, t0, -1.0, bwd, cfg, out),
        ),
        OdeMethod::StiffTrBdf2 => (
            integrate_direction_trbdf2(
                sys,
                params,
                t0,
                1.0,
                fwd,
                cfg,
                params_val,
                params_dual,
                out,
            ),
            integrate_direction_trbdf2(
                sys,
                params,
                t0,
                -1.0,
                bwd,
                cfg,
                params_val,
                params_dual,
                out,
            ),
        ),
    };
    if !ok_f || !ok_b {
        out.fill(S::constant(f64::NAN));
    }
}

/// [`Component`] wrapping a `D`-state [`OdeSystem`] integrated with Dormand–Prince 5(4),
/// exact forward-mode [`Dual`] sensitivities, and [`Jet2`] second-order directional jets.
pub struct OdeComponent<const D: usize, Sys: OdeSystem<D>> {
    prefix: String,
    kind: &'static str,
    specs: Vec<ParamSpec>,
    system: Arc<Sys>,
    output_state: usize,
    config: OdeConfig,
}

impl<const D: usize, Sys: OdeSystem<D>> Clone for OdeComponent<D, Sys> {
    fn clone(&self) -> Self {
        Self {
            prefix: self.prefix.clone(),
            kind: self.kind,
            specs: self.specs.clone(),
            system: Arc::clone(&self.system),
            output_state: self.output_state,
            config: self.config,
        }
    }
}

impl<const D: usize, Sys: OdeSystem<D>> std::fmt::Debug for OdeComponent<D, Sys> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OdeComponent")
            .field("prefix", &self.prefix)
            .field("kind", &self.kind)
            .field("states", &D)
            .field("output_state", &self.output_state)
            .field("config", &self.config)
            .finish()
    }
}

impl<const D: usize, Sys: OdeSystem<D>> OdeComponent<D, Sys> {
    /// Construct a new [`OdeComponent`] observing state index `0` by default.
    pub fn new(
        prefix: impl Into<String>,
        kind: &'static str,
        specs: Vec<ParamSpec>,
        system: Sys,
    ) -> Self {
        Self {
            prefix: prefix.into(),
            kind,
            specs,
            system: Arc::new(system),
            output_state: 0,
            config: OdeConfig::default(),
        }
    }

    /// Select which state variable (`0..D`) is observed when used as a 1D `Component<f64>`.
    #[must_use]
    pub const fn with_output_state(mut self, state_idx: usize) -> Self {
        self.output_state = state_idx;
        self
    }

    /// Configure adaptive integration method, tolerances, and step budget.
    #[must_use]
    pub const fn with_config(mut self, config: OdeConfig) -> Self {
        self.config = config;
        self
    }

    /// Select the ODE integration algorithm ([`OdeMethod::Dopri5`] or [`OdeMethod::StiffTrBdf2`]).
    #[must_use]
    pub const fn with_method(mut self, method: OdeMethod) -> Self {
        self.config.method = method;
        self
    }

    /// Return a typed [`ParamId`] handle for local parameter `local_name`.
    pub fn param(&self, local_name: &str) -> ParamId {
        <Self as Component<f64>>::param_id(self, local_name)
    }

    /// Convert into a 1D scalar `Model<f64>` observing `self.output_state`.
    pub fn into_model(self) -> Model<f64> {
        Model::leaf(self)
    }

    /// Convert into a multi-compartment `Model<ChannelPoint<f64>>` observing any subset of
    /// state channels `0..D` in a single forward integration pass.
    pub fn into_channel_model(self) -> Model<ChannelPoint<f64>> {
        Model::leaf(self)
    }
}

impl<const D: usize, Sys: OdeSystem<D>> From<OdeComponent<D, Sys>> for Model<f64> {
    fn from(comp: OdeComponent<D, Sys>) -> Self {
        Self::leaf(comp)
    }
}

impl<const D: usize, Sys: OdeSystem<D>> Component<f64> for OdeComponent<D, Sys> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        self.kind
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn eval_into(&self, x: &[f64], local_params: &[f64], out: &mut [f64]) {
        ODE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let OdeScratch {
                reqs,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                ..
            } = &mut *sc;
            reqs.clear();
            reqs.extend(x.iter().map(|&t| (t, self.output_state)));
            eval_requests_scalar(
                &*self.system,
                local_params,
                reqs,
                &self.config,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                out,
            );
        });
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let k = local_params.len();
        ODE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let OdeScratch {
                reqs,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                sens_buf,
            } = &mut *sc;
            reqs.clear();
            reqs.extend(x.iter().map(|&t| (t, self.output_state)));
            if k == 0 {
                eval_requests_scalar(
                    &*self.system,
                    local_params,
                    reqs,
                    &self.config,
                    fwd,
                    bwd,
                    trbdf2_params_val,
                    trbdf2_params_dual,
                    out,
                );
                return;
            }
            eval_requests_with_jac(
                &*self.system,
                local_params,
                reqs,
                &self.config,
                fwd,
                bwd,
                trbdf2_params_dual,
                sens_buf,
                out,
                jac_col_major,
            );
        });
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        ODE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let OdeScratch {
                reqs,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                ..
            } = &mut *sc;
            reqs.clear();
            reqs.extend(x.iter().map(|&t| (t, self.output_state)));
            eval_requests_scalar(
                &*self.system,
                local_jets,
                reqs,
                &self.config,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                out,
            );
        });
        true
    }
}

impl<const D: usize, Sys: OdeSystem<D>> Component<ChannelPoint<f64>> for OdeComponent<D, Sys> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        self.kind
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn eval_into(&self, x: &[ChannelPoint<f64>], local_params: &[f64], out: &mut [f64]) {
        ODE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let OdeScratch {
                reqs,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                ..
            } = &mut *sc;
            reqs.clear();
            reqs.extend(x.iter().map(|cp| (cp.point, cp.channel)));
            eval_requests_scalar(
                &*self.system,
                local_params,
                reqs,
                &self.config,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                out,
            );
        });
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[ChannelPoint<f64>],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let k = local_params.len();
        ODE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let OdeScratch {
                reqs,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                sens_buf,
            } = &mut *sc;
            reqs.clear();
            reqs.extend(x.iter().map(|cp| (cp.point, cp.channel)));
            if k == 0 {
                eval_requests_scalar(
                    &*self.system,
                    local_params,
                    reqs,
                    &self.config,
                    fwd,
                    bwd,
                    trbdf2_params_val,
                    trbdf2_params_dual,
                    out,
                );
                return;
            }
            eval_requests_with_jac(
                &*self.system,
                local_params,
                reqs,
                &self.config,
                fwd,
                bwd,
                trbdf2_params_dual,
                sens_buf,
                out,
                jac_col_major,
            );
        });
        true
    }

    fn eval_jet2_into(
        &self,
        x: &[ChannelPoint<f64>],
        local_jets: &[Jet2],
        out: &mut [Jet2],
    ) -> bool {
        ODE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let OdeScratch {
                reqs,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                ..
            } = &mut *sc;
            reqs.clear();
            reqs.extend(x.iter().map(|cp| (cp.point, cp.channel)));
            eval_requests_scalar(
                &*self.system,
                local_jets,
                reqs,
                &self.config,
                fwd,
                bwd,
                trbdf2_params_val,
                trbdf2_params_dual,
                out,
            );
        });
        true
    }
}

/// Construct an [`OdeComponent`] inline from parameter specifications, initial time `t0`,
/// a `Scalar`-generic initial-state expression, and a `Scalar`-generic RHS vector field.
///
/// Inside both `init` and `rhs` blocks, `S` is bound to the active [`Scalar`] type
/// (`f64`, [`Dual`], or [`Jet2`]).
#[macro_export]
macro_rules! ode_component {
    (
        prefix: $prefix:expr,
        name: $name:expr,
        states: $dim:literal,
        t0: $t0:expr,
        params: [ $( $spec:expr ),* $(,)? ],
        init: |$p_init:ident| $init_body:expr,
        rhs: |$t_var:ident, $y_var:ident, $p_rhs:ident| $rhs_body:expr $(,)?
    ) => {{
        #[derive(Debug)]
        struct InlineOdeSys {
            t0_val: f64,
        }
        impl $crate::ode::OdeSystem<$dim> for InlineOdeSys {
            fn t0(&self) -> f64 {
                self.t0_val
            }

            fn initial_state<S: $crate::autodiff::Scalar>(&self, $p_init: &[S]) -> [S; $dim] {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $init_body
            }

            fn rhs<S: $crate::autodiff::Scalar>(
                &self,
                $t_var: S,
                $y_var: &[S; $dim],
                $p_rhs: &[S],
            ) -> [S; $dim] {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $rhs_body
            }
        }
        $crate::ode::OdeComponent::<$dim, _>::new(
            $prefix,
            $name,
            vec![ $( $spec ),* ],
            InlineOdeSys { t0_val: $t0 },
        )
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::ParamLinearity;

    #[test]
    fn ode_component_rejects_bypassed_invalid_config_immediately() {
        let base = crate::ode_component!(
            prefix: "ode_",
            name: "Decay",
            states: 1,
            t0: 0.0,
            params: [ParamSpec::new("k", 0.5, ParamLinearity::Nonlinear)],
            init: |_p| [S::constant(1.0)],
            rhs: |_t, y, p| [-p[0] * y[0]],
        );

        for bad_cfg in [
            OdeConfig {
                method: OdeMethod::Dopri5,
                rtol: 1e-6,
                atol: 1e-8,
                max_steps: usize::MAX,
                initial_step: Some(f64::NAN),
            },
            OdeConfig {
                method: OdeMethod::StiffTrBdf2,
                rtol: -1.0,
                atol: 0.0,
                max_steps: usize::MAX,
                initial_step: None,
            },
            OdeConfig {
                method: OdeMethod::Dopri5,
                rtol: f64::INFINITY,
                atol: 1e-8,
                max_steps: usize::MAX,
                initial_step: Some(0.0),
            },
        ] {
            let comp = base.clone().with_config(bad_cfg);
            let mut out = [0.0_f64; 3];
            <OdeComponent<1, _> as Component<f64>>::eval_into(
                &comp,
                &[0.0, 0.5, 1.0],
                &[0.5],
                &mut out,
            );
            assert!(out.iter().all(|v| v.is_nan()));
        }
    }
}
