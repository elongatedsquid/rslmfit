//! Ordinary Differential Equation (`ODE`) initial-value trajectory fitting.
//!
//! Integrates vector fields via embedded Dormand–Prince 5(4) (`DOPRI5`) with exact forward-mode
//! [`Dual`](crate::autodiff::Dual) sensitivities and second-order [`Jet2`](crate::autodiff::Jet2)
//! directional derivatives.
//!
//! Implement [`OdeSystem`] (or use [`ode_component!`] for inline closure systems) and wrap it in
//! [`OdeComponent`] to fit kinetic rate constants, compartmental models, epidemic/population
//! dynamics, or nonlinear oscillators with any `rslmfit` solver, objective, prior, or sampler.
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

use std::sync::Arc;

use crate::autodiff::{Dual, Jet2, Scalar};
use crate::component::{Component, ParamSpec};
use crate::expr::Model;
use crate::multi_output::ChannelPoint;
use crate::params::ParamId;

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

/// Adaptive step-size configuration for the Dormand–Prince 5(4) (`DOPRI5`) ODE solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdeConfig {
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
            rtol: 1e-8,
            atol: 1e-10,
            max_steps: 20_000,
            initial_step: None,
        }
    }
}

impl OdeConfig {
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
                let sc = rtol.mul_add(y[c].value().abs(), atol);
                let r0 = y[c].value() / sc;
                let r1v = k1[c].value() / sc;
                d0_sq = r0.mul_add(r0, d0_sq);
                d1_sq = r1v.mul_add(r1v, d1_sq);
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
        let k2 = sys.rhs(S::constant(C2.mul_add(h, t)), &y_stage, params);

        // Stage 3
        for c in 0..D {
            y_stage[c] = y[c] + hs * (S::constant(A31) * k1[c] + S::constant(A32) * k2[c]);
        }
        let k3 = sys.rhs(S::constant(C3.mul_add(h, t)), &y_stage, params);

        // Stage 4
        for c in 0..D {
            y_stage[c] = y[c]
                + hs * (S::constant(A41) * k1[c]
                    + S::constant(A42) * k2[c]
                    + S::constant(A43) * k3[c]);
        }
        let k4 = sys.rhs(S::constant(C4.mul_add(h, t)), &y_stage, params);

        // Stage 5
        for c in 0..D {
            y_stage[c] = y[c]
                + hs * (S::constant(A51) * k1[c]
                    + S::constant(A52) * k2[c]
                    + S::constant(A53) * k3[c]
                    + S::constant(A54) * k4[c]);
        }
        let k5 = sys.rhs(S::constant(C5.mul_add(h, t)), &y_stage, params);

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
            if h_mag < 1e-15 {
                return false;
            }
            continue;
        }
        let k7 = sys.rhs(S::constant(t_next), &y_next, params);
        if k7.iter().any(|v| !v.value().is_finite()) {
            h_mag *= 0.25;
            if h_mag < 1e-15 {
                return false;
            }
            continue;
        }

        // Primal-only normalized error norm so Dual/Jet2 trajectories share exact step sequence!
        let mut err_sq = 0.0_f64;
        for c in 0..D {
            let e_sum = E7.mul_add(
                k7[c].value(),
                E6.mul_add(
                    k6[c].value(),
                    E5.mul_add(
                        k5[c].value(),
                        E4.mul_add(k4[c].value(), E3.mul_add(k3[c].value(), E1 * k1[c].value())),
                    ),
                ),
            );
            let e_c = h * e_sum;
            let scale = rtol.mul_add(
                y[c].value().abs().max(y_next[c].value().abs()),
                atol,
            );
            let ratio = e_c / scale;
            err_sq = ratio.mul_add(ratio, err_sq);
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
            if h_mag < 1e-15 {
                return false;
            }
        }
    }

    false
}

fn eval_requests_scalar<S: Scalar, const D: usize, Sys: OdeSystem<D>>(
    sys: &Sys,
    params: &[S],
    requests: &[(f64, usize)],
    cfg: &OdeConfig,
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
    let mut fwd: Vec<(f64, usize, usize)> = Vec::with_capacity(requests.len());
    let mut bwd: Vec<(f64, usize, usize)> = Vec::new();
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

    let ok_f = integrate_direction(sys, params, t0, 1.0, &fwd, cfg, out);
    let ok_b = integrate_direction(sys, params, t0, -1.0, &bwd, cfg, out);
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

    /// Configure Dormand–Prince adaptive integration tolerances and step budget.
    #[must_use]
    pub const fn with_config(mut self, config: OdeConfig) -> Self {
        self.config = config;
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
        let reqs: Vec<(f64, usize)> = x.iter().map(|&t| (t, self.output_state)).collect();
        eval_requests_scalar(&*self.system, local_params, &reqs, &self.config, out);
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let k = local_params.len();
        let reqs: Vec<(f64, usize)> = x.iter().map(|&t| (t, self.output_state)).collect();
        if k == 0 {
            eval_requests_scalar(&*self.system, local_params, &reqs, &self.config, out);
            return true;
        }
        let mut dual_p: Vec<Dual> = local_params.iter().map(|&v| Dual::constant(v)).collect();
        let mut dual_out = vec![Dual::constant(0.0); m];
        for j in 0..k {
            dual_p[j] = Dual::variable(local_params[j]);
            eval_requests_scalar(&*self.system, &dual_p, &reqs, &self.config, &mut dual_out);
            let col = &mut jac_col_major[j * m..(j + 1) * m];
            for i in 0..m {
                if j == 0 {
                    out[i] = dual_out[i].re;
                }
                col[i] = dual_out[i].eps;
            }
            dual_p[j] = Dual::constant(local_params[j]);
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let reqs: Vec<(f64, usize)> = x.iter().map(|&t| (t, self.output_state)).collect();
        eval_requests_scalar(&*self.system, local_jets, &reqs, &self.config, out);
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
        let reqs: Vec<(f64, usize)> = x.iter().map(|cp| (cp.point, cp.channel)).collect();
        eval_requests_scalar(&*self.system, local_params, &reqs, &self.config, out);
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[ChannelPoint<f64>],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let k = local_params.len();
        let reqs: Vec<(f64, usize)> = x.iter().map(|cp| (cp.point, cp.channel)).collect();
        if k == 0 {
            eval_requests_scalar(&*self.system, local_params, &reqs, &self.config, out);
            return true;
        }
        let mut dual_p: Vec<Dual> = local_params.iter().map(|&v| Dual::constant(v)).collect();
        let mut dual_out = vec![Dual::constant(0.0); m];
        for j in 0..k {
            dual_p[j] = Dual::variable(local_params[j]);
            eval_requests_scalar(&*self.system, &dual_p, &reqs, &self.config, &mut dual_out);
            let col = &mut jac_col_major[j * m..(j + 1) * m];
            for i in 0..m {
                if j == 0 {
                    out[i] = dual_out[i].re;
                }
                col[i] = dual_out[i].eps;
            }
            dual_p[j] = Dual::constant(local_params[j]);
        }
        true
    }

    fn eval_jet2_into(
        &self,
        x: &[ChannelPoint<f64>],
        local_jets: &[Jet2],
        out: &mut [Jet2],
    ) -> bool {
        let reqs: Vec<(f64, usize)> = x.iter().map(|cp| (cp.point, cp.channel)).collect();
        eval_requests_scalar(&*self.system, local_jets, &reqs, &self.config, out);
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
