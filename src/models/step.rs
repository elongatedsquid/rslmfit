//! Step-function continuum components (`ErfcStep` and `LogisticStep`).
//!
//! `ErfcStep` models the Compton small-angle scattering baseline step beneath
//! strong photopeaks:
//! $$B_{\text{step}}(x) = \frac{S}{2}\,\operatorname{erfc}\!\left(\frac{x - \mu}{\sqrt{2}\sigma}\right)$$
//! Typically tied via `Tie::alias(peak.center())` and `Tie::alias(peak.sigma())`.

use std::f64::consts::{FRAC_2_SQRT_PI, SQRT_2};

use crate::autodiff::{Jet2, Scalar};
use crate::component::{Component, ParamLinearity, ParamSpec};
use crate::impl_model_ops;
use crate::params::{ParamId, Parameters};
use crate::special;

fn step_guess_vals(x: &[f64], y: &[f64]) -> Option<(f64, f64, f64)> {
    let n = x.len();
    if n < 4 || n != y.len() {
        return None;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let q = (n / 4).max(1);
    let left_mean = order[..q].iter().map(|&i| y[i]).sum::<f64>() / (q as f64);
    let right_mean = order[n - q..].iter().map(|&i| y[i]).sum::<f64>() / (q as f64);
    let step = left_mean - right_mean;
    let x_lo = x[order[0]];
    let x_hi = x[order[n - 1]];
    let center = 0.5 * (x_lo + x_hi);
    let width = ((x_hi - x_lo).abs() / 10.0).max(1e-4);
    Some((step, center, width))
}

const ERFC_SPECS: [ParamSpec; 3] = [
    ParamSpec::new("step", 0.0, ParamLinearity::Linear),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
];

/// Complementary error-function step continuum:
/// $f(x) = \frac{S}{2}\,\operatorname{erfc}\!\left(\frac{x - \mu}{\sqrt{2}\sigma}\right)$.
///
/// Equals $S$ for $x \ll \mu$, $S/2$ at $x = \mu$, and $0$ for $x \gg \mu$.
#[derive(Debug, Clone)]
pub struct ErfcStep {
    prefix: String,
}

impl ErfcStep {
    /// Create a new [`ErfcStep`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the step height $S$ (linear parameter).
    pub fn step(&self) -> ParamId {
        self.param_id("step")
    }

    /// Parameter handle for the step midpoint $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the Gaussian transition width $\sigma > 0$.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }
}

impl Component<f64> for ErfcStep {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "ErfcStep"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &ERFC_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if let Some((step, center, sigma)) = step_guess_vals(x, y) {
            drop(params.set(self.step(), step));
            drop(params.set(self.center(), center));
            drop(params.set(self.sigma(), sigma));
        }
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let (s, mu, inv_s2_sig) = (p[0], p[1], 1.0 / (SQRT_2 * p[2]));
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = 0.5 * s * special::erfc((xi - mu) * inv_s2_sig);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let (s, mu, sig) = (p[0], p[1], p[2]);
        let inv_s2_sig = 1.0 / (SQRT_2 * sig);
        let (col_s, rest) = jac_col_major.split_at_mut(m);
        let (col_mu, col_sig) = rest.split_at_mut(m);

        for i in 0..m {
            let z = (x[i] - mu) * inv_s2_sig;
            let half_erfc = 0.5 * special::erfc(z);
            out[i] = s * half_erfc;
            col_s[i] = half_erfc;
            let df_dz = -0.5 * s * FRAC_2_SQRT_PI * (-z * z).exp();
            col_mu[i] = df_dz * (-inv_s2_sig);
            col_sig[i] = df_dz * (-z / sig);
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let (s, mu, sig) = (local_jets[0], local_jets[1], local_jets[2]);
        let half = Jet2::constant(0.5);
        let s2 = Jet2::constant(SQRT_2);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let z = (Jet2::constant(xi) - mu) / (s2 * sig);
            *oi = half * s * z.erfc();
        }
        true
    }
}

impl_model_ops!(ErfcStep);

// ===========================================================================
// BiLinearStep (left/right pivoted linear continua blended by ErfcStep)
// ===========================================================================

const BI_LINEAR_STEP_SPECS: [ParamSpec; 6] = [
    ParamSpec::new("left_c0", 0.0, ParamLinearity::Linear),
    ParamSpec::new("left_c1", 0.0, ParamLinearity::Linear),
    ParamSpec::new("right_c0", 0.0, ParamLinearity::Linear),
    ParamSpec::new("right_c1", 0.0, ParamLinearity::Linear),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
];

/// Bi-linear stepped continuum blending independent pivoted left and right linear
/// baselines across a complementary error-function step centered at `(center, sigma)`:
///
/// $$w(x) = \frac{1}{2}\,\operatorname{erfc}\!\left(\frac{x - \mu}{\sqrt{2}\sigma}\right)$$
/// $$f(x) = w(x)\bigl(c_{L0} + c_{L1}(x - x_0)\bigr) + (1 - w(x))\bigl(c_{R0} + c_{R1}(x - x_0)\bigr)$$
#[derive(Debug, Clone)]
pub struct BiLinearStep {
    pivot: f64,
    prefix: String,
}

impl BiLinearStep {
    /// Create a new [`BiLinearStep`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            pivot: 0.0,
            prefix: prefix.into(),
        }
    }

    /// Set the x-axis pivot point $x_0$ for numerical stability.
    #[must_use]
    pub const fn with_pivot(mut self, pivot: f64) -> Self {
        self.pivot = pivot;
        self
    }

    /// Parameter handle for the left-side constant term `left_c0`.
    pub fn left_c0(&self) -> ParamId {
        self.param_id("left_c0")
    }

    /// Parameter handle for the left-side linear slope `left_c1`.
    pub fn left_c1(&self) -> ParamId {
        self.param_id("left_c1")
    }

    /// Parameter handle for the right-side constant term `right_c0`.
    pub fn right_c0(&self) -> ParamId {
        self.param_id("right_c0")
    }

    /// Parameter handle for the right-side linear slope `right_c1`.
    pub fn right_c1(&self) -> ParamId {
        self.param_id("right_c1")
    }

    /// Parameter handle for the step midpoint `center`.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the step transition width `sigma > 0`.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }
}

impl Component<f64> for BiLinearStep {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "BiLinearStep"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &BI_LINEAR_STEP_SPECS
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let (lc0, lc1, rc0, rc1, mu, sig) = (p[0], p[1], p[2], p[3], p[4], p[5].abs().max(1e-12));
        let inv_s2_sig = 1.0 / (SQRT_2 * sig);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let dx = xi - self.pivot;
            let l_val = lc1.mul_add(dx, lc0);
            let r_val = rc1.mul_add(dx, rc0);
            let w = 0.5 * special::erfc((xi - mu) * inv_s2_sig);
            *oi = w.mul_add(l_val, (1.0 - w) * r_val);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let (lc0, lc1, rc0, rc1, mu, sig) = (p[0], p[1], p[2], p[3], p[4], p[5].abs().max(1e-12));
        let inv_s2_sig = 1.0 / (SQRT_2 * sig);
        let (col_lc0, rest) = jac_col_major.split_at_mut(m);
        let (col_lc1, rest) = rest.split_at_mut(m);
        let (col_rc0, rest) = rest.split_at_mut(m);
        let (col_rc1, rest) = rest.split_at_mut(m);
        let (col_mu, col_sig) = rest.split_at_mut(m);

        for i in 0..m {
            let xi = x[i];
            let dx = xi - self.pivot;
            let l_val = lc1.mul_add(dx, lc0);
            let r_val = rc1.mul_add(dx, rc0);
            let z = (xi - mu) * inv_s2_sig;
            let w = 0.5 * special::erfc(z);
            let one_m_w = 1.0 - w;
            out[i] = w.mul_add(l_val, one_m_w * r_val);
            col_lc0[i] = w;
            col_lc1[i] = w * dx;
            col_rc0[i] = one_m_w;
            col_rc1[i] = one_m_w * dx;
            let dw_dz = -0.5 * FRAC_2_SQRT_PI * (-z * z).exp();
            let df_dz = (l_val - r_val) * dw_dz;
            col_mu[i] = df_dz * (-inv_s2_sig);
            col_sig[i] = df_dz * (-z / sig);
        }
        true
    }
}

impl_model_ops!(BiLinearStep);

// ===========================================================================
// LogisticStep (two-branch overflow-free across f64, Jacobian, and Jet2)
// ===========================================================================

const LOGISTIC_SPECS: [ParamSpec; 3] = [
    ParamSpec::new("step", 0.0, ParamLinearity::Linear),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("width", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
];

#[inline]
fn neg_sigmoid(z: f64) -> f64 {
    // 1 / (1 + exp(z)) without overflow for any z in (-inf, +inf)
    if z >= 0.0 {
        let e = (-z).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + z.exp())
    }
}

/// Smooth logistic step: $f(x) = \frac{S}{1 + \exp((x - \mu)/w)}$
/// (equals $S$ for $x \ll \mu$, $0$ for $x \gg \mu$).
#[derive(Debug, Clone)]
pub struct LogisticStep {
    prefix: String,
}

impl LogisticStep {
    /// Create a new [`LogisticStep`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the step height $S$ (linear parameter).
    pub fn step(&self) -> ParamId {
        self.param_id("step")
    }

    /// Parameter handle for the step midpoint $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the logistic transition scale $w > 0$.
    pub fn width(&self) -> ParamId {
        self.param_id("width")
    }
}

impl Component<f64> for LogisticStep {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "LogisticStep"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &LOGISTIC_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if let Some((step, center, width)) = step_guess_vals(x, y) {
            drop(params.set(self.step(), step));
            drop(params.set(self.center(), center));
            drop(params.set(self.width(), width));
        }
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let (s, mu, inv_w) = (p[0], p[1], 1.0 / p[2]);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = s * neg_sigmoid((xi - mu) * inv_w);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let (s, mu, w) = (p[0], p[1], p[2]);
        let inv_w = 1.0 / w;
        let (col_s, rest) = jac_col_major.split_at_mut(m);
        let (col_mu, col_w) = rest.split_at_mut(m);
        for i in 0..m {
            let z = (x[i] - mu) * inv_w;
            let sig = neg_sigmoid(z);
            let dsig_dz = -sig * (1.0 - sig);
            out[i] = s * sig;
            col_s[i] = sig;
            col_mu[i] = s * dsig_dz * (-inv_w);
            col_w[i] = if z.is_finite() && dsig_dz != 0.0 {
                s * dsig_dz * (-z * inv_w)
            } else {
                0.0
            };
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let (s, mu, w) = (local_jets[0], local_jets[1], local_jets[2]);
        let one = Jet2::constant(1.0);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let z = (Jet2::constant(xi) - mu) / w;
            let sig = if z.val >= 0.0 {
                let e = (-z).exp();
                e / (one + e)
            } else {
                one / (one + z.exp())
            };
            *oi = s * sig;
        }
        true
    }
}

impl_model_ops!(LogisticStep);
