//! Symmetric Gaussian peak component:
//! $f(x) = A \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$.

use std::f64::consts::{SQRT_2, TAU};

use crate::autodiff::{Dual, Jet2, Scalar};
use crate::component::{Component, DerivedSpec, ParamLinearity, ParamSpec};
use crate::impl_model_ops;
use crate::params::{DerivedId, ParamId, Parameters};

const FWHM_PER_SIGMA: f64 = 2.354_820_045_030_949_3; // 2 * sqrt(2 * ln(2))

const SPECS: [ParamSpec; 3] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
];

fn eval_fwhm(p: &[f64]) -> f64 {
    FWHM_PER_SIGMA * p[2]
}

const fn grad_fwhm(_p: &[f64], g: &mut [f64]) {
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = FWHM_PER_SIGMA;
}

fn eval_area(p: &[f64]) -> f64 {
    TAU.sqrt() * p[0] * p[2]
}

fn grad_area(p: &[f64], g: &mut [f64]) {
    let s2pi = TAU.sqrt();
    g[0] = s2pi * p[2];
    g[1] = 0.0;
    g[2] = s2pi * p[0];
}

const DERIVED: [DerivedSpec; 2] = [
    DerivedSpec {
        name: "fwhm",
        eval: eval_fwhm,
        grad: grad_fwhm,
    },
    DerivedSpec {
        name: "area",
        eval: eval_area,
        grad: grad_area,
    },
];

/// Symmetric 1D Gaussian peak component parameterized by `(amplitude, center, sigma)`.
#[derive(Debug, Clone)]
pub struct Gaussian {
    prefix: String,
}

impl Gaussian {
    /// Create a new [`Gaussian`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the peak amplitude $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the peak center $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the Gaussian standard deviation $\sigma > 0$.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Derived quantity handle for the full width at half maximum $\text{FWHM} = 2\sqrt{2\ln 2}\,\sigma$.
    pub fn fwhm(&self) -> DerivedId {
        self.derived_id("fwhm")
    }

    /// Derived quantity handle for the integrated peak area $A\sigma\sqrt{2\pi}$.
    pub fn area(&self) -> DerivedId {
        self.derived_id("area")
    }
}

impl Component<f64> for Gaussian {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Gaussian"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &DERIVED
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.is_empty() || x.len() != y.len() {
            return;
        }
        let (max_idx, &max_y) = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &1.0));
        let min_y = y.iter().copied().fold(f64::INFINITY, f64::min);
        let amp = (max_y - min_y).max(1e-6);
        let mu = x[max_idx];

        // Estimate sigma from half-maximum crossings around max_idx
        let half = 0.5f64.mul_add(max_y - min_y, min_y);
        let left_x = x[..=max_idx]
            .iter()
            .zip(y[..=max_idx].iter())
            .rev()
            .find(|&(_, &yi)| yi <= half)
            .map_or(x[0], |(&xi, _)| xi);
        let right_x = x[max_idx..]
            .iter()
            .zip(y[max_idx..].iter())
            .find(|&(_, &yi)| yi <= half)
            .map_or(x[x.len() - 1], |(&xi, _)| xi);
        let fwhm = (right_x - left_x).abs();
        let span = (x[x.len() - 1] - x[0]).abs().max(1e-6);
        let sigma = if fwhm > 0.0 {
            fwhm / FWHM_PER_SIGMA
        } else {
            span / 6.0
        }
        .max(1e-6);

        drop(params.set(self.amplitude(), amp));
        drop(params.set(self.center(), mu));
        drop(params.set(self.sigma(), sigma));
    }

    fn eval_into(&self, x: &[f64], local_params: &[f64], out: &mut [f64]) {
        let a = local_params[0];
        let mu = local_params[1];
        let inv_sig = 1.0 / local_params[2];
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let z = (xi - mu) * inv_sig;
            *oi = a * (-0.5 * z * z).exp();
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let a = local_params[0];
        let mu = local_params[1];
        let inv_sig = 1.0 / local_params[2];

        let (col_a, rest) = jac_col_major.split_at_mut(m);
        let (col_mu, col_sig) = rest.split_at_mut(m);

        for i in 0..m {
            let z = (x[i] - mu) * inv_sig;
            let e = (-0.5 * z * z).exp();
            let f = a * e;
            out[i] = f;
            col_a[i] = e;
            col_mu[i] = f * z * inv_sig;
            col_sig[i] = f * z * z * inv_sig;
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let a = local_jets[0];
        let mu = local_jets[1];
        let sig = local_jets[2];
        let neg_half = Jet2::constant(-0.5);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let z = (Jet2::constant(xi) - mu) / sig;
            *oi = a * (neg_half * z * z).exp();
        }
        true
    }
}

impl_model_ops!(Gaussian);

// ===========================================================================
// SplitGaussian: asymmetric two-sided Gaussian (sigma_left, sigma_right)
// ===========================================================================

const SPLIT_SPECS: [ParamSpec; 4] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma_left", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("sigma_right", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
];

fn eval_split_fwhm(p: &[f64]) -> f64 {
    0.5 * FWHM_PER_SIGMA * (p[2] + p[3])
}

const fn grad_split_fwhm(_p: &[f64], g: &mut [f64]) {
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = 0.5 * FWHM_PER_SIGMA;
    g[3] = 0.5 * FWHM_PER_SIGMA;
}

fn eval_split_area(p: &[f64]) -> f64 {
    0.5 * TAU.sqrt() * p[0] * (p[2] + p[3])
}

fn grad_split_area(p: &[f64], g: &mut [f64]) {
    let half_s2pi = 0.5 * TAU.sqrt();
    g[0] = half_s2pi * (p[2] + p[3]);
    g[1] = 0.0;
    g[2] = half_s2pi * p[0];
    g[3] = half_s2pi * p[0];
}

const SPLIT_DERIVED: [DerivedSpec; 2] = [
    DerivedSpec {
        name: "fwhm",
        eval: eval_split_fwhm,
        grad: grad_split_fwhm,
    },
    DerivedSpec {
        name: "area",
        eval: eval_split_area,
        grad: grad_split_area,
    },
];

/// Asymmetric split-width Gaussian peak:
/// uses `sigma_left` for $x < \mu$ and `sigma_right` for $x \ge \mu$ ($C^1$ continuous at $x = \mu$).
#[derive(Debug, Clone)]
pub struct SplitGaussian {
    prefix: String,
}

impl SplitGaussian {
    /// Create a new [`SplitGaussian`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the peak amplitude $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the peak center $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the left-wing ($x < \mu$) standard deviation $\sigma_L > 0$.
    pub fn sigma_left(&self) -> ParamId {
        self.param_id("sigma_left")
    }

    /// Parameter handle for the right-wing ($x \ge \mu$) standard deviation $\sigma_R > 0$.
    pub fn sigma_right(&self) -> ParamId {
        self.param_id("sigma_right")
    }

    /// Derived quantity handle for the full width at half maximum $\sqrt{2\ln 2}\,(\sigma_L + \sigma_R)$.
    pub fn fwhm(&self) -> DerivedId {
        self.derived_id("fwhm")
    }

    /// Derived quantity handle for the integrated peak area $A\sqrt{\pi/2}\,(\sigma_L + \sigma_R)$.
    pub fn area(&self) -> DerivedId {
        self.derived_id("area")
    }
}

impl Component<f64> for SplitGaussian {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "SplitGaussian"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &SPLIT_SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &SPLIT_DERIVED
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let (max_idx, &max_y) = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &1.0));
        let min_y = y.iter().copied().fold(f64::INFINITY, f64::min);
        let span = (x[x.len() - 1] - x[0]).abs().max(1e-6);
        let s = (span / 6.0).max(1e-4);
        drop(params.set(self.amplitude(), (max_y - min_y).max(1e-6)));
        drop(params.set(self.center(), x[max_idx]));
        drop(params.set(self.sigma_left(), s));
        drop(params.set(self.sigma_right(), s));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let (a, mu, inv_sl, inv_sr) = (p[0], p[1], 1.0 / p[2], 1.0 / p[3]);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let inv_s = if xi < mu { inv_sl } else { inv_sr };
            let z = (xi - mu) * inv_s;
            *oi = a * (-0.5 * z * z).exp();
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
        let (a, mu, inv_sl, inv_sr) = (p[0], p[1], 1.0 / p[2], 1.0 / p[3]);
        let (col_a, r1) = jac_col_major.split_at_mut(m);
        let (col_mu, r2) = r1.split_at_mut(m);
        let (col_sl, col_sr) = r2.split_at_mut(m);
        for i in 0..m {
            let left = x[i] < mu;
            let inv_s = if left { inv_sl } else { inv_sr };
            let z = (x[i] - mu) * inv_s;
            let e = (-0.5 * z * z).exp();
            let f = a * e;
            out[i] = f;
            col_a[i] = e;
            col_mu[i] = f * z * inv_s;
            let ds = f * z * z * inv_s;
            if left {
                col_sl[i] = ds;
                col_sr[i] = 0.0;
            } else {
                col_sl[i] = 0.0;
                col_sr[i] = ds;
            }
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let (a, mu, sl, sr) = (local_jets[0], local_jets[1], local_jets[2], local_jets[3]);
        let neg_half = Jet2::constant(-0.5);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let sig = if xi < mu.val { sl } else { sr };
            let z = (Jet2::constant(xi) - mu) / sig;
            *oi = a * (neg_half * z * z).exp();
        }
        true
    }
}

impl_model_ops!(SplitGaussian);

// ===========================================================================
// SkewedGaussian: f(x) = A * exp(-z^2/2) * (1 + erf(gamma * z / sqrt(2)))
// ===========================================================================

const SKEW_SPECS: [ParamSpec; 4] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("gamma", 0.0, ParamLinearity::Nonlinear),
];

fn eval_skew_area(p: &[f64]) -> f64 {
    TAU.sqrt() * p[0] * p[2]
}

fn grad_skew_area(p: &[f64], g: &mut [f64]) {
    let s2pi = TAU.sqrt();
    g[0] = s2pi * p[2];
    g[1] = 0.0;
    g[2] = s2pi * p[0];
    g[3] = 0.0;
}

fn skew_unit_shape(z: f64, gamma: f64) -> f64 {
    (-0.5 * z * z).exp() * crate::special::erfc(-(gamma * z) / SQRT_2)
}

fn skew_mode_z(gamma: f64) -> f64 {
    if gamma.abs() < 1e-12 {
        return 0.0;
    }
    let sign = gamma.signum();
    let ag = gamma.abs();
    // For gamma > 0, mode z* > 0 satisfies d/dz ln(f) = -z + sqrt(2/pi)*gamma*exp(-g^2 z^2 / 2)/erfc(-g z / sqrt(2)) = 0
    let c = std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2 * ag;
    let dlog = |z: f64| -> f64 {
        let gz = ag * z;
        let denom = crate::special::erfc(-gz / SQRT_2).max(1e-300);
        (c * (-0.5 * gz * gz).exp()) / denom - z
    };
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    while dlog(hi) > 0.0 && hi < 20.0 {
        hi *= 2.0;
    }
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        if dlog(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    sign * 0.5 * (lo + hi)
}

fn eval_skew_mode(p: &[f64]) -> f64 {
    p[2].mul_add(skew_mode_z(p[3]), p[1])
}

fn skew_fwhm_unit(gam: f64) -> f64 {
    let zm = skew_mode_z(gam);
    let half = 0.5 * skew_unit_shape(zm, gam);
    let mut l_out = zm - 1.0;
    while skew_unit_shape(l_out, gam) > half && l_out > zm - 50.0 {
        l_out -= 2.0;
    }
    let mut lo = l_out;
    let mut hi = zm;
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        if skew_unit_shape(mid, gam) < half {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let zl = 0.5 * (lo + hi);

    let mut r_out = zm + 1.0;
    while skew_unit_shape(r_out, gam) > half && r_out < zm + 50.0 {
        r_out += 2.0;
    }
    let mut lo_r = zm;
    let mut hi_r = r_out;
    for _ in 0..70 {
        let mid = 0.5 * (lo_r + hi_r);
        if skew_unit_shape(mid, gam) > half {
            lo_r = mid;
        } else {
            hi_r = mid;
        }
    }
    let zr = 0.5 * (lo_r + hi_r);
    (zr - zl).max(0.0)
}

fn eval_skew_fwhm(p: &[f64]) -> f64 {
    p[2] * skew_fwhm_unit(p[3])
}

fn eval_skew_height(p: &[f64]) -> f64 {
    let zm = skew_mode_z(p[3]);
    p[0] * skew_unit_shape(zm, p[3])
}

fn fd_gamma(f: impl Fn(f64) -> f64, gam: f64) -> f64 {
    let h = 1e-6 * gam.abs().max(1e-2);
    (f(gam + h) - f(gam - h)) / (2.0 * h)
}

fn grad_skew_mode(p: &[f64], g: &mut [f64]) {
    g[0] = 0.0;
    g[1] = 1.0;
    g[2] = skew_mode_z(p[3]);
    g[3] = p[2] * fd_gamma(skew_mode_z, p[3]);
}

fn grad_skew_fwhm(p: &[f64], g: &mut [f64]) {
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = skew_fwhm_unit(p[3]);
    g[3] = p[2] * fd_gamma(skew_fwhm_unit, p[3]);
}

#[inline]
fn skew_unit_height(gam: f64) -> f64 {
    skew_unit_shape(skew_mode_z(gam), gam)
}

fn grad_skew_height(p: &[f64], g: &mut [f64]) {
    g[0] = skew_unit_height(p[3]);
    g[1] = 0.0;
    g[2] = 0.0;
    g[3] = p[0] * fd_gamma(skew_unit_height, p[3]);
}

const SKEW_DERIVED: [DerivedSpec; 4] = [
    DerivedSpec {
        name: "area",
        eval: eval_skew_area,
        grad: grad_skew_area,
    },
    DerivedSpec {
        name: "mode",
        eval: eval_skew_mode,
        grad: grad_skew_mode,
    },
    DerivedSpec {
        name: "height",
        eval: eval_skew_height,
        grad: grad_skew_height,
    },
    DerivedSpec {
        name: "fwhm",
        eval: eval_skew_fwhm,
        grad: grad_skew_fwhm,
    },
];

#[inline]
fn eval_skew_gaussian_scalar<S: Scalar>(x: f64, a: S, mu: S, sig: S, gamma: S) -> S {
    let z = (S::constant(x) - mu) / sig;
    let g = (S::constant(-0.5) * z * z).exp();
    let skew = (S::constant(-1.0 / SQRT_2) * gamma * z).erfc();
    a * g * skew
}

/// Skewed Gaussian (skew-normal) peak:
/// $f(x) = A \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)\left[1 + \operatorname{erf}\!\left(\frac{\gamma(x-\mu)}{\sqrt{2}\sigma}\right)\right]$.
///
/// Reduces to a symmetric Gaussian when $\gamma = 0$; positive $\gamma$ skews right,
/// negative $\gamma$ skews left. Total integrated area is $A\sigma\sqrt{2\pi}$ for all $\gamma$.
#[derive(Debug, Clone)]
pub struct SkewedGaussian {
    prefix: String,
}

impl SkewedGaussian {
    /// Create a new [`SkewedGaussian`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the amplitude $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the location parameter $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the scale parameter $\sigma > 0$.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for the skewness parameter $\gamma \in (-\infty, \infty)$.
    pub fn gamma(&self) -> ParamId {
        self.param_id("gamma")
    }

    /// Derived quantity handle for the exact integrated area $A\sigma\sqrt{2\pi}$.
    pub fn area(&self) -> DerivedId {
        self.derived_id("area")
    }

    /// Derived quantity handle for the peak mode (location of maximum).
    pub fn mode(&self) -> DerivedId {
        self.derived_id("mode")
    }

    /// Derived quantity handle for the peak height $f(x_{\text{mode}})$.
    pub fn height(&self) -> DerivedId {
        self.derived_id("height")
    }

    /// Derived quantity handle for the exact numerical full-width at half-maximum (FWHM).
    pub fn fwhm(&self) -> DerivedId {
        self.derived_id("fwhm")
    }
}

impl Component<f64> for SkewedGaussian {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "SkewedGaussian"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &SKEW_SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &SKEW_DERIVED
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let (max_idx, &max_y) = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &1.0));
        let min_y = y.iter().copied().fold(f64::INFINITY, f64::min);
        let span = (x[x.len() - 1] - x[0]).abs().max(1e-6);
        drop(params.set(self.amplitude(), (max_y - min_y).max(1e-6)));
        drop(params.set(self.center(), x[max_idx]));
        drop(params.set(self.sigma(), (span / 6.0).max(1e-4)));
        drop(params.set(self.gamma(), 0.0));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = eval_skew_gaussian_scalar(xi, p[0], p[1], p[2], p[3]);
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
        let mut dp = [
            Dual::constant(p[0]),
            Dual::constant(p[1]),
            Dual::constant(p[2]),
            Dual::constant(p[3]),
        ];
        for j in 0..4 {
            dp[j].eps = 1.0;
            let col = &mut jac_col_major[j * m..(j + 1) * m];
            if j == 0 {
                for ((&xi, oi), ji) in x.iter().zip(out.iter_mut()).zip(col.iter_mut()) {
                    let res = eval_skew_gaussian_scalar(xi, dp[0], dp[1], dp[2], dp[3]);
                    *oi = res.re;
                    *ji = res.eps;
                }
            } else {
                for (&xi, ji) in x.iter().zip(col.iter_mut()) {
                    *ji = eval_skew_gaussian_scalar(xi, dp[0], dp[1], dp[2], dp[3]).eps;
                }
            }
            dp[j].eps = 0.0;
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let (a, mu, sig, gamma) = (local_jets[0], local_jets[1], local_jets[2], local_jets[3]);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = eval_skew_gaussian_scalar(xi, a, mu, sig, gamma);
        }
        true
    }
}

impl_model_ops!(SkewedGaussian);

// ===========================================================================
// Gaussian2D: rotated elliptical 2D Gaussian over domain X = [f64; 2]
// ===========================================================================

const GAUSS2D_SPECS: [ParamSpec; 6] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center_x", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("center_y", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma_x", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("sigma_y", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("theta", 0.0, ParamLinearity::Nonlinear),
];

fn eval_gauss2d_volume(p: &[f64]) -> f64 {
    TAU * p[0] * p[3] * p[4]
}

fn grad_gauss2d_volume(p: &[f64], g: &mut [f64]) {
    g[0] = TAU * p[3] * p[4];
    g[1] = 0.0;
    g[2] = 0.0;
    g[3] = TAU * p[0] * p[4];
    g[4] = TAU * p[0] * p[3];
    g[5] = 0.0;
}

const GAUSS2D_DERIVED: [DerivedSpec; 1] = [DerivedSpec {
    name: "volume",
    eval: eval_gauss2d_volume,
    grad: grad_gauss2d_volume,
}];

#[inline]
fn eval_gauss2d_scalar<S: Scalar>(
    pt: [f64; 2],
    a: S,
    cx: S,
    cy: S,
    sx: S,
    sy: S,
    theta: S,
) -> S {
    let dx = S::constant(pt[0]) - cx;
    let dy = S::constant(pt[1]) - cy;
    let c = theta.cos();
    let s = theta.sin();
    let u = dx * c + dy * s;
    let v = dy * c - dx * s;
    let zu = u / sx;
    let zv = v / sy;
    a * (S::constant(-0.5) * (zu * zu + zv * zv)).exp()
}

/// Rotated elliptical 2D Gaussian surface over `[f64; 2]`.
///
/// Evaluates $f(x, y) = A \exp\!\left(-\frac{1}{2}\left[\left(\frac{u}{\sigma_x}\right)^2 + \left(\frac{v}{\sigma_y}\right)^2\right]\right)$
/// with rotated coordinates $u = (x - \mu_x)\cos\theta + (y - \mu_y)\sin\theta$ and
/// $v = -(x - \mu_x)\sin\theta + (y - \mu_y)\cos\theta$.
#[derive(Debug, Clone)]
pub struct Gaussian2D {
    prefix: String,
}

impl Gaussian2D {
    /// Create a new [`Gaussian2D`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the peak amplitude $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the horizontal center $\mu_x$.
    pub fn center_x(&self) -> ParamId {
        self.param_id("center_x")
    }

    /// Parameter handle for the vertical center $\mu_y$.
    pub fn center_y(&self) -> ParamId {
        self.param_id("center_y")
    }

    /// Parameter handle for the principal-axis width $\sigma_x > 0$.
    pub fn sigma_x(&self) -> ParamId {
        self.param_id("sigma_x")
    }

    /// Parameter handle for the secondary-axis width $\sigma_y > 0$.
    pub fn sigma_y(&self) -> ParamId {
        self.param_id("sigma_y")
    }

    /// Parameter handle for the rotation angle $\theta$ (radians).
    pub fn theta(&self) -> ParamId {
        self.param_id("theta")
    }

    /// Derived quantity handle for the integrated 2D volume $2\pi A \sigma_x \sigma_y$.
    pub fn volume(&self) -> DerivedId {
        self.derived_id("volume")
    }
}

impl Component<[f64; 2]> for Gaussian2D {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Gaussian2D"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &GAUSS2D_SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &GAUSS2D_DERIVED
    }

    fn guess(&self, x: &[[f64; 2]], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let (max_idx, &max_y) = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &1.0));
        let min_y = y.iter().copied().fold(f64::INFINITY, f64::min);
        let (mut min_x0, mut max_x0) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_x1, mut max_x1) = (f64::INFINITY, f64::NEG_INFINITY);
        for &[px, py] in x {
            min_x0 = min_x0.min(px);
            max_x0 = max_x0.max(px);
            min_x1 = min_x1.min(py);
            max_x1 = max_x1.max(py);
        }
        drop(params.set(self.amplitude(), (max_y - min_y).max(1e-6)));
        drop(params.set(self.center_x(), x[max_idx][0]));
        drop(params.set(self.center_y(), x[max_idx][1]));
        drop(params.set(self.sigma_x(), ((max_x0 - min_x0) / 6.0).max(1e-4)));
        drop(params.set(self.sigma_y(), ((max_x1 - min_x1) / 6.0).max(1e-4)));
        drop(params.set(self.theta(), 0.0));
    }

    fn eval_into(&self, x: &[[f64; 2]], p: &[f64], out: &mut [f64]) {
        let (a, cx, cy, inv_sx, inv_sy) = (p[0], p[1], p[2], 1.0 / p[3], 1.0 / p[4]);
        let (s, c) = p[5].sin_cos();
        for (&[px, py], oi) in x.iter().zip(out.iter_mut()) {
            let dx = px - cx;
            let dy = py - cy;
            let zu = dx.mul_add(c, dy * s) * inv_sx;
            let zv = dy.mul_add(c, -(dx * s)) * inv_sy;
            *oi = a * (-0.5 * zu.mul_add(zu, zv * zv)).exp();
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[[f64; 2]],
        p: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let (a, cx, cy, inv_sx, inv_sy) = (p[0], p[1], p[2], 1.0 / p[3], 1.0 / p[4]);
        let (s, c) = p[5].sin_cos();
        let (col_a, r1) = jac_col_major.split_at_mut(m);
        let (col_cx, r2) = r1.split_at_mut(m);
        let (col_cy, r3) = r2.split_at_mut(m);
        let (col_sx, r4) = r3.split_at_mut(m);
        let (col_sy, col_th) = r4.split_at_mut(m);
        for i in 0..m {
            let dx = x[i][0] - cx;
            let dy = x[i][1] - cy;
            let u = dx.mul_add(c, dy * s);
            let v = dy.mul_add(c, -(dx * s));
            let zu = u * inv_sx;
            let zv = v * inv_sy;
            let e = (-0.5 * zu.mul_add(zu, zv * zv)).exp();
            let f = a * e;
            out[i] = f;
            col_a[i] = e;
            // d/d(cx) = f * (zu * c / sx - zv * s / sy)
            col_cx[i] = f * (zu * inv_sx).mul_add(c, -(zv * inv_sy * s));
            // d/d(cy) = f * (zu * s / sx + zv * c / sy)
            col_cy[i] = f * (zu * inv_sx).mul_add(s, zv * inv_sy * c);
            col_sx[i] = f * zu * zu * inv_sx;
            col_sy[i] = f * zv * zv * inv_sy;
            // du/dtheta = v, dv/dtheta = -u => d(-0.5*(u^2/sx^2 + v^2/sy^2))/dtheta = u*v*(1/sy^2 - 1/sx^2)
            col_th[i] = f * u * v * inv_sy.mul_add(inv_sy, -(inv_sx * inv_sx));
        }
        true
    }

    fn eval_jet2_into(&self, x: &[[f64; 2]], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let (a, cx, cy, sx, sy, th) = (
            local_jets[0],
            local_jets[1],
            local_jets[2],
            local_jets[3],
            local_jets[4],
            local_jets[5],
        );
        for (&pt, oi) in x.iter().zip(out.iter_mut()) {
            *oi = eval_gauss2d_scalar(pt, a, cx, cy, sx, sy, th);
        }
        true
    }
}

impl_model_ops!(Gaussian2D, [f64; 2]);
