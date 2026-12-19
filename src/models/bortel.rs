//! Overflow-free Bortel (Exponentially Modified Gaussian / low-energy skewed
//! Gaussian) peak component:
//!
//! $$f(x) = \frac{A}{2\tau} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right) \operatorname{erfcx}\!\left(\frac{x-\mu}{\sqrt{2}\sigma} + \frac{\sigma}{\sqrt{2}\tau}\right)$$
//!
//! Parameterized by total peak `area` ($A$, linear), Gaussian `center` ($\mu$),
//! Gaussian `sigma` ($\sigma$), and low-energy exponential tail constant `tau` ($\tau$).
//! Uses $\operatorname{erfcx}(z)$ for $z \ge 0$ and $\operatorname{erfc}(z)$ for
//! $z < 0$ so evaluation and derivatives never overflow even as $\tau \to 0^+$.

use std::f64::consts::SQRT_2;

use crate::autodiff::{Dual, Jet2, Scalar};
use crate::component::{Component, DerivedSpec, ParamLinearity, ParamSpec};
use crate::impl_model_ops;
use crate::params::{DerivedId, ParamId, Parameters};

const SPECS: [ParamSpec; 4] = [
    ParamSpec::new("area", 100.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-6),
    ParamSpec::new("tau", 0.5, ParamLinearity::Nonlinear).with_min(1e-6),
];

fn eval_centroid(p: &[f64]) -> f64 {
    p[1] - p[3]
}

const fn grad_centroid(_p: &[f64], g: &mut [f64]) {
    g[0] = 0.0;
    g[1] = 1.0;
    g[2] = 0.0;
    g[3] = -1.0;
}

fn eval_sigma_total(p: &[f64]) -> f64 {
    p[2].hypot(p[3])
}

fn grad_sigma_total(p: &[f64], g: &mut [f64]) {
    let st = p[2].hypot(p[3]).max(1e-15);
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = p[2] / st;
    g[3] = p[3] / st;
}

/// Solve for the dimensionless mode offset $u^* = (x_{\text{mode}} - \mu) / \sigma \le 0$
/// as a function of $r = \sigma / \tau > 0$ without catastrophic $\sqrt{2} z^* - r$ cancellation.
fn bortel_mode_u(sig: f64, tau: f64) -> f64 {
    let r = sig / tau;
    if !r.is_finite() || r <= 0.0 {
        return 0.0;
    }
    // For large r = sigma / tau (small-tail Gaussian limit tau << sigma), solve
    // directly for u in [-1, 0]: sqrt(pi/2) * r * erfcx((u + r)/sqrt(2)) = 1
    // using the cancellation-free asymptotic expansion of sqrt(pi)*z*erfcx(z) - 1:
    //   sqrt(pi)*z*erfcx(z) - 1 = -1/(2z^2) + 3/(4z^4) - 15/(8z^6) + 105/(16z^8) - 945/(32z^10)
    // Since sqrt(pi/2)*r*erfcx(z) = (r / (sqrt(2)*z)) * (sqrt(pi)*z*erfcx(z)) = 1
    // <=> (u + r) / r = sqrt(pi)*z*erfcx(z) <=> u / r = sqrt(pi)*z*erfcx(z) - 1!
    if r > 24.0 {
        let mut u = -1.0 / r;
        for _ in 0..5 {
            let zp = u + r; // sqrt(2) * z
            let inv_zp2 = 1.0 / (zp * zp); // 1 / (2 z^2)
            // S(z) = sqrt(pi) * z * erfcx(z) - 1 = sum_{k=1}^6 (-1)^k (2k-1)!! * inv_zp2^k
            let h0 = inv_zp2.mul_add(10_395.0, -945.0);
            let h1 = inv_zp2.mul_add(h0, 105.0);
            let h2 = inv_zp2.mul_add(h1, -15.0);
            let h3 = inv_zp2.mul_add(h2, 3.0);
            let s = inv_zp2 * inv_zp2.mul_add(h3, -1.0);
            u = r * s;
        }
        return u;
    }

    // Moderate/large tail (r <= 24): bracketed bisection directly on u = sqrt(2)*z - r.
    let target = (std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2) / r;
    let ln_target = target.max(1e-300).ln();
    let ln_erfcx_at_u = |u: f64| -> f64 {
        let z = (u + r) * std::f64::consts::FRAC_1_SQRT_2;
        if z >= 0.0 {
            crate::special::erfcx(z).max(1e-300).ln()
        } else {
            z.mul_add(z, crate::special::erfc(z).max(1e-300).ln())
        }
    };
    let mut lo = -r - 35.0;
    let mut hi = 0.0_f64;
    while ln_erfcx_at_u(lo) < ln_target && lo > -1e5 {
        lo *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if ln_erfcx_at_u(mid) > ln_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn eval_bortel_mode(p: &[f64]) -> f64 {
    let (mu, sig, tau) = (p[1], p[2], p[3]);
    sig.mul_add(bortel_mode_u(sig, tau), mu)
}

/// Unit-area, unit-sigma, zero-centered Bortel density at dimensionless $u = (x - \mu)/\sigma$
/// with dimensionless tail ratio $q = \tau / \sigma > 0$.
#[inline]
fn bortel_unit_density(u: f64, q: f64) -> f64 {
    eval_bortel_scalar(u, 1.0, 0.0, 1.0, q)
}

fn eval_bortel_height(p: &[f64]) -> f64 {
    let (a, sig, tau) = (p[0], p[2], p[3]);
    let u_m = bortel_mode_u(sig, tau);
    (a / sig) * bortel_unit_density(u_m, tau / sig)
}

/// Dimensionless FWHM / sigma as a pure function of $q = \tau / \sigma > 0$
/// (strictly independent of `area` and `center`, avoiding discontinuity at `area == 0`
/// and ULP quantization loss at large `center`).
fn bortel_fwhm_over_sigma(q: f64) -> f64 {
    let u_m = bortel_mode_u(1.0, q);
    let half = 0.5 * bortel_unit_density(u_m, q);
    let scale = 1.0_f64.hypot(q);

    let mut l_out = u_m - scale;
    while bortel_unit_density(l_out, q) > half && (u_m - l_out) < 1e6 * scale {
        l_out = 2.0_f64.mul_add(-(u_m - l_out), l_out);
    }
    let mut lo = l_out;
    let mut hi = u_m;
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        if bortel_unit_density(mid, q) < half {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let u_left = 0.5 * (lo + hi);

    let mut r_out = u_m + scale;
    while bortel_unit_density(r_out, q) > half && (r_out - u_m) < 1e6 * scale {
        r_out = 2.0_f64.mul_add(r_out - u_m, r_out);
    }
    let mut lo_r = u_m;
    let mut hi_r = r_out;
    for _ in 0..70 {
        let mid = 0.5 * (lo_r + hi_r);
        if bortel_unit_density(mid, q) > half {
            lo_r = mid;
        } else {
            hi_r = mid;
        }
    }
    let u_right = 0.5 * (lo_r + hi_r);
    (u_right - u_left).max(0.0)
}

fn eval_bortel_fwhm(p: &[f64]) -> f64 {
    let (sig, tau) = (p[2], p[3]);
    sig * bortel_fwhm_over_sigma(tau / sig)
}

fn fd_sig_tau(f: impl Fn(f64, f64) -> f64, sig: f64, tau: f64) -> (f64, f64) {
    let eps = 1e-6;
    let hs = (eps * sig.abs()).max(1e-15).min(0.25 * sig);
    let ht = (eps * tau.abs()).max(1e-15).min(0.25 * tau);
    let ds = if hs > 0.0 {
        (f(sig + hs, tau) - f(sig - hs, tau)) / (2.0 * hs)
    } else {
        0.0
    };
    let dt = if ht > 0.0 {
        (f(sig, tau + ht) - f(sig, tau - ht)) / (2.0 * ht)
    } else {
        0.0
    };
    (ds, dt)
}

fn grad_bortel_mode(p: &[f64], g: &mut [f64]) {
    let (sig, tau) = (p[2], p[3]);
    g[0] = 0.0;
    g[1] = 1.0;
    let (ds, dt) = fd_sig_tau(|s, t| s * bortel_mode_u(s, t), sig, tau);
    g[2] = ds;
    g[3] = dt;
}

#[inline]
fn bortel_unit_height(sig: f64, tau: f64) -> f64 {
    bortel_unit_density(bortel_mode_u(sig, tau), tau / sig) / sig
}

fn grad_bortel_height(p: &[f64], g: &mut [f64]) {
    let (a, sig, tau) = (p[0], p[2], p[3]);
    g[0] = bortel_unit_height(sig, tau);
    g[1] = 0.0;
    let (ds, dt) = fd_sig_tau(bortel_unit_height, sig, tau);
    g[2] = a * ds;
    g[3] = a * dt;
}

fn grad_bortel_fwhm(p: &[f64], g: &mut [f64]) {
    let (sig, tau) = (p[2], p[3]);
    g[0] = 0.0;
    g[1] = 0.0;
    let (ds, dt) = fd_sig_tau(|s, t| s * bortel_fwhm_over_sigma(t / s), sig, tau);
    g[2] = ds;
    g[3] = dt;
}

const DERIVED: [DerivedSpec; 5] = [
    DerivedSpec {
        name: "centroid",
        eval: eval_centroid,
        grad: grad_centroid,
    },
    DerivedSpec {
        name: "sigma_total",
        eval: eval_sigma_total,
        grad: grad_sigma_total,
    },
    DerivedSpec {
        name: "mode",
        eval: eval_bortel_mode,
        grad: grad_bortel_mode,
    },
    DerivedSpec {
        name: "height",
        eval: eval_bortel_height,
        grad: grad_bortel_height,
    },
    DerivedSpec {
        name: "fwhm",
        eval: eval_bortel_fwhm,
        grad: grad_bortel_fwhm,
    },
];

#[inline]
fn eval_bortel_scalar<S: Scalar>(x: f64, area: S, mu: S, sig: S, tau: S) -> S {
    let d = S::constant(x) - mu;
    let inv_s2_sig = S::constant(1.0 / SQRT_2) / sig;
    let z = d * inv_s2_sig + sig / (S::constant(SQRT_2) * tau);
    let pre = area / (S::constant(2.0) * tau);

    if z.value() >= 0.0 {
        let g = (S::constant(-0.5) * (d / sig) * (d / sig)).exp();
        pre * g * z.erfcx()
    } else {
        let u = d / tau + (sig * sig) / (S::constant(2.0) * tau * tau);
        pre * u.exp() * z.erfc()
    }
}

/// Low-energy skewed Gaussian (Bortel / EMG) peak component.
#[derive(Debug, Clone)]
pub struct Bortel {
    prefix: String,
}

impl Bortel {
    /// Create a new [`Bortel`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the peak area $A$ (linear parameter).
    pub fn area(&self) -> ParamId {
        self.param_id("area")
    }

    /// Parameter handle for the Gaussian peak center $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the Gaussian width $\sigma > 0$.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for the low-energy exponential tail decay constant $\tau > 0$.
    pub fn tau(&self) -> ParamId {
        self.param_id("tau")
    }

    /// Derived quantity handle for the distribution centroid $\mu - \tau$.
    pub fn centroid(&self) -> DerivedId {
        self.derived_id("centroid")
    }

    /// Derived quantity handle for the total standard deviation $\sqrt{\sigma^2 + \tau^2}$.
    pub fn sigma_total(&self) -> DerivedId {
        self.derived_id("sigma_total")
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

impl Component<f64> for Bortel {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Bortel"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &DERIVED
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
        let sigma = (span / 8.0).max(1e-4);
        let tau = (0.35 * sigma).max(1e-4);
        let area = ((max_y - min_y).max(1e-6) * std::f64::consts::TAU.sqrt() * sigma).max(1e-6);

        drop(params.set(self.area(), area));
        drop(params.set(self.center(), x[max_idx]));
        drop(params.set(self.sigma(), sigma));
        drop(params.set(self.tau(), tau));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = eval_bortel_scalar(xi, p[0], p[1], p[2], p[3]);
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
                    let res = eval_bortel_scalar(xi, dp[0], dp[1], dp[2], dp[3]);
                    *oi = res.re;
                    *ji = res.eps;
                }
            } else {
                for (&xi, ji) in x.iter().zip(col.iter_mut()) {
                    *ji = eval_bortel_scalar(xi, dp[0], dp[1], dp[2], dp[3]).eps;
                }
            }
            dp[j].eps = 0.0;
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let (a, mu, sig, tau) = (local_jets[0], local_jets[1], local_jets[2], local_jets[3]);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = eval_bortel_scalar(xi, a, mu, sig, tau);
        }
        true
    }
}

impl_model_ops!(Bortel);
