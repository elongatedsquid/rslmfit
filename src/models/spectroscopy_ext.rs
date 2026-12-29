//! Extended gamma- and X-ray spectroscopy peak profiles:
//!
//! - [`DoubleSidedCrystalBall`]: Gaussian core with smooth $C^1$ power-law tails on both sides.
//! - [`ExpGaussExp`]: Souvik Das (arXiv:1603.08591) Gaussian core with smooth $C^1$ two-sided exponential tails.
//! - [`GaussPlusBortel`]: Weighted mixture $(1 - R)\,\text{Gaussian} + R\,\text{Bortel}(\tau)$ normalized to total area.
//! - [`VoigtPlusBortel`]: Weighted mixture $(1 - R)\,\text{Voigt}(\sigma, \gamma) + R\,\text{Bortel}(\sigma, \tau)$ normalized to total area.

use std::f64::consts::TAU;

use crate::component::{Component, ParamLinearity, ParamSpec};
use crate::impl_model_ops;
use crate::models::{Bortel, Voigt};
use crate::params::ParamId;

// ===========================================================================
// DoubleSidedCrystalBall
// ===========================================================================

const DSCB_SPECS: [ParamSpec; 7] = [
    ParamSpec::new("amplitude", 100.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-6),
    ParamSpec::new("alpha_low", 1.5, ParamLinearity::Nonlinear).with_bounds(0.1, 10.0),
    ParamSpec::new("n_low", 3.0, ParamLinearity::Nonlinear).with_bounds(1.05, 50.0),
    ParamSpec::new("alpha_high", 1.5, ParamLinearity::Nonlinear).with_bounds(0.1, 10.0),
    ParamSpec::new("n_high", 3.0, ParamLinearity::Nonlinear).with_bounds(1.05, 50.0),
];

/// Double-sided Crystal Ball peak profile (Gaussian core with smooth $C^1$
/// low- and high-energy power-law tails).
#[derive(Debug, Clone)]
pub struct DoubleSidedCrystalBall {
    prefix: String,
}

impl DoubleSidedCrystalBall {
    /// Create a new [`DoubleSidedCrystalBall`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for `amplitude` (linear).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for `center`.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for `sigma > 0`.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for left-tail stitch threshold `alpha_low > 0`.
    pub fn alpha_low(&self) -> ParamId {
        self.param_id("alpha_low")
    }

    /// Parameter handle for left-tail power-law exponent `n_low > 1`.
    pub fn n_low(&self) -> ParamId {
        self.param_id("n_low")
    }

    /// Parameter handle for right-tail stitch threshold `alpha_high > 0`.
    pub fn alpha_high(&self) -> ParamId {
        self.param_id("alpha_high")
    }

    /// Parameter handle for right-tail power-law exponent `n_high > 1`.
    pub fn n_high(&self) -> ParamId {
        self.param_id("n_high")
    }
}

impl Component<f64> for DoubleSidedCrystalBall {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "DoubleSidedCrystalBall"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &DSCB_SPECS
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let amp = p[0];
        let mu = p[1];
        let sig = p[2].abs().max(1e-12);
        let a_l = p[3].abs().max(1e-4);
        let n_l = p[4].max(1.001);
        let a_h = p[5].abs().max(1e-4);
        let n_h = p[6].max(1.001);

        let r_l = n_l / a_l;
        let ln_al = n_l.mul_add(r_l.ln(), -0.5 * a_l * a_l);
        let b_l = r_l - a_l;

        let r_h = n_h / a_h;
        let ln_ah = n_h.mul_add(r_h.ln(), -0.5 * a_h * a_h);
        let b_h = r_h - a_h;

        let inv_sig = 1.0 / sig;
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let t = (xi - mu) * inv_sig;
            let unit = if t < -a_l {
                let d = (b_l - t).max(1e-12);
                (-n_l).mul_add(d.ln(), ln_al).exp()
            } else if t > a_h {
                let d = (b_h + t).max(1e-12);
                (-n_h).mul_add(d.ln(), ln_ah).exp()
            } else {
                (-0.5 * t * t).exp()
            };
            *oi = amp * unit;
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
        let amp = p[0];
        let mu = p[1];
        let sig = p[2].abs().max(1e-12);
        let a_l = p[3].abs().max(1e-4);
        let n_l = p[4].max(1.001);
        let a_h = p[5].abs().max(1e-4);
        let n_h = p[6].max(1.001);

        let r_l = n_l / a_l;
        let ln_rl = r_l.ln();
        let ln_al = n_l.mul_add(ln_rl, -0.5 * a_l * a_l);
        let b_l = r_l - a_l;

        let r_h = n_h / a_h;
        let ln_rh = r_h.ln();
        let ln_ah = n_h.mul_add(ln_rh, -0.5 * a_h * a_h);
        let b_h = r_h - a_h;

        let inv_sig = 1.0 / sig;
        let (col_amp, rest) = jac_col_major.split_at_mut(m);
        let (col_mu, rest) = rest.split_at_mut(m);
        let (col_sig, rest) = rest.split_at_mut(m);
        let (col_al, rest) = rest.split_at_mut(m);
        let (col_nl, rest) = rest.split_at_mut(m);
        let (col_ah, col_nh) = rest.split_at_mut(m);

        for i in 0..m {
            let t = (x[i] - mu) * inv_sig;
            if t < -a_l {
                let d = (b_l - t).max(1e-12);
                let ln_d = d.ln();
                let unit = (-n_l).mul_add(ln_d, ln_al).exp();
                let f = amp * unit;
                out[i] = f;
                col_amp[i] = unit;
                let df_dt = f * (n_l / d);
                col_mu[i] = df_dt * (-inv_sig);
                col_sig[i] = df_dt * (-t * inv_sig);
                // d(ln unit)/d(a_l) = -n_l/a_l - a_l - (n_l/d)*(-n_l/a_l^2 - 1)
                let dln_dal = -r_l - a_l + (n_l / d) * (n_l / (a_l * a_l) + 1.0);
                // d(ln unit)/d(n_l) = ln(r_l) + 1 - ln(d) - r_l / d
                let dln_dnl = ln_rl + 1.0 - ln_d - r_l / d;
                col_al[i] = f * dln_dal;
                col_nl[i] = f * dln_dnl;
                col_ah[i] = 0.0;
                col_nh[i] = 0.0;
            } else if t > a_h {
                let d = (b_h + t).max(1e-12);
                let ln_d = d.ln();
                let unit = (-n_h).mul_add(ln_d, ln_ah).exp();
                let f = amp * unit;
                out[i] = f;
                col_amp[i] = unit;
                let df_dt = -f * (n_h / d);
                col_mu[i] = df_dt * (-inv_sig);
                col_sig[i] = df_dt * (-t * inv_sig);
                let dln_dah = -r_h - a_h + (n_h / d) * (n_h / (a_h * a_h) + 1.0);
                let dln_dnh = ln_rh + 1.0 - ln_d - r_h / d;
                col_al[i] = 0.0;
                col_nl[i] = 0.0;
                col_ah[i] = f * dln_dah;
                col_nh[i] = f * dln_dnh;
            } else {
                let unit = (-0.5 * t * t).exp();
                let f = amp * unit;
                out[i] = f;
                col_amp[i] = unit;
                let df_dt = -f * t;
                col_mu[i] = df_dt * (-inv_sig);
                col_sig[i] = df_dt * (-t * inv_sig);
                col_al[i] = 0.0;
                col_nl[i] = 0.0;
                col_ah[i] = 0.0;
                col_nh[i] = 0.0;
            }
        }
        true
    }
}

impl_model_ops!(DoubleSidedCrystalBall);

// ===========================================================================
// ExpGaussExp (Souvik Das, arXiv:1603.08591)
// ===========================================================================

const EXP_GAUSS_EXP_SPECS: [ParamSpec; 5] = [
    ParamSpec::new("amplitude", 100.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-6),
    ParamSpec::new("k_low", 1.5, ParamLinearity::Nonlinear).with_bounds(0.05, 15.0),
    ParamSpec::new("k_high", 1.5, ParamLinearity::Nonlinear).with_bounds(0.05, 15.0),
];

/// Souvik Das (arXiv:1603.08591) `ExpGaussExp` peak profile: Gaussian core with
/// smooth $C^1$ exponential tails on both low- and high-energy sides.
#[derive(Debug, Clone)]
pub struct ExpGaussExp {
    prefix: String,
}

impl ExpGaussExp {
    /// Create a new [`ExpGaussExp`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for `amplitude` (linear).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for `center`.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for `sigma > 0`.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for left exponential stitch threshold `k_low > 0`.
    pub fn k_low(&self) -> ParamId {
        self.param_id("k_low")
    }

    /// Parameter handle for right exponential stitch threshold `k_high > 0`.
    pub fn k_high(&self) -> ParamId {
        self.param_id("k_high")
    }
}

impl Component<f64> for ExpGaussExp {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "ExpGaussExp"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &EXP_GAUSS_EXP_SPECS
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let amp = p[0];
        let mu = p[1];
        let sig = p[2].abs().max(1e-12);
        let k_l = p[3].abs().max(1e-4);
        let k_h = p[4].abs().max(1e-4);
        let inv_sig = 1.0 / sig;

        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let t = (xi - mu) * inv_sig;
            let unit = if t < -k_l {
                k_l.mul_add(t, 0.5 * k_l * k_l).exp()
            } else if t > k_h {
                (-k_h).mul_add(t, 0.5 * k_h * k_h).exp()
            } else {
                (-0.5 * t * t).exp()
            };
            *oi = amp * unit;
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
        let amp = p[0];
        let mu = p[1];
        let sig = p[2].abs().max(1e-12);
        let k_l = p[3].abs().max(1e-4);
        let k_h = p[4].abs().max(1e-4);
        let inv_sig = 1.0 / sig;

        let (col_amp, rest) = jac_col_major.split_at_mut(m);
        let (col_mu, rest) = rest.split_at_mut(m);
        let (col_sig, rest) = rest.split_at_mut(m);
        let (col_kl, col_kh) = rest.split_at_mut(m);

        for i in 0..m {
            let t = (x[i] - mu) * inv_sig;
            if t < -k_l {
                let unit = k_l.mul_add(t, 0.5 * k_l * k_l).exp();
                let f = amp * unit;
                out[i] = f;
                col_amp[i] = unit;
                let df_dt = f * k_l;
                col_mu[i] = df_dt * (-inv_sig);
                col_sig[i] = df_dt * (-t * inv_sig);
                col_kl[i] = f * (k_l + t);
                col_kh[i] = 0.0;
            } else if t > k_h {
                let unit = (-k_h).mul_add(t, 0.5 * k_h * k_h).exp();
                let f = amp * unit;
                out[i] = f;
                col_amp[i] = unit;
                let df_dt = -f * k_h;
                col_mu[i] = df_dt * (-inv_sig);
                col_sig[i] = df_dt * (-t * inv_sig);
                col_kl[i] = 0.0;
                col_kh[i] = f * (k_h - t);
            } else {
                let unit = (-0.5 * t * t).exp();
                let f = amp * unit;
                out[i] = f;
                col_amp[i] = unit;
                let df_dt = -f * t;
                col_mu[i] = df_dt * (-inv_sig);
                col_sig[i] = df_dt * (-t * inv_sig);
                col_kl[i] = 0.0;
                col_kh[i] = 0.0;
            }
        }
        true
    }
}

impl_model_ops!(ExpGaussExp);

// ===========================================================================
// GaussPlusBortel: (1 - R) * Gaussian(area) + R * Bortel(area, tau)
// ===========================================================================

const GAUSS_PLUS_BORTEL_SPECS: [ParamSpec; 5] = [
    ParamSpec::new("area", 100.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-6),
    ParamSpec::new("mixing_r", 0.3, ParamLinearity::Nonlinear).with_bounds(0.0, 1.0),
    ParamSpec::new("tau", 0.5, ParamLinearity::Nonlinear).with_min(1e-6),
];

/// Weighted mixture `(1 - R) * Gaussian + R * Bortel(tau)` normalized to total `area`.
#[derive(Debug, Clone)]
pub struct GaussPlusBortel {
    bortel: Bortel,
    prefix: String,
}

impl GaussPlusBortel {
    /// Create a new [`GaussPlusBortel`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        let pfx = prefix.into();
        let bortel = Bortel::new(pfx.clone());
        Self {
            bortel,
            prefix: pfx,
        }
    }

    /// Parameter handle for total integrated `area` (linear).
    pub fn area(&self) -> ParamId {
        self.param_id("area")
    }

    /// Parameter handle for `center`.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for Gaussian `sigma > 0`.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for Bortel mixing ratio `mixing_r` in `[0, 1]`.
    pub fn mixing_r(&self) -> ParamId {
        self.param_id("mixing_r")
    }

    /// Parameter handle for Bortel exponential tail constant `tau > 0`.
    pub fn tau(&self) -> ParamId {
        self.param_id("tau")
    }
}

impl Component<f64> for GaussPlusBortel {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "GaussPlusBortel"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &GAUSS_PLUS_BORTEL_SPECS
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let area = p[0];
        let mu = p[1];
        let sig = p[2].abs().max(1e-12);
        let r = p[3].clamp(0.0, 1.0);
        let tau = p[4].abs().max(1e-12);

        self.bortel.eval_into(x, &[area * r, mu, sig, tau], out);
        let g_scale = area * (1.0 - r) / (TAU.sqrt() * sig);
        let inv_sig = 1.0 / sig;
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let t = (xi - mu) * inv_sig;
            *oi = g_scale.mul_add((-0.5 * t * t).exp(), *oi);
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
        let area = p[0];
        let mu = p[1];
        let sig = p[2].abs().max(1e-12);
        let r = p[3].clamp(0.0, 1.0);
        let tau = p[4].abs().max(1e-12);

        // Evaluate unit-area Bortel and its analytical Jacobian
        let mut b_unit = vec![0.0; m];
        let mut b_jac = vec![0.0; 4 * m];
        self.bortel
            .eval_and_jacobian_into(x, &[1.0, mu, sig, tau], &mut b_unit, &mut b_jac);

        let inv_s2pi_sig = 1.0 / (TAU.sqrt() * sig);
        let inv_sig = 1.0 / sig;
        let (col_area, rest) = jac_col_major.split_at_mut(m);
        let (col_mu, rest) = rest.split_at_mut(m);
        let (col_sig, rest) = rest.split_at_mut(m);
        let (col_r, col_tau) = rest.split_at_mut(m);

        let b_dmu = &b_jac[m..2 * m];
        let b_dsig = &b_jac[2 * m..3 * m];
        let b_dtau = &b_jac[3 * m..4 * m];

        for i in 0..m {
            let t = (x[i] - mu) * inv_sig;
            let g_unit = inv_s2pi_sig * (-0.5 * t * t).exp();
            let g_dmu = g_unit * (t * inv_sig);
            let g_dsig = g_unit * ((t * t - 1.0) * inv_sig);

            let bu = b_unit[i];
            let mix_unit = (1.0 - r).mul_add(g_unit, r * bu);
            out[i] = area * mix_unit;
            col_area[i] = mix_unit;
            col_mu[i] = area * (1.0 - r).mul_add(g_dmu, r * b_dmu[i]);
            col_sig[i] = area * (1.0 - r).mul_add(g_dsig, r * b_dsig[i]);
            col_r[i] = area * (bu - g_unit);
            col_tau[i] = area * r * b_dtau[i];
        }
        true
    }
}

impl_model_ops!(GaussPlusBortel);

// ===========================================================================
// VoigtPlusBortel: (1 - R) * Voigt(area, sigma, gamma) + R * Bortel(area, sigma, tau)
// ===========================================================================

const VOIGT_PLUS_BORTEL_SPECS: [ParamSpec; 6] = [
    ParamSpec::new("area", 100.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-6),
    ParamSpec::new("gamma", 0.05, ParamLinearity::Nonlinear).with_min(0.0),
    ParamSpec::new("mixing_r", 0.3, ParamLinearity::Nonlinear).with_bounds(0.0, 1.0),
    ParamSpec::new("tau", 0.5, ParamLinearity::Nonlinear).with_min(1e-6),
];

/// Weighted mixture `(1 - R) * Voigt(sigma, gamma) + R * Bortel(sigma, tau)`
/// normalized to total `area`, for HPGe X-ray peaks with natural Lorentzian
/// broadening and incomplete charge-collection tailing.
#[derive(Debug, Clone)]
pub struct VoigtPlusBortel {
    bortel: Bortel,
    prefix: String,
    voigt: Voigt,
}

impl VoigtPlusBortel {
    /// Create a new [`VoigtPlusBortel`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        let pfx = prefix.into();
        let bortel = Bortel::new(pfx.clone());
        let voigt = Voigt::new(pfx.clone());
        Self {
            bortel,
            prefix: pfx,
            voigt,
        }
    }

    /// Parameter handle for total integrated `area` (linear).
    pub fn area(&self) -> ParamId {
        self.param_id("area")
    }

    /// Parameter handle for `center`.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for Gaussian `sigma > 0`.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for Lorentzian HWHM `gamma >= 0`.
    pub fn gamma(&self) -> ParamId {
        self.param_id("gamma")
    }

    /// Parameter handle for Bortel mixing ratio `mixing_r` in `[0, 1]`.
    pub fn mixing_r(&self) -> ParamId {
        self.param_id("mixing_r")
    }

    /// Parameter handle for Bortel exponential tail constant `tau > 0`.
    pub fn tau(&self) -> ParamId {
        self.param_id("tau")
    }
}

impl Component<f64> for VoigtPlusBortel {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "VoigtPlusBortel"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &VOIGT_PLUS_BORTEL_SPECS
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let area = p[0];
        let mu = p[1];
        let sig = p[2].abs().max(1e-12);
        let gam = p[3].max(0.0);
        let r = p[4].clamp(0.0, 1.0);
        let tau = p[5].abs().max(1e-12);

        self.bortel.eval_into(x, &[area * r, mu, sig, tau], out);
        let mut v_buf = vec![0.0; x.len()];
        self.voigt
            .eval_into(x, &[area * (1.0 - r), mu, sig, gam], &mut v_buf);
        for (oi, vi) in out.iter_mut().zip(v_buf) {
            *oi += vi;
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
        let area = p[0];
        let mu = p[1];
        let sig = p[2].abs().max(1e-12);
        let gam = p[3].max(0.0);
        let r = p[4].clamp(0.0, 1.0);
        let tau = p[5].abs().max(1e-12);

        let mut b_unit = vec![0.0; m];
        let mut b_jac = vec![0.0; 4 * m];
        self.bortel
            .eval_and_jacobian_into(x, &[1.0, mu, sig, tau], &mut b_unit, &mut b_jac);

        let mut v_unit = vec![0.0; m];
        let mut v_jac = vec![0.0; 4 * m];
        self.voigt
            .eval_and_jacobian_into(x, &[1.0, mu, sig, gam], &mut v_unit, &mut v_jac);

        let (col_area, rest) = jac_col_major.split_at_mut(m);
        let (col_mu, rest) = rest.split_at_mut(m);
        let (col_sig, rest) = rest.split_at_mut(m);
        let (col_gam, rest) = rest.split_at_mut(m);
        let (col_r, col_tau) = rest.split_at_mut(m);

        let b_dmu = &b_jac[m..2 * m];
        let b_dsig = &b_jac[2 * m..3 * m];
        let b_dtau = &b_jac[3 * m..4 * m];

        let v_dmu = &v_jac[m..2 * m];
        let v_dsig = &v_jac[2 * m..3 * m];
        let v_dgam = &v_jac[3 * m..4 * m];

        for i in 0..m {
            let bu = b_unit[i];
            let vu = v_unit[i];
            let mix_unit = (1.0 - r).mul_add(vu, r * bu);
            out[i] = area * mix_unit;
            col_area[i] = mix_unit;
            col_mu[i] = area * (1.0 - r).mul_add(v_dmu[i], r * b_dmu[i]);
            col_sig[i] = area * (1.0 - r).mul_add(v_dsig[i], r * b_dsig[i]);
            col_gam[i] = area * (1.0 - r) * v_dgam[i];
            col_r[i] = area * (bu - vu);
            col_tau[i] = area * r * b_dtau[i];
        }
        true
    }
}

impl_model_ops!(VoigtPlusBortel);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::BiLinearStep;

    fn assert_analytic_jacobian_matches_fd(comp: &impl Component<f64>, x: &[f64], p: &[f64]) {
        let m = x.len();
        let k = p.len();
        let mut out = vec![0.0; m];
        let mut jac = vec![0.0; m * k];
        assert!(comp.eval_and_jacobian_into(x, p, &mut out, &mut jac));

        let mut p_work = p.to_vec();
        let mut hi = vec![0.0; m];
        let mut lo = vec![0.0; m];
        for j in 0..k {
            let h = (1e-6 * p[j].abs()).max(1e-7);
            p_work[j] = p[j] + h;
            comp.eval_into(x, &p_work, &mut hi);
            p_work[j] = p[j] - h;
            comp.eval_into(x, &p_work, &mut lo);
            p_work[j] = p[j];
            for i in 0..m {
                let fd = (hi[i] - lo[i]) / (2.0 * h);
                let an = jac[j * m + i];
                let scale = an.abs().max(fd.abs()).max(1.0);
                assert!(
                    (an - fd).abs() <= 1e-4 * scale,
                    "{} col {j} row {i}: an={an} fd={fd}",
                    comp.kind_name()
                );
            }
        }
    }

    #[test]
    fn analytic_jacobians_match_finite_differences() {
        let x: Vec<f64> = (-20..=20).map(|i| 500.0 + f64::from(i) * 0.5).collect();

        assert_analytic_jacobian_matches_fd(
            &DoubleSidedCrystalBall::new("p_"),
            &x,
            &[120.0, 500.0, 2.0, 1.3, 4.0, 1.7, 5.0],
        );
        assert_analytic_jacobian_matches_fd(
            &ExpGaussExp::new("p_"),
            &x,
            &[90.0, 500.0, 2.0, 1.2, 1.6],
        );
        assert_analytic_jacobian_matches_fd(
            &GaussPlusBortel::new("p_"),
            &x,
            &[1000.0, 500.0, 2.0, 0.4, 1.5],
        );
        assert_analytic_jacobian_matches_fd(
            &VoigtPlusBortel::new("p_"),
            &x,
            &[1000.0, 500.0, 2.0, 0.3, 0.4, 1.5],
        );
        assert_analytic_jacobian_matches_fd(
            &BiLinearStep::new("b_").with_pivot(500.0),
            &x,
            &[80.0, -0.2, 30.0, -0.05, 500.0, 2.0],
        );
    }
}
