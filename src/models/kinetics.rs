//! Kinetics, relaxation, and statistical-mechanics model components:
//! - [`Hill`] (cooperative binding / sigmoidal dose-response)
//! - [`MichaelisMenten`] (enzyme kinetics saturation curve)
//! - [`StretchedExponential`] (Kohlrausch–Williams–Watts relaxation)
//! - [`Planck`] (blackbody spectral radiance)
//! - [`FermiDirac`] (Fermi–Dirac occupation / smooth step)
//! - [`BoseEinstein`] (Bose–Einstein occupation distribution)

use crate::autodiff::{Dual, Jet2, Scalar};
use crate::component::{Component, ParamLinearity, ParamSpec};
use crate::impl_model_ops;
use crate::params::{ParamId, Parameters};

/// Shared generic evaluation helper for `Component<f64>` implementations backed by a
/// `Scalar`-generic kernel `f(x, p) -> S` with fixed parameter count `K`.
#[inline]
fn eval_jacobian_fixed<const K: usize, F>(
    x: &[f64],
    p: &[f64],
    out_val: &mut [f64],
    out_jac: &mut [f64],
    kernel: F,
) where
    F: Fn(f64, &[Dual; K]) -> Dual,
{
    let m = x.len();
    let mut pd = [Dual::constant(0.0); K];
    for j in 0..K {
        pd[j] = Dual::constant(p[j]);
    }
    for j in 0..K {
        pd[j] = Dual::variable(p[j]);
        let col = &mut out_jac[j * m..(j + 1) * m];
        for (i, &xi) in x.iter().enumerate() {
            let r = kernel(xi, &pd);
            if j == 0 {
                out_val[i] = r.re;
            }
            col[i] = r.eps;
        }
        pd[j] = Dual::constant(p[j]);
    }
}

/// Shared generic `Jet2` directional evaluation helper for `Scalar`-generic kernels.
#[inline]
fn eval_jet2_fixed<const K: usize, F>(x: &[f64], local_jets: &[Jet2], out: &mut [Jet2], kernel: F)
where
    F: Fn(f64, &[Jet2; K]) -> Jet2,
{
    let mut pj = [Jet2::constant(0.0); K];
    pj.copy_from_slice(&local_jets[..K]);
    for (xi, oi) in x.iter().zip(out.iter_mut()) {
        *oi = kernel(*xi, &pj);
    }
}

// ============================================================================
// 1. Hill
// ============================================================================

const HILL_SPECS: [ParamSpec; 3] = [
    ParamSpec::new("v_max", 1.0, ParamLinearity::Linear),
    ParamSpec::new("k_half", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("n", 1.0, ParamLinearity::Nonlinear).with_min(1e-4),
];

#[inline]
fn hill_kernel<S: Scalar>(x: f64, p: &[S; 3]) -> S {
    if x <= 0.0 {
        return S::constant(0.0);
    }
    let v_max = p[0];
    let k_half = p[1];
    let n = p[2];
    // Use logistic form 1 / (1 + exp(n * ln(K / x))) to avoid x^n overflow for large n.
    let log_ratio = (k_half / S::constant(x)).ln() * n;
    if log_ratio.value() >= 0.0 {
        let e = (-log_ratio).exp();
        v_max * e / (S::constant(1.0) + e)
    } else {
        v_max / (S::constant(1.0) + log_ratio.exp())
    }
}

/// Hill cooperative binding / dose-response equation:
/// $$f(x) = V_{\max} \frac{x^n}{K_{1/2}^n + x^n} \quad (x \ge 0).$$
#[derive(Debug, Clone)]
pub struct Hill {
    prefix: String,
}

impl Hill {
    /// Create a new [`Hill`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the asymptotic maximum response $V_{\max}$ (linear parameter).
    pub fn v_max(&self) -> ParamId {
        self.param_id("v_max")
    }

    /// Parameter handle for the half-maximal concentration $K_{1/2} > 0$.
    pub fn k_half(&self) -> ParamId {
        self.param_id("k_half")
    }

    /// Parameter handle for the Hill cooperativity coefficient $n > 0$.
    pub fn n(&self) -> ParamId {
        self.param_id("n")
    }
}

impl Component<f64> for Hill {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Hill"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &HILL_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let max_y = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let v_est = max_y.max(1e-6);
        let half_target = 0.5 * v_est;
        let mut best_k = x[x.len() / 2].abs().max(1e-4);
        let mut best_dist = f64::INFINITY;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if xi > 0.0 {
                let d = (yi - half_target).abs();
                if d < best_dist {
                    best_dist = d;
                    best_k = xi;
                }
            }
        }
        drop(params.set(self.v_max(), v_est));
        drop(params.set(self.k_half(), best_k.max(1e-4)));
        drop(params.set(self.n(), 1.5));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1], p[2]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = hill_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<3, _>(x, p, out_val, out_jac, hill_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<3, _>(x, local_jets, out, hill_kernel);
        true
    }
}

impl_model_ops!(Hill);

// ============================================================================
// 2. MichaelisMenten
// ============================================================================

const MM_SPECS: [ParamSpec; 2] = [
    ParamSpec::new("v_max", 1.0, ParamLinearity::Linear),
    ParamSpec::new("k_m", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
];

#[inline]
fn mm_kernel<S: Scalar>(x: f64, p: &[S; 2]) -> S {
    let v_max = p[0];
    let k_m = p[1];
    let xs = S::constant(x);
    v_max * xs / (k_m + xs)
}

/// Michaelis–Menten enzyme kinetics model:
/// $$f(x) = V_{\max} \frac{x}{K_m + x}.$$
#[derive(Debug, Clone)]
pub struct MichaelisMenten {
    prefix: String,
}

impl MichaelisMenten {
    /// Create a new [`MichaelisMenten`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the maximum reaction velocity $V_{\max}$ (linear parameter).
    pub fn v_max(&self) -> ParamId {
        self.param_id("v_max")
    }

    /// Parameter handle for the Michaelis constant $K_m > 0$.
    pub fn k_m(&self) -> ParamId {
        self.param_id("k_m")
    }
}

impl Component<f64> for MichaelisMenten {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "MichaelisMenten"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &MM_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let max_y = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let v_est = max_y.max(1e-6);
        let half_target = 0.5 * v_est;
        let mut best_k = x[x.len() / 2].abs().max(1e-4);
        let mut best_dist = f64::INFINITY;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if xi > 0.0 {
                let d = (yi - half_target).abs();
                if d < best_dist {
                    best_dist = d;
                    best_k = xi;
                }
            }
        }
        drop(params.set(self.v_max(), v_est));
        drop(params.set(self.k_m(), best_k.max(1e-4)));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = mm_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<2, _>(x, p, out_val, out_jac, mm_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<2, _>(x, local_jets, out, mm_kernel);
        true
    }
}

impl_model_ops!(MichaelisMenten);

// ============================================================================
// 3. StretchedExponential (Kohlrausch–Williams–Watts)
// ============================================================================

const STRETCHED_EXP_SPECS: [ParamSpec; 3] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear),
    ParamSpec::new("tau", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("beta", 0.7, ParamLinearity::Nonlinear)
        .with_min(1e-4)
        .with_max(10.0),
];

#[inline]
fn stretched_exp_kernel<S: Scalar>(x: f64, p: &[S; 3]) -> S {
    let amp = p[0];
    if x <= 0.0 {
        return amp;
    }
    let tau = p[1];
    let beta = p[2];
    let ratio = S::constant(x) / tau;
    amp * (-ratio.pow(beta)).exp()
}

/// Kohlrausch–Williams–Watts stretched exponential relaxation:
/// $$f(x) = A \exp\!\left(-\left(\frac{x}{\tau}\right)^\beta\right) \quad (x \ge 0).$$
#[derive(Debug, Clone)]
pub struct StretchedExponential {
    prefix: String,
}

impl StretchedExponential {
    /// Create a new [`StretchedExponential`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the initial amplitude $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the characteristic relaxation time $\tau > 0$.
    pub fn tau(&self) -> ParamId {
        self.param_id("tau")
    }

    /// Parameter handle for the stretching exponent $\beta > 0$.
    pub fn beta(&self) -> ParamId {
        self.param_id("beta")
    }
}

impl Component<f64> for StretchedExponential {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "StretchedExponential"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &STRETCHED_EXP_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let max_y = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let amp = max_y.max(1e-6);
        let target = amp / std::f64::consts::E;
        let mut best_tau = x[x.len() / 2].abs().max(1e-4);
        let mut best_dist = f64::INFINITY;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if xi > 0.0 {
                let d = (yi - target).abs();
                if d < best_dist {
                    best_dist = d;
                    best_tau = xi;
                }
            }
        }
        drop(params.set(self.amplitude(), amp));
        drop(params.set(self.tau(), best_tau.max(1e-4)));
        drop(params.set(self.beta(), 0.8));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1], p[2]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = stretched_exp_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<3, _>(x, p, out_val, out_jac, stretched_exp_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<3, _>(x, local_jets, out, stretched_exp_kernel);
        true
    }
}

impl_model_ops!(StretchedExponential);

// ============================================================================
// 4. Planck
// ============================================================================

const PLANCK_SPECS: [ParamSpec; 2] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("temperature", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
];

#[inline]
fn planck_kernel<S: Scalar>(x: f64, p: &[S; 2]) -> S {
    if x <= 0.0 {
        return S::constant(0.0);
    }
    let amp = p[0];
    let temp = p[1];
    let u = S::constant(x) / temp;
    if u.value() > 500.0 {
        return S::constant(0.0);
    }
    if x <= 1e100 {
        amp * S::constant(x * x * x) / u.exp_m1()
    } else {
        // Factor x^3 = (u * T)^3 so moderate u at extreme x scales (> 1e100) avoids x^3 overflow
        let ux = (u / u.exp_m1()) * temp;
        amp * ux * (u * temp) * (u * temp)
    }
}

/// Planck blackbody spectral radiance (in frequency / energy units $x = h\nu / k_B$):
/// $$f(x) = A \frac{x^3}{\exp(x / T) - 1} \quad (x > 0).$$
#[derive(Debug, Clone)]
pub struct Planck {
    prefix: String,
}

impl Planck {
    /// Create a new [`Planck`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the overall radiance scale $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the characteristic temperature scale $T > 0$ (in units of $x$).
    pub fn temperature(&self) -> ParamId {
        self.param_id("temperature")
    }
}

impl Component<f64> for Planck {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Planck"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &PLANCK_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        // Wien displacement for x^3 / (exp(x/T) - 1): peak at x_peak ~= 2.821439 * T.
        let (max_idx, &max_y) = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &1.0));
        let x_peak = x[max_idx].max(1e-4);
        let t_est = (x_peak / 2.821_439).max(1e-4);
        let unit_peak = (x_peak * x_peak * x_peak) / (x_peak / t_est).exp_m1();
        let a_est = if unit_peak > 1e-30 {
            (max_y / unit_peak).max(1e-6)
        } else {
            1.0
        };
        drop(params.set(self.amplitude(), a_est));
        drop(params.set(self.temperature(), t_est));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = planck_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<2, _>(x, p, out_val, out_jac, planck_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<2, _>(x, local_jets, out, planck_kernel);
        true
    }
}

impl_model_ops!(Planck);

// ============================================================================
// 5. FermiDirac
// ============================================================================

const FERMI_DIRAC_SPECS: [ParamSpec; 3] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear),
    ParamSpec::new("mu", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("kt", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
];

#[inline]
fn fermi_dirac_kernel<S: Scalar>(x: f64, p: &[S; 3]) -> S {
    let amp = p[0];
    let mu = p[1];
    let kt = p[2];
    let u = (S::constant(x) - mu) / kt;
    if u.value() >= 0.0 {
        let e = (-u).exp();
        amp * e / (S::constant(1.0) + e)
    } else {
        amp / (S::constant(1.0) + u.exp())
    }
}

/// Fermi–Dirac occupation distribution:
/// $$f(x) = \frac{A}{\exp\!\left(\frac{x - \mu}{k_B T}\right) + 1}.$$
#[derive(Debug, Clone)]
pub struct FermiDirac {
    prefix: String,
}

impl FermiDirac {
    /// Create a new [`FermiDirac`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the occupation amplitude $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the chemical potential / Fermi energy $\mu$.
    pub fn mu(&self) -> ParamId {
        self.param_id("mu")
    }

    /// Parameter handle for the thermal energy width $k_B T > 0$.
    pub fn kt(&self) -> ParamId {
        self.param_id("kt")
    }
}

impl Component<f64> for FermiDirac {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "FermiDirac"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &FERMI_DIRAC_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let max_y = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let amp = max_y.max(1e-6);
        let half = 0.5 * amp;
        let mut best_mu = x[x.len() / 2];
        let mut best_dist = f64::INFINITY;
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            x_min = x_min.min(xi);
            x_max = x_max.max(xi);
            let d = (yi - half).abs();
            if d < best_dist {
                best_dist = d;
                best_mu = xi;
            }
        }
        let span = (x_max - x_min).abs().max(1e-6);
        drop(params.set(self.amplitude(), amp));
        drop(params.set(self.mu(), best_mu));
        drop(params.set(self.kt(), (span / 12.0).max(1e-4)));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1], p[2]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = fermi_dirac_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<3, _>(x, p, out_val, out_jac, fermi_dirac_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<3, _>(x, local_jets, out, fermi_dirac_kernel);
        true
    }
}

impl_model_ops!(FermiDirac);

// ============================================================================
// 6. BoseEinstein
// ============================================================================

const BOSE_EINSTEIN_SPECS: [ParamSpec; 3] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("mu", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("kt", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
];

#[inline]
fn bose_einstein_kernel<S: Scalar>(x: f64, p: &[S; 3]) -> S {
    let amp = p[0];
    let mu = p[1];
    let kt = p[2];
    let u = (S::constant(x) - mu) / kt;
    if u.value() <= 0.0 {
        // Bose-Einstein requires x > mu; return NaN so trust-region / line-search steps
        // crossing the pole backtrack cleanly instead of stalling on a flat zero-gradient plateau.
        return S::constant(f64::NAN);
    }
    if u.value() > 500.0 {
        return S::constant(0.0);
    }
    amp / u.exp_m1()
}

/// Bose–Einstein occupation distribution (for $x > \mu$):
/// $$f(x) = \frac{A}{\exp\!\left(\frac{x - \mu}{k_B T}\right) - 1}.$$
#[derive(Debug, Clone)]
pub struct BoseEinstein {
    prefix: String,
}

impl BoseEinstein {
    /// Create a new [`BoseEinstein`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the occupation scale $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the chemical potential $\mu < x$.
    pub fn mu(&self) -> ParamId {
        self.param_id("mu")
    }

    /// Parameter handle for the thermal energy scale $k_B T > 0$.
    pub fn kt(&self) -> ParamId {
        self.param_id("kt")
    }
}

impl Component<f64> for BoseEinstein {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "BoseEinstein"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &BOSE_EINSTEIN_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        for &xi in x {
            x_min = x_min.min(xi);
            x_max = x_max.max(xi);
        }
        let span = (x_max - x_min).abs().max(1e-6);
        let mu_est = 0.1f64.mul_add(-span, x_min);
        let kt_est = (0.25 * span).max(1e-4);
        let max_y = y.iter().copied().fold(f64::NEG_INFINITY, f64::max).max(1e-6);
        drop(params.set(self.amplitude(), max_y));
        drop(params.set(self.mu(), mu_est));
        drop(params.set(self.kt(), kt_est));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1], p[2]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = bose_einstein_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<3, _>(x, p, out_val, out_jac, bose_einstein_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<3, _>(x, local_jets, out, bose_einstein_kernel);
        true
    }
}

impl_model_ops!(BoseEinstein);
