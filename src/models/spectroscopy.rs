//! Spectroscopy and astrophysics/HEP peak profile components:
//! - [`DoniachSunjic`] (asymmetric XPS core-level line shape)
//! - [`Fano`] (asymmetric Fano resonance)
//! - [`PearsonVII`] (Pearson Type VII peak interpolating Gaussian and Lorentzian)
//! - [`StudentsTPeak`] (heavy-tailed Student's $t$ peak)
//! - [`Moffat`] (astronomical PSF / spectroscopy peak)
//! - [`CrystalBall`] (Gaussian core with smooth $C^1$ power-law left tail)
//! - [`Hypermet`] (Phillips & Marlow 1976 semiconductor gamma/X-ray photopeak + incomplete-charge tail + Compton step)
//! - [`BilateralHypermet`] (Two-sided Phillips & Marlow photopeak with both low-energy incomplete-charge and high-energy pulse pile-up exponential tails)

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, FRAC_PI_2, SQRT_2};

use crate::autodiff::{Dual, Jet2, Scalar};
use crate::component::{Component, DerivedSpec, ParamLinearity, ParamSpec};
use crate::impl_model_ops;
use crate::params::{DerivedId, ParamId, Parameters};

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

/// Generic peak-location heuristic shared by symmetric/asymmetric peak models.
fn peak_guess_stats(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let (max_idx, &max_y) = y
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap_or((0, &1.0));
    let min_y = y.iter().copied().fold(f64::INFINITY, f64::min);
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for &xi in x {
        x_min = x_min.min(xi);
        x_max = x_max.max(xi);
    }
    let span = (x_max - x_min).abs().max(1e-6);
    ((max_y - min_y).max(1e-6), x[max_idx], (span / 8.0).max(1e-4))
}

// ============================================================================
// 1. DoniachSunjic
// ============================================================================

const DONIACH_SPECS: [ParamSpec; 4] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("gamma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("alpha", 0.1, ParamLinearity::Nonlinear)
        .with_min(0.0)
        .with_max(0.99),
];

#[inline]
fn doniach_sunjic_kernel<S: Scalar>(x: f64, p: &[S; 4]) -> S {
    let amp = p[0];
    let center = p[1];
    let gamma = p[2];
    let alpha = p[3];
    let dx = S::constant(x) - center;
    let one_minus_a = S::constant(1.0) - alpha;
    let phase = alpha * S::constant(FRAC_PI_2) + one_minus_a * (dx / gamma).atan();
    let denom = (dx * dx + gamma * gamma).pow(one_minus_a * S::constant(0.5));
    amp * phase.cos() / denom
}

/// Asymmetric Doniach–Šunjić XPS core-level line shape.
///
/// $$f(x) = A \frac{\cos\!\left(\frac{\pi\alpha}{2} + (1-\alpha)\arctan\!\left(\frac{x - \mu}{\gamma}\right)\right)}{\left((x - \mu)^2 + \gamma^2\right)^{(1-\alpha)/2}}.$$
#[derive(Debug, Clone)]
pub struct DoniachSunjic {
    prefix: String,
}

impl DoniachSunjic {
    /// Create a new [`DoniachSunjic`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the amplitude scale $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the peak position $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the Lorentzian half-width $\gamma > 0$.
    pub fn gamma(&self) -> ParamId {
        self.param_id("gamma")
    }

    /// Parameter handle for the singularity / asymmetry index $\alpha \in [0, 1)$.
    pub fn alpha(&self) -> ParamId {
        self.param_id("alpha")
    }
}

impl Component<f64> for DoniachSunjic {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "DoniachSunjic"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &DONIACH_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let (amp, center, width) = peak_guess_stats(x, y);
        drop(params.set(self.amplitude(), amp * width));
        drop(params.set(self.center(), center));
        drop(params.set(self.gamma(), width));
        drop(params.set(self.alpha(), 0.1));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1], p[2], p[3]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = doniach_sunjic_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<4, _>(x, p, out_val, out_jac, doniach_sunjic_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<4, _>(x, local_jets, out, doniach_sunjic_kernel);
        true
    }
}

impl_model_ops!(DoniachSunjic);

// ============================================================================
// 2. Fano
// ============================================================================

const FANO_SPECS: [ParamSpec; 4] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("gamma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("q", 1.0, ParamLinearity::Nonlinear),
];

#[inline]
fn fano_kernel<S: Scalar>(x: f64, p: &[S; 4]) -> S {
    let amp = p[0];
    let center = p[1];
    let gamma = p[2];
    let q = p[3];
    let eps = (S::constant(x) - center) / gamma;
    let num = q + eps;
    amp * (num * num) / (S::constant(1.0) + eps * eps)
}

/// Asymmetric Fano resonance profile:
/// $$f(x) = A \frac{(q + \epsilon)^2}{1 + \epsilon^2}, \quad \epsilon = \frac{x - \mu}{\gamma}.$$
#[derive(Debug, Clone)]
pub struct Fano {
    prefix: String,
}

impl Fano {
    /// Create a new [`Fano`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the amplitude scale $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the resonance center $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the half-width $\gamma > 0$.
    pub fn gamma(&self) -> ParamId {
        self.param_id("gamma")
    }

    /// Parameter handle for the Fano asymmetry parameter $q$.
    pub fn q(&self) -> ParamId {
        self.param_id("q")
    }
}

impl Component<f64> for Fano {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Fano"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &FANO_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let (amp, center, width) = peak_guess_stats(x, y);
        drop(params.set(self.amplitude(), (amp * 0.5).max(1e-6)));
        drop(params.set(self.center(), center));
        drop(params.set(self.gamma(), width));
        drop(params.set(self.q(), 1.0));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1], p[2], p[3]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = fano_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<4, _>(x, p, out_val, out_jac, fano_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<4, _>(x, local_jets, out, fano_kernel);
        true
    }
}

impl_model_ops!(Fano);

// ============================================================================
// 3. PearsonVII
// ============================================================================

const PEARSON7_SPECS: [ParamSpec; 4] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("m", 2.0, ParamLinearity::Nonlinear).with_min(0.501),
];

#[inline]
fn pearson7_fwhm_scalar<S: Scalar>(sigma: S, m: S) -> S {
    let factor = m * (S::constant(std::f64::consts::LN_2) / m).exp_m1();
    S::constant(2.0) * sigma * factor.sqrt()
}

fn eval_pearson7_fwhm(p: &[f64]) -> f64 {
    pearson7_fwhm_scalar(p[2], p[3])
}

fn grad_pearson7_fwhm(p: &[f64], g: &mut [f64]) {
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = pearson7_fwhm_scalar(Dual::variable(p[2]), Dual::constant(p[3])).eps;
    g[3] = pearson7_fwhm_scalar(Dual::constant(p[2]), Dual::variable(p[3])).eps;
}

const PEARSON7_DERIVED: [DerivedSpec; 1] = [DerivedSpec {
    name: "fwhm",
    eval: eval_pearson7_fwhm,
    grad: grad_pearson7_fwhm,
}];

#[inline]
fn pearson7_kernel<S: Scalar>(x: f64, p: &[S; 4]) -> S {
    let amp = p[0];
    let center = p[1];
    let sigma = p[2];
    let m = p[3];
    let z = (S::constant(x) - center) / sigma;
    amp * (-m * ((z * z) / m).ln_1p()).exp()
}

/// Pearson Type VII peak (interpolating Lorentzian at $m = 1$ and Gaussian as $m \to \infty$):
/// $$f(x) = A \left(1 + \frac{((x - \mu)/\sigma)^2}{m}\right)^{-m}.$$
#[derive(Debug, Clone)]
pub struct PearsonVII {
    prefix: String,
}

impl PearsonVII {
    /// Create a new [`PearsonVII`] component with the given parameter `prefix`.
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

    /// Parameter handle for the width scale $\sigma > 0$.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for the shape exponent $m > 0.5$.
    pub fn m(&self) -> ParamId {
        self.param_id("m")
    }

    /// Derived quantity handle for the full width at half maximum
    /// $\text{FWHM} = 2\sigma \sqrt{m (2^{1/m} - 1)}$.
    pub fn fwhm(&self) -> DerivedId {
        self.derived_id("fwhm")
    }
}

impl Component<f64> for PearsonVII {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "PearsonVII"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &PEARSON7_SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &PEARSON7_DERIVED
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let (amp, center, width) = peak_guess_stats(x, y);
        drop(params.set(self.amplitude(), amp));
        drop(params.set(self.center(), center));
        drop(params.set(self.sigma(), width));
        drop(params.set(self.m(), 2.0));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1], p[2], p[3]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = pearson7_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<4, _>(x, p, out_val, out_jac, pearson7_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<4, _>(x, local_jets, out, pearson7_kernel);
        true
    }
}

impl_model_ops!(PearsonVII);

// ============================================================================
// 4. StudentsTPeak
// ============================================================================

const STUDENT_T_SPECS: [ParamSpec; 4] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("nu", 3.0, ParamLinearity::Nonlinear).with_min(1e-4),
];

#[inline]
fn students_t_fwhm_scalar<S: Scalar>(sigma: S, nu: S) -> S {
    let exp = S::constant(2.0 * std::f64::consts::LN_2) / (nu + S::constant(1.0));
    let factor = nu * exp.exp_m1();
    S::constant(2.0) * sigma * factor.sqrt()
}

fn eval_students_t_fwhm(p: &[f64]) -> f64 {
    students_t_fwhm_scalar(p[2], p[3])
}

fn grad_students_t_fwhm(p: &[f64], g: &mut [f64]) {
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = students_t_fwhm_scalar(Dual::variable(p[2]), Dual::constant(p[3])).eps;
    g[3] = students_t_fwhm_scalar(Dual::constant(p[2]), Dual::variable(p[3])).eps;
}

const STUDENT_T_DERIVED: [DerivedSpec; 1] = [DerivedSpec {
    name: "fwhm",
    eval: eval_students_t_fwhm,
    grad: grad_students_t_fwhm,
}];

#[inline]
fn students_t_kernel<S: Scalar>(x: f64, p: &[S; 4]) -> S {
    let amp = p[0];
    let center = p[1];
    let sigma = p[2];
    let nu = p[3];
    let z = (S::constant(x) - center) / sigma;
    let exponent = -(nu + S::constant(1.0)) * S::constant(0.5);
    amp * (exponent * ((z * z) / nu).ln_1p()).exp()
}

/// Heavy-tailed Student's $t$ peak profile:
/// $$f(x) = A \left(1 + \frac{((x - \mu)/\sigma)^2}{\nu}\right)^{-(\nu + 1)/2}.$$
#[derive(Debug, Clone)]
pub struct StudentsTPeak {
    prefix: String,
}

impl StudentsTPeak {
    /// Create a new [`StudentsTPeak`] component with the given parameter `prefix`.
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

    /// Parameter handle for the width scale $\sigma > 0$.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for the degrees-of-freedom tail parameter $\nu > 0$.
    pub fn nu(&self) -> ParamId {
        self.param_id("nu")
    }

    /// Derived quantity handle for the full width at half maximum
    /// $\text{FWHM} = 2\sigma \sqrt{\nu (2^{2/(\nu + 1)} - 1)}$.
    pub fn fwhm(&self) -> DerivedId {
        self.derived_id("fwhm")
    }
}

impl Component<f64> for StudentsTPeak {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "StudentsTPeak"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &STUDENT_T_SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &STUDENT_T_DERIVED
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let (amp, center, width) = peak_guess_stats(x, y);
        drop(params.set(self.amplitude(), amp));
        drop(params.set(self.center(), center));
        drop(params.set(self.sigma(), width));
        drop(params.set(self.nu(), 3.0));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1], p[2], p[3]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = students_t_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<4, _>(x, p, out_val, out_jac, students_t_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<4, _>(x, local_jets, out, students_t_kernel);
        true
    }
}

impl_model_ops!(StudentsTPeak);

// ============================================================================
// 5. Moffat
// ============================================================================

const MOFFAT_SPECS: [ParamSpec; 4] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("alpha", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("beta", 2.5, ParamLinearity::Nonlinear).with_min(1e-4),
];

#[inline]
fn moffat_fwhm_scalar<S: Scalar>(alpha: S, beta: S) -> S {
    let factor = (S::constant(std::f64::consts::LN_2) / beta).exp_m1();
    S::constant(2.0) * alpha * factor.sqrt()
}

fn eval_moffat_fwhm(p: &[f64]) -> f64 {
    moffat_fwhm_scalar(p[2], p[3])
}

fn grad_moffat_fwhm(p: &[f64], g: &mut [f64]) {
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = moffat_fwhm_scalar(Dual::variable(p[2]), Dual::constant(p[3])).eps;
    g[3] = moffat_fwhm_scalar(Dual::constant(p[2]), Dual::variable(p[3])).eps;
}

const MOFFAT_DERIVED: [DerivedSpec; 1] = [DerivedSpec {
    name: "fwhm",
    eval: eval_moffat_fwhm,
    grad: grad_moffat_fwhm,
}];

#[inline]
fn moffat_kernel<S: Scalar>(x: f64, p: &[S; 4]) -> S {
    let amp = p[0];
    let center = p[1];
    let alpha = p[2];
    let beta = p[3];
    let z = (S::constant(x) - center) / alpha;
    amp * (S::constant(1.0) + z * z).pow(-beta)
}

/// Moffat profile (widely used for astronomical PSFs and spectroscopy wings):
/// $$f(x) = A \left(1 + \left(\frac{x - \mu}{\alpha}\right)^2\right)^{-\beta}.$$
#[derive(Debug, Clone)]
pub struct Moffat {
    prefix: String,
}

impl Moffat {
    /// Create a new [`Moffat`] component with the given parameter `prefix`.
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

    /// Parameter handle for the core width parameter $\alpha > 0$.
    pub fn alpha(&self) -> ParamId {
        self.param_id("alpha")
    }

    /// Parameter handle for the wing power-law exponent $\beta > 0$.
    pub fn beta(&self) -> ParamId {
        self.param_id("beta")
    }

    /// Derived quantity handle for the full width at half maximum
    /// $\text{FWHM} = 2\alpha \sqrt{2^{1/\beta} - 1}$.
    pub fn fwhm(&self) -> DerivedId {
        self.derived_id("fwhm")
    }
}

impl Component<f64> for Moffat {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Moffat"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &MOFFAT_SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &MOFFAT_DERIVED
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let (amp, center, width) = peak_guess_stats(x, y);
        drop(params.set(self.amplitude(), amp));
        drop(params.set(self.center(), center));
        drop(params.set(self.alpha(), width));
        drop(params.set(self.beta(), 2.5));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let pf = [p[0], p[1], p[2], p[3]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = moffat_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<4, _>(x, p, out_val, out_jac, moffat_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<4, _>(x, local_jets, out, moffat_kernel);
        true
    }
}

impl_model_ops!(Moffat);

// ============================================================================
// 6. CrystalBall
// ============================================================================

const CRYSTAL_BALL_SPECS: [ParamSpec; 5] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("alpha", 1.5, ParamLinearity::Nonlinear).with_min(1e-4),
    ParamSpec::new("n", 3.0, ParamLinearity::Nonlinear).with_min(1.001),
];

#[inline]
fn crystal_ball_fwhm_scalar<S: Scalar>(sigma: S, alpha: S, n: S) -> S {
    let z_half_g = (2.0 * std::f64::consts::LN_2).sqrt();
    let z_right = S::constant(z_half_g);
    let z_left = if alpha.value() >= z_half_g {
        S::constant(z_half_g)
    } else {
        let arg = (S::constant(std::f64::consts::LN_2) - S::constant(0.5) * alpha * alpha) / n;
        alpha + (n / alpha) * arg.exp_m1()
    };
    sigma * (z_left + z_right)
}

fn eval_cb_fwhm(p: &[f64]) -> f64 {
    crystal_ball_fwhm_scalar(p[2], p[3], p[4])
}

fn grad_cb_fwhm(p: &[f64], g: &mut [f64]) {
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = crystal_ball_fwhm_scalar(
        Dual::variable(p[2]),
        Dual::constant(p[3]),
        Dual::constant(p[4]),
    )
    .eps;
    g[3] = crystal_ball_fwhm_scalar(
        Dual::constant(p[2]),
        Dual::variable(p[3]),
        Dual::constant(p[4]),
    )
    .eps;
    g[4] = crystal_ball_fwhm_scalar(
        Dual::constant(p[2]),
        Dual::constant(p[3]),
        Dual::variable(p[4]),
    )
    .eps;
}

#[inline]
fn crystal_ball_area_scalar<S: Scalar>(amp: S, sigma: S, alpha: S, n: S) -> S {
    let sqrt_pi_2 = S::constant(FRAC_PI_2.sqrt());
    let inv_sqrt2 = S::constant(std::f64::consts::FRAC_1_SQRT_2);
    let core = sqrt_pi_2 * (-alpha * inv_sqrt2).erfc();
    let tail = (n / (alpha * (n - S::constant(1.0)))) * (S::constant(-0.5) * alpha * alpha).exp();
    amp * sigma * (core + tail)
}

fn eval_cb_area(p: &[f64]) -> f64 {
    crystal_ball_area_scalar(p[0], p[2], p[3], p[4])
}

fn grad_cb_area(p: &[f64], g: &mut [f64]) {
    g[0] = crystal_ball_area_scalar(
        Dual::variable(p[0]),
        Dual::constant(p[2]),
        Dual::constant(p[3]),
        Dual::constant(p[4]),
    )
    .eps;
    g[1] = 0.0;
    g[2] = crystal_ball_area_scalar(
        Dual::constant(p[0]),
        Dual::variable(p[2]),
        Dual::constant(p[3]),
        Dual::constant(p[4]),
    )
    .eps;
    g[3] = crystal_ball_area_scalar(
        Dual::constant(p[0]),
        Dual::constant(p[2]),
        Dual::variable(p[3]),
        Dual::constant(p[4]),
    )
    .eps;
    g[4] = crystal_ball_area_scalar(
        Dual::constant(p[0]),
        Dual::constant(p[2]),
        Dual::constant(p[3]),
        Dual::variable(p[4]),
    )
    .eps;
}

const CRYSTAL_BALL_DERIVED: [DerivedSpec; 2] = [
    DerivedSpec {
        name: "fwhm",
        eval: eval_cb_fwhm,
        grad: grad_cb_fwhm,
    },
    DerivedSpec {
        name: "area",
        eval: eval_cb_area,
        grad: grad_cb_area,
    },
];

#[inline]
fn crystal_ball_kernel<S: Scalar>(x: f64, p: &[S; 5]) -> S {
    let amp = p[0];
    let center = p[1];
    let sigma = p[2];
    let alpha = p[3];
    let n = p[4];
    let z = (S::constant(x) - center) / sigma;
    if z.value() > -alpha.value() {
        amp * (S::constant(-0.5) * z * z).exp()
    } else {
        // Overflow-free log-ratio form valid for all n in (1, +inf):
        //   ((n/alpha) / (n/alpha - alpha - z))^n = exp(-n * ln_1p(-(alpha / n) * (alpha + z)))
        let t = -(alpha / n) * (alpha + z);
        amp * (S::constant(-0.5) * alpha * alpha - n * t.ln_1p()).exp()
    }
}

/// Crystal Ball line shape (Gaussian core joined smoothly with a $C^1$ power-law left tail).
///
/// Matches smoothly at $z = (x - \mu)/\sigma = -\alpha$:
/// $$f(x) = \begin{cases} A \exp(-z^2/2), & z > -\alpha, \\ A \left(\frac{n}{\alpha}\right)^n e^{-\alpha^2/2} \left(\frac{n}{\alpha} - \alpha - z\right)^{-n}, & z \le -\alpha. \end{cases}$$
#[derive(Debug, Clone)]
pub struct CrystalBall {
    prefix: String,
}

impl CrystalBall {
    /// Create a new [`CrystalBall`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the peak amplitude $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the Gaussian core center $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the Gaussian core width $\sigma > 0$.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for the tail transition threshold $\alpha > 0$ (in units of $\sigma$).
    pub fn alpha(&self) -> ParamId {
        self.param_id("alpha")
    }

    /// Parameter handle for the power-law tail exponent $n > 1$.
    pub fn n(&self) -> ParamId {
        self.param_id("n")
    }

    /// Derived quantity handle for the exact analytical full width at half maximum (FWHM).
    pub fn fwhm(&self) -> DerivedId {
        self.derived_id("fwhm")
    }

    /// Derived quantity handle for the exact integrated area across both Gaussian core and power-law tail.
    pub fn area(&self) -> DerivedId {
        self.derived_id("area")
    }
}

impl Component<f64> for CrystalBall {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "CrystalBall"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &CRYSTAL_BALL_SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &CRYSTAL_BALL_DERIVED
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 2 || x.len() != y.len() {
            return;
        }
        let (amp, center, width) = peak_guess_stats(x, y);
        drop(params.set(self.amplitude(), amp));
        drop(params.set(self.center(), center));
        drop(params.set(self.sigma(), width));
        drop(params.set(self.alpha(), 1.5));
        drop(params.set(self.n(), 3.0));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let (amp, center, sigma, alpha, n) = (p[0], p[1], p[2], p[3], p[4]);
        if !(amp.is_finite()
            && center.is_finite()
            && sigma.is_finite()
            && sigma != 0.0
            && alpha.is_finite()
            && n.is_finite()
            && n != 0.0)
        {
            let pf = [amp, center, sigma, alpha, n];
            for (&xi, oi) in x.iter().zip(out.iter_mut()) {
                *oi = crystal_ball_kernel(xi, &pf);
            }
            return;
        }
        let inv_sig = 1.0 / sigma;
        let neg_alpha = -alpha;
        let alpha_over_n = alpha / n;
        let half_alpha2 = -0.5 * alpha * alpha;
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let z = (xi - center) * inv_sig;
            *oi = if z > neg_alpha {
                amp * (-0.5 * z * z).exp()
            } else {
                let t = -alpha_over_n * (alpha + z);
                amp * (half_alpha2 - n * t.ln_1p()).exp()
            };
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        let m = x.len();
        let (amp, center, sigma, alpha, n) = (p[0], p[1], p[2], p[3], p[4]);
        if !(amp.is_finite()
            && center.is_finite()
            && sigma.is_finite()
            && sigma != 0.0
            && alpha.is_finite()
            && n.is_finite()
            && n != 0.0)
        {
            eval_jacobian_fixed::<5, _>(x, p, out_val, out_jac, crystal_ball_kernel);
            return true;
        }
        let inv_sig = 1.0 / sigma;
        let neg_alpha = -alpha;
        let alpha_over_n = alpha / n;
        let half_alpha2 = -0.5 * alpha * alpha;
        let (j_amp, rest) = out_jac.split_at_mut(m);
        let (j_cen, rest) = rest.split_at_mut(m);
        let (j_sig, rest) = rest.split_at_mut(m);
        let (j_alp, j_n) = rest.split_at_mut(m);
        for i in 0..m {
            let z = (x[i] - center) * inv_sig;
            if z > neg_alpha {
                let e = (-0.5 * z * z).exp();
                let val = amp * e;
                let vz = val * z * inv_sig;
                out_val[i] = val;
                j_amp[i] = e;
                j_cen[i] = vz;
                j_sig[i] = vz * z;
                j_alp[i] = 0.0;
                j_n[i] = 0.0;
            } else {
                let w = alpha + z;
                let t = -alpha_over_n * w;
                let ln1p_t = t.ln_1p();
                let e = (half_alpha2 - n * ln1p_t).exp();
                let val = amp * e;
                let inv_1pt = 1.0 / (1.0 + t);
                let dz_coeff = -val * alpha * inv_1pt * inv_sig;
                out_val[i] = val;
                j_amp[i] = e;
                j_cen[i] = dz_coeff;
                j_sig[i] = dz_coeff * z;
                j_alp[i] = val * ((alpha + w) * inv_1pt - alpha);
                j_n[i] = val * (t * inv_1pt - ln1p_t);
            }
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<5, _>(x, local_jets, out, crystal_ball_kernel);
        true
    }
}

impl_model_ops!(CrystalBall);

// ============================================================================
// 7. Hypermet (Phillips & Marlow 1976)
// ============================================================================

const HYPERMET_SPECS: [ParamSpec; 6] = [
    ParamSpec::new("area", 100.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-6),
    ParamSpec::new("tail_fraction", 0.15, ParamLinearity::Nonlinear)
        .with_min(0.0)
        .with_max(1.0),
    ParamSpec::new("tau", 1.0, ParamLinearity::Nonlinear).with_min(1e-6),
    ParamSpec::new("step_amplitude", 0.0, ParamLinearity::Linear).with_min(0.0),
];

#[inline]
fn hypermet_peak_unit_f64(u: f64, sigma: f64, tail_frac: f64, tau: f64) -> f64 {
    let inv_sqrt_2pi = 0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2;
    let z_g = u / sigma;
    let g_exp = (-0.5 * z_g * z_g).exp();
    let gauss = (inv_sqrt_2pi / sigma) * g_exp;
    if tail_frac <= 0.0 {
        return gauss;
    }
    let z_t = u / (SQRT_2 * sigma) + sigma / (SQRT_2 * tau);
    let tail = if z_t >= 0.0 {
        (0.5 / tau) * g_exp * crate::special::erfcx(z_t)
    } else {
        let arg = u / tau + (sigma * sigma) / (2.0 * tau * tau);
        (0.5 / tau) * arg.exp() * crate::special::erfc(z_t)
    };
    (1.0 - tail_frac) * gauss + tail_frac * tail
}

fn hypermet_fwhm_f64(sigma: f64, tail_frac: f64, tau: f64) -> f64 {
    let sig = sigma.max(1e-12);
    let tf = tail_frac.clamp(0.0, 1.0);
    let t = tau.max(1e-12);
    let gauss_fwhm = 2.0 * (2.0 * std::f64::consts::LN_2).sqrt() * sig;
    if tf <= 1e-12 {
        return gauss_fwhm;
    }

    // Locate the unimodal peak maximum u_max in [-2*sig - 6*tau, 0.0] via golden-section search.
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut a = -(2.0f64 * sig + 6.0 * t);
    let mut b = 0.0_f64;
    let mut c = phi * -(b - a) + b;
    let mut d = phi * (b - a) + a;
    let mut fc = hypermet_peak_unit_f64(c, sig, tf, t);
    let mut fd = hypermet_peak_unit_f64(d, sig, tf, t);
    for _ in 0..64 {
        if fc >= fd {
            b = d;
            d = c;
            fd = fc;
            c = phi * -(b - a) + b;
            fc = hypermet_peak_unit_f64(c, sig, tf, t);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = phi * (b - a) + a;
            fd = hypermet_peak_unit_f64(d, sig, tf, t);
        }
    }
    let u_max = 0.5 * (a + b);
    let h_max = hypermet_peak_unit_f64(u_max, sig, tf, t);
    if !h_max.is_finite() || h_max <= 0.0 {
        return gauss_fwhm;
    }
    let half = 0.5 * h_max;

    // Bracket and bisect left half-maximum crossing u_left < u_max.
    let mut lo_l = u_max - (2.0f64 * sig + 2.0 * t);
    let mut step_l = 2.0f64 * sig + 2.0 * t;
    for _ in 0..40 {
        if hypermet_peak_unit_f64(lo_l, sig, tf, t) <= half {
            break;
        }
        step_l *= 2.0;
        lo_l = u_max - step_l;
    }
    let mut hi_l = u_max;
    for _ in 0..64 {
        let mid = 0.5 * (lo_l + hi_l);
        if hypermet_peak_unit_f64(mid, sig, tf, t) <= half {
            lo_l = mid;
        } else {
            hi_l = mid;
        }
    }
    let u_left = 0.5 * (lo_l + hi_l);

    // Bracket and bisect right half-maximum crossing u_right > u_max.
    let mut lo_r = u_max;
    let mut hi_r = 2.0f64 * sig + u_max;
    let mut step_r = 2.0 * sig;
    for _ in 0..40 {
        if hypermet_peak_unit_f64(hi_r, sig, tf, t) <= half {
            break;
        }
        step_r *= 2.0;
        hi_r = u_max + step_r;
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo_r + hi_r);
        if hypermet_peak_unit_f64(mid, sig, tf, t) >= half {
            lo_r = mid;
        } else {
            hi_r = mid;
        }
    }
    let u_right = 0.5 * (lo_r + hi_r);
    (u_right - u_left).max(0.0)
}

fn eval_hypermet_gaussian_area(p: &[f64]) -> f64 {
    p[0] * (1.0 - p[3])
}

fn grad_hypermet_gaussian_area(p: &[f64], g: &mut [f64]) {
    g.fill(0.0);
    g[0] = 1.0 - p[3];
    g[3] = -p[0];
}

fn eval_hypermet_tail_area(p: &[f64]) -> f64 {
    p[0] * p[3]
}

fn grad_hypermet_tail_area(p: &[f64], g: &mut [f64]) {
    g.fill(0.0);
    g[0] = p[3];
    g[3] = p[0];
}

fn eval_hypermet_gaussian_fwhm(p: &[f64]) -> f64 {
    2.0 * (2.0 * std::f64::consts::LN_2).sqrt() * p[2]
}

fn grad_hypermet_gaussian_fwhm(_p: &[f64], g: &mut [f64]) {
    g.fill(0.0);
    g[2] = 2.0 * (2.0 * std::f64::consts::LN_2).sqrt();
}

fn eval_hypermet_fwhm(p: &[f64]) -> f64 {
    hypermet_fwhm_f64(p[2], p[3], p[4])
}

fn grad_hypermet_fwhm(p: &[f64], g: &mut [f64]) {
    g.fill(0.0);
    let sig = p[2].max(1e-12);
    let tf = p[3].clamp(0.0, 1.0);
    let tau = p[4].max(1e-12);

    let h_sig = (1e-5 * sig).max(1e-9);
    g[2] = (hypermet_fwhm_f64(sig + h_sig, tf, tau)
        - hypermet_fwhm_f64((sig - h_sig).max(1e-12), tf, tau))
        / (sig + h_sig - (sig - h_sig).max(1e-12));

    let h_tf = 1e-5_f64;
    let tf_hi = (tf + h_tf).min(1.0);
    let tf_lo = (tf - h_tf).max(0.0);
    if tf_hi > tf_lo {
        g[3] = (hypermet_fwhm_f64(sig, tf_hi, tau) - hypermet_fwhm_f64(sig, tf_lo, tau))
            / (tf_hi - tf_lo);
    }

    let h_tau = (1e-5 * tau).max(1e-9);
    g[4] = (hypermet_fwhm_f64(sig, tf, tau + h_tau)
        - hypermet_fwhm_f64(sig, tf, (tau - h_tau).max(1e-12)))
        / (tau + h_tau - (tau - h_tau).max(1e-12));
}

const HYPERMET_DERIVED: [DerivedSpec; 4] = [
    DerivedSpec {
        name: "gaussian_area",
        eval: eval_hypermet_gaussian_area,
        grad: grad_hypermet_gaussian_area,
    },
    DerivedSpec {
        name: "tail_area",
        eval: eval_hypermet_tail_area,
        grad: grad_hypermet_tail_area,
    },
    DerivedSpec {
        name: "gaussian_fwhm",
        eval: eval_hypermet_gaussian_fwhm,
        grad: grad_hypermet_gaussian_fwhm,
    },
    DerivedSpec {
        name: "fwhm",
        eval: eval_hypermet_fwhm,
        grad: grad_hypermet_fwhm,
    },
];

#[inline]
fn hypermet_kernel_generic<S: Scalar>(x: S, p: &[S; 6]) -> S {
    let area = p[0];
    let center = p[1];
    let sigma = p[2];
    let tail_frac = p[3];
    let tau = p[4];
    let step_amp = p[5];

    let d = x - center;
    let inv_sqrt_2pi = S::constant(0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2);
    let inv_s2_sig = S::constant(FRAC_1_SQRT_2) / sigma;
    let z_step = d * inv_s2_sig;
    let d_over_sig = d / sigma;
    let g_exp = (S::constant(-0.5) * d_over_sig * d_over_sig).exp();
    let gauss = (inv_sqrt_2pi / sigma) * g_exp;

    let z_tail = z_step + sigma / (S::constant(SQRT_2) * tau);
    let tail_pre = S::constant(0.5) / tau;
    let tail = if z_tail.value() >= 0.0 {
        tail_pre * g_exp * z_tail.erfcx()
    } else {
        let u = d / tau + (sigma * sigma) / (S::constant(2.0) * tau * tau);
        tail_pre * u.exp() * z_tail.erfc()
    };

    let peak = (S::constant(1.0) - tail_frac) * gauss + tail_frac * tail;
    let step = S::constant(0.5) * z_step.erfc();
    area * peak + step_amp * step
}

#[inline]
fn hypermet_kernel<S: Scalar>(x: f64, p: &[S; 6]) -> S {
    hypermet_kernel_generic(S::constant(x), p)
}

/// Phillips & Marlow (1976) `HYPERMET` semiconductor gamma- and X-ray photopeak profile.
///
/// Combines a unit-area prompt Gaussian core, an overflow-free `erfcx`-stabilized unit-area
/// incomplete-charge-collection exponential low-energy tail, and a low-energy small-angle
/// Compton / escape continuum step sharing the same `center` ($\mu$) and `sigma` ($\sigma$):
///
/// $$f(x) = A \left[(1 - f_{\text{tail}})\, G(x; \mu, \sigma) + f_{\text{tail}}\, T(x; \mu, \sigma, \tau)\right] + \frac{S_{\text{step}}}{2} \operatorname{erfc}\!\left(\frac{x - \mu}{\sqrt{2}\sigma}\right).$$
///
/// Here `area` ($A \ge 0$) is the **exact net photopeak count area** (Gaussian core plus
/// incomplete-charge tail, excluding the non-integrable Compton continuum step), and both
/// `area` and `step_amplitude` carry [`ParamLinearity::Linear`] so [`VarPro`](crate::solvers::VarPro)
/// projects both amplitudes analytically.
///
/// # References
/// - Phillips, G. W., & Marlow, K. W. (1976), *"Automatic analysis of gamma-ray spectra from
///   germanium detectors"*, *Nucl. Instrum. Methods* 137(3), 525–536
///   (<https://doi.org/10.1016/0029-554X(76)90472-9>).
#[derive(Debug, Clone)]
pub struct Hypermet {
    prefix: String,
}

impl Hypermet {
    /// Create a new [`Hypermet`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the total net photopeak area $A \ge 0$ (Gaussian + tail; linear parameter).
    pub fn area(&self) -> ParamId {
        self.param_id("area")
    }

    /// Parameter handle for the Gaussian photopeak center $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for the Gaussian core resolution width $\sigma > 0$.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for the incomplete-charge-collection tail fraction $f_{\text{tail}} \in [0, 1]$.
    pub fn tail_fraction(&self) -> ParamId {
        self.param_id("tail_fraction")
    }

    /// Parameter handle for the low-energy exponential tail decay constant $\tau > 0$.
    pub fn tau(&self) -> ParamId {
        self.param_id("tau")
    }

    /// Parameter handle for the low-energy Compton / escape step height $S_{\text{step}} \ge 0$ (linear parameter).
    pub fn step_amplitude(&self) -> ParamId {
        self.param_id("step_amplitude")
    }

    /// Derived quantity handle for the prompt Gaussian core area $A (1 - f_{\text{tail}})$.
    pub fn gaussian_area(&self) -> DerivedId {
        self.derived_id("gaussian_area")
    }

    /// Derived quantity handle for the incomplete-charge-collection tail area $A f_{\text{tail}}$.
    pub fn tail_area(&self) -> DerivedId {
        self.derived_id("tail_area")
    }

    /// Derived quantity handle for the Gaussian core resolution $\text{FWHM}_{\text{G}} = 2\sqrt{2\ln 2}\,\sigma$.
    pub fn gaussian_fwhm(&self) -> DerivedId {
        self.derived_id("gaussian_fwhm")
    }

    /// Derived quantity handle for the exact composite photopeak FWHM (core + tail, excluding Compton step).
    pub fn fwhm(&self) -> DerivedId {
        self.derived_id("fwhm")
    }
}

impl Component<f64> for Hypermet {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Hypermet"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &HYPERMET_SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &HYPERMET_DERIVED
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        let n = x.len();
        if n < 3 || n != y.len() {
            return;
        }
        let edge = (n / 10).clamp(1, 5);
        let y_left = y[..edge].iter().sum::<f64>() / (edge as f64);
        let y_right = y[(n - edge)..].iter().sum::<f64>() / (edge as f64);
        let step_est = (y_left - y_right).max(0.0);
        let base_min = y_left.min(y_right);

        let (max_idx, &max_y) = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((n / 2, &1.0));
        let center = x[max_idx];
        let peak_height = (0.5f64 * -step_est + max_y - base_min).max(1e-6);

        // Estimate Gaussian sigma from the high-energy (right) HWHM, which is uncontaminated
        // by both the low-energy incomplete-charge tail and the low-energy Compton step.
        let half_target = 0.5f64 * (max_y - y_right).max(1e-6) + y_right;
        let mut right_x = None;
        for i in max_idx..(n - 1) {
            if y[i] >= half_target && y[i + 1] <= half_target {
                let denom = (y[i] - y[i + 1]).abs().max(1e-15);
                let t = ((y[i] - half_target) / denom).clamp(0.0, 1.0);
                right_x = Some(t * (x[i + 1] - x[i]) + x[i]);
                break;
            }
        }
        let (_, _, fallback_w) = peak_guess_stats(x, y);
        let sigma_est = right_x
            .map(|rx| ((rx - center).abs() / (2.0 * std::f64::consts::LN_2).sqrt()).max(1e-4))
            .unwrap_or(fallback_w);

        // Trapezoidal net area above step continuum
        let mut area_trap = 0.0_f64;
        for i in 0..(n - 1) {
            let dx = (x[i + 1] - x[i]).abs();
            let xm = 0.5 * (x[i] + x[i + 1]);
            let step_bg = (0.5 * step_est) * crate::special::erfc((xm - center) / (SQRT_2 * sigma_est)) + y_right;
            let yn0 = (y[i] - step_bg).max(0.0);
            let yn1 = (y[i + 1] - step_bg).max(0.0);
            area_trap += (0.5 * dx) * (yn0 + yn1);
        }
        let area_est = if area_trap > 1e-6 {
            area_trap
        } else {
            peak_height * (2.0 * std::f64::consts::PI).sqrt() * sigma_est
        };

        drop(params.set(self.area(), area_est.max(1e-6)));
        drop(params.set(self.center(), center));
        drop(params.set(self.sigma(), sigma_est));
        drop(params.set(self.tail_fraction(), 0.15));
        drop(params.set(self.tau(), (1.5 * sigma_est).max(1e-4)));
        drop(params.set(self.step_amplitude(), step_est));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let (area, center, sigma, tail_frac, tau, step_amp) =
            (p[0], p[1], p[2], p[3], p[4], p[5]);
        if !(area.is_finite()
            && center.is_finite()
            && sigma.is_finite()
            && sigma > 0.0
            && tail_frac.is_finite()
            && tau.is_finite()
            && tau > 0.0
            && step_amp.is_finite())
        {
            let pf = [area, center, sigma, tail_frac, tau, step_amp];
            for (&xi, oi) in x.iter().zip(out.iter_mut()) {
                *oi = hypermet_kernel(xi, &pf);
            }
            return;
        }
        let inv_sig = 1.0 / sigma;
        let inv_tau = 1.0 / tau;
        let inv_s2_sig = FRAC_1_SQRT_2 * inv_sig;
        let inv_sqrt_2pi_sig = (0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2) * inv_sig;
        let sig_over_s2_tau = sigma * FRAC_1_SQRT_2 * inv_tau;
        let sig2_over_2tau2 = 0.5 * sigma * sigma * inv_tau * inv_tau;
        let tail_pre = 0.5 * inv_tau;
        let one_m_tf = 1.0 - tail_frac;
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let d = xi - center;
            let z_step = d * inv_s2_sig;
            let d_over_sig = d * inv_sig;
            let g_exp = (-0.5 * d_over_sig * d_over_sig).exp();
            let gauss = inv_sqrt_2pi_sig * g_exp;
            let z_tail = z_step + sig_over_s2_tau;
            let tail = if z_tail >= 0.0 {
                tail_pre * g_exp * crate::special::erfcx(z_tail)
            } else {
                let u = d * inv_tau + sig2_over_2tau2;
                tail_pre * u.exp() * crate::special::erfc(z_tail)
            };
            let peak = one_m_tf * gauss + tail_frac * tail;
            let step = 0.5 * crate::special::erfc(z_step);
            *oi = area * peak + step_amp * step;
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        let m = x.len();
        let (area, center, sigma, tail_frac, tau, step_amp) =
            (p[0], p[1], p[2], p[3], p[4], p[5]);
        if !(area.is_finite()
            && center.is_finite()
            && sigma.is_finite()
            && sigma > 0.0
            && tail_frac.is_finite()
            && tau.is_finite()
            && tau > 0.0
            && step_amp.is_finite())
        {
            eval_jacobian_fixed::<6, _>(x, p, out_val, out_jac, hypermet_kernel);
            return true;
        }
        let inv_sig = 1.0 / sigma;
        let inv_tau = 1.0 / tau;
        let inv_s2_sig = FRAC_1_SQRT_2 * inv_sig;
        let inv_sqrt_2pi_sig = (0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2) * inv_sig;
        let sig_over_tau = sigma * inv_tau;
        let sig_over_s2_tau = sig_over_tau * FRAC_1_SQRT_2;
        let sig2_over_tau2 = sig_over_tau * sig_over_tau;
        let sig2_over_2tau2 = 0.5 * sig2_over_tau2;
        let tail_pre = 0.5 * inv_tau;
        let one_m_tf = 1.0 - tail_frac;
        let a_gauss = area * one_m_tf;
        let a_tail = area * tail_frac;

        let (j_area, rest) = out_jac.split_at_mut(m);
        let (j_cen, rest) = rest.split_at_mut(m);
        let (j_sig, rest) = rest.split_at_mut(m);
        let (j_tf, rest) = rest.split_at_mut(m);
        let (j_tau, j_step) = rest.split_at_mut(m);

        for i in 0..m {
            let d = x[i] - center;
            let z_step = d * inv_s2_sig;
            let d_over_sig = d * inv_sig;
            let d2_sig2 = d_over_sig * d_over_sig;
            let g_exp = (-0.5 * d2_sig2).exp();
            let gauss = inv_sqrt_2pi_sig * g_exp;
            let d_gauss_d_mu = gauss * d_over_sig * inv_sig;
            let d_gauss_d_sig = gauss * (d2_sig2 - 1.0) * inv_sig;

            let step = 0.5 * crate::special::erfc(z_step);
            // d/dmu [0.5 * erfc((x - mu)/(sqrt(2)*sigma))] = G(x; mu, sigma)
            // d/dsigma [0.5 * erfc((x - mu)/(sqrt(2)*sigma))] = G(x; mu, sigma) * (x - mu)/sigma
            let d_step_d_mu = gauss;
            let d_step_d_sig = gauss * d_over_sig;

            let z_tail = z_step + sig_over_s2_tau;
            let (tail, d_tail_d_mu, d_tail_d_sig, d_tail_d_tau) = if z_tail >= 0.0 {
                let e_x = crate::special::erfcx(z_tail);
                let de_x = if z_tail > 20.0 {
                    crate::special::erfcx_deriv(z_tail)
                } else {
                    (2.0 * z_tail).mul_add(e_x, -FRAC_2_SQRT_PI)
                };
                let t_base = tail_pre * g_exp;
                let tail = t_base * e_x;
                let t_de = t_base * de_x;
                let d_mu = tail * (d_over_sig * inv_sig) - t_de * inv_s2_sig;
                let d_sig = tail * (d2_sig2 * inv_sig)
                    + t_de * (FRAC_1_SQRT_2 * inv_tau - z_step * inv_sig);
                let d_tau = -tail * inv_tau - t_de * (sig_over_s2_tau * inv_tau);
                (tail, d_mu, d_sig, d_tau)
            } else {
                let u = d * inv_tau + sig2_over_2tau2;
                let tail = tail_pre * u.exp() * crate::special::erfc(z_tail);
                let d_mu = (gauss - tail) * inv_tau;
                let d_sig = tail * (sig_over_tau * inv_tau)
                    + gauss * inv_tau * (d_over_sig - sig_over_tau);
                let d_tau = -tail * inv_tau * (1.0 + d * inv_tau + sig2_over_tau2)
                    + gauss * (sig2_over_tau2 * inv_tau);
                (tail, d_mu, d_sig, d_tau)
            };

            let peak = one_m_tf * gauss + tail_frac * tail;
            out_val[i] = area * peak + step_amp * step;
            j_area[i] = peak;
            j_cen[i] = a_gauss * d_gauss_d_mu + a_tail * d_tail_d_mu + step_amp * d_step_d_mu;
            j_sig[i] = a_gauss * d_gauss_d_sig + a_tail * d_tail_d_sig + step_amp * d_step_d_sig;
            j_tf[i] = area * (tail - gauss);
            j_tau[i] = a_tail * d_tail_d_tau;
            j_step[i] = step;
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<6, _>(x, local_jets, out, hypermet_kernel);
        true
    }

    fn eval_x_deriv_into(
        &self,
        x: &[f64],
        p: &[f64],
        out: &mut [f64],
        df_dx_out: &mut [f64],
    ) -> bool {
        let pd = [
            Dual::constant(p[0]),
            Dual::constant(p[1]),
            Dual::constant(p[2]),
            Dual::constant(p[3]),
            Dual::constant(p[4]),
            Dual::constant(p[5]),
        ];
        for ((&xi, oi), di) in x.iter().zip(out.iter_mut()).zip(df_dx_out.iter_mut()) {
            let r = hypermet_kernel_generic(Dual::variable(xi), &pd);
            *oi = r.re;
            *di = r.eps;
        }
        true
    }
}

impl_model_ops!(Hypermet);

// ---------------------------------------------------------------------------
// 8. BilateralHypermet (Phillips & Marlow 1976 + High-Energy Pile-Up Tail)
// ---------------------------------------------------------------------------

const BILATERAL_HYPERMET_SPECS: [ParamSpec; 8] = [
    ParamSpec::new("area", 1.0, ParamLinearity::Linear).with_min(0.0),
    ParamSpec::new("center", 0.0, ParamLinearity::Nonlinear),
    ParamSpec::new("sigma", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("tail_fraction", 0.1, ParamLinearity::Nonlinear)
        .with_min(0.0)
        .with_max(1.0),
    ParamSpec::new("tau", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("high_tail_fraction", 0.05, ParamLinearity::Nonlinear)
        .with_min(0.0)
        .with_max(1.0),
    ParamSpec::new("high_tau", 1.0, ParamLinearity::Nonlinear).with_min(1e-9),
    ParamSpec::new("step_amplitude", 0.0, ParamLinearity::Linear).with_min(0.0),
];

/// Evaluate one-sided unit-area EMG tail $T_-(d; \sigma, \tau)$ and its exact partial
/// derivatives `(tail, d_tail/d_mu, d_tail/d_sigma, d_tail/d_tau)` for $d = x - \mu$.
///
/// For the mirror high-energy pile-up tail $T_+(d; \sigma, \tau_+) = T_-(-d; \sigma, \tau_+)$,
/// call with `-d` and negate `d_tail/d_mu`.
#[inline]
fn emg_tail_and_derivs(
    d: f64,
    sigma: f64,
    inv_sig: f64,
    inv_s2_sig: f64,
    tau: f64,
    g_exp: f64,
    gauss: f64,
) -> (f64, f64, f64, f64) {
    let inv_tau = 1.0 / tau;
    let d_over_sig = d * inv_sig;
    let d2_sig2 = d_over_sig * d_over_sig;
    let z_step = d * inv_s2_sig;
    let sig_over_tau = sigma * inv_tau;
    let sig_over_s2_tau = sig_over_tau * FRAC_1_SQRT_2;
    let sig2_over_tau2 = sig_over_tau * sig_over_tau;
    let sig2_over_2tau2 = 0.5 * sig2_over_tau2;
    let tail_pre = 0.5 * inv_tau;

    let z_tail = z_step + sig_over_s2_tau;
    if z_tail >= 0.0 {
        let e_x = crate::special::erfcx(z_tail);
        let de_x = if z_tail > 20.0 {
            crate::special::erfcx_deriv(z_tail)
        } else {
            (2.0 * z_tail).mul_add(e_x, -FRAC_2_SQRT_PI)
        };
        let t_base = tail_pre * g_exp;
        let tail = t_base * e_x;
        let t_de = t_base * de_x;
        let d_mu = tail * (d_over_sig * inv_sig) - t_de * inv_s2_sig;
        let d_sig = tail * (d2_sig2 * inv_sig)
            + t_de * (FRAC_1_SQRT_2 * inv_tau - z_step * inv_sig);
        let d_tau = -tail * inv_tau - t_de * (sig_over_s2_tau * inv_tau);
        (tail, d_mu, d_sig, d_tau)
    } else {
        let u = d * inv_tau + sig2_over_2tau2;
        let tail = tail_pre * u.exp() * crate::special::erfc(z_tail);
        let d_mu = (gauss - tail) * inv_tau;
        let d_sig =
            tail * (sig_over_tau * inv_tau) + gauss * inv_tau * (d_over_sig - sig_over_tau);
        let d_tau = -tail * inv_tau * (1.0 + d * inv_tau + sig2_over_tau2)
            + gauss * (sig2_over_tau2 * inv_tau);
        (tail, d_mu, d_sig, d_tau)
    }
}

#[inline]
fn bilateral_hypermet_peak_unit_f64(
    u: f64,
    sigma: f64,
    fl: f64,
    tl: f64,
    fh: f64,
    th: f64,
) -> f64 {
    let inv_sig = 1.0 / sigma;
    let inv_s2_sig = FRAC_1_SQRT_2 * inv_sig;
    let inv_sqrt_2pi_sig = (0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2) * inv_sig;
    let d_over_sig = u * inv_sig;
    let g_exp = (-0.5 * d_over_sig * d_over_sig).exp();
    let gauss = inv_sqrt_2pi_sig * g_exp;

    let eval_one_tail = |d: f64, tau: f64| -> f64 {
        let inv_tau = 1.0 / tau;
        let z_tail = d * inv_s2_sig + sigma * FRAC_1_SQRT_2 * inv_tau;
        if z_tail >= 0.0 {
            (0.5 * inv_tau) * g_exp * crate::special::erfcx(z_tail)
        } else {
            let arg = d * inv_tau + 0.5 * sigma * sigma * inv_tau * inv_tau;
            (0.5 * inv_tau) * arg.exp() * crate::special::erfc(z_tail)
        }
    };
    let tail_l = if fl > 0.0 { eval_one_tail(u, tl) } else { 0.0 };
    let tail_h = if fh > 0.0 { eval_one_tail(-u, th) } else { 0.0 };
    (1.0 - fl - fh) * gauss + fl * tail_l + fh * tail_h
}

fn bilateral_hypermet_fwhm_f64(
    sigma: f64,
    tail_frac: f64,
    tau: f64,
    high_tail_frac: f64,
    high_tau: f64,
) -> f64 {
    let sig = sigma.max(1e-12);
    let fl = tail_frac.clamp(0.0, 1.0);
    let fh = high_tail_frac.clamp(0.0, (1.0 - fl).max(0.0));
    let tl = tau.max(1e-12);
    let th = high_tau.max(1e-12);
    let gauss_fwhm = 2.0 * (2.0 * std::f64::consts::LN_2).sqrt() * sig;
    if fl <= 1e-12 && fh <= 1e-12 {
        return gauss_fwhm;
    }

    // Locate the composite mode in [-(sig + 2*tl), +(sig + 2*th)] via golden-section search.
    let mut a = -(sig + 2.0 * tl).min(20.0 * sig);
    let mut b = (sig + 2.0 * th).min(20.0 * sig);
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = bilateral_hypermet_peak_unit_f64(c, sig, fl, tl, fh, th);
    let mut fd = bilateral_hypermet_peak_unit_f64(d, sig, fl, tl, fh, th);
    for _ in 0..64 {
        if fc < fd {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = bilateral_hypermet_peak_unit_f64(d, sig, fl, tl, fh, th);
        } else {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = bilateral_hypermet_peak_unit_f64(c, sig, fl, tl, fh, th);
        }
    }
    let u_max = 0.5 * (a + b);
    let h_max = bilateral_hypermet_peak_unit_f64(u_max, sig, fl, tl, fh, th);
    if !h_max.is_finite() || h_max <= 0.0 {
        return gauss_fwhm;
    }
    let half = 0.5 * h_max;

    let mut step_l = 2.0 * sig + 2.0 * tl;
    let mut lo_l = u_max - step_l;
    for _ in 0..40 {
        if bilateral_hypermet_peak_unit_f64(lo_l, sig, fl, tl, fh, th) <= half {
            break;
        }
        step_l *= 2.0;
        lo_l = u_max - step_l;
    }
    let mut hi_l = u_max;
    for _ in 0..64 {
        let mid = 0.5 * (lo_l + hi_l);
        if bilateral_hypermet_peak_unit_f64(mid, sig, fl, tl, fh, th) <= half {
            lo_l = mid;
        } else {
            hi_l = mid;
        }
    }
    let u_left = 0.5 * (lo_l + hi_l);

    let mut step_r = 2.0 * sig + 2.0 * th;
    let mut hi_r = u_max + step_r;
    for _ in 0..40 {
        if bilateral_hypermet_peak_unit_f64(hi_r, sig, fl, tl, fh, th) <= half {
            break;
        }
        step_r *= 2.0;
        hi_r = u_max + step_r;
    }
    let mut lo_r = u_max;
    for _ in 0..64 {
        let mid = 0.5 * (lo_r + hi_r);
        if bilateral_hypermet_peak_unit_f64(mid, sig, fl, tl, fh, th) >= half {
            lo_r = mid;
        } else {
            hi_r = mid;
        }
    }
    let u_right = 0.5 * (lo_r + hi_r);
    (u_right - u_left).max(0.0)
}

fn eval_bhm_gaussian_area(p: &[f64]) -> f64 {
    p[0] * (1.0 - p[3] - p[5])
}

fn grad_bhm_gaussian_area(p: &[f64], g: &mut [f64]) {
    g.fill(0.0);
    g[0] = 1.0 - p[3] - p[5];
    g[3] = -p[0];
    g[5] = -p[0];
}

fn eval_bhm_low_tail_area(p: &[f64]) -> f64 {
    p[0] * p[3]
}

fn grad_bhm_low_tail_area(p: &[f64], g: &mut [f64]) {
    g.fill(0.0);
    g[0] = p[3];
    g[3] = p[0];
}

fn eval_bhm_high_tail_area(p: &[f64]) -> f64 {
    p[0] * p[5]
}

fn grad_bhm_high_tail_area(p: &[f64], g: &mut [f64]) {
    g.fill(0.0);
    g[0] = p[5];
    g[5] = p[0];
}

fn eval_bhm_fwhm(p: &[f64]) -> f64 {
    bilateral_hypermet_fwhm_f64(p[2], p[3], p[4], p[5], p[6])
}

fn grad_bhm_fwhm(p: &[f64], g: &mut [f64]) {
    g.fill(0.0);
    let sig = p[2].max(1e-12);
    let fl = p[3].clamp(0.0, 1.0);
    let tl = p[4].max(1e-12);
    let fh = p[5].clamp(0.0, (1.0 - fl).max(0.0));
    let th = p[6].max(1e-12);

    let h_sig = (1e-5 * sig).max(1e-9);
    let sig_lo = (sig - h_sig).max(1e-12);
    g[2] = (bilateral_hypermet_fwhm_f64(sig + h_sig, fl, tl, fh, th)
        - bilateral_hypermet_fwhm_f64(sig_lo, fl, tl, fh, th))
        / (sig + h_sig - sig_lo);

    let h_f = 1e-5_f64;
    let fl_hi = (fl + h_f).min(1.0 - fh);
    let fl_lo = (fl - h_f).max(0.0);
    if fl_hi > fl_lo {
        g[3] = (bilateral_hypermet_fwhm_f64(sig, fl_hi, tl, fh, th)
            - bilateral_hypermet_fwhm_f64(sig, fl_lo, tl, fh, th))
            / (fl_hi - fl_lo);
    }

    let h_tl = (1e-5 * tl).max(1e-9);
    let tl_lo = (tl - h_tl).max(1e-12);
    g[4] = (bilateral_hypermet_fwhm_f64(sig, fl, tl + h_tl, fh, th)
        - bilateral_hypermet_fwhm_f64(sig, fl, tl_lo, fh, th))
        / (tl + h_tl - tl_lo);

    let fh_hi = (fh + h_f).min(1.0 - fl);
    let fh_lo = (fh - h_f).max(0.0);
    if fh_hi > fh_lo {
        g[5] = (bilateral_hypermet_fwhm_f64(sig, fl, tl, fh_hi, th)
            - bilateral_hypermet_fwhm_f64(sig, fl, tl, fh_lo, th))
            / (fh_hi - fh_lo);
    }

    let h_th = (1e-5 * th).max(1e-9);
    let th_lo = (th - h_th).max(1e-12);
    g[6] = (bilateral_hypermet_fwhm_f64(sig, fl, tl, fh, th + h_th)
        - bilateral_hypermet_fwhm_f64(sig, fl, tl, fh, th_lo))
        / (th + h_th - th_lo);
}

const BILATERAL_HYPERMET_DERIVED: [DerivedSpec; 5] = [
    DerivedSpec {
        name: "gaussian_area",
        eval: eval_bhm_gaussian_area,
        grad: grad_bhm_gaussian_area,
    },
    DerivedSpec {
        name: "low_tail_area",
        eval: eval_bhm_low_tail_area,
        grad: grad_bhm_low_tail_area,
    },
    DerivedSpec {
        name: "high_tail_area",
        eval: eval_bhm_high_tail_area,
        grad: grad_bhm_high_tail_area,
    },
    DerivedSpec {
        name: "gaussian_fwhm",
        eval: eval_hypermet_gaussian_fwhm,
        grad: grad_hypermet_gaussian_fwhm,
    },
    DerivedSpec {
        name: "fwhm",
        eval: eval_bhm_fwhm,
        grad: grad_bhm_fwhm,
    },
];

#[inline]
fn bilateral_hypermet_kernel_generic<S: Scalar>(x: S, p: &[S; 8]) -> S {
    let area = p[0];
    let center = p[1];
    let sigma = p[2];
    let fl = p[3];
    let tl = p[4];
    let fh = p[5];
    let th = p[6];
    let step_amp = p[7];

    let d = x - center;
    let inv_sqrt_2pi = S::constant(0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2);
    let inv_s2_sig = S::constant(FRAC_1_SQRT_2) / sigma;
    let z_step = d * inv_s2_sig;
    let d_over_sig = d / sigma;
    let g_exp = (S::constant(-0.5) * d_over_sig * d_over_sig).exp();
    let gauss = (inv_sqrt_2pi / sigma) * g_exp;

    let z_tl = z_step + sigma / (S::constant(SQRT_2) * tl);
    let tl_pre = S::constant(0.5) / tl;
    let tail_l = if z_tl.value() >= 0.0 {
        tl_pre * g_exp * z_tl.erfcx()
    } else {
        let u = d / tl + (sigma * sigma) / (S::constant(2.0) * tl * tl);
        tl_pre * u.exp() * z_tl.erfc()
    };

    let neg_d = S::constant(0.0) - d;
    let z_th = (S::constant(0.0) - z_step) + sigma / (S::constant(SQRT_2) * th);
    let th_pre = S::constant(0.5) / th;
    let tail_h = if z_th.value() >= 0.0 {
        th_pre * g_exp * z_th.erfcx()
    } else {
        let u = neg_d / th + (sigma * sigma) / (S::constant(2.0) * th * th);
        th_pre * u.exp() * z_th.erfc()
    };

    let peak = (S::constant(1.0) - fl - fh) * gauss + fl * tail_l + fh * tail_h;
    let step = S::constant(0.5) * z_step.erfc();
    area * peak + step_amp * step
}

#[inline]
fn bilateral_hypermet_kernel<S: Scalar>(x: f64, p: &[S; 8]) -> S {
    bilateral_hypermet_kernel_generic(S::constant(x), p)
}

/// Two-sided Phillips & Marlow (1976) `HYPERMET` photopeak profile with both a low-energy
/// incomplete-charge-collection exponential tail and a high-energy pulse pile-up exponential tail.
///
/// $$f(x) = A \left[(1 - f_- - f_+)\, G(x; \mu, \sigma) + f_-\, T_-(x; \mu, \sigma, \tau_-) + f_+\, T_+(x; \mu, \sigma, \tau_+)\right] + \frac{S_{\text{step}}}{2} \operatorname{erfc}\!\left(\frac{x - \mu}{\sqrt{2}\sigma}\right),$$
///
/// where $T_-(x; \mu, \sigma, \tau_-)$ and $T_+(x; \mu, \sigma, \tau_+) = T_-(2\mu - x; \mu, \sigma, \tau_+)$
/// are exact unit-area `erfcx`-stabilized exponentially modified Gaussians. `area` ($A \ge 0$) is
/// the exact total net photopeak count area, and both `area` and `step_amplitude` are
/// [`ParamLinearity::Linear`] for analytic [`VarPro`](crate::solvers::VarPro) projection.
///
/// Use [`BilateralHypermet`] instead of single-sided [`Hypermet`] on high-count-rate or
/// close-geometry semiconductor spectra exhibiting high-energy pulse pile-up or ballistic-deficit
/// asymmetry.
#[derive(Debug, Clone)]
pub struct BilateralHypermet {
    prefix: String,
}

impl BilateralHypermet {
    /// Create a new [`BilateralHypermet`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for total net photopeak area $A \ge 0$ (Gaussian + both tails; linear).
    pub fn area(&self) -> ParamId {
        self.param_id("area")
    }

    /// Parameter handle for Gaussian photopeak center $\mu$.
    pub fn center(&self) -> ParamId {
        self.param_id("center")
    }

    /// Parameter handle for Gaussian core resolution width $\sigma > 0$.
    pub fn sigma(&self) -> ParamId {
        self.param_id("sigma")
    }

    /// Parameter handle for low-energy incomplete-charge tail fraction $f_- \in [0, 1]$.
    pub fn tail_fraction(&self) -> ParamId {
        self.param_id("tail_fraction")
    }

    /// Parameter handle for low-energy exponential tail decay constant $\tau_- > 0$.
    pub fn tau(&self) -> ParamId {
        self.param_id("tau")
    }

    /// Parameter handle for high-energy pulse pile-up tail fraction $f_+ \in [0, 1]$.
    pub fn high_tail_fraction(&self) -> ParamId {
        self.param_id("high_tail_fraction")
    }

    /// Parameter handle for high-energy pile-up tail decay constant $\tau_+ > 0$.
    pub fn high_tau(&self) -> ParamId {
        self.param_id("high_tau")
    }

    /// Parameter handle for low-energy Compton / escape step height $S_{\text{step}} \ge 0$ (linear).
    pub fn step_amplitude(&self) -> ParamId {
        self.param_id("step_amplitude")
    }

    /// Derived quantity handle for the prompt Gaussian core area $A (1 - f_- - f_+)$.
    pub fn gaussian_area(&self) -> DerivedId {
        self.derived_id("gaussian_area")
    }

    /// Derived quantity handle for the low-energy tail area $A f_-$.
    pub fn low_tail_area(&self) -> DerivedId {
        self.derived_id("low_tail_area")
    }

    /// Derived quantity handle for the high-energy pile-up tail area $A f_+$.
    pub fn high_tail_area(&self) -> DerivedId {
        self.derived_id("high_tail_area")
    }

    /// Derived quantity handle for the Gaussian core resolution $\text{FWHM}_{\text{G}} = 2\sqrt{2\ln 2}\,\sigma$.
    pub fn gaussian_fwhm(&self) -> DerivedId {
        self.derived_id("gaussian_fwhm")
    }

    /// Derived quantity handle for the exact composite photopeak FWHM (excluding Compton step).
    pub fn fwhm(&self) -> DerivedId {
        self.derived_id("fwhm")
    }
}

impl Component<f64> for BilateralHypermet {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "BilateralHypermet"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &BILATERAL_HYPERMET_SPECS
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        &BILATERAL_HYPERMET_DERIVED
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        let hm = Hypermet::new(self.prefix.clone());
        hm.guess(x, y, params);
        let sigma_est = params.value(self.sigma()).unwrap_or(1.0).max(1e-4);
        drop(params.set(self.tail_fraction(), 0.08));
        drop(params.set(self.high_tail_fraction(), 0.05));
        drop(params.set(self.high_tau(), (1.5 * sigma_est).max(1e-4)));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let (area, center, sigma, fl, tl, fh, th, step_amp) =
            (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        if !(area.is_finite()
            && center.is_finite()
            && sigma.is_finite()
            && sigma > 0.0
            && fl.is_finite()
            && tl.is_finite()
            && tl > 0.0
            && fh.is_finite()
            && th.is_finite()
            && th > 0.0
            && step_amp.is_finite())
        {
            let pf = [area, center, sigma, fl, tl, fh, th, step_amp];
            for (&xi, oi) in x.iter().zip(out.iter_mut()) {
                *oi = bilateral_hypermet_kernel(xi, &pf);
            }
            return;
        }
        let inv_sig = 1.0 / sigma;
        let inv_s2_sig = FRAC_1_SQRT_2 * inv_sig;
        let inv_sqrt_2pi_sig = (0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2) * inv_sig;
        let inv_tl = 1.0 / tl;
        let inv_th = 1.0 / th;
        let sig_over_s2_tl = sigma * FRAC_1_SQRT_2 * inv_tl;
        let sig_over_s2_th = sigma * FRAC_1_SQRT_2 * inv_th;
        let sig2_over_2tl2 = 0.5 * sigma * sigma * inv_tl * inv_tl;
        let sig2_over_2th2 = 0.5 * sigma * sigma * inv_th * inv_th;
        let tl_pre = 0.5 * inv_tl;
        let th_pre = 0.5 * inv_th;
        let core_frac = 1.0 - fl - fh;

        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let d = xi - center;
            let z_step = d * inv_s2_sig;
            let d_over_sig = d * inv_sig;
            let g_exp = (-0.5 * d_over_sig * d_over_sig).exp();
            let gauss = inv_sqrt_2pi_sig * g_exp;

            let z_tl = z_step + sig_over_s2_tl;
            let tail_l = if z_tl >= 0.0 {
                tl_pre * g_exp * crate::special::erfcx(z_tl)
            } else {
                let u = d * inv_tl + sig2_over_2tl2;
                tl_pre * u.exp() * crate::special::erfc(z_tl)
            };

            let z_th = -z_step + sig_over_s2_th;
            let tail_h = if z_th >= 0.0 {
                th_pre * g_exp * crate::special::erfcx(z_th)
            } else {
                let u = -d * inv_th + sig2_over_2th2;
                th_pre * u.exp() * crate::special::erfc(z_th)
            };

            let peak = core_frac * gauss + fl * tail_l + fh * tail_h;
            let step = 0.5 * crate::special::erfc(z_step);
            *oi = area * peak + step_amp * step;
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        let m = x.len();
        let (area, center, sigma, fl, tl, fh, th, step_amp) =
            (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        if !(area.is_finite()
            && center.is_finite()
            && sigma.is_finite()
            && sigma > 0.0
            && fl.is_finite()
            && tl.is_finite()
            && tl > 0.0
            && fh.is_finite()
            && th.is_finite()
            && th > 0.0
            && step_amp.is_finite())
        {
            eval_jacobian_fixed::<8, _>(x, p, out_val, out_jac, bilateral_hypermet_kernel);
            return true;
        }

        let inv_sig = 1.0 / sigma;
        let inv_s2_sig = FRAC_1_SQRT_2 * inv_sig;
        let inv_sqrt_2pi_sig = (0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2) * inv_sig;
        let core_frac = 1.0 - fl - fh;
        let a_gauss = area * core_frac;
        let a_tl = area * fl;
        let a_th = area * fh;

        let (j_area, rest) = out_jac.split_at_mut(m);
        let (j_cen, rest) = rest.split_at_mut(m);
        let (j_sig, rest) = rest.split_at_mut(m);
        let (j_fl, rest) = rest.split_at_mut(m);
        let (j_tl, rest) = rest.split_at_mut(m);
        let (j_fh, rest) = rest.split_at_mut(m);
        let (j_th, j_step) = rest.split_at_mut(m);

        for i in 0..m {
            let d = x[i] - center;
            let z_step = d * inv_s2_sig;
            let d_over_sig = d * inv_sig;
            let d2_sig2 = d_over_sig * d_over_sig;
            let g_exp = (-0.5 * d2_sig2).exp();
            let gauss = inv_sqrt_2pi_sig * g_exp;
            let d_gauss_d_mu = gauss * d_over_sig * inv_sig;
            let d_gauss_d_sig = gauss * (d2_sig2 - 1.0) * inv_sig;

            let step = 0.5 * crate::special::erfc(z_step);
            let d_step_d_mu = gauss;
            let d_step_d_sig = gauss * d_over_sig;

            let (tail_l, d_tl_d_mu, d_tl_d_sig, d_tl_d_tau) =
                emg_tail_and_derivs(d, sigma, inv_sig, inv_s2_sig, tl, g_exp, gauss);
            let (tail_h, d_th_d_neg_mu, d_th_d_sig, d_th_d_tau) =
                emg_tail_and_derivs(-d, sigma, inv_sig, inv_s2_sig, th, g_exp, gauss);
            let d_th_d_mu = -d_th_d_neg_mu;

            let peak = core_frac * gauss + fl * tail_l + fh * tail_h;
            out_val[i] = area * peak + step_amp * step;
            j_area[i] = peak;
            j_cen[i] = a_gauss * d_gauss_d_mu
                + a_tl * d_tl_d_mu
                + a_th * d_th_d_mu
                + step_amp * d_step_d_mu;
            j_sig[i] = a_gauss * d_gauss_d_sig
                + a_tl * d_tl_d_sig
                + a_th * d_th_d_sig
                + step_amp * d_step_d_sig;
            j_fl[i] = area * (tail_l - gauss);
            j_tl[i] = a_tl * d_tl_d_tau;
            j_fh[i] = area * (tail_h - gauss);
            j_th[i] = a_th * d_th_d_tau;
            j_step[i] = step;
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<8, _>(x, local_jets, out, bilateral_hypermet_kernel);
        true
    }

    fn eval_x_deriv_into(
        &self,
        x: &[f64],
        p: &[f64],
        out: &mut [f64],
        df_dx_out: &mut [f64],
    ) -> bool {
        let pd = [
            Dual::constant(p[0]),
            Dual::constant(p[1]),
            Dual::constant(p[2]),
            Dual::constant(p[3]),
            Dual::constant(p[4]),
            Dual::constant(p[5]),
            Dual::constant(p[6]),
            Dual::constant(p[7]),
        ];
        for ((&xi, oi), di) in x.iter().zip(out.iter_mut()).zip(df_dx_out.iter_mut()) {
            let r = bilateral_hypermet_kernel_generic(Dual::variable(xi), &pd);
            *oi = r.re;
            *di = r.eps;
        }
        true
    }
}

impl_model_ops!(BilateralHypermet);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Linear;
    use crate::objective::Objective;
    use crate::solvers::{PoissonFisher, VarPro};

    #[test]
    fn bilateral_hypermet_area_jacobian_jet2_and_poisson_fit() {
        let bhm = BilateralHypermet::new("bhm_");
        let x: Vec<f64> = (-250..=250).map(|i| i as f64 * 0.2).collect();
        let p = [1000.0, 2.5, 1.3, 0.15, 2.2, 0.08, 3.1, 0.0];
        let mut vals = vec![0.0; x.len()];
        bhm.eval_into(&x, &p, &mut vals);
        // Trapezoidal integral over [-50, 50] must equal exact area = 1000.0
        let area_int: f64 = vals.windows(2).map(|w| 0.5 * (w[0] + w[1]) * 0.2).sum();
        assert!(
            (area_int - 1000.0).abs() < 1e-2,
            "BilateralHypermet area integral={area_int:.6} vs 1000.0"
        );

        // Verify analytic Jacobian matches Dual kernel to machine precision
        let x_test = [-8.0, -2.0, 0.5, 2.5, 4.0, 9.5, 25.0];
        let p_test = [120.0, 2.5, 1.15, 0.14, 1.8, 0.09, 2.7, 15.0];
        let mut out_a = vec![0.0; x_test.len()];
        let mut jac_a = vec![0.0; x_test.len() * 8];
        let mut out_d = vec![0.0; x_test.len()];
        let mut jac_d = vec![0.0; x_test.len() * 8];
        assert!(bhm.eval_and_jacobian_into(&x_test, &p_test, &mut out_a, &mut jac_a));
        eval_jacobian_fixed::<8, _>(&x_test, &p_test, &mut out_d, &mut jac_d, bilateral_hypermet_kernel);
        for i in 0..x_test.len() {
            assert!((out_a[i] - out_d[i]).abs() < 1e-11 * out_d[i].abs().max(1.0));
        }
        for k in 0..jac_a.len() {
            assert!(
                (jac_a[k] - jac_d[k]).abs() < 1e-9 * jac_d[k].abs().max(1.0),
                "jac mismatch at {k}: analytic={} vs dual={}",
                jac_a[k],
                jac_d[k]
            );
        }

        // Verify PoissonFisher + VarPro recover true pile-up parameters cleanly
        let x_fit: Vec<f64> = (0..60).map(|i| i as f64).collect();
        let bkg = Linear::new("bkg_");
        let model = bhm.clone() + bkg.clone();
        let mut truth = model.make_params().expect("params");
        truth.set(bhm.area(), 50_000.0).unwrap();
        truth.set(bhm.center(), 30.2).unwrap();
        truth.set(bhm.sigma(), 1.25).unwrap();
        truth.set(bhm.tail_fraction(), 0.12).unwrap();
        truth.set(bhm.tau(), 2.5).unwrap();
        truth.set(bhm.high_tail_fraction(), 0.07).unwrap();
        truth.set(bhm.high_tau(), 3.2).unwrap();
        truth.set(bhm.step_amplitude(), 40.0).unwrap();
        truth.set(bkg.intercept(), 120.0).unwrap();
        truth.set(bkg.slope(), -0.5).unwrap();
        let y_fit = model.eval(&truth, &x_fit).expect("eval");

        let mut init = model.make_params().expect("params");
        init.set(bhm.area(), 40_000.0).unwrap().bounds(0.0, f64::INFINITY).unwrap();
        init.set(bhm.center(), 29.8).unwrap().bounds(10.0, 50.0).unwrap();
        init.set(bhm.sigma(), 1.5).unwrap().bounds(0.3, 10.0).unwrap();
        init.set(bhm.tail_fraction(), 0.05).unwrap().bounds(0.0, 0.45).unwrap();
        init.set(bhm.tau(), 1.5).unwrap().bounds(0.4, 15.0).unwrap();
        init.set(bhm.high_tail_fraction(), 0.03).unwrap().bounds(0.0, 0.45).unwrap();
        init.set(bhm.high_tau(), 1.5).unwrap().bounds(0.4, 15.0).unwrap();
        init.set(bhm.step_amplitude(), 20.0).unwrap().bounds(0.0, f64::INFINITY).unwrap();
        init.set(bkg.intercept(), 100.0).unwrap();
        init.set(bkg.slope(), 0.0).unwrap();

        let rep = model
            .fit(&init, &x_fit, &y_fit)
            .objective(Objective::PoissonCash)
            .solver(PoissonFisher::default())
            .run()
            .expect("PoissonFisher fit");
        assert!(rep.converged());
        assert!((rep.value(bhm.area()).unwrap() - 50_000.0).abs() < 1.0);
        assert!((rep.value(bhm.high_tail_fraction()).unwrap() - 0.07).abs() < 1e-4);
        assert!((rep.value(bhm.high_tau()).unwrap() - 3.2).abs() < 1e-3);

        let vp = model
            .fit(&init, &x_fit, &y_fit)
            .solver(VarPro::default())
            .run()
            .expect("VarPro fit");
        assert!(vp.converged());
        assert!((vp.value(bhm.area()).unwrap() - 50_000.0).abs() < 1.0);
    }
}
