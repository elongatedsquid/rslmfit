//! Spectroscopy and astrophysics/HEP peak profile components:
//! - [`DoniachSunjic`] (asymmetric XPS core-level line shape)
//! - [`Fano`] (asymmetric Fano resonance)
//! - [`PearsonVII`] (Pearson Type VII peak interpolating Gaussian and Lorentzian)
//! - [`StudentsTPeak`] (heavy-tailed Student's $t$ peak)
//! - [`Moffat`] (astronomical PSF / spectroscopy peak)
//! - [`CrystalBall`] (Gaussian core with smooth $C^1$ power-law left tail)

use std::f64::consts::FRAC_PI_2;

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
        let pf = [p[0], p[1], p[2], p[3], p[4]];
        for (xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = crystal_ball_kernel(*xi, &pf);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_jac: &mut [f64],
    ) -> bool {
        eval_jacobian_fixed::<5, _>(x, p, out_val, out_jac, crystal_ball_kernel);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_jet2_fixed::<5, _>(x, local_jets, out, crystal_ball_kernel);
        true
    }
}

impl_model_ops!(CrystalBall);
