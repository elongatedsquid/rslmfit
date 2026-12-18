//! Periodic & oscillatory components: [`Sine`] and [`DampedSine`].

use std::f64::consts::TAU;

use crate::autodiff::{Jet2, Scalar};
use crate::component::{Component, ParamLinearity, ParamSpec};
use crate::impl_model_ops;
use crate::params::{ParamId, Parameters};

// ===========================================================================
// Sine: f(x) = amplitude * sin(frequency * x + phase)
// ===========================================================================

const SINE_SPECS: [ParamSpec; 3] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear),
    ParamSpec::new("frequency", 1.0, ParamLinearity::Nonlinear).with_min(0.0),
    ParamSpec::new("phase", 0.0, ParamLinearity::Nonlinear),
];

/// Sinusoidal component $f(x) = A \sin(\omega x + \phi)$.
#[derive(Debug, Clone)]
pub struct Sine {
    prefix: String,
}

impl Sine {
    /// Create a new [`Sine`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the amplitude $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the angular frequency $\omega \ge 0$ (rad per unit $x$).
    pub fn frequency(&self) -> ParamId {
        self.param_id("frequency")
    }

    /// Parameter handle for the phase shift $\phi$ (radians).
    pub fn phase(&self) -> ParamId {
        self.param_id("phase")
    }
}

fn count_strict_crossings(x: &[f64], y: &[f64], baseline: f64) -> (usize, f64) {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let span = (x[order[order.len() - 1]] - x[order[0]]).abs().max(1e-6);
    let mut crossings = 0_usize;
    let mut prev_sign: i8 = 0;
    for &i in &order {
        let d = y[i] - baseline;
        let s: i8 = if d > 0.0 {
            1
        } else if d < 0.0 {
            -1
        } else {
            0
        };
        if s != 0 {
            if prev_sign != 0 && s != prev_sign {
                crossings += 1;
            }
            prev_sign = s;
        }
    }
    (crossings, span)
}

impl Component<f64> for Sine {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Sine"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &SINE_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 4 || x.len() != y.len() {
            return;
        }
        let max_y = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_y = y.iter().copied().fold(f64::INFINITY, f64::min);
        let mean_y = y.iter().sum::<f64>() / (y.len() as f64);
        let amp = (0.5 * (max_y - min_y)).max(1e-6);

        // Estimate angular frequency from strict mean-crossing count (each half-cycle = pi rad)
        let (crossings, span) = count_strict_crossings(x, y, mean_y);
        let freq = if crossings >= 1 {
            (crossings as f64) * std::f64::consts::PI / span
        } else {
            TAU / span
        };

        drop(params.set(self.amplitude(), amp));
        drop(params.set(self.frequency(), freq));
        drop(params.set(self.phase(), 0.0));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let (a, w, phi) = (p[0], p[1], p[2]);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = a * w.mul_add(xi, phi).sin();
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
        let (a, w, phi) = (p[0], p[1], p[2]);
        let (col_a, rest) = jac_col_major.split_at_mut(m);
        let (col_w, col_phi) = rest.split_at_mut(m);
        for i in 0..m {
            let (s, c) = w.mul_add(x[i], phi).sin_cos();
            out[i] = a * s;
            col_a[i] = s;
            col_w[i] = a * x[i] * c;
            col_phi[i] = a * c;
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let (a, w, phi) = (local_jets[0], local_jets[1], local_jets[2]);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = a * (w * Jet2::constant(xi) + phi).sin();
        }
        true
    }
}

impl_model_ops!(Sine);

// ===========================================================================
// DampedSine: f(x) = amplitude * exp(-decay * x) * sin(frequency * x + phase)
// ===========================================================================

const DAMPED_SINE_SPECS: [ParamSpec; 4] = [
    ParamSpec::new("amplitude", 1.0, ParamLinearity::Linear),
    ParamSpec::new("decay", 0.1, ParamLinearity::Nonlinear).with_min(0.0),
    ParamSpec::new("frequency", 1.0, ParamLinearity::Nonlinear).with_min(0.0),
    ParamSpec::new("phase", 0.0, ParamLinearity::Nonlinear),
];

/// Exponentially damped sinusoid $f(x) = A e^{-k x} \sin(\omega x + \phi)$.
#[derive(Debug, Clone)]
pub struct DampedSine {
    prefix: String,
}

impl DampedSine {
    /// Create a new [`DampedSine`] component with the given parameter `prefix`.
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// Parameter handle for the initial amplitude $A$ (linear parameter).
    pub fn amplitude(&self) -> ParamId {
        self.param_id("amplitude")
    }

    /// Parameter handle for the exponential decay constant $k \ge 0$.
    pub fn decay(&self) -> ParamId {
        self.param_id("decay")
    }

    /// Parameter handle for the angular frequency $\omega \ge 0$.
    pub fn frequency(&self) -> ParamId {
        self.param_id("frequency")
    }

    /// Parameter handle for the phase shift $\phi$ (radians).
    pub fn phase(&self) -> ParamId {
        self.param_id("phase")
    }
}

impl Component<f64> for DampedSine {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "DampedSine"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &DAMPED_SINE_SPECS
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.len() < 4 || x.len() != y.len() {
            return;
        }
        let max_abs = y.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1e-6);
        let (crossings, span) = count_strict_crossings(x, y, 0.0);
        let freq = if crossings >= 1 {
            (crossings as f64) * std::f64::consts::PI / span
        } else {
            TAU / span
        };
        drop(params.set(self.amplitude(), max_abs));
        drop(params.set(self.decay(), 1.0 / span));
        drop(params.set(self.frequency(), freq));
        drop(params.set(self.phase(), 0.0));
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let (a, k, w, phi) = (p[0], p[1], p[2], p[3]);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = a * (-k * xi).exp() * w.mul_add(xi, phi).sin();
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
        let (a, k, w, phi) = (p[0], p[1], p[2], p[3]);
        let (col_a, r1) = jac_col_major.split_at_mut(m);
        let (col_k, r2) = r1.split_at_mut(m);
        let (col_w, col_phi) = r2.split_at_mut(m);
        for i in 0..m {
            let xi = x[i];
            let env = (-k * xi).exp();
            let (s, c) = w.mul_add(xi, phi).sin_cos();
            let f = a * env * s;
            out[i] = f;
            col_a[i] = env * s;
            col_k[i] = -xi * f;
            col_w[i] = a * env * xi * c;
            col_phi[i] = a * env * c;
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let (a, k, w, phi) = (local_jets[0], local_jets[1], local_jets[2], local_jets[3]);
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            let xj = Jet2::constant(xi);
            *oi = a * (-k * xj).exp() * (w * xj + phi).sin();
        }
        true
    }
}

impl_model_ops!(DampedSine);
