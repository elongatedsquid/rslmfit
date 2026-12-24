//! Target 09 (`ode_and_pde`): Layer 5 ODE and 1D/2D PDE integrator fuzzing.
//!
//! - Regime A tests unsorted, duplicate, negative-span, and empty time/space queries plus
//!   adversarial `OdeConfig`, `Pde1DConfig`, and `Pde2DConfig` parameters (non-positive tolerances,
//!   zero `max_steps`, out-of-range grid sizes, non-finite inputs) across single-channel and
//!   `ChannelPoint` ODEs as well as 1D/2D PDEs, asserting zero panics and bounded termination.
//! - Regime B verifies:
//!   1. `OdeMethod::Dopri5` vs `OdeMethod::StiffTrBdf2` trajectory agreement (`<= 1e-4`) on smooth
//!      2-state linear/oscillator IVPs, plus single-channel and `ChannelPoint` `Dual` / `Jet2`
//!      sensitivity agreement against central finite differences.
//!   2. `Pde1DComponent` (Rannacher Crank–Nicolson) and `Pde2DComponent` (Peaceman–Rachford ADI)
//!      `Dual` / `Jet2` sensitivities against central finite differences across `Dirichlet`,
//!      `Neumann`, `Robin`, and `Periodic` boundary conditions.
//!   3. Discrete mass conservation (`<= 1e-11`) under homogeneous zero-flux `Neumann(0.0)` with
//!      zero advection and zero reaction for both 1D and 2D PDEs.

use std::f64::consts::TAU;

use arbitrary::Unstructured;
use rslmfit::{
    ChannelPoint, Component, Dual, Jet2, OdeComponent, OdeConfig, OdeMethod, OdeSystem,
    ParamLinearity, ParamSpec, Pde1DComponent, Pde1DConfig, Pde1DSystem, Pde2DComponent,
    Pde2DConfig, Pde2DSystem, PdeBoundary, Scalar,
};

use crate::rng::{
    Regime, draw_adversarial_f64, draw_regime, draw_smooth_f64, draw_sorted_grid,
};

const MAX_ODE_TIMES: usize = 16;
const MAX_ODE_STEPS: usize = 200;

/// Coupled 2-state linear decay / exchange ODE system:
/// `y0' = -k1 * y0 + k2 * y1`, `y1' = k1 * y0 - (k2 + k3) * y1`,
/// with `y(t0) = [y0_init, y1_init]`.
#[derive(Debug, Clone, Copy)]
struct CoupledDecayOde {
    t0_val: f64,
}

impl OdeSystem<2> for CoupledDecayOde {
    fn t0(&self) -> f64 {
        self.t0_val
    }

    fn initial_state<S: Scalar>(&self, p: &[S]) -> [S; 2] {
        [p[3], p[4]]
    }

    fn rhs<S: Scalar>(&self, _t: S, y: &[S; 2], p: &[S]) -> [S; 2] {
        let dy0 = (-p[0]) * y[0] + p[1] * y[1];
        let dy1 = p[0] * y[0] - (p[1] + p[2]) * y[1];
        [dy0, dy1]
    }
}

/// Damped harmonic oscillator 2-state ODE:
/// `y0' = y1`, `y1' = -omega^2 * y0 - gamma * y1`, `y(t0) = [a0, v0]`.
#[derive(Debug, Clone, Copy)]
struct OscillatorOde {
    t0_val: f64,
}

impl OdeSystem<2> for OscillatorOde {
    fn t0(&self) -> f64 {
        self.t0_val
    }

    fn initial_state<S: Scalar>(&self, p: &[S]) -> [S; 2] {
        [p[2], p[3]]
    }

    fn rhs<S: Scalar>(&self, _t: S, y: &[S; 2], p: &[S]) -> [S; 2] {
        let omega = p[0];
        let gamma = p[1];
        [y[1], -(omega * omega) * y[0] - gamma * y[1]]
    }
}

#[derive(Debug, Clone, Copy)]
enum BcKind {
    Dirichlet,
    Neumann,
    Robin,
    Periodic,
}

impl BcKind {
    fn draw(u: &mut Unstructured<'_>) -> arbitrary::Result<Self> {
        Ok(match u.int_in_range(0_u8..=3)? {
            0 => Self::Dirichlet,
            1 => Self::Neumann,
            2 => Self::Robin,
            _ => Self::Periodic,
        })
    }

    const fn make_pair<S: Scalar>(self, g0: S, g1: S, alpha: S) -> (PdeBoundary<S>, PdeBoundary<S>) {
        match self {
            Self::Dirichlet => (PdeBoundary::Dirichlet(g0), PdeBoundary::Dirichlet(g1)),
            Self::Neumann => (PdeBoundary::Neumann(g0), PdeBoundary::Neumann(g1)),
            Self::Robin => (
                PdeBoundary::Robin { alpha, beta: g0 },
                PdeBoundary::Robin { alpha, beta: g1 },
            ),
            Self::Periodic => (PdeBoundary::Periodic, PdeBoundary::Periodic),
        }
    }
}

/// Parametrized 1D advection-diffusion-reaction PDE:
/// `params = [diff, adv, rxn, amp, bc_val]`.
#[derive(Debug, Clone, Copy)]
struct SmoothPde1D {
    x_dom: (f64, f64),
    t0_val: f64,
    bc_lo: BcKind,
    bc_hi: BcKind,
}

impl Pde1DSystem for SmoothPde1D {
    fn x_domain(&self) -> (f64, f64) {
        self.x_dom
    }

    fn t0(&self) -> f64 {
        self.t0_val
    }

    fn initial_condition<S: Scalar>(&self, x: f64, p: &[S]) -> S {
        let span = (self.x_dom.1 - self.x_dom.0).max(1e-6);
        let phase = TAU * (x - self.x_dom.0) / span;
        p[3] * S::constant(0.35_f64.mul_add(phase.cos(), 1.0))
    }

    fn diffusivity<S: Scalar>(&self, p: &[S]) -> S {
        p[0]
    }

    fn advection<S: Scalar>(&self, p: &[S]) -> S {
        p[1]
    }

    fn boundaries<S: Scalar>(&self, _t: S, p: &[S]) -> (PdeBoundary<S>, PdeBoundary<S>) {
        if matches!(self.bc_lo, BcKind::Periodic) && matches!(self.bc_hi, BcKind::Periodic) {
            return (PdeBoundary::Periodic, PdeBoundary::Periodic);
        }
        let alpha = S::constant(0.5);
        let lo = match self.bc_lo {
            BcKind::Dirichlet => PdeBoundary::Dirichlet(p[4]),
            BcKind::Neumann => PdeBoundary::Neumann(p[4]),
            BcKind::Robin => PdeBoundary::Robin { alpha, beta: p[4] },
            BcKind::Periodic => PdeBoundary::Periodic,
        };
        let hi = match self.bc_hi {
            BcKind::Dirichlet => PdeBoundary::Dirichlet(p[4]),
            BcKind::Neumann => PdeBoundary::Neumann(p[4]),
            BcKind::Robin => PdeBoundary::Robin { alpha, beta: p[4] },
            BcKind::Periodic => PdeBoundary::Periodic,
        };
        (lo, hi)
    }

    fn reaction<S: Scalar>(&self, _x: f64, _t: S, u: S, p: &[S]) -> S {
        p[2] * u
    }
}

/// Parametrized 2D anisotropic advection-diffusion-reaction PDE:
/// `params = [dx, dy, vx, vy, rxn, amp]`.
#[derive(Debug, Clone, Copy)]
struct SmoothPde2D {
    dom: ((f64, f64), (f64, f64)),
    t0_val: f64,
    bc_x: BcKind,
    bc_y: BcKind,
}

impl Pde2DSystem for SmoothPde2D {
    fn domain(&self) -> ((f64, f64), (f64, f64)) {
        self.dom
    }

    fn t0(&self) -> f64 {
        self.t0_val
    }

    fn initial_condition<S: Scalar>(&self, x: f64, y: f64, p: &[S]) -> S {
        let sx = (self.dom.0.1 - self.dom.0.0).max(1e-6);
        let sy = (self.dom.1.1 - self.dom.1.0).max(1e-6);
        let px = TAU * (x - self.dom.0.0) / sx;
        let py = TAU * (y - self.dom.1.0) / sy;
        let prof = 0.25_f64.mul_add(px.cos() * py.cos(), 1.0);
        p[5] * S::constant(prof)
    }

    fn diffusivity<S: Scalar>(&self, p: &[S]) -> (S, S) {
        (p[0], p[1])
    }

    fn advection<S: Scalar>(&self, p: &[S]) -> (S, S) {
        (p[2], p[3])
    }

    fn x_boundaries<S: Scalar>(
        &self,
        _y: f64,
        _t: S,
        _p: &[S],
    ) -> (PdeBoundary<S>, PdeBoundary<S>) {
        self.bc_x
            .make_pair(S::constant(0.0), S::constant(0.0), S::constant(0.5))
    }

    fn y_boundaries<S: Scalar>(
        &self,
        _x: f64,
        _t: S,
        _p: &[S],
    ) -> (PdeBoundary<S>, PdeBoundary<S>) {
        self.bc_y
            .make_pair(S::constant(0.0), S::constant(0.0), S::constant(0.5))
    }

    fn reaction<S: Scalar>(&self, _x: f64, _y: f64, _t: S, u: S, p: &[S]) -> S {
        p[4] * u
    }
}

fn decay_specs() -> Vec<ParamSpec> {
    vec![
        ParamSpec::new("k1", 0.5, ParamLinearity::Nonlinear),
        ParamSpec::new("k2", 0.2, ParamLinearity::Nonlinear),
        ParamSpec::new("k3", 0.3, ParamLinearity::Nonlinear),
        ParamSpec::new("y0", 1.0, ParamLinearity::Nonlinear),
        ParamSpec::new("y1", 0.2, ParamLinearity::Nonlinear),
    ]
}

fn osc_specs() -> Vec<ParamSpec> {
    vec![
        ParamSpec::new("omega", 1.5, ParamLinearity::Nonlinear),
        ParamSpec::new("gamma", 0.3, ParamLinearity::Nonlinear),
        ParamSpec::new("a0", 1.0, ParamLinearity::Nonlinear),
        ParamSpec::new("v0", 0.0, ParamLinearity::Nonlinear),
    ]
}

fn pde1d_specs() -> Vec<ParamSpec> {
    vec![
        ParamSpec::new("diff", 0.2, ParamLinearity::Nonlinear),
        ParamSpec::new("adv", 0.1, ParamLinearity::Nonlinear),
        ParamSpec::new("rxn", -0.1, ParamLinearity::Nonlinear),
        ParamSpec::new("amp", 1.0, ParamLinearity::Nonlinear),
        ParamSpec::new("bc", 0.0, ParamLinearity::Nonlinear),
    ]
}

fn pde2d_specs() -> Vec<ParamSpec> {
    vec![
        ParamSpec::new("dx", 0.15, ParamLinearity::Nonlinear),
        ParamSpec::new("dy", 0.2, ParamLinearity::Nonlinear),
        ParamSpec::new("vx", 0.05, ParamLinearity::Nonlinear),
        ParamSpec::new("vy", -0.05, ParamLinearity::Nonlinear),
        ParamSpec::new("rxn", 0.0, ParamLinearity::Nonlinear),
        ParamSpec::new("amp", 1.0, ParamLinearity::Nonlinear),
    ]
}

fn run_adversarial_ode(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let method = if u.arbitrary()? {
        OdeMethod::Dopri5
    } else {
        OdeMethod::StiffTrBdf2
    };
    let max_steps = u.int_in_range(0_usize..=25)?;
    let rtol = draw_adversarial_f64(u)?;
    let atol = draw_adversarial_f64(u)?;
    let initial_step = if u.arbitrary()? {
        Some(draw_adversarial_f64(u)?)
    } else {
        None
    };
    let t0 = if u.arbitrary()? {
        draw_adversarial_f64(u)?
    } else {
        0.0
    };
    let out_state = u.int_in_range(0_usize..=3)?;

    let cfg = OdeConfig {
        method,
        rtol,
        atol,
        max_steps,
        initial_step,
    };
    let comp = OdeComponent::new("ode_", "Decay2", decay_specs(), CoupledDecayOde { t0_val: t0 })
        .with_output_state(out_state)
        .with_config(cfg);

    let mut params = [0.0_f64; 5];
    for p in &mut params {
        *p = draw_adversarial_f64(u)?;
    }
    let n_times = u.int_in_range(0_usize..=12)?;
    let mut times = Vec::with_capacity(n_times);
    let mut ch_pts = Vec::with_capacity(n_times);
    for _ in 0..n_times {
        let t = draw_adversarial_f64(u)?;
        let ch = u.int_in_range(0_usize..=3)?;
        times.push(t);
        ch_pts.push(ChannelPoint::new(t, ch));
    }

    let mut out = vec![0.0_f64; n_times];
    let mut jac = vec![0.0_f64; n_times * params.len()];
    let mut jets_in = Vec::with_capacity(params.len());
    for &pv in &params {
        jets_in.push(Jet2::new(pv, draw_adversarial_f64(u)?, 0.0));
    }
    let mut jets_out = vec![Jet2::constant(0.0); n_times];

    <OdeComponent<2, CoupledDecayOde> as Component<f64>>::eval_into(&comp, &times, &params, &mut out);
    let _ = <OdeComponent<2, CoupledDecayOde> as Component<f64>>::eval_and_jacobian_into(
        &comp, &times, &params, &mut out, &mut jac,
    );
    let _ = <OdeComponent<2, CoupledDecayOde> as Component<f64>>::eval_jet2_into(
        &comp,
        &times,
        &jets_in,
        &mut jets_out,
    );

    <OdeComponent<2, CoupledDecayOde> as Component<ChannelPoint<f64>>>::eval_into(
        &comp, &ch_pts, &params, &mut out,
    );
    let _ = <OdeComponent<2, CoupledDecayOde> as Component<ChannelPoint<f64>>>::eval_and_jacobian_into(
        &comp, &ch_pts, &params, &mut out, &mut jac,
    );
    let _ = <OdeComponent<2, CoupledDecayOde> as Component<ChannelPoint<f64>>>::eval_jet2_into(
        &comp,
        &ch_pts,
        &jets_in,
        &mut jets_out,
    );
    Ok(())
}

fn run_adversarial_pde1d(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let x_dom = if u.arbitrary()? {
        (draw_adversarial_f64(u)?, draw_adversarial_f64(u)?)
    } else {
        (0.0, 1.0)
    };
    let t0_val = if u.arbitrary()? {
        draw_adversarial_f64(u)?
    } else {
        0.0
    };
    let bc_lo = BcKind::draw(u)?;
    let bc_hi = BcKind::draw(u)?;
    let cfg = Pde1DConfig {
        nx: u.int_in_range(0_usize..=16)?,
        dt_max: draw_adversarial_f64(u)?,
        max_steps: u.int_in_range(0_usize..=12)?,
        rannacher_steps: u.int_in_range(0_usize..=6)?,
    };
    let comp = Pde1DComponent::new(
        "p1_",
        "Adv1D",
        pde1d_specs(),
        SmoothPde1D {
            x_dom,
            t0_val,
            bc_lo,
            bc_hi,
        },
    )
    .with_config(cfg);

    let mut params = [0.0_f64; 5];
    for p in &mut params {
        *p = draw_adversarial_f64(u)?;
    }
    let n_q = u.int_in_range(0_usize..=10)?;
    let mut queries = Vec::with_capacity(n_q);
    for _ in 0..n_q {
        queries.push([draw_adversarial_f64(u)?, draw_adversarial_f64(u)?]);
    }
    let mut out = vec![0.0_f64; n_q];
    let mut jac = vec![0.0_f64; n_q * params.len()];
    let mut jets_in = Vec::with_capacity(params.len());
    for &pv in &params {
        jets_in.push(Jet2::new(pv, draw_adversarial_f64(u)?, 0.0));
    }
    let mut jets_out = vec![Jet2::constant(0.0); n_q];

    comp.eval_into(&queries, &params, &mut out);
    let _ = comp.eval_and_jacobian_into(&queries, &params, &mut out, &mut jac);
    let _ = comp.eval_jet2_into(&queries, &jets_in, &mut jets_out);
    let _ = comp.eval_grid(draw_adversarial_f64(u)?, &params);
    Ok(())
}

fn run_adversarial_pde2d(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let dom = if u.arbitrary()? {
        (
            (draw_adversarial_f64(u)?, draw_adversarial_f64(u)?),
            (draw_adversarial_f64(u)?, draw_adversarial_f64(u)?),
        )
    } else {
        ((0.0, 1.0), (0.0, 1.0))
    };
    let t0_val = if u.arbitrary()? {
        draw_adversarial_f64(u)?
    } else {
        0.0
    };
    let cfg = Pde2DConfig {
        nx: u.int_in_range(0_usize..=10)?,
        ny: u.int_in_range(0_usize..=10)?,
        dt_max: draw_adversarial_f64(u)?,
        max_steps: u.int_in_range(0_usize..=8)?,
    };
    let comp = Pde2DComponent::new(
        "p2_",
        "Adv2D",
        pde2d_specs(),
        SmoothPde2D {
            dom,
            t0_val,
            bc_x: BcKind::draw(u)?,
            bc_y: BcKind::draw(u)?,
        },
    )
    .with_config(cfg);

    let mut params = [0.0_f64; 6];
    for p in &mut params {
        *p = draw_adversarial_f64(u)?;
    }
    let n_q = u.int_in_range(0_usize..=8)?;
    let mut queries = Vec::with_capacity(n_q);
    for _ in 0..n_q {
        queries.push([
            draw_adversarial_f64(u)?,
            draw_adversarial_f64(u)?,
            draw_adversarial_f64(u)?,
        ]);
    }
    let mut out = vec![0.0_f64; n_q];
    let mut jac = vec![0.0_f64; n_q * params.len()];
    let mut jets_in = Vec::with_capacity(params.len());
    for &pv in &params {
        jets_in.push(Jet2::new(pv, draw_adversarial_f64(u)?, 0.0));
    }
    let mut jets_out = vec![Jet2::constant(0.0); n_q];

    comp.eval_into(&queries, &params, &mut out);
    let _ = comp.eval_and_jacobian_into(&queries, &params, &mut out, &mut jac);
    let _ = comp.eval_jet2_into(&queries, &jets_in, &mut jets_out);
    let _ = comp.eval_grid(draw_adversarial_f64(u)?, &params);
    Ok(())
}

/// Check `Component<X>` primal, `Dual` Jacobian, and `Jet2` directional derivatives against
/// central finite differences.
#[expect(
    clippy::too_many_arguments,
    reason = "shared derivative oracle takes component, points, parameters, direction, step size, 1st/2nd tolerances, and context label"
)]
fn verify_component_derivatives<X: Copy + Send + Sync + 'static, C: Component<X>>(
    comp: &C,
    x: &[X],
    params: &[f64],
    dir: &[f64],
    h_d2: f64,
    fd_1st_tol: (f64, f64),
    fd_2nd_tol: (f64, f64),
    ctx: &str,
) {
    let m = x.len();
    let k = params.len();
    let mut val = vec![0.0_f64; m];
    let mut val_j = vec![0.0_f64; m];
    let mut jac = vec![0.0_f64; m * k];

    comp.eval_into(x, params, &mut val);
    assert!(
        comp.eval_and_jacobian_into(x, params, &mut val_j, &mut jac),
        "{ctx}: expected analytic/autodiff Jacobian"
    );
    for i in 0..m {
        assert!(val[i].is_finite(), "{ctx}: non-finite val[{i}]={:?}", val[i]);
        let tol = 1e-12 * (1.0 + val[i].abs());
        assert!(
            (val[i] - val_j[i]).abs() <= tol,
            "{ctx}: eval_into vs eval_and_jacobian_into mismatch at {i}: {} vs {}",
            val[i],
            val_j[i]
        );
    }

    // 1st derivative vs 4-point central FD (evaluated on the full `x` slice so batch-dependent
    // time grids / adaptive schedules match `eval_and_jacobian_into(x, ...)`).
    for j in 0..k {
        let pj = params[j];
        let h = 1e-6 * (1.0 + pj.abs());
        let eval_at = |val_j: f64| -> Vec<f64> {
            let mut p_try = params.to_vec();
            p_try[j] = val_j;
            let mut y_try = vec![0.0_f64; m];
            comp.eval_into(x, &p_try, &mut y_try);
            y_try
        };
        let fp1 = eval_at(pj + h);
        let fm1 = eval_at(pj - h);
        let fp2 = eval_at(2.0_f64.mul_add(h, pj));
        let fm2 = eval_at((-2.0_f64).mul_add(h, pj));
        for i in 0..m {
            let ad = jac[j * m + i];
            assert!(ad.is_finite(), "{ctx}: non-finite jac[{i},{j}]={ad:?}");
            let stencil = [fp1[i], fm1[i], fp2[i], fm2[i]];
            if stencil.iter().all(|v| v.is_finite() && v.abs() <= 1e150) {
                let fd = 8.0_f64.mul_add(fp1[i] - fm1[i], fm2[i] - fp2[i]) / (12.0 * h);
                if fd.is_finite() && fd.abs() <= 1e150 {
                    let scale = ad.abs().max(fd.abs());
                    let tol = fd_1st_tol.1.mul_add(scale, fd_1st_tol.0);
                    let diff = (ad - fd).abs();
                    assert!(
                        diff <= tol,
                        "{ctx}: 1st deriv mismatch at pt={i}, param={j}: AD={ad:?} vs FD={fd:?} (diff={diff:?}, tol={tol:?})"
                    );
                }
            }
        }
    }

    // Jet2 directional (val, v, a) check
    let jets_in: Vec<Jet2> = params
        .iter()
        .zip(dir.iter())
        .map(|(&p, &d)| Jet2::new(p, d, 0.0))
        .collect();
    let mut jets_out = vec![Jet2::constant(0.0); m];
    assert!(
        comp.eval_jet2_into(x, &jets_in, &mut jets_out),
        "{ctx}: expected Jet2 support"
    );

    let p_plus: Vec<f64> = params
        .iter()
        .zip(dir.iter())
        .map(|(&p, &d)| h_d2.mul_add(d, p))
        .collect();
    let p_minus: Vec<f64> = params
        .iter()
        .zip(dir.iter())
        .map(|(&p, &d)| (-h_d2).mul_add(d, p))
        .collect();
    let mut out_p = vec![0.0_f64; m];
    let mut jac_p = vec![0.0_f64; m * k];
    let mut out_m = vec![0.0_f64; m];
    let mut jac_m = vec![0.0_f64; m * k];
    comp.eval_and_jacobian_into(x, &p_plus, &mut out_p, &mut jac_p);
    comp.eval_and_jacobian_into(x, &p_minus, &mut out_m, &mut jac_m);

    for i in 0..m {
        let jv = jets_out[i];
        assert!(
            jv.val.is_finite() && jv.d1.is_finite() && jv.d2.is_finite(),
            "{ctx}: non-finite Jet2 at {i}: {jv:?}"
        );
        let mut dir_deriv = 0.0_f64;
        let mut dir_p = 0.0_f64;
        let mut dir_m = 0.0_f64;
        for j in 0..k {
            dir_deriv = jac[j * m + i].mul_add(dir[j], dir_deriv);
            dir_p = jac_p[j * m + i].mul_add(dir[j], dir_p);
            dir_m = jac_m[j * m + i].mul_add(dir[j], dir_m);
        }
        let dual_ref = Dual::new(val[i], dir_deriv);
        let scale0 = 1.0 + dual_ref.re.abs().max(dual_ref.eps.abs());
        assert!(
            (jv.val - dual_ref.re).abs() <= 1e-11 * scale0,
            "{ctx}: Jet2.val mismatch at {i}: {} vs {}",
            jv.val,
            dual_ref.re
        );
        assert!(
            (jv.d1 - dual_ref.eps).abs() <= 1e-11 * scale0,
            "{ctx}: Jet2.d1 mismatch at {i}: {} vs {}",
            jv.d1,
            dual_ref.eps
        );
        if dir_p.is_finite() && dir_m.is_finite() {
            let fd_d2 = (dir_p - dir_m) / (2.0 * h_d2);
            if fd_d2.is_finite() && fd_d2.abs() < 1e100 {
                let scale2 = jv.d2.abs().max(fd_d2.abs());
                let tol2 = fd_2nd_tol.1.mul_add(scale2, fd_2nd_tol.0);
                assert!(
                    (jv.d2 - fd_d2).abs() <= tol2,
                    "{ctx}: Jet2.d2 mismatch at {i}: jet={:?} vs fd={:?} (tol={tol2:?})",
                    jv.d2,
                    fd_d2
                );
            }
        }
    }
}

/// Verify that `c_stiff` (`StiffTrBdf2`) matches `c_ref` (`Dopri5`) across `eval_into`,
/// `eval_and_jacobian_into`, and `eval_jet2_into` (avoiding 2nd-order adaptive step-flip noise
/// in finite differences while directly testing the TR-BDF2 IFT lift for `Dual` and `Jet2`).
fn verify_stiff_vs_dopri_jets<X: Copy + Send + Sync + 'static, C: Component<X>>(
    c_ref: &C,
    c_stiff: &C,
    x: &[X],
    params: &[f64],
    dir: &[f64],
    ctx: &str,
) {
    let m = x.len();
    let k = params.len();
    let mut y_ref = vec![0.0_f64; m];
    let mut j_ref = vec![0.0_f64; m * k];
    let mut y_stiff = vec![0.0_f64; m];
    let mut j_stiff = vec![0.0_f64; m * k];
    assert!(c_ref.eval_and_jacobian_into(x, params, &mut y_ref, &mut j_ref));
    assert!(c_stiff.eval_and_jacobian_into(x, params, &mut y_stiff, &mut j_stiff));

    let jets_in: Vec<Jet2> = params
        .iter()
        .zip(dir.iter())
        .map(|(&p, &d)| Jet2::new(p, d, 0.0))
        .collect();
    let mut jet_ref = vec![Jet2::constant(0.0); m];
    let mut jet_stiff = vec![Jet2::constant(0.0); m];
    assert!(c_ref.eval_jet2_into(x, &jets_in, &mut jet_ref));
    assert!(c_stiff.eval_jet2_into(x, &jets_in, &mut jet_stiff));

    for i in 0..m {
        let s0 = 1.0 + y_ref[i].abs().max(y_stiff[i].abs());
        assert!(
            y_stiff[i].is_finite() && (y_ref[i] - y_stiff[i]).abs() <= 1e-4 * s0,
            "{ctx}: val mismatch at {i}: ref={} vs stiff={}",
            y_ref[i],
            y_stiff[i]
        );
        for j in 0..k {
            let a = j_ref[j * m + i];
            let b = j_stiff[j * m + i];
            let sj = 1.0 + a.abs().max(b.abs());
            assert!(
                b.is_finite() && (a - b).abs() <= 1e-3 * sj,
                "{ctx}: jac[{i},{j}] mismatch: ref={a} vs stiff={b}"
            );
        }
        let jr = jet_ref[i];
        let js = jet_stiff[i];
        assert!(
            js.val.is_finite() && js.d1.is_finite() && js.d2.is_finite(),
            "{ctx}: non-finite stiff Jet2 at {i}: {js:?}"
        );
        // Self-consistency of stiff Jet2.(val, d1) with stiff Dual
        let mut dir_s = 0.0_f64;
        for j in 0..k {
            dir_s = j_stiff[j * m + i].mul_add(dir[j], dir_s);
        }
        let sc = 1.0 + y_stiff[i].abs().max(dir_s.abs());
        assert!(
            (js.val - y_stiff[i]).abs() <= 1e-11 * sc && (js.d1 - dir_s).abs() <= 1e-11 * sc,
            "{ctx}: stiff Jet2 vs Dual mismatch at {i}: {js:?} vs ({}, {dir_s})",
            y_stiff[i]
        );
        // Cross-integrator Jet2.d2 agreement (2nd-order TR-BDF2 amplifies O(h^2) error under 2nd derivs)
        let s2 = 1.0 + jr.d2.abs().max(js.d2.abs());
        assert!(
            (jr.d2 - js.d2).abs() <= 1e-2 * s2,
            "{ctx}: Jet2.d2 mismatch at {i}: dopri={} vs stiff={}",
            jr.d2,
            js.d2
        );
    }
}

fn run_smooth_ode(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let use_osc: bool = u.arbitrary()?;
    let n_times = u.int_in_range(2_usize..=MAX_ODE_TIMES.min(8))?;
    let times = draw_sorted_grid(u, n_times, 0.05, 1.0, 0.02)?;
    let out_state = u.int_in_range(0_usize..=1)?;

    let cfg_dopri = OdeConfig::default()
        .with_method(OdeMethod::Dopri5)
        .with_tolerances(1e-9, 1e-11)
        .with_max_steps(MAX_ODE_STEPS);
    let cfg_stiff = OdeConfig::stiff()
        .with_tolerances(1e-6, 1e-9)
        .with_max_steps(MAX_ODE_STEPS);

    let mut ch_pts = Vec::with_capacity(n_times);
    for (idx, &t) in times.iter().enumerate() {
        ch_pts.push(ChannelPoint::new(t, idx % 2));
    }

    if use_osc {
        let params = [
            draw_smooth_f64(u, 0.5, 2.0)?,
            draw_smooth_f64(u, 0.1, 1.0)?,
            draw_smooth_f64(u, -2.0, 2.0)?,
            draw_smooth_f64(u, -2.0, 2.0)?,
        ];
        let dir = [
            draw_smooth_f64(u, -0.5, 0.5)?,
            draw_smooth_f64(u, -0.5, 0.5)?,
            draw_smooth_f64(u, -0.5, 0.5)?,
            draw_smooth_f64(u, -0.5, 0.5)?,
        ];
        let sys = OscillatorOde { t0_val: 0.0 };
        let c_dopri = OdeComponent::new("osc_", "Osc", osc_specs(), sys)
            .with_output_state(out_state)
            .with_config(cfg_dopri);
        let c_stiff = OdeComponent::new("osc_", "Osc", osc_specs(), sys)
            .with_output_state(out_state)
            .with_config(cfg_stiff);

        let mut y_dopri = vec![0.0_f64; n_times];
        let mut y_stiff = vec![0.0_f64; n_times];
        <OdeComponent<2, OscillatorOde> as Component<f64>>::eval_into(
            &c_dopri,
            &times,
            &params,
            &mut y_dopri,
        );
        <OdeComponent<2, OscillatorOde> as Component<f64>>::eval_into(
            &c_stiff,
            &times,
            &params,
            &mut y_stiff,
        );
        for i in 0..n_times {
            let scale = 1.0 + y_dopri[i].abs().max(y_stiff[i].abs());
            assert!(
                y_dopri[i].is_finite()
                    && y_stiff[i].is_finite()
                    && (y_dopri[i] - y_stiff[i]).abs() <= 1e-4 * scale,
                "Oscillator Dopri5 vs StiffTrBdf2 mismatch at {i}: {} vs {}",
                y_dopri[i],
                y_stiff[i]
            );
        }

        let probe_times = &times[..n_times.min(3)];
        let probe_ch = &ch_pts[..n_times.min(3)];
        verify_component_derivatives(
            &c_dopri,
            probe_times,
            &params,
            &dir,
            1e-4,
            (1e-4, 1e-4),
            (1e-3, 1e-3),
            "Oscillator Dopri5 1D",
        );
        verify_stiff_vs_dopri_jets(
            &c_dopri,
            &c_stiff,
            probe_ch,
            &params,
            &dir,
            "Oscillator StiffTrBdf2 ChannelPoint",
        );
    } else {
        let params = [
            draw_smooth_f64(u, 0.2, 2.0)?,
            draw_smooth_f64(u, 0.1, 1.5)?,
            draw_smooth_f64(u, 0.1, 1.5)?,
            draw_smooth_f64(u, 0.2, 3.0)?,
            draw_smooth_f64(u, 0.2, 3.0)?,
        ];
        let dir = [
            draw_smooth_f64(u, -0.5, 0.5)?,
            draw_smooth_f64(u, -0.5, 0.5)?,
            draw_smooth_f64(u, -0.5, 0.5)?,
            draw_smooth_f64(u, -0.5, 0.5)?,
            draw_smooth_f64(u, -0.5, 0.5)?,
        ];
        let sys = CoupledDecayOde { t0_val: 0.0 };
        let c_dopri = OdeComponent::new("dec_", "Decay", decay_specs(), sys)
            .with_output_state(out_state)
            .with_config(cfg_dopri);
        let c_stiff = OdeComponent::new("dec_", "Decay", decay_specs(), sys)
            .with_output_state(out_state)
            .with_config(cfg_stiff);

        let mut y_dopri = vec![0.0_f64; n_times];
        let mut y_stiff = vec![0.0_f64; n_times];
        <OdeComponent<2, CoupledDecayOde> as Component<f64>>::eval_into(
            &c_dopri,
            &times,
            &params,
            &mut y_dopri,
        );
        <OdeComponent<2, CoupledDecayOde> as Component<f64>>::eval_into(
            &c_stiff,
            &times,
            &params,
            &mut y_stiff,
        );
        for i in 0..n_times {
            let scale = 1.0 + y_dopri[i].abs().max(y_stiff[i].abs());
            assert!(
                y_dopri[i].is_finite()
                    && y_stiff[i].is_finite()
                    && (y_dopri[i] - y_stiff[i]).abs() <= 1e-4 * scale,
                "Decay Dopri5 vs StiffTrBdf2 mismatch at {i}: {} vs {}",
                y_dopri[i],
                y_stiff[i]
            );
        }

        let probe_times = &times[..n_times.min(3)];
        let probe_ch = &ch_pts[..n_times.min(3)];
        verify_component_derivatives(
            &c_dopri,
            probe_ch,
            &params,
            &dir,
            1e-4,
            (1e-4, 1e-4),
            (1e-3, 1e-3),
            "Decay Dopri5 ChannelPoint",
        );
        verify_stiff_vs_dopri_jets(
            &c_dopri,
            &c_stiff,
            probe_times,
            &params,
            &dir,
            "Decay StiffTrBdf2 1D",
        );
    }
    Ok(())
}

fn trapz_1d(u: &[f64]) -> f64 {
    if u.len() < 2 {
        return u.iter().sum();
    }
    let interior: f64 = u[1..u.len() - 1].iter().sum();
    0.5_f64.mul_add(u[0] + u[u.len() - 1], interior)
}

fn trapz_2d(u: &[f64], ny: usize, nx: usize) -> f64 {
    let mut acc = 0.0_f64;
    for iy in 0..ny {
        let wy = if iy == 0 || iy + 1 == ny { 0.5 } else { 1.0 };
        let row = iy * nx;
        for ix in 0..nx {
            let wx = if ix == 0 || ix + 1 == nx { 0.5 } else { 1.0 };
            acc = (wx * wy).mul_add(u[row + ix], acc);
        }
    }
    acc
}

fn run_smooth_pde1d(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let nx = u.int_in_range(5_usize..=12)?;
    let nt = u.int_in_range(2_usize..=10)?;
    let t_end = draw_smooth_f64(u, 0.1, 0.6)?;
    let dt_max = t_end / (nt as f64);
    let bc = BcKind::draw(u)?;
    let rannacher_steps = u.int_in_range(0_usize..=2)?;

    let cfg = Pde1DConfig::new(nx, dt_max)
        .with_max_steps(16)
        .with_rannacher_steps(rannacher_steps);
    let comp = Pde1DComponent::new(
        "p1_",
        "Smooth1D",
        pde1d_specs(),
        SmoothPde1D {
            x_dom: (0.0, 1.0),
            t0_val: 0.0,
            bc_lo: bc,
            bc_hi: bc,
        },
    )
    .with_config(cfg);

    let params = [
        draw_smooth_f64(u, 0.05, 0.5)?,
        draw_smooth_f64(u, -0.3, 0.3)?,
        draw_smooth_f64(u, -0.3, 0.3)?,
        draw_smooth_f64(u, 0.5, 2.0)?,
        draw_smooth_f64(u, -0.3, 0.3)?,
    ];
    let dir = [
        draw_smooth_f64(u, -0.4, 0.4)?,
        draw_smooth_f64(u, -0.4, 0.4)?,
        draw_smooth_f64(u, -0.4, 0.4)?,
        draw_smooth_f64(u, -0.4, 0.4)?,
        draw_smooth_f64(u, -0.4, 0.4)?,
    ];

    let n_q = u.int_in_range(2_usize..=4)?;
    let mut queries = Vec::with_capacity(n_q);
    for _ in 0..n_q {
        queries.push([
            draw_smooth_f64(u, 0.08, 0.92)?,
            draw_smooth_f64(u, 0.05, t_end)?,
        ]);
    }

    verify_component_derivatives(
        &comp,
        &queries,
        &params,
        &dir,
        1e-5,
        (1e-6, 1e-5),
        (1e-4, 1e-4),
        "Pde1DComponent",
    );

    // Zero-flux homogeneous Neumann + zero advection + zero reaction discrete mass conservation
    let cons_comp = Pde1DComponent::new(
        "c1_",
        "Cons1D",
        pde1d_specs(),
        SmoothPde1D {
            x_dom: (0.0, 1.0),
            t0_val: 0.0,
            bc_lo: BcKind::Neumann,
            bc_hi: BcKind::Neumann,
        },
    )
    .with_config(cfg);
    let cons_params = [params[0], 0.0, 0.0, params[3], 0.0];
    let (_, u0) = cons_comp.eval_grid(0.0, &cons_params);
    let (_, ut) = cons_comp.eval_grid(t_end, &cons_params);
    assert_eq!(u0.len(), nx);
    assert_eq!(ut.len(), nx);
    let m0 = trapz_1d(&u0);
    let mt = trapz_1d(&ut);
    let tol = 1e-11 * (1.0 + m0.abs());
    assert!(
        m0.is_finite() && mt.is_finite() && (mt - m0).abs() <= tol,
        "1D Neumann mass conservation violated: m0={m0:?}, mt={mt:?}, diff={:?}",
        (mt - m0).abs()
    );
    Ok(())
}

fn run_smooth_pde2d(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let nx = u.int_in_range(4_usize..=8)?;
    let ny = u.int_in_range(4_usize..=8)?;
    let nt = u.int_in_range(2_usize..=6)?;
    let t_end = draw_smooth_f64(u, 0.1, 0.5)?;
    let dt_max = t_end / (nt as f64);
    let bc_x = BcKind::draw(u)?;
    let bc_y = BcKind::draw(u)?;

    let cfg = Pde2DConfig::new(nx, ny, dt_max).with_max_steps(10);
    let comp = Pde2DComponent::new(
        "p2_",
        "Smooth2D",
        pde2d_specs(),
        SmoothPde2D {
            dom: ((0.0, 1.0), (0.0, 1.0)),
            t0_val: 0.0,
            bc_x,
            bc_y,
        },
    )
    .with_config(cfg);

    let params = [
        draw_smooth_f64(u, 0.05, 0.4)?,
        draw_smooth_f64(u, 0.05, 0.4)?,
        draw_smooth_f64(u, -0.2, 0.2)?,
        draw_smooth_f64(u, -0.2, 0.2)?,
        draw_smooth_f64(u, -0.2, 0.2)?,
        draw_smooth_f64(u, 0.5, 2.0)?,
    ];
    let dir = [
        draw_smooth_f64(u, -0.4, 0.4)?,
        draw_smooth_f64(u, -0.4, 0.4)?,
        draw_smooth_f64(u, -0.4, 0.4)?,
        draw_smooth_f64(u, -0.4, 0.4)?,
        draw_smooth_f64(u, -0.4, 0.4)?,
        draw_smooth_f64(u, -0.4, 0.4)?,
    ];

    let n_q = u.int_in_range(1_usize..=3)?;
    let mut queries = Vec::with_capacity(n_q);
    for _ in 0..n_q {
        queries.push([
            draw_smooth_f64(u, 0.1, 0.9)?,
            draw_smooth_f64(u, 0.1, 0.9)?,
            draw_smooth_f64(u, 0.05, t_end)?,
        ]);
    }

    verify_component_derivatives(
        &comp,
        &queries,
        &params,
        &dir,
        1e-5,
        (1e-6, 1e-5),
        (1e-4, 1e-4),
        "Pde2DComponent",
    );

    // 2D zero-flux homogeneous Neumann + zero advection + zero reaction mass conservation
    let cons_comp = Pde2DComponent::new(
        "c2_",
        "Cons2D",
        pde2d_specs(),
        SmoothPde2D {
            dom: ((0.0, 1.0), (0.0, 1.0)),
            t0_val: 0.0,
            bc_x: BcKind::Neumann,
            bc_y: BcKind::Neumann,
        },
    )
    .with_config(cfg);
    let cons_params = [params[0], params[1], 0.0, 0.0, 0.0, params[5]];
    let (_, _, u0) = cons_comp.eval_grid(0.0, &cons_params);
    let (_, _, ut) = cons_comp.eval_grid(t_end, &cons_params);
    assert_eq!(u0.len(), nx * ny);
    assert_eq!(ut.len(), nx * ny);
    let m0 = trapz_2d(&u0, ny, nx);
    let mt = trapz_2d(&ut, ny, nx);
    let tol = 1e-11 * (1.0 + m0.abs());
    assert!(
        m0.is_finite() && mt.is_finite() && (mt - m0).abs() <= tol,
        "2D Neumann mass conservation violated: m0={m0:?}, mt={mt:?}, diff={:?}",
        (mt - m0).abs()
    );
    Ok(())
}

/// Target 09 (`ode_and_pde`) structured fuzzing entrypoint.
pub fn fuzz_ode_and_pde(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match draw_regime(u)? {
        Regime::Adversarial => match u.int_in_range(0_u8..=2)? {
            0 => run_adversarial_ode(u),
            1 => run_adversarial_pde1d(u),
            _ => run_adversarial_pde2d(u),
        },
        Regime::Smooth => match u.int_in_range(0_u8..=2)? {
            0 => run_smooth_ode(u),
            1 => run_smooth_pde1d(u),
            _ => run_smooth_pde2d(u),
        },
    }
}
