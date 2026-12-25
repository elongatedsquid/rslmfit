//! Spatial 1D and 2D Reaction–Diffusion–Advection Partial Differential Equation (`PDE`) components.
//!
//! Provides composable forward-differentiable spatial PDE solvers templated directly over
//! [`Scalar`] (`f64`, [`Dual`], and [`Jet2`]) so spatial diffusivities, advection velocities,
//! boundary fluxes, initial profiles, and nonlinear reaction kinetics can be fitted directly to
//! scattered space-time sensor measurements with any `rslmfit` optimizer, objective, prior, or
//! MCMC/NUTS sampler:
//!
//! - [`Pde1DComponent`] (`Component<[f64; 2]>` over `[x, t]`): solves
//!   $$\frac{\partial u}{\partial t} = D(\boldsymbol{\theta})\frac{\partial^2 u}{\partial x^2} - v(\boldsymbol{\theta})\frac{\partial u}{\partial x} + R(x, t, u; \boldsymbol{\theta})$$
//!   on $x \in [x_{\min}, x_{\max}]$, $t \ge t_0$ via $O(N_x)$ Rannacher (1984) damped
//!   Crank–Nicolson (1947) tridiagonal solves paired with a 2nd-order IMEX trapezoidal reaction
//!   predictor–corrector (Hundsdorfer & Verwer 2003), 4-point $O(\Delta x^4)$ cubic Lagrange
//!   spatial interpolation, and $C^1$ cubic Hermite temporal interpolation.
//! - [`Pde2DComponent`] (`Component<[f64; 3]>` over `[x, y, t]`): solves
//!   $$\frac{\partial u}{\partial t} = D_x(\boldsymbol{\theta})\frac{\partial^2 u}{\partial x^2} + D_y(\boldsymbol{\theta})\frac{\partial^2 u}{\partial y^2} - v_x(\boldsymbol{\theta})\frac{\partial u}{\partial x} - v_y(\boldsymbol{\theta})\frac{\partial u}{\partial y} + R(x, y, t, u; \boldsymbol{\theta})$$
//!   on $[x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]$, $t \ge t_0$ via $O(N_x N_y)$
//!   Peaceman & Rachford (1955) Alternating Direction Implicit (`ADI`) tridiagonal sweeps with
//!   Fairweather–Mitchell consistent Dirichlet intermediate boundary values, 2nd-order midpoint
//!   reaction extrapolation, 16-point bicubic Lagrange spatial interpolation, and $C^1$ cubic
//!   Hermite temporal interpolation.
//!
//! Both 1D and 2D solvers support [`PdeBoundary::Dirichlet`], [`PdeBoundary::Neumann`],
//! [`PdeBoundary::Robin`], and [`PdeBoundary::Periodic`] (cyclic Sherman–Morrison Thomas solver)
//! boundary conditions, as well as inline construction via [`pde_1d_component!`](crate::pde_1d_component)
//! and [`pde_2d_component!`](crate::pde_2d_component).
//!
//! # References
//! - Crank, J., & Nicolson, P. (1947), *"A practical method for numerical evaluation of solutions
//!   of partial differential equations of the heat-conduction type"*, *Math. Proc. Cambridge
//!   Philos. Soc.* 43(1), 50–67 (<https://doi.org/10.1017/S0305004100023197>).
//! - Peaceman, D. W., & Rachford, H. H., Jr. (1955), *"The numerical solution of parabolic and
//!   elliptic differential equations"*, *J. Soc. Ind. Appl. Math.* 3(1), 28–41
//!   (<https://doi.org/10.1137/0103003>).
//! - Fairweather, G., & Mitchell, A. R. (1967), *"A new computational procedure for A.D.I.
//!   methods"*, *SIAM J. Numer. Anal.* 4(2), 163–170 (<https://doi.org/10.1137/0704016>).
//! - Rannacher, R. (1984), *"Finite element solution of diffusion problems with irregular data"*,
//!   *Numer. Math.* 43(2), 309–327 (<https://doi.org/10.1007/BF01390130>).
//! - Hundsdorfer, W., & Verwer, J. G. (2003), *Numerical Solution of Time-Dependent
//!   Advection-Diffusion-Reaction Equations*, Springer Series in Computational Mathematics,
//!   Vol. 33 (<https://doi.org/10.1007/978-3-662-09017-6>).

use std::cell::RefCell;
use std::sync::Arc;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::autodiff::{Dual, Jet2, Scalar};
use crate::component::{Component, ParamSpec};
use crate::expr::Model;
use crate::params::ParamId;

/// Upper guard on total spatial finite-difference nodes (`nx` in 1D, `nx * ny` in 2D) so
/// deserialized untrusted configs cannot trigger multi-gigabyte OOM aborts or `nx * ny` overflow.
const MAX_PDE_GRID_NODES: usize = 1_048_576;

/// Spatial boundary condition at a domain endpoint ($x_{\min}$, $x_{\max}$, $y_{\min}$, or $y_{\max}$).
///
/// Fluxes use the **outward unit normal** $\mathbf{n}$ ($\partial u / \partial n = -\partial_x u$ at
/// $x_{\min}$ and $+\partial_x u$ at $x_{\max}$; $-\partial_y u$ at $y_{\min}$ and $+\partial_y u$
/// at $y_{\max}$).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum PdeBoundary<S: Scalar> {
    /// Prescribed boundary value $u = g(t; \boldsymbol{\theta})$.
    Dirichlet(S),
    /// Prescribed outward normal derivative $\frac{\partial u}{\partial n} = q(t; \boldsymbol{\theta})$
    /// (`Neumann(S::constant(0.0))` represents an insulated / zero-flux boundary).
    Neumann(S),
    /// Outward Robin / convective heat-transfer boundary $\frac{\partial u}{\partial n} + \alpha u = \beta$.
    Robin {
        /// Linear boundary transfer coefficient $\alpha$.
        alpha: S,
        /// Prescribed boundary source $\beta$.
        beta: S,
    },
    /// Periodic wrap-around boundary ($u(x_{\max}, t) = u(x_{\min}, t)$). Both opposite faces of
    /// the axis must be set to `Periodic`; the grid then places $N$ uniform periodic nodes with
    /// spacing $\Delta x = (x_{\max} - x_{\min}) / N$.
    Periodic,
}

/// Grid and time-stepping configuration for [`Pde1DComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Pde1DConfig {
    /// Number of spatial grid nodes $N_x \ge 3$ (default `65`).
    pub nx: usize,
    /// Maximum uniform time-step size $\Delta t_{\max} > 0$ (default `1e-2`).
    pub dt_max: f64,
    /// Maximum allowed time steps per forward pass (default `20_000`).
    pub max_steps: usize,
    /// Number of initial Rannacher (1984) backward-Euler half-step pairs used to damp high-frequency
    /// initial/boundary transients while preserving global $O(\Delta t^2)$ accuracy (default `2`).
    pub rannacher_steps: usize,
}

impl Default for Pde1DConfig {
    fn default() -> Self {
        Self {
            nx: 65,
            dt_max: 1e-2,
            max_steps: 20_000,
            rannacher_steps: 2,
        }
    }
}

impl Pde1DConfig {
    /// Construct a [`Pde1DConfig`] with `nx` spatial nodes and maximum step `dt_max`.
    #[must_use]
    pub const fn new(nx: usize, dt_max: f64) -> Self {
        Self {
            nx,
            dt_max,
            max_steps: 20_000,
            rannacher_steps: 2,
        }
    }

    /// Set the number of spatial grid nodes `nx >= 3`.
    #[must_use]
    pub const fn with_nx(mut self, nx: usize) -> Self {
        self.nx = nx;
        self
    }

    /// Set the maximum time-step size `dt_max > 0`.
    #[must_use]
    pub const fn with_dt_max(mut self, dt_max: f64) -> Self {
        self.dt_max = dt_max;
        self
    }

    /// Set the maximum allowed time steps per forward pass.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Set the number of initial Rannacher (1984) damped backward-Euler half-step pairs.
    #[must_use]
    pub const fn with_rannacher_steps(mut self, steps: usize) -> Self {
        self.rannacher_steps = steps;
        self
    }
}

/// User-defined 1D reaction–diffusion–advection PDE system
/// $\partial_t u = D \partial_{xx} u - v \partial_x u + R(x, t, u; \boldsymbol{\theta})$.
pub trait Pde1DSystem: Send + Sync + 'static {
    /// Spatial interval `(x_min, x_max)` with `x_min < x_max`.
    fn x_domain(&self) -> (f64, f64);

    /// Initial time $t_0$ at which [`initial_condition`](Self::initial_condition) is specified (default `0.0`).
    fn t0(&self) -> f64 {
        0.0
    }

    /// Initial spatial profile $u(x, t_0; \boldsymbol{\theta})$.
    fn initial_condition<S: Scalar>(&self, x: f64, params: &[S]) -> S;

    /// Diffusion coefficient $D(\boldsymbol{\theta}) \ge 0$.
    fn diffusivity<S: Scalar>(&self, params: &[S]) -> S;

    /// Advection velocity $v(\boldsymbol{\theta})$ (default `0.0`).
    fn advection<S: Scalar>(&self, _params: &[S]) -> S {
        S::constant(0.0)
    }

    /// Left ($x_{\min}$) and right ($x_{\max}$) boundary conditions at time $t$
    /// (default: zero-flux insulated [`PdeBoundary::Neumann`] on both ends).
    fn boundaries<S: Scalar>(&self, _t: S, _params: &[S]) -> (PdeBoundary<S>, PdeBoundary<S>) {
        (
            PdeBoundary::Neumann(S::constant(0.0)),
            PdeBoundary::Neumann(S::constant(0.0)),
        )
    }

    /// Pointwise nonlinear reaction / source term $R(x, t, u; \boldsymbol{\theta})$ (default `0.0`).
    fn reaction<S: Scalar>(&self, _x: f64, _t: S, _u: S, _params: &[S]) -> S {
        S::constant(0.0)
    }
}

/// Grid and time-stepping configuration for [`Pde2DComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Pde2DConfig {
    /// Number of $x$-axis grid nodes $N_x \ge 3$ (default `33`).
    pub nx: usize,
    /// Number of $y$-axis grid nodes $N_y \ge 3$ (default `33`).
    pub ny: usize,
    /// Maximum uniform Peaceman–Rachford ADI time-step size $\Delta t_{\max} > 0$ (default `1e-2`).
    pub dt_max: f64,
    /// Maximum allowed ADI time steps per forward pass (default `10_000`).
    pub max_steps: usize,
}

impl Default for Pde2DConfig {
    fn default() -> Self {
        Self {
            nx: 33,
            ny: 33,
            dt_max: 1e-2,
            max_steps: 10_000,
        }
    }
}

impl Pde2DConfig {
    /// Construct a [`Pde2DConfig`] with `(nx, ny)` spatial nodes and maximum step `dt_max`.
    #[must_use]
    pub const fn new(nx: usize, ny: usize, dt_max: f64) -> Self {
        Self {
            nx,
            ny,
            dt_max,
            max_steps: 10_000,
        }
    }

    /// Set the 2D spatial grid resolution `(nx, ny)` (`nx >= 3`, `ny >= 3`).
    #[must_use]
    pub const fn with_grid(mut self, nx: usize, ny: usize) -> Self {
        self.nx = nx;
        self.ny = ny;
        self
    }

    /// Set the maximum ADI time-step size `dt_max > 0`.
    #[must_use]
    pub const fn with_dt_max(mut self, dt_max: f64) -> Self {
        self.dt_max = dt_max;
        self
    }

    /// Set the maximum allowed ADI steps per forward pass.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }
}

/// User-defined 2D anisotropic reaction–diffusion–advection PDE system.
///
/// Models $\partial_t u = D_x \partial_{xx} u + D_y \partial_{yy} u - v_x \partial_x u - v_y \partial_y u + R(x, y, t, u; \boldsymbol{\theta})$.
pub trait Pde2DSystem: Send + Sync + 'static {
    /// Spatial rectangle `((x_min, x_max), (y_min, y_max))` with `x_min < x_max` and `y_min < y_max`.
    fn domain(&self) -> ((f64, f64), (f64, f64));

    /// Initial time $t_0$ at which [`initial_condition`](Self::initial_condition) is specified (default `0.0`).
    fn t0(&self) -> f64 {
        0.0
    }

    /// Initial 2D spatial profile $u(x, y, t_0; \boldsymbol{\theta})$.
    fn initial_condition<S: Scalar>(&self, x: f64, y: f64, params: &[S]) -> S;

    /// Anisotropic diffusion coefficients `(D_x, D_y)` with $D_x \ge 0, D_y \ge 0$.
    fn diffusivity<S: Scalar>(&self, params: &[S]) -> (S, S);

    /// Advection velocity components `(v_x, v_y)` (default `(0.0, 0.0)`).
    fn advection<S: Scalar>(&self, _params: &[S]) -> (S, S) {
        (S::constant(0.0), S::constant(0.0))
    }

    /// Left ($x_{\min}$) and right ($x_{\max}$) boundary conditions at coordinate `y` and time `t`
    /// (default: zero-flux insulated [`PdeBoundary::Neumann`] on both faces).
    fn x_boundaries<S: Scalar>(
        &self,
        _y: f64,
        _t: S,
        _params: &[S],
    ) -> (PdeBoundary<S>, PdeBoundary<S>) {
        (
            PdeBoundary::Neumann(S::constant(0.0)),
            PdeBoundary::Neumann(S::constant(0.0)),
        )
    }

    /// Bottom ($y_{\min}$) and top ($y_{\max}$) boundary conditions at coordinate `x` and time `t`
    /// (default: zero-flux insulated [`PdeBoundary::Neumann`] on both faces).
    fn y_boundaries<S: Scalar>(
        &self,
        _x: f64,
        _t: S,
        _params: &[S],
    ) -> (PdeBoundary<S>, PdeBoundary<S>) {
        (
            PdeBoundary::Neumann(S::constant(0.0)),
            PdeBoundary::Neumann(S::constant(0.0)),
        )
    }

    /// Pointwise nonlinear reaction / source term $R(x, y, t, u; \boldsymbol{\theta})$ (default `0.0`).
    fn reaction<S: Scalar>(&self, _x: f64, _y: f64, _t: S, _u: S, _params: &[S]) -> S {
        S::constant(0.0)
    }
}

// ============================================================================
// Scalar-generic 1D spatial discretization & Thomas / cyclic-Thomas solver
// ============================================================================

#[derive(Clone)]
struct TridiagFactor<S: Scalar> {
    lower: Vec<S>,
    inv_denom: Vec<S>,
    c_prime: Vec<S>,
    is_periodic: bool,
    gamma: S,
    corner_lower: S,
    u_sm: Vec<S>,
    q_sm: Vec<S>,
    rhs_source_lo: S,
    rhs_source_hi: S,
    dirichlet_lo: Option<S>,
    dirichlet_hi: Option<S>,
}

impl<S: Scalar> TridiagFactor<S> {
    fn new(n: usize) -> Self {
        let z = S::constant(0.0);
        Self {
            lower: vec![z; n],
            inv_denom: vec![z; n],
            c_prime: vec![z; n],
            is_periodic: false,
            gamma: z,
            corner_lower: z,
            u_sm: vec![z; n],
            q_sm: vec![z; n],
            rhs_source_lo: z,
            rhs_source_hi: z,
            dirichlet_lo: None,
            dirichlet_hi: None,
        }
    }

    fn resize(&mut self, n: usize) {
        let z = S::constant(0.0);
        self.lower.resize(n, z);
        self.inv_denom.resize(n, z);
        self.c_prime.resize(n, z);
        self.u_sm.resize(n, z);
        self.q_sm.resize(n, z);
    }

    /// Pre-factor `(I - tau * A)` and record boundary source shifts `tau * s` for step weight `tau > 0`.
    fn prepare(
        &mut self,
        n: usize,
        dx: f64,
        tau: f64,
        diff: S,
        adv: S,
        bcs: (PdeBoundary<S>, PdeBoundary<S>),
    ) {
        let (bc_lo, bc_hi) = bcs;
        let z = S::constant(0.0);
        let one = S::constant(1.0);
        let two = S::constant(2.0);
        let tau_s = S::constant(tau);
        let two_dx = S::constant(2.0 * dx);

        let alpha = diff * S::constant(1.0 / (dx * dx));
        let beta = adv * S::constant(0.5 / dx);
        let off_lo = -(tau_s * (alpha + beta)); // coefficient of u_{j-1}
        let diag_mid = (two * tau_s) * alpha + one; // 1 + 2 * tau * alpha
        let off_hi = -(tau_s * (alpha - beta)); // coefficient of u_{j+1}

        self.is_periodic =
            matches!(bc_lo, PdeBoundary::Periodic) && matches!(bc_hi, PdeBoundary::Periodic);
        self.rhs_source_lo = z;
        self.rhs_source_hi = z;
        self.dirichlet_lo = None;
        self.dirichlet_hi = None;

        if self.is_periodic {
            // Cyclic tridiagonal system with corners corner_lower = off_lo at (0, n-1)
            // and corner_upper = off_hi at (n-1, 0). Sherman-Morrison pivot gamma = -diag_mid.
            let gamma = -diag_mid;
            let corner_lower = off_lo;
            let corner_upper = off_hi;
            self.gamma = gamma;
            self.corner_lower = corner_lower;

            self.lower[0] = z;
            for lj in self.lower.iter_mut().take(n).skip(1) {
                *lj = off_lo;
            }
            let d0 = diag_mid - gamma; // = 2 * diag_mid >= 2
            let dn = diag_mid - (corner_upper * corner_lower) / gamma;

            self.inv_denom[0] = d0.recip();
            self.c_prime[0] = off_hi * self.inv_denom[0];
            for j in 1..n {
                let dj = if j + 1 == n { dn } else { diag_mid };
                let inv = (dj - self.lower[j] * self.c_prime[j - 1]).recip();
                self.inv_denom[j] = inv;
                self.c_prime[j] = if j + 1 == n { z } else { off_hi * inv };
            }

            // Solve M_tilde * q_sm = [gamma, 0, ..., 0, corner_upper]^T once per factor
            self.u_sm.fill(z);
            self.u_sm[0] = gamma;
            self.u_sm[n - 1] = corner_upper;
            tridiag_backsub(
                n,
                &self.lower,
                &self.inv_denom,
                &self.c_prime,
                &self.u_sm,
                &mut self.q_sm,
            );
            return;
        }

        // Standard (non-periodic) tridiagonal assembly
        let (d0, u0) = match bc_lo {
            PdeBoundary::Dirichlet(g) => {
                self.dirichlet_lo = Some(g);
                (one, z)
            }
            PdeBoundary::Neumann(q) => {
                self.rhs_source_lo = tau_s * two_dx * (alpha + beta) * q;
                (diag_mid, -(two * tau_s * alpha))
            }
            PdeBoundary::Robin {
                alpha: a_rob,
                beta: b_rob,
            } => {
                self.rhs_source_lo = tau_s * two_dx * (alpha + beta) * b_rob;
                let extra = tau_s * two_dx * (alpha + beta) * a_rob;
                (diag_mid + extra, -(two * tau_s * alpha))
            }
            PdeBoundary::Periodic => (diag_mid, off_hi),
        };

        let (ln, dn) = match bc_hi {
            PdeBoundary::Dirichlet(g) => {
                self.dirichlet_hi = Some(g);
                (z, one)
            }
            PdeBoundary::Neumann(q) => {
                self.rhs_source_hi = tau_s * two_dx * (alpha - beta) * q;
                (-(two * tau_s * alpha), diag_mid)
            }
            PdeBoundary::Robin {
                alpha: a_rob,
                beta: b_rob,
            } => {
                self.rhs_source_hi = tau_s * two_dx * (alpha - beta) * b_rob;
                let extra = tau_s * two_dx * (alpha - beta) * a_rob;
                (-(two * tau_s * alpha), diag_mid + extra)
            }
            PdeBoundary::Periodic => (off_lo, diag_mid),
        };

        self.lower[0] = z;
        for lj in self.lower.iter_mut().take(n - 1).skip(1) {
            *lj = off_lo;
        }
        self.lower[n - 1] = ln;

        self.inv_denom[0] = d0.recip();
        self.c_prime[0] = u0 * self.inv_denom[0];
        for j in 1..n {
            let dj = if j + 1 == n { dn } else { diag_mid };
            let uj = if j + 1 == n { z } else { off_hi };
            let inv = (dj - self.lower[j] * self.c_prime[j - 1]).recip();
            self.inv_denom[j] = inv;
            self.c_prime[j] = uj * inv;
        }
    }

    #[inline]
    fn solve_nonperiodic_raw(&self, n: usize, rhs: &[S], out: &mut [S]) {
        tridiag_backsub(
            n,
            &self.lower,
            &self.inv_denom,
            &self.c_prime,
            rhs,
            out,
        );
    }

    /// Solve `(I - tau * A) out = rhs + tau * s_bc` using the pre-factored multipliers.
    fn solve(&self, n: usize, rhs: &mut [S], out: &mut [S]) {
        if self.is_periodic {
            self.solve_nonperiodic_raw(n, rhs, out);
            let v_ratio = self.corner_lower / self.gamma;
            let num = out[0] + v_ratio * out[n - 1];
            let den = S::constant(1.0) + self.q_sm[0] + v_ratio * self.q_sm[n - 1];
            let scale = num / den;
            for (oj, &qj) in out.iter_mut().take(n).zip(self.q_sm.iter()) {
                *oj -= scale * qj;
            }
            return;
        }

        if let Some(g_lo) = self.dirichlet_lo {
            rhs[0] = g_lo;
        } else {
            rhs[0] += self.rhs_source_lo;
        }
        if let Some(g_hi) = self.dirichlet_hi {
            rhs[n - 1] = g_hi;
        } else {
            rhs[n - 1] += self.rhs_source_hi;
        }
        self.solve_nonperiodic_raw(n, rhs, out);
    }
}

#[inline]
fn tridiag_backsub<S: Scalar>(
    n: usize,
    lower: &[S],
    inv_denom: &[S],
    c_prime: &[S],
    rhs: &[S],
    out: &mut [S],
) {
    out[0] = rhs[0] * inv_denom[0];
    for j in 1..n {
        out[j] = (rhs[j] - lower[j] * out[j - 1]) * inv_denom[j];
    }
    for j in (0..n - 1).rev() {
        out[j] -= c_prime[j] * out[j + 1];
    }
}

/// Evaluate discrete 1D spatial operator `out = A * u + s_bc` on `u[0..n]`.
/// For `Dirichlet` endpoints, sets `out[endpoint] = 0` because Dirichlet boundary values are
/// enforced algebraically rather than evolved via $\partial_t u$.
fn eval_1d_op<S: Scalar>(
    u: &[S],
    dx: f64,
    diff: S,
    adv: S,
    bc_lo: PdeBoundary<S>,
    bc_hi: PdeBoundary<S>,
    out: &mut [S],
) {
    let n = u.len();
    let z = S::constant(0.0);
    let two = S::constant(2.0);
    let two_dx = S::constant(2.0 * dx);
    let alpha = diff * S::constant(1.0 / (dx * dx));
    let beta = adv * S::constant(0.5 / dx);
    let c_lo = alpha + beta;
    let c_mid = -(two * alpha);
    let c_hi = alpha - beta;

    if matches!(bc_lo, PdeBoundary::Periodic) && matches!(bc_hi, PdeBoundary::Periodic) {
        for j in 0..n {
            let jm = if j == 0 { n - 1 } else { j - 1 };
            let jp = if j + 1 == n { 0 } else { j + 1 };
            out[j] = c_lo * u[jm] + c_mid * u[j] + c_hi * u[jp];
        }
        return;
    }

    out[0] = match bc_lo {
        PdeBoundary::Dirichlet(_) => z,
        PdeBoundary::Neumann(q) => {
            (two * alpha) * (u[1] - u[0]) + two_dx * c_lo * q
        }
        PdeBoundary::Robin {
            alpha: a_rob,
            beta: b_rob,
        } => {
            let diag0 = -(two * alpha + two_dx * c_lo * a_rob);
            diag0 * u[0] + (two * alpha) * u[1] + two_dx * c_lo * b_rob
        }
        PdeBoundary::Periodic => z,
    };

    for j in 1..n - 1 {
        out[j] = c_lo * u[j - 1] + c_mid * u[j] + c_hi * u[j + 1];
    }

    out[n - 1] = match bc_hi {
        PdeBoundary::Dirichlet(_) => z,
        PdeBoundary::Neumann(q) => {
            (two * alpha) * (u[n - 2] - u[n - 1]) + two_dx * c_hi * q
        }
        PdeBoundary::Robin {
            alpha: a_rob,
            beta: b_rob,
        } => {
            let diagn = -(two * alpha + two_dx * c_hi * a_rob);
            (two * alpha) * u[n - 2] + diagn * u[n - 1] + two_dx * c_hi * b_rob
        }
        PdeBoundary::Periodic => z,
    };
}

/// Compute 4-point 1D cubic Lagrange (or 3-point quadratic when `n == 3`) stencil indices & weights.
#[inline]
fn lagrange_1d_stencil(
    coord: f64,
    c_min: f64,
    dc: f64,
    n: usize,
    periodic: bool,
) -> Option<([usize; 4], [f64; 4])> {
    if !coord.is_finite() {
        return None;
    }
    let span = if periodic {
        (n as f64) * dc
    } else {
        ((n - 1) as f64) * dc
    };
    let tol = 1e-9 * span.abs().max(1.0);
    let s = if periodic {
        (coord - c_min).rem_euclid(span) / dc
    } else {
        if coord < c_min - tol || coord > c_min + span + tol {
            return None;
        }
        ((coord - c_min).clamp(0.0, span)) / dc
    };

    if n == 3 && !periodic {
        // 3-point quadratic Lagrange on nodes {0, 1, 2}
        let w0 = 0.5 * (s - 1.0) * (s - 2.0);
        let w1 = -s * (s - 2.0);
        let w2 = 0.5 * s * (s - 1.0);
        return Some(([0, 1, 2, 2], [w0, w1, w2, 0.0]));
    }

    let (idx, xi) = if periodic {
        let i1 = (s.floor() as isize).rem_euclid(n as isize) as usize;
        let eta = s - s.floor();
        (
            [(i1 + n - 1) % n, i1, (i1 + 1) % n, (i1 + 2) % n],
            1.0 + eta,
        )
    } else {
        let i0 = (s.floor() as isize - 1).clamp(0, (n - 4) as isize) as usize;
        ([i0, i0 + 1, i0 + 2, i0 + 3], s - (i0 as f64))
    };

    let w0 = -(xi - 1.0) * (xi - 2.0) * (xi - 3.0) / 6.0;
    let w1 = 0.5 * xi * (xi - 2.0) * (xi - 3.0);
    let w2 = -0.5 * xi * (xi - 1.0) * (xi - 3.0);
    let w3 = xi * (xi - 1.0) * (xi - 2.0) / 6.0;
    Some((idx, [w0, w1, w2, w3]))
}

#[inline]
fn eval_hermite_time<S: Scalar>(theta: f64, h: f64, u0: S, du0: S, u1: S, du1: S) -> S {
    let t2 = theta * theta;
    let t3 = t2 * theta;
    let h00 = S::constant(2.0f64 * t3 + -(3.0 * t2) + 1.0);
    let h10 = S::constant(((-2.0f64) * t2 + t3 + theta) * h);
    let h01 = S::constant((-2.0f64) * t3 + 3.0 * t2);
    let h11 = S::constant((t3 - t2) * h);
    h00 * u0 + h10 * du0 + h01 * u1 + h11 * du1
}

// ============================================================================
// 1D Spatial PDE Solver & Component<[f64; 2]>
// ============================================================================

// ============================================================================
// Thread-local scratch pools for zero-allocation PDE evaluation
// ============================================================================

struct Pde1DScratch<S: Scalar> {
    x_grid: Vec<f64>,
    order: Vec<usize>,
    u_curr: Vec<S>,
    u_prev: Vec<S>,
    lu_n: Vec<S>,
    r_n: Vec<S>,
    du_prev: Vec<S>,
    du_curr: Vec<S>,
    rhs_base: Vec<S>,
    rhs_work: Vec<S>,
    u_pred: Vec<S>,
    lu_next: Vec<S>,
    r_next: Vec<S>,
    factor: TridiagFactor<S>,
}

impl<S: Scalar> Pde1DScratch<S> {
    fn new() -> Self {
        Self {
            x_grid: Vec::new(),
            order: Vec::new(),
            u_curr: Vec::new(),
            u_prev: Vec::new(),
            lu_n: Vec::new(),
            r_n: Vec::new(),
            du_prev: Vec::new(),
            du_curr: Vec::new(),
            rhs_base: Vec::new(),
            rhs_work: Vec::new(),
            u_pred: Vec::new(),
            lu_next: Vec::new(),
            r_next: Vec::new(),
            factor: TridiagFactor::new(0),
        }
    }
}

struct Pde2DScratch<S: Scalar> {
    x_grid: Vec<f64>,
    y_grid: Vec<f64>,
    order: Vec<usize>,
    u_curr: Vec<S>,
    u_prev: Vec<S>,
    u_star: Vec<S>,
    ly_u: Vec<S>,
    lx_u: Vec<S>,
    r_n: Vec<S>,
    du_prev: Vec<S>,
    du_curr: Vec<S>,
    col_buf: Vec<S>,
    col_op: Vec<S>,
    col_out: Vec<S>,
    row_rhs: Vec<S>,
    row_out: Vec<S>,
    g_lo_col: Vec<S>,
    g_hi_col: Vec<S>,
    ly_g_lo: Vec<S>,
    ly_g_hi: Vec<S>,
    xbc_np1_rows: Vec<(PdeBoundary<S>, PdeBoundary<S>)>,
    ybc_np1_cols: Vec<(PdeBoundary<S>, PdeBoundary<S>)>,
    factor_x: TridiagFactor<S>,
    factor_y: TridiagFactor<S>,
}

impl<S: Scalar> Pde2DScratch<S> {
    fn new() -> Self {
        Self {
            x_grid: Vec::new(),
            y_grid: Vec::new(),
            order: Vec::new(),
            u_curr: Vec::new(),
            u_prev: Vec::new(),
            u_star: Vec::new(),
            ly_u: Vec::new(),
            lx_u: Vec::new(),
            r_n: Vec::new(),
            du_prev: Vec::new(),
            du_curr: Vec::new(),
            col_buf: Vec::new(),
            col_op: Vec::new(),
            col_out: Vec::new(),
            row_rhs: Vec::new(),
            row_out: Vec::new(),
            g_lo_col: Vec::new(),
            g_hi_col: Vec::new(),
            ly_g_lo: Vec::new(),
            ly_g_hi: Vec::new(),
            xbc_np1_rows: Vec::new(),
            ybc_np1_cols: Vec::new(),
            factor_x: TridiagFactor::new(0),
            factor_y: TridiagFactor::new(0),
        }
    }
}

#[derive(Default)]
struct PdeDualIoScratch {
    dual_p: Vec<Dual>,
    dual_out: Vec<Dual>,
}

thread_local! {
    static PDE_DUAL_IO: RefCell<PdeDualIoScratch> = RefCell::new(PdeDualIoScratch::default());
    static PDE1D_F64: RefCell<Pde1DScratch<f64>> = RefCell::new(Pde1DScratch::new());
    static PDE1D_DUAL: RefCell<Pde1DScratch<Dual>> = RefCell::new(Pde1DScratch::new());
    static PDE1D_JET2: RefCell<Pde1DScratch<Jet2>> = RefCell::new(Pde1DScratch::new());
    static PDE2D_F64: RefCell<Pde2DScratch<f64>> = RefCell::new(Pde2DScratch::new());
    static PDE2D_DUAL: RefCell<Pde2DScratch<Dual>> = RefCell::new(Pde2DScratch::new());
    static PDE2D_JET2: RefCell<Pde2DScratch<Jet2>> = RefCell::new(Pde2DScratch::new());
}

fn with_pde_dual_io<R>(f: impl FnOnce(&mut PdeDualIoScratch) -> R) -> R {
    PDE_DUAL_IO.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = PdeDualIoScratch::default();
            f(&mut fallback)
        }
    })
}

trait PdeScratchScalar: Scalar {
    fn with_pde_1d_scratch<R>(f: impl FnOnce(&mut Pde1DScratch<Self>) -> R) -> R;
    fn with_pde_2d_scratch<R>(f: impl FnOnce(&mut Pde2DScratch<Self>) -> R) -> R;
}

impl PdeScratchScalar for f64 {
    fn with_pde_1d_scratch<R>(f: impl FnOnce(&mut Pde1DScratch<Self>) -> R) -> R {
        PDE1D_F64.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                f(&mut guard)
            } else {
                let mut fallback = Pde1DScratch::new();
                f(&mut fallback)
            }
        })
    }

    fn with_pde_2d_scratch<R>(f: impl FnOnce(&mut Pde2DScratch<Self>) -> R) -> R {
        PDE2D_F64.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                f(&mut guard)
            } else {
                let mut fallback = Pde2DScratch::new();
                f(&mut fallback)
            }
        })
    }
}

impl PdeScratchScalar for Dual {
    fn with_pde_1d_scratch<R>(f: impl FnOnce(&mut Pde1DScratch<Self>) -> R) -> R {
        PDE1D_DUAL.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                f(&mut guard)
            } else {
                let mut fallback = Pde1DScratch::new();
                f(&mut fallback)
            }
        })
    }

    fn with_pde_2d_scratch<R>(f: impl FnOnce(&mut Pde2DScratch<Self>) -> R) -> R {
        PDE2D_DUAL.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                f(&mut guard)
            } else {
                let mut fallback = Pde2DScratch::new();
                f(&mut fallback)
            }
        })
    }
}

impl PdeScratchScalar for Jet2 {
    fn with_pde_1d_scratch<R>(f: impl FnOnce(&mut Pde1DScratch<Self>) -> R) -> R {
        PDE1D_JET2.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                f(&mut guard)
            } else {
                let mut fallback = Pde1DScratch::new();
                f(&mut fallback)
            }
        })
    }

    fn with_pde_2d_scratch<R>(f: impl FnOnce(&mut Pde2DScratch<Self>) -> R) -> R {
        PDE2D_JET2.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                f(&mut guard)
            } else {
                let mut fallback = Pde2DScratch::new();
                f(&mut fallback)
            }
        })
    }
}

fn eval_pde_1d_scalar<S: PdeScratchScalar, Sys: Pde1DSystem>(
    sys: &Sys,
    params: &[S],
    queries: &[[f64; 2]],
    config: &Pde1DConfig,
    out: &mut [S],
) {
    S::with_pde_1d_scratch(|ws| {
        eval_pde_1d_scalar_with_scratch(sys, params, queries, config, out, ws);
    });
}

#[expect(clippy::too_many_lines, reason = "unified Rannacher + Crank-Nicolson time marching with sorted space-time interpolation")]
fn eval_pde_1d_scalar_with_scratch<S: Scalar, Sys: Pde1DSystem>(
    sys: &Sys,
    params: &[S],
    queries: &[[f64; 2]],
    config: &Pde1DConfig,
    out: &mut [S],
    ws: &mut Pde1DScratch<S>,
) {
    let m = queries.len();
    if m == 0 {
        return;
    }
    let nan = S::constant(f64::NAN);
    let (x_min, x_max) = sys.x_domain();
    let t0 = sys.t0();
    let nx = config.nx;
    if !(3..=MAX_PDE_GRID_NODES).contains(&nx)
        || !t0.is_finite()
        || !(x_min.is_finite() && x_max.is_finite() && x_max > x_min && (x_max - x_min).is_finite())
        || !(config.dt_max.is_finite() && config.dt_max > 0.0)
        || params.iter().any(|p| !p.value().is_finite())
    {
        out.fill(nan);
        return;
    }

    let diff = sys.diffusivity(params);
    let adv = sys.advection(params);
    if !diff.value().is_finite() || diff.value() < 0.0 || !adv.value().is_finite() {
        out.fill(nan);
        return;
    }

    let (bc0_lo, bc0_hi) = sys.boundaries(S::constant(t0), params);
    let periodic =
        matches!(bc0_lo, PdeBoundary::Periodic) && matches!(bc0_hi, PdeBoundary::Periodic);
    if matches!(bc0_lo, PdeBoundary::Periodic) != matches!(bc0_hi, PdeBoundary::Periodic) {
        out.fill(nan);
        return;
    }

    let dx = if periodic {
        (x_max - x_min) / (nx as f64)
    } else {
        (x_max - x_min) / ((nx - 1) as f64)
    };
    let Pde1DScratch {
        x_grid,
        order,
        u_curr,
        u_prev,
        lu_n,
        r_n,
        du_prev,
        du_curr,
        rhs_base,
        rhs_work,
        u_pred,
        lu_next,
        r_next,
        factor,
    } = ws;

    x_grid.clear();
    x_grid.extend((0..nx).map(|j| (j as f64) * dx + x_min));

    // Validate & sort valid queries by ascending time t
    let t_tol = 1e-12 * t0.abs().max(1.0);
    order.clear();
    if order.capacity() < m {
        order.reserve(m - order.capacity());
    }
    let mut t_max = t0;
    for (i, &[xq, tq]) in queries.iter().enumerate() {
        if !xq.is_finite()
            || !tq.is_finite()
            || tq < t0 - t_tol
            || lagrange_1d_stencil(xq, x_min, dx, nx, periodic).is_none()
        {
            out[i] = nan;
        } else {
            if tq > t_max {
                t_max = tq;
            }
            order.push(i);
        }
    }
    if order.is_empty() {
        return;
    }
    order.sort_by(|&a, &b| queries[a][1].total_cmp(&queries[b][1]));

    u_curr.clear();
    u_curr.extend(x_grid.iter().map(|&xj| sys.initial_condition(xj, params)));

    // Answer any queries sitting directly at t <= t0
    let mut q_cursor = 0_usize;
    while q_cursor < order.len() && queries[order[q_cursor]][1] <= t0 + t_tol {
        let qi = order[q_cursor];
        let Some((idx, w)) = lagrange_1d_stencil(queries[qi][0], x_min, dx, nx, periodic) else {
            out[qi] = nan;
            q_cursor += 1;
            continue;
        };
        out[qi] = S::constant(w[0]) * u_curr[idx[0]] + S::constant(w[1]) * u_curr[idx[1]] + S::constant(w[2]) * u_curr[idx[2]] + S::constant(w[3]) * u_curr[idx[3]];
        q_cursor += 1;
    }
    if q_cursor >= order.len() {
        return;
    }

    let span_t = t_max - t0;
    let raw_steps = (span_t / config.dt_max).ceil();
    if !raw_steps.is_finite() || raw_steps > (config.max_steps as f64) {
        for &qi in &order[q_cursor..] {
            out[qi] = nan;
        }
        return;
    }
    let n_steps = (raw_steps as usize).max(1);
    let dt_macro = span_t / (n_steps as f64);

    // Build step schedule: first min(rannacher_steps, n_steps) macro-steps are split into
    // two backward-Euler (omega = 1.0) half-steps of size 0.5 * dt_macro (Rannacher 1984),
    // followed by Crank-Nicolson (omega = 0.5) steps of size dt_macro.
    let n_ran = config.rannacher_steps.min(n_steps);
    let Some(total_substeps) = n_steps.checked_add(n_ran) else {
        for &qi in &order[q_cursor..] {
            out[qi] = nan;
        }
        return;
    };

    let z = S::constant(0.0);
    u_prev.resize(nx, z);
    lu_n.resize(nx, z);
    r_n.resize(nx, z);
    du_prev.resize(nx, z);
    du_curr.resize(nx, z);
    rhs_base.resize(nx, z);
    rhs_work.resize(nx, z);
    u_pred.resize(nx, z);
    lu_next.resize(nx, z);
    r_next.resize(nx, z);
    factor.resize(nx);

    let mut t_n = t0;
    let (mut bc_n_lo, mut bc_n_hi) = sys.boundaries(S::constant(t_n), params);
    eval_1d_op(u_curr, dx, diff, adv, bc_n_lo, bc_n_hi, lu_n);
    for j in 0..nx {
        r_n[j] = sys.reaction(x_grid[j], S::constant(t_n), u_curr[j], params);
        du_curr[j] = lu_n[j] + r_n[j];
    }

    let mut macro_done = 0_usize;
    let mut ran_half = 0_usize;
    for _sub in 0..total_substeps {
        let (h, omega) = if macro_done < n_ran {
            let step = (0.5 * dt_macro, 1.0_f64);
            ran_half += 1;
            if ran_half == 2 {
                ran_half = 0;
                macro_done += 1;
            }
            step
        } else {
            macro_done += 1;
            (dt_macro, 0.5_f64)
        };
        let t_np1 = if macro_done == n_steps && ran_half == 0 {
            t_max
        } else {
            t_n + h
        };
        let t_np1_s = S::constant(t_np1);
        let (bc_np1_lo, bc_np1_hi) = sys.boundaries(t_np1_s, params);

        u_prev.copy_from_slice(u_curr);
        du_prev.copy_from_slice(du_curr);

        let tau = omega * h;
        let expl_w = S::constant((1.0 - omega) * h);
        let h_s = S::constant(h);
        let omega_s = S::constant(omega);
        let one_m_omega_s = S::constant(1.0 - omega);

        factor.prepare(nx, dx, tau, diff, adv, (bc_np1_lo, bc_np1_hi));

        for j in 0..nx {
            rhs_base[j] = expl_w * lu_n[j] + u_prev[j];
            rhs_work[j] = h_s * r_n[j] + rhs_base[j];
        }
        factor.solve(nx, rhs_work, u_pred);

        for j in 0..nx {
            let r1 = sys.reaction(x_grid[j], t_np1_s, u_pred[j], params);
            let r_bar = omega_s * r1 + one_m_omega_s * r_n[j];
            rhs_work[j] = h_s * r_bar + rhs_base[j];
        }
        factor.solve(nx, rhs_work, u_curr);

        if u_curr.iter().any(|v| !v.value().is_finite()) {
            for &qi in &order[q_cursor..] {
                out[qi] = nan;
            }
            return;
        }

        eval_1d_op(u_curr, dx, diff, adv, bc_np1_lo, bc_np1_hi, lu_next);
        for j in 0..nx {
            r_next[j] = sys.reaction(x_grid[j], t_np1_s, u_curr[j], params);
            du_curr[j] = lu_next[j] + r_next[j];
        }
        // Keep Dirichlet boundary temporal slopes consistent with prescribed boundary evolution
        let inv_h = S::constant(1.0 / h);
        if matches!(bc_np1_lo, PdeBoundary::Dirichlet(_)) {
            let slope = (u_curr[0] - u_prev[0]) * inv_h;
            du_prev[0] = slope;
            du_curr[0] = slope;
        }
        if matches!(bc_np1_hi, PdeBoundary::Dirichlet(_)) {
            let slope = (u_curr[nx - 1] - u_prev[nx - 1]) * inv_h;
            du_prev[nx - 1] = slope;
            du_curr[nx - 1] = slope;
        }

        while q_cursor < order.len() && queries[order[q_cursor]][1] <= t_np1 + t_tol {
            let qi = order[q_cursor];
            let tq = queries[qi][1].clamp(t_n, t_np1);
            let theta = (tq - t_n) / h;
            let Some((idx, w)) = lagrange_1d_stencil(queries[qi][0], x_min, dx, nx, periodic)
            else {
                out[qi] = nan;
                q_cursor += 1;
                continue;
            };
            let mut acc = z;
            for k in 0..4 {
                if w[k] != 0.0 {
                    let g = idx[k];
                    let ug = eval_hermite_time(
                        theta,
                        h,
                        u_prev[g],
                        du_prev[g],
                        u_curr[g],
                        du_curr[g],
                    );
                    acc = S::constant(w[k]) * ug + acc;
                }
            }
            out[qi] = acc;
            q_cursor += 1;
        }
        if q_cursor >= order.len() {
            return;
        }

        t_n = t_np1;
        bc_n_lo = bc_np1_lo;
        bc_n_hi = bc_np1_hi;
        lu_n.copy_from_slice(lu_next);
        r_n.copy_from_slice(r_next);
    }
    let _ = (bc_n_lo, bc_n_hi);
}

/// Composable 1D reaction–diffusion–advection PDE component (`Component<[f64; 2]>` over `[x, t]`).
#[derive(Clone)]
pub struct Pde1DComponent<Sys> {
    prefix: String,
    kind: &'static str,
    specs: Vec<ParamSpec>,
    param_ids: Vec<ParamId>,
    system: Arc<Sys>,
    config: Pde1DConfig,
}

impl<Sys> std::fmt::Debug for Pde1DComponent<Sys> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pde1DComponent")
            .field("prefix", &self.prefix)
            .field("kind", &self.kind)
            .field("n_params", &self.specs.len())
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<Sys: Pde1DSystem> Pde1DComponent<Sys> {
    /// Wrap a [`Pde1DSystem`] with parameter specifications and default [`Pde1DConfig`].
    pub fn new(
        prefix: impl Into<String>,
        kind: &'static str,
        specs: Vec<ParamSpec>,
        system: Sys,
    ) -> Self {
        let prefix = prefix.into();
        let param_ids = specs
            .iter()
            .map(|s| ParamId::new(format!("{prefix}{}", s.name)))
            .collect();
        Self {
            prefix,
            kind,
            specs,
            param_ids,
            system: Arc::new(system),
            config: Pde1DConfig::default(),
        }
    }

    /// Override the [`Pde1DConfig`] spatial grid resolution and time-step controls.
    #[must_use]
    pub const fn with_config(mut self, config: Pde1DConfig) -> Self {
        self.config = config;
        self
    }

    /// Look up the [`ParamId`] for local parameter index `index` (`0..param_specs().len()`).
    #[must_use]
    pub fn param(&self, index: usize) -> ParamId {
        self.param_ids[index].clone()
    }

    /// Inspect the active [`Pde1DConfig`].
    #[must_use]
    pub const fn config(&self) -> &Pde1DConfig {
        &self.config
    }

    /// Access the underlying [`Pde1DSystem`].
    #[must_use]
    pub fn system(&self) -> &Sys {
        &self.system
    }

    /// Evaluate the full spatial profile `(x_grid, u_profile)` at `t_end`.
    #[must_use]
    pub fn eval_grid(&self, t_end: f64, local_params: &[f64]) -> (Vec<f64>, Vec<f64>) {
        if self.config.nx > MAX_PDE_GRID_NODES {
            return (Vec::new(), Vec::new());
        }
        let (x_min, x_max) = self.system.x_domain();
        let nx = self.config.nx.max(3);
        let (bc_lo, bc_hi) = self.system.boundaries(t_end, local_params);
        let periodic =
            matches!(bc_lo, PdeBoundary::Periodic) && matches!(bc_hi, PdeBoundary::Periodic);
        let dx = if periodic {
            (x_max - x_min) / (nx as f64)
        } else {
            (x_max - x_min) / ((nx - 1) as f64)
        };
        let x_grid: Vec<f64> = (0..nx).map(|j| (j as f64) * dx + x_min).collect();
        let queries: Vec<[f64; 2]> = x_grid.iter().map(|&xj| [xj, t_end]).collect();
        let mut u_out = vec![0.0_f64; nx];
        eval_pde_1d_scalar(&*self.system, local_params, &queries, &self.config, &mut u_out);
        (x_grid, u_out)
    }

    /// Convert into a composable `Model<[f64; 2]>` over `[x, t]`.
    #[must_use]
    pub fn into_model(self) -> Model<[f64; 2]> {
        Model::leaf(self)
    }
}

impl<Sys: Pde1DSystem> From<Pde1DComponent<Sys>> for Model<[f64; 2]> {
    fn from(comp: Pde1DComponent<Sys>) -> Self {
        Self::leaf(comp)
    }
}

impl<Sys: Pde1DSystem> Component<[f64; 2]> for Pde1DComponent<Sys> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        self.kind
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn eval_into(&self, x: &[[f64; 2]], local_params: &[f64], out: &mut [f64]) {
        eval_pde_1d_scalar(&*self.system, local_params, x, &self.config, out);
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[[f64; 2]],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let k = local_params.len();
        if k == 0 {
            eval_pde_1d_scalar(&*self.system, local_params, x, &self.config, out);
            return true;
        }
        with_pde_dual_io(|io| {
            io.dual_p.clear();
            io.dual_p.extend(local_params.iter().map(|&v| Dual::constant(v)));
            io.dual_out.resize(m, Dual::constant(0.0));
            for j in 0..k {
                io.dual_p[j] = Dual::variable(local_params[j]);
                eval_pde_1d_scalar(
                    &*self.system,
                    &io.dual_p,
                    x,
                    &self.config,
                    &mut io.dual_out[..m],
                );
                let col = &mut jac_col_major[j * m..(j + 1) * m];
                for i in 0..m {
                    if j == 0 {
                        out[i] = io.dual_out[i].re;
                    }
                    col[i] = io.dual_out[i].eps;
                }
                io.dual_p[j] = Dual::constant(local_params[j]);
            }
        });
        true
    }

    fn eval_jet2_into(&self, x: &[[f64; 2]], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_pde_1d_scalar(&*self.system, local_jets, x, &self.config, out);
        true
    }
}

// ============================================================================
// 2D Spatial Peaceman-Rachford ADI PDE Solver & Component<[f64; 3]>
// ============================================================================

fn eval_pde_2d_scalar<S: PdeScratchScalar, Sys: Pde2DSystem>(
    sys: &Sys,
    params: &[S],
    queries: &[[f64; 3]],
    config: &Pde2DConfig,
    out: &mut [S],
) {
    S::with_pde_2d_scratch(|ws| {
        eval_pde_2d_scalar_with_scratch(sys, params, queries, config, out, ws);
    });
}

#[expect(clippy::too_many_lines, reason = "Peaceman-Rachford ADI two-sweep time marching with Fairweather-Mitchell boundary coupling and bicubic-Hermite interpolation")]
fn eval_pde_2d_scalar_with_scratch<S: Scalar, Sys: Pde2DSystem>(
    sys: &Sys,
    params: &[S],
    queries: &[[f64; 3]],
    config: &Pde2DConfig,
    out: &mut [S],
    ws: &mut Pde2DScratch<S>,
) {
    let m = queries.len();
    if m == 0 {
        return;
    }
    let nan = S::constant(f64::NAN);
    let ((x_min, x_max), (y_min, y_max)) = sys.domain();
    let t0 = sys.t0();
    let nx = config.nx;
    let ny = config.ny;
    let Some(n_tot) = ny.checked_mul(nx) else {
        out.fill(nan);
        return;
    };
    if nx < 3
        || ny < 3
        || n_tot > MAX_PDE_GRID_NODES
        || !t0.is_finite()
        || !(x_min.is_finite() && x_max.is_finite() && x_max > x_min && (x_max - x_min).is_finite())
        || !(y_min.is_finite() && y_max.is_finite() && y_max > y_min && (y_max - y_min).is_finite())
        || !(config.dt_max.is_finite() && config.dt_max > 0.0)
        || params.iter().any(|p| !p.value().is_finite())
    {
        out.fill(nan);
        return;
    }

    let (diff_x, diff_y) = sys.diffusivity(params);
    let (adv_x, adv_y) = sys.advection(params);
    if !diff_x.value().is_finite()
        || diff_x.value() < 0.0
        || !diff_y.value().is_finite()
        || diff_y.value() < 0.0
        || !adv_x.value().is_finite()
        || !adv_y.value().is_finite()
    {
        out.fill(nan);
        return;
    }

    let t0_s = S::constant(t0);
    let (xbc0_lo, xbc0_hi) = sys.x_boundaries(y_min, t0_s, params);
    let (ybc0_lo, ybc0_hi) = sys.y_boundaries(x_min, t0_s, params);
    let periodic_x =
        matches!(xbc0_lo, PdeBoundary::Periodic) && matches!(xbc0_hi, PdeBoundary::Periodic);
    let periodic_y =
        matches!(ybc0_lo, PdeBoundary::Periodic) && matches!(ybc0_hi, PdeBoundary::Periodic);
    if (matches!(xbc0_lo, PdeBoundary::Periodic) != matches!(xbc0_hi, PdeBoundary::Periodic))
        || (matches!(ybc0_lo, PdeBoundary::Periodic) != matches!(ybc0_hi, PdeBoundary::Periodic))
    {
        out.fill(nan);
        return;
    }

    let dx = if periodic_x {
        (x_max - x_min) / (nx as f64)
    } else {
        (x_max - x_min) / ((nx - 1) as f64)
    };
    let dy = if periodic_y {
        (y_max - y_min) / (ny as f64)
    } else {
        (y_max - y_min) / ((ny - 1) as f64)
    };
    let Pde2DScratch {
        x_grid,
        y_grid,
        order,
        u_curr,
        u_prev,
        u_star,
        ly_u,
        lx_u,
        r_n,
        du_prev,
        du_curr,
        col_buf,
        col_op,
        col_out,
        row_rhs,
        row_out,
        g_lo_col,
        g_hi_col,
        ly_g_lo,
        ly_g_hi,
        xbc_np1_rows,
        ybc_np1_cols,
        factor_x,
        factor_y,
    } = ws;

    x_grid.clear();
    x_grid.extend((0..nx).map(|ix| (ix as f64) * dx + x_min));
    y_grid.clear();
    y_grid.extend((0..ny).map(|iy| (iy as f64) * dy + y_min));

    let t_tol = 1e-12 * t0.abs().max(1.0);
    order.clear();
    if order.capacity() < m {
        order.reserve(m - order.capacity());
    }
    let mut t_max = t0;
    for (i, &[xq, yq, tq]) in queries.iter().enumerate() {
        if !xq.is_finite()
            || !yq.is_finite()
            || !tq.is_finite()
            || tq < t0 - t_tol
            || lagrange_1d_stencil(xq, x_min, dx, nx, periodic_x).is_none()
            || lagrange_1d_stencil(yq, y_min, dy, ny, periodic_y).is_none()
        {
            out[i] = nan;
        } else {
            if tq > t_max {
                t_max = tq;
            }
            order.push(i);
        }
    }
    if order.is_empty() {
        return;
    }
    order.sort_by(|&a, &b| queries[a][2].total_cmp(&queries[b][2]));

    let z = S::constant(0.0);
    let half = S::constant(0.5);
    let two = S::constant(2.0);

    u_curr.resize(n_tot, z);
    for (iy, &yv) in y_grid.iter().enumerate() {
        let row = iy * nx;
        for (ix, &xv) in x_grid.iter().enumerate() {
            u_curr[row + ix] = sys.initial_condition(xv, yv, params);
        }
    }

    let interp_spatial = |field: &[S], xq: f64, yq: f64| -> S {
        let Some((ix_s, wx)) = lagrange_1d_stencil(xq, x_min, dx, nx, periodic_x) else {
            return nan;
        };
        let Some((iy_s, wy)) = lagrange_1d_stencil(yq, y_min, dy, ny, periodic_y) else {
            return nan;
        };
        let mut acc_y = z;
        for ay in 0..4 {
            if wy[ay] != 0.0 {
                let r_off = iy_s[ay] * nx;
                let mut acc_x = z;
                for ax in 0..4 {
                    if wx[ax] != 0.0 {
                        acc_x = S::constant(wx[ax]) * field[r_off + ix_s[ax]] + acc_x;
                    }
                }
                acc_y = S::constant(wy[ay]) * acc_x + acc_y;
            }
        }
        acc_y
    };

    let mut q_cursor = 0_usize;
    while q_cursor < order.len() && queries[order[q_cursor]][2] <= t0 + t_tol {
        let qi = order[q_cursor];
        out[qi] = interp_spatial(u_curr, queries[qi][0], queries[qi][1]);
        q_cursor += 1;
    }
    if q_cursor >= order.len() {
        return;
    }

    let span_t = t_max - t0;
    let raw_steps = (span_t / config.dt_max).ceil();
    if !raw_steps.is_finite() || raw_steps > (config.max_steps as f64) {
        for &qi in &order[q_cursor..] {
            out[qi] = nan;
        }
        return;
    }
    let n_steps = (raw_steps as usize).max(1);
    let h = span_t / (n_steps as f64);
    let tau = 0.5 * h;
    let tau_s = S::constant(tau);
    let inv_h = S::constant(1.0 / h);

    u_prev.resize(n_tot, z);
    u_star.resize(n_tot, z);
    ly_u.resize(n_tot, z);
    lx_u.resize(n_tot, z);
    r_n.resize(n_tot, z);
    du_prev.resize(n_tot, z);
    du_curr.resize(n_tot, z);

    col_buf.resize(ny, z);
    col_op.resize(ny, z);
    col_out.resize(ny, z);
    row_rhs.resize(nx, z);
    row_out.resize(nx, z);
    g_lo_col.resize(ny, z);
    g_hi_col.resize(ny, z);
    ly_g_lo.resize(ny, z);
    ly_g_hi.resize(ny, z);
    xbc_np1_rows.resize(ny, (PdeBoundary::Periodic, PdeBoundary::Periodic));
    ybc_np1_cols.resize(nx, (PdeBoundary::Periodic, PdeBoundary::Periodic));

    factor_x.resize(nx);
    factor_y.resize(ny);

    let eval_full_du = |t_val: f64,
                        u_in: &[S],
                        lx_out: &mut [S],
                        ly_out: &mut [S],
                        r_out: &mut [S],
                        du_out: &mut [S],
                        c_buf: &mut [S],
                        c_op: &mut [S]| {
        let ts = S::constant(t_val);
        for (iy, &yv) in y_grid.iter().enumerate() {
            let (blo, bhi) = sys.x_boundaries(yv, ts, params);
            let r_off = iy * nx;
            eval_1d_op(
                &u_in[r_off..r_off + nx],
                dx,
                diff_x,
                adv_x,
                blo,
                bhi,
                &mut lx_out[r_off..r_off + nx],
            );
        }
        for (ix, &xv) in x_grid.iter().enumerate() {
            let (blo, bhi) = sys.y_boundaries(xv, ts, params);
            for iy in 0..ny {
                c_buf[iy] = u_in[iy * nx + ix];
            }
            eval_1d_op(c_buf, dy, diff_y, adv_y, blo, bhi, c_op);
            for iy in 0..ny {
                ly_out[iy * nx + ix] = c_op[iy];
            }
        }
        for (iy, &yv) in y_grid.iter().enumerate() {
            let r_off = iy * nx;
            for (ix, &xv) in x_grid.iter().enumerate() {
                let idx = r_off + ix;
                let rv = sys.reaction(xv, yv, ts, u_in[idx], params);
                r_out[idx] = rv;
                du_out[idx] = lx_out[idx] + ly_out[idx] + rv;
            }
        }
    };

    let mut t_n = t0;
    eval_full_du(
        t_n,
        u_curr,
        lx_u,
        ly_u,
        r_n,
        du_curr,
        col_buf,
        col_op,
    );

    for step in 0..n_steps {
        let t_half = 0.5f64 * h + t_n;
        let t_np1 = if step + 1 == n_steps { t_max } else { t_n + h };
        let t_half_s = S::constant(t_half);
        let t_np1_s = S::constant(t_np1);

        u_prev.copy_from_slice(u_curr);
        du_prev.copy_from_slice(du_curr);

        for (iy, &yv) in y_grid.iter().enumerate() {
            xbc_np1_rows[iy] = sys.x_boundaries(yv, t_np1_s, params);
            if let PdeBoundary::Dirichlet(g) = xbc_np1_rows[iy].0 {
                g_lo_col[iy] = g;
            }
            if let PdeBoundary::Dirichlet(g) = xbc_np1_rows[iy].1 {
                g_hi_col[iy] = g;
            }
        }
        for (ix, &xv) in x_grid.iter().enumerate() {
            ybc_np1_cols[ix] = sys.y_boundaries(xv, t_np1_s, params);
        }

        // Fairweather & Mitchell (1967) consistent intermediate Dirichlet boundary columns:
        // u*(x_B) = 0.5 * [ (I + tau L_y(t_n)) u^n(x_B) + (I - tau L_y(t_{n+1})) g(t_{n+1}) ]
        let has_dir_x_lo = xbc_np1_rows
            .iter()
            .any(|b| matches!(b.0, PdeBoundary::Dirichlet(_)));
        let has_dir_x_hi = xbc_np1_rows
            .iter()
            .any(|b| matches!(b.1, PdeBoundary::Dirichlet(_)));
        if has_dir_x_lo {
            eval_1d_op(
                g_lo_col,
                dy,
                diff_y,
                adv_y,
                ybc_np1_cols[0].0,
                ybc_np1_cols[0].1,
                ly_g_lo,
            );
        }
        if has_dir_x_hi {
            eval_1d_op(
                g_hi_col,
                dy,
                diff_y,
                adv_y,
                ybc_np1_cols[nx - 1].0,
                ybc_np1_cols[nx - 1].1,
                ly_g_hi,
            );
        }

        // Half-step 1 (x-implicit): (I - tau L_x) u* = (I + tau L_y) u^n + tau r^n
        for (iy, &yv) in y_grid.iter().enumerate() {
            let r_off = iy * nx;
            let (mut xbc_lo, mut xbc_hi) = sys.x_boundaries(yv, t_half_s, params);
            if matches!(xbc_np1_rows[iy].0, PdeBoundary::Dirichlet(_)) {
                let u_n_plus = tau_s * ly_u[r_off] + u_prev[r_off];
                let g_np1_minus = (-tau_s) * ly_g_lo[iy] + g_lo_col[iy];
                xbc_lo = PdeBoundary::Dirichlet(half * (u_n_plus + g_np1_minus));
            }
            if matches!(xbc_np1_rows[iy].1, PdeBoundary::Dirichlet(_)) {
                let idx_hi = r_off + nx - 1;
                let u_n_plus = tau_s * ly_u[idx_hi] + u_prev[idx_hi];
                let g_np1_minus = (-tau_s) * ly_g_hi[iy] + g_hi_col[iy];
                xbc_hi = PdeBoundary::Dirichlet(half * (u_n_plus + g_np1_minus));
            }

            for (ix, rhs_cell) in row_rhs.iter_mut().enumerate().take(nx) {
                let idx = r_off + ix;
                *rhs_cell = tau_s * (ly_u[idx] + r_n[idx]) + u_prev[idx];
            }
            factor_x.prepare(nx, dx, tau, diff_x, adv_x, (xbc_lo, xbc_hi));
            factor_x.solve(nx, row_rhs, row_out);
            u_star[r_off..r_off + nx].copy_from_slice(row_out);
        }

        // Evaluate L_x u* on each row for Half-step 2 RHS
        for (iy, &yv) in y_grid.iter().enumerate() {
            let r_off = iy * nx;
            let (xbc_lo, xbc_hi) = sys.x_boundaries(yv, t_half_s, params);
            eval_1d_op(
                &u_star[r_off..r_off + nx],
                dx,
                diff_x,
                adv_x,
                xbc_lo,
                xbc_hi,
                &mut lx_u[r_off..r_off + nx],
            );
        }

        // Half-step 2 (y-implicit): (I - tau L_y) u^{n+1} = (I + tau L_x) u* + tau (2 R(t_{n+1/2}, u*) - r^n)
        for (ix, &xv) in x_grid.iter().enumerate() {
            let (ybc_lo, ybc_hi) = ybc_np1_cols[ix];
            for (iy, &yv) in y_grid.iter().enumerate() {
                let idx = iy * nx + ix;
                let r_star = sys.reaction(xv, yv, t_half_s, u_star[idx], params);
                let r_extrap = two * r_star + -r_n[idx];
                col_buf[iy] = tau_s * (lx_u[idx] + r_extrap) + u_star[idx];
            }
            factor_y.prepare(ny, dy, tau, diff_y, adv_y, (ybc_lo, ybc_hi));
            factor_y.solve(ny, col_buf, col_out);
            for iy in 0..ny {
                u_curr[iy * nx + ix] = col_out[iy];
            }
        }

        // Enforce exact prescribed Dirichlet values on x-boundaries at t_{n+1}
        for (iy, &(xlo, xhi)) in xbc_np1_rows.iter().enumerate() {
            let r_off = iy * nx;
            if let PdeBoundary::Dirichlet(g) = xlo {
                u_curr[r_off] = g;
            }
            if let PdeBoundary::Dirichlet(g) = xhi {
                u_curr[r_off + nx - 1] = g;
            }
        }

        if u_curr.iter().any(|v| !v.value().is_finite()) {
            for &qi in &order[q_cursor..] {
                out[qi] = nan;
            }
            return;
        }

        eval_full_du(
            t_np1,
            u_curr,
            lx_u,
            ly_u,
            r_n,
            du_curr,
            col_buf,
            col_op,
        );
        // Keep Dirichlet boundary slopes consistent for temporal Hermite interpolation
        for (iy, &(xlo, xhi)) in xbc_np1_rows.iter().enumerate() {
            let r_off = iy * nx;
            if matches!(xlo, PdeBoundary::Dirichlet(_)) {
                let s = (u_curr[r_off] - u_prev[r_off]) * inv_h;
                du_prev[r_off] = s;
                du_curr[r_off] = s;
            }
            if matches!(xhi, PdeBoundary::Dirichlet(_)) {
                let idx = r_off + nx - 1;
                let s = (u_curr[idx] - u_prev[idx]) * inv_h;
                du_prev[idx] = s;
                du_curr[idx] = s;
            }
        }
        for (ix, &(ylo, yhi)) in ybc_np1_cols.iter().enumerate() {
            if matches!(ylo, PdeBoundary::Dirichlet(_)) {
                let s = (u_curr[ix] - u_prev[ix]) * inv_h;
                du_prev[ix] = s;
                du_curr[ix] = s;
            }
            if matches!(yhi, PdeBoundary::Dirichlet(_)) {
                let idx = (ny - 1) * nx + ix;
                let s = (u_curr[idx] - u_prev[idx]) * inv_h;
                du_prev[idx] = s;
                du_curr[idx] = s;
            }
        }

        while q_cursor < order.len() && queries[order[q_cursor]][2] <= t_np1 + t_tol {
            let qi = order[q_cursor];
            let [xq, yq, tq_raw] = queries[qi];
            let theta = (tq_raw.clamp(t_n, t_np1) - t_n) / h;
            let (Some((ix_s, wx)), Some((iy_s, wy))) = (
                lagrange_1d_stencil(xq, x_min, dx, nx, periodic_x),
                lagrange_1d_stencil(yq, y_min, dy, ny, periodic_y),
            ) else {
                out[qi] = nan;
                q_cursor += 1;
                continue;
            };
            let mut acc_y = z;
            for ay in 0..4 {
                if wy[ay] != 0.0 {
                    let r_off = iy_s[ay] * nx;
                    let mut acc_x = z;
                    for ax in 0..4 {
                        if wx[ax] != 0.0 {
                            let idx = r_off + ix_s[ax];
                            let ug = eval_hermite_time(
                                theta,
                                h,
                                u_prev[idx],
                                du_prev[idx],
                                u_curr[idx],
                                du_curr[idx],
                            );
                            acc_x = S::constant(wx[ax]) * ug + acc_x;
                        }
                    }
                    acc_y = S::constant(wy[ay]) * acc_x + acc_y;
                }
            }
            out[qi] = acc_y;
            q_cursor += 1;
        }
        if q_cursor >= order.len() {
            return;
        }

        t_n = t_np1;
    }
}

/// Composable 2D reaction–diffusion–advection PDE component (`Component<[f64; 3]>` over `[x, y, t]`).
#[derive(Clone)]
pub struct Pde2DComponent<Sys> {
    prefix: String,
    kind: &'static str,
    specs: Vec<ParamSpec>,
    param_ids: Vec<ParamId>,
    system: Arc<Sys>,
    config: Pde2DConfig,
}

impl<Sys> std::fmt::Debug for Pde2DComponent<Sys> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pde2DComponent")
            .field("prefix", &self.prefix)
            .field("kind", &self.kind)
            .field("n_params", &self.specs.len())
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<Sys: Pde2DSystem> Pde2DComponent<Sys> {
    /// Wrap a [`Pde2DSystem`] with parameter specifications and default [`Pde2DConfig`].
    pub fn new(
        prefix: impl Into<String>,
        kind: &'static str,
        specs: Vec<ParamSpec>,
        system: Sys,
    ) -> Self {
        let prefix = prefix.into();
        let param_ids = specs
            .iter()
            .map(|s| ParamId::new(format!("{prefix}{}", s.name)))
            .collect();
        Self {
            prefix,
            kind,
            specs,
            param_ids,
            system: Arc::new(system),
            config: Pde2DConfig::default(),
        }
    }

    /// Override the [`Pde2DConfig`] spatial grid resolution and ADI step controls.
    #[must_use]
    pub const fn with_config(mut self, config: Pde2DConfig) -> Self {
        self.config = config;
        self
    }

    /// Look up the [`ParamId`] for local parameter index `index` (`0..param_specs().len()`).
    #[must_use]
    pub fn param(&self, index: usize) -> ParamId {
        self.param_ids[index].clone()
    }

    /// Inspect the active [`Pde2DConfig`].
    #[must_use]
    pub const fn config(&self) -> &Pde2DConfig {
        &self.config
    }

    /// Access the underlying [`Pde2DSystem`].
    #[must_use]
    pub fn system(&self) -> &Sys {
        &self.system
    }

    /// Evaluate the full 2D spatial grid `(x_grid, y_grid, u_row_major)` at `t_end`.
    #[must_use]
    pub fn eval_grid(&self, t_end: f64, local_params: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        if self.config.nx > MAX_PDE_GRID_NODES || self.config.ny > MAX_PDE_GRID_NODES {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let ((x_min, x_max), (y_min, y_max)) = self.system.domain();
        let nx = self.config.nx.max(3);
        let ny = self.config.ny.max(3);
        let Some(n_tot) = ny.checked_mul(nx).filter(|&n| n <= MAX_PDE_GRID_NODES) else {
            return (Vec::new(), Vec::new(), Vec::new());
        };
        let (xlo, xhi) = self.system.x_boundaries(y_min, t_end, local_params);
        let (ylo, yhi) = self.system.y_boundaries(x_min, t_end, local_params);
        let per_x = matches!(xlo, PdeBoundary::Periodic) && matches!(xhi, PdeBoundary::Periodic);
        let per_y = matches!(ylo, PdeBoundary::Periodic) && matches!(yhi, PdeBoundary::Periodic);
        let dx = if per_x {
            (x_max - x_min) / (nx as f64)
        } else {
            (x_max - x_min) / ((nx - 1) as f64)
        };
        let dy = if per_y {
            (y_max - y_min) / (ny as f64)
        } else {
            (y_max - y_min) / ((ny - 1) as f64)
        };
        let x_grid: Vec<f64> = (0..nx).map(|ix| (ix as f64) * dx + x_min).collect();
        let y_grid: Vec<f64> = (0..ny).map(|iy| (iy as f64) * dy + y_min).collect();
        let mut queries = Vec::with_capacity(n_tot);
        for &yv in &y_grid {
            for &xv in &x_grid {
                queries.push([xv, yv, t_end]);
            }
        }
        let mut u_out = vec![0.0_f64; n_tot];
        eval_pde_2d_scalar(&*self.system, local_params, &queries, &self.config, &mut u_out);
        (x_grid, y_grid, u_out)
    }

    /// Convert into a composable `Model<[f64; 3]>` over `[x, y, t]`.
    #[must_use]
    pub fn into_model(self) -> Model<[f64; 3]> {
        Model::leaf(self)
    }
}

impl<Sys: Pde2DSystem> From<Pde2DComponent<Sys>> for Model<[f64; 3]> {
    fn from(comp: Pde2DComponent<Sys>) -> Self {
        Self::leaf(comp)
    }
}

impl<Sys: Pde2DSystem> Component<[f64; 3]> for Pde2DComponent<Sys> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        self.kind
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn eval_into(&self, x: &[[f64; 3]], local_params: &[f64], out: &mut [f64]) {
        eval_pde_2d_scalar(&*self.system, local_params, x, &self.config, out);
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[[f64; 3]],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let k = local_params.len();
        if k == 0 {
            eval_pde_2d_scalar(&*self.system, local_params, x, &self.config, out);
            return true;
        }
        with_pde_dual_io(|io| {
            io.dual_p.clear();
            io.dual_p.extend(local_params.iter().map(|&v| Dual::constant(v)));
            io.dual_out.resize(m, Dual::constant(0.0));
            for j in 0..k {
                io.dual_p[j] = Dual::variable(local_params[j]);
                eval_pde_2d_scalar(
                    &*self.system,
                    &io.dual_p,
                    x,
                    &self.config,
                    &mut io.dual_out[..m],
                );
                let col = &mut jac_col_major[j * m..(j + 1) * m];
                for i in 0..m {
                    if j == 0 {
                        out[i] = io.dual_out[i].re;
                    }
                    col[i] = io.dual_out[i].eps;
                }
                io.dual_p[j] = Dual::constant(local_params[j]);
            }
        });
        true
    }

    fn eval_jet2_into(&self, x: &[[f64; 3]], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        eval_pde_2d_scalar(&*self.system, local_jets, x, &self.config, out);
        true
    }
}

/// Construct a [`Pde1DComponent`] inline from parameter specifications and `Scalar`-generic expressions.
///
/// Accepts `prefix`, `name`, `x_domain`, `t0`, `params`, `init`, `diffusivity`, `advection`,
/// `boundaries`, and `reaction`.
#[macro_export]
macro_rules! pde_1d_component {
    (
        prefix: $prefix:expr,
        name: $name:expr,
        x_domain: $x_dom:expr,
        t0: $t0:expr,
        params: [ $( $spec:expr ),* $(,)? ],
        init: |$x_init:ident, $p_init:ident| $init_body:expr,
        diffusivity: |$p_diff:ident| $diff_body:expr,
        advection: |$p_adv:ident| $adv_body:expr,
        boundaries: |$t_bc:ident, $p_bc:ident| $bc_body:expr,
        reaction: |$x_rxn:ident, $t_rxn:ident, $u_rxn:ident, $p_rxn:ident| $rxn_body:expr $(,)?
    ) => {{
        #[derive(Debug, Clone, Copy)]
        struct InlinePde1DSys {
            x_dom_val: (f64, f64),
            t0_val: f64,
        }
        impl $crate::pde::Pde1DSystem for InlinePde1DSys {
            fn x_domain(&self) -> (f64, f64) {
                self.x_dom_val
            }

            fn t0(&self) -> f64 {
                self.t0_val
            }

            fn initial_condition<S: $crate::autodiff::Scalar>(&self, $x_init: f64, $p_init: &[S]) -> S {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $init_body
            }

            fn diffusivity<S: $crate::autodiff::Scalar>(&self, $p_diff: &[S]) -> S {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $diff_body
            }

            fn advection<S: $crate::autodiff::Scalar>(&self, $p_adv: &[S]) -> S {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $adv_body
            }

            fn boundaries<S: $crate::autodiff::Scalar>(
                &self,
                $t_bc: S,
                $p_bc: &[S],
            ) -> ($crate::pde::PdeBoundary<S>, $crate::pde::PdeBoundary<S>) {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $bc_body
            }

            fn reaction<S: $crate::autodiff::Scalar>(
                &self,
                $x_rxn: f64,
                $t_rxn: S,
                $u_rxn: S,
                $p_rxn: &[S],
            ) -> S {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $rxn_body
            }
        }
        $crate::pde::Pde1DComponent::new(
            $prefix,
            $name,
            vec![ $( $spec ),* ],
            InlinePde1DSys {
                x_dom_val: $x_dom,
                t0_val: $t0,
            },
        )
    }};
}

/// Construct a [`Pde2DComponent`] inline from parameter specifications and `Scalar`-generic expressions.
///
/// Accepts `prefix`, `name`, `domain`, `t0`, `params`, `init`, `diffusivity`, `advection`,
/// `x_boundaries`, `y_boundaries`, and `reaction`.
#[macro_export]
macro_rules! pde_2d_component {
    (
        prefix: $prefix:expr,
        name: $name:expr,
        domain: $dom:expr,
        t0: $t0:expr,
        params: [ $( $spec:expr ),* $(,)? ],
        init: |$x_init:ident, $y_init:ident, $p_init:ident| $init_body:expr,
        diffusivity: |$p_diff:ident| $diff_body:expr,
        advection: |$p_adv:ident| $adv_body:expr,
        x_boundaries: |$y_xbc:ident, $t_xbc:ident, $p_xbc:ident| $xbc_body:expr,
        y_boundaries: |$x_ybc:ident, $t_ybc:ident, $p_ybc:ident| $ybc_body:expr,
        reaction: |$x_rxn:ident, $y_rxn:ident, $t_rxn:ident, $u_rxn:ident, $p_rxn:ident| $rxn_body:expr $(,)?
    ) => {{
        #[derive(Debug, Clone, Copy)]
        struct InlinePde2DSys {
            dom_val: ((f64, f64), (f64, f64)),
            t0_val: f64,
        }
        impl $crate::pde::Pde2DSystem for InlinePde2DSys {
            fn domain(&self) -> ((f64, f64), (f64, f64)) {
                self.dom_val
            }

            fn t0(&self) -> f64 {
                self.t0_val
            }

            fn initial_condition<S: $crate::autodiff::Scalar>(
                &self,
                $x_init: f64,
                $y_init: f64,
                $p_init: &[S],
            ) -> S {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $init_body
            }

            fn diffusivity<S: $crate::autodiff::Scalar>(&self, $p_diff: &[S]) -> (S, S) {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $diff_body
            }

            fn advection<S: $crate::autodiff::Scalar>(&self, $p_adv: &[S]) -> (S, S) {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $adv_body
            }

            fn x_boundaries<S: $crate::autodiff::Scalar>(
                &self,
                $y_xbc: f64,
                $t_xbc: S,
                $p_xbc: &[S],
            ) -> ($crate::pde::PdeBoundary<S>, $crate::pde::PdeBoundary<S>) {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $xbc_body
            }

            fn y_boundaries<S: $crate::autodiff::Scalar>(
                &self,
                $x_ybc: f64,
                $t_ybc: S,
                $p_ybc: &[S],
            ) -> ($crate::pde::PdeBoundary<S>, $crate::pde::PdeBoundary<S>) {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $ybc_body
            }

            fn reaction<S: $crate::autodiff::Scalar>(
                &self,
                $x_rxn: f64,
                $y_rxn: f64,
                $t_rxn: S,
                $u_rxn: S,
                $p_rxn: &[S],
            ) -> S {
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $rxn_body
            }
        }
        $crate::pde::Pde2DComponent::new(
            $prefix,
            $name,
            vec![ $( $spec ),* ],
            InlinePde2DSys {
                dom_val: $dom,
                t0_val: $t0,
            },
        )
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::ParamLinearity;

    #[test]
    fn pde_components_handle_overflowing_and_invalid_configs() {
        let comp2d = crate::pde_2d_component!(
            prefix: "p2_",
            name: "Heat2D",
            domain: ((0.0, 1.0), (0.0, 1.0)),
            t0: 0.0,
            params: [ParamSpec::new("d", 0.1, ParamLinearity::Nonlinear)],
            init: |x, y, _p| S::constant((std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin()),
            diffusivity: |p| (p[0], p[0]),
            advection: |_p| (S::constant(0.0), S::constant(0.0)),
            x_boundaries: |_y, _t, _p| (PdeBoundary::Dirichlet(S::constant(0.0)), PdeBoundary::Dirichlet(S::constant(0.0))),
            y_boundaries: |_x, _t, _p| (PdeBoundary::Dirichlet(S::constant(0.0)), PdeBoundary::Dirichlet(S::constant(0.0))),
            reaction: |_x, _y, _t, _u, _p| S::constant(0.0),
        );

        // (65537 * 281_470_681_808_897) wraps to 1 mod 2^64 without checked_mul
        let ovf_cfg = Pde2DConfig {
            nx: 65_537,
            ny: 281_470_681_808_897,
            dt_max: 0.01,
            max_steps: 10,
        };
        let bad = comp2d.clone().with_config(ovf_cfg);
        let mut out = [0.0_f64; 1];
        bad.eval_into(&[[0.5, 0.5, 0.1]], &[0.1], &mut out);
        assert!(out[0].is_nan());
        let (xg, yg, ug) = bad.eval_grid(0.1, &[0.1]);
        assert!(xg.is_empty() && yg.is_empty() && ug.is_empty());

        // Huge dt_max = 1e308 must not treat t = -10.0 < t0 = 0.0 as valid
        let huge_dt = comp2d.with_config(Pde2DConfig {
            nx: 5,
            ny: 5,
            dt_max: 1e308,
            max_steps: 10,
        });
        let mut out_neg_t = [0.0_f64; 1];
        huge_dt.eval_into(&[[0.5, 0.5, -10.0]], &[0.1], &mut out_neg_t);
        assert!(out_neg_t[0].is_nan());
    }
}
