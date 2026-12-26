//! Core [`Component`] trait, `DualComponent` autodiff adapter, `FdComponent`
//! finite-difference adapter (Forward, Central, and Ridders Richardson extrapolation),
//! and `MapDomain` coordinate projection adapter.

use std::marker::PhantomData;
use std::sync::Arc;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::autodiff::{Dual, Jet2};
use crate::error::{FitError, Result};
use crate::params::{DerivedId, ParamId, Parameters};

/// Declares whether a model's output depends linearly or nonlinearly on a parameter.
///
/// Used by separable solvers (e.g., Golub-Pereyra Variable Projection) to project
/// out linear parameters analytically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamLinearity {
    /// Model output is linear (affine) in this parameter.
    Linear,
    /// Model output depends nonlinearly on this parameter.
    Nonlinear,
}

/// Static specification of one local parameter belonging to a [`Component`].
#[derive(Debug, Clone, Copy)]
pub struct ParamSpec {
    /// Unprefixed local parameter name (e.g. `"amplitude"`, `"center"`).
    pub name: &'static str,
    /// Default initial value assigned by [`Model::make_params`](crate::expr::Model::make_params).
    pub default: f64,
    /// Default lower bound (`f64::NEG_INFINITY` if unbounded below).
    pub min: f64,
    /// Default upper bound (`f64::INFINITY` if unbounded above).
    pub max: f64,
    /// Whether the component output is linear or nonlinear in this parameter.
    pub linearity: ParamLinearity,
}

impl ParamSpec {
    /// Create an unbounded parameter specification with `name`, `default` value, and `linearity`.
    pub const fn new(name: &'static str, default: f64, linearity: ParamLinearity) -> Self {
        Self {
            name,
            default,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            linearity,
        }
    }

    /// Create an unbounded parameter specification with a dynamically constructed `name`
    /// (deduplicated via the crate-wide interning pool so repeated constructions never leak).
    pub fn owned(name: impl AsRef<str>, default: f64, linearity: ParamLinearity) -> Self {
        Self::new(
            crate::expr::intern_param_name(name.as_ref()),
            default,
            linearity,
        )
    }

    /// Set both lower and upper default bounds `[min, max]`.
    pub const fn with_bounds(mut self, min: f64, max: f64) -> Self {
        self.min = min;
        self.max = max;
        self
    }

    /// Set the default lower bound `min` (leaving `max` unchanged).
    pub const fn with_min(mut self, min: f64) -> Self {
        self.min = min;
        self
    }

    /// Set the default upper bound `max` (leaving `min` unchanged).
    pub const fn with_max(mut self, max: f64) -> Self {
        self.max = max;
        self
    }
}

/// Specification of a derived physical quantity (e.g. `fwhm`, `area`).
///
/// Computed from a component's fitted local parameters with analytical gradient
/// for delta-method uncertainty propagation $\sigma_g = \sqrt{\nabla g^T \Sigma \nabla g}$.
#[derive(Clone, Copy)]
pub struct DerivedSpec {
    /// Unprefixed local derived quantity name (e.g. `"fwhm"`, `"area"`).
    pub name: &'static str,
    /// Function evaluating the derived quantity from the component's local parameter slice.
    pub eval: fn(&[f64]) -> f64,
    /// Function writing the analytical gradient $\nabla g$ with respect to local parameters into `out`.
    pub grad: fn(&[f64], &mut [f64]),
}

impl std::fmt::Debug for DerivedSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DerivedSpec")
            .field("name", &self.name)
            .finish()
    }
}

/// Bound derived quantity entry pairing a fully prefixed derived name (e.g. `"p1_fwhm"`)
/// and its ordered full input parameter names with a [`DerivedSpec`].
#[derive(Debug, Clone)]
pub struct BoundDerivedSpec {
    /// Fully prefixed derived quantity name (e.g. `"p1_fwhm"`).
    pub full_name: String,
    /// Ordered full parameter names passed to `spec.eval` and `spec.grad`.
    pub param_names: Vec<String>,
    /// Underlying evaluation and gradient function pointers.
    pub spec: DerivedSpec,
}

/// Core trait for every leaf model component over domain element type `X`.
///
/// The default domain type is `f64` (1D curves), while 2D/N-D or structured
/// domains use e.g. `Component<[f64; 2]>` or `Component<MyPoint>`.
pub trait Component<X = f64>: std::fmt::Debug + Send + Sync + 'static
where
    X: Copy + Send + Sync + 'static,
{
    /// Namespace prefix prepended to each local parameter name (e.g. `"p1_"`).
    fn prefix(&self) -> &str;

    /// Human-readable component kind (e.g. `"Gaussian"`, `"Linear"`).
    fn kind_name(&self) -> &'static str;

    /// Local parameter specifications in canonical order.
    fn param_specs(&self) -> &[ParamSpec];

    /// Optional derived quantities computed from fitted local parameters.
    fn derived_specs(&self) -> &[DerivedSpec] {
        &[]
    }

    /// Collect all bound derived quantity specifications exposed by this component and any
    /// nested sub-models (e.g. inside [`Model::convolve`](crate::expr::Model::convolve),
    /// [`Model::integrate_bins`](crate::expr::Model::integrate_bins), or
    /// [`Model::warp_x`](crate::expr::Model::warp_x)).
    fn bound_derived_specs(&self) -> Vec<BoundDerivedSpec> {
        let specs = self.derived_specs();
        if specs.is_empty() {
            return Vec::new();
        }
        let pfx = self.prefix();
        let param_names: Vec<String> = self
            .param_specs()
            .iter()
            .map(|ps| format!("{pfx}{}", ps.name))
            .collect();
        specs
            .iter()
            .map(|&spec| BoundDerivedSpec {
                full_name: format!("{pfx}{}", spec.name),
                param_names: param_names.clone(),
                spec,
            })
            .collect()
    }

    /// Optional initial parameter guess heuristic from `(x, y)` data.
    fn guess(&self, _x: &[X], _y: &[f64], _params: &mut Parameters) {}

    /// Evaluate component at all points `x` into `out` (`out.len() == x.len()`).
    fn eval_into(&self, x: &[X], local_params: &[f64], out: &mut [f64]);

    /// Optional analytical Jacobian evaluation.
    ///
    /// `jac_col_major` has length `param_specs().len() * x.len()`, laid out with
    /// column `j` at `jac_col_major[j * x.len() .. (j + 1) * x.len()]`.
    /// Returns `true` if filled, or `false` to fall back to central finite differences.
    fn eval_and_jacobian_into(
        &self,
        _x: &[X],
        _local_params: &[f64],
        _out: &mut [f64],
        _jac_col_major: &mut [f64],
    ) -> bool {
        false
    }

    /// Optional exact second-order [`Jet2`] evaluation along a parameter tangent
    /// (used for Geodesic Acceleration). Returns `true` if implemented.
    fn eval_jet2_into(&self, _x: &[X], _local_jets: &[Jet2], _out: &mut [Jet2]) -> bool {
        false
    }

    /// Return `true` when the component output is **jointly** affine/linear in the subset
    /// of local parameter indices `local_slots` (holding all other local parameters fixed).
    ///
    /// Defaults to checking that every slot in `local_slots` carries [`ParamLinearity::Linear`];
    /// composite components such as 1D convolution override this so [`VarPro`](crate::solvers::VarPro)
    /// can project linear signal parameters even when nonlinear kernel parameters are also free.
    fn are_local_params_jointly_linear(&self, local_slots: &[usize]) -> bool {
        let specs = self.param_specs();
        local_slots
            .iter()
            .all(|&s| s < specs.len() && specs[s].linearity == ParamLinearity::Linear)
    }

    /// Optional analytical derivative with respect to a 1D coordinate `x` (`df/dx`),
    /// writing values into `out` and coordinate derivatives into `df_dx_out`.
    /// Returns `true` if implemented (used by [`Model::warp_x`](crate::expr::Model::warp_x)).
    fn eval_x_deriv_into(
        &self,
        _x: &[X],
        _local_params: &[f64],
        _out: &mut [f64],
        _df_dx_out: &mut [f64],
    ) -> bool {
        false
    }

    /// Full prefixed [`ParamId`] for a local parameter name.
    fn param_id(&self, local: &str) -> ParamId {
        ParamId::new(format!("{}{local}", self.prefix()))
    }

    /// Full prefixed [`DerivedId`] for a local derived quantity name.
    fn derived_id(&self, local: &str) -> DerivedId {
        DerivedId::new(format!("{}{local}", self.prefix()))
    }
}

// ===========================================================================
// DualComponent: exact forward-mode autodiff for custom user kernels
// ===========================================================================

/// Analytic scalar kernel evaluated over `f64`, [`Dual`], and [`Jet2`].
///
/// Implement this trait once (or use [`crate::dual_component!`]) to automatically obtain
/// fast `f64` evaluation, exact machine-precision Jacobians, and exact `Jet2`
/// directional second derivatives.
pub trait AnalyticKernel<X = f64>: std::fmt::Debug + Send + Sync + 'static
where
    X: Copy + Send + Sync + 'static,
{
    /// Evaluate the kernel value at domain point `x` with primal `f64` parameters.
    fn eval_f64(&self, x: X, params: &[f64]) -> f64;
    /// Evaluate the kernel value and directional derivative at `x` with [`Dual`] parameters.
    fn eval_dual(&self, x: X, params: &[Dual]) -> Dual;
    /// Evaluate the kernel value, first, and second directional derivatives at `x` with [`Jet2`] parameters.
    fn eval_jet2(&self, x: X, params: &[Jet2]) -> Jet2;
}

/// [`Component`] backed by an [`AnalyticKernel`] providing automatic exact
/// first-order Jacobians (`Dual`) and second-order jets (`Jet2`).
pub struct DualComponent<X, K>
where
    X: Copy + Send + Sync + 'static,
    K: AnalyticKernel<X>,
{
    prefix: String,
    kind: &'static str,
    specs: Vec<ParamSpec>,
    kernel: Arc<K>,
    _marker: PhantomData<fn(X)>,
}

impl<X, K> Clone for DualComponent<X, K>
where
    X: Copy + Send + Sync + 'static,
    K: AnalyticKernel<X>,
{
    fn clone(&self) -> Self {
        Self {
            prefix: self.prefix.clone(),
            kind: self.kind,
            specs: self.specs.clone(),
            kernel: Arc::clone(&self.kernel),
            _marker: PhantomData,
        }
    }
}

impl<X, K> std::fmt::Debug for DualComponent<X, K>
where
    X: Copy + Send + Sync + 'static,
    K: AnalyticKernel<X>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualComponent")
            .field("prefix", &self.prefix)
            .field("kind", &self.kind)
            .field("kernel", &self.kernel)
            .finish()
    }
}

impl<X, K> DualComponent<X, K>
where
    X: Copy + Send + Sync + 'static,
    K: AnalyticKernel<X>,
{
    /// Create a new [`DualComponent`] with the given parameter `prefix`, `kind` label,
    /// local parameter `specs`, and [`AnalyticKernel`] `kernel`.
    pub fn new(
        prefix: impl Into<String>,
        kind: &'static str,
        specs: Vec<ParamSpec>,
        kernel: K,
    ) -> Self {
        Self {
            prefix: prefix.into(),
            kind,
            specs,
            kernel: Arc::new(kernel),
            _marker: PhantomData,
        }
    }

    /// Return the prefixed [`ParamId`] for a `local` parameter name.
    pub fn param(&self, local: &str) -> ParamId {
        ParamId::new(format!("{}{local}", self.prefix))
    }
}

impl<X, K> Component<X> for DualComponent<X, K>
where
    X: Copy + Send + Sync + 'static,
    K: AnalyticKernel<X>,
{
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        self.kind
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn eval_into(&self, x: &[X], local_params: &[f64], out: &mut [f64]) {
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = self.kernel.eval_f64(xi, local_params);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[X],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let k = local_params.len();
        let mut stack_buf = [Dual::constant(0.0); 16];
        let mut heap_buf: Vec<Dual>;
        let dual_params: &mut [Dual] = if k <= stack_buf.len() {
            &mut stack_buf[..k]
        } else {
            heap_buf = vec![Dual::constant(0.0); k];
            &mut heap_buf
        };
        for (slot, &v) in dual_params.iter_mut().zip(local_params.iter()) {
            *slot = Dual::constant(v);
        }

        if k == 0 {
            self.eval_into(x, local_params, out);
            return true;
        }

        for j in 0..k {
            dual_params[j].eps = 1.0;
            let col = &mut jac_col_major[j * m..(j + 1) * m];
            if j == 0 {
                for ((&xi, oi), ji) in x.iter().zip(out.iter_mut()).zip(col.iter_mut()) {
                    let res = self.kernel.eval_dual(xi, dual_params);
                    *oi = res.re;
                    *ji = res.eps;
                }
            } else {
                for (&xi, ji) in x.iter().zip(col.iter_mut()) {
                    *ji = self.kernel.eval_dual(xi, dual_params).eps;
                }
            }
            dual_params[j].eps = 0.0;
        }
        true
    }

    fn eval_jet2_into(&self, x: &[X], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = self.kernel.eval_jet2(xi, local_jets);
        }
        true
    }
}

/// Helper macro to define an inline [`DualComponent`] over any domain `X`
/// using a single generic formula over [`Scalar`](crate::autodiff::Scalar).
///
/// # Example
/// ```
/// use rslmfit::{Model, ParamLinearity, ParamSpec, dual_component};
///
/// let exp_decay = dual_component!(
///     "d_",
///     "Decay",
///     [
///         ParamSpec::new("amp", 1.0, ParamLinearity::Linear),
///         ParamSpec::new("rate", 0.5, ParamLinearity::Nonlinear).with_min(0.0),
///     ],
///     |x: f64, p| p[0] * (-p[1] * S::constant(x)).exp()
/// );
/// let model = Model::leaf(exp_decay.clone());
/// let params = model.make_params().unwrap();
/// let x: [f64; 5] = [0.0, 1.0, 2.0, 3.0, 4.0];
/// let y: Vec<f64> = x.iter().map(|&xi| 5.0 * (-0.3 * xi).exp()).collect();
///
/// let report = model.fit(&params, &x, &y).run().unwrap();
/// assert!((report.value(exp_decay.param("amp")).unwrap() - 5.0).abs() < 1e-6);
/// assert!((report.value(exp_decay.param("rate")).unwrap() - 0.3).abs() < 1e-6);
/// ```
#[macro_export]
macro_rules! dual_component {
    ($prefix:expr, $kind:expr, [$($spec:expr),* $(,)?], |$x:ident : $xty:ty, $p:ident| $body:expr) => {{
        #[derive(Debug)]
        struct InlineAnalyticKernel;
        impl $crate::component::AnalyticKernel<$xty> for InlineAnalyticKernel {
            fn eval_f64(&self, $x: $xty, $p: &[f64]) -> f64 {
                #[allow(dead_code)]
                type S = f64;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $body
            }
            fn eval_dual(&self, $x: $xty, $p: &[$crate::autodiff::Dual]) -> $crate::autodiff::Dual {
                #[allow(dead_code)]
                type S = $crate::autodiff::Dual;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $body
            }
            fn eval_jet2(&self, $x: $xty, $p: &[$crate::autodiff::Jet2]) -> $crate::autodiff::Jet2 {
                #[allow(dead_code)]
                type S = $crate::autodiff::Jet2;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $body
            }
        }
        $crate::component::DualComponent::<$xty, InlineAnalyticKernel>::new(
            $prefix,
            $kind,
            vec![$($spec),*],
            InlineAnalyticKernel,
        )
    }};
}

// ===========================================================================
// FdComponent: black-box f64 closure adapter with Forward, Central, or Ridders FD
// ===========================================================================

/// Finite-difference differentiation scheme for [`FdComponent`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FdMode {
    /// One-sided forward difference ($O(h)$, 1 extra evaluation per parameter).
    Forward,
    /// Symmetric central difference ($O(h^2)$, 2 extra evaluations per parameter; zero-alloc via tape scratch).
    #[default]
    Central,
    /// Ridders Richardson-extrapolated Neville table (up to $O(h^6)$ accuracy on noisy/stiff black-box functions).
    Ridders,
}

type BoxedEvalFn<X> = Arc<dyn Fn(&[X], &[f64], &mut [f64]) + Send + Sync>;

/// Black-box [`Component`] wrapping any `f64` evaluation closure with configurable
/// [`FdMode`] (`Forward`, `Central`, or `Ridders`).
#[derive(Clone)]
pub struct FdComponent<X = f64>
where
    X: Copy + Send + Sync + 'static,
{
    prefix: String,
    kind: &'static str,
    specs: Vec<ParamSpec>,
    eval_fn: BoxedEvalFn<X>,
    fd_mode: FdMode,
    step_scale: Option<f64>,
}

impl<X: Copy + Send + Sync + 'static> std::fmt::Debug for FdComponent<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdComponent")
            .field("prefix", &self.prefix)
            .field("kind", &self.kind)
            .field("n_params", &self.specs.len())
            .field("fd_mode", &self.fd_mode)
            .finish()
    }
}

impl<X: Copy + Send + Sync + 'static> FdComponent<X> {
    /// Create a new [`FdComponent`] wrapping a closure `eval_fn(x, local_params, out)`.
    ///
    /// Defaults to [`FdMode::Central`] finite-difference Jacobians.
    pub fn new(
        prefix: impl Into<String>,
        kind: &'static str,
        specs: Vec<ParamSpec>,
        eval_fn: impl Fn(&[X], &[f64], &mut [f64]) + Send + Sync + 'static,
    ) -> Self {
        Self {
            prefix: prefix.into(),
            kind,
            specs,
            eval_fn: Arc::new(eval_fn),
            fd_mode: FdMode::Central,
            step_scale: None,
        }
    }

    /// Select the finite-difference scheme ([`FdMode::Forward`], [`FdMode::Central`], or [`FdMode::Ridders`]).
    pub const fn with_fd_mode(mut self, mode: FdMode) -> Self {
        self.fd_mode = mode;
        self
    }

    /// Override the relative perturbation step size used for finite-difference differentiation.
    pub const fn with_step(mut self, relative_step: f64) -> Self {
        self.step_scale = Some(relative_step);
        self
    }

    /// Return the prefixed [`ParamId`] for a `local` parameter name.
    pub fn param(&self, local: &str) -> ParamId {
        ParamId::new(format!("{}{local}", self.prefix))
    }
}

impl<X: Copy + Send + Sync + 'static> Component<X> for FdComponent<X> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        self.kind
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn eval_into(&self, x: &[X], local_params: &[f64], out: &mut [f64]) {
        (self.eval_fn)(x, local_params, out);
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[X],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        // Always handle bound-aware FD directly when specs carry finite bounds or custom mode/step.
        let has_bounds = self
            .specs
            .iter()
            .any(|s| s.min.is_finite() || s.max.is_finite());
        if self.fd_mode == FdMode::Central && self.step_scale.is_none() && !has_bounds {
            return false;
        }
        let m = x.len();
        let k = local_params.len();
        (self.eval_fn)(x, local_params, out);
        if k == 0 || m == 0 {
            return true;
        }

        let valid_step = self.step_scale.filter(|s| s.is_finite() && *s > 0.0);
        let param_scale = |p0: f64, lo: f64, hi: f64| -> f64 {
            let mut floor = if lo.is_finite() && hi.is_finite() {
                (hi - lo).abs().clamp(1e-12, 1.0)
            } else {
                1.0
            };
            if lo.is_finite() && p0 > lo {
                floor = floor.min((p0 - lo).max(1e-12));
            }
            if hi.is_finite() && p0 < hi {
                floor = floor.min((hi - p0).max(1e-12));
            }
            p0.abs().max(floor)
        };

        let mut work = local_params.to_vec();
        match self.fd_mode {
            FdMode::Forward => {
                let eps = valid_step.unwrap_or_else(|| f64::EPSILON.sqrt());
                let mut fp = vec![0.0; m];
                for j in 0..k {
                    let p0 = work[j];
                    let (lo, hi) = (self.specs[j].min, self.specs[j].max);
                    let mut h = eps * param_scale(p0, lo, hi);
                    let dir: f64 = if hi.is_finite() && p0 + h > hi {
                        if lo.is_finite() {
                            h = h.min((p0 - lo).max(1e-15));
                        }
                        -1.0
                    } else {
                        1.0
                    };
                    work[j] = (dir * h + p0).clamp(lo, hi);
                    let actual_h = work[j] - p0;
                    if actual_h.abs() <= 0.0 {
                        jac_col_major[j * m..(j + 1) * m].fill(0.0);
                        work[j] = p0;
                        continue;
                    }
                    (self.eval_fn)(x, &work, &mut fp);
                    work[j] = p0;
                    let inv_h = 1.0 / actual_h;
                    let col = &mut jac_col_major[j * m..(j + 1) * m];
                    for ((jc, &fpi), &f0i) in col.iter_mut().zip(fp.iter()).zip(out.iter()) {
                        *jc = (fpi - f0i) * inv_h;
                    }
                }
            }
            FdMode::Central => {
                let eps = valid_step.unwrap_or_else(|| f64::EPSILON.cbrt());
                let mut fp = vec![0.0; m];
                let mut fm = vec![0.0; m];
                for j in 0..k {
                    let p0 = work[j];
                    let (lo, hi) = (self.specs[j].min, self.specs[j].max);
                    let h = eps * param_scale(p0, lo, hi);
                    let can_plus = !hi.is_finite() || p0 + h <= hi;
                    let can_minus = !lo.is_finite() || p0 - h >= lo;
                    let col = &mut jac_col_major[j * m..(j + 1) * m];
                    if can_plus && can_minus {
                        work[j] = p0 + h;
                        (self.eval_fn)(x, &work, &mut fp);
                        work[j] = p0 - h;
                        (self.eval_fn)(x, &work, &mut fm);
                        work[j] = p0;
                        let inv_2h = 0.5 / h;
                        for ((jc, &fpi), &fmi) in col.iter_mut().zip(fp.iter()).zip(fm.iter()) {
                            *jc = (fpi - fmi) * inv_2h;
                        }
                    } else {
                        let p_try = if can_plus {
                            p0 + h
                        } else if can_minus {
                            p0 - h
                        } else if hi - p0 >= p0 - lo {
                            hi
                        } else {
                            lo
                        };
                        let actual_h = p_try - p0;
                        if actual_h.abs() <= 0.0 {
                            col.fill(0.0);
                            continue;
                        }
                        work[j] = p_try;
                        (self.eval_fn)(x, &work, &mut fp);
                        work[j] = p0;
                        let inv_h = 1.0 / actual_h;
                        for ((jc, &fpi), &f0i) in col.iter_mut().zip(fp.iter()).zip(out.iter()) {
                            *jc = (fpi - f0i) * inv_h;
                        }
                    }
                }
            }
            FdMode::Ridders => {
                // 4-stage Ridders Neville-table extrapolation with contraction factor CON = 1.4
                const NTAB: usize = 4;
                const CON: f64 = 1.4;
                const CON2: f64 = CON * CON;
                const SAFE: f64 = 2.0;

                let base_eps = valid_step.unwrap_or(1e-2);
                let mut fp = vec![0.0; m];
                let mut fm = vec![0.0; m];
                let mut tabs = vec![[[0.0_f64; NTAB]; NTAB]; m];
                let mut best_err = vec![f64::INFINITY; m];

                for j in 0..k {
                    let p0 = work[j];
                    let (lo, hi) = (self.specs[j].min, self.specs[j].max);
                    let scale = param_scale(p0, lo, hi);
                    let mut hh = base_eps * scale;
                    let room_lo = if lo.is_finite() { p0 - lo } else { f64::INFINITY };
                    let room_hi = if hi.is_finite() { hi - p0 } else { f64::INFINITY };
                    let min_room = room_lo.min(room_hi);
                    let use_central = min_room > 1e-12 * scale;
                    if use_central && hh > 0.5 * min_room {
                        hh = 0.5 * min_room;
                    }
                    let one_sided_dir: f64 = if room_hi >= room_lo { 1.0 } else { -1.0 };
                    if !use_central {
                        let max_room = room_lo.max(room_hi);
                        if hh > 0.5 * max_room {
                            hh = 0.5 * max_room;
                        }
                    }
                    let col = &mut jac_col_major[j * m..(j + 1) * m];
                    if hh <= 0.0 {
                        col.fill(0.0);
                        continue;
                    }
                    best_err.fill(f64::INFINITY);

                    for stage in 0..NTAB {
                        if use_central {
                            work[j] = p0 + hh;
                            (self.eval_fn)(x, &work, &mut fp);
                            work[j] = p0 - hh;
                            (self.eval_fn)(x, &work, &mut fm);
                            work[j] = p0;

                            let inv_2h = 0.5 / hh;
                            for i in 0..m {
                                tabs[i][0][stage] = (fp[i] - fm[i]) * inv_2h;
                                if stage == 0 {
                                    col[i] = tabs[i][0][0];
                                }
                            }
                        } else {
                            work[j] = (one_sided_dir * hh + p0).clamp(lo, hi);
                            let actual_h = work[j] - p0;
                            (self.eval_fn)(x, &work, &mut fp);
                            work[j] = p0;
                            let inv_h = 1.0 / actual_h;
                            for i in 0..m {
                                tabs[i][0][stage] = (fp[i] - out[i]) * inv_h;
                                if stage == 0 {
                                    col[i] = tabs[i][0][0];
                                }
                            }
                        }

                        let mut fac = if use_central { CON2 } else { CON };
                        for r in 1..=stage {
                            let inv_fac = 1.0 / (fac - 1.0);
                            for i in 0..m {
                                let val = (fac * tabs[i][r - 1][stage] + -tabs[i][r - 1][stage - 1])
                                    * inv_fac;
                                tabs[i][r][stage] = val;
                                let err_t = (val - tabs[i][r - 1][stage])
                                    .abs()
                                    .max((val - tabs[i][r - 1][stage - 1]).abs());
                                if err_t <= best_err[i] {
                                    best_err[i] = err_t;
                                    col[i] = val;
                                }
                            }
                            fac *= if use_central { CON2 } else { CON };
                        }

                        // Stop contracting early if diagonal step degraded accuracy across all points
                        if stage > 0
                            && (0..m).all(|i| {
                                (tabs[i][stage][stage] - tabs[i][stage - 1][stage - 1]).abs()
                                    >= SAFE * best_err[i]
                            })
                        {
                            break;
                        }
                        hh /= CON;
                    }
                }
            }
        }
        true
    }
}

// ===========================================================================
// MapDomain: zero-alloc stack-chunked domain projection adapter
// ===========================================================================

/// Lifts a `Component<U>` into a `Component<X>` via a coordinate projection
/// `proj: Fn(X) -> U` (e.g. lifting a 1D `Gaussian` onto axis 0 of `X = [f64; 2]`).
///
/// Uses fixed stack chunks (`64` elements) so evaluation and Jacobian passes
/// perform **zero heap allocations** for components with up to 16 parameters
/// (gracefully allocating a temporary chunk buffer if $k > 16$).
#[derive(Clone)]
pub struct MapDomain<X, U, C, F>
where
    X: Copy + Send + Sync + 'static,
    U: Copy + Default + Send + Sync + 'static,
    C: Component<U>,
    F: Fn(X) -> U + Send + Sync + 'static,
{
    inner: C,
    proj: F,
    _marker: PhantomData<fn(X) -> U>,
}

impl<X, U, C, F> std::fmt::Debug for MapDomain<X, U, C, F>
where
    X: Copy + Send + Sync + 'static,
    U: Copy + Default + Send + Sync + 'static,
    C: Component<U>,
    F: Fn(X) -> U + Send + Sync + 'static,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MapDomain")
            .field("inner", &self.inner)
            .finish()
    }
}

impl<X, U, C, F> MapDomain<X, U, C, F>
where
    X: Copy + Send + Sync + 'static,
    U: Copy + Default + Send + Sync + 'static,
    C: Component<U>,
    F: Fn(X) -> U + Send + Sync + 'static,
{
    /// Wrap `inner` (`Component<U>`) by projecting each domain point `x: X` through `proj(x) -> U`.
    pub const fn new(inner: C, proj: F) -> Self {
        Self {
            inner,
            proj,
            _marker: PhantomData,
        }
    }

    /// Borrow the wrapped inner component.
    pub const fn inner(&self) -> &C {
        &self.inner
    }
}

const MAP_CHUNK: usize = 64;

impl<X, U, C, F> Component<X> for MapDomain<X, U, C, F>
where
    X: Copy + Send + Sync + 'static,
    U: Copy + Default + Send + Sync + 'static,
    C: Component<U>,
    F: Fn(X) -> U + Send + Sync + 'static,
{
    fn prefix(&self) -> &str {
        self.inner.prefix()
    }

    fn kind_name(&self) -> &'static str {
        self.inner.kind_name()
    }

    fn param_specs(&self) -> &[ParamSpec] {
        self.inner.param_specs()
    }

    fn derived_specs(&self) -> &[DerivedSpec] {
        self.inner.derived_specs()
    }

    fn bound_derived_specs(&self) -> Vec<BoundDerivedSpec> {
        self.inner.bound_derived_specs()
    }

    fn guess(&self, x: &[X], y: &[f64], params: &mut Parameters) {
        let u_vec: Vec<U> = x.iter().map(|&xi| (self.proj)(xi)).collect();
        self.inner.guess(&u_vec, y, params);
    }

    fn eval_into(&self, x: &[X], local_params: &[f64], out: &mut [f64]) {
        let mut u_buf = [U::default(); MAP_CHUNK];
        for (xc, oc) in x.chunks(MAP_CHUNK).zip(out.chunks_mut(MAP_CHUNK)) {
            let len = xc.len();
            for (u_slot, &xi) in u_buf[..len].iter_mut().zip(xc.iter()) {
                *u_slot = (self.proj)(xi);
            }
            self.inner.eval_into(&u_buf[..len], local_params, oc);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[X],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let k = local_params.len();
        let mut u_buf = [U::default(); MAP_CHUNK];
        let mut stack_j = [0.0_f64; MAP_CHUNK * 16];
        let mut heap_j: Vec<f64>;
        let j_buf: &mut [f64] = if k <= 16 {
            &mut stack_j[..MAP_CHUNK * k]
        } else {
            heap_j = vec![0.0_f64; MAP_CHUNK * k];
            &mut heap_j
        };
        let mut offset = 0_usize;

        for (xc, oc) in x.chunks(MAP_CHUNK).zip(out.chunks_mut(MAP_CHUNK)) {
            let len = xc.len();
            for (u_slot, &xi) in u_buf[..len].iter_mut().zip(xc.iter()) {
                *u_slot = (self.proj)(xi);
            }
            let ok = self.inner.eval_and_jacobian_into(
                &u_buf[..len],
                local_params,
                oc,
                &mut j_buf[..len * k],
            );
            if !ok {
                return false;
            }
            for col in 0..k {
                let dst = &mut jac_col_major[col * m + offset..col * m + offset + len];
                let src = &j_buf[col * len..(col + 1) * len];
                dst.copy_from_slice(src);
            }
            offset += len;
        }
        true
    }

    fn eval_jet2_into(&self, x: &[X], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let mut u_buf = [U::default(); MAP_CHUNK];
        for (xc, oc) in x.chunks(MAP_CHUNK).zip(out.chunks_mut(MAP_CHUNK)) {
            let len = xc.len();
            for (u_slot, &xi) in u_buf[..len].iter_mut().zip(xc.iter()) {
                *u_slot = (self.proj)(xi);
            }
            if !self.inner.eval_jet2_into(&u_buf[..len], local_jets, oc) {
                return false;
            }
        }
        true
    }
}

// ===========================================================================
// FixedCurve: Zero-parameter fixed template / PCHIP interpolated component
// ===========================================================================

/// Out-of-range behavior for [`FixedCurve::from_xy`] interpolated reference curves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Extrapolation {
    /// Clamp out-of-range coordinates to the nearest endpoint value (`y[0]` or `y[n - 1]`)
    /// with zero derivative outside `[x[0], x[n - 1]]`.
    #[default]
    Clamp,
    /// Return `0.0` strictly outside `[x[0], x[n - 1]]` (recommended for compactly-supported
    /// empirical instrumental response kernels in [`Model::convolve`](crate::expr::Model::convolve)).
    Zero,
    /// Extrapolate linearly beyond the endpoints using the Fritsch–Carlson endpoint slopes.
    Linear,
}

/// Precomputed Fritsch–Carlson (1980) monotone piecewise cubic Hermite interpolation table.
#[derive(Debug, Clone)]
struct PchipTable {
    x: Vec<f64>,
    y: Vec<f64>,
    /// Monotone nodal derivatives $d_k = f'(x_k)$.
    d: Vec<f64>,
    extrapolation: Extrapolation,
}

impl PchipTable {
    /// Build a monotone Fritsch–Carlson cubic Hermite interpolant over strictly ascending `x_ref`.
    ///
    /// Reference: Fritsch, F. N., & Carlson, R. E. (1980), *"Monotone piecewise cubic
    /// interpolation"*, *SIAM J. Numer. Anal.* 17(2), 238–246 (<https://doi.org/10.1137/0717021>).
    fn new(x_ref: &[f64], y_ref: &[f64], extrapolation: Extrapolation) -> Result<Self> {
        let n = x_ref.len();
        if n != y_ref.len() {
            return Err(FitError::LengthMismatch {
                field: "y_ref",
                expected: n,
                got: y_ref.len(),
            });
        }
        if n < 2 {
            return Err(FitError::InvalidConfig(
                "FixedCurve::from_xy requires at least 2 reference points",
            ));
        }
        if x_ref.iter().any(|v| !v.is_finite()) || y_ref.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("x_ref or y_ref"));
        }
        for w in x_ref.windows(2) {
            if w[1] <= w[0] {
                return Err(FitError::InvalidConfig(
                    "FixedCurve::from_xy requires strictly increasing x_ref coordinates",
                ));
            }
        }

        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for k in 0..(n - 1) {
            let hk = x_ref[k + 1] - x_ref[k];
            h.push(hk);
            delta.push((y_ref[k + 1] - y_ref[k]) / hk);
        }

        let mut d = vec![0.0_f64; n];
        if n == 2 {
            d[0] = delta[0];
            d[1] = delta[0];
        } else {
            // Interior Brodlie weighted harmonic mean (Fritsch & Carlson 1980)
            for k in 1..(n - 1) {
                let d_prev = delta[k - 1];
                let d_curr = delta[k];
                if d_prev * d_curr > 0.0 {
                    let w1 = 2.0f64 * h[k] + h[k - 1];
                    let w2 = 2.0f64 * h[k - 1] + h[k];
                    d[k] = (w1 + w2) / ((w1 / d_prev) + (w2 / d_curr));
                } else {
                    d[k] = 0.0;
                }
            }
            d[0] = pchip_endpoint_slope(h[0], h[1], delta[0], delta[1]);
            d[n - 1] = pchip_endpoint_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
        }

        Ok(Self {
            x: x_ref.to_vec(),
            y: y_ref.to_vec(),
            d,
            extrapolation,
        })
    }

    /// Evaluate `(f(u), f'(u), f''(u))` at `u` in $O(\log N)$ via binary search.
    #[inline]
    fn eval_val_d1_d2(&self, u: f64) -> (f64, f64, f64) {
        if !u.is_finite() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let n = self.x.len();
        let x0 = self.x[0];
        let xn = self.x[n - 1];
        if u < x0 {
            return match self.extrapolation {
                Extrapolation::Clamp => (self.y[0], 0.0, 0.0),
                Extrapolation::Zero => (0.0, 0.0, 0.0),
                Extrapolation::Linear => (self.d[0] * (u - x0) + self.y[0], self.d[0], 0.0),
            };
        }
        if u > xn {
            return match self.extrapolation {
                Extrapolation::Clamp => (self.y[n - 1], 0.0, 0.0),
                Extrapolation::Zero => (0.0, 0.0, 0.0),
                Extrapolation::Linear => {
                    let dn = self.d[n - 1];
                    (dn * (u - xn) + self.y[n - 1], dn, 0.0)
                }
            };
        }
        // Binary search for interval x[k] <= u <= x[k + 1]
        let pos = self.x.partition_point(|&xk| xk <= u);
        let k = pos.saturating_sub(1).min(n - 2);
        let hk = self.x[k + 1] - self.x[k];
        let s = u - self.x[k];
        let t = s / hk;
        // Cubic Hermite polynomial in local variable t = (u - x_k) / h_k in [0, 1]:
        // p(t) = y_k + (h_k d_k) t + c2 t^2 + c3 t^3
        let y0 = self.y[k];
        let dy = self.y[k + 1] - y0;
        let hd0 = hk * self.d[k];
        let hd1 = hk * self.d[k + 1];
        let c2 = 3.0f64 * dy + -(2.0f64 * hd0 + hd1);
        let c3 = (-2.0f64) * dy + hd0 + hd1;

        let val = t * (t * (t * c3 + c2) + hd0) + y0;
        let d1 = (t * ((3.0 * c3) * t + 2.0 * c2) + hd0) / hk;
        let d2 = ((6.0 * c3) * t + 2.0 * c2) / (hk * hk);
        (val, d1, d2)
    }
}

#[inline]
fn pchip_endpoint_slope(h1: f64, h2: f64, del1: f64, del2: f64) -> f64 {
    let d = (h1 * -del2 + (2.0f64 * h1 + h2) * del1) / (h1 + h2);
    if d * del1 <= 0.0 {
        0.0
    } else if (del1 * del2 <= 0.0) && (d.abs() > 3.0 * del1.abs()) {
        3.0 * del1
    } else {
        d
    }
}

/// Zero-parameter [`Component<X>`] evaluating a fixed user function $g(x)$ or
/// monotone cubic Hermite interpolated reference table ([`FixedCurve::from_xy`]).
///
/// Composes directly in model algebra (e.g. `amp * Model::leaf(FixedCurve::new(...)) + bkg`
/// or as an empirical IRF kernel in [`Model::convolve`](crate::expr::Model::convolve) or
/// reference spectrum in [`Model::warp_x`](crate::expr::Model::warp_x)) with zero free
/// parameters and exact `f64`/`Dual`/`Jet2` evaluation.
#[derive(Clone)]
pub struct FixedCurve<X: Copy + Send + Sync + 'static = f64> {
    prefix: String,
    eval_fn: Arc<dyn Fn(X) -> f64 + Send + Sync>,
    pchip: Option<Arc<PchipTable>>,
}

impl<X: Copy + Send + Sync + 'static> std::fmt::Debug for FixedCurve<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FixedCurve")
            .field("prefix", &self.prefix)
            .field("is_interpolated", &self.pchip.is_some())
            .finish_non_exhaustive()
    }
}

impl<X: Copy + Send + Sync + 'static> FixedCurve<X> {
    /// Create a new zero-parameter [`FixedCurve`] component with the given `prefix` and `eval_fn`.
    pub fn new(
        prefix: impl Into<String>,
        eval_fn: impl Fn(X) -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self {
            prefix: prefix.into(),
            eval_fn: Arc::new(eval_fn),
            pchip: None,
        }
    }
}

impl FixedCurve<f64> {
    /// Build a zero-parameter [`FixedCurve<f64>`] from sampled `(x_ref, y_ref)` reference data
    /// using monotone Fritsch–Carlson piecewise cubic Hermite interpolation (PCHIP).
    ///
    /// Preserves positivity and monotonicity between knots without Runge/Gibbs overshoot,
    /// and provides exact analytical 1st and 2nd coordinate derivatives for
    /// [`Model::warp_x`](crate::expr::Model::warp_x) and [`OdrBuilder`](crate::odr::OdrBuilder).
    ///
    /// ## References
    /// - Fritsch, F. N., & Carlson, R. E. (1980). *"Monotone piecewise cubic interpolation."*
    ///   *SIAM J. Numer. Anal.* 17(2), 238–246 (<https://doi.org/10.1137/0717021>).
    pub fn from_xy(
        prefix: impl Into<String>,
        x_ref: &[f64],
        y_ref: &[f64],
        extrapolation: Extrapolation,
    ) -> Result<Self> {
        let table = Arc::new(PchipTable::new(x_ref, y_ref, extrapolation)?);
        let tbl_for_fn = Arc::clone(&table);
        Ok(Self {
            prefix: prefix.into(),
            eval_fn: Arc::new(move |u: f64| tbl_for_fn.eval_val_d1_d2(u).0),
            pchip: Some(table),
        })
    }

    /// Evaluate `(value, df/dx, d2f/dx2)` when this [`FixedCurve<f64>`] was constructed via
    /// [`FixedCurve::from_xy`], returning `None` for arbitrary closure-backed curves.
    pub fn eval_pchip_derivatives(&self, x: f64) -> Option<(f64, f64, f64)> {
        self.pchip.as_ref().map(|t| t.eval_val_d1_d2(x))
    }
}

impl<X: Copy + Send + Sync + 'static> Component<X> for FixedCurve<X> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "FixedCurve"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &[]
    }

    fn eval_into(&self, x: &[X], _local_params: &[f64], out: &mut [f64]) {
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = (self.eval_fn)(xi);
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[X],
        _local_params: &[f64],
        out: &mut [f64],
        _jac_col_major: &mut [f64],
    ) -> bool {
        self.eval_into(x, &[], out);
        true
    }

    fn eval_jet2_into(&self, x: &[X], _local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        for (&xi, oi) in x.iter().zip(out.iter_mut()) {
            *oi = Jet2::constant((self.eval_fn)(xi));
        }
        true
    }

    fn eval_x_deriv_into(
        &self,
        x: &[X],
        _local_params: &[f64],
        out: &mut [f64],
        df_dx_out: &mut [f64],
    ) -> bool {
        let Some(ref tbl) = self.pchip else {
            return false;
        };
        // Safe static dispatch when X == f64 (the only type that can construct `pchip: Some(...)`).
        if std::any::TypeId::of::<X>() != std::any::TypeId::of::<f64>() {
            return false;
        }
        for ((xi_ref, oi), di) in x.iter().zip(out.iter_mut()).zip(df_dx_out.iter_mut()) {
            let any_ref: &dyn std::any::Any = xi_ref;
            let Some(&u) = any_ref.downcast_ref::<f64>() else {
                return false;
            };
            let (v, d1, _) = tbl.eval_val_d1_d2(u);
            *oi = v;
            *di = d1;
        }
        true
    }
}
