//! Composable algebraic [`Model<X = f64>`] expression DAG with `+`, `-`, `*`, `/`
//! operator overloading and iterator summation.

use std::collections::BTreeMap;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};
use std::sync::Arc;

use crate::autodiff::Jet2;
use crate::component::{Component, ParamSpec};
use crate::error::Result;
use crate::params::{Parameter, Parameters};
use crate::solver::FitBuilder;
use crate::tape::{CompiledModel, EvalScratch};

/// Binary algebraic operation between two sub-models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// Pointwise addition `lhs + rhs`.
    Add,
    /// Pointwise subtraction `lhs - rhs`.
    Sub,
    /// Pointwise multiplication `lhs * rhs`.
    Mul,
    /// Pointwise division `lhs / rhs`.
    Div,
}

/// Internal expression tree node for [`Model`].
#[derive(Debug)]
pub enum ExprNode<X = f64>
where
    X: Copy + Send + Sync + 'static,
{
    /// Leaf component node.
    Leaf(Arc<dyn Component<X>>),
    /// Pointwise negation `-inner`.
    Neg(Arc<Self>),
    /// Binary algebraic combination of two sub-expressions.
    Binary {
        /// Binary operator applied pointwise.
        op: BinaryOp,
        /// Left-hand operand expression.
        lhs: Arc<Self>,
        /// Right-hand operand expression.
        rhs: Arc<Self>,
    },
}

/// Composable, cloneable, thread-safe algebraic model expression over domain `X`.
///
/// Supports arbitrary inline operator algebra (`a + b + c`, `env * (p1 + p2) + bkg`)
/// as well as dynamic runtime loops (`model += peak`) and `Iterator::sum()`.
#[derive(Debug)]
pub struct Model<X = f64>
where
    X: Copy + Send + Sync + 'static,
{
    pub(crate) root: Arc<ExprNode<X>>,
}

impl<X: Copy + Send + Sync + 'static> Clone for Model<X> {
    fn clone(&self) -> Self {
        Self {
            root: Arc::clone(&self.root),
        }
    }
}

impl<X: Copy + Send + Sync + 'static> Model<X> {
    /// Wrap any [`Component<X>`] into a [`Model<X>`].
    pub fn leaf<C: Component<X>>(component: C) -> Self {
        Self {
            root: Arc::new(ExprNode::Leaf(Arc::new(component))),
        }
    }

    /// Collect all leaf components in left-to-right traversal order.
    pub fn leaves(&self) -> Vec<Arc<dyn Component<X>>> {
        let mut out = Vec::new();
        collect_leaves(&self.root, &mut out);
        out
    }

    /// Build a [`Parameters`] table populated with default values and bounds
    /// from every distinct leaf component in this model.
    pub fn make_params(&self) -> Result<Parameters> {
        let mut params = Parameters::new();
        let mut seen_ptrs: Vec<*const ()> = Vec::new();
        for leaf in self.leaves() {
            let ptr = Arc::as_ptr(&leaf).cast::<()>();
            if seen_ptrs.contains(&ptr) {
                continue;
            }
            seen_ptrs.push(ptr);
            let prefix = leaf.prefix();
            for spec in leaf.param_specs() {
                let mut p = Parameter::new(format!("{prefix}{}", spec.name), spec.default);
                p.bounds(spec.min, spec.max)?;
                params.insert(p)?;
            }
        }
        Ok(params)
    }

    /// Run each distinct leaf component's initial-parameter `.guess(x, y, params)` hook.
    pub fn guess(&self, x: &[X], y: &[f64], params: &mut Parameters) {
        let mut seen_ptrs: Vec<*const ()> = Vec::new();
        for leaf in self.leaves() {
            let ptr = Arc::as_ptr(&leaf).cast::<()>();
            if seen_ptrs.contains(&ptr) {
                continue;
            }
            seen_ptrs.push(ptr);
            leaf.guess(x, y, params);
        }
    }

    /// Compile this model and its [`Parameters`] into a flat, zero-allocation
    /// [`CompiledModel<X>`] bytecode tape.
    pub fn compile(&self, params: &Parameters) -> Result<CompiledModel<X>> {
        CompiledModel::compile(self, params)
    }

    /// Convenience one-shot evaluation at `x` using exact physical values in `params`.
    pub fn eval(&self, params: &Parameters, x: &[X]) -> Result<Vec<f64>> {
        let mut raw = params.clone();
        for name in raw.names() {
            if let Ok(p) = raw.get_mut(name.as_str()) {
                if !p.value.is_finite() {
                    return Err(crate::error::FitError::NonFiniteInput("parameter value"));
                }
                if p.tie.is_none() && (p.value < p.min || p.value > p.max) {
                    return Err(crate::error::FitError::InvalidBounds {
                        name: name.clone(),
                        min: p.min,
                        max: p.max,
                    });
                }
                if p.tie.is_none() {
                    p.min = f64::NEG_INFINITY;
                    p.max = f64::INFINITY;
                }
            }
        }
        let compiled = self.compile(&raw)?;
        let mut scratch = EvalScratch::new(&compiled, x.len());
        let values = compiled.eval(&mut scratch, x, compiled.initial_phi())?;
        Ok(values.to_vec())
    }

    /// Evaluate every leaf component individually at `x` using exact physical values
    /// in `params`, keyed by component prefix.
    pub fn eval_components(
        &self,
        params: &Parameters,
        x: &[X],
    ) -> Result<BTreeMap<String, Vec<f64>>> {
        let mut raw = params.clone();
        for name in raw.names() {
            if let Ok(p) = raw.get_mut(name.as_str()) {
                if !p.value.is_finite() {
                    return Err(crate::error::FitError::NonFiniteInput("parameter value"));
                }
                if p.tie.is_none() && (p.value < p.min || p.value > p.max) {
                    return Err(crate::error::FitError::InvalidBounds {
                        name: name.clone(),
                        min: p.min,
                        max: p.max,
                    });
                }
                if p.tie.is_none() {
                    p.min = f64::NEG_INFINITY;
                    p.max = f64::INFINITY;
                }
            }
        }
        let compiled = self.compile(&raw)?;
        let mut scratch = EvalScratch::new(&compiled, x.len());
        compiled.eval_components(&mut scratch, x, compiled.initial_phi())
    }

    /// Start configuring a fit of this model to `(x, y)` data.
    pub fn fit<'a>(&self, params: &'a Parameters, x: &'a [X], y: &'a [f64]) -> FitBuilder<'a, X> {
        FitBuilder::new(self.clone(), params, x, y)
    }
}

fn collect_leaves<X: Copy + Send + Sync + 'static>(
    node: &ExprNode<X>,
    out: &mut Vec<Arc<dyn Component<X>>>,
) {
    match node {
        ExprNode::Leaf(c) => out.push(Arc::clone(c)),
        ExprNode::Neg(inner) => collect_leaves(inner, out),
        ExprNode::Binary { lhs, rhs, .. } => {
            collect_leaves(lhs, out);
            collect_leaves(rhs, out);
        }
    }
}

// ===========================================================================
// Algebraic Operators on Model<X>
// ===========================================================================

impl<X: Copy + Send + Sync + 'static> Neg for Model<X> {
    type Output = Self;
    fn neg(self) -> Self::Output {
        Self {
            root: Arc::new(ExprNode::Neg(self.root)),
        }
    }
}

impl<X: Copy + Send + Sync + 'static, R: Into<Self>> Add<R> for Model<X> {
    type Output = Self;
    fn add(self, rhs: R) -> Self::Output {
        Self {
            root: Arc::new(ExprNode::Binary {
                op: BinaryOp::Add,
                lhs: self.root,
                rhs: rhs.into().root,
            }),
        }
    }
}

impl<X: Copy + Send + Sync + 'static, R: Into<Self>> AddAssign<R> for Model<X> {
    fn add_assign(&mut self, rhs: R) {
        self.root = Arc::new(ExprNode::Binary {
            op: BinaryOp::Add,
            lhs: Arc::clone(&self.root),
            rhs: rhs.into().root,
        });
    }
}

impl<X: Copy + Send + Sync + 'static, R: Into<Self>> Sub<R> for Model<X> {
    type Output = Self;
    fn sub(self, rhs: R) -> Self::Output {
        Self {
            root: Arc::new(ExprNode::Binary {
                op: BinaryOp::Sub,
                lhs: self.root,
                rhs: rhs.into().root,
            }),
        }
    }
}

impl<X: Copy + Send + Sync + 'static, R: Into<Self>> SubAssign<R> for Model<X> {
    fn sub_assign(&mut self, rhs: R) {
        self.root = Arc::new(ExprNode::Binary {
            op: BinaryOp::Sub,
            lhs: Arc::clone(&self.root),
            rhs: rhs.into().root,
        });
    }
}

impl<X: Copy + Send + Sync + 'static, R: Into<Self>> Mul<R> for Model<X> {
    type Output = Self;
    fn mul(self, rhs: R) -> Self::Output {
        Self {
            root: Arc::new(ExprNode::Binary {
                op: BinaryOp::Mul,
                lhs: self.root,
                rhs: rhs.into().root,
            }),
        }
    }
}

impl<X: Copy + Send + Sync + 'static, R: Into<Self>> Div<R> for Model<X> {
    type Output = Self;
    fn div(self, rhs: R) -> Self::Output {
        Self {
            root: Arc::new(ExprNode::Binary {
                op: BinaryOp::Div,
                lhs: self.root,
                rhs: rhs.into().root,
            }),
        }
    }
}

struct ZeroLeaf<X>(std::marker::PhantomData<fn(X)>);

impl<X> std::fmt::Debug for ZeroLeaf<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ZeroLeaf")
    }
}

impl<X: Copy + Send + Sync + 'static> Component<X> for ZeroLeaf<X> {
    fn prefix(&self) -> &str {
        ""
    }
    fn kind_name(&self) -> &'static str {
        "Zero"
    }
    fn param_specs(&self) -> &[ParamSpec] {
        &[]
    }
    fn eval_into(&self, _x: &[X], _local_params: &[f64], out: &mut [f64]) {
        out.fill(0.0);
    }
    fn eval_and_jacobian_into(
        &self,
        _x: &[X],
        _local_params: &[f64],
        out: &mut [f64],
        _jac_col_major: &mut [f64],
    ) -> bool {
        out.fill(0.0);
        true
    }
    fn eval_jet2_into(&self, _x: &[X], _local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        out.fill(Jet2::constant(0.0));
        true
    }
}

/// Zero-parameter constant scalar leaf used by `From<f64> for Model<X>` and `Model::constant`.
struct FixedScalar<X: Copy + Send + Sync + 'static> {
    prefix: String,
    value: f64,
    _marker: std::marker::PhantomData<X>,
}

impl<X: Copy + Send + Sync + 'static> std::fmt::Debug for FixedScalar<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FixedScalar")
            .field("value", &self.value)
            .finish()
    }
}

impl<X: Copy + Send + Sync + 'static> FixedScalar<X> {
    fn new(value: f64) -> Self {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            prefix: format!("__const_{id}_"),
            value,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<X: Copy + Send + Sync + 'static> Component<X> for FixedScalar<X> {
    fn prefix(&self) -> &str {
        &self.prefix
    }
    fn kind_name(&self) -> &'static str {
        "FixedScalar"
    }
    fn param_specs(&self) -> &[ParamSpec] {
        &[]
    }
    fn eval_into(&self, _x: &[X], _local_params: &[f64], out: &mut [f64]) {
        out.fill(self.value);
    }
    fn eval_and_jacobian_into(
        &self,
        _x: &[X],
        _local_params: &[f64],
        out: &mut [f64],
        _jac_col_major: &mut [f64],
    ) -> bool {
        out.fill(self.value);
        true
    }
    fn eval_jet2_into(&self, _x: &[X], _local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        out.fill(Jet2::constant(self.value));
        true
    }
}

impl<X: Copy + Send + Sync + 'static> Model<X> {
    /// Construct a zero-parameter constant model $f(x) = c$.
    pub fn constant(value: f64) -> Self {
        Self::leaf(FixedScalar::new(value))
    }
}

impl<X: Copy + Send + Sync + 'static> From<f64> for Model<X> {
    fn from(value: f64) -> Self {
        Self::constant(value)
    }
}

impl<X: Copy + Send + Sync + 'static> Add<Model<X>> for f64 {
    type Output = Model<X>;
    fn add(self, rhs: Model<X>) -> Model<X> {
        Model::constant(self) + rhs
    }
}

impl<X: Copy + Send + Sync + 'static> Sub<Model<X>> for f64 {
    type Output = Model<X>;
    fn sub(self, rhs: Model<X>) -> Model<X> {
        Model::constant(self) - rhs
    }
}

impl<X: Copy + Send + Sync + 'static> Mul<Model<X>> for f64 {
    type Output = Model<X>;
    fn mul(self, rhs: Model<X>) -> Model<X> {
        Model::constant(self) * rhs
    }
}

impl<X: Copy + Send + Sync + 'static> Div<Model<X>> for f64 {
    type Output = Model<X>;
    fn div(self, rhs: Model<X>) -> Model<X> {
        Model::constant(self) / rhs
    }
}

/// 1D numerical convolution component $(f * k)(x) = \int_{-W}^{W} f(x - u) k(u)\,du$
/// evaluated via composite Simpson (odd `n_points`) or trapezoidal quadrature with
/// exact analytical chain-rule Jacobians over both signal and kernel parameters.
#[derive(Debug, Clone)]
struct Convolve1D {
    prefix: String,
    signal_compiled: CompiledModel<f64>,
    kernel_compiled: CompiledModel<f64>,
    specs: Vec<ParamSpec>,
    sig_param_map: Vec<usize>,
    ker_param_map: Vec<usize>,
    u_grid: Vec<f64>,
    weights: Vec<f64>,
}

impl Convolve1D {
    fn new(signal: Model<f64>, kernel: Model<f64>, half_width: f64, n_points: usize) -> Result<Self> {
        if !half_width.is_finite() || half_width <= 0.0 {
            return Err(crate::error::FitError::InvalidConfig(
                "Model::convolve requires finite half_width > 0",
            ));
        }
        if n_points < 3 {
            return Err(crate::error::FitError::InvalidConfig(
                "Model::convolve requires n_points >= 3",
            ));
        }

        // Build unconstrained internal compiled models for signal and kernel
        let mut sig_params = signal.make_params()?;
        for name in sig_params.names() {
            if let Ok(p) = sig_params.get_mut(name.as_str()) {
                p.min = f64::NEG_INFINITY;
                p.max = f64::INFINITY;
                p.vary = true;
                p.tie = None;
            }
        }
        let signal_compiled = signal.compile(&sig_params)?;

        let mut ker_params = kernel.make_params()?;
        for name in ker_params.names() {
            if let Ok(p) = ker_params.get_mut(name.as_str()) {
                p.min = f64::NEG_INFINITY;
                p.max = f64::INFINITY;
                p.vary = true;
                p.tie = None;
            }
        }
        let kernel_compiled = kernel.compile(&ker_params)?;

        // Merge parameter specs preserving original full names (prefix = "")
        let mut specs: Vec<ParamSpec> = Vec::new();
        let mut name_to_slot: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();

        let mut push_model_specs = |m: &Model<f64>, compiled: &CompiledModel<f64>| -> Vec<usize> {
            let mut map = vec![0_usize; compiled.n_free()];
            // Build lookup from full name -> ParamSpec
            let mut spec_by_name: std::collections::HashMap<String, ParamSpec> =
                std::collections::HashMap::new();
            for leaf in m.leaves() {
                let pfx = leaf.prefix();
                for sp in leaf.param_specs() {
                    let full = format!("{pfx}{}", sp.name);
                    let leaked: &'static str = Box::leak(full.clone().into_boxed_str());
                    let mut cloned = *sp;
                    cloned.name = leaked;
                    // Inside a convolution, parameters are generally nonlinear unless proven otherwise
                    cloned.linearity = crate::component::ParamLinearity::Nonlinear;
                    spec_by_name.entry(full).or_insert(cloned);
                }
            }
            for (free_i, &param_idx) in compiled.mapping.free_to_param.iter().enumerate() {
                let full_name = &compiled.mapping.names[param_idx];
                let slot = if let Some(&existing) = name_to_slot.get(full_name) {
                    existing
                } else {
                    let s = specs.len();
                    let sp = spec_by_name[full_name];
                    specs.push(sp);
                    name_to_slot.insert(full_name.clone(), s);
                    s
                };
                map[free_i] = slot;
            }
            map
        };

        let sig_param_map = push_model_specs(&signal, &signal_compiled);
        let ker_param_map = push_model_specs(&kernel, &kernel_compiled);

        // Quadrature grid on [-half_width, +half_width]
        let du = (2.0 * half_width) / ((n_points - 1) as f64);
        let u_grid: Vec<f64> = (0..n_points)
            .map(|q| du.mul_add(q as f64, -half_width))
            .collect();
        let mut weights = vec![du; n_points];
        if n_points % 2 == 1 {
            // Composite Simpson's rule
            for (q, w) in weights.iter_mut().enumerate() {
                *w = if q == 0 || q == n_points - 1 {
                    du / 3.0
                } else if q % 2 == 1 {
                    4.0 * du / 3.0
                } else {
                    2.0 * du / 3.0
                };
            }
        } else {
            // Composite trapezoidal rule
            weights[0] = 0.5 * du;
            weights[n_points - 1] = 0.5 * du;
        }

        Ok(Self {
            prefix: String::new(),
            signal_compiled,
            kernel_compiled,
            specs,
            sig_param_map,
            ker_param_map,
            u_grid,
            weights,
        })
    }
}

impl Component<f64> for Convolve1D {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Convolve1D"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn eval_into(&self, x: &[f64], local_params: &[f64], out: &mut [f64]) {
        let m = x.len();
        out.fill(0.0);
        if m == 0 {
            return;
        }
        let sig_p: Vec<f64> = self.sig_param_map.iter().map(|&s| local_params[s]).collect();
        let ker_p: Vec<f64> = self.ker_param_map.iter().map(|&s| local_params[s]).collect();

        let mut ker_sc = EvalScratch::new(&self.kernel_compiled, self.u_grid.len());
        let Ok(k_vals) = self.kernel_compiled.eval(&mut ker_sc, &self.u_grid, &ker_p) else {
            out.fill(f64::NAN);
            return;
        };
        let k_vals = k_vals.to_vec();

        let mut sig_sc = EvalScratch::new(&self.signal_compiled, m);
        let mut x_shifted = vec![0.0_f64; m];
        for (q, &uq) in self.u_grid.iter().enumerate() {
            let wk = self.weights[q] * k_vals[q];
            if wk == 0.0 {
                continue;
            }
            for (dst, &xi) in x_shifted.iter_mut().zip(x.iter()) {
                *dst = xi - uq;
            }
            let Ok(f_vals) = self.signal_compiled.eval(&mut sig_sc, &x_shifted, &sig_p) else {
                out.fill(f64::NAN);
                return;
            };
            for (oi, &fi) in out.iter_mut().zip(f_vals.iter()) {
                *oi = wk.mul_add(fi, *oi);
            }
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
        let n_q = self.u_grid.len();
        out.fill(0.0);
        jac_col_major.fill(0.0);
        if m == 0 {
            return true;
        }
        let sig_p: Vec<f64> = self.sig_param_map.iter().map(|&s| local_params[s]).collect();
        let ker_p: Vec<f64> = self.ker_param_map.iter().map(|&s| local_params[s]).collect();

        let mut ker_sc = EvalScratch::new(&self.kernel_compiled, n_q);
        let Ok((k_vals, k_jac)) = self
            .kernel_compiled
            .eval_and_jacobian(&mut ker_sc, &self.u_grid, &ker_p)
        else {
            return false;
        };
        let k_vals = k_vals.to_vec();
        let k_jac = k_jac.to_vec();

        let mut sig_sc = EvalScratch::new(&self.signal_compiled, m);
        let mut x_shifted = vec![0.0_f64; m];
        for (q, &uq) in self.u_grid.iter().enumerate() {
            let wq = self.weights[q];
            let kq = k_vals[q];
            for (dst, &xi) in x_shifted.iter_mut().zip(x.iter()) {
                *dst = xi - uq;
            }
            let Ok((f_vals, f_jac)) = self
                .signal_compiled
                .eval_and_jacobian(&mut sig_sc, &x_shifted, &sig_p)
            else {
                return false;
            };
            let wk = wq * kq;
            for i in 0..m {
                out[i] = wk.mul_add(f_vals[i], out[i]);
            }
            for (s_col, &slot) in self.sig_param_map.iter().enumerate() {
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                let src = &f_jac[s_col * m..(s_col + 1) * m];
                for i in 0..m {
                    dst[i] = wk.mul_add(src[i], dst[i]);
                }
            }
            for (k_col, &slot) in self.ker_param_map.iter().enumerate() {
                let w_dk = wq * k_jac[k_col * n_q + q];
                if w_dk == 0.0 {
                    continue;
                }
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                for i in 0..m {
                    dst[i] = w_dk.mul_add(f_vals[i], dst[i]);
                }
            }
        }
        true
    }
}

impl Model<f64> {
    /// Convolve this 1D signal model with an instrumental response `kernel` model:
    /// $(f * k)(x) = \int_{-\text{half\_width}}^{+\text{half\_width}} f(x - u) \, k(u)\,du$,
    /// using composite Simpson quadrature (`n_points` odd, $\ge 3$) or trapezoidal rule
    /// (`n_points` even, $\ge 4$) with exact analytical Jacobians over all signal and
    /// kernel parameters.
    pub fn convolve(
        self,
        kernel: Self,
        half_width: f64,
        n_points: usize,
    ) -> Result<Self> {
        let comp = Convolve1D::new(self, kernel, half_width, n_points)?;
        Ok(Self::leaf(comp))
    }
}

impl<X: Copy + Send + Sync + 'static> std::iter::Sum for Model<X> {
    fn sum<I: Iterator<Item = Self>>(mut iter: I) -> Self {
        let Some(mut acc) = iter.next() else {
            return Self::leaf(ZeroLeaf(std::marker::PhantomData));
        };
        for item in iter {
            acc += item;
        }
        acc
    }
}

/// Macro that implements `Into<Model<X>>` and `Add` / `Sub` / `Mul` / `Div` / `Neg`
/// directly on a concrete [`Component`] type so users can write `a + b + c`
/// without wrapping in `Model::leaf(...)`.
#[macro_export]
macro_rules! impl_model_ops {
    ($ty:ty $(, $x:ty)?) => {
        $crate::impl_model_ops!(@inner $ty, $crate::impl_model_ops!(@default_x $($x)?));
    };
    (@default_x) => { f64 };
    (@default_x $x:ty) => { $x };
    (@inner $ty:ty, $x:ty) => {
        impl From<$ty> for $crate::expr::Model<$x> {
            fn from(c: $ty) -> Self {
                Self::leaf(c)
            }
        }
        impl std::ops::Neg for $ty {
            type Output = $crate::expr::Model<$x>;
            fn neg(self) -> Self::Output {
                -$crate::expr::Model::<$x>::from(self)
            }
        }
        impl<R: Into<$crate::expr::Model<$x>>> std::ops::Add<R> for $ty {
            type Output = $crate::expr::Model<$x>;
            fn add(self, rhs: R) -> Self::Output {
                $crate::expr::Model::<$x>::from(self) + rhs.into()
            }
        }
        impl<R: Into<$crate::expr::Model<$x>>> std::ops::Sub<R> for $ty {
            type Output = $crate::expr::Model<$x>;
            fn sub(self, rhs: R) -> Self::Output {
                $crate::expr::Model::<$x>::from(self) - rhs.into()
            }
        }
        impl<R: Into<$crate::expr::Model<$x>>> std::ops::Mul<R> for $ty {
            type Output = $crate::expr::Model<$x>;
            fn mul(self, rhs: R) -> Self::Output {
                $crate::expr::Model::<$x>::from(self) * rhs.into()
            }
        }
        impl<R: Into<$crate::expr::Model<$x>>> std::ops::Div<R> for $ty {
            type Output = $crate::expr::Model<$x>;
            fn div(self, rhs: R) -> Self::Output {
                $crate::expr::Model::<$x>::from(self) / rhs.into()
            }
        }
    };
}
