//! Composable algebraic [`Model<X = f64>`] expression DAG with `+`, `-`, `*`, `/`
//! operator overloading and iterator summation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::TAU;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::autodiff::Jet2;
use crate::component::{Component, ParamLinearity, ParamSpec};
use crate::error::{FitError, Result};
use crate::params::{Parameter, Parameters};
use crate::solver::FitBuilder;
use crate::tape::{CompiledModel, EvalScratch};

/// Thread-safe parameter-name interner returning a deduplicated `&'static str`
/// so composite operators (`convolve`, `integrate_bins`, `warp_x`) never leak
/// duplicate allocations across repeated constructions.
pub(crate) fn intern_param_name(name: &str) -> &'static str {
    static POOL: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mutex = POOL.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&existing) = guard.get(name) {
        return existing;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    guard.insert(leaked);
    leaked
}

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

    /// Collect all distinct-path leaf components in left-to-right DAG traversal order
    /// (memoizing shared `Arc<ExprNode>` subtrees so deep DAGs traverse in $O(|V|)$ time).
    pub fn leaves(&self) -> Vec<Arc<dyn Component<X>>> {
        let mut out = Vec::new();
        let mut visited = HashSet::new();
        collect_leaves(&self.root, &mut visited, &mut out);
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
    node: &Arc<ExprNode<X>>,
    visited: &mut HashSet<usize>,
    out: &mut Vec<Arc<dyn Component<X>>>,
) {
    let ptr = Arc::as_ptr(node) as usize;
    if !visited.insert(ptr) {
        return;
    }
    match node.as_ref() {
        ExprNode::Leaf(c) => out.push(Arc::clone(c)),
        ExprNode::Neg(inner) => collect_leaves(inner, visited, out),
        ExprNode::Binary { lhs, rhs, .. } => {
            collect_leaves(lhs, visited, out);
            collect_leaves(rhs, visited, out);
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

/// Build an unconstrained internal [`CompiledModel<X>`] for composite operator evaluation.
fn compile_unconstrained_submodel<X: Copy + Send + Sync + 'static>(
    model: &Model<X>,
) -> Result<CompiledModel<X>> {
    let mut sub_params = model.make_params()?;
    for name in sub_params.names() {
        if let Ok(p) = sub_params.get_mut(name.as_str()) {
            p.min = f64::NEG_INFINITY;
            p.max = f64::INFINITY;
            p.vary = true;
            p.tie = None;
        }
    }
    model.compile(&sub_params)
}

/// Collect interned [`ParamSpec`]s from `model` keyed by full parameter name.
fn spec_table_for_model<X: Copy + Send + Sync + 'static>(
    model: &Model<X>,
) -> HashMap<String, ParamSpec> {
    let mut table = HashMap::new();
    for leaf in model.leaves() {
        let pfx = leaf.prefix();
        for sp in leaf.param_specs() {
            let full = format!("{pfx}{}", sp.name);
            let mut cloned = *sp;
            cloned.name = intern_param_name(&full);
            table.entry(full).or_insert(cloned);
        }
    }
    table
}

/// Thread-local contiguous twiddle table for power-of-two radix-2 FFTs.
///
/// For every stage `len = 8, 16, ..., max_n` (`half = len / 2`), stores
/// `half` contiguous `(cos(TAU * k / len), sin(TAU * k / len))` pairs at
/// slice `[half - 4 .. 2 * half - 4]`. Forward FFT negates `sin`; inverse
/// FFT uses `+sin` directly.
struct FftTwiddleCache {
    max_len: usize,
    table: Vec<(f64, f64)>,
}

impl FftTwiddleCache {
    const fn new() -> Self {
        Self {
            max_len: 4,
            table: Vec::new(),
        }
    }

    fn ensure(&mut self, n: usize) {
        if n <= self.max_len {
            return;
        }
        let mut len = self.max_len << 1;
        while len <= n {
            let half = len >> 1;
            let step = TAU / (len as f64);
            self.table.reserve(half);
            for k in 0..half {
                let (s, c) = (step * (k as f64)).sin_cos();
                self.table.push((c, s));
            }
            self.max_len = len;
            len <<= 1;
        }
    }
}

std::thread_local! {
    static FFT_TWIDDLES: std::cell::RefCell<FftTwiddleCache> =
        const { std::cell::RefCell::new(FftTwiddleCache::new()) };
}

/// Core in-place radix-2 FFT using a pre-populated contiguous twiddle table.
fn radix2_fft_with_twiddles(buf: &mut [(f64, f64)], inverse: bool, table: &[(f64, f64)]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }

    // Branchless bit-reversal permutation.
    let shift = usize::BITS - n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> shift;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Specialized stage len = 2 (twiddle = 1, zero multiplications).
    for chunk in buf.as_chunks_mut::<2>().0 {
        let (u_re, u_im) = chunk[0];
        let (v_re, v_im) = chunk[1];
        chunk[0] = (u_re + v_re, u_im + v_im);
        chunk[1] = (u_re - v_re, u_im - v_im);
    }

    // Specialized stage len = 4 (twiddles = 1 and +-i, zero multiplications).
    if n >= 4 {
        if inverse {
            for chunk in buf.as_chunks_mut::<4>().0 {
                let (u0r, u0i) = chunk[0];
                let (v0r, v0i) = chunk[2];
                chunk[0] = (u0r + v0r, u0i + v0i);
                chunk[2] = (u0r - v0r, u0i - v0i);

                let (u1r, u1i) = chunk[1];
                let (t1r, t1i) = chunk[3];
                // t1 * (+i) = (-t1i, t1r)
                chunk[1] = (u1r - t1i, u1i + t1r);
                chunk[3] = (u1r + t1i, u1i - t1r);
            }
        } else {
            for chunk in buf.as_chunks_mut::<4>().0 {
                let (u0r, u0i) = chunk[0];
                let (v0r, v0i) = chunk[2];
                chunk[0] = (u0r + v0r, u0i + v0i);
                chunk[2] = (u0r - v0r, u0i - v0i);

                let (u1r, u1i) = chunk[1];
                let (t1r, t1i) = chunk[3];
                // t1 * (-i) = (t1i, -t1r)
                chunk[1] = (u1r + t1i, u1i - t1r);
                chunk[3] = (u1r - t1i, u1i + t1r);
            }
        }
    }

    // General stages len >= 8 using contiguous cached twiddles (no serial recurrence).
    if n >= 8 {
        let mut len = 8_usize;
        while len <= n {
            let half = len >> 1;
            let tw = &table[half - 4..2 * half - 4];
            if inverse {
                for chunk in buf.chunks_exact_mut(len) {
                    let (lo, hi) = chunk.split_at_mut(half);
                    for ((u, t), &(w_re, w_im)) in lo.iter_mut().zip(hi.iter_mut()).zip(tw) {
                        let (u_re, u_im) = *u;
                        let (t_re, t_im) = *t;
                        let v_re = t_re * w_re - t_im * w_im;
                        let v_im = t_re * w_im + t_im * w_re;
                        *u = (u_re + v_re, u_im + v_im);
                        *t = (u_re - v_re, u_im - v_im);
                    }
                }
            } else {
                for chunk in buf.chunks_exact_mut(len) {
                    let (lo, hi) = chunk.split_at_mut(half);
                    for ((u, t), &(w_re, w_im)) in lo.iter_mut().zip(hi.iter_mut()).zip(tw) {
                        let (u_re, u_im) = *u;
                        let (t_re, t_im) = *t;
                        // Forward twiddle is (w_re, -w_im)
                        let v_re = t_re * w_re + t_im * w_im;
                        let v_im = t_im * w_re - t_re * w_im;
                        *u = (u_re + v_re, u_im + v_im);
                        *t = (u_re - v_re, u_im - v_im);
                    }
                }
            }
            len <<= 1;
        }
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for (re, im) in buf.iter_mut() {
            *re *= inv_n;
            *im *= inv_n;
        }
    }
}

/// In-place Cooley–Tukey radix-2 complex FFT (`n` must be a power of two $\ge 2$).
pub(crate) fn radix2_fft(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    if n < 8 {
        radix2_fft_with_twiddles(buf, inverse, &[]);
        return;
    }
    FFT_TWIDDLES.with(|cell| {
        let mut cache = cell.borrow_mut();
        cache.ensure(n);
        radix2_fft_with_twiddles(buf, inverse, &cache.table);
    });
}

/// Cache-blocked 2D transpose of `src` (`src_rows x src_cols`) into `dst` (`src_cols x src_rows`).
fn transpose_complex_blocked(
    src: &[(f64, f64)],
    dst: &mut [(f64, f64)],
    src_rows: usize,
    src_cols: usize,
) {
    const TILE: usize = 16;
    let mut r0 = 0;
    while r0 < src_rows {
        let r_end = (r0 + TILE).min(src_rows);
        let mut c0 = 0;
        while c0 < src_cols {
            let c_end = (c0 + TILE).min(src_cols);
            for r in r0..r_end {
                let src_row = r * src_cols;
                for c in c0..c_end {
                    dst[c * src_rows + r] = src[src_row + c];
                }
            }
            c0 += TILE;
        }
        r0 += TILE;
    }
}

/// In-place separable 2D Cooley–Tukey radix-2 complex FFT on a row-major `n_rows x n_cols` buffer
/// (`n_rows` and `n_cols` must each be a power of two $\ge 2$).
pub(crate) fn radix2_fft_2d(
    buf: &mut [(f64, f64)],
    n_rows: usize,
    n_cols: usize,
    inverse: bool,
    col_scratch: &mut Vec<(f64, f64)>,
) {
    debug_assert_eq!(buf.len(), n_rows * n_cols);
    let max_dim = n_rows.max(n_cols);
    let total = n_rows * n_cols;
    col_scratch.resize(total, (0.0, 0.0));

    FFT_TWIDDLES.with(|cell| {
        let mut cache = cell.borrow_mut();
        cache.ensure(max_dim);
        let table = &cache.table;
        for row in buf.chunks_exact_mut(n_cols) {
            radix2_fft_with_twiddles(row, inverse, table);
        }
        transpose_complex_blocked(buf, &mut col_scratch[..total], n_rows, n_cols);
        for col in col_scratch[..total].chunks_exact_mut(n_rows) {
            radix2_fft_with_twiddles(col, inverse, table);
        }
        transpose_complex_blocked(&col_scratch[..total], buf, n_cols, n_rows);
    });
}

/// Detect whether `x` is a uniform grid with spacing `dx = r * du` for integer `r in 1..=8`.
fn detect_uniform_oversampling(x: &[f64], du: f64) -> Option<usize> {
    let m = x.len();
    if m < 4 || !du.is_finite() || du <= 0.0 {
        return None;
    }
    let dx = x[1] - x[0];
    if !dx.is_finite() || dx <= 0.0 {
        return None;
    }
    let ratio = dx / du;
    let r_round = ratio.round();
    if !(1.0..=8.0).contains(&r_round) || (ratio - r_round).abs() > 1e-9 * r_round {
        return None;
    }
    let x0 = x[0];
    let tol = 1e-9 * dx;
    for (i, &xi) in x.iter().enumerate().skip(2) {
        if (xi - (dx * (i as f64) + x0)).abs() > tol {
            return None;
        }
    }
    Some(r_round as usize)
}

#[derive(Debug)]
struct ConvolveScratch {
    sig_sc: EvalScratch,
    ker_sc: EvalScratch,
    sig_p: Vec<f64>,
    ker_p: Vec<f64>,
    k_vals: Vec<f64>,
    k_jac: Vec<f64>,
    x_work: Vec<f64>,
    fft_a: Vec<(f64, f64)>,
    fft_b: Vec<(f64, f64)>,
    fft_c: Vec<(f64, f64)>,
    f_ext_buf: Vec<f64>,
    f_jac_buf: Vec<f64>,
    sig_jets: Vec<Jet2>,
    ker_jets: Vec<Jet2>,
    k_jets: Vec<Jet2>,
}

impl ConvolveScratch {
    fn new(sig: &CompiledModel<f64>, ker: &CompiledModel<f64>, n_q: usize) -> Self {
        Self {
            sig_sc: EvalScratch::new(sig, 64),
            ker_sc: EvalScratch::new(ker, n_q),
            sig_p: vec![0.0; sig.n_free()],
            ker_p: vec![0.0; ker.n_free()],
            k_vals: vec![0.0; n_q],
            k_jac: vec![0.0; n_q * ker.n_free()],
            x_work: Vec::new(),
            fft_a: Vec::new(),
            fft_b: Vec::new(),
            fft_c: Vec::new(),
            f_ext_buf: Vec::new(),
            f_jac_buf: Vec::new(),
            sig_jets: vec![Jet2::constant(0.0); sig.n_free()],
            ker_jets: vec![Jet2::constant(0.0); ker.n_free()],
            k_jets: Vec::new(),
        }
    }
}

/// 1D numerical convolution component $(f * k)(x) = \int_{-W}^{W} f(x - u) k(u)\,du$
/// evaluated via $O(M \log M)$ radix-2 FFT on grid-aligned uniform domains or
/// zero-allocation pooled composite Simpson / trapezoidal quadrature on general grids,
/// with exact analytical chain-rule Jacobians and [`Jet2`] second-order jets.
#[derive(Clone)]
struct Convolve1D {
    prefix: String,
    signal_compiled: CompiledModel<f64>,
    kernel_compiled: CompiledModel<f64>,
    specs: Vec<ParamSpec>,
    sig_param_map: Vec<usize>,
    ker_param_map: Vec<usize>,
    /// Map from local `slot` -> `(Option<sig_param_idx>, Option<ker_param_idx>)` for `VarPro`.
    slot_roles: Vec<(Option<usize>, Option<usize>)>,
    half_width: f64,
    du: f64,
    u_grid: Vec<f64>,
    weights: Vec<f64>,
    pool: Arc<Mutex<Vec<ConvolveScratch>>>,
}

impl std::fmt::Debug for Convolve1D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Convolve1D")
            .field("half_width", &self.half_width)
            .field("n_points", &self.u_grid.len())
            .field("n_params", &self.specs.len())
            .finish()
    }
}

impl Convolve1D {
    fn new(signal: Model<f64>, kernel: Model<f64>, half_width: f64, n_points: usize) -> Result<Self> {
        if !half_width.is_finite() || half_width <= 0.0 {
            return Err(FitError::InvalidConfig(
                "Model::convolve requires finite half_width > 0",
            ));
        }
        if n_points < 3 {
            return Err(FitError::InvalidConfig(
                "Model::convolve requires n_points >= 3",
            ));
        }

        let signal_compiled = compile_unconstrained_submodel(&signal)?;
        let kernel_compiled = compile_unconstrained_submodel(&kernel)?;
        let ker_has_params = kernel_compiled.n_free() > 0;

        let mut specs: Vec<ParamSpec> = Vec::new();
        let mut name_to_slot: HashMap<String, usize> = HashMap::new();
        let mut slot_roles: Vec<(Option<usize>, Option<usize>)> = Vec::new();

        let sig_specs = spec_table_for_model(&signal);
        let mut sig_param_map = vec![0_usize; signal_compiled.n_free()];
        for (free_i, &param_idx) in signal_compiled.mapping.free_to_param.iter().enumerate() {
            let full_name = &signal_compiled.mapping.names[param_idx];
            let slot = if let Some(&existing) = name_to_slot.get(full_name) {
                slot_roles[existing].0 = Some(param_idx);
                existing
            } else {
                let s = specs.len();
                let mut sp = sig_specs[full_name];
                sp.linearity = if !ker_has_params && signal_compiled.is_linear_param(param_idx) {
                    ParamLinearity::Linear
                } else {
                    ParamLinearity::Nonlinear
                };
                specs.push(sp);
                slot_roles.push((Some(param_idx), None));
                name_to_slot.insert(full_name.clone(), s);
                s
            };
            sig_param_map[free_i] = slot;
        }

        let ker_specs = spec_table_for_model(&kernel);
        let mut ker_param_map = vec![0_usize; kernel_compiled.n_free()];
        for (free_i, &param_idx) in kernel_compiled.mapping.free_to_param.iter().enumerate() {
            let full_name = &kernel_compiled.mapping.names[param_idx];
            let slot = if let Some(&existing) = name_to_slot.get(full_name) {
                // Parameter shared between signal and kernel enters bilinearly
                specs[existing].linearity = ParamLinearity::Nonlinear;
                slot_roles[existing].1 = Some(param_idx);
                existing
            } else {
                let s = specs.len();
                let mut sp = ker_specs[full_name];
                sp.linearity = if signal_compiled.n_free() == 0
                    && kernel_compiled.is_linear_param(param_idx)
                {
                    ParamLinearity::Linear
                } else {
                    ParamLinearity::Nonlinear
                };
                specs.push(sp);
                slot_roles.push((None, Some(param_idx)));
                name_to_slot.insert(full_name.clone(), s);
                s
            };
            ker_param_map[free_i] = slot;
        }

        // Quadrature grid on [-half_width, +half_width]
        let du = (2.0 * half_width) / ((n_points - 1) as f64);
        let u_grid: Vec<f64> = (0..n_points)
            .map(|q| du * (q as f64) + -half_width)
            .collect();
        let mut weights = vec![du; n_points];
        if n_points % 2 == 1 {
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
            slot_roles,
            half_width,
            du,
            u_grid,
            weights,
            pool: Arc::new(Mutex::new(Vec::new())),
        })
    }

    fn checkout_scratch(&self) -> ConvolveScratch {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| {
                ConvolveScratch::new(
                    &self.signal_compiled,
                    &self.kernel_compiled,
                    self.u_grid.len(),
                )
            })
    }

    fn return_scratch(&self, sc: ConvolveScratch) {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(sc);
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

    fn bound_derived_specs(&self) -> Vec<crate::component::BoundDerivedSpec> {
        let mut out = self.signal_compiled.all_bound_derived_specs();
        for item in self.kernel_compiled.all_bound_derived_specs() {
            if !out.iter().any(|d| d.full_name == item.full_name) {
                out.push(item);
            }
        }
        out
    }

    fn are_local_params_jointly_linear(&self, local_slots: &[usize]) -> bool {
        if local_slots.is_empty() {
            return true;
        }
        let mut sig_idxs = Vec::new();
        let mut ker_idxs = Vec::new();
        for &slot in local_slots {
            let Some(&(s_opt, k_opt)) = self.slot_roles.get(slot) else {
                return false;
            };
            if s_opt.is_some() && k_opt.is_some() {
                return false;
            }
            if let Some(si) = s_opt {
                sig_idxs.push(si);
            }
            if let Some(ki) = k_opt {
                ker_idxs.push(ki);
            }
        }
        if !sig_idxs.is_empty() && !ker_idxs.is_empty() {
            return false;
        }
        if !sig_idxs.is_empty() {
            return self.signal_compiled.is_jointly_linear(&sig_idxs);
        }
        if !ker_idxs.is_empty() {
            return self.kernel_compiled.is_jointly_linear(&ker_idxs);
        }
        true
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        self.signal_compiled.source_model.guess(x, y, params);
    }

    fn eval_into(&self, x: &[f64], local_params: &[f64], out: &mut [f64]) {
        let m = x.len();
        out.fill(0.0);
        if m == 0 {
            return;
        }
        let n_q = self.u_grid.len();
        let mut sc = self.checkout_scratch();
        for (dst, &slot) in sc.sig_p.iter_mut().zip(self.sig_param_map.iter()) {
            *dst = local_params[slot];
        }
        for (dst, &slot) in sc.ker_p.iter_mut().zip(self.ker_param_map.iter()) {
            *dst = local_params[slot];
        }

        let Ok(kv) = self
            .kernel_compiled
            .eval(&mut sc.ker_sc, &self.u_grid, &sc.ker_p)
        else {
            out.fill(f64::NAN);
            self.return_scratch(sc);
            return;
        };
        sc.k_vals.copy_from_slice(kv);

        // O(M log M) radix-2 FFT fast path when `x` is a uniform grid with dx = R * du
        if m * n_q >= 64
            && let Some(r_step) = detect_uniform_oversampling(x, self.du)
        {
            let l_sig = (m - 1) * r_step + n_q;
            sc.x_work.resize(l_sig, 0.0);
            let z0 = x[0] - self.half_width;
            for (t, slot) in sc.x_work.iter_mut().enumerate() {
                *slot = self.du * (t as f64) + z0;
            }
            let Ok(f_ext) = self
                .signal_compiled
                .eval(&mut sc.sig_sc, &sc.x_work, &sc.sig_p)
            else {
                out.fill(f64::NAN);
                self.return_scratch(sc);
                return;
            };
            let n_fft = (l_sig + n_q - 1).next_power_of_two().max(2);
            sc.fft_a.resize(n_fft, (0.0, 0.0));
            sc.fft_b.resize(n_fft, (0.0, 0.0));
            sc.fft_a.fill((0.0, 0.0));
            sc.fft_b.fill((0.0, 0.0));
            for (t, &fv) in f_ext.iter().enumerate() {
                sc.fft_a[t] = (fv, 0.0);
            }
            for q in 0..n_q {
                sc.fft_b[q] = (self.weights[q] * sc.k_vals[q], 0.0);
            }
            radix2_fft(&mut sc.fft_a, false);
            radix2_fft(&mut sc.fft_b, false);
            for ((ar, ai), &(br, bi)) in sc.fft_a.iter_mut().zip(sc.fft_b.iter()) {
                let nr = *ar * br - *ai * bi;
                let ni = *ar * bi + *ai * br;
                *ar = nr;
                *ai = ni;
            }
            radix2_fft(&mut sc.fft_a, true);
            let offset = n_q - 1;
            for (i, oi) in out.iter_mut().enumerate() {
                *oi = sc.fft_a[i * r_step + offset].0;
            }
            self.return_scratch(sc);
            return;
        }

        sc.x_work.resize(m, 0.0);
        for (q, &uq) in self.u_grid.iter().enumerate() {
            let wk = self.weights[q] * sc.k_vals[q];
            if wk == 0.0 {
                continue;
            }
            for (dst, &xi) in sc.x_work.iter_mut().zip(x.iter()) {
                *dst = xi - uq;
            }
            let Ok(f_vals) = self
                .signal_compiled
                .eval(&mut sc.sig_sc, &sc.x_work, &sc.sig_p)
            else {
                out.fill(f64::NAN);
                self.return_scratch(sc);
                return;
            };
            for (oi, &fi) in out.iter_mut().zip(f_vals.iter()) {
                *oi += wk * fi;
            }
        }
        self.return_scratch(sc);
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
        let mut sc = self.checkout_scratch();
        for (dst, &slot) in sc.sig_p.iter_mut().zip(self.sig_param_map.iter()) {
            *dst = local_params[slot];
        }
        for (dst, &slot) in sc.ker_p.iter_mut().zip(self.ker_param_map.iter()) {
            *dst = local_params[slot];
        }

        let Ok((kv, kj)) = self
            .kernel_compiled
            .eval_and_jacobian(&mut sc.ker_sc, &self.u_grid, &sc.ker_p)
        else {
            self.return_scratch(sc);
            return false;
        };
        sc.k_vals.copy_from_slice(kv);
        sc.k_jac.copy_from_slice(kj);

        // O(M log M) radix-2 FFT fast path for value + all signal & kernel Jacobian columns
        if m * n_q >= 64
            && let Some(r_step) = detect_uniform_oversampling(x, self.du)
        {
            let l_sig = (m - 1) * r_step + n_q;
            sc.x_work.resize(l_sig, 0.0);
            let z0 = x[0] - self.half_width;
            for (t, slot) in sc.x_work.iter_mut().enumerate() {
                *slot = self.du * (t as f64) + z0;
            }
            let Ok((f_ext, f_jac_ext)) = self
                .signal_compiled
                .eval_and_jacobian(&mut sc.sig_sc, &sc.x_work, &sc.sig_p)
            else {
                self.return_scratch(sc);
                return false;
            };
            sc.f_ext_buf.clear();
            sc.f_ext_buf.extend_from_slice(f_ext);
            sc.f_jac_buf.clear();
            sc.f_jac_buf.extend_from_slice(f_jac_ext);

            let n_fft = (l_sig + n_q - 1).next_power_of_two().max(2);
            sc.fft_a.resize(n_fft, (0.0, 0.0));
            sc.fft_b.resize(n_fft, (0.0, 0.0));
            sc.fft_c.resize(n_fft, (0.0, 0.0));
            sc.fft_a.fill((0.0, 0.0));
            sc.fft_b.fill((0.0, 0.0));
            for (t, &fv) in sc.f_ext_buf.iter().enumerate() {
                sc.fft_a[t] = (fv, 0.0);
            }
            for q in 0..n_q {
                sc.fft_b[q] = (self.weights[q] * sc.k_vals[q], 0.0);
            }
            radix2_fft(&mut sc.fft_a, false); // F = FFT(f)
            radix2_fft(&mut sc.fft_b, false); // H = FFT(w * k)

            for i in 0..n_fft {
                let (ar, ai) = sc.fft_a[i];
                let (br, bi) = sc.fft_b[i];
                sc.fft_c[i] = (ar * br + -(ai * bi), ar * bi + ai * br);
            }
            radix2_fft(&mut sc.fft_c, true);
            let offset = n_q - 1;
            for (i, oi) in out.iter_mut().enumerate() {
                *oi = sc.fft_c[i * r_step + offset].0;
            }

            // Signal parameter Jacobian columns: IFFT(FFT(df / dtheta_s) * H)
            for (s_col, &slot) in self.sig_param_map.iter().enumerate() {
                sc.fft_c.fill((0.0, 0.0));
                let src = &sc.f_jac_buf[s_col * l_sig..(s_col + 1) * l_sig];
                for (t, &jv) in src.iter().enumerate() {
                    sc.fft_c[t] = (jv, 0.0);
                }
                radix2_fft(&mut sc.fft_c, false);
                for ((cr, ci), &(br, bi)) in sc.fft_c.iter_mut().zip(sc.fft_b.iter()) {
                    let nr = *cr * br - *ci * bi;
                    let ni = *cr * bi + *ci * br;
                    *cr = nr;
                    *ci = ni;
                }
                radix2_fft(&mut sc.fft_c, true);
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                for (i, di) in dst.iter_mut().enumerate() {
                    *di += sc.fft_c[i * r_step + offset].0;
                }
            }

            // Kernel parameter Jacobian columns: IFFT(F * FFT(w * dk / dtheta_k))
            for (k_col, &slot) in self.ker_param_map.iter().enumerate() {
                sc.fft_c.fill((0.0, 0.0));
                let src = &sc.k_jac[k_col * n_q..(k_col + 1) * n_q];
                for q in 0..n_q {
                    sc.fft_c[q] = (self.weights[q] * src[q], 0.0);
                }
                radix2_fft(&mut sc.fft_c, false);
                for ((cr, ci), &(ar, ai)) in sc.fft_c.iter_mut().zip(sc.fft_a.iter()) {
                    let nr = ar * *cr + -(ai * *ci);
                    let ni = ar * *ci + ai * *cr;
                    *cr = nr;
                    *ci = ni;
                }
                radix2_fft(&mut sc.fft_c, true);
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                for (i, di) in dst.iter_mut().enumerate() {
                    *di += sc.fft_c[i * r_step + offset].0;
                }
            }

            self.return_scratch(sc);
            return true;
        }

        sc.x_work.resize(m, 0.0);
        for (q, &uq) in self.u_grid.iter().enumerate() {
            let wq = self.weights[q];
            let kq = sc.k_vals[q];
            for (dst, &xi) in sc.x_work.iter_mut().zip(x.iter()) {
                *dst = xi - uq;
            }
            let Ok((f_vals, f_jac)) = self
                .signal_compiled
                .eval_and_jacobian(&mut sc.sig_sc, &sc.x_work, &sc.sig_p)
            else {
                self.return_scratch(sc);
                return false;
            };
            let wk = wq * kq;
            for i in 0..m {
                out[i] += wk * f_vals[i];
            }
            for (s_col, &slot) in self.sig_param_map.iter().enumerate() {
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                let src = &f_jac[s_col * m..(s_col + 1) * m];
                for i in 0..m {
                    dst[i] += wk * src[i];
                }
            }
            for (k_col, &slot) in self.ker_param_map.iter().enumerate() {
                let w_dk = wq * sc.k_jac[k_col * n_q + q];
                if w_dk == 0.0 {
                    continue;
                }
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                for i in 0..m {
                    dst[i] += w_dk * f_vals[i];
                }
            }
        }
        self.return_scratch(sc);
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let m = x.len();
        out.fill(Jet2::constant(0.0));
        if m == 0 {
            return true;
        }
        let mut sc = self.checkout_scratch();
        for (dst, &s) in sc.sig_jets.iter_mut().zip(self.sig_param_map.iter()) {
            *dst = local_jets[s];
        }
        for (dst, &s) in sc.ker_jets.iter_mut().zip(self.ker_param_map.iter()) {
            *dst = local_jets[s];
        }

        let Some(k_jets_slice) = self.kernel_compiled.eval_unconstrained_jets(
            &mut sc.ker_sc,
            &self.u_grid,
            &sc.ker_jets,
        ) else {
            self.return_scratch(sc);
            return false;
        };
        sc.k_jets.clear();
        sc.k_jets.extend_from_slice(k_jets_slice);

        sc.x_work.resize(m, 0.0);
        for (q, &uq) in self.u_grid.iter().enumerate() {
            let wk_jet = Jet2::constant(self.weights[q]) * sc.k_jets[q];
            for (dst, &xi) in sc.x_work.iter_mut().zip(x.iter()) {
                *dst = xi - uq;
            }
            let Some(f_jets) = self.signal_compiled.eval_unconstrained_jets(
                &mut sc.sig_sc,
                &sc.x_work,
                &sc.sig_jets,
            ) else {
                self.return_scratch(sc);
                return false;
            };
            for (oi, &fj) in out.iter_mut().zip(f_jets.iter()) {
                *oi += wk_jet * fj;
            }
        }
        self.return_scratch(sc);
        true
    }
}

// ===========================================================================
// Finite-Bin-Width Gauss–Legendre Histogram Integration (Baker & Cousins 1984)
// ===========================================================================

/// Gauss–Legendre quadrature order per histogram bin for [`Model::integrate_bins`]
/// and [`Model::integrate_bin_edges`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum GaussOrder {
    /// 3-point Gauss–Legendre quadrature (exact for polynomials up to degree 5).
    Three,
    /// 5-point Gauss–Legendre quadrature (exact for polynomials up to degree 9; default).
    #[default]
    Five,
    /// 7-point Gauss–Legendre quadrature (exact for polynomials up to degree 13).
    Seven,
}

impl GaussOrder {
    /// Return `(nodes_in_minus_half_to_half, weights_summing_to_one)`.
    const fn nodes_and_unit_weights(self) -> (&'static [f64], &'static [f64]) {
        const N3: [f64; 3] = [-0.387_298_334_620_741_7, 0.0, 0.387_298_334_620_741_7];
        const W3: [f64; 3] = [
            5.0 / 18.0,
            8.0 / 18.0,
            5.0 / 18.0,
        ];

        const N5: [f64; 5] = [
            -0.453_089_922_969_332,
            -0.269_234_655_052_841_55,
            0.0,
            0.269_234_655_052_841_55,
            0.453_089_922_969_332,
        ];
        const W5: [f64; 5] = [
            0.118_463_442_528_094_54,
            0.239_314_335_249_683_24,
            64.0 / 225.0,
            0.239_314_335_249_683_24,
            0.118_463_442_528_094_54,
        ];

        const N7: [f64; 7] = [
            -0.474_553_956_171_379_26,
            -0.370_765_592_799_697_23,
            -0.202_922_575_688_698_6,
            0.0,
            0.202_922_575_688_698_6,
            0.370_765_592_799_697_23,
            0.474_553_956_171_379_26,
        ];
        const W7: [f64; 7] = [
            0.064_742_483_084_434_85,
            0.139_852_695_744_638_33,
            0.190_915_025_252_559_47,
            256.0 / 1225.0,
            0.190_915_025_252_559_47,
            0.139_852_695_744_638_33,
            0.064_742_483_084_434_85,
        ];

        match self {
            Self::Three => (&N3, &W3),
            Self::Five => (&N5, &W5),
            Self::Seven => (&N7, &W7),
        }
    }
}

/// Convert a strictly ascending slice of $m + 1$ histogram bin edges into $m$ `[lo, hi]`
/// interval coordinates suitable for [`Model::integrate_bin_edges`].
pub fn bin_intervals(edges: &[f64]) -> Result<Vec<[f64; 2]>> {
    if edges.len() < 2 {
        return Err(FitError::InvalidConfig(
            "bin_intervals requires at least 2 bin edges (1 bin)",
        ));
    }
    if edges.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("edges"));
    }
    let mut bins = Vec::with_capacity(edges.len() - 1);
    for w in edges.windows(2) {
        if w[1] <= w[0] {
            return Err(FitError::InvalidConfig(
                "bin_intervals requires strictly increasing bin edges",
            ));
        }
        bins.push([w[0], w[1]]);
    }
    Ok(bins)
}

#[derive(Debug)]
struct BinScratch {
    inner_sc: EvalScratch,
    x_quad: Vec<f64>,
    scale_per_bin: Vec<f64>,
}

/// Bin-integrating wrapper over `Model<f64>`, supporting either uniform bin centers (`X = f64`)
/// or variable-width `[lo, hi]` bin edge pairs (`X = [f64; 2]`).
#[derive(Clone)]
struct IntegrateBins<X: Copy + Send + Sync + 'static> {
    prefix: String,
    inner_compiled: CompiledModel<f64>,
    specs: Vec<ParamSpec>,
    param_indices: Vec<usize>,
    order: GaussOrder,
    /// `Some(dx)` for uniform `X = f64` bin centers (always bin-averaged);
    /// `None` for `X = [f64; 2]` bin edge pairs `[lo, hi]`.
    uniform_dx: Option<f64>,
    /// When `uniform_dx.is_none()`, `true` computes bin average $\frac{1}{b-a}\int_a^b f(u)\,du$
    /// and `false` computes total bin integral $\int_a^b f(u)\,du$.
    average: bool,
    pool: Arc<Mutex<Vec<BinScratch>>>,
    _marker: std::marker::PhantomData<fn(X)>,
}

impl<X: Copy + Send + Sync + 'static> std::fmt::Debug for IntegrateBins<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntegrateBins")
            .field("order", &self.order)
            .field("uniform_dx", &self.uniform_dx)
            .field("average", &self.average)
            .finish()
    }
}

impl<X: Copy + Send + Sync + 'static> IntegrateBins<X> {
    fn new(inner: Model<f64>, order: GaussOrder, uniform_dx: Option<f64>, average: bool) -> Result<Self> {
        let inner_compiled = compile_unconstrained_submodel(&inner)?;
        let spec_map = spec_table_for_model(&inner);
        let mut specs = Vec::with_capacity(inner_compiled.n_free());
        let mut param_indices = Vec::with_capacity(inner_compiled.n_free());
        for &param_idx in &inner_compiled.mapping.free_to_param {
            let full = &inner_compiled.mapping.names[param_idx];
            let mut sp = spec_map[full];
            sp.linearity = if inner_compiled.is_linear_param(param_idx) {
                ParamLinearity::Linear
            } else {
                ParamLinearity::Nonlinear
            };
            specs.push(sp);
            param_indices.push(param_idx);
        }
        Ok(Self {
            prefix: String::new(),
            inner_compiled,
            specs,
            param_indices,
            order,
            uniform_dx,
            average,
            pool: Arc::new(Mutex::new(Vec::new())),
            _marker: std::marker::PhantomData,
        })
    }

    fn checkout(&self) -> BinScratch {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| BinScratch {
                inner_sc: EvalScratch::new(&self.inner_compiled, 64),
                x_quad: Vec::new(),
                scale_per_bin: Vec::new(),
            })
    }

    fn checkin(&self, sc: BinScratch) {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(sc);
    }
}

trait BinDomain: Copy + Send + Sync + 'static {
    fn center_and_width(self, uniform_dx: Option<f64>) -> (f64, f64);
}

impl BinDomain for f64 {
    #[inline]
    fn center_and_width(self, uniform_dx: Option<f64>) -> (f64, f64) {
        (self, uniform_dx.unwrap_or(1.0))
    }
}

impl BinDomain for [f64; 2] {
    #[inline]
    fn center_and_width(self, _uniform_dx: Option<f64>) -> (f64, f64) {
        (0.5 * (self[0] + self[1]), self[1] - self[0])
    }
}

impl<X: BinDomain> Component<X> for IntegrateBins<X> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "IntegrateBins"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn bound_derived_specs(&self) -> Vec<crate::component::BoundDerivedSpec> {
        self.inner_compiled.all_bound_derived_specs()
    }

    fn are_local_params_jointly_linear(&self, local_slots: &[usize]) -> bool {
        if local_slots.is_empty() {
            return true;
        }
        let idxs: Vec<usize> = local_slots
            .iter()
            .filter_map(|&s| self.param_indices.get(s).copied())
            .collect();
        idxs.len() == local_slots.len() && self.inner_compiled.is_jointly_linear(&idxs)
    }

    fn guess(&self, x: &[X], y: &[f64], params: &mut Parameters) {
        let mids: Vec<f64> = x
            .iter()
            .map(|&b| b.center_and_width(self.uniform_dx).0)
            .collect();
        if self.average {
            self.inner_compiled.source_model.guess(&mids, y, params);
        } else {
            let density_y: Vec<f64> = x
                .iter()
                .zip(y.iter())
                .map(|(&b, &yi)| {
                    let w = b.center_and_width(self.uniform_dx).1;
                    if w > 0.0 { yi / w } else { yi }
                })
                .collect();
            self.inner_compiled
                .source_model
                .guess(&mids, &density_y, params);
        }
    }

    fn eval_into(&self, x: &[X], local_params: &[f64], out: &mut [f64]) {
        let m = x.len();
        out.fill(0.0);
        if m == 0 {
            return;
        }
        let (nodes, weights) = self.order.nodes_and_unit_weights();
        let n_q = nodes.len();
        let mut sc = self.checkout();
        sc.x_quad.resize(m * n_q, 0.0);
        sc.scale_per_bin.resize(m, 1.0);
        for (i, &bin) in x.iter().enumerate() {
            let (c, w) = bin.center_and_width(self.uniform_dx);
            sc.scale_per_bin[i] = if self.average { 1.0 } else { w };
            for q in 0..n_q {
                sc.x_quad[q * m + i] = nodes[q] * w + c;
            }
        }
        let Ok(f_all) = self
            .inner_compiled
            .eval(&mut sc.inner_sc, &sc.x_quad, local_params)
        else {
            out.fill(f64::NAN);
            self.checkin(sc);
            return;
        };
        for q in 0..n_q {
            let wq = weights[q];
            let slice = &f_all[q * m..(q + 1) * m];
            for i in 0..m {
                out[i] += wq * slice[i];
            }
        }
        if !self.average {
            for (oi, &sc_i) in out.iter_mut().zip(sc.scale_per_bin.iter()) {
                *oi *= sc_i;
            }
        }
        self.checkin(sc);
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[X],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let p = local_params.len();
        out.fill(0.0);
        jac_col_major.fill(0.0);
        if m == 0 {
            return true;
        }
        let (nodes, weights) = self.order.nodes_and_unit_weights();
        let n_q = nodes.len();
        let total = m * n_q;
        let mut sc = self.checkout();
        sc.x_quad.resize(total, 0.0);
        sc.scale_per_bin.resize(m, 1.0);
        for (i, &bin) in x.iter().enumerate() {
            let (c, w) = bin.center_and_width(self.uniform_dx);
            sc.scale_per_bin[i] = if self.average { 1.0 } else { w };
            for q in 0..n_q {
                sc.x_quad[q * m + i] = nodes[q] * w + c;
            }
        }
        let Ok((f_all, j_all)) = self.inner_compiled.eval_and_jacobian(
            &mut sc.inner_sc,
            &sc.x_quad,
            local_params,
        ) else {
            self.checkin(sc);
            return false;
        };
        for q in 0..n_q {
            let wq = weights[q];
            let f_slice = &f_all[q * m..(q + 1) * m];
            for i in 0..m {
                out[i] += wq * f_slice[i];
            }
            for col in 0..p {
                let dst = &mut jac_col_major[col * m..(col + 1) * m];
                let src = &j_all[col * total + q * m..col * total + (q + 1) * m];
                for i in 0..m {
                    dst[i] += wq * src[i];
                }
            }
        }
        if !self.average {
            for (oi, &sc_i) in out.iter_mut().zip(sc.scale_per_bin.iter()) {
                *oi *= sc_i;
            }
            for col in 0..p {
                let dst = &mut jac_col_major[col * m..(col + 1) * m];
                for (di, &sc_i) in dst.iter_mut().zip(sc.scale_per_bin.iter()) {
                    *di *= sc_i;
                }
            }
        }
        self.checkin(sc);
        true
    }

    fn eval_jet2_into(&self, x: &[X], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let m = x.len();
        out.fill(Jet2::constant(0.0));
        if m == 0 {
            return true;
        }
        let (nodes, weights) = self.order.nodes_and_unit_weights();
        let n_q = nodes.len();
        let mut sc = self.checkout();
        sc.x_quad.resize(m * n_q, 0.0);
        sc.scale_per_bin.resize(m, 1.0);
        for (i, &bin) in x.iter().enumerate() {
            let (c, w) = bin.center_and_width(self.uniform_dx);
            sc.scale_per_bin[i] = if self.average { 1.0 } else { w };
            for q in 0..n_q {
                sc.x_quad[q * m + i] = nodes[q] * w + c;
            }
        }
        let Some(j_all) = self.inner_compiled.eval_unconstrained_jets(
            &mut sc.inner_sc,
            &sc.x_quad,
            local_jets,
        ) else {
            self.checkin(sc);
            return false;
        };
        for q in 0..n_q {
            let wq = Jet2::constant(weights[q]);
            let slice = &j_all[q * m..(q + 1) * m];
            for i in 0..m {
                out[i] += wq * slice[i];
            }
        }
        if !self.average {
            for (oi, &sc_i) in out.iter_mut().zip(sc.scale_per_bin.iter()) {
                *oi *= Jet2::constant(sc_i);
            }
        }
        self.checkin(sc);
        true
    }
}

// ===========================================================================
// Parametric Domain Warping / Energy Calibration Composition (`Model::warp_x`)
// ===========================================================================

#[derive(Debug)]
struct WarpScratch {
    outer_sc: EvalScratch,
    coord_sc: EvalScratch,
    outer_p: Vec<f64>,
    coord_p: Vec<f64>,
    u_buf: Vec<f64>,
    coord_jac: Vec<f64>,
    df_du: Vec<f64>,
    outer_jets: Vec<Jet2>,
    coord_jets: Vec<Jet2>,
    u_jets: Vec<Jet2>,
    f0: Vec<Jet2>,
    u_plus: Vec<f64>,
    u_minus: Vec<f64>,
    hs: Vec<f64>,
    fp: Vec<Jet2>,
}

/// Domain-warped composition $h(x; \theta_f, \theta_g) = f(g(x; \theta_g); \theta_f)$.
#[derive(Clone)]
struct WarpX<X: Copy + Send + Sync + 'static> {
    prefix: String,
    outer_compiled: CompiledModel<f64>,
    coord_compiled: CompiledModel<X>,
    specs: Vec<ParamSpec>,
    outer_param_map: Vec<usize>,
    coord_param_map: Vec<usize>,
    slot_roles: Vec<(Option<usize>, Option<usize>)>,
    pool: Arc<Mutex<Vec<WarpScratch>>>,
}

impl<X: Copy + Send + Sync + 'static> std::fmt::Debug for WarpX<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WarpX")
            .field("n_params", &self.specs.len())
            .finish()
    }
}

impl<X: Copy + Send + Sync + 'static> WarpX<X> {
    fn new(outer: Model<f64>, coord: Model<X>) -> Result<Self> {
        let outer_compiled = compile_unconstrained_submodel(&outer)?;
        let coord_compiled = compile_unconstrained_submodel(&coord)?;

        let mut specs: Vec<ParamSpec> = Vec::new();
        let mut name_to_slot: HashMap<String, usize> = HashMap::new();
        let mut slot_roles: Vec<(Option<usize>, Option<usize>)> = Vec::new();

        let outer_specs = spec_table_for_model(&outer);
        let mut outer_param_map = vec![0_usize; outer_compiled.n_free()];
        for (free_i, &param_idx) in outer_compiled.mapping.free_to_param.iter().enumerate() {
            let full = &outer_compiled.mapping.names[param_idx];
            let slot = if let Some(&existing) = name_to_slot.get(full) {
                slot_roles[existing].0 = Some(param_idx);
                existing
            } else {
                let s = specs.len();
                let mut sp = outer_specs[full];
                sp.linearity = if outer_compiled.is_linear_param(param_idx) {
                    ParamLinearity::Linear
                } else {
                    ParamLinearity::Nonlinear
                };
                specs.push(sp);
                slot_roles.push((Some(param_idx), None));
                name_to_slot.insert(full.clone(), s);
                s
            };
            outer_param_map[free_i] = slot;
        }

        let coord_specs = spec_table_for_model(&coord);
        let mut coord_param_map = vec![0_usize; coord_compiled.n_free()];
        for (free_i, &param_idx) in coord_compiled.mapping.free_to_param.iter().enumerate() {
            let full = &coord_compiled.mapping.names[param_idx];
            let slot = if let Some(&existing) = name_to_slot.get(full) {
                specs[existing].linearity = ParamLinearity::Nonlinear;
                slot_roles[existing].1 = Some(param_idx);
                existing
            } else {
                let s = specs.len();
                let mut sp = coord_specs[full];
                sp.linearity = ParamLinearity::Nonlinear;
                specs.push(sp);
                slot_roles.push((None, Some(param_idx)));
                name_to_slot.insert(full.clone(), s);
                s
            };
            coord_param_map[free_i] = slot;
        }

        Ok(Self {
            prefix: String::new(),
            outer_compiled,
            coord_compiled,
            specs,
            outer_param_map,
            coord_param_map,
            slot_roles,
            pool: Arc::new(Mutex::new(Vec::new())),
        })
    }

    fn checkout(&self) -> WarpScratch {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| WarpScratch {
                outer_sc: EvalScratch::new(&self.outer_compiled, 64),
                coord_sc: EvalScratch::new(&self.coord_compiled, 64),
                outer_p: vec![0.0; self.outer_compiled.n_free()],
                coord_p: vec![0.0; self.coord_compiled.n_free()],
                u_buf: Vec::new(),
                coord_jac: Vec::new(),
                df_du: Vec::new(),
                outer_jets: vec![Jet2::constant(0.0); self.outer_compiled.n_free()],
                coord_jets: vec![Jet2::constant(0.0); self.coord_compiled.n_free()],
                u_jets: Vec::new(),
                f0: Vec::new(),
                u_plus: Vec::new(),
                u_minus: Vec::new(),
                hs: Vec::new(),
                fp: Vec::new(),
            })
    }

    fn checkin(&self, sc: WarpScratch) {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(sc);
    }
}

impl<X: Copy + Send + Sync + 'static> Component<X> for WarpX<X> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "WarpX"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn bound_derived_specs(&self) -> Vec<crate::component::BoundDerivedSpec> {
        let mut out = self.outer_compiled.all_bound_derived_specs();
        for item in self.coord_compiled.all_bound_derived_specs() {
            if !out.iter().any(|d| d.full_name == item.full_name) {
                out.push(item);
            }
        }
        out
    }

    fn are_local_params_jointly_linear(&self, local_slots: &[usize]) -> bool {
        if local_slots.is_empty() {
            return true;
        }
        let mut outer_idxs = Vec::new();
        for &slot in local_slots {
            let Some(&(o_opt, c_opt)) = self.slot_roles.get(slot) else {
                return false;
            };
            if c_opt.is_some() {
                return false;
            }
            if let Some(oi) = o_opt {
                outer_idxs.push(oi);
            }
        }
        outer_idxs.is_empty() || self.outer_compiled.is_jointly_linear(&outer_idxs)
    }

    fn eval_into(&self, x: &[X], local_params: &[f64], out: &mut [f64]) {
        let m = x.len();
        if m == 0 {
            return;
        }
        let mut sc = self.checkout();
        for (dst, &slot) in sc.outer_p.iter_mut().zip(self.outer_param_map.iter()) {
            *dst = local_params[slot];
        }
        for (dst, &slot) in sc.coord_p.iter_mut().zip(self.coord_param_map.iter()) {
            *dst = local_params[slot];
        }
        let Ok(u_slice) = self.coord_compiled.eval(&mut sc.coord_sc, x, &sc.coord_p) else {
            out.fill(f64::NAN);
            self.checkin(sc);
            return;
        };
        sc.u_buf.clear();
        sc.u_buf.extend_from_slice(u_slice);
        if let Ok(f_slice) = self
            .outer_compiled
            .eval(&mut sc.outer_sc, &sc.u_buf, &sc.outer_p)
        {
            out.copy_from_slice(f_slice);
        } else {
            out.fill(f64::NAN);
        }
        self.checkin(sc);
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[X],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        out.fill(0.0);
        jac_col_major.fill(0.0);
        if m == 0 {
            return true;
        }
        let mut sc = self.checkout();
        for (dst, &slot) in sc.outer_p.iter_mut().zip(self.outer_param_map.iter()) {
            *dst = local_params[slot];
        }
        for (dst, &slot) in sc.coord_p.iter_mut().zip(self.coord_param_map.iter()) {
            *dst = local_params[slot];
        }

        let Ok((u_slice, g_jac)) =
            self.coord_compiled
                .eval_and_jacobian(&mut sc.coord_sc, x, &sc.coord_p)
        else {
            self.checkin(sc);
            return false;
        };
        sc.u_buf.clear();
        sc.u_buf.extend_from_slice(u_slice);
        sc.coord_jac.clear();
        sc.coord_jac.extend_from_slice(g_jac);

        let Ok((f_slice, f_jac)) =
            self.outer_compiled
                .eval_and_jacobian(&mut sc.outer_sc, &sc.u_buf, &sc.outer_p)
        else {
            self.checkin(sc);
            return false;
        };
        out.copy_from_slice(f_slice);
        for (o_col, &slot) in self.outer_param_map.iter().enumerate() {
            let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
            let src = &f_jac[o_col * m..(o_col + 1) * m];
            for i in 0..m {
                dst[i] += src[i];
            }
        }

        if !self.coord_param_map.is_empty() {
            sc.df_du.resize(m, 0.0);
            if self
                .outer_compiled
                .eval_df_du(&mut sc.outer_sc, &sc.u_buf, &sc.outer_p, &mut sc.df_du)
                .is_err()
            {
                self.checkin(sc);
                return false;
            }
            for (c_col, &slot) in self.coord_param_map.iter().enumerate() {
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                let src = &sc.coord_jac[c_col * m..(c_col + 1) * m];
                for i in 0..m {
                    dst[i] += sc.df_du[i] * src[i];
                }
            }
        }
        self.checkin(sc);
        true
    }

    fn eval_jet2_into(&self, x: &[X], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let m = x.len();
        out.fill(Jet2::constant(0.0));
        if m == 0 {
            return true;
        }
        let mut sc = self.checkout();
        for (dst, &s) in sc.outer_jets.iter_mut().zip(self.outer_param_map.iter()) {
            *dst = local_jets[s];
        }
        for (dst, &s) in sc.coord_jets.iter_mut().zip(self.coord_param_map.iter()) {
            *dst = local_jets[s];
        }

        let Some(u_jets_slice) = self.coord_compiled.eval_unconstrained_jets(
            &mut sc.coord_sc,
            x,
            &sc.coord_jets,
        ) else {
            self.checkin(sc);
            return false;
        };
        sc.u_jets.clear();
        sc.u_jets.extend_from_slice(u_jets_slice);
        sc.u_buf.clear();
        sc.u_buf.extend(sc.u_jets.iter().map(|j| j.val));

        let Some(f0_slice) = self.outer_compiled.eval_unconstrained_jets(
            &mut sc.outer_sc,
            &sc.u_buf,
            &sc.outer_jets,
        ) else {
            self.checkin(sc);
            return false;
        };
        sc.f0.clear();
        sc.f0.extend_from_slice(f0_slice);

        // Fast path when coordinate tangent is stationary (u1 == 0 and u2 == 0 everywhere)
        if sc.u_jets.iter().all(|uj| uj.d1 == 0.0 && uj.d2 == 0.0) {
            out.copy_from_slice(&sc.f0);
            self.checkin(sc);
            return true;
        }

        for (dst, &slot) in sc.outer_p.iter_mut().zip(self.outer_param_map.iter()) {
            *dst = local_jets[slot].val;
        }
        sc.df_du.resize(m, 0.0);
        if self
            .outer_compiled
            .eval_df_du(&mut sc.outer_sc, &sc.u_buf, &sc.outer_p, &mut sc.df_du)
            .is_err()
        {
            self.checkin(sc);
            return false;
        }

        let u_min = sc.u_buf.iter().copied().fold(f64::INFINITY, f64::min);
        let u_max = sc.u_buf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span_scale = if u_min.is_finite() && u_max.is_finite() && u_max > u_min {
            (u_max - u_min) / (m.max(1) as f64)
        } else {
            0.0
        };
        let eps = f64::EPSILON.powf(0.25); // ~1.2e-4 optimal second-derivative step
        sc.u_plus.clear();
        sc.u_minus.clear();
        sc.hs.clear();
        for &ui in &sc.u_buf {
            let base = if span_scale > 0.0 {
                ui.abs().max(span_scale)
            } else if ui != 0.0 {
                ui.abs()
            } else {
                1.0
            };
            let h = eps * base.max(1e-30);
            sc.hs.push(h);
            sc.u_plus.push(ui + h);
            sc.u_minus.push(ui - h);
        }
        let Some(fp_slice) = self.outer_compiled.eval_unconstrained_jets(
            &mut sc.outer_sc,
            &sc.u_plus,
            &sc.outer_jets,
        ) else {
            self.checkin(sc);
            return false;
        };
        sc.fp.clear();
        sc.fp.extend_from_slice(fp_slice);
        let Some(fm_slice) = self.outer_compiled.eval_unconstrained_jets(
            &mut sc.outer_sc,
            &sc.u_minus,
            &sc.outer_jets,
        ) else {
            self.checkin(sc);
            return false;
        };

        for i in 0..m {
            let h = sc.hs[i];
            let fu = sc.df_du[i];
            let fuu = (2.0f64 * -sc.f0[i].val + sc.fp[i].val + fm_slice[i].val) / (h * h);
            let fut = (sc.fp[i].d1 - fm_slice[i].d1) / (2.0 * h);
            let u1 = sc.u_jets[i].d1;
            let u2 = sc.u_jets[i].d2;
            let d1 = fu * u1 + sc.f0[i].d1;
            let d2 = fu * u2 + fuu * u1 * u1 + (2.0 * fut) * u1 + sc.f0[i].d2;
            out[i] = Jet2::new(sc.f0[i].val, d1, d2);
        }
        self.checkin(sc);
        true
    }
}

impl Model<f64> {
    /// Convolve this 1D signal model with an instrumental response `kernel` model:
    /// $(f * k)(x) = \int_{-\text{half\_width}}^{+\text{half\_width}} f(x - u) \, k(u)\,du$,
    /// using composite Simpson quadrature (`n_points` odd, $\ge 3$) or trapezoidal rule
    /// (`n_points` even, $\ge 4$) with exact analytical Jacobians, second-order [`Jet2`]
    /// geodesic acceleration, [`VarPro`](crate::solvers::VarPro) signal linearity
    /// preservation, and automatic $O(M \log M)$ radix-2 FFT evaluation on grid-aligned
    /// uniform domains.
    pub fn convolve(
        self,
        kernel: Self,
        half_width: f64,
        n_points: usize,
    ) -> Result<Self> {
        let comp = Convolve1D::new(self, kernel, half_width, n_points)?;
        Ok(Self::leaf(comp))
    }

    /// Convolve this 1D signal model with `kernel` on a quadrature grid aligned to
    /// uniform data step `dx` (`half_width = half_steps * dx`, `n_points = 2 * half_steps + 1`),
    /// guaranteeing odd composite Simpson weights and $O(M \log M)$ radix-2 FFT evaluation
    /// on any uniform evaluation grid with spacing `dx`.
    pub fn convolve_grid(self, kernel: Self, dx: f64, half_steps: usize) -> Result<Self> {
        if !dx.is_finite() || dx <= 0.0 || half_steps == 0 {
            return Err(FitError::InvalidConfig(
                "Model::convolve_grid requires finite dx > 0 and half_steps >= 1",
            ));
        }
        let half_width = (half_steps as f64) * dx;
        let n_points = 2 * half_steps + 1;
        self.convolve(kernel, half_width, n_points)
    }

    /// Integrate this 1D model over uniform histogram bins of width `dx` centered at each
    /// coordinate `x_i`, returning the exact bin-averaged model
    /// $\bar{f}(x_i) = \frac{1}{\text{dx}} \int_{x_i - \text{dx}/2}^{x_i + \text{dx}/2} f(u)\,du$
    /// evaluated via `order`-point Gauss–Legendre quadrature.
    ///
    /// Eliminates finite-bin-width curvature bias when fitting narrow peaks ($\sigma \lesssim \text{dx}$)
    /// or steep exponentials to binned spectra while preserving [`VarPro`](crate::solvers::VarPro)
    /// linearity and [`Jet2`] geodesic acceleration.
    ///
    /// ## References
    /// - Baker, S., & Cousins, R. D. (1984). *"Clarification of the use of chi-square and
    ///   likelihood functions in fits to histograms."* *Nucl. Instrum. Methods Phys. Res.*
    ///   221(2), 437–442 (<https://doi.org/10.1016/0167-5087(84)90016-4>).
    pub fn integrate_bins(self, dx: f64, order: GaussOrder) -> Result<Self> {
        if !dx.is_finite() || dx <= 0.0 {
            return Err(FitError::InvalidConfig(
                "Model::integrate_bins requires finite dx > 0",
            ));
        }
        let comp = IntegrateBins::<f64>::new(self, order, Some(dx), true)?;
        Ok(Self::leaf(comp))
    }

    /// Integrate this 1D model over arbitrary variable-width histogram bins `[lo_i, hi_i]`
    /// (constructed from $m + 1$ edges via [`bin_intervals`]), returning a `Model<[f64; 2]>`.
    ///
    /// When `average` is `true`, evaluates the bin-averaged density
    /// $\frac{1}{\text{hi}_i - \text{lo}_i} \int_{\text{lo}_i}^{\text{hi}_i} f(u)\,du$;
    /// when `average` is `false`, evaluates total integrated bin counts
    /// $\int_{\text{lo}_i}^{\text{hi}_i} f(u)\,du$ (recommended for Poisson count histograms
    /// with non-uniform energy binning).
    ///
    /// ## References
    /// - Baker, S., & Cousins, R. D. (1984). *"Clarification of the use of chi-square and
    ///   likelihood functions in fits to histograms."* *Nucl. Instrum. Methods Phys. Res.*
    ///   221(2), 437–442 (<https://doi.org/10.1016/0167-5087(84)90016-4>).
    pub fn integrate_bin_edges(self, order: GaussOrder, average: bool) -> Result<Model<[f64; 2]>> {
        let comp = IntegrateBins::<[f64; 2]>::new(self, order, None, average)?;
        Ok(Model::leaf(comp))
    }

    /// Compose this 1D outer model $f(u; \theta_f)$ with a parametric coordinate-warping /
    /// calibration model $u = g(x; \theta_g)$, producing $h(x; \theta_f, \theta_g) = f(g(x; \theta_g); \theta_f)$
    /// over any domain `X` (e.g., fitting polynomial channel-to-energy gain/offset/nonlinearity
    /// simultaneously with spectral peaks or a [`FixedCurve::from_xy`](crate::component::FixedCurve::from_xy)
    /// reference spectrum, or mapping 2D coordinates into a 1D radial profile).
    ///
    /// Preserves [`VarPro`](crate::solvers::VarPro) linearity for outer linear parameters
    /// (amplitudes, baseline coefficients) while propagating exact chain-rule Jacobians and
    /// [`Jet2`] directional second derivatives across both $\theta_f$ and $\theta_g$.
    pub fn warp_x<X: Copy + Send + Sync + 'static>(
        self,
        coord_model: Model<X>,
    ) -> Result<Model<X>> {
        let comp = WarpX::new(self, coord_model)?;
        Ok(Model::leaf(comp))
    }
}

// ===========================================================================
// 2D Spatial Operators: 2D FFT PSF Convolution & 2D Gauss–Legendre Pixel Integration
// ===========================================================================

fn build_1d_quad_grid_and_weights(half_width: f64, n_points: usize) -> (f64, Vec<f64>, Vec<f64>) {
    let du = (2.0 * half_width) / ((n_points - 1) as f64);
    let grid: Vec<f64> = (0..n_points)
        .map(|q| du * (q as f64) + -half_width)
        .collect();
    let mut weights = vec![du; n_points];
    if n_points % 2 == 1 {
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
        weights[0] = 0.5 * du;
        weights[n_points - 1] = 0.5 * du;
    }
    (du, grid, weights)
}

#[derive(Debug, Clone, Copy)]
struct UniformGrid2DSpec {
    nx: usize,
    ny: usize,
    rx: usize,
    ry: usize,
    x0: f64,
    y0: f64,
    row_major: bool,
}

/// Detect whether `xy` forms a row-major (`y` outer, `x` inner) or column-major (`x` outer, `y` inner)
/// uniform 2D grid with spacing `(dx, dy) = (rx * du, ry * dv)` for integer `rx, ry in 1..=8`.
fn detect_uniform_grid_2d(xy: &[[f64; 2]], du: f64, dv: f64) -> Option<UniformGrid2DSpec> {
    let m = xy.len();
    if m < 4 || !du.is_finite() || du <= 0.0 || !dv.is_finite() || dv <= 0.0 {
        return None;
    }
    let [x0, y0] = xy[0];
    if !x0.is_finite() || !y0.is_finite() {
        return None;
    }

    // Check row-major first: y constant on first row, x advances by dx > 0
    if (xy[1][1] - y0).abs() <= 1e-11 * dv.max(1.0) && xy[1][0] > x0 {
        let dx = xy[1][0] - x0;
        let rx_f = (dx / du).round();
        if (1.0..=8.0).contains(&rx_f) && ((dx / du) - rx_f).abs() <= 1e-9 * rx_f {
            let tol_x = 1e-9 * dx;
            let mut nx = 1_usize;
            while nx < m && (xy[nx][1] - y0).abs() <= 1e-9 * dv.max(dx) {
                if (xy[nx][0] - (dx * (nx as f64) + x0)).abs() > tol_x {
                    nx = 0;
                    break;
                }
                nx += 1;
            }
            if nx >= 2 && m.is_multiple_of(nx) {
                let ny = m / nx;
                if ny >= 2 {
                    let dy = xy[nx][1] - y0;
                    let ry_f = (dy / dv).round();
                    if dy > 0.0
                        && (1.0..=8.0).contains(&ry_f)
                        && ((dy / dv) - ry_f).abs() <= 1e-9 * ry_f
                    {
                        let tol_y = 1e-9 * dy;
                        let mut ok = true;
                        'outer_rm: for iy in 0..ny {
                            let y_exp = dy * (iy as f64) + y0;
                            for ix in 0..nx {
                                let [px, py] = xy[iy * nx + ix];
                                if (px - (dx * (ix as f64) + x0)).abs() > tol_x
                                    || (py - y_exp).abs() > tol_y
                                {
                                    ok = false;
                                    break 'outer_rm;
                                }
                            }
                        }
                        if ok {
                            return Some(UniformGrid2DSpec {
                                nx,
                                ny,
                                rx: rx_f as usize,
                                ry: ry_f as usize,
                                x0,
                                y0,
                                row_major: true,
                            });
                        }
                    }
                }
            }
        }
    }

    // Check column-major: x constant on first column, y advances by dy > 0
    if (xy[1][0] - x0).abs() <= 1e-11 * du.max(1.0) && xy[1][1] > y0 {
        let dy = xy[1][1] - y0;
        let ry_f = (dy / dv).round();
        if (1.0..=8.0).contains(&ry_f) && ((dy / dv) - ry_f).abs() <= 1e-9 * ry_f {
            let tol_y = 1e-9 * dy;
            let mut ny = 1_usize;
            while ny < m && (xy[ny][0] - x0).abs() <= 1e-9 * du.max(dy) {
                if (xy[ny][1] - (dy * (ny as f64) + y0)).abs() > tol_y {
                    ny = 0;
                    break;
                }
                ny += 1;
            }
            if ny >= 2 && m.is_multiple_of(ny) {
                let nx = m / ny;
                if nx >= 2 {
                    let dx = xy[ny][0] - x0;
                    let rx_f = (dx / du).round();
                    if dx > 0.0
                        && (1.0..=8.0).contains(&rx_f)
                        && ((dx / du) - rx_f).abs() <= 1e-9 * rx_f
                    {
                        let tol_x = 1e-9 * dx;
                        let mut ok = true;
                        'outer_cm: for ix in 0..nx {
                            let x_exp = dx * (ix as f64) + x0;
                            for iy in 0..ny {
                                let [px, py] = xy[ix * ny + iy];
                                if (px - x_exp).abs() > tol_x
                                    || (py - (dy * (iy as f64) + y0)).abs() > tol_y
                                {
                                    ok = false;
                                    break 'outer_cm;
                                }
                            }
                        }
                        if ok {
                            return Some(UniformGrid2DSpec {
                                nx,
                                ny,
                                rx: rx_f as usize,
                                ry: ry_f as usize,
                                x0,
                                y0,
                                row_major: false,
                            });
                        }
                    }
                }
            }
        }
    }
    None
}

#[derive(Debug)]
struct Convolve2DScratch {
    sig_sc: EvalScratch,
    ker_sc: EvalScratch,
    sig_p: Vec<f64>,
    ker_p: Vec<f64>,
    k_vals: Vec<f64>,
    k_jac: Vec<f64>,
    xy_work: Vec<[f64; 2]>,
    fft_a: Vec<(f64, f64)>,
    fft_b: Vec<(f64, f64)>,
    fft_c: Vec<(f64, f64)>,
    col_tmp: Vec<(f64, f64)>,
    f_ext_buf: Vec<f64>,
    f_jac_buf: Vec<f64>,
    sig_jets: Vec<Jet2>,
    ker_jets: Vec<Jet2>,
    k_jets: Vec<Jet2>,
}

impl Convolve2DScratch {
    fn new(sig: &CompiledModel<[f64; 2]>, ker: &CompiledModel<[f64; 2]>, n_q: usize) -> Self {
        Self {
            sig_sc: EvalScratch::new(sig, 64),
            ker_sc: EvalScratch::new(ker, n_q),
            sig_p: vec![0.0; sig.n_free()],
            ker_p: vec![0.0; ker.n_free()],
            k_vals: vec![0.0; n_q],
            k_jac: vec![0.0; n_q * ker.n_free()],
            xy_work: Vec::new(),
            fft_a: Vec::new(),
            fft_b: Vec::new(),
            fft_c: Vec::new(),
            col_tmp: Vec::new(),
            f_ext_buf: Vec::new(),
            f_jac_buf: Vec::new(),
            sig_jets: vec![Jet2::constant(0.0); sig.n_free()],
            ker_jets: vec![Jet2::constant(0.0); ker.n_free()],
            k_jets: Vec::new(),
        }
    }
}

/// 2D PSF convolution component
/// $(f * k)(x, y) = \int_{-W_y}^{W_y} \int_{-W_x}^{W_x} f(x - u, y - v)\, k(u, v)\,du\,dv$,
/// evaluated via $O(M \log M)$ 2D radix-2 FFT on regular 2D grids or pooled 2D composite
/// Simpson/trapezoidal quadrature on scattered `[f64; 2]` point clouds.
#[derive(Clone)]
struct Convolve2D {
    prefix: String,
    signal_compiled: CompiledModel<[f64; 2]>,
    kernel_compiled: CompiledModel<[f64; 2]>,
    specs: Vec<ParamSpec>,
    sig_param_map: Vec<usize>,
    ker_param_map: Vec<usize>,
    slot_roles: Vec<(Option<usize>, Option<usize>)>,
    half_width_x: f64,
    half_width_y: f64,
    du: f64,
    dv: f64,
    n_u: usize,
    n_v: usize,
    uv_grid: Vec<[f64; 2]>,
    weights_2d: Vec<f64>,
    pool: Arc<Mutex<Vec<Convolve2DScratch>>>,
}

impl std::fmt::Debug for Convolve2D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Convolve2D")
            .field("half_width_x", &self.half_width_x)
            .field("half_width_y", &self.half_width_y)
            .field("n_u", &self.n_u)
            .field("n_v", &self.n_v)
            .field("n_params", &self.specs.len())
            .finish()
    }
}

impl Convolve2D {
    fn new(
        signal: Model<[f64; 2]>,
        kernel: Model<[f64; 2]>,
        half_width_x: f64,
        half_width_y: f64,
        n_u: usize,
        n_v: usize,
    ) -> Result<Self> {
        if !half_width_x.is_finite()
            || half_width_x <= 0.0
            || !half_width_y.is_finite()
            || half_width_y <= 0.0
        {
            return Err(FitError::InvalidConfig(
                "Model::convolve_2d requires finite half_width_x > 0 and half_width_y > 0",
            ));
        }
        if n_u < 3 || n_v < 3 {
            return Err(FitError::InvalidConfig(
                "Model::convolve_2d requires n_u >= 3 and n_v >= 3",
            ));
        }

        let signal_compiled = compile_unconstrained_submodel(&signal)?;
        let kernel_compiled = compile_unconstrained_submodel(&kernel)?;
        let ker_has_params = kernel_compiled.n_free() > 0;

        let mut specs: Vec<ParamSpec> = Vec::new();
        let mut name_to_slot: HashMap<String, usize> = HashMap::new();
        let mut slot_roles: Vec<(Option<usize>, Option<usize>)> = Vec::new();

        let sig_specs = spec_table_for_model(&signal);
        let mut sig_param_map = vec![0_usize; signal_compiled.n_free()];
        for (free_i, &param_idx) in signal_compiled.mapping.free_to_param.iter().enumerate() {
            let full_name = &signal_compiled.mapping.names[param_idx];
            let slot = if let Some(&existing) = name_to_slot.get(full_name) {
                slot_roles[existing].0 = Some(param_idx);
                existing
            } else {
                let s = specs.len();
                let mut sp = sig_specs[full_name];
                sp.linearity = if !ker_has_params && signal_compiled.is_linear_param(param_idx) {
                    ParamLinearity::Linear
                } else {
                    ParamLinearity::Nonlinear
                };
                specs.push(sp);
                slot_roles.push((Some(param_idx), None));
                name_to_slot.insert(full_name.clone(), s);
                s
            };
            sig_param_map[free_i] = slot;
        }

        let ker_specs = spec_table_for_model(&kernel);
        let mut ker_param_map = vec![0_usize; kernel_compiled.n_free()];
        for (free_i, &param_idx) in kernel_compiled.mapping.free_to_param.iter().enumerate() {
            let full_name = &kernel_compiled.mapping.names[param_idx];
            let slot = if let Some(&existing) = name_to_slot.get(full_name) {
                specs[existing].linearity = ParamLinearity::Nonlinear;
                slot_roles[existing].1 = Some(param_idx);
                existing
            } else {
                let s = specs.len();
                let mut sp = ker_specs[full_name];
                sp.linearity = if signal_compiled.n_free() == 0
                    && kernel_compiled.is_linear_param(param_idx)
                {
                    ParamLinearity::Linear
                } else {
                    ParamLinearity::Nonlinear
                };
                specs.push(sp);
                slot_roles.push((None, Some(param_idx)));
                name_to_slot.insert(full_name.clone(), s);
                s
            };
            ker_param_map[free_i] = slot;
        }

        let (du, u_pts, w_u) = build_1d_quad_grid_and_weights(half_width_x, n_u);
        let (dv, v_pts, w_v) = build_1d_quad_grid_and_weights(half_width_y, n_v);
        let mut uv_grid = Vec::with_capacity(n_u * n_v);
        let mut weights_2d = Vec::with_capacity(n_u * n_v);
        for (qv, &vj) in v_pts.iter().enumerate() {
            for (qu, &ui) in u_pts.iter().enumerate() {
                uv_grid.push([ui, vj]);
                weights_2d.push(w_u[qu] * w_v[qv]);
            }
        }

        Ok(Self {
            prefix: String::new(),
            signal_compiled,
            kernel_compiled,
            specs,
            sig_param_map,
            ker_param_map,
            slot_roles,
            half_width_x,
            half_width_y,
            du,
            dv,
            n_u,
            n_v,
            uv_grid,
            weights_2d,
            pool: Arc::new(Mutex::new(Vec::new())),
        })
    }

    fn checkout(&self) -> Convolve2DScratch {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| {
                Convolve2DScratch::new(
                    &self.signal_compiled,
                    &self.kernel_compiled,
                    self.uv_grid.len(),
                )
            })
    }

    fn checkin(&self, sc: Convolve2DScratch) {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(sc);
    }
}

impl Component<[f64; 2]> for Convolve2D {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "Convolve2D"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn bound_derived_specs(&self) -> Vec<crate::component::BoundDerivedSpec> {
        let mut out = self.signal_compiled.all_bound_derived_specs();
        for item in self.kernel_compiled.all_bound_derived_specs() {
            if !out.iter().any(|d| d.full_name == item.full_name) {
                out.push(item);
            }
        }
        out
    }

    fn are_local_params_jointly_linear(&self, local_slots: &[usize]) -> bool {
        if local_slots.is_empty() {
            return true;
        }
        let mut sig_idxs = Vec::new();
        let mut ker_idxs = Vec::new();
        for &slot in local_slots {
            let Some(&(s_opt, k_opt)) = self.slot_roles.get(slot) else {
                return false;
            };
            if s_opt.is_some() && k_opt.is_some() {
                return false;
            }
            if let Some(si) = s_opt {
                sig_idxs.push(si);
            }
            if let Some(ki) = k_opt {
                ker_idxs.push(ki);
            }
        }
        if !sig_idxs.is_empty() && !ker_idxs.is_empty() {
            return false;
        }
        if !sig_idxs.is_empty() {
            return self.signal_compiled.is_jointly_linear(&sig_idxs);
        }
        if !ker_idxs.is_empty() {
            return self.kernel_compiled.is_jointly_linear(&ker_idxs);
        }
        true
    }

    fn guess(&self, xy: &[[f64; 2]], z: &[f64], params: &mut Parameters) {
        self.signal_compiled.source_model.guess(xy, z, params);
    }

    fn eval_into(&self, xy: &[[f64; 2]], local_params: &[f64], out: &mut [f64]) {
        let m = xy.len();
        out.fill(0.0);
        if m == 0 {
            return;
        }
        let n_q = self.uv_grid.len();
        let mut sc = self.checkout();
        for (dst, &slot) in sc.sig_p.iter_mut().zip(self.sig_param_map.iter()) {
            *dst = local_params[slot];
        }
        for (dst, &slot) in sc.ker_p.iter_mut().zip(self.ker_param_map.iter()) {
            *dst = local_params[slot];
        }

        let Ok(kv) = self
            .kernel_compiled
            .eval(&mut sc.ker_sc, &self.uv_grid, &sc.ker_p)
        else {
            out.fill(f64::NAN);
            self.checkin(sc);
            return;
        };
        sc.k_vals.copy_from_slice(kv);

        if m * n_q >= 64
            && let Some(gs) = detect_uniform_grid_2d(xy, self.du, self.dv)
        {
            let lx = (gs.nx - 1) * gs.rx + self.n_u;
            let ly = (gs.ny - 1) * gs.ry + self.n_v;
            let l_tot = lx * ly;
            sc.xy_work.resize(l_tot, [0.0, 0.0]);
            let zx0 = gs.x0 - self.half_width_x;
            let zy0 = gs.y0 - self.half_width_y;
            for ty in 0..ly {
                let zv = self.dv * (ty as f64) + zy0;
                let row = ty * lx;
                for tx in 0..lx {
                    sc.xy_work[row + tx] = [self.du * (tx as f64) + zx0, zv];
                }
            }
            let Ok(f_ext) = self
                .signal_compiled
                .eval(&mut sc.sig_sc, &sc.xy_work, &sc.sig_p)
            else {
                out.fill(f64::NAN);
                self.checkin(sc);
                return;
            };
            let n_fft_x = (lx + self.n_u - 1).next_power_of_two().max(2);
            let n_fft_y = (ly + self.n_v - 1).next_power_of_two().max(2);
            let n_fft_tot = n_fft_x * n_fft_y;
            sc.fft_a.resize(n_fft_tot, (0.0, 0.0));
            sc.fft_b.resize(n_fft_tot, (0.0, 0.0));
            sc.fft_a.fill((0.0, 0.0));
            sc.fft_b.fill((0.0, 0.0));
            for ty in 0..ly {
                let src_off = ty * lx;
                let dst_off = ty * n_fft_x;
                for tx in 0..lx {
                    sc.fft_a[dst_off + tx] = (f_ext[src_off + tx], 0.0);
                }
            }
            for qv in 0..self.n_v {
                let src_off = qv * self.n_u;
                let dst_off = qv * n_fft_x;
                for qu in 0..self.n_u {
                    let q = src_off + qu;
                    sc.fft_b[dst_off + qu] = (self.weights_2d[q] * sc.k_vals[q], 0.0);
                }
            }
            let Convolve2DScratch {
                fft_a,
                fft_b,
                col_tmp,
                ..
            } = &mut sc;
            radix2_fft_2d(fft_a, n_fft_y, n_fft_x, false, col_tmp);
            radix2_fft_2d(fft_b, n_fft_y, n_fft_x, false, col_tmp);
            for ((ar, ai), &(br, bi)) in fft_a.iter_mut().zip(fft_b.iter()) {
                let nr = *ar * br - *ai * bi;
                let ni = *ar * bi + *ai * br;
                *ar = nr;
                *ai = ni;
            }
            radix2_fft_2d(fft_a, n_fft_y, n_fft_x, true, col_tmp);
            let off_x = self.n_u - 1;
            let off_y = self.n_v - 1;
            for iy in 0..gs.ny {
                let fy = iy * gs.ry + off_y;
                for ix in 0..gs.nx {
                    let fx = ix * gs.rx + off_x;
                    let out_idx = if gs.row_major {
                        iy * gs.nx + ix
                    } else {
                        ix * gs.ny + iy
                    };
                    out[out_idx] = sc.fft_a[fy * n_fft_x + fx].0;
                }
            }
            self.checkin(sc);
            return;
        }

        sc.xy_work.resize(m, [0.0, 0.0]);
        for (q, &[uq, vq]) in self.uv_grid.iter().enumerate() {
            let wk = self.weights_2d[q] * sc.k_vals[q];
            if wk == 0.0 {
                continue;
            }
            for (dst, &[xi, yi]) in sc.xy_work.iter_mut().zip(xy.iter()) {
                *dst = [xi - uq, yi - vq];
            }
            let Ok(f_vals) = self
                .signal_compiled
                .eval(&mut sc.sig_sc, &sc.xy_work, &sc.sig_p)
            else {
                out.fill(f64::NAN);
                self.checkin(sc);
                return;
            };
            for (oi, &fi) in out.iter_mut().zip(f_vals.iter()) {
                *oi += wk * fi;
            }
        }
        self.checkin(sc);
    }

    fn eval_and_jacobian_into(
        &self,
        xy: &[[f64; 2]],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = xy.len();
        let n_q = self.uv_grid.len();
        out.fill(0.0);
        jac_col_major.fill(0.0);
        if m == 0 {
            return true;
        }
        let mut sc = self.checkout();
        for (dst, &slot) in sc.sig_p.iter_mut().zip(self.sig_param_map.iter()) {
            *dst = local_params[slot];
        }
        for (dst, &slot) in sc.ker_p.iter_mut().zip(self.ker_param_map.iter()) {
            *dst = local_params[slot];
        }

        let Ok((kv, kj)) =
            self.kernel_compiled
                .eval_and_jacobian(&mut sc.ker_sc, &self.uv_grid, &sc.ker_p)
        else {
            self.checkin(sc);
            return false;
        };
        sc.k_vals.copy_from_slice(kv);
        sc.k_jac.copy_from_slice(kj);

        if m * n_q >= 64
            && let Some(gs) = detect_uniform_grid_2d(xy, self.du, self.dv)
        {
            let lx = (gs.nx - 1) * gs.rx + self.n_u;
            let ly = (gs.ny - 1) * gs.ry + self.n_v;
            let l_tot = lx * ly;
            sc.xy_work.resize(l_tot, [0.0, 0.0]);
            let zx0 = gs.x0 - self.half_width_x;
            let zy0 = gs.y0 - self.half_width_y;
            for ty in 0..ly {
                let zv = self.dv * (ty as f64) + zy0;
                let row = ty * lx;
                for tx in 0..lx {
                    sc.xy_work[row + tx] = [self.du * (tx as f64) + zx0, zv];
                }
            }
            let Ok((f_ext, f_jac_ext)) =
                self.signal_compiled
                    .eval_and_jacobian(&mut sc.sig_sc, &sc.xy_work, &sc.sig_p)
            else {
                self.checkin(sc);
                return false;
            };
            sc.f_ext_buf.clear();
            sc.f_ext_buf.extend_from_slice(f_ext);
            sc.f_jac_buf.clear();
            sc.f_jac_buf.extend_from_slice(f_jac_ext);

            let n_fft_x = (lx + self.n_u - 1).next_power_of_two().max(2);
            let n_fft_y = (ly + self.n_v - 1).next_power_of_two().max(2);
            let n_fft_tot = n_fft_x * n_fft_y;
            sc.fft_a.resize(n_fft_tot, (0.0, 0.0));
            sc.fft_b.resize(n_fft_tot, (0.0, 0.0));
            sc.fft_c.resize(n_fft_tot, (0.0, 0.0));
            sc.fft_a.fill((0.0, 0.0));
            sc.fft_b.fill((0.0, 0.0));
            for ty in 0..ly {
                let src_off = ty * lx;
                let dst_off = ty * n_fft_x;
                for tx in 0..lx {
                    sc.fft_a[dst_off + tx] = (sc.f_ext_buf[src_off + tx], 0.0);
                }
            }
            for qv in 0..self.n_v {
                let src_off = qv * self.n_u;
                let dst_off = qv * n_fft_x;
                for qu in 0..self.n_u {
                    let q = src_off + qu;
                    sc.fft_b[dst_off + qu] = (self.weights_2d[q] * sc.k_vals[q], 0.0);
                }
            }
            {
                let Convolve2DScratch {
                    fft_a,
                    fft_b,
                    fft_c,
                    col_tmp,
                    ..
                } = &mut sc;
                radix2_fft_2d(fft_a, n_fft_y, n_fft_x, false, col_tmp);
                radix2_fft_2d(fft_b, n_fft_y, n_fft_x, false, col_tmp);
                for i in 0..n_fft_tot {
                    let (ar, ai) = fft_a[i];
                    let (br, bi) = fft_b[i];
                    fft_c[i] = (ar * br + -(ai * bi), ar * bi + ai * br);
                }
                radix2_fft_2d(fft_c, n_fft_y, n_fft_x, true, col_tmp);
            }
            let off_x = self.n_u - 1;
            let off_y = self.n_v - 1;
            for iy in 0..gs.ny {
                let fy = iy * gs.ry + off_y;
                for ix in 0..gs.nx {
                    let fx = ix * gs.rx + off_x;
                    let out_idx = if gs.row_major {
                        iy * gs.nx + ix
                    } else {
                        ix * gs.ny + iy
                    };
                    out[out_idx] = sc.fft_c[fy * n_fft_x + fx].0;
                }
            }

            // Signal parameter Jacobian columns
            for (s_col, &slot) in self.sig_param_map.iter().enumerate() {
                sc.fft_c.fill((0.0, 0.0));
                let src = &sc.f_jac_buf[s_col * l_tot..(s_col + 1) * l_tot];
                for ty in 0..ly {
                    let src_off = ty * lx;
                    let dst_off = ty * n_fft_x;
                    for tx in 0..lx {
                        sc.fft_c[dst_off + tx] = (src[src_off + tx], 0.0);
                    }
                }
                {
                    let Convolve2DScratch {
                        fft_b,
                        fft_c,
                        col_tmp,
                        ..
                    } = &mut sc;
                    radix2_fft_2d(fft_c, n_fft_y, n_fft_x, false, col_tmp);
                    for ((cr, ci), &(br, bi)) in fft_c.iter_mut().zip(fft_b.iter()) {
                        let nr = *cr * br - *ci * bi;
                        let ni = *cr * bi + *ci * br;
                        *cr = nr;
                        *ci = ni;
                    }
                    radix2_fft_2d(fft_c, n_fft_y, n_fft_x, true, col_tmp);
                }
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                for iy in 0..gs.ny {
                    let fy = iy * gs.ry + off_y;
                    for ix in 0..gs.nx {
                        let fx = ix * gs.rx + off_x;
                        let out_idx = if gs.row_major {
                            iy * gs.nx + ix
                        } else {
                            ix * gs.ny + iy
                        };
                        dst[out_idx] += sc.fft_c[fy * n_fft_x + fx].0;
                    }
                }
            }

            // PSF kernel parameter Jacobian columns
            for (k_col, &slot) in self.ker_param_map.iter().enumerate() {
                sc.fft_c.fill((0.0, 0.0));
                for qv in 0..self.n_v {
                    let src_off = qv * self.n_u;
                    let dst_off = qv * n_fft_x;
                    for qu in 0..self.n_u {
                        let q = src_off + qu;
                        sc.fft_c[dst_off + qu] =
                            (self.weights_2d[q] * sc.k_jac[k_col * n_q + q], 0.0);
                    }
                }
                {
                    let Convolve2DScratch {
                        fft_a,
                        fft_c,
                        col_tmp,
                        ..
                    } = &mut sc;
                    radix2_fft_2d(fft_c, n_fft_y, n_fft_x, false, col_tmp);
                    for ((cr, ci), &(ar, ai)) in fft_c.iter_mut().zip(fft_a.iter()) {
                        let nr = ar * *cr + -(ai * *ci);
                        let ni = ar * *ci + ai * *cr;
                        *cr = nr;
                        *ci = ni;
                    }
                    radix2_fft_2d(fft_c, n_fft_y, n_fft_x, true, col_tmp);
                }
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                for iy in 0..gs.ny {
                    let fy = iy * gs.ry + off_y;
                    for ix in 0..gs.nx {
                        let fx = ix * gs.rx + off_x;
                        let out_idx = if gs.row_major {
                            iy * gs.nx + ix
                        } else {
                            ix * gs.ny + iy
                        };
                        dst[out_idx] += sc.fft_c[fy * n_fft_x + fx].0;
                    }
                }
            }

            self.checkin(sc);
            return true;
        }

        sc.xy_work.resize(m, [0.0, 0.0]);
        for (q, &[uq, vq]) in self.uv_grid.iter().enumerate() {
            let wq = self.weights_2d[q];
            let kq = sc.k_vals[q];
            for (dst, &[xi, yi]) in sc.xy_work.iter_mut().zip(xy.iter()) {
                *dst = [xi - uq, yi - vq];
            }
            let Ok((f_vals, f_jac)) =
                self.signal_compiled
                    .eval_and_jacobian(&mut sc.sig_sc, &sc.xy_work, &sc.sig_p)
            else {
                self.checkin(sc);
                return false;
            };
            let wk = wq * kq;
            for i in 0..m {
                out[i] += wk * f_vals[i];
            }
            for (s_col, &slot) in self.sig_param_map.iter().enumerate() {
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                let src = &f_jac[s_col * m..(s_col + 1) * m];
                for i in 0..m {
                    dst[i] += wk * src[i];
                }
            }
            for (k_col, &slot) in self.ker_param_map.iter().enumerate() {
                let w_dk = wq * sc.k_jac[k_col * n_q + q];
                if w_dk == 0.0 {
                    continue;
                }
                let dst = &mut jac_col_major[slot * m..(slot + 1) * m];
                for i in 0..m {
                    dst[i] += w_dk * f_vals[i];
                }
            }
        }
        self.checkin(sc);
        true
    }

    fn eval_jet2_into(&self, xy: &[[f64; 2]], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let m = xy.len();
        out.fill(Jet2::constant(0.0));
        if m == 0 {
            return true;
        }
        let mut sc = self.checkout();
        for (dst, &s) in sc.sig_jets.iter_mut().zip(self.sig_param_map.iter()) {
            *dst = local_jets[s];
        }
        for (dst, &s) in sc.ker_jets.iter_mut().zip(self.ker_param_map.iter()) {
            *dst = local_jets[s];
        }

        let Some(k_jets_slice) = self.kernel_compiled.eval_unconstrained_jets(
            &mut sc.ker_sc,
            &self.uv_grid,
            &sc.ker_jets,
        ) else {
            self.checkin(sc);
            return false;
        };
        sc.k_jets.clear();
        sc.k_jets.extend_from_slice(k_jets_slice);

        sc.xy_work.resize(m, [0.0, 0.0]);
        for (q, &[uq, vq]) in self.uv_grid.iter().enumerate() {
            let wk_jet = Jet2::constant(self.weights_2d[q]) * sc.k_jets[q];
            for (dst, &[xi, yi]) in sc.xy_work.iter_mut().zip(xy.iter()) {
                *dst = [xi - uq, yi - vq];
            }
            let Some(f_jets) = self.signal_compiled.eval_unconstrained_jets(
                &mut sc.sig_sc,
                &sc.xy_work,
                &sc.sig_jets,
            ) else {
                self.checkin(sc);
                return false;
            };
            for (oi, &fj) in out.iter_mut().zip(f_jets.iter()) {
                *oi += wk_jet * fj;
            }
        }
        self.checkin(sc);
        true
    }
}

/// Convert strictly ascending $x$- and $y$-edge slices (`nx + 1` and `ny + 1` edges) into
/// `nx * ny` row-major (`y` outer, `x` inner) `[x_lo, x_hi, y_lo, y_hi]` pixel boxes
/// suitable for [`Model::integrate_bin_edges_2d`].
pub fn bin_intervals_2d(x_edges: &[f64], y_edges: &[f64]) -> Result<Vec<[f64; 4]>> {
    let xb = bin_intervals(x_edges)?;
    let yb = bin_intervals(y_edges)?;
    let mut boxes = Vec::with_capacity(xb.len() * yb.len());
    for &[ylo, yhi] in &yb {
        for &[xlo, xhi] in &xb {
            boxes.push([xlo, xhi, ylo, yhi]);
        }
    }
    Ok(boxes)
}

trait BinDomain2D: Copy + Send + Sync + 'static {
    fn center_and_size(self, uniform_dxy: Option<(f64, f64)>) -> (f64, f64, f64, f64);
}

impl BinDomain2D for [f64; 2] {
    #[inline]
    fn center_and_size(self, uniform_dxy: Option<(f64, f64)>) -> (f64, f64, f64, f64) {
        let (dx, dy) = uniform_dxy.unwrap_or((1.0, 1.0));
        (self[0], self[1], dx, dy)
    }
}

impl BinDomain2D for [f64; 4] {
    #[inline]
    fn center_and_size(self, _uniform_dxy: Option<(f64, f64)>) -> (f64, f64, f64, f64) {
        (
            0.5 * (self[0] + self[1]),
            0.5 * (self[2] + self[3]),
            self[1] - self[0],
            self[3] - self[2],
        )
    }
}

#[derive(Debug)]
struct Bin2DScratch {
    inner_sc: EvalScratch,
    xy_quad: Vec<[f64; 2]>,
    area_per_bin: Vec<f64>,
}

#[derive(Clone)]
struct IntegrateBins2D<X: BinDomain2D> {
    prefix: String,
    inner_compiled: CompiledModel<[f64; 2]>,
    specs: Vec<ParamSpec>,
    param_indices: Vec<usize>,
    order: GaussOrder,
    uniform_dxy: Option<(f64, f64)>,
    average: bool,
    pool: Arc<Mutex<Vec<Bin2DScratch>>>,
    _marker: std::marker::PhantomData<X>,
}

impl<X: BinDomain2D> std::fmt::Debug for IntegrateBins2D<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntegrateBins2D")
            .field("order", &self.order)
            .field("uniform_dxy", &self.uniform_dxy)
            .field("average", &self.average)
            .finish()
    }
}

impl<X: BinDomain2D> IntegrateBins2D<X> {
    fn new(
        inner: Model<[f64; 2]>,
        order: GaussOrder,
        uniform_dxy: Option<(f64, f64)>,
        average: bool,
    ) -> Result<Self> {
        let inner_compiled = compile_unconstrained_submodel(&inner)?;
        let spec_table = spec_table_for_model(&inner);
        let mut specs = Vec::with_capacity(inner_compiled.n_free());
        let mut param_indices = Vec::with_capacity(inner_compiled.n_free());
        for &pi in &inner_compiled.mapping.free_to_param {
            let full = &inner_compiled.mapping.names[pi];
            let mut sp = spec_table[full];
            sp.linearity = if inner_compiled.is_linear_param(pi) {
                ParamLinearity::Linear
            } else {
                ParamLinearity::Nonlinear
            };
            specs.push(sp);
            param_indices.push(pi);
        }
        Ok(Self {
            prefix: String::new(),
            inner_compiled,
            specs,
            param_indices,
            order,
            uniform_dxy,
            average,
            pool: Arc::new(Mutex::new(Vec::new())),
            _marker: std::marker::PhantomData,
        })
    }

    fn checkout(&self) -> Bin2DScratch {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| Bin2DScratch {
                inner_sc: EvalScratch::new(&self.inner_compiled, 64),
                xy_quad: Vec::new(),
                area_per_bin: Vec::new(),
            })
    }

    fn checkin(&self, sc: Bin2DScratch) {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(sc);
    }
}

impl<X: BinDomain2D> Component<X> for IntegrateBins2D<X> {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "IntegrateBins2D"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn bound_derived_specs(&self) -> Vec<crate::component::BoundDerivedSpec> {
        self.inner_compiled.all_bound_derived_specs()
    }

    fn are_local_params_jointly_linear(&self, local_slots: &[usize]) -> bool {
        if local_slots.is_empty() {
            return true;
        }
        let idxs: Vec<usize> = local_slots
            .iter()
            .filter_map(|&s| self.param_indices.get(s).copied())
            .collect();
        idxs.len() == local_slots.len() && self.inner_compiled.is_jointly_linear(&idxs)
    }

    fn guess(&self, x: &[X], z: &[f64], params: &mut Parameters) {
        let mids: Vec<[f64; 2]> = x
            .iter()
            .map(|&b| {
                let (cx, cy, _, _) = b.center_and_size(self.uniform_dxy);
                [cx, cy]
            })
            .collect();
        if self.average {
            self.inner_compiled.source_model.guess(&mids, z, params);
        } else {
            let density_z: Vec<f64> = x
                .iter()
                .zip(z.iter())
                .map(|(&b, &zi)| {
                    let (_, _, wx, wy) = b.center_and_size(self.uniform_dxy);
                    let a = wx * wy;
                    if a > 0.0 { zi / a } else { zi }
                })
                .collect();
            self.inner_compiled
                .source_model
                .guess(&mids, &density_z, params);
        }
    }

    fn eval_into(&self, x: &[X], local_params: &[f64], out: &mut [f64]) {
        let m = x.len();
        out.fill(0.0);
        if m == 0 {
            return;
        }
        let (nodes, weights) = self.order.nodes_and_unit_weights();
        let n_q1 = nodes.len();
        let n_q2 = n_q1 * n_q1;
        let mut sc = self.checkout();
        sc.xy_quad.resize(m * n_q2, [0.0, 0.0]);
        sc.area_per_bin.resize(m, 1.0);
        for (i, &bin) in x.iter().enumerate() {
            let (cx, cy, wx, wy) = bin.center_and_size(self.uniform_dxy);
            sc.area_per_bin[i] = if self.average { 1.0 } else { wx * wy };
            for (qy, &ny_node) in nodes.iter().enumerate() {
                let py = ny_node * wy + cy;
                for (qx, &nx_node) in nodes.iter().enumerate() {
                    let q = qy * n_q1 + qx;
                    sc.xy_quad[q * m + i] = [nx_node * wx + cx, py];
                }
            }
        }
        let Ok(f_all) = self
            .inner_compiled
            .eval(&mut sc.inner_sc, &sc.xy_quad, local_params)
        else {
            out.fill(f64::NAN);
            self.checkin(sc);
            return;
        };
        for qy in 0..n_q1 {
            for qx in 0..n_q1 {
                let q = qy * n_q1 + qx;
                let wq = weights[qx] * weights[qy];
                let slice = &f_all[q * m..(q + 1) * m];
                for i in 0..m {
                    out[i] += wq * slice[i];
                }
            }
        }
        if !self.average {
            for (oi, &a_i) in out.iter_mut().zip(sc.area_per_bin.iter()) {
                *oi *= a_i;
            }
        }
        self.checkin(sc);
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[X],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let p = local_params.len();
        out.fill(0.0);
        jac_col_major.fill(0.0);
        if m == 0 {
            return true;
        }
        let (nodes, weights) = self.order.nodes_and_unit_weights();
        let n_q1 = nodes.len();
        let n_q2 = n_q1 * n_q1;
        let total = m * n_q2;
        let mut sc = self.checkout();
        sc.xy_quad.resize(total, [0.0, 0.0]);
        sc.area_per_bin.resize(m, 1.0);
        for (i, &bin) in x.iter().enumerate() {
            let (cx, cy, wx, wy) = bin.center_and_size(self.uniform_dxy);
            sc.area_per_bin[i] = if self.average { 1.0 } else { wx * wy };
            for (qy, &ny_node) in nodes.iter().enumerate() {
                let py = ny_node * wy + cy;
                for (qx, &nx_node) in nodes.iter().enumerate() {
                    let q = qy * n_q1 + qx;
                    sc.xy_quad[q * m + i] = [nx_node * wx + cx, py];
                }
            }
        }
        let Ok((f_all, j_all)) = self.inner_compiled.eval_and_jacobian(
            &mut sc.inner_sc,
            &sc.xy_quad,
            local_params,
        ) else {
            self.checkin(sc);
            return false;
        };
        for qy in 0..n_q1 {
            for qx in 0..n_q1 {
                let q = qy * n_q1 + qx;
                let wq = weights[qx] * weights[qy];
                let f_slice = &f_all[q * m..(q + 1) * m];
                for i in 0..m {
                    out[i] += wq * f_slice[i];
                }
                for col in 0..p {
                    let dst = &mut jac_col_major[col * m..(col + 1) * m];
                    let src = &j_all[col * total + q * m..col * total + (q + 1) * m];
                    for i in 0..m {
                        dst[i] += wq * src[i];
                    }
                }
            }
        }
        if !self.average {
            for (oi, &a_i) in out.iter_mut().zip(sc.area_per_bin.iter()) {
                *oi *= a_i;
            }
            for col in 0..p {
                let dst = &mut jac_col_major[col * m..(col + 1) * m];
                for (di, &a_i) in dst.iter_mut().zip(sc.area_per_bin.iter()) {
                    *di *= a_i;
                }
            }
        }
        self.checkin(sc);
        true
    }

    fn eval_jet2_into(&self, x: &[X], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let m = x.len();
        out.fill(Jet2::constant(0.0));
        if m == 0 {
            return true;
        }
        let (nodes, weights) = self.order.nodes_and_unit_weights();
        let n_q1 = nodes.len();
        let n_q2 = n_q1 * n_q1;
        let mut sc = self.checkout();
        sc.xy_quad.resize(m * n_q2, [0.0, 0.0]);
        sc.area_per_bin.resize(m, 1.0);
        for (i, &bin) in x.iter().enumerate() {
            let (cx, cy, wx, wy) = bin.center_and_size(self.uniform_dxy);
            sc.area_per_bin[i] = if self.average { 1.0 } else { wx * wy };
            for (qy, &ny_node) in nodes.iter().enumerate() {
                let py = ny_node * wy + cy;
                for (qx, &nx_node) in nodes.iter().enumerate() {
                    let q = qy * n_q1 + qx;
                    sc.xy_quad[q * m + i] = [nx_node * wx + cx, py];
                }
            }
        }
        let Some(j_all) = self.inner_compiled.eval_unconstrained_jets(
            &mut sc.inner_sc,
            &sc.xy_quad,
            local_jets,
        ) else {
            self.checkin(sc);
            return false;
        };
        for qy in 0..n_q1 {
            for qx in 0..n_q1 {
                let q = qy * n_q1 + qx;
                let wq = Jet2::constant(weights[qx] * weights[qy]);
                let slice = &j_all[q * m..(q + 1) * m];
                for i in 0..m {
                    out[i] += wq * slice[i];
                }
            }
        }
        if !self.average {
            for (oi, &a_i) in out.iter_mut().zip(sc.area_per_bin.iter()) {
                *oi *= Jet2::constant(a_i);
            }
        }
        self.checkin(sc);
        true
    }
}

impl Model<[f64; 2]> {
    /// Convolve this 2D spatial/image model with a 2D point-spread function (`kernel`):
    /// $(f * k)(x, y) = \int_{-\text{half\_width\_y}}^{+\text{half\_width\_y}} \int_{-\text{half\_width\_x}}^{+\text{half\_width\_x}} f(x - u, y - v)\, k(u, v)\,du\,dv$.
    ///
    /// Automatically switches to $O(M \log M)$ 2D radix-2 FFT evaluation on regular 2D pixel
    /// grids while falling back to pooled 2D composite Simpson/trapezoidal quadrature on scattered
    /// `[f64; 2]` point clouds, preserving exact analytical Jacobians, [`Jet2`] geodesic
    /// acceleration, and [`VarPro`](crate::solvers::VarPro) linearity.
    ///
    /// ## References
    /// - Cooley, J. W., & Tukey, J. W. (1965), *Math. Comp.* 19(90), 297–301
    ///   (<https://doi.org/10.1090/S0025-5718-1965-0178586-1>).
    /// - Starck, J.-L., Pantin, E., & Murtagh, F. (2002), *Publ. Astron. Soc. Pac.* 114(800),
    ///   1051–1069 (<https://doi.org/10.1086/342606>).
    pub fn convolve_2d(
        self,
        kernel: Self,
        half_width_x: f64,
        half_width_y: f64,
        n_u: usize,
        n_v: usize,
    ) -> Result<Self> {
        let comp = Convolve2D::new(self, kernel, half_width_x, half_width_y, n_u, n_v)?;
        Ok(Self::leaf(comp))
    }

    /// Convolve this 2D image model with `kernel` on a quadrature grid aligned to uniform pixel
    /// spacing `(dx, dy)` (`half_width_x = half_steps_x * dx`, `n_u = 2 * half_steps_x + 1`),
    /// guaranteeing odd 2D composite Simpson weights and $O(M \log M)$ 2D radix-2 FFT evaluation.
    pub fn convolve_grid_2d(
        self,
        kernel: Self,
        dx: f64,
        dy: f64,
        half_steps_x: usize,
        half_steps_y: usize,
    ) -> Result<Self> {
        if !dx.is_finite() || dx <= 0.0 || !dy.is_finite() || dy <= 0.0 {
            return Err(FitError::InvalidConfig(
                "Model::convolve_grid_2d requires finite dx > 0 and dy > 0",
            ));
        }
        if half_steps_x == 0 || half_steps_y == 0 {
            return Err(FitError::InvalidConfig(
                "Model::convolve_grid_2d requires half_steps_x >= 1 and half_steps_y >= 1",
            ));
        }
        self.convolve_2d(
            kernel,
            (half_steps_x as f64) * dx,
            (half_steps_y as f64) * dy,
            2 * half_steps_x + 1,
            2 * half_steps_y + 1,
        )
    }

    /// Integrate this 2D model over uniform detector pixels `(dx, dy)` centered at each `[x_i, y_i]`,
    /// returning the pixel-averaged surface
    /// $\bar{f}(x_i, y_i) = \frac{1}{\Delta x \Delta y} \iint_{\text{pixel } i} f(u, v)\,du\,dv$
    /// evaluated via tensor-product `order` $\times$ `order` Gauss–Legendre quadrature.
    ///
    /// Eliminates sub-pixel centroiding and flux bias for undersampled PSFs (Anderson & King 2000;
    /// Baker & Cousins 1984) while preserving [`VarPro`](crate::solvers::VarPro) linearity and
    /// [`Jet2`] geodesic acceleration.
    ///
    /// ## References
    /// - Anderson, J., & King, I. R. (2000), *Publ. Astron. Soc. Pac.* 112(776), 1360–1382
    ///   (<https://doi.org/10.1086/316632>).
    /// - Baker, S., & Cousins, R. D. (1984), *Nucl. Instrum. Methods Phys. Res.* 221(2), 437–442
    ///   (<https://doi.org/10.1016/0167-5087(84)90016-4>).
    pub fn integrate_bins_2d(self, dx: f64, dy: f64, order: GaussOrder) -> Result<Self> {
        if !dx.is_finite() || dx <= 0.0 || !dy.is_finite() || dy <= 0.0 {
            return Err(FitError::InvalidConfig(
                "Model::integrate_bins_2d requires finite dx > 0 and dy > 0",
            ));
        }
        let comp = IntegrateBins2D::<[f64; 2]>::new(self, order, Some((dx, dy)), true)?;
        Ok(Self::leaf(comp))
    }

    /// Integrate this 2D model over arbitrary rectangular pixel boxes `[x_lo, x_hi, y_lo, y_hi]`
    /// (constructed via [`bin_intervals_2d`]), returning a `Model<[f64; 4]>` evaluating either
    /// pixel-averaged density (`average = true`) or integrated pixel counts (`average = false`).
    pub fn integrate_bin_edges_2d(
        self,
        order: GaussOrder,
        average: bool,
    ) -> Result<Model<[f64; 4]>> {
        let comp = IntegrateBins2D::<[f64; 4]>::new(self, order, None, average)?;
        Ok(Model::leaf(comp))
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
