//! Multi-output ($f: X \to \mathbb{R}^D$) and complex-valued ($f: X \to \mathbb{C}$)
//! model composition adapters.
//!
//! [`MultiOutputModel`] lifts $D$ coupled `Model<X>` channels into a single
//! `Model<ChannelPoint<X>>` so all channels share parameters and ties freely and
//! work natively with every solver, exact `Dual`/`Jet2` autodiff, `Weights::Covariance`,
//! and full [`FitReport`](crate::report::FitReport) inference.

use std::sync::Arc;

use crate::autodiff::Jet2;
use crate::component::{Component, DerivedSpec, ParamSpec};
use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::params::Parameters;
use crate::solver::FitBuilder;

/// Domain point tagged with an output channel index `0..D`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelPoint<X: Copy + Send + Sync + 'static = f64> {
    /// Underlying domain coordinate.
    pub point: X,
    /// Zero-based output channel index (`0..D`).
    pub channel: usize,
}

impl<X: Copy + Send + Sync + 'static> ChannelPoint<X> {
    /// Construct a new channel-tagged domain point.
    #[inline]
    pub const fn new(point: X, channel: usize) -> Self {
        Self { point, channel }
    }
}

/// Internal `Component<ChannelPoint<X>>` adapter that evaluates an inner `Component<X>`
/// only on points belonging to `target_channel` (returning `0.0` on other channels).
struct ChannelLeaf<X: Copy + Send + Sync + 'static> {
    inner: Arc<dyn Component<X>>,
    target_channel: usize,
}

impl<X: Copy + Send + Sync + 'static> std::fmt::Debug for ChannelLeaf<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChannelLeaf")
            .field("channel", &self.target_channel)
            .field("inner", &self.inner)
            .finish()
    }
}

impl<X: Copy + Send + Sync + 'static> Component<ChannelPoint<X>> for ChannelLeaf<X> {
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

    fn eval_into(&self, x: &[ChannelPoint<X>], local_params: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        let mut pts = Vec::new();
        let mut idxs = Vec::new();
        for (i, cp) in x.iter().enumerate() {
            if cp.channel == self.target_channel {
                pts.push(cp.point);
                idxs.push(i);
            }
        }
        if pts.is_empty() {
            return;
        }
        let mut tmp = vec![0.0_f64; pts.len()];
        self.inner.eval_into(&pts, local_params, &mut tmp);
        for (&idx, &val) in idxs.iter().zip(tmp.iter()) {
            out[idx] = val;
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[ChannelPoint<X>],
        local_params: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let k = local_params.len();
        out.fill(0.0);
        jac_col_major.fill(0.0);
        let mut pts = Vec::new();
        let mut idxs = Vec::new();
        for (i, cp) in x.iter().enumerate() {
            if cp.channel == self.target_channel {
                pts.push(cp.point);
                idxs.push(i);
            }
        }
        if pts.is_empty() {
            return true;
        }
        let sub_m = pts.len();
        let mut sub_out = vec![0.0_f64; sub_m];
        let mut sub_jac = vec![0.0_f64; k * sub_m];
        if !self
            .inner
            .eval_and_jacobian_into(&pts, local_params, &mut sub_out, &mut sub_jac)
        {
            return false;
        }
        for (pos, &idx) in idxs.iter().enumerate() {
            out[idx] = sub_out[pos];
            for col in 0..k {
                jac_col_major[col * m + idx] = sub_jac[col * sub_m + pos];
            }
        }
        true
    }

    fn eval_jet2_into(
        &self,
        x: &[ChannelPoint<X>],
        local_jets: &[Jet2],
        out: &mut [Jet2],
    ) -> bool {
        out.fill(Jet2::constant(0.0));
        let mut pts = Vec::new();
        let mut idxs = Vec::new();
        for (i, cp) in x.iter().enumerate() {
            if cp.channel == self.target_channel {
                pts.push(cp.point);
                idxs.push(i);
            }
        }
        if pts.is_empty() {
            return true;
        }
        let mut sub_out = vec![Jet2::constant(0.0); pts.len()];
        if !self.inner.eval_jet2_into(&pts, local_jets, &mut sub_out) {
            return false;
        }
        for (&idx, &val) in idxs.iter().zip(sub_out.iter()) {
            out[idx] = val;
        }
        true
    }
}

fn lift_node<X: Copy + Send + Sync + 'static>(
    node: &crate::expr::ExprNode<X>,
    channel: usize,
) -> Model<ChannelPoint<X>> {
    match node {
        crate::expr::ExprNode::Leaf(comp) => Model::leaf(ChannelLeaf {
            inner: Arc::clone(comp),
            target_channel: channel,
        }),
        crate::expr::ExprNode::Neg(inner) => -lift_node(inner, channel),
        crate::expr::ExprNode::Binary { op, lhs, rhs } => {
            let l = lift_node(lhs, channel);
            let r = lift_node(rhs, channel);
            match op {
                crate::expr::BinaryOp::Add => l + r,
                crate::expr::BinaryOp::Sub => l - r,
                crate::expr::BinaryOp::Mul => l * r,
                crate::expr::BinaryOp::Div => l / r,
            }
        }
    }
}

/// Multi-output model $f: X \to \mathbb{R}^D$ combining $D$ coupled `Model<X>` channels.
///
/// Channel models may share parameters via [`Tie`](crate::params::Tie) constraints
/// and are stacked into a single `Model<ChannelPoint<X>>` compatible with every
/// solver, covariance estimator, and statistical inference routine.
#[derive(Debug, Clone)]
pub struct MultiOutputModel<X: Copy + Send + Sync + 'static, const D: usize> {
    channels: [Model<X>; D],
    combined: Model<ChannelPoint<X>>,
}

impl<X: Copy + Send + Sync + 'static, const D: usize> MultiOutputModel<X, D> {
    /// Construct a $D$-channel multi-output model from `channels`.
    ///
    /// # Panics
    /// Panics if `D == 0`.
    pub fn new(channels: [Model<X>; D]) -> Self {
        assert!(D > 0, "MultiOutputModel requires D >= 1");
        let combined: Model<ChannelPoint<X>> = channels
            .iter()
            .enumerate()
            .map(|(ch, m)| lift_node(&m.root, ch))
            .sum();
        Self { channels, combined }
    }

    /// Borrow the underlying stacked `Model<ChannelPoint<X>>`.
    pub const fn as_stacked_model(&self) -> &Model<ChannelPoint<X>> {
        &self.combined
    }

    /// Borrow channel model `ch` (`0 <= ch < D`).
    pub fn channel(&self, ch: usize) -> Option<&Model<X>> {
        self.channels.get(ch)
    }

    /// Build a [`Parameters`] table containing default parameters from all $D$ channels.
    pub fn make_params(&self) -> Result<Parameters> {
        self.combined.make_params()
    }

    /// Stack `x: &[X]` and `y: &[[f64; D]]` into flattened `(x_stacked, y_stacked)` slices
    /// ordered point-major (`[ch0(x0), ch1(x0), ..., ch_{D-1}(x0), ch0(x1), ...]`).
    pub fn stack_data(x: &[X], y: &[[f64; D]]) -> Result<(Vec<ChannelPoint<X>>, Vec<f64>)> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        let mut xs = Vec::with_capacity(x.len() * D);
        let mut ys = Vec::with_capacity(y.len() * D);
        for (&xi, yi) in x.iter().zip(y.iter()) {
            for (ch, &val) in yi.iter().enumerate() {
                xs.push(ChannelPoint::new(xi, ch));
                ys.push(val);
            }
        }
        Ok((xs, ys))
    }

    /// Evaluate all $D$ channels at `x`, returning a `Vec<[f64; D]>`.
    pub fn eval(&self, params: &Parameters, x: &[X]) -> Result<Vec<[f64; D]>> {
        let mut xs = Vec::with_capacity(x.len() * D);
        for &xi in x {
            for ch in 0..D {
                xs.push(ChannelPoint::new(xi, ch));
            }
        }
        let flat = self.combined.eval(params, &xs)?;
        let (chunks, _) = flat.as_chunks::<D>();
        Ok(chunks.to_vec())
    }

    /// Start configuring a fit against pre-stacked `(x_stacked, y_stacked)` data
    /// (produced by [`MultiOutputModel::stack_data`]).
    pub fn fit<'a>(
        &self,
        params: &'a Parameters,
        x_stacked: &'a [ChannelPoint<X>],
        y_stacked: &'a [f64],
    ) -> FitBuilder<'a, ChannelPoint<X>> {
        self.combined.fit(params, x_stacked, y_stacked)
    }
}

/// Complex-valued model $f: X \to \mathbb{C}$ represented as a 2-channel
/// [`MultiOutputModel<X, 2>`] (`channel 0` = real part, `channel 1` = imaginary part).
pub type ComplexModel<X = f64> = MultiOutputModel<X, 2>;

impl<X: Copy + Send + Sync + 'static> ComplexModel<X> {
    /// Construct a [`ComplexModel`] from separate real and imaginary `Model<X>` expressions.
    pub fn from_re_im(real: Model<X>, imag: Model<X>) -> Self {
        Self::new([real, imag])
    }

    /// Stack complex observations `(re, im)` into flattened `(x_stacked, y_stacked)` buffers.
    pub fn stack_complex(x: &[X], y: &[(f64, f64)]) -> Result<(Vec<ChannelPoint<X>>, Vec<f64>)> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        let mut xs = Vec::with_capacity(x.len() * 2);
        let mut ys = Vec::with_capacity(y.len() * 2);
        for (&xi, &(re, im)) in x.iter().zip(y.iter()) {
            xs.push(ChannelPoint::new(xi, 0));
            ys.push(re);
            xs.push(ChannelPoint::new(xi, 1));
            ys.push(im);
        }
        Ok((xs, ys))
    }
}
