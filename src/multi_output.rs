//! Multi-output ($f: X \to \mathbb{R}^D$) and complex-valued ($f: X \to \mathbb{C}$)
//! model composition adapters.
//!
//! [`MultiOutputModel`] lifts $D$ coupled `Model<X>` channels into a single
//! `Model<ChannelPoint<X>>` so all channels share parameters and ties freely and
//! work natively with every solver, exact `Dual`/`Jet2` autodiff, `Weights::Covariance`,
//! and full [`FitReport`] inference.

use std::sync::Arc;

use crate::autodiff::Jet2;
use crate::component::{Component, DerivedSpec, ParamSpec};
use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::objective::Weights;
use crate::params::Parameters;
use crate::report::FitReport;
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

/// Zero-parameter indicator component returning `0.0` on `target_channel` and `1.0` on all
/// other channels. Added to denominators of lifted `BinaryOp::Div` expressions so off-channel
/// points evaluate `0.0 / (0.0 + 1.0) = 0.0` instead of `0.0 / 0.0 = NaN`.
#[derive(Debug)]
struct NotChannelOne {
    prefix: String,
    target_channel: usize,
}

impl<X: Copy + Send + Sync + 'static> Component<ChannelPoint<X>> for NotChannelOne {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "NotChannelOne"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &[]
    }

    fn eval_into(&self, x: &[ChannelPoint<X>], _local_params: &[f64], out: &mut [f64]) {
        for (cp, dst) in x.iter().zip(out.iter_mut()) {
            *dst = if cp.channel == self.target_channel {
                0.0
            } else {
                1.0
            };
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[ChannelPoint<X>],
        _local_params: &[f64],
        out: &mut [f64],
        _jac_col_major: &mut [f64],
    ) -> bool {
        self.eval_into(x, &[], out);
        true
    }

    fn eval_jet2_into(
        &self,
        x: &[ChannelPoint<X>],
        _local_jets: &[Jet2],
        out: &mut [Jet2],
    ) -> bool {
        for (cp, dst) in x.iter().zip(out.iter_mut()) {
            *dst = if cp.channel == self.target_channel {
                Jet2::constant(0.0)
            } else {
                Jet2::constant(1.0)
            };
        }
        true
    }
}

/// Stack-chunk size for zero-allocation channel gathering in [`ChannelLeaf`].
const CHUNK: usize = 64;

/// Internal `Component<ChannelPoint<X>>` adapter that evaluates an inner `Component<X>`
/// only on points belonging to `target_channel` (returning `0.0` on other channels)
/// with zero heap allocations in the hot loop (for up to 32 local parameters).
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

    fn bound_derived_specs(&self) -> Vec<crate::component::BoundDerivedSpec> {
        self.inner.bound_derived_specs()
    }

    fn eval_into(&self, x: &[ChannelPoint<X>], local_params: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        if x.is_empty() {
            return;
        }
        let mut pts = [x[0].point; CHUNK];
        let mut idxs = [0_usize; CHUNK];
        let mut tmp = [0.0_f64; CHUNK];
        let mut n = 0_usize;

        for (i, cp) in x.iter().enumerate() {
            if cp.channel == self.target_channel {
                pts[n] = cp.point;
                idxs[n] = i;
                n += 1;
                if n == CHUNK {
                    self.inner.eval_into(&pts, local_params, &mut tmp);
                    for j in 0..CHUNK {
                        out[idxs[j]] = tmp[j];
                    }
                    n = 0;
                }
            }
        }
        if n > 0 {
            self.inner
                .eval_into(&pts[..n], local_params, &mut tmp[..n]);
            for j in 0..n {
                out[idxs[j]] = tmp[j];
            }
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
        if m == 0 {
            return true;
        }
        let mut pts = [x[0].point; CHUNK];
        let mut idxs = [0_usize; CHUNK];
        let mut sub_out = [0.0_f64; CHUNK];
        // Stack buffer for common components (k <= 32), heap fallback for very large splines.
        let mut stack_jac = [0.0_f64; 32 * CHUNK];
        let mut heap_jac: Vec<f64> = if k > 32 {
            vec![0.0_f64; k * CHUNK]
        } else {
            Vec::new()
        };
        let mut n = 0_usize;

        for (i, cp) in x.iter().enumerate() {
            if cp.channel == self.target_channel {
                pts[n] = cp.point;
                idxs[n] = i;
                n += 1;
                if n == CHUNK {
                    let sub_jac: &mut [f64] = if k <= 32 {
                        &mut stack_jac[..k * CHUNK]
                    } else {
                        &mut heap_jac[..k * CHUNK]
                    };
                    if !self.inner.eval_and_jacobian_into(
                        &pts,
                        local_params,
                        &mut sub_out,
                        sub_jac,
                    ) {
                        return false;
                    }
                    for pos in 0..CHUNK {
                        let idx = idxs[pos];
                        out[idx] = sub_out[pos];
                        for col in 0..k {
                            jac_col_major[col * m + idx] = sub_jac[col * CHUNK + pos];
                        }
                    }
                    n = 0;
                }
            }
        }
        if n > 0 {
            let sub_jac: &mut [f64] = if k <= 32 {
                &mut stack_jac[..k * n]
            } else {
                &mut heap_jac[..k * n]
            };
            if !self.inner.eval_and_jacobian_into(
                &pts[..n],
                local_params,
                &mut sub_out[..n],
                sub_jac,
            ) {
                return false;
            }
            for pos in 0..n {
                let idx = idxs[pos];
                out[idx] = sub_out[pos];
                for col in 0..k {
                    jac_col_major[col * m + idx] = sub_jac[col * n + pos];
                }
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
        if x.is_empty() {
            return true;
        }
        let mut pts = [x[0].point; CHUNK];
        let mut idxs = [0_usize; CHUNK];
        let mut sub_out = [Jet2::constant(0.0); CHUNK];
        let mut n = 0_usize;

        for (i, cp) in x.iter().enumerate() {
            if cp.channel == self.target_channel {
                pts[n] = cp.point;
                idxs[n] = i;
                n += 1;
                if n == CHUNK {
                    if !self.inner.eval_jet2_into(&pts, local_jets, &mut sub_out) {
                        return false;
                    }
                    for j in 0..CHUNK {
                        out[idxs[j]] = sub_out[j];
                    }
                    n = 0;
                }
            }
        }
        if n > 0 {
            if !self
                .inner
                .eval_jet2_into(&pts[..n], local_jets, &mut sub_out[..n])
            {
                return false;
            }
            for j in 0..n {
                out[idxs[j]] = sub_out[j];
            }
        }
        true
    }
}

fn lift_node<X: Copy + Send + Sync + 'static>(
    node: &crate::expr::ExprNode<X>,
    channel: usize,
    div_counter: &mut usize,
) -> Model<ChannelPoint<X>> {
    match node {
        crate::expr::ExprNode::Leaf(comp) => Model::leaf(ChannelLeaf {
            inner: Arc::clone(comp),
            target_channel: channel,
        }),
        crate::expr::ExprNode::Neg(inner) => -lift_node(inner, channel, div_counter),
        crate::expr::ExprNode::Binary { op, lhs, rhs } => {
            let l = lift_node(lhs, channel, div_counter);
            let r = lift_node(rhs, channel, div_counter);
            match op {
                crate::expr::BinaryOp::Add => l + r,
                crate::expr::BinaryOp::Sub => l - r,
                crate::expr::BinaryOp::Mul => l * r,
                crate::expr::BinaryOp::Div => {
                    let id = *div_counter;
                    *div_counter += 1;
                    let guard = Model::leaf(NotChannelOne {
                        prefix: format!("__ch{channel}_div{id}_"),
                        target_channel: channel,
                    });
                    l / (r + guard)
                }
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
            .map(|(ch, m)| {
                let mut div_counter = 0_usize;
                lift_node(&m.root, ch, &mut div_counter)
            })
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

    /// Stack per-channel standard deviations `sigmas: &[[f64; D]]` into [`Weights::Sigma`]
    /// matching the point-major ordering of [`MultiOutputModel::stack_data`].
    pub fn stack_sigmas(sigmas: &[[f64; D]]) -> Weights {
        let mut out = Vec::with_capacity(sigmas.len() * D);
        for row in sigmas {
            out.extend_from_slice(row);
        }
        Weights::Sigma(out)
    }

    /// Stack per-channel direct weights `weights: &[[f64; D]]` into [`Weights::Direct`]
    /// matching the point-major ordering of [`MultiOutputModel::stack_data`].
    pub fn stack_weights(weights: &[[f64; D]]) -> Weights {
        let mut out = Vec::with_capacity(weights.len() * D);
        for row in weights {
            out.extend_from_slice(row);
        }
        Weights::Direct(out)
    }

    /// Partition raw residuals $r_i = y_i - \hat{y}_i$ by channel `0..D`.
    pub fn channel_residuals(
        &self,
        report: &FitReport<ChannelPoint<X>>,
        x_stacked: &[ChannelPoint<X>],
        y_stacked: &[f64],
    ) -> Result<[Vec<f64>; D]> {
        if x_stacked.len() != y_stacked.len() {
            return Err(FitError::LengthMismatch {
                field: "y_stacked",
                expected: x_stacked.len(),
                got: y_stacked.len(),
            });
        }
        let preds = report.eval(x_stacked)?;
        let mut res: [Vec<f64>; D] = std::array::from_fn(|_| Vec::new());
        for (i, cp) in x_stacked.iter().enumerate() {
            if cp.channel < D {
                let r = y_stacked[i] - preds[i];
                if !r.is_finite() {
                    return Err(FitError::NonFiniteEvaluation);
                }
                res[cp.channel].push(r);
            }
        }
        Ok(res)
    }

    /// Compute the per-channel coefficient of determination $R^2_d$ for each channel `0..D`.
    pub fn channel_r_squared(
        &self,
        report: &FitReport<ChannelPoint<X>>,
        x_stacked: &[ChannelPoint<X>],
        y_stacked: &[f64],
    ) -> Result<[f64; D]> {
        if x_stacked.len() != y_stacked.len() {
            return Err(FitError::LengthMismatch {
                field: "y_stacked",
                expected: x_stacked.len(),
                got: y_stacked.len(),
            });
        }
        let preds = report.eval(x_stacked)?;
        let mut y_ch: [Vec<f64>; D] = std::array::from_fn(|_| Vec::new());
        let mut rss = [0.0_f64; D];
        for (i, cp) in x_stacked.iter().enumerate() {
            if cp.channel < D {
                y_ch[cp.channel].push(y_stacked[i]);
                let r = y_stacked[i] - preds[i];
                rss[cp.channel] += r * r;
            }
        }
        let mut r2 = [1.0_f64; D];
        for d in 0..D {
            if !y_ch[d].is_empty() {
                let mean = y_ch[d].iter().sum::<f64>() / (y_ch[d].len() as f64);
                let ss_tot: f64 = y_ch[d].iter().map(|&v| (v - mean) * (v - mean)).sum();
                let val = if ss_tot > 0.0 {
                    1.0 - rss[d] / ss_tot
                } else {
                    1.0
                };
                if !mean.is_finite() || !ss_tot.is_finite() || !rss[d].is_finite() || !val.is_finite() {
                    return Err(FitError::NonFiniteEvaluation);
                }
                r2[d] = val;
            }
        }
        Ok(r2)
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
