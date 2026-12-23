//! Target 01 (`special_and_autodiff`): Layer 1 fuzzing for `rslmfit::special` and
//! forward-mode automatic differentiation (`Scalar`, `Dual`, `Jet2`).

use std::ops::{Add, Div, Mul, Sub};

use arbitrary::Unstructured;
use rslmfit::special;
use rslmfit::{Dual, Jet2, Scalar};

use crate::rng::{
    Regime, assert_close_1st_deriv, central_fd_4pt, draw_adversarial_f64, draw_regime,
    draw_smooth_f64,
};

/// Helper extension bridging mixed `f64` binary operators (`Dual op f64`, `f64 op Dual`, etc.)
/// alongside all [`Scalar`] methods.
trait EvalScalar:
    Scalar
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
    fn radd_f64(c: f64, rhs: Self) -> Self;
    fn rsub_f64(c: f64, rhs: Self) -> Self;
    fn rmul_f64(c: f64, rhs: Self) -> Self;
    fn rdiv_f64(c: f64, rhs: Self) -> Self;
}

impl EvalScalar for f64 {
    #[inline]
    fn radd_f64(c: f64, rhs: Self) -> Self {
        c + rhs
    }
    #[inline]
    fn rsub_f64(c: f64, rhs: Self) -> Self {
        c - rhs
    }
    #[inline]
    fn rmul_f64(c: f64, rhs: Self) -> Self {
        c * rhs
    }
    #[inline]
    fn rdiv_f64(c: f64, rhs: Self) -> Self {
        c / rhs
    }
}

impl EvalScalar for Dual {
    #[inline]
    fn radd_f64(c: f64, rhs: Self) -> Self {
        c + rhs
    }
    #[inline]
    fn rsub_f64(c: f64, rhs: Self) -> Self {
        c - rhs
    }
    #[inline]
    fn rmul_f64(c: f64, rhs: Self) -> Self {
        c * rhs
    }
    #[inline]
    fn rdiv_f64(c: f64, rhs: Self) -> Self {
        c / rhs
    }
}

impl EvalScalar for Jet2 {
    #[inline]
    fn radd_f64(c: f64, rhs: Self) -> Self {
        c + rhs
    }
    #[inline]
    fn rsub_f64(c: f64, rhs: Self) -> Self {
        c - rhs
    }
    #[inline]
    fn rmul_f64(c: f64, rhs: Self) -> Self {
        c * rhs
    }
    #[inline]
    fn rdiv_f64(c: f64, rhs: Self) -> Self {
        c / rhs
    }
}

#[derive(Debug, Clone, Copy)]
enum UnaryOp {
    Neg,
    Exp,
    ExpM1,
    Exp2,
    Ln,
    Ln1p,
    Log2,
    Log10,
    Sqrt,
    Cbrt { neg: bool },
    Recip { neg: bool },
    Abs { neg: bool },
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Erf,
    Erfc,
    Erfcx,
    LnGamma,
    Digamma,
    Powi(i32),
    Powf(f64),
    AddConstRhs(f64),
    AddConstLhs(f64),
    SubConstRhs(f64),
    SubConstLhs(f64),
    MulConstRhs(f64),
    MulConstLhs(f64),
    DivConstRhs(f64),
    DivConstLhs { c: f64, neg: bool },
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div { neg: bool },
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign { neg: bool },
    Pow,
    Hypot { swap: bool, neg: bool },
    Atan2 { mode: u8, neg: bool },
    Min { swap: bool },
    Max { swap: bool },
}

#[derive(Debug, Clone, Copy)]
enum TernaryOp {
    Clamp { branch: u8 },
    MulAdd,
}

#[derive(Debug, Clone)]
enum ScalarExpr {
    Var,
    Const(f64),
    Unary(UnaryOp, Box<Self>),
    Binary(BinOp, Box<Self>, Box<Self>),
    Ternary(TernaryOp, Box<Self>, Box<Self>, Box<Self>),
}

impl ScalarExpr {
    const fn is_leaf(&self) -> bool {
        matches!(self, Self::Var | Self::Const(_))
    }

    fn generate(u: &mut Unstructured<'_>, depth: u8, regime: Regime) -> arbitrary::Result<Self> {
        if depth == 0 || u.is_empty() {
            return if u.int_in_range(0_u8..=2)? < 2 {
                Ok(Self::Var)
            } else {
                let c = match regime {
                    Regime::Adversarial => draw_adversarial_f64(u)?,
                    Regime::Smooth => draw_smooth_f64(u, -2.5, 2.5)?,
                };
                Ok(Self::Const(c))
            };
        }

        let arity_choice = u.int_in_range(0_u8..=9)?;
        match arity_choice {
            0 => Ok(Self::Var),
            1 => {
                let c = match regime {
                    Regime::Adversarial => draw_adversarial_f64(u)?,
                    Regime::Smooth => draw_smooth_f64(u, -2.5, 2.5)?,
                };
                Ok(Self::Const(c))
            }
            2..=5 => {
                let op = draw_unary_op(u, regime)?;
                let child = Self::generate(u, depth - 1, regime)?;
                Ok(Self::Unary(op, Box::new(child)))
            }
            6..=8 => {
                let op = draw_bin_op(u)?;
                let lhs = Self::generate(u, depth - 1, regime)?;
                let rhs = Self::generate(u, depth - 1, regime)?;
                Ok(Self::Binary(op, Box::new(lhs), Box::new(rhs)))
            }
            _ => {
                let op = if u.arbitrary::<bool>()? {
                    TernaryOp::Clamp {
                        branch: u.int_in_range(0_u8..=2)?,
                    }
                } else {
                    TernaryOp::MulAdd
                };
                let a = Self::generate(u, depth - 1, regime)?;
                let b = Self::generate(u, depth - 1, regime)?;
                let c = Self::generate(u, depth - 1, regime)?;
                Ok(Self::Ternary(op, Box::new(a), Box::new(b), Box::new(c)))
            }
        }
    }

    fn eval_adversarial<S: EvalScalar>(&self, x: S) -> S {
        match self {
            Self::Var => x,
            Self::Const(c) => S::constant(*c),
            Self::Unary(op, inner) => {
                let a = inner.eval_adversarial(x);
                match *op {
                    UnaryOp::Neg => -a,
                    UnaryOp::Exp => a.exp(),
                    UnaryOp::ExpM1 => a.exp_m1(),
                    UnaryOp::Exp2 => a.exp2(),
                    UnaryOp::Ln => a.ln(),
                    UnaryOp::Ln1p => a.ln_1p(),
                    UnaryOp::Log2 => a.log2(),
                    UnaryOp::Log10 => a.log10(),
                    UnaryOp::Sqrt => a.sqrt(),
                    UnaryOp::Cbrt { .. } => a.cbrt(),
                    UnaryOp::Recip { .. } => a.recip(),
                    UnaryOp::Abs { .. } => a.abs(),
                    UnaryOp::Sin => a.sin(),
                    UnaryOp::Cos => a.cos(),
                    UnaryOp::Tan => a.tan(),
                    UnaryOp::Asin => a.asin(),
                    UnaryOp::Acos => a.acos(),
                    UnaryOp::Atan => a.atan(),
                    UnaryOp::Sinh => a.sinh(),
                    UnaryOp::Cosh => a.cosh(),
                    UnaryOp::Tanh => a.tanh(),
                    UnaryOp::Asinh => a.asinh(),
                    UnaryOp::Acosh => a.acosh(),
                    UnaryOp::Atanh => a.atanh(),
                    UnaryOp::Erf => a.erf(),
                    UnaryOp::Erfc => a.erfc(),
                    UnaryOp::Erfcx => a.erfcx(),
                    UnaryOp::LnGamma => a.ln_gamma(),
                    UnaryOp::Digamma => a.digamma(),
                    UnaryOp::Powi(n) => a.powi(n),
                    UnaryOp::Powf(p) => a.powf(p),
                    UnaryOp::AddConstRhs(c) => a + c,
                    UnaryOp::AddConstLhs(c) => S::radd_f64(c, a),
                    UnaryOp::SubConstRhs(c) => a - c,
                    UnaryOp::SubConstLhs(c) => S::rsub_f64(c, a),
                    UnaryOp::MulConstRhs(c) => a * c,
                    UnaryOp::MulConstLhs(c) => S::rmul_f64(c, a),
                    UnaryOp::DivConstRhs(c) => a / c,
                    UnaryOp::DivConstLhs { c, .. } => S::rdiv_f64(c, a),
                }
            }
            Self::Binary(op, lhs, rhs) => {
                let a = lhs.eval_adversarial(x);
                let b = rhs.eval_adversarial(x);
                match *op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div { .. } => a / b,
                    BinOp::AddAssign => {
                        let mut out = a;
                        out += b;
                        out
                    }
                    BinOp::SubAssign => {
                        let mut out = a;
                        out -= b;
                        out
                    }
                    BinOp::MulAssign => {
                        let mut out = a;
                        out *= b;
                        out
                    }
                    BinOp::DivAssign { .. } => {
                        let mut out = a;
                        out /= b;
                        out
                    }
                    BinOp::Pow => a.pow(b),
                    BinOp::Hypot { .. } => a.hypot(b),
                    BinOp::Atan2 { .. } => a.atan2(b),
                    BinOp::Min { .. } => a.min(b),
                    BinOp::Max { .. } => a.max(b),
                }
            }
            Self::Ternary(op, e1, e2, e3) => {
                let a = e1.eval_adversarial(x);
                let b = e2.eval_adversarial(x);
                let c = e3.eval_adversarial(x);
                match *op {
                    TernaryOp::Clamp { .. } => a.clamp(b, c),
                    TernaryOp::MulAdd => {
                        smooth_moderate(a, e1.is_leaf()).mul_add(smooth_moderate(b, e2.is_leaf()), c)
                    }
                }
            }
        }
    }

    fn eval_smooth<S: EvalScalar>(&self, x: S) -> S {
        match self {
            Self::Var => x,
            Self::Const(c) => S::constant(*c),
            Self::Unary(op, inner) => {
                let a = inner.eval_smooth(x);
                let leaf = inner.is_leaf();
                match *op {
                    UnaryOp::Neg => -a,
                    UnaryOp::Exp => smooth_moderate(a, leaf).exp(),
                    UnaryOp::ExpM1 => smooth_moderate(a, leaf).exp_m1(),
                    UnaryOp::Exp2 => smooth_moderate(a, leaf).exp2(),
                    UnaryOp::Ln => smooth_pos(a).ln(),
                    UnaryOp::Ln1p => (smooth_pos(a) - S::constant(0.25)).ln_1p(),
                    UnaryOp::Log2 => smooth_pos(a).log2(),
                    UnaryOp::Log10 => smooth_pos(a).log10(),
                    UnaryOp::Sqrt => smooth_pos(a).sqrt(),
                    UnaryOp::Cbrt { neg } => smooth_signed_nonzero(a, neg).cbrt(),
                    UnaryOp::Recip { neg } => smooth_signed_nonzero(a, neg).recip(),
                    UnaryOp::Abs { neg } => smooth_signed_nonzero(a, neg).abs(),
                    UnaryOp::Sin => smooth_moderate(a, leaf).sin(),
                    UnaryOp::Cos => smooth_moderate(a, leaf).cos(),
                    UnaryOp::Tan => (S::constant(1.25) * a.tanh()).tan(),
                    UnaryOp::Asin => (S::constant(0.85) * a.tanh()).asin(),
                    UnaryOp::Acos => (S::constant(0.85) * a.tanh()).acos(),
                    UnaryOp::Atan => a.atan(),
                    UnaryOp::Sinh => smooth_moderate(a, leaf).sinh(),
                    UnaryOp::Cosh => smooth_moderate(a, leaf).cosh(),
                    UnaryOp::Tanh => a.tanh(),
                    UnaryOp::Asinh => a.asinh(),
                    UnaryOp::Acosh => (smooth_pos(a) + S::constant(1.1)).acosh(),
                    UnaryOp::Atanh => (S::constant(0.85) * a.tanh()).atanh(),
                    UnaryOp::Erf => smooth_moderate(a, leaf).erf(),
                    UnaryOp::Erfc => smooth_moderate(a, leaf).erfc(),
                    UnaryOp::Erfcx => (S::constant(2.0) * a.tanh() + S::constant(1.5)).erfcx(),
                    UnaryOp::LnGamma => {
                        (S::constant(7.0) * a.tanh() + S::constant(7.5)).ln_gamma()
                    }
                    UnaryOp::Digamma => {
                        (S::constant(7.0) * a.tanh() + S::constant(7.5)).digamma()
                    }
                    UnaryOp::Powi(n) => {
                        smooth_signed_nonzero(smooth_moderate(a, leaf), false).powi(n)
                    }
                    UnaryOp::Powf(p) => smooth_pos(smooth_moderate(a, leaf)).powf(p),
                    UnaryOp::AddConstRhs(c) => a + c,
                    UnaryOp::AddConstLhs(c) => S::radd_f64(c, a),
                    UnaryOp::SubConstRhs(c) => a - c,
                    UnaryOp::SubConstLhs(c) => S::rsub_f64(c, a),
                    UnaryOp::MulConstRhs(c) => a * c,
                    UnaryOp::MulConstLhs(c) => S::rmul_f64(c, a),
                    UnaryOp::DivConstRhs(c) => a / c,
                    UnaryOp::DivConstLhs { c, neg } => {
                        S::rdiv_f64(c, smooth_signed_nonzero(a, neg))
                    }
                }
            }
            Self::Binary(op, lhs, rhs) => {
                let a = lhs.eval_smooth(x);
                let b = rhs.eval_smooth(x);
                match *op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => {
                        smooth_moderate(a, lhs.is_leaf()) * smooth_moderate(b, rhs.is_leaf())
                    }
                    BinOp::Div { neg } => {
                        smooth_moderate(a, lhs.is_leaf()) / smooth_signed_nonzero(b, neg)
                    }
                    BinOp::AddAssign => {
                        let mut out = a;
                        out += b;
                        out
                    }
                    BinOp::SubAssign => {
                        let mut out = a;
                        out -= b;
                        out
                    }
                    BinOp::MulAssign => {
                        let mut out = smooth_moderate(a, lhs.is_leaf());
                        out *= smooth_moderate(b, rhs.is_leaf());
                        out
                    }
                    BinOp::DivAssign { neg } => {
                        let mut out = smooth_moderate(a, lhs.is_leaf());
                        out /= smooth_signed_nonzero(b, neg);
                        out
                    }
                    BinOp::Pow => {
                        let base = S::constant(2.0) * a.tanh() + S::constant(2.5);
                        let exp = S::constant(2.0) * b.tanh();
                        base.pow(exp)
                    }
                    BinOp::Hypot { swap, neg } => {
                        let nz = smooth_signed_nonzero(b, neg);
                        if swap { nz.hypot(a) } else { a.hypot(nz) }
                    }
                    BinOp::Atan2 { mode, neg } => {
                        if mode & 1 == 0 {
                            // Right half-plane x >= 0.5 (smooth for all y)
                            a.atan2(smooth_pos(b))
                        } else {
                            // Upper or lower half-plane |y| >= 0.5 (smooth across x <= 0 as well)
                            smooth_signed_nonzero(a, neg).atan2(b)
                        }
                    }
                    BinOp::Min { swap } => {
                        let gap = smooth_pos(b);
                        if swap {
                            (a + gap).min(a)
                        } else {
                            a.min(a + gap)
                        }
                    }
                    BinOp::Max { swap } => {
                        let gap = smooth_pos(b);
                        if swap {
                            (a + gap).max(a)
                        } else {
                            a.max(a + gap)
                        }
                    }
                }
            }
            Self::Ternary(op, e1, e2, e3) => {
                let a = e1.eval_smooth(x);
                let b = e2.eval_smooth(x);
                let c = e3.eval_smooth(x);
                match *op {
                    TernaryOp::Clamp { branch } => {
                        let lo = a;
                        let hi = a + smooth_pos(b) + S::constant(0.5);
                        let val = match branch % 3 {
                            0 => lo - smooth_pos(c),
                            1 => S::constant(0.5) * (lo + hi) + S::constant(0.25) * c.tanh(),
                            _ => hi + smooth_pos(c),
                        };
                        val.clamp(lo, hi)
                    }
                    TernaryOp::MulAdd => {
                        smooth_moderate(a, e1.is_leaf()).mul_add(smooth_moderate(b, e2.is_leaf()), c)
                    }
                }
            }
        }
    }
}

#[inline]
fn smooth_pos<S: Scalar>(u: S) -> S {
    (u * u + S::constant(0.25)).sqrt()
}

#[inline]
fn smooth_signed_nonzero<S: Scalar>(u: S, neg: bool) -> S {
    let p = smooth_pos(u);
    if neg { -p } else { p }
}

#[inline]
fn smooth_moderate<S: Scalar>(u: S, is_leaf: bool) -> S {
    if is_leaf {
        u
    } else {
        S::constant(4.0) * (S::constant(0.25) * u).tanh()
    }
}

fn draw_unary_op(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<UnaryOp> {
    let tag = u.int_in_range(0_u8..=38)?;
    Ok(match tag {
        0 => UnaryOp::Neg,
        1 => UnaryOp::Exp,
        2 => UnaryOp::ExpM1,
        3 => UnaryOp::Exp2,
        4 => UnaryOp::Ln,
        5 => UnaryOp::Ln1p,
        6 => UnaryOp::Log2,
        7 => UnaryOp::Log10,
        8 => UnaryOp::Sqrt,
        9 => UnaryOp::Cbrt {
            neg: u.arbitrary()?,
        },
        10 => UnaryOp::Recip {
            neg: u.arbitrary()?,
        },
        11 => UnaryOp::Abs {
            neg: u.arbitrary()?,
        },
        12 => UnaryOp::Sin,
        13 => UnaryOp::Cos,
        14 => UnaryOp::Tan,
        15 => UnaryOp::Asin,
        16 => UnaryOp::Acos,
        17 => UnaryOp::Atan,
        18 => UnaryOp::Sinh,
        19 => UnaryOp::Cosh,
        20 => UnaryOp::Tanh,
        21 => UnaryOp::Asinh,
        22 => UnaryOp::Acosh,
        23 => UnaryOp::Atanh,
        24 => UnaryOp::Erf,
        25 => UnaryOp::Erfc,
        26 => UnaryOp::Erfcx,
        27 => UnaryOp::LnGamma,
        28 => UnaryOp::Digamma,
        29 => {
            let n = match regime {
                Regime::Adversarial => {
                    if u.arbitrary::<bool>()? {
                        let special = [i32::MIN, i32::MIN + 1, -2, -1, 0, 1, 2, i32::MAX];
                        special[u.int_in_range(0..=special.len() - 1)?]
                    } else {
                        u.arbitrary::<i32>()?
                    }
                }
                Regime::Smooth => u.int_in_range(-3_i32..=3)?,
            };
            UnaryOp::Powi(n)
        }
        30 => {
            let p = match regime {
                Regime::Adversarial => draw_adversarial_f64(u)?,
                Regime::Smooth => draw_smooth_f64(u, -2.5, 2.5)?,
            };
            UnaryOp::Powf(p)
        }
        31 => UnaryOp::AddConstRhs(draw_const(u, regime)?),
        32 => UnaryOp::AddConstLhs(draw_const(u, regime)?),
        33 => UnaryOp::SubConstRhs(draw_const(u, regime)?),
        34 => UnaryOp::SubConstLhs(draw_const(u, regime)?),
        35 => UnaryOp::MulConstRhs(draw_const(u, regime)?),
        36 => UnaryOp::MulConstLhs(draw_const(u, regime)?),
        37 => {
            let c = match regime {
                Regime::Adversarial => draw_adversarial_f64(u)?,
                Regime::Smooth => {
                    let mag = draw_smooth_f64(u, 0.5, 3.0)?;
                    if u.arbitrary::<bool>()? { -mag } else { mag }
                }
            };
            UnaryOp::DivConstRhs(c)
        }
        _ => UnaryOp::DivConstLhs {
            c: draw_const(u, regime)?,
            neg: u.arbitrary()?,
        },
    })
}

fn draw_const(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<f64> {
    match regime {
        Regime::Adversarial => draw_adversarial_f64(u),
        Regime::Smooth => draw_smooth_f64(u, -2.5, 2.5),
    }
}

fn draw_bin_op(u: &mut Unstructured<'_>) -> arbitrary::Result<BinOp> {
    let tag = u.int_in_range(0_u8..=12)?;
    Ok(match tag {
        0 => BinOp::Add,
        1 => BinOp::Sub,
        2 => BinOp::Mul,
        3 => BinOp::Div {
            neg: u.arbitrary()?,
        },
        4 => BinOp::AddAssign,
        5 => BinOp::SubAssign,
        6 => BinOp::MulAssign,
        7 => BinOp::DivAssign {
            neg: u.arbitrary()?,
        },
        8 => BinOp::Pow,
        9 => BinOp::Hypot {
            swap: u.arbitrary()?,
            neg: u.arbitrary()?,
        },
        10 => BinOp::Atan2 {
            mode: u.arbitrary()?,
            neg: u.arbitrary()?,
        },
        11 => BinOp::Min {
            swap: u.arbitrary()?,
        },
        _ => BinOp::Max {
            swap: u.arbitrary()?,
        },
    })
}

fn assert_primal_parity(v_f64: f64, v_dual: f64, v_jet: f64, ctx: &str) {
    assert_eq!(
        v_f64.is_nan(),
        v_dual.is_nan(),
        "{ctx}: NaN mismatch f64={v_f64:?} vs Dual.re={v_dual:?}"
    );
    assert_eq!(
        v_f64.is_nan(),
        v_jet.is_nan(),
        "{ctx}: NaN mismatch f64={v_f64:?} vs Jet2.val={v_jet:?}"
    );
    if v_f64.is_nan() {
        return;
    }
    assert_eq!(
        v_f64.is_infinite(),
        v_dual.is_infinite(),
        "{ctx}: Inf mismatch f64={v_f64:?} vs Dual.re={v_dual:?}"
    );
    assert_eq!(
        v_f64.is_infinite(),
        v_jet.is_infinite(),
        "{ctx}: Inf mismatch f64={v_f64:?} vs Jet2.val={v_jet:?}"
    );
    if v_f64.is_infinite() {
        assert_eq!(
            v_f64.is_sign_positive(),
            v_dual.is_sign_positive(),
            "{ctx}: Inf sign mismatch f64={v_f64:?} vs Dual.re={v_dual:?}"
        );
        assert_eq!(
            v_f64.is_sign_positive(),
            v_jet.is_sign_positive(),
            "{ctx}: Inf sign mismatch f64={v_f64:?} vs Jet2.val={v_jet:?}"
        );
        return;
    }
    let scale = v_f64.abs().max(v_dual.abs()).max(v_jet.abs());
    let tol = 1e-12 * (1.0 + scale);
    assert!(
        (v_f64 - v_dual).abs() <= tol,
        "{ctx}: primal mismatch f64={v_f64:?} vs Dual.re={v_dual:?} (tol={tol:?})"
    );
    assert!(
        (v_f64 - v_jet).abs() <= tol,
        "{ctx}: primal mismatch f64={v_f64:?} vs Jet2.val={v_jet:?} (tol={tol:?})"
    );
}

fn check_min_max_clamp_nan_parity(a: f64, b: f64, c: f64) {
    for (x, y) in [
        (a, b),
        (b, a),
        (f64::NAN, a),
        (a, f64::NAN),
        (f64::NAN, f64::NAN),
        (0.0, -0.0),
        (-0.0, 0.0),
    ] {
        let m_f = Scalar::min(x, y);
        let m_d = Dual::variable(x).min(Dual::new(y, -2.0));
        let m_j = Jet2::variable(x).min(Jet2::new(y, -2.0, 3.0));
        assert_primal_parity(m_f, m_d.re, m_j.val, "Scalar::min");
        if m_f == 0.0 && !m_f.is_nan() {
            assert_eq!(m_f.to_bits(), m_d.re.to_bits(), "Scalar::min signed-zero Dual parity");
            assert_eq!(m_f.to_bits(), m_j.val.to_bits(), "Scalar::min signed-zero Jet2 parity");
        }

        let x_f = Scalar::max(x, y);
        let x_d = Dual::variable(x).max(Dual::new(y, -2.0));
        let x_j = Jet2::variable(x).max(Jet2::new(y, -2.0, 3.0));
        assert_primal_parity(x_f, x_d.re, x_j.val, "Scalar::max");
        if x_f == 0.0 && !x_f.is_nan() {
            assert_eq!(x_f.to_bits(), x_d.re.to_bits(), "Scalar::max signed-zero Dual parity");
            assert_eq!(x_f.to_bits(), x_j.val.to_bits(), "Scalar::max signed-zero Jet2 parity");
        }
    }

    for (v, lo, hi) in [
        (a, b, c),
        (a, c, b),
        (f64::NAN, b, c),
        (a, f64::NAN, c),
        (a, b, f64::NAN),
        (-0.0, 0.0, 1.0),
        (0.0, -0.0, 1.0),
    ] {
        let cl_f = Scalar::clamp(v, lo, hi);
        let cl_d = Dual::variable(v).clamp(Dual::new(lo, 2.0), Dual::new(hi, -3.0));
        let cl_j = Jet2::variable(v).clamp(Jet2::new(lo, 2.0, 0.5), Jet2::new(hi, -3.0, -0.5));
        assert_primal_parity(cl_f, cl_d.re, cl_j.val, "Scalar::clamp");
    }
}

fn run_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let x = draw_adversarial_f64(u)?;
    let y = draw_adversarial_f64(u)?;
    let z = draw_adversarial_f64(u)?;

    let e1 = special::erf(x);
    let e2 = special::erfc(x);
    let e3 = special::erfcx(x);
    let d1 = special::erf_deriv(x);
    let d2 = special::erfcx_deriv(x);
    let d3 = special::erfcx_deriv2(x);
    let (wr, wi) = special::faddeeva_w(x, y);

    if x.is_nan() {
        assert!(
            e1.is_nan()
                && e2.is_nan()
                && e3.is_nan()
                && d1.is_nan()
                && d2.is_nan()
                && d3.is_nan()
        );
    } else {
        assert!(
            !e1.is_nan()
                && !e2.is_nan()
                && !e3.is_nan()
                && !d1.is_nan()
                && !d2.is_nan()
                && !d3.is_nan(),
            "non-NaN x={x:?} produced NaN in 1D special function"
        );
    }
    if x.is_nan() || y.is_nan() {
        assert!(wr.is_nan() && wi.is_nan());
    }

    check_min_max_clamp_nan_parity(x, y, z);

    let depth = u.int_in_range(1_u8..=5)?;
    let expr = ScalarExpr::generate(u, depth, Regime::Adversarial)?;

    let v_f64 = expr.eval_adversarial::<f64>(x);
    let v_dual = expr.eval_adversarial::<Dual>(Dual::variable(x));
    let v_jet = expr.eval_adversarial::<Jet2>(Jet2::variable(x));
    let ctx = format!("Regime A expr={expr:?} at x={x:?}");
    assert_primal_parity(v_f64, v_dual.re, v_jet.val, &ctx);

    let c_dual = expr.eval_adversarial::<Dual>(Dual::constant(x));
    let c_jet = expr.eval_adversarial::<Jet2>(Jet2::constant(x));
    assert_primal_parity(v_f64, c_dual.re, c_jet.val, &ctx);

    Ok(())
}

fn run_smooth(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    // 1. erfcx(x) vs exp(x^2) * erfc(x) on [-3.0, 15.0]
    let x_erfcx = draw_smooth_f64(u, -3.0, 15.0)?;
    let ex = special::erfcx(x_erfcx);
    let ref_ex = (x_erfcx * x_erfcx).exp() * special::erfc(x_erfcx);
    assert!(
        ex.is_finite() && ref_ex.is_finite() && (ex - ref_ex).abs() <= 1e-13 * ex,
        "erfcx({x_erfcx}) = {ex} vs exp(x^2)*erfc(x) = {ref_ex} (diff={})",
        (ex - ref_ex).abs()
    );

    // 2. erf_deriv, erfcx_deriv, erfcx_deriv2 vs 4-point central FD (including x = 20 switchover)
    let x_d = draw_smooth_f64(u, -2.5, 28.0)?;
    if let Some(fd) = central_fd_4pt(special::erf, x_d) {
        assert_close_1st_deriv(special::erf_deriv(x_d), fd, "erf_deriv");
    }
    if let Some(fd) = central_fd_4pt(special::erfcx, x_d) {
        assert_close_1st_deriv(special::erfcx_deriv(x_d), fd, "erfcx_deriv");
    }
    if let Some(fd) = central_fd_4pt(special::erfcx_deriv, x_d) {
        assert_close_1st_deriv(special::erfcx_deriv2(x_d), fd, "erfcx_deriv2");
    }

    // 3. faddeeva_w(x, y) Cauchy-Riemann & analytical derivative checks on y in [0.05, 6.0]
    let fx = draw_smooth_f64(u, -8.0, 8.0)?;
    let fy = draw_smooth_f64(u, 0.05, 6.0)?;
    let (u0, v0) = special::faddeeva_w(fx, fy);
    assert!(u0.is_finite() && v0.is_finite());

    let du_dx = central_fd_4pt(|t| special::faddeeva_w(t, fy).0, fx);
    let dv_dx = central_fd_4pt(|t| special::faddeeva_w(t, fy).1, fx);
    let du_dy = central_fd_4pt(|t| special::faddeeva_w(fx, t).0, fy);
    let dv_dy = central_fd_4pt(|t| special::faddeeva_w(fx, t).1, fy);

    if let (Some(ux), Some(vy)) = (du_dx, dv_dy) {
        assert_close_1st_deriv(ux, vy, "faddeeva_w Cauchy-Riemann du/dx == dv/dy");
    }
    if let (Some(uy), Some(vx)) = (du_dy, dv_dx) {
        assert_close_1st_deriv(uy, -vx, "faddeeva_w Cauchy-Riemann du/dy == -dv/dx");
    }

    // 4. Depth <= 5 Scalar expression tree: f64 == Dual == Jet2, Dual vs 4pt FD, Jet2.d2 vs Dual FD
    let x0 = draw_smooth_f64(u, -2.5, 2.5)?;
    let v1 = draw_smooth_f64(u, -2.0, 2.0)?;
    let v2 = draw_smooth_f64(u, -2.0, 2.0)?;
    let depth = u.int_in_range(1_u8..=5)?;
    let expr = ScalarExpr::generate(u, depth, Regime::Smooth)?;

    // 4a. Unit tangent x(t) = x0 + t
    let f_val = expr.eval_smooth::<f64>(x0);
    let d_val = expr.eval_smooth::<Dual>(Dual::variable(x0));
    let j_val = expr.eval_smooth::<Jet2>(Jet2::variable(x0));

    assert!(
        f_val.is_finite() && d_val.re.is_finite() && j_val.val.is_finite(),
        "non-finite smooth primal at x0={x0}: f={f_val:?}, d={d_val:?}, j={j_val:?}, expr={expr:?}"
    );
    let p_scale = f_val.abs().max(d_val.re.abs()).max(j_val.val.abs());
    let p_tol = 1e-12 * (1.0 + p_scale);
    assert!(
        (f_val - d_val.re).abs() <= p_tol && (f_val - j_val.val).abs() <= p_tol,
        "primal mismatch at x0={x0}: f={f_val:?}, d.re={:?}, j.val={:?}, expr={expr:?}",
        d_val.re,
        j_val.val
    );

    let d1_scale = d_val.eps.abs().max(j_val.d1.abs()).max(d_val.re.abs());
    let d1_tol = 1e-12 * (1.0 + d1_scale);
    assert!(
        d_val.eps.is_finite()
            && j_val.d1.is_finite()
            && (d_val.eps - j_val.d1).abs() <= d1_tol,
        "Jet2.d1 vs Dual.eps mismatch at x0={x0}: d.eps={:?}, j.d1={:?}, tol={d1_tol:?}, expr={expr:?}",
        d_val.eps,
        j_val.d1
    );

    assert!(
        j_val.d2.is_finite(),
        "non-finite smooth Jet2.d2 at x0={x0}: j={j_val:?}, expr={expr:?}"
    );

    if d_val.eps.abs() <= 1e100
        && let Some(fd1) = central_fd_4pt(|t| expr.eval_smooth::<f64>(t), x0)
    {
        let h1 = 1e-6 * (1.0 + x0.abs());
        // Include IEEE-754 cancellation floor for expressions with |f(x)| >> |f'(x)|
        let ulp_floor = 64.0 * f64::EPSILON * f_val.abs() / h1;
        let scale = d_val.eps.abs().max(fd1.abs());
        let tol = 1e-5_f64.mul_add(scale, 1e-6) + ulp_floor;
        let diff = (d_val.eps - fd1).abs();
        assert!(
            diff <= tol,
            "ScalarExpr Dual vs central_fd_4pt at x0={x0:?} f_val={f_val:?} expr={expr:?}: AD={:?} vs FD={fd1:?} (diff={diff:?}, tol={tol:?})",
            d_val.eps
        );
    }

    let h2 = 1e-5 * (1.0 + x0.abs());
    let dp1 = expr.eval_smooth::<Dual>(Dual::variable(x0 + h2));
    let dm1 = expr.eval_smooth::<Dual>(Dual::variable(x0 - h2));
    let dp2 = expr.eval_smooth::<Dual>(Dual::variable(2.0_f64.mul_add(h2, x0)));
    let dm2 = expr.eval_smooth::<Dual>(Dual::variable((-2.0_f64).mul_add(h2, x0)));
    assert!(
        dp1.re.is_finite()
            && dp1.eps.is_finite()
            && dm1.re.is_finite()
            && dm1.eps.is_finite()
            && dp2.re.is_finite()
            && dp2.eps.is_finite()
            && dm2.re.is_finite()
            && dm2.eps.is_finite(),
        "non-finite perturbed Dual at x0={x0}±2*{h2}: dp1={dp1:?}, dm1={dm1:?}, expr={expr:?}"
    );
    if [
        j_val.val, j_val.d1, j_val.d2, dp1.eps, dm1.eps, dp2.eps, dm2.eps,
    ]
    .into_iter()
    .all(|v| v.abs() <= 1e100)
    {
        let fd2 = 8.0_f64.mul_add(dp1.eps - dm1.eps, dm2.eps - dp2.eps) / (12.0 * h2);
        if fd2.is_finite() {
            let s2 = j_val.d2.abs().max(fd2.abs());
            let ulp_floor2 = 64.0 * f64::EPSILON * d_val.eps.abs() / h2;
            let tol2 = 1e-4_f64.mul_add(s2, 1e-4) + ulp_floor2;
            assert!(
                (j_val.d2 - fd2).abs() <= tol2,
                "Jet2.d2 mismatch at x0={x0}: j.d2={:?}, fd2={fd2:?}, tol={tol2:?}, expr={expr:?}",
                j_val.d2
            );
        }
    }

    // 4b. Curved input Taylor jet x(t) = x0 + v1 * t + 0.5 * v2 * t^2 (exercises nonzero incoming Jet2.d2)
    let j_curved = expr.eval_smooth::<Jet2>(Jet2::new(x0, v1, v2));
    let d_curved = expr.eval_smooth::<Dual>(Dual::new(x0, v1));
    assert!(
        d_curved.re.is_finite()
            && d_curved.eps.is_finite()
            && j_curved.val.is_finite()
            && j_curved.d1.is_finite()
            && j_curved.d2.is_finite(),
        "non-finite curved smooth evaluation at x0={x0}, v1={v1}, v2={v2}: d={d_curved:?}, j={j_curved:?}, expr={expr:?}"
    );
    let c_scale = d_curved.eps.abs().max(j_curved.d1.abs()).max(d_curved.re.abs());
    let c_tol = 1e-12 * (1.0 + c_scale);
    assert!(
        (d_curved.eps - j_curved.d1).abs() <= c_tol,
        "curved Jet2.d1 vs Dual.eps mismatch: d={:?}, j={:?}",
        d_curved.eps,
        j_curved.d1
    );
    let hc = 1e-5;
    let curved_at = |t: f64| {
        expr.eval_smooth::<Dual>(Dual::new(
            (0.5 * v2).mul_add(t * t, v1.mul_add(t, x0)),
            v2.mul_add(t, v1),
        ))
    };
    let dcp1 = curved_at(hc);
    let dcm1 = curved_at(-hc);
    let dcp2 = curved_at(2.0 * hc);
    let dcm2 = curved_at(-2.0 * hc);
    assert!(
        dcp1.re.is_finite()
            && dcp1.eps.is_finite()
            && dcm1.re.is_finite()
            && dcm1.eps.is_finite()
            && dcp2.re.is_finite()
            && dcp2.eps.is_finite()
            && dcm2.re.is_finite()
            && dcm2.eps.is_finite(),
        "non-finite perturbed curved Dual: dcp1={dcp1:?}, dcm1={dcm1:?}, expr={expr:?}"
    );
    if [j_curved.d2, dcp1.eps, dcm1.eps, dcp2.eps, dcm2.eps]
        .into_iter()
        .all(|v| v.abs() <= 1e100)
    {
        let fd2_curved = 8.0_f64.mul_add(dcp1.eps - dcm1.eps, dcm2.eps - dcp2.eps) / (12.0 * hc);
        let s2c = j_curved.d2.abs().max(fd2_curved.abs());
        let ulp_floor2c = 64.0 * f64::EPSILON * d_curved.eps.abs() / hc;
        let tol2c = 1e-4_f64.mul_add(s2c, 1e-4) + ulp_floor2c;
        assert!(
            (j_curved.d2 - fd2_curved).abs() <= tol2c,
            "curved Jet2.d2 mismatch: j.d2={:?}, fd2={fd2_curved:?}, tol={tol2c:?}, expr={expr:?}",
            j_curved.d2
        );
    }

    Ok(())
}

/// Fuzz harness entrypoint for Target 01 (`special_and_autodiff`), shared between
/// stable `arbtest` and nightly `cargo-fuzz`.
pub fn fuzz_special_and_autodiff(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match draw_regime(u)? {
        Regime::Adversarial => run_adversarial(u),
        Regime::Smooth => run_smooth(u),
    }
}
