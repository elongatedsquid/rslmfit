//! Zero-allocation forward-mode automatic differentiation (`Scalar`, `Dual`, `Jet2`).
//!
//! - [`Dual`] carries `(value, d/dt)` for exact first-order Jacobians and nonlinear
//!   parameter ties (`Tie::expr`).
//! - [`Jet2`] carries `(value, d/dt, d²/dt²)` representing the truncated Taylor
//!   series $u(t) = u_0 + u_1 t + \tfrac{1}{2} u_2 t^2 + O(t^3)$, enabling exact
//!   directional second derivatives $f_{vv}$ for Geodesic Acceleration in
//!   Levenberg-Marquardt without finite-difference cancellation.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::special;

/// Real scalar abstraction implemented by `f64`, [`Dual`], and [`Jet2`].
///
/// Write a model kernel once generic over `S: Scalar` to automatically obtain
/// fast `f64` evaluation, exact `Dual` Jacobians, and exact `Jet2` directional
/// second derivatives.
pub trait Scalar:
    Copy
    + Clone
    + std::fmt::Debug
    + PartialOrd
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + 'static
{
    /// Lift a real constant into `Self` (with zero derivatives).
    fn constant(v: f64) -> Self;

    /// Extract the primal `f64` value.
    fn value(self) -> f64;

    /// Exponential function $e^x$.
    fn exp(self) -> Self;
    /// Exponential minus one $e^x - 1$ (accurate near $x = 0$).
    fn exp_m1(self) -> Self;
    /// Natural logarithm $\ln(x)$.
    fn ln(self) -> Self;
    /// Natural logarithm of $1 + x$ (accurate near $x = 0$).
    fn ln_1p(self) -> Self;
    /// Square root $\sqrt{x}$.
    fn sqrt(self) -> Self;
    /// Sine $\sin(x)$.
    fn sin(self) -> Self;
    /// Cosine $\cos(x)$.
    fn cos(self) -> Self;
    /// Tangent $\tan(x)$.
    fn tan(self) -> Self;
    /// Hyperbolic sine $\sinh(x)$.
    fn sinh(self) -> Self;
    /// Hyperbolic cosine $\cosh(x)$.
    fn cosh(self) -> Self;
    /// Hyperbolic tangent $\tanh(x)$.
    fn tanh(self) -> Self;
    /// Inverse sine $\arcsin(x)$.
    fn asin(self) -> Self;
    /// Inverse cosine $\arccos(x)$.
    fn acos(self) -> Self;
    /// Inverse tangent $\arctan(x)$.
    fn atan(self) -> Self;
    /// Absolute value $|x|$.
    fn abs(self) -> Self;
    /// Integer power $x^n$.
    fn powi(self, n: i32) -> Self;
    /// Real constant power $x^p$.
    fn powf(self, p: f64) -> Self;
    /// Variable power $x^y$ where both base and exponent may be differentiable.
    fn pow(self, exp: Self) -> Self;
    /// Gauss error function $\operatorname{erf}(x)$.
    fn erf(self) -> Self;
    /// Complementary error function $\operatorname{erfc}(x) = 1 - \operatorname{erf}(x)$.
    fn erfc(self) -> Self;
    /// Scaled complementary error function $\operatorname{erfcx}(x) = e^{x^2}\operatorname{erfc}(x)$.
    fn erfcx(self) -> Self;
    /// Cube root $x^{1/3}$.
    fn cbrt(self) -> Self;
    /// Euclidean norm $\sqrt{x^2 + y^2}$ without overflow/underflow.
    fn hypot(self, other: Self) -> Self;
    /// Four-quadrant inverse tangent $\operatorname{atan2}(y, x)$ (`self.atan2(x)`).
    fn atan2(self, x: Self) -> Self;
    /// Elementwise minimum $\min(x, y)$.
    fn min(self, other: Self) -> Self;
    /// Elementwise maximum $\max(x, y)$.
    fn max(self, other: Self) -> Self;
    /// Clamp `self` to `[lo, hi]`.
    fn clamp(self, lo: Self, hi: Self) -> Self;
    /// Reciprocal $1 / x$.
    fn recip(self) -> Self;
    /// Base-2 exponential $2^x$.
    fn exp2(self) -> Self;
    /// Base-2 logarithm $\log_2(x)$.
    fn log2(self) -> Self;
    /// Base-10 logarithm $\log_{10}(x)$.
    fn log10(self) -> Self;
    /// Inverse hyperbolic sine $\operatorname{asinh}(x)$.
    fn asinh(self) -> Self;
    /// Inverse hyperbolic cosine $\operatorname{acosh}(x)$.
    fn acosh(self) -> Self;
    /// Inverse hyperbolic tangent $\operatorname{atanh}(x)$.
    fn atanh(self) -> Self;
    /// Log-gamma function $\ln\Gamma(x)$ for $x > 0$.
    fn ln_gamma(self) -> Self;
    /// Digamma function $\psi(x) = \frac{d}{dx}\ln\Gamma(x)$ for $x > 0$.
    fn digamma(self) -> Self;

    /// Fused multiply-add `self * a + b`.
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
}

/// Overflow-free evaluation of $\sqrt{x^2 - 1}$ for $x \ge 1$.
#[inline]
fn acosh_denom(x: f64) -> f64 {
    if x < 1.0 || x.is_nan() {
        f64::NAN
    } else if x > 1e150 {
        x
    } else {
        (x - 1.0).sqrt() * (x + 1.0).sqrt()
    }
}

/// Trigamma function $\psi_1(x) = \frac{d}{dx}\psi(x)$ for $x > 0$ (exact to ~1e-15).
fn trigamma_f64(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut acc = 0.0_f64;
    loop {
        if x >= 8.0 {
            break;
        }
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let poly = inv2.mul_add(
        inv2.mul_add(
            inv2.mul_add(inv2.mul_add(5.0 / 66.0, -1.0 / 30.0), 1.0 / 42.0),
            -1.0 / 30.0,
        ),
        1.0 / 6.0,
    );
    let asymp = (inv * inv2).mul_add(poly, 0.5_f64.mul_add(inv2, inv));
    acc + asymp
}

/// Tetragamma function $\psi_2(x) = \frac{d^2}{dx^2}\psi(x)$ for $x > 0$ (exact to ~1e-15).
fn tetragamma_f64(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut acc = 0.0_f64;
    loop {
        if x >= 8.0 {
            break;
        }
        acc -= 2.0 / (x * x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    let poly = inv2.mul_add(
        inv2.mul_add(
            inv2.mul_add(inv2.mul_add(5.0 / 6.0, -3.0 / 10.0), 1.0 / 6.0),
            -1.0 / 6.0,
        ),
        0.5,
    );
    let asymp = (inv2 * inv2).mul_add(-poly, inv.mul_add(-inv2, -inv2));
    acc + asymp
}

impl Scalar for f64 {
    #[inline]
    fn constant(v: f64) -> Self {
        v
    }
    #[inline]
    fn value(self) -> f64 {
        self
    }
    #[inline]
    fn exp(self) -> Self {
        Self::exp(self)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        Self::exp_m1(self)
    }
    #[inline]
    fn ln(self) -> Self {
        Self::ln(self)
    }
    #[inline]
    fn ln_1p(self) -> Self {
        Self::ln_1p(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }
    #[inline]
    fn sin(self) -> Self {
        Self::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        Self::cos(self)
    }
    #[inline]
    fn tan(self) -> Self {
        Self::tan(self)
    }
    #[inline]
    fn sinh(self) -> Self {
        Self::sinh(self)
    }
    #[inline]
    fn cosh(self) -> Self {
        Self::cosh(self)
    }
    #[inline]
    fn tanh(self) -> Self {
        Self::tanh(self)
    }
    #[inline]
    fn asin(self) -> Self {
        Self::asin(self)
    }
    #[inline]
    fn acos(self) -> Self {
        Self::acos(self)
    }
    #[inline]
    fn atan(self) -> Self {
        Self::atan(self)
    }
    #[inline]
    fn abs(self) -> Self {
        Self::abs(self)
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        Self::powi(self, n)
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        Self::powf(self, p)
    }
    #[inline]
    fn pow(self, exp: Self) -> Self {
        Self::powf(self, exp)
    }
    #[inline]
    fn erf(self) -> Self {
        special::erf(self)
    }
    #[inline]
    fn erfc(self) -> Self {
        special::erfc(self)
    }
    #[inline]
    fn erfcx(self) -> Self {
        special::erfcx(self)
    }
    #[inline]
    fn cbrt(self) -> Self {
        Self::cbrt(self)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        Self::hypot(self, other)
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        Self::atan2(self, x)
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        Self::min(self, other)
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        Self::max(self, other)
    }
    #[inline]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        if self.is_nan() || lo.is_nan() || hi.is_nan() || lo > hi {
            Self::NAN
        } else {
            Self::clamp(self, lo, hi)
        }
    }
    #[inline]
    fn recip(self) -> Self {
        Self::recip(self)
    }
    #[inline]
    fn exp2(self) -> Self {
        Self::exp2(self)
    }
    #[inline]
    fn log2(self) -> Self {
        Self::log2(self)
    }
    #[inline]
    fn log10(self) -> Self {
        Self::log10(self)
    }
    #[inline]
    fn asinh(self) -> Self {
        Self::asinh(self)
    }
    #[inline]
    fn acosh(self) -> Self {
        Self::acosh(self)
    }
    #[inline]
    fn atanh(self) -> Self {
        Self::atanh(self)
    }
    #[inline]
    fn ln_gamma(self) -> Self {
        if !self.is_finite() || self <= 0.0 {
            Self::NAN
        } else {
            statrs::function::gamma::ln_gamma(self)
        }
    }
    #[inline]
    fn digamma(self) -> Self {
        if !self.is_finite() || self <= 0.0 {
            Self::NAN
        } else {
            statrs::function::gamma::digamma(self)
        }
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self::mul_add(self, a, b)
    }
}

// ===========================================================================
// Dual (1st-order forward-mode AD)
// ===========================================================================

/// First-order forward-mode dual number $a + b\varepsilon$ ($\varepsilon^2 = 0$).
#[derive(Debug, Clone, Copy)]
pub struct Dual {
    /// Primal (real) value $a$.
    pub re: f64,
    /// First-order directional derivative (dual part) $b$.
    pub eps: f64,
}

impl Dual {
    /// Construct a dual number $a + b\varepsilon$.
    #[inline]
    pub const fn new(re: f64, eps: f64) -> Self {
        Self { re, eps }
    }

    /// Construct a constant dual number with zero derivative ($a + 0\varepsilon$).
    #[inline]
    pub const fn constant(re: f64) -> Self {
        Self { re, eps: 0.0 }
    }

    /// Construct an independent variable with unit derivative ($a + 1\varepsilon$).
    #[inline]
    pub const fn variable(re: f64) -> Self {
        Self { re, eps: 1.0 }
    }

    #[inline]
    fn chain(self, g0: f64, g1: f64) -> Self {
        Self {
            re: g0,
            eps: if self.eps == 0.0 { 0.0 } else { g1 * self.eps },
        }
    }
}

impl PartialEq for Dual {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.re == other.re
    }
}

impl PartialOrd for Dual {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.re.partial_cmp(&other.re)
    }
}

impl Add for Dual {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.eps + rhs.eps)
    }
}
impl AddAssign for Dual {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.eps += rhs.eps;
    }
}
impl Sub for Dual {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.eps - rhs.eps)
    }
}
impl SubAssign for Dual {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.eps -= rhs.eps;
    }
}
impl Mul for Dual {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re,
            self.eps.mul_add(rhs.re, self.re * rhs.eps),
        )
    }
}
impl MulAssign for Dual {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl Div for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q = self.re / rhs.re;
        Self::new(q, q.mul_add(-rhs.eps, self.eps) / rhs.re)
    }
}
impl DivAssign for Dual {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}
impl Neg for Dual {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.eps)
    }
}

impl Scalar for Dual {
    #[inline]
    fn constant(v: f64) -> Self {
        Self::constant(v)
    }
    #[inline]
    fn value(self) -> f64 {
        self.re
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.re.exp();
        self.chain(e, e)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        self.chain(self.re.exp_m1(), self.re.exp())
    }
    #[inline]
    fn ln(self) -> Self {
        self.chain(self.re.ln(), 1.0 / self.re)
    }
    #[inline]
    fn ln_1p(self) -> Self {
        self.chain(self.re.ln_1p(), 1.0 / (1.0 + self.re))
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.re.sqrt();
        self.chain(s, 0.5 / s)
    }
    #[inline]
    fn sin(self) -> Self {
        let (s, c) = self.re.sin_cos();
        self.chain(s, c)
    }
    #[inline]
    fn cos(self) -> Self {
        let (s, c) = self.re.sin_cos();
        self.chain(c, -s)
    }
    #[inline]
    fn tan(self) -> Self {
        let t = self.re.tan();
        self.chain(t, t.mul_add(t, 1.0))
    }
    #[inline]
    fn sinh(self) -> Self {
        self.chain(self.re.sinh(), self.re.cosh())
    }
    #[inline]
    fn cosh(self) -> Self {
        self.chain(self.re.cosh(), self.re.sinh())
    }
    #[inline]
    fn tanh(self) -> Self {
        let t = self.re.tanh();
        self.chain(t, (-t).mul_add(t, 1.0))
    }
    #[inline]
    fn asin(self) -> Self {
        self.chain(
            self.re.asin(),
            1.0 / (-self.re).mul_add(self.re, 1.0).sqrt(),
        )
    }
    #[inline]
    fn acos(self) -> Self {
        self.chain(
            self.re.acos(),
            -1.0 / (-self.re).mul_add(self.re, 1.0).sqrt(),
        )
    }
    #[inline]
    fn atan(self) -> Self {
        self.chain(self.re.atan(), 1.0 / self.re.mul_add(self.re, 1.0))
    }
    #[inline]
    fn abs(self) -> Self {
        if self.re.is_nan() {
            return Self::new(self.re.abs(), f64::NAN);
        }
        let sign = if self.re < 0.0 {
            -1.0
        } else if self.re > 0.0 {
            1.0
        } else {
            0.0
        };
        self.chain(self.re.abs(), sign)
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::constant(1.0);
        }
        if n == i32::MIN {
            let val = self.re.powi(n);
            return self.chain(val, f64::from(n) * (val / self.re));
        }
        self.chain(self.re.powi(n), f64::from(n) * self.re.powi(n - 1))
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            if self.re.is_nan() {
                let val = self.re.powf(p);
                return if val.is_nan() {
                    self.chain(val, f64::NAN)
                } else {
                    Self::constant(val)
                };
            }
            return Self::constant(1.0);
        }
        self.chain(self.re.powf(p), p * self.re.powf(p - 1.0))
    }
    #[inline]
    fn pow(self, exp: Self) -> Self {
        if exp.eps == 0.0 {
            return self.powf(exp.re);
        }
        let val = self.re.powf(exp.re);
        if !self.re.is_finite() || !exp.re.is_finite() || self.re < 0.0 {
            return Self::new(val, f64::NAN);
        }
        if self.re == 0.0 {
            if exp.re > 0.0 {
                if self.eps == 0.0 || exp.re > 1.0 {
                    return Self::new(val, 0.0);
                }
                if exp.re == 1.0 {
                    return Self::new(val, self.eps);
                }
            }
            return Self::new(val, f64::NAN);
        }
        let w = exp * self.ln();
        w.chain(val, val)
    }
    #[inline]
    fn erf(self) -> Self {
        self.chain(special::erf(self.re), special::erf_deriv(self.re))
    }
    #[inline]
    fn erfc(self) -> Self {
        self.chain(special::erfc(self.re), -special::erf_deriv(self.re))
    }
    #[inline]
    fn erfcx(self) -> Self {
        self.chain(special::erfcx(self.re), special::erfcx_deriv(self.re))
    }
    #[inline]
    fn cbrt(self) -> Self {
        let c = self.re.cbrt();
        self.chain(c, 1.0 / (3.0 * c * c))
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        let h = self.re.hypot(other.re);
        if h == 0.0 {
            return Self::new(0.0, 0.0);
        }
        let eps = other.re.mul_add(other.eps, self.re * self.eps) / h;
        Self::new(h, eps)
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        let val = self.re.atan2(x.re);
        let scale = self.re.abs().max(x.re.abs());
        let eps = if scale == 0.0 {
            0.0
        } else if !scale.is_finite() {
            f64::NAN
        } else {
            let ys = self.re / scale;
            let xs = x.re / scale;
            let r2 = ys.mul_add(ys, xs * xs);
            xs.mul_add(self.eps / scale, -(ys * (x.eps / scale))) / r2
        };
        Self::new(val, eps)
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        if other.re.is_nan() {
            self
        } else if self.re.is_nan() {
            other
        } else if self.re < other.re
            || (self.re == other.re && self.re.to_bits() == self.re.min(other.re).to_bits())
        {
            self
        } else {
            other
        }
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        if other.re.is_nan() {
            self
        } else if self.re.is_nan() {
            other
        } else if self.re > other.re
            || (self.re == other.re && self.re.to_bits() == self.re.max(other.re).to_bits())
        {
            self
        } else {
            other
        }
    }
    #[inline]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        if self.re.is_nan() || lo.re.is_nan() || hi.re.is_nan() || lo.re > hi.re {
            Self::constant(f64::NAN)
        } else if self.re < lo.re {
            lo
        } else if self.re > hi.re {
            hi
        } else {
            self
        }
    }
    #[inline]
    fn recip(self) -> Self {
        let inv = self.re.recip();
        self.chain(inv, -(inv * inv))
    }
    #[inline]
    fn exp2(self) -> Self {
        let v = self.re.exp2();
        self.chain(v, v * std::f64::consts::LN_2)
    }
    #[inline]
    fn log2(self) -> Self {
        self.chain(self.re.log2(), 1.0 / (self.re * std::f64::consts::LN_2))
    }
    #[inline]
    fn log10(self) -> Self {
        self.chain(self.re.log10(), 1.0 / (self.re * std::f64::consts::LN_10))
    }
    #[inline]
    fn asinh(self) -> Self {
        self.chain(self.re.asinh(), 1.0 / self.re.hypot(1.0))
    }
    #[inline]
    fn acosh(self) -> Self {
        let r = acosh_denom(self.re);
        self.chain(self.re.acosh(), 1.0 / r)
    }
    #[inline]
    fn atanh(self) -> Self {
        self.chain(self.re.atanh(), 1.0 / self.re.mul_add(-self.re, 1.0))
    }
    #[inline]
    fn ln_gamma(self) -> Self {
        if !self.re.is_finite() || self.re <= 0.0 {
            Self::constant(f64::NAN)
        } else {
            self.chain(
                statrs::function::gamma::ln_gamma(self.re),
                statrs::function::gamma::digamma(self.re),
            )
        }
    }
    #[inline]
    fn digamma(self) -> Self {
        if !self.re.is_finite() || self.re <= 0.0 {
            Self::constant(f64::NAN)
        } else {
            self.chain(
                statrs::function::gamma::digamma(self.re),
                trigamma_f64(self.re),
            )
        }
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self::new(
            self.re.mul_add(a.re, b.re),
            self.eps.mul_add(a.re, self.re.mul_add(a.eps, b.eps)),
        )
    }
}

impl Add<f64> for Dual {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self::new(self.re + rhs, self.eps)
    }
}
impl Add<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn add(self, rhs: Dual) -> Dual {
        Dual::new(self + rhs.re, rhs.eps)
    }
}
impl Sub<f64> for Dual {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self::new(self.re - rhs, self.eps)
    }
}
impl Sub<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn sub(self, rhs: Dual) -> Dual {
        Dual::new(self - rhs.re, -rhs.eps)
    }
}
impl Mul<f64> for Dual {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.re * rhs, self.eps * rhs)
    }
}
impl Mul<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn mul(self, rhs: Dual) -> Dual {
        Dual::new(self * rhs.re, self * rhs.eps)
    }
}
impl Div<f64> for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self::new(self.re / rhs, self.eps / rhs)
    }
}
impl Div<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn div(self, rhs: Dual) -> Dual {
        Dual::constant(self) / rhs
    }
}

// ===========================================================================
// Jet2 (2nd-order directional Taylor arithmetic for Geodesic Acceleration)
// ===========================================================================

/// Second-order truncated Taylor jet $u(t) = \text{val} + d_1 t + \tfrac{1}{2} d_2 t^2 + O(t^3)$.
#[derive(Debug, Clone, Copy)]
pub struct Jet2 {
    /// Primal value $u(0)$.
    pub val: f64,
    /// First directional derivative $u'(0)$.
    pub d1: f64,
    /// Second directional derivative $u''(0)$.
    pub d2: f64,
}

impl Jet2 {
    /// Construct a second-order Taylor jet from `(val, d1, d2)`.
    #[inline]
    pub const fn new(val: f64, d1: f64, d2: f64) -> Self {
        Self { val, d1, d2 }
    }

    /// Construct a constant jet with zero first and second derivatives.
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self {
            val,
            d1: 0.0,
            d2: 0.0,
        }
    }

    /// Construct an independent variable jet with unit first derivative and zero second derivative.
    #[inline]
    pub const fn variable(val: f64) -> Self {
        Self {
            val,
            d1: 1.0,
            d2: 0.0,
        }
    }

    #[inline]
    fn chain(self, g0: f64, g1: f64, g2: f64) -> Self {
        let d1 = if self.d1 == 0.0 { 0.0 } else { g1 * self.d1 };
        let term2 = if self.d2 == 0.0 { 0.0 } else { g1 * self.d2 };
        let d2 = if self.d1 == 0.0 || g2 == 0.0 {
            term2
        } else {
            g2.mul_add(self.d1 * self.d1, term2)
        };
        Self { val: g0, d1, d2 }
    }
}

impl PartialEq for Jet2 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val
    }
}

impl PartialOrd for Jet2 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.val.partial_cmp(&other.val)
    }
}

impl Add for Jet2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.val + rhs.val, self.d1 + rhs.d1, self.d2 + rhs.d2)
    }
}
impl AddAssign for Jet2 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.val += rhs.val;
        self.d1 += rhs.d1;
        self.d2 += rhs.d2;
    }
}
impl Sub for Jet2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.val - rhs.val, self.d1 - rhs.d1, self.d2 - rhs.d2)
    }
}
impl SubAssign for Jet2 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.val -= rhs.val;
        self.d1 -= rhs.d1;
        self.d2 -= rhs.d2;
    }
}
impl Mul for Jet2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.val * rhs.val,
            self.d1.mul_add(rhs.val, self.val * rhs.d1),
            self.d2
                .mul_add(rhs.val, (2.0 * self.d1).mul_add(rhs.d1, self.val * rhs.d2)),
        )
    }
}
impl MulAssign for Jet2 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl Div for Jet2 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q = self.val / rhs.val;
        let q1 = q.mul_add(-rhs.d1, self.d1) / rhs.val;
        let q2 = (2.0 * q1).mul_add(-rhs.d1, q.mul_add(-rhs.d2, self.d2)) / rhs.val;
        Self::new(q, q1, q2)
    }
}
impl DivAssign for Jet2 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}
impl Neg for Jet2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.val, -self.d1, -self.d2)
    }
}

impl Scalar for Jet2 {
    #[inline]
    fn constant(v: f64) -> Self {
        Self::constant(v)
    }
    #[inline]
    fn value(self) -> f64 {
        self.val
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.val.exp();
        self.chain(e, e, e)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        let e = self.val.exp();
        self.chain(self.val.exp_m1(), e, e)
    }
    #[inline]
    fn ln(self) -> Self {
        let inv = 1.0 / self.val;
        self.chain(self.val.ln(), inv, -inv * inv)
    }
    #[inline]
    fn ln_1p(self) -> Self {
        let inv = 1.0 / (1.0 + self.val);
        self.chain(self.val.ln_1p(), inv, -inv * inv)
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        let inv_2s = 0.5 / s;
        self.chain(s, inv_2s, -0.5 * inv_2s / self.val)
    }
    #[inline]
    fn sin(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain(s, c, -s)
    }
    #[inline]
    fn cos(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain(c, -s, -c)
    }
    #[inline]
    fn tan(self) -> Self {
        let t = self.val.tan();
        let sec2 = t.mul_add(t, 1.0);
        self.chain(t, sec2, 2.0 * t * sec2)
    }
    #[inline]
    fn sinh(self) -> Self {
        let s = self.val.sinh();
        let c = self.val.cosh();
        self.chain(s, c, s)
    }
    #[inline]
    fn cosh(self) -> Self {
        let c = self.val.cosh();
        let s = self.val.sinh();
        self.chain(c, s, c)
    }
    #[inline]
    fn tanh(self) -> Self {
        let t = self.val.tanh();
        let sech2 = (-t).mul_add(t, 1.0);
        self.chain(t, sech2, -2.0 * t * sech2)
    }
    #[inline]
    fn asin(self) -> Self {
        let g1 = 1.0 / (-self.val).mul_add(self.val, 1.0).sqrt();
        let g2 = self.val * g1 * g1 * g1;
        self.chain(self.val.asin(), g1, g2)
    }
    #[inline]
    fn acos(self) -> Self {
        let g1 = -1.0 / (-self.val).mul_add(self.val, 1.0).sqrt();
        let g2 = self.val * g1 * g1 * g1;
        self.chain(self.val.acos(), g1, g2)
    }
    #[inline]
    fn atan(self) -> Self {
        let g1 = 1.0 / self.val.mul_add(self.val, 1.0);
        let g2 = -2.0 * (self.val * g1) * g1;
        self.chain(self.val.atan(), g1, g2)
    }
    #[inline]
    fn abs(self) -> Self {
        if self.val.is_nan() {
            return Self::new(self.val.abs(), f64::NAN, f64::NAN);
        }
        let sign = if self.val < 0.0 {
            -1.0
        } else if self.val > 0.0 {
            1.0
        } else {
            0.0
        };
        self.chain(self.val.abs(), sign, 0.0)
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::constant(1.0);
        }
        let nf = f64::from(n);
        if n <= i32::MIN + 1 {
            let val = self.val.powi(n);
            let p_m1 = val / self.val;
            let p_m2 = p_m1 / self.val;
            return self.chain(val, nf * p_m1, nf * (nf - 1.0) * p_m2);
        }
        let g1 = nf * self.val.powi(n - 1);
        let g2 = if n == 1 {
            0.0
        } else {
            nf * f64::from(n - 1) * self.val.powi(n - 2)
        };
        self.chain(self.val.powi(n), g1, g2)
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            if self.val.is_nan() {
                let val = self.val.powf(p);
                return if val.is_nan() {
                    self.chain(val, f64::NAN, f64::NAN)
                } else {
                    Self::constant(val)
                };
            }
            return Self::constant(1.0);
        }
        let g1 = p * self.val.powf(p - 1.0);
        let g2 = if p == 1.0 {
            0.0
        } else {
            p * (p - 1.0) * self.val.powf(p - 2.0)
        };
        self.chain(self.val.powf(p), g1, g2)
    }
    #[inline]
    fn pow(self, exp: Self) -> Self {
        if exp.d1 == 0.0 && exp.d2 == 0.0 {
            return self.powf(exp.val);
        }
        let val = self.val.powf(exp.val);
        if !self.val.is_finite() || !exp.val.is_finite() || self.val < 0.0 {
            return Self::new(val, f64::NAN, f64::NAN);
        }
        if self.val == 0.0 {
            if exp.val > 0.0 {
                if (self.d1 == 0.0 && self.d2 == 0.0) || exp.val > 2.0 {
                    return Self::new(val, 0.0, 0.0);
                }
                if exp.val > 1.0 {
                    return Self::new(val, 0.0, f64::NAN);
                }
                if exp.val == 1.0 {
                    return Self::new(val, self.d1, f64::NAN);
                }
            }
            return Self::new(val, f64::NAN, f64::NAN);
        }
        let w = exp * self.ln();
        w.chain(val, val, val)
    }
    #[inline]
    fn erf(self) -> Self {
        let g1 = special::erf_deriv(self.val);
        let g2 = -2.0 * (self.val * g1);
        self.chain(special::erf(self.val), g1, g2)
    }
    #[inline]
    fn erfc(self) -> Self {
        let g1 = -special::erf_deriv(self.val);
        let g2 = -2.0 * (self.val * g1);
        self.chain(special::erfc(self.val), g1, g2)
    }
    #[inline]
    fn erfcx(self) -> Self {
        let g0 = special::erfcx(self.val);
        let g1 = special::erfcx_deriv(self.val);
        let g2 = special::erfcx_deriv2(self.val);
        self.chain(g0, g1, g2)
    }
    #[inline]
    fn cbrt(self) -> Self {
        let c = self.val.cbrt();
        let g1 = 1.0 / (3.0 * c * c);
        let g2 = -2.0 / (9.0 * c * c * self.val);
        self.chain(c, g1, g2)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        let h = self.val.hypot(other.val);
        if h == 0.0 {
            return Self::constant(0.0);
        }
        let d1 = self.val.mul_add(self.d1, other.val * other.d1) / h;
        let num2 = self.d1.mul_add(
            self.d1,
            other.d1.mul_add(
                other.d1,
                d1.mul_add(-d1, self.val.mul_add(self.d2, other.val * other.d2)),
            ),
        );
        Self::new(h, d1, num2 / h)
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        let val = self.val.atan2(x.val);
        let scale = self.val.abs().max(x.val.abs());
        if scale == 0.0 {
            return Self::new(val, 0.0, 0.0);
        }
        if !scale.is_finite() {
            return Self::new(val, f64::NAN, f64::NAN);
        }
        let ys = self.val / scale;
        let xs = x.val / scale;
        let yd1 = self.d1 / scale;
        let xd1 = x.d1 / scale;
        let yd2 = self.d2 / scale;
        let xd2 = x.d2 / scale;
        let r2 = ys.mul_add(ys, xs * xs);
        let u = xs.mul_add(yd1, -(ys * xd1));
        let u1 = xs.mul_add(yd2, -(ys * xd2));
        let r2_1 = 2.0 * ys.mul_add(yd1, xs * xd1);
        let d1 = u / r2;
        let d2 = u1.mul_add(r2, -(u * r2_1)) / (r2 * r2);
        Self::new(val, d1, d2)
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        if other.val.is_nan() {
            self
        } else if self.val.is_nan() {
            other
        } else if self.val < other.val
            || (self.val == other.val && self.val.to_bits() == self.val.min(other.val).to_bits())
        {
            self
        } else {
            other
        }
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        if other.val.is_nan() {
            self
        } else if self.val.is_nan() {
            other
        } else if self.val > other.val
            || (self.val == other.val && self.val.to_bits() == self.val.max(other.val).to_bits())
        {
            self
        } else {
            other
        }
    }
    #[inline]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        if self.val.is_nan() || lo.val.is_nan() || hi.val.is_nan() || lo.val > hi.val {
            Self::constant(f64::NAN)
        } else if self.val < lo.val {
            lo
        } else if self.val > hi.val {
            hi
        } else {
            self
        }
    }
    #[inline]
    fn recip(self) -> Self {
        let inv = self.val.recip();
        let inv2 = inv * inv;
        self.chain(inv, -inv2, 2.0 * inv2 * inv)
    }
    #[inline]
    fn exp2(self) -> Self {
        let v = self.val.exp2();
        let ln2 = std::f64::consts::LN_2;
        self.chain(v, v * ln2, v * ln2 * ln2)
    }
    #[inline]
    fn log2(self) -> Self {
        let inv = 1.0 / (self.val * std::f64::consts::LN_2);
        self.chain(self.val.log2(), inv, -inv / self.val)
    }
    #[inline]
    fn log10(self) -> Self {
        let inv = 1.0 / (self.val * std::f64::consts::LN_10);
        self.chain(self.val.log10(), inv, -inv / self.val)
    }
    #[inline]
    fn asinh(self) -> Self {
        let r = self.val.hypot(1.0);
        let inv_r = 1.0 / r;
        let g2 = -(self.val * inv_r) * (inv_r * inv_r);
        self.chain(self.val.asinh(), inv_r, g2)
    }
    #[inline]
    fn acosh(self) -> Self {
        let r = acosh_denom(self.val);
        let inv_r = 1.0 / r;
        let g2 = -(self.val * inv_r) * (inv_r * inv_r);
        self.chain(self.val.acosh(), inv_r, g2)
    }
    #[inline]
    fn atanh(self) -> Self {
        let d = self.val.mul_add(-self.val, 1.0);
        self.chain(self.val.atanh(), 1.0 / d, (2.0 * self.val) / (d * d))
    }
    #[inline]
    fn ln_gamma(self) -> Self {
        if !self.val.is_finite() || self.val <= 0.0 {
            Self::constant(f64::NAN)
        } else {
            self.chain(
                statrs::function::gamma::ln_gamma(self.val),
                statrs::function::gamma::digamma(self.val),
                trigamma_f64(self.val),
            )
        }
    }
    #[inline]
    fn digamma(self) -> Self {
        if !self.val.is_finite() || self.val <= 0.0 {
            Self::constant(f64::NAN)
        } else {
            self.chain(
                statrs::function::gamma::digamma(self.val),
                trigamma_f64(self.val),
                tetragamma_f64(self.val),
            )
        }
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self::new(
            self.val.mul_add(a.val, b.val),
            self.d1.mul_add(a.val, self.val.mul_add(a.d1, b.d1)),
            self.d2.mul_add(
                a.val,
                (2.0 * self.d1).mul_add(a.d1, self.val.mul_add(a.d2, b.d2)),
            ),
        )
    }
}

impl Add<f64> for Jet2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self::new(self.val + rhs, self.d1, self.d2)
    }
}
impl Add<Jet2> for f64 {
    type Output = Jet2;
    #[inline]
    fn add(self, rhs: Jet2) -> Jet2 {
        Jet2::new(self + rhs.val, rhs.d1, rhs.d2)
    }
}
impl Sub<f64> for Jet2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self::new(self.val - rhs, self.d1, self.d2)
    }
}
impl Sub<Jet2> for f64 {
    type Output = Jet2;
    #[inline]
    fn sub(self, rhs: Jet2) -> Jet2 {
        Jet2::new(self - rhs.val, -rhs.d1, -rhs.d2)
    }
}
impl Mul<f64> for Jet2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.val * rhs, self.d1 * rhs, self.d2 * rhs)
    }
}
impl Mul<Jet2> for f64 {
    type Output = Jet2;
    #[inline]
    fn mul(self, rhs: Jet2) -> Jet2 {
        Jet2::new(self * rhs.val, self * rhs.d1, self * rhs.d2)
    }
}
impl Div<f64> for Jet2 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self::new(self.val / rhs, self.d1 / rhs, self.d2 / rhs)
    }
}
impl Div<Jet2> for f64 {
    type Output = Jet2;
    #[inline]
    fn div(self, rhs: Jet2) -> Jet2 {
        Jet2::constant(self) / rhs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_and_jet2_match_central_differences() {
        let x0 = 1.35_f64;
        let h = 1e-5;
        let f = |x: f64| (x * x).exp() * special::erfcx(x) / (1.0 + x.ln());
        let f_dual = |x: Dual| (x * x).exp() * x.erfcx() / (Dual::constant(1.0) + x.ln());
        let f_jet = |x: Jet2| (x * x).exp() * x.erfcx() / (Jet2::constant(1.0) + x.ln());

        let d = f_dual(Dual::variable(x0));
        let j = f_jet(Jet2::new(x0, 1.0, 0.0));

        let fd1 = (f(x0 + h) - f(x0 - h)) / (2.0 * h);
        // Central diff of exact 1st derivative avoids f64 h^2 cancellation
        let fd2 = (f_dual(Dual::variable(x0 + h)).eps - f_dual(Dual::variable(x0 - h)).eps)
            / (2.0 * h);

        assert!((d.re - f(x0)).abs() < 1e-14);
        assert!((d.eps - fd1).abs() / fd1.abs() < 1e-8);
        assert!((j.val - f(x0)).abs() < 1e-14);
        assert!((j.d1 - d.eps).abs() < 1e-14);
        assert!((j.d2 - fd2).abs() / fd2.abs() < 1e-8);

        // Zero-derivative constant at singular point (0.0 * inf must be 0.0, not NaN!)
        let d_zero = (Dual::variable(3.0) * Dual::constant(0.0)).sqrt();
        assert_eq!(d_zero.re, 0.0);
        assert_eq!(d_zero.eps, 0.0);
        let j_zero = (Jet2::new(3.0, 1.0, 0.0) * Jet2::constant(0.0)).sqrt();
        assert_eq!(j_zero.val, 0.0);
        assert_eq!(j_zero.d1, 0.0);
        assert_eq!(j_zero.d2, 0.0);

        // Jet2::powf(1.0) at val == 0.0 must not produce 0.0 * inf = NaN
        let j_pow1 = Jet2::new(0.0, 2.0, 3.0).powf(1.0);
        assert_eq!(j_pow1.val, 0.0);
        assert_eq!(j_pow1.d1, 2.0);
        assert_eq!(j_pow1.d2, 3.0);

        // Primal-only PartialOrd / PartialEq consistency on Dual and Jet2
        let d_a = Dual::new(1.0, 0.0);
        let d_b = Dual::new(1.0, 1.0);
        assert_eq!(d_a, d_b);
        assert_eq!(d_a.partial_cmp(&d_b), Some(std::cmp::Ordering::Equal));
        assert!(Dual::new(0.5, 10.0) < d_a);
        let j_a = Jet2::new(1.0, 2.0, 0.0);
        let j_b = Jet2::new(1.0, 2.0, 1.0);
        assert_eq!(j_a, j_b);
        assert_eq!(j_a.partial_cmp(&j_b), Some(std::cmp::Ordering::Equal));
        assert!(Jet2::new(0.5, 10.0, 10.0) < j_a);
    }

    #[test]
    fn extended_scalar_primitives_match_central_differences() {
        let x0 = 0.42_f64;
        let h = 1e-5;
        fn eval_all<S: Scalar>(x: S) -> S {
            x.tan()
                + x.tanh()
                + x.sinh()
                + x.cosh()
                + S::constant(2.0) * x.asin()
                - S::constant(0.7) * x.acos()
                + x.atan()
                + x.ln_1p()
                + x.exp_m1()
                + (x + S::constant(1.5)).pow(x + S::constant(0.7))
        }
        let d = eval_all(Dual::variable(x0));
        let j = eval_all(Jet2::new(x0, 1.0, 0.0));
        let fd1 = (eval_all(x0 + h) - eval_all(x0 - h)) / (2.0 * h);
        let fd2 =
            (eval_all(Dual::variable(x0 + h)).eps - eval_all(Dual::variable(x0 - h)).eps) / (2.0 * h);

        assert!((d.re - eval_all(x0)).abs() < 1e-13);
        assert!((d.eps - fd1).abs() / fd1.abs() < 1e-8);
        assert!((j.val - eval_all(x0)).abs() < 1e-13);
        assert!((j.d1 - d.eps).abs() < 1e-13);
        assert!((j.d2 - fd2).abs() / fd2.abs() < 1e-8);
    }

    #[test]
    fn scalar_primal_and_edge_parity_across_f64_dual_and_jet2() {
        // 1. Signed-zero parity in min / max (ensures downstream 1/x and atan2 signs match f64)
        for (a, b) in [(0.0_f64, -0.0_f64), (-0.0, 0.0), (0.0, 0.0), (-0.0, -0.0)] {
            let min_f = Scalar::min(a, b);
            let min_d = Dual::variable(a).min(Dual::new(b, -2.0));
            let min_j = Jet2::variable(a).min(Jet2::new(b, -2.0, 3.0));
            assert_eq!(min_f.to_bits(), min_d.re.to_bits());
            assert_eq!(min_f.to_bits(), min_j.val.to_bits());

            let max_f = Scalar::max(a, b);
            let max_d = Dual::variable(a).max(Dual::new(b, -2.0));
            let max_j = Jet2::variable(a).max(Jet2::new(b, -2.0, 3.0));
            assert_eq!(max_f.to_bits(), max_d.re.to_bits());
            assert_eq!(max_f.to_bits(), max_j.val.to_bits());
        }

        // 2. Variable-exponent pow primal parity (0^0, negative base with integer power, 1^inf)
        //    and Dual/Jet2 d1 parity at 0^p (p == 1.0 and 1.0 < p <= 2.0)
        for (base, exp) in [
            (0.0_f64, 0.0_f64),
            (-2.0, 2.0),
            (1.0, f64::INFINITY),
            (f64::INFINITY, 0.0),
        ] {
            let pf = Scalar::pow(base, exp);
            let pd = Dual::variable(base).pow(Dual::new(exp, 1.0));
            let pj = Jet2::variable(base).pow(Jet2::new(exp, 1.0, 0.0));
            assert_eq!(pf.to_bits(), pd.re.to_bits());
            assert_eq!(pf.to_bits(), pj.val.to_bits());
        }

        let d_p15 = Dual::new(0.0, 2.5).pow(Dual::new(1.5, 1.0));
        let j_p15 = Jet2::new(0.0, 2.5, 0.0).pow(Jet2::new(1.5, 1.0, 0.0));
        assert_eq!(d_p15.re, 0.0);
        assert_eq!(j_p15.val, 0.0);
        assert_eq!(d_p15.eps, 0.0);
        assert_eq!(j_p15.d1, 0.0);

        let d_p1 = Dual::new(0.0, 2.5).pow(Dual::new(1.0, 1.0));
        let j_p1 = Jet2::new(0.0, 2.5, 0.0).pow(Jet2::new(1.0, 1.0, 0.0));
        assert_eq!(d_p1.re, 0.0);
        assert_eq!(j_p1.val, 0.0);
        assert_eq!(d_p1.eps, 2.5);
        assert_eq!(j_p1.d1, 2.5);

        // 3. Fused mul_add overflow-free primal parity across f64, Dual, and Jet2
        let (x, a, b) = (1.0e308_f64, 2.0_f64, -1.0e308_f64);
        let fma_f = Scalar::mul_add(x, a, b);
        let fma_d = Dual::variable(x).mul_add(Dual::new(a, 0.5), Dual::new(b, -1.0));
        let fma_j = Jet2::variable(x).mul_add(Jet2::new(a, 0.5, 0.2), Jet2::new(b, -1.0, 0.3));
        assert!(fma_f.is_finite());
        assert_eq!(fma_f.to_bits(), fma_d.re.to_bits());
        assert_eq!(fma_f.to_bits(), fma_j.val.to_bits());
    }

    #[test]
    fn signaling_nan_pow_zero_and_abs_primal_parity() {
        let snan = f64::from_bits(0x7ff0_0000_0000_0001);
        let neg_snan = f64::from_bits(0xfff0_0000_0000_0001);
        let qnan = f64::NAN;

        for base in [snan, neg_snan, qnan] {
            for exp in [0.0_f64, -0.0_f64] {
                let pf = Scalar::powf(base, exp);
                let pd = Dual::constant(base).powf(exp);
                let pj = Jet2::constant(base).powf(exp);
                assert_eq!(pf.is_nan(), pd.re.is_nan());
                assert_eq!(pf.is_nan(), pj.val.is_nan());
                if !pf.is_nan() {
                    assert_eq!(pf.to_bits(), pd.re.to_bits());
                    assert_eq!(pf.to_bits(), pj.val.to_bits());
                }

                // Variable-exponent pow with zero-derivative exponent (delegates to powf)
                let p_var_f = Scalar::pow(base, exp);
                let p_var_d = Dual::constant(base).pow(Dual::constant(exp));
                let p_var_j = Jet2::constant(base).pow(Jet2::constant(exp));
                assert_eq!(p_var_f.is_nan(), p_var_d.re.is_nan());
                assert_eq!(p_var_f.is_nan(), p_var_j.val.is_nan());

                // abs() must preserve signaling vs quiet NaN parity into downstream powf(0.0)
                let af = Scalar::abs(base).powf(exp);
                let ad = Dual::variable(base).abs().powf(exp);
                let aj = Jet2::variable(base).abs().powf(exp);
                assert_eq!(af.is_nan(), ad.re.is_nan());
                assert_eq!(af.is_nan(), aj.val.is_nan());
            }
        }
    }
}
