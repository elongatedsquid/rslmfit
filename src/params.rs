//! Named parameter registry, dual typed/string parameter keys, linear and
//! `Dual`-autodiff nonlinear parameter ties, and smooth bound bijections.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::autodiff::{Dual, Jet2};
use crate::error::{FitError, Result};

// ===========================================================================
// ParamKey: dual typed handles + &str addressing
// ===========================================================================

/// Trait implemented by both typed parameter handles ([`ParamId`], [`DerivedId`])
/// and string keys (`&str`, `String`), allowing ergonomic type-safe access
/// alongside dynamic runtime loops and serialization.
pub trait ParamKey {
    /// Return the canonical parameter name string (including any component prefix).
    fn as_param_name(&self) -> &str;
}

impl ParamKey for str {
    #[inline]
    fn as_param_name(&self) -> &str {
        self
    }
}

impl ParamKey for &str {
    #[inline]
    fn as_param_name(&self) -> &str {
        self
    }
}

impl ParamKey for String {
    #[inline]
    fn as_param_name(&self) -> &str {
        self.as_str()
    }
}

impl ParamKey for &String {
    #[inline]
    fn as_param_name(&self) -> &str {
        self.as_str()
    }
}

/// Typed handle to a model parameter (e.g. returned by `p1.sigma()`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ParamId(String);

impl ParamId {
    /// Wrap a full prefixed parameter name into a typed [`ParamId`].
    #[inline]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Borrow the underlying parameter name string.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl ParamKey for ParamId {
    #[inline]
    fn as_param_name(&self) -> &str {
        &self.0
    }
}

impl ParamKey for &ParamId {
    #[inline]
    fn as_param_name(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for ParamId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Typed handle to a derived component quantity (e.g. `p1.fwhm()`, `p1.area()`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DerivedId(String);

impl DerivedId {
    /// Wrap a full prefixed derived-quantity name into a typed [`DerivedId`].
    #[inline]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Borrow the underlying derived-quantity name string.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl ParamKey for DerivedId {
    #[inline]
    fn as_param_name(&self) -> &str {
        &self.0
    }
}

impl ParamKey for &DerivedId {
    #[inline]
    fn as_param_name(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for DerivedId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

// ===========================================================================
// Ties (Linear + Dual/Jet2 Nonlinear)
// ===========================================================================

/// Generic scalar kernel for nonlinear parameter ties.
///
/// Implementing this trait (or using the [`crate::tie_expr!`] macro) automatically
/// provides `f64`, [`Dual`] (exact first-order chain rule), and [`Jet2`]
/// (exact directional second derivatives for geodesic acceleration).
pub trait ScalarTieKernel: std::fmt::Debug + Send + Sync + 'static {
    /// Evaluate the tie expression from primal `f64` input parameter values.
    fn eval_f64(&self, inputs: &[f64]) -> f64;
    /// Evaluate the tie expression and directional derivative from [`Dual`] input values.
    fn eval_dual(&self, inputs: &[Dual]) -> Dual;
    /// Evaluate the tie expression and 1st/2nd directional derivatives from [`Jet2`] input values.
    fn eval_jet2(&self, inputs: &[Jet2]) -> Jet2;
}

/// Wrapper for a nonlinear parameter tie expression with named input dependencies.
#[derive(Debug, Clone)]
pub struct NonlinearTie {
    /// Names of the input parameters passed to `kernel` in positional order.
    pub inputs: Vec<String>,
    /// Differentiable scalar kernel evaluating the tied parameter value.
    pub kernel: Arc<dyn ScalarTieKernel>,
}

/// Constraint tying one parameter's value to one or more other parameters.
#[derive(Debug, Clone)]
pub enum Tie {
    /// Direct equality: `param = target`.
    Alias(String),
    /// Proportional scaling: `param = factor * target` (e.g. fixed branching ratio).
    Scale {
        /// Target parameter name.
        target: String,
        /// Multiplicative scale factor.
        factor: f64,
    },
    /// Affine relation: `param = scale * target + offset` (e.g. escape peak `mu - 511.0`).
    Affine {
        /// Target parameter name.
        target: String,
        /// Multiplicative slope.
        scale: f64,
        /// Additive offset.
        offset: f64,
    },
    /// General linear combination: `param = sum(coeff_i * target_i) + offset`.
    LinearComb {
        /// List of `(target_name, coefficient)` terms summed together.
        terms: Vec<(String, f64)>,
        /// Constant additive offset.
        offset: f64,
    },
    /// Arbitrary nonlinear differentiable tie evaluated over `f64`, `Dual`, and `Jet2`.
    Expr(NonlinearTie),
}

#[cfg(feature = "serde")]
#[derive(Serialize, Deserialize)]
enum SerializableTie {
    Alias(String),
    Scale { target: String, factor: f64 },
    Affine {
        target: String,
        scale: f64,
        offset: f64,
    },
    LinearComb {
        terms: Vec<(String, f64)>,
        offset: f64,
    },
}

#[cfg(feature = "serde")]
impl Serialize for Tie {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let repr = match self {
            Self::Alias(t) => SerializableTie::Alias(t.clone()),
            Self::Scale { target, factor } => SerializableTie::Scale {
                target: target.clone(),
                factor: *factor,
            },
            Self::Affine {
                target,
                scale,
                offset,
            } => SerializableTie::Affine {
                target: target.clone(),
                scale: *scale,
                offset: *offset,
            },
            Self::LinearComb { terms, offset } => SerializableTie::LinearComb {
                terms: terms.clone(),
                offset: *offset,
            },
            Self::Expr(_) => {
                return Err(serde::ser::Error::custom(
                    "Tie::Expr nonlinear closures cannot be serialized",
                ));
            }
        };
        repr.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for Tie {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let repr = SerializableTie::deserialize(deserializer)?;
        Ok(match repr {
            SerializableTie::Alias(t) => Self::Alias(t),
            SerializableTie::Scale { target, factor } => Self::Scale { target, factor },
            SerializableTie::Affine {
                target,
                scale,
                offset,
            } => Self::Affine {
                target,
                scale,
                offset,
            },
            SerializableTie::LinearComb { terms, offset } => Self::LinearComb { terms, offset },
        })
    }
}

impl Tie {
    /// Construct an equality tie `param = target`.
    pub fn alias(target: impl ParamKey) -> Self {
        Self::Alias(target.as_param_name().to_owned())
    }

    /// Construct a proportional tie `param = factor * target`.
    pub fn scale(target: impl ParamKey, factor: f64) -> Self {
        Self::Scale {
            target: target.as_param_name().to_owned(),
            factor,
        }
    }

    /// Construct an affine tie `param = scale * target + offset`.
    pub fn affine(target: impl ParamKey, scale: f64, offset: f64) -> Self {
        Self::Affine {
            target: target.as_param_name().to_owned(),
            scale,
            offset,
        }
    }

    /// Construct a general linear combination tie `param = sum(c_i * target_i) + offset`.
    pub fn linear_comb<K: ParamKey>(
        terms: impl IntoIterator<Item = (K, f64)>,
        offset: f64,
    ) -> Self {
        Self::LinearComb {
            terms: terms
                .into_iter()
                .map(|(k, c)| (k.as_param_name().to_owned(), c))
                .collect(),
            offset,
        }
    }

    /// Construct an arbitrary differentiable nonlinear tie backed by a [`ScalarTieKernel`].
    pub fn expr<K: ParamKey>(
        inputs: impl IntoIterator<Item = K>,
        kernel: impl ScalarTieKernel,
    ) -> Self {
        Self::Expr(NonlinearTie {
            inputs: inputs
                .into_iter()
                .map(|k| k.as_param_name().to_owned())
                .collect(),
            kernel: Arc::new(kernel),
        })
    }

    /// Names of all parameters this tie directly depends on.
    pub fn dependencies(&self) -> Vec<&str> {
        match self {
            Self::Alias(t) | Self::Scale { target: t, .. } | Self::Affine { target: t, .. } => {
                vec![t.as_str()]
            }
            Self::LinearComb { terms, .. } => terms.iter().map(|(t, _)| t.as_str()).collect(),
            Self::Expr(expr) => expr.inputs.iter().map(String::as_str).collect(),
        }
    }
}

/// Helper macro to construct a nonlinear [`Tie::Expr`] from an inline expression
/// generic over [`Scalar`](crate::autodiff::Scalar).
///
/// Supports slice syntax (`tie_expr!([a, b], |v| ...)`), named-argument syntax
/// (`tie_expr!([a, b] => |x, y| ...)`), and runtime-captured scalar constants
/// (`tie_expr!([a, b], capture [k = scale] => |x, y| k * x + y)`).
///
/// # Example
/// ```
/// use rslmfit::models::Gaussian;
/// use rslmfit::{Model, Parameter, tie_expr};
///
/// let p1 = Gaussian::new("p1_");
/// let model = Model::leaf(p1.clone());
/// let mut params = model.make_params().unwrap();
/// params.insert(Parameter::new("res_k", 0.1)).unwrap();
/// params.set(p1.center(), 661.7).unwrap();
/// let tie = tie_expr!([p1.center(), "res_k"], |v| v[1] * v[0].sqrt());
/// params.tie(p1.sigma(), tie).unwrap();
/// ```
#[macro_export]
macro_rules! tie_expr {
    ([$($dep:expr),+ $(,)?], |$v:ident| $body:expr) => {{
        #[derive(Debug)]
        struct InlineTieKernel;
        impl $crate::params::ScalarTieKernel for InlineTieKernel {
            fn eval_f64(&self, $v: &[f64]) -> f64 {
                #[allow(dead_code)]
                type S = f64;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $body
            }
            fn eval_dual(&self, $v: &[$crate::autodiff::Dual]) -> $crate::autodiff::Dual {
                #[allow(dead_code)]
                type S = $crate::autodiff::Dual;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $body
            }
            fn eval_jet2(&self, $v: &[$crate::autodiff::Jet2]) -> $crate::autodiff::Jet2 {
                #[allow(dead_code)]
                type S = $crate::autodiff::Jet2;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $body
            }
        }
        let deps: Vec<String> = vec![$($crate::params::ParamKey::as_param_name(&$dep).to_owned()),+];
        $crate::params::Tie::expr(deps, InlineTieKernel)
    }};
    ([$($dep:expr),+ $(,)?] => |$($arg:ident),+ $(,)?| $body:expr) => {{
        #[derive(Debug)]
        struct InlineTieKernel;
        impl $crate::params::ScalarTieKernel for InlineTieKernel {
            fn eval_f64(&self, __args: &[f64]) -> f64 {
                #[allow(dead_code)]
                type S = f64;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
            fn eval_dual(&self, __args: &[$crate::autodiff::Dual]) -> $crate::autodiff::Dual {
                #[allow(dead_code)]
                type S = $crate::autodiff::Dual;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
            fn eval_jet2(&self, __args: &[$crate::autodiff::Jet2]) -> $crate::autodiff::Jet2 {
                #[allow(dead_code)]
                type S = $crate::autodiff::Jet2;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
        }
        let deps: Vec<String> = vec![$($crate::params::ParamKey::as_param_name(&$dep).to_owned()),+];
        $crate::params::Tie::expr(deps, InlineTieKernel)
    }};
    ([$($dep:expr),+ $(,)?], capture [$($cap:ident = $cap_expr:expr),+ $(,)?] => |$($arg:ident),+ $(,)?| $body:expr) => {{
        #[derive(Debug)]
        struct InlineTieKernel {
            $($cap: f64,)+
        }
        impl $crate::params::ScalarTieKernel for InlineTieKernel {
            fn eval_f64(&self, __args: &[f64]) -> f64 {
                #[allow(dead_code)]
                type S = f64;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $(let $cap = self.$cap;)+
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
            fn eval_dual(&self, __args: &[$crate::autodiff::Dual]) -> $crate::autodiff::Dual {
                #[allow(dead_code)]
                type S = $crate::autodiff::Dual;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $(let $cap = $crate::autodiff::Dual::constant(self.$cap);)+
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
            fn eval_jet2(&self, __args: &[$crate::autodiff::Jet2]) -> $crate::autodiff::Jet2 {
                #[allow(dead_code)]
                type S = $crate::autodiff::Jet2;
                #[allow(unused_imports)]
                use $crate::autodiff::Scalar as _;
                $(let $cap = $crate::autodiff::Jet2::constant(self.$cap);)+
                let mut __idx = 0_usize;
                $(
                    let $arg = __args[__idx];
                    #[allow(unused_assignments)]
                    { __idx += 1; }
                )+
                $body
            }
        }
        let deps: Vec<String> = vec![$($crate::params::ParamKey::as_param_name(&$dep).to_owned()),+];
        $crate::params::Tie::expr(deps, InlineTieKernel { $($cap: { #[allow(trivial_numeric_casts)] { ($cap_expr) as f64 } },)+ })
    }};
}

// ===========================================================================
// Parameter & Parameters
// ===========================================================================

#[cfg(feature = "serde")]
mod serde_lower_bound {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> std::result::Result<S::Ok, S::Error> {
        let opt = if v.is_finite() { Some(*v) } else { None };
        opt.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<f64, D::Error> {
        let opt = Option::<f64>::deserialize(d)?;
        Ok(opt.unwrap_or(f64::NEG_INFINITY))
    }
}

#[cfg(feature = "serde")]
mod serde_upper_bound {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> std::result::Result<S::Ok, S::Error> {
        let opt = if v.is_finite() { Some(*v) } else { None };
        opt.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<f64, D::Error> {
        let opt = Option::<f64>::deserialize(d)?;
        Ok(opt.unwrap_or(f64::INFINITY))
    }
}

/// Single named parameter configuration.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Parameter {
    /// Full parameter name (including any component prefix).
    pub name: String,
    /// Current (or initial) physical parameter value.
    pub value: f64,
    /// Lower box bound (`f64::NEG_INFINITY` if unbounded below).
    #[cfg_attr(feature = "serde", serde(with = "serde_lower_bound"))]
    pub min: f64,
    /// Upper box bound (`f64::INFINITY` if unbounded above).
    #[cfg_attr(feature = "serde", serde(with = "serde_upper_bound"))]
    pub max: f64,
    /// Whether this parameter is free to vary during optimization (`false` if fixed or tied).
    pub vary: bool,
    /// Optional algebraic [`Tie`] constraining this parameter to other parameters.
    pub tie: Option<Tie>,
}

impl Parameter {
    /// Create an unbounded, varying parameter with the given `name` and initial `value`.
    pub fn new(name: impl Into<String>, value: f64) -> Self {
        Self {
            name: name.into(),
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: true,
            tie: None,
        }
    }

    /// Set lower and upper bounds, clamping `value` inside `[min, max]`.
    pub fn bounds(&mut self, min: f64, max: f64) -> Result<&mut Self> {
        validate_raw_bounds(&self.name, min, max)?;
        self.min = min;
        self.max = max;
        if self.value < min {
            self.value = min;
        }
        if self.value > max {
            self.value = max;
        }
        Ok(self)
    }

    /// Set the lower bound `min` (leaving `max` unchanged), clamping `value` if needed.
    pub fn min(&mut self, min: f64) -> Result<&mut Self> {
        self.bounds(min, self.max)
    }

    /// Set the upper bound `max` (leaving `min` unchanged), clamping `value` if needed.
    pub fn max(&mut self, max: f64) -> Result<&mut Self> {
        self.bounds(self.min, max)
    }

    /// Set whether this parameter varies (`true`, clearing any tie) or is held fixed (`false`).
    pub fn vary(&mut self, vary: bool) -> &mut Self {
        self.vary = vary;
        if vary {
            self.tie = None;
        }
        self
    }

    /// Clear any algebraic [`Tie`] on this parameter and restore `vary = true`.
    pub fn untie(&mut self) -> &mut Self {
        self.tie = None;
        self.vary = true;
        self
    }

    /// Mark this parameter as fixed (`vary = false`).
    pub const fn fixed(&mut self) -> &mut Self {
        self.vary = false;
        self
    }
}

/// Ordered collection of named [`Parameter`] entries.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Parameters {
    entries: BTreeMap<String, Parameter>,
}

impl Parameters {
    /// Create an empty parameter registry.
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Insert a new [`Parameter`], returning [`FitError::DuplicateParameter`] if the name already exists.
    pub fn insert(&mut self, param: Parameter) -> Result<()> {
        if self.entries.contains_key(&param.name) {
            return Err(FitError::DuplicateParameter(param.name));
        }
        self.entries.insert(param.name.clone(), param);
        Ok(())
    }

    /// Insert or overwrite a [`Parameter`] by name.
    pub fn upsert(&mut self, param: Parameter) {
        self.entries.insert(param.name.clone(), param);
    }

    /// Return the total number of registered parameters.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no parameters are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up a [`Parameter`] immutably by typed [`ParamId`] or string key.
    pub fn get(&self, key: impl ParamKey) -> Option<&Parameter> {
        self.entries.get(key.as_param_name())
    }

    /// Look up a [`Parameter`] mutably, returning [`FitError::UnknownParameter`] if absent.
    pub fn get_mut(&mut self, key: impl ParamKey) -> Result<&mut Parameter> {
        let name = key.as_param_name();
        self.entries
            .get_mut(name)
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    }

    /// Read the current value of parameter `key`.
    pub fn value(&self, key: impl ParamKey) -> Result<f64> {
        let name = key.as_param_name();
        self.entries
            .get(name)
            .map(|p| p.value)
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    }

    /// Set the value of parameter `key` and return a mutable handle for fluent chaining (e.g. `.bounds(...)`).
    pub fn set(&mut self, key: impl ParamKey, value: f64) -> Result<&mut Parameter> {
        if !value.is_finite() {
            return Err(FitError::NonFiniteInput("parameter value"));
        }
        let p = self.get_mut(key)?;
        p.value = value;
        Ok(p)
    }

    /// Fix parameter `key` at `value` (`vary = false`, clearing any tie).
    pub fn fix(&mut self, key: impl ParamKey, value: f64) -> Result<&mut Parameter> {
        let p = self.set(key, value)?;
        p.vary = false;
        p.tie = None;
        Ok(p)
    }

    /// Constrain parameter `key` via an algebraic [`Tie`] (`vary = false`).
    pub fn tie(&mut self, key: impl ParamKey, tie: Tie) -> Result<&mut Parameter> {
        let p = self.get_mut(key)?;
        p.tie = Some(tie);
        p.vary = false;
        Ok(p)
    }

    /// Remove any [`Tie`] on parameter `key` and restore `vary = true`.
    pub fn untie(&mut self, key: impl ParamKey) -> Result<&mut Parameter> {
        let p = self.get_mut(key)?;
        p.tie = None;
        p.vary = true;
        Ok(p)
    }

    /// Iterate over all `(name, &Parameter)` pairs in deterministic lexicographical order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Parameter)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Return all registered parameter names in deterministic lexicographical order.
    pub fn names(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }
}

// ===========================================================================
// Smooth Bound Bijections
// ===========================================================================

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum BoundTransform {
    Unconstrained,
    Lower(f64),
    Upper(f64),
    Box { min: f64, max: f64 },
}

fn validate_raw_bounds(name: &str, min: f64, max: f64) -> Result<()> {
    if min.is_nan()
        || max.is_nan()
        || min > max
        || min == f64::INFINITY
        || max == f64::NEG_INFINITY
        || (min.is_finite() && max.is_finite() && !(max - min).is_finite())
    {
        return Err(FitError::InvalidBounds {
            name: name.to_owned(),
            min,
            max,
        });
    }
    Ok(())
}

impl BoundTransform {
    pub(crate) fn from_bounds(name: &str, min: f64, max: f64) -> Result<Self> {
        validate_raw_bounds(name, min, max)?;
        match (min.is_finite(), max.is_finite()) {
            (false, false) => Ok(Self::Unconstrained),
            (true, false) => Ok(Self::Lower(min)),
            (false, true) => Ok(Self::Upper(max)),
            (true, true) => {
                let span = max - min;
                if !span.is_finite() || span <= 0.0 {
                    Err(FitError::InvalidBounds {
                        name: name.to_owned(),
                        min,
                        max,
                    })
                } else {
                    Ok(Self::Box { min, max })
                }
            }
        }
    }

    /// Map physical `theta` into unconstrained latent `phi`.
    pub(crate) fn to_latent(self, theta: f64) -> f64 {
        match self {
            Self::Unconstrained => theta,
            Self::Lower(a) => {
                let u = (theta - a).max(1e-15);
                if u > 37.0 {
                    u
                } else if u < 1e-8 {
                    u.ln()
                } else {
                    u.exp_m1().ln()
                }
            }
            Self::Upper(b) => {
                let u = (b - theta).max(1e-15);
                if u > 37.0 {
                    -u
                } else if u < 1e-8 {
                    -u.ln()
                } else {
                    -(u.exp_m1().ln())
                }
            }
            Self::Box { min, max } => {
                let t = ((theta - min) / (max - min)).clamp(1e-10, 1.0 - 1e-10);
                (t / (1.0 - t)).ln()
            }
        }
    }

    /// Map unconstrained latent `phi` to `(theta, d_theta/d_phi, d^2_theta/d_phi^2)`.
    #[inline]
    pub(crate) fn decode_jet2(self, phi: f64) -> (f64, f64, f64) {
        match self {
            Self::Unconstrained => (phi, 1.0, 0.0),
            Self::Lower(a) => {
                let u = if phi > 37.0 {
                    phi
                } else if phi < -37.0 {
                    phi.exp()
                } else {
                    phi.exp().ln_1p()
                };
                let s = sigmoid(phi);
                let d1 = s;
                let d2 = s * (1.0 - s);
                (a + u, d1, d2)
            }
            Self::Upper(b) => {
                let m = -phi;
                let u = if m > 37.0 {
                    m
                } else if m < -37.0 {
                    m.exp()
                } else {
                    m.exp().ln_1p()
                };
                let s = sigmoid(m);
                let d1 = s;
                let d2 = -s * (1.0 - s);
                ((b - u).min(b), d1, d2)
            }
            Self::Box { min, max } => {
                let span = max - min;
                let s = sigmoid(phi);
                let ds = s * (1.0 - s);
                let d1 = span * ds;
                let d2 = span * ds * (2.0f64 * -s + 1.0);
                ((span * s + min).clamp(min, max), d1, d2)
            }
        }
    }

    /// Largest fraction `alpha in (0, 1]` of the latent step `dphi` that keeps at least `eta` of
    /// the current physical distance to every finite bound (fraction-to-the-boundary rule).
    ///
    /// The softplus / logistic bijections flatten exponentially next to a bound: a full
    /// Gauss–Newton step that overshoots a bound in physical units lands `phi` far into the
    /// saturated tail where `d theta / d phi` underflows to 0, an absorbing state from which no
    /// gradient-based solver can return. Truncating the step avoids entering that tail in one
    /// jump while still letting genuine boundary optima be approached geometrically.
    pub(crate) fn boundary_step_fraction(self, phi: f64, dphi: f64, eta: f64) -> f64 {
        let softplus = |z: f64| {
            if z > 37.0 {
                z
            } else if z < -37.0 {
                z.exp()
            } else {
                z.exp().ln_1p()
            }
        };
        let softplus_inv = |v: f64| {
            if v > 37.0 {
                v
            } else if v < 1e-8 {
                v.ln()
            } else {
                v.exp_m1().ln()
            }
        };
        // Distance-to-bound `dist(z)` shrinks as `z` decreases; `inv` maps a distance back to `z`.
        let towards_lower =
            |z: f64, dz: f64, dist: &dyn Fn(f64) -> f64, inv: &dyn Fn(f64) -> f64| {
                if dz >= 0.0 {
                    return 1.0;
                }
                let d0 = dist(z);
                if d0.is_nan() || d0 <= 0.0 || dist(z + dz) >= eta * d0 {
                    return 1.0;
                }
                let alpha = (inv(eta * d0) - z) / dz;
                if alpha.is_finite() {
                    alpha.clamp(0.0, 1.0)
                } else {
                    1.0
                }
            };
        let logit = |t: f64| t.ln() - (-t).ln_1p();
        match self {
            Self::Unconstrained => 1.0,
            Self::Lower(_) => towards_lower(phi, dphi, &softplus, &softplus_inv),
            Self::Upper(_) => towards_lower(-phi, -dphi, &softplus, &softplus_inv),
            Self::Box { .. } => towards_lower(phi, dphi, &sigmoid, &logit)
                .min(towards_lower(-phi, -dphi, &sigmoid, &logit)),
        }
    }

    /// True if `phi` is effectively pinned against a finite bound edge.
    pub(crate) fn is_at_boundary(self, phi: f64) -> bool {
        match self {
            Self::Unconstrained => false,
            Self::Lower(a) => {
                let u = if phi < -37.0 {
                    phi.exp()
                } else if phi > 37.0 {
                    phi
                } else {
                    phi.exp().ln_1p()
                };
                u <= 1e-7 * a.abs().max(1.0)
            }
            Self::Upper(b) => {
                let m = -phi;
                let u = if m < -37.0 {
                    m.exp()
                } else if m > 37.0 {
                    m
                } else {
                    m.exp().ln_1p()
                };
                u <= 1e-7 * b.abs().max(1.0)
            }
            Self::Box { .. } => {
                let s = sigmoid(phi);
                s < 1e-7 || s > 1.0 - 1e-7
            }
        }
    }

    /// Exact ratio `d^2 theta / d phi^2` divided by `d theta / d phi` for this bound bijection.
    ///
    /// Used by latent-space Gauss-Newton solvers to include the strictly-PSD transform-curvature
    /// diagonal `max(0, -grad_j * (theta'' / theta'))` that dominates near active bounds on
    /// large-residual problems.
    #[inline]
    pub(crate) fn curvature_ratio(self, phi: f64) -> f64 {
        match self {
            Self::Unconstrained => 0.0,
            Self::Lower(_) => 1.0 - sigmoid(phi),
            Self::Upper(_) => -(1.0 - sigmoid(-phi)),
            Self::Box { .. } => 1.0 - 2.0 * sigmoid(phi),
        }
    }

    /// True if `phi` is pinned against a finite bound and the descent direction `neg_grad`
    /// (`-dE/dphi`, which shares sign with `-dE/dtheta` since `dtheta/dphi > 0`) points into
    /// or along that bound (KKT-optimal active bound).
    pub(crate) fn is_active_bound_kkt(self, phi: f64, neg_grad: f64) -> bool {
        match self {
            Self::Unconstrained => false,
            Self::Lower(_) => self.is_at_boundary(phi) && neg_grad <= 0.0,
            Self::Upper(_) => self.is_at_boundary(phi) && neg_grad >= 0.0,
            Self::Box { .. } => {
                let s = sigmoid(phi);
                (s < 1e-7 && neg_grad <= 0.0) || (s > 1.0 - 1e-7 && neg_grad >= 0.0)
            }
        }
    }
}

// ===========================================================================
// Compiled ParamMapping (topological tie resolution + zero-alloc decode)
// ===========================================================================

#[derive(Debug, Clone)]
pub(crate) enum ParamRole {
    Free {
        free_idx: usize,
        transform: BoundTransform,
    },
    Fixed(f64),
    Tied(CompiledTie),
}

#[derive(Debug, Clone)]
pub(crate) enum CompiledTie {
    Linear {
        terms: Vec<(usize, f64)>,
        offset: f64,
    },
    Nonlinear {
        inputs: Vec<usize>,
        kernel: Arc<dyn ScalarTieKernel>,
    },
}

/// Pre-compiled parameter mapping from latent free vector `phi` to physical `theta`.
///
/// Resolves all linear and nonlinear ties in topological order with zero
/// per-step allocations.
#[derive(Debug, Clone)]
pub struct ParamMapping {
    pub(crate) names: Vec<String>,
    pub(crate) name_to_idx: HashMap<String, usize>,
    pub(crate) roles: Vec<ParamRole>,
    /// Indices of all parameters in topological dependency order.
    pub(crate) eval_order: Vec<usize>,
    /// Mapping from `free_idx` -> `param_idx`.
    pub(crate) free_to_param: Vec<usize>,
    /// Initial latent free vector `phi0`.
    pub(crate) initial_phi: Vec<f64>,
    /// Scratch upper bound on nonlinear tie arity.
    pub(crate) max_tie_arity: usize,
}

impl ParamMapping {
    /// Returns `d^2 theta / d phi^2` divided by `d theta / d phi` for free parameter `free_idx`.
    #[inline]
    pub(crate) fn free_bound_curvature_ratio(&self, free_idx: usize, phi: f64) -> f64 {
        let Some(&param_idx) = self.free_to_param.get(free_idx) else {
            return 0.0;
        };
        match self.roles.get(param_idx) {
            Some(ParamRole::Free { transform, .. }) => transform.curvature_ratio(phi),
            _ => 0.0,
        }
    }

    /// True if free parameter `free_idx` is at an active finite bound with descent direction
    /// `neg_grad` (`-dE/dphi`) pointing into or along the bound (KKT-optimal).
    pub(crate) fn is_free_active_bound_kkt(
        &self,
        free_idx: usize,
        phi: f64,
        neg_grad: f64,
    ) -> bool {
        let Some(&param_idx) = self.free_to_param.get(free_idx) else {
            return false;
        };
        match self.roles.get(param_idx) {
            Some(ParamRole::Free { transform, .. }) => transform.is_active_bound_kkt(phi, neg_grad),
            _ => false,
        }
    }

    /// Compile a [`Parameters`] table given the ordered list of parameter names
    /// required by a model (plus any extra auxiliary parameters referenced by ties).
    pub fn compile(required_names: &[String], params: &Parameters) -> Result<Self> {
        let mut names: Vec<String> = Vec::with_capacity(params.len().max(required_names.len()));
        let mut name_to_idx: HashMap<String, usize> = HashMap::new();

        for name in required_names {
            if !name_to_idx.contains_key(name) {
                if params.get(name.as_str()).is_none() {
                    return Err(FitError::UnknownParameter(name.clone()));
                }
                let idx = names.len();
                names.push(name.clone());
                name_to_idx.insert(name.clone(), idx);
            }
        }
        // Include only auxiliary parameters transitively referenced by ties from
        // `required_names` so superset `Parameters` tables do not inject unused free params.
        let mut queue: std::collections::VecDeque<String> = names.iter().cloned().collect();
        while let Some(cur) = queue.pop_front() {
            let Some(p) = params.get(cur.as_str()) else {
                continue;
            };
            let Some(tie) = &p.tie else {
                continue;
            };
            let mut push_dep = |dep: &str| {
                if !name_to_idx.contains_key(dep) && params.get(dep).is_some() {
                    let idx = names.len();
                    names.push(dep.to_owned());
                    name_to_idx.insert(dep.to_owned(), idx);
                    queue.push_back(dep.to_owned());
                }
            };
            match tie {
                Tie::Alias(t)
                | Tie::Scale { target: t, .. }
                | Tie::Affine { target: t, .. } => push_dep(t),
                Tie::LinearComb { terms, .. } => {
                    for (t, _) in terms {
                        push_dep(t);
                    }
                }
                Tie::Expr(nl) => {
                    for t in &nl.inputs {
                        push_dep(t);
                    }
                }
            }
        }

        let n_total = names.len();
        let mut roles: Vec<ParamRole> = Vec::with_capacity(n_total);
        let mut free_to_param: Vec<usize> = Vec::new();
        let mut initial_phi: Vec<f64> = Vec::new();
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n_total];
        let mut max_tie_arity = 0_usize;

        for (idx, name) in names.iter().enumerate() {
            let p = params
                .get(name.as_str())
                .ok_or_else(|| FitError::UnknownParameter(name.clone()))?;
            if !p.value.is_finite() {
                return Err(FitError::NonFiniteInput("initial parameter value"));
            }
            validate_raw_bounds(name, p.min, p.max)?;

            if let Some(tie) = &p.tie {
                let compiled = match tie {
                    Tie::Alias(t) => {
                        let ti = *name_to_idx
                            .get(t)
                            .ok_or_else(|| FitError::UnknownParameter(t.clone()))?;
                        deps[idx].push(ti);
                        CompiledTie::Linear {
                            terms: vec![(ti, 1.0)],
                            offset: 0.0,
                        }
                    }
                    Tie::Scale { target, factor } => {
                        if !factor.is_finite() {
                            return Err(FitError::NonFiniteInput("tie factor"));
                        }
                        let ti = *name_to_idx
                            .get(target)
                            .ok_or_else(|| FitError::UnknownParameter(target.clone()))?;
                        deps[idx].push(ti);
                        CompiledTie::Linear {
                            terms: vec![(ti, *factor)],
                            offset: 0.0,
                        }
                    }
                    Tie::Affine {
                        target,
                        scale,
                        offset,
                    } => {
                        if !scale.is_finite() || !offset.is_finite() {
                            return Err(FitError::NonFiniteInput("tie affine coefficients"));
                        }
                        let ti = *name_to_idx
                            .get(target)
                            .ok_or_else(|| FitError::UnknownParameter(target.clone()))?;
                        deps[idx].push(ti);
                        CompiledTie::Linear {
                            terms: vec![(ti, *scale)],
                            offset: *offset,
                        }
                    }
                    Tie::LinearComb { terms, offset } => {
                        if !offset.is_finite() {
                            return Err(FitError::NonFiniteInput("tie offset"));
                        }
                        let mut cterms = Vec::with_capacity(terms.len());
                        for (t, c) in terms {
                            if !c.is_finite() {
                                return Err(FitError::NonFiniteInput("tie coefficient"));
                            }
                            let ti = *name_to_idx
                                .get(t)
                                .ok_or_else(|| FitError::UnknownParameter(t.clone()))?;
                            deps[idx].push(ti);
                            cterms.push((ti, *c));
                        }
                        CompiledTie::Linear {
                            terms: cterms,
                            offset: *offset,
                        }
                    }
                    Tie::Expr(nl) => {
                        let mut in_indices = Vec::with_capacity(nl.inputs.len());
                        for t in &nl.inputs {
                            let ti = *name_to_idx
                                .get(t)
                                .ok_or_else(|| FitError::UnknownParameter(t.clone()))?;
                            deps[idx].push(ti);
                            in_indices.push(ti);
                        }
                        max_tie_arity = max_tie_arity.max(in_indices.len());
                        CompiledTie::Nonlinear {
                            inputs: in_indices,
                            kernel: Arc::clone(&nl.kernel),
                        }
                    }
                };
                roles.push(ParamRole::Tied(compiled));
            } else if !p.vary || (p.min.is_finite() && p.max.is_finite() && p.min == p.max) {
                if p.value < p.min || p.value > p.max {
                    return Err(FitError::InvalidBounds {
                        name: name.clone(),
                        min: p.min,
                        max: p.max,
                    });
                }
                roles.push(ParamRole::Fixed(p.value));
            } else {
                let transform = BoundTransform::from_bounds(name, p.min, p.max)?;
                if p.value < p.min || p.value > p.max {
                    return Err(FitError::InvalidBounds {
                        name: name.clone(),
                        min: p.min,
                        max: p.max,
                    });
                }
                let phi0 = transform.to_latent(p.value);
                if !phi0.is_finite() {
                    return Err(FitError::InvalidBounds {
                        name: name.clone(),
                        min: p.min,
                        max: p.max,
                    });
                }
                let free_idx = free_to_param.len();
                free_to_param.push(idx);
                initial_phi.push(phi0);
                roles.push(ParamRole::Free {
                    free_idx,
                    transform,
                });
            }
        }

        // Topological sort via 3-color DFS (0 = unvisited, 1 = visiting, 2 = done)
        let mut color = vec![0_u8; n_total];
        let mut eval_order = Vec::with_capacity(n_total);
        for start in 0..n_total {
            if color[start] == 0 {
                topo_dfs(start, &deps, &names, &mut color, &mut eval_order)?;
            }
        }

        Ok(Self {
            names,
            name_to_idx,
            roles,
            eval_order,
            free_to_param,
            initial_phi,
            max_tie_arity,
        })
    }

    /// Total number of physical parameters (free, fixed, and tied).
    #[inline]
    pub const fn n_total(&self) -> usize {
        self.names.len()
    }

    /// Number of free latent parameters in `phi`.
    #[inline]
    pub const fn n_free(&self) -> usize {
        self.free_to_param.len()
    }

    /// Initial unconstrained latent vector `phi0` mapped from the source parameter values.
    #[inline]
    pub fn initial_phi(&self) -> &[f64] {
        &self.initial_phi
    }

    /// Look up the compiled physical parameter index for `name`.
    #[inline]
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.name_to_idx.get(name).copied()
    }

    /// Decode `phi` into physical values `theta_out` (`len == n_total`) with zero allocations.
    pub fn decode_values(&self, phi: &[f64], theta_out: &mut [f64], f64_scratch: &mut [f64]) {
        for &idx in &self.eval_order {
            match &self.roles[idx] {
                ParamRole::Free {
                    free_idx,
                    transform,
                } => {
                    let (val, _, _) = transform.decode_jet2(phi[*free_idx]);
                    theta_out[idx] = val;
                }
                ParamRole::Fixed(v) => {
                    theta_out[idx] = *v;
                }
                ParamRole::Tied(CompiledTie::Linear { terms, offset }) => {
                    let mut acc = *offset;
                    for &(ti, c) in terms {
                        acc += c * theta_out[ti];
                    }
                    theta_out[idx] = acc;
                }
                ParamRole::Tied(CompiledTie::Nonlinear { inputs, kernel }) => {
                    for (slot, &ti) in inputs.iter().enumerate() {
                        f64_scratch[slot] = theta_out[ti];
                    }
                    theta_out[idx] = kernel.eval_f64(&f64_scratch[..inputs.len()]);
                }
            }
        }
    }

    /// Decode `phi` into physical values `theta_out` (`n_total`) AND the
    /// `(n_total, n_free)` column-major Jacobian `m_col_major` ($\partial\theta / \partial\phi$)
    /// with zero allocations.
    pub fn decode_values_and_jacobian(
        &self,
        phi: &[f64],
        theta_out: &mut [f64],
        m_col_major: &mut [f64],
        dual_scratch: &mut [Dual],
    ) {
        let n_total = self.n_total();
        let n_free = self.n_free();
        m_col_major.fill(0.0);

        for &idx in &self.eval_order {
            match &self.roles[idx] {
                ParamRole::Free {
                    free_idx,
                    transform,
                } => {
                    let (val, d1, _) = transform.decode_jet2(phi[*free_idx]);
                    theta_out[idx] = val;
                    m_col_major[free_idx * n_total + idx] = d1;
                }
                ParamRole::Fixed(v) => {
                    theta_out[idx] = *v;
                }
                ParamRole::Tied(CompiledTie::Linear { terms, offset }) => {
                    let mut acc = *offset;
                    for &(ti, c) in terms {
                        acc += c * theta_out[ti];
                    }
                    theta_out[idx] = acc;
                    for f in 0..n_free {
                        let col_off = f * n_total;
                        let mut d = 0.0;
                        for &(ti, c) in terms {
                            d += c * m_col_major[col_off + ti];
                        }
                        m_col_major[col_off + idx] = d;
                    }
                }
                ParamRole::Tied(CompiledTie::Nonlinear { inputs, kernel }) => {
                    let k = inputs.len();
                    for f in 0..n_free {
                        let col_off = f * n_total;
                        for (slot, &ti) in inputs.iter().enumerate() {
                            dual_scratch[slot] = Dual::new(theta_out[ti], m_col_major[col_off + ti]);
                        }
                        let res = kernel.eval_dual(&dual_scratch[..k]);
                        if f == 0 {
                            theta_out[idx] = res.re;
                        }
                        m_col_major[col_off + idx] = res.eps;
                    }
                    if n_free == 0 {
                        for (slot, &ti) in inputs.iter().enumerate() {
                            dual_scratch[slot] = Dual::constant(theta_out[ti]);
                        }
                        theta_out[idx] = kernel.eval_dual(&dual_scratch[..k]).re;
                    }
                }
            }
        }
    }

    /// Decode `phi` + latent velocity `v` into physical [`Jet2`]s for every parameter
    /// with zero allocations (used for exact Geodesic Acceleration).
    pub fn decode_jet2(
        &self,
        phi: &[f64],
        velocity: &[f64],
        jets_out: &mut [Jet2],
        jet_scratch: &mut [Jet2],
    ) {
        for &idx in &self.eval_order {
            match &self.roles[idx] {
                ParamRole::Free {
                    free_idx,
                    transform,
                } => {
                    let v = velocity[*free_idx];
                    let (val, d1, d2) = transform.decode_jet2(phi[*free_idx]);
                    jets_out[idx] = Jet2::new(val, d1 * v, d2 * v * v);
                }
                ParamRole::Fixed(v) => {
                    jets_out[idx] = Jet2::constant(*v);
                }
                ParamRole::Tied(CompiledTie::Linear { terms, offset }) => {
                    let mut acc = Jet2::constant(*offset);
                    for &(ti, c) in terms {
                        acc += jets_out[ti] * Jet2::constant(c);
                    }
                    jets_out[idx] = acc;
                }
                ParamRole::Tied(CompiledTie::Nonlinear { inputs, kernel }) => {
                    for (slot, &ti) in inputs.iter().enumerate() {
                        jet_scratch[slot] = jets_out[ti];
                    }
                    jets_out[idx] = kernel.eval_jet2(&jet_scratch[..inputs.len()]);
                }
            }
        }
    }

    /// Write `|d theta / d phi|` of every free parameter's bound transform at `phi` into `out`
    /// (`len == n_free`; `1` for unconstrained parameters).
    pub(crate) fn latent_jacobian_diag(&self, phi: &[f64], out: &mut [f64]) {
        for (free_idx, &param_idx) in self.free_to_param.iter().enumerate() {
            out[free_idx] = match self.roles[param_idx] {
                ParamRole::Free { transform, .. } => transform.decode_jet2(phi[free_idx]).1.abs(),
                _ => 1.0,
            };
        }
    }

    /// Clip each free bounded parameter's latent step `dphi[j]` so it keeps at least `eta` of its
    /// current distance to each finite bound (see [`BoundTransform::boundary_step_fraction`]).
    /// Clipping is per coordinate, so one parameter converging onto its bound does not throttle
    /// the others. Returns `true` if any component was clipped.
    pub(crate) fn clip_step_to_boundary(&self, phi: &[f64], dphi: &mut [f64], eta: f64) -> bool {
        let mut clipped = false;
        for (free_idx, &param_idx) in self.free_to_param.iter().enumerate() {
            if let ParamRole::Free { transform, .. } = self.roles[param_idx] {
                let alpha = transform.boundary_step_fraction(phi[free_idx], dphi[free_idx], eta);
                if alpha < 1.0 {
                    dphi[free_idx] *= alpha;
                    clipped = true;
                }
            }
        }
        clipped
    }

    /// Names of free parameters currently pinned against a finite bound edge.
    pub fn boundary_pinned_names(&self, phi: &[f64]) -> Vec<String> {
        let mut pinned = Vec::new();
        for (free_idx, &param_idx) in self.free_to_param.iter().enumerate() {
            if let ParamRole::Free { transform, .. } = self.roles[param_idx]
                && transform.is_at_boundary(phi[free_idx])
            {
                pinned.push(self.names[param_idx].clone());
            }
        }
        pinned
    }

    /// Log-Jacobian determinant $\sum_k \ln |d\theta_k / d\phi_k|$ of the smooth
    /// bound bijection at latent vector `phi` (used to maintain exact physical-space
    /// posterior densities during latent-space MCMC sampling).
    pub(crate) fn log_jacobian_det(&self, phi: &[f64]) -> f64 {
        let mut dummy = [0.0_f64; 0];
        self.log_jacobian_det_and_grad_opt(phi, Some(&mut dummy), false)
    }

    /// Overflow/underflow-free log-Jacobian determinant $\sum_k \ln |d\theta_k / d\phi_k|$
    /// AND its exact gradient $\frac{\partial}{\partial \phi_k} \ln |d\theta_k / d\phi_k|$
    /// for Hamiltonian Monte Carlo / NUTS in latent coordinates.
    pub(crate) fn log_jacobian_det_and_grad(&self, phi: &[f64], grad_out: &mut [f64]) -> f64 {
        self.log_jacobian_det_and_grad_opt(phi, Some(grad_out), true)
    }

    fn log_jacobian_det_and_grad_opt(
        &self,
        phi: &[f64],
        mut grad_out: Option<&mut [f64]>,
        write_grad: bool,
    ) -> f64 {
        let softplus = |z: f64| -> f64 {
            if z > 37.0 {
                z
            } else if z < -37.0 {
                z.exp()
            } else {
                z.exp().ln_1p()
            }
        };
        let mut acc = 0.0_f64;
        for (free_idx, &param_idx) in self.free_to_param.iter().enumerate() {
            let p_val = phi[free_idx];
            if !p_val.is_finite() {
                return f64::NEG_INFINITY;
            }
            if let ParamRole::Free { transform, .. } = self.roles[param_idx] {
                let (lj, gj) = match transform {
                    BoundTransform::Unconstrained => (0.0, 0.0),
                    BoundTransform::Lower(_) => {
                        // ln(sigmoid(p)) = -softplus(-p); d/dp = 1 - sigmoid(p) = sigmoid(-p)
                        (-softplus(-p_val), sigmoid(-p_val))
                    }
                    BoundTransform::Upper(_) => {
                        // ln(sigmoid(-p)) = -softplus(p); d/dp = -sigmoid(p)
                        (-softplus(p_val), -sigmoid(p_val))
                    }
                    BoundTransform::Box { min, max } => {
                        // ln((max - min) * s * (1 - s)) = ln(max - min) - softplus(-p) - softplus(p)
                        // d/dp = 1 - 2 * sigmoid(p)
                        let span_ln = (max - min).ln();
                        (
                            span_ln - softplus(-p_val) - softplus(p_val),
                            2.0f64 * -sigmoid(p_val) + 1.0,
                        )
                    }
                };
                acc += lj;
                if write_grad
                    && let Some(ref mut g) = grad_out
                {
                    g[free_idx] = gj;
                }
            }
        }
        acc
    }
}

fn topo_dfs(
    u: usize,
    deps: &[Vec<usize>],
    names: &[String],
    color: &mut [u8],
    order: &mut Vec<usize>,
) -> Result<()> {
    color[u] = 1;
    for &dep in &deps[u] {
        match color[dep] {
            0 => topo_dfs(dep, deps, names, color, order)?,
            1 => return Err(FitError::CyclicTie(names[u].clone())),
            _ => {}
        }
    }
    color[u] = 2;
    order.push(u);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_mapping_handles_bounds_linear_and_nonlinear_ties() {
        let mut params = Parameters::new();
        params.insert(Parameter::new("mu", 661.7)).unwrap();
        params.insert(Parameter::new("k", 0.08)).unwrap();
        params.insert(Parameter::new("sigma", 2.0)).unwrap();
        params.insert(Parameter::new("sigma2", 2.0)).unwrap();

        params.get_mut("mu").unwrap().bounds(600.0, 700.0).unwrap();
        params.get_mut("k").unwrap().min(0.0).unwrap();
        params
            .tie("sigma", tie_expr!(["mu", "k"], |v| v[1] * v[0].sqrt()))
            .unwrap();
        params.tie("sigma2", Tie::alias("sigma")).unwrap();

        let mapping = ParamMapping::compile(&params.names(), &params).unwrap();
        assert_eq!(mapping.n_free(), 2);
        assert_eq!(mapping.n_total(), 4);

        let phi = mapping.initial_phi().to_vec();
        let mut theta = vec![0.0; mapping.n_total()];
        let mut m = vec![0.0; mapping.n_total() * mapping.n_free()];
        let mut dual_s = vec![Dual::constant(0.0); mapping.max_tie_arity.max(1)];
        mapping.decode_values_and_jacobian(&phi, &mut theta, &mut m, &mut dual_s);

        let i_mu = mapping.index_of("mu").unwrap();
        let i_k = mapping.index_of("k").unwrap();
        let i_sig = mapping.index_of("sigma").unwrap();
        let i_sig2 = mapping.index_of("sigma2").unwrap();

        assert!((theta[i_mu] - 661.7).abs() < 1e-9);
        assert!((theta[i_k] - 0.08).abs() < 1e-9);
        let expected_sig = 0.08 * 661.7_f64.sqrt();
        assert!((theta[i_sig] - expected_sig).abs() < 1e-9);
        assert!((theta[i_sig2] - expected_sig).abs() < 1e-9);

        // Verify chain-rule Jacobian against central finite differences
        let h = 1e-6;
        let mut th_p = vec![0.0; mapping.n_total()];
        let mut th_m = vec![0.0; mapping.n_total()];
        let mut f_s = vec![0.0; mapping.max_tie_arity.max(1)];
        for f in 0..mapping.n_free() {
            let mut phi_p = phi.clone();
            let mut phi_m = phi.clone();
            phi_p[f] += h;
            phi_m[f] -= h;
            mapping.decode_values(&phi_p, &mut th_p, &mut f_s);
            mapping.decode_values(&phi_m, &mut th_m, &mut f_s);
            for idx in 0..mapping.n_total() {
                let fd = (th_p[idx] - th_m[idx]) / (2.0 * h);
                let exact = m[f * mapping.n_total() + idx];
                assert!(
                    (fd - exact).abs() < 1e-6 * exact.abs().max(1.0),
                    "mismatch at free={f}, param={}: fd={fd}, exact={exact}",
                    mapping.names[idx]
                );
            }
        }
    }

    #[test]
    fn param_mapping_rejects_cyclic_ties() {
        let mut params = Parameters::new();
        params.insert(Parameter::new("a", 1.0)).unwrap();
        params.insert(Parameter::new("b", 1.0)).unwrap();
        params.tie("a", Tie::alias("b")).unwrap();
        params.tie("b", Tie::alias("a")).unwrap();
        let err = ParamMapping::compile(&params.names(), &params).unwrap_err();
        assert!(matches!(err, FitError::CyclicTie(_)));
    }

    #[test]
    fn bounds_reject_degenerate_infinities() {
        let mut p = Parameter::new("x", 0.0);
        assert!(matches!(
            p.bounds(f64::INFINITY, f64::INFINITY),
            Err(FitError::InvalidBounds { .. })
        ));
        assert!(matches!(
            p.bounds(f64::NEG_INFINITY, f64::NEG_INFINITY),
            Err(FitError::InvalidBounds { .. })
        ));
        assert!(matches!(
            BoundTransform::from_bounds("x", f64::INFINITY, f64::INFINITY),
            Err(FitError::InvalidBounds { .. })
        ));
        assert!(matches!(
            BoundTransform::from_bounds("x", f64::NEG_INFINITY, f64::NEG_INFINITY),
            Err(FitError::InvalidBounds { .. })
        ));
    }

    #[test]
    fn param_mapping_rejects_unvalidated_struct_bounds_and_latent_overflow() {
        let req = vec!["a".to_owned(), "b".to_owned()];

        // Fixed parameter with overflowing span or NaN bound
        let mut params_span = Parameters::new();
        params_span
            .insert(Parameter {
                name: "a".to_owned(),
                value: 0.0,
                min: -1e308,
                max: 1e308,
                vary: false,
                tie: None,
            })
            .unwrap();
        params_span.insert(Parameter::new("b", 1.0)).unwrap();
        assert!(matches!(
            ParamMapping::compile(&req, &params_span),
            Err(FitError::InvalidBounds { .. })
        ));

        let mut params_nan_fixed = Parameters::new();
        params_nan_fixed
            .insert(Parameter {
                name: "a".to_owned(),
                value: 0.0,
                min: f64::NAN,
                max: 1.0,
                vary: false,
                tie: None,
            })
            .unwrap();
        params_nan_fixed.insert(Parameter::new("b", 1.0)).unwrap();
        assert!(matches!(
            ParamMapping::compile(&req, &params_nan_fixed),
            Err(FitError::InvalidBounds { .. })
        ));

        // Tied parameter with inverted min > max bounds
        let mut params_tied_inv = Parameters::new();
        params_tied_inv
            .insert(Parameter {
                name: "a".to_owned(),
                value: 1.0,
                min: 5.0,
                max: 2.0,
                vary: false,
                tie: Some(Tie::Alias("b".to_owned())),
            })
            .unwrap();
        params_tied_inv.insert(Parameter::new("b", 1.0)).unwrap();
        assert!(matches!(
            ParamMapping::compile(&req, &params_tied_inv),
            Err(FitError::InvalidBounds { .. })
        ));

        // One-sided lower/upper bounds where value - min or max - value overflows to +inf
        let mut params_lower_ovf = Parameters::new();
        params_lower_ovf
            .insert(Parameter {
                name: "a".to_owned(),
                value: 1e308,
                min: -1e308,
                max: f64::INFINITY,
                vary: true,
                tie: None,
            })
            .unwrap();
        params_lower_ovf.insert(Parameter::new("b", 1.0)).unwrap();
        assert!(matches!(
            ParamMapping::compile(&req, &params_lower_ovf),
            Err(FitError::InvalidBounds { .. })
        ));
    }
}
