//! Built-in analytical model components.

pub mod bortel;
pub mod gaussian;
pub mod lorentzian;
pub mod periodic;
pub mod physics;
pub mod polynomial;
pub mod spline;
pub mod step;
pub mod voigt;

pub use bortel::Bortel;
pub use gaussian::{Gaussian, Gaussian2D, SkewedGaussian, SplitGaussian};
pub use lorentzian::{Lorentzian, PseudoVoigt};
pub use periodic::{DampedSine, Sine};
pub use physics::{BiExponential, Exponential, LogPolynomial, PowerLaw, ResolutionCurve};
pub use polynomial::{Chebyshev, Constant, Linear, Polynomial, Quadratic};
pub use spline::BSpline;
pub use step::{ErfcStep, LogisticStep};
pub use voigt::Voigt;
