//! Built-in analytical model components.

pub mod bortel;
pub mod gaussian;
pub mod kinetics;
pub mod lorentzian;
pub mod periodic;
pub mod physics;
pub mod polynomial;
pub mod spectroscopy;
pub mod spectroscopy_ext;
pub mod spline;
pub mod step;
pub mod voigt;

pub use bortel::Bortel;
pub use gaussian::{Gaussian, Gaussian2D, SkewedGaussian, SplitGaussian};
pub use kinetics::{BoseEinstein, FermiDirac, Hill, MichaelisMenten, Planck, StretchedExponential};
pub use lorentzian::{Lorentzian, PseudoVoigt};
pub use periodic::{DampedSine, Sine};
pub use physics::{BiExponential, Exponential, LogPolynomial, PowerLaw, ResolutionCurve};
pub use polynomial::{Chebyshev, Constant, Linear, Polynomial, Quadratic};
pub use spectroscopy::{
    BilateralHypermet, CrystalBall, DoniachSunjic, Fano, Hypermet, Moffat, PearsonVII,
    StudentsTPeak,
};
pub use spectroscopy_ext::{
    DoubleSidedCrystalBall, ExpGaussExp, GaussPlusBortel, VoigtPlusBortel,
};
pub use spline::{BSpline, BoundaryMode, TensorBSpline2D};
pub use step::{BiLinearStep, ErfcStep, LogisticStep};
pub use voigt::Voigt;
