//! Built-in optimization backends.

pub mod arc;
pub mod cma_es;
pub(crate) mod common;
pub mod dfo_ls;
pub mod diff_evol;
pub mod dogbox;
pub mod dual_annealing;
pub mod lbfgs;
pub mod multistart;
pub mod nelder_mead;
pub mod nnls_lasso;
pub mod poisson_fisher;
pub mod sparse;
pub mod sqp;
pub mod trf;
pub mod trust_region_lm;
pub mod varpro;

pub use crate::solver::IterationCallback;
pub use arc::CubicRegularization;
pub use cma_es::CmaEs;
pub use common::{TrustRegionScale, TrustRegionStep};
pub use dfo_ls::DfoLs;
pub use diff_evol::DifferentialEvolution;
pub use dogbox::Dogbox;
pub use dual_annealing::DualAnnealing;
pub use lbfgs::{Lbfgs, LbfgsB};
pub use multistart::{BasinHopping, MultiStart, SamplingStrategy};
pub use nelder_mead::NelderMead;
pub use nnls_lasso::NnlsLasso;
pub use poisson_fisher::PoissonFisher;
pub use sparse::{SparseJacobian, SparseLm};
pub use sqp::Sqp;
pub use trf::Trf;
pub use trust_region_lm::TrustRegionLm;
pub use varpro::VarPro;
