//! Shared `arbitrary::Unstructured` generators and differential/totality fuzzing
//! harnesses for `rslmfit`, executed under both stable `arbtest` and nightly `cargo-fuzz`.

#[cfg(feature = "serde")]
use {serde as _, serde_json as _};

use std::time::Duration;

pub mod model_gen;
pub mod rng;
pub mod targets;

pub use targets::t01_special_autodiff::fuzz_special_and_autodiff;
pub use targets::t02_serde_wire::fuzz_serde_wire;
pub use targets::t03_params_ties_priors::fuzz_params_ties_priors_constraints;
pub use targets::t04_models_components::fuzz_models_and_components;
pub use targets::t05_dag_tape_operators::fuzz_dag_tape_and_operators;
pub use targets::t06_tape_zero_alloc::fuzz_tape_zero_alloc;
pub use targets::t07_objectives_common::fuzz_objectives_and_common;
pub use targets::t08_solvers_smoothing::fuzz_solvers_and_smoothing;
pub use targets::t09_ode_pde::fuzz_ode_and_pde;
pub use targets::t10_deconv2d_baseline::fuzz_deconv2d_and_baseline;
pub use targets::t11_gaussian_process::fuzz_gaussian_process;

/// Return the per-target `arbtest` execution budget from `ARBTEST_BUDGET_MS`
/// (defaulting to `200 ms` when unset or invalid).
pub fn arbtest_budget() -> Duration {
    let ms = std::env::var("ARBTEST_BUDGET_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(200);
    Duration::from_millis(ms)
}
