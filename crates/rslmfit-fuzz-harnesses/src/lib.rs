//! Shared `arbitrary::Unstructured` generators and differential/totality fuzzing
//! harnesses for `rslmfit`, executed under both stable `arbtest` and nightly `cargo-fuzz`.

#[cfg(feature = "serde")]
use {serde as _, serde_json as _};

use std::time::Duration;

use arbitrary::Unstructured;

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
pub use targets::t12_global_inference::fuzz_global_multioutput_odr_batch_and_inference;

/// All 11 standard `Unstructured`-based fuzz targets (Targets 01–05 and 07–12).
///
/// Target 06 (`fuzz_tape_zero_alloc`) takes an extra allocation-counter closure and is
/// exercised in its dedicated `CountingAlloc` integration binary (`zero_alloc_fuzz.rs`).
#[allow(clippy::type_complexity)]
pub const ALL_TARGETS: &[(&str, fn(&mut Unstructured<'_>) -> arbitrary::Result<()>)] = &[
    ("t01_special_and_autodiff", fuzz_special_and_autodiff),
    ("t02_serde_wire", fuzz_serde_wire),
    (
        "t03_params_ties_priors_constraints",
        fuzz_params_ties_priors_constraints,
    ),
    ("t04_models_and_components", fuzz_models_and_components),
    ("t05_dag_tape_and_operators", fuzz_dag_tape_and_operators),
    ("t07_objectives_and_common", fuzz_objectives_and_common),
    ("t08_solvers_and_smoothing", fuzz_solvers_and_smoothing),
    ("t09_ode_and_pde", fuzz_ode_and_pde),
    ("t10_deconv2d_and_baseline", fuzz_deconv2d_and_baseline),
    ("t11_gaussian_process", fuzz_gaussian_process),
    (
        "t12_global_multioutput_odr_batch_and_inference",
        fuzz_global_multioutput_odr_batch_and_inference,
    ),
];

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
