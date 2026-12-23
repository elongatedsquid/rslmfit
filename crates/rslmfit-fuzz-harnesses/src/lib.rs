//! Shared `arbitrary::Unstructured` generators and differential/totality fuzzing
//! harnesses for `rslmfit`, executed under both stable `arbtest` and nightly `cargo-fuzz`.

#[cfg(feature = "serde")]
use {serde as _, serde_json as _};

use std::time::Duration;

pub mod rng;
pub mod targets;

pub use targets::t01_special_autodiff::fuzz_special_and_autodiff;
pub use targets::t02_serde_wire::fuzz_serde_wire;
pub use targets::t03_params_ties_priors::fuzz_params_ties_priors_constraints;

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
