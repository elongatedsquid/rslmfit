//! Global meta-optimizers wrapping any local [`Solver<X>`]:
//! - [`MultiStart`]: quasi-random **Sobol** or **Latin Hypercube** multi-start
//!   parallel local optimization across parameter bounds / latent radius.
//! - [`BasinHopping`]: stochastic perturbation + local polish + Metropolis
//!   acceptance criterion for rugged multimodal landscapes.

use crate::error::{FitError, Result};
use crate::params::{BoundTransform, ParamRole};
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{FitProblem, Solver};
use crate::tape::{CompiledModel, EvalScratch};

/// Quasi-random or stratified sampling scheme for [`MultiStart`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SamplingStrategy {
    /// Low-discrepancy Sobol / Halton quasi-random sequence (deterministic, space-filling).
    #[default]
    Sobol,
    /// Stratified Latin Hypercube Sampling (one sample per marginal stratum).
    LatinHypercube,
}

/// Multi-start global optimizer wrapping any local [`Solver<X>`].
///
/// Generates `n_starts` space-filling initial guesses (always including the
/// caller's initial guess as start 0), runs `inner` from each start (in parallel
/// when the `parallel` Cargo feature is enabled), and returns the lowest-cost
/// [`FitReport`].
#[derive(Debug, Clone)]
pub struct MultiStart<S> {
    /// Inner local solver executed from every starting point.
    pub inner: S,
    /// Total number of starting points (including the user's initial guess; default `16`).
    pub n_starts: usize,
    /// Sampling strategy ([`SamplingStrategy::Sobol`] or [`SamplingStrategy::LatinHypercube`]).
    pub strategy: SamplingStrategy,
    /// Search half-width in latent space for unconstrained parameters (default `3.0`).
    pub unconstrained_radius: f64,
    /// Deterministic PRNG seed for [`SamplingStrategy::LatinHypercube`].
    pub seed: u64,
}

impl<S> MultiStart<S> {
    /// Wrap an inner local solver `inner` with `n_starts` starting points.
    pub const fn new(inner: S, n_starts: usize) -> Self {
        Self {
            inner,
            n_starts,
            strategy: SamplingStrategy::Sobol,
            unconstrained_radius: 3.0,
            seed: 0x243F_6A88_85A3_08D3,
        }
    }

    /// Select the starting-point [`SamplingStrategy`].
    pub const fn with_strategy(mut self, strategy: SamplingStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Set the search half-width in latent space for unconstrained parameters.
    pub const fn with_unconstrained_radius(mut self, radius: f64) -> Self {
        self.unconstrained_radius = radius;
        self
    }

    /// Set the deterministic PRNG seed (used by [`SamplingStrategy::LatinHypercube`]).
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Basin-Hopping global optimizer wrapping any local [`Solver<X>`].
///
/// Alternates stochastic latent-space perturbations with local minimization via
/// `inner` and a Metropolis acceptance criterion $\exp(-\Delta E / T)$, returning
/// the lowest-objective [`FitReport`] discovered across all hops.
#[derive(Debug, Clone)]
pub struct BasinHopping<S> {
    /// Inner local solver used to polish every candidate basin.
    pub inner: S,
    /// Number of basin-hopping iterations (default `25`).
    pub n_iter: usize,
    /// Initial perturbation step size in latent space (default `1.0`).
    pub step_size: f64,
    /// Metropolis acceptance temperature $T > 0$ (default `1.0`).
    pub temperature: f64,
    /// Deterministic PRNG seed (default `0x9E37_79B9_7F4A_7C15`).
    pub seed: u64,
}

impl<S> BasinHopping<S> {
    /// Wrap an inner local solver `inner` with `n_iter` basin-hopping iterations.
    pub const fn new(inner: S, n_iter: usize) -> Self {
        Self {
            inner,
            n_iter,
            step_size: 1.0,
            temperature: 1.0,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }

    /// Set the latent perturbation step size.
    pub const fn with_step_size(mut self, step_size: f64) -> Self {
        self.step_size = step_size;
        self
    }

    /// Set the Metropolis acceptance temperature $T > 0$.
    pub const fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = temperature;
        self
    }

    /// Set the deterministic PRNG seed.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    const fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

/// First 32 primes for radical-inverse Halton / Sobol-style low-discrepancy sequences.
const PRIMES: [u64; 32] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131,
];

fn van_der_corput(mut n: u64, base: u64) -> f64 {
    let mut inv_base = 1.0 / (base as f64);
    let mut result = 0.0_f64;
    let inv_b = inv_base;
    while n > 0 {
        result = ((n % base) as f64).mul_add(inv_base, result);
        n /= base;
        inv_base *= inv_b;
    }
    result
}

/// Generate `n_points` in `[0, 1)^dim` using either low-discrepancy quasi-random
/// points or stratified Latin Hypercube Sampling.
fn generate_unit_samples(
    n_points: usize,
    dim: usize,
    strategy: SamplingStrategy,
    seed: u64,
) -> Vec<Vec<f64>> {
    let mut rng = SplitMix64::new(seed);
    match strategy {
        SamplingStrategy::Sobol => {
            let mut pts = Vec::with_capacity(n_points);
            for i in 0..n_points {
                let mut pt = Vec::with_capacity(dim);
                for d in 0..dim {
                    let u = PRIMES.get(d).map_or_else(
                        || rng.next_f64(),
                        |&base| van_der_corput((i + 1) as u64, base),
                    );
                    pt.push(u);
                }
                pts.push(pt);
            }
            pts
        }
        SamplingStrategy::LatinHypercube => {
            let mut pts = vec![vec![0.0_f64; dim]; n_points];
            let nf = n_points as f64;
            for d in 0..dim {
                let mut perm: Vec<usize> = (0..n_points).collect();
                for i in (1..n_points).rev() {
                    let j = rng.gen_range(i + 1);
                    perm.swap(i, j);
                }
                for (pt, &stratum) in pts.iter_mut().zip(perm.iter()) {
                    pt[d] = ((stratum as f64) + rng.next_f64()) / nf;
                }
            }
            pts
        }
    }
}

fn map_unit_to_latent<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    unit: &[f64],
    unconstrained_radius: f64,
) -> Vec<f64> {
    let phi0 = compiled.initial_phi();
    let mut out = Vec::with_capacity(phi0.len());
    for (free_idx, &param_idx) in compiled.mapping.free_to_param.iter().enumerate() {
        let u = unit[free_idx].clamp(1e-4, 1.0 - 1e-4);
        let val = match compiled.mapping.roles[param_idx] {
            ParamRole::Free {
                transform: BoundTransform::Box { .. },
                ..
            } => {
                // Uniform in [-4.5, 4.5] covers ~98% of the physical box
                9.0f64.mul_add(u, -4.5)
            }
            _ => {
                let span = unconstrained_radius * phi0[free_idx].abs().max(1.0);
                (2.0 * span).mul_add(u, phi0[free_idx] - span)
            }
        };
        out.push(val);
    }
    out
}

impl<X: Copy + Send + Sync + 'static, S: Solver<X>> Solver<X> for MultiStart<S> {
    fn supports_unconstrained_covariance(&self) -> bool {
        self.inner.supports_unconstrained_covariance()
    }

    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        let n_eff_priors = count_effective_prior_terms(problem.priors);
        if problem.x.len() + n_eff_priors < p {
            return Err(FitError::NotEnoughData {
                data_points: problem.x.len(),
                free_params: p,
            });
        }
        let n_starts = self.n_starts.max(1);
        let mut starts = Vec::with_capacity(n_starts);
        starts.push(compiled.initial_phi().to_vec());
        if n_starts > 1 {
            let units = generate_unit_samples(n_starts - 1, p, self.strategy, self.seed);
            for u in &units {
                starts.push(map_unit_to_latent(compiled, u, self.unconstrained_radius));
            }
        }

        let run_one = |sc: &mut EvalScratch, phi_start: &Vec<f64>| -> Result<FitReport<X>> {
            let c = compiled.with_initial_phi(phi_start)?;
            self.inner.solve(&c, problem, sc)
        };

        #[cfg(feature = "parallel")]
        let results: Vec<Result<FitReport<X>>> = {
            use rayon::prelude::*;
            let _ = scratch;
            starts
                .par_iter()
                .map_init(|| EvalScratch::new(compiled, problem.x.len()), run_one)
                .collect()
        };

        #[cfg(not(feature = "parallel"))]
        let results: Vec<Result<FitReport<X>>> =
            starts.iter().map(|phi_s| run_one(scratch, phi_s)).collect();

        let mut best: Option<FitReport<X>> = None;
        let mut last_err: Option<FitError> = None;
        let mut total_nfev = 0_usize;
        let mut total_njev = 0_usize;
        let mut any_user_stopped = false;

        for res in results {
            match res {
                Ok(rep) => {
                    total_nfev += rep.nfev;
                    total_njev += rep.njev;
                    if rep.termination == TerminationReason::UserStopped {
                        any_user_stopped = true;
                    }
                    if !rep.objective_cost().is_finite() {
                        continue;
                    }
                    let is_better = best
                        .as_ref()
                        .is_none_or(|b| rep.objective_cost() < b.objective_cost());
                    if is_better {
                        best = Some(rep);
                    }
                }
                Err(e) => {
                    last_err = Some(e);
                }
            }
        }

        if let Some(mut rep) = best {
            rep.nfev = total_nfev;
            rep.njev = total_njev;
            if any_user_stopped && !rep.termination.is_converged() {
                rep.termination = TerminationReason::UserStopped;
            }
            Ok(rep)
        } else {
            Err(last_err.unwrap_or(FitError::NonFiniteEvaluation))
        }
    }
}

impl<X: Copy + Send + Sync + 'static, S: Solver<X>> Solver<X> for BasinHopping<S> {
    fn supports_unconstrained_covariance(&self) -> bool {
        self.inner.supports_unconstrained_covariance()
    }

    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        let n_eff_priors = count_effective_prior_terms(problem.priors);
        if problem.x.len() + n_eff_priors < p {
            return Err(FitError::NotEnoughData {
                data_points: problem.x.len(),
                free_params: p,
            });
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(FitError::InvalidConfig(
                "BasinHopping::temperature must be finite and strictly positive",
            ));
        }
        if !self.step_size.is_finite() || self.step_size <= 0.0 {
            return Err(FitError::InvalidConfig(
                "BasinHopping::step_size must be finite and strictly positive",
            ));
        }

        let mut rng = SplitMix64::new(self.seed);
        let mut current = self.inner.solve(compiled, problem, scratch)?;
        let mut total_nfev = current.nfev;
        let mut total_njev = current.njev;
        let mut total_niter = current.niter;
        let mut hop_history = Vec::new();
        if problem.record_history {
            hop_history.push(0.5 * current.objective_cost());
        }
        let mut best = current.clone();
        if current.termination == TerminationReason::UserStopped {
            if problem.record_history && best.cost_history.is_empty() {
                best.cost_history = hop_history;
            }
            return Ok(best);
        }
        let mut cur_phi = compiled.initial_phi().to_vec();
        // Sync cur_phi from converged `current` physical parameters (clamped away from
        // extreme latent infinities so boundary hits can hop back into the interior)
        let sync_phi = |rep: &FitReport<X>, out: &mut [f64]| {
            for (free_idx, &param_idx) in compiled.mapping.free_to_param.iter().enumerate() {
                let name = &compiled.mapping.names[param_idx];
                if let Ok(v) = rep.value(name.as_str())
                    && let ParamRole::Free { transform, .. } = compiled.mapping.roles[param_idx]
                {
                    let raw = transform.to_latent(v);
                    out[free_idx] = match transform {
                        BoundTransform::Box { .. } => raw.clamp(-12.0, 12.0),
                        BoundTransform::Lower(_) => raw.max(-15.0),
                        BoundTransform::Upper(_) => raw.min(15.0),
                        BoundTransform::Unconstrained => raw,
                    };
                }
            }
        };
        sync_phi(&current, &mut cur_phi);

        let mut cand_phi = vec![0.0_f64; p];
        for _ in 0..self.n_iter {
            for j in 0..p {
                let delta = self.step_size * 2.0f64.mul_add(rng.next_f64(), -1.0);
                let raw = cur_phi[j] + delta;
                let param_idx = compiled.mapping.free_to_param[j];
                cand_phi[j] = match compiled.mapping.roles[param_idx] {
                    ParamRole::Free {
                        transform: BoundTransform::Box { .. },
                        ..
                    } => raw.clamp(-20.0, 20.0),
                    ParamRole::Free {
                        transform: BoundTransform::Lower(_),
                        ..
                    } => raw.max(-25.0),
                    ParamRole::Free {
                        transform: BoundTransform::Upper(_),
                        ..
                    } => raw.min(25.0),
                    _ => raw,
                };
            }

            let Ok(cand_compiled) = compiled.with_initial_phi(&cand_phi) else {
                continue;
            };
            let Ok(cand_rep) = self.inner.solve(&cand_compiled, problem, scratch) else {
                continue;
            };
            total_nfev += cand_rep.nfev;
            total_njev += cand_rep.njev;
            total_niter += cand_rep.niter;
            let stopped = cand_rep.termination == TerminationReason::UserStopped;

            let de = cand_rep.objective_cost() - current.objective_cost();
            let accept = de <= 0.0 || rng.next_f64() < (-de / self.temperature).exp();
            if accept {
                sync_phi(&cand_rep, &mut cur_phi);
                if cand_rep.objective_cost().is_finite()
                    && cand_rep.objective_cost() < best.objective_cost()
                {
                    best = cand_rep.clone();
                }
                current = cand_rep;
            }
            if problem.record_history {
                hop_history.push(0.5 * best.objective_cost());
            }
            if stopped {
                best.termination = TerminationReason::UserStopped;
                break;
            }
        }

        best.nfev = total_nfev;
        best.njev = total_njev;
        best.niter = total_niter;
        if problem.record_history {
            best.cost_history = hop_history;
        }
        Ok(best)
    }
}
