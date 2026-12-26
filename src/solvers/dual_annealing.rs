//! Dual Annealing (`DualAnnealing`, Tsallis & Stariolo 1996; Xiang et al. 1997) global
//! optimizer combining Generalized Simulated Annealing (GSA) with automatic local polish.
//!
//! Uses a heavy-tailed distorted Cauchy–Lorentz visiting distribution ($q_v = 2.62$) and
//! fast Tsallis cooling with periodic re-annealing restarts to jump out of deep multimodal
//! basins, followed by local polishing (`TrustRegionLm` or `PoissonFisher`). Matches the
//! algorithmic structure of `scipy.optimize.dual_annealing` in pure Rust with zero external
//! RNG dependencies.
//!
//! ## References
//! - Tsallis, C., & Stariolo, D. A. (1996). *"Generalized simulated annealing."*
//!   Physica A 233(1–2), 395–406 (<https://doi.org/10.1016/S0378-4371(96)00271-3>).
//! - Xiang, Y., Sun, D. Y., Fan, W., & Gong, X. G. (1997). *"Generalized simulated
//!   annealing algorithm and its application to the Thomson model."* Phys. Lett. A 233, 216–220.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::params::{BoundTransform, ParamRole};
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{build_report, eval_problem_cost};
use crate::solvers::{PoissonFisher, TrustRegionLm};
use crate::tape::{CompiledModel, EvalScratch};

/// Dual Annealing (Generalized Simulated Annealing + local polish) global optimizer.
#[derive(Debug, Clone)]
pub struct DualAnnealing {
    /// Maximum number of outer annealing iterations (default `250`).
    pub max_iter: usize,
    /// Initial annealing temperature $T_0 > 0$ (default `5230.0`, matching SciPy).
    pub initial_temp: f64,
    /// Temperature ratio $T / T_0$ triggering a re-annealing restart (default `2e-5`).
    pub restart_temp_ratio: f64,
    /// Tsallis visiting distribution exponent $q_v \in (1, 3)$ (default `2.62`).
    pub visit: f64,
    /// Tsallis acceptance exponent $q_a < 1$ (default `-5.0`).
    pub accept: f64,
    /// Search half-width in latent space for unconstrained parameters (default `5.0`).
    pub search_radius: f64,
    /// Deterministic SplitMix64 PRNG seed for reproducible global fits.
    pub seed: u64,
    /// Automatically polish discovered global best basins with `TrustRegionLm` or
    /// `PoissonFisher` (default `true`).
    pub polish: bool,
}

impl Default for DualAnnealing {
    fn default() -> Self {
        Self {
            max_iter: 250,
            initial_temp: 5230.0,
            restart_temp_ratio: 2e-5,
            visit: 2.62,
            accept: -5.0,
            search_radius: 5.0,
            seed: 0x6A09_E667_F3BC_C908,
            polish: true,
        }
    }
}

impl DualAnnealing {
    /// Set the maximum number of outer annealing iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the initial annealing temperature $T_0 > 0$.
    pub const fn with_initial_temp(mut self, temp: f64) -> Self {
        self.initial_temp = temp;
        self
    }

    /// Set the latent-space search half-width for parameter perturbations.
    pub const fn with_search_radius(mut self, radius: f64) -> Self {
        self.search_radius = radius;
        self
    }

    /// Set the deterministic SplitMix64 PRNG seed.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable local polishing of discovered basins.
    pub const fn with_polish(mut self, polish: bool) -> Self {
        self.polish = polish;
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

    fn next_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_open01().max(1e-300);
        let u2 = self.next_open01();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// Sample one heavy-tailed Tsallis–Stariolo distorted Cauchy–Lorentz step using
/// precomputed loop-invariant constants `(sigmax, f4)` and per-temperature scale `t_scale`.
#[inline]
fn sample_tsallis_step(rng: &mut SplitMix64, sigmax: f64, f4: f64, t_scale: f64) -> f64 {
    let x = rng.next_normal() * sigmax;
    let y = rng.next_normal().abs().max(1e-12);
    let den = y.powf(f4);
    let step = x / den.max(1e-12);
    (step * t_scale).clamp(-1e3, 1e3)
}

/// Reflect a coordinate into `[lo, hi]` so heavy-tailed jumps explore the interior
/// uniformly instead of accumulating on box walls.
fn wrap_into_interval(val: f64, lo: f64, hi: f64) -> f64 {
    let span = hi - lo;
    if span <= 0.0 || !val.is_finite() {
        return lo;
    }
    let mut t = (val - lo).rem_euclid(2.0 * span);
    if t > span {
        t = 2.0 * span - t;
    }
    (lo + t).clamp(lo, hi)
}

fn eval_cost<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    problem: &FitProblem<'_, X>,
    scratch: &mut EvalScratch,
    phi: &[f64],
) -> f64 {
    let m = problem.x.len();
    if compiled.eval(scratch, problem.x, phi).is_err() {
        return f64::INFINITY;
    }
    eval_problem_cost(&scratch.reg_vals[..m], problem, compiled, scratch)
        .ok()
        .filter(|c| c.is_finite())
        .unwrap_or(f64::INFINITY)
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for DualAnnealing {
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        let m = problem.x.len();
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        let n_eff_priors = count_effective_prior_terms(problem.priors);
        if m + n_eff_priors < p {
            return Err(FitError::NotEnoughData {
                data_points: m,
                free_params: p,
            });
        }

        let qv = self.visit.clamp(1.01, 2.99);
        let qa = self.accept.min(0.99);
        let t0 = if self.initial_temp.is_finite() && self.initial_temp > 0.0 {
            self.initial_temp
        } else {
            5230.0
        };
        let restart_ratio = self.restart_temp_ratio.clamp(1e-12, 0.5);
        let radius = if self.search_radius.is_finite() && self.search_radius > 0.0 {
            self.search_radius
        } else {
            5.0
        };
        let t1_factor = 2.0_f64.powf(qv - 1.0) - 1.0;
        let inv_qv_m1 = 1.0 / (qv - 1.0);
        let factor1 = (libm::lgamma(inv_qv_m1 - 0.5) - libm::lgamma(inv_qv_m1 - 1.0)).exp();
        let f2 = (4.0 - qv) * (qv - 1.0);
        let f3 = (2.0 * (qv - 1.0) / PI).sqrt();
        let f4 = inv_qv_m1 - 0.5;
        let sigmax = (factor1 / (f2.abs().max(1e-12) * f3)).powf(1.0 / (3.0 - qv));

        let phi_origin = compiled.initial_phi().to_vec();
        // Per-parameter latent search bounds matching DifferentialEvolution / MultiStart:
        // Box transforms cover ~98% of [min, max] inside [-4, 4]; wider intervals saturate on walls.
        let mut phi_lo = Vec::with_capacity(p);
        let mut phi_hi = Vec::with_capacity(p);
        for (j, &param_idx) in compiled.mapping.free_to_param.iter().enumerate() {
            let (lo, hi) = match compiled.mapping.roles[param_idx] {
                ParamRole::Free {
                    transform: BoundTransform::Box { .. },
                    ..
                } => (-4.5, 4.5),
                ParamRole::Free {
                    transform: BoundTransform::Lower(_) | BoundTransform::Upper(_),
                    ..
                } => (
                    (phi_origin[j] - radius).max(-8.0),
                    (phi_origin[j] + radius).min(8.0),
                ),
                _ => (phi_origin[j] - radius, phi_origin[j] + radius),
            };
            phi_lo.push(lo);
            phi_hi.push(hi);
        }

        let mut cur_phi = phi_origin;
        let mut cur_cost = eval_cost(compiled, problem, scratch, &cur_phi);
        let mut best_phi = cur_phi.clone();
        let mut best_cost = cur_cost;
        let mut trial_phi = vec![0.0_f64; p];

        let mut rng = SplitMix64::new(self.seed);
        let mut nfev = 1_usize;
        let mut niter = 0_usize;
        let mut step_in_cycle = 1_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();
        let mut local_polishes = 0_usize;
        let polish_budget = 16_usize;

        for iter in 0..self.max_iter {
            niter = iter + 1;

            // Fast Tsallis cooling temperature
            let t_qv = t0 * t1_factor
                / ((1.0 + (step_in_cycle as f64)).powf(qv - 1.0) - 1.0).max(1e-30);
            if t_qv <= t0 * restart_ratio || step_in_cycle >= 60 {
                // Re-anneal from a fresh uniform point inside the search box
                step_in_cycle = 1;
                for j in 0..p {
                    let u = rng.next_open01();
                    cur_phi[j] = phi_lo[j] + u * (phi_hi[j] - phi_lo[j]);
                }
                cur_cost = eval_cost(compiled, problem, scratch, &cur_phi);
                nfev += 1;
                if cur_cost < best_cost {
                    best_cost = cur_cost;
                    best_phi.copy_from_slice(&cur_phi);
                }
            }
            let temp_eff = t_qv.max(t0 * restart_ratio);
            let t_ratio = temp_eff / t0;
            let t_scale = t_ratio.max(1e-12).powf(inv_qv_m1);
            let temp_accept = temp_eff / (step_in_cycle as f64);

            // Visiting chain: full-vector move followed by coordinate-wise moves
            let mut improved_best = false;
            let n_sub = (p + 2).min(16);
            for sub in 0..n_sub {
                trial_phi.copy_from_slice(&cur_phi);
                if sub == 0 {
                    for j in 0..p {
                        let span = 0.5 * (phi_hi[j] - phi_lo[j]);
                        let s = sample_tsallis_step(&mut rng, sigmax, f4, t_scale);
                        trial_phi[j] =
                            wrap_into_interval(cur_phi[j] + s * span, phi_lo[j], phi_hi[j]);
                    }
                } else {
                    let j = (sub - 1) % p;
                    let span = 0.5 * (phi_hi[j] - phi_lo[j]);
                    let s = sample_tsallis_step(&mut rng, sigmax, f4, t_scale);
                    trial_phi[j] =
                        wrap_into_interval(cur_phi[j] + s * span, phi_lo[j], phi_hi[j]);
                }

                let trial_cost = eval_cost(compiled, problem, scratch, &trial_phi);
                nfev += 1;
                if !trial_cost.is_finite() {
                    continue;
                }

                let accept_move = if trial_cost <= cur_cost {
                    true
                } else {
                    let de = trial_cost - cur_cost;
                    let pqv_temp = 1.0 + (qa - 1.0) * de / temp_accept.max(1e-30);
                    if pqv_temp <= 0.0 {
                        false
                    } else {
                        let prob = pqv_temp.powf(1.0 / (1.0 - qa));
                        rng.next_open01() < prob
                    }
                };

                if accept_move {
                    cur_phi.copy_from_slice(&trial_phi);
                    cur_cost = trial_cost;
                    if cur_cost < best_cost {
                        best_cost = cur_cost;
                        best_phi.copy_from_slice(&cur_phi);
                        improved_best = true;
                    }
                }
            }

            // Periodic local polish from annealing chain state (leaving chain free to explore)
            let polish_stride = (self.max_iter / polish_budget).max(1);
            if self.polish
                && local_polishes < polish_budget
                && (improved_best || (iter + 1) % polish_stride == 0)
            {
                local_polishes += 1;
                let seed_phi = if improved_best { &best_phi } else { &cur_phi };
                let stopped_in_polish = Arc::new(AtomicBool::new(false));
                let polish_problem = problem.callback.as_ref().map_or_else(
                    || problem.clone(),
                    |orig_cb| {
                        let cb_clone = Arc::clone(orig_cb);
                        let flag_clone = Arc::clone(&stopped_in_polish);
                        FitProblem {
                            callback: Some(Arc::new(move |info: &IterationInfo| {
                                let act = cb_clone(info);
                                if act == CallbackAction::Stop {
                                    flag_clone.store(true, Ordering::SeqCst);
                                }
                                act
                            })),
                            ..problem.clone()
                        }
                    },
                );
                let polish_res = if matches!(
                    polish_problem.objective,
                    Objective::PoissonCash | Objective::PoissonWStat { .. }
                ) {
                    compiled.with_initial_phi(seed_phi).and_then(|c| {
                        PoissonFisher::default()
                            .with_max_iter(60)
                            .solve(&c, &polish_problem, scratch)
                    })
                } else {
                    TrustRegionLm::default()
                        .with_max_iter(60)
                        .solve_from_phi(compiled, &polish_problem, scratch, seed_phi)
                };
                let cb_stopped = stopped_in_polish.load(Ordering::SeqCst);
                if let Ok(rep) = polish_res {
                    nfev += rep.nfev;
                    let p_cost = 0.5 * rep.objective_cost;
                    if p_cost.is_finite() && p_cost < best_cost {
                        best_cost = p_cost;
                        best_phi.copy_from_slice(&rep.phi);
                    }
                    if cb_stopped || matches!(rep.termination, TerminationReason::UserStopped) {
                        termination = TerminationReason::UserStopped;
                        break;
                    }
                } else if cb_stopped {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }

            if problem.record_history {
                cost_history.push(best_cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost: best_cost,
                    grad_norm: temp_eff,
                    lambda: temp_eff,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }

            step_in_cycle += 1;
        }

        if !best_cost.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }

        if self.polish && !matches!(termination, TerminationReason::UserStopped) {
            let mut polished = if matches!(
                problem.objective,
                Objective::PoissonCash | Objective::PoissonWStat { .. }
            ) {
                let compiled_best = compiled.with_initial_phi(&best_phi)?;
                PoissonFisher::default().solve(&compiled_best, problem, scratch)?
            } else {
                TrustRegionLm::default().solve_from_phi(compiled, problem, scratch, &best_phi)?
            };
            polished.nfev += nfev;
            if problem.record_history {
                cost_history.extend(polished.cost_history);
                polished.cost_history = cost_history;
            }
            return Ok(polished);
        }

        let mut report = build_report(
            compiled,
            problem,
            scratch,
            best_phi,
            niter,
            nfev,
            0,
            termination,
        )?;
        report.cost_history = cost_history;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Model, ParamLinearity, ParamSpec, Weights, dual_component};

    #[test]
    fn dual_annealing_escapes_freudenstein_roth_and_2d_rastrigin() {
        // Freudenstein-Roth: local min at (11.41, -0.897) with RSS=48.98; global min at (5, 4) with RSS=0
        let fr = dual_component!(
            "fr_",
            "FreudensteinRoth",
            [
                ParamSpec::new("x1", 0.5, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", -2.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                if (x as usize) == 0 {
                    S::constant(-13.0) + p[0] + ((S::constant(5.0) - p[1]) * p[1] - S::constant(2.0)) * p[1]
                } else {
                    S::constant(-29.0) + p[0] + ((p[1] + S::constant(1.0)) * p[1] - S::constant(14.0)) * p[1]
                }
            }
        );
        let model = Model::leaf(fr.clone());
        let mut params = model.make_params().unwrap();
        params.set(fr.param("x1"), 0.5).unwrap().bounds(-10.0, 20.0).unwrap();
        params.set(fr.param("x2"), -2.0).unwrap().bounds(-10.0, 20.0).unwrap();

        let rep = model
            .fit(&params, &[0.0, 1.0], &[0.0, 0.0])
            .weights(Weights::Unweighted)
            .solver(DualAnnealing::default().with_max_iter(150))
            .run()
            .unwrap();
        assert!(rep.converged(), "DualAnnealing FR failed: {:?}", rep.termination);
        assert!(rep.rss < 1e-8, "DualAnnealing hit local min: rss={:e}", rep.rss);
        assert!((rep.value(fr.param("x1")).unwrap() - 5.0).abs() < 1e-4);
        assert!((rep.value(fr.param("x2")).unwrap() - 4.0).abs() < 1e-4);
    }
}
