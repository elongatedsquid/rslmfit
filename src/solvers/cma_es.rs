//! Covariance Matrix Adaptation Evolution Strategy (`CmaEs`, Hansen 2016) global optimizer
//! with optional automatic local polish (`TrustRegionLm` or `PoissonFisher`).
//!
//! Learns the full parameter covariance matrix $C_k \in \mathbb{R}^{p \times p}$ online via
//! rank-1 + rank-$\mu$ updates and cumulative step-size adaptation (CSA), making it
//! invariant to arbitrary parameter rotations and ill-conditioned non-separable valleys where
//! axis-aligned global methods stall. Evaluates each generation in parallel across CPU cores
//! when the `parallel` Cargo feature is enabled.
//!
//! ## References
//! - Hansen, N. (2016). *"The CMA Evolution Strategy: A Tutorial."* arXiv:1604.00772
//!   (<https://doi.org/10.48550/arXiv.1604.00772>).

use std::f64::consts::TAU;

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{build_report, eval_problem_cost};
use crate::solvers::{PoissonFisher, TrustRegionLm};
use crate::tape::{CompiledModel, EvalScratch};

/// Covariance Matrix Adaptation Evolution Strategy (`CMA-ES`) global optimizer.
#[derive(Debug, Clone)]
pub struct CmaEs {
    /// Maximum number of CMA-ES generations (default `200`).
    pub max_generations: usize,
    /// Optional explicit offspring population size $\lambda \ge 4$.
    /// When `None`, uses Hansen's rule $\max(4 + \lfloor 3 \ln p \rfloor, 8)$.
    pub population_size: Option<usize>,
    /// Initial latent-space search standard deviation $\sigma_0 > 0$ (default `1.0`).
    pub initial_sigma: f64,
    /// Objective value spread stopping tolerance across a generation (default `1e-8`).
    pub tol: f64,
    /// Step-size stopping tolerance $\sigma \cdot \max_i D_i \le \text{xtol}$ (default `1e-8`).
    pub xtol: f64,
    /// Deterministic SplitMix64 PRNG seed for reproducible global fits.
    pub seed: u64,
    /// Automatically polish the best global solution with `TrustRegionLm` or
    /// `PoissonFisher` (default `true`).
    pub polish: bool,
}

impl Default for CmaEs {
    fn default() -> Self {
        Self {
            max_generations: 200,
            population_size: None,
            initial_sigma: 1.0,
            tol: 1e-8,
            xtol: 1e-8,
            seed: 0xD1B5_4A32_D192_ED03,
            polish: true,
        }
    }
}

impl CmaEs {
    /// Set the maximum number of evolutionary generations.
    pub const fn with_max_generations(mut self, gens: usize) -> Self {
        self.max_generations = gens;
        self
    }

    /// Set an explicit offspring population size $\lambda \ge 4$.
    pub const fn with_population_size(mut self, lambda: usize) -> Self {
        self.population_size = Some(lambda);
        self
    }

    /// Set the initial latent-space search standard deviation $\sigma_0 > 0$.
    pub const fn with_initial_sigma(mut self, sigma: f64) -> Self {
        self.initial_sigma = sigma;
        self
    }

    /// Set the deterministic SplitMix64 PRNG seed.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable automatic local polishing after global search.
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

fn eval_candidate_cost<X: Copy + Send + Sync + 'static>(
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

impl<X: Copy + Send + Sync + 'static> Solver<X> for CmaEs {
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

        let pf = p as f64;
        let lambda = self
            .population_size
            .unwrap_or_else(|| (4 + (3.0 * pf.ln()).floor() as usize).max(8))
            .max(4);
        let mu = (lambda / 2).max(1);

        // Log-recombination weights (Hansen 2016, Table 1)
        let mut weights: Vec<f64> = (0..mu)
            .map(|i| ((mu as f64) + 0.5).ln() - ((i + 1) as f64).ln())
            .collect();
        let w_sum: f64 = weights.iter().sum();
        for w in &mut weights {
            *w /= w_sum;
        }
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

        // Strategy parameters (Hansen 2016, Table 1)
        let c_sigma = (mu_eff + 2.0) / (pf + mu_eff + 5.0);
        let d_sigma =
            1.0 + 2.0 * (((mu_eff - 1.0) / (pf + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / pf) / (pf + 4.0 + 2.0 * mu_eff / pf);
        let c_1 = 2.0 / ((pf + 1.3).powi(2) + mu_eff);
        let c_mu = (1.0 - c_1)
            .min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((pf + 2.0).powi(2) + mu_eff));
        let chi_n = pf.sqrt() * (1.0 - 1.0 / (4.0 * pf) + 1.0 / (21.0 * pf * pf));

        let mut mean = DVector::from_column_slice(compiled.initial_phi());
        let mut sigma = if self.initial_sigma.is_finite() && self.initial_sigma > 0.0 {
            self.initial_sigma
        } else {
            1.0
        };
        let mut p_sigma = DVector::<f64>::zeros(p);
        let mut p_c = DVector::<f64>::zeros(p);
        let mut cov = DMatrix::<f64>::identity(p, p);
        let mut eig_b = DMatrix::<f64>::identity(p, p);
        let mut eig_d = DVector::<f64>::from_element(p, 1.0);
        let mut eig_inv_d = DVector::<f64>::from_element(p, 1.0);

        let mut best_phi = compiled.initial_phi().to_vec();
        let mut best_cost = eval_candidate_cost(compiled, problem, scratch, &best_phi);
        let mut nfev = 1_usize;
        let mut niter = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();
        let mut rng = SplitMix64::new(self.seed);

        let eig_period = (1.0 / (10.0 * pf * (c_1 + c_mu)).max(1e-6))
            .floor()
            .max(1.0) as usize;
        let mut gens_since_eig = 0_usize;

        let mut x_pop: Vec<Vec<f64>> = vec![vec![0.0; p]; lambda];
        let mut costs: Vec<f64> = vec![0.0; lambda];
        let mut order: Vec<usize> = (0..lambda).collect();
        let mut dz_buf = DVector::<f64>::zeros(p);
        let mut y_k_buf = DVector::<f64>::zeros(p);
        let mut old_mean = DVector::<f64>::zeros(p);
        let mut y_w = DVector::<f64>::zeros(p);
        let mut step_k_buf = DVector::<f64>::zeros(p);
        let mut tmp_p1 = DVector::<f64>::zeros(p);
        let mut tmp_p2 = DVector::<f64>::zeros(p);

        for generation in 0..self.max_generations {
            niter = generation + 1;

            // Sample lambda offspring: x_k = mean + sigma * B * D * z_k (zero per-gen alloc)
            for cand in &mut x_pop {
                for j in 0..p {
                    dz_buf[j] = eig_d[j] * rng.next_normal();
                }
                eig_b.mul_to(&dz_buf, &mut y_k_buf);
                for j in 0..p {
                    cand[j] = (mean[j] + sigma * y_k_buf[j]).clamp(-30.0, 30.0);
                }
            }

            // Use rayon only when evaluation workload exceeds thread-pool dispatch overhead
            #[cfg(feature = "parallel")]
            let use_par = lambda * m >= 512;
            #[cfg(feature = "parallel")]
            if use_par {
                use rayon::prelude::*;
                x_pop
                    .par_iter()
                    .zip(costs.par_iter_mut())
                    .for_each_init(
                        || EvalScratch::new(compiled, m),
                        |local_scratch, (cand, c_out)| {
                            *c_out = eval_candidate_cost(compiled, problem, local_scratch, cand);
                        },
                    );
            } else {
                for (cand, c_out) in x_pop.iter().zip(costs.iter_mut()) {
                    *c_out = eval_candidate_cost(compiled, problem, scratch, cand);
                }
            }
            #[cfg(not(feature = "parallel"))]
            for (cand, c_out) in x_pop.iter().zip(costs.iter_mut()) {
                *c_out = eval_candidate_cost(compiled, problem, scratch, cand);
            }
            nfev += lambda;

            for (slot, item) in order.iter_mut().enumerate() {
                *item = slot;
            }
            order.sort_by(|&a, &b| costs[a].total_cmp(&costs[b]));

            let best_gen_idx = order[0];
            let best_gen_cost = costs[best_gen_idx];
            if best_gen_cost < best_cost {
                best_cost = best_gen_cost;
                best_phi.copy_from_slice(&x_pop[best_gen_idx]);
            }

            if problem.record_history {
                cost_history.push(best_cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost: best_cost,
                    grad_norm: sigma * eig_d.amax(),
                    lambda: sigma,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }

            if !best_gen_cost.is_finite() {
                sigma = (sigma * 0.5).max(1e-12);
                continue;
            }

            // Recombine top mu parents relative to old_mean (Hansen 2016, Eq. 39–40)
            old_mean.copy_from(&mean);
            let inv_sigma = 1.0 / sigma.max(1e-30);
            y_w.fill(0.0);
            for (rank, &idx) in order.iter().take(mu).enumerate() {
                let w = weights[rank];
                for j in 0..p {
                    y_w[j] += w * (x_pop[idx][j] - old_mean[j]) * inv_sigma;
                }
            }
            for j in 0..p {
                mean[j] = old_mean[j] + sigma * y_w[j];
            }

            // Cumulative step-size adaptation (CSA): p_sigma <- (1 - c_sigma) p_sigma + sqrt(...) C^{-1/2} y_w
            eig_b.tr_mul_to(&y_w, &mut tmp_p1);
            for j in 0..p {
                tmp_p1[j] *= eig_inv_d[j];
            }
            eig_b.mul_to(&tmp_p1, &mut tmp_p2);
            let c_s_scale = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
            for j in 0..p {
                p_sigma[j] = (1.0 - c_sigma) * p_sigma[j] + c_s_scale * tmp_p2[j];
            }
            let ps_norm = p_sigma.norm();

            // Stall indicator h_sigma
            let decay = 1.0 - (1.0 - c_sigma).powi((2 * niter) as i32);
            let h_sigma = if ps_norm / decay.max(1e-12).sqrt() < (1.4 + 2.0 / (pf + 1.0)) * chi_n {
                1.0
            } else {
                0.0
            };

            // Evolution path p_c
            let c_c_scale = h_sigma * (c_c * (2.0 - c_c) * mu_eff).sqrt();
            for j in 0..p {
                p_c[j] = (1.0 - c_c) * p_c[j] + c_c_scale * y_w[j];
            }

            // Rank-1 and rank-mu covariance matrix update (in-place, using old_mean per Hansen 2016 Eq. 40)
            let delta_h = (1.0 - h_sigma) * c_c * (2.0 - c_c);
            let old_factor = (1.0 - c_1 - c_mu + c_1 * delta_h).max(0.0);
            cov *= old_factor;
            for r in 0..p {
                for c in 0..=r {
                    let v = cov[(r, c)] + c_1 * p_c[r] * p_c[c];
                    cov[(r, c)] = v;
                    cov[(c, r)] = v;
                }
            }
            for (rank, &idx) in order.iter().take(mu).enumerate() {
                let cw = c_mu * weights[rank];
                for j in 0..p {
                    step_k_buf[j] = (x_pop[idx][j] - old_mean[j]) * inv_sigma;
                }
                for r in 0..p {
                    for c in 0..=r {
                        let v = cov[(r, c)] + cw * step_k_buf[r] * step_k_buf[c];
                        cov[(r, c)] = v;
                        cov[(c, r)] = v;
                    }
                }
            }

            // Update step size sigma
            let exp_arg = ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).clamp(-2.0, 2.0);
            sigma = (sigma * exp_arg.exp()).clamp(1e-15, 1e6);

            // Refresh eigendecomposition C = B D^2 B^T periodically
            gens_since_eig += 1;
            if gens_since_eig >= eig_period {
                gens_since_eig = 0;
                if cov.iter().all(|v| v.is_finite()) {
                    let eig = cov.clone().symmetric_eigen();
                    eig_b = eig.eigenvectors;
                    for j in 0..p {
                        let d_j = eig.eigenvalues[j].clamp(1e-16, 1e16).sqrt();
                        eig_d[j] = d_j;
                        eig_inv_d[j] = 1.0 / d_j;
                    }
                } else {
                    cov = DMatrix::identity(p, p);
                    eig_b = DMatrix::identity(p, p);
                    eig_d.fill(1.0);
                    eig_inv_d.fill(1.0);
                }
            }

            // Stopping criteria: step size or generation cost spread
            if sigma * eig_d.amax() <= self.xtol {
                termination = TerminationReason::StepTolerance;
                break;
            }
            let worst_parent_cost = costs[order[mu - 1]];
            if worst_parent_cost.is_finite()
                && (worst_parent_cost - best_gen_cost) <= self.tol * best_gen_cost.abs().max(1.0)
                && generation >= 5
            {
                termination = TerminationReason::CostTolerance;
                break;
            }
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
    fn cma_es_escapes_2d_rastrigin_and_rotated_rosenbrock() {
        // 2D Rastrigin in least-squares form: r_j = sqrt(x_j^2 + 10*(1 - cos(2*pi*x_j)))
        // Global minimum at (0, 0) with RSS = 0; surrounded by deep local minima at (+/-1, +/-1).
        let rast = dual_component!(
            "ra_",
            "Rastrigin2D",
            [
                ParamSpec::new("x1", 2.7, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", -2.4, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let j = x as usize;
                let v = p[j];
                let term = v * v + S::constant(10.0) * (S::constant(1.0) - (S::constant(TAU) * v).cos());
                (term + S::constant(1e-18)).sqrt()
            }
        );
        let model = Model::leaf(rast.clone());
        let mut params = model.make_params().unwrap();
        params.set(rast.param("x1"), 2.7).unwrap().bounds(-4.0, 4.0).unwrap();
        params.set(rast.param("x2"), -2.4).unwrap().bounds(-4.0, 4.0).unwrap();

        let rep = model
            .fit(&params, &[0.0, 1.0], &[0.0, 0.0])
            .weights(Weights::Unweighted)
            .solver(CmaEs::default().with_max_generations(120).with_initial_sigma(1.2))
            .run()
            .unwrap();
        assert!(rep.converged(), "CmaEs Rastrigin failed: {:?}", rep.termination);
        assert!(rep.value(rast.param("x1")).unwrap().abs() < 1e-4);
        assert!(rep.value(rast.param("x2")).unwrap().abs() < 1e-4);

        // 45-degree rotated Rosenbrock (strong off-diagonal correlation)
        let rot = dual_component!(
            "rr_",
            "RotatedRosenbrock",
            [
                ParamSpec::new("u1", -1.5, ParamLinearity::Nonlinear),
                ParamSpec::new("u2", 1.5, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let c = S::constant(std::f64::consts::FRAC_1_SQRT_2);
                let x1 = c * (p[0] - p[1]);
                let x2 = c * (p[0] + p[1]);
                if (x as usize) == 0 {
                    S::constant(10.0) * (x2 - x1 * x1)
                } else {
                    S::constant(1.0) - x1
                }
            }
        );
        let rmod = Model::leaf(rot);
        let rparams = rmod.make_params().unwrap();
        let rrep = rmod
            .fit(&rparams, &[0.0, 1.0], &[0.0, 0.0])
            .weights(Weights::Unweighted)
            .solver(CmaEs::default().with_max_generations(100))
            .run()
            .unwrap();
        assert!(rrep.converged());
        assert!(rrep.rss < 1e-10, "rotated rosenbrock rss={:e}", rrep.rss);
    }
}
