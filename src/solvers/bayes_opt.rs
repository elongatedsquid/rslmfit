//! Gaussian-Process Surrogate Bayesian Optimization (`BayesOpt`) global solver with
//! optional automatic local polish (`TrustRegionLm` or `PoissonFisher`).
//!
//! Designed for **expensive forward models** (stiff ODEs, spatial PDEs, heavy simulations)
//! where evolutionary methods burn thousands of evaluations. Initializes a space-filling
//! Halton design in normalized latent coordinates, fits a Matérn-5/2 Gaussian Process
//! surrogate to log-compressed standardized objective values via Cholesky marginal
//! log-likelihood, selects each next evaluation by optimizing **Expected Improvement (EI)**
//! or **Lower Confidence Bound (LCB)**, and polishes the discovered global basin with a
//! local solver.
//!
//! ## References
//! - Jones, D. R., Schonlau, M., & Welch, W. J. (1998). *"Efficient global optimization of
//!   expensive black-box functions."* J. Glob. Optim. 13(4), 455–492
//!   (<https://doi.org/10.1023/A:1008306431147>).
//! - Snoek, J., Larochelle, H., & Adams, R. P. (2012). *"Practical Bayesian optimization of
//!   machine learning algorithms."* NeurIPS 25, 2951–2959.

use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use nalgebra::{Cholesky, DMatrix, DVector};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::params::{BoundTransform, ParamRole};
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{build_report, eval_problem_cost};
use crate::solvers::{PoissonFisher, TrustRegionLm};
use crate::special;
use crate::tape::{CompiledModel, EvalScratch};

const SQRT_5: f64 = 2.236_067_977_499_79;
const PRIMES: [usize; 32] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
    97, 101, 103, 107, 109, 113, 127, 131,
];

/// Acquisition function guiding sequential evaluation in [`BayesOpt`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Acquisition {
    /// Expected Improvement $\text{EI}(u) = \mathbb{E}[\max(0, y_{\text{best}} - \hat{y}(u))]$
    /// with exploration jitter `xi >= 0` (default `0.01`).
    ExpectedImprovement {
        /// Exploration-exploitation jitter parameter $\xi \ge 0$ (default `0.01`).
        xi: f64,
    },
    /// Lower Confidence Bound $\text{LCB}(u) = \mu(u) - \kappa \sigma(u)$ with $\kappa > 0$
    /// (default `2.0`).
    LowerConfidenceBound {
        /// Exploration weight $\kappa > 0$ (default `2.0`).
        kappa: f64,
    },
}

impl Default for Acquisition {
    fn default() -> Self {
        Self::ExpectedImprovement { xi: 0.01 }
    }
}

/// Gaussian-Process surrogate Bayesian Optimization (`BayesOpt`) global solver.
#[derive(Debug, Clone)]
pub struct BayesOpt {
    /// Number of initial space-filling design evaluations (default `12`; raised to at least `p + 2`).
    pub n_initial: usize,
    /// Number of sequential GP-surrogate guided evaluations (default `30`).
    pub n_iter: usize,
    /// Acquisition function ([`Acquisition::ExpectedImprovement`] or [`Acquisition::LowerConfidenceBound`]).
    pub acquisition: Acquisition,
    /// Number of surrogate acquisition candidates evaluated per iteration (default `512`).
    pub n_candidates: usize,
    /// Latent-space search half-width for unconstrained parameters (default `5.0`).
    pub search_radius: f64,
    /// Deterministic SplitMix64 PRNG seed.
    pub seed: u64,
    /// Automatically polish the best global point with `TrustRegionLm` or
    /// `PoissonFisher` (default `true`).
    pub polish: bool,
}

impl Default for BayesOpt {
    fn default() -> Self {
        Self {
            n_initial: 12,
            n_iter: 30,
            acquisition: Acquisition::default(),
            n_candidates: 512,
            search_radius: 5.0,
            seed: 0xBB67_AE85_84CA_A73B,
            polish: true,
        }
    }
}

impl BayesOpt {
    /// Set the number of initial space-filling evaluations.
    pub const fn with_n_initial(mut self, n_initial: usize) -> Self {
        self.n_initial = n_initial;
        self
    }

    /// Set the number of sequential Bayesian optimization iterations.
    pub const fn with_n_iter(mut self, n_iter: usize) -> Self {
        self.n_iter = n_iter;
        self
    }

    /// Select the acquisition function.
    pub const fn with_acquisition(mut self, acquisition: Acquisition) -> Self {
        self.acquisition = acquisition;
        self
    }

    /// Set the latent-space search half-width for unconstrained parameters.
    pub const fn with_search_radius(mut self, radius: f64) -> Self {
        self.search_radius = radius;
        self
    }

    /// Set the deterministic PRNG seed.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable local polishing of the best discovered basin.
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

/// Van der Corput radical inverse for low-discrepancy Halton quasi-random sequences.
fn halton(mut index: usize, base: usize) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let b = base as f64;
    while index > 0 {
        f /= b;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}

/// Isotropic Matérn-5/2 correlation kernel from pre-scaled $s = \sqrt{5} \|u - v\|_2 / \ell$.
#[inline]
fn matern52_from_s(s: f64) -> f64 {
    (1.0 + s + (s * s) * (1.0 / 3.0)) * (-s).exp()
}

/// Isotropic Matérn-5/2 correlation kernel $k(u, v)$ using precomputed `sqrt5_over_ell = sqrt(5) / ell`.
#[inline]
fn matern52_corr_scaled(u: &[f64], v: &[f64], sqrt5_over_ell: f64) -> f64 {
    let mut sq = 0.0_f64;
    for (&ui, &vi) in u.iter().zip(v.iter()) {
        let d = ui - vi;
        sq += d * d;
    }
    matern52_from_s(sqrt5_over_ell * sq.sqrt())
}

/// Standard normal PDF $\phi(z)$ and CDF $\Phi(z)$.
#[inline]
fn std_normal_pdf_cdf(z: f64) -> (f64, f64) {
    let pdf = (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
    let cdf = 0.5 * special::erfc(-z * FRAC_1_SQRT_2);
    (pdf, cdf)
}

/// Runtime-$p$ Matérn-5/2 GP surrogate fitted to standardized log-compressed costs.
struct Matern52Surrogate {
    xs_flat: Vec<f64>,
    dim: usize,
    n_obs: usize,
    l_mat: DMatrix<f64>,
    alpha: DVector<f64>,
    sqrt5_over_ell: f64,
    sigma_f2: f64,
    y_best: f64,
}

impl Matern52Surrogate {
    fn fit(xs_flat: &[f64], dim: usize, raw_costs: &[f64]) -> Option<Self> {
        let n = raw_costs.len();
        if n < 2 || dim == 0 || xs_flat.len() != n * dim {
            return None;
        }
        // Affine-invariant log-compression: ((c - c_min) / (0.1 * spread)).ln_1p()
        // compresses huge dynamic ranges (1e-8 .. 1e8) smoothly without creating a
        // sharp cusp at c_min, and is invariant to positive rescaling or negative shifts
        // (e.g. PoissonCash).
        let c_min = raw_costs
            .iter()
            .copied()
            .filter(|c| c.is_finite())
            .fold(f64::INFINITY, f64::min);
        if !c_min.is_finite() {
            return None;
        }
        let mut finite_sorted: Vec<f64> = raw_costs
            .iter()
            .copied()
            .filter(|c| c.is_finite())
            .collect();
        finite_sorted.sort_by(f64::total_cmp);
        let c_med = finite_sorted[finite_sorted.len() / 2];
        let c_q75 = finite_sorted[(3 * finite_sorted.len()) / 4];
        let spread = (c_med - c_min).max(c_q75 - c_min).max(1e-12);
        let inv_scale = 10.0 / spread;

        let transform = |c: f64| -> f64 { ((c - c_min).max(0.0) * inv_scale).ln_1p() };
        let max_finite_log = finite_sorted.last().copied().map_or(0.0, transform);
        let log_y: Vec<f64> = raw_costs
            .iter()
            .map(|&c| {
                if c.is_finite() {
                    transform(c)
                } else {
                    max_finite_log + 2.0
                }
            })
            .collect();
        let mean = log_y.iter().sum::<f64>() / (n as f64);
        let var = log_y.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n as f64);
        let std = var.sqrt().max(1e-6);
        let y_std = DVector::from_iterator(n, log_y.iter().map(|&v| (v - mean) / std));
        let y_best = y_std.iter().copied().fold(f64::INFINITY, f64::min);

        // Precompute upper-triangular pairwise Euclidean distances ONCE across all 7 length-scale trials
        let mut pair_dist = vec![0.0_f64; n * n];
        for i in 0..n {
            let xi = &xs_flat[i * dim..(i + 1) * dim];
            for j in (i + 1)..n {
                let xj = &xs_flat[j * dim..(j + 1) * dim];
                let mut sq = 0.0_f64;
                for (&a, &b) in xi.iter().zip(xj.iter()) {
                    let d = a - b;
                    sq += d * d;
                }
                pair_dist[i * n + j] = sq.sqrt();
            }
        }

        // Select length-scale ell by exact profiled Cholesky marginal log-likelihood
        type GpFitState = (Cholesky<f64, nalgebra::Dyn>, DVector<f64>, f64, f64);
        let noise = 1e-4_f64;
        let ell_grid = [0.08_f64, 0.15, 0.28, 0.5, 0.9, 1.6, 3.0];
        let mut best_nlml = f64::INFINITY;
        let mut best_state: Option<GpFitState> = None;

        for &ell in &ell_grid {
            let s5_inv_ell = SQRT_5 / ell;
            let mut k_mat = DMatrix::<f64>::zeros(n, n);
            for i in 0..n {
                k_mat[(i, i)] = 1.0 + noise;
                let row_off = i * n;
                for j in (i + 1)..n {
                    let kij = matern52_from_s(s5_inv_ell * pair_dist[row_off + j]);
                    k_mat[(i, j)] = kij;
                    k_mat[(j, i)] = kij;
                }
            }
            if let Some(chol) = Cholesky::new(k_mat) {
                let alpha = chol.solve(&y_std);
                let quad = y_std.dot(&alpha);
                if !quad.is_finite() || quad <= 0.0 {
                    continue;
                }
                let sigma_f2 = (quad / (n as f64)).max(1e-6);
                let l_dirty = chol.l_dirty();
                let mut log_det = 0.0_f64;
                for i in 0..n {
                    log_det += 2.0 * l_dirty[(i, i)].ln();
                }
                let nlml = 0.5 * ((n as f64) * sigma_f2.ln() + log_det);
                if nlml.is_finite() && nlml < best_nlml {
                    best_nlml = nlml;
                    best_state = Some((chol, alpha, ell, sigma_f2));
                }
            }
        }

        let (chol, alpha, ell, sigma_f2) = best_state?;
        let l_mat = chol.l();
        Some(Self {
            xs_flat: xs_flat.to_vec(),
            dim,
            n_obs: n,
            l_mat,
            alpha,
            sqrt5_over_ell: SQRT_5 / ell.max(1e-6),
            sigma_f2,
            y_best,
        })
    }

    /// Predict posterior `(mean, std)` at normalized coordinate `u in [0, 1]^p`,
    /// reusing caller-provided `k_buf` to avoid per-candidate heap allocations.
    fn predict_into(&self, u: &[f64], k_buf: &mut DVector<f64>) -> (f64, f64) {
        for i in 0..self.n_obs {
            let xi = &self.xs_flat[i * self.dim..(i + 1) * self.dim];
            k_buf[i] = matern52_corr_scaled(u, xi, self.sqrt5_over_ell);
        }
        let mu = k_buf.dot(&self.alpha);
        // In-place forward substitution L v = k_star (overwrites k_buf with v)
        let ok = self.l_mat.solve_lower_triangular_mut(k_buf);
        let v_norm_sq = if ok { k_buf.norm_squared() } else { 0.0 };
        let var = (self.sigma_f2 * (1.0 - v_norm_sq).max(0.0)).max(0.0);
        (mu, var.sqrt())
    }

    /// Score candidate `u` (higher score is better to evaluate next).
    fn acquisition_score_into(&self, u: &[f64], acq: Acquisition, k_buf: &mut DVector<f64>) -> f64 {
        let (mu, sigma) = self.predict_into(u, k_buf);
        match acq {
            Acquisition::ExpectedImprovement { xi } => {
                let xi = xi.max(0.0);
                if sigma <= 1e-12 {
                    return (self.y_best - mu - xi).max(0.0);
                }
                let imp = self.y_best - mu - xi;
                let z = imp / sigma;
                let (pdf, cdf) = std_normal_pdf_cdf(z);
                (imp * cdf + sigma * pdf).max(0.0)
            }
            Acquisition::LowerConfidenceBound { kappa } => {
                // Maximize negative LCB = kappa * sigma - mu
                kappa.max(0.0) * sigma - mu
            }
        }
    }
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

impl<X: Copy + Send + Sync + 'static> Solver<X> for BayesOpt {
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

        let radius = if self.search_radius.is_finite() && self.search_radius > 0.0 {
            self.search_radius
        } else {
            5.0
        };
        let phi0 = compiled.initial_phi().to_vec();
        // For Box-bounded parameters, work directly in normalized physical coordinates [0, 1]
        // (via sigmoid/logit) so Halton points and the Matérn-5/2 GP kernel are uniform across
        // the physical box rather than compressed by the logit transform.
        let mut is_box: Vec<bool> = Vec::with_capacity(p);
        let mut phi_lo = Vec::with_capacity(p);
        let mut phi_hi = Vec::with_capacity(p);
        for (j, &param_idx) in compiled.mapping.free_to_param.iter().enumerate() {
            match compiled.mapping.roles[param_idx] {
                ParamRole::Free {
                    transform: BoundTransform::Box { .. },
                    ..
                } => {
                    is_box.push(true);
                    phi_lo.push(-4.5);
                    phi_hi.push(4.5);
                }
                ParamRole::Free {
                    transform: BoundTransform::Lower(_) | BoundTransform::Upper(_),
                    ..
                } => {
                    is_box.push(false);
                    phi_lo.push((phi0[j] - radius).max(-8.0));
                    phi_hi.push((phi0[j] + radius).min(8.0));
                }
                _ => {
                    is_box.push(false);
                    phi_lo.push(phi0[j] - radius);
                    phi_hi.push(phi0[j] + radius);
                }
            }
        }

        let u_to_phi = |u: &[f64]| -> Vec<f64> {
            (0..p)
                .map(|j| {
                    let uj = u[j].clamp(0.0, 1.0);
                    if is_box[j] {
                        let s = uj.clamp(1e-6, 1.0 - 1e-6);
                        (s / (1.0 - s)).ln()
                    } else {
                        phi_lo[j] + uj * (phi_hi[j] - phi_lo[j])
                    }
                })
                .collect()
        };
        let phi_to_u = |phi: &[f64]| -> Vec<f64> {
            (0..p)
                .map(|j| {
                    if is_box[j] {
                        let z = phi[j];
                        let s = if z >= 0.0 {
                            1.0 / (1.0 + (-z).exp())
                        } else {
                            let ez = z.exp();
                            ez / (1.0 + ez)
                        };
                        s.clamp(0.0, 1.0)
                    } else {
                        let span = (phi_hi[j] - phi_lo[j]).max(1e-12);
                        ((phi[j] - phi_lo[j]) / span).clamp(0.0, 1.0)
                    }
                })
                .collect()
        };

        let n_init = self.n_initial.max(p + 2);
        let n_cands = self.n_candidates.max(64);
        let mut rng = SplitMix64::new(self.seed);

        // 1. Initial space-filling design (start 0 = caller's initial guess, 1..n_init = Halton)
        let total_cap = n_init + self.n_iter + 1;
        let mut obs_u_flat: Vec<f64> = Vec::with_capacity(total_cap * p);
        let mut obs_phi: Vec<Vec<f64>> = Vec::with_capacity(total_cap);
        let mut obs_cost: Vec<f64> = Vec::with_capacity(total_cap);

        obs_u_flat.extend_from_slice(&phi_to_u(&phi0));
        obs_phi.push(phi0);
        let mut tmp_u = vec![0.0_f64; p];
        for i in 1..n_init {
            for (j, uj) in tmp_u.iter_mut().enumerate() {
                *uj = if j < PRIMES.len() {
                    halton(i, PRIMES[j])
                } else {
                    rng.next_open01()
                };
            }
            let phi = u_to_phi(&tmp_u);
            obs_u_flat.extend_from_slice(&tmp_u);
            obs_phi.push(phi);
        }

        #[cfg(feature = "parallel")]
        let init_costs: Vec<f64> = {
            use rayon::prelude::*;
            obs_phi
                .par_iter()
                .map_init(
                    || EvalScratch::new(compiled, m),
                    |local_scratch, phi| eval_cost(compiled, problem, local_scratch, phi),
                )
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let init_costs: Vec<f64> = obs_phi
            .iter()
            .map(|phi| eval_cost(compiled, problem, scratch, phi))
            .collect();
        obs_cost.extend(init_costs);

        let mut nfev = obs_cost.len();
        let mut best_idx = obs_cost
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        let mut best_cost = obs_cost[best_idx];
        let mut best_phi = obs_phi[best_idx].clone();
        let mut niter = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();
        if problem.record_history {
            cost_history.push(best_cost);
        }

        // Reusable flat candidate buffer: avoids n_iter * n_cands heap allocations
        let mut cands_flat = vec![0.0_f64; n_cands * p];
        let mut refine_u = vec![0.0_f64; p];
        let mut best_cand_u = vec![0.0_f64; p];

        // 2. Sequential GP-surrogate Bayesian Optimization loop
        for step in 0..self.n_iter {
            niter = step + 1;

            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost: best_cost,
                    grad_norm: 0.0,
                    lambda: 0.0,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }

            // Generate half global random + half local Gaussian candidates around best_u
            let best_u = &obs_u_flat[best_idx * p..(best_idx + 1) * p];
            let n_global = n_cands / 2;
            for k in 0..n_global {
                let row = &mut cands_flat[k * p..(k + 1) * p];
                for uj in row {
                    *uj = rng.next_open01();
                }
            }
            for k in n_global..n_cands {
                let sigma_loc = if k % 2 == 0 { 0.08 } else { 0.22 };
                let row = &mut cands_flat[k * p..(k + 1) * p];
                for j in 0..p {
                    row[j] = (best_u[j] + sigma_loc * rng.next_normal()).clamp(0.0, 1.0);
                }
            }

            if let Some(gp) = Matern52Surrogate::fit(&obs_u_flat, p, &obs_cost) {
                let n_obs = obs_cost.len();
                #[cfg(feature = "parallel")]
                let (best_cand_idx, mut best_score) = if n_cands * n_obs >= 8192 {
                    use rayon::prelude::*;
                    (0..n_cands)
                        .into_par_iter()
                        .map_init(
                            || DVector::<f64>::zeros(n_obs),
                            |k_buf, idx| {
                                let u = &cands_flat[idx * p..(idx + 1) * p];
                                (idx, gp.acquisition_score_into(u, self.acquisition, k_buf))
                            },
                        )
                        .reduce(
                            || (0, f64::NEG_INFINITY),
                            |a, b| if b.1 > a.1 { b } else { a },
                        )
                } else {
                    let mut k_buf = DVector::<f64>::zeros(n_obs);
                    (0..n_cands)
                        .map(|idx| {
                            let u = &cands_flat[idx * p..(idx + 1) * p];
                            (
                                idx,
                                gp.acquisition_score_into(u, self.acquisition, &mut k_buf),
                            )
                        })
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .unwrap_or((0, f64::NEG_INFINITY))
                };
                #[cfg(not(feature = "parallel"))]
                let (best_cand_idx, mut best_score) = {
                    let mut k_buf = DVector::<f64>::zeros(n_obs);
                    (0..n_cands)
                        .map(|idx| {
                            let u = &cands_flat[idx * p..(idx + 1) * p];
                            (
                                idx,
                                gp.acquisition_score_into(u, self.acquisition, &mut k_buf),
                            )
                        })
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .unwrap_or((0, f64::NEG_INFINITY))
                };
                best_cand_u.copy_from_slice(&cands_flat[best_cand_idx * p..(best_cand_idx + 1) * p]);

                // Cheap local refinement of the winning acquisition peak (32 local probes, 0 model evals)
                let mut k_buf = DVector::<f64>::zeros(n_obs);
                for _ in 0..32 {
                    for j in 0..p {
                        refine_u[j] = (best_cand_u[j] + 0.03 * rng.next_normal()).clamp(0.0, 1.0);
                    }
                    let sc = gp.acquisition_score_into(&refine_u, self.acquisition, &mut k_buf);
                    if sc > best_score {
                        best_score = sc;
                        best_cand_u.copy_from_slice(&refine_u);
                    }
                }
            } else {
                best_cand_u.copy_from_slice(&cands_flat[..p]);
            }

            let next_phi = u_to_phi(&best_cand_u);
            let next_cost = eval_cost(compiled, problem, scratch, &next_phi);
            nfev += 1;

            obs_u_flat.extend_from_slice(&best_cand_u);
            obs_phi.push(next_phi);
            obs_cost.push(next_cost);
            if next_cost < best_cost {
                best_cost = next_cost;
                best_idx = obs_cost.len() - 1;
                best_phi.copy_from_slice(&obs_phi[best_idx]);
            }
            if problem.record_history {
                cost_history.push(best_cost);
            }
        }

        if !best_cost.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }

        // Standard GP-BO final recommendation: evaluate the minimum of the final GP
        // posterior mean mu(u), which interpolates between observations to refine the
        // best predicted valley before optional local polishing.
        if !matches!(termination, TerminationReason::UserStopped)
            && let Some(gp) = Matern52Surrogate::fit(&obs_u_flat, p, &obs_cost)
        {
            let n_obs = obs_cost.len();
            let mut k_buf = DVector::<f64>::zeros(n_obs);
            let mut best_mu = f64::INFINITY;
            let mut found_mu = false;
            let best_u = &obs_u_flat[best_idx * p..(best_idx + 1) * p];
            for k in 0..n_cands {
                if k < n_cands / 2 {
                    for uj in &mut refine_u {
                        *uj = rng.next_open01();
                    }
                } else {
                    let sigma_loc = if k % 2 == 0 { 0.08 } else { 0.25 };
                    for j in 0..p {
                        refine_u[j] = (best_u[j] + sigma_loc * rng.next_normal()).clamp(0.0, 1.0);
                    }
                }
                let (mu, _) = gp.predict_into(&refine_u, &mut k_buf);
                if mu.is_finite() && mu < best_mu {
                    best_mu = mu;
                    best_cand_u.copy_from_slice(&refine_u);
                    found_mu = true;
                }
            }
            if found_mu {
                let mu_phi = u_to_phi(&best_cand_u);
                let mu_cost = eval_cost(compiled, problem, scratch, &mu_phi);
                nfev += 1;
                obs_u_flat.extend_from_slice(&best_cand_u);
                obs_phi.push(mu_phi);
                obs_cost.push(mu_cost);
                if mu_cost < best_cost {
                    best_cost = mu_cost;
                    best_idx = obs_cost.len() - 1;
                    best_phi.copy_from_slice(&obs_phi[best_idx]);
                }
                if problem.record_history {
                    cost_history.push(best_cost);
                }
            }
        }

        if self.polish && !matches!(termination, TerminationReason::UserStopped) {
            // Polish up to 4 well-separated top basins discovered by the GP surrogate:
            // up to 3 local basins (separated by >= 0.1*sqrt(p)) plus 1 distant basin
            // (separated by >= 0.25*sqrt(p) from the best point) so neither closely-spaced
            // multimodal lattices (Rastrigin) nor far-away narrow valleys (Freudenstein-Roth)
            // are shadowed by a wide local trap.
            let mut order: Vec<usize> = (0..obs_cost.len())
                .filter(|&i| obs_cost[i].is_finite())
                .collect();
            order.sort_by(|&a, &b| obs_cost[a].total_cmp(&obs_cost[b]));

            let dist_sq = |a: usize, b: usize| -> f64 {
                let ua = &obs_u_flat[a * p..(a + 1) * p];
                let ub = &obs_u_flat[b * p..(b + 1) * p];
                ua.iter()
                    .zip(ub.iter())
                    .map(|(x, y)| (x - y) * (x - y))
                    .sum()
            };

            let mut seeds: Vec<usize> = Vec::with_capacity(4);
            let near_sep_sq = 0.01 * (p as f64);
            for &idx in &order {
                if seeds.iter().all(|&s_idx| dist_sq(idx, s_idx) >= near_sep_sq) {
                    seeds.push(idx);
                    if seeds.len() >= 3 {
                        break;
                    }
                }
            }
            if let Some(&first_seed) = seeds.first() {
                let far_sep_sq = 0.0625 * (p as f64);
                if let Some(&far_idx) = order.iter().find(|&&idx| {
                    !seeds.contains(&idx)
                        && dist_sq(idx, first_seed) >= far_sep_sq
                        && seeds.iter().all(|&s_idx| dist_sq(idx, s_idx) >= near_sep_sq)
                }) {
                    seeds.push(far_idx);
                }
            }
            if seeds.is_empty() {
                seeds.push(best_idx);
            }

            let mut best_polished: Option<FitReport<X>> = None;
            let mut extra_nfev = 0_usize;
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

            for s_idx in seeds {
                let res = if matches!(
                    polish_problem.objective,
                    Objective::PoissonCash | Objective::PoissonWStat { .. }
                ) {
                    compiled
                        .with_initial_phi(&obs_phi[s_idx])
                        .and_then(|c| PoissonFisher::default().solve(&c, &polish_problem, scratch))
                } else {
                    TrustRegionLm::default().solve_from_phi(
                        compiled,
                        &polish_problem,
                        scratch,
                        &obs_phi[s_idx],
                    )
                };
                let cb_stopped = stopped_in_polish.load(Ordering::SeqCst);
                if let Ok(rep) = res {
                    extra_nfev += rep.nfev;
                    let user_stopped =
                        cb_stopped || matches!(rep.termination, TerminationReason::UserStopped);
                    let replace = best_polished
                        .as_ref()
                        .is_none_or(|b| rep.objective_cost < b.objective_cost);
                    if replace {
                        best_polished = Some(rep);
                    }
                    if user_stopped {
                        termination = TerminationReason::UserStopped;
                        if let Some(ref mut bp) = best_polished {
                            bp.termination = TerminationReason::UserStopped;
                        }
                        break;
                    }
                } else if cb_stopped {
                    termination = TerminationReason::UserStopped;
                    if let Some(ref mut bp) = best_polished {
                        bp.termination = TerminationReason::UserStopped;
                    }
                    break;
                }
            }

            if let Some(mut polished) = best_polished {
                polished.nfev = nfev + extra_nfev;
                if problem.record_history {
                    cost_history.extend(polished.cost_history);
                    polished.cost_history = cost_history;
                }
                return Ok(polished);
            }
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
    fn bayes_opt_escapes_freudenstein_roth_and_branin_with_low_eval_budget() {
        // Freudenstein-Roth: local trap at (11.41, -0.897) RSS=48.98; global min at (5, 4) RSS=0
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
        params.set(fr.param("x1"), 0.5).unwrap().bounds(-5.0, 15.0).unwrap();
        params.set(fr.param("x2"), -2.0).unwrap().bounds(-5.0, 10.0).unwrap();

        let rep = model
            .fit(&params, &[0.0, 1.0], &[0.0, 0.0])
            .weights(Weights::Unweighted)
            .solver(BayesOpt::default().with_n_initial(10).with_n_iter(25))
            .run()
            .unwrap();
        assert!(rep.converged(), "BayesOpt FR failed: {:?}", rep.termination);
        assert!(rep.rss < 1e-8, "BayesOpt hit local min: rss={:e}", rep.rss);
        assert!((rep.value(fr.param("x1")).unwrap() - 5.0).abs() < 1e-4);
        assert!((rep.value(fr.param("x2")).unwrap() - 4.0).abs() < 1e-4);

        // Also check LCB acquisition on classic Jones-Schonlau-Welch (1998) Branin function
        // shifted so its 3 global minima at (-pi, 12.275), (pi, 2.275), (3*pi, 2.475) have
        // RSS = f(x) - 0.397887... >= 0, starting in a high-cost corner (-4.5, 1.0).
        let branin = dual_component!(
            "br_",
            "Branin",
            [
                ParamSpec::new("x1", -4.5, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 1.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let a = S::constant(1.0);
                let b = S::constant(5.1 / (4.0 * PI * PI));
                let c = S::constant(5.0 / PI);
                let r = S::constant(6.0);
                let s = S::constant(10.0);
                let t = S::constant(1.0 / (8.0 * PI));
                if (x as usize) == 0 {
                    a * (p[1] - b * p[0] * p[0] + c * p[0] - r)
                } else {
                    let term = s * (S::constant(1.0) - t) * (p[0].cos() + S::constant(1.0));
                    (term + S::constant(1e-18)).sqrt()
                }
            }
        );
        let bmod = Model::leaf(branin.clone());
        let mut bparams = bmod.make_params().unwrap();
        bparams
            .set(branin.param("x1"), -4.5)
            .unwrap()
            .bounds(-5.0, 10.0)
            .unwrap();
        bparams
            .set(branin.param("x2"), 1.0)
            .unwrap()
            .bounds(0.0, 15.0)
            .unwrap();

        let brep = bmod
            .fit(&bparams, &[0.0, 1.0], &[0.0, 0.0])
            .weights(Weights::Unweighted)
            .solver(
                BayesOpt::default()
                    .with_n_initial(10)
                    .with_n_iter(25)
                    .with_acquisition(Acquisition::LowerConfidenceBound { kappa: 2.0 }),
            )
            .run()
            .unwrap();
        let bx1 = brep.value(branin.param("x1")).unwrap();
        let bx2 = brep.value(branin.param("x2")).unwrap();
        assert!(brep.converged(), "BayesOpt Branin failed: {:?}", brep.termination);
        assert!(
            brep.rss < 1e-8,
            "BayesOpt Branin missed global min: x1={bx1}, x2={bx2}, rss={:e}",
            brep.rss
        );
        let near_min = [(-PI, 12.275), (PI, 2.275), (3.0 * PI, 2.475)]
            .iter()
            .any(|&(tx, ty)| (bx1 - tx).abs() < 1e-2 && (bx2 - ty).abs() < 1e-2);
        assert!(near_min, "Branin solution ({bx1}, {bx2}) not at a known global minimum");
    }
}
