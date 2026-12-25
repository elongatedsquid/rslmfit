//! Dynamic No-U-Turn Hamiltonian Monte Carlo sampler (`NutsSampler`).
//!
//! Operates directly on any [`CompiledModel`] + [`Objective`] + [`Weights`] + [`Prior`]s
//! using exact forward-mode [`Dual`](crate::autodiff::Dual) log-posterior gradients,
//! dense Cholesky metric preconditioning from [`FitReport`]'s latent posterior covariance,
//! Hoffman & Gelman (2014) dual-averaging step-size adaptation, and Betancourt (2017)
//! progressive multinomial trajectory sampling across parallel chains.
//!
//! # References
//! - Hoffman, M. D., & Gelman, A. (2014), *"The No-U-Turn Sampler: Adaptively setting path
//!   lengths in Hamiltonian Monte Carlo"*, *J. Mach. Learn. Res.* 15(47), 1593–1623
//!   (<https://jmlr.org/papers/v15/hoffman14a.html>).
//! - Betancourt, M. (2017), *"A conceptual introduction to Hamiltonian Monte Carlo"*,
//!   arXiv:1701.02434 (<https://doi.org/10.48550/arXiv.1701.02434>).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use nalgebra::{DMatrix, DVector};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::bootstrap::sorted_quantile;
use crate::error::{FitError, Result};
use crate::mcmc::{McmcChain, McmcParamSummary, McmcRng, split_rhat_and_ess};
use crate::objective::{Loss, Objective, ResolvedWeights, Weights};
use crate::params::{BoundTransform, ParamRole};
use crate::prior::{Prior, add_priors_cost_and_grad};
use crate::report::FitReport;
use crate::solver::{CallbackAction, ProgressCallback};
use crate::solvers::common::eval_scalar_cost_and_grad_gls;
use crate::tape::{CompiledModel, EvalScratch};

/// Configuration for [`NutsSampler`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct NutsConfig {
    /// Number of independent parallel NUTS chains (default: `4`, must be `>= 1`).
    pub n_chains: usize,
    /// Number of dual-averaging warmup transitions per chain (discarded; default: `300`).
    pub n_warmup: usize,
    /// Number of post-warmup posterior draws retained per chain (before `thin`; default: `500`).
    pub n_draws_per_chain: usize,
    /// Thinning interval for retained post-warmup draws (`>= 1`, default: `1`).
    pub thin: usize,
    /// Target mean tree Metropolis acceptance rate $\delta \in [0.5, 0.99]$ (default: `0.80`).
    pub target_accept: f64,
    /// Maximum binary doubling tree depth $j_{\max} \in 1..=14$ (default: `10`, up to $2^{10} = 1024$ leapfrog steps).
    pub max_tree_depth: usize,
    /// Initial chain jitter radius in whitened metric standard deviations (default: `0.1`).
    pub init_scale: f64,
    /// Deterministic PRNG seed (default: `0x4E55_5453`).
    pub seed: u64,
    /// When `true` and the objective is linear [`Objective::LeastSquares`], analytically
    /// marginalize over unknown observation variance $\sigma^2$ with Jeffreys prior
    /// $p(\sigma^2) \propto 1/\sigma^2$, yielding exact Student-$t$ marginal posterior draws
    /// (default: `false`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub marginalize_sigma: bool,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 300,
            n_draws_per_chain: 500,
            thin: 1,
            target_accept: 0.80,
            max_tree_depth: 10,
            init_scale: 0.1,
            seed: 0x4E55_5453,
            marginalize_sigma: false,
        }
    }
}

impl NutsConfig {
    /// Set the number of independent NUTS chains (`>= 1`).
    #[must_use]
    pub const fn with_n_chains(mut self, n_chains: usize) -> Self {
        self.n_chains = n_chains;
        self
    }

    /// Set the number of dual-averaging warmup transitions per chain.
    #[must_use]
    pub const fn with_n_warmup(mut self, n_warmup: usize) -> Self {
        self.n_warmup = n_warmup;
        self
    }

    /// Set the number of post-warmup transitions per chain.
    #[must_use]
    pub const fn with_n_draws(mut self, n_draws_per_chain: usize) -> Self {
        self.n_draws_per_chain = n_draws_per_chain;
        self
    }

    /// Set the post-warmup thinning interval (`>= 1`).
    #[must_use]
    pub const fn with_thin(mut self, thin: usize) -> Self {
        self.thin = thin;
        self
    }

    /// Set the dual-averaging target acceptance rate $\delta \in [0.5, 0.99]$.
    #[must_use]
    pub const fn with_target_accept(mut self, target_accept: f64) -> Self {
        self.target_accept = target_accept;
        self
    }

    /// Set the maximum binary tree doubling depth (`1..=14`).
    #[must_use]
    pub const fn with_max_tree_depth(mut self, max_tree_depth: usize) -> Self {
        self.max_tree_depth = max_tree_depth;
        self
    }

    /// Set the initial whitened ball radius around the MAP/MLE mode.
    #[must_use]
    pub const fn with_init_scale(mut self, init_scale: f64) -> Self {
        self.init_scale = init_scale;
        self
    }

    /// Set the PRNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable analytical Jeffreys-prior $\sigma^2$ marginalization for linear `LeastSquares`.
    #[must_use]
    pub const fn with_marginalize_sigma(mut self, marginalize_sigma: bool) -> Self {
        self.marginalize_sigma = marginalize_sigma;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.n_chains == 0 {
            return Err(FitError::InvalidConfig("NutsConfig requires n_chains >= 1"));
        }
        if self.n_draws_per_chain == 0 {
            return Err(FitError::InvalidConfig(
                "NutsConfig requires n_draws >= 1 post-warmup transitions",
            ));
        }
        if self.thin == 0 {
            return Err(FitError::InvalidConfig("NutsConfig requires thin >= 1"));
        }
        if !self.target_accept.is_finite() || !(0.5..=0.99).contains(&self.target_accept) {
            return Err(FitError::InvalidConfig(
                "NutsConfig requires target_accept in [0.5, 0.99]",
            ));
        }
        if self.max_tree_depth == 0 || self.max_tree_depth > 14 {
            return Err(FitError::InvalidConfig(
                "NutsConfig requires max_tree_depth in 1..=14",
            ));
        }
        if !self.init_scale.is_finite() || self.init_scale < 0.0 {
            return Err(FitError::InvalidConfig(
                "NutsConfig requires finite init_scale >= 0",
            ));
        }
        Ok(())
    }
}

/// Hamiltonian Monte Carlo / NUTS trajectory diagnostics across all post-warmup draws.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct NutsDiagnostics {
    /// Total number of post-warmup transitions that encountered a divergent leapfrog integration
    /// ($\Delta H > 1000$ or non-finite energy; `0` indicates healthy symplectic geometry).
    pub n_divergences: usize,
    /// Total number of post-warmup transitions that hit `max_tree_depth`.
    pub n_max_depth_hits: usize,
    /// Mean binary tree depth across all post-warmup transitions.
    pub mean_tree_depth: f64,
    /// Final dual-averaging adapted step size $\bar{\epsilon}$ for each chain.
    pub adapted_step_sizes: Vec<f64>,
}

#[inline]
fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + (-(a - b).abs()).exp().ln_1p()
}

struct WhitenedPosterior<'a, X: Copy + Send + Sync + 'static> {
    compiled: &'a CompiledModel<X>,
    x: &'a [X],
    y: &'a [f64],
    sqrt_weights: Option<&'a [f64]>,
    cov_cholesky: Option<&'a DMatrix<f64>>,
    loss: Loss,
    objective: &'a Objective,
    priors: &'a [Prior],
    obs_var: f64,
    use_marginal_sigma: bool,
    n_active_pts: usize,
    phi0: &'a [f64],
    metric_l: &'a DMatrix<f64>,
}

struct EvalWork {
    phi: Vec<f64>,
    grad_data: Vec<f64>,
    grad_prior: Vec<f64>,
    grad_jac: Vec<f64>,
    grad_phi: Vec<f64>,
}

impl EvalWork {
    fn new(p: usize) -> Self {
        Self {
            phi: vec![0.0_f64; p],
            grad_data: vec![0.0_f64; p],
            grad_prior: vec![0.0_f64; p],
            grad_jac: vec![0.0_f64; p],
            grad_phi: vec![0.0_f64; p],
        }
    }
}

impl<X: Copy + Send + Sync + 'static> WhitenedPosterior<'_, X> {
    /// Map whitened coordinate `u` to latent `phi = phi0 + L * u`.
    fn u_to_phi(&self, u: &[f64], phi_out: &mut [f64]) {
        let p = u.len();
        phi_out.copy_from_slice(self.phi0);
        for c in 0..p {
            let uc = u[c];
            if uc == 0.0 {
                continue;
            }
            for r in c..p {
                phi_out[r] += self.metric_l[(r, c)] * uc;
            }
        }
    }

    /// Evaluate `(log_prob, grad_u)` at whitened coordinate `u`.
    /// Returns `f64::NEG_INFINITY` if evaluation leaves the valid domain.
    fn log_prob_and_grad(
        &self,
        u: &[f64],
        scratch: &mut EvalScratch,
        work: &mut EvalWork,
        grad_u_out: &mut [f64],
    ) -> f64 {
        let p = u.len();
        let m = self.x.len();
        self.u_to_phi(u, &mut work.phi);

        let log_jac = self
            .compiled
            .mapping()
            .log_jacobian_det_and_grad(&work.phi, &mut work.grad_jac);
        if !log_jac.is_finite() {
            grad_u_out.fill(0.0);
            return f64::NEG_INFINITY;
        }

        if self
            .compiled
            .eval_and_jacobian(scratch, self.x, &work.phi)
            .is_err()
        {
            grad_u_out.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let Ok(data_cost) = eval_scalar_cost_and_grad_gls(
            &scratch.reg_vals[..m],
            &scratch.reg_jacs[..m * p],
            self.y,
            self.sqrt_weights,
            self.cov_cholesky,
            self.loss,
            self.objective,
            &mut work.grad_data,
        ) else {
            grad_u_out.fill(0.0);
            return f64::NEG_INFINITY;
        };

        work.grad_prior.fill(0.0);
        let prior_cost = if self.priors.is_empty() {
            0.0
        } else {
            match add_priors_cost_and_grad(
                self.priors,
                self.compiled.mapping(),
                scratch,
                &mut work.grad_prior,
            ) {
                Ok(c) => c,
                Err(_) => {
                    grad_u_out.fill(0.0);
                    return f64::NEG_INFINITY;
                }
            }
        };

        let (ll, ll_grad_mult) = if self.use_marginal_sigma {
            let two_c = (2.0 * data_cost).max(1e-300);
            let nf = self.n_active_pts as f64;
            (-0.5 * nf * two_c.ln(), -nf / two_c)
        } else if *self.objective == Objective::LeastSquares {
            let inv_v = 1.0 / self.obs_var;
            (-data_cost * inv_v, -inv_v)
        } else {
            (-data_cost, -1.0)
        };

        let lp = ll - prior_cost + log_jac;
        if !lp.is_finite() {
            grad_u_out.fill(0.0);
            return f64::NEG_INFINITY;
        }

        for j in 0..p {
            work.grad_phi[j] =
                ll_grad_mult * work.grad_data[j] + -work.grad_prior[j] + work.grad_jac[j];
        }

        // grad_u = L^T * grad_phi (since L is lower triangular, row c of L^T sums r = c..p)
        for c in 0..p {
            let mut acc = 0.0_f64;
            for r in c..p {
                acc += self.metric_l[(r, c)] * work.grad_phi[r];
            }
            if !acc.is_finite() {
                grad_u_out.fill(0.0);
                return f64::NEG_INFINITY;
            }
            grad_u_out[c] = acc;
        }

        lp
    }
}

#[inline]
fn kinetic_energy(r: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for &ri in r {
        s += ri * ri;
    }
    0.5 * s
}

#[inline]
fn is_uturn(u_minus: &[f64], r_minus: &[f64], u_plus: &[f64], r_plus: &[f64]) -> bool {
    let mut dot_minus = 0.0_f64;
    let mut dot_plus = 0.0_f64;
    for i in 0..u_minus.len() {
        let du = u_plus[i] - u_minus[i];
        dot_minus += du * r_minus[i];
        dot_plus += du * r_plus[i];
    }
    dot_minus <= 0.0 || dot_plus <= 0.0
}

const INLINE_DIM: usize = 16;

/// Stack-resident parameter vector for `p <= 16` with transparent heap fallback,
/// eliminating per-leapfrog-step heap allocations inside NUTS binary trees.
#[expect(
    variant_size_differences,
    reason = "inline fast-path intentionally stores up to 16 f64s on the stack to avoid heap allocation"
)]
#[derive(Clone)]
enum SmallF64Vec {
    Inline { len: usize, data: [f64; INLINE_DIM] },
    Heap(Vec<f64>),
}

impl SmallF64Vec {
    #[inline]
    fn zeros(n: usize) -> Self {
        if n <= INLINE_DIM {
            Self::Inline {
                len: n,
                data: [0.0; INLINE_DIM],
            }
        } else {
            Self::Heap(vec![0.0; n])
        }
    }

    #[inline]
    fn from_slice(src: &[f64]) -> Self {
        let n = src.len();
        if n <= INLINE_DIM {
            let mut data = [0.0; INLINE_DIM];
            data[..n].copy_from_slice(src);
            Self::Inline { len: n, data }
        } else {
            Self::Heap(src.to_vec())
        }
    }
}

impl std::ops::Deref for SmallF64Vec {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &[f64] {
        match self {
            Self::Inline { len, data } => &data[..*len],
            Self::Heap(v) => v,
        }
    }
}

impl std::ops::DerefMut for SmallF64Vec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f64] {
        match self {
            Self::Inline { len, data } => &mut data[..*len],
            Self::Heap(v) => v,
        }
    }
}

#[derive(Clone)]
struct PhaseState {
    u: SmallF64Vec,
    r: SmallF64Vec,
    grad: SmallF64Vec,
    lp: f64,
}

struct SubtreeResult {
    minus: PhaseState,
    plus: PhaseState,
    prop_u: SmallF64Vec,
    prop_grad: SmallF64Vec,
    prop_lp: f64,
    log_weight: f64,
    stop: bool,
    divergent: bool,
    sum_alpha: f64,
    n_alpha: usize,
}

/// Perform one velocity-Verlet leapfrog step of signed step size `dt = dir * eps`.
fn leapfrog_step<X: Copy + Send + Sync + 'static>(
    post: &WhitenedPosterior<'_, X>,
    state: &PhaseState,
    dt: f64,
    scratch: &mut EvalScratch,
    work: &mut EvalWork,
) -> PhaseState {
    let p = state.u.len();
    let half_dt = 0.5 * dt;
    let mut r_half = SmallF64Vec::zeros(p);
    let mut u_new = SmallF64Vec::zeros(p);
    for j in 0..p {
        r_half[j] = half_dt * state.grad[j] + state.r[j];
        u_new[j] = dt * r_half[j] + state.u[j];
    }
    let mut grad_new = SmallF64Vec::zeros(p);
    let lp_new = post.log_prob_and_grad(&u_new, scratch, work, &mut grad_new);
    let mut r_new = r_half;
    if lp_new.is_finite() {
        for j in 0..p {
            r_new[j] += half_dt * grad_new[j];
        }
    }
    PhaseState {
        u: u_new,
        r: r_new,
        grad: grad_new,
        lp: lp_new,
    }
}

/// Recursive binary tree builder for Betancourt (2017) multinomial NUTS.
#[allow(clippy::too_many_arguments)]
fn build_tree<X: Copy + Send + Sync + 'static>(
    post: &WhitenedPosterior<'_, X>,
    start: &PhaseState,
    dir: f64,
    depth: usize,
    eps: f64,
    h0: f64,
    rng: &mut McmcRng,
    scratch: &mut EvalScratch,
    work: &mut EvalWork,
) -> SubtreeResult {
    const MAX_DELTA_H: f64 = 1000.0;

    if depth == 0 {
        let next = leapfrog_step(post, start, dir * eps, scratch, work);
        let h_new = if next.lp.is_finite() {
            kinetic_energy(&next.r) - next.lp
        } else {
            f64::INFINITY
        };
        let delta_h = h_new - h0;
        let divergent = !delta_h.is_finite() || delta_h > MAX_DELTA_H;
        let log_weight = if divergent {
            f64::NEG_INFINITY
        } else {
            -delta_h
        };
        let alpha = if !delta_h.is_finite() {
            0.0
        } else if delta_h <= 0.0 {
            1.0
        } else {
            (-delta_h).exp()
        };
        return SubtreeResult {
            prop_u: next.u.clone(),
            prop_grad: next.grad.clone(),
            prop_lp: next.lp,
            minus: next.clone(),
            plus: next,
            log_weight,
            stop: divergent,
            divergent,
            sum_alpha: alpha,
            n_alpha: 1,
        };
    }

    let mut first = build_tree(post, start, dir, depth - 1, eps, h0, rng, scratch, work);
    if first.stop {
        return first;
    }

    let second = if dir < 0.0 {
        build_tree(
            post,
            &first.minus,
            dir,
            depth - 1,
            eps,
            h0,
            rng,
            scratch,
            work,
        )
    } else {
        build_tree(
            post,
            &first.plus,
            dir,
            depth - 1,
            eps,
            h0,
            rng,
            scratch,
            work,
        )
    };

    let combined_lw = log_sum_exp(first.log_weight, second.log_weight);
    if second.log_weight > f64::NEG_INFINITY && combined_lw.is_finite() {
        let prob_second = (second.log_weight - combined_lw).exp().clamp(0.0, 1.0);
        if rng.next_f64() < prob_second {
            first.prop_u = second.prop_u;
            first.prop_grad = second.prop_grad;
            first.prop_lp = second.prop_lp;
        }
    }

    if dir < 0.0 {
        first.minus = second.minus;
    } else {
        first.plus = second.plus;
    }

    let uturn = is_uturn(&first.minus.u, &first.minus.r, &first.plus.u, &first.plus.r);
    first.log_weight = combined_lw;
    first.divergent = first.divergent || second.divergent;
    first.stop = first.stop || second.stop || uturn;
    first.sum_alpha += second.sum_alpha;
    first.n_alpha += second.n_alpha;
    first
}

/// Hoffman & Gelman (2014) Algorithm 4 heuristic for initial leapfrog step size $\epsilon_0$.
fn find_reasonable_epsilon<X: Copy + Send + Sync + 'static>(
    post: &WhitenedPosterior<'_, X>,
    init: &PhaseState,
    rng: &mut McmcRng,
    scratch: &mut EvalScratch,
    work: &mut EvalWork,
) -> f64 {
    let p = init.u.len();
    let mut eps = 1.0 / ((p.max(1) as f64).powf(0.25));
    let mut start = init.clone();
    for rj in start.r.iter_mut() {
        *rj = rng.next_normal();
    }
    let h0 = kinetic_energy(&start.r) - start.lp;
    let first = leapfrog_step(post, &start, eps, scratch, work);
    let h1 = if first.lp.is_finite() {
        kinetic_energy(&first.r) - first.lp
    } else {
        f64::INFINITY
    };
    let mut log_prob_ratio = -(h1 - h0);
    if !log_prob_ratio.is_finite() {
        log_prob_ratio = f64::NEG_INFINITY;
    }
    let dir: f64 = if log_prob_ratio > 0.5_f64.ln() {
        1.0
    } else {
        -1.0
    };

    for _ in 0..24 {
        if dir > 0.0 && log_prob_ratio <= 0.5_f64.ln() {
            break;
        }
        if dir < 0.0 && log_prob_ratio >= 0.5_f64.ln() {
            break;
        }
        eps *= dir.exp2();
        if !(1e-6..=10.0).contains(&eps) {
            eps = eps.clamp(1e-6, 10.0);
            break;
        }
        let step_s = leapfrog_step(post, &start, eps, scratch, work);
        let hs = if step_s.lp.is_finite() {
            kinetic_energy(&step_s.r) - step_s.lp
        } else {
            f64::INFINITY
        };
        log_prob_ratio = -(hs - h0);
        if !log_prob_ratio.is_finite() {
            log_prob_ratio = f64::NEG_INFINITY;
        }
    }
    eps.clamp(1e-5, 5.0)
}

/// Dynamic No-U-Turn Hamiltonian Monte Carlo sampler (`NUTS`).
#[derive(Clone, Default)]
pub struct NutsSampler {
    config: NutsConfig,
    callback: Option<ProgressCallback>,
}

impl fmt::Debug for NutsSampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NutsSampler")
            .field("config", &self.config)
            .field("has_callback", &self.callback.is_some())
            .finish()
    }
}

impl NutsSampler {
    /// Construct a new [`NutsSampler`] with the given [`NutsConfig`].
    pub const fn new(config: NutsConfig) -> Self {
        Self {
            config,
            callback: None,
        }
    }

    /// Attach a progress / early-cancellation callback invoked with cumulative transitions completed.
    #[must_use]
    pub fn with_callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(usize) -> CallbackAction + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(callback));
        self
    }

    /// Sample the Bayesian posterior of a converged [`FitReport`], automatically inheriting
    /// `report`'s `loss` and `priors` with the supplied `weights`.
    pub fn sample_report<X: Copy + Send + Sync + 'static>(
        &self,
        report: &FitReport<X>,
        x: &[X],
        y: &[f64],
        weights: &Weights,
    ) -> Result<McmcChain> {
        self.sample_with_diagnostics(report, x, y, weights, report.loss, &report.priors)
            .map(|(chain, _)| chain)
    }

    /// Sample the Bayesian posterior of a converged [`FitReport`] with explicit `weights`,
    /// `loss`, and `priors`, returning an [`McmcChain`].
    pub fn sample<X: Copy + Send + Sync + 'static>(
        &self,
        report: &FitReport<X>,
        x: &[X],
        y: &[f64],
        weights: &Weights,
        loss: Loss,
        priors: &[Prior],
    ) -> Result<McmcChain> {
        self.sample_with_diagnostics(report, x, y, weights, loss, priors)
            .map(|(chain, _)| chain)
    }

    /// Sample the Bayesian posterior and return both the [`McmcChain`] and HMC/NUTS
    /// trajectory [`NutsDiagnostics`] (divergences, tree depths, and adapted step sizes).
    pub fn sample_with_diagnostics<X: Copy + Send + Sync + 'static>(
        &self,
        report: &FitReport<X>,
        x: &[X],
        y: &[f64],
        weights: &Weights,
        loss: Loss,
        priors: &[Prior],
    ) -> Result<(McmcChain, NutsDiagnostics)> {
        let cfg = &self.config;
        cfg.validate()?;
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("y"));
        }
        loss.validate()?;
        report.objective.validate(y.len())?;

        // Recompile from `report.params` with boundary nudging so box-constrained reports
        // (`Trf`, `LbfgsB`, `NnlsLasso`, `VarPro`) sample strictly inside physical bounds.
        let mut init_params = report.params.clone();
        crate::confidence::nudge_exact_bound_free_params(&mut init_params);
        let compiled = report.compiled.source_model.compile(&init_params)?;
        for prior in priors {
            prior.validate(compiled.mapping())?;
        }
        let mut phi0 = compiled.initial_phi().to_vec();
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        for (j, val) in phi0.iter_mut().enumerate() {
            let param_idx = compiled.mapping().free_to_param[j];
            if let ParamRole::Free { transform, .. } = compiled.mapping().roles[param_idx] {
                *val = match transform {
                    BoundTransform::Box { .. } => val.clamp(-12.0, 12.0),
                    BoundTransform::Lower(_) => val.max(-15.0),
                    BoundTransform::Upper(_) => val.min(15.0),
                    BoundTransform::Unconstrained => *val,
                };
            }
        }

        let m = x.len();
        let resolved = weights.resolve_whitening(y)?;
        let n_active_pts = match &resolved {
            ResolvedWeights::Diag(v) => v.iter().filter(|&&s| s > 0.0).count(),
            _ => m,
        };
        let (sqrt_weights, cov_cholesky) = match resolved {
            ResolvedWeights::Unweighted => (None, None),
            ResolvedWeights::Diag(v) => (Some(v), None),
            ResolvedWeights::Cholesky(l) => (None, Some(l)),
        };

        let obs_var = if report.objective == Objective::LeastSquares && report.scale_covar {
            report.var_scale.max(1e-30)
        } else {
            1.0
        };
        let use_marginal_sigma = cfg.marginalize_sigma
            && report.objective == Objective::LeastSquares
            && loss.is_linear()
            && n_active_pts > 0;

        // Build dense lower-triangular Cholesky metric preconditioner L from report.cov_phi!
        let same_latent = compiled.n_free() == report.compiled.n_free()
            && compiled
                .mapping()
                .free_to_param
                .iter()
                .zip(report.compiled.mapping().free_to_param.iter())
                .all(|(&a, &b)| {
                    compiled.mapping().names[a] == report.compiled.mapping().names[b]
                        && matches!(
                            (&compiled.mapping().roles[a], &report.compiled.mapping().roles[b]),
                            (
                                ParamRole::Free { transform: ta, .. },
                                ParamRole::Free { transform: tb, .. }
                            ) if ta == tb
                        )
                });

        let metric_l = build_metric_cholesky(&compiled, report, &phi0, same_latent);

        let post = WhitenedPosterior {
            compiled: &compiled,
            x,
            y,
            sqrt_weights: sqrt_weights.as_deref(),
            cov_cholesky: cov_cholesky.as_ref(),
            loss,
            objective: &report.objective,
            priors,
            obs_var,
            use_marginal_sigma,
            n_active_pts,
            phi0: &phi0,
            metric_l: &metric_l,
        };

        let total_iters = cfg.n_warmup + cfg.n_draws_per_chain;
        let n_kept_per_chain = cfg.n_draws_per_chain.div_ceil(cfg.thin);
        let n_total_params = report.param_names.len();

        struct ChainOut {
            draws: Vec<Vec<f64>>,
            log_probs: Vec<f64>,
            accept_sum: f64,
            accept_count: usize,
            divergences: usize,
            max_depth_hits: usize,
            depth_sum: usize,
            adapted_eps: f64,
        }

        let cancelled = AtomicBool::new(false);
        let completed_transitions = AtomicUsize::new(0);

        let run_chain = |chain_idx: usize| -> Result<ChainOut> {
            let chain_seed = cfg
                .seed
                .wrapping_add(((chain_idx as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = McmcRng::new(chain_seed);
            let mut scratch = EvalScratch::new(&compiled, m);
            let mut work = EvalWork::new(p);

            // Initialize chain in whitened ball around u = 0 (phi = phi0).
            let mut u_cur = vec![0.0_f64; p];
            let mut grad_cur = vec![0.0_f64; p];
            let mut lp_cur = f64::NEG_INFINITY;
            for attempt in 0..32 {
                let shrink = 0.5_f64.powi(attempt / 4);
                for uj in &mut u_cur {
                    *uj = if chain_idx == 0 && attempt == 0 {
                        0.0
                    } else {
                        cfg.init_scale * shrink * rng.next_normal()
                    };
                }
                lp_cur = post.log_prob_and_grad(&u_cur, &mut scratch, &mut work, &mut grad_cur);
                if lp_cur.is_finite() {
                    break;
                }
            }
            if !lp_cur.is_finite() {
                u_cur.fill(0.0);
                lp_cur = post.log_prob_and_grad(&u_cur, &mut scratch, &mut work, &mut grad_cur);
            }
            if !lp_cur.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }

            let init_state = PhaseState {
                u: SmallF64Vec::from_slice(&u_cur),
                r: SmallF64Vec::zeros(p),
                grad: SmallF64Vec::from_slice(&grad_cur),
                lp: lp_cur,
            };
            let eps0 =
                find_reasonable_epsilon(&post, &init_state, &mut rng, &mut scratch, &mut work);

            // Hoffman & Gelman (2014) Algorithm 5 dual-averaging state
            let mu_da = (10.0 * eps0).ln();
            let gamma_da = 0.05_f64;
            let t0_da = 10.0_f64;
            let kappa_da = 0.75_f64;
            let mut h_bar = 0.0_f64;
            let mut log_eps = eps0.ln();
            let mut log_eps_bar = eps0.ln();

            let mut draws = Vec::with_capacity(n_kept_per_chain);
            let mut log_probs = Vec::with_capacity(n_kept_per_chain);
            let mut theta = vec![0.0_f64; n_total_params];
            let mut tie_s = vec![0.0_f64; compiled.mapping().max_tie_arity.max(1)];
            let mut phi_buf = vec![0.0_f64; p];

            let mut accept_sum = 0.0_f64;
            let mut accept_count = 0_usize;
            let mut divergences = 0_usize;
            let mut max_depth_hits = 0_usize;
            let mut depth_sum = 0_usize;

            for step in 0..total_iters {
                if cancelled.load(Ordering::Relaxed) {
                    break;
                }
                let eps = if step < cfg.n_warmup {
                    log_eps.exp().clamp(1e-6, 10.0)
                } else {
                    log_eps_bar.exp().clamp(1e-6, 10.0)
                };

                let mut r0 = SmallF64Vec::zeros(p);
                for rj in r0.iter_mut() {
                    *rj = rng.next_normal();
                }
                let h0 = kinetic_energy(&r0) - lp_cur;

                let mut minus = PhaseState {
                    u: SmallF64Vec::from_slice(&u_cur),
                    r: r0,
                    grad: SmallF64Vec::from_slice(&grad_cur),
                    lp: lp_cur,
                };
                let mut plus = minus.clone();
                let mut main_lw = 0.0_f64; // log(exp(H0 - H0)) = 0
                let mut tree_depth = 0_usize;
                let mut tree_div = false;
                let mut sum_alpha = 0.0_f64;
                let mut n_alpha = 0_usize;

                while tree_depth < cfg.max_tree_depth {
                    let dir: f64 = if (rng.next_u64() & 1) == 0 { -1.0 } else { 1.0 };
                    let sub = if dir < 0.0 {
                        build_tree(
                            &post,
                            &minus,
                            dir,
                            tree_depth,
                            eps,
                            h0,
                            &mut rng,
                            &mut scratch,
                            &mut work,
                        )
                    } else {
                        build_tree(
                            &post,
                            &plus,
                            dir,
                            tree_depth,
                            eps,
                            h0,
                            &mut rng,
                            &mut scratch,
                            &mut work,
                        )
                    };

                    sum_alpha += sub.sum_alpha;
                    n_alpha += sub.n_alpha;
                    tree_div = tree_div || sub.divergent;

                    if !sub.stop && sub.log_weight > f64::NEG_INFINITY {
                        // Biased progressive multinomial transition (Betancourt 2017)
                        let accept_prob = (sub.log_weight - main_lw).exp().min(1.0);
                        if rng.next_f64() < accept_prob {
                            u_cur.copy_from_slice(&sub.prop_u);
                            grad_cur.copy_from_slice(&sub.prop_grad);
                            lp_cur = sub.prop_lp;
                        }
                    }

                    if dir < 0.0 {
                        minus = sub.minus;
                    } else {
                        plus = sub.plus;
                    }
                    main_lw = log_sum_exp(main_lw, sub.log_weight);
                    tree_depth += 1;

                    let span_uturn = is_uturn(&minus.u, &minus.r, &plus.u, &plus.r);
                    if sub.stop || span_uturn {
                        break;
                    }
                }

                let mean_alpha = if n_alpha > 0 {
                    (sum_alpha / (n_alpha as f64)).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                if step < cfg.n_warmup {
                    let m_f = (step + 1) as f64;
                    let w = 1.0 / (m_f + t0_da);
                    h_bar = (1.0 - w) * h_bar + w * (cfg.target_accept - mean_alpha);
                    log_eps = (m_f.sqrt() / gamma_da) * -h_bar + mu_da;
                    let m_pow = m_f.powf(-kappa_da);
                    log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * log_eps_bar;
                } else {
                    accept_sum += mean_alpha;
                    accept_count += 1;
                    depth_sum += tree_depth;
                    if tree_div {
                        divergences += 1;
                    }
                    if tree_depth >= cfg.max_tree_depth {
                        max_depth_hits += 1;
                    }
                    if (step - cfg.n_warmup).is_multiple_of(cfg.thin) {
                        post.u_to_phi(&u_cur, &mut phi_buf);
                        compiled
                            .mapping()
                            .decode_values(&phi_buf, &mut theta, &mut tie_s);
                        draws.push(theta.clone());
                        log_probs.push(lp_cur);
                    }
                }
                let done = completed_transitions.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(ref cb) = self.callback
                    && cb(done) == CallbackAction::Stop
                {
                    cancelled.store(true, Ordering::Relaxed);
                    break;
                }
            }

            if draws.is_empty() {
                post.u_to_phi(&u_cur, &mut phi_buf);
                compiled
                    .mapping()
                    .decode_values(&phi_buf, &mut theta, &mut tie_s);
                draws.push(theta);
                log_probs.push(lp_cur);
            }

            Ok(ChainOut {
                draws,
                log_probs,
                accept_sum,
                accept_count,
                divergences,
                max_depth_hits,
                depth_sum,
                adapted_eps: log_eps_bar.exp().clamp(1e-6, 10.0),
            })
        };

        #[cfg(feature = "parallel")]
        let chain_results: Result<Vec<ChainOut>> =
            (0..cfg.n_chains).into_par_iter().map(run_chain).collect();
        #[cfg(not(feature = "parallel"))]
        let chain_results: Result<Vec<ChainOut>> = (0..cfg.n_chains).map(run_chain).collect();

        let outs = chain_results?;

        let n_draws_total: usize = outs.iter().map(|c| c.draws.len()).sum();
        let mut samples = Vec::with_capacity(n_draws_total);
        let mut retained_lp = Vec::with_capacity(n_draws_total);
        let mut total_acc_sum = 0.0_f64;
        let mut total_acc_cnt = 0_usize;
        let mut n_divergences = 0_usize;
        let mut n_max_depth_hits = 0_usize;
        let mut total_depth_sum = 0_usize;
        let mut adapted_step_sizes = Vec::with_capacity(cfg.n_chains);

        for c in &outs {
            for d in &c.draws {
                samples.push(d.clone());
            }
            retained_lp.extend_from_slice(&c.log_probs);
            total_acc_sum += c.accept_sum;
            total_acc_cnt += c.accept_count;
            n_divergences += c.divergences;
            n_max_depth_hits += c.max_depth_hits;
            total_depth_sum += c.depth_sum;
            adapted_step_sizes.push(c.adapted_eps);
        }

        let mut summaries = BTreeMap::new();
        for (j, name) in report.param_names.iter().enumerate() {
            let mut col: Vec<f64> = samples.iter().map(|s| s[j]).collect();
            let mean = col.iter().sum::<f64>() / (col.len().max(1) as f64);
            let var = if col.len() > 1 {
                col.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((col.len() - 1) as f64)
            } else {
                0.0
            };
            if !mean.is_finite() || !var.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            let std = var.max(0.0).sqrt();
            col.sort_by(f64::total_cmp);

            let chains_j: Vec<Vec<f64>> = outs
                .iter()
                .map(|c| c.draws.iter().map(|d| d[j]).collect())
                .collect();
            let (r_hat, ess) = split_rhat_and_ess(&chains_j);

            summaries.insert(
                name.clone(),
                McmcParamSummary {
                    median: sorted_quantile(&col, 0.5),
                    mean,
                    std,
                    q16: sorted_quantile(&col, 0.16),
                    q84: sorted_quantile(&col, 0.84),
                    q025: sorted_quantile(&col, 0.025),
                    q975: sorted_quantile(&col, 0.975),
                    r_hat,
                    ess,
                },
            );
        }

        let acceptance_fraction = if total_acc_cnt > 0 {
            total_acc_sum / (total_acc_cnt as f64)
        } else {
            0.0
        };
        let mean_tree_depth = if total_acc_cnt > 0 {
            (total_depth_sum as f64) / (total_acc_cnt as f64)
        } else {
            0.0
        };

        let stopped_early = cancelled.load(Ordering::Relaxed);
        let chain = McmcChain {
            param_names: report.param_names.clone(),
            samples,
            log_prob: retained_lp,
            acceptance_fraction,
            n_walkers: cfg.n_chains,
            n_steps: total_iters,
            burn_in: cfg.n_warmup,
            thin: cfg.thin,
            summaries,
            stopped_early,
        };
        chain.validate_finiteness()?;
        if !mean_tree_depth.is_finite() || adapted_step_sizes.iter().any(|s| !s.is_finite()) {
            return Err(FitError::NonFiniteEvaluation);
        }
        let diag = NutsDiagnostics {
            n_divergences,
            n_max_depth_hits,
            mean_tree_depth,
            adapted_step_sizes,
        };
        Ok((chain, diag))
    }
}

/// Construct a regularized lower-triangular Cholesky factor $L$ ($L L^T \approx \Sigma_\phi$)
/// for Riemannian/Euclidean metric whitening in NUTS.
fn build_metric_cholesky<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    report: &FitReport<X>,
    phi0: &[f64],
    same_latent: bool,
) -> DMatrix<f64> {
    let p = compiled.n_free();
    if same_latent {
        let mut sym = (&report.cov_phi + report.cov_phi.transpose()) * 0.5;
        if sym.iter().all(|v| v.is_finite())
            && let Some(chol) = sym.clone().cholesky()
        {
            return chol.l();
        }
        let eig = sym.clone().symmetric_eigen();
        let ev_max = eig
            .eigenvalues
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0_f64, f64::max);
        if ev_max > 1e-30 {
            let floor = (ev_max * 1e-14).max(1e-28);
            let reg_ev = DVector::from_iterator(
                p,
                eig.eigenvalues.iter().map(|&ev| {
                    if ev.is_finite() && ev > floor {
                        ev
                    } else {
                        floor
                    }
                }),
            );
            sym =
                &eig.eigenvectors * DMatrix::from_diagonal(&reg_ev) * eig.eigenvectors.transpose();
            sym = (&sym + sym.transpose()) * 0.5;
            if let Some(chol) = sym.cholesky() {
                return chol.l();
            }
        }
    }

    // Fallback diagonal metric scaling
    let mut diag = DVector::<f64>::zeros(p);
    for j in 0..p {
        let scale = if same_latent {
            let s = report.cov_phi[(j, j)].max(0.0).sqrt();
            if s.is_finite() && s > 1e-12 {
                s
            } else {
                phi0[j].abs().max(1.0) * 1e-2
            }
        } else {
            let param_idx = compiled.mapping().free_to_param[j];
            let name = &compiled.mapping().names[param_idx];
            let phys_s = report.uncertainties.get(name).copied().unwrap_or(0.0);
            if let ParamRole::Free { transform, .. } = compiled.mapping().roles[param_idx] {
                let dtheta = transform.decode_jet2(phi0[j]).1.abs();
                if phys_s.is_finite() && phys_s > 1e-12 && dtheta > 1e-9 {
                    (phys_s / dtheta).clamp(1e-6, 2.0)
                } else {
                    phi0[j].abs().max(1.0) * 1e-2
                }
            } else {
                1e-2
            }
        };
        diag[j] = scale;
    }
    DMatrix::from_diagonal(&diag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Model;
    use crate::models::Constant;

    #[test]
    fn nuts_sampler_rejects_overflowing_posterior_summaries() {
        let cst = Constant::new("c_");
        let p_c0 = cst.c0();
        let model = Model::leaf(cst);
        let x = [0.0_f64, 1.0, 2.0];
        let y = [1e308_f64, 1e308, 1e308];
        let mut params = model.make_params().unwrap();
        params.set(&p_c0, 1e308).unwrap();
        let rep = model
            .fit(&params, &x, &y)
            .weights(Weights::Sigma(vec![1.0; 3]))
            .run()
            .unwrap();

        let cfg = NutsConfig::default()
            .with_n_chains(2)
            .with_n_warmup(1)
            .with_n_draws(2);
        assert!(matches!(
            NutsSampler::new(cfg).sample_report(&rep, &x, &y, &Weights::Unweighted),
            Err(FitError::NonFiniteEvaluation)
        ));
    }
}
