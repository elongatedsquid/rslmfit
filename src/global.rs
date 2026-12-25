//! Global multi-dataset fitting with block-angular **Schur complement**
//! Levenberg-Marquardt elimination.
//!
//! Fits $K$ independent datasets $(x_k, y_k, w_k)$ simultaneously when they share
//! a set of global parameters $\theta_g$ while each dataset owns its own local
//! nuisance parameters $\theta_{l,k}$. Eliminating each dataset's local block
//! independently reduces per-iteration linear-algebra cost from
//! $O((p_g + K p_l)^3)$ to $O(K p_l^3 + p_g^3)$ and yields the exact
//! block-inverted global covariance $\Sigma_g$ and marginal local uncertainties
//! $\Sigma_{l,k} = V_k^{-1} + V_k^{-1} W_k^T \Sigma_g W_k V_k^{-1}$.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::objective::{Loss, Objective, ResolvedWeights, Weights};
use crate::params::{ParamKey, Parameter, Parameters};
use crate::prior::{
    Prior, add_priors_covariance_hessian, add_priors_normal_equations, count_effective_prior_terms,
    eval_priors_cost,
};
use crate::report::TerminationReason;
use crate::solver::{CallbackAction, FitProblem, IterationCallback, IterationInfo};
use crate::solvers::common::{assemble_problem_weighted_system, eval_scalar_cost_gls};
use crate::tape::{CompiledModel, EvalScratch};

/// Configuration for a single dataset inside a [`GlobalFit`].
#[derive(Debug, Clone)]
pub struct GlobalDataset<'a, X: Copy + Send + Sync + 'static = f64> {
    /// Model expression for this dataset (may reference both global and local parameters).
    pub model: Model<X>,
    /// Local parameters specific to this dataset (excluding shared global parameters).
    pub local_params: Parameters,
    /// Optional MAP priors / regularization penalties specific to this dataset's parameters.
    pub local_priors: Vec<Prior>,
    /// Domain coordinates slice.
    pub x: &'a [X],
    /// Observed response values.
    pub y: &'a [f64],
    /// Observation weighting scheme (including correlated [`Weights::Covariance`]).
    pub weights: Weights,
}

/// Converged result of a [`GlobalFit`].
#[derive(Debug, Clone)]
pub struct GlobalFitReport {
    /// Converged shared global [`Parameters`].
    pub global_params: Parameters,
    /// Marginal $1\sigma$ standard errors of global parameters keyed by name.
    pub global_uncertainties: BTreeMap<String, f64>,
    /// Physical covariance matrix $\Sigma_g$ of the shared global parameters
    /// (ordered by `global_param_names`).
    pub global_covariance: DMatrix<f64>,
    /// Ordered names of global parameters corresponding to `global_covariance`.
    pub global_param_names: Vec<String>,
    /// Converged local [`Parameters`] for each dataset `0..K`.
    pub local_params: Vec<Parameters>,
    /// Marginal $1\sigma$ standard errors of local parameters for each dataset `0..K`
    /// computed via the exact block-inverse $\Sigma_{l,k} = V_k^{-1} + V_k^{-1} W_k^T \Sigma_g W_k V_k^{-1}$.
    pub local_uncertainties: Vec<BTreeMap<String, f64>>,
    /// Total weighted $\chi^2$ or deviance across all datasets.
    pub chisq: f64,
    /// Total residual degrees of freedom ($\operatorname{round}(\sum_k N_k - \text{EDF})$).
    pub dof: usize,
    /// Continuous penalized effective degrees of freedom $\operatorname{tr}(\Sigma_{\phi,\text{unscaled}} H_{\text{data}})$
    /// (equals total free parameters when unpenalized, strictly less under active global/local priors).
    pub effective_dof: f64,
    /// Reduced $\chi^2_\nu = \chi^2 / (\sum_k N_k - \text{EDF})$ (when residual DOF $> 0$).
    pub reduced_chisq: Option<f64>,
    /// Number of outer Schur-complement LM iterations.
    pub niter: usize,
    /// Optimizer termination reason.
    pub termination: TerminationReason,
    /// Per-iteration total objective cost recorded when history recording is enabled.
    pub cost_history: Vec<f64>,
}

impl GlobalFitReport {
    /// Return `true` if the global solver converged.
    #[inline]
    pub const fn converged(&self) -> bool {
        self.termination.is_converged()
    }

    /// Look up the best-fit value of a global parameter.
    pub fn global_value(&self, key: impl ParamKey) -> Result<f64> {
        self.global_params.value(key)
    }

    /// Look up the marginal $1\sigma$ standard error of a global parameter.
    pub fn global_stderr(&self, key: impl ParamKey) -> Result<f64> {
        let name = key.as_param_name();
        self.global_uncertainties
            .get(name)
            .copied()
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    }

    /// Look up the best-fit value of a local parameter in dataset `dataset_idx`.
    pub fn local_value(&self, dataset_idx: usize, key: impl ParamKey) -> Result<f64> {
        let lp = self
            .local_params
            .get(dataset_idx)
            .ok_or(FitError::InvalidConfig("dataset_idx out of bounds"))?;
        lp.value(key)
    }

    /// Look up the marginal $1\sigma$ standard error of a local parameter in dataset `dataset_idx`.
    pub fn local_stderr(&self, dataset_idx: usize, key: impl ParamKey) -> Result<f64> {
        let name = key.as_param_name();
        let lu = self
            .local_uncertainties
            .get(dataset_idx)
            .ok_or(FitError::InvalidConfig("dataset_idx out of bounds"))?;
        lu.get(name)
            .copied()
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    }
}

/// Column-equilibrated symmetric positive-semidefinite pseudoinverse $M^+$ via
/// symmetric eigendecomposition, discarding zero and negative numerical-noise eigenvalues
/// (e.g., from floating-point cancellation in Schur complements) so the result is always
/// symmetric PSD.
fn equilibrated_pinv(m: &DMatrix<f64>, rel_tol: f64) -> Option<DMatrix<f64>> {
    let n = m.nrows();
    if n == 0 {
        return Some(DMatrix::zeros(0, 0));
    }
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    let d: Vec<f64> = (0..n)
        .map(|i| {
            let s = m[(i, i)].abs().sqrt();
            if s > 1e-30 { s } else { 1.0 }
        })
        .collect();
    let mut scaled = DMatrix::<f64>::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            let v = 0.5 * (m[(r, c)] + m[(c, r)]) / (d[r] * d[c]);
            if !v.is_finite() {
                return None;
            }
            scaled[(r, c)] = v;
        }
    }
    let eig = nalgebra::SymmetricEigen::new(scaled);
    if !eig.eigenvalues.iter().all(|v| v.is_finite())
        || !eig.eigenvectors.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let lam_max = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    if !lam_max.is_finite() {
        return None;
    }
    let tol = lam_max * rel_tol;
    let lam_inv = DVector::from_iterator(
        n,
        eig.eigenvalues
            .iter()
            .map(|&ev| if ev > tol { 1.0 / ev } else { 0.0 }),
    );
    let mut inv = &eig.eigenvectors * DMatrix::from_diagonal(&lam_inv) * eig.eigenvectors.transpose();
    for r in 0..n {
        for c in 0..n {
            inv[(r, c)] /= d[r] * d[c];
            if !inv[(r, c)].is_finite() {
                return None;
            }
        }
    }
    for r in 0..n {
        inv[(r, r)] = inv[(r, r)].max(0.0);
        for c in (r + 1)..n {
            let sym = 0.5 * (inv[(r, c)] + inv[(c, r)]);
            inv[(r, c)] = sym;
            inv[(c, r)] = sym;
        }
    }
    Some(inv)
}

/// Column-equilibrated linear solve $M x = b$ via SVD.
fn equilibrated_solve_vec(m: &DMatrix<f64>, b: &DVector<f64>, rel_tol: f64) -> Option<DVector<f64>> {
    let n = m.nrows();
    if n == 0 {
        return Some(DVector::zeros(0));
    }
    if !m.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    let d: Vec<f64> = (0..n)
        .map(|i| {
            let s = m[(i, i)].abs().sqrt();
            if s > 1e-30 { s } else { 1.0 }
        })
        .collect();
    let mut scaled = DMatrix::<f64>::zeros(n, n);
    let mut b_scaled = DVector::<f64>::zeros(n);
    for r in 0..n {
        let br = b[r] / d[r];
        if !br.is_finite() {
            return None;
        }
        b_scaled[r] = br;
        for c in 0..n {
            let v = m[(r, c)] / (d[r] * d[c]);
            if !v.is_finite() {
                return None;
            }
            scaled[(r, c)] = v;
        }
    }
    let svd = scaled.svd(true, true);
    let mut x = svd.solve(&b_scaled, rel_tol).ok()?;
    for r in 0..n {
        x[r] /= d[r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Global multi-dataset nonlinear solver with block-angular Schur-complement elimination.
pub struct GlobalFit<'a, X: Copy + Send + Sync + 'static = f64> {
    global_params: Parameters,
    datasets: Vec<GlobalDataset<'a, X>>,
    loss: Loss,
    objective: Objective,
    priors: Vec<Prior>,
    max_iter: usize,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    scale_covar: Option<bool>,
    callback: Option<IterationCallback>,
    record_history: bool,
}

impl<X: Copy + Send + Sync + 'static + fmt::Debug> fmt::Debug for GlobalFit<'_, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlobalFit")
            .field("global_params", &self.global_params)
            .field("datasets", &self.datasets)
            .field("loss", &self.loss)
            .field("objective", &self.objective)
            .field("priors", &self.priors)
            .field("max_iter", &self.max_iter)
            .field("ftol", &self.ftol)
            .field("xtol", &self.xtol)
            .field("gtol", &self.gtol)
            .field("scale_covar", &self.scale_covar)
            .field("has_callback", &self.callback.is_some())
            .field("record_history", &self.record_history)
            .finish()
    }
}

impl<'a, X: Copy + Send + Sync + 'static> GlobalFit<'a, X> {
    /// Start a new global multi-dataset fit with shared `global_params`.
    pub const fn new(global_params: Parameters) -> Self {
        Self {
            global_params,
            datasets: Vec::new(),
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            priors: Vec::new(),
            max_iter: 300,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            scale_covar: None,
            callback: None,
            record_history: false,
        }
    }

    /// Add a dataset `(model, local_params, x, y, weights)` to the global fit.
    pub fn add_dataset(
        mut self,
        model: Model<X>,
        local_params: Parameters,
        x: &'a [X],
        y: &'a [f64],
        weights: Weights,
    ) -> Self {
        self.datasets.push(GlobalDataset {
            model,
            local_params,
            local_priors: Vec::new(),
            x,
            y,
            weights,
        });
        self
    }

    /// Add a dataset `(model, local_params, x, y, weights)` together with dataset-local
    /// MAP [`Prior`]s (e.g., per-dataset baseline smoothness or amplitude priors).
    pub fn add_dataset_with_priors(
        mut self,
        model: Model<X>,
        local_params: Parameters,
        x: &'a [X],
        y: &'a [f64],
        weights: Weights,
        local_priors: impl IntoIterator<Item = Prior>,
    ) -> Self {
        self.datasets.push(GlobalDataset {
            model,
            local_params,
            local_priors: local_priors.into_iter().collect(),
            x,
            y,
            weights,
        });
        self
    }

    /// Set the robust M-estimator [`Loss`] (default [`Loss::Linear`]).
    pub const fn loss(mut self, loss: Loss) -> Self {
        self.loss = loss;
        self
    }

    /// Set the statistical [`Objective`] (default [`Objective::LeastSquares`]).
    pub fn objective(mut self, objective: Objective) -> Self {
        self.objective = objective;
        self
    }

    /// Attach a Bayesian log-prior / regularization penalty on global parameters.
    pub fn prior(mut self, prior: Prior) -> Self {
        self.priors.push(prior);
        self
    }

    /// Attach multiple Bayesian log-priors / regularization penalties on global parameters.
    pub fn priors(mut self, priors: impl IntoIterator<Item = Prior>) -> Self {
        self.priors.extend(priors);
        self
    }

    /// Set maximum outer Schur-complement LM iterations (default `300`).
    pub const fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Override covariance scaling by $s^2 = \chi^2 / \text{dof}$.
    pub const fn scale_covar(mut self, scale: bool) -> Self {
        self.scale_covar = Some(scale);
        self
    }

    /// Attach a per-iteration observer / early-stopping callback.
    pub fn callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(&IterationInfo) -> CallbackAction + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(callback));
        self
    }

    /// Enable or disable recording per-iteration total objective cost in
    /// [`GlobalFitReport::cost_history`].
    pub const fn record_history(mut self, enabled: bool) -> Self {
        self.record_history = enabled;
        self
    }

    /// Compile all datasets and solve jointly using block-angular Schur complement LM.
    pub fn run(self) -> Result<GlobalFitReport> {
        if self.datasets.is_empty() {
            return Err(FitError::InvalidConfig(
                "GlobalFit requires at least one dataset",
            ));
        }
        self.loss.validate()?;
        if !self.loss.is_linear() && self.objective != Objective::LeastSquares {
            return Err(FitError::InvalidConfig(
                "non-linear robust Loss is only supported with Objective::LeastSquares",
            ));
        }

        let global_names = self.global_params.names();
        let global_mapping =
            crate::params::ParamMapping::compile(&global_names, &self.global_params)?;
        for prior in &self.priors {
            prior.validate(&global_mapping)?;
        }
        let p_g = global_mapping.n_free();
        if p_g == 0 {
            return Err(FitError::NoFreeParameters);
        }
        let free_global_names: Vec<String> = global_mapping
            .free_to_param
            .iter()
            .map(|&pi| global_mapping.names[pi].clone())
            .collect();

        // Compile each dataset with merged (global_params U local_params)
        struct CompiledDataset<'a, X: Copy + Send + Sync + 'static> {
            compiled: CompiledModel<X>,
            local_priors: Vec<Prior>,
            x: &'a [X],
            y: &'a [f64],
            sqrt_weights: Option<Vec<f64>>,
            cov_cholesky: Option<DMatrix<f64>>,
            /// Map from dataset free index -> Some(global_free_idx)
            global_col_map: Vec<(usize, usize)>,
            /// Dataset free indices belonging to local free params
            local_col_map: Vec<usize>,
        }

        let mut c_datasets: Vec<CompiledDataset<'a, X>> = Vec::with_capacity(self.datasets.len());
        let mut total_points = 0_usize;
        let mut total_local_free = 0_usize;
        let mut total_local_prior_terms = 0_usize;
        let mut all_unweighted = true;

        for ds in &self.datasets {
            if ds.x.len() != ds.y.len() {
                return Err(FitError::LengthMismatch {
                    field: "y",
                    expected: ds.x.len(),
                    got: ds.y.len(),
                });
            }
            if ds.y.iter().any(|v| !v.is_finite()) {
                return Err(FitError::NonFiniteInput("y"));
            }
            self.objective.validate(ds.y.len())?;
            if matches!(ds.weights, Weights::Covariance(_))
                && !matches!(
                    self.objective,
                    Objective::LeastSquares | Objective::StudentT { .. }
                )
            {
                return Err(FitError::InvalidConfig(
                    "Weights::Covariance is only supported with Objective::LeastSquares or Objective::StudentT",
                ));
            }
            let resolved_w = ds.weights.resolve_whitening(ds.y)?;
            let (sw, cov_cholesky, n_act) = match resolved_w {
                ResolvedWeights::Unweighted => (None, None, ds.y.len()),
                ResolvedWeights::Diag(v) => {
                    all_unweighted = false;
                    let cnt = v.iter().filter(|&&s| s > 0.0).count();
                    (Some(v), None, cnt)
                }
                ResolvedWeights::Cholesky(l) => {
                    all_unweighted = false;
                    (None, Some(l), ds.y.len())
                }
            };
            total_points += n_act;

            let mut merged = ds.model.make_params()?;
            for (_, gp) in self.global_params.iter() {
                merged.upsert(gp.clone());
            }
            for (_, lp) in ds.local_params.iter() {
                if self.global_params.get(lp.name.as_str()).is_some() {
                    return Err(FitError::DuplicateParameter(lp.name.clone()));
                }
                merged.upsert(lp.clone());
            }
            let compiled = ds.model.compile(&merged)?;
            for lp in &ds.local_priors {
                lp.validate(compiled.mapping())?;
            }
            total_local_prior_terms += count_effective_prior_terms(&ds.local_priors);
            let mut global_col_map = Vec::new();
            let mut local_col_map = Vec::new();
            for (ds_free_idx, &param_idx) in compiled.mapping.free_to_param.iter().enumerate() {
                let pname = &compiled.mapping.names[param_idx];
                if let Some(g_pos) = free_global_names.iter().position(|gn| gn == pname) {
                    global_col_map.push((ds_free_idx, g_pos));
                } else {
                    local_col_map.push(ds_free_idx);
                }
            }
            total_local_free += local_col_map.len();
            c_datasets.push(CompiledDataset {
                compiled,
                local_priors: ds.local_priors.clone(),
                x: ds.x,
                y: ds.y,
                sqrt_weights: sw,
                cov_cholesky,
                global_col_map,
                local_col_map,
            });
        }

        let total_free = p_g + total_local_free;
        let n_prior_terms = count_effective_prior_terms(&self.priors) + total_local_prior_terms;
        if total_points + n_prior_terms < total_free {
            return Err(FitError::NotEnoughData {
                data_points: total_points,
                free_params: total_free,
            });
        }

        let k_count = c_datasets.len();
        let mut phi_g = global_mapping.initial_phi().to_vec();
        let mut phi_l: Vec<Vec<f64>> = c_datasets
            .iter()
            .map(|cd| {
                let init = cd.compiled.initial_phi();
                cd.local_col_map.iter().map(|&idx| init[idx]).collect()
            })
            .collect();

        let mut scratches: Vec<EvalScratch> = c_datasets
            .iter()
            .map(|cd| EvalScratch::new(&cd.compiled, cd.x.len()))
            .collect();

        // Scratch for decoding global_mapping when evaluating global priors
        let n_g_total = global_mapping.n_total();
        let mut g_scratch = EvalScratch::new(&c_datasets[0].compiled, 1);
        let decode_global_to_scratch = |pg: &[f64], sc: &mut EvalScratch| {
            if sc.theta.len() < n_g_total {
                sc.theta.resize(n_g_total, 0.0);
            }
            if sc.m_jac.len() < n_g_total * p_g {
                sc.m_jac.resize(n_g_total * p_g, 0.0);
            }
            let arity = global_mapping.max_tie_arity.max(1);
            if sc.tie_dual.len() < arity {
                sc.tie_dual
                    .resize(arity, crate::autodiff::Dual::constant(0.0));
            }
            global_mapping.decode_values_and_jacobian(
                pg,
                &mut sc.theta[..n_g_total],
                &mut sc.m_jac[..n_g_total * p_g],
                &mut sc.tie_dual[..arity],
            );
        };

        let pack_ds_phi_into =
            |cd: &CompiledDataset<'a, X>, pg: &[f64], pl: &[f64], out: &mut [f64]| {
                out.fill(0.0);
                for &(ds_idx, g_idx) in &cd.global_col_map {
                    out[ds_idx] = pg[g_idx];
                }
                for (l_pos, &ds_idx) in cd.local_col_map.iter().enumerate() {
                    out[ds_idx] = pl[l_pos];
                }
            };

        let mut diag_g = vec![1.0_f64; p_g];
        let mut diag_l: Vec<Vec<f64>> = phi_l.iter().map(|v| vec![1.0_f64; v.len()]).collect();
        let mut lambda = 1e-3_f64;
        let mut nu = 2.0_f64;
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        // Pre-allocate outer/inner LM workspaces once across all iterations.
        let mut u_sum = DMatrix::<f64>::zeros(p_g, p_g);
        let mut g_g_sum = DVector::<f64>::zeros(p_g);
        let mut w_blocks: Vec<DMatrix<f64>> = c_datasets
            .iter()
            .map(|cd| DMatrix::<f64>::zeros(p_g, cd.local_col_map.len()))
            .collect();
        let mut v_blocks: Vec<DMatrix<f64>> = c_datasets
            .iter()
            .map(|cd| {
                let pl = cd.local_col_map.len();
                DMatrix::<f64>::zeros(pl, pl)
            })
            .collect();
        let mut g_l_blocks: Vec<DVector<f64>> = c_datasets
            .iter()
            .map(|cd| DVector::<f64>::zeros(cd.local_col_map.len()))
            .collect();
        let mut jw_bufs: Vec<DMatrix<f64>> = c_datasets
            .iter()
            .map(|cd| DMatrix::<f64>::zeros(cd.x.len(), cd.compiled.n_free()))
            .collect();
        let mut rw_bufs: Vec<DVector<f64>> = c_datasets
            .iter()
            .map(|cd| DVector::<f64>::zeros(cd.x.len()))
            .collect();
        let mut h_bufs: Vec<DMatrix<f64>> = c_datasets
            .iter()
            .map(|cd| {
                let pk = cd.compiled.n_free();
                DMatrix::<f64>::zeros(pk, pk)
            })
            .collect();
        let mut g_bufs: Vec<DVector<f64>> = c_datasets
            .iter()
            .map(|cd| DVector::<f64>::zeros(cd.compiled.n_free()))
            .collect();
        let mut phi_k_bufs: Vec<Vec<f64>> = c_datasets
            .iter()
            .map(|cd| vec![0.0_f64; cd.compiled.n_free()])
            .collect();

        let mut s_mat = DMatrix::<f64>::zeros(p_g, p_g);
        let mut g_schur = DVector::<f64>::zeros(p_g);
        let mut v_d_bufs: Vec<DMatrix<f64>> = c_datasets
            .iter()
            .map(|cd| {
                let pl = cd.local_col_map.len();
                DMatrix::<f64>::zeros(pl, pl)
            })
            .collect();
        let mut v_inv_w: Vec<DMatrix<f64>> = c_datasets
            .iter()
            .map(|cd| DMatrix::<f64>::zeros(cd.local_col_map.len(), p_g))
            .collect();
        let mut v_inv_g: Vec<DVector<f64>> = c_datasets
            .iter()
            .map(|cd| DVector::<f64>::zeros(cd.local_col_map.len()))
            .collect();
        let mut d_l: Vec<DVector<f64>> = c_datasets
            .iter()
            .map(|cd| DVector::<f64>::zeros(cd.local_col_map.len()))
            .collect();
        let mut phi_g_try = vec![0.0_f64; p_g];
        let mut phi_l_try: Vec<Vec<f64>> = phi_l.iter().map(|v| vec![0.0_f64; v.len()]).collect();

        for iter in 0..self.max_iter {
            niter = iter + 1;

            u_sum.fill(0.0);
            g_g_sum.fill(0.0);
            let mut total_cost = 0.0_f64;

            for k in 0..k_count {
                let cd = &c_datasets[k];
                let m_k = cd.x.len();
                let p_k = cd.compiled.n_free();
                pack_ds_phi_into(cd, &phi_g, &phi_l[k], &mut phi_k_bufs[k]);
                let _ = cd
                    .compiled
                    .eval_and_jacobian(&mut scratches[k], cd.x, &phi_k_bufs[k])?;
                nfev += 1;
                let jw_k = &mut jw_bufs[k];
                let rw_k = &mut rw_bufs[k];
                jw_k.fill(0.0);
                rw_k.fill(0.0);
                let ds_prob = FitProblem {
                    x: cd.x,
                    y: cd.y,
                    sqrt_weights: cd.sqrt_weights.as_deref(),
                    cov_cholesky: cd.cov_cholesky.as_ref(),
                    loss: self.loss,
                    objective: self.objective.clone(),
                    priors: &[],
                    scale_covar: false,
                    callback: None,
                    record_history: false,
                };
                total_cost += assemble_problem_weighted_system(
                    &scratches[k].reg_vals[..m_k],
                    &scratches[k].reg_jacs[..m_k * p_k],
                    &ds_prob,
                    &cd.compiled,
                    &scratches[k],
                    jw_k,
                    rw_k,
                )?;
                let h_k = &mut h_bufs[k];
                let g_k = &mut g_bufs[k];
                h_k.gemm_tr(1.0, jw_k, jw_k, 0.0);
                g_k.gemv_tr(1.0, jw_k, rw_k, 0.0);
                if !cd.local_priors.is_empty() {
                    total_cost += add_priors_normal_equations(
                        &cd.local_priors,
                        cd.compiled.mapping(),
                        &scratches[k],
                        h_k,
                        g_k,
                    )?;
                }

                let w_k = &mut w_blocks[k];
                let v_k = &mut v_blocks[k];
                let g_lk = &mut g_l_blocks[k];
                w_k.fill(0.0);
                v_k.fill(0.0);
                g_lk.fill(0.0);

                for &(di, gi) in &cd.global_col_map {
                    g_g_sum[gi] += g_k[di];
                    for &(dj, gj) in &cd.global_col_map {
                        u_sum[(gi, gj)] += h_k[(di, dj)];
                    }
                    for (lj, &dj) in cd.local_col_map.iter().enumerate() {
                        w_k[(gi, lj)] = h_k[(di, dj)];
                    }
                }
                for (li, &di) in cd.local_col_map.iter().enumerate() {
                    g_lk[li] = g_k[di];
                    for (lj, &dj) in cd.local_col_map.iter().enumerate() {
                        v_k[(li, lj)] = h_k[(di, dj)];
                    }
                }
            }

            // Add global priors to (u_sum, g_g_sum, total_cost)
            if !self.priors.is_empty() {
                decode_global_to_scratch(&phi_g, &mut g_scratch);
                total_cost += add_priors_normal_equations(
                    &self.priors,
                    &global_mapping,
                    &g_scratch,
                    &mut u_sum,
                    &mut g_g_sum,
                )?;
            }

            // Update adaptive diagonal column scaling and check gradient optimality
            let r_norm = if total_cost > 1e-300 {
                (2.0 * total_cost).sqrt()
            } else {
                0.0
            };
            let mut max_cos = 0.0_f64;
            for j in 0..p_g {
                let cn = u_sum[(j, j)].max(0.0).sqrt();
                diag_g[j] = if iter == 0 {
                    if cn > 1e-30 { cn } else { 1.0 }
                } else {
                    diag_g[j].max(cn)
                };
                if total_cost > 1e-300 && cn > 1e-300 {
                    max_cos = max_cos.max(g_g_sum[j].abs() / (cn * r_norm));
                } else if g_g_sum[j].abs() > 0.0 && total_cost <= 1e-300 {
                    max_cos = f64::INFINITY;
                }
            }
            for k in 0..k_count {
                for j in 0..v_blocks[k].nrows() {
                    let cn = v_blocks[k][(j, j)].max(0.0).sqrt();
                    diag_l[k][j] = if iter == 0 {
                        if cn > 1e-30 { cn } else { 1.0 }
                    } else {
                        diag_l[k][j].max(cn)
                    };
                    if total_cost > 1e-300 && cn > 1e-300 {
                        max_cos = max_cos.max(g_l_blocks[k][j].abs() / (cn * r_norm));
                    } else if g_l_blocks[k][j].abs() > 0.0 && total_cost <= 1e-300 {
                        max_cos = f64::INFINITY;
                    }
                }
            }
            if self.record_history {
                cost_history.push(total_cost);
            }
            if let Some(cb) = &self.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost: total_cost,
                    grad_norm: max_cos,
                    lambda,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if max_cos <= self.gtol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            let mut accepted = false;
            for _inner in 0..48 {
                if lambda > 1e16 {
                    break;
                }

                s_mat.copy_from(&u_sum);
                for j in 0..p_g {
                    s_mat[(j, j)] += (lambda * diag_g[j]) * diag_g[j];
                }
                g_schur.copy_from(&g_g_sum);

                let mut schur_ok = true;
                for k in 0..k_count {
                    let p_lk = v_blocks[k].nrows();
                    if p_lk == 0 {
                        continue;
                    }
                    v_d_bufs[k].copy_from(&v_blocks[k]);
                    for j in 0..p_lk {
                        v_d_bufs[k][(j, j)] += (lambda * diag_l[k][j]) * diag_l[k][j];
                    }
                    let Some(chol) = v_d_bufs[k].clone().cholesky() else {
                        schur_ok = false;
                        break;
                    };
                    w_blocks[k].transpose_to(&mut v_inv_w[k]);
                    chol.solve_mut(&mut v_inv_w[k]);
                    v_inv_g[k].copy_from(&g_l_blocks[k]);
                    chol.solve_mut(&mut v_inv_g[k]);
                    s_mat.gemm(-1.0, &w_blocks[k], &v_inv_w[k], 1.0);
                    g_schur.gemv(-1.0, &w_blocks[k], &v_inv_g[k], 1.0);
                }

                if !schur_ok {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                }

                let Some(d_g) = equilibrated_solve_vec(&s_mat, &g_schur, 1e-14) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };

                for k in 0..k_count {
                    if v_blocks[k].nrows() > 0 {
                        d_l[k].copy_from(&v_inv_g[k]);
                        d_l[k].gemv(-1.0, &v_inv_w[k], &d_g, 1.0);
                    }
                }

                let g_step_done = d_g
                    .iter()
                    .zip(phi_g.iter())
                    .all(|(&dp, &pv)| dp.abs() <= self.xtol * (pv.abs() + self.xtol));
                let l_step_done = (0..k_count).all(|k| {
                    d_l[k]
                        .iter()
                        .zip(phi_l[k].iter())
                        .all(|(&dp, &pv)| dp.abs() <= self.xtol * (pv.abs() + self.xtol))
                });
                if g_step_done && l_step_done {
                    termination = TerminationReason::StepTolerance;
                    accepted = true;
                    break;
                }

                for j in 0..p_g {
                    phi_g_try[j] = phi_g[j] + d_g[j];
                }
                for k in 0..k_count {
                    for (dst, (&p0, &dp)) in
                        phi_l_try[k].iter_mut().zip(phi_l[k].iter().zip(d_l[k].iter()))
                    {
                        *dst = p0 + dp;
                    }
                }

                let mut cost_try = 0.0_f64;
                let mut eval_ok = true;
                for k in 0..k_count {
                    let cd = &c_datasets[k];
                    pack_ds_phi_into(cd, &phi_g_try, &phi_l_try[k], &mut phi_k_bufs[k]);
                    let Ok(vals_k) = cd.compiled.eval(&mut scratches[k], cd.x, &phi_k_bufs[k]) else {
                        eval_ok = false;
                        break;
                    };
                    nfev += 1;
                    let Ok(ck) = eval_scalar_cost_gls(
                        vals_k,
                        cd.y,
                        cd.sqrt_weights.as_deref(),
                        cd.cov_cholesky.as_ref(),
                        self.loss,
                        &self.objective,
                    ) else {
                        eval_ok = false;
                        break;
                    };
                    cost_try += ck;
                    if !cd.local_priors.is_empty() {
                        match eval_priors_cost(
                            &cd.local_priors,
                            cd.compiled.mapping(),
                            &scratches[k],
                        ) {
                            Ok(lpc) => cost_try += lpc,
                            Err(_) => {
                                eval_ok = false;
                                break;
                            }
                        }
                    }
                }
                if eval_ok && !self.priors.is_empty() {
                    decode_global_to_scratch(&phi_g_try, &mut g_scratch);
                    match eval_priors_cost(&self.priors, &global_mapping, &g_scratch) {
                        Ok(pc) => cost_try += pc,
                        Err(_) => eval_ok = false,
                    }
                }
                if !eval_ok {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                }

                let actual_red = total_cost - cost_try;
                let mut pred_red = 0.0_f64;
                for j in 0..p_g {
                    let d2 = (diag_g[j] * diag_g[j]).max(1e-60);
                    pred_red += d_g[j] * (lambda * d2 * d_g[j] + g_g_sum[j]);
                }
                for k in 0..k_count {
                    for j in 0..d_l[k].len() {
                        let d2 = (diag_l[k][j] * diag_l[k][j]).max(1e-60);
                        pred_red += d_l[k][j] * (lambda * d2 * d_l[k][j] + g_l_blocks[k][j]);
                    }
                }
                pred_red *= 0.5;

                if actual_red > 0.0 && pred_red > 0.0 {
                    let rho = actual_red / pred_red;
                    std::mem::swap(&mut phi_g, &mut phi_g_try);
                    std::mem::swap(&mut phi_l, &mut phi_l_try);
                    let factor = (1.0 - (2.0f64 * rho + -1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-15);
                    nu = 2.0;
                    accepted = true;

                    let tol_scale = total_cost.max(1e-30);
                    if actual_red <= self.ftol * tol_scale
                        && pred_red <= self.ftol * tol_scale
                        && rho <= 2.0
                    {
                        termination = TerminationReason::CostTolerance;
                    }
                    break;
                }

                lambda *= nu;
                nu *= 2.0;
            }

            if !accepted {
                termination = TerminationReason::Stagnated;
                break;
            }
            if termination.is_converged() {
                break;
            }
        }

        // Compute exact undamped Schur complement for global & local covariances
        let mut s_cov_inv = DMatrix::<f64>::zeros(p_g, p_g);
        let mut u_data_sum = DMatrix::<f64>::zeros(p_g, p_g);
        let mut w_data_blocks: Vec<DMatrix<f64>> = Vec::with_capacity(k_count);
        let mut v_data_blocks: Vec<DMatrix<f64>> = Vec::with_capacity(k_count);
        let mut chisq = 0.0_f64;
        let mut robust_abs_resids: Vec<f64> = Vec::new();
        let mut local_params_out = Vec::with_capacity(k_count);
        let mut v_inv_blocks: Vec<DMatrix<f64>> = Vec::with_capacity(k_count);
        let mut w_final_blocks: Vec<DMatrix<f64>> = Vec::with_capacity(k_count);

        for k in 0..k_count {
            let cd = &c_datasets[k];
            let m_k = cd.x.len();
            pack_ds_phi_into(cd, &phi_g, &phi_l[k], &mut phi_k_bufs[k]);
            let phi_k = &phi_k_bufs[k];
            let p_k = cd.compiled.n_free();
            let _ = cd
                .compiled
                .eval_and_jacobian(&mut scratches[k], cd.x, phi_k)?;
            let mut jw_k = DMatrix::<f64>::zeros(m_k, p_k);
            let mut rw_k = DVector::<f64>::zeros(m_k);
            let ds_prob = FitProblem {
                x: cd.x,
                y: cd.y,
                sqrt_weights: cd.sqrt_weights.as_deref(),
                cov_cholesky: cd.cov_cholesky.as_ref(),
                loss: self.loss,
                objective: self.objective.clone(),
                priors: &[],
                scale_covar: false,
                callback: None,
                record_history: false,
            };
            let ds_cost = assemble_problem_weighted_system(
                &scratches[k].reg_vals[..m_k],
                &scratches[k].reg_jacs[..m_k * p_k],
                &ds_prob,
                &cd.compiled,
                &scratches[k],
                &mut jw_k,
                &mut rw_k,
            )?;
            // Use exact expected Fisher information rows sqrt((nu + 1) / (nu + 3)) * J_w0 for StudentT covariance.
            if let Objective::StudentT { nu } = self.objective {
                let fisher_scale = ((nu + 1.0) / (nu + 3.0)).sqrt();
                let jac_k = &scratches[k].reg_jacs[..m_k * p_k];
                if let Some(ref l) = cd.cov_cholesky {
                    let j_mat = DMatrix::from_column_slice(m_k, p_k, jac_k);
                    if let Some(jw0) = l.solve_lower_triangular(&j_mat) {
                        for i in 0..m_k {
                            for c in 0..p_k {
                                jw_k[(i, c)] = fisher_scale * jw0[(i, c)];
                            }
                        }
                    }
                } else {
                    for i in 0..m_k {
                        let swi = cd.sqrt_weights.as_deref().map_or(1.0, |s| s[i]);
                        let w = fisher_scale * swi;
                        for c in 0..p_k {
                            jw_k[(i, c)] = w * jac_k[c * m_k + i];
                        }
                    }
                }
            }
            let h_data_k = jw_k.transpose() * &jw_k;
            let p_lk_data = cd.local_col_map.len();
            let mut w_dk = DMatrix::<f64>::zeros(p_g, p_lk_data);
            let mut v_dk = DMatrix::<f64>::zeros(p_lk_data, p_lk_data);
            for &(di, gi) in &cd.global_col_map {
                for &(dj, gj) in &cd.global_col_map {
                    u_data_sum[(gi, gj)] += h_data_k[(di, dj)];
                }
                for (lj, &dj) in cd.local_col_map.iter().enumerate() {
                    w_dk[(gi, lj)] = h_data_k[(di, dj)];
                }
            }
            for (li, &di) in cd.local_col_map.iter().enumerate() {
                for (lj, &dj) in cd.local_col_map.iter().enumerate() {
                    v_dk[(li, lj)] = h_data_k[(di, dj)];
                }
            }
            w_data_blocks.push(w_dk);
            v_data_blocks.push(v_dk);

            let mut h_k = h_data_k;
            if !cd.local_priors.is_empty() {
                let mut dummy_lk = DVector::<f64>::zeros(p_k);
                let _ = add_priors_covariance_hessian(
                    &cd.local_priors,
                    cd.compiled.mapping(),
                    &scratches[k],
                    &mut h_k,
                    &mut dummy_lk,
                )?;
            }

            if self.objective == Objective::LeastSquares {
                if let Some(ref l) = cd.cov_cholesky {
                    let diff = DVector::from_iterator(
                        m_k,
                        cd.y.iter()
                            .zip(scratches[k].reg_vals[..m_k].iter())
                            .map(|(&yi, &fi)| yi - fi),
                    );
                    if let Some(z) = l.solve_lower_triangular(&diff) {
                        for &zi in z.iter() {
                            chisq += zi * zi;
                            if !self.loss.is_linear() {
                                robust_abs_resids.push(zi.abs());
                            }
                        }
                    }
                } else {
                    for i in 0..m_k {
                        let swi = cd.sqrt_weights.as_deref().map_or(1.0, |s| s[i]);
                        if cd.sqrt_weights.is_some() && swi <= 0.0 {
                            continue;
                        }
                        let r = swi * (cd.y[i] - scratches[k].reg_vals[i]);
                        chisq += r * r;
                        if !self.loss.is_linear() {
                            robust_abs_resids.push(r.abs());
                        }
                    }
                }
            } else {
                chisq += 2.0_f64 * ds_cost;
            }

            let p_lk = cd.local_col_map.len();
            let mut u_k = DMatrix::<f64>::zeros(p_g, p_g);
            let mut w_k = DMatrix::<f64>::zeros(p_g, p_lk);
            let mut v_k = DMatrix::<f64>::zeros(p_lk, p_lk);
            for &(di, gi) in &cd.global_col_map {
                for &(dj, gj) in &cd.global_col_map {
                    u_k[(gi, gj)] = h_k[(di, dj)];
                }
                for (lj, &dj) in cd.local_col_map.iter().enumerate() {
                    w_k[(gi, lj)] = h_k[(di, dj)];
                }
            }
            for (li, &di) in cd.local_col_map.iter().enumerate() {
                for (lj, &dj) in cd.local_col_map.iter().enumerate() {
                    v_k[(li, lj)] = h_k[(di, dj)];
                }
            }
            s_cov_inv += &u_k;
            let v_inv = if p_lk > 0 {
                let vi = equilibrated_pinv(&v_k, 1e-13).unwrap_or_else(|| DMatrix::zeros(p_lk, p_lk));
                s_cov_inv -= &w_k * &vi * w_k.transpose();
                vi
            } else {
                DMatrix::zeros(0, 0)
            };
            v_inv_blocks.push(v_inv);
            w_final_blocks.push(w_k);

            let mut lp_out = self.datasets[k].local_params.clone();
            for (idx, name) in cd.compiled.mapping.names.iter().enumerate() {
                if self.global_params.get(name.as_str()).is_some() {
                    continue;
                }
                let val = scratches[k].theta[idx];
                if let Ok(entry) = lp_out.get_mut(name.as_str()) {
                    entry.value = val;
                } else {
                    lp_out.upsert(Parameter::new(name.clone(), val));
                }
            }
            local_params_out.push(lp_out);
        }

        if !self.priors.is_empty() {
            decode_global_to_scratch(&phi_g, &mut g_scratch);
            let mut dummy_g = DVector::<f64>::zeros(p_g);
            let _ = add_priors_covariance_hessian(
                &self.priors,
                &global_mapping,
                &g_scratch,
                &mut s_cov_inv,
                &mut dummy_g,
            )?;
        }

        let mut cov_phi_g =
            equilibrated_pinv(&s_cov_inv, 1e-13).ok_or(FitError::SingularCovariance)?;

        let penalized =
            !self.priors.is_empty() || c_datasets.iter().any(|cd| !cd.local_priors.is_empty());
        let effective_dof = if penalized {
            let mut edf_acc = 0.0_f64;
            for r in 0..p_g {
                for c in 0..p_g {
                    edf_acc += cov_phi_g[(r, c)] * u_data_sum[(r, c)];
                }
            }
            for k in 0..k_count {
                let p_lk = c_datasets[k].local_col_map.len();
                if p_lk == 0 {
                    continue;
                }
                let vi_wt = &v_inv_blocks[k] * w_final_blocks[k].transpose();
                let cov_gl_u = -&cov_phi_g * vi_wt.transpose();
                let cov_ll_u = &v_inv_blocks[k] + (&vi_wt * &cov_phi_g * vi_wt.transpose());
                for r in 0..p_g {
                    for c in 0..p_lk {
                        edf_acc += (2.0 * cov_gl_u[(r, c)]) * w_data_blocks[k][(r, c)];
                    }
                }
                for r in 0..p_lk {
                    for c in 0..p_lk {
                        edf_acc += cov_ll_u[(r, c)] * v_data_blocks[k][(r, c)];
                    }
                }
            }
            edf_acc.clamp(0.0, total_free as f64)
        } else {
            total_free as f64
        };

        let eff_resid_dof = if penalized {
            ((total_points as f64) - effective_dof).max(0.0)
        } else {
            total_points.saturating_sub(total_free) as f64
        };
        let dof = if penalized {
            eff_resid_dof.round().max(0.0) as usize
        } else {
            total_points.saturating_sub(total_free)
        };
        let reduced_chisq = (eff_resid_dof > 1e-6).then(|| chisq / eff_resid_dof);
        let scale_covar = self
            .scale_covar
            .unwrap_or(self.objective == Objective::LeastSquares && all_unweighted);

        let var_scale = if self.objective == Objective::LeastSquares && scale_covar && eff_resid_dof > 1e-6 {
            if self.loss.is_linear() {
                reduced_chisq.unwrap_or(1.0)
            } else if !robust_abs_resids.is_empty() {
                robust_abs_resids.sort_by(f64::total_cmp);
                let mid = robust_abs_resids.len() / 2;
                let mad = if robust_abs_resids.len().is_multiple_of(2) {
                    0.5 * (robust_abs_resids[mid - 1] + robust_abs_resids[mid])
                } else {
                    robust_abs_resids[mid]
                };
                let sigma_mad = mad / 0.674_489_750_196_081_7;
                if sigma_mad > 0.0 {
                    (sigma_mad * sigma_mad) * (robust_abs_resids.len() as f64) / eff_resid_dof
                } else {
                    reduced_chisq.unwrap_or(1.0)
                }
            } else {
                reduced_chisq.unwrap_or(1.0)
            }
        } else {
            1.0
        };
        cov_phi_g *= var_scale;

        // Compute marginal local uncertainties for every dataset via block inverse:
        //   Sigma_{l,k} = var_scale * V_k^{-1} + (V_k^{-1} W_k^T) * cov_phi_g * (W_k V_k^{-1})
        let mut local_uncertainties = Vec::with_capacity(k_count);
        for k in 0..k_count {
            let cd = &c_datasets[k];
            let p_lk = cd.local_col_map.len();
            let p_k = cd.compiled.n_free();
            let n_k_total = cd.compiled.n_total_params();

            // Build full latent covariance for dataset k's free parameters (global + local)
            let mut cov_phi_k = DMatrix::<f64>::zeros(p_k, p_k);
            for &(di, gi) in &cd.global_col_map {
                for &(dj, gj) in &cd.global_col_map {
                    cov_phi_k[(di, dj)] = cov_phi_g[(gi, gj)];
                }
            }
            if p_lk > 0 {
                let vi_wt = &v_inv_blocks[k] * w_final_blocks[k].transpose();
                let cov_gl = -&cov_phi_g * vi_wt.transpose(); // p_g x p_lk
                let cov_ll = (&v_inv_blocks[k] * var_scale) + (&vi_wt * &cov_phi_g * vi_wt.transpose());
                for &(di, gi) in &cd.global_col_map {
                    for (lj, &dj) in cd.local_col_map.iter().enumerate() {
                        cov_phi_k[(di, dj)] = cov_gl[(gi, lj)];
                        cov_phi_k[(dj, di)] = cov_gl[(gi, lj)];
                    }
                }
                for (li, &di) in cd.local_col_map.iter().enumerate() {
                    for (lj, &dj) in cd.local_col_map.iter().enumerate() {
                        cov_phi_k[(di, dj)] = cov_ll[(li, lj)];
                    }
                }
            }

            let m_k_mat =
                DMatrix::from_column_slice(n_k_total, p_k, &scratches[k].m_jac[..n_k_total * p_k]);
            let cov_theta_k = &m_k_mat * &cov_phi_k * m_k_mat.transpose();
            let mut lu_map = BTreeMap::new();
            for (idx, name) in cd.compiled.mapping.names.iter().enumerate() {
                if self.global_params.get(name.as_str()).is_some() {
                    continue;
                }
                lu_map.insert(name.clone(), cov_theta_k[(idx, idx)].max(0.0).sqrt());
            }
            local_uncertainties.push(lu_map);
        }

        let mut theta_g = vec![0.0_f64; n_g_total];
        let mut m_g_flat = vec![0.0_f64; n_g_total * p_g];
        let mut dual_s =
            vec![crate::autodiff::Dual::constant(0.0); global_mapping.max_tie_arity.max(1)];
        global_mapping.decode_values_and_jacobian(&phi_g, &mut theta_g, &mut m_g_flat, &mut dual_s);
        let m_g = DMatrix::from_column_slice(n_g_total, p_g, &m_g_flat);
        let global_covariance = &m_g * &cov_phi_g * m_g.transpose();

        let mut global_params_out = self.global_params.clone();
        let mut global_uncertainties = BTreeMap::new();
        for (idx, name) in global_mapping.names.iter().enumerate() {
            if let Ok(entry) = global_params_out.get_mut(name.as_str()) {
                entry.value = theta_g[idx];
            }
            global_uncertainties.insert(
                name.clone(),
                global_covariance[(idx, idx)].max(0.0).sqrt(),
            );
        }

        if !chisq.is_finite()
            || !effective_dof.is_finite()
            || !var_scale.is_finite()
            || reduced_chisq.is_some_and(|rc| !rc.is_finite())
            || theta_g.iter().any(|v| !v.is_finite())
            || !global_covariance.iter().all(|v| v.is_finite())
            || global_uncertainties.values().any(|v| !v.is_finite())
            || local_params_out
                .iter()
                .any(|lp| lp.iter().any(|(_, p)| !p.value.is_finite()))
            || local_uncertainties
                .iter()
                .any(|lu| lu.values().any(|v| !v.is_finite()))
        {
            return Err(FitError::NonFiniteEvaluation);
        }

        Ok(GlobalFitReport {
            global_params: global_params_out,
            global_uncertainties,
            global_covariance,
            global_param_names: global_mapping.names,
            local_params: local_params_out,
            local_uncertainties,
            chisq,
            dof,
            effective_dof,
            reduced_chisq,
            niter,
            termination,
            cost_history,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Constant, Linear};

    #[test]
    fn test_global_fit_rejects_overflowing_chisq_as_non_finite() {
        let mut global_params = Parameters::new();
        global_params
            .insert(Parameter::new("l_slope", 1.0))
            .expect("insert global");
        let model = Model::leaf(Linear::new("l_")) + Model::leaf(Constant::new("c0_"));
        let mut lp = Parameters::new();
        lp.insert(Parameter::new("l_intercept", 0.0))
            .expect("insert intercept");
        lp.insert(Parameter::new("c0_c0", 0.0))
            .expect("insert c0");
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [1e200, -1e200, 1e200, -1e200];
        let res = GlobalFit::new(global_params)
            .max_iter(4)
            .add_dataset(model, lp, &x, &y, Weights::Unweighted)
            .run();
        assert!(
            matches!(
                res,
                Err(FitError::NonFiniteEvaluation | FitError::SingularCovariance)
            ),
            "expected typed error for overflowing chisq, got {res:?}"
        );
    }

    #[test]
    fn test_equilibrated_pinv_discards_negative_schur_cancellation_eigenvalues() {
        // Simulates a Schur complement S = U - W V^+ W^T with a small negative numerical-noise
        // eigenvalue (-1e-12) alongside a positive eigenvalue (1.0).
        let m = DMatrix::from_row_slice(2, 2, &[-1e-12, 0.0, 0.0, 1.0]);
        let pinv = equilibrated_pinv(&m, 1e-13).expect("PSD pseudoinverse");
        assert!(pinv[(0, 0)] >= 0.0, "negative variance diag: {}", pinv[(0, 0)]);
        assert!((pinv[(0, 0)]).abs() <= 1e-15);
        assert!((pinv[(1, 1)] - 1.0).abs() <= 1e-12);
    }
}
