//! Global multi-dataset fitting with block-angular **Schur complement**
//! Levenberg-Marquardt elimination.
//!
//! Fits $K$ independent datasets $(x_k, y_k, w_k)$ simultaneously when they share
//! a set of global parameters $\theta_g$ while each dataset owns its own local
//! nuisance parameters $\theta_{l,k}$. Eliminating each dataset's local block
//! independently reduces per-iteration linear-algebra cost from
//! $O((p_g + K p_l)^3)$ to $O(K p_l^3 + p_g^3)$ and yields the exact
//! block-inverted global covariance matrix $\Sigma_g$.

use std::collections::BTreeMap;

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::objective::{Loss, Objective, Weights};
use crate::params::{ParamKey, Parameters};
use crate::report::TerminationReason;
use crate::solvers::common::{assemble_normal_equations, eval_scalar_cost};
use crate::tape::{CompiledModel, EvalScratch};

/// Configuration for a single dataset inside a [`GlobalFit`].
#[derive(Debug, Clone)]
pub struct GlobalDataset<'a, X: Copy + Send + Sync + 'static = f64> {
    /// Model expression for this dataset (may reference both global and local parameters).
    pub model: Model<X>,
    /// Local parameters specific to this dataset (excluding shared global parameters).
    pub local_params: Parameters,
    /// Domain coordinates slice.
    pub x: &'a [X],
    /// Observed response values.
    pub y: &'a [f64],
    /// Observation weighting scheme.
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
    /// Total weighted $\chi^2 = \sum_k \chi^2_k$ across all datasets.
    pub chisq: f64,
    /// Total degrees of freedom $\sum_k N_k - (p_g + \sum_k p_{l,k})$.
    pub dof: usize,
    /// Reduced $\chi^2_\nu = \chi^2 / \text{dof}$ (when `dof > 0`).
    pub reduced_chisq: Option<f64>,
    /// Number of outer Schur-complement LM iterations.
    pub niter: usize,
    /// Optimizer termination reason.
    pub termination: TerminationReason,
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
}

/// Global multi-dataset nonlinear least-squares builder & Schur-complement solver.
#[derive(Debug)]
pub struct GlobalFit<'a, X: Copy + Send + Sync + 'static = f64> {
    global_params: Parameters,
    datasets: Vec<GlobalDataset<'a, X>>,
    loss: Loss,
    max_iter: usize,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    scale_covar: Option<bool>,
}

impl<'a, X: Copy + Send + Sync + 'static> GlobalFit<'a, X> {
    /// Start a new global multi-dataset fit with shared `global_params`.
    pub const fn new(global_params: Parameters) -> Self {
        Self {
            global_params,
            datasets: Vec::new(),
            loss: Loss::Linear,
            max_iter: 300,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            scale_covar: None,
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

    /// Compile all datasets and solve jointly using block-angular Schur complement LM.
    pub fn run(self) -> Result<GlobalFitReport> {
        if self.datasets.is_empty() {
            return Err(FitError::InvalidConfig(
                "GlobalFit requires at least one dataset",
            ));
        }
        self.loss.validate()?;

        let global_names = self.global_params.names();
        let global_mapping =
            crate::params::ParamMapping::compile(&global_names, &self.global_params)?;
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
            x: &'a [X],
            y: &'a [f64],
            sqrt_weights: Option<Vec<f64>>,
            /// Map from dataset free index -> Some(global_free_idx) or None (local)
            global_col_map: Vec<(usize, usize)>, // (dataset_free_idx, global_free_idx)
            local_col_map: Vec<usize>,           // dataset_free_idx for local free params
        }

        let mut c_datasets: Vec<CompiledDataset<'a, X>> = Vec::with_capacity(self.datasets.len());
        let mut total_points = 0_usize;
        let mut total_local_free = 0_usize;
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
            let sw = ds.weights.resolve_sqrt_weights(ds.y)?;
            if sw.is_some() {
                all_unweighted = false;
            }
            let n_act = sw
                .as_ref()
                .map_or(ds.y.len(), |s| s.iter().filter(|&&v| v > 0.0).count());
            total_points += n_act;

            let mut merged = self.global_params.clone();
            for (_, lp) in ds.local_params.iter() {
                if merged.get(lp.name.as_str()).is_none() {
                    merged.upsert(lp.clone());
                }
            }
            let compiled = ds.model.compile(&merged)?;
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
                x: ds.x,
                y: ds.y,
                sqrt_weights: sw,
                global_col_map,
                local_col_map,
            });
        }

        let total_free = p_g + total_local_free;
        if total_points < total_free {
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

        let pack_ds_phi = |cd: &CompiledDataset<'a, X>, pg: &[f64], pl: &[f64]| -> Vec<f64> {
            let mut v = vec![0.0_f64; cd.compiled.n_free()];
            for &(ds_idx, g_idx) in &cd.global_col_map {
                v[ds_idx] = pg[g_idx];
            }
            for (l_pos, &ds_idx) in cd.local_col_map.iter().enumerate() {
                v[ds_idx] = pl[l_pos];
            }
            v
        };

        let mut diag_g = vec![1.0_f64; p_g];
        let mut diag_l: Vec<Vec<f64>> = phi_l.iter().map(|v| vec![1.0_f64; v.len()]).collect();
        let mut lambda = 1e-3_f64;
        let mut nu = 2.0_f64;
        let mut niter = 0_usize;
        let mut termination = TerminationReason::MaxIterations;

        for iter in 0..self.max_iter {
            niter = iter + 1;

            // Assemble block normal equations per dataset: (U_k, W_k, V_k, g_gk, g_lk, cost_k)
            let mut u_sum = DMatrix::<f64>::zeros(p_g, p_g);
            let mut g_g_sum = DVector::<f64>::zeros(p_g);
            let mut w_blocks: Vec<DMatrix<f64>> = Vec::with_capacity(k_count);
            let mut v_blocks: Vec<DMatrix<f64>> = Vec::with_capacity(k_count);
            let mut g_l_blocks: Vec<DVector<f64>> = Vec::with_capacity(k_count);
            let mut total_cost = 0.0_f64;

            for k in 0..k_count {
                let cd = &c_datasets[k];
                let phi_k = pack_ds_phi(cd, &phi_g, &phi_l[k]);
                let p_k = cd.compiled.n_free();
                let (vals, jac) = cd
                    .compiled
                    .eval_and_jacobian(&mut scratches[k], cd.x, &phi_k)?;
                let mut h_k = DMatrix::<f64>::zeros(p_k, p_k);
                let mut g_k = DVector::<f64>::zeros(p_k);
                total_cost += assemble_normal_equations(
                    vals,
                    jac,
                    cd.y,
                    cd.sqrt_weights.as_deref(),
                    self.loss,
                    &mut h_k,
                    &mut g_k,
                );

                let p_lk = cd.local_col_map.len();
                let mut w_k = DMatrix::<f64>::zeros(p_g, p_lk);
                let mut v_k = DMatrix::<f64>::zeros(p_lk, p_lk);
                let mut g_lk = DVector::<f64>::zeros(p_lk);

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
                w_blocks.push(w_k);
                v_blocks.push(v_k);
                g_l_blocks.push(g_lk);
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
                    }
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

                // Build Schur complement S = U_damped - sum_k W_k * V_k_damped^-1 * W_k^T
                let mut s_mat = u_sum.clone();
                for j in 0..p_g {
                    s_mat[(j, j)] = (lambda * diag_g[j]).mul_add(diag_g[j], s_mat[(j, j)]);
                }
                let mut g_schur = g_g_sum.clone();
                let mut v_inv_w: Vec<DMatrix<f64>> = Vec::with_capacity(k_count);
                let mut v_inv_g: Vec<DVector<f64>> = Vec::with_capacity(k_count);

                let mut schur_ok = true;
                for k in 0..k_count {
                    let p_lk = v_blocks[k].nrows();
                    if p_lk == 0 {
                        v_inv_w.push(DMatrix::zeros(0, p_g));
                        v_inv_g.push(DVector::zeros(0));
                        continue;
                    }
                    let mut v_d = v_blocks[k].clone();
                    for j in 0..p_lk {
                        v_d[(j, j)] = (lambda * diag_l[k][j]).mul_add(diag_l[k][j], v_d[(j, j)]);
                    }
                    let Some(chol) = v_d.cholesky() else {
                        schur_ok = false;
                        break;
                    };
                    let wt = w_blocks[k].transpose();
                    let vi_wt = chol.solve(&wt);
                    let vi_gl = chol.solve(&g_l_blocks[k]);
                    s_mat -= &w_blocks[k] * &vi_wt;
                    g_schur -= &w_blocks[k] * &vi_gl;
                    v_inv_w.push(vi_wt);
                    v_inv_g.push(vi_gl);
                }

                if !schur_ok {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                }

                let svd_s = s_mat.svd(true, true);
                let Ok(d_g) = svd_s.solve(&g_schur, 1e-14) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };

                // Back-substitute local steps: d_l_k = V_k^-1 (g_l_k - W_k^T d_g)
                let mut d_l: Vec<DVector<f64>> = Vec::with_capacity(k_count);
                for k in 0..k_count {
                    if v_blocks[k].nrows() == 0 {
                        d_l.push(DVector::zeros(0));
                    } else {
                        d_l.push(&v_inv_g[k] - &v_inv_w[k] * &d_g);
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

                let phi_g_try: Vec<f64> = phi_g
                    .iter()
                    .zip(d_g.iter())
                    .map(|(&p0, &dp)| p0 + dp)
                    .collect();
                let phi_l_try: Vec<Vec<f64>> = (0..k_count)
                    .map(|k| {
                        phi_l[k]
                            .iter()
                            .zip(d_l[k].iter())
                            .map(|(&p0, &dp)| p0 + dp)
                            .collect()
                    })
                    .collect();

                let mut cost_try = 0.0_f64;
                let mut eval_ok = true;
                for k in 0..k_count {
                    let cd = &c_datasets[k];
                    let phi_k = pack_ds_phi(cd, &phi_g_try, &phi_l_try[k]);
                    let Ok(vals_k) = cd.compiled.eval(&mut scratches[k], cd.x, &phi_k) else {
                        eval_ok = false;
                        break;
                    };
                    let Ok(ck) = eval_scalar_cost(
                        vals_k,
                        cd.y,
                        cd.sqrt_weights.as_deref(),
                        self.loss,
                        &Objective::LeastSquares,
                    ) else {
                        eval_ok = false;
                        break;
                    };
                    cost_try += ck;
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
                    pred_red = d_g[j].mul_add(lambda.mul_add(d2 * d_g[j], g_g_sum[j]), pred_red);
                }
                for k in 0..k_count {
                    for j in 0..d_l[k].len() {
                        let d2 = (diag_l[k][j] * diag_l[k][j]).max(1e-60);
                        pred_red = d_l[k][j]
                            .mul_add(lambda.mul_add(d2 * d_l[k][j], g_l_blocks[k][j]), pred_red);
                    }
                }
                pred_red *= 0.5;

                if actual_red > 0.0 && pred_red > 0.0 {
                    let rho = actual_red / pred_red;
                    phi_g = phi_g_try;
                    phi_l = phi_l_try;
                    let factor = (1.0 - 2.0f64.mul_add(rho, -1.0).powi(3)).max(1.0 / 3.0);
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

        // Compute exact undamped Schur complement for global covariance Sigma_g = S_0^-1
        let mut s_cov_inv = DMatrix::<f64>::zeros(p_g, p_g);
        let mut chisq = 0.0_f64;
        let mut local_params_out = Vec::with_capacity(k_count);

        for k in 0..k_count {
            let cd = &c_datasets[k];
            let phi_k = pack_ds_phi(cd, &phi_g, &phi_l[k]);
            let p_k = cd.compiled.n_free();
            let (vals, jac) = cd
                .compiled
                .eval_and_jacobian(&mut scratches[k], cd.x, &phi_k)?;
            let mut h_k = DMatrix::<f64>::zeros(p_k, p_k);
            let mut g_k = DVector::<f64>::zeros(p_k);
            let _ = assemble_normal_equations(
                vals,
                jac,
                cd.y,
                cd.sqrt_weights.as_deref(),
                self.loss,
                &mut h_k,
                &mut g_k,
            );
            for i in 0..cd.y.len() {
                let swi = cd.sqrt_weights.as_deref().map_or(1.0, |s| s[i]);
                if cd.sqrt_weights.is_some() && swi <= 0.0 {
                    continue;
                }
                let r = swi * (cd.y[i] - vals[i]);
                chisq = r.mul_add(r, chisq);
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
            if p_lk > 0 {
                let svd_v = v_k.svd(true, true);
                if let Ok(vi_wt) = svd_v.solve(&w_k.transpose(), 1e-13) {
                    s_cov_inv -= &w_k * vi_wt;
                }
            }

            let mut lp_out = self.datasets[k].local_params.clone();
            for (idx, name) in cd.compiled.mapping.names.iter().enumerate() {
                if let Ok(entry) = lp_out.get_mut(name.as_str()) {
                    entry.value = scratches[k].theta[idx];
                }
            }
            local_params_out.push(lp_out);
        }

        let dof = total_points.saturating_sub(total_free);
        let reduced_chisq = (dof > 0).then(|| chisq / (dof as f64));
        let scale_covar = self.scale_covar.unwrap_or(all_unweighted);

        let svd_g = s_cov_inv.svd(true, true);
        let s_vals = &svd_g.singular_values;
        let s_max = s_vals.iter().copied().fold(0.0_f64, f64::max);
        let mut cov_phi_g = if let (Some(u), Some(vt)) = (&svd_g.u, &svd_g.v_t) {
            let tol = s_max * 1e-13;
            let s_inv = DVector::from_iterator(
                s_vals.len(),
                s_vals.iter().map(|&sv| if sv > tol { 1.0 / sv } else { 0.0 }),
            );
            vt.transpose() * DMatrix::from_diagonal(&s_inv) * u.transpose()
        } else {
            return Err(FitError::SingularCovariance);
        };
        if scale_covar && dof > 0 {
            cov_phi_g *= reduced_chisq.unwrap_or(1.0);
        }

        let n_g_total = global_mapping.n_total();
        let mut theta_g = vec![0.0_f64; n_g_total];
        let mut m_g_flat = vec![0.0_f64; n_g_total * p_g];
        let mut dual_s = vec![crate::autodiff::Dual::constant(0.0); global_mapping.max_tie_arity.max(1)];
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

        Ok(GlobalFitReport {
            global_params: global_params_out,
            global_uncertainties,
            global_covariance,
            global_param_names: global_mapping.names,
            local_params: local_params_out,
            chisq,
            dof,
            reduced_chisq,
            niter,
            termination,
        })
    }
}
