//! Multi-model information-criterion comparison (`compare_models`) and
//! $k$-fold / leave-one-out cross-validation (`cross_validate`).

use nalgebra::DMatrix;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::objective::{Loss, Objective, ResolvedWeights, Weights};
use crate::params::Parameters;
use crate::prior::Prior;
use crate::report::FitReport;
use crate::solver::{FitProblem, Solver};
use crate::tape::EvalScratch;

/// Information-criterion comparison entry for a single candidate model.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ModelComparison {
    /// User-provided label for this candidate model.
    pub name: String,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// $\Delta \text{AIC} = \text{AIC} - \text{AIC}_{\min}$.
    pub delta_aic: f64,
    /// Normalized Akaike model probability weight $w_k \in [0, 1]$.
    pub akaike_weight: f64,
    /// Evidence ratio $w_{\text{best}} / w_k = \exp(\Delta \text{AIC} / 2)$.
    pub aic_evidence_ratio: f64,
    /// Small-sample corrected $\text{AICc}$, if defined ($N > p + 1$).
    pub aicc: Option<f64>,
    /// $\Delta \text{AICc}$ relative to the minimum $\text{AICc}$, if all models define `aicc`.
    pub delta_aicc: Option<f64>,
    /// Normalized $\text{AICc}$ weight, if all models define `aicc`.
    pub aicc_weight: Option<f64>,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// $\Delta \text{BIC} = \text{BIC} - \text{BIC}_{\min}$.
    pub delta_bic: f64,
    /// Normalized BIC (Schwarz) model probability weight $w_k \in [0, 1]$.
    pub bic_weight: f64,
    /// BIC evidence ratio $w_{\text{best}} / w_k = \exp(\Delta \text{BIC} / 2)$.
    pub bic_evidence_ratio: f64,
    /// Weighted $\chi^2$ or deviance of the model.
    pub chisq: f64,
    /// Residual degrees of freedom.
    pub dof: usize,
    /// Number of free fitted parameters.
    pub n_params: usize,
}

/// Compare two or more candidate [`FitReport`]s fitted to the same dataset using
/// $\Delta\text{AIC}$, Akaike weights, $\Delta\text{AICc}$, $\Delta\text{BIC}$,
/// BIC weights, and evidence ratios.
///
/// Results are sorted in ascending order of `aic` (best model first).
pub fn compare_models<X: Copy + Send + Sync + 'static>(
    models: &[(&str, &FitReport<X>)],
) -> Result<Vec<ModelComparison>> {
    if models.is_empty() {
        return Err(FitError::InvalidConfig(
            "compare_models requires at least one model",
        ));
    }
    let n_ref = models[0].1.n_data();
    let obj_ref = &models[0].1.objective;
    let scale_ref = models[0].1.scale_covar;
    for &(_, r) in &models[1..] {
        if r.n_data() != n_ref {
            return Err(FitError::LengthMismatch {
                field: "active data points across models",
                expected: n_ref,
                got: r.n_data(),
            });
        }
        if &r.objective != obj_ref || r.scale_covar != scale_ref {
            return Err(FitError::InvalidConfig(
                "compare_models requires all candidate reports to share the same objective and scale_covar",
            ));
        }
        if !r.aic.is_finite() || !r.bic.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }
    }
    if !models[0].1.aic.is_finite() || !models[0].1.bic.is_finite() {
        return Err(FitError::NonFiniteEvaluation);
    }

    let min_aic = models
        .iter()
        .map(|(_, r)| r.aic)
        .fold(f64::INFINITY, f64::min);
    let min_bic = models
        .iter()
        .map(|(_, r)| r.bic)
        .fold(f64::INFINITY, f64::min);

    let all_aicc = models.iter().all(|(_, r)| r.aicc.is_some());
    let min_aicc = if all_aicc {
        Some(
            models
                .iter()
                .filter_map(|(_, r)| r.aicc)
                .fold(f64::INFINITY, f64::min),
        )
    } else {
        None
    };

    let sum_w_aic: f64 = models
        .iter()
        .map(|(_, r)| (-0.5 * (r.aic - min_aic)).exp())
        .sum();
    let sum_w_bic: f64 = models
        .iter()
        .map(|(_, r)| (-0.5 * (r.bic - min_bic)).exp())
        .sum();
    let sum_w_aicc: Option<f64> = min_aicc.map(|ma| {
        models
            .iter()
            .filter_map(|(_, r)| r.aicc)
            .map(|v| (-0.5 * (v - ma)).exp())
            .sum()
    });

    let mut out = Vec::with_capacity(models.len());
    for &(name, r) in models {
        let delta_aic = r.aic - min_aic;
        let raw_aic = (-0.5 * delta_aic).exp();
        let akaike_weight = if sum_w_aic > 0.0 {
            raw_aic / sum_w_aic
        } else {
            0.0
        };
        let aic_evidence_ratio = (0.5 * delta_aic).exp();

        let delta_bic = r.bic - min_bic;
        let raw_bic = (-0.5 * delta_bic).exp();
        let bic_weight = if sum_w_bic > 0.0 {
            raw_bic / sum_w_bic
        } else {
            0.0
        };
        let bic_evidence_ratio = (0.5 * delta_bic).exp();

        let (delta_aicc, aicc_weight) = match (r.aicc, min_aicc, sum_w_aicc) {
            (Some(v), Some(ma), Some(sw)) => {
                let da = v - ma;
                let w = if sw > 0.0 { (-0.5 * da).exp() / sw } else { 0.0 };
                (Some(da), Some(w))
            }
            _ => (None, None),
        };

        out.push(ModelComparison {
            name: name.to_owned(),
            aic: r.aic,
            delta_aic,
            akaike_weight,
            aic_evidence_ratio,
            aicc: r.aicc,
            delta_aicc,
            aicc_weight,
            bic: r.bic,
            delta_bic,
            bic_weight,
            bic_evidence_ratio,
            chisq: r.chisq,
            dof: r.dof,
            n_params: r.compiled.n_free(),
        });
    }

    out.sort_by(|a, b| a.aic.total_cmp(&b.aic));
    Ok(out)
}

/// Cross-validation splitting strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum CvStrategy {
    /// Deterministic shuffled $k$-fold cross-validation.
    KFold {
        /// Number of folds ($2 \le k \le N$).
        k: usize,
        /// PRNG seed for fold shuffling.
        seed: u64,
    },
    /// Exact leave-one-out cross-validation ($k = N$).
    LeaveOneOut,
}

/// Configuration for [`cross_validate`].
#[derive(Debug, Clone)]
pub struct CvConfig {
    /// Splitting strategy (default: 5-fold with fixed seed).
    pub strategy: CvStrategy,
    /// Loss function passed to the inner fit.
    pub loss: Loss,
    /// Statistical objective passed to the inner fit.
    pub objective: Objective,
    /// Optional MAP priors passed to every fold fit.
    pub priors: Vec<Prior>,
}

impl Default for CvConfig {
    fn default() -> Self {
        Self {
            strategy: CvStrategy::KFold {
                k: 5,
                seed: 0xC7_5EED,
            },
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            priors: Vec::new(),
        }
    }
}

impl CvConfig {
    /// Configure $k$-fold cross-validation with a given `k` and RNG `seed`.
    #[must_use]
    pub const fn k_fold(k: usize, seed: u64) -> Self {
        Self {
            strategy: CvStrategy::KFold { k, seed },
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            priors: Vec::new(),
        }
    }

    /// Configure leave-one-out cross-validation.
    #[must_use]
    pub const fn leave_one_out() -> Self {
        Self {
            strategy: CvStrategy::LeaveOneOut,
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            priors: Vec::new(),
        }
    }

    /// Set the robust loss function.
    #[must_use]
    pub const fn with_loss(mut self, loss: Loss) -> Self {
        self.loss = loss;
        self
    }

    /// Set the statistical objective.
    #[must_use]
    pub fn with_objective(mut self, objective: Objective) -> Self {
        self.objective = objective;
        self
    }

    /// Attach MAP priors to every fold fit.
    #[must_use]
    pub fn with_priors(mut self, priors: Vec<Prior>) -> Self {
        self.priors = priors;
        self
    }
}

/// Aggregated out-of-sample cross-validation report.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CvReport {
    /// Validation MSE for each completed fold.
    pub fold_mse: Vec<f64>,
    /// Mean validation MSE across folds.
    pub mean_mse: f64,
    /// Sample standard deviation of validation MSE across folds.
    pub std_mse: f64,
    /// Overall out-of-fold root-mean-square error $\sqrt{\frac{1}{N}\sum_i (y_i - \hat{y}_i^{(-i)})^2}$.
    pub rmse: f64,
    /// Overall out-of-fold whitened / weighted root-mean-square error
    /// ($\sqrt{\chi^2_{\text{oof}} / N_{\text{act}}}$ under `Weights::Sigma`, `Direct`, or
    /// `Covariance` GLS; equals `rmse` when unweighted).
    #[cfg_attr(feature = "serde", serde(default))]
    pub weighted_rmse: f64,
    /// Mean out-of-fold statistical deviance ($2 \cdot \text{cost} / N_{\text{val}}$) evaluated under
    /// `config.objective` and `config.loss`.
    pub mean_deviance: f64,
    /// Out-of-fold predictions aligned with the input `y` slice (`NaN` for failed folds).
    pub predictions: Vec<f64>,
    /// Number of folds where the inner solver returned an error or failed to converge.
    pub n_failed_folds: usize,
}

/// Subset a [`Weights`] configuration to the given training `indices`.
pub(crate) fn subset_weights(weights: &Weights, indices: &[usize]) -> Result<Weights> {
    match weights {
        Weights::Unweighted => Ok(Weights::Unweighted),
        Weights::PoissonNeyman { floor } => Ok(Weights::PoissonNeyman { floor: *floor }),
        Weights::Sigma(s) => {
            let mut out = Vec::with_capacity(indices.len());
            for &i in indices {
                let Some(&v) = s.get(i) else {
                    return Err(FitError::LengthMismatch {
                        field: "sigma",
                        expected: i + 1,
                        got: s.len(),
                    });
                };
                out.push(v);
            }
            Ok(Weights::Sigma(out))
        }
        Weights::Direct(w) => {
            let mut out = Vec::with_capacity(indices.len());
            for &i in indices {
                let Some(&v) = w.get(i) else {
                    return Err(FitError::LengthMismatch {
                        field: "weights",
                        expected: i + 1,
                        got: w.len(),
                    });
                };
                out.push(v);
            }
            Ok(Weights::Direct(out))
        }
        Weights::Covariance(cov) => {
            let n = indices.len();
            let mut sub = DMatrix::<f64>::zeros(n, n);
            for (r, &ir) in indices.iter().enumerate() {
                for (c, &ic) in indices.iter().enumerate() {
                    if ir >= cov.nrows() || ic >= cov.ncols() {
                        return Err(FitError::LengthMismatch {
                            field: "covariance",
                            expected: ir.max(ic) + 1,
                            got: cov.nrows().min(cov.ncols()),
                        });
                    }
                    sub[(r, c)] = cov[(ir, ic)];
                }
            }
            Ok(Weights::Covariance(sub))
        }
    }
}

/// Subset a per-observation [`Objective`] (`PoissonGaussianBg` or `CensoredNormal`)
/// to match `indices`, cloning observation-independent objectives unchanged.
pub(crate) fn subset_objective(objective: &Objective, indices: &[usize]) -> Result<Objective> {
    match objective {
        Objective::PoissonGaussianBg { bg, bg_sigma } => {
            let mut sub_bg = Vec::with_capacity(indices.len());
            let mut sub_sig = Vec::with_capacity(indices.len());
            for &i in indices {
                let Some(&b) = bg.get(i) else {
                    return Err(FitError::LengthMismatch {
                        field: "bg",
                        expected: i + 1,
                        got: bg.len(),
                    });
                };
                let Some(&s) = bg_sigma.get(i) else {
                    return Err(FitError::LengthMismatch {
                        field: "bg_sigma",
                        expected: i + 1,
                        got: bg_sigma.len(),
                    });
                };
                sub_bg.push(b);
                sub_sig.push(s);
            }
            Ok(Objective::PoissonGaussianBg {
                bg: sub_bg,
                bg_sigma: sub_sig,
            })
        }
        Objective::PoissonWStat {
            bg_counts,
            exposure_ratio,
        } => {
            let mut sub_bg = Vec::with_capacity(indices.len());
            for &i in indices {
                let Some(&b) = bg_counts.get(i) else {
                    return Err(FitError::LengthMismatch {
                        field: "bg_counts",
                        expected: i + 1,
                        got: bg_counts.len(),
                    });
                };
                sub_bg.push(b);
            }
            Ok(Objective::PoissonWStat {
                bg_counts: sub_bg,
                exposure_ratio: *exposure_ratio,
            })
        }
        Objective::CensoredNormal { upper_limit } => {
            let mut sub_ul = Vec::with_capacity(indices.len());
            for &i in indices {
                let Some(&u) = upper_limit.get(i) else {
                    return Err(FitError::LengthMismatch {
                        field: "upper_limit",
                        expected: i + 1,
                        got: upper_limit.len(),
                    });
                };
                sub_ul.push(u);
            }
            Ok(Objective::CensoredNormal {
                upper_limit: sub_ul,
            })
        }
        other => Ok(other.clone()),
    }
}

/// Perform $k$-fold or leave-one-out cross-validation of `model` on `(x, y)`.
///
/// Parallelized across folds via `rayon` when the `parallel` feature is enabled.
pub fn cross_validate<X, S>(
    model: &Model<X>,
    params: &Parameters,
    x: &[X],
    y: &[f64],
    weights: &Weights,
    solver: &S,
    config: &CvConfig,
) -> Result<CvReport>
where
    X: Copy + Send + Sync + 'static,
    S: Solver<X> + Clone + Sync,
{
    let n = x.len();
    if n != y.len() {
        return Err(FitError::LengthMismatch {
            field: "y",
            expected: n,
            got: y.len(),
        });
    }
    if n < 2 {
        return Err(FitError::InvalidConfig(
            "cross_validate requires at least 2 data points",
        ));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("y"));
    }
    config.loss.validate()?;
    config.objective.validate(n)?;

    let folds: Vec<Vec<usize>> = match config.strategy {
        CvStrategy::LeaveOneOut => (0..n).map(|i| vec![i]).collect(),
        CvStrategy::KFold { k, seed } => {
            if k < 2 || k > n {
                return Err(FitError::InvalidConfig(
                    "KFold requires 2 <= k <= n_data",
                ));
            }
            let mut perm: Vec<usize> = (0..n).collect();
            let mut rng = splitmix64_next(seed);
            for i in (1..n).rev() {
                rng = splitmix64_next(rng);
                let j = (rng as usize) % (i + 1);
                perm.swap(i, j);
            }
            let mut buckets = vec![Vec::new(); k];
            for (pos, &idx) in perm.iter().enumerate() {
                buckets[pos % k].push(idx);
            }
            buckets
        }
    };

    // Validate weights, priors, and pre-compile once to catch config errors upfront.
    let resolved_full = weights.resolve_whitening(y)?;
    let is_active_pt: Vec<bool> = match &resolved_full {
        ResolvedWeights::Diag(sw) => sw.iter().map(|&s| s > 0.0).collect(),
        _ => vec![true; n],
    };
    let compiled = model.compile(params)?;
    for prior in &config.priors {
        prior.validate(compiled.mapping())?;
    }

    type FoldEval = std::result::Result<
        (
            Vec<(usize, f64)>,
            Option<f64>,
            Option<(f64, usize)>,
            Option<(f64, usize)>,
        ),
        (),
    >;
    let eval_fold = |val_indices: &Vec<usize>| -> FoldEval {
        let mut is_val = vec![false; n];
        for &idx in val_indices {
            is_val[idx] = true;
        }
        let train_indices: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
        let x_train: Vec<X> = train_indices.iter().map(|&i| x[i]).collect();
        let y_train: Vec<f64> = train_indices.iter().map(|&i| y[i]).collect();
        let w_train = subset_weights(weights, &train_indices).map_err(|_| ())?;
        let obj_train = subset_objective(&config.objective, &train_indices).map_err(|_| ())?;
        let resolved = w_train.resolve_whitening(&y_train).map_err(|_| ())?;
        let (sw, cov_l) = match &resolved {
            ResolvedWeights::Unweighted => (None, None),
            ResolvedWeights::Diag(v) => (Some(v.as_slice()), None),
            ResolvedWeights::Cholesky(l) => (None, Some(l)),
        };
        let problem = FitProblem {
            x: &x_train,
            y: &y_train,
            sqrt_weights: sw,
            cov_cholesky: cov_l,
            loss: config.loss,
            objective: obj_train,
            priors: &config.priors,
            scale_covar: w_train.default_scale_covar(),
            callback: None,
            record_history: false,
        };
        let mut scratch = EvalScratch::new(&compiled, x_train.len());
        let report = solver.solve(&compiled, &problem, &mut scratch).map_err(|_| ())?;
        if !report.converged() {
            return Err(());
        }

        let x_val: Vec<X> = val_indices.iter().map(|&i| x[i]).collect();
        let y_val: Vec<f64> = val_indices.iter().map(|&i| y[i]).collect();
        let preds = report.eval(&x_val).map_err(|_| ())?;
        if preds.iter().any(|p| !p.is_finite()) {
            return Err(());
        }

        let mut se_sum = 0.0_f64;
        let mut act_cnt = 0_usize;
        let mut pairs = Vec::with_capacity(val_indices.len());
        for (&idx, &pred) in val_indices.iter().zip(preds.iter()) {
            pairs.push((idx, pred));
            if is_active_pt[idx] {
                let diff = y[idx] - pred;
                se_sum = diff.mul_add(diff, se_sum);
                act_cnt += 1;
            }
        }
        if !se_sum.is_finite() {
            return Err(());
        }
        let mse = (act_cnt > 0).then(|| se_sum / (act_cnt as f64));
        let mut wse_opt: Option<(f64, usize)> = None;
        let dev_opt = if act_cnt > 0 {
            let w_val = subset_weights(weights, val_indices).ok();
            let obj_val = subset_objective(&config.objective, val_indices).ok();
            if let Some(ref wv) = w_val
                && let Ok(res_v) = wv.resolve_whitening(&y_val)
            {
                let wse = match &res_v {
                    ResolvedWeights::Unweighted => Some(se_sum),
                    ResolvedWeights::Diag(sw_v) => {
                        let mut acc = 0.0_f64;
                        for (yv, (&pv, &s)) in y_val.iter().zip(preds.iter().zip(sw_v.iter())) {
                            if s > 0.0 {
                                let wr = s * (*yv - pv);
                                acc = wr.mul_add(wr, acc);
                            }
                        }
                        Some(acc)
                    }
                    ResolvedWeights::Cholesky(l_v) => {
                        let diff = nalgebra::DVector::from_iterator(
                            y_val.len(),
                            y_val.iter().zip(preds.iter()).map(|(&yv, &pv)| yv - pv),
                        );
                        l_v.solve_lower_triangular(&diff)
                            .map(|z| z.dot(&z))
                    }
                };
                if let Some(ws) = wse
                    && ws.is_finite()
                {
                    wse_opt = Some((ws, act_cnt));
                }
                obj_val.and_then(|ov| {
                    let (sw_v, cov_v) = match &res_v {
                        ResolvedWeights::Unweighted => (None, None),
                        ResolvedWeights::Diag(v) => (Some(v.as_slice()), None),
                        ResolvedWeights::Cholesky(l) => (None, Some(l)),
                    };
                    crate::solvers::common::eval_scalar_cost_gls(
                        &preds,
                        &y_val,
                        sw_v,
                        cov_v,
                        config.loss,
                        &ov,
                    )
                    .ok()
                    .map(|c| (2.0 * c, act_cnt))
                })
            } else {
                None
            }
        } else {
            None
        };
        Ok((pairs, mse, dev_opt, wse_opt))
    };

    #[cfg(feature = "parallel")]
    let fold_results: Vec<_> = folds.par_iter().map(eval_fold).collect();
    #[cfg(not(feature = "parallel"))]
    let fold_results: Vec<_> = folds.iter().map(eval_fold).collect();

    let mut fold_mse = Vec::with_capacity(folds.len());
    let mut predictions = vec![f64::NAN; n];
    let mut n_failed_folds = 0_usize;
    let mut total_dev = 0.0_f64;
    let mut total_dev_cnt = 0_usize;
    let mut total_wse = 0.0_f64;
    let mut total_wse_cnt = 0_usize;

    for res in fold_results {
        match res {
            Ok((pairs, mse_opt, dev_opt, wse_opt)) => {
                if let Some(mse) = mse_opt {
                    fold_mse.push(mse);
                }
                if let Some((dev, cnt)) = dev_opt
                    && dev.is_finite()
                {
                    total_dev += dev;
                    total_dev_cnt += cnt;
                }
                if let Some((wse, cnt)) = wse_opt
                    && wse.is_finite()
                {
                    total_wse += wse;
                    total_wse_cnt += cnt;
                }
                for (idx, pred) in pairs {
                    predictions[idx] = pred;
                }
            }
            Err(()) => {
                n_failed_folds += 1;
            }
        }
    }

    if fold_mse.is_empty() {
        return Err(FitError::InvalidConfig(
            "all cross-validation folds failed to converge",
        ));
    }

    let nf = fold_mse.len() as f64;
    let mean_mse = fold_mse.iter().sum::<f64>() / nf;
    let std_mse = if fold_mse.len() > 1 {
        let var = fold_mse
            .iter()
            .map(|&m| (m - mean_mse) * (m - mean_mse))
            .sum::<f64>()
            / ((fold_mse.len() - 1) as f64);
        var.sqrt()
    } else {
        0.0
    };

    let mut total_se = 0.0_f64;
    let mut total_cnt = 0_usize;
    for i in 0..n {
        if is_active_pt[i] && predictions[i].is_finite() {
            let d = y[i] - predictions[i];
            total_se = d.mul_add(d, total_se);
            total_cnt += 1;
        }
    }
    let rmse = if total_cnt > 0 {
        (total_se / (total_cnt as f64)).sqrt()
    } else {
        f64::NAN
    };

    let weighted_rmse = if total_wse_cnt > 0 {
        (total_wse / (total_wse_cnt as f64)).sqrt()
    } else {
        rmse
    };

    let mean_deviance = if total_dev_cnt > 0 {
        total_dev / (total_dev_cnt as f64)
    } else {
        mean_mse
    };
    if !mean_mse.is_finite()
        || !std_mse.is_finite()
        || !rmse.is_finite()
        || !weighted_rmse.is_finite()
        || !mean_deviance.is_finite()
    {
        return Err(FitError::NonFiniteEvaluation);
    }

    Ok(CvReport {
        fold_mse,
        mean_mse,
        std_mse,
        rmse,
        weighted_rmse,
        mean_deviance,
        predictions,
        n_failed_folds,
    })
}

#[inline]
const fn splitmix64_next(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
