//! Target 12 (Layer 6): Multi-dataset, ODR, batch, and post-fit inference fuzzing.
//!
//! Covers [`GlobalFit`], [`MultiOutputModel`], [`ComplexModel`], [`OdrBuilder`],
//! batch fitting (`fit_batch`, `fit_batch_heterogeneous`, `fit_batch_with_params`),
//! `FitReport` diagnostics/bands/HC0–HC3/F-test/LRT/Kaastra, 1D/2D/derived profile
//! likelihood, all 5 bootstrap methods + BCa, [`EnsembleSampler`], [`NutsSampler`],
//! [`compare_models`], and [`cross_validate`].

use arbitrary::Unstructured;
use nalgebra::DMatrix;
use rslmfit::models::{Constant, Exponential, Gaussian, Linear, Lorentzian, Quadratic};
use rslmfit::{
    BatchConfig, BootstrapConfig, BootstrapMethod, CallbackAction, ChannelPoint, ComplexModel,
    CovarianceMode, CvConfig, CvStrategy, EnsembleSampler, FitReport, GlobalFit, GlobalFitReport,
    Loss, McmcConfig, Model, MultiOutputModel, NutsConfig, NutsSampler, Objective, OdrBuilder,
    OdrMethod, Parameter, Parameters, Prior, ProfileOptions, SandwichKind, Tie, TrustRegionLm,
    Weights, compare_models, cross_validate,
};

use crate::rng::{
    Regime, assert_fit_report_invariants, assert_mcmc_chain_invariants, draw_adversarial_f64,
    draw_regime, draw_smooth_f64, draw_sorted_grid,
};

/// Assert structural and finiteness invariants on any `Ok(GlobalFitReport)`.
fn assert_global_report_invariants(rep: &GlobalFitReport, n_datasets: usize) {
    assert_eq!(rep.local_params.len(), n_datasets);
    assert_eq!(rep.local_uncertainties.len(), n_datasets);
    let ng = rep.global_param_names.len();
    assert_eq!(rep.global_covariance.nrows(), ng);
    assert_eq!(rep.global_covariance.ncols(), ng);
    assert!(
        rep.chisq.is_finite() && rep.chisq >= -1e-12,
        "invalid GlobalFitReport.chisq = {:?}",
        rep.chisq
    );
    assert!(
        rep.effective_dof.is_finite() && rep.effective_dof >= 0.0,
        "invalid GlobalFitReport.effective_dof = {:?}",
        rep.effective_dof
    );
    if let Some(rc) = rep.reduced_chisq {
        assert!(rc.is_finite() && rc >= -1e-12, "invalid reduced_chisq = {rc:?}");
    }
    for &c in &rep.cost_history {
        assert!(c.is_finite(), "non-finite GlobalFitReport cost_history entry: {c:?}");
    }
    for (r, name) in rep.global_param_names.iter().enumerate() {
        let val = rep
            .global_value(name.as_str())
            .expect("global param present");
        assert!(val.is_finite(), "non-finite global param `{name}`: {val:?}");
        let se = rep
            .global_stderr(name.as_str())
            .expect("global stderr present");
        assert!(
            se.is_finite() && se >= 0.0,
            "invalid global stderr for `{name}`: {se:?}"
        );
        let diag = rep.global_covariance[(r, r)];
        assert!(
            diag.is_finite() && diag >= -1e-12,
            "invalid global covariance diag ({r},{r}): {diag:?}"
        );
        for c in 0..ng {
            let v1 = rep.global_covariance[(r, c)];
            let v2 = rep.global_covariance[(c, r)];
            assert!(v1.is_finite(), "non-finite global cov ({r},{c}): {v1:?}");
            let scale = diag.abs().max(rep.global_covariance[(c, c)].abs()).max(v1.abs());
            assert!(
                (v1 - v2).abs() <= 1e-9 * (1.0 + scale),
                "asymmetric global cov ({r},{c}): {v1:?} vs {v2:?}"
            );
        }
    }
    for k in 0..n_datasets {
        for (name, p) in rep.local_params[k].iter() {
            assert!(
                p.value.is_finite(),
                "non-finite local param `{name}` in dataset {k}: {:?}",
                p.value
            );
        }
        for (name, &se) in &rep.local_uncertainties[k] {
            assert!(
                se.is_finite() && se >= 0.0,
                "invalid local stderr `{name}` in dataset {k}: {se:?}"
            );
        }
    }
}

/// Assert structural and finiteness invariants on any `Ok(DMatrix<f64>)` covariance matrix.
fn assert_cov_matrix_invariants(cov: &DMatrix<f64>, ctx: &str) {
    assert_eq!(cov.nrows(), cov.ncols(), "{ctx}: non-square covariance");
    let n = cov.nrows();
    for r in 0..n {
        let d = cov[(r, r)];
        assert!(
            d.is_finite() && d >= -1e-12,
            "{ctx}: invalid diagonal ({r},{r}) = {d:?}"
        );
        for c in 0..n {
            let v1 = cov[(r, c)];
            let v2 = cov[(c, r)];
            assert!(v1.is_finite(), "{ctx}: non-finite entry ({r},{c}) = {v1:?}");
            let scale = d.abs().max(cov[(c, c)].abs()).max(v1.abs());
            assert!(
                (v1 - v2).abs() <= 1e-9 * (1.0 + scale),
                "{ctx}: asymmetric ({r},{c}): {v1:?} vs {v2:?}"
            );
        }
    }
}

/// Build a fast `TrustRegionLm` solver with capped iteration budget.
fn fast_lm(max_iter: usize) -> TrustRegionLm {
    let mut s = TrustRegionLm::default();
    s.max_iter = max_iter;
    s
}

// ============================================================================
// Sub-dispatch A: GlobalFit (Schur complement vs Stacked MultiOutputModel)
// ============================================================================

fn sub_dispatch_a_global_fit(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<()> {
    match regime {
        Regime::Smooth => sub_dispatch_a_smooth(u),
        Regime::Adversarial => sub_dispatch_a_adversarial(u),
    }
}

fn sub_dispatch_a_smooth(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let k_ds = u.int_in_range(2_usize..=3)?;
    let n_pts = u.int_in_range(7_usize..=16)?;
    let use_sigma_weights = u.arbitrary::<bool>()?;
    let use_local_priors = u.arbitrary::<bool>()?;

    let true_center = draw_smooth_f64(u, -1.5, 1.5)?;
    let true_sigma = draw_smooth_f64(u, 0.6, 2.0)?;
    // Span [-3.5, 3.5] with smooth jitter so `true_center` always lies strictly inside the grid.
    let step = 7.0 / ((n_pts - 1) as f64);
    let mut x = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let base = step.mul_add(i as f64, -3.5);
        let jitter = draw_smooth_f64(u, -0.2 * step, 0.2 * step)?;
        x.push(base + jitter);
    }

    let mut ys: Vec<Vec<f64>> = Vec::with_capacity(k_ds);
    let mut sigmas: Vec<Vec<f64>> = Vec::with_capacity(k_ds);
    let mut init_amps = Vec::with_capacity(k_ds);
    let mut init_offs = Vec::with_capacity(k_ds);

    for _ in 0..k_ds {
        let amp = draw_smooth_f64(u, 1.5, 5.0)?;
        let off = draw_smooth_f64(u, -1.0, 1.0)?;
        init_amps.push(amp * draw_smooth_f64(u, 0.85, 1.15)?);
        init_offs.push(off + draw_smooth_f64(u, -0.2, 0.2)?);
        let mut yk = Vec::with_capacity(n_pts);
        let mut sk = Vec::with_capacity(n_pts);
        for &xi in &x {
            let z = (xi - true_center) / true_sigma;
            let noise = draw_smooth_f64(u, -0.04, 0.04)?;
            yk.push(amp.mul_add((-0.5 * z * z).exp(), off) + noise);
            sk.push(draw_smooth_f64(u, 0.1, 0.6)?);
        }
        ys.push(yk);
        sigmas.push(sk);
    }

    // Shared global parameters: sh_amplitude fixed at 1.0, sh_center & sh_sigma free.
    let mut global_params = Parameters::new();
    let mut p_amp = Parameter::new("sh_amplitude", 1.0);
    p_amp.vary = false;
    let _ = global_params.insert(p_amp);

    let init_center = true_center + draw_smooth_f64(u, -0.35, 0.35)?;
    let init_sigma = (true_sigma * draw_smooth_f64(u, 0.8, 1.2)?).clamp(0.3, 3.5);
    let mut p_cen = Parameter::new("sh_center", init_center);
    p_cen.min = -3.5;
    p_cen.max = 3.5;
    let _ = global_params.insert(p_cen);

    let mut p_sig = Parameter::new("sh_sigma", init_sigma);
    p_sig.min = 0.2;
    p_sig.max = 4.0;
    let _ = global_params.insert(p_sig);

    // Small ridge priors on global params to keep both Schur and stacked well-conditioned.
    let global_priors = vec![
        Prior::gaussian("sh_center", 0.0, 5.0),
        Prior::gaussian("sh_sigma", 1.2, 3.0),
    ];

    let mut gfit = GlobalFit::new(global_params.clone())
        .priors(global_priors.clone())
        .max_iter(80)
        .record_history(true);

    let mut stacked_params = global_params;
    let mut stacked_priors = global_priors;
    let mut channel_models: Vec<Model<f64>> = Vec::with_capacity(k_ds);

    for k in 0..k_ds {
        let g = Gaussian::new("sh_");
        let a_name = format!("amp{k}_");
        let o_name = format!("off{k}_");
        let c_amp = Constant::new(&a_name);
        let c_off = Constant::new(&o_name);
        let ds_model = Model::leaf(g) * Model::leaf(c_amp.clone()) + Model::leaf(c_off.clone());
        channel_models.push(ds_model.clone());

        let mut lp = Parameters::new();
        let mut pa = Parameter::new(c_amp.c0().as_str(), init_amps[k]);
        pa.min = 0.1;
        pa.max = 20.0;
        let _ = lp.insert(pa.clone());
        let mut po = Parameter::new(c_off.c0().as_str(), init_offs[k]);
        po.min = -10.0;
        po.max = 10.0;
        let _ = lp.insert(po.clone());
        stacked_params.upsert(pa);
        stacked_params.upsert(po);

        let ds_weights = if use_sigma_weights {
            Weights::Sigma(sigmas[k].clone())
        } else {
            Weights::Unweighted
        };

        if use_local_priors {
            let lpriors = vec![
                Prior::gaussian(c_amp.c0().as_str(), 3.0, 5.0),
                Prior::gaussian(c_off.c0().as_str(), 0.0, 5.0),
            ];
            stacked_priors.extend(lpriors.clone());
            gfit = gfit.add_dataset_with_priors(ds_model, lp, &x, &ys[k], ds_weights, lpriors);
        } else {
            gfit = gfit.add_dataset(ds_model, lp, &x, &ys[k], ds_weights);
        }
    }

    let g_rep = match gfit.run() {
        Ok(r) => {
            assert_global_report_invariants(&r, k_ds);
            r
        }
        Err(_) => return Ok(()),
    };

    // Build equivalent stacked MultiOutputModel + TrustRegionLm.
    let stacked_rep: Option<FitReport<ChannelPoint<f64>>> = if k_ds == 2 {
        let mo = MultiOutputModel::new([channel_models[0].clone(), channel_models[1].clone()]);
        let y_rows: Vec<[f64; 2]> = (0..n_pts).map(|i| [ys[0][i], ys[1][i]]).collect();
        let (xs, y_flat) = MultiOutputModel::stack_data(&x, &y_rows).expect("stack_data 2");
        let w_stacked = if use_sigma_weights {
            let s_rows: Vec<[f64; 2]> = (0..n_pts).map(|i| [sigmas[0][i], sigmas[1][i]]).collect();
            MultiOutputModel::<f64, 2>::stack_sigmas(&s_rows)
        } else {
            Weights::Unweighted
        };
        mo.fit(&stacked_params, &xs, &y_flat)
            .weights(w_stacked)
            .priors(stacked_priors)
            .solver(fast_lm(100))
            .run()
            .ok()
    } else {
        let mo = MultiOutputModel::new([
            channel_models[0].clone(),
            channel_models[1].clone(),
            channel_models[2].clone(),
        ]);
        let y_rows: Vec<[f64; 3]> = (0..n_pts)
            .map(|i| [ys[0][i], ys[1][i], ys[2][i]])
            .collect();
        let (xs, y_flat) = MultiOutputModel::stack_data(&x, &y_rows).expect("stack_data 3");
        let w_stacked = if use_sigma_weights {
            let s_rows: Vec<[f64; 3]> = (0..n_pts)
                .map(|i| [sigmas[0][i], sigmas[1][i], sigmas[2][i]])
                .collect();
            MultiOutputModel::<f64, 3>::stack_sigmas(&s_rows)
        } else {
            Weights::Unweighted
        };
        mo.fit(&stacked_params, &xs, &y_flat)
            .weights(w_stacked)
            .priors(stacked_priors)
            .solver(fast_lm(100))
            .run()
            .ok()
    };

    if let Some(s_rep) = stacked_rep {
        assert_fit_report_invariants(&s_rep, &stacked_params, n_pts * k_ds);
        if g_rep.converged() && s_rep.converged() && s_rep.condition_number <= 1e5 {
            // Compare converged chisq and global/local parameters.
            let cost_scale = 1.0 + g_rep.chisq.abs().max(s_rep.chisq.abs());
            assert!(
                (g_rep.chisq - s_rep.chisq).abs() <= 1e-4 * cost_scale,
                "GlobalFit vs stacked MultiOutput chisq mismatch: global={} vs stacked={}",
                g_rep.chisq,
                s_rep.chisq
            );
            for pname in ["sh_center", "sh_sigma"] {
                let vg = g_rep.global_value(pname).expect("global val");
                let vs = s_rep.value(pname).expect("stacked val");
                let tol = 1e-3 * (1.0 + vg.abs().max(vs.abs()));
                assert!(
                    (vg - vs).abs() <= tol,
                    "GlobalFit vs stacked `{pname}` mismatch: global={vg} vs stacked={vs} (tol={tol})"
                );
            }
            for k in 0..k_ds {
                for lname in [format!("amp{k}_c0"), format!("off{k}_c0")] {
                    let vg = g_rep.local_value(k, lname.as_str()).expect("local val");
                    let vs = s_rep.value(lname.as_str()).expect("stacked local val");
                    let tol = 1e-3 * (1.0 + vg.abs().max(vs.abs()));
                    assert!(
                        (vg - vs).abs() <= tol,
                        "GlobalFit vs stacked local `{lname}` mismatch: global={vg} vs stacked={vs}"
                    );
                }
            }
        }
    }
    Ok(())
}

fn sub_dispatch_a_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let k_ds = u.int_in_range(0_usize..=3)?;
    let dup_name = u.arbitrary::<bool>()?;
    let stop_early = u.arbitrary::<bool>()?;
    let bad_loss_obj = u.arbitrary::<bool>()?;

    let mut global_params = Parameters::new();
    let _ = global_params.insert(Parameter::new("l_slope", draw_adversarial_f64(u)?));

    let mut xs_vec: Vec<Vec<f64>> = Vec::with_capacity(k_ds);
    let mut ys_vec: Vec<Vec<f64>> = Vec::with_capacity(k_ds);
    for _ in 0..k_ds {
        let nx = u.int_in_range(0_usize..=6)?;
        let ny = if u.arbitrary::<bool>()? {
            nx
        } else {
            u.int_in_range(0_usize..=6)?
        };
        let mut xk = Vec::with_capacity(nx);
        let mut yk = Vec::with_capacity(ny);
        for _ in 0..nx {
            xk.push(draw_adversarial_f64(u)?);
        }
        for _ in 0..ny {
            yk.push(draw_adversarial_f64(u)?);
        }
        xs_vec.push(xk);
        ys_vec.push(yk);
    }

    let mut gfit = GlobalFit::new(global_params)
        .max_iter(u.int_in_range(0_usize..=8)?)
        .record_history(true);
    if bad_loss_obj {
        gfit = gfit
            .loss(Loss::Huber(draw_adversarial_f64(u)?))
            .objective(Objective::PoissonCash);
    }
    if stop_early {
        gfit = gfit.callback(|info| {
            if info.iter >= 1 {
                CallbackAction::Stop
            } else {
                CallbackAction::Continue
            }
        });
    }

    for k in 0..k_ds {
        let lin = Linear::new("l_");
        let c = Constant::new(format!("c{k}_"));
        let model = Model::leaf(lin) + Model::leaf(c.clone());
        let mut lp = Parameters::new();
        let _ = lp.insert(Parameter::new("l_intercept", draw_adversarial_f64(u)?));
        let _ = lp.insert(Parameter::new(c.c0().as_str(), draw_adversarial_f64(u)?));
        if dup_name {
            let _ = lp.insert(Parameter::new("l_slope", draw_adversarial_f64(u)?));
        }
        let w = match u.int_in_range(0_u8..=3)? {
            0 => Weights::Unweighted,
            1 => Weights::Sigma(
                (0..ys_vec[k].len())
                    .map(|_| draw_adversarial_f64(u))
                    .collect::<arbitrary::Result<Vec<_>>>()?,
            ),
            2 => Weights::Direct(
                (0..ys_vec[k].len())
                    .map(|_| draw_adversarial_f64(u))
                    .collect::<arbitrary::Result<Vec<_>>>()?,
            ),
            _ => {
                let n = u.int_in_range(0_usize..=4)?;
                let mut mat = DMatrix::<f64>::zeros(n, n);
                for r in 0..n {
                    for col in 0..n {
                        mat[(r, col)] = draw_adversarial_f64(u)?;
                    }
                }
                Weights::Covariance(mat)
            }
        };
        gfit = gfit.add_dataset(model, lp, &xs_vec[k], &ys_vec[k], w);
    }

    if let Ok(rep) = gfit.run() {
        assert_global_report_invariants(&rep, k_ds);
    }
    Ok(())
}

// ============================================================================
// Sub-dispatch B: MultiOutputModel / ComplexModel / ODR / Batch
// ============================================================================

fn sub_dispatch_b_multi_odr_batch(
    u: &mut Unstructured<'_>,
    regime: Regime,
) -> arbitrary::Result<()> {
    match u.int_in_range(0_u8..=2)? {
        0 => arm_b0_multioutput_complex(u, regime),
        1 => arm_b1_odr(u, regime),
        _ => arm_b2_batch(u, regime),
    }
}

fn arm_b0_multioutput_complex(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<()> {
    if regime == Regime::Adversarial {
        let re = Model::leaf(Linear::new("re_")) / (Model::leaf(Constant::new("den_")) + 1.0);
        let im = Model::leaf(Constant::new("im_"));
        let cm = ComplexModel::from_re_im(re, im);
        let params = cm.make_params().expect("make_params");
        let nx = u.int_in_range(0_usize..=8)?;
        let ny = u.int_in_range(0_usize..=8)?;
        let mut x = Vec::with_capacity(nx);
        let mut y = Vec::with_capacity(ny);
        for _ in 0..nx {
            x.push(draw_adversarial_f64(u)?);
        }
        for _ in 0..ny {
            y.push((draw_adversarial_f64(u)?, draw_adversarial_f64(u)?));
        }
        let _ = cm.eval(&params, &x);
        if let Ok((xs, ys)) = ComplexModel::stack_complex(&x, &y) {
            if let Ok(rep) = cm.fit(&params, &xs, &ys).solver(fast_lm(15)).run() {
                assert_fit_report_invariants(&rep, &params, xs.len());
                if let Ok(res) = cm.channel_residuals(&rep, &xs, &ys) {
                    for ch in &res {
                        assert!(ch.iter().all(|v| v.is_finite()));
                    }
                }
                if let Ok(r2) = cm.channel_r_squared(&rep, &xs, &ys) {
                    assert!(r2.iter().all(|v| v.is_finite()));
                }
            }
            // Mismatched length and out-of-range channel checks
            let mut bad_xs = xs;
            bad_xs.push(ChannelPoint::new(0.0, 99));
            let _ = cm.fit(&params, &bad_xs, &ys).solver(fast_lm(5)).run();
        }
        return Ok(());
    }

    // Smooth regime: ComplexModel (2 channels) with shared center parameter via tie.
    let n = u.int_in_range(6_usize..=16)?;
    let x = draw_sorted_grid(u, n, -4.0, 4.0, 0.25)?;
    let g = Gaussian::new("re_");
    let lor = Lorentzian::new("im_");
    let cm = ComplexModel::from_re_im(Model::leaf(g.clone()), Model::leaf(lor.clone()));
    let mut params = cm.make_params().expect("make_params");

    let amp_r = draw_smooth_f64(u, 1.0, 5.0)?;
    let cen = draw_smooth_f64(u, -1.5, 1.5)?;
    let sig = draw_smooth_f64(u, 0.5, 2.0)?;
    let amp_i = draw_smooth_f64(u, 1.0, 5.0)?;
    let gam = draw_smooth_f64(u, 0.5, 2.0)?;

    let mut y_complex = Vec::with_capacity(n);
    let mut s_rows = Vec::with_capacity(n);
    for &xi in &x {
        let z = (xi - cen) / sig;
        let yr = amp_r.mul_add((-0.5 * z * z).exp(), draw_smooth_f64(u, -0.05, 0.05)?);
        let dx = xi - cen;
        let yi = amp_i.mul_add(
            gam * gam / dx.mul_add(dx, gam * gam),
            draw_smooth_f64(u, -0.05, 0.05)?,
        );
        y_complex.push((yr, yi));
        s_rows.push([draw_smooth_f64(u, 0.1, 0.5)?, draw_smooth_f64(u, 0.1, 0.5)?]);
    }

    let _ = params.set(g.amplitude(), amp_r * 0.9);
    let _ = params.set(g.center(), cen + 0.2);
    let _ = params.set(g.sigma(), sig * 1.1);
    let _ = params.set(lor.amplitude(), amp_i * 0.9);
    let _ = params.set(lor.gamma(), gam * 1.1);
    let _ = params.tie(lor.center(), Tie::alias(g.center()));

    let (xs, ys) = ComplexModel::stack_complex(&x, &y_complex).expect("stack_complex");
    let weights = if u.arbitrary::<bool>()? {
        ComplexModel::<f64>::stack_sigmas(&s_rows)
    } else {
        Weights::Unweighted
    };

    if let Ok(rep) = cm
        .fit(&params, &xs, &ys)
        .weights(weights)
        .solver(fast_lm(50))
        .run()
    {
        assert_fit_report_invariants(&rep, &params, xs.len());
        let ch_res = cm
            .channel_residuals(&rep, &xs, &ys)
            .expect("channel_residuals");
        let ch_r2 = cm
            .channel_r_squared(&rep, &xs, &ys)
            .expect("channel_r_squared");
        let eval_both = cm.eval(&rep.params, &x).expect("cm.eval");

        for ch in 0..2 {
            let indiv = cm
                .channel(ch)
                .expect("channel exists")
                .eval(&rep.params, &x)
                .expect("indiv eval");
            assert_eq!(ch_res[ch].len(), n);
            let mut y_ch = Vec::with_capacity(n);
            let mut rss_ch = 0.0_f64;
            for i in 0..n {
                let y_obs = if ch == 0 {
                    y_complex[i].0
                } else {
                    y_complex[i].1
                };
                y_ch.push(y_obs);
                let pred = indiv[i];
                assert!(
                    (eval_both[i][ch] - pred).abs() <= 1e-12 * (1.0 + pred.abs()),
                    "MultiOutputModel::eval mismatch on ch {ch} idx {i}"
                );
                let expected_r = y_obs - pred;
                assert!(
                    (ch_res[ch][i] - expected_r).abs() <= 1e-12 * (1.0 + expected_r.abs()),
                    "channel_residuals mismatch on ch {ch} idx {i}"
                );
                rss_ch = expected_r.mul_add(expected_r, rss_ch);
            }
            let mean = y_ch.iter().sum::<f64>() / (n as f64);
            let ss_tot: f64 = y_ch.iter().map(|&v| (v - mean) * (v - mean)).sum();
            let expected_r2 = if ss_tot > 0.0 {
                1.0 - rss_ch / ss_tot
            } else {
                1.0
            };
            assert!(
                (ch_r2[ch] - expected_r2).abs() <= 1e-12 * (1.0 + expected_r2.abs()),
                "channel_r_squared mismatch on ch {ch}: got {} vs expected {}",
                ch_r2[ch],
                expected_r2
            );
        }
    }
    Ok(())
}

fn arm_b1_odr(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<()> {
    let lin = Linear::new("l_");
    let model = Model::leaf(lin.clone());

    if regime == Regime::Adversarial {
        let mut params = model.make_params().expect("make_params");
        let _ = params.set(lin.slope(), draw_adversarial_f64(u)?);
        let _ = params.set(lin.intercept(), draw_adversarial_f64(u)?);

        let nx = u.int_in_range(0_usize..=10)?;
        let ny = if u.arbitrary::<bool>()? {
            nx
        } else {
            u.int_in_range(0_usize..=10)?
        };
        let nsx = if u.arbitrary::<bool>()? {
            nx
        } else {
            u.int_in_range(0_usize..=10)?
        };
        let nsy = if u.arbitrary::<bool>()? {
            nx
        } else {
            u.int_in_range(0_usize..=10)?
        };

        let mut x = Vec::with_capacity(nx);
        let mut y = Vec::with_capacity(ny);
        let mut sx = Vec::with_capacity(nsx);
        let mut sy = Vec::with_capacity(nsy);
        for _ in 0..nx {
            x.push(draw_adversarial_f64(u)?);
        }
        for _ in 0..ny {
            y.push(draw_adversarial_f64(u)?);
        }
        for _ in 0..nsx {
            sx.push(draw_adversarial_f64(u)?);
        }
        for _ in 0..nsy {
            sy.push(draw_adversarial_f64(u)?);
        }
        let use_cov = u.arbitrary::<bool>()?;
        let mut cxy = Vec::new();
        if use_cov {
            let nc = if u.arbitrary::<bool>()? {
                nx
            } else {
                u.int_in_range(0_usize..=10)?
            };
            for _ in 0..nc {
                cxy.push(draw_adversarial_f64(u)?);
            }
        }

        let method = if u.arbitrary::<bool>()? {
            OdrMethod::ExactOdr
        } else {
            OdrMethod::EffectiveVariance
        };
        let mut builder = OdrBuilder::new(model, &params, &x, &y, &sx, &sy)
            .method(method)
            .max_iter(u.int_in_range(0_usize..=15)?)
            .record_history(true);
        if use_cov {
            builder = builder.cov_xy(&cxy);
        }
        if u.arbitrary::<bool>()? {
            builder = builder.loss(Loss::Huber(draw_adversarial_f64(u)?));
        }
        if u.arbitrary::<bool>()? {
            builder = builder.callback(|info| {
                if info.iter >= 1 {
                    CallbackAction::Stop
                } else {
                    CallbackAction::Continue
                }
            });
        }
        if let Ok(rep) = builder.run() {
            assert_fit_report_invariants(&rep.report, &params, nx);
            assert_eq!(rep.delta_x.len(), nx);
            assert_eq!(rep.x_hat.len(), nx);
            assert!(
                rep.odr_chisq.is_finite() && rep.odr_chisq >= -1e-12,
                "invalid odr_chisq = {:?}",
                rep.odr_chisq
            );
            assert!(rep.delta_x.iter().all(|v| v.is_finite()));
            assert!(rep.x_hat.iter().all(|v| v.is_finite()));
        }
        return Ok(());
    }

    // Smooth regime: affine linear y = a*x + b with diagonal (sigma_x, sigma_y).
    // On noiseless affine data ExactOdr and EffectiveVariance agree to ~1e-8; on noisy affine
    // data ExactOdr minimizes the exact orthogonal chi-square while frozen-weight IRLS
    // EffectiveVariance differs by O(residual^2) and always has odr_chisq >= ExactOdr's.
    let n = u.int_in_range(6_usize..=16)?;
    let x = draw_sorted_grid(u, n, -5.0, 5.0, 0.3)?;
    let a_true = draw_smooth_f64(u, -3.0, 3.0)?;
    let b_true = draw_smooth_f64(u, -2.0, 2.0)?;
    let noiseless = u.arbitrary::<bool>()?;
    let mut y = Vec::with_capacity(n);
    let mut sx = Vec::with_capacity(n);
    let mut sy = Vec::with_capacity(n);
    for &xi in &x {
        let noise = if noiseless {
            0.0
        } else {
            draw_smooth_f64(u, -0.15, 0.15)?
        };
        y.push(a_true.mul_add(xi, b_true) + noise);
        sx.push(draw_smooth_f64(u, 0.05, 0.4)?);
        sy.push(draw_smooth_f64(u, 0.05, 0.4)?);
    }

    let mut params = model.make_params().expect("make_params");
    let _ = params.set(lin.slope(), a_true + draw_smooth_f64(u, -0.5, 0.5)?);
    let _ = params.set(lin.intercept(), b_true + draw_smooth_f64(u, -0.5, 0.5)?);

    let r_exact = OdrBuilder::new(model.clone(), &params, &x, &y, &sx, &sy)
        .method(OdrMethod::ExactOdr)
        .max_iter(80)
        .run();
    let r_eff = OdrBuilder::new(model, &params, &x, &y, &sx, &sy)
        .method(OdrMethod::EffectiveVariance)
        .max_iter(80)
        .run();

    if let (Ok(ex), Ok(ef)) = (r_exact, r_eff) {
        assert_fit_report_invariants(&ex.report, &params, n);
        assert_fit_report_invariants(&ef.report, &params, n);
        assert_eq!(ex.delta_x.len(), n);
        assert_eq!(ex.x_hat.len(), n);
        for i in 0..n {
            assert!(
                (ex.x_hat[i] - (x[i] + ex.delta_x[i])).abs() <= 1e-12 * (1.0 + x[i].abs()),
                "OdrReport x_hat != x + delta_x at {i}"
            );
        }
        if ex.report.converged() && ef.report.converged() {
            let a_ex = ex.report.value(lin.slope()).expect("slope");
            let a_ef = ef.report.value(lin.slope()).expect("slope");
            let b_ex = ex.report.value(lin.intercept()).expect("intercept");
            let b_ef = ef.report.value(lin.intercept()).expect("intercept");
            if noiseless {
                assert!(
                    (a_ex - a_ef).abs() <= 1e-7 * (1.0 + a_ex.abs().max(a_ef.abs())),
                    "Noiseless ExactOdr vs EffectiveVariance slope mismatch: {a_ex} vs {a_ef}"
                );
                assert!(
                    (b_ex - b_ef).abs() <= 1e-7 * (1.0 + b_ex.abs().max(b_ef.abs())),
                    "Noiseless ExactOdr vs EffectiveVariance intercept mismatch: {b_ex} vs {b_ef}"
                );
                assert!(
                    (ex.odr_chisq - ef.odr_chisq).abs() <= 1e-7,
                    "Noiseless ExactOdr vs EffectiveVariance odr_chisq mismatch: {} vs {}",
                    ex.odr_chisq,
                    ef.odr_chisq
                );
            } else {
                // ExactOdr is the exact minimizer of odr_chisq; EffectiveVariance IRLS must have
                // odr_chisq >= ExactOdr's (up to solver tolerance).
                let scale = 1.0 + ex.odr_chisq.abs().max(ef.odr_chisq.abs());
                assert!(
                    ex.odr_chisq <= 1e-5_f64.mul_add(scale, ef.odr_chisq),
                    "ExactOdr odr_chisq={} exceeded EffectiveVariance odr_chisq={}",
                    ex.odr_chisq,
                    ef.odr_chisq
                );
            }
        }
    }
    Ok(())
}

fn arm_b2_batch(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<()> {
    let lin = Linear::new("l_");
    let model = Model::leaf(lin.clone());

    if regime == Regime::Adversarial {
        let params = model.make_params().expect("make_params");
        let compiled = model.compile(&params).expect("compile");
        let b = u.int_in_range(0_usize..=5)?;
        let nx = u.int_in_range(0_usize..=6)?;
        let mut x = Vec::with_capacity(nx);
        for _ in 0..nx {
            x.push(draw_adversarial_f64(u)?);
        }
        let mut ys = Vec::with_capacity(b);
        for _ in 0..b {
            let ny = u.int_in_range(0_usize..=6)?;
            let mut yk = Vec::with_capacity(ny);
            for _ in 0..ny {
                yk.push(draw_adversarial_f64(u)?);
            }
            ys.push(yk);
        }
        let ds: Vec<(&[f64], Weights)> = ys
            .iter()
            .map(|yk| (yk.as_slice(), Weights::Unweighted))
            .collect();
        let cfg = BatchConfig {
            loss: if u.arbitrary::<bool>()? {
                Loss::Linear
            } else {
                Loss::SoftL1(draw_adversarial_f64(u)?)
            },
            objective: if u.arbitrary::<bool>()? {
                Objective::LeastSquares
            } else {
                Objective::PoissonCash
            },
            priors: Vec::new(),
            scale_covar: None,
            record_history: true,
            covariance_mode: if u.arbitrary::<bool>()? {
                CovarianceMode::Conditional
            } else {
                CovarianceMode::Unconstrained
            },
        };
        let solver = fast_lm(15);
        for rep in compiled
            .fit_batch(&solver, &x, &ds, &cfg)
            .into_iter()
            .flatten()
        {
            assert_fit_report_invariants(&rep, &params, nx);
        }
        return Ok(());
    }

    // Smooth regime: verify fit_batch, fit_batch_heterogeneous, and fit_batch_with_params
    // match sequential fits within 1e-12.
    let batch_size = u.int_in_range(2_usize..=8)?;
    let n_common = u.int_in_range(5_usize..=14)?;
    let x_common = draw_sorted_grid(u, n_common, -3.0, 3.0, 0.25)?;

    let mut params = model.make_params().expect("make_params");
    let _ = params.set(lin.slope(), 0.5);
    let _ = params.set(lin.intercept(), 0.0);
    let compiled = model.compile(&params).expect("compile");

    let mut ys_common: Vec<Vec<f64>> = Vec::with_capacity(batch_size);
    let mut ws_common: Vec<Weights> = Vec::with_capacity(batch_size);
    for _ in 0..batch_size {
        let a = draw_smooth_f64(u, -2.5, 2.5)?;
        let b = draw_smooth_f64(u, -2.0, 2.0)?;
        let mut yk = Vec::with_capacity(n_common);
        let mut sk = Vec::with_capacity(n_common);
        for &xi in &x_common {
            yk.push(a.mul_add(xi, b) + draw_smooth_f64(u, -0.1, 0.1)?);
            sk.push(draw_smooth_f64(u, 0.1, 0.5)?);
        }
        ys_common.push(yk);
        ws_common.push(if u.arbitrary::<bool>()? {
            Weights::Sigma(sk)
        } else {
            Weights::Unweighted
        });
    }

    let cfg = BatchConfig {
        loss: if u.arbitrary::<bool>()? {
            Loss::Linear
        } else {
            Loss::SoftL1(1.0)
        },
        objective: Objective::LeastSquares,
        priors: vec![Prior::gaussian(lin.slope(), 0.0, 10.0)],
        scale_covar: None,
        record_history: false,
        covariance_mode: CovarianceMode::Conditional,
    };
    let solver = fast_lm(30);

    // 1. CompiledModel::fit_batch
    let ds_common: Vec<(&[f64], Weights)> = ys_common
        .iter()
        .zip(ws_common.iter())
        .map(|(yk, wk)| (yk.as_slice(), wk.clone()))
        .collect();
    let batch_reps = compiled.fit_batch(&solver, &x_common, &ds_common, &cfg);
    assert_eq!(batch_reps.len(), batch_size);

    for (k, rep_res) in batch_reps.into_iter().enumerate() {
        let seq_res = model
            .fit(&params, &x_common, &ys_common[k])
            .weights(ws_common[k].clone())
            .loss(cfg.loss)
            .priors(cfg.priors.clone())
            .covariance_mode(cfg.covariance_mode)
            .solver(solver.clone())
            .run();
        if let (Ok(rb), Ok(rs)) = (rep_res, seq_res) {
            assert_fit_report_invariants(&rb, &params, n_common);
            assert_batch_parity(&rb, &rs, "fit_batch");
        }
    }

    // 2. CompiledModel::fit_batch_heterogeneous & Model::fit_batch_with_params
    let mut xs_het: Vec<Vec<f64>> = Vec::with_capacity(batch_size);
    let mut ys_het: Vec<Vec<f64>> = Vec::with_capacity(batch_size);
    let mut ps_het: Vec<Parameters> = Vec::with_capacity(batch_size);
    for _ in 0..batch_size {
        let nk = u.int_in_range(5_usize..=12)?;
        let xk = draw_sorted_grid(u, nk, -3.0, 3.0, 0.25)?;
        let a = draw_smooth_f64(u, -2.0, 2.0)?;
        let b = draw_smooth_f64(u, -2.0, 2.0)?;
        let mut yk = Vec::with_capacity(nk);
        for &xi in &xk {
            yk.push(a.mul_add(xi, b) + draw_smooth_f64(u, -0.1, 0.1)?);
        }
        let mut pk = model.make_params().expect("make_params");
        let _ = pk.set(lin.slope(), draw_smooth_f64(u, -1.0, 1.0)?);
        let _ = pk.set(lin.intercept(), draw_smooth_f64(u, -1.0, 1.0)?);
        xs_het.push(xk);
        ys_het.push(yk);
        ps_het.push(pk);
    }

    let ds_het: Vec<(&[f64], &[f64], Weights)> = (0..batch_size)
        .map(|k| (xs_het[k].as_slice(), ys_het[k].as_slice(), Weights::Unweighted))
        .collect();
    let het_reps = compiled.fit_batch_heterogeneous(&solver, &ds_het, &cfg);
    assert_eq!(het_reps.len(), batch_size);
    for (k, rep_res) in het_reps.into_iter().enumerate() {
        let seq_res = model
            .fit(&params, &xs_het[k], &ys_het[k])
            .loss(cfg.loss)
            .priors(cfg.priors.clone())
            .covariance_mode(cfg.covariance_mode)
            .solver(solver.clone())
            .run();
        if let (Ok(rb), Ok(rs)) = (rep_res, seq_res) {
            assert_fit_report_invariants(&rb, &params, xs_het[k].len());
            assert_batch_parity(&rb, &rs, "fit_batch_heterogeneous");
        }
    }

    let ds_wp: Vec<(&[f64], &[f64], Weights, &Parameters)> = (0..batch_size)
        .map(|k| {
            (
                xs_het[k].as_slice(),
                ys_het[k].as_slice(),
                Weights::Unweighted,
                &ps_het[k],
            )
        })
        .collect();
    let wp_reps = model.fit_batch_with_params(&solver, &ds_wp, &cfg);
    assert_eq!(wp_reps.len(), batch_size);
    for (k, rep_res) in wp_reps.into_iter().enumerate() {
        let seq_res = model
            .fit(&ps_het[k], &xs_het[k], &ys_het[k])
            .loss(cfg.loss)
            .priors(cfg.priors.clone())
            .covariance_mode(cfg.covariance_mode)
            .solver(solver.clone())
            .run();
        if let (Ok(rb), Ok(rs)) = (rep_res, seq_res) {
            assert_fit_report_invariants(&rb, &ps_het[k], xs_het[k].len());
            assert_batch_parity(&rb, &rs, "fit_batch_with_params");
        }
    }
    Ok(())
}

fn assert_batch_parity(rb: &FitReport<f64>, rs: &FitReport<f64>, label: &str) {
    let c_b = rb.objective_cost();
    let c_s = rs.objective_cost();
    assert!(
        (c_b - c_s).abs() <= 1e-12 * (1.0 + c_b.abs().max(c_s.abs())),
        "{label}: cost mismatch batch={c_b} vs seq={c_s}"
    );
    for name in &rb.param_names {
        let vb = rb.value(name.as_str()).expect("batch param");
        let vs = rs.value(name.as_str()).expect("seq param");
        assert!(
            (vb - vs).abs() <= 1e-12 * (1.0 + vb.abs().max(vs.abs())),
            "{label}: param `{name}` mismatch batch={vb} vs seq={vs}"
        );
    }
}

// ============================================================================
// Sub-dispatch C: FitReport, Profiles, Bootstrap, MCMC, NUTS, Selection
// ============================================================================

fn sub_dispatch_c_inference(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<()> {
    match u.int_in_range(0_u8..=3)? {
        0 => arm_c0_report_methods(u, regime),
        1 => arm_c1_profile_likelihood(u, regime),
        2 => arm_c2_bootstrap_mcmc_nuts(u, regime),
        _ => arm_c3_selection_and_cv(u, regime),
    }
}

fn arm_c0_report_methods(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<()> {
    let n = u.int_in_range(6_usize..=16)?;
    let rank_deficient = regime == Regime::Adversarial || u.arbitrary::<bool>()?;

    // Linear + Constant has structurally collinear intercepts (rank-deficient Jacobian!).
    let lin = Linear::new("l_");
    let con = Constant::new("c_");
    let model = if rank_deficient {
        Model::leaf(lin.clone()) + Model::leaf(con.clone())
    } else {
        Model::leaf(lin.clone())
    };
    let mut params = model.make_params().expect("make_params");
    let _ = params.set(lin.slope(), 1.0);
    let _ = params.set(lin.intercept(), 0.5);
    if rank_deficient {
        let _ = params.set(con.c0(), 0.2);
    }

    let x: Vec<f64> = if regime == Regime::Adversarial && u.arbitrary::<bool>()? {
        vec![1.0_f64; n]
    } else {
        draw_sorted_grid(u, n, 0.0, 5.0, 0.2)?
    };
    let use_poisson = u.arbitrary::<bool>()?;
    let mut y = Vec::with_capacity(n);
    for &xi in &x {
        if use_poisson {
            let rate = 1.5_f64.mul_add(xi, 3.0) + draw_smooth_f64(u, -0.3, 0.3)?;
            y.push(rate.max(0.0).round());
        } else {
            y.push(1.8_f64.mul_add(xi, 1.2) + draw_smooth_f64(u, -0.25, 0.25)?);
        }
    }

    let obj = if use_poisson {
        Objective::PoissonCash
    } else {
        Objective::LeastSquares
    };
    let weights = Weights::Unweighted;

    let Ok(rep) = model
        .fit(&params, &x, &y)
        .objective(obj.clone())
        .weights(weights.clone())
        .solver(fast_lm(25))
        .run()
    else {
        return Ok(());
    };
    assert_fit_report_invariants(&rep, &params, n);
    assert!(
        rep.effective_dof <= (rep.param_names.len() as f64) + 1e-6,
        "effective_dof={} exceeded param count {}",
        rep.effective_dof,
        rep.param_names.len()
    );

    // Sandwich HC0..HC3
    for kind in [
        SandwichKind::Hc0,
        SandwichKind::Hc1,
        SandwichKind::Hc2,
        SandwichKind::Hc3,
    ] {
        if let Ok(cov) = rep.sandwich_covariance_hc(&x, &y, &weights, Loss::Linear, kind) {
            assert_cov_matrix_invariants(&cov, "sandwich_covariance_hc");
        }
    }

    // Confidence, uncertainty, and prediction bands
    let conf = if regime == Regime::Adversarial {
        draw_adversarial_f64(u)?
    } else {
        draw_smooth_f64(u, 0.5, 0.99)?
    };
    if let Ok((lo, hi)) = rep.eval_confidence_band(&x, conf) {
        assert_eq!(lo.len(), n);
        assert_eq!(hi.len(), n);
        for (&l, &h) in lo.iter().zip(hi.iter()) {
            assert!(l.is_finite() && h.is_finite() && l <= h + 1e-11);
        }
    }
    if let Ok((lo, hi)) = rep.eval_prediction_band(&x, conf) {
        assert_eq!(lo.len(), n);
        assert_eq!(hi.len(), n);
        for (&l, &h) in lo.iter().zip(hi.iter()) {
            assert!(l.is_finite() && h.is_finite() && l <= h + 1e-11);
        }
    }

    // Restricted nested model for F-test and LRT
    let mut rest_params = params.clone();
    if let Ok(p) = rest_params.get_mut(lin.slope()) {
        p.vary = false;
        p.value = 0.0;
    }
    if let Ok(rep_rest) = model
        .fit(&rest_params, &x, &y)
        .objective(obj)
        .weights(weights.clone())
        .solver(fast_lm(25))
        .run()
    {
        assert_fit_report_invariants(&rep_rest, &rest_params, n);
        if let Ok(ft) = rep.f_test(&rep_rest) {
            assert!(
                ft.f_stat.is_finite()
                    && ft.p_value.is_finite()
                    && (0.0..=1.0).contains(&ft.p_value),
                "invalid FTestResult: {ft:?}"
            );
        }
        if let Ok(lrt) = rep.likelihood_ratio_test(&rep_rest) {
            assert!(
                lrt.delta_stat.is_finite()
                    && lrt.p_value.is_finite()
                    && (0.0..=1.0).contains(&lrt.p_value),
                "invalid LrtResult: {lrt:?}"
            );
        }
    }

    // Kaastra GOF, diagnostics, and eval_derived
    if let Ok(kg) = rep.kaastra_gof(&x) {
        assert!(
            kg.c_stat.is_finite()
                && kg.expected_c.is_finite()
                && kg.variance_c.is_finite()
                && kg.z_score.is_finite()
                && kg.p_value.is_finite()
                && (0.0..=1.0).contains(&kg.p_value),
            "invalid KaastraGof: {kg:?}"
        );
    }
    if let Ok(diag) = rep.diagnostics(&x, &y, &weights) {
        assert_eq!(diag.leverage.len(), n);
        assert_eq!(diag.studentized_residuals.len(), n);
        assert_eq!(diag.cooks_distance.len(), n);
        assert!(diag.leverage.iter().all(|v| v.is_finite()));
        assert!(diag.studentized_residuals.iter().all(|v| v.is_finite()));
        assert!(diag.cooks_distance.iter().all(|v| v.is_finite()));
        assert!(diag.durbin_watson.is_finite());
        assert!(diag.runs_z.is_finite());
        assert!(diag.runs_p_value.is_finite() && (0.0..=1.0).contains(&diag.runs_p_value));
        assert!(diag.anderson_darling.is_finite());
    }
    let derived_expr = Tie::affine(lin.slope(), 2.0, 1.0);
    if let Ok(dv) = rep.eval_derived(&derived_expr) {
        assert!(dv.value.is_finite() && dv.stderr.is_finite() && dv.stderr >= 0.0);
    }
    Ok(())
}

fn arm_c1_profile_likelihood(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<()> {
    let n = u.int_in_range(6_usize..=12)?;
    let x = draw_sorted_grid(u, n, 0.0, 4.0, 0.25)?;
    let lin = Linear::new("l_");
    let model = Model::leaf(lin.clone());
    let mut params = model.make_params().expect("make_params");
    let _ = params.set(lin.slope(), 1.5);
    let _ = params.set(lin.intercept(), 0.5);

    let mut y = Vec::with_capacity(n);
    for &xi in &x {
        y.push(2.0_f64.mul_add(xi, 1.0) + draw_smooth_f64(u, -0.3, 0.3)?);
    }

    let Ok(rep) = model.fit(&params, &x, &y).solver(fast_lm(25)).run() else {
        return Ok(());
    };
    assert_fit_report_invariants(&rep, &params, n);

    if regime == Regime::Adversarial {
        let opts = ProfileOptions {
            weights: Weights::Unweighted,
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            sigma_level: draw_adversarial_f64(u)?,
            confidence: if u.arbitrary::<bool>()? {
                Some(draw_adversarial_f64(u)?)
            } else {
                None
            },
            joint_params: u.int_in_range(0_usize..=4)?,
            override_loss: u.arbitrary::<bool>()?,
            override_objective: u.arbitrary::<bool>()?,
        };
        if let Ok(pi) = rep.profile_confidence_interval(lin.slope(), &x, &y, &opts) {
            assert!(pi.lower.is_finite() && pi.best.is_finite() && pi.upper.is_finite());
        }
        let _ = rep.covariance_contour(
            lin.slope(),
            lin.intercept(),
            draw_adversarial_f64(u)?,
            u.int_in_range(0_usize..=6)?,
        );
        let gx_len = u.int_in_range(0_usize..=3)?;
        let gy_len = u.int_in_range(0_usize..=3)?;
        let mut gx = Vec::with_capacity(gx_len);
        let mut gy = Vec::with_capacity(gy_len);
        for _ in 0..gx_len {
            gx.push(draw_adversarial_f64(u)?);
        }
        for _ in 0..gy_len {
            gy.push(draw_adversarial_f64(u)?);
        }
        if let Ok(grid) = rep.profile_contour_grid(lin.slope(), lin.intercept(), &x, &y, &gx, &gy, &opts)
        {
            assert_eq!(grid.delta_stat.len(), gy_len);
            for row in &grid.delta_stat {
                assert_eq!(row.len(), gx_len);
                assert!(row.iter().all(|&v| !v.is_nan() && v >= -1e-7));
            }
        }
        return Ok(());
    }

    let conf = draw_smooth_f64(u, 0.5, 0.95)?;
    let opts = ProfileOptions::default()
        .with_weights(Weights::Unweighted)
        .with_confidence(conf);

    // 1D profile confidence interval
    if let Ok(pi) = rep.profile_confidence_interval(lin.slope(), &x, &y, &opts) {
        assert!(
            pi.lower.is_finite()
                && pi.best.is_finite()
                && pi.upper.is_finite()
                && pi.critical_delta.is_finite()
                && pi.critical_delta >= 0.0
                && pi.lower <= pi.best + 1e-8
                && pi.best <= pi.upper + 1e-8,
            "invalid ProfileInterval: {pi:?}"
        );
    }

    // Derived profile interval
    let derived = Tie::linear_comb([(lin.slope(), 1.0), (lin.intercept(), 0.5)], 0.0);
    if let Ok(dpi) = rep.profile_derived_interval("combo", &derived, &x, &y, &opts) {
        assert!(
            dpi.lower.is_finite()
                && dpi.best.is_finite()
                && dpi.upper.is_finite()
                && dpi.lower <= dpi.best + 1e-6
                && dpi.best <= dpi.upper + 1e-6,
            "invalid derived ProfileInterval: {dpi:?}"
        );
    }

    // 2D covariance contour
    let n_contour = u.int_in_range(4_usize..=10)?;
    if let Ok(c2d) = rep.covariance_contour(lin.slope(), lin.intercept(), conf, n_contour) {
        assert_eq!(c2d.points.len(), n_contour);
        assert!(c2d.center_x.is_finite() && c2d.center_y.is_finite() && c2d.critical_sq >= 0.0);
        for &(px, py) in &c2d.points {
            assert!(px.is_finite() && py.is_finite());
        }
    }

    // 2D profile contour grid (<= 4x4)
    let best_a = rep.value(lin.slope()).expect("slope");
    let best_b = rep.value(lin.intercept()).expect("intercept");
    let nx_g = u.int_in_range(2_usize..=4)?;
    let ny_g = u.int_in_range(2_usize..=4)?;
    let gx: Vec<f64> = (0..nx_g)
        .map(|i| 0.1_f64.mul_add((i as f64) - 1.0, best_a))
        .collect();
    let gy: Vec<f64> = (0..ny_g)
        .map(|i| 0.1_f64.mul_add((i as f64) - 1.0, best_b))
        .collect();
    let opts_2d = opts.with_joint_params(2);
    if let Ok(grid) =
        rep.profile_contour_grid(lin.slope(), lin.intercept(), &x, &y, &gx, &gy, &opts_2d)
    {
        assert_eq!(grid.delta_stat.len(), ny_g);
        assert!(grid.critical_delta.is_finite() && grid.critical_delta >= 0.0);
        for row in &grid.delta_stat {
            assert_eq!(row.len(), nx_g);
            for &ds in row {
                assert!(ds.is_finite() && ds >= -1e-7, "invalid delta_stat: {ds:?}");
            }
        }
    }
    Ok(())
}

fn arm_c2_bootstrap_mcmc_nuts(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<()> {
    let sub_tool = u.int_in_range(0_u8..=2)?;
    let n = u.int_in_range(6_usize..=10)?;
    let x = draw_sorted_grid(u, n, 0.2, 3.5, 0.25)?;

    // Optionally use singular cov_phi (Linear + Constant) in Adversarial or 25% of runs.
    let singular_cov = regime == Regime::Adversarial && u.arbitrary::<bool>()?;

    if sub_tool == 0 {
        // Bootstrap across all 5 BootstrapMethods + BCa (incl. PoissonWStat).
        let method = match u.int_in_range(0_u8..=4)? {
            0 => BootstrapMethod::Pairs,
            1 => BootstrapMethod::Residual,
            2 => BootstrapMethod::Wild,
            3 => BootstrapMethod::ParametricNormal,
            _ => BootstrapMethod::ParametricPoisson,
        };
        let use_wstat = method == BootstrapMethod::ParametricPoisson && u.arbitrary::<bool>()?;
        let (model, params, y, obj) = if method == BootstrapMethod::ParametricPoisson {
            let exp_m = Exponential::new("e_");
            let m = Model::leaf(exp_m.clone());
            let mut p = m.make_params().expect("make_params");
            let _ = p.set(exp_m.amplitude(), 8.0);
            let _ = p.set(exp_m.decay(), 1.5);
            let yk: Vec<f64> = x
                .iter()
                .map(|&xi| (10.0 * (-xi / 2.0).exp()).max(1.0).round())
                .collect();
            let obj = if use_wstat {
                Objective::PoissonWStat {
                    bg_counts: vec![2.0; n],
                    exposure_ratio: 1.0,
                }
            } else {
                Objective::PoissonCash
            };
            (m, p, yk, obj)
        } else {
            let lin = Linear::new("l_");
            let m = Model::leaf(lin.clone());
            let mut p = m.make_params().expect("make_params");
            let _ = p.set(lin.slope(), 1.2);
            let _ = p.set(lin.intercept(), 0.5);
            let yk: Vec<f64> = x
                .iter()
                .map(|&xi| 1.5_f64.mul_add(xi, 1.0))
                .collect();
            (m, p, yk, Objective::LeastSquares)
        };

        let solver = fast_lm(20);
        let Ok(rep) = model
            .fit(&params, &x, &y)
            .objective(obj)
            .solver(solver.clone())
            .run()
        else {
            return Ok(());
        };
        assert_fit_report_invariants(&rep, &params, n);

        // Direct pub-field mutation of BootstrapConfig (capped at n_samples <= 10).
        let cfg = BootstrapConfig {
            n_samples: if regime == Regime::Adversarial {
                u.int_in_range(0_usize..=8)?
            } else {
                u.int_in_range(3_usize..=10)?
            },
            method,
            seed: u.arbitrary::<u64>()?,
            confidence: if regime == Regime::Adversarial {
                draw_adversarial_f64(u)?
            } else {
                draw_smooth_f64(u, 0.5, 0.99)?
            },
            loss: Loss::Linear,
            priors: Vec::new(),
            override_loss: u.arbitrary::<bool>()?,
            override_priors: u.arbitrary::<bool>()?,
            callback: None,
        };

        if let Ok(br) = rep.bootstrap(&x, &y, &Weights::Unweighted, &solver, &cfg) {
            assert!(br.n_attempted <= 10);
            assert!(br.n_converged <= br.n_attempted);
            assert!(br.convergence_rate.is_finite());
            assert_cov_matrix_invariants(&br.covariance, "BootstrapResult::covariance");
            for (pname, s) in &br.summaries {
                assert!(
                    s.mean.is_finite()
                        && s.std.is_finite()
                        && s.std >= 0.0
                        && s.median.is_finite()
                        && s.ci_lower.is_finite()
                        && s.ci_upper.is_finite()
                        && s.bias_corrected_ci_lower.is_finite()
                        && s.bias_corrected_ci_upper.is_finite()
                        && s.ci_lower <= s.ci_upper + 1e-12
                        && s.bias_corrected_ci_lower <= s.bias_corrected_ci_upper + 1e-12,
                    "invalid BootstrapParamSummary for `{pname}`: {s:?}"
                );
            }
        }
        return Ok(());
    }

    // Build fit report for EnsembleSampler or NutsSampler (including singular cov_phi case).
    let lin = Linear::new("l_");
    let model = if singular_cov {
        Model::leaf(lin.clone()) + Model::leaf(Constant::new("c_"))
    } else {
        Model::leaf(lin.clone())
    };
    let mut params = model.make_params().expect("make_params");
    let _ = params.set(lin.slope(), 1.2);
    let _ = params.set(lin.intercept(), 0.4);
    let mut y = Vec::with_capacity(n);
    for &xi in &x {
        y.push(1.5_f64.mul_add(xi, 0.8) + draw_smooth_f64(u, -0.15, 0.15)?);
    }
    let weights = Weights::Unweighted;
    let Ok(rep) = model
        .fit(&params, &x, &y)
        .weights(weights.clone())
        .solver(fast_lm(20))
        .run()
    else {
        return Ok(());
    };
    assert_fit_report_invariants(&rep, &params, n);

    if sub_tool == 1 {
        // EnsembleSampler (capped: n_walkers <= 8, n_steps <= 10)
        let n_steps = u.int_in_range(0_usize..=10)?;
        let burn_in = if regime == Regime::Adversarial {
            u.int_in_range(0_usize..=12)?
        } else {
            u.int_in_range(0_usize..=n_steps.saturating_sub(1))?
        };
        let cfg = McmcConfig {
            n_walkers: if regime == Regime::Adversarial {
                u.int_in_range(0_usize..=8)?
            } else if singular_cov {
                8
            } else {
                6
            },
            n_steps: if regime == Regime::Smooth {
                n_steps.max(4)
            } else {
                n_steps
            },
            burn_in: if regime == Regime::Smooth {
                burn_in.min(n_steps.max(4) - 1)
            } else {
                burn_in
            },
            thin: if regime == Regime::Adversarial {
                u.int_in_range(0_usize..=3)?
            } else {
                1
            },
            stretch_a: if regime == Regime::Adversarial {
                draw_adversarial_f64(u)?
            } else {
                draw_smooth_f64(u, 1.3, 3.0)?
            },
            init_scale: if regime == Regime::Adversarial {
                draw_adversarial_f64(u)?
            } else {
                draw_smooth_f64(u, 0.01, 0.2)?
            },
            seed: u.arbitrary::<u64>()?,
            marginalize_sigma: u.arbitrary::<bool>()?,
        };
        if let Ok(chain) = EnsembleSampler::new(cfg).sample_report(&rep, &x, &y, &weights) {
            assert_mcmc_chain_invariants(&chain);
        }
    } else {
        // NutsSampler (capped: n_chains <= 2, n_warmup <= 8, n_draws <= 8, max_tree_depth <= 4)
        let cfg = NutsConfig {
            n_chains: if regime == Regime::Adversarial {
                u.int_in_range(0_usize..=2)?
            } else {
                u.int_in_range(1_usize..=2)?
            },
            n_warmup: u.int_in_range(0_usize..=8)?,
            n_draws_per_chain: if regime == Regime::Adversarial {
                u.int_in_range(0_usize..=8)?
            } else {
                u.int_in_range(2_usize..=8)?
            },
            thin: if regime == Regime::Adversarial {
                u.int_in_range(0_usize..=3)?
            } else {
                1
            },
            target_accept: if regime == Regime::Adversarial {
                draw_adversarial_f64(u)?
            } else {
                draw_smooth_f64(u, 0.6, 0.95)?
            },
            max_tree_depth: if regime == Regime::Adversarial {
                u.int_in_range(0_usize..=4)?
            } else {
                u.int_in_range(1_usize..=4)?
            },
            init_scale: if regime == Regime::Adversarial {
                draw_adversarial_f64(u)?
            } else {
                draw_smooth_f64(u, 0.01, 0.2)?
            },
            seed: u.arbitrary::<u64>()?,
            marginalize_sigma: u.arbitrary::<bool>()?,
        };
        let sampler = NutsSampler::new(cfg);
        if u.arbitrary::<bool>()? {
            if let Ok(chain) = sampler.sample_report(&rep, &x, &y, &weights) {
                assert_mcmc_chain_invariants(&chain);
            }
        } else if let Ok((chain, diag)) =
            sampler.sample_with_diagnostics(&rep, &x, &y, &weights, rep.loss(), rep.priors())
        {
            assert_mcmc_chain_invariants(&chain);
            assert!(
                diag.mean_tree_depth.is_finite() && diag.mean_tree_depth >= 0.0,
                "invalid NutsDiagnostics.mean_tree_depth: {:?}",
                diag.mean_tree_depth
            );
            assert!(
                diag.adapted_step_sizes
                    .iter()
                    .all(|&e| e.is_finite() && e > 0.0),
                "invalid NutsDiagnostics.adapted_step_sizes: {:?}",
                diag.adapted_step_sizes
            );
        }
    }
    Ok(())
}

fn arm_c3_selection_and_cv(u: &mut Unstructured<'_>, regime: Regime) -> arbitrary::Result<()> {
    let n = u.int_in_range(6_usize..=10)?;
    let x = draw_sorted_grid(u, n, -2.0, 2.0, 0.25)?;
    let mut y = Vec::with_capacity(n);
    for &xi in &x {
        let quad = 0.5_f64.mul_add(xi * xi, 1.2_f64.mul_add(xi, 0.7));
        y.push(quad + draw_smooth_f64(u, -0.2, 0.2)?);
    }

    let m0 = Model::leaf(Constant::new("c_"));
    let m1 = Model::leaf(Linear::new("l_"));
    let m2 = Model::leaf(Quadratic::new("q_"));
    let p0 = m0.make_params().expect("p0");
    let p1 = m1.make_params().expect("p1");
    let p2 = m2.make_params().expect("p2");

    let solver = fast_lm(25);
    let r0 = m0.fit(&p0, &x, &y).solver(solver.clone()).run();
    let r1 = m1.fit(&p1, &x, &y).solver(solver.clone()).run();
    let r2 = m2.fit(&p2, &x, &y).solver(solver.clone()).run();

    // 1. compare_models: verify AIC/AICc/BIC weight sums == 1.0 within 1e-12.
    if let (Ok(r0), Ok(r1), Ok(r2)) = (r0, r1, r2) {
        assert_fit_report_invariants(&r0, &p0, n);
        assert_fit_report_invariants(&r1, &p1, n);
        assert_fit_report_invariants(&r2, &p2, n);

        if let Ok(cmp) = compare_models(&[("const", &r0), ("lin", &r1), ("quad", &r2)]) {
            assert_eq!(cmp.len(), 3);
            let mut sum_aic_w = 0.0_f64;
            let mut sum_bic_w = 0.0_f64;
            let mut sum_aicc_w = 0.0_f64;
            let mut all_aicc = true;
            for (i, entry) in cmp.iter().enumerate() {
                if i > 0 {
                    assert!(
                        cmp[i - 1].aic <= entry.aic,
                        "compare_models not sorted ascending by AIC"
                    );
                }
                assert!(
                    entry.aic.is_finite()
                        && entry.delta_aic.is_finite()
                        && entry.delta_aic >= -1e-12
                        && entry.akaike_weight.is_finite()
                        && (0.0..=1.0).contains(&entry.akaike_weight)
                        && entry.bic.is_finite()
                        && entry.delta_bic.is_finite()
                        && entry.delta_bic >= -1e-12
                        && entry.bic_weight.is_finite()
                        && (0.0..=1.0).contains(&entry.bic_weight),
                    "invalid ModelComparison entry: {entry:?}"
                );
                sum_aic_w += entry.akaike_weight;
                sum_bic_w += entry.bic_weight;
                if let Some(aw) = entry.aicc_weight {
                    assert!(aw.is_finite() && (0.0..=1.0).contains(&aw));
                    sum_aicc_w += aw;
                } else {
                    all_aicc = false;
                }
            }
            assert!(
                (sum_aic_w - 1.0).abs() <= 1e-12,
                "akaike_weight sum = {sum_aic_w} != 1.0"
            );
            assert!(
                (sum_bic_w - 1.0).abs() <= 1e-12,
                "bic_weight sum = {sum_bic_w} != 1.0"
            );
            if all_aicc {
                assert!(
                    (sum_aicc_w - 1.0).abs() <= 1e-12,
                    "aicc_weight sum = {sum_aicc_w} != 1.0"
                );
            }
        }
    }

    // 2. cross_validate: KFold (k <= 4) & LeaveOneOut (n <= 8), with direct pub-field mutations.
    let strategy = if u.arbitrary::<bool>()? {
        let k = if regime == Regime::Adversarial {
            match u.int_in_range(0_u8..=5)? {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                _ => n + 3,
            }
        } else {
            u.int_in_range(2_usize..=4)?
        };
        CvStrategy::KFold {
            k,
            seed: u.arbitrary::<u64>()?,
        }
    } else {
        CvStrategy::LeaveOneOut
    };
    let n_cv = if matches!(strategy, CvStrategy::LeaveOneOut) {
        n.min(8)
    } else {
        n
    };
    let cv_cfg = CvConfig {
        strategy,
        loss: if regime == Regime::Adversarial && u.arbitrary::<bool>()? {
            Loss::Huber(draw_adversarial_f64(u)?)
        } else {
            Loss::Linear
        },
        objective: Objective::LeastSquares,
        priors: Vec::new(),
    };
    if let Ok(cv) = cross_validate(
        &m1,
        &p1,
        &x[..n_cv],
        &y[..n_cv],
        &Weights::Unweighted,
        &solver,
        &cv_cfg,
    ) {
        assert_eq!(cv.predictions.len(), n_cv);
        assert!(cv.mean_mse.is_finite() && cv.mean_mse >= 0.0);
        assert!(cv.std_mse.is_finite() && cv.std_mse >= 0.0);
        assert!(cv.rmse.is_finite() && cv.rmse >= 0.0);
        assert!(cv.weighted_rmse.is_finite() && cv.weighted_rmse >= 0.0);
        assert!(cv.mean_deviance.is_finite());
        assert!(cv.fold_mse.iter().all(|&v| v.is_finite() && v >= 0.0));
    }
    Ok(())
}

/// Target 12 entry point for Layer 6 multi-dataset, ODR, batch, and inference fuzzing.
///
/// Exercises `GlobalFit`, `MultiOutputModel`/`ComplexModel`, `OdrBuilder`, `Batch`,
/// `FitReport` methods, profile likelihoods, bootstrap, `EnsembleSampler`,
/// `NutsSampler`, `compare_models`, and `cross_validate`.
pub fn fuzz_global_multioutput_odr_batch_and_inference(
    u: &mut Unstructured<'_>,
) -> arbitrary::Result<()> {
    let regime = draw_regime(u)?;
    match u.int_in_range(0_u8..=2)? {
        0 => sub_dispatch_a_global_fit(u, regime),
        1 => sub_dispatch_b_multi_odr_batch(u, regime),
        _ => sub_dispatch_c_inference(u, regime),
    }
}
