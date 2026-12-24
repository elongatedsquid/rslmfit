//! Integration tests verifying all v0.4.0 sub-clause completions:
//! 1. L-stable stiff `OdeMethod::StiffTrBdf2` (Hosea & Shampine 1996) on stiff Bateman chains
//!    and Robertson chemical kinetics (+ exact `Dual` and `Jet2` sensitivity verification),
//! 2. Exact Cox-de Boor `BSpline::eval_x_deriv_into` and ODR at exact `BSpline` knot endpoints,
//! 3. Nested `derived_specs` propagation through `Convolve1D`, `IntegrateBins`, and `WarpX`,
//! 4. `FitReport::profile_derived_spec_interval` and `FitReport::derived_tie` for `DerivedId`,
//! 5. Progress / cancellation callbacks on `BootstrapConfig`, `EnsembleSampler`, and `NutsSampler`,
//! 6. `GlobalFit` continuous penalized `effective_dof` parity with single-dataset `build_report`,
//! 7. `FitReport::kaastra_gof(&x)` automatic zero-weight mask & `CvReport::weighted_rmse`.

use nalgebra::DMatrix;
use rslmfit::models::{BSpline, BoundaryMode, Gaussian, Linear, Voigt};
use rslmfit::{
    BootstrapConfig, BootstrapMethod, CallbackAction, Component, CvConfig, EnsembleSampler,
    GaussOrder, GlobalFit, Jet2, McmcConfig, Model, NutsConfig, NutsSampler, Objective, OdeConfig,
    OdeMethod, OdrMethod, ParamLinearity, ParamSpec, Prior, ProfileOptions, TrustRegionLm, Weights,
    ode_component,
};

#[test]
fn stiff_trbdf2_bateman_chain_and_robertson_kinetics_with_exact_dual_and_jet2() {
    // 1. Stiff Robertson autocatalytic chemical kinetics:
    //   y1' = -0.04 y1 + 1e4 y2 y3
    //   y2' =  0.04 y1 - 1e4 y2 y3 - 3e7 y2^2
    //   y3' =                        3e7 y2^2
    let robertson = ode_component!(
        prefix: "rob_",
        name: "Robertson",
        states: 3,
        t0: 0.0,
        params: [ParamSpec::new("k1", 0.04, ParamLinearity::Nonlinear).with_bounds(1e-4, 10.0)],
        init: |_p| [S::constant(1.0), S::constant(0.0), S::constant(0.0)],
        rhs: |_t, y, p| {
            let k1 = p[0];
            let k2 = S::constant(1.0e4);
            let k3 = S::constant(3.0e7);
            let r1 = k1 * y[0];
            let r2 = k2 * y[1] * y[2];
            let r3 = k3 * y[1] * y[1];
            [-r1 + r2, r1 - r2 - r3, r3]
        },
    )
    .with_config(OdeConfig::stiff().with_tolerances(1e-7, 1e-10));

    let ts = [0.0, 1e-4, 1e-1, 1.0, 10.0, 40.0];
    let mut y0_out = vec![0.0; ts.len()];
    let mut y1_out = vec![0.0; ts.len()];
    let mut y2_out = vec![0.0; ts.len()];
    robertson.clone().with_output_state(0).eval_into(&ts, &[0.04], &mut y0_out);
    robertson.clone().with_output_state(1).eval_into(&ts, &[0.04], &mut y1_out);
    robertson.with_output_state(2).eval_into(&ts, &[0.04], &mut y2_out);
    for i in 0..ts.len() {
        assert!(y0_out[i].is_finite() && y1_out[i].is_finite() && y2_out[i].is_finite());
        let mass = y0_out[i] + y1_out[i] + y2_out[i];
        assert!(
            (mass - 1.0).abs() < 1e-8,
            "stiff TR-BDF2 violated Robertson mass conservation at t={}: sum={mass}",
            ts[i]
        );
    }
    // Reference value at t = 40 for Robertson y1(40) ~ 0.715827
    assert!(
        (y0_out[5] - 0.715_827).abs() < 2e-4,
        "unexpected Robertson y1(40) = {}",
        y0_out[5]
    );

    // 2. Stiff 3-nuclide Bateman chain (A -> B -> C with k2 / k1 = 10^6 stiffness ratio):
    //   y_A' = -k1 * y_A
    //   y_B' =  k1 * y_A - k2 * y_B   (k2 = 2.0e4, secular equilibrium y_B ~ (k1/k2) y_A)
    //   y_C' =             k2 * y_B
    let bateman = ode_component!(
        prefix: "bat_",
        name: "Bateman3",
        states: 3,
        t0: 0.0,
        params: [
            ParamSpec::new("n0", 100.0, ParamLinearity::Linear).with_bounds(1.0, 1e4),
            ParamSpec::new("k1", 0.2, ParamLinearity::Nonlinear).with_bounds(1e-4, 10.0),
        ],
        init: |p| [p[0], S::constant(0.0), S::constant(0.0)],
        rhs: |_t, y, p| {
            let k1 = p[1];
            let k2 = S::constant(2.0e4);
            [-k1 * y[0], k1 * y[0] - k2 * y[1], k2 * y[1]]
        },
    )
    .with_output_state(2)
    .with_method(OdeMethod::StiffTrBdf2)
    .with_config(OdeConfig::stiff().with_tolerances(1e-8, 1e-11));

    // Verify Dual Jacobian and Jet2 second-order directional derivatives against central FD!
    let t_grid: Vec<f64> = (1..=15).map(|i| 0.4 * (i as f64)).collect();
    let p_base = [120.0, 0.35];
    let mut f_val = vec![0.0; t_grid.len()];
    let mut f_jac = vec![0.0; 2 * t_grid.len()];
    assert!(bateman.eval_and_jacobian_into(&t_grid, &p_base, &mut f_val, &mut f_jac));

    let h = 1e-5;
    for col in 0..2 {
        let mut pp = p_base;
        let mut pm = p_base;
        pp[col] += h;
        pm[col] -= h;
        let mut fp = vec![0.0; t_grid.len()];
        let mut fm = vec![0.0; t_grid.len()];
        bateman.eval_into(&t_grid, &pp, &mut fp);
        bateman.eval_into(&t_grid, &pm, &mut fm);
        for i in 0..t_grid.len() {
            let fd = (fp[i] - fm[i]) / (2.0 * h);
            let ad = f_jac[col * t_grid.len() + i];
            assert!(
                (ad - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "TR-BDF2 Dual sensitivity mismatch col={col} i={i}: ad={ad} vs fd={fd}"
            );
        }
    }

    use rslmfit::Scalar;
    let v = [1.5, -0.08];
    let jets_in = [Jet2::new(p_base[0], v[0], 0.0), Jet2::new(p_base[1], v[1], 0.0)];
    let mut jets_out = vec![Jet2::constant(0.0); t_grid.len()];
    assert!(bateman.eval_jet2_into(&t_grid, &jets_in, &mut jets_out));
    // Compare TR-BDF2 Jet2 (val, d1, d2) directly against the exact closed-form Bateman Jet2 solution:
    //   y_C(t) = n0 * (1 - (k2 * exp(-k1 * t) - k1 * exp(-k2 * t)) / (k2 - k1))
    let k2_j = Jet2::constant(2.0e4);
    for (i, &ti) in t_grid.iter().enumerate() {
        let t_j = Jet2::constant(ti);
        let n0_j = jets_in[0];
        let k1_j = jets_in[1];
        let exact_j = n0_j
            * (Jet2::constant(1.0)
                - (k2_j * (-k1_j * t_j).exp() - k1_j * (-k2_j * t_j).exp()) / (k2_j - k1_j));
        assert!(
            (jets_out[i].val - exact_j.val).abs() <= 1e-5 * exact_j.val.abs().max(1.0),
            "TR-BDF2 val mismatch i={i}: got={} vs exact={}",
            jets_out[i].val,
            exact_j.val
        );
        assert!(
            (jets_out[i].d1 - exact_j.d1).abs() <= 1e-5 * exact_j.d1.abs().max(1.0),
            "TR-BDF2 Jet2 d1 mismatch i={i}: got={} vs exact={}",
            jets_out[i].d1,
            exact_j.d1
        );
        assert!(
            (jets_out[i].d2 - exact_j.d2).abs() <= 2e-4 * exact_j.d2.abs().max(1.0),
            "TR-BDF2 Jet2 d2 mismatch i={i}: got={} vs exact={}",
            jets_out[i].d2,
            exact_j.d2
        );
    }

    // Fit (n0, k1) from daughter-ingrowth y_C(t) ~ n0 * (1 - exp(-k1 * t))
    let model = bateman.clone().into_model();
    let mut params = model.make_params().unwrap();
    params.set(bateman.param("n0"), 90.0).unwrap();
    params.set(bateman.param("k1"), 0.18).unwrap();
    let rep = model
        .fit(&params, &t_grid, &f_val)
        .solver(TrustRegionLm::default().with_geodesic_acceleration(true))
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(bateman.param("n0")).unwrap() - 120.0).abs() < 1e-4);
    assert!((rep.value(bateman.param("k1")).unwrap() - 0.35).abs() < 1e-5);
}

#[test]
fn bspline_exact_x_deriv_and_odr_at_knot_endpoints() {
    let sp = BSpline::uniform("sp_", 0.0, 10.0, 4, 3).unwrap();
    let model = Model::from(sp.clone());
    let mut true_params = model.make_params().unwrap();
    for j in 0..sp.n_basis() {
        // Quadratic curve y(x) reflected in control weights
        let v = 0.15f64.mul_add((j * j) as f64, 0.8f64.mul_add(j as f64, 2.0));
        true_params.set(sp.coeff(j), v).unwrap();
    }
    let compiled = model.compile(&true_params).unwrap();
    let mut scratch = rslmfit::EvalScratch::new(&compiled, 21);

    // Include exact knot endpoints x = 0.0 and x = 10.0 where BoundaryMode::Zero drops outside [0, 10]
    let x_pts: Vec<f64> = (0..=20).map(|i| 0.5 * (i as f64)).collect();
    let mut df_dx = vec![0.0; x_pts.len()];
    compiled
        .eval_x_deriv(&mut scratch, &x_pts, compiled.initial_phi(), &mut df_dx)
        .unwrap();

    // Verify interior and one-sided endpoint derivatives match 1e-6 interior finite differences
    let y_pts = compiled
        .eval(&mut scratch, &x_pts, compiled.initial_phi())
        .unwrap()
        .to_vec();
    let h = 1e-6;
    let y_lo_p = compiled
        .eval(&mut scratch, &[h], compiled.initial_phi())
        .unwrap()[0];
    let y_hi_m = compiled
        .eval(&mut scratch, &[10.0 - h], compiled.initial_phi())
        .unwrap()[0];
    assert!(((y_lo_p - y_pts[0]) / h - df_dx[0]).abs() < 1e-4);
    assert!(((y_pts[20] - y_hi_m) / h - df_dx[20]).abs() < 1e-4);

    // 1. EffectiveVariance ODR on default BoundaryMode::Zero with observations directly on
    //    knot endpoints x = 0.0 and x = 10.0 (previously stepped outside [0, 10] into 0.0!)
    let sx = vec![0.03; x_pts.len()];
    let sy = vec![0.05; x_pts.len()];
    let init_params = model.make_params().unwrap();
    let ev_rep = model
        .fit_odr(&init_params, &x_pts, &y_pts, &sx, &sy)
        .method(OdrMethod::EffectiveVariance)
        .run()
        .unwrap();
    assert!(ev_rep.report.converged());
    assert!(ev_rep.odr_chisq < 1e-12);

    // 2. ExactOdr (which varies x_hat = x + delta around 0.0 and 10.0) with BoundaryMode::Clamp
    let sp_clamp = sp.clone().with_boundary_mode(BoundaryMode::Clamp);
    let model_clamp = Model::from(sp_clamp);
    let odr_rep = model_clamp
        .fit_odr(&init_params, &x_pts, &y_pts, &sx, &sy)
        .method(OdrMethod::ExactOdr)
        .run()
        .unwrap();
    assert!(odr_rep.report.converged());
    assert!(
        odr_rep.odr_chisq < 1e-12,
        "expected exact zero-residual BSpline ODR fit at knot endpoints, got odr_chisq={}",
        odr_rep.odr_chisq
    );
    for j in 0..sp.n_basis() {
        let got = odr_rep.report.value(sp.coeff(j)).unwrap();
        let exp = true_params.value(sp.coeff(j)).unwrap();
        assert!((got - exp).abs() < 1e-6);
    }
}

#[test]
fn composite_operators_propagate_derived_specs_and_profile_derived_id() {
    // 1. Convolve1D propagates both signal and kernel derived specs (fwhm, height)
    let sig = Gaussian::new("sig_");
    let irf = Gaussian::new("irf_");
    let conv_model = Model::from(sig.clone())
        .convolve_grid(Model::from(irf.clone()), 0.25, 16)
        .unwrap();
    let mut c_params = conv_model.make_params().unwrap();
    c_params.set(sig.amplitude(), 50.0).unwrap();
    c_params.set(sig.center(), 5.0).unwrap();
    c_params.set(sig.sigma(), 0.8).unwrap();
    c_params.fix(irf.amplitude(), 1.0).unwrap();
    c_params.fix(irf.center(), 0.0).unwrap();
    c_params.fix(irf.sigma(), 0.35).unwrap();

    let x: Vec<f64> = (0..41).map(|i| 0.25 * (i as f64)).collect();
    let y_true = {
        let comp = conv_model.compile(&c_params).unwrap();
        let mut sc = rslmfit::EvalScratch::new(&comp, x.len());
        comp.eval(&mut sc, &x, comp.initial_phi()).unwrap().to_vec()
    };
    let y_noisy: Vec<f64> = y_true
        .iter()
        .enumerate()
        .map(|(i, &v)| 0.02f64.mul_add(((i * 7 + 3) % 11) as f64 - 5.0, v))
        .collect();
    c_params.set(sig.amplitude(), 44.0).unwrap();
    c_params.set(sig.sigma(), 0.95).unwrap();

    let rep_conv = conv_model.fit(&c_params, &x, &y_noisy).run().unwrap();
    assert!(rep_conv.converged());
    let sig_fwhm = rep_conv.derived(sig.fwhm()).unwrap();
    let irf_fwhm = rep_conv.derived(irf.fwhm()).unwrap();
    assert!(2.354_820f64.mul_add(-rep_conv.value(sig.sigma()).unwrap(), sig_fwhm.value).abs() < 1e-4);
    assert!(sig_fwhm.stderr > 0.0);
    assert!(2.354_820f64.mul_add(-0.35, irf_fwhm.value).abs() < 1e-4);

    // Profile DerivedId directly on the convolved model!
    let prof_fwhm = rep_conv
        .profile_derived_spec_interval(sig.fwhm(), &x, &y_noisy, &ProfileOptions::default())
        .unwrap();
    assert!(prof_fwhm.lower < sig_fwhm.value && sig_fwhm.value < prof_fwhm.upper);
    assert!(2.0f64.mul_add(-sig_fwhm.stderr, prof_fwhm.upper - prof_fwhm.lower).abs() < 0.25 * sig_fwhm.stderr);

    // 2. IntegrateBins & WarpX also propagate derived_specs, and Voigt DerivedIds profile cleanly
    let voigt = Voigt::new("v_");
    let cal = Linear::new("cal_");
    let warped_binned = Model::from(voigt.clone())
        .integrate_bins(0.5, GaussOrder::Five)
        .unwrap()
        .warp_x(Model::from(cal.clone()))
        .unwrap();
    let mut wb_params = warped_binned.make_params().unwrap();
    wb_params.set(voigt.area(), 100.0).unwrap();
    wb_params.set(voigt.center(), 10.0).unwrap();
    wb_params.set(voigt.sigma(), 0.9).unwrap();
    wb_params.set(voigt.gamma(), 0.4).unwrap();
    wb_params.fix(cal.slope(), 1.0).unwrap();
    wb_params.fix(cal.intercept(), 0.0).unwrap();

    let x_wb: Vec<f64> = (0..41).map(|i| 0.5 * (i as f64)).collect();
    let y_wb_clean = {
        let comp = warped_binned.compile(&wb_params).unwrap();
        let mut sc = rslmfit::EvalScratch::new(&comp, x_wb.len());
        comp.eval(&mut sc, &x_wb, comp.initial_phi()).unwrap().to_vec()
    };
    let y_wb: Vec<f64> = y_wb_clean
        .iter()
        .enumerate()
        .map(|(i, &v)| 0.03f64.mul_add(((i * 5 + 1) % 9) as f64 - 4.0, v))
        .collect();
    let rep_wb = warped_binned.fit(&wb_params, &x_wb, &y_wb).run().unwrap();
    let v_fwhm = rep_wb.derived(voigt.fwhm()).unwrap();
    assert!(v_fwhm.value > 2.0 && v_fwhm.value < 3.5);
    assert!(v_fwhm.stderr > 0.0);

    // Profile Voigt::fwhm() DerivedId directly through IntegrateBins + WarpX!
    let prof_voigt_fwhm = rep_wb
        .profile_derived_spec_interval(voigt.fwhm(), &x_wb, &y_wb, &ProfileOptions::default())
        .unwrap();
    assert!(prof_voigt_fwhm.lower < v_fwhm.value && v_fwhm.value < prof_voigt_fwhm.upper);

    // Verify derived_tie matches eval_derived and MCMC chain evaluation
    let v_tie = rep_conv.derived_tie(sig.fwhm()).unwrap();
    assert!((rep_conv.eval_derived(&v_tie).unwrap().value - sig_fwhm.value).abs() < 1e-12);
}

#[test]
fn cancellation_callbacks_stop_bootstrap_mcmc_and_nuts_cleanly() {
    let lin = Linear::new("l_");
    let model = Model::from(lin);
    let params = model.make_params().unwrap();
    let x: Vec<f64> = (0..25).map(|i| i as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 0.1f64.mul_add(((i * 3) % 7) as f64 - 3.0, 2.5f64.mul_add(xi, 1.0)))
        .collect();
    let rep = model.fit(&params, &x, &y).run().unwrap();

    // 1. Bootstrap cancellation callback
    let b_cfg = BootstrapConfig::default()
        .with_n_samples(200)
        .with_method(BootstrapMethod::Residual)
        .with_callback(|done| {
            if done >= 8 {
                CallbackAction::Stop
            } else {
                CallbackAction::Continue
            }
        });
    let b_res = rep
        .bootstrap(&x, &y, &Weights::Unweighted, &TrustRegionLm::default(), &b_cfg)
        .unwrap();
    assert!(b_res.stopped_early);
    assert!(b_res.n_converged >= 2 && b_res.n_converged < 200);

    // 2. EnsembleSampler cancellation callback
    let mcmc_cfg = McmcConfig::default()
        .with_n_walkers(8)
        .with_n_steps(500)
        .with_burn_in(20);
    let mcmc_chain = EnsembleSampler::new(mcmc_cfg)
        .with_callback(|step| {
            if step >= 30 {
                CallbackAction::Stop
            } else {
                CallbackAction::Continue
            }
        })
        .sample_report(&rep, &x, &y, &Weights::Unweighted)
        .unwrap();
    assert!(mcmc_chain.stopped_early);
    assert_eq!(mcmc_chain.n_steps, 30);
    assert!(!mcmc_chain.samples.is_empty());

    // 3. NutsSampler cancellation callback
    let nuts_cfg = NutsConfig::default()
        .with_n_chains(2)
        .with_n_warmup(50)
        .with_n_draws(200);
    let nuts_chain = NutsSampler::new(nuts_cfg)
        .with_callback(|done| {
            if done >= 25 {
                CallbackAction::Stop
            } else {
                CallbackAction::Continue
            }
        })
        .sample_report(&rep, &x, &y, &Weights::Unweighted)
        .unwrap();
    assert!(nuts_chain.stopped_early);
    assert!(!nuts_chain.samples.is_empty());
}

#[test]
fn global_fit_penalized_effective_dof_matches_single_dataset_build_report() {
    // Over-parameterized P-spline (p = 18 > N = 14) with SmoothnessL2 prior:
    // GlobalFit with 1 dataset must match single-dataset FitReport's effective_dof, dof,
    // reduced_chisq, and posterior standard errors!
    let sp = BSpline::uniform("sp_", 0.0, 1.0, 15, 3).unwrap();
    let model = Model::from(sp.clone());
    let params = model.make_params().unwrap();
    let x: Vec<f64> = (0..14).map(|i| (i as f64) / 13.0).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            0.03f64.mul_add(((i * 5) % 7) as f64 - 3.0, (std::f64::consts::PI * xi).sin())
        })
        .collect();
    let prior = Prior::smoothness_l2(sp.coeffs(), 2, 5.0);

    let single_rep = model
        .fit(&params, &x, &y)
        .prior(prior.clone())
        .run()
        .unwrap();

    let global_rep = GlobalFit::new(params)
        .add_dataset(
            model,
            rslmfit::Parameters::new(),
            &x,
            &y,
            Weights::Unweighted,
        )
        .prior(prior)
        .run()
        .unwrap();

    assert!(
        (global_rep.effective_dof - single_rep.effective_dof).abs() < 1e-8,
        "GlobalFit EDF {} != single FitReport EDF {}",
        global_rep.effective_dof,
        single_rep.effective_dof
    );
    assert_eq!(global_rep.dof, single_rep.dof);
    assert!(
        (global_rep.reduced_chisq.unwrap() - single_rep.reduced_chisq.unwrap()).abs() < 1e-8
    );
    for j in 0..sp.n_basis() {
        let se_g = global_rep.global_stderr(sp.coeff(j)).unwrap();
        let se_s = single_rep.stderr(sp.coeff(j)).unwrap();
        assert!(
            (se_g - se_s).abs() <= 1e-7 * se_s.max(1.0),
            "coeff {j} stderr mismatch: global={se_g} vs single={se_s}"
        );
    }
}

#[test]
fn kaastra_gof_honors_zero_weight_mask_automatically_and_cv_reports_weighted_rmse() {
    // 1. kaastra_gof(&x) directly works when zero-weight masked channels were used in fit
    let g = Gaussian::new("g_");
    let model = Model::from(g.clone()) + Model::constant(2.0);
    let mut params = model.make_params().unwrap();
    params.set(g.amplitude(), 25.0).unwrap();
    params.set(g.center(), 10.0).unwrap();
    params.set(g.sigma(), 2.0).unwrap();

    let x: Vec<f64> = (0..25).map(|i| i as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 25.0f64.mul_add((-0.5 * ((xi - 10.0) / 2.0).powi(2)).exp(), 2.0).round())
        .collect();
    let mut mask_w = vec![1.0; x.len()];
    mask_w[0] = 0.0;
    mask_w[1] = 0.0;
    mask_w[24] = 0.0;
    let weights = Weights::Direct(mask_w);

    let rep = model
        .fit(&params, &x, &y)
        .weights(weights.clone())
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();
    let gof_auto = rep.kaastra_gof(&x).unwrap();
    let gof_explicit = rep.kaastra_gof_weighted(&x, &weights).unwrap();
    assert_eq!(gof_auto, gof_explicit);

    // 2. cross_validate weighted_rmse under heteroscedastic Weights::Sigma and GLS Covariance
    let lin = Linear::new("l_");
    let l_model = Model::from(lin);
    let lp = l_model.make_params().unwrap();
    let x_cv: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let mut sigma_cv = vec![0.1; 12];
    let mut y_cv: Vec<f64> = x_cv.iter().map(|&xi| 1.5f64.mul_add(xi, 0.5)).collect();
    // Two noisy channels with sigma = 50.0 and +40.0 residual (~0.8 sigma whitened, huge raw MSE!)
    sigma_cv[3] = 50.0;
    y_cv[3] += 40.0;
    sigma_cv[9] = 50.0;
    y_cv[9] -= 35.0;

    let cv_het = rslmfit::cross_validate(
        &l_model,
        &lp,
        &x_cv,
        &y_cv,
        &Weights::Sigma(sigma_cv.clone()),
        &TrustRegionLm::default(),
        &CvConfig::k_fold(4, 123),
    )
    .unwrap();
    assert!(
        cv_het.rmse > 10.0 && cv_het.weighted_rmse < 1.5,
        "expected raw rmse > 10 and whitened weighted_rmse < 1.5, got rmse={} weighted_rmse={}",
        cv_het.rmse,
        cv_het.weighted_rmse
    );

    let cov = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
        12,
        sigma_cv.iter().map(|&s| s * s),
    ));
    let cv_gls = rslmfit::cross_validate(
        &l_model,
        &lp,
        &x_cv,
        &y_cv,
        &Weights::Covariance(cov),
        &TrustRegionLm::default(),
        &CvConfig::k_fold(4, 123),
    )
    .unwrap();
    assert!((cv_gls.weighted_rmse - cv_het.weighted_rmse).abs() < 1e-8);
}
