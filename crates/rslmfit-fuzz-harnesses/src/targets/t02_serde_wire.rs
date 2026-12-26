//! Target 02 (`serde_wire_fuzz`): Layer 2 `serde` wire and mutated-config fuzzing.
//!
//! Exercises `serde_json::from_slice` across all existing `rslmfit` `Deserialize` types, paired
//! with post-deserialization struct-mutation fuzzing of `compile`, `validate`, solver, ODE, PDE,
//! and GP consumers.

use arbitrary::Unstructured;

#[cfg(feature = "serde")]
mod imp {
    use arbitrary::Unstructured;
    use rslmfit::models::{BSpline, Linear};
    use rslmfit::{
        Acquisition, AutoSmoothConfig, BatchConfig, BootstrapMethod, BootstrapParamSummary,
        BootstrapResult, Component, ConfidenceContour2D, CvConfig, CvReport, CvStrategy,
        Deconv2DReport, DerivedId, DerivedValue, EdgePadding, EnsembleSampler, Extrapolation,
        FTestResult, FitDiagnostics, FitSummary, FixedCurve, GaussOrder, GaussianProcess,
        GpApproximation, GpConfig, GpKernel, GpLooReport, GpMean, GpPrediction, GridAxis,
        KaastraGof, Loss, LrtResult, McmcChain, McmcConfig, McmcParamSummary, Model,
        ModelComparison, NutsConfig, NutsDiagnostics, NutsSampler, Objective, OdeComponent,
        OdeConfig, OdeMethod, ParamId, ParamLinearity, ParamMapping, ParamSpec, Parameter,
        Parameters, Pde1DConfig, Pde2DConfig, PdeBoundary, Prior, ProfileContourGrid2D,
        ProfileInterval, ProfileOptions, SandwichKind, SmoothCriterion, TerminationReason, Tie,
        TrustRegionLm, TrustRegionScale, TrustRegionStep, Weights, bin_intervals, cross_validate,
        ode_component, pde_1d_component, pde_2d_component,
    };
    use serde::Serialize;
    use serde::de::DeserializeOwned;

    use crate::rng::{
        Regime, assert_fit_report_invariants, assert_mcmc_chain_invariants, draw_adversarial_f64,
        draw_regime, draw_smooth_f64,
    };

    const SEED_TEMPLATES: &[&str] = &[
        r#""p1_sigma""#,
        r#""p1_fwhm""#,
        r#"{"Alias":"l_intercept"}"#,
        r#"{"Scale":{"target":"l_intercept","factor":2.0}}"#,
        r#"{"Affine":{"target":"l_intercept","scale":-1.5,"offset":0.5}}"#,
        r#"{"LinearComb":{"terms":[["l_intercept",0.5],["l_slope",-0.25]],"offset":1.0}}"#,
        r#"{"name":"l_slope","value":1.5,"min":-10.0,"max":10.0,"vary":true,"tie":null}"#,
        r#"{"entries":{"l_slope":{"name":"l_slope","value":1.5,"min":-10.0,"max":10.0,"vary":true,"tie":null},"l_intercept":{"name":"l_intercept","value":0.5,"min":null,"max":null,"vary":true,"tie":null}}}"#,
        r#"{"Gaussian":{"param":"l_slope","mean":1.0,"sigma":0.5}}"#,
        r#"{"SmoothnessL2":{"params":["b_c0","b_c1","b_c2","b_c3"],"order":2,"lambda":0.1}}"#,
        r#"{"SmoothnessGrid2D":{"params":["p0","p1","p2","p3","p4","p5"],"nx":3,"ny":2,"axis":"X","order":1,"lambda":0.5}}"#,
        r#""X""#,
        r#""LeastSquares""#,
        r#"{"StudentT":{"nu":4.0}}"#,
        r#"{"PoissonWStat":{"bg_counts":[1.0,2.0,1.0,0.0],"exposure_ratio":0.5}}"#,
        r#""Unweighted""#,
        r#"{"Sigma":[0.1,0.2,0.1,0.15]}"#,
        r#"{"PoissonNeyman":{"floor":1.0}}"#,
        r#""Linear""#,
        r#"{"Huber":1.345}"#,
        r#""Five""#,
        r#""Clamp""#,
        r#""Dopri5""#,
        r#"{"method":"Dopri5","rtol":1e-6,"atol":1e-8,"max_steps":32,"initial_step":0.05}"#,
        r#"{"Dirichlet":0.0}"#,
        r#"{"nx":9,"dt_max":0.05,"max_steps":16,"rannacher_steps":1}"#,
        r#"{"nx":5,"ny":5,"dt_max":0.05,"max_steps":12}"#,
        r#""Zero""#,
        r#"{"image":[1.0,2.0,3.0,4.0],"reblurred":[1.0,2.0,3.0,4.0],"ny":2,"nx":2,"objective_cost":0.1,"niter":3,"termination":"CostTolerance","cost_history":[1.0,0.1]}"#,
        r#"{"Rbf":{"variance":1.0,"length_scale":0.8}}"#,
        r#"{"ArdMatern52":{"variance":1.2,"length_scales":[0.5,1.1]}}"#,
        r#""Constant""#,
        r#"{"Fitc":{"n_inducing":2}}"#,
        r#"{"mean":"Zero","approximation":"Exact","noise_variance":0.01,"optimize_noise":true,"optimize_hyperparams":true,"max_iter":3,"n_restarts":0,"jitter":1e-9,"confidence_level":0.95}"#,
        r#"{"mean":[1.0,2.0],"latent_variance":[0.1,0.1],"obs_variance":[0.2,0.2],"stderr":[0.316,0.316],"ci_lower":[0.38,1.38],"ci_upper":[1.62,2.62]}"#,
        r#"{"loo_mean":[1.0,2.0],"loo_variance":[0.1,0.2],"loo_residuals":[0.05,-0.05],"rmse":0.05,"log_pseudo_likelihood":-1.2}"#,
        r#""RemlFellnerSchall""#,
        r#"{"criterion":"Gcv","min_lambda":1e-6,"max_lambda":1e6,"max_outer_iter":3,"tol_log_lambda":1e-2}"#,
        r#"{"weights":"Unweighted","loss":"Linear","objective":"LeastSquares","sigma_level":1.0,"confidence":0.9,"joint_params":1,"override_loss":false,"override_objective":false}"#,
        r#"{"param_x":"l_slope","param_y":"l_intercept","center_x":1.0,"center_y":0.5,"confidence":0.95,"critical_sq":5.99,"points":[[1.0,0.5]]}"#,
        r#"{"param":"l_slope","best":1.0,"lower":0.8,"upper":1.2,"sigma_level":1.0,"confidence":0.6827,"critical_delta":1.0,"lower_at_bound":false,"upper_at_bound":false}"#,
        r#"{"param_x":"l_slope","param_y":"l_intercept","grid_x":[0.5,1.5],"grid_y":[0.0,1.0],"delta_stat":[[0.1,0.2],[0.3,0.4]],"critical_delta":2.3,"confidence":0.6827}"#,
        r#""Wild""#,
        r#"{"mean":1.0,"std":0.1,"median":1.0,"ci_lower":0.8,"ci_upper":1.2,"bias_corrected_ci_lower":0.81,"bias_corrected_ci_upper":1.21}"#,
        r#"{"param_names":["l_slope"],"samples":[[1.0],[1.1]],"summaries":{},"covariance":[1,1,[0.005]],"n_attempted":2,"n_converged":2,"convergence_rate":1.0,"stopped_early":false}"#,
        r#"{"n_walkers":6,"n_steps":4,"burn_in":1,"thin":1,"stretch_a":2.0,"init_scale":0.05,"seed":42,"marginalize_sigma":false}"#,
        r#"{"median":1.0,"mean":1.0,"std":0.1,"q16":0.9,"q84":1.1,"q025":0.8,"q975":1.2,"r_hat":1.01,"ess":20.0}"#,
        r#"{"param_names":["l_slope"],"samples":[[1.0],[1.1]],"log_prob":[-1.0,-1.1],"acceptance_fraction":0.5,"n_walkers":2,"n_steps":2,"burn_in":0,"thin":1,"summaries":{},"stopped_early":false}"#,
        r#"{"n_chains":2,"n_warmup":2,"n_draws_per_chain":2,"thin":1,"target_accept":0.8,"max_tree_depth":2,"init_scale":0.05,"seed":7,"marginalize_sigma":false}"#,
        r#"{"n_divergences":0,"n_max_depth_hits":0,"mean_tree_depth":1.5,"adapted_step_sizes":[0.1,0.12]}"#,
        r#"{"KFold":{"k":2,"seed":99}}"#,
        r#"{"fold_mse":[0.01,0.02],"mean_mse":0.015,"std_mse":0.007,"rmse":0.12,"weighted_rmse":0.12,"mean_deviance":0.03,"predictions":[1.0,2.0],"n_failed_folds":0}"#,
        r#"{"name":"m1","aic":10.0,"delta_aic":0.0,"akaike_weight":1.0,"aic_evidence_ratio":1.0,"aicc":12.0,"delta_aicc":0.0,"aicc_weight":1.0,"bic":11.0,"delta_bic":0.0,"bic_weight":1.0,"bic_evidence_ratio":1.0,"chisq":2.0,"dof":2,"n_params":2}"#,
        r#"{"loss":"Linear","objective":"LeastSquares","priors":[],"scale_covar":null,"record_history":true}"#,
        r#""Hc3""#,
        r#""CostTolerance""#,
        r#"{"value":2.35,"stderr":0.1}"#,
        r#"{"f_stat":4.2,"p_value":0.05,"df_num":1,"df_den":8}"#,
        r#"{"delta_stat":3.84,"p_value":0.05,"df":1}"#,
        r#"{"c_stat":4.0,"expected_c":3.9,"variance_c":7.8,"raw_expected_c":5.9,"raw_variance_c":11.8,"effective_params":2.0,"z_score":0.03,"p_value":0.48}"#,
        r#"{"leverage":[0.5,0.5],"studentized_residuals":[0.1,-0.1],"cooks_distance":[0.01,0.01],"durbin_watson":2.0,"runs_z":0.0,"runs_p_value":1.0,"anderson_darling":0.2}"#,
        r#""Isotropic""#,
        r#""MoreSorensen""#,
        r#"{"ExpectedImprovement":{"xi":0.01}}"#,
        r#"{"LowerConfidenceBound":{"kappa":2.0}}"#,
    ];

    fn json_values_approx_eq(a: &serde_json::Value, b: &serde_json::Value) -> bool {
        use serde_json::Value;
        match (a, b) {
            (Value::Null, Value::Null) => true,
            (Value::Bool(x), Value::Bool(y)) => x == y,
            (Value::String(x), Value::String(y)) => x == y,
            (Value::Number(nx), Value::Number(ny)) => {
                if nx == ny {
                    return true;
                }
                if let (Some(ix), Some(iy)) = (nx.as_i64(), ny.as_i64()) {
                    return ix == iy;
                }
                if let (Some(ux), Some(uy)) = (nx.as_u64(), ny.as_u64()) {
                    return ux == uy;
                }
                match (nx.as_f64(), ny.as_f64()) {
                    (Some(fx), Some(fy)) if fx.is_finite() && fy.is_finite() => {
                        let tol = 1e-12 * (1.0 + fx.abs().max(fy.abs()));
                        (fx - fy).abs() <= tol
                    }
                    _ => false,
                }
            }
            (Value::Array(ax), Value::Array(ay)) => {
                ax.len() == ay.len()
                    && ax
                        .iter()
                        .zip(ay.iter())
                        .all(|(vx, vy)| json_values_approx_eq(vx, vy))
            }
            (Value::Object(mx), Value::Object(my)) => {
                mx.len() == my.len()
                    && mx
                        .iter()
                        .all(|(k, vx)| my.get(k).is_some_and(|vy| json_values_approx_eq(vx, vy)))
            }
            _ => false,
        }
            }

    fn try_roundtrip<T: DeserializeOwned + Serialize>(bytes: &[u8]) -> Option<T> {
        let val = serde_json::from_slice::<T>(bytes).ok()?;
        let Ok(re_bytes) = serde_json::to_vec(&val) else {
            return Some(val);
        };
        let val2: T = serde_json::from_slice(&re_bytes).expect("re-deserialize");
        let re_bytes2 =
            serde_json::to_vec(&val2).expect("re-serialize round-tripped wire value");
        let v1: serde_json::Value =
            serde_json::from_slice(&re_bytes).expect("parse first serialized JSON Value");
        let v2: serde_json::Value =
            serde_json::from_slice(&re_bytes2).expect("parse second serialized JSON Value");
        assert!(
            json_values_approx_eq(&v1, &v2),
            "wire Serialize -> Deserialize round-trip mismatch:\n  v1 = {v1}\n  v2 = {v2}"
        );
        Some(val2)
    }

    fn roundtrip_config<T: DeserializeOwned + Serialize>(val: T, regime: Regime) -> T {
        match regime {
            Regime::Smooth => {
                let json = serde_json::to_string(&val).expect("Smooth config must serialize");
                let rt: T = serde_json::from_str(&json).expect("Smooth config must deserialize");
                let json2 =
                    serde_json::to_string(&rt).expect("re-deserialized Smooth config serialize");
                let v1: serde_json::Value =
                    serde_json::from_str(&json).expect("parse Smooth v1 Value");
                let v2: serde_json::Value =
                    serde_json::from_str(&json2).expect("parse Smooth v2 Value");
                assert!(
                    json_values_approx_eq(&v1, &v2),
                    "Smooth config round-trip mismatch:\n  v1 = {v1}\n  v2 = {v2}"
                );
                rt
            }
            Regime::Adversarial => {
                // `serde_json::to_string` serializes non-finite `f64` (`NaN` / `±Inf`) as JSON
                // `null`, which `from_str` then rejects for non-optional `f64` fields; fall back
                // to the raw in-memory struct when non-finite fields cannot round-trip via JSON.
                let Ok(json) = serde_json::to_string(&val) else {
                    return val;
                };
                let Ok(rt) = serde_json::from_str::<T>(&json) else {
                    return val;
                };
                let json2 = serde_json::to_string(&rt)
                    .expect("re-deserialized Adversarial config must serialize");
                let v1: serde_json::Value =
                    serde_json::from_str(&json).expect("parse Adversarial v1 Value");
                let v2: serde_json::Value =
                    serde_json::from_str(&json2).expect("parse Adversarial v2 Value");
                assert!(
                    json_values_approx_eq(&v1, &v2),
                    "Adversarial config round-trip mismatch:\n  v1 = {v1}\n  v2 = {v2}"
                );
                rt
            }
        }
    }

    fn roundtrip_config_eq<T>(val: T, regime: Regime) -> T
    where
        T: DeserializeOwned + Serialize + PartialEq + Eq + Clone + std::fmt::Debug,
    {
        let rt = roundtrip_config(val.clone(), regime);
        assert_eq!(val, rt, "exact Eq config round-trip mismatch");
        rt
    }

    fn mutate_template_bytes(u: &mut Unstructured<'_>) -> arbitrary::Result<Vec<u8>> {
        let idx = u.int_in_range(0..=SEED_TEMPLATES.len() - 1)?;
        let mut buf = SEED_TEMPLATES[idx].as_bytes().to_vec();
        let n_edits = u.int_in_range(0_u8..=4)?;
        for _ in 0..n_edits {
            if buf.is_empty() || u.is_empty() {
                break;
            }
            match u.int_in_range(0_u8..=4)? {
                0 => {
                    let pos = u.int_in_range(0..=buf.len() - 1)?;
                    buf[pos] = u.arbitrary()?;
                }
                1 => {
                    let pos = u.int_in_range(0..=buf.len())?;
                    let token = match u.int_in_range(0_u8..=5)? {
                        0 => &b"-1e308"[..],
                        1 => &b"1e308"[..],
                        2 => &b"0.0"[..],
                        3 => &b"-1"[..],
                        4 => &b"null"[..],
                        _ => &b"18446744073709551615"[..],
                    };
                    if buf.len() + token.len() <= 2048 {
                        buf.splice(pos..pos, token.iter().copied());
                    }
                }
                2 => {
                    let a = u.int_in_range(0..=buf.len() - 1)?;
                    let b = u.int_in_range(a..=buf.len() - 1)?;
                    buf.drain(a..=b);
                }
                3 => {
                    let new_len = u.int_in_range(0..=buf.len())?;
                    buf.truncate(new_len);
                }
                _ => {
                    let a = u.int_in_range(0..=buf.len() - 1)?;
                    let b = u.int_in_range(0..=buf.len() - 1)?;
                    buf.swap(a, b);
                }
            }
        }
        Ok(buf)
    }

    fn dispatch_wire_type(tag: u8, bytes: &[u8]) {
        match tag % 57 {
            0 => {
                if let Some(id) = try_roundtrip::<ParamId>(bytes) {
                    let _ = id.as_str();
                }
            }
            1 => {
                if let Some(id) = try_roundtrip::<DerivedId>(bytes) {
                    let _ = id.as_str();
                }
            }
            2 => {
                if let Some(tie) = try_roundtrip::<Tie>(bytes) {
                    let _ = tie.dependencies();
                }
            }
            3 => {
                if let Some(p) = try_roundtrip::<Parameter>(bytes) {
                    let req = vec![p.name.clone()];
                    let mut params = Parameters::new();
                    params.upsert(p);
                    if let Ok(m) = ParamMapping::compile(&req, &params) {
                        assert!(m.initial_phi().iter().all(|v| v.is_finite()));
                    }
                }
            }
            4 => {
                if let Some(params) = try_roundtrip::<Parameters>(bytes) {
                    let names = params.names();
                    if names.len() <= 32
                        && let Ok(m) = ParamMapping::compile(&names, &params)
                    {
                        assert!(m.initial_phi().iter().all(|v| v.is_finite()));
                    }
                }
            }
            5 => {
                if let Some(prior) = try_roundtrip::<Prior>(bytes) {
                    let mut params = Parameters::new();
                    let _ = params.insert(Parameter::new("l_slope", 1.0));
                    if let Ok(m) = ParamMapping::compile(&params.names(), &params) {
                        let _ = prior.validate(&m);
                    }
                }
            }
            6 => {
                let _ = try_roundtrip::<GridAxis>(bytes);
            }
            7 => {
                if let Some(obj) = try_roundtrip::<Objective>(bytes) {
                    let _ = obj.name();
                    let _ = obj.validate(4);
                }
            }
            8 => {
                if let Some(w) = try_roundtrip::<Weights>(bytes) {
                    let _ = w.default_scale_covar();
                }
            }
            9 => {
                if let Some(loss) = try_roundtrip::<Loss>(bytes) {
                    let _ = loss.validate();
                }
            }
            10 => {
                let _ = try_roundtrip::<GaussOrder>(bytes);
            }
            11 => {
                let _ = try_roundtrip::<Extrapolation>(bytes);
            }
            12 => {
                let _ = try_roundtrip::<OdeMethod>(bytes);
            }
            13 => {
                let _ = try_roundtrip::<OdeConfig>(bytes);
            }
            14 => {
                let _ = try_roundtrip::<PdeBoundary<f64>>(bytes);
            }
            15 => {
                let _ = try_roundtrip::<Pde1DConfig>(bytes);
            }
            16 => {
                let _ = try_roundtrip::<Pde2DConfig>(bytes);
            }
            17 => {
                let _ = try_roundtrip::<EdgePadding>(bytes);
            }
            18 => {
                if let Some(rep) = try_roundtrip::<Deconv2DReport>(bytes) {
                    let _ = rep.converged();
                }
            }
            19 => {
                if let Some(k) = try_roundtrip::<GpKernel<1>>(bytes) {
                    let _ = k.validate();
                }
            }
            20 => {
                if let Some(k) = try_roundtrip::<GpKernel<2>>(bytes) {
                    let _ = k.validate();
                }
            }
            21 => {
                let _ = try_roundtrip::<GpMean>(bytes);
            }
            22 => {
                let _ = try_roundtrip::<GpApproximation<1>>(bytes);
            }
            23 => {
                let _ = try_roundtrip::<GpApproximation<2>>(bytes);
            }
            24 => {
                let _ = try_roundtrip::<GpConfig<1>>(bytes);
            }
            25 => {
                let _ = try_roundtrip::<GpConfig<2>>(bytes);
            }
            26 => {
                let _ = try_roundtrip::<GpPrediction>(bytes);
            }
            27 => {
                let _ = try_roundtrip::<GpLooReport>(bytes);
            }
            28 => {
                let _ = try_roundtrip::<SmoothCriterion>(bytes);
            }
            29 => {
                let _ = try_roundtrip::<AutoSmoothConfig>(bytes);
            }
            30 => {
                let _ = try_roundtrip::<ProfileOptions>(bytes);
            }
            31 => {
                let _ = try_roundtrip::<ConfidenceContour2D>(bytes);
            }
            32 => {
                let _ = try_roundtrip::<ProfileInterval>(bytes);
            }
            33 => {
                let _ = try_roundtrip::<ProfileContourGrid2D>(bytes);
            }
            34 => {
                let _ = try_roundtrip::<BootstrapMethod>(bytes);
            }
            35 => {
                let _ = try_roundtrip::<BootstrapParamSummary>(bytes);
            }
            36 => {
                if let Some(br) = try_roundtrip::<BootstrapResult>(bytes) {
                    let _ = br.summary("l_slope");
                }
            }
            37 => {
                let _ = try_roundtrip::<McmcConfig>(bytes);
            }
            38 => {
                let _ = try_roundtrip::<McmcParamSummary>(bytes);
            }
            39 => {
                if let Some(chain) = try_roundtrip::<McmcChain>(bytes)
                    && chain.param_names.len() <= 32
                    && chain.samples.len() <= 128
                {
                    let _ = chain.summary("l_slope");
                    if let Some(first) = chain.param_names.first().cloned() {
                        if let Ok(q) = chain.quantile(&first, 0.5) {
                            assert!(q.is_finite());
                        }
                        if let Ok(s) = chain.eval_derived(&Tie::alias(&first)) {
                            assert!(
                                s.median.is_finite()
                                    && s.mean.is_finite()
                                    && s.std.is_finite()
                                    && s.q16.is_finite()
                                    && s.q84.is_finite()
                                    && s.q025.is_finite()
                                    && s.q975.is_finite()
                                    && s.ess.is_finite()
                                    && !s.r_hat.is_nan()
                            );
                        }
                    }
                    let _ = chain.covariance();
                }
            }
            40 => {
                let _ = try_roundtrip::<NutsConfig>(bytes);
            }
            41 => {
                let _ = try_roundtrip::<NutsDiagnostics>(bytes);
            }
            42 => {
                let _ = try_roundtrip::<CvStrategy>(bytes);
            }
            43 => {
                let _ = try_roundtrip::<CvReport>(bytes);
            }
            44 => {
                let _ = try_roundtrip::<ModelComparison>(bytes);
            }
            45 => {
                let _ = try_roundtrip::<BatchConfig>(bytes);
            }
            46 => {
                let _ = try_roundtrip::<SandwichKind>(bytes);
            }
            47 => {
                if let Some(tr) = try_roundtrip::<TerminationReason>(bytes) {
                    let _ = tr.is_converged();
                }
            }
            48 => {
                let _ = try_roundtrip::<DerivedValue>(bytes);
            }
            49 => {
                let _ = try_roundtrip::<FTestResult>(bytes);
            }
            50 => {
                let _ = try_roundtrip::<LrtResult>(bytes);
            }
            51 => {
                let _ = try_roundtrip::<KaastraGof>(bytes);
            }
            52 => {
                let _ = try_roundtrip::<FitDiagnostics>(bytes);
            }
            53 => {
                let _ = try_roundtrip::<FitSummary>(bytes);
            }
            54 => {
                let _ = try_roundtrip::<TrustRegionScale>(bytes);
            }
            55 => {
                let _ = try_roundtrip::<TrustRegionStep>(bytes);
            }
            _ => {
                let _ = try_roundtrip::<Acquisition>(bytes);
            }
        }
    }

    fn run_branch1_raw_wire(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
        let tag: u8 = u.arbitrary()?;
        if u.arbitrary::<bool>()? {
            let n = u.int_in_range(0..=u.len().min(1024))?;
            let raw = u.bytes(n)?;
            dispatch_wire_type(tag, raw);
            // Also probe Parameter, Parameters, Prior, Objective, McmcChain on the same slice
            for extra in [3_u8, 4, 5, 7, 39] {
                dispatch_wire_type(extra, raw);
            }
        } else {
            let mutated = mutate_template_bytes(u)?;
            dispatch_wire_type(tag, &mutated);
            for offset in 1_u8..=4 {
                dispatch_wire_type(tag.wrapping_add(offset * 11), &mutated);
            }
        }
        Ok(())
    }

    fn draw_val(u: &mut Unstructured<'_>, regime: Regime, lo: f64, hi: f64) -> arbitrary::Result<f64> {
        match regime {
            Regime::Adversarial => draw_adversarial_f64(u),
            Regime::Smooth => draw_smooth_f64(u, lo, hi),
        }
    }

    fn fuzz_fit_and_inference_consumers(
        u: &mut Unstructured<'_>,
        regime: Regime,
    ) -> arbitrary::Result<()> {
        let lin = Linear::new("l_");
        let model = Model::leaf(lin);
        let x = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let y = [1.0_f64, 2.9, 5.1, 6.95, 9.05];

        let mut p_slope: Parameter = serde_json::from_str(
            r#"{"name":"l_slope","value":1.8,"min":-10.0,"max":10.0,"vary":true,"tie":null}"#,
        )
        .expect("seed Parameter JSON");
        let mut p_int: Parameter = serde_json::from_str(
            r#"{"name":"l_intercept","value":0.8,"min":null,"max":null,"vary":true,"tie":null}"#,
        )
        .expect("seed Parameter JSON");

        if regime == Regime::Adversarial {
            if u.arbitrary::<bool>()? {
                p_slope.value = draw_adversarial_f64(u)?;
            }
            if u.arbitrary::<bool>()? {
                p_slope.min = draw_adversarial_f64(u)?;
            }
            if u.arbitrary::<bool>()? {
                p_slope.max = draw_adversarial_f64(u)?;
            }
            p_slope.vary = u.arbitrary()?;
            match u.int_in_range(0_u8..=4)? {
                0 => p_slope.tie = None,
                1 => p_slope.tie = Some(Tie::alias("l_slope")),
                2 => {
                    p_slope.tie = Some(Tie::alias("l_intercept"));
                    p_int.tie = Some(Tie::alias("l_slope"));
                }
                3 => p_slope.tie = Some(Tie::scale("l_intercept", draw_adversarial_f64(u)?)),
                _ => p_slope.tie = Some(Tie::alias("__unknown__")),
            }
        } else {
            p_slope.value = draw_smooth_f64(u, -4.0, 4.0)?;
            p_slope.min = draw_smooth_f64(u, -12.0, -5.0)?;
            p_slope.max = draw_smooth_f64(u, 5.0, 12.0)?;
            p_int.value = draw_smooth_f64(u, -3.0, 3.0)?;
        }

        p_slope = roundtrip_config(p_slope, regime);
        p_int = roundtrip_config(p_int, regime);

        let mut params: Parameters =
            serde_json::from_str(r#"{"entries":{}}"#).expect("seed Parameters JSON");
        params.upsert(p_slope);
        params.upsert(p_int);
        params = roundtrip_config(params, regime);

        if let Ok(mapping) = ParamMapping::compile(&params.names(), &params) {
            assert!(
                mapping.initial_phi().iter().all(|v| v.is_finite()),
                "non-finite entry in initial_phi: {:?}",
                mapping.initial_phi()
            );
        }

        let seed_loss: Loss =
            serde_json::from_str(r#"{"Huber":1.345}"#).expect("seed Loss JSON");
        let loss = roundtrip_config(
            if u.arbitrary::<bool>()? {
                match u.int_in_range(0_u8..=4)? {
                    0 => Loss::Linear,
                    1 => Loss::SoftL1(draw_val(u, regime, 0.2, 3.0)?),
                    2 => Loss::Huber(draw_val(u, regime, 0.2, 3.0)?),
                    3 => Loss::Cauchy(draw_val(u, regime, 0.2, 3.0)?),
                    _ => Loss::Arctan(draw_val(u, regime, 0.2, 3.0)?),
                }
            } else {
                seed_loss
            },
            regime,
        );
        let _ = loss.validate();

        let seed_objective: Objective =
            serde_json::from_str(r#"{"StudentT":{"nu":4.0}}"#).expect("seed Objective JSON");
        let objective = roundtrip_config(
            match u.int_in_range(0_u8..=4)? {
                0 => Objective::LeastSquares,
                1 => {
                    if matches!(seed_objective, Objective::StudentT { .. }) {
                        Objective::StudentT {
                            nu: draw_val(u, regime, 0.5, 10.0)?,
                        }
                    } else {
                        Objective::LeastSquares
                    }
                }
                2 => Objective::NegativeBinomial {
                    alpha: draw_val(u, regime, 0.1, 2.0)?,
                },
                3 => Objective::PoissonWStat {
                    bg_counts: vec![draw_val(u, regime, 0.0, 5.0)?; x.len()],
                    exposure_ratio: draw_val(u, regime, 0.2, 2.0)?,
                },
                _ => Objective::PoissonCash,
            },
            regime,
        );
        let _ = objective.validate(x.len());

        let seed_weights: Weights = serde_json::from_str(r#"{"PoissonNeyman":{"floor":1.0}}"#)
            .expect("seed Weights JSON");
        let weights = roundtrip_config(
            match u.int_in_range(0_u8..=3)? {
                0 => Weights::Unweighted,
                1 => Weights::Sigma(vec![draw_val(u, regime, 0.1, 2.0)?; x.len()]),
                2 => Weights::Direct(vec![draw_val(u, regime, 0.0, 3.0)?; x.len()]),
                _ => {
                    if matches!(seed_weights, Weights::PoissonNeyman { .. }) {
                        Weights::PoissonNeyman {
                            floor: draw_val(u, regime, 0.1, 2.0)?,
                        }
                    } else {
                        Weights::Unweighted
                    }
                }
            },
            regime,
        );

        let mut prior: Prior = serde_json::from_str(
            r#"{"Gaussian":{"param":"l_slope","mean":2.0,"sigma":1.0}}"#,
        )
        .expect("seed Prior JSON");
        if let Prior::Gaussian {
            ref mut mean,
            ref mut sigma,
            ..
        } = prior
        {
            *mean = draw_val(u, regime, -2.0, 4.0)?;
            *sigma = draw_val(u, regime, 0.2, 3.0)?;
        }
        prior = roundtrip_config(prior, regime);

        let mut batch_cfg: BatchConfig = serde_json::from_str(
            r#"{"loss":"Linear","objective":"LeastSquares","priors":[],"scale_covar":null,"record_history":true}"#,
        )
        .expect("seed BatchConfig JSON");
        batch_cfg.loss = loss;
        batch_cfg.objective = objective.clone();
        batch_cfg.priors = vec![prior.clone()];
        batch_cfg = roundtrip_config(batch_cfg, regime);

        if let Ok(compiled) = model.compile(&params) {
            assert!(compiled.initial_phi().iter().all(|v| v.is_finite()));
            let _ = prior.validate(compiled.mapping());
            let batch_res = compiled.fit_batch(
                &TrustRegionLm::default().with_max_iter(2),
                &x,
                &[(&y[..], weights.clone())],
                &batch_cfg,
            );
            for r in batch_res.into_iter().flatten() {
                assert_fit_report_invariants(&r, &params, x.len());
            }
        }

        if let Ok(report) = model
            .fit(&params, &x, &y)
            .weights(weights.clone())
            .loss(loss)
            .objective(objective)
            .prior(prior)
            .solver(TrustRegionLm::default().with_max_iter(2))
            .run()
        {
            assert_fit_report_invariants(&report, &params, x.len());

            match u.int_in_range(0_u8..=3)? {
                0 => {
                    let mut prof: ProfileOptions = serde_json::from_str(
                        r#"{"weights":"Unweighted","loss":"Linear","objective":"LeastSquares","sigma_level":1.0,"confidence":null,"joint_params":1,"override_loss":false,"override_objective":false}"#,
                    )
                    .expect("seed ProfileOptions JSON");
                    prof.sigma_level = draw_val(u, regime, 0.5, 2.0)?;
                    if u.arbitrary::<bool>()? {
                        prof.confidence = Some(draw_val(u, regime, 0.5, 0.95)?);
                    }
                    if regime == Regime::Adversarial && u.arbitrary::<bool>()? {
                        prof.joint_params = if u.arbitrary::<bool>()? { 0 } else { usize::MAX };
                    }
                    prof = roundtrip_config(prof, regime);
                    if let Ok(ci) = report.profile_confidence_interval("l_slope", &x, &y, &prof) {
                        assert!(
                            ci.lower.is_finite()
                                && ci.best.is_finite()
                                && ci.upper.is_finite()
                                && ci.critical_delta.is_finite()
                        );
                    }
                }
                1 => {
                    let mut mcmc_cfg: McmcConfig = serde_json::from_str(
                        r#"{"n_walkers":6,"n_steps":3,"burn_in":1,"thin":1,"stretch_a":2.0,"init_scale":0.05,"seed":11,"marginalize_sigma":false}"#,
                    )
                    .expect("seed McmcConfig JSON");
                    mcmc_cfg.stretch_a = draw_val(u, regime, 1.2, 3.0)?;
                    mcmc_cfg.init_scale = draw_val(u, regime, 0.01, 0.2)?;
                    if regime == Regime::Adversarial {
                        mcmc_cfg.n_walkers = u.int_in_range(0_usize..=7)?;
                        mcmc_cfg.n_steps = u.int_in_range(0_usize..=4)?;
                        mcmc_cfg.burn_in = u.int_in_range(0_usize..=5)?;
                        mcmc_cfg.thin = u.int_in_range(0_usize..=2)?;
                    }
                    mcmc_cfg = roundtrip_config(mcmc_cfg, regime);
                    if let Ok(chain) =
                        EnsembleSampler::new(mcmc_cfg).sample_report(&report, &x, &y, &weights)
                    {
                        assert_mcmc_chain_invariants(&chain);
                    }
                }
                2 => {
                    const ADVERSARIAL_TREE_DEPTHS: [usize; 6] = [0, 1, 2, 3, 15, 16];
                    let mut nuts_cfg: NutsConfig = serde_json::from_str(
                        r#"{"n_chains":1,"n_warmup":1,"n_draws_per_chain":2,"thin":1,"target_accept":0.8,"max_tree_depth":2,"init_scale":0.05,"seed":7,"marginalize_sigma":false}"#,
                    )
                    .expect("seed NutsConfig JSON");
                    nuts_cfg.target_accept = draw_val(u, regime, 0.6, 0.9)?;
                    nuts_cfg.init_scale = draw_val(u, regime, 0.01, 0.2)?;
                    if regime == Regime::Adversarial {
                        nuts_cfg.n_chains = u.int_in_range(0_usize..=2)?;
                        nuts_cfg.n_draws_per_chain = u.int_in_range(0_usize..=2)?;
                        nuts_cfg.thin = u.int_in_range(0_usize..=2)?;
                        nuts_cfg.max_tree_depth = ADVERSARIAL_TREE_DEPTHS
                            [u.int_in_range(0..=ADVERSARIAL_TREE_DEPTHS.len() - 1)?];
                    }
                    nuts_cfg = roundtrip_config(nuts_cfg, regime);
                    if let Ok(chain) =
                        NutsSampler::new(nuts_cfg).sample_report(&report, &x, &y, &weights)
                    {
                        assert_mcmc_chain_invariants(&chain);
                    }
                }
                _ => {
                    let mut strat: CvStrategy =
                        serde_json::from_str(r#"{"KFold":{"k":2,"seed":5}}"#)
                            .expect("seed CvStrategy JSON");
                    if regime == Regime::Adversarial
                        && let CvStrategy::KFold { ref mut k, .. } = strat
                    {
                        *k = u.int_in_range(0_usize..=8)?;
                    }
                    strat = roundtrip_config_eq(strat, regime);
                    let cv_cfg = CvConfig {
                        strategy: strat,
                        ..CvConfig::default()
                    };
                    if let Ok(cv) = cross_validate(
                        &model,
                        &params,
                        &x,
                        &y,
                        &weights,
                        &TrustRegionLm::default().with_max_iter(2),
                        &cv_cfg,
                    ) {
                        if cv.n_failed_folds == 0 {
                            assert!(cv.mean_mse.is_finite() && cv.rmse.is_finite());
                        }
                        assert!(
                            !cv.fold_mse.is_empty()
                                && cv.fold_mse.iter().all(|v| v.is_finite() && *v >= 0.0)
                                && cv.mean_mse.is_finite()
                                && cv.std_mse.is_finite()
                                && cv.rmse.is_finite()
                                && cv.weighted_rmse.is_finite()
                                && cv.mean_deviance.is_finite()
                        );
                    }
                }
            }
        }

        // Also test deserialized + mutated AutoSmoothConfig on a tiny 4-basis BSpline
        if u.int_in_range(0_u8..=3)? == 0 {
            let mut auto_cfg: AutoSmoothConfig = serde_json::from_str(
                r#"{"criterion":"RemlFellnerSchall","min_lambda":1e-5,"max_lambda":1e5,"max_outer_iter":2,"tol_log_lambda":1e-2}"#,
            )
            .expect("seed AutoSmoothConfig JSON");
            auto_cfg.min_lambda = draw_val(u, regime, 1e-6, 1e-2)?;
            auto_cfg.max_lambda = draw_val(u, regime, 1.0, 1e5)?;
            auto_cfg.tol_log_lambda = draw_val(u, regime, 1e-3, 0.2)?;
            auto_cfg.max_outer_iter = if regime == Regime::Adversarial && u.arbitrary::<bool>()? {
                0
            } else {
                u.int_in_range(1_usize..=2)?
            };
            auto_cfg = roundtrip_config(auto_cfg, regime);
            if let Ok(sp) = BSpline::uniform("bs_", 0.0, 4.0, 4, 2) {
                let c_ids = sp.coeffs().to_vec();
                let sp_model = Model::leaf(sp);
                if let Ok(sp_params) = sp_model.make_params()
                    && let Ok(auto) = sp_model
                        .fit(&sp_params, &x, &y)
                        .prior(Prior::smoothness_l2(c_ids, 2, 1.0))
                        .solver(TrustRegionLm::default().with_max_iter(3))
                        .fit_auto_smooth(&auto_cfg)
                {
                    assert_fit_report_invariants(&auto.report, &sp_params, x.len());
                    assert!(
                        !auto.lambdas.is_empty()
                            && auto.lambdas.iter().all(|&lam| lam.is_finite() && lam > 0.0)
                            && !auto.criterion_value.is_nan(),
                        "invalid AutoSmoothReport lambdas/criterion: {:?}",
                        auto.lambdas
                    );
                }
            }
        }

        Ok(())
    }

    fn fuzz_ode_pde_gp_consumers(
        u: &mut Unstructured<'_>,
        regime: Regime,
    ) -> arbitrary::Result<()> {
        match u.int_in_range(0_u8..=3)? {
            0 => {
                let mut cfg: OdeConfig = serde_json::from_str(
                    r#"{"method":"Dopri5","rtol":1e-5,"atol":1e-7,"max_steps":24,"initial_step":0.05}"#,
                )
                .expect("seed OdeConfig JSON");
                cfg.method = if u.arbitrary::<bool>()? {
                    OdeMethod::Dopri5
                } else {
                    OdeMethod::StiffTrBdf2
                };
                cfg.rtol = draw_val(u, regime, 1e-7, 1e-3)?;
                cfg.atol = draw_val(u, regime, 1e-9, 1e-5)?;
                cfg.max_steps = u.int_in_range(0_usize..=32)?;
                cfg.initial_step = if u.arbitrary::<bool>()? {
                    Some(draw_val(u, regime, 1e-3, 0.2)?)
                } else {
                    None
                };
                cfg = roundtrip_config(cfg, regime);

                let comp = ode_component!(
                    prefix: "ode_",
                    name: "Decay",
                    states: 1,
                    t0: 0.0,
                    params: [ParamSpec::new("k", 0.5, ParamLinearity::Nonlinear).with_bounds(0.05, 5.0)],
                    init: |_p| [S::constant(1.0)],
                    rhs: |_t, y, p| [-p[0] * y[0]],
                )
                .with_config(cfg);

                let t_pts = [-0.2_f64, 0.0, 0.25, 0.6];
                let mut out = [0.0_f64; 4];
                <OdeComponent<1, _> as Component<f64>>::eval_into(&comp, &t_pts, &[0.6], &mut out);
                let model = comp.into_model();
                if let Ok(params) = model.make_params() {
                    let y_obs = [1.1_f64, 1.0, 0.88, 0.74];
                    if let Ok(rep) = model
                        .fit(&params, &t_pts, &y_obs)
                        .solver(TrustRegionLm::default().with_max_iter(2))
                        .run()
                    {
                        assert_fit_report_invariants(&rep, &params, t_pts.len());
                    }
                }
            }
            1 => {
                let mut cfg1: Pde1DConfig = serde_json::from_str(
                    r#"{"nx":7,"dt_max":0.05,"max_steps":16,"rannacher_steps":1}"#,
                )
                .expect("seed Pde1DConfig JSON");
                cfg1.dt_max = draw_val(u, regime, 0.01, 0.2)?;
                cfg1.max_steps = u.int_in_range(0_usize..=16)?;
                cfg1.nx = if regime == Regime::Adversarial {
                    match u.int_in_range(0_u8..=3)? {
                        0 => 0,
                        1 => 2,
                        2 => usize::MAX,
                        _ => u.int_in_range(3_usize..=9)?,
                    }
                } else {
                    u.int_in_range(4_usize..=9)?
                };
                cfg1.rannacher_steps = if regime == Regime::Adversarial && u.arbitrary::<bool>()? {
                    usize::MAX
                } else {
                    u.int_in_range(0_usize..=2)?
                };
                cfg1 = roundtrip_config(cfg1, regime);

                let pde1 = pde_1d_component!(
                    prefix: "p1d_",
                    name: "Heat1D",
                    x_domain: (0.0, 1.0),
                    t0: 0.0,
                    params: [ParamSpec::new("d", 0.1, ParamLinearity::Nonlinear).with_bounds(0.01, 1.0)],
                    init: |x, _p| S::constant((std::f64::consts::PI * x).sin()),
                    diffusivity: |p| p[0],
                    advection: |_p| S::constant(0.0),
                    boundaries: |_t, _p| (PdeBoundary::Dirichlet(S::constant(0.0)), PdeBoundary::Dirichlet(S::constant(0.0))),
                    reaction: |_x, _t, _u, _p| S::constant(0.0),
                )
                .with_config(cfg1);

                let _ = pde1.eval_grid(0.1, &[0.1]);
                let queries = [[0.25_f64, 0.0], [0.5, 0.05], [0.75, 0.1]];
                let y_obs = [0.7_f64, 0.95, 0.65];
                let model = pde1.into_model();
                if let Ok(params) = model.make_params()
                    && let Ok(rep) = model
                        .fit(&params, &queries, &y_obs)
                        .solver(TrustRegionLm::default().with_max_iter(2))
                        .run()
                {
                    assert_fit_report_invariants(&rep, &params, queries.len());
                }

                let mut cfg2: Pde2DConfig =
                    serde_json::from_str(r#"{"nx":4,"ny":4,"dt_max":0.05,"max_steps":8}"#)
                        .expect("seed Pde2DConfig JSON");
                cfg2.dt_max = draw_val(u, regime, 0.02, 0.2)?;
                cfg2.max_steps = u.int_in_range(0_usize..=8)?;
                if regime == Regime::Adversarial {
                    if u.arbitrary::<bool>()? {
                        cfg2.nx = 65_537;
                        cfg2.ny = 281_470_681_808_897;
                    } else {
                        cfg2.nx = u.int_in_range(0_usize..=5)?;
                        cfg2.ny = u.int_in_range(0_usize..=5)?;
                    }
                } else {
                    cfg2.nx = u.int_in_range(3_usize..=5)?;
                    cfg2.ny = u.int_in_range(3_usize..=5)?;
                }
                cfg2 = roundtrip_config(cfg2, regime);
                let pde2 = pde_2d_component!(
                    prefix: "p2d_",
                    name: "Heat2D",
                    domain: ((0.0, 1.0), (0.0, 1.0)),
                    t0: 0.0,
                    params: [ParamSpec::new("d", 0.1, ParamLinearity::Nonlinear)],
                    init: |x, y, _p| S::constant((std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin()),
                    diffusivity: |p| (p[0], p[0]),
                    advection: |_p| (S::constant(0.0), S::constant(0.0)),
                    x_boundaries: |_y, _t, _p| (PdeBoundary::Dirichlet(S::constant(0.0)), PdeBoundary::Dirichlet(S::constant(0.0))),
                    y_boundaries: |_x, _t, _p| (PdeBoundary::Dirichlet(S::constant(0.0)), PdeBoundary::Dirichlet(S::constant(0.0))),
                    reaction: |_x, _y, _t, _u, _p| S::constant(0.0),
                )
                .with_config(cfg2);
                let _ = pde2.eval_grid(0.05, &[0.1]);
                let mut out2 = [0.0_f64; 2];
                <rslmfit::Pde2DComponent<_> as Component<[f64; 3]>>::eval_into(
                    &pde2,
                    &[[0.5, 0.5, 0.05], [0.25, 0.75, -1.0]],
                    &[0.1],
                    &mut out2,
                );
            }
            2 => {
                let mut kernel: GpKernel<1> =
                    serde_json::from_str(r#"{"Rbf":{"variance":1.0,"length_scale":0.7}}"#)
                        .expect("seed GpKernel JSON");
                kernel = match u.int_in_range(0_u8..=4)? {
                    0 => GpKernel::Rbf {
                        variance: draw_val(u, regime, 0.1, 4.0)?,
                        length_scale: draw_val(u, regime, 0.2, 3.0)?,
                    },
                    1 => GpKernel::ArdMatern52 {
                        variance: draw_val(u, regime, 0.1, 4.0)?,
                        length_scales: if regime == Regime::Adversarial && u.arbitrary::<bool>()? {
                            vec![1.0, 2.0]
                        } else {
                            vec![draw_val(u, regime, 0.2, 3.0)?]
                        },
                    },
                    2 => GpKernel::RationalQuadratic {
                        variance: draw_val(u, regime, 0.1, 4.0)?,
                        length_scale: draw_val(u, regime, 0.2, 3.0)?,
                        alpha: draw_val(u, regime, 0.2, 4.0)?,
                    },
                    3 => GpKernel::Linear {
                        bias_variance: draw_val(u, regime, 0.1, 3.0)?,
                        slope_variance: draw_val(u, regime, 0.1, 3.0)?,
                        center: if regime == Regime::Adversarial && u.arbitrary::<bool>()? {
                            Vec::new()
                        } else {
                            vec![draw_val(u, regime, -1.0, 1.0)?]
                        },
                    },
                    _ => kernel,
                };
                kernel = roundtrip_config(kernel, regime);
                let _ = kernel.validate();

                let mut cfg: GpConfig<1> = serde_json::from_str(
                    r#"{"mean":"Zero","approximation":"Exact","noise_variance":0.02,"optimize_noise":true,"optimize_hyperparams":true,"max_iter":3,"n_restarts":0,"jitter":1e-9,"confidence_level":0.95}"#,
                )
                .expect("seed GpConfig JSON");
                cfg.mean = match u.int_in_range(0_u8..=2)? {
                    0 => GpMean::Zero,
                    1 => GpMean::Constant,
                    _ => GpMean::LinearTrend,
                };
                cfg.noise_variance = draw_val(u, regime, 1e-4, 0.5)?;
                cfg.jitter = draw_val(u, regime, 1e-10, 1e-4)?;
                cfg.confidence_level = draw_val(u, regime, 0.5, 0.99)?;
                cfg.optimize_hyperparams = u.arbitrary()?;
                cfg.optimize_noise = u.arbitrary()?;
                cfg.max_iter = u.int_in_range(0_usize..=3)?;
                cfg.n_restarts = u.int_in_range(0_usize..=1)?;
                if u.arbitrary::<bool>()? {
                    cfg.approximation = GpApproximation::Fitc {
                        n_inducing: if regime == Regime::Adversarial {
                            u.int_in_range(0_usize..=4)?
                        } else {
                            u.int_in_range(2_usize..=4)?
                        },
                    };
                }
                cfg = roundtrip_config(cfg, regime);

                let x_gp = [0.0_f64, 0.7, 1.4, 2.1, 2.8];
                let y_gp = [0.2_f64, 0.9, 1.1, 0.4, -0.3];
                if let Ok(fitted) = GaussianProcess::new(kernel)
                    .with_config(cfg)
                    .fit(&x_gp, &y_gp)
                {
                    assert!(
                        fitted.log_marginal_likelihood.is_finite()
                            && fitted.noise_variance.is_finite()
                            && fitted.noise_variance >= 0.0
                    );
                    let pred = fitted.predict(&[-0.5_f64, 1.0, 3.2]);
                    assert_eq!(pred.mean.len(), 3);
                    if regime == Regime::Smooth {
                        assert!(
                            pred.mean.iter().all(|v| v.is_finite())
                                && pred
                                    .latent_variance
                                    .iter()
                                    .all(|&v| v.is_finite() && v >= 0.0)
                                && pred.obs_variance.iter().all(|&v| v.is_finite() && v >= 0.0)
                                && pred.stderr.iter().all(|&v| v.is_finite() && v >= 0.0)
                                && pred.ci_lower.iter().all(|v| v.is_finite())
                                && pred.ci_upper.iter().all(|v| v.is_finite())
                        );
                    }
                    if let Ok(loo) = fitted.analytic_loo_cv() {
                        assert!(
                            loo.rmse.is_finite()
                                && loo.log_pseudo_likelihood.is_finite()
                                && loo.loo_mean.iter().all(|v| v.is_finite())
                                && loo
                                    .loo_variance
                                    .iter()
                                    .all(|&v| v.is_finite() && v >= 0.0)
                                && loo.loo_residuals.iter().all(|v| v.is_finite())
                        );
                    }
                }
            }
            _ => {
                let extrap: Extrapolation = roundtrip_config_eq(
                    serde_json::from_str(match u.int_in_range(0_u8..=2)? {
                        0 => r#""Clamp""#,
                        1 => r#""Zero""#,
                        _ => r#""Linear""#,
                    })
                    .expect("seed Extrapolation JSON"),
                    regime,
                );
                if let Ok(fc) =
                    FixedCurve::from_xy("fc_", &[0.0, 1.0, 2.0], &[1.0, 2.5, 1.5], extrap)
                {
                    let mut out = [0.0_f64; 4];
                    fc.eval_into(&[-0.5, 0.5, 2.5, f64::NAN], &[1.0], &mut out);
                }

                let order: GaussOrder = roundtrip_config_eq(
                    serde_json::from_str(match u.int_in_range(0_u8..=2)? {
                        0 => r#""Three""#,
                        1 => r#""Five""#,
                        _ => r#""Seven""#,
                    })
                    .expect("seed GaussOrder JSON"),
                    regime,
                );
                if let Ok(binned) = Model::leaf(Linear::new("l_")).integrate_bin_edges(order, true)
                    && let Ok(bins) = bin_intervals(&[0.0, 1.0, 2.0, 3.0])
                    && let Ok(params) = binned.make_params()
                    && let Ok(rep) = binned
                        .fit(&params, &bins, &[1.5, 3.5, 5.5])
                        .solver(TrustRegionLm::default().with_max_iter(2))
                        .run()
                {
                    assert_fit_report_invariants(&rep, &params, bins.len());
                }
            }
        }
        Ok(())
    }

    pub fn run(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
        if u.arbitrary::<bool>()? {
            run_branch1_raw_wire(u)
        } else {
            let regime = draw_regime(u)?;
            if u.arbitrary::<bool>()? {
                fuzz_fit_and_inference_consumers(u, regime)
            } else {
                fuzz_ode_pde_gp_consumers(u, regime)
            }
        }
    }
}

/// Fuzz harness entrypoint for Target 02 (`serde_wire_fuzz`).
///
/// Exercises raw JSON wire deserialization across all existing `Deserialize` types and
/// post-deserialization mutated-config consumers under `#[cfg(feature = "serde")]`.
#[cfg(feature = "serde")]
pub fn fuzz_serde_wire(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    imp::run(u)
}

/// Fuzz harness entrypoint for Target 02 (`serde_wire_fuzz`); consumes 0 bytes and
/// returns `Ok(())` when the `serde` Cargo feature is disabled.
#[cfg(not(feature = "serde"))]
#[allow(clippy::missing_const_for_fn)]
pub fn fuzz_serde_wire(_u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    Ok(())
}
