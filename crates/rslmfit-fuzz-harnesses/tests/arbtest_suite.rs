//! Deterministic smoke tests and `arbtest` property suites for `rslmfit` fuzz harnesses.

use arbitrary::Unstructured;
use rslmfit::models::Linear;
use rslmfit::{FitError, Model};
#[cfg(feature = "serde")]
use rslmfit::{ParamMapping, Parameter, Parameters};
use rslmfit::__fuzz_internals::{
    eval_priors_cost_and_grad_at_phi, is_jointly_linear, log_jacobian_det_and_grad,
};
use rslmfit_fuzz_harnesses::{
    arbtest_budget, fuzz_dag_tape_and_operators, fuzz_models_and_components,
    fuzz_params_ties_priors_constraints, fuzz_serde_wire, fuzz_special_and_autodiff,
};

#[test]
fn test_fuzz_internals_rejects_mismatched_lengths_and_oob_indices() {
    let lin = Linear::new("lin_");
    let model = Model::leaf(lin);
    let params = model.make_params().expect("make_params");
    let compiled = model.compile(&params).expect("compile");

    assert!(!is_jointly_linear(&compiled, &[usize::MAX]));
    assert!(matches!(
        log_jacobian_det_and_grad(compiled.mapping(), &[], &mut []),
        Err(FitError::LengthMismatch { .. })
    ));
    assert!(matches!(
        eval_priors_cost_and_grad_at_phi(&[], compiled.mapping(), &[], &mut [0.0; 99]),
        Err(FitError::LengthMismatch { .. })
    ));
}

#[test]
fn test_target01_empty_and_short_slices() {
    for slice in [&[][..], &[0_u8][..], &[0xFF_u8; 3][..]] {
        let mut u = Unstructured::new(slice);
        let _ = fuzz_special_and_autodiff(&mut u);
    }
}

#[test]
fn test_target01_snan_pow_zero_regression() {
    // Promoted from cargo-fuzz crash artifact: Binary(Pow, Const(sNaN), asin^4(Var)) at x = 0.0
    const CRASH_INPUT: &[u8] = &[
        33, 0, 0, 8, 42, 0, 79, 79, 8, 255, 1, 65, 8, 132, 132, 132, 132, 132, 132, 132, 132, 132,
        132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132, 132,
        132, 132, 132, 132, 132, 132, 132, 132, 132, 42, 4, 4, 93, 93, 93, 93, 93, 93, 93, 93, 93,
        93, 93, 93, 93, 0,
    ];
    let mut u = Unstructured::new(CRASH_INPUT);
    let _ = fuzz_special_and_autodiff(&mut u);
}

#[test]
fn test_target01_smooth_nested_powf_fd_cancellation_regression() {
    // Promoted from cargo-fuzz sweep: nested Powf in Clamp produced |f(x)| ~ 4.86e6 vs |f'(x)| ~ 3.88
    const CRASH_INPUT: &[u8] = &[
        255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 31, 255, 255, 41, 255, 255, 255, 255,
        0, 255, 255, 255, 255, 255, 255, 255, 238, 0, 44, 44, 255, 255, 255, 229, 229, 229, 229,
        229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229,
        229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 225,
        229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 229,
        229, 229, 229, 229, 229, 229, 229, 229, 229, 229, 1, 0, 0, 0, 225, 225, 225, 225, 225, 225,
        225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225,
        255, 0, 0, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225,
        0, 0, 2, 2, 2, 2, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225,
        225, 225, 2, 255, 0, 31, 255, 255, 41, 255, 255, 255, 255, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        10, 0, 0, 44, 29, 189, 189, 189, 29, 29, 29, 0, 29, 63, 63, 63, 63, 63, 2, 2, 2, 2, 225,
        225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225, 225,
        225, 225, 225, 225, 157, 0, 0, 0, 229, 229, 10, 229, 229, 229, 229, 229, 229, 52, 145,
    ];
    let mut u = Unstructured::new(CRASH_INPUT);
    let _ = fuzz_special_and_autodiff(&mut u);
}

#[test]
fn test_target01_smooth_nested_mul_sharp_corner_regression() {
    // Promoted from cargo-fuzz: unmoderated MulAssign^16 * asinh(x - 2.5) created a 1e-9 corner in smooth_pos
    const CRASH_INPUT: &[u8] = &[
        254, 222, 93, 255, 56, 105, 56, 56, 56, 56, 56, 56, 157, 157, 157, 157, 65, 1, 0, 0, 0, 0,
        0, 0, 27, 157, 101, 157, 157, 192, 157, 157, 157, 48, 48, 13, 13, 255, 255, 255, 255, 255,
        255, 255, 42, 4, 8, 32, 0, 43, 165, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 96, 49, 49,
        49, 195, 195, 195, 195, 195, 195, 195, 195, 136, 136, 136, 136, 136, 136, 136, 136, 136,
        136, 136, 136, 136, 136, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136,
        136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 136, 255, 255,
        255, 255, 255, 255, 255, 255, 56, 56, 56, 56,
    ];
    let mut u = Unstructured::new(CRASH_INPUT);
    let _ = fuzz_special_and_autodiff(&mut u);
}

#[test]
#[cfg(feature = "serde")]
fn test_deserialized_adversarial_parameter_invariants() {
    let lin = Linear::new("l_");
    let model = Model::leaf(lin);
    let base_params = model.make_params().expect("make_params");
    let req_names = base_params.names();

    let assert_rejected = |params: &Parameters, label: &str| {
        match ParamMapping::compile(&req_names, params) {
            Err(
                FitError::InvalidBounds { .. }
                | FitError::NonFiniteInput(_)
                | FitError::CyclicTie(_)
                | FitError::UnknownParameter(_),
            ) => {}
            Err(other) => panic!("{label}: unexpected FitError variant: {other:?}"),
            Ok(mapping) => {
                assert!(
                    mapping.initial_phi().iter().all(|v| v.is_finite()),
                    "{label}: initial_phi contained non-finite entry: {:?}",
                    mapping.initial_phi()
                );
                panic!("{label}: expected Err(FitError::*), got Ok({mapping:?})");
            }
        }
        assert!(
            model.compile(params).is_err(),
            "{label}: Model::compile should reject invalid deserialized parameters"
        );
    };

    // 1. min > max (both vary = true and vary = false, and when paired with a valid tie)
    for json in [
        r#"{"name":"l_slope","value":1.0,"min":5.0,"max":2.0,"vary":true,"tie":null}"#,
        r#"{"name":"l_slope","value":3.0,"min":5.0,"max":2.0,"vary":false,"tie":null}"#,
        r#"{"name":"l_slope","value":1.0,"min":5.0,"max":2.0,"vary":false,"tie":{"Alias":"l_intercept"}}"#,
    ] {
        let p: Parameter = serde_json::from_str(json).expect("deserialize min > max");
        let mut params = base_params.clone();
        params.upsert(p);
        assert_rejected(&params, json);
    }

    // 2. min = -1e308 & max = 1e308 (!(max - min).is_finite()) for vary = true and vary = false
    for json in [
        r#"{"name":"l_slope","value":0.0,"min":-1e308,"max":1e308,"vary":true,"tie":null}"#,
        r#"{"name":"l_slope","value":0.0,"min":-1e308,"max":1e308,"vary":false,"tie":null}"#,
    ] {
        let p: Parameter = serde_json::from_str(json).expect("deserialize overflow span");
        let mut params = base_params.clone();
        params.upsert(p);
        assert_rejected(&params, json);
    }

    // 3. One-sided lower bound where value - min overflows to +inf
    let p_one_sided: Parameter = serde_json::from_str(
        r#"{"name":"l_slope","value":1e308,"min":-1e308,"max":null,"vary":true,"tie":null}"#,
    )
    .expect("deserialize one-sided overflow");
    let mut params_os = base_params.clone();
    params_os.upsert(p_one_sided);
    assert_rejected(&params_os, "one-sided latent overflow");

    // 4. value: NaN via struct mutation post-deserialize
    let mut p_nan: Parameter = serde_json::from_str(
        r#"{"name":"l_slope","value":1.0,"min":null,"max":null,"vary":true,"tie":null}"#,
    )
    .expect("deserialize base parameter");
    p_nan.value = f64::NAN;
    let mut params_nan = base_params.clone();
    params_nan.upsert(p_nan);
    assert_rejected(&params_nan, "post-deserialize NaN value");

    // 5. vary: true paired with a cyclic Tie::Alias (self-cycle and 2-node cycle)
    let p_self_cycle: Parameter = serde_json::from_str(
        r#"{"name":"l_slope","value":1.0,"min":null,"max":null,"vary":true,"tie":{"Alias":"l_slope"}}"#,
    )
    .expect("deserialize self-cycle");
    let mut params_sc = base_params.clone();
    params_sc.upsert(p_self_cycle);
    assert_rejected(&params_sc, "vary:true self-cycle Tie::Alias");

    let p_cyc_a: Parameter = serde_json::from_str(
        r#"{"name":"l_slope","value":1.0,"min":null,"max":null,"vary":true,"tie":{"Alias":"l_intercept"}}"#,
    )
    .expect("deserialize 2-cycle a");
    let p_cyc_b: Parameter = serde_json::from_str(
        r#"{"name":"l_intercept","value":0.0,"min":null,"max":null,"vary":true,"tie":{"Alias":"l_slope"}}"#,
    )
    .expect("deserialize 2-cycle b");
    let mut params_2c = base_params.clone();
    params_2c.upsert(p_cyc_a);
    params_2c.upsert(p_cyc_b);
    assert_rejected(&params_2c, "vary:true 2-cycle Tie::Alias");

    // Valid deserialized parameter produces finite initial_phi with zero NaNs
    let p_ok: Parameter = serde_json::from_str(
        r#"{"name":"l_slope","value":2.5,"min":-10.0,"max":10.0,"vary":true,"tie":null}"#,
    )
    .expect("deserialize valid parameter");
    let mut params_ok = base_params;
    params_ok.upsert(p_ok);
    let mapping_ok = ParamMapping::compile(&req_names, &params_ok).expect("valid compile");
    assert!(
        mapping_ok.initial_phi().iter().all(|v| v.is_finite()),
        "valid mapping must have finite initial_phi"
    );
}

#[test]
fn test_serde_target_compiles_and_runs_under_current_features() {
    let _ = fuzz_serde_wire(&mut Unstructured::new(b"{\"name\":\"p\",\"value\":1.0}"));
    for slice in [&[][..], &[0_u8][..], &[0xFF_u8; 3][..]] {
        let _ = fuzz_serde_wire(&mut Unstructured::new(slice));
        let _ = fuzz_params_ties_priors_constraints(&mut Unstructured::new(slice));
    }
}

#[test]
#[cfg(feature = "serde")]
fn test_serde_wire_svd_overflow_column_norm_regression() {
    // Promoted from cargo-fuzz: extreme weights caused jw_mat column norm overflow -> NaN -> nalgebra SVD panic
    const CRASH_INPUT: &[u8] = &[
        40, 1, 205, 237, 205, 44, 50, 50, 50, 205, 205, 205, 205, 205, 205, 205, 205, 205, 205,
        205, 205, 205, 47, 205, 205, 205, 205, 0, 0, 0, 0, 0, 0, 205, 205, 205, 205, 205, 205, 0,
        155, 36, 120, 10, 67, 165, 67, 28, 219,
    ];
    let mut u = Unstructured::new(CRASH_INPUT);
    let _ = fuzz_serde_wire(&mut u);
}

#[test]
#[cfg(feature = "serde")]
fn test_serde_wire_extreme_mcmc_chain_and_adversarial_gp_extrapolation() {
    for samples_json in [
        r#"[[-1e308],[1e308]]"#,
        r#"[[1e308],[1e308]]"#,
        r#"[[1e200],[1.1]]"#,
    ] {
        let json = format!(
            r#"{{"param_names":["l_slope"],"samples":{samples_json},"log_prob":[-1.0,-1.2],"acceptance_fraction":0.4,"n_walkers":2,"n_steps":4,"burn_in":1,"thin":1,"summaries":{{}},"stopped_early":false}}"#
        );
        // Header bytes: branch1 (true=1), tag=39 (McmcChain), raw-bytes arm (true=1), length byte.
        // Note Unstructured consumes from the end for arbitrary::<bool>() / int_in_range, so probe
        // via direct deserialization + harness invariants AND via Unstructured buffers.
        let chain: rslmfit::McmcChain =
            serde_json::from_str(&json).expect("valid extreme McmcChain JSON");
        if let Ok(q) = chain.quantile("l_slope", 0.5) {
            assert!(q.is_finite(), "non-finite quantile: {q}");
        }
        if let Ok(s) = chain.eval_derived(&rslmfit::Tie::alias("l_slope")) {
            assert!(
                s.median.is_finite()
                    && s.mean.is_finite()
                    && s.std.is_finite()
                    && s.ess.is_finite()
            );
        }
        let mut buf = json.into_bytes();
        buf.extend_from_slice(&[39, 1, 1]);
        let _ = fuzz_serde_wire(&mut Unstructured::new(&buf));
    }

    // Adversarial unoptimized GpKernel::Linear that fits on [0.0..2.8] without overflowing K_y
    // while overflowing variance at extrapolated x = 3.2.
    let gp = rslmfit::GaussianProcess::<1>::new(rslmfit::GpKernel::Linear {
        bias_variance: 1.0,
        slope_variance: 2e307,
        center: vec![0.0],
    })
    .with_optimize_hyperparams(false)
    .with_noise(1e307, false)
    .fit(&[0.0, 0.7, 1.4, 2.1, 2.8], &[0.2, 0.9, 1.1, 0.4, -0.3])
    .expect("GpKernel::Linear at 2e307 fits within f64::MAX on [0, 2.8]");
    let pred = gp.predict(&[-0.5, 1.0, 3.2]);
    assert_eq!(pred.mean.len(), 3);
    if let Ok(loo) = gp.analytic_loo_cv() {
        assert!(loo.rmse.is_finite() && loo.log_pseudo_likelihood.is_finite());
    }
}

#[test]
#[cfg(feature = "serde")]
fn test_serde_wire_roundtrip_extremes_and_fast_adversarial_branch2() {
    // 1. Extreme finite float round-trip (`f64::MAX`, `f64::MIN`, `f64::MIN_POSITIVE`, subnormal `5e-324`, `-0.0`)
    for val_lit in [
        "1.7976931348623157e308",
        "-1.7976931348623157e308",
        "2.2250738585072014e-308",
        "5e-324",
        "-0.0",
    ] {
        let json = format!(
            r#"{{"name":"l_slope","value":{val_lit},"min":null,"max":null,"vary":true,"tie":null}}"#
        );
        let mut buf = json.into_bytes();
        // `Unstructured` reads control flags from the tail:
        // branch1 = true (1), raw-bytes arm = true (1), tag = 3 (Parameter).
        buf.extend_from_slice(&[3, 1, 1]);
        let _ = fuzz_serde_wire(&mut Unstructured::new(&buf));
    }

    // 2. Sweep Branch 2 across deterministic buffers covering Adversarial & Smooth regimes
    // (including NUTS adversarial max_tree_depth bounds) and verify bounded latency.
    let start = std::time::Instant::now();
    for seed_byte in 0_u8..64 {
        let mut buf = [seed_byte; 128];
        // Force Branch 2 (`run` first bool = false -> last byte = 0)
        buf[127] = 0;
        buf[126] = seed_byte % 10; // regime bucket (0..4 Adversarial, 4..10 Smooth)
        buf[125] = seed_byte & 1; // fit_and_inference vs ode_pde_gp
        let _ = fuzz_serde_wire(&mut Unstructured::new(&buf));
    }
    assert!(
        start.elapsed().as_millis() < 2_000,
        "64 Branch 2 iterations took unexpectedly long: {:?}",
        start.elapsed()
    );
}

#[test]
fn test_target03_deep_smooth_multihop_extremal_slices() {
    // High-byte slices drive Regime::Smooth (`>= 40`), `n_params = 10`, and max-gain multi-hop ties.
    for fill in [0xFF_u8, 0xFE_u8, 0xFD_u8, 0xFC_u8, 0xC0_u8, 0x80_u8] {
        let buf = [fill; 512];
        let _ = fuzz_params_ties_priors_constraints(&mut Unstructured::new(&buf));
    }
}

#[test]
fn arbtest_t01_special_and_autodiff() {
    arbtest::arbtest(fuzz_special_and_autodiff).budget(arbtest_budget());
}

#[test]
fn arbtest_t02_serde_wire() {
    arbtest::arbtest(fuzz_serde_wire).budget(arbtest_budget());
}

#[test]
fn test_target04_empty_and_short_slices() {
    for slice in [&[][..], &[0_u8][..], &[0xFF_u8; 2][..], &[0xFF_u8; 3][..]] {
        let mut u = Unstructured::new(slice);
        let _ = fuzz_models_and_components(&mut u);
    }
}

#[test]
fn test_target04_damped_sine_jet2_4pt_fd_regression() {
    // Promoted from cargo-fuzz: DampedSine at negative x with large |f''''| exceeded 2-pt O(h^2) FD
    const CRASH_INPUT: &[u8] = &[
        255, 239, 13, 127, 254, 13, 127, 254, 207, 116, 101, 109, 112, 101, 101, 48, 103, 97, 207,
        116, 31, 101, 109, 112, 101, 101, 48, 103, 97, 101,
    ];
    let mut u = Unstructured::new(CRASH_INPUT);
    let _ = fuzz_models_and_components(&mut u);
}

#[test]
fn test_target05_empty_and_short_slices() {
    for slice in [&[][..], &[0_u8][..], &[0xFF_u8; 2][..], &[0xFF_u8; 3][..]] {
        let mut u = Unstructured::new(slice);
        let _ = fuzz_dag_tape_and_operators(&mut u);
    }
}

#[test]
fn arbtest_t03_params_ties_priors_constraints() {
    arbtest::arbtest(fuzz_params_ties_priors_constraints).budget(arbtest_budget());
}

#[test]
fn arbtest_t04_models_and_components() {
    arbtest::arbtest(fuzz_models_and_components).budget(arbtest_budget());
}

#[test]
fn arbtest_t05_dag_tape_operators() {
    arbtest::arbtest(fuzz_dag_tape_and_operators).budget(arbtest_budget());
}
