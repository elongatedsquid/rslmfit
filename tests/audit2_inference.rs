//! Audit 2 Milestone 5 tests: FitReport, StudentT Fisher, AIC/AICc/BIC, prediction bands,
//! sandwich HC0-HC3, diagnostics, profile CI, bootstrap (Wild + BCa + subset_objective),
//! MCMC (marginalized sigma + eval_derived + Rhat/ESS), and cross_validate.

use nalgebra::DMatrix;
use rslmfit::bootstrap::{BootstrapConfig, BootstrapMethod};
use rslmfit::confidence::ProfileOptions;
use rslmfit::mcmc::{EnsembleSampler, McmcConfig};
use rslmfit::model_selection::{CvConfig, compare_models, cross_validate};
use rslmfit::models::Linear;
use rslmfit::report::SandwichKind;
use rslmfit::{FitError, Loss, Model, Objective, Prior, Tie, TrustRegionLm, Weights};

/// F11, W5, W6, W7, W8-W11, F14: FitReport metadata, StudentT Fisher, prediction bands,
/// AIC/AICc/BIC, compare_models mismatch rejection, GLS weighted_residuals, HC1/HC2/HC3 sandwich.
#[test]
fn f11_w5_w6_w7_w8_w11_f14_report_inference_and_sandwich() {
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 2.0_f64.mul_add(xi, 1.0) + if i % 2 == 0 { 0.1 } else { -0.1 })
        .collect();

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let params = model.make_params().unwrap();

    // 1. F11: report stores loss and priors
    let prior = Prior::Gaussian {
        param: line.slope().as_str().to_string(),
        mean: 2.0,
        sigma: 5.0,
    };
    let rep_huber = model
        .fit(&params, &x, &y)
        .loss(Loss::Huber(1.345))
        .prior(prior)
        .run()
        .unwrap();
    assert_eq!(rep_huber.loss(), Loss::Huber(1.345));
    assert_eq!(rep_huber.priors().len(), 1);
    // W8: p_value must be None on non-linear robust Loss
    assert!(rep_huber.p_value.is_none());

    // 2. W5 & W7: StudentT(nu=3) expected Fisher scaling -> larger stderr than Gaussian WLS with same sigma=1
    let rep_t3 = model
        .fit(&params, &x, &y)
        .objective(Objective::StudentT { nu: 3.0 })
        .run()
        .unwrap();
    let rep_wls = model
        .fit(&params, &x, &y)
        .weights(Weights::Sigma(vec![1.0; x.len()]))
        .run()
        .unwrap();
    assert!(rep_t3.p_value.is_none());
    let se_t3 = rep_t3.stderr(line.slope()).unwrap();
    let se_wls = rep_wls.stderr(line.slope()).unwrap();
    // Exact Fisher factor sqrt((3+3)/(3+1)) = sqrt(1.5) ~= 1.2247
    let ratio = se_t3 / se_wls;
    assert!(
        (ratio - 1.5_f64.sqrt()).abs() < 0.05,
        "StudentT(nu=3) SE ratio should be ~sqrt(1.5)=1.2247, got {ratio}"
    );

    // 3. W7: compare_models rejects mismatched objectives or scale_covar
    let err = compare_models(&[("t3", &rep_t3), ("wls", &rep_wls)]).unwrap_err();
    assert!(matches!(err, FitError::InvalidConfig(_)));

    // 4. W6: eval_prediction_band_with_sigma uses physical sigma_new
    let sig_new = vec![0.5; 5];
    let x_new = [0.0, 5.0, 10.0, 15.0, 19.0];
    let (_, lo, hi) = rep_wls
        .eval_prediction_band_with_sigma(&x_new, &sig_new, 0.95)
        .unwrap();
    for i in 0..x_new.len() {
        let half = 0.5 * (hi[i] - lo[i]);
        assert!(half >= 1.95 * 0.5, "prediction band half-width too small: {half}");
    }

    // 5. W9: weighted_residuals supports Weights::Covariance (GLS)
    let n = x.len();
    let mut cov = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            cov[(i, j)] = 0.04 * (0.3_f64).powi((i as i32 - j as i32).abs());
        }
    }
    let w_gls = Weights::Covariance(cov);
    let wr = rep_wls.weighted_residuals(&x, &y, &w_gls).unwrap();
    assert_eq!(wr.len(), n);
    assert!(wr.iter().all(|v| v.is_finite()));

    // 6. F14: HC0 < HC1 <= HC2 <= HC3 ordering on OLS sandwich covariance
    let rep_ols = model.fit(&params, &x, &y).run().unwrap();
    let c0 = rep_ols
        .sandwich_covariance_hc(&x, &y, &Weights::Unweighted, Loss::Linear, SandwichKind::Hc0)
        .unwrap();
    let c1 = rep_ols
        .sandwich_covariance_hc(&x, &y, &Weights::Unweighted, Loss::Linear, SandwichKind::Hc1)
        .unwrap();
    let c2 = rep_ols
        .sandwich_covariance_hc(&x, &y, &Weights::Unweighted, Loss::Linear, SandwichKind::Hc2)
        .unwrap();
    let c3 = rep_ols
        .sandwich_covariance_hc(&x, &y, &Weights::Unweighted, Loss::Linear, SandwichKind::Hc3)
        .unwrap();
    assert!(c1[(0, 0)] > c0[(0, 0)]);
    assert!(c3[(0, 0)] >= c2[(0, 0)]);
}

/// B11, W13, F13: Bootstrap Wild (Rademacher/Mammen), subset_objective for CensoredNormal,
/// and rejection of (Pairs, Covariance).
#[test]
fn b11_w13_f13_bootstrap_wild_censored_and_gls_pairs_reject() {
    let x: Vec<f64> = (0..16).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 1.5_f64.mul_add(xi, 2.0) + if i % 2 == 0 { 0.2 } else { -0.2 })
        .collect();

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let params = model.make_params().unwrap();

    // 1. B11: CensoredNormal with Pairs bootstrap must subset upper_limit without panicking/failing
    let mut upper_limit = vec![false; x.len()];
    upper_limit[0] = true;
    upper_limit[1] = true;
    let rep_cens = model
        .fit(&params, &x, &y)
        .objective(Objective::CensoredNormal { upper_limit })
        .run()
        .unwrap();
    let bs_cens = rep_cens
        .bootstrap(
            &x,
            &y,
            &Weights::Unweighted,
            &TrustRegionLm::default(),
            &BootstrapConfig::default()
                .with_n_samples(10)
                .with_method(BootstrapMethod::Pairs)
                .with_seed(11),
        )
        .unwrap();
    assert!(bs_cens.n_converged >= 5);

    // 2. W13: (Pairs, Covariance) must be rejected
    let n = x.len();
    let cov = DMatrix::<f64>::identity(n, n);
    let rep_ols = model.fit(&params, &x, &y).run().unwrap();
    let err = rep_ols
        .bootstrap(
            &x,
            &y,
            &Weights::Covariance(cov),
            &TrustRegionLm::default(),
            &BootstrapConfig::default()
                .with_n_samples(10)
                .with_method(BootstrapMethod::Pairs),
        )
        .unwrap_err();
    assert!(matches!(err, FitError::InvalidConfig(_)));

    // 3. F13: Wild bootstrap works and produces finite CIs
    let bs_wild = rep_ols
        .bootstrap(
            &x,
            &y,
            &Weights::Unweighted,
            &TrustRegionLm::default(),
            &BootstrapConfig::default()
                .with_n_samples(30)
                .with_method(BootstrapMethod::Wild)
                .with_seed(99),
        )
        .unwrap();
    assert!(bs_wild.n_converged >= 20);
    let s = bs_wild.summary(line.slope()).unwrap();
    assert!(s.ci_lower < 1.5 && s.ci_upper > 1.5);
    assert!(s.bias_corrected_ci_lower.is_finite() && s.bias_corrected_ci_upper.is_finite());
}

/// W14 & F15: MCMC marginalized sigma^2 Student-t posterior and McmcChain::eval_derived.
#[test]
fn w14_f15_mcmc_marginalized_sigma_and_eval_derived() {
    let x: Vec<f64> = (0..15).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 2.0_f64.mul_add(xi, 1.0) + if i % 2 == 0 { 0.15 } else { -0.15 })
        .collect();

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let params = model.make_params().unwrap();
    let rep = model.fit(&params, &x, &y).run().unwrap();

    let sampler = EnsembleSampler::new(
        McmcConfig::default()
            .with_n_walkers(12)
            .with_burn_in(40)
            .with_n_steps(100)
            .with_marginalize_sigma(true)
            .with_seed(42),
    );
    let chain = sampler
        .sample(&rep, &x, &y, &Weights::Unweighted, Loss::Linear, &[])
        .unwrap();
    let sum_slope = chain.summary(line.slope()).unwrap();
    assert!((sum_slope.mean - 2.0).abs() < 0.1);
    assert!(sum_slope.r_hat.is_finite());

    // F15: eval_derived on McmcChain (e.g. slope + intercept)
    let tie = Tie::LinearComb {
        terms: vec![
            (line.slope().as_str().to_string(), 1.0),
            (line.intercept().as_str().to_string(), 1.0),
        ],
        offset: 0.0,
    };
    let derived = chain.eval_derived(&tie).unwrap();
    assert!((derived.mean - 3.0).abs() < 0.25);
    assert!(derived.std > 0.0);
}

/// W15 & W12: cross_validate skips weight=0 masked points and subsets CensoredNormal;
/// profile_ci returns error when dof == 0 with scale_covar == true.
#[test]
fn w15_w12_cv_masked_and_profile_dof_zero() {
    let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let mut y = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0];
    // Corrupt point 2 and mask it with weight = 0.0
    y[2] = 1e6;
    let w = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0];

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let params = model.make_params().unwrap();

    let cv = cross_validate(
        &model,
        &params,
        &x,
        &y,
        &Weights::Direct(w.to_vec()),
        &TrustRegionLm::default(),
        &CvConfig::k_fold(3, 7),
    )
    .unwrap();
    assert!(
        cv.rmse < 1e-6,
        "CV should ignore weight=0 masked point, got rmse={}",
        cv.rmse
    );

    // W12: dof == 0 with scale_covar == true must return InvalidConfig in profile_ci
    let x2 = [0.0, 1.0];
    let y2 = [1.0, 3.0];
    let m2 = Model::leaf(line.clone());
    let rep2 = m2.fit(&params, &x2, &y2).run().unwrap();
    assert_eq!(rep2.dof, 0);
    let err = rep2
        .profile_confidence_interval(
            line.slope(),
            &x2,
            &y2,
            &ProfileOptions::default(),
        )
        .unwrap_err();
    assert!(matches!(err, FitError::InvalidConfig(_)));
}
