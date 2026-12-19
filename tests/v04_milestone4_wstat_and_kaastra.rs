//! Integration tests for v0.4.0 Milestone 4:
//! - Wachter–Cash joint source+background Poisson profile likelihood (`Objective::PoissonWStat`)
//! - Exact equivalence against explicit $(p + N)$-parameter joint Poisson Fisher information
//! - `PoissonFisher`, `Trf`, `LbfgsB`, `SparseLm`, `profile_confidence_interval`,
//!   `bootstrap` (`ParametricPoisson` & `Pairs`), `cross_validate`, and `diagnostics` with `PoissonWStat`
//! - Bonamente (2020) degrees-of-freedom reduction and zero-weight masked channel support in `KaastraGof`

#![allow(clippy::suboptimal_flops)]

use nalgebra::DMatrix;
use rslmfit::models::{Constant, Gaussian, Polynomial};
use rslmfit::solvers::{LbfgsB, PoissonFisher, SparseLm, Trf};
use rslmfit::{
    BootstrapConfig, BootstrapMethod, CvConfig, Model, Objective, ProfileOptions, Weights,
    cross_validate,
};

fn det_poisson(mean: f64, seed: &mut u64) -> f64 {
    if mean <= 0.0 {
        return 0.0;
    }
    let l = (-mean).exp();
    let mut k = 0_u64;
    let mut p = 1.0_f64;
    loop {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = ((((z ^ (z >> 31)) >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64);
        k += 1;
        p *= u;
        if p <= l {
            break;
        }
    }
    (k - 1) as f64
}

#[test]
fn wstat_matches_explicit_joint_poisson_mle_and_schur_fisher_covariance() {
    // 8-bin test covering all W-stat regimes:
    // - B_i > 0, y_i > alpha * B_i
    // - B_i > 0, y_i = 0 (negative naive net counts!)
    // - B_i = 0, y_i > 0 (interior b_hat > 0 despite B_i = 0)
    // - B_i = 0, y_i = 0 (boundary b_hat = 0)
    let x: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let y = vec![6.0, 0.0, 3.0, 0.0, 8.0, 1.0, 5.0, 2.0];
    let bg = vec![10.0, 4.0, 0.0, 0.0, 6.0, 5.0, 2.0, 0.0];
    let alpha = 0.25_f64; // background exposure is 4x longer than source exposure

    let c = Constant::new("s_");
    let model = Model::leaf(c.clone());
    let mut params = model.make_params().unwrap();
    params.set(c.c0(), 1.5).unwrap().min(0.0).unwrap();

    let rep = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonWStat {
            bg_counts: bg.clone(),
            exposure_ratio: alpha,
        })
        .run()
        .unwrap();
    assert!(rep.converged());
    let s_hat = rep.value(c.c0()).unwrap();
    assert!(s_hat > 0.0);

    // Explicitly optimize beta_i >= 0 per bin via golden-section / closed-form check
    // and build the full 9x9 joint expected Fisher matrix for (s, beta_0..beta_7)
    // at interior bins (where b_hat_i > 0) to verify the Schur-complement variance!
    let mut explicit_deviance = 0.0_f64;
    let mut active_betas = Vec::new();
    for i in 0..8 {
        let yi = y[i];
        let bi = bg[i];
        // Analytic stationary check by brute-force 1D Newton/grid refinement
        let nll = |b: f64| -> f64 {
            let mu_s = s_hat + alpha * b;
            let ps = if yi > 0.0 {
                mu_s - yi - yi * (mu_s / yi).ln()
            } else {
                mu_s
            };
            let pb = if bi > 0.0 {
                b - bi - bi * (b / bi).ln()
            } else {
                b
            };
            2.0 * (ps + pb)
        };
        let b_opt = if bi == 0.0 {
            if (1.0 + alpha) * s_hat >= alpha * yi {
                0.0
            } else {
                (alpha * yi - (1.0 + alpha) * s_hat) / (alpha * (1.0 + alpha))
            }
        } else {
            let c1 = (1.0 + alpha) * s_hat - alpha * (yi + bi);
            let disc = (c1 * c1 + 4.0 * alpha * (1.0 + alpha) * bi * s_hat).sqrt();
            (-c1 + disc) / (2.0 * alpha * (1.0 + alpha))
        };
        let d_opt = nll(b_opt);
        // Perturb b_opt in both valid directions to prove optimality
        if b_opt > 1e-7 {
            assert!(nll(b_opt + 1e-5) >= d_opt - 1e-13);
            assert!(nll(b_opt - 1e-5) >= d_opt - 1e-13);
            active_betas.push((i, b_opt));
        } else {
            assert!(nll(1e-6) >= d_opt - 1e-13);
        }
        explicit_deviance += d_opt;
    }

    assert!(
        (rep.chisq - explicit_deviance).abs() < 1e-11,
        "W-stat deviance {} != explicit profile deviance {}",
        rep.chisq,
        explicit_deviance
    );

    // Build full (1 + K) x (1 + K) joint expected Fisher Information Matrix over (s, active_betas)
    let k = active_betas.len();
    let mut f_joint = DMatrix::<f64>::zeros(1 + k, 1 + k);
    // Inactive (b_hat == 0) bins contribute 1 / s_hat directly to F_{ss}
    for i in 0..8 {
        if !active_betas.iter().any(|&(idx, _)| idx == i) {
            f_joint[(0, 0)] += 1.0 / s_hat;
        }
    }
    for (slot, &(_i, b_opt)) in active_betas.iter().enumerate() {
        let mu_s = s_hat + alpha * b_opt;
        f_joint[(0, 0)] += 1.0 / mu_s;
        f_joint[(0, 1 + slot)] = alpha / mu_s;
        f_joint[(1 + slot, 0)] = alpha / mu_s;
        f_joint[(1 + slot, 1 + slot)] = (alpha * alpha) / mu_s + 1.0 / b_opt;
    }
    let cov_joint = f_joint.try_inverse().unwrap();
    let expected_se = cov_joint[(0, 0)].sqrt();
    let got_se = rep.stderr(c.c0()).unwrap();
    assert!(
        (got_se - expected_se).abs() < 1e-10,
        "Schur-complement SE {got_se} != full joint Fisher inverse SE {expected_se}"
    );
}

#[test]
fn wstat_recovers_low_count_net_peak_across_solvers_and_workflows() {
    // Pure net-signal Gaussian peak (no parametric background!) on top of empirical
    // off-source Poisson background counts (exposure_ratio = 0.2).
    let n = 80;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let alpha = 0.2_f64;
    let true_amp = 12.0;
    let true_cen = 38.0;
    let true_sig = 4.5;

    let mut seed = 202_604_u64;
    let mut y = Vec::with_capacity(n);
    let mut bg = Vec::with_capacity(n);
    for &xi in &x {
        // Sloping off-source background rate in background exposure (2..6 counts/bin)
        let beta_true = 2.0 + 0.05 * xi;
        let s_true = true_amp * (-0.5 * ((xi - true_cen) / true_sig).powi(2)).exp();
        bg.push(det_poisson(beta_true, &mut seed));
        y.push(det_poisson(s_true + alpha * beta_true, &mut seed));
    }

    let g = Gaussian::new("g_");
    let model = Model::leaf(g.clone());
    let mut params = model.make_params().unwrap();
    params.set(g.amplitude(), 8.0).unwrap().min(0.0).unwrap();
    params
        .set(g.center(), 36.0)
        .unwrap()
        .bounds(10.0, 70.0)
        .unwrap();
    params
        .set(g.sigma(), 3.5)
        .unwrap()
        .bounds(0.5, 20.0)
        .unwrap();

    let obj = Objective::PoissonWStat {
        bg_counts: bg.clone(),
        exposure_ratio: alpha,
    };

    let rep_pf = model
        .fit(&params, &x, &y)
        .objective(obj.clone())
        .solver(PoissonFisher::default())
        .run()
        .unwrap();
    assert!(rep_pf.converged());
    assert!((rep_pf.value(g.center()).unwrap() - true_cen).abs() < 1.2);
    assert!((rep_pf.value(g.sigma()).unwrap() - true_sig).abs() < 1.2);
    assert!((rep_pf.value(g.amplitude()).unwrap() - true_amp).abs() < 3.5);
    assert!(format!("{rep_pf}").contains("Wachter W-stat"));

    // Verify Trf, LbfgsB, and SparseLm all converge to the exact same W-stat optimum!
    let rep_trf = model
        .fit(&params, &x, &y)
        .objective(obj.clone())
        .solver(Trf::default())
        .run()
        .unwrap();
    assert!(rep_trf.converged());
    assert!((rep_trf.chisq - rep_pf.chisq).abs() < 1e-6);

    let rep_lbfgsb = model
        .fit(&params, &x, &y)
        .objective(obj.clone())
        .solver(LbfgsB::default())
        .run()
        .unwrap();
    assert!(rep_lbfgsb.converged());
    assert!((rep_lbfgsb.chisq - rep_pf.chisq).abs() < 1e-5);

    let rep_sparse = model
        .fit(&params, &x, &y)
        .objective(obj.clone())
        .solver(SparseLm::default())
        .run()
        .unwrap();
    assert!(rep_sparse.converged());
    assert!((rep_sparse.chisq - rep_pf.chisq).abs() < 1e-6);

    // Profile likelihood interval inherits Objective::PoissonWStat automatically
    let prof = rep_pf
        .profile_confidence_interval(g.amplitude(), &x, &y, &ProfileOptions::default())
        .unwrap();
    let amp_hat = rep_pf.value(g.amplitude()).unwrap();
    assert!(prof.lower < amp_hat && amp_hat < prof.upper);

    // ParametricPoisson bootstrap resamples BOTH source and background Poisson spectra
    let boot = rep_pf
        .bootstrap(
            &x,
            &y,
            &Weights::Unweighted,
            &PoissonFisher::default(),
            &BootstrapConfig::default()
                .with_n_samples(24)
                .with_method(BootstrapMethod::ParametricPoisson)
                .with_seed(99),
        )
        .unwrap();
    assert!(boot.convergence_rate > 0.8);
    let amp_boot = &boot.summaries[g.amplitude().as_str()];
    assert!(amp_boot.std > 0.5 && amp_boot.std < 5.0);

    // Residual bootstrap is properly rejected on count-based PoissonWStat
    assert!(
        rep_pf
            .bootstrap(
                &x,
                &y,
                &Weights::Unweighted,
                &PoissonFisher::default(),
                &BootstrapConfig::default()
                    .with_n_samples(8)
                    .with_method(BootstrapMethod::Residual),
            )
            .is_err()
    );

    // Cross-validation subsets bg_counts per fold
    let cv = cross_validate(
        &model,
        &params,
        &x,
        &y,
        &Weights::Unweighted,
        &PoissonFisher::default(),
        &CvConfig::k_fold(4, 42).with_objective(obj),
    )
    .unwrap();
    assert!(cv.mean_deviance.is_finite() && cv.mean_deviance > 0.0);

    // Diagnostics compute finite profile-Fisher leverages and residuals
    let diag = rep_pf.diagnostics(&x, &y, &Weights::Unweighted).unwrap();
    let sum_h: f64 = diag.leverage.iter().sum();
    assert!(
        (sum_h - 3.0).abs() < 1e-6,
        "sum of profile-Fisher hat leverages should equal p = 3, got {sum_h}"
    );
}

#[test]
fn kaastra_gof_bonamente_dof_correction_and_masked_channels() {
    // 1. High-count regime (N = 40, mu = 120, degree-7 polynomial => p = 8 free parameters):
    // Classical Wilks theorem requires E[C_min] -> N - p = 32 and Var[C_min] -> 2*(N - p) = 64.
    // Unadjusted Kaastra (2017) gives raw_expected_c ~ 40 and raw_variance_c ~ 80.
    let n = 40;
    let x: Vec<f64> = (0..n).map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64)).collect();
    let mut seed = 8888_u64;
    let y: Vec<f64> = x.iter().map(|_| det_poisson(120.0, &mut seed)).collect();

    let poly = Polynomial::new("p_", 7);
    let model = Model::leaf(poly.clone());
    let mut params = model.make_params().unwrap();
    params.set(poly.coeff(0), 115.0).unwrap();

    let rep = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();
    assert!(rep.converged());

    let gof = rep.kaastra_gof(&x).unwrap();
    assert!((gof.effective_params - 8.0).abs() < 1e-12);
    assert!(
        (gof.raw_expected_c - 40.0).abs() < 0.2,
        "raw_expected_c should be ~40, got {}",
        gof.raw_expected_c
    );
    assert!(
        (gof.expected_c - 32.0).abs() < 0.2,
        "Bonamente-adjusted expected_c should be ~(N - p) = 32, got {}",
        gof.expected_c
    );
    assert!(
        (gof.variance_c - 64.0).abs() < 0.5,
        "Bonamente-adjusted variance_c should be ~2*(N - p) = 64, got {}",
        gof.variance_c
    );

    // 2. Ultra-low-count regime (N = 20, total counts = 1 across 20 bins => mu_hat = 0.05, M_tot = 1.0, p = 1):
    // Raw C_e ~ 20 * C_e(0.05) ~ 5.99, Bonamente subtracts C_e(1.0) ~ 0.896 (keeping expected_c > 0).
    // Even with 1 count across 50 bins (mu_hat = 0.02, raw_expected_c ~ 9.8, or 0.2 total rate),
    // expected_c and variance_c remain strictly positive.
    let x_low: Vec<f64> = (0..20).map(|i| i as f64).collect();
    let mut y_low = vec![0.0; 20];
    y_low[7] = 1.0;
    let c = Constant::new("c_");
    let c_model = Model::leaf(c.clone());
    let mut c_params = c_model.make_params().unwrap();
    c_params.set(c.c0(), 0.1).unwrap().min(1e-8).unwrap();
    let rep_low = c_model
        .fit(&c_params, &x_low, &y_low)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();
    let gof_low = rep_low.kaastra_gof(&x_low).unwrap();
    assert!(gof_low.expected_c > 0.0 && gof_low.expected_c < gof_low.raw_expected_c);
    assert!(gof_low.variance_c > 0.0 && gof_low.variance_c < gof_low.raw_variance_c);

    // 3. Masked-channel equivalence: masking 10 dead channels via Weights::Direct(0.0)
    // must match fitting the 30 active channels directly!
    let mut mask_w = vec![1.0_f64; n];
    for i in (0..n).step_by(4) {
        mask_w[i] = 0.0;
    }
    let weights = Weights::Direct(mask_w.clone());
    let rep_masked = c_model
        .fit(&c_params, &x, &y)
        .weights(weights.clone())
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();

    let gof_masked = rep_masked.kaastra_gof_weighted(&x, &weights).unwrap();
    // `kaastra_gof(&x)` automatically remembers `active_mask`, while explicit `Weights::Unweighted` detects the masked-bin count mismatch
    assert_eq!(rep_masked.kaastra_gof(&x).unwrap(), gof_masked);
    assert!(rep_masked.kaastra_gof_weighted(&x, &Weights::Unweighted).is_err());

    let x_sub: Vec<f64> = (0..n).filter(|&i| mask_w[i] > 0.0).map(|i| x[i]).collect();
    let y_sub: Vec<f64> = (0..n).filter(|&i| mask_w[i] > 0.0).map(|i| y[i]).collect();
    let rep_sub = c_model
        .fit(&c_params, &x_sub, &y_sub)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();
    let gof_sub = rep_sub.kaastra_gof(&x_sub).unwrap();

    assert!((gof_masked.c_stat - gof_sub.c_stat).abs() < 1e-10);
    assert!((gof_masked.expected_c - gof_sub.expected_c).abs() < 1e-10);
    assert!((gof_masked.variance_c - gof_sub.variance_c).abs() < 1e-10);
    assert!((gof_masked.z_score - gof_sub.z_score).abs() < 1e-10);
}
