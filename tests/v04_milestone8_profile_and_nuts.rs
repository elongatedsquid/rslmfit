//! Integration tests for v0.4.0 Milestone 8:
//! - Venzon & Moolgavkar (1988) tangent profile continuation in `profile_confidence_interval`
//! - Chen & Jennrich (2002) `FitReport::profile_derived_interval` on linear combinations,
//!   nonlinear Michaelis–Menten catalytic ratios, and `PoissonCash` peak branching ratios
//! - Hoffman & Gelman (2014) / Betancourt (2017) `NutsSampler` dynamic Hamiltonian Monte Carlo
//!   with dense Cholesky metric preconditioning, dual-averaging step size adaptation,
//!   Jeffreys $\sigma^2$ marginalization, and `PoissonCash` + `Prior` posteriors

#![allow(clippy::suboptimal_flops)]

use rslmfit::models::{Constant, Exponential, Gaussian, Linear, MichaelisMenten};
use rslmfit::{
    Model, NutsConfig, NutsSampler, Objective, Prior, ProfileOptions, Tie, Weights, tie_expr,
};

fn det_normal(seed: &mut u64) -> f64 {
    let mut next_u = || {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64)
    };
    let u1 = next_u().clamp(1e-15, 1.0 - 1e-15);
    let u2 = next_u();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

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
fn venzon_moolgavkar_profile_and_profile_derived_interval_linear_banana_and_poisson() {
    // 1. Exact linear equivalence: on y = m*x + b, profile_derived_interval on g = 2*m + b
    // must match the exact Student-t_dof delta-method Wald interval!
    let line = Linear::new("l_");
    let l_mod = Model::leaf(line.clone());
    let x_lin: Vec<f64> = (0..15).map(|i| i as f64).collect();
    let mut seed = 1988_2002_u64;
    let y_lin: Vec<f64> = x_lin
        .iter()
        .map(|&xi| 2.5 * xi - 1.2 + 0.3 * det_normal(&mut seed))
        .collect();
    let l_params = l_mod.make_params().unwrap();
    let rep_lin = l_mod.fit(&l_params, &x_lin, &y_lin).run().unwrap();

    let lin_expr = Tie::LinearComb {
        terms: vec![
            (line.slope().as_str().to_owned(), 2.0),
            (line.intercept().as_str().to_owned(), 1.0),
        ],
        offset: 0.5,
    };
    let dv_lin = rep_lin.eval_derived(&lin_expr).unwrap();
    let prof_lin = rep_lin
        .profile_derived_interval(
            "2m+b+0.5",
            &lin_expr,
            &x_lin,
            &y_lin,
            &ProfileOptions::default().with_confidence(0.95),
        )
        .unwrap();
    // Critical t_{13, 0.975} = sqrt(F_{1, 13}(0.95))
    let half_t = prof_lin.critical_delta.sqrt()
        / rep_lin.reduced_chisq.unwrap().sqrt()
        * dv_lin.stderr;
    assert!((prof_lin.best - dv_lin.value).abs() < 1e-12);
    assert!(((prof_lin.upper - prof_lin.best) - half_t).abs() < 2e-3);
    assert!(((prof_lin.best - prof_lin.lower) - half_t).abs() < 2e-3);

    // 2. Curved banana-correlated Michaelis-Menten kinetics:
    // Profile Km directly AND profile nonlinear derived ratio g = Km / Vmax!
    let mm = MichaelisMenten::new("mm_");
    let mm_mod = Model::leaf(mm.clone());
    let s_grid = vec![0.2, 0.5, 1.0, 1.8, 3.0, 5.0, 8.0, 12.0];
    let y_mm: Vec<f64> = s_grid
        .iter()
        .map(|&s| (10.0 * s) / (4.5 + s) + 0.18 * det_normal(&mut seed))
        .collect();
    let mut mm_p = mm_mod.make_params().unwrap();
    mm_p.set(mm.v_max(), 8.0).unwrap().min(0.1).unwrap();
    mm_p.set(mm.k_m(), 3.0).unwrap().min(0.01).unwrap();

    let rep_mm = mm_mod.fit(&mm_p, &s_grid, &y_mm).run().unwrap();
    assert!(rep_mm.converged());

    let ci_km = rep_mm
        .profile_confidence_interval(
            mm.k_m(),
            &s_grid,
            &y_mm,
            &ProfileOptions::default().with_confidence(0.95),
        )
        .unwrap();
    assert!(ci_km.lower < ci_km.best && ci_km.best < ci_km.upper);
    // Positive right-skewness of Km profile interval in Michaelis-Menten kinetics
    assert!(
        (ci_km.upper - ci_km.best) > 1.05 * (ci_km.best - ci_km.lower),
        "expected asymmetric right-skewed Km profile interval: [{}, {}, {}]",
        ci_km.lower,
        ci_km.best,
        ci_km.upper
    );

    let ratio_tie = tie_expr!([mm.k_m(), mm.v_max()] => |km, vm| km / vm);
    let ci_ratio = rep_mm
        .profile_derived_interval(
            "km_over_vmax",
            &ratio_tie,
            &s_grid,
            &y_mm,
            &ProfileOptions::default().with_confidence(0.95),
        )
        .unwrap();
    assert!(ci_ratio.lower > 0.0 && ci_ratio.lower < ci_ratio.best && ci_ratio.best < ci_ratio.upper);

    // 3. PoissonCash doublet branching ratio g(A1, A2) = A1 / (A1 + A2) in (0, 1)
    let g1 = Gaussian::new("g1_");
    let g2 = Gaussian::new("g2_");
    let dbl_mod = g1.clone() + g2.clone();
    let x_p: Vec<f64> = (0..50).map(|i| i as f64).collect();
    let y_p: Vec<f64> = x_p
        .iter()
        .map(|&xi| {
            let m1 = 22.0 * (-0.5 * ((xi - 18.0) / 2.2).powi(2)).exp();
            let m2 = 9.0 * (-0.5 * ((xi - 28.0) / 2.2).powi(2)).exp();
            det_poisson(m1 + m2 + 0.2, &mut seed)
        })
        .collect();
    let mut dbl_p = dbl_mod.make_params().unwrap();
    dbl_p.set(g1.amplitude(), 18.0).unwrap().min(0.01).unwrap();
    dbl_p.set(g1.center(), 18.0).unwrap().vary(false);
    dbl_p.set(g1.sigma(), 2.2).unwrap().vary(false);
    dbl_p.set(g2.amplitude(), 10.0).unwrap().min(0.01).unwrap();
    dbl_p.set(g2.center(), 28.0).unwrap().vary(false);
    dbl_p.set(g2.sigma(), 2.2).unwrap().vary(false);

    let rep_dbl = dbl_mod
        .fit(&dbl_p, &x_p, &y_p)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();
    let br_tie = tie_expr!([g1.amplitude(), g2.amplitude()] => |a1, a2| a1 / (a1 + a2));
    let ci_br = rep_dbl
        .profile_derived_interval(
            "branching_ratio",
            &br_tie,
            &x_p,
            &y_p,
            &ProfileOptions::default().with_confidence(0.95),
        )
        .unwrap();
    assert!(ci_br.lower > 0.4 && ci_br.lower < ci_br.best);
    assert!(ci_br.best < ci_br.upper && ci_br.upper < 0.95);
}

#[test]
fn nuts_sampler_preconditions_extreme_correlation_and_samples_poisson_posteriors() {
    // 1. Extreme correlation benchmark: y = m*x + b on x in [1000.0 .. 1010.0],
    // where Corr(m, b) = -0.99998! Without dense Cholesky metric preconditioning, HMC/MCMC
    // mixes at crawl speed; with metric L from report.cov_phi, NUTS achieves R_hat ~ 1.00 and high ESS!
    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let n = 40;
    let x: Vec<f64> = (0..n)
        .map(|i| 1000.0 + 10.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let sigma_true = 0.5_f64;
    let mut seed = 2014_2017_u64;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 3.0 * (xi - 1005.0) + 12.0 + sigma_true * det_normal(&mut seed))
        .collect();
    let weights = Weights::Sigma(vec![sigma_true; n]);
    let params = model.make_params().unwrap();

    let rep = model
        .fit(&params, &x, &y)
        .weights(weights.clone())
        .run()
        .unwrap();
    assert!(rep.converged());
    // Confirm extreme negative correlation < -0.9999
    assert!(rep.correlation[(0, 1)] < -0.999);

    let nuts_cfg = NutsConfig::default()
        .with_n_chains(4)
        .with_n_warmup(200)
        .with_n_draws(350)
        .with_seed(4242);
    let (chain, diag) = NutsSampler::new(nuts_cfg)
        .sample_with_diagnostics(&rep, &x, &y, &weights, rep.loss(), rep.priors())
        .unwrap();

    assert_eq!(
        diag.n_divergences, 0,
        "expected 0 NUTS divergences on linear Gaussian model, got {}",
        diag.n_divergences
    );
    assert!(chain.acceptance_fraction > 0.60 && chain.acceptance_fraction < 0.98);

    let s_slope = chain.summary(line.slope()).unwrap();
    let s_inter = chain.summary(line.intercept()).unwrap();
    assert!(
        s_slope.r_hat < 1.04 && s_inter.r_hat < 1.04,
        "expected split-Rhat < 1.04 despite -0.99998 correlation, got ({}, {})",
        s_slope.r_hat,
        s_inter.r_hat
    );
    assert!(
        s_slope.ess > 350.0 && s_inter.ess > 350.0,
        "expected ESS > 350 out of 1400 draws, got ({}, {})",
        s_slope.ess,
        s_inter.ess
    );

    // Posterior mean and std must match exact analytical Gaussian posterior (= WLS MLE & stderr)!
    let mle_m = rep.value(line.slope()).unwrap();
    let se_m = rep.stderr(line.slope()).unwrap();
    let mle_b = rep.value(line.intercept()).unwrap();
    let se_b = rep.stderr(line.intercept()).unwrap();
    assert!((s_slope.mean - mle_m).abs() < 0.15 * se_m);
    assert!((s_slope.std - se_m).abs() / se_m < 0.12);
    assert!((s_inter.mean - mle_b).abs() < 0.15 * se_b);
    assert!((s_inter.std - se_b).abs() / se_b < 0.12);

    // 2. Nonlinear bounded PoissonCash exponential + background posterior with Gaussian prior!
    let exp_c = Exponential::new("e_");
    let bg_c = Constant::new("bg_");
    let p_model = exp_c.clone() + bg_c.clone();
    let t_grid: Vec<f64> = (0..45).map(|i| 0.2 * (i as f64)).collect();
    let y_pois: Vec<f64> = t_grid
        .iter()
        .map(|&t| det_poisson(40.0 * (-t / 2.5).exp() + 4.0, &mut seed))
        .collect();

    let mut p_init = p_model.make_params().unwrap();
    p_init.set(exp_c.amplitude(), 35.0).unwrap().min(0.1).unwrap();
    p_init
        .set(exp_c.decay(), 0.5)
        .unwrap()
        .bounds(0.05, 5.0)
        .unwrap();
    p_init.set(bg_c.c0(), 3.5).unwrap().min(0.05).unwrap();

    let rep_pois = p_model
        .fit(&p_init, &t_grid, &y_pois)
        .objective(Objective::PoissonCash)
        .prior(Prior::gaussian(bg_c.c0(), 4.0, 1.5))
        .run()
        .unwrap();
    assert!(rep_pois.converged());

    let (p_chain, p_diag) = NutsSampler::new(
        NutsConfig::default()
            .with_n_chains(4)
            .with_n_warmup(200)
            .with_n_draws(300)
            .with_seed(7788),
    )
    .sample_with_diagnostics(
        &rep_pois,
        &t_grid,
        &y_pois,
        &Weights::Unweighted,
        rep_pois.loss(),
        rep_pois.priors(),
    )
    .unwrap();

    assert_eq!(p_diag.n_divergences, 0);
    let s_k = p_chain.summary(exp_c.decay()).unwrap();
    assert!(s_k.r_hat < 1.05);
    assert!(s_k.q025 < 0.4 && 0.4 < s_k.q975);
    // Nonlinear derived half-life t_{1/2} = ln(2) / k via McmcChain::eval_derived
    let hl_tie = tie_expr!([exp_c.decay()] => |k| S::constant(std::f64::consts::LN_2) / k);
    let s_hl = p_chain.eval_derived(&hl_tie).unwrap();
    assert!(
        (s_hl.median - std::f64::consts::LN_2 / s_k.median).abs() < 1e-3
    );
}
