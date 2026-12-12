//! Phase 2 tests:
//! - Generalized Least Squares (`Weights::Covariance`) exact analytical match
//! - Bayesian MAP priors (`Prior::gaussian`, `Prior::smoothness_l2`) exact conjugate match
//! - Extended likelihoods (`StudentT`, `NegativeBinomial`, `Binomial`, `PoissonGaussianBg`, `CensoredNormal`)
//! - `MultiOutputModel` and `ComplexModel` coupled channel fitting

use nalgebra::{DMatrix, DVector};
use rslmfit::models::{Constant, Exponential, Linear, LogisticStep};
use rslmfit::{
    ComplexModel, Lbfgs, Model, Objective, ParamLinearity, ParamSpec, Prior, Tie, TrustRegionLm,
    Weights, dual_component,
};

#[test]
fn gls_covariance_matches_exact_analytical_estimator_and_covariance() {
    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let params = model.make_params().unwrap();

    let n = 12_usize;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 2.0f64.mul_add(xi, 3.0) + if i % 3 == 0 { 0.4 } else { -0.2 })
        .collect();

    // AR(1) correlated covariance matrix: Sigma_{ij} = sigma^2 * rho^|i-j|
    let rho = 0.7_f64;
    let sigma2 = 0.25_f64;
    let cov = DMatrix::from_fn(n, n, |i, j| sigma2 * rho.powi((i as i32 - j as i32).abs()));

    // Exact analytical GLS: beta = (X^T Sigma^-1 X)^-1 X^T Sigma^-1 y
    let x_mat = DMatrix::from_fn(n, 2, |i, c| if c == 0 { x[i] } else { 1.0 });
    let y_vec = DVector::from_column_slice(&y);
    let cov_inv = cov.clone().try_inverse().unwrap();
    let xtx_inv = (x_mat.transpose() * &cov_inv * &x_mat).try_inverse().unwrap();
    let beta_exact = &xtx_inv * (x_mat.transpose() * &cov_inv * &y_vec);

    let rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Covariance(cov))
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(line.slope()).unwrap() - beta_exact[0]).abs() < 1e-10);
    assert!((rep.value(line.intercept()).unwrap() - beta_exact[1]).abs() < 1e-10);
    assert!((rep.stderr(line.slope()).unwrap() - xtx_inv[(0, 0)].sqrt()).abs() < 1e-10);
    assert!((rep.stderr(line.intercept()).unwrap() - xtx_inv[(1, 1)].sqrt()).abs() < 1e-10);
}

#[test]
fn gaussian_prior_matches_exact_conjugate_normal_posterior() {
    let c = Constant::new("c_");
    let model = Model::from(c.clone());
    let params = model.make_params().unwrap();

    // Data: 4 observations with sigma = 2.0 -> data precision = 4 / 4 = 1.0, sample mean = 10.0
    let x = [0.0, 1.0, 2.0, 3.0];
    let y = [8.0, 12.0, 9.0, 11.0];
    let sigma_y = vec![2.0; 4];

    // Prior: N(mean = 4.0, sigma = 1.0) -> prior precision = 1.0
    // Exact conjugate posterior: precision = 2.0 (stderr = 1/sqrt(2)), mean = (1*10 + 1*4)/2 = 7.0
    let rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Sigma(sigma_y))
        .prior(Prior::gaussian(c.c0(), 4.0, 1.0))
        .run()
        .unwrap();
    assert!(rep.converged());
    let got_val = rep.value(c.c0()).unwrap();
    let got_se = rep.stderr(c.c0()).unwrap();
    assert!((got_val - 7.0).abs() < 1e-8, "got_val={got_val}, got_se={got_se}, rep={rep}");
    assert!((got_se - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-10, "got_se={got_se}");
}

#[test]
fn extended_likelihood_objectives_recover_true_parameters() {
    // 1. StudentT(nu = 3) resists massive outlier
    let line = Linear::new("l_");
    let m_lin = Model::from(line.clone());
    let p_lin = m_lin.make_params().unwrap();
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let mut y: Vec<f64> = x.iter().map(|&xi| 1.5f64.mul_add(xi, 2.0)).collect();
    y[10] += 80.0;
    let rep_t = m_lin
        .fit(&p_lin, &x, &y)
        .weights(Weights::Sigma(vec![0.5; x.len()]))
        .objective(Objective::StudentT { nu: 3.0 })
        .run()
        .unwrap();
    assert!(rep_t.converged());
    assert!((rep_t.value(line.slope()).unwrap() - 1.5).abs() < 0.05);
    assert!((rep_t.value(line.intercept()).unwrap() - 2.0).abs() < 0.25);

    // 2. NegativeBinomial(alpha = 0.2) recovers exact exponential curve with wider SE than Poisson
    let exp_c = Exponential::new("e_");
    let m_exp = Model::from(exp_c.clone());
    let mut p_exp = m_exp.make_params().unwrap();
    p_exp.set(exp_c.amplitude(), 80.0).unwrap().min(0.1).unwrap();
    p_exp.set(exp_c.decay(), 0.2).unwrap().min(0.0).unwrap();
    let xe: Vec<f64> = (0..15).map(|i| 0.5 * f64::from(i)).collect();
    let ye: Vec<f64> = xe.iter().map(|&xi| 100.0 * (-0.3 * xi).exp()).collect();

    let rep_nb = m_exp
        .fit(&p_exp, &xe, &ye)
        .objective(Objective::NegativeBinomial { alpha: 0.2 })
        .run()
        .unwrap();
    let rep_pois = m_exp
        .fit(&p_exp, &xe, &ye)
        .objective(Objective::PoissonCash)
        .run()
        .unwrap();
    assert!(rep_nb.converged());
    assert!((rep_nb.value(exp_c.amplitude()).unwrap() - 100.0).abs() < 1e-5);
    assert!((rep_nb.value(exp_c.decay()).unwrap() - 0.3).abs() < 1e-5);
    // Overdispersion must inflate parameter standard errors compared to pure Poisson
    assert!(rep_nb.stderr(exp_c.amplitude()).unwrap() > rep_pois.stderr(exp_c.amplitude()).unwrap());

    // 3. Binomial likelihood on logistic probability curve
    let logi = LogisticStep::new("s_");
    let m_logi = Model::from(logi.clone());
    let mut p_logi = m_logi.make_params().unwrap();
    p_logi.fix(logi.step(), 1.0).unwrap();
    p_logi.set(logi.center(), 4.0).unwrap();
    p_logi.set(logi.width(), 1.5).unwrap().min(0.1).unwrap();
    let xb: Vec<f64> = (0..15).map(|i| 0.5 * f64::from(i)).collect();
    let yb: Vec<f64> = xb
        .iter()
        .map(|&xi| 1.0 / (1.0 + ((xi - 3.5) / 1.0).exp()))
        .collect();
    let rep_bin = m_logi
        .fit(&p_logi, &xb, &yb)
        .weights(Weights::Direct(vec![50.0; xb.len()]))
        .objective(Objective::Binomial)
        .run()
        .unwrap();
    assert!(rep_bin.converged());
    assert!((rep_bin.value(logi.center()).unwrap() - 3.5).abs() < 1e-5);
    assert!((rep_bin.value(logi.width()).unwrap() - 1.0).abs() < 1e-5);

    // 4. PoissonGaussianBg (PG-stat) recovers signal on top of Gaussian-uncertain background
    let bg = vec![5.0; xe.len()];
    let bg_sigma = vec![0.5; xe.len()];
    let y_pg: Vec<f64> = xe.iter().map(|&xi| 50.0f64.mul_add((-0.25 * xi).exp(), 5.0)).collect();
    let rep_pg = m_exp
        .fit(&p_exp, &xe, &y_pg)
        .objective(Objective::PoissonGaussianBg { bg, bg_sigma })
        .run()
        .unwrap();
    assert!(rep_pg.converged());
    assert!((rep_pg.value(exp_c.amplitude()).unwrap() - 50.0).abs() < 1e-4);
    assert!((rep_pg.value(exp_c.decay()).unwrap() - 0.25).abs() < 1e-4);

    // 5. CensoredNormal (Tobit) with upper limits
    let xc: Vec<f64> = (0..12).map(f64::from).collect();
    let mut yc: Vec<f64> = xc.iter().map(|&xi| (-0.5_f64).mul_add(xi, 4.0)).collect();
    let mut ul = vec![false; xc.len()];
    // Last 3 points are upper-limited at 0.5 (true values are -0.5, -1.0, -1.5 <= 0.5)
    for i in 9..12 {
        yc[i] = 0.5;
        ul[i] = true;
    }
    let rep_cen = m_lin
        .fit(&p_lin, &xc, &yc)
        .weights(Weights::Sigma(vec![0.5; xc.len()]))
        .objective(Objective::CensoredNormal { upper_limit: ul })
        .solver(Lbfgs::default())
        .run()
        .unwrap();
    assert!(rep_cen.converged());
    assert!((rep_cen.value(line.slope()).unwrap() + 0.5).abs() < 0.05);
    assert!((rep_cen.value(line.intercept()).unwrap() - 4.0).abs() < 0.15);
}

#[test]
fn complex_model_fits_coupled_rc_impedance_spectrum() {
    // Debye / RC parallel impedance: Z(w) = R0 + R1 / (1 + i * w * tau)
    // Re[Z] = R0 + R1 / (1 + (w*tau)^2), Im[Z] = -R1 * w * tau / (1 + (w*tau)^2)
    let re_comp = dual_component!(
        "re_",
        "RcReal",
        [
            ParamSpec::new("r0", 5.0, ParamLinearity::Linear).with_min(0.0),
            ParamSpec::new("r1", 50.0, ParamLinearity::Linear).with_min(0.0),
            ParamSpec::new("tau", 0.05, ParamLinearity::Nonlinear).with_min(1e-6),
        ],
        |w: f64, p| {
            let wt = S::constant(w) * p[2];
            p[0] + p[1] / wt.mul_add(wt, S::constant(1.0))
        }
    );
    let im_comp = dual_component!(
        "im_",
        "RcImag",
        [
            ParamSpec::new("r1", 50.0, ParamLinearity::Linear).with_min(0.0),
            ParamSpec::new("tau", 0.05, ParamLinearity::Nonlinear).with_min(1e-6),
        ],
        |w: f64, p| {
            let wt = S::constant(w) * p[1];
            -(p[0] * wt) / wt.mul_add(wt, S::constant(1.0))
        }
    );

    let complex_model = ComplexModel::from_re_im(Model::leaf(re_comp.clone()), Model::leaf(im_comp.clone()));
    let mut params = complex_model.make_params().unwrap();
    // Share r1 and tau across real and imaginary channels via Tie::alias
    params.tie(im_comp.param("r1"), Tie::alias(re_comp.param("r1"))).unwrap();
    params.tie(im_comp.param("tau"), Tie::alias(re_comp.param("tau"))).unwrap();

    let freqs: Vec<f64> = (0..25).map(|i| 0.5 * 1.35_f64.powi(i)).collect();
    let (r0_t, r1_t, tau_t) = (12.0, 100.0, 0.02_f64);
    let z_obs: Vec<(f64, f64)> = freqs
        .iter()
        .map(|&w| {
            let wt = w * tau_t;
            let denom = wt.mul_add(wt, 1.0);
            (r0_t + r1_t / denom, -(r1_t * wt) / denom)
        })
        .collect();

    let (xs, ys) = ComplexModel::stack_complex(&freqs, &z_obs).unwrap();
    let rep = complex_model
        .fit(&params, &xs, &ys)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(re_comp.param("r0")).unwrap() - r0_t).abs() < 1e-6);
    assert!((rep.value(re_comp.param("r1")).unwrap() - r1_t).abs() < 1e-6);
    assert!((rep.value(re_comp.param("tau")).unwrap() - tau_t).abs() < 1e-8);
}
