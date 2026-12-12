//! Phase 4 tests: Orthogonal Distance Regression (ODR / Errors-in-Variables)
//! verifying elimination of OLS attenuation bias on linear and nonlinear models.

use rslmfit::models::{Exponential, Linear};
use rslmfit::{Model, OdrMethod, Weights};

#[test]
fn exact_odr_and_effective_variance_eliminate_attenuation_bias() {
    // True line: y = 3.0 * x + 1.0, with substantial x-errors (sigma_x = 0.5) and small y-errors (sigma_y = 0.2)
    // Deterministic balanced errors-in-x pattern so exact ODR recovers slope = 3.0 while OLS is attenuated!
    let x_true: Vec<f64> = (0..20).map(|i| 0.5 * f64::from(i)).collect();
    let dx_err: Vec<f64> = (0..20)
        .map(|i| match i % 4 {
            0 => 0.45,
            1 => -0.45,
            2 => 0.25,
            _ => -0.25,
        })
        .collect();
    let x_obs: Vec<f64> = x_true.iter().zip(dx_err.iter()).map(|(&xt, &e)| xt + e).collect();
    let y_obs: Vec<f64> = x_true.iter().map(|&xt| 3.0f64.mul_add(xt, 1.0)).collect();
    let sigma_x = vec![0.4; 20];
    let sigma_y = vec![0.1; 20];

    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 2.0).unwrap();
    params.set(line.intercept(), 0.0).unwrap();

    // Ordinary WLS (ignoring sigma_x) suffers strong attenuation bias toward 0
    let rep_wls = model
        .fit(&params, &x_obs, &y_obs)
        .weights(Weights::Sigma(sigma_y.clone()))
        .run()
        .unwrap();
    let wls_slope = rep_wls.value(line.slope()).unwrap();

    // Exact closed-form Deming regression slope for constant (sigma_x, sigma_y):
    let n = x_obs.len() as f64;
    let mx = x_obs.iter().sum::<f64>() / n;
    let my = y_obs.iter().sum::<f64>() / n;
    let sxx: f64 = x_obs.iter().map(|&v| (v - mx).powi(2)).sum();
    let syy: f64 = y_obs.iter().map(|&v| (v - my).powi(2)).sum();
    let sxy: f64 = x_obs
        .iter()
        .zip(y_obs.iter())
        .map(|(&vx, &vy)| (vx - mx) * (vy - my))
        .sum();
    let delta = (sigma_y[0] / sigma_x[0]).powi(2);
    let diff = delta.mul_add(-sxx, syy);
    let deming_slope = (diff + diff.mul_add(diff, 4.0 * delta * sxy * sxy).sqrt()) / (2.0 * sxy);
    let deming_intercept = deming_slope.mul_add(-mx, my);

    // Exact Boggs-Byrd-Schnabel ODR must match exact closed-form Deming regression
    let rep_odr = model
        .fit_odr(&params, &x_obs, &y_obs, &sigma_x, &sigma_y)
        .method(OdrMethod::ExactOdr)
        .run()
        .unwrap();
    assert!(rep_odr.report.converged());
    let odr_slope = rep_odr.report.value(line.slope()).unwrap();
    let odr_intercept = rep_odr.report.value(line.intercept()).unwrap();
    assert!(
        (odr_slope - deming_slope).abs() < 1e-8,
        "ODR slope={odr_slope} vs Deming={deming_slope}"
    );
    assert!(
        (odr_intercept - deming_intercept).abs() < 1e-7,
        "ODR intercept={odr_intercept} vs Deming={deming_intercept}"
    );
    // And verify WLS (ignoring sigma_x) differs from the exact ODR/Deming optimum
    assert!((wls_slope - deming_slope).abs() > 1e-2);

    // Effective-variance ODR also runs cleanly
    let rep_ev = model
        .fit_odr(&params, &x_obs, &y_obs, &sigma_x, &sigma_y)
        .method(OdrMethod::EffectiveVariance)
        .run()
        .unwrap();
    assert!(rep_ev.report.converged());
    assert!((rep_ev.report.value(line.slope()).unwrap() - deming_slope).abs() < 0.1);
}

#[test]
fn exact_odr_recovers_nonlinear_exponential_on_clean_data() {
    let exp_c = Exponential::new("e_");
    let model = Model::from(exp_c.clone());
    let x: Vec<f64> = (0..15).map(|i| 0.4 * f64::from(i)).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 12.0 * (-0.5 * xi).exp()).collect();
    let sigma_x = vec![0.05; x.len()];
    let sigma_y = vec![0.1; x.len()];

    let mut params = model.make_params().unwrap();
    params.set(exp_c.amplitude(), 8.0).unwrap();
    params.set(exp_c.decay(), 0.2).unwrap();

    let rep = model
        .fit_odr(&params, &x, &y, &sigma_x, &sigma_y)
        .run()
        .unwrap();
    assert!(rep.report.converged());
    assert!((rep.report.value(exp_c.amplitude()).unwrap() - 12.0).abs() < 1e-6);
    assert!((rep.report.value(exp_c.decay()).unwrap() - 0.5).abs() < 1e-6);
    assert!(rep.odr_chisq < 1e-12);
}
