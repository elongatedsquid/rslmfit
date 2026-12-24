//! Latent-coordinate bound handling shared by `TrustRegionLm` and `Lbfgs`: a step that
//! overshoots a lower bound in physical units must not land in the saturated softplus tail
//! (where `d theta / d phi` underflows to 0 and the parameter can never recover).

use rslmfit::models::{Gaussian, Linear};
use rslmfit::{Lbfgs, Loss, Objective, Parameters, Tie, TrustRegionLm, Weights};

/// IAEA 1995 `ADD10N1`-like doublet (true `amp2 = 3797`) with `amp2` started 4.5x too high,
/// which makes the first full Gauss-Newton step ask for a large negative `amp2`.
fn doublet() -> (rslmfit::Model, Parameters, Vec<f64>, Vec<f64>, Gaussian) {
    let x: Vec<f64> = (853..=906).map(f64::from).collect();
    let truth = |xi: f64| {
        let g = |a: f64, mu: f64| a * (-0.5 * ((xi - mu) / 1.114).powi(2)).exp();
        g(35220.0, 878.45) + g(3797.0, 881.45) + 3.016f64.mul_add(-xi, 3443.0)
    };
    let y: Vec<f64> = x.iter().map(|&xi| truth(xi).round()).collect();
    let y_min = y.iter().copied().fold(f64::INFINITY, f64::min);
    let height = y.iter().copied().fold(f64::NEG_INFINITY, f64::max) - y_min;

    let p1 = Gaussian::new("p1_");
    let p2 = Gaussian::new("p2_");
    let bkg = Linear::new("bkg_");
    let model = p1.clone() + p2.clone() + bkg.clone();
    let mut params = model.make_params().unwrap();
    params
        .set(p1.amplitude(), height)
        .unwrap()
        .bounds(0.0, f64::INFINITY)
        .unwrap();
    params
        .set(p1.center(), 878.0)
        .unwrap()
        .bounds(853.0, 906.0)
        .unwrap();
    params
        .set(p1.sigma(), 1.5)
        .unwrap()
        .bounds(0.3, 26.5)
        .unwrap();
    params
        .set(p2.amplitude(), 0.5 * height)
        .unwrap()
        .bounds(0.0, f64::INFINITY)
        .unwrap();
    params
        .tie(p2.center(), Tie::affine(p1.center(), 1.0, 3.0))
        .unwrap();
    params.tie(p2.sigma(), Tie::alias(p1.sigma())).unwrap();
    params.set(bkg.intercept(), y_min).unwrap();
    params.set(bkg.slope(), 0.0).unwrap();
    (model, params, x, y, p2)
}

#[test]
fn trust_region_lm_does_not_pin_overshooting_amplitude() {
    let (model, params, x, y, p2) = doublet();
    let sigma: Vec<f64> = y.iter().map(|v| v.max(1.0).sqrt()).collect();
    let rep = model
        .fit(&params, &x, &y)
        .weights(Weights::Sigma(sigma))
        .loss(Loss::Linear)
        .solver(TrustRegionLm::default())
        .run()
        .unwrap();
    let amp2 = rep.value(p2.amplitude()).unwrap();
    assert!(rep.at_boundary.is_empty(), "pinned: {:?}", rep.at_boundary);
    assert!((amp2 - 3797.0).abs() < 0.02 * 3797.0, "amp2 = {amp2}");
}

#[test]
fn lbfgs_does_not_pin_overshooting_amplitude() {
    let (model, params, x, y, p2) = doublet();
    let rep = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .solver(Lbfgs::default().with_max_iter(5000))
        .run()
        .unwrap();
    let amp2 = rep.value(p2.amplitude()).unwrap();
    assert!(rep.at_boundary.is_empty(), "pinned: {:?}", rep.at_boundary);
    assert!((amp2 - 3797.0).abs() < 0.02 * 3797.0, "amp2 = {amp2}");
}
