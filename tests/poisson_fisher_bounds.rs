//! Bound handling of the `PoissonFisher` solver in latent (softplus / logistic) coordinates.

use rslmfit::models::{Gaussian, Linear};
use rslmfit::{Objective, PoissonFisher, Tie};

/// Regression (IAEA 1995 `ADD10N1` 351.86 keV doublet): the first Fisher step asked for
/// `amp2: 17000 -> ~-3000`. In softplus latent space that lands `phi` thousands of units below
/// zero, where `theta - lower = exp(phi)` underflows and `d theta / d phi` is exactly 0, so the
/// component could never return and the fit "converged" with `amp2` pinned at 0 (Cash cost
/// ~2590 instead of ~103). A step must stop a fraction of the way to a bound.
#[test]
fn overshooting_step_does_not_pin_lower_bounded_amplitude() {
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

    let rep = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .solver(PoissonFisher::default())
        .run()
        .unwrap();
    let amp2 = rep.value(p2.amplitude()).unwrap();
    assert!(rep.at_boundary.is_empty(), "pinned: {:?}", rep.at_boundary);
    assert!((amp2 - 3797.0).abs() < 0.02 * 3797.0, "amp2 = {amp2}");
}

/// A genuine boundary optimum must still be reached: data with no second component drive
/// `amp2` to its lower bound even though each step only covers part of the distance.
#[test]
fn true_boundary_optimum_is_still_reached() {
    let x: Vec<f64> = (853..=906).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| (30000.0 * (-0.5 * ((xi - 878.0) / 1.1).powi(2)).exp() + 800.0).round())
        .collect();
    let p1 = Gaussian::new("p1_");
    let p2 = Gaussian::new("p2_");
    let bkg = Linear::new("bkg_");
    let model = p1.clone() + p2.clone() + bkg.clone();
    let mut params = model.make_params().unwrap();
    params
        .set(p1.amplitude(), 29000.0)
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
        .set(p2.amplitude(), 15000.0)
        .unwrap()
        .bounds(0.0, f64::INFINITY)
        .unwrap();
    params
        .tie(p2.center(), Tie::affine(p1.center(), 1.0, 8.0))
        .unwrap();
    params.tie(p2.sigma(), Tie::alias(p1.sigma())).unwrap();
    params.set(bkg.intercept(), 800.0).unwrap();
    params.set(bkg.slope(), 0.0).unwrap();

    let rep = model
        .fit(&params, &x, &y)
        .objective(Objective::PoissonCash)
        .solver(PoissonFisher::default())
        .run()
        .unwrap();
    assert!(rep.termination.is_converged(), "{:?}", rep.termination);
    let amp2 = rep.value(p2.amplitude()).unwrap();
    assert!(amp2 < 1.0, "amp2 = {amp2}");
    let amp1 = rep.value(p1.amplitude()).unwrap();
    assert!((amp1 - 30000.0).abs() < 0.005 * 30000.0, "amp1 = {amp1}");
}
