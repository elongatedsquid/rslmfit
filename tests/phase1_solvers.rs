//! Phase 1 solver benchmarks & tests:
//! - Direct thin-QR augmented-Jacobian LM on ill-conditioned problems
//! - NL2SOL large-residual curvature augmentation
//! - Native Coleman–Li Trust-Region Reflective (`Trf`) exact boundary solutions
//! - `MultiStart` (Sobol & Latin Hypercube) and `BasinHopping` multimodal recovery

use rslmfit::models::{Gaussian, Linear, Polynomial, Sine};
use rslmfit::{
    BasinHopping, Model, MultiStart, Objective, ParamLinearity, ParamSpec, SamplingStrategy, Trf,
    TrustRegionLm, dual_component,
};

#[test]
fn qr_lm_handles_ill_conditioned_polynomial_and_large_residual_nl2sol() {
    // Uncentered degree-6 polynomial on x in [10, 20]: high condition number kappa(J) >> 1e6
    let poly = Polynomial::new("p_", 6);
    let model = Model::from(poly.clone());
    let x: Vec<f64> = (0..40)
        .map(|i| 0.25f64.mul_add(f64::from(i), 10.0))
        .collect();
    let true_c = [1.0, -0.5, 0.2, -0.04, 0.005, -0.0003, 1e-5];
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let mut acc = 0.0_f64;
            for &c in true_c.iter().rev() {
                acc = acc.mul_add(xi, c);
            }
            acc
        })
        .collect();

    let params = model.make_params().unwrap();
    let rep = model
        .fit(&params, &x, &y)
        .solver(TrustRegionLm::default().with_qr_step(true))
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!(rep.rss < 1e-12, "QR-LM rss too large: {}", rep.rss);
    for (k, &expected) in true_c.iter().enumerate() {
        let got = rep.value(poly.coeff(k)).unwrap();
        assert!(
            (got - expected).abs() < 1e-4 * expected.abs().max(1.0),
            "c{k}: got={got}, expected={expected}"
        );
    }

    // Large-residual nonlinear fit with NL2SOL curvature augmentation
    let g = Gaussian::new("g_");
    let m_g = Model::from(g.clone());
    let xg: Vec<f64> = (0..40)
        .map(|i| 0.25f64.mul_add(f64::from(i), -5.0))
        .collect();
    // Large deterministic alternating residuals (~ +/- 4.0) on a peak of height 10.0
    let yg: Vec<f64> = xg
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let noise = if i % 2 == 0 { 4.0 } else { -4.0 };
            10.0f64.mul_add((-0.5 * ((xi - 0.5) / 1.4).powi(2)).exp(), noise)
        })
        .collect();
    let mut pg = m_g.make_params().unwrap();
    pg.set(g.amplitude(), 6.0).unwrap();
    pg.set(g.center(), -0.5).unwrap();
    pg.set(g.sigma(), 2.2).unwrap();

    let rep_nl2 = m_g
        .fit(&pg, &xg, &yg)
        .solver(TrustRegionLm::default().with_large_residual(true))
        .run()
        .unwrap();
    assert!(rep_nl2.converged());
    assert!((rep_nl2.value(g.center()).unwrap() - 0.5).abs() < 0.15);
    assert!((rep_nl2.value(g.amplitude()).unwrap() - 10.0).abs() < 1.5);
}

#[test]
fn trf_attains_exact_active_set_boundary_and_solves_poisson_cash() {
    let g1 = Gaussian::new("g1_");
    let g2 = Gaussian::new("g2_");
    let model = g1.clone() + g2.clone();
    let x: Vec<f64> = (0..40).map(|i| 80.0 + f64::from(i)).collect();
    // Negative dip at x = 110 pushes unconstrained g2_amplitude < 0 -> exact bound 0.0
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let g1v = 100.0 * (-0.5 * ((xi - 95.0) / 2.0).powi(2)).exp();
            (-15.0_f64).mul_add((-0.5 * ((xi - 110.0) / 2.0).powi(2)).exp(), g1v)
        })
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(g1.amplitude(), 80.0).unwrap();
    params.set(g1.center(), 94.5).unwrap();
    params.set(g1.sigma(), 2.2).unwrap();
    params.set(g2.amplitude(), 20.0).unwrap().min(0.0).unwrap();
    params.fix(g2.center(), 110.0).unwrap();
    params.fix(g2.sigma(), 2.0).unwrap();

    let rep = model.fit(&params, &x, &y).solver(Trf::default()).run().unwrap();
    assert!(rep.converged());
    assert_eq!(rep.value(g2.amplitude()).unwrap(), 0.0);
    assert!(rep.at_boundary.contains(&g2.amplitude().as_str().to_owned()));
    assert!((rep.value(g1.center()).unwrap() - 95.0).abs() < 1e-4);

    // Trf also solves PoissonCash with physical bounds
    let line = Linear::new("l_");
    let m_lin = Model::from(line.clone());
    let xl = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let yl = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0];
    let mut pl = m_lin.make_params().unwrap();
    pl.set(line.slope(), 0.5).unwrap().bounds(0.0, 10.0).unwrap();
    pl.set(line.intercept(), 8.0).unwrap().min(0.1).unwrap();

    let rep_cash = m_lin
        .fit(&pl, &xl, &yl)
        .objective(Objective::PoissonCash)
        .solver(Trf::default())
        .run()
        .unwrap();
    assert!(rep_cash.converged());
    assert!((rep_cash.value(line.slope()).unwrap() - 2.0).abs() < 1e-6);
    assert!((rep_cash.value(line.intercept()).unwrap() - 10.0).abs() < 1e-6);
}

#[test]
fn multistart_and_basin_hopping_escape_multimodal_local_minima() {
    // Sine wave with terrible initial frequency guess (classic multimodal trap)
    let s = Sine::new("s_");
    let model = Model::from(s.clone());
    let x: Vec<f64> = (0..50).map(|i| 0.1 * f64::from(i)).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 3.0 * 2.5f64.mul_add(xi, 0.3).sin())
        .collect();

    let mut params = model.make_params().unwrap();
    params.set(s.amplitude(), 2.0).unwrap().bounds(0.5, 6.0).unwrap();
    params.set(s.frequency(), 0.4).unwrap().bounds(0.1, 5.0).unwrap();
    params
        .set(s.phase(), 0.0)
        .unwrap()
        .bounds(-std::f64::consts::PI, std::f64::consts::PI)
        .unwrap();

    // Sobol MultiStart
    let rep_sobol = model
        .fit(&params, &x, &y)
        .solver(MultiStart::new(TrustRegionLm::default(), 20).with_strategy(SamplingStrategy::Sobol))
        .run()
        .unwrap();
    assert!(rep_sobol.converged());
    assert!(rep_sobol.rss < 1e-8, "Sobol MultiStart rss={}", rep_sobol.rss);
    assert!((rep_sobol.value(s.frequency()).unwrap() - 2.5).abs() < 1e-5);

    // Latin Hypercube MultiStart wrapping Trf
    let rep_lhs = model
        .fit(&params, &x, &y)
        .solver(MultiStart::new(Trf::default(), 20).with_strategy(SamplingStrategy::LatinHypercube))
        .run()
        .unwrap();
    assert!(rep_lhs.converged());
    assert!(rep_lhs.rss < 1e-8, "LHS MultiStart rss={}", rep_lhs.rss);

    // BasinHopping wrapping TrustRegionLm
    let rep_bh = model
        .fit(&params, &x, &y)
        .solver(
            BasinHopping::new(TrustRegionLm::default(), 30)
                .with_step_size(2.5)
                .with_temperature(20.0),
        )
        .run()
        .unwrap();
    assert!(rep_bh.converged());
    assert!(rep_bh.rss < 1e-8, "BasinHopping rss={}", rep_bh.rss);
    assert!((rep_bh.value(s.frequency()).unwrap() - 2.5).abs() < 1e-5);
}

#[test]
fn trust_region_lm_converges_nist_mgh10_start1() {
    // NIST StRD MGH10 (Meyer 1970) from hard Start1: [2, 400000, 25000].
    // Transiently drives b1 -> ~1e-53 and ||J_0|| -> ~1e57 before recovering along
    // the exponential ridge; unbounded monotone diag_scale would permanently lock up.
    let x = [
        50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0,
        120.0, 125.0,
    ];
    let y = [
        34780.0, 28610.0, 23650.0, 19630.0, 16370.0, 13720.0, 11540.0, 9744.0, 8261.0, 7030.0,
        6005.0, 5147.0, 4427.0, 3820.0, 3307.0, 2872.0,
    ];

    let comp = dual_component!(
        "mgh10_",
        "MGH10",
        [
            ParamSpec::new("b1", 2.0, ParamLinearity::Nonlinear),
            ParamSpec::new("b2", 400_000.0, ParamLinearity::Nonlinear),
            ParamSpec::new("b3", 25_000.0, ParamLinearity::Nonlinear),
        ],
        |x: f64, p| p[0] * (p[1] / (S::constant(x) + p[2])).exp()
    );
    let model = Model::leaf(comp.clone());
    let params = model.make_params().unwrap();

    let rep = model
        .fit(&params, &x, &y)
        .solver(TrustRegionLm::default().with_max_iter(2500))
        .run()
        .unwrap();

    assert!(
        rep.converged(),
        "MGH10/Start1 did not converge: reason={:?} niter={} rss={:.6e}",
        rep.termination,
        rep.niter,
        rep.rss
    );
    assert!(
        (rep.rss - 87.945_855_171).abs() / 87.945_855_171 < 1e-7,
        "unexpected rss={} (niter={})",
        rep.rss,
        rep.niter
    );
    let b1 = rep.value(comp.param("b1")).unwrap();
    let b2 = rep.value(comp.param("b2")).unwrap();
    let b3 = rep.value(comp.param("b3")).unwrap();
    assert!((b1 - 5.609_636_471e-3).abs() / 5.609_636_471e-3 < 1e-5);
    assert!((b2 - 6.181_346_346_3e3).abs() / 6.181_346_346_3e3 < 1e-5);
    assert!((b3 - 3.452_236_346_2e2).abs() / 3.452_236_346_2e2 < 1e-5);
}
