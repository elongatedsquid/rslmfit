//! Phase 3 tests:
//! - Global multi-dataset Schur-complement fitting (`GlobalFit`) vs exact global parameters & covariance
//! - Sparse / matrix-free Preconditioned Conjugate Gradient LM (`SparseLm`)
//! - General inequality & equality constraints (`AugmentedLagrangian` + `Constraint`)

use rslmfit::models::{Constant, Exponential, Gaussian, Linear};
use rslmfit::{
    AugmentedLagrangian, Constraint, GlobalFit, Lbfgs, Model, Parameter, Parameters, SparseLm,
    Weights,
};

#[test]
fn global_schur_complement_recovers_shared_decay_across_20_datasets() {
    // 20 datasets sharing a single global decay rate k = 0.25, each with its own local amplitude & offset
    let k_true = 0.25_f64;
    let x: Vec<f64> = (0..25).map(|i| 0.4 * f64::from(i)).collect();

    let mut global_params = Parameters::new();
    let mut k_p = Parameter::new("e_decay", 0.1);
    k_p.min(1e-4).unwrap();
    global_params.insert(k_p).unwrap();

    let mut ys: Vec<Vec<f64>> = Vec::new();
    let mut amps_true = Vec::new();
    for d in 0..20_usize {
        let amp = 5.0f64.mul_add(d as f64, 20.0);
        let bkg = 0.5f64.mul_add(d as f64, 2.0);
        amps_true.push((amp, bkg));
        let yd: Vec<f64> = x
            .iter()
            .map(|&xi| amp.mul_add((-k_true * xi).exp(), bkg))
            .collect();
        ys.push(yd);
    }

    let mut gfit = GlobalFit::new(global_params);
    for (d, yd) in ys.iter().enumerate() {
        let exp_c = Exponential::new("e_");
        let bkg_c = Constant::new("b_");
        let model = exp_c + bkg_c;
        let mut local = Parameters::new();
        local.insert(Parameter::new("e_amplitude", 15.0)).unwrap();
        local
            .insert(Parameter::new("b_c0", 0.2f64.mul_add(d as f64, 1.0)))
            .unwrap();
        gfit = gfit.add_dataset(model, local, &x, yd, Weights::Unweighted);
    }

    let rep = gfit.run().unwrap();
    assert!(rep.converged());
    assert!((rep.global_value("e_decay").unwrap() - k_true).abs() < 1e-8);
    assert!(rep.chisq < 1e-12);
    assert_eq!(rep.local_params.len(), 20);
    for (d, &(amp, bkg)) in amps_true.iter().enumerate() {
        assert!((rep.local_params[d].value("e_amplitude").unwrap() - amp).abs() < 1e-6);
        assert!((rep.local_params[d].value("b_c0").unwrap() - bkg).abs() < 1e-6);
    }
}

#[test]
fn sparse_lm_solves_multi_peak_sparse_banded_model() {
    // 10 localized Gaussian peaks across x in [0, 100] (30 free params, strongly sparse Jacobian)
    let x: Vec<f64> = (0..200).map(|i| 0.5 * f64::from(i)).collect();
    let mut peaks = Vec::new();
    for k in 0..10_usize {
        peaks.push(Gaussian::new(format!("p{k}_")));
    }
    let model: Model<f64> = peaks.iter().cloned().map(Model::from).sum();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            (0..10_usize)
                .map(|k| {
                    let mu = 10.0f64.mul_add(k as f64, 5.0);
                    let amp = 5.0f64.mul_add(k as f64, 50.0);
                    amp * (-0.5 * ((xi - mu) / 1.2).powi(2)).exp()
                })
                .sum::<f64>()
        })
        .collect();

    let mut params = model.make_params().unwrap();
    for (k, pk) in peaks.iter().enumerate() {
        let mu0 = 10.0f64.mul_add(k as f64, 5.3);
        params.set(pk.amplitude(), 40.0).unwrap();
        params.set(pk.center(), mu0).unwrap();
        params.set(pk.sigma(), 1.5).unwrap();
    }

    let rep = model
        .fit(&params, &x, &y)
        .solver(SparseLm::default())
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!(rep.rss < 1e-6, "SparseLm rss={}", rep.rss);
    for (k, pk) in peaks.iter().enumerate() {
        let mu = 10.0f64.mul_add(k as f64, 5.0);
        assert!((rep.value(pk.center()).unwrap() - mu).abs() < 1e-4);
    }
}

#[test]
fn augmented_lagrangian_enforces_equality_and_inequality_constraints() {
    // Fit y = m*x + b where true unconstrained optimum is (m=2.0, b=3.0),
    // subject to: (1) m + b == 4.0 (equality) and (2) m <= 1.2 (inequality)
    let line = Linear::new("l_");
    let model = Model::from(line.clone());
    let params = model.make_params().unwrap();
    let x: Vec<f64> = (0..15).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 2.0f64.mul_add(xi, 3.0)).collect();

    let c_eq = Constraint::linear_eq([(line.slope(), 1.0), (line.intercept(), 1.0)], -4.0);
    let c_leq = Constraint::linear_leq([(line.slope(), 1.0)], -1.2);

    let rep = model
        .fit(&params, &x, &y)
        .solver(AugmentedLagrangian::new(Lbfgs::default(), vec![c_eq, c_leq]))
        .run()
        .unwrap();
    let m_val = rep.value(line.slope()).unwrap();
    let b_val = rep.value(line.intercept()).unwrap();
    assert!((m_val + b_val - 4.0).abs() < 1e-5, "m+b={} != 4", m_val + b_val);
    assert!(m_val <= 1.2 + 1e-5, "m={m_val} > 1.2");
}
