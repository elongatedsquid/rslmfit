//! Audit 2 Milestone 7 tests: F1 (Scalar math & mixed f64 ops), F2 (prior_expr!,
//! constraint_expr!, new Priors), F3/F4 (Model scalar ops, FixedCurve, 1D Convolve, DAG CSE).

use rslmfit::autodiff::{Dual, Jet2, Scalar};
use rslmfit::component::FixedCurve;
use rslmfit::constraints::{AugmentedLagrangian, Constraint};
use rslmfit::models::{Constant, Gaussian, Linear};
use rslmfit::{
    Model, Prior, TrustRegionLm, constraint_expr, prior_expr,
};

/// F1: Extended Scalar math (`cbrt`, `hypot`, `atan2`, `min`, `max`, `clamp`, `recip`,
/// `exp2`, `log2`, `log10`, `asinh`, `acosh`, `atanh`, `ln_gamma`, `digamma`) and
/// mixed `Dual`/`Jet2` <-> `f64` arithmetic.
#[test]
fn f1_extended_scalar_math_and_mixed_f64_ops() {
    let x = 2.3_f64;
    let y = 1.4_f64;
    let h = 1e-6_f64;

    let check_unary = |name: &str, f: fn(f64) -> f64, fd: fn(Dual) -> Dual, fj: fn(Jet2) -> Jet2| {
        let d = fd(Dual::variable(x));
        let j = fj(Jet2::variable(x));
        let f0 = f(x);
        let fp = f(x + h);
        let fm = f(x - h);
        let d1_num = (fp - fm) / (2.0 * h);
        let d2_num = (fd(Dual::variable(x + h)).eps - fd(Dual::variable(x - h)).eps) / (2.0 * h);
        assert!((d.re - f0).abs() < 1e-12, "{name} Dual val mismatch");
        assert!(
            (d.eps - d1_num).abs() < 1e-6 * d1_num.abs().max(1.0),
            "{name} Dual d1 mismatch: got {}, num {d1_num}",
            d.eps
        );
        assert!((j.val - f0).abs() < 1e-12, "{name} Jet2 val mismatch");
        assert!(
            (j.d1 - d1_num).abs() < 1e-6 * d1_num.abs().max(1.0),
            "{name} Jet2 d1 mismatch: got {}, num {d1_num}",
            j.d1
        );
        assert!(
            (j.d2 - d2_num).abs() < 1e-4 * d2_num.abs().max(1.0),
            "{name} Jet2 d2 mismatch: got {}, num {d2_num}",
            j.d2
        );
    };

    check_unary("cbrt", <f64 as Scalar>::cbrt, <Dual as Scalar>::cbrt, <Jet2 as Scalar>::cbrt);
    check_unary("recip", <f64 as Scalar>::recip, <Dual as Scalar>::recip, <Jet2 as Scalar>::recip);
    check_unary("exp2", <f64 as Scalar>::exp2, <Dual as Scalar>::exp2, <Jet2 as Scalar>::exp2);
    check_unary("log2", <f64 as Scalar>::log2, <Dual as Scalar>::log2, <Jet2 as Scalar>::log2);
    check_unary("log10", <f64 as Scalar>::log10, <Dual as Scalar>::log10, <Jet2 as Scalar>::log10);
    check_unary("asinh", <f64 as Scalar>::asinh, <Dual as Scalar>::asinh, <Jet2 as Scalar>::asinh);
    check_unary("acosh", <f64 as Scalar>::acosh, <Dual as Scalar>::acosh, <Jet2 as Scalar>::acosh);
    check_unary("ln_gamma", <f64 as Scalar>::ln_gamma, <Dual as Scalar>::ln_gamma, <Jet2 as Scalar>::ln_gamma);
    check_unary("digamma", <f64 as Scalar>::digamma, <Dual as Scalar>::digamma, <Jet2 as Scalar>::digamma);

    // atanh on |u| < 1
    let u = 0.45_f64;
    let d_at = Dual::variable(u).atanh();
    let j_at = Jet2::variable(u).atanh();
    let om = u.mul_add(-u, 1.0);
    let d1_at = 1.0 / om;
    let d2_at = (2.0 * u) / (om * om);
    assert!((d_at.eps - d1_at).abs() < 1e-12);
    assert!((j_at.d2 - d2_at).abs() < 1e-12);

    // hypot, atan2, min, max, clamp
    let hd = Dual::variable(x).hypot(Dual::constant(y));
    let hj = Jet2::variable(x).hypot(Jet2::constant(y));
    let r = x.hypot(y);
    assert!((hd.eps - x / r).abs() < 1e-12);
    assert!((hj.d2 - (y * y) / (r * r * r)).abs() < 1e-11);

    let ad = Dual::variable(y).atan2(Dual::constant(x));
    assert!((ad.eps - x / y.mul_add(y, x * x)).abs() < 1e-12);
    assert_eq!(Dual::variable(x).min(Dual::constant(1.0)).re, 1.0);
    assert_eq!(Dual::variable(x).max(Dual::constant(5.0)).re, 5.0);
    assert_eq!(Dual::variable(x).clamp(Dual::constant(0.0), Dual::constant(2.0)).re, 2.0);

    // Mixed Dual/Jet2 <-> f64 ops
    let dx = Dual::variable(3.0);
    let r1 = (2.0 * dx + 5.0 - 1.0) / 2.0;
    assert!((r1.re - 5.0).abs() < 1e-12 && (r1.eps - 1.0).abs() < 1e-12);
    let r2 = 6.0 / dx;
    assert!((r2.re - 2.0).abs() < 1e-12 && (r2.eps + 6.0 / 9.0).abs() < 1e-12);

    let jx = Jet2::variable(3.0);
    let rj = (2.0 * jx + 5.0) / 2.0;
    assert!((rj.val - 5.5).abs() < 1e-12 && (rj.d1 - 1.0).abs() < 1e-12 && rj.d2.abs() < 1e-12);
    let rj2 = 6.0 / jx;
    assert!((rj2.d2 - 12.0 / 27.0).abs() < 1e-12);
}

/// F2: prior_expr!, constraint_expr!, and new Prior variants (LogNormal, HalfNormal, StudentT, Laplace).
#[test]
fn f2_prior_constraint_macros_and_new_priors() {
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 2.0_f64.mul_add(xi, 1.0)).collect();

    let line = Linear::new("l_");
    let model = Model::leaf(line.clone());
    let mut params = model.make_params().unwrap();
    params.set(line.slope(), 1.5).unwrap();
    params.set(line.intercept(), 0.5).unwrap();

    let p_custom = prior_expr!([line.slope()] => |s| (s - 2.0) * (s - 2.0) * 0.5);
    let rep = model
        .fit(&params, &x, &y)
        .prior(p_custom)
        .prior(Prior::log_normal(line.slope(), 2.0_f64.ln(), 1.0))
        .prior(Prior::half_normal(line.intercept(), 5.0))
        .prior(Prior::student_t(line.slope(), 2.0, 2.0, 4.0))
        .prior(Prior::laplace(line.intercept(), 1.0, 5.0))
        .run()
        .unwrap();
    assert!(rep.converged());
    assert!((rep.value(line.slope()).unwrap() - 2.0).abs() < 0.05);

    // constraint_expr!: enforce slope + intercept == 4.0
    let c_eq: Constraint =
        constraint_expr!(eq [line.slope(), line.intercept()] => |s, b| s + b - 4.0);
    let rep_c = model
        .fit(&params, &x, &y)
        .solver(AugmentedLagrangian::new(TrustRegionLm::default(), vec![]).add_constraint(c_eq))
        .run()
        .unwrap();
    assert!(rep_c.converged());
    let sum = rep_c.value(line.slope()).unwrap() + rep_c.value(line.intercept()).unwrap();
    assert!((sum - 4.0).abs() < 1e-4, "constraint_expr! violated: sum={sum}");
}

/// F3 & F4: Model scalar ops (`2.0 * m + 1.0`), FixedCurve, 1D Convolve, and Arc DAG CSE.
#[test]
fn f3_f4_model_scalar_ops_fixed_curve_convolve_and_dag_cse() {
    let x: Vec<f64> = (0..61).map(|i| 0.2_f64.mul_add(f64::from(i), -6.0)).collect();

    // 1. Model scalar ops + FixedCurve
    let c = Constant::new("a_");
    let fc = FixedCurve::new("tpl_", |xi: f64| (-0.5 * xi * xi).exp());
    let m_sc = 2.0 * (Model::leaf(c.clone()) * Model::leaf(fc)) + 1.5;
    let mut p_sc = m_sc.make_params().unwrap();
    p_sc.set(c.c0(), 3.0).unwrap();
    let y_sc = m_sc.eval(&p_sc, &x).unwrap();
    assert!((y_sc[30] - 2.0_f64.mul_add(3.0, 1.5)).abs() < 1e-12);
    let mut p_sc0 = p_sc;
    p_sc0.set(c.c0(), 1.0).unwrap();
    let rep_sc = m_sc.fit(&p_sc0, &x, &y_sc).run().unwrap();
    assert!((rep_sc.value(c.c0()).unwrap() - 3.0).abs() < 1e-8);

    // 2. 1D Convolve: Gaussian(sigma1=0.6) * Gaussian(sigma2=0.8) = Gaussian(sigma=1.0)!
    let g1 = Gaussian::new("s_");
    let g2 = Gaussian::new("k_");
    let conv_model = Model::leaf(g1.clone()).convolve(Model::leaf(g2.clone()), 4.0, 41).unwrap();
    let mut pc = conv_model.make_params().unwrap();
    pc.set(g1.amplitude(), 5.0).unwrap();
    pc.set(g1.center(), 0.5).unwrap();
    pc.set(g1.sigma(), 0.6).unwrap();
    // Normalized unit-area Gaussian kernel: A_k = 1 / (sqrt(2*pi) * sigma_k)
    let sig_k = 0.8_f64;
    pc.set(g2.amplitude(), 1.0 / (std::f64::consts::TAU.sqrt() * sig_k))
        .unwrap();
    pc.get_mut(g2.amplitude()).unwrap().vary(false);
    pc.set(g2.center(), 0.0).unwrap();
    pc.get_mut(g2.center()).unwrap().vary(false);
    pc.set(g2.sigma(), sig_k).unwrap();
    pc.get_mut(g2.sigma()).unwrap().vary(false);

    let y_conv = conv_model.eval(&pc, &x).unwrap();
    // Exact analytical convolution of A_1*exp(-((x-mu)^2)/(2*s1^2)) with unit-area N(0, s2^2)
    // is A_1 * (s1 / sqrt(s1^2 + s2^2)) * exp(-((x-mu)^2)/(2*(s1^2 + s2^2)))!
    let s_tot = 0.6_f64.hypot(0.8); // = 1.0
    for (i, &xi) in x.iter().enumerate() {
        let exact = 5.0 * (0.6 / s_tot) * (-0.5 * ((xi - 0.5) / s_tot).powi(2)).exp();
        assert!(
            (y_conv[i] - exact).abs() < 1e-4,
            "Convolve mismatch at x={xi}: got {}, exact {exact}",
            y_conv[i]
        );
    }

    // Fit signal center & sigma through the convolution!
    let mut pc0 = pc;
    pc0.set(g1.amplitude(), 3.0).unwrap();
    pc0.set(g1.center(), 0.1).unwrap();
    pc0.set(g1.sigma(), 0.9).unwrap();
    let rep_conv = conv_model.fit(&pc0, &x, &y_conv).run().unwrap();
    assert!(rep_conv.converged());
    assert!((rep_conv.value(g1.center()).unwrap() - 0.5).abs() < 1e-4);
    assert!((rep_conv.value(g1.sigma()).unwrap() - 0.6).abs() < 1e-4);

    // 3. Arc DAG CSE: shared subexpression `sub.clone() + sub.clone()` compiles with CSE
    let g = Gaussian::new("g_");
    let sub = Model::leaf(g) * Model::leaf(Constant::new("k_"));
    let dag = sub.clone() + sub;
    let p_dag = dag.make_params().unwrap();
    let compiled = dag.compile(&p_dag).unwrap();
    let y_dag = dag.eval(&p_dag, &x).unwrap();
    let mut sc = rslmfit::EvalScratch::new(&compiled, x.len());
    let (vals, jac) = compiled
        .eval_and_jacobian(&mut sc, &x, compiled.initial_phi())
        .unwrap();
    assert!((vals[30] - y_dag[30]).abs() < 1e-12);
    assert!(jac.iter().all(|v| v.is_finite()));
}
