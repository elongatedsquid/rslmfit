//! Target 05 (`dag_tape_and_operators`): Layer 3 DAG, tape CSE, and operator fuzzing.
//!
//! Exercises expression DAGs, bytecode tape CSE equivalence, `ParamLinearity` /
//! `is_jointly_linear` soundness, 1D/2D convolution (`convolve`, `convolve_grid`,
//! `convolve_2d`, `convolve_grid_2d`), bin/pixel integration (`integrate_bins`,
//! `integrate_bin_edges`, `integrate_bins_2d`, `integrate_bin_edges_2d`),
//! `bin_intervals`, `bin_intervals_2d`, `warp_x`, `Iterator::sum`, and scalar algebra.

use arbitrary::Unstructured;
use rslmfit::__fuzz_internals::is_jointly_linear;
use rslmfit::models::{Gaussian, Gaussian2D, Linear, Lorentzian};
use rslmfit::{
    CompiledModel, Dual, EvalScratch, GaussOrder, Model, Parameter, Parameters, Tie,
    bin_intervals, bin_intervals_2d,
};

use crate::model_gen::{draw_builtin_leaf_1d, draw_dag_1d, model_kink_x_coords};
use crate::rng::{
    Regime, draw_adversarial_f64, draw_regime, draw_smooth_f64, draw_sorted_grid,
};

fn assert_close_tol(lhs: f64, rhs: f64, abs_tol: f64, rel_tol: f64, ctx: &str) {
    let scale = lhs.abs().max(rhs.abs());
    let tol = rel_tol.mul_add(scale, abs_tol);
    let diff = (lhs - rhs).abs();
    assert!(
        lhs.is_finite() && rhs.is_finite() && diff <= tol,
        "{ctx}: lhs={lhs:?} vs rhs={rhs:?} (diff={diff:?}, tol={tol:?})"
    );
}

fn draw_gauss_order(u: &mut Unstructured<'_>) -> arbitrary::Result<GaussOrder> {
    Ok(match u.int_in_range(0_u8..=2)? {
        0 => GaussOrder::Three,
        1 => GaussOrder::Five,
        _ => GaussOrder::Seven,
    })
}

fn draw_adv_vec(u: &mut Unstructured<'_>, n: usize) -> arbitrary::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(draw_adversarial_f64(u)?);
    }
    Ok(out)
}

fn verify_compiled_ad_vs_fd<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    x: &[X],
    phi: &[f64],
    vel: &[f64],
    label: &str,
) {
    let m = x.len();
    let p = compiled.n_free();
    if m == 0 || p == 0 {
        return;
    }
    let mut sc = EvalScratch::new(compiled, m);
    let vals0 = compiled
        .eval(&mut sc, x, phi)
        .unwrap_or_else(|e| panic!("{label}: smooth eval failed: {e}"))
        .to_vec();
    assert!(
        vals0.iter().all(|v| v.is_finite()),
        "{label}: non-finite smooth eval output: {vals0:?}"
    );

    let (vals_j, jac_slice) = compiled
        .eval_and_jacobian(&mut sc, x, phi)
        .unwrap_or_else(|e| panic!("{label}: smooth eval_and_jacobian failed: {e}"));
    let jac = jac_slice.to_vec();
    assert!(
        vals_j.iter().all(|v| v.is_finite()) && jac.iter().all(|v| v.is_finite()),
        "{label}: non-finite smooth eval_and_jacobian output"
    );
    for i in 0..m {
        assert_close_tol(
            vals0[i],
            vals_j[i],
            1e-12,
            1e-12,
            &format!("{label} eval vs eval_and_jacobian[{i}]"),
        );
    }

    let mut phi_tmp = phi.to_vec();
    let mut eval_col = |pv: &[f64]| -> Vec<f64> {
        let res = compiled
            .eval(&mut sc, x, pv)
            .unwrap_or_else(|e| panic!("{label}: smooth FD eval failed: {e}"))
            .to_vec();
        assert!(
            res.iter().all(|v| v.is_finite()),
            "{label}: non-finite smooth FD eval output"
        );
        res
    };
    for j in 0..p {
        let p0 = phi[j];
        let h = 1e-6 * (1.0 + p0.abs());
        phi_tmp[j] = p0 + h;
        let fp1 = eval_col(&phi_tmp);
        phi_tmp[j] = p0 - h;
        let fm1 = eval_col(&phi_tmp);
        phi_tmp[j] = 2.0_f64.mul_add(h, p0);
        let fp2 = eval_col(&phi_tmp);
        phi_tmp[j] = (-2.0_f64).mul_add(h, p0);
        let fm2 = eval_col(&phi_tmp);
        phi_tmp[j] = p0;

        for i in 0..m {
            let ad = jac[j * m + i];
            if [vals0[i], fp1[i], fm1[i], fp2[i], fm2[i], ad]
                .into_iter()
                .any(|v| v.abs() > 1e100)
            {
                continue;
            }
            let fd = 8.0_f64.mul_add(fp1[i] - fm1[i], fm2[i] - fp2[i]) / (12.0 * h);
            assert!(
                fd.is_finite(),
                "{label}: non-finite FD derivative d/dphi[{j}][{i}]: {fd:?}"
            );
            if fd.abs() > 1e100 {
                continue;
            }
            let f_mag = vals0[i]
                .abs()
                .max(fp1[i].abs())
                .max(fm1[i].abs())
                .max(fp2[i].abs())
                .max(fm2[i].abs());
            // 4th difference |fp2 - 4*fp1 + 6*f0 - 4*fm1 + fm2| / h is O(h^3 |f''''|) ~ 0 for
            // smooth functions (never masking real AD bugs) while directly measuring internal
            // catastrophic-cancellation quantization jumps (e.g. ((P - H) - P) * P).
            let d4_noise = (fp2[i] - 4.0 * fp1[i] + 6.0 * vals0[i] - 4.0 * fm1[i] + fm2[i]).abs() / h;
            let ulp = (512.0 * f64::EPSILON * f_mag / h).max(2.0 * d4_noise);
            assert_close_tol(
                ad,
                fd,
                1e-6 + ulp,
                1e-5,
                &format!("{label} tape d/dphi[{j}][{i}]"),
            );
        }
    }

    if let Some(d2_slice) = compiled
        .eval_directional_d2(&mut sc, x, phi, vel)
        .unwrap_or_else(|e| panic!("{label}: smooth eval_directional_d2 failed: {e}"))
    {
        let d2 = d2_slice.to_vec();
        assert!(
            d2.iter().all(|v| v.is_finite()),
            "{label}: non-finite smooth eval_directional_d2 output"
        );
        let phi_scale = phi.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let h = 1e-5_f64 * (1.0 + phi_scale);
        let h2 = 2.0 * h;
        let shift_phi = |dt: f64| -> Vec<f64> {
            phi.iter()
                .zip(vel.iter())
                .map(|(&a, &v)| dt.mul_add(v, a))
                .collect()
        };
        let jp1 = compiled
            .eval_and_jacobian(&mut sc, x, &shift_phi(h))
            .unwrap_or_else(|e| panic!("{label}: smooth perturbed +h jac failed: {e}"))
            .1
            .to_vec();
        let jm1 = compiled
            .eval_and_jacobian(&mut sc, x, &shift_phi(-h))
            .unwrap_or_else(|e| panic!("{label}: smooth perturbed -h jac failed: {e}"))
            .1
            .to_vec();
        let jp2 = compiled
            .eval_and_jacobian(&mut sc, x, &shift_phi(h2))
            .unwrap_or_else(|e| panic!("{label}: smooth perturbed +2h jac failed: {e}"))
            .1
            .to_vec();
        let jm2 = compiled
            .eval_and_jacobian(&mut sc, x, &shift_phi(-h2))
            .unwrap_or_else(|e| panic!("{label}: smooth perturbed -2h jac failed: {e}"))
            .1
            .to_vec();
        assert!(
            jp1.iter().all(|v| v.is_finite())
                && jm1.iter().all(|v| v.is_finite())
                && jp2.iter().all(|v| v.is_finite())
                && jm2.iter().all(|v| v.is_finite()),
            "{label}: non-finite smooth perturbed jac output"
        );
        {
            for i in 0..m {
                let mut d1_0 = 0.0_f64;
                let mut d1_p1 = 0.0_f64;
                let mut d1_m1 = 0.0_f64;
                let mut d1_p2 = 0.0_f64;
                let mut d1_m2 = 0.0_f64;
                for (j, &vj) in vel.iter().enumerate() {
                    d1_0 = jac[j * m + i].mul_add(vj, d1_0);
                    d1_p1 = jp1[j * m + i].mul_add(vj, d1_p1);
                    d1_m1 = jm1[j * m + i].mul_add(vj, d1_m1);
                    d1_p2 = jp2[j * m + i].mul_add(vj, d1_p2);
                    d1_m2 = jm2[j * m + i].mul_add(vj, d1_m2);
                }
                assert!(
                    d1_0.is_finite()
                        && d1_p1.is_finite()
                        && d1_m1.is_finite()
                        && d1_p2.is_finite()
                        && d1_m2.is_finite(),
                    "{label}: non-finite directional derivatives at [{i}]"
                );
                if d2[i].abs() > 1e100
                    || d1_p1.abs() > 1e100
                    || d1_m1.abs() > 1e100
                    || d1_p2.abs() > 1e100
                    || d1_m2.abs() > 1e100
                {
                    continue;
                }
                let fd2 = 8.0_f64.mul_add(d1_p1 - d1_m1, d1_m2 - d1_p2) / (12.0 * h);
                assert!(
                    fd2.is_finite(),
                    "{label}: non-finite jet2 fd2[{i}]: {fd2:?}"
                );
                if fd2.abs() > 1e100 {
                    continue;
                }
                let ulp2 = 64.0 * f64::EPSILON * d1_0.abs() / h;
                assert_close_tol(
                    d2[i],
                    fd2,
                    1e-4 + ulp2,
                    1e-4,
                    &format!("{label} tape jet2.d2[{i}]"),
                );
            }
        }
    }
}

fn check_cse_equivalence(
    dag: &CompiledModel<f64>,
    tree: &CompiledModel<f64>,
    x: &[f64],
    phi: &[f64],
    vel: &[f64],
) {
    let m = x.len();
    let p = dag.n_free();
    assert_eq!(p, tree.n_free(), "CSE DAG and unshared tree n_free mismatch");
    let mut sc_d = EvalScratch::new(dag, m);
    let mut sc_t = EvalScratch::new(tree, m);

    match (dag.eval(&mut sc_d, x, phi), tree.eval(&mut sc_t, x, phi)) {
        (Ok(vd), Ok(vt)) => {
            for i in 0..m {
                assert_close_tol(
                    vd[i],
                    vt[i],
                    1e-12,
                    1e-12,
                    &format!("CSE eval mismatch[{i}]"),
                );
            }
        }
        (Err(_), Err(_)) => return,
        (a, b) => panic!("CSE eval Ok/Err mismatch: dag={:?}, tree={:?}", a.is_ok(), b.is_ok()),
    }

    match (
        dag.eval_and_jacobian(&mut sc_d, x, phi),
        tree.eval_and_jacobian(&mut sc_t, x, phi),
    ) {
        (Ok((vd, jd)), Ok((vt, jt))) => {
            for i in 0..m {
                assert_close_tol(
                    vd[i],
                    vt[i],
                    1e-12,
                    1e-12,
                    &format!("CSE eval_and_jacobian val mismatch[{i}]"),
                );
            }
            for idx in 0..(m * p) {
                assert_close_tol(
                    jd[idx],
                    jt[idx],
                    1e-12,
                    1e-12,
                    &format!("CSE eval_and_jacobian jac mismatch[{idx}]"),
                );
            }
        }
        (Err(_), Err(_)) => return,
        (a, b) => panic!(
            "CSE eval_and_jacobian Ok/Err mismatch: dag={:?}, tree={:?}",
            a.is_ok(),
            b.is_ok()
        ),
    }

    match (
        dag.eval_directional_d2(&mut sc_d, x, phi, vel),
        tree.eval_directional_d2(&mut sc_t, x, phi, vel),
    ) {
        (Ok(Some(dd)), Ok(Some(dt))) => {
            for i in 0..m {
                assert_close_tol(
                    dd[i],
                    dt[i],
                    1e-12,
                    1e-12,
                    &format!("CSE eval_directional_d2 mismatch[{i}]"),
                );
            }
        }
        (Ok(None), Ok(None)) | (Err(_), Err(_)) => {}
        (a, b) => panic!(
            "CSE eval_directional_d2 variant mismatch: dag={:?}, tree={:?}",
            a.is_ok(),
            b.is_ok()
        ),
    }
}

fn free_to_param_indices<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    phi_base: &[f64],
) -> Vec<Option<usize>> {
    let map = compiled.mapping();
    let n_free = map.n_free();
    let n_total = map.n_total();
    let mut theta = vec![0.0_f64; n_total];
    let mut m_jac = vec![0.0_f64; n_total * n_free];
    let mut tie_dual = vec![Dual::constant(0.0); n_total.max(1)];
    map.decode_values_and_jacobian(phi_base, &mut theta, &mut m_jac, &mut tie_dual);

    let src = compiled.source_params();
    let mut out = vec![None; n_free];
    for name in src.names() {
        let Some(p_entry) = src.get(name.as_str()) else {
            continue;
        };
        let is_eq = p_entry.min.is_finite()
            && p_entry.max.is_finite()
            && (p_entry.max - p_entry.min).abs() == 0.0;
        if p_entry.tie.is_none() && p_entry.vary && !is_eq
            && let Some(pi) = map.index_of(&name)
        {
            for free_i in 0..n_free {
                if m_jac[free_i * n_total + pi] != 0.0 {
                    out[free_i] = Some(pi);
                    break;
                }
            }
        }
    }
    out
}

fn check_jointly_linear_invariance<X: Copy + Send + Sync + 'static>(
    u: &mut Unstructured<'_>,
    compiled: &CompiledModel<X>,
    x: &[X],
    phi_base: &[f64],
    label: &str,
) -> arbitrary::Result<()> {
    let m = x.len();
    let p = compiled.n_free();
    if m == 0 || p == 0 {
        return Ok(());
    }
    let free_to_param = free_to_param_indices(compiled, phi_base);
    // Candidate linear subsets: each individual free param + maximal jointly linear set + a random pair.
    let mut candidates: Vec<Vec<usize>> = Vec::new();
    let mut indiv_linear_free = Vec::new();
    for (free_i, param_opt) in free_to_param.iter().enumerate() {
        let Some(param_i) = *param_opt else {
            continue;
        };
        if is_jointly_linear(compiled, &[param_i]) {
            indiv_linear_free.push(free_i);
            candidates.push(vec![free_i]);
        }
    }
    if indiv_linear_free.len() >= 2 {
        let param_indices: Vec<usize> = indiv_linear_free
            .iter()
            .filter_map(|&fi| free_to_param[fi])
            .collect();
        if param_indices.len() == indiv_linear_free.len()
            && is_jointly_linear(compiled, &param_indices)
        {
            candidates.push(indiv_linear_free.clone());
        }
        // Check a random 2-parameter subset too
        let i0 = u.int_in_range(0..=indiv_linear_free.len() - 1)?;
        let i1 = u.int_in_range(0..=indiv_linear_free.len() - 1)?;
        if i0 != i1 {
            let pair_f = vec![indiv_linear_free[i0], indiv_linear_free[i1]];
            if let (Some(p0), Some(p1)) = (free_to_param[pair_f[0]], free_to_param[pair_f[1]])
                && is_jointly_linear(compiled, &[p0, p1])
            {
                candidates.push(pair_f);
            }
        }
    }

    let mut sc = EvalScratch::new(compiled, m);
    let Ok((_, j1_slice)) = compiled.eval_and_jacobian(&mut sc, x, phi_base) else {
        return Ok(());
    };
    let j1 = j1_slice.to_vec();

    for subset in candidates {
        let mut phi_alt = phi_base.to_vec();
        for &fi in &subset {
            let delta = draw_smooth_f64(u, 0.75, 2.5)?;
            let sign: f64 = if u.arbitrary::<bool>()? { 1.0 } else { -1.0 };
            phi_alt[fi] = sign.mul_add(delta, phi_base[fi]);
        }
        let Ok((_, j2_slice)) = compiled.eval_and_jacobian(&mut sc, x, &phi_alt) else {
            continue;
        };
        for &fi in &subset {
            for i in 0..m {
                let c1 = j1[fi * m + i];
                let c2 = j2_slice[fi * m + i];
                if !c1.is_finite() || !c2.is_finite() || c1.abs() > 1e100 || c2.abs() > 1e100 {
                    continue;
                }
                let scale = c1.abs().max(c2.abs());
                let tol = 1e-11_f64.mul_add(scale, 1e-11);
                assert!(
                    (c1 - c2).abs() <= tol,
                    "{label}: is_jointly_linear column {fi} mutated at pt {i}: {c1:?} vs {c2:?} (tol={tol:?})"
                );
            }
        }
    }
    Ok(())
}

fn run_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let m = u.int_in_range(0_usize..=24)?;
    let x1 = draw_adv_vec(u, m)?;
    let mut x2 = Vec::with_capacity(m);
    for _ in 0..m {
        x2.push([draw_adversarial_f64(u)?, draw_adversarial_f64(u)?]);
    }

    let dag_gen = draw_dag_1d(u, 4, 6, Regime::Adversarial)?;
    if let (Ok(cd), Ok(ct)) = (
        dag_gen.shared_dag.compile(&dag_gen.params),
        dag_gen.unshared_tree.compile(&dag_gen.params),
    ) {
        let p = cd.n_free();
        let phi = draw_adv_vec(u, p)?;
        let vel = draw_adv_vec(u, p)?;
        let mut sc = EvalScratch::new(&cd, m);
        let _ = cd.eval(&mut sc, &x1, &phi);
        let _ = cd.eval_and_jacobian(&mut sc, &x1, &phi);
        let _ = cd.eval_directional_d2(&mut sc, &x1, &phi, &vel);
        let mut sc_t = EvalScratch::new(&ct, m);
        let _ = ct.eval(&mut sc_t, &x1, &phi);
    }

    // Exercise operator error paths & totality under adversarial inputs
    let hw = draw_adversarial_f64(u)?;
    let n_pts = u.int_in_range(0_usize..=7)?;
    let order = draw_gauss_order(u)?;
    let g_sig = Model::leaf(Gaussian::new("as_"));
    let g_ker = Model::leaf(Gaussian::new("ak_"));
    let _ = g_sig.clone().convolve(g_ker.clone(), hw, n_pts);
    let _ = g_sig.clone().convolve_grid(g_ker, hw, n_pts);
    let _ = g_sig.clone().integrate_bins(hw, order);
    let _ = g_sig.clone().integrate_bin_edges(order, u.arbitrary()?);
    let _ = g_sig.warp_x(Model::leaf(Linear::new("aw_")));
    let _ = bin_intervals(&x1);
    let _ = bin_intervals_2d(&x1, &x1);

    let g2_s = Model::leaf(Gaussian2D::new("as2_"));
    let g2_k = Model::leaf(Gaussian2D::new("ak2_"));
    let _ = g2_s
        .clone()
        .convolve_2d(g2_k.clone(), hw, hw, n_pts, n_pts);
    let _ = g2_s.clone().convolve_grid_2d(g2_k, hw, hw, n_pts, n_pts);
    if let Ok(ib2) = g2_s.clone().integrate_bins_2d(hw, hw, order)
        && let Ok(p2) = ib2.make_params()
        && let Ok(c2) = ib2.compile(&p2)
    {
        let phi2 = draw_adv_vec(u, c2.n_free())?;
        let mut sc2 = EvalScratch::new(&c2, m);
        let _ = c2.eval(&mut sc2, &x2, &phi2);
    }
    let _ = g2_s.integrate_bin_edges_2d(order, u.arbitrary()?);

    Ok(())
}

fn run_smooth(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    // 1. Random 1D CSE DAG vs unshared deep-rebuilt tree + AD-vs-FD + is_jointly_linear invariance
    let m = u.int_in_range(2_usize..=20)?;
    let xs = draw_sorted_grid(u, m, 0.5, 5.5, 0.05)?;
    let dag_gen = draw_dag_1d(u, 4, 6, Regime::Smooth)?;
    let cd = dag_gen
        .shared_dag
        .compile(&dag_gen.params)
        .expect("smooth DAG compiles");
    let ct = dag_gen
        .unshared_tree
        .compile(&dag_gen.params)
        .expect("smooth unshared tree compiles");

    let phi = cd.initial_phi().to_vec();
    let mut vel = Vec::with_capacity(cd.n_free());
    for _ in 0..cd.n_free() {
        vel.push(draw_smooth_f64(u, -0.5, 0.5)?);
    }

    let kinks = dag_gen.kink_x_coords();
    let xs_fd: Vec<f64> = xs
        .iter()
        .copied()
        .filter(|&xi| kinks.iter().all(|&(kx, margin)| (xi - kx).abs() >= margin))
        .collect();

    check_cse_equivalence(&cd, &ct, &xs, &phi, &vel);
    if !xs_fd.is_empty() {
        verify_compiled_ad_vs_fd(&cd, &xs_fd, &phi, &vel, "DAG1D");
    }
    check_jointly_linear_invariance(u, &cd, &xs, &phi, "DAG1D")?;

    // 2. Scalar ops (+ - * /), Iterator::sum, and Tie-aware is_jointly_linear
    let n_sum = u.int_in_range(0_usize..=3)?;
    let mut sum_terms = Vec::with_capacity(n_sum);
    let mut sum_params = Parameters::new();
    for i in 0..n_sum {
        let (leaf, vals) = draw_builtin_leaf_1d(u, &format!("s{i}_"), Regime::Smooth)?;
        for (name, val) in vals {
            sum_params.insert(Parameter::new(name, val)).expect("insert");
        }
        sum_terms.push(leaf);
    }
    let summed: Model<f64> = sum_terms.into_iter().sum();
    let sum_kinks = model_kink_x_coords(&summed, &sum_params);
    let sum_xs_fd: Vec<f64> = xs
        .iter()
        .copied()
        .filter(|&xi| {
            sum_kinks
                .iter()
                .all(|&(kx, margin)| (xi - kx).abs() >= margin)
        })
        .collect();
    let c_scale = draw_smooth_f64(u, 0.5, 2.5)?;
    let c_shift = draw_smooth_f64(u, -2.0, 2.0)?;
    let scalar_expr = (c_shift + (c_scale * summed.clone())) - (summed / (c_scale + 1.0));
    let sc_compiled = scalar_expr.compile(&sum_params).expect("scalar expr compiles");
    let sphi = sc_compiled.initial_phi().to_vec();
    let svel = vec![0.15_f64; sc_compiled.n_free()];
    if !sum_xs_fd.is_empty() {
        verify_compiled_ad_vs_fd(&sc_compiled, &sum_xs_fd, &sphi, &svel, "ScalarSum");
    }
    check_jointly_linear_invariance(u, &sc_compiled, &xs, &sphi, "ScalarSum")?;

    // Also check linear Tie preservation inside is_jointly_linear
    let g_a = Gaussian::new("ta_");
    let g_b = Gaussian::new("tb_");
    let tie_model = Model::leaf(g_a.clone()) + Model::leaf(g_b.clone());
    let mut tie_params = tie_model.make_params().expect("make_params");
    tie_params.set(g_a.amplitude(), 2.0).expect("set");
    tie_params.get_mut(g_a.amplitude().as_str()).expect("get").min = f64::NEG_INFINITY;
    tie_params.set(g_a.center(), 2.0).expect("set");
    tie_params.set(g_a.sigma(), 1.0).expect("set");
    tie_params.set(g_b.center(), 3.5).expect("set");
    tie_params.set(g_b.sigma(), 0.9).expect("set");
    tie_params
        .tie(g_b.amplitude(), Tie::scale(g_a.amplitude(), 1.5))
        .expect("tie scale");
    let tc = tie_model.compile(&tie_params).expect("compile tie model");
    let tphi = tc.initial_phi().to_vec();
    check_jointly_linear_invariance(u, &tc, &xs, &tphi, "TiedLinear")?;

    // 3. 1D operators: convolve, convolve_grid vs convolve, integrate_bins, integrate_bin_edges, warp_x
    let dx = 0.5_f64;
    let x_uni: Vec<f64> = (0..25).map(|i| (i as f64).mul_add(dx, -6.0)).collect();
    let sig_g = Gaussian::new("cs_");
    let ker_g = Gaussian::new("ck_");
    let half_steps = u.int_in_range(3_usize..=5)?;
    let half_width = (half_steps as f64) * dx;
    let m_fft = Model::leaf(sig_g.clone())
        .convolve_grid(Model::leaf(ker_g.clone()), dx, half_steps)
        .expect("convolve_grid");
    // Use non-integer oversampling count so `convolve` runs direct quadrature (not FFT).
    let n_quad = 2 * half_steps + 3;
    let m_quad = Model::leaf(sig_g.clone())
        .convolve(Model::leaf(ker_g.clone()), half_width, n_quad)
        .expect("convolve");
    let mut c_params = m_fft.make_params().expect("conv params");
    c_params.set(sig_g.amplitude(), draw_smooth_f64(u, 1.0, 5.0)?).expect("set");
    c_params.get_mut(sig_g.amplitude().as_str()).expect("get").min = f64::NEG_INFINITY;
    c_params.set(sig_g.center(), draw_smooth_f64(u, -0.8, 0.8)?).expect("set");
    c_params.set(sig_g.sigma(), draw_smooth_f64(u, 0.7, 1.3)?).expect("set");
    c_params.set(ker_g.amplitude(), 1.0).expect("set");
    c_params.set(ker_g.center(), 0.0).expect("set");
    c_params.set(ker_g.sigma(), draw_smooth_f64(u, 0.75, 1.2)?).expect("set");
    c_params.get_mut(ker_g.amplitude().as_str()).expect("get").vary = false;
    c_params.get_mut(ker_g.center().as_str()).expect("get").vary = false;

    let cf = m_fft.compile(&c_params).expect("compile fft 1d");
    let cq = m_quad.compile(&c_params).expect("compile quad 1d");
    let cphi = cf.initial_phi().to_vec();
    let cvel = vec![0.05_f64; cf.n_free()];
    let mut sc_f = EvalScratch::new(&cf, x_uni.len());
    let mut sc_q = EvalScratch::new(&cq, x_uni.len());
    let mut sc_pt = EvalScratch::new(&cf, 1);
    let yf = cf.eval(&mut sc_f, &x_uni, &cphi).expect("fft eval").to_vec();
    let yq = cq.eval(&mut sc_q, &x_uni, &cphi).expect("quad eval");
    // Exact FFT-vs-direct-quadrature parity (single-point eval bypasses the FFT fast path).
    for (i, &xi) in x_uni.iter().enumerate() {
        let y_pt = cf.eval(&mut sc_pt, &[xi], &cphi).expect("point quad eval");
        assert_close_tol(
            yf[i],
            y_pt[0],
            1e-12,
            1e-12,
            &format!("1D convolve_grid FFT vs direct quadrature[{i}]"),
        );
    }
    // Independent quadrature spacing comparison on strictly interior points.
    for i in half_steps..(x_uni.len() - half_steps) {
        assert_close_tol(
            yf[i],
            yq[i],
            1e-2,
            1e-2,
            &format!("1D convolve_grid vs convolve interior[{i}]"),
        );
    }
    verify_compiled_ad_vs_fd(&cf, &x_uni, &cphi, &cvel, "ConvolveGrid1D");
    verify_compiled_ad_vs_fd(&cq, &x_uni, &cphi, &cvel, "Convolve1D");
    check_jointly_linear_invariance(u, &cf, &x_uni, &cphi, "ConvolveGrid1D")?;

    // integrate_bins & integrate_bin_edges with bin_intervals
    let order = draw_gauss_order(u)?;
    let bin_m = Model::leaf(Gaussian::new("ib_"))
        .integrate_bins(dx, order)
        .expect("integrate_bins");
    let mut ib_params = bin_m.make_params().expect("ib params");
    ib_params.set("ib_amplitude", 3.0).expect("set");
    ib_params.get_mut("ib_amplitude").expect("get").min = f64::NEG_INFINITY;
    ib_params.set("ib_center", 1.5).expect("set");
    ib_params.set("ib_sigma", 0.9).expect("set");
    let cib = bin_m.compile(&ib_params).expect("compile integrate_bins");
    let ib_phi = cib.initial_phi().to_vec();
    let ib_vel = vec![0.1_f64; cib.n_free()];
    verify_compiled_ad_vs_fd(&cib, &xs, &ib_phi, &ib_vel, "IntegrateBins1D");
    check_jointly_linear_invariance(u, &cib, &xs, &ib_phi, "IntegrateBins1D")?;

    let edges = draw_sorted_grid(u, 7, -3.0, 4.0, 0.35)?;
    let bins = bin_intervals(&edges).expect("valid bin_intervals");
    let avg = u.arbitrary::<bool>()?;
    let be_m = Model::leaf(Gaussian::new("ibe_"))
        .integrate_bin_edges(order, avg)
        .expect("integrate_bin_edges");
    let mut ibe_params = be_m.make_params().expect("ibe params");
    ibe_params.set("ibe_amplitude", 2.5).expect("set");
    ibe_params.set("ibe_center", 0.5).expect("set");
    ibe_params.set("ibe_sigma", 1.1).expect("set");
    let cibe = be_m.compile(&ibe_params).expect("compile integrate_bin_edges");
    let ibe_phi = cibe.initial_phi().to_vec();
    verify_compiled_ad_vs_fd(&cibe, &bins, &ibe_phi, &[0.1; 3], "IntegrateBinEdges1D");

    // warp_x
    let outer = Lorentzian::new("wo_");
    let coord = Linear::new("wc_");
    let warped = Model::leaf(outer.clone())
        .warp_x(Model::leaf(coord.clone()))
        .expect("warp_x");
    let mut w_params = warped.make_params().expect("warp params");
    w_params.set(outer.amplitude(), 2.5).expect("set");
    w_params.get_mut(outer.amplitude().as_str()).expect("get").min = f64::NEG_INFINITY;
    w_params.set(outer.center(), 1.2).expect("set");
    w_params.set(outer.gamma(), 0.9).expect("set");
    w_params.set(coord.slope(), draw_smooth_f64(u, 0.5, 1.8)?).expect("set");
    w_params.set(coord.intercept(), draw_smooth_f64(u, -1.0, 1.0)?).expect("set");
    let cw = warped.compile(&w_params).expect("compile warp_x");
    let w_phi = cw.initial_phi().to_vec();
    verify_compiled_ad_vs_fd(&cw, &xs, &w_phi, &[0.08; 5], "WarpX");
    check_jointly_linear_invariance(u, &cw, &xs, &w_phi, "WarpX")?;

    // 4. 2D operators: convolve_grid_2d vs convolve_2d, integrate_bins_2d, integrate_bin_edges_2d
    let dxy = 0.5_f64;
    let n_side = 7_usize;
    let mut grid_2d = Vec::with_capacity(n_side * n_side);
    for iy in 0..n_side {
        let yv = (iy as f64).mul_add(dxy, -1.5);
        for ix in 0..n_side {
            let xv = (ix as f64).mul_add(dxy, -1.5);
            grid_2d.push([xv, yv]);
        }
    }
    let s2 = Gaussian2D::new("s2_");
    let k2 = Gaussian2D::new("k2_");
    let hs2 = 3_usize;
    let hw2 = (hs2 as f64) * dxy;
    let m2_fft = Model::leaf(s2.clone())
        .convolve_grid_2d(Model::leaf(k2.clone()), dxy, dxy, hs2, hs2)
        .expect("convolve_grid_2d");
    // Non-integer oversampling (n_u = n_v = 9 -> du = 3.0/8 = 0.375, dxy/du = 4/3) forces direct quadrature.
    let m2_quad = Model::leaf(s2.clone())
        .convolve_2d(Model::leaf(k2.clone()), hw2, hw2, 9, 9)
        .expect("convolve_2d");
    let mut p2 = m2_fft.make_params().expect("2d conv params");
    p2.set(s2.amplitude(), 2.5).expect("set");
    p2.get_mut(s2.amplitude().as_str()).expect("get").min = f64::NEG_INFINITY;
    p2.set(s2.center_x(), draw_smooth_f64(u, -0.4, 0.4)?).expect("set");
    p2.set(s2.center_y(), draw_smooth_f64(u, -0.4, 0.4)?).expect("set");
    p2.set(s2.sigma_x(), draw_smooth_f64(u, 0.9, 1.3)?).expect("set");
    p2.set(s2.sigma_y(), draw_smooth_f64(u, 0.9, 1.3)?).expect("set");
    p2.set(s2.theta(), draw_smooth_f64(u, -1.0, 1.0)?).expect("set");
    p2.set(k2.amplitude(), 1.0).expect("set");
    p2.set(k2.center_x(), 0.0).expect("set");
    p2.set(k2.center_y(), 0.0).expect("set");
    p2.set(k2.sigma_x(), 0.85).expect("set");
    p2.set(k2.sigma_y(), 0.85).expect("set");
    p2.set(k2.theta(), 0.0).expect("set");
    for fixed_id in [k2.amplitude(), k2.center_x(), k2.center_y(), k2.theta()] {
        p2.get_mut(fixed_id.as_str()).expect("get").vary = false;
    }

    let c2f = m2_fft.compile(&p2).expect("compile 2d fft");
    let c2q = m2_quad.compile(&p2).expect("compile 2d quad");
    let phi2 = c2f.initial_phi().to_vec();
    let mut sc2f = EvalScratch::new(&c2f, grid_2d.len());
    let mut sc2q = EvalScratch::new(&c2q, grid_2d.len());
    let mut sc2pt = EvalScratch::new(&c2f, 1);
    let y2f = c2f.eval(&mut sc2f, &grid_2d, &phi2).expect("2d fft eval").to_vec();
    let y2q = c2q.eval(&mut sc2q, &grid_2d, &phi2).expect("2d quad eval");
    for iy in 2..(n_side - 2) {
        for ix in 2..(n_side - 2) {
            let idx = iy * n_side + ix;
            let y2_pt = c2f
                .eval(&mut sc2pt, &[grid_2d[idx]], &phi2)
                .expect("2d point quad eval");
            assert_close_tol(
                y2f[idx],
                y2_pt[0],
                1e-12,
                1e-12,
                &format!("2D convolve_grid_2d FFT vs direct quadrature({ix},{iy})"),
            );
            assert_close_tol(
                y2f[idx],
                y2q[idx],
                1e-2,
                1e-2,
                &format!("2D convolve_grid_2d vs convolve_2d interior({ix},{iy})"),
            );
        }
    }
    let c2_vel = vec![0.04_f64; c2f.n_free()];
    verify_compiled_ad_vs_fd(&c2f, &grid_2d, &phi2, &c2_vel, "ConvolveGrid2D");
    verify_compiled_ad_vs_fd(&c2q, &grid_2d[..9], &phi2, &c2_vel, "Convolve2D");
    check_jointly_linear_invariance(u, &c2f, &grid_2d, &phi2, "ConvolveGrid2D")?;

    // 2D integrate_bins_2d & integrate_bin_edges_2d
    let ib2 = Model::leaf(Gaussian2D::new("ib2_"))
        .integrate_bins_2d(0.5, 0.5, order)
        .expect("integrate_bins_2d");
    let mut pib2 = ib2.make_params().expect("ib2 params");
    pib2.set("ib2_amplitude", 2.0).expect("set");
    pib2.set("ib2_sigma_x", 1.0).expect("set");
    pib2.set("ib2_sigma_y", 0.9).expect("set");
    let cib2 = ib2.compile(&pib2).expect("compile ib2");
    let ib2_phi = cib2.initial_phi().to_vec();
    verify_compiled_ad_vs_fd(&cib2, &grid_2d[..9], &ib2_phi, &[0.05; 6], "IntegrateBins2D");

    let x_e = [-2.0, -0.6, 0.8, 2.2];
    let y_e = [-1.5, 0.0, 1.5];
    let boxes = bin_intervals_2d(&x_e, &y_e).expect("valid bin_intervals_2d");
    let ibe2 = Model::leaf(Gaussian2D::new("ibe2_"))
        .integrate_bin_edges_2d(order, u.arbitrary()?)
        .expect("integrate_bin_edges_2d");
    let mut pibe2 = ibe2.make_params().expect("ibe2 params");
    pibe2.set("ibe2_amplitude", 2.0).expect("set");
    pibe2.set("ibe2_sigma_x", 1.1).expect("set");
    pibe2.set("ibe2_sigma_y", 0.95).expect("set");
    let cibe2 = ibe2.compile(&pibe2).expect("compile ibe2");
    let ibe2_phi = cibe2.initial_phi().to_vec();
    verify_compiled_ad_vs_fd(&cibe2, &boxes, &ibe2_phi, &[0.05; 6], "IntegrateBinEdges2D");

    Ok(())
}

/// Fuzz harness entrypoint for Target 05 (`dag_tape_and_operators`), shared between
/// stable `arbtest` and nightly `cargo-fuzz`.
pub fn fuzz_dag_tape_and_operators(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match draw_regime(u)? {
        Regime::Adversarial => run_adversarial(u),
        Regime::Smooth => run_smooth(u),
    }
}
