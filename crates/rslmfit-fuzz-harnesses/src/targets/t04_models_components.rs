//! Target 04 (`models_and_components`): Layer 3 built-in model and component fuzzing.
//!
//! Covers all 11 built-in model families in `rslmfit::models` (37 structs, 1D and 2D) plus
//! `DualComponent`, `FdComponent` (`Forward`, `Central`, `Ridders`), `MapDomain`, and
//! `FixedCurve` (closure and PCHIP).

use arbitrary::Unstructured;
use rslmfit::models::{
    BSpline, BoundaryMode, Gaussian, Gaussian2D, TensorBSpline2D,
};
use rslmfit::{
    AnalyticKernel, Component, Dual, DualComponent, Extrapolation, FdComponent, FdMode,
    FixedCurve, Jet2, MapDomain, Model, ParamLinearity, ParamSpec, Scalar, dual_component,
};

use crate::model_gen::draw_builtin_leaf_1d_by_tag;
use crate::rng::{
    Regime, central_fd_4pt, draw_adversarial_f64, draw_regime, draw_smooth_f64, draw_sorted_grid,
};

fn assert_close_with_tol(lhs: f64, rhs: f64, abs_tol: f64, rel_tol: f64, ctx: &str) {
    let scale = lhs.abs().max(rhs.abs());
    let tol = rel_tol.mul_add(scale, abs_tol);
    let diff = (lhs - rhs).abs();
    assert!(
        lhs.is_finite() && rhs.is_finite() && diff <= tol,
        "{ctx}: lhs={lhs:?} vs rhs={rhs:?} (diff={diff:?}, tol={tol:?})"
    );
}

fn exercise_component_adversarial<X: Copy + Send + Sync + 'static>(
    comp: &dyn Component<X>,
    x: &[X],
    local_p: &[f64],
    local_v: &[f64],
    local_a: &[f64],
) {
    let m = x.len();
    let k = comp.param_specs().len();
    assert_eq!(local_p.len(), k);

    let mut out = vec![0.0_f64; m];
    comp.eval_into(x, local_p, &mut out);

    let mut out_j = vec![0.0_f64; m];
    let mut jac = vec![0.0_f64; k * m];
    let _ = comp.eval_and_jacobian_into(x, local_p, &mut out_j, &mut jac);

    let jets: Vec<Jet2> = (0..k)
        .map(|i| Jet2::new(local_p[i], local_v[i], local_a[i]))
        .collect();
    let mut out_jet = vec![Jet2::constant(0.0); m];
    let _ = comp.eval_jet2_into(x, &jets, &mut out_jet);

    let mut out_x = vec![0.0_f64; m];
    let mut df_dx = vec![0.0_f64; m];
    let _ = comp.eval_x_deriv_into(x, local_p, &mut out_x, &mut df_dx);

    for bspec in comp.bound_derived_specs() {
        let mut g = vec![0.0_f64; k];
        let _ = (bspec.spec.eval)(local_p);
        (bspec.spec.grad)(local_p, &mut g);
    }
}

fn draw_adv_vec(u: &mut Unstructured<'_>, n: usize) -> arbitrary::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(draw_adversarial_f64(u)?);
    }
    Ok(out)
}

fn draw_smooth_vec(
    u: &mut Unstructured<'_>,
    n: usize,
    lo: f64,
    hi: f64,
) -> arbitrary::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(draw_smooth_f64(u, lo, hi)?);
    }
    Ok(out)
}

/// Exercise `eval_into`, `eval_and_jacobian_into`, `eval_jet2_into`, `eval_x_deriv_into`,
/// and `bound_derived_specs` against central FD for a smooth `Component<X>`.
fn verify_component_smooth<X: Copy + Send + Sync + 'static>(
    comp: &dyn Component<X>,
    x: &[X],
    local_p: &[f64],
    local_v: &[f64],
    local_a: &[f64],
    jac_abs_tol: f64,
    jac_rel_tol: f64,
) {
    let m = x.len();
    let k = comp.param_specs().len();
    assert_eq!(local_p.len(), k);
    let label = comp.kind_name();

    let mut out = vec![0.0_f64; m];
    comp.eval_into(x, local_p, &mut out);

    let mut out_j = vec![0.0_f64; m];
    let mut jac = vec![0.0_f64; k * m];
    let has_jac = comp.eval_and_jacobian_into(x, local_p, &mut out_j, &mut jac);

    let jets: Vec<Jet2> = (0..k)
        .map(|i| Jet2::new(local_p[i], local_v[i], local_a[i]))
        .collect();
    let mut out_jet = vec![Jet2::constant(0.0); m];
    let has_jet = comp.eval_jet2_into(x, &jets, &mut out_jet);

    if has_jac {
        for i in 0..m {
            assert!(
                out[i].is_finite() && out_j[i].is_finite(),
                "{label} non-finite eval/eval_and_jacobian[{i}]: eval={:?}, jac_val={:?}",
                out[i],
                out_j[i]
            );
            assert_close_with_tol(
                out[i],
                out_j[i],
                1e-12,
                1e-12,
                &format!("{label} eval vs eval_and_jacobian[{i}]"),
            );
        }
    }

    if has_jet {
        for i in 0..m {
            assert!(
                out[i].is_finite() && out_jet[i].val.is_finite(),
                "{label} non-finite eval/jet2.val[{i}]: eval={:?}, jet_val={:?}",
                out[i],
                out_jet[i].val
            );
            assert_close_with_tol(
                out[i],
                out_jet[i].val,
                1e-12,
                1e-12,
                &format!("{label} eval vs jet2.val[{i}]"),
            );
        }
    }

    // 1st-order Jacobian columns vs 4-point central FD
    if has_jac && k > 0 && m > 0 {
        let mut p_tmp = local_p.to_vec();
        let mut f_tmp = vec![0.0_f64; m];
        for j in 0..k {
            let p0 = local_p[j];
            let h = 1e-6 * (1.0 + p0.abs());
            let spec = comp.param_specs()[j];
            if (spec.min.is_finite() && 2.0_f64.mul_add(-h, p0) < spec.min)
                || (spec.max.is_finite() && 2.0_f64.mul_add(h, p0) > spec.max)
            {
                continue;
            }
            let mut eval_at = |pv: f64, buf: &mut [f64]| {
                p_tmp[j] = pv;
                comp.eval_into(x, &p_tmp, buf);
            };
            let mut fp1 = vec![0.0_f64; m];
            let mut fm1 = vec![0.0_f64; m];
            let mut fp2 = vec![0.0_f64; m];
            let mut fm2 = vec![0.0_f64; m];
            eval_at(p0 + h, &mut fp1);
            eval_at(p0 - h, &mut fm1);
            eval_at(2.0_f64.mul_add(h, p0), &mut fp2);
            eval_at((-2.0_f64).mul_add(h, p0), &mut fm2);
            eval_at(p0, &mut f_tmp);

            for i in 0..m {
                let vals = [f_tmp[i], fp1[i], fm1[i], fp2[i], fm2[i]];
                assert!(
                    vals.iter().all(|v| v.is_finite()),
                    "{label} non-finite FD stencil for d/d({})[{i}]: {vals:?}",
                    spec.name
                );
                let ad = jac[j * m + i];
                assert!(
                    ad.is_finite(),
                    "{label} non-finite analytic Jacobian d/d({})[{i}]: {ad:?}",
                    spec.name
                );
                if vals.iter().any(|v| v.abs() > 1e100) || ad.abs() > 1e100 {
                    continue;
                }
                let fd = 8.0_f64.mul_add(fp1[i] - fm1[i], fm2[i] - fp2[i]) / (12.0 * h);
                assert!(
                    fd.is_finite(),
                    "{label} non-finite FD derivative d/d({})[{i}]: {fd:?}",
                    spec.name
                );
                if fd.abs() > 1e100 {
                    continue;
                }
                let ulp_floor = 64.0 * f64::EPSILON * f_tmp[i].abs() / h;
                assert_close_with_tol(
                    ad,
                    fd,
                    jac_abs_tol + ulp_floor,
                    jac_rel_tol,
                    &format!("{label} d/d({})[{i}]", spec.name),
                );
            }
        }
    }

    // 2nd-order Jet2 directional checks vs eval_and_jacobian directional FD
    if has_jet && has_jac && k > 0 && m > 0 {
        let mut dir_d1 = vec![0.0_f64; m];
        for (i, d1_slot) in dir_d1.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc = jac[j * m + i].mul_add(local_v[j], acc);
            }
            *d1_slot = acc;
            assert!(
                out_jet[i].d1.is_finite() && acc.is_finite(),
                "{label} non-finite jet2.d1/J*v[{i}]: jet.d1={:?}, acc={acc:?}",
                out_jet[i].d1
            );
            if acc.abs() <= 1e100 && out_jet[i].d1.abs() <= 1e100 {
                let ulp_d1 = 64.0 * f64::EPSILON * out[i].abs();
                assert_close_with_tol(
                    out_jet[i].d1,
                    acc,
                    1e-12 + ulp_d1,
                    1e-12,
                    &format!("{label} jet2.d1 vs J*v[{i}]"),
                );
            }
        }

        let p_norm = local_p.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let h = 1e-5_f64 * (1.0 + p_norm);
        let h2 = 2.0 * h;
        let eval_path = |t: f64| -> Vec<f64> {
            (0..k)
                .map(|j| (0.5 * local_a[j]).mul_add(t * t, local_v[j].mul_add(t, local_p[j])))
                .collect()
        };
        let can_perturb = (0..k).all(|j| {
            let spec = comp.param_specs()[j];
            [h, -h, h2, -h2].into_iter().all(|t| {
                let pt = (0.5 * local_a[j]).mul_add(t * t, local_v[j].mul_add(t, local_p[j]));
                (!spec.min.is_finite() || pt >= spec.min)
                    && (!spec.max.is_finite() || pt <= spec.max)
            })
        });
        if can_perturb {
            let p_p1 = eval_path(h);
            let p_m1 = eval_path(-h);
            let p_p2 = eval_path(h2);
            let p_m2 = eval_path(-h2);
            let mut op1 = vec![0.0_f64; m];
            let mut om1 = vec![0.0_f64; m];
            let mut op2 = vec![0.0_f64; m];
            let mut om2 = vec![0.0_f64; m];
            let mut jp1 = vec![0.0_f64; k * m];
            let mut jm1 = vec![0.0_f64; k * m];
            let mut jp2 = vec![0.0_f64; k * m];
            let mut jm2 = vec![0.0_f64; k * m];
            if comp.eval_and_jacobian_into(x, &p_p1, &mut op1, &mut jp1)
                && comp.eval_and_jacobian_into(x, &p_m1, &mut om1, &mut jm1)
                && comp.eval_and_jacobian_into(x, &p_p2, &mut op2, &mut jp2)
                && comp.eval_and_jacobian_into(x, &p_m2, &mut om2, &mut jm2)
            {
                let d1_at = |jac_buf: &[f64], t: f64, i: usize| -> f64 {
                    let mut acc = 0.0_f64;
                    for j in 0..k {
                        let vt = local_a[j].mul_add(t, local_v[j]);
                        acc = jac_buf[j * m + i].mul_add(vt, acc);
                    }
                    acc
                };
                for i in 0..m {
                    let d1_p1 = d1_at(&jp1, h, i);
                    let d1_m1 = d1_at(&jm1, -h, i);
                    let d1_p2 = d1_at(&jp2, h2, i);
                    let d1_m2 = d1_at(&jm2, -h2, i);
                    let jd2 = out_jet[i].d2;
                    assert!(
                        jd2.is_finite()
                            && d1_p1.is_finite()
                            && d1_m1.is_finite()
                            && d1_p2.is_finite()
                            && d1_m2.is_finite(),
                        "{label} non-finite jet2.d2 inputs[{i}]: jd2={jd2:?}, d1_p1={d1_p1:?}, d1_m1={d1_m1:?}"
                    );
                    if jd2.abs() > 1e100
                        || d1_p1.abs() > 1e100
                        || d1_m1.abs() > 1e100
                        || d1_p2.abs() > 1e100
                        || d1_m2.abs() > 1e100
                    {
                        continue;
                    }
                    let fd2 = 8.0_f64.mul_add(d1_p1 - d1_m1, d1_m2 - d1_p2) / (12.0 * h);
                    assert!(fd2.is_finite(), "{label} non-finite jet2 fd2[{i}]: {fd2:?}");
                    if fd2.abs() > 1e100 {
                        continue;
                    }
                    let ulp2 = 64.0 * f64::EPSILON * dir_d1[i].abs() / h;
                    assert_close_with_tol(
                        jd2,
                        fd2,
                        1e-4 + ulp2,
                        1e-4,
                        &format!("{label} jet2.d2[{i}]"),
                    );
                }
            }
        }
    }

    // Derived quantity gradients vs 4-point central FD
    for bspec in comp.bound_derived_specs() {
        let val0 = (bspec.spec.eval)(local_p);
        let mut grad = vec![0.0_f64; k];
        (bspec.spec.grad)(local_p, &mut grad);
        assert!(
            val0.is_finite() && grad.iter().all(|g| g.is_finite()),
            "{label}.{} non-finite derived value/grad: val={val0:?}, grad={grad:?}",
            bspec.spec.name
        );
        for j in 0..k {
            let p0 = local_p[j];
            let spec = comp.param_specs()[j];
            let h = 1e-6 * (1.0 + p0.abs());
            if (spec.min.is_finite() && 2.0_f64.mul_add(-h, p0) < spec.min)
                || (spec.max.is_finite() && 2.0_f64.mul_add(h, p0) > spec.max)
            {
                continue;
            }
            let p_ref = std::cell::RefCell::new(local_p.to_vec());
            if let Some(fd) = central_fd_4pt(
                |pv| {
                    let mut p_mut = p_ref.borrow_mut();
                    p_mut[j] = pv;
                    let v = (bspec.spec.eval)(&p_mut);
                    p_mut[j] = p0;
                    v
                },
                p0,
            ) {
                // Bortel and Hypermet FWHM/mode/height gradients use internal 1e-5..1e-6 FD.
                let is_internal_fd = (label == "Bortel"
                    && matches!(bspec.spec.name, "mode" | "height" | "fwhm"))
                    || (label == "SkewedGaussian"
                        && matches!(bspec.spec.name, "mode" | "height" | "fwhm"))
                    || (matches!(label, "Hypermet" | "BilateralHypermet")
                        && bspec.spec.name == "fwhm");
                let (abs_t, rel_t) = if is_internal_fd {
                    (1e-4, 1e-4)
                } else {
                    (1e-6, 1e-5)
                };
                let ulp_floor = 64.0 * f64::EPSILON * val0.abs() / h;
                assert_close_with_tol(
                    grad[j],
                    fd,
                    abs_t + ulp_floor,
                    rel_t,
                    &format!("{label}.{} d/d({})", bspec.spec.name, spec.name),
                );
            }
        }
    }
}

fn verify_x_deriv_1d(comp: &dyn Component<f64>, x: &[f64], local_p: &[f64]) {
    let m = x.len();
    let mut out_v = vec![0.0_f64; m];
    let mut df_dx = vec![0.0_f64; m];
    if !comp.eval_x_deriv_into(x, local_p, &mut out_v, &mut df_dx) {
        return;
    }
    let mut eval_out = vec![0.0_f64; m];
    comp.eval_into(x, local_p, &mut eval_out);
    for i in 0..m {
        assert!(
            eval_out[i].is_finite() && out_v[i].is_finite() && df_dx[i].is_finite(),
            "{} non-finite eval_x_deriv[{i}] at x={}: eval={:?}, out_v={:?}, df_dx={:?}",
            comp.kind_name(),
            x[i],
            eval_out[i],
            out_v[i],
            df_dx[i]
        );
        assert_close_with_tol(
            eval_out[i],
            out_v[i],
            1e-12,
            1e-12,
            &format!("{} eval_x_deriv val[{i}]", comp.kind_name()),
        );
        let xi = x[i];
        if let Some(fd) = central_fd_4pt(
            |t| {
                let mut buf = [0.0_f64; 1];
                comp.eval_into(&[t], local_p, &mut buf);
                buf[0]
            },
            xi,
        ) && df_dx[i].abs() <= 1e100
        {
            let h = 1e-6 * (1.0 + xi.abs());
            let ulp_floor = 64.0 * f64::EPSILON * eval_out[i].abs() / h;
            assert_close_with_tol(
                df_dx[i],
                fd,
                1e-6 + ulp_floor,
                1e-5,
                &format!("{} eval_x_deriv[{i}] at x={xi}", comp.kind_name()),
            );
        }
    }
}

fn smooth_1d_grid_for_leaf(
    u: &mut Unstructured<'_>,
    comp: &dyn Component<f64>,
    local_p: &[f64],
    m: usize,
) -> arbitrary::Result<Vec<f64>> {
    let kind = comp.kind_name();
    let needs_positive_x = matches!(
        kind,
        "Planck"
            | "FermiDirac"
            | "BoseEinstein"
            | "PowerLaw"
            | "LogPolynomial"
            | "Hill"
            | "MichaelisMenten"
            | "StretchedExponential"
            | "ResolutionCurve"
    );
    let mut xs = if needs_positive_x {
        draw_sorted_grid(u, m, 0.35, 7.5, 0.05)?
    } else if kind == "BSpline" {
        draw_sorted_grid(u, m, -7.8, 7.8, 0.05)?
    } else {
        draw_sorted_grid(u, m, -6.0, 6.0, 0.05)?
    };

    // Shift individual points away from piecewise C1/C2 kinks so 4-pt FD stays smooth.
    if kind == "SplitGaussian" && local_p.len() >= 4 {
        let mu = local_p[1];
        let margin = 0.08 * local_p[2].max(local_p[3]).max(1.0);
        xs.retain(|&xi| (xi - mu).abs() >= margin);
    } else if kind == "CrystalBall" && local_p.len() >= 4 {
        let join_x = local_p[3].mul_add(-local_p[2], local_p[1]);
        xs.retain(|&xi| (xi - join_x).abs() >= 0.08 * local_p[2].max(1.0));
    }
    Ok(xs)
}

fn run_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let m = u.int_in_range(0_usize..=32)?;
    let x1 = draw_adv_vec(u, m)?;
    let mut x2 = Vec::with_capacity(m);
    for _ in 0..m {
        x2.push([draw_adversarial_f64(u)?, draw_adversarial_f64(u)?]);
    }

    // 1. Random 1D built-in component (covering all 35 1D structs across the 11 families)
    let tag = u.int_in_range(0_u8..=34)?;
    let (model, vals) = draw_builtin_leaf_1d_by_tag(u, "c_", Regime::Adversarial, tag)?;
    let leaves = model.leaves();
    let comp = leaves[0].as_ref();
    let k = comp.param_specs().len();
    let local_p: Vec<f64> = vals.iter().map(|(_, v)| *v).collect();
    let local_v = draw_adv_vec(u, k)?;
    let local_a = draw_adv_vec(u, k)?;
    exercise_component_adversarial(comp, &x1, &local_p, &local_v, &local_a);

    // 2. 2D models: Gaussian2D & TensorBSpline2D on [f64; 2]
    let g2 = Gaussian2D::new("g2_");
    let gp = draw_adv_vec(u, g2.param_specs().len())?;
    let gv = draw_adv_vec(u, g2.param_specs().len())?;
    let ga = draw_adv_vec(u, g2.param_specs().len())?;
    exercise_component_adversarial(&g2, &x2, &gp, &gv, &ga);

    let dx = u.int_in_range(0_usize..=3)?;
    let dy = u.int_in_range(0_usize..=3)?;
    let nx = dx + 1 + u.int_in_range(0_usize..=2)?;
    let ny = dy + 1 + u.int_in_range(0_usize..=2)?;
    let mode = if u.arbitrary::<bool>()? {
        BoundaryMode::Zero
    } else {
        BoundaryMode::Clamp
    };
    let ts = TensorBSpline2D::uniform("ts_", -4.0, 4.0, nx, dx, -4.0, 4.0, ny, dy)
        .expect("valid TensorBSpline2D")
        .with_boundary_mode(mode);
    let tp = draw_adv_vec(u, ts.param_specs().len())?;
    let tv = draw_adv_vec(u, ts.param_specs().len())?;
    let ta = draw_adv_vec(u, ts.param_specs().len())?;
    exercise_component_adversarial(&ts, &x2, &tp, &tv, &ta);

    // 3. Component adapters: DualComponent, FdComponent (all 3 FdMode), MapDomain, FixedCurve
    let dc = dual_component!(
        "dc_",
        "DualTest",
        [
            ParamSpec::new("a", 1.0, ParamLinearity::Linear),
            ParamSpec::new("b", 0.5, ParamLinearity::Nonlinear),
        ],
        |x: f64, p| p[0] * (p[1] * S::constant(x)).sin()
    );
    let dp = draw_adv_vec(u, 2)?;
    let dv = draw_adv_vec(u, 2)?;
    let da = draw_adv_vec(u, 2)?;
    exercise_component_adversarial(&dc, &x1, &dp, &dv, &da);

    let fd_mode = match u.int_in_range(0_u8..=2)? {
        0 => FdMode::Forward,
        1 => FdMode::Central,
        _ => FdMode::Ridders,
    };
    let fd_comp = FdComponent::new(
        "fd_",
        "FdTest",
        vec![
            ParamSpec::new("a", 1.0, ParamLinearity::Linear).with_bounds(-10.0, 10.0),
            ParamSpec::new("b", 0.5, ParamLinearity::Nonlinear),
        ],
        |xs: &[f64], p: &[f64], out: &mut [f64]| {
            for (&xi, oi) in xs.iter().zip(out.iter_mut()) {
                *oi = p[0] * (-p[1] * xi * xi).exp();
            }
        },
    )
    .with_fd_mode(fd_mode)
    .with_step(draw_adversarial_f64(u)?);
    exercise_component_adversarial(&fd_comp, &x1, &dp, &dv, &da);

    let mapped = MapDomain::new(Gaussian::new("mg_"), |pt: [f64; 2]| pt[0] + pt[1]);
    let mp = draw_adv_vec(u, mapped.param_specs().len())?;
    let mv = draw_adv_vec(u, mapped.param_specs().len())?;
    let ma = draw_adv_vec(u, mapped.param_specs().len())?;
    exercise_component_adversarial(&mapped, &x2, &mp, &mv, &ma);

    let extrap = match u.int_in_range(0_u8..=2)? {
        0 => Extrapolation::Clamp,
        1 => Extrapolation::Zero,
        _ => Extrapolation::Linear,
    };
    let fc_closure = FixedCurve::new("fcc_", |x: f64| x.sin());
    exercise_component_adversarial(&fc_closure, &x1, &[], &[], &[]);
    let fc_pchip = FixedCurve::from_xy("fcp_", &[-2.0, -0.5, 1.0, 3.0], &[0.5, 1.8, -0.2, 1.1], extrap)
        .expect("valid PCHIP curve");
    exercise_component_adversarial(&fc_pchip, &x1, &[], &[], &[]);
    for &xi in &x1 {
        let _ = fc_pchip.eval_pchip_derivatives(xi);
    }

    Ok(())
}

fn run_smooth(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let m = u.int_in_range(2_usize..=16)?;

    // 1. Verify a 1D built-in component (Regime B smoothly covers all 35 structs across fuzz iterations)
    let tag = u.int_in_range(0_u8..=34)?;
    let (model, vals) = draw_builtin_leaf_1d_by_tag(u, "c_", Regime::Smooth, tag)?;
    let leaves = model.leaves();
    let comp = leaves[0].as_ref();
    let k = comp.param_specs().len();
    let local_p: Vec<f64> = vals.iter().map(|(_, v)| *v).collect();
    let local_v = draw_smooth_vec(u, k, -1.5, 1.5)?;
    let local_a = draw_smooth_vec(u, k, -1.5, 1.5)?;
    let xs = smooth_1d_grid_for_leaf(u, comp, &local_p, m)?;

    if !xs.is_empty() {
        verify_component_smooth(comp, &xs, &local_p, &local_v, &local_a, 1e-6, 1e-5);
        if comp.kind_name() != "BSpline" {
            verify_x_deriv_1d(comp, &xs, &local_p);
        }
    }

    // 2. BSpline & TensorBSpline2D partition-of-unity + BSpline eval_x_deriv_into across deg 0..=3
    let bs_deg = u.int_in_range(0_usize..=3)?;
    let bs_n = bs_deg + 1 + u.int_in_range(0_usize..=4)?;
    let bs_mode = if u.arbitrary::<bool>()? {
        BoundaryMode::Zero
    } else {
        BoundaryMode::Clamp
    };
    let bs = BSpline::uniform("bs_", -4.0, 4.0, bs_n, bs_deg)
        .expect("valid uniform BSpline")
        .with_boundary_mode(bs_mode);
    let bs_coeffs = draw_smooth_vec(u, bs.n_basis(), -2.5, 2.5)?;
    let bs_knots = bs.knots();
    let bs_x_cand = draw_sorted_grid(u, 10, -5.2, 5.2, 0.1)?;
    let bs_x_safe: Vec<f64> = bs_x_cand
        .into_iter()
        .filter(|&xi| bs_knots.iter().all(|&xk| (xi - xk).abs() >= 0.05))
        .collect();
    if !bs_x_safe.is_empty() {
        verify_x_deriv_1d(&bs, &bs_x_safe, &bs_coeffs);
    }
    let ones_1d = vec![1.0_f64; bs.n_basis()];
    let x_pou = draw_sorted_grid(u, 8, -4.0, 4.0, 0.05)?;
    let mut pou_out = vec![0.0_f64; x_pou.len()];
    bs.eval_into(&x_pou, &ones_1d, &mut pou_out);
    for (&xi, &sum_b) in x_pou.iter().zip(pou_out.iter()) {
        assert!(
            (sum_b - 1.0).abs() <= 1e-12,
            "BSpline(deg={bs_deg}, n={bs_n}) partition of unity violated at x={xi}: sum={sum_b:?}"
        );
    }
    // Out-of-domain boundary mode check
    let mut oob = [0.0_f64; 2];
    bs.eval_into(&[-5.5, 5.5], &ones_1d, &mut oob);
    match bs_mode {
        BoundaryMode::Zero => assert!(oob[0] == 0.0 && oob[1] == 0.0),
        BoundaryMode::Clamp => {
            assert!((oob[0] - 1.0).abs() <= 1e-12 && (oob[1] - 1.0).abs() <= 1e-12);
        }
    }

    // 3. 2D components: Gaussian2D & TensorBSpline2D
    let mut pts_2d = Vec::with_capacity(m.min(12));
    for _ in 0..m.min(12) {
        pts_2d.push([
            draw_smooth_f64(u, -3.8, 3.8)?,
            draw_smooth_f64(u, -3.8, 3.8)?,
        ]);
    }
    let g2 = Gaussian2D::new("g2_");
    let g2p = vec![
        draw_smooth_f64(u, 0.5, 6.0)?,
        draw_smooth_f64(u, -2.0, 2.0)?,
        draw_smooth_f64(u, -2.0, 2.0)?,
        draw_smooth_f64(u, 0.4, 3.0)?,
        draw_smooth_f64(u, 0.4, 3.0)?,
        draw_smooth_f64(u, -3.0, 3.0)?,
    ];
    let g2v = draw_smooth_vec(u, 6, -1.0, 1.0)?;
    let g2a = draw_smooth_vec(u, 6, -1.0, 1.0)?;
    verify_component_smooth(&g2, &pts_2d, &g2p, &g2v, &g2a, 1e-6, 1e-5);

    let dx = u.int_in_range(0_usize..=3)?;
    let dy = u.int_in_range(0_usize..=3)?;
    let nx = dx + 1 + u.int_in_range(0_usize..=2)?;
    let ny = dy + 1 + u.int_in_range(0_usize..=2)?;
    let ts_mode = if u.arbitrary::<bool>()? {
        BoundaryMode::Zero
    } else {
        BoundaryMode::Clamp
    };
    let ts = TensorBSpline2D::uniform("ts_", -4.0, 4.0, nx, dx, -4.0, 4.0, ny, dy)
        .expect("valid TensorBSpline2D")
        .with_boundary_mode(ts_mode);
    let ones_2d = vec![1.0_f64; ts.n_basis()];
    let mut pou_2d = vec![0.0_f64; pts_2d.len()];
    ts.eval_into(&pts_2d, &ones_2d, &mut pou_2d);
    for (pt, &sum_b) in pts_2d.iter().zip(pou_2d.iter()) {
        assert!(
            (sum_b - 1.0).abs() <= 1e-12,
            "TensorBSpline2D partition of unity violated at {pt:?}: sum={sum_b:?}"
        );
    }
    let oob_2d = [[-5.5_f64, 0.0], [0.0, 5.5], [-5.5, 5.5]];
    let mut oob_2d_out = [0.0_f64; 3];
    ts.eval_into(&oob_2d, &ones_2d, &mut oob_2d_out);
    match ts_mode {
        BoundaryMode::Zero => assert!(oob_2d_out.iter().all(|&v| v == 0.0)),
        BoundaryMode::Clamp => {
            assert!(oob_2d_out.iter().all(|&v| (v - 1.0).abs() <= 1e-12));
        }
    }
    let tp = draw_smooth_vec(u, ts.n_basis(), -2.0, 2.0)?;
    let tv = draw_smooth_vec(u, ts.n_basis(), -1.0, 1.0)?;
    let ta = draw_smooth_vec(u, ts.n_basis(), -1.0, 1.0)?;
    // Keep FD checks strictly on interior points `pts_2d` in [-3.8, 3.8]^2 where Clamp is smooth.
    verify_component_smooth(&ts, &pts_2d, &tp, &tv, &ta, 1e-6, 1e-5);
    // Also exercise out-of-domain evaluation paths without FD assertions.
    let mut oob_j_val = [0.0_f64; 3];
    let mut oob_jac = vec![0.0_f64; ts.n_basis() * 3];
    let mut oob_jet = [Jet2::constant(0.0); 3];
    let tp_jets: Vec<Jet2> = (0..ts.n_basis())
        .map(|i| Jet2::new(tp[i], tv[i], ta[i]))
        .collect();
    assert!(ts.eval_and_jacobian_into(&oob_2d, &tp, &mut oob_j_val, &mut oob_jac));
    assert!(ts.eval_jet2_into(&oob_2d, &tp_jets, &mut oob_jet));
    assert!(
        oob_j_val.iter().all(|v| v.is_finite())
            && oob_jac.iter().all(|v| v.is_finite())
            && oob_jet
                .iter()
                .all(|j| j.val.is_finite() && j.d1.is_finite() && j.d2.is_finite())
    );

    // 4. Component adapters: DualComponent, FdComponent (Forward/Central/Ridders), MapDomain, FixedCurve
    let dc = dual_component!(
        "dc_",
        "DualSmooth",
        [
            ParamSpec::new("a", 1.0, ParamLinearity::Linear),
            ParamSpec::new("b", 0.5, ParamLinearity::Nonlinear),
            ParamSpec::new("c", 0.2, ParamLinearity::Nonlinear),
        ],
        |x: f64, p| p[0] * p[1].mul_add(S::constant(x), p[2]).sin()
    );
    let dp = vec![
        draw_smooth_f64(u, -4.0, 4.0)?,
        draw_smooth_f64(u, -1.5, 1.5)?,
        draw_smooth_f64(u, -2.0, 2.0)?,
    ];
    let dv = draw_smooth_vec(u, 3, -1.0, 1.0)?;
    let da = draw_smooth_vec(u, 3, -1.0, 1.0)?;
    let x_adapt = draw_sorted_grid(u, m.min(12), -3.0, 3.0, 0.05)?;
    verify_component_smooth(&dc, &x_adapt, &dp, &dv, &da, 1e-6, 1e-5);

    // Explicit custom AnalyticKernel implementation wrapped in DualComponent.
    #[derive(Debug)]
    struct CustomAnalyticExp;

    impl CustomAnalyticExp {
        fn eval_generic<S: Scalar>(x: f64, p: &[S]) -> S {
            let z = p[1].mul_add(S::constant(x), p[2]);
            p[0] * (-(z * z)).exp()
        }
    }

    impl AnalyticKernel<f64> for CustomAnalyticExp {
        fn eval_f64(&self, x: f64, params: &[f64]) -> f64 {
            Self::eval_generic(x, params)
        }

        fn eval_dual(&self, x: f64, params: &[Dual]) -> Dual {
            Self::eval_generic(x, params)
        }

        fn eval_jet2(&self, x: f64, params: &[Jet2]) -> Jet2 {
            Self::eval_generic(x, params)
        }
    }

    let ak_comp = DualComponent::new(
        "ak_",
        "CustomAnalyticExp",
        vec![
            ParamSpec::new("a", 1.0, ParamLinearity::Linear),
            ParamSpec::new("b", 0.5, ParamLinearity::Nonlinear),
            ParamSpec::new("c", 0.2, ParamLinearity::Nonlinear),
        ],
        CustomAnalyticExp,
    );
    verify_component_smooth(&ak_comp, &x_adapt, &dp, &dv, &da, 1e-6, 1e-5);

    // Cross-check a built-in component's analytic Jacobian against FdComponent(FdMode::Ridders).
    let g_ref = Gaussian::new("gr_");
    let g_p = vec![
        draw_smooth_f64(u, 0.5, 5.0)?,
        draw_smooth_f64(u, -2.0, 2.0)?,
        draw_smooth_f64(u, 0.4, 3.0)?,
    ];
    let g_ridders = FdComponent::new(
        "gr_rid_",
        "GaussianRidders",
        g_ref.param_specs().to_vec(),
        move |xs_in: &[f64], p: &[f64], out: &mut [f64]| {
            g_ref.eval_into(xs_in, p, out);
        },
    )
    .with_fd_mode(FdMode::Ridders);
    let g_analytic = Gaussian::new("gr_");
    let mn = x_adapt.len();
    let mut g_val_a = vec![0.0_f64; mn];
    let mut g_jac_a = vec![0.0_f64; 3 * mn];
    let mut g_val_r = vec![0.0_f64; mn];
    let mut g_jac_r = vec![0.0_f64; 3 * mn];
    assert!(g_analytic.eval_and_jacobian_into(&x_adapt, &g_p, &mut g_val_a, &mut g_jac_a));
    assert!(g_ridders.eval_and_jacobian_into(&x_adapt, &g_p, &mut g_val_r, &mut g_jac_r));
    for i in 0..mn {
        assert_close_with_tol(
            g_val_a[i],
            g_val_r[i],
            1e-12,
            1e-12,
            &format!("Gaussian analytic vs Ridders val[{i}]"),
        );
        for j in 0..3 {
            let ad = g_jac_a[j * mn + i];
            let rd = g_jac_r[j * mn + i];
            assert_close_with_tol(
                ad,
                rd,
                1e-6,
                1e-5,
                &format!("Gaussian analytic vs Ridders jac[{j}][{i}]"),
            );
        }
    }

    for (mode, abs_t, rel_t) in [
        (FdMode::Forward, 1e-4, 1e-4),
        (FdMode::Central, 1e-6, 1e-5),
        (FdMode::Ridders, 1e-6, 1e-5),
    ] {
        let fd_comp = FdComponent::new(
            "fd_",
            "FdSmooth",
            vec![
                ParamSpec::new("a", 1.0, ParamLinearity::Linear).with_bounds(-10.0, 10.0),
                ParamSpec::new("b", 0.5, ParamLinearity::Nonlinear).with_bounds(-5.0, 5.0),
                ParamSpec::new("c", 0.2, ParamLinearity::Nonlinear).with_bounds(-5.0, 5.0),
            ],
            |xs_in: &[f64], p: &[f64], out: &mut [f64]| {
                for (&xi, oi) in xs_in.iter().zip(out.iter_mut()) {
                    *oi = p[0] * p[1].mul_add(xi, p[2]).sin();
                }
            },
        )
        .with_fd_mode(mode);
        verify_component_smooth(&fd_comp, &x_adapt, &dp, &dv, &da, abs_t, rel_t);
    }

    let mapped = MapDomain::new(Gaussian::new("mg_"), |pt: [f64; 2]| 0.5 * (pt[0] + pt[1]));
    let mp = vec![
        draw_smooth_f64(u, 0.5, 5.0)?,
        draw_smooth_f64(u, -2.0, 2.0)?,
        draw_smooth_f64(u, 0.4, 3.0)?,
    ];
    let mv = draw_smooth_vec(u, 3, -1.0, 1.0)?;
    let ma = draw_smooth_vec(u, 3, -1.0, 1.0)?;
    verify_component_smooth(&mapped, &pts_2d, &mp, &mv, &ma, 1e-6, 1e-5);

    // PCHIP FixedCurve across all 3 Extrapolation variants
    let knots_x = draw_sorted_grid(u, 5, -3.0, 3.0, 0.5)?;
    let knots_y = draw_smooth_vec(u, 5, -3.0, 3.0)?;
    let extrap = match u.int_in_range(0_u8..=2)? {
        0 => Extrapolation::Clamp,
        1 => Extrapolation::Zero,
        _ => Extrapolation::Linear,
    };
    let pchip = FixedCurve::from_xy("fcp_", &knots_x, &knots_y, extrap)
        .expect("strictly increasing PCHIP knots");
    let query_raw = draw_sorted_grid(u, 10, knots_x[0] - 1.5, knots_x[4] + 1.5, 0.1)?;
    let query_safe: Vec<f64> = query_raw
        .into_iter()
        .filter(|&xi| knots_x.iter().all(|&xk| (xi - xk).abs() >= 0.05))
        .collect();
    if !query_safe.is_empty() {
        verify_x_deriv_1d(&pchip, &query_safe, &[]);
        for &xi in &query_safe {
            let (v, d1, d2) = pchip
                .eval_pchip_derivatives(xi)
                .expect("PCHIP derivatives present");
            assert!(v.is_finite() && d1.is_finite() && d2.is_finite());
            if let Some(fd2) = central_fd_4pt(
                |t| pchip.eval_pchip_derivatives(t).expect("present").1,
                xi,
            ) {
                let h = 1e-6 * (1.0 + xi.abs());
                let ulp_floor = 64.0 * f64::EPSILON * d1.abs() / h;
                assert_close_with_tol(
                    d2,
                    fd2,
                    1e-5 + ulp_floor,
                    1e-4,
                    "PCHIP eval_pchip_derivatives d2",
                );
            }
        }
    }

    // Also touch FixedCurve::new closure path
    let fc_c = FixedCurve::new("fcc_", |x: f64| x.cos());
    verify_component_smooth(&fc_c, &x_adapt, &[], &[], &[], 1e-6, 1e-5);
    assert_eq!(
        Model::leaf(Gaussian::new("dg_")).leaves()[0]
            .bound_derived_specs()
            .len(),
        2
    );

    Ok(())
}

/// Fuzz harness entrypoint for Target 04 (`models_and_components`), shared between
/// stable `arbtest` and nightly `cargo-fuzz`.
pub fn fuzz_models_and_components(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match draw_regime(u)? {
        Regime::Adversarial => run_adversarial(u),
        Regime::Smooth => run_smooth(u),
    }
}
