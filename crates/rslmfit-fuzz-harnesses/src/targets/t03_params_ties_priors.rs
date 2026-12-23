//! Target 03 (`params_ties_priors_constraints`): Layer 2 parameter, tie, prior, and constraint fuzzing.
//!
//! Exercises `Parameters`, directed `Tie` DAGs and cycles (`Alias`, `Scale`, `Affine`,
//! `LinearComb`, `tie_expr!`), smooth bound bijections, log-Jacobian determinants, all `Prior`
//! variants (`SmoothnessL2`, `SmoothnessGrid2D`, `prior_expr!`), and `Constraint` (`Leq`, `Eq`).

use std::collections::{HashMap, VecDeque};

use arbitrary::Unstructured;
use nalgebra::DVector;
use rslmfit::models::Constant;
use rslmfit::{
    AugmentedLagrangian, Constraint, Dual, FitError, GridAxis, Jet2, Model, ParamMapping,
    Parameter, Parameters, Prior, Tie, TrustRegionLm, constraint_expr, prior_expr, tie_expr,
};
use rslmfit::__fuzz_internals::{
    eval_priors_cost_and_grad_at_phi, eval_priors_cost_at_phi,
    eval_priors_normal_equations_at_phi, log_jacobian_det, log_jacobian_det_and_grad,
};

use crate::rng::{
    Regime, assert_close_1st_deriv, assert_fit_report_invariants, central_fd_4pt,
    draw_adversarial_f64, draw_regime, draw_smooth_f64,
};

fn build_constant_sum_model(n_params: usize) -> (Model<f64>, Vec<String>) {
    let mut names = Vec::with_capacity(n_params);
    let first = Constant::new("p0_");
    names.push(first.c0().as_str().to_owned());
    let mut model = Model::leaf(first);
    for i in 1..n_params {
        let pfx = format!("p{i}_");
        let leaf = Constant::new(pfx);
        names.push(leaf.c0().as_str().to_owned());
        model += leaf;
    }
    (model, names)
}

fn build_smooth_tie_expr(
    u: &mut Unstructured<'_>,
    deps: &[String],
) -> arbitrary::Result<Tie> {
    let variant = u.int_in_range(0_u8..=4)?;
    Ok(match (variant, deps) {
        (0, [d0, ..]) => {
            tie_expr!([d0.as_str()], |v| {
                S::constant(0.3).mul_add(
                    (S::constant(0.5) * v[0]).sin(),
                    S::constant(0.55).mul_add(v[0], S::constant(1.5)),
                )
            })
        }
        (1, [d0, ..]) => {
            tie_expr!([d0.as_str()] => |a| {
                S::constant(0.2).mul_add(
                    a,
                    S::constant(0.65) * a.mul_add(a, S::constant(1.25)).sqrt(),
                )
            })
        }
        (2, [d0, d1, ..]) => {
            tie_expr!([d0.as_str(), d1.as_str()], |v| {
                let lin = S::constant(-0.2).mul_add(v[1], S::constant(0.3) * v[0]);
                S::constant(0.4).mul_add((S::constant(0.3) * (v[0] + v[1])).tanh().exp(), lin)
            })
        }
        (3, [d0, d1, ..]) => {
            tie_expr!([d0.as_str(), d1.as_str()] => |a, b| {
                let base = S::constant(0.35).mul_add((S::constant(0.5) * a).cos(), S::constant(1.2));
                (S::constant(0.6) * (S::constant(0.4) * b).tanh())
                    .mul_add((S::constant(0.4) * a).tanh(), base)
            })
        }
        (_, [d0, d1, d2, ..]) => {
            tie_expr!([d0.as_str(), d1.as_str(), d2.as_str()], |v| {
                let t1 = S::constant(0.3)
                    .mul_add(v[1].mul_add(v[1], S::constant(1.0)).ln(), S::constant(0.35) * v[0]);
                S::constant(0.5).mul_add((S::constant(0.3) * v[2]).asinh(), t1)
            })
        }
        (_, [d0, ..]) => {
            tie_expr!([d0.as_str()] => |a| {
                S::constant(0.5).mul_add((S::constant(0.4) * a).asinh(), S::constant(1.2))
            })
        }
        _ => unreachable!("deps always contains at least one upstream parameter"),
    })
}

fn build_adversarial_tie_expr(
    u: &mut Unstructured<'_>,
    deps: &[String],
) -> arbitrary::Result<Tie> {
    let d0 = deps[0].as_str();
    let d1 = deps.get(1).map_or(d0, String::as_str);
    Ok(match u.int_in_range(0_u8..=2)? {
        0 => tie_expr!([d0], |v| v[0].recip() + v[0].ln()),
        1 => tie_expr!([d0, d1] => |a, b| (a / b).exp()),
        _ => tie_expr!([d0, d1], |v| v[0].mul_add(v[1], v[0].sqrt())),
    })
}

/// Independent graph cycle detector over the subset of parameters reachable from `required`.
fn has_reachable_tie_cycle(required: &[String], params: &Parameters) -> bool {
    let mut nodes: Vec<String> = Vec::new();
    let mut idx_map: HashMap<String, usize> = HashMap::new();
    let mut q: VecDeque<String> = VecDeque::new();

    for name in required {
        if !idx_map.contains_key(name) && params.get(name.as_str()).is_some() {
            let idx = nodes.len();
            nodes.push(name.clone());
            idx_map.insert(name.clone(), idx);
            q.push_back(name.clone());
        }
    }
    while let Some(cur) = q.pop_front() {
        let Some(p) = params.get(cur.as_str()) else {
            continue;
        };
        let Some(tie) = &p.tie else {
            continue;
        };
        for dep in tie.dependencies() {
            if !idx_map.contains_key(dep) && params.get(dep).is_some() {
                let idx = nodes.len();
                nodes.push(dep.to_owned());
                idx_map.insert(dep.to_owned(), idx);
                q.push_back(dep.to_owned());
            }
        }
    }

    let n = nodes.len();
    let mut adj = vec![Vec::new(); n];
    for (u_idx, name) in nodes.iter().enumerate() {
        if let Some(p) = params.get(name.as_str())
            && let Some(tie) = &p.tie
        {
            for dep in tie.dependencies() {
                if let Some(&v_idx) = idx_map.get(dep) {
                    adj[u_idx].push(v_idx);
                }
            }
        }
    }

    fn dfs(u: usize, adj: &[Vec<usize>], color: &mut [u8]) -> bool {
        color[u] = 1;
        for &v in &adj[u] {
            if color[v] == 1 || (color[v] == 0 && dfs(v, adj, color)) {
                return true;
            }
        }
        color[u] = 2;
        false
    }

    let mut color = vec![0_u8; n];
    for i in 0..n {
        if color[i] == 0 && dfs(i, &adj, &mut color) {
            return true;
        }
    }
    false
}

fn draw_adversarial_prior(
    u: &mut Unstructured<'_>,
    names: &[String],
) -> arbitrary::Result<Prior> {
    let pick_name = |u: &mut Unstructured<'_>| -> arbitrary::Result<String> {
        if u.int_in_range(0_u8..=7)? == 0 {
            Ok("__missing_prior_param__".to_owned())
        } else {
            let idx = u.int_in_range(0..=names.len() - 1)?;
            Ok(names[idx].clone())
        }
    };

    Ok(match u.int_in_range(0_u8..=8)? {
        0 => Prior::gaussian(
            pick_name(u)?,
            draw_adversarial_f64(u)?,
            draw_adversarial_f64(u)?,
        ),
        1 => Prior::half_normal(pick_name(u)?, draw_adversarial_f64(u)?),
        2 => Prior::log_normal(
            pick_name(u)?,
            draw_adversarial_f64(u)?,
            draw_adversarial_f64(u)?,
        ),
        3 => Prior::student_t(
            pick_name(u)?,
            draw_adversarial_f64(u)?,
            draw_adversarial_f64(u)?,
            draw_adversarial_f64(u)?,
        ),
        4 => Prior::laplace(
            pick_name(u)?,
            draw_adversarial_f64(u)?,
            draw_adversarial_f64(u)?,
        ),
        5 => Prior::uniform(
            pick_name(u)?,
            draw_adversarial_f64(u)?,
            draw_adversarial_f64(u)?,
        ),
        6 => {
            let k = u.int_in_range(0_usize..=6)?;
            let mut ps = Vec::with_capacity(k);
            for _ in 0..k {
                ps.push(pick_name(u)?);
            }
            let order = match u.int_in_range(0_u8..=3)? {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => usize::MAX,
            };
            Prior::smoothness_l2(ps, order, draw_adversarial_f64(u)?)
        }
        7 => {
            let (nx, ny) = if u.arbitrary::<bool>()? {
                (u.int_in_range(0_usize..=4)?, u.int_in_range(0_usize..=4)?)
            } else {
                (usize::MAX, 2)
            };
            let k = u.int_in_range(0_usize..=9)?;
            let mut ps = Vec::with_capacity(k);
            for _ in 0..k {
                ps.push(pick_name(u)?);
            }
            let axis = if u.arbitrary::<bool>()? {
                GridAxis::X
            } else {
                GridAxis::Y
            };
            let order = u.int_in_range(0_usize..=3)?;
            Prior::smoothness_grid_2d(ps, nx, ny, axis, order, draw_adversarial_f64(u)?)
        }
        _ => {
            let p0 = pick_name(u)?;
            let p1 = pick_name(u)?;
            if u.arbitrary::<bool>()? {
                prior_expr!([p0.as_str()], |v| (v[0] / S::constant(0.0)).exp())
            } else {
                prior_expr!([p0.as_str(), p1.as_str()] => |a, b| a.ln() + (b * S::constant(1e200)).exp())
            }
        }
    })
}

fn run_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let n_params = u.int_in_range(1_usize..=10)?;
    let (model, names) = build_constant_sum_model(n_params);
    let mut params = Parameters::new();

    for name in &names {
        let mut p = Parameter::new(name.clone(), draw_adversarial_f64(u)?);
        if u.arbitrary::<bool>()? {
            // Test safe builder validation
            let _ = p.bounds(draw_adversarial_f64(u)?, draw_adversarial_f64(u)?);
        } else {
            // Bypass builder via direct pub struct fields (simulating raw deserialization/mutation)
            p.min = draw_adversarial_f64(u)?;
            p.max = draw_adversarial_f64(u)?;
        }
        p.vary = u.arbitrary()?;

        if u.int_in_range(0_u8..=2)? == 0 {
            let pick_target = |u: &mut Unstructured<'_>| -> arbitrary::Result<String> {
                if u.int_in_range(0_u8..=6)? == 0 {
                    Ok("__unknown_tie_target__".to_owned())
                } else {
                    Ok(names[u.int_in_range(0..=names.len() - 1)?].clone())
                }
            };
            p.tie = Some(match u.int_in_range(0_u8..=4)? {
                0 => Tie::alias(pick_target(u)?),
                1 => Tie::scale(pick_target(u)?, draw_adversarial_f64(u)?),
                2 => Tie::affine(
                    pick_target(u)?,
                    draw_adversarial_f64(u)?,
                    draw_adversarial_f64(u)?,
                ),
                3 => {
                    let n_terms = u.int_in_range(0_usize..=4)?;
                    let mut terms = Vec::with_capacity(n_terms);
                    for _ in 0..n_terms {
                        terms.push((pick_target(u)?, draw_adversarial_f64(u)?));
                    }
                    Tie::linear_comb(terms, draw_adversarial_f64(u)?)
                }
                _ => {
                    let d0 = pick_target(u)?;
                    let d1 = pick_target(u)?;
                    build_adversarial_tie_expr(u, &[d0, d1])?
                }
            });
        }
        params.insert(p).expect("distinct generated names");
    }

    // Duplicate insertion must always return Err(FitError::DuplicateParameter)
    assert!(matches!(
        params.insert(Parameter::new(names[0].clone(), 1.0)),
        Err(FitError::DuplicateParameter(_))
    ));

    let expected_cycle = has_reachable_tie_cycle(&names, &params);

    match ParamMapping::compile(&names, &params) {
        Err(_) => {
            assert!(model.compile(&params).is_err());
        }
        Ok(mapping) => {
            assert!(
                !expected_cycle,
                "ParamMapping::compile succeeded despite reachable tie cycle: {params:?}"
            );
            assert_eq!(mapping.initial_phi().len(), mapping.n_free());
            assert!(
                mapping.initial_phi().iter().all(|v| v.is_finite()),
                "non-finite entry in initial_phi: {:?}",
                mapping.initial_phi()
            );

            let p_free = mapping.n_free();
            let mut phi = Vec::with_capacity(p_free);
            for _ in 0..p_free {
                phi.push(draw_adversarial_f64(u)?);
            }
            let mut vel = Vec::with_capacity(p_free);
            for _ in 0..p_free {
                vel.push(draw_adversarial_f64(u)?);
            }

            let n_tot = mapping.n_total();
            let mut theta = vec![0.0_f64; n_tot];
            let mut tie_f64 = vec![0.0_f64; n_tot.max(1)];
            let mut m_jac = vec![0.0_f64; n_tot * p_free];
            let mut tie_dual = vec![Dual::constant(0.0); n_tot.max(1)];
            let mut jets = vec![Jet2::constant(0.0); n_tot];
            let mut tie_jet = vec![Jet2::constant(0.0); n_tot.max(1)];

            mapping.decode_values(&phi, &mut theta, &mut tie_f64);
            mapping.decode_values_and_jacobian(&phi, &mut theta, &mut m_jac, &mut tie_dual);
            mapping.decode_jet2(&phi, &vel, &mut jets, &mut tie_jet);
            let _ = mapping.boundary_pinned_names(&phi);

            let mut grad_lj = vec![0.0_f64; p_free];
            if let Ok(lj) = log_jacobian_det(&mapping, &phi) {
                assert!(lj.is_finite());
            }
            if let Ok(lj) = log_jacobian_det_and_grad(&mapping, &phi, &mut grad_lj) {
                assert!(lj.is_finite() && grad_lj.iter().all(|g| g.is_finite()));
            }

            let n_priors = u.int_in_range(0_usize..=5)?;
            let mut priors = Vec::with_capacity(n_priors);
            let mut any_invalid_prior = false;
            for _ in 0..n_priors {
                let pr = draw_adversarial_prior(u, &names)?;
                if pr.validate(&mapping).is_err() {
                    any_invalid_prior = true;
                }
                priors.push(pr);
            }

            let mut grad_p = vec![0.0_f64; p_free];
            let r_cost = eval_priors_cost_at_phi(&priors, &mapping, &phi);
            let r_grad = eval_priors_cost_and_grad_at_phi(&priors, &mapping, &phi, &mut grad_p);
            let r_ne = eval_priors_normal_equations_at_phi(&priors, &mapping, &phi, false);
            let r_cov = eval_priors_normal_equations_at_phi(&priors, &mapping, &phi, true);

            if any_invalid_prior || phi.iter().any(|v| !v.is_finite()) {
                assert!(r_cost.is_err() && r_grad.is_err() && r_ne.is_err() && r_cov.is_err());
            }
            if let Ok(c) = r_cost {
                assert!(c.is_finite());
            }
            if let Ok(c) = r_grad {
                assert!(c.is_finite() && grad_p.iter().all(|g| g.is_finite()));
            }
            for (c, h, rhs) in [r_ne, r_cov].into_iter().flatten() {
                assert!(
                    c.is_finite()
                        && h.iter().all(|v| v.is_finite())
                        && rhs.iter().all(|v| v.is_finite())
                );
            }

            // Exercise Constraints & AugmentedLagrangian under adversarial configurations
            let n_con = u.int_in_range(0_usize..=2)?;
            let mut constraints = Vec::with_capacity(n_con);
            for _ in 0..n_con {
                let p_ref = if u.int_in_range(0_u8..=5)? == 0 {
                    "__unknown_constraint_param__"
                } else {
                    names[u.int_in_range(0..=names.len() - 1)?].as_str()
                };
                let c_offset = draw_adversarial_f64(u)?;
                let con = match u.int_in_range(0_u8..=3)? {
                    0 => Constraint::linear_leq([(p_ref, draw_adversarial_f64(u)?)], c_offset),
                    1 => Constraint::linear_eq([(p_ref, draw_adversarial_f64(u)?)], c_offset),
                    2 => constraint_expr!(leq [p_ref], |v| v[0].ln()),
                    _ => constraint_expr!(eq [p_ref] => |a| a.mul_add(a, -S::constant(1.0))),
                };
                constraints.push(con);
            }
            let mut al =
                AugmentedLagrangian::new(TrustRegionLm::default().with_max_iter(2), constraints);
            al.max_outer_iter = u.int_in_range(0_usize..=2)?;
            if u.arbitrary::<bool>()? {
                al.initial_rho = draw_adversarial_f64(u)?;
            }
            if u.arbitrary::<bool>()? {
                al.rho_scale = draw_adversarial_f64(u)?;
            }
            let x = [0.0_f64, 1.0, 2.0, 3.0];
            let y = [1.5_f64, 1.6, 1.4, 1.5];
            if let Ok(rep) = model.fit(&params, &x, &y).priors(priors).solver(al).run() {
                assert_fit_report_invariants(&rep, &params, x.len());
            }
        }
    }

    Ok(())
}

fn configure_smooth_free_param(
    u: &mut Unstructured<'_>,
    p: &mut Parameter,
    force_positive: bool,
) -> arbitrary::Result<()> {
    if force_positive {
        if u.arbitrary::<bool>()? {
            let lo = draw_smooth_f64(u, 0.2, 2.0)?;
            let val = draw_smooth_f64(u, lo + 0.2, lo + 3.0)?;
            p.value = val;
            p.min(lo).expect("valid positive lower bound");
        } else {
            let lo = draw_smooth_f64(u, 0.2, 1.5)?;
            let hi = draw_smooth_f64(u, lo + 0.8, lo + 5.0)?;
            p.value = draw_smooth_f64(u, 0.2_f64.mul_add(hi - lo, lo), 0.8_f64.mul_add(hi - lo, lo))?;
            p.bounds(lo, hi).expect("valid positive box bounds");
        }
        return Ok(());
    }

    match u.int_in_range(0_u8..=3)? {
        0 => {
            p.value = draw_smooth_f64(u, -3.5, 3.5)?;
        }
        1 => {
            let lo = draw_smooth_f64(u, -4.0, 1.5)?;
            p.value = draw_smooth_f64(u, lo + 0.25, lo + 4.0)?;
            p.min(lo).expect("valid lower bound");
        }
        2 => {
            let hi = draw_smooth_f64(u, -1.5, 4.0)?;
            p.value = draw_smooth_f64(u, hi - 4.0, hi - 0.25)?;
            p.max(hi).expect("valid upper bound");
        }
        _ => {
            let lo = draw_smooth_f64(u, -4.0, 1.5)?;
            let span = draw_smooth_f64(u, 0.6, 7.0)?;
            let hi = lo + span;
            p.value = draw_smooth_f64(u, 0.15_f64.mul_add(span, lo), 0.85_f64.mul_add(span, lo))?;
            p.bounds(lo, hi).expect("valid box bounds");
        }
    }
    Ok(())
}

fn build_smooth_priors(
    u: &mut Unstructured<'_>,
    names: &[String],
    theta: &[f64],
    mapping: &ParamMapping,
) -> arbitrary::Result<Vec<Prior>> {
    let n_priors = u.int_in_range(1_usize..=5)?;
    let mut priors = Vec::with_capacity(n_priors);

    for _ in 0..n_priors {
        let p_idx = u.int_in_range(0..=names.len() - 1)?;
        let pname = &names[p_idx];
        let m_idx = mapping.index_of(pname).expect("compiled param present");
        let cur_val = theta[m_idx];

        let tag = u.int_in_range(0_u8..=8)?;
        let prior = match tag {
            0 => Prior::gaussian(
                pname,
                draw_smooth_f64(u, -3.0, 3.0)?,
                draw_smooth_f64(u, 0.3, 2.5)?,
            ),
            1 if cur_val > 0.15 => Prior::half_normal(pname, draw_smooth_f64(u, 0.3, 2.5)?),
            2 if cur_val > 0.15 => Prior::log_normal(
                pname,
                draw_smooth_f64(u, -1.0, 1.5)?,
                draw_smooth_f64(u, 0.3, 2.0)?,
            ),
            3 => Prior::student_t(
                pname,
                draw_smooth_f64(u, -3.0, 3.0)?,
                draw_smooth_f64(u, 0.3, 2.5)?,
                draw_smooth_f64(u, 0.8, 8.0)?,
            ),
            4 => {
                // Keep |theta - loc| >= 0.2 so 4pt FD stencil never straddles the 1e-8*b smoothing corner
                let shift = draw_smooth_f64(u, 0.2, 2.0)?;
                let loc = if u.arbitrary::<bool>()? {
                    cur_val + shift
                } else {
                    cur_val - shift
                };
                Prior::laplace(pname, loc, draw_smooth_f64(u, 0.3, 2.5)?)
            }
            5 => {
                let m_lo = draw_smooth_f64(u, 0.3, 2.5)?;
                let m_hi = draw_smooth_f64(u, 0.3, 2.5)?;
                Prior::uniform(pname, cur_val - m_lo, cur_val + m_hi)
            }
            6 => {
                let order = if u.arbitrary::<bool>()? { 1_usize } else { 2_usize };
                let len = u.int_in_range((order + 1)..=(order + 4))?;
                let mut seq = Vec::with_capacity(len);
                for k in 0..len {
                    let idx = (p_idx + k) % names.len();
                    seq.push(names[idx].clone());
                }
                Prior::smoothness_l2(seq, order, draw_smooth_f64(u, 0.0, 2.5)?)
            }
            7 => {
                let order = if u.arbitrary::<bool>()? { 1_usize } else { 2_usize };
                let axis = if u.arbitrary::<bool>()? {
                    GridAxis::X
                } else {
                    GridAxis::Y
                };
                let (nx, ny) = match axis {
                    GridAxis::X => (order + 1 + u.int_in_range(0_usize..=1)?, 2_usize),
                    GridAxis::Y => (2_usize, order + 1 + u.int_in_range(0_usize..=1)?),
                };
                let mut grid = Vec::with_capacity(nx * ny);
                for cell in 0..(nx * ny) {
                    let idx = (p_idx + cell) % names.len();
                    grid.push(names[idx].clone());
                }
                Prior::smoothness_grid_2d(grid, nx, ny, axis, order, draw_smooth_f64(u, 0.0, 2.5)?)
            }
            _ => {
                let p_other = &names[u.int_in_range(0..=names.len() - 1)?];
                if u.arbitrary::<bool>()? {
                    prior_expr!([pname.as_str(), p_other.as_str()], |v| {
                        let d0 = v[0] - S::constant(0.5);
                        S::constant(0.25)
                            .mul_add((S::constant(0.4) * v[1]).cosh(), S::constant(0.3) * d0 * d0)
                    })
                } else {
                    prior_expr!([pname.as_str(), p_other.as_str()] => |a, b| {
                        let diff = b - a;
                        (S::constant(0.15) * diff)
                            .mul_add(diff, S::constant(0.2) * a.mul_add(a, S::constant(1.0)).sqrt())
                    })
                }
            }
        };
        prior
            .validate(mapping)
            .expect("smooth prior must pass validate");
        priors.push(prior);
    }

    Ok(priors)
}

fn run_smooth(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let n_params = u.int_in_range(1_usize..=10)?;
    let (model, names) = build_constant_sum_model(n_params);
    let mut params = Parameters::new();

    for (i, name) in names.iter().enumerate() {
        let mut p = Parameter::new(name.clone(), 1.0);
        if i == 0 {
            // Keep p0 free (often strictly positive so HalfNormal / LogNormal get rich coverage)
            let force_pos = u.arbitrary::<bool>()?;
            configure_smooth_free_param(u, &mut p, force_pos)?;
            params.insert(p).expect("insert p0");
            continue;
        }

        let role_choice = u.int_in_range(0_u8..=9)?;
        if role_choice <= 3 {
            let force_pos = u.int_in_range(0_u8..=2)? == 0;
            configure_smooth_free_param(u, &mut p, force_pos)?;
            params.insert(p).expect("insert free param");
        } else if role_choice == 4 {
            let v = draw_smooth_f64(u, -3.0, 3.5)?;
            p.value = v;
            if u.arbitrary::<bool>()? {
                p.fixed();
            } else {
                p.bounds(v, v).expect("equal bounds fixed");
            }
            params.insert(p).expect("insert fixed param");
        } else {
            // Strictly acyclic tie referencing indices in 0..i (including multi-hop diamonds when i >= 3)
            params.insert(p).expect("insert before tying");
            let d0 = if i >= 3 && u.arbitrary::<bool>()? {
                // Reference immediate predecessors to build multi-hop diamond chains 0 -> {1, 2} -> 3
                names[i - 1].clone()
            } else {
                names[u.int_in_range(0..=i - 1)?].clone()
            };
            let d1 = if i >= 3 && u.arbitrary::<bool>()? {
                names[i - 2].clone()
            } else {
                names[u.int_in_range(0..=i - 1)?].clone()
            };
            let d2 = names[u.int_in_range(0..=i - 1)?].clone();

            let tie = match u.int_in_range(0_u8..=4)? {
                0 => Tie::alias(&d0),
                1 => Tie::scale(&d0, draw_smooth_f64(u, -0.95, 0.95)?),
                2 => Tie::affine(
                    &d0,
                    draw_smooth_f64(u, -0.95, 0.95)?,
                    draw_smooth_f64(u, -1.5, 1.5)?,
                ),
                3 => {
                    let k = u.int_in_range(1_usize..=i.min(3))?;
                    let cap = 0.9 / (k as f64);
                    let mut terms = Vec::with_capacity(k);
                    for dep in [&d0, &d1, &d2].into_iter().take(k) {
                        terms.push((dep.as_str(), draw_smooth_f64(u, -cap, cap)?));
                    }
                    Tie::linear_comb(terms, draw_smooth_f64(u, -1.5, 1.5)?)
                }
                _ => {
                    let arity = u.int_in_range(1_usize..=i.min(3))?;
                    let pool = [d0, d1, d2];
                    build_smooth_tie_expr(u, &pool[..arity])?
                }
            };
            params.tie(name, tie).expect("tie valid DAG node");
        }
    }

    let mapping = ParamMapping::compile(&names, &params).expect("smooth DAG must compile");
    let p_free = mapping.n_free();
    let n_tot = mapping.n_total();
    assert!(p_free >= 1, "smooth DAG always keeps p0 free");
    assert!(mapping.initial_phi().iter().all(|v| v.is_finite()));

    let mut tie_f64 = vec![0.0_f64; n_tot.max(1)];
    let mut tie_dual = vec![Dual::constant(0.0); n_tot.max(1)];
    let mut tie_jet = vec![Jet2::constant(0.0); n_tot.max(1)];

    // 1. phi -> theta -> phi round-trip on [-6.0, 6.0]^p
    let mut phi_rt = Vec::with_capacity(p_free);
    for _ in 0..p_free {
        phi_rt.push(draw_smooth_f64(u, -6.0, 6.0)?);
    }
    let mut theta_rt = vec![0.0_f64; n_tot];
    mapping.decode_values(&phi_rt, &mut theta_rt, &mut tie_f64);
    assert!(theta_rt.iter().all(|v| v.is_finite()));

    let mut params_rt = params.clone();
    for name in &names {
        let src = params.get(name).expect("param exists");
        let is_eq_box =
            src.min.is_finite() && src.max.is_finite() && (src.max - src.min).abs() == 0.0;
        if src.tie.is_none() && src.vary && !is_eq_box {
            let idx = mapping.index_of(name).expect("index exists");
            params_rt.set(name, theta_rt[idx]).expect("set roundtrip");
        }
    }
    let mapping_rt =
        ParamMapping::compile(&names, &params_rt).expect("roundtrip mapping must compile");
    for (f, (&orig, &back)) in phi_rt
        .iter()
        .zip(mapping_rt.initial_phi().iter())
        .enumerate()
    {
        let tol = 1e-9 * (1.0 + orig.abs());
        assert!(
            back.is_finite() && (back - orig).abs() <= tol,
            "phi -> theta -> phi roundtrip mismatch at free {f}: orig={orig:?}, back={back:?}, tol={tol:?}"
        );
    }

    // 2. Bound compliance on [-1e6, 1e6]^p (including +/-37 softplus thresholds & +/-1e6 saturating tails)
    let mut phi_rand_ext = Vec::with_capacity(p_free);
    for _ in 0..p_free {
        phi_rand_ext.push(draw_smooth_f64(u, -1e6, 1e6)?);
    }
    for phi_ext in [
        phi_rand_ext,
        vec![-1e6_f64; p_free],
        vec![1e6_f64; p_free],
        vec![-37.0_f64; p_free],
        vec![37.0_f64; p_free],
    ] {
        let mut theta_ext = vec![0.0_f64; n_tot];
        mapping.decode_values(&phi_ext, &mut theta_ext, &mut tie_f64);
        let _ = mapping.boundary_pinned_names(&phi_ext);
        for name in &names {
            let idx = mapping.index_of(name).expect("index exists");
            let th = theta_ext[idx];
            assert!(
                th.is_finite(),
                "non-finite decoded theta for `{name}` at extreme phi: {th:?}"
            );
            let src = params.get(name).expect("param exists");
            if src.tie.is_none() {
                let is_eq_box =
                    src.min.is_finite() && src.max.is_finite() && (src.max - src.min).abs() == 0.0;
                if !src.vary || is_eq_box {
                    assert!(
                        (th - src.value).abs() <= 1e-15 * (1.0 + src.value.abs()),
                        "fixed param `{name}` drifted: {th:?} vs {:?}",
                        src.value
                    );
                } else {
                    if src.min.is_finite() {
                        let lo = (-1e-12_f64).mul_add(1.0 + src.min.abs(), src.min);
                        assert!(
                            th >= lo,
                            "lower bound violated for `{name}`: {th:?} < {:?}",
                            src.min
                        );
                    }
                    if src.max.is_finite() {
                        let hi = 1e-12_f64.mul_add(1.0 + src.max.abs(), src.max);
                        assert!(
                            th <= hi,
                            "upper bound violated for `{name}`: {th:?} > {:?}",
                            src.max
                        );
                    }
                }
            }
        }
    }

    // 3. decode_values_and_jacobian & decode_jet2 vs 4-point central FD
    let mut phi = Vec::with_capacity(p_free);
    let mut vel = Vec::with_capacity(p_free);
    for _ in 0..p_free {
        phi.push(draw_smooth_f64(u, -4.0, 4.0)?);
        vel.push(draw_smooth_f64(u, -2.0, 2.0)?);
    }
    let mut theta_v = vec![0.0_f64; n_tot];
    let mut theta_j = vec![0.0_f64; n_tot];
    let mut m_jac = vec![0.0_f64; n_tot * p_free];
    let mut jets = vec![Jet2::constant(0.0); n_tot];

    mapping.decode_values(&phi, &mut theta_v, &mut tie_f64);
    mapping.decode_values_and_jacobian(&phi, &mut theta_j, &mut m_jac, &mut tie_dual);
    mapping.decode_jet2(&phi, &vel, &mut jets, &mut tie_jet);

    for idx in 0..n_tot {
        assert!(
            theta_v[idx].is_finite()
                && theta_j[idx].is_finite()
                && jets[idx].val.is_finite()
                && jets[idx].d1.is_finite()
                && jets[idx].d2.is_finite(),
            "non-finite decode output at param {idx}"
        );
        let p_scale = theta_v[idx]
            .abs()
            .max(theta_j[idx].abs())
            .max(jets[idx].val.abs());
        let p_tol = 1e-12 * (1.0 + p_scale);
        assert!(
            (theta_v[idx] - theta_j[idx]).abs() <= p_tol
                && (theta_v[idx] - jets[idx].val).abs() <= p_tol,
            "decode primal mismatch at {idx}: val={:?}, jac={:?}, jet={:?}",
            theta_v[idx],
            theta_j[idx],
            jets[idx].val
        );

        let mut dir_d1 = 0.0_f64;
        for (f, &vf) in vel.iter().enumerate() {
            let entry = m_jac[f * n_tot + idx];
            assert!(entry.is_finite(), "non-finite m_jac at ({idx}, {f})");
            dir_d1 = entry.mul_add(vf, dir_d1);
        }
        let d1_tol = 1e-12 * (1.0 + dir_d1.abs().max(jets[idx].d1.abs()));
        assert!(
            (dir_d1 - jets[idx].d1).abs() <= d1_tol,
            "Jet2.d1 vs M*v mismatch at {idx}: M*v={dir_d1:?}, jet.d1={:?}",
            jets[idx].d1
        );
    }

    for f in 0..p_free {
        let base_f = phi[f];
        for idx in 0..n_tot {
            let ad = m_jac[f * n_tot + idx];
            let fd = central_fd_4pt(
                |t| {
                    let mut p_work = phi.clone();
                    p_work[f] = t;
                    let mut th = vec![0.0_f64; n_tot];
                    let mut sc = vec![0.0_f64; n_tot.max(1)];
                    mapping.decode_values(&p_work, &mut th, &mut sc);
                    th[idx]
                },
                base_f,
            )
            .expect("smooth decode_values stencil must be finite");
            assert_close_1st_deriv(ad, fd, "decode_values_and_jacobian vs central_fd_4pt");
        }
    }

    // Directional 2nd derivative Jet2.d2 vs central Dual Jacobian difference along phi +/- h * vel
    let phi_inf_norm = phi.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
    let vel_inf_norm = vel.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
    let h2 = 1e-5 * (1.0 + phi_inf_norm) / vel_inf_norm.max(1.0);
    let phi_p: Vec<f64> = phi
        .iter()
        .zip(vel.iter())
        .map(|(&p0, &vf)| h2.mul_add(vf, p0))
        .collect();
    let phi_m: Vec<f64> = phi
        .iter()
        .zip(vel.iter())
        .map(|(&p0, &vf)| (-h2).mul_add(vf, p0))
        .collect();
    let mut th_p = vec![0.0_f64; n_tot];
    let mut th_m = vec![0.0_f64; n_tot];
    let mut mj_p = vec![0.0_f64; n_tot * p_free];
    let mut mj_m = vec![0.0_f64; n_tot * p_free];
    mapping.decode_values_and_jacobian(&phi_p, &mut th_p, &mut mj_p, &mut tie_dual);
    mapping.decode_values_and_jacobian(&phi_m, &mut th_m, &mut mj_m, &mut tie_dual);

    for (idx, jet) in jets.iter().enumerate() {
        let mut d1_p = 0.0_f64;
        let mut d1_m = 0.0_f64;
        for (f, &vf) in vel.iter().enumerate() {
            d1_p = mj_p[f * n_tot + idx].mul_add(vf, d1_p);
            d1_m = mj_m[f * n_tot + idx].mul_add(vf, d1_m);
        }
        assert!(d1_p.is_finite() && d1_m.is_finite());
        let fd_d2 = (d1_p - d1_m) / (2.0 * h2);
        let scale = jet.d2.abs().max(fd_d2.abs());
        let tol2 = 1e-4_f64.mul_add(scale, 1e-4);
        assert!(
            (jet.d2 - fd_d2).abs() <= tol2,
            "decode_jet2 d2 mismatch at {idx}: ad={:?}, fd={fd_d2:?}, tol={tol2:?}",
            jet.d2
        );
    }

    // 4. log_jacobian_det_and_grad vs central FD of log_jacobian_det
    let mut grad_lj = vec![0.0_f64; p_free];
    let lj0 = log_jacobian_det(&mapping, &phi).expect("smooth log_jacobian_det");
    let lj1 = log_jacobian_det_and_grad(&mapping, &phi, &mut grad_lj)
        .expect("smooth log_jacobian_det_and_grad");
    assert!(lj0.is_finite() && lj1.is_finite() && grad_lj.iter().all(|g| g.is_finite()));
    let lj_tol = 1e-12 * (1.0 + lj0.abs().max(lj1.abs()));
    assert!(
        (lj0 - lj1).abs() <= lj_tol,
        "log_jacobian_det mismatch: {lj0:?} vs {lj1:?}"
    );
    for (f, &g_ad) in grad_lj.iter().enumerate() {
        let base_f = phi[f];
        let fd = central_fd_4pt(
            |t| {
                let mut p_work = phi.clone();
                p_work[f] = t;
                log_jacobian_det(&mapping, &p_work).unwrap_or(f64::NAN)
            },
            base_f,
        )
        .expect("smooth log_jacobian_det stencil must be finite");
        assert_close_1st_deriv(g_ad, fd, "log_jacobian_det_and_grad vs central_fd_4pt");
    }

    // 5. Priors: eval_priors_cost_and_grad_at_phi & eval_priors_normal_equations_at_phi vs central FD
    let priors = build_smooth_priors(u, &names, &theta_v, &mapping)?;
    let mut grad_p = vec![0.0_f64; p_free];
    let c0 = eval_priors_cost_at_phi(&priors, &mapping, &phi).expect("smooth priors cost");
    let c1 = eval_priors_cost_and_grad_at_phi(&priors, &mapping, &phi, &mut grad_p)
        .expect("smooth priors cost_and_grad");
    let (c2, h_opt, rhs_opt) = eval_priors_normal_equations_at_phi(&priors, &mapping, &phi, false)
        .expect("smooth priors normal_equations");
    let (c3, h_cov, rhs_cov) = eval_priors_normal_equations_at_phi(&priors, &mapping, &phi, true)
        .expect("smooth priors covariance_hessian");

    assert!(
        c0.is_finite()
            && c1.is_finite()
            && c2.is_finite()
            && c3.is_finite()
            && grad_p.iter().all(|g| g.is_finite())
            && h_opt.iter().all(|v| v.is_finite())
            && rhs_opt.iter().all(|v| v.is_finite())
            && h_cov.iter().all(|v| v.is_finite())
            && rhs_cov.iter().all(|v| v.is_finite())
    );
    let c_tol = 1e-12 * (1.0 + c0.abs());
    assert!(
        (c0 - c1).abs() <= c_tol && (c0 - c2).abs() <= c_tol && (c0 - c3).abs() <= c_tol,
        "prior cost mismatch: c0={c0:?}, c1={c1:?}, c2={c2:?}, c3={c3:?}"
    );

    let v_vec = DVector::from_column_slice(&vel);
    for (label, h_mat, rhs_vec) in [("opt", &h_opt, &rhs_opt), ("cov", &h_cov, &rhs_cov)] {
        for f in 0..p_free {
            let rhs_tol = 1e-12 * (1.0 + grad_p[f].abs().max(rhs_vec[f].abs()));
            assert!(
                (-rhs_vec[f] - grad_p[f]).abs() <= rhs_tol,
                "prior {label} rhs vs -grad mismatch at {f}: rhs={:?}, grad={:?}",
                rhs_vec[f],
                grad_p[f]
            );
            assert!(
                h_mat[(f, f)] >= -1e-12,
                "negative prior {label} Hessian diagonal at {f}: {:?}",
                h_mat[(f, f)]
            );
            for k in (f + 1)..p_free {
                let sym_scale = h_mat[(f, f)]
                    .abs()
                    .max(h_mat[(k, k)].abs())
                    .max(h_mat[(f, k)].abs());
                assert!(
                    (h_mat[(f, k)] - h_mat[(k, f)]).abs() <= 1e-12 * (1.0 + sym_scale),
                    "asymmetric prior {label} Hessian ({f}, {k}): {:?} vs {:?}",
                    h_mat[(f, k)],
                    h_mat[(k, f)]
                );
            }
        }
        let quad = v_vec.dot(&(h_mat * &v_vec));
        let h_max = h_mat.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
        assert!(
            quad >= -1e-10 * h_max.mul_add(v_vec.norm_squared(), 1.0),
            "prior {label} Hessian not PSD: v^T H v = {quad:?}"
        );
    }

    for (f, &g_ad) in grad_p.iter().enumerate() {
        let base_f = phi[f];
        let fd = central_fd_4pt(
            |t| {
                let mut p_work = phi.clone();
                p_work[f] = t;
                eval_priors_cost_at_phi(&priors, &mapping, &p_work).unwrap_or(f64::NAN)
            },
            base_f,
        )
        .expect("smooth eval_priors_cost_at_phi stencil must be finite");
        assert_close_1st_deriv(g_ad, fd, "eval_priors_cost_and_grad_at_phi vs central_fd_4pt");
    }

    // 6. Feasible Constraints (Leq & Eq) via AugmentedLagrangian
    let p0_name = names[0].as_str();
    let p0_meta = params.get(p0_name).expect("p0 exists");
    let target = p0_meta.value;
    let con = if u.arbitrary::<bool>()? {
        if u.arbitrary::<bool>()?
            && (!p0_meta.min.is_finite() || p0_meta.min <= 1.25)
            && (!p0_meta.max.is_finite() || p0_meta.max >= 1.25)
        {
            constraint_expr!(eq [p0_name] => |a| a - S::constant(1.25))
        } else {
            Constraint::linear_eq([(p0_name, 1.0)], -target)
        }
    } else if u.arbitrary::<bool>()? {
        constraint_expr!(leq [p0_name], |v| (v[0] * S::constant(0.1)).tanh() - S::constant(2.0))
    } else {
        Constraint::linear_leq([(p0_name, 1.0)], -(target + 0.5))
    };
    let mut al = AugmentedLagrangian::new(TrustRegionLm::default().with_max_iter(6), vec![con]);
    al.max_outer_iter = 4;
    let x = [0.0_f64, 1.0, 2.0, 3.0];
    let y_sum: f64 = theta_v.iter().sum();
    let y = [y_sum, y_sum + 0.02, y_sum - 0.02, y_sum];
    if let Ok(rep) = model.fit(&params, &x, &y).priors(priors).solver(al).run() {
        assert_fit_report_invariants(&rep, &params, x.len());
    }

    Ok(())
}

/// Fuzz harness entrypoint for Target 03 (`params_ties_priors_constraints`), shared between
/// stable `arbtest` and nightly `cargo-fuzz`.
pub fn fuzz_params_ties_priors_constraints(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match draw_regime(u)? {
        Regime::Adversarial => run_adversarial(u),
        Regime::Smooth => run_smooth(u),
    }
}
