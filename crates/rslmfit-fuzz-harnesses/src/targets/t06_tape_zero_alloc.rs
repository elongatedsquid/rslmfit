//! Target 06 (`tape_zero_alloc`): isolated zero-allocation bytecode tape fuzz harness.
//!
//! Verifies that compiled CSE DAGs and multi-hop nonlinear `Tie` graphs perform zero heap
//! allocations in `CompiledModel::eval`, `eval_and_jacobian`, and `eval_directional_d2`
//! after `EvalScratch` warm-up.

use arbitrary::Unstructured;
use rslmfit::{EvalScratch, Model, Tie, tie_expr};

use crate::model_gen::draw_dag_1d;
use crate::rng::{Regime, draw_adversarial_f64, draw_regime, draw_smooth_f64, draw_sorted_grid};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamDomain {
    Free,
    Positive,
    UnitInterval,
    AboveOne,
    Negative,
    Skip,
}

fn classify_param_domain(model: &Model<f64>, full_name: &str) -> ParamDomain {
    for leaf in model.leaves() {
        let pfx = leaf.prefix();
        if let Some(local) = full_name.strip_prefix(pfx) {
            return match (leaf.kind_name(), local) {
                ("LogPolynomial", _) | ("Exponential", "decay") => ParamDomain::Skip,
                ("SkewedGaussian", "gamma") => ParamDomain::Free,
                ("DoniachSunjic", "alpha")
                | ("PseudoVoigt", "fraction")
                | ("Hypermet", "tail_fraction")
                | ("BilateralHypermet", "tail_fraction" | "high_tail_fraction") => {
                    ParamDomain::UnitInterval
                }
                ("CrystalBall", "n") => ParamDomain::AboveOne,
                ("BoseEinstein", "mu") => ParamDomain::Negative,
                ("Gaussian" | "Lorentzian", "amplitude") => ParamDomain::Positive,
                (
                    _,
                    "sigma" | "sigma_left" | "sigma_right" | "gamma" | "hwhm" | "alpha" | "tau"
                    | "high_tau" | "width" | "temperature" | "kt" | "k_half" | "k_m" | "n"
                    | "beta" | "m" | "nu" | "a" | "b" | "c" | "frequency" | "decay" | "decay_1"
                    | "decay_2",
                ) => ParamDomain::Positive,
                _ => ParamDomain::Free,
            };
        }
    }
    ParamDomain::Free
}

fn build_domain_safe_tie(
    u: &mut Unstructured<'_>,
    dst_domain: ParamDomain,
    earlier: &[(String, ParamDomain)],
) -> arbitrary::Result<Option<Tie>> {
    if earlier.is_empty() || dst_domain == ParamDomain::Skip {
        return Ok(None);
    }
    let src0 = &earlier[u.int_in_range(0..=earlier.len() - 1)?].0;
    let src1 = &earlier[u.int_in_range(0..=earlier.len() - 1)?].0;
    let pick_matching = |dom: ParamDomain| -> Vec<&str> {
        earlier
            .iter()
            .filter(|(_, d)| *d == dom)
            .map(|(n, _)| n.as_str())
            .collect()
    };

    let tie = match dst_domain {
        ParamDomain::Free => match u.int_in_range(0_u8..=4)? {
            0 => Tie::alias(src0),
            1 => Tie::scale(src0, draw_smooth_f64(u, -1.2, 1.2)?),
            2 => Tie::affine(
                src0,
                draw_smooth_f64(u, -0.8, 0.8)?,
                draw_smooth_f64(u, -1.0, 1.0)?,
            ),
            3 => Tie::linear_comb(
                [
                    (src0.as_str(), draw_smooth_f64(u, -0.4, 0.4)?),
                    (src1.as_str(), draw_smooth_f64(u, -0.4, 0.4)?),
                ],
                draw_smooth_f64(u, -1.0, 1.0)?,
            ),
            _ => tie_expr!([src0.as_str(), src1.as_str()] => |a, b| {
                let t1 = S::constant(0.5)
                    .mul_add((S::constant(0.25) * a).tanh(), S::constant(1.0));
                S::constant(0.3).mul_add((S::constant(0.25) * b).sin(), t1)
            }),
        },
        ParamDomain::Positive => {
            let pos = pick_matching(ParamDomain::Positive);
            if !pos.is_empty() && u.int_in_range(0_u8..=3)? < 3 {
                let p0 = pos[u.int_in_range(0..=pos.len() - 1)?];
                let p1 = pos[u.int_in_range(0..=pos.len() - 1)?];
                match u.int_in_range(0_u8..=3)? {
                    0 => Tie::alias(p0),
                    1 => Tie::scale(p0, draw_smooth_f64(u, 0.4, 1.2)?),
                    2 => Tie::affine(
                        p0,
                        draw_smooth_f64(u, 0.3, 0.9)?,
                        draw_smooth_f64(u, 0.25, 0.6)?,
                    ),
                    _ => Tie::linear_comb(
                        [
                            (p0, draw_smooth_f64(u, 0.25, 0.6)?),
                            (p1, draw_smooth_f64(u, 0.2, 0.4)?),
                        ],
                        draw_smooth_f64(u, 0.2, 0.5)?,
                    ),
                }
            } else {
                tie_expr!([src0.as_str(), src1.as_str()] => |a, b| {
                    let t1 = S::constant(0.7)
                        .mul_add((S::constant(0.25) * a).tanh(), S::constant(1.5));
                    S::constant(0.25).mul_add((S::constant(0.25) * b).sin(), t1)
                })
            }
        }
        ParamDomain::UnitInterval => tie_expr!([src0.as_str(), src1.as_str()] => |a, b| {
            let t1 = S::constant(0.25)
                .mul_add((S::constant(0.25) * a).tanh(), S::constant(0.5));
            S::constant(0.1).mul_add((S::constant(0.25) * b).sin(), t1)
        }),
        ParamDomain::AboveOne => tie_expr!([src0.as_str(), src1.as_str()] => |a, b| {
            let t1 = S::constant(0.5)
                .mul_add((S::constant(0.25) * a).tanh(), S::constant(2.2));
            S::constant(0.25).mul_add((S::constant(0.25) * b).sin(), t1)
        }),
        ParamDomain::Negative => tie_expr!([src0.as_str(), src1.as_str()] => |a, b| {
            let t1 = S::constant(0.7)
                .mul_add((S::constant(0.25) * a).tanh(), S::constant(-1.5));
            S::constant(0.25).mul_add((S::constant(0.25) * b).sin(), t1)
        }),
        ParamDomain::Skip => return Ok(None),
    };
    Ok(Some(tie))
}

/// Fuzz harness entrypoint for Target 06 (`tape_zero_alloc`).
///
/// The caller provides `alloc_counter`, backed by a dedicated global allocator installed
/// in `tests/zero_alloc_fuzz.rs` or `fuzz/fuzz_targets/tape_zero_alloc.rs`.
pub fn fuzz_tape_zero_alloc(
    u: &mut Unstructured<'_>,
    alloc_counter: &dyn Fn() -> usize,
) -> arbitrary::Result<()> {
    let regime = draw_regime(u)?;
    let mut dag_gen = draw_dag_1d(u, 4, 6, regime)?;

    // Randomly attach acyclic linear and nonlinear ties across DAG parameters.
    let names = dag_gen.params.names();
    if names.len() >= 2 {
        let domains: Vec<(String, ParamDomain)> = names
            .iter()
            .map(|n| (n.clone(), classify_param_domain(&dag_gen.shared_dag, n)))
            .collect();
        let max_ties = u.int_in_range(0_usize..=names.len().min(3))?;
        for k in 0..max_ties {
            let target_idx = names.len() - 1 - k;
            if target_idx == 0 {
                break;
            }
            let dst = &domains[target_idx].0;
            let dst_dom = domains[target_idx].1;
            let tie_opt = match regime {
                Regime::Smooth => build_domain_safe_tie(u, dst_dom, &domains[..target_idx])?,
                Regime::Adversarial => {
                    let src0 = &domains[u.int_in_range(0..=target_idx - 1)?].0;
                    let src1 = &domains[u.int_in_range(0..=target_idx - 1)?].0;
                    Some(match u.int_in_range(0_u8..=4)? {
                        0 => Tie::alias(src0),
                        1 => Tie::scale(src0, draw_smooth_f64(u, 0.25, 1.5)?),
                        2 => Tie::affine(
                            src0,
                            draw_smooth_f64(u, 0.25, 1.2)?,
                            draw_smooth_f64(u, 0.1, 0.8)?,
                        ),
                        3 => Tie::linear_comb(
                            [
                                (src0.as_str(), draw_smooth_f64(u, 0.2, 0.7)?),
                                (src1.as_str(), draw_smooth_f64(u, 0.1, 0.5)?),
                            ],
                            draw_smooth_f64(u, 0.1, 0.6)?,
                        ),
                        _ => tie_expr!([src0.as_str(), src1.as_str()] => |a, b| {
                            let t1 = S::constant(0.5)
                                .mul_add((S::constant(0.25) * a).tanh(), S::constant(1.0));
                            S::constant(0.3).mul_add((S::constant(0.25) * b).sin(), t1)
                        }),
                    })
                }
            };
            if let Some(tie) = tie_opt {
                let _ = dag_gen.params.tie(dst, tie);
            }
        }
    }

    let compiled = match regime {
        Regime::Smooth => dag_gen
            .shared_dag
            .compile(&dag_gen.params)
            .expect("smooth DAG with domain-safe ties must compile"),
        Regime::Adversarial => {
            let Ok(c) = dag_gen.shared_dag.compile(&dag_gen.params) else {
                return Ok(());
            };
            c
        }
    };

    let m = u.int_in_range(1_usize..=64)?;
    let xs = match regime {
        Regime::Smooth => draw_sorted_grid(u, m, 0.5, 5.5, 0.02)?,
        Regime::Adversarial => {
            let mut v = Vec::with_capacity(m);
            for _ in 0..m {
                v.push(draw_adversarial_f64(u)?);
            }
            v
        }
    };

    let phi = compiled.initial_phi().to_vec();
    let vel = vec![0.02_f64; compiled.n_free()];
    let mut scratch = EvalScratch::new(&compiled, m);

    // Warm up once across all three hot-loop entrypoints at capacity `m`.
    let _ = compiled.eval(&mut scratch, &xs, &phi);
    let _ = compiled.eval_and_jacobian(&mut scratch, &xs, &phi);
    let _ = compiled.eval_directional_d2(&mut scratch, &xs, &phi, &vel);

    // Measure allocations across full, shrunk, singleton, and full lengths (zero allocations allowed).
    let check_lengths = [m, (m / 2).max(1), 1, m];
    for len in check_lengths {
        let sub_x = &xs[..len];
        let before = alloc_counter();
        let eval_ok = compiled.eval(&mut scratch, sub_x, &phi).is_ok();
        let jac_ok = compiled
            .eval_and_jacobian(&mut scratch, sub_x, &phi)
            .is_ok();
        let d2_ok = matches!(
            compiled.eval_directional_d2(&mut scratch, sub_x, &phi, &vel),
            Ok(Some(_))
        );
        let after = alloc_counter();
        assert_eq!(
            after - before,
            0,
            "heap allocation detected in CompiledModel hot path (len={len}, n_free={}, n_total={}): delta={}",
            compiled.n_free(),
            compiled.n_total_params(),
            after - before
        );
        if regime == Regime::Smooth {
            assert!(eval_ok, "smooth eval failed in zero_alloc_fuzz (len={len})");
            assert!(
                jac_ok,
                "smooth eval_and_jacobian failed in zero_alloc_fuzz (len={len})"
            );
            assert!(
                d2_ok,
                "smooth eval_directional_d2 failed or returned None in zero_alloc_fuzz (len={len})"
            );
        }
    }

    Ok(())
}
