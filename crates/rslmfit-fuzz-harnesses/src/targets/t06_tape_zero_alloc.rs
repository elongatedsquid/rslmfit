//! Target 06 (`tape_zero_alloc`): isolated zero-allocation bytecode tape fuzz harness.
//!
//! Verifies that compiled CSE DAGs and multi-hop nonlinear `Tie` graphs perform zero heap
//! allocations in `CompiledModel::eval`, `eval_and_jacobian`, and `eval_directional_d2`
//! after `EvalScratch` warm-up.

use arbitrary::Unstructured;
use rslmfit::{EvalScratch, Tie, tie_expr};

use crate::model_gen::draw_dag_1d;
use crate::rng::{Regime, draw_regime, draw_smooth_f64, draw_sorted_grid};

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
        let max_ties = u.int_in_range(0_usize..=names.len().min(3))?;
        for k in 0..max_ties {
            let target_idx = names.len() - 1 - k;
            if target_idx == 0 {
                break;
            }
            let src0 = names[u.int_in_range(0..=target_idx - 1)?].clone();
            let dst = names[target_idx].clone();
            let tie = match u.int_in_range(0_u8..=4)? {
                0 => Tie::alias(&src0),
                1 => Tie::scale(&src0, draw_smooth_f64(u, 0.25, 1.5)?),
                2 => Tie::affine(
                    &src0,
                    draw_smooth_f64(u, 0.25, 1.2)?,
                    draw_smooth_f64(u, 0.1, 0.8)?,
                ),
                3 => {
                    let src1 = names[u.int_in_range(0..=target_idx - 1)?].clone();
                    Tie::linear_comb(
                        [
                            (src0.as_str(), draw_smooth_f64(u, 0.2, 0.7)?),
                            (src1.as_str(), draw_smooth_f64(u, 0.1, 0.5)?),
                        ],
                        draw_smooth_f64(u, 0.1, 0.6)?,
                    )
                }
                _ => {
                    let src1 = names[u.int_in_range(0..=target_idx - 1)?].clone();
                    tie_expr!([src0.as_str(), src1.as_str()] => |a, b| {
                        let t1 = S::constant(0.5)
                            .mul_add((S::constant(0.25) * a).tanh(), S::constant(1.0));
                        S::constant(0.3).mul_add((S::constant(0.25) * b).sin(), t1)
                    })
                }
            };
            let _ = dag_gen.params.tie(&dst, tie);
        }
    }

    let Ok(compiled) = dag_gen.shared_dag.compile(&dag_gen.params) else {
        return Ok(());
    };

    let m = u.int_in_range(1_usize..=64)?;
    let xs = match regime {
        Regime::Smooth => draw_sorted_grid(u, m, 0.4, 5.5, 0.02)?,
        Regime::Adversarial => {
            let mut v = Vec::with_capacity(m);
            for _ in 0..m {
                v.push(draw_smooth_f64(u, -8.0, 8.0)?);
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
        let _ = compiled.eval(&mut scratch, sub_x, &phi);
        let _ = compiled.eval_and_jacobian(&mut scratch, sub_x, &phi);
        let _ = compiled.eval_directional_d2(&mut scratch, sub_x, &phi, &vel);
        let after = alloc_counter();
        assert_eq!(
            after - before,
            0,
            "heap allocation detected in CompiledModel hot path (len={len}, n_free={}, n_total={}): delta={}",
            compiled.n_free(),
            compiled.n_total_params(),
            after - before
        );
    }

    Ok(())
}
