//! Audit 2 Milestone 8 tests:
//! - F12: Penalized Effective Degrees of Freedom (`effective_dof`) & $p > N$ P-splines
//! - F9: `SparseJacobian` distance-2 column graph coloring & compressed FD
//! - F10: `TrustRegionLm` iteration callbacks, `TerminationReason::UserStopped`, and `cost_history`

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rslmfit::models::{BSpline, Gaussian, Linear};
use rslmfit::solvers::{SparseLm, TrustRegionLm};
use rslmfit::{CallbackAction, IterationInfo, Model, Prior, TerminationReason};

#[test]
fn f12_effective_dof_unpenalized_equals_p() {
    let x: Vec<f64> = (0..40).map(|i| i as f64 * 0.25).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 2.5f64.mul_add(xi, 1.2)).collect();

    let lin = Linear::new("l_");
    let model = Model::from(lin);
    let params = model.make_params().unwrap();

    let report = model.fit(&params, &x, &y).run().unwrap();
    assert!(report.converged());
    assert!((report.effective_dof - 2.0).abs() < 1e-12);
    assert!((report.summary().effective_dof - 2.0).abs() < 1e-12);
}

#[test]
fn f12_effective_dof_penalized_p_greater_than_n_pspline() {
    // 25 cubic B-spline basis functions (p = 25) fitted to N = 20 data points with SmoothnessL2!
    let n_data = 20;
    let x: Vec<f64> = (0..n_data)
        .map(|i| (i as f64) / ((n_data - 1) as f64))
        .collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 0.1f64.mul_add(xi, (std::f64::consts::PI * xi).sin()))
        .collect();

    let spline = BSpline::uniform("s_", 0.0, 1.0, 25, 3).unwrap();
    let coeff_names: Vec<String> = spline.coeffs().iter().map(|k| k.to_string()).collect();
    let p = coeff_names.len();
    assert_eq!(p, 25);
    let model = Model::from(spline);
    let params = model.make_params().unwrap();

    let report = model
        .fit(&params, &x, &y)
        .prior(Prior::smoothness_l2(coeff_names, 2, 10.0))
        .run()
        .unwrap();

    assert!(report.converged());
    assert!(
        report.effective_dof > 1.0 && report.effective_dof < (n_data as f64),
        "expected 1 < effective_dof < N ({}), got {}",
        n_data,
        report.effective_dof
    );
    assert!(report.effective_dof < (p as f64));
    assert!((report.summary().effective_dof - report.effective_dof).abs() < 1e-12);
}

#[test]
fn f9_sparse_jacobian_coloring_and_compressed_fd() {
    // Build a block-sparse multi-peak model with 6 well-separated narrow Gaussians (p = 18)
    // evaluated on a grid where each Gaussian only has support on a local slice.
    let n_peaks = 6;
    let mut peaks = Vec::new();
    for k in 0..n_peaks {
        peaks.push(Gaussian::new(format!("p{k}_")));
    }
    let mut model = Model::from(peaks[0].clone());
    for pk in peaks.iter().skip(1) {
        model += Model::from(pk.clone());
    }

    let mut params = model.make_params().unwrap();
    for (k, pk) in peaks.iter().enumerate() {
        let center = (k as f64).mul_add(20.0, 5.0);
        params.set(pk.amplitude(), 10.0).unwrap();
        params.set(pk.center(), center).unwrap();
        params.set(pk.sigma(), 0.25).unwrap();
    }

    // 10 points tightly clustered around each peak center (60 points total).
    // At distance >= 15 with sigma = 0.25, exp(-0.5 * (15/0.25)^2) == exp(-1800) == 0.0 in f64!
    let mut x = Vec::new();
    for k in 0..n_peaks {
        let center = (k as f64).mul_add(20.0, 5.0);
        for j in 0..10 {
            x.push((j as f64).mul_add(0.2, center - 0.9));
        }
    }

    let compiled = model.compile(&params).unwrap();
    let (pattern, n_colors, colors) = SparseLm::analyze_sparsity(&compiled, &x).unwrap();
    assert_eq!(pattern.nrows, x.len());
    assert_eq!(pattern.ncols, 18);
    assert_eq!(colors.len(), 18);
    assert!(
        n_colors <= 4,
        "expected <= 4 colors for 6 disjoint 3-param peaks, got {n_colors}"
    );

    // Verify distance-2 coloring validity: no two columns sharing a row have the same color.
    for row in 0..pattern.nrows {
        let cols = &pattern.col_idx[pattern.row_ptr[row]..pattern.row_ptr[row + 1]];
        for a in 0..cols.len() {
            assert!(colors[cols[a]] < n_colors);
            for b in (a + 1)..cols.len() {
                assert_ne!(
                    colors[cols[a]], colors[cols[b]],
                    "row {row}: cols {} and {} share color {}",
                    cols[a], cols[b], colors[cols[a]]
                );
            }
        }
    }

    // Verify compressed FD matches exact analytical SparseJacobian using only `n_colors` evals.
    let mut scratch = rslmfit::tape::EvalScratch::new(&compiled, x.len());
    let phi = compiled.initial_phi().to_vec();
    let f0 = compiled.eval(&mut scratch, &x, &phi).unwrap().to_vec();
    let mut eval_count = 0_usize;
    let fd_jac = pattern
        .eval_colored_fd(&phi, &f0, n_colors, &colors, |p_try, out| {
            eval_count += 1;
            let vals = compiled.eval(&mut scratch, &x, p_try)?;
            out.copy_from_slice(vals);
            Ok(())
        })
        .unwrap();

    assert_eq!(eval_count, n_colors);
    assert_eq!(fd_jac.nnz(), pattern.nnz());
    for (v_fd, v_exact) in fd_jac.values.iter().zip(pattern.values.iter()) {
        let scale = v_exact.abs().max(1.0);
        assert!(
            (v_fd - v_exact).abs() <= 1e-5 * scale,
            "compressed FD mismatch: fd={v_fd}, exact={v_exact}"
        );
    }

    // Confirm SparseJacobian::color_columns directly matches analyze_sparsity
    let (n_colors2, colors2) = pattern.color_columns();
    assert_eq!(n_colors, n_colors2);
    assert_eq!(colors, colors2);
}

#[test]
fn f10_callback_early_stop_and_cost_history() {
    let x: Vec<f64> = (0..80).map(|i| (i as f64).mul_add(0.25, -10.0)).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 5.0 * (-0.5 * ((xi - 1.5) / 1.8).powi(2)).exp())
        .collect();

    let g = Gaussian::new("g_");
    let model = Model::from(g.clone());
    let mut params = model.make_params().unwrap();
    params.set(g.amplitude(), 2.0).unwrap();
    params.set(g.center(), -2.0).unwrap();
    params.set(g.sigma(), 4.0).unwrap();

    // 1. Record cost history on full convergence
    let full = model
        .fit(&params, &x, &y)
        .solver(TrustRegionLm::default().with_record_history(true))
        .run()
        .unwrap();
    assert!(full.converged());
    assert!(!full.cost_history.is_empty());
    assert_eq!(full.cost_history.len(), full.niter);
    for w in full.cost_history.windows(2) {
        assert!(
            w[1] <= w[0] + 1e-12,
            "cost history should be non-increasing: {} -> {}",
            w[0],
            w[1]
        );
    }
    assert_eq!(full.summary().cost_history, full.cost_history);

    // 2. Early stop via callback on iteration 2
    let seen_iters = Arc::new(AtomicUsize::new(0));
    let seen_clone = Arc::clone(&seen_iters);
    let stopped = model
        .fit(&params, &x, &y)
        .solver(
            TrustRegionLm::default()
                .with_record_history(true)
                .with_callback(move |info: &IterationInfo| {
                    seen_clone.fetch_add(1, Ordering::Relaxed);
                    assert!(info.cost.is_finite());
                    assert!(info.grad_norm.is_finite());
                    assert!(info.lambda > 0.0);
                    assert!(info.nfev >= info.iter);
                    if info.iter >= 2 {
                        CallbackAction::Stop
                    } else {
                        CallbackAction::Continue
                    }
                }),
        )
        .run()
        .unwrap();

    assert_eq!(stopped.termination, TerminationReason::UserStopped);
    assert!(!stopped.converged());
    assert_eq!(stopped.niter, 2);
    assert_eq!(seen_iters.load(Ordering::Relaxed), 2);
    assert_eq!(stopped.cost_history.len(), 2);
}
