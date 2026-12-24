//! Dedicated integration test binary with a thread-local `CountingAlloc` global allocator
//! verifying that compiled CSE DAGs and nonlinear tie graphs perform **zero heap allocations**
//! across `eval`, `eval_and_jacobian`, and `eval_directional_d2` after `EvalScratch` warm-up.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use arbitrary::Unstructured;
use rslmfit::models::{BSpline, Gaussian, Linear, Voigt};
use rslmfit::{EvalScratch, Model, tie_expr};
use rslmfit_fuzz_harnesses::{arbtest_budget, fuzz_tape_zero_alloc};

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc() {
    let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
}

#[inline]
fn thread_alloc_count() -> usize {
    THREAD_ALLOCS.with(Cell::get)
}

struct CountingAlloc;

// SAFETY: Delegates directly to `std::alloc::System` while incrementing a const-initialized
// thread-local counter via `try_with` (which never allocates).
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Forwarded unchanged to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: Forwarded unchanged to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded unchanged to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn test_target06_empty_and_short_slices() {
    for slice in [
        &[][..],
        &[0_u8][..],
        &[1_u8, 2][..],
        &[0xFF_u8; 2][..],
        &[0xFF_u8; 3][..],
        &[0xFF_u8; 8][..],
    ] {
        let mut u = Unstructured::new(slice);
        let _ = fuzz_tape_zero_alloc(&mut u, &thread_alloc_count);
    }
}

#[test]
fn test_zero_alloc_across_shrinking_and_equal_slice_lengths() {
    let g1 = Gaussian::new("g1_");
    let v1 = Voigt::new("v1_");
    let sp = BSpline::cubic_uniform("sp_", -8.0, 8.0, 6).expect("cubic uniform spline");
    let lin = Linear::new("lin_");

    // Shared Arc<ExprNode> subexpression exercises CSE cache registers + nonlinear tie_expr!.
    let shared = Model::leaf(g1.clone()) + lin;
    let model = shared.clone() + shared * 0.5 + Model::leaf(v1.clone()) + Model::leaf(sp);

    let mut params = model.make_params().expect("make_params");
    params.set(g1.amplitude(), 3.0).expect("g1 amp");
    params.set(g1.center(), -0.5).expect("g1 center");
    params.set(g1.sigma(), 1.2).expect("g1 sigma");
    params.set(v1.area(), 4.5).expect("v1 area");
    params.set(v1.center(), 1.1).expect("v1 center");
    params.set(v1.gamma(), 0.6).expect("v1 gamma");
    params
        .tie(
            v1.sigma(),
            tie_expr!([g1.sigma()] => |s| S::constant(0.4).mul_add((S::constant(0.2) * s).tanh(), s)),
        )
        .expect("nonlinear tie");

    let compiled = model.compile(&params).expect("compile CSE DAG");
    let phi = compiled.initial_phi().to_vec();
    let vel = vec![0.02_f64; compiled.n_free()];
    let x_full: Vec<f64> = (0..64).map(|i| (i as f64).mul_add(0.2, -6.3)).collect();
    let mut scratch = EvalScratch::new(&compiled, 64);

    // Warm up at maximum slice length m = 64.
    let _ = compiled.eval(&mut scratch, &x_full, &phi).expect("warm eval");
    let _ = compiled
        .eval_and_jacobian(&mut scratch, &x_full, &phi)
        .expect("warm jac");
    let d2_warm = compiled
        .eval_directional_d2(&mut scratch, &x_full, &phi, &vel)
        .expect("warm d2");
    assert!(d2_warm.is_some());

    // Measure allocations across shrinking and equal lengths m = 64, 17, 1, 64.
    for m in [64_usize, 17, 1, 64] {
        let xs = &x_full[..m];
        let before = thread_alloc_count();
        let _ = compiled.eval(&mut scratch, xs, &phi).expect("eval");
        let _ = compiled
            .eval_and_jacobian(&mut scratch, xs, &phi)
            .expect("eval_and_jacobian");
        let d2 = compiled
            .eval_directional_d2(&mut scratch, xs, &phi, &vel)
            .expect("eval_directional_d2");
        let after = thread_alloc_count();
        assert!(d2.is_some(), "all 1D built-in leaves should support Jet2");
        assert_eq!(
            after - before,
            0,
            "expected 0 heap allocations at m={m}, observed {}",
            after - before
        );
    }
}

#[test]
fn arbtest_t06_tape_zero_alloc() {
    arbtest::arbtest(|u| fuzz_tape_zero_alloc(u, &thread_alloc_count)).budget(arbtest_budget());
}
