//! Deterministic smoke tests and `arbtest` property suites for `rslmfit` fuzz harnesses.

use arbitrary::Unstructured;
use rslmfit::models::Linear;
use rslmfit::{FitError, Model};
use rslmfit::__fuzz_internals::{
    eval_priors_cost_and_grad_at_phi, is_jointly_linear, log_jacobian_det_and_grad,
};
use rslmfit_fuzz_harnesses::{arbtest_budget, fuzz_special_and_autodiff};

#[test]
fn test_fuzz_internals_rejects_mismatched_lengths_and_oob_indices() {
    let lin = Linear::new("lin_");
    let model = Model::leaf(lin);
    let params = model.make_params().expect("make_params");
    let compiled = model.compile(&params).expect("compile");

    assert!(!is_jointly_linear(&compiled, &[usize::MAX]));
    assert!(matches!(
        log_jacobian_det_and_grad(compiled.mapping(), &[], &mut []),
        Err(FitError::LengthMismatch { .. })
    ));
    assert!(matches!(
        eval_priors_cost_and_grad_at_phi(&[], compiled.mapping(), &[], &mut [0.0; 99]),
        Err(FitError::LengthMismatch { .. })
    ));
}

#[test]
fn test_target01_empty_and_short_slices() {
    for slice in [&[][..], &[0_u8][..], &[0xFF_u8; 3][..]] {
        let mut u = Unstructured::new(slice);
        let _ = fuzz_special_and_autodiff(&mut u);
    }
}

#[test]
fn arbtest_t01_special_and_autodiff() {
    arbtest::arbtest(fuzz_special_and_autodiff).budget(arbtest_budget());
}
