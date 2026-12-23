#![no_main]

use arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;
use rslmfit_fuzz_harnesses::fuzz_params_ties_priors_constraints;

fuzz_target!(|data: &[u8]| {
    let mut u = Unstructured::new(data);
    let _ = fuzz_params_ties_priors_constraints(&mut u);
});
