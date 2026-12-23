#![no_main]

use arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;
use rslmfit_fuzz_harnesses::fuzz_objectives_and_common;

fuzz_target!(|data: &[u8]| {
    let mut u = Unstructured::new(data);
    let _ = fuzz_objectives_and_common(&mut u);
});
