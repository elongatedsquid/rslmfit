#![no_main]

use arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;
use rslmfit_fuzz_harnesses::fuzz_deconv2d_and_baseline;

fuzz_target!(|data: &[u8]| {
    let mut u = Unstructured::new(data);
    let _ = fuzz_deconv2d_and_baseline(&mut u);
});
