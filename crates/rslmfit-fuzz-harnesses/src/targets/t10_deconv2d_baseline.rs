//! Target 10 (`deconv2d_and_baseline`): Layer 5 1D baseline estimation and 2D PSF deconvolution fuzzing.
//!
//! - Regime A tests `baseline::snip`, `baseline::arpls`, and direct `pub`-field mutations of
//!   `RlDeconvConfig` / `FistaDeconvConfig` plus `wiener_deconv_2d` on empty, oversized, negative,
//!   mismatched, and non-finite inputs, asserting zero panics and valid finite outputs on every `Ok`.
//! - Regime B checks:
//!   1. `snip` and `arpls` return finite vectors of length `y.len()`, with `snip` bounded by local
//!      signal envelopes on non-negative peak-plus-baseline spectra.
//!   2. `richardson_lucy_2d` pixel non-negativity (`>= 0.0`) across arbitrary rectangular and prime
//!      grids (`3..=16 x 3..=16`), and exact flux conservation (`|sum(reblurred) - sum(obs)| <= 1e-9 * sum(obs)`)
//!      for unregularized RL (`tv_lambda == 0.0`, `background: None`).
//!   3. `fista_deconv_2d` non-negativity and objective reduction vs initial image, plus
//!      `wiener_deconv_2d` exact constant-field recovery and noiseless deconvolution finiteness.

use arbitrary::Unstructured;
use rslmfit::baseline::{arpls, snip};
use rslmfit::deconv2d::{
    Deconv2DReport, EdgePadding, FistaDeconvConfig, RlDeconvConfig, fista_deconv_2d,
    richardson_lucy_2d, wiener_deconv_2d,
};
use rslmfit::CallbackAction;

use crate::rng::{Regime, draw_adversarial_f64, draw_regime, draw_smooth_f64};

const MAX_1D_LEN: usize = 64;
const MAX_2D_DIM: usize = 16;
const MAX_PSF_DIM: usize = 7;
const MAX_DECONV_ITER: usize = 15;

fn draw_padding(u: &mut Unstructured<'_>) -> arbitrary::Result<EdgePadding> {
    Ok(if u.arbitrary()? {
        EdgePadding::Clamp
    } else {
        EdgePadding::Zero
    })
}

fn draw_adv_vec(u: &mut Unstructured<'_>, len: usize) -> arbitrary::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(draw_adversarial_f64(u)?);
    }
    Ok(out)
}

fn draw_near_len(u: &mut Unstructured<'_>, target: usize, cap: usize) -> arbitrary::Result<usize> {
    if u.int_in_range(0_u8..=3)? < 3 {
        Ok(target)
    } else {
        u.int_in_range(0_usize..=cap)
    }
}

fn assert_deconv_report_invariants(
    rep: &Deconv2DReport,
    ny: usize,
    nx: usize,
    require_non_neg: bool,
    ctx: &str,
) {
    let n = ny * nx;
    assert_eq!(rep.ny, ny, "{ctx}: ny mismatch");
    assert_eq!(rep.nx, nx, "{ctx}: nx mismatch");
    assert_eq!(rep.image.len(), n, "{ctx}: image len mismatch");
    assert_eq!(rep.reblurred.len(), n, "{ctx}: reblurred len mismatch");
    assert!(
        rep.objective_cost.is_finite(),
        "{ctx}: non-finite objective_cost={:?}",
        rep.objective_cost
    );
    for (i, &v) in rep.image.iter().enumerate() {
        assert!(v.is_finite(), "{ctx}: non-finite image[{i}]={v:?}");
        if require_non_neg {
            assert!(v >= 0.0, "{ctx}: negative image[{i}]={v:?}");
        }
    }
    for (i, &v) in rep.reblurred.iter().enumerate() {
        assert!(v.is_finite(), "{ctx}: non-finite reblurred[{i}]={v:?}");
    }
    for (i, &c) in rep.cost_history.iter().enumerate() {
        assert!(c.is_finite(), "{ctx}: non-finite cost_history[{i}]={c:?}");
    }
}

fn run_adversarial_baseline(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let len = u.int_in_range(0_usize..=MAX_1D_LEN)?;
    let y = draw_adv_vec(u, len)?;
    let half_win = u.int_in_range(0_usize..=40)?;
    let decreasing: bool = u.arbitrary()?;
    let lls: bool = u.arbitrary()?;

    if let Ok(b) = snip(&y, half_win, decreasing, lls) {
        assert_eq!(b.len(), len, "snip output length mismatch");
        assert!(
            b.iter().all(|v| v.is_finite()),
            "snip returned non-finite baseline inside Ok"
        );
    }

    let lambda = draw_adversarial_f64(u)?;
    let max_iter = u.int_in_range(0_usize..=20)?;
    let tol = draw_adversarial_f64(u)?;
    if let Ok(b) = arpls(&y, lambda, max_iter, tol) {
        assert_eq!(b.len(), len, "arpls output length mismatch");
        assert!(
            b.iter().all(|v| v.is_finite()),
            "arpls returned non-finite baseline inside Ok"
        );
    }
    Ok(())
}

fn run_adversarial_deconv2d(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let ny = u.int_in_range(0_usize..=MAX_2D_DIM)?;
    let nx = u.int_in_range(0_usize..=MAX_2D_DIM)?;
    let ky = u.int_in_range(0_usize..=MAX_PSF_DIM)?;
    let kx = u.int_in_range(0_usize..=MAX_PSF_DIM)?;
    let img_len = draw_near_len(u, ny * nx, MAX_2D_DIM * MAX_2D_DIM)?;
    let psf_len = draw_near_len(u, ky * kx, MAX_PSF_DIM * MAX_PSF_DIM)?;
    let image = draw_adv_vec(u, img_len)?;
    let psf = draw_adv_vec(u, psf_len)?;
    let padding = draw_padding(u)?;

    match u.int_in_range(0_u8..=2)? {
        0 => {
            let bg = if u.arbitrary()? {
                let bg_len = draw_near_len(u, ny * nx, MAX_2D_DIM * MAX_2D_DIM)?;
                Some(draw_adv_vec(u, bg_len)?)
            } else {
                None
            };
            let cfg = RlDeconvConfig {
                max_iter: u.int_in_range(0_usize..=MAX_DECONV_ITER)?,
                ftol: draw_adversarial_f64(u)?,
                xtol: draw_adversarial_f64(u)?,
                tv_lambda: draw_adversarial_f64(u)?,
                tv_eps: draw_adversarial_f64(u)?,
                accelerate: u.arbitrary()?,
                background: bg,
                padding,
                record_history: u.arbitrary()?,
                callback: None,
            };
            if let Ok(rep) = richardson_lucy_2d(&image, ny, nx, &psf, ky, kx, &cfg) {
                assert_deconv_report_invariants(&rep, ny, nx, true, "adversarial RL");
            }
        }
        1 => {
            let weights = if u.arbitrary()? {
                let w_len = draw_near_len(u, ny * nx, MAX_2D_DIM * MAX_2D_DIM)?;
                Some(draw_adv_vec(u, w_len)?)
            } else {
                None
            };
            let non_negative: bool = u.arbitrary()?;
            let cfg = FistaDeconvConfig {
                max_iter: u.int_in_range(0_usize..=MAX_DECONV_ITER)?,
                ftol: draw_adversarial_f64(u)?,
                xtol: draw_adversarial_f64(u)?,
                non_negative,
                l1_lambda: draw_adversarial_f64(u)?,
                tv_lambda: draw_adversarial_f64(u)?,
                tv_eps: draw_adversarial_f64(u)?,
                weights,
                padding,
                record_history: u.arbitrary()?,
                callback: None,
            };
            if let Ok(rep) = fista_deconv_2d(&image, ny, nx, &psf, ky, kx, &cfg) {
                assert_deconv_report_invariants(&rep, ny, nx, non_negative, "adversarial FISTA");
            }
        }
        _ => {
            let nsr = draw_adversarial_f64(u)?;
            let lap = draw_adversarial_f64(u)?;
            if let Ok(out) = wiener_deconv_2d(&image, ny, nx, &psf, ky, kx, nsr, lap) {
                assert_eq!(out.len(), ny * nx, "wiener_deconv_2d len mismatch");
                assert!(
                    out.iter().all(|v| v.is_finite()),
                    "wiener_deconv_2d returned non-finite pixel inside Ok"
                );
            }
        }
    }
    Ok(())
}

fn run_smooth_baseline(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let n = u.int_in_range(8_usize..=MAX_1D_LEN)?;
    let c0 = draw_smooth_f64(u, 1.0, 20.0)?;
    let c1 = draw_smooth_f64(u, -2.0, 2.0)?;
    let amp = draw_smooth_f64(u, 5.0, 80.0)?;
    let center = draw_smooth_f64(u, 0.2, 0.8)?;
    let width = draw_smooth_f64(u, 0.04, 0.15)?;

    let mut y = Vec::with_capacity(n);
    let mut y_max = 0.0_f64;
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let base = c1.mul_add(t - 0.5, c0).max(0.1);
        let z = (t - center) / width;
        let val = amp.mul_add((-0.5 * z * z).exp(), base);
        y_max = y_max.max(val);
        y.push(val);
    }

    let half_win = u.int_in_range(1_usize..=(n / 2).max(1))?;
    let decreasing: bool = u.arbitrary()?;
    let lls: bool = u.arbitrary()?;
    let b_snip = snip(&y, half_win, decreasing, lls).expect("smooth snip must succeed");
    assert_eq!(b_snip.len(), n);
    for (i, (&bi, &yi)) in b_snip.iter().zip(y.iter()).enumerate() {
        assert!(bi.is_finite(), "smooth snip non-finite at {i}: {bi:?}");
        assert!(
            bi >= -1e-10 && bi <= 1e-9_f64.mul_add(1.0 + y_max, y_max),
            "smooth snip out of signal envelope at {i}: b={bi:?}, y_max={y_max:?}"
        );
        if !lls {
            assert!(
                bi <= 1e-12_f64.mul_add(1.0 + yi.abs(), yi),
                "non-LLS snip exceeded signal at {i}: b={bi:?} > y={yi:?}"
            );
        }
    }

    let lambda = 10.0_f64.powf(draw_smooth_f64(u, 1.0, 5.0)?);
    let max_iter = u.int_in_range(2_usize..=20)?;
    let b_arpls = arpls(&y, lambda, max_iter, 1e-5).expect("smooth arpls must succeed");
    assert_eq!(b_arpls.len(), n);
    assert!(
        b_arpls.iter().all(|v| v.is_finite()),
        "smooth arpls returned non-finite value"
    );
    Ok(())
}

fn draw_normalized_psf(
    u: &mut Unstructured<'_>,
    ky: usize,
    kx: usize,
) -> arbitrary::Result<Vec<f64>> {
    let mut psf = Vec::with_capacity(ky * kx);
    let cy = (ky / 2) as f64;
    let cx = (kx / 2) as f64;
    let sigma = draw_smooth_f64(u, 0.6, 2.0)?;
    let inv2s2 = 0.5 / (sigma * sigma);
    let mut sum = 0.0_f64;
    for qy in 0..ky {
        for qx in 0..kx {
            let dy = (qy as f64) - cy;
            let dx = (qx as f64) - cx;
            let w = (-dy.mul_add(dy, dx * dx) * inv2s2).exp() * draw_smooth_f64(u, 0.8, 1.2)?;
            psf.push(w);
            sum += w;
        }
    }
    for v in &mut psf {
        *v /= sum;
    }
    Ok(psf)
}

fn draw_smooth_image(
    u: &mut Unstructured<'_>,
    ny: usize,
    nx: usize,
) -> arbitrary::Result<Vec<f64>> {
    let mut img = Vec::with_capacity(ny * nx);
    let bg = draw_smooth_f64(u, 0.5, 5.0)?;
    let amp = draw_smooth_f64(u, 5.0, 40.0)?;
    let cy = draw_smooth_f64(u, 0.0, (ny - 1) as f64)?;
    let cx = draw_smooth_f64(u, 0.0, (nx - 1) as f64)?;
    for iy in 0..ny {
        for ix in 0..nx {
            let dy = (iy as f64) - cy;
            let dx = (ix as f64) - cx;
            let v = amp.mul_add((-0.25 * dy.mul_add(dy, dx * dx)).exp(), bg);
            img.push(v);
        }
    }
    Ok(img)
}

fn run_smooth_rl(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let ny = u.int_in_range(3_usize..=MAX_2D_DIM)?;
    let nx = u.int_in_range(3_usize..=MAX_2D_DIM)?;
    let ky = 2 * u.int_in_range(0_usize..=2)? + 1;
    let kx = 2 * u.int_in_range(0_usize..=2)? + 1;
    let psf = draw_normalized_psf(u, ky, kx)?;
    let image = draw_smooth_image(u, ny, nx)?;
    let obs_sum: f64 = image.iter().sum();

    let padding = draw_padding(u)?;
    let accelerate: bool = u.arbitrary()?;
    let tv_lambda = if u.arbitrary()? {
        0.0
    } else {
        draw_smooth_f64(u, 1e-4, 0.05)?
    };
    let max_iter = u.int_in_range(1_usize..=MAX_DECONV_ITER)?;
    let cfg = RlDeconvConfig::default()
        .with_max_iter(max_iter)
        .with_tv(tv_lambda, 1e-3)
        .with_acceleration(accelerate)
        .with_padding(padding)
        .with_record_history(true);

    let rep = richardson_lucy_2d(&image, ny, nx, &psf, ky, kx, &cfg)
        .expect("smooth richardson_lucy_2d must succeed");
    assert_deconv_report_invariants(&rep, ny, nx, true, "smooth RL");

    if tv_lambda == 0.0 {
        let reblur_sum: f64 = rep.reblurred.iter().sum();
        assert!(
            (reblur_sum - obs_sum).abs() <= 1e-9 * obs_sum,
            "smooth RL flux conservation violated ({ny}x{nx}, {padding:?}, accel={accelerate}): reblurred={reblur_sum} vs obs={obs_sum}"
        );
    }
    Ok(())
}

fn run_smooth_fista_and_wiener(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let ny = u.int_in_range(4_usize..=14)?;
    let nx = u.int_in_range(4_usize..=14)?;
    let ky = 2 * u.int_in_range(0_usize..=2)? + 1;
    let kx = 2 * u.int_in_range(0_usize..=2)? + 1;
    let psf = draw_normalized_psf(u, ky, kx)?;
    let image = draw_smooth_image(u, ny, nx)?;

    let padding = draw_padding(u)?;
    let non_negative: bool = u.arbitrary()?;
    let l1_lambda = if u.arbitrary()? {
        0.0
    } else {
        draw_smooth_f64(u, 1e-4, 0.1)?
    };
    let tv_lambda = if u.arbitrary()? {
        0.0
    } else {
        draw_smooth_f64(u, 1e-4, 0.1)?
    };
    let max_iter = u.int_in_range(2_usize..=MAX_DECONV_ITER)?;
    let early_stop: bool = u.arbitrary()?;
    let mut cfg = FistaDeconvConfig::default()
        .with_max_iter(max_iter)
        .with_non_negative(non_negative)
        .with_l1(l1_lambda)
        .with_tv(tv_lambda, 1e-3)
        .with_padding(padding)
        .with_record_history(true);
    if early_stop {
        cfg = cfg.with_callback(|it| {
            if it >= 2 {
                CallbackAction::Stop
            } else {
                CallbackAction::Continue
            }
        });
    }

    let rep = fista_deconv_2d(&image, ny, nx, &psf, ky, kx, &cfg)
        .expect("smooth fista_deconv_2d must succeed");
    assert_deconv_report_invariants(&rep, ny, nx, non_negative, "smooth FISTA");
    if let Some(&init_cost) = rep.cost_history.first() {
        assert!(
            rep.objective_cost <= 1e-8_f64.mul_add(1.0 + init_cost.abs(), init_cost),
            "smooth FISTA failed to reduce or maintain cost: final={} vs init={init_cost}",
            rep.objective_cost
        );
    }

    // Wiener: exact constant-image inversion under normalized PSF as nsr -> 1e-10
    let c_val = draw_smooth_f64(u, 0.5, 25.0)?;
    let const_img = vec![c_val; ny * nx];
    let w_const = wiener_deconv_2d(&const_img, ny, nx, &psf, ky, kx, 1e-10, 0.0)
        .expect("smooth wiener_deconv_2d must succeed");
    assert_eq!(w_const.len(), ny * nx);
    for (i, &v) in w_const.iter().enumerate() {
        assert!(
            v.is_finite() && (v - c_val).abs() <= 1e-6 * (1.0 + c_val.abs()),
            "wiener constant recovery mismatch at {i}: got {v:?}, expected {c_val:?}"
        );
    }

    let nsr = 10.0_f64.powf(draw_smooth_f64(u, -8.0, -1.0)?);
    let lap = if u.arbitrary()? {
        0.0
    } else {
        10.0_f64.powf(draw_smooth_f64(u, -6.0, -1.0)?)
    };
    let w_out = wiener_deconv_2d(&image, ny, nx, &psf, ky, kx, nsr, lap)
        .expect("smooth wiener_deconv_2d on general image");
    assert_eq!(w_out.len(), ny * nx);
    assert!(w_out.iter().all(|v| v.is_finite()));
    Ok(())
}

/// Target 10 (`deconv2d_and_baseline`) structured fuzzing entrypoint.
pub fn fuzz_deconv2d_and_baseline(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match draw_regime(u)? {
        Regime::Adversarial => {
            if u.arbitrary()? {
                run_adversarial_baseline(u)
            } else {
                run_adversarial_deconv2d(u)
            }
        }
        Regime::Smooth => match u.int_in_range(0_u8..=2)? {
            0 => run_smooth_baseline(u),
            1 => run_smooth_rl(u),
            _ => run_smooth_fista_and_wiener(u),
        },
    }
}
