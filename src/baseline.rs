//! Non-parametric spectroscopy baseline estimation algorithms:
//! - [`snip`]: Statistics-sensitive Non-linear Iterative Peak-clipping (Ryan et al. 1988;
//!   Morháč et al. 1997) with optional Log-Log-Square-root (LLS) dynamic-range compression
//!   and decreasing-window peak stripping.
//! - [`arpls`]: Asymmetrically Reweighted Penalized Least Squares (Baek et al. 2015) using
//!   an allocation-free $O(N)$ pentadiagonal $LDL^T$ Whittaker smoother (Eilers 2003).

use crate::error::{FitError, Result};

/// Estimate a non-parametric continuum baseline via the Statistics-sensitive Non-linear
/// Iterative Peak-clipping (SNIP) algorithm.
///
/// # Arguments
/// - `y`: Uniformly spaced 1D spectrum values.
/// - `max_half_window`: Maximum clipping half-window $M \ge 1$ in channels (typically chosen
///   around $1.5\times$–$2\times$ the widest peak FWHM in channels).
/// - `decreasing`: When `true` (recommended; Morháč et al. 1997), sweeps window width
///   $p = M, M-1, \dots, 1$ to eliminate scalloped multi-peak artifacts; when `false`,
///   sweeps $p = 1, 2, \dots, M$ (original Ryan et al. 1988 order).
/// - `lls_transform`: When `true` (recommended for high-dynamic-range count spectra), applies
///   the Ryan et al. (1988) Log-Log-Square-root (LLS) compression
///   $v = \ln(\ln(\sqrt{y + 1} + 1) + 1)$ before clipping and inverts afterwards.
///
/// # References
/// - Ryan, C. G., Clayton, E., Griffin, W. L., Sie, S. H., & Cousens, D. R. (1988),
///   *"SNIP, a statistics-sensitive background treatment for the quantitative analysis of
///   PIXE spectra in geoscience applications"*, *Nucl. Instrum. Methods Phys. Res. B*
///   34(3), 396–402 (<https://doi.org/10.1016/0168-583X(88)90063-8>).
/// - Morháč, M., Kliman, J., Matoušek, V., Veselský, M., & Turzo, I. (1997),
///   *"Background elimination methods for multidimensional coincidence $\gamma$-ray spectra"*,
///   *Nucl. Instrum. Methods Phys. Res. A* 401(1), 113–132
///   (<https://doi.org/10.1016/S0168-9002(97)01023-1>).
pub fn snip(
    y: &[f64],
    max_half_window: usize,
    decreasing: bool,
    lls_transform: bool,
) -> Result<Vec<f64>> {
    if max_half_window == 0 {
        return Err(FitError::InvalidConfig(
            "baseline::snip requires max_half_window >= 1",
        ));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("snip y"));
    }
    let n = y.len();
    if n <= 2 {
        return Ok(y.to_vec());
    }

    let offset = if lls_transform {
        y.iter().copied().fold(0.0_f64, f64::min)
    } else {
        0.0
    };

    let mut cur: Vec<f64> = if lls_transform {
        y.iter()
            .map(|&yi| {
                let u = (yi - offset).max(0.0);
                let s = (u + 1.0).sqrt();
                s.ln_1p().ln_1p()
            })
            .collect()
    } else {
        y.to_vec()
    };

    let m_eff = max_half_window.min((n - 1) / 2);
    if m_eff > 0 {
        let mut next = cur.clone();
        if decreasing {
            for p in (1..=m_eff).rev() {
                next[..p].copy_from_slice(&cur[..p]);
                for i in p..(n - p) {
                    let avg = 0.5f64.mul_add(cur[i - p], 0.5 * cur[i + p]);
                    next[i] = cur[i].min(avg);
                }
                next[(n - p)..].copy_from_slice(&cur[(n - p)..]);
                std::mem::swap(&mut cur, &mut next);
            }
        } else {
            for p in 1..=m_eff {
                next[..p].copy_from_slice(&cur[..p]);
                for i in p..(n - p) {
                    let avg = 0.5f64.mul_add(cur[i - p], 0.5 * cur[i + p]);
                    next[i] = cur[i].min(avg);
                }
                next[(n - p)..].copy_from_slice(&cur[(n - p)..]);
                std::mem::swap(&mut cur, &mut next);
            }
        }
    }

    if lls_transform {
        for v in &mut cur {
            let s = v.exp_m1().exp_m1();
            let u = (s - 1.0).mul_add(s + 1.0, 0.0).max(0.0);
            *v = u + offset;
        }
    }

    if cur.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }

    Ok(cur)
}

/// Solve $(W + \lambda D_2^T D_2) z = W y$ in $O(N)$ time and zero heap allocations
/// using an in-place pentadiagonal $LDL^T$ factorization.
#[allow(clippy::too_many_arguments)]
fn solve_pentadiagonal_whittaker(
    y: &[f64],
    w: &[f64],
    lambda: f64,
    s0: &[f64],
    s1: &[f64],
    s2: &[f64],
    d: &mut [f64],
    l1: &mut [f64],
    l2: &mut [f64],
    z: &mut [f64],
) {
    let n = y.len();
    for i in 0..n {
        let mut di = lambda.mul_add(s0[i], w[i]).max(1e-14);
        if i >= 1 {
            di = (-d[i - 1]).mul_add(l1[i - 1] * l1[i - 1], di);
        }
        if i >= 2 {
            di = (-d[i - 2]).mul_add(l2[i - 2] * l2[i - 2], di);
        }
        di = di.max(1e-15);
        d[i] = di;

        if i + 1 < n {
            let mut num1 = lambda * s1[i];
            if i >= 1 {
                num1 = (-d[i - 1] * l2[i - 1]).mul_add(l1[i - 1], num1);
            }
            l1[i] = num1 / di;
        }
        if i + 2 < n {
            l2[i] = (lambda * s2[i]) / di;
        }
    }

    // Forward substitution: L u = W y (stored into z)
    for i in 0..n {
        let mut ui = w[i] * y[i];
        if i >= 1 {
            ui = (-l1[i - 1]).mul_add(z[i - 1], ui);
        }
        if i >= 2 {
            ui = (-l2[i - 2]).mul_add(z[i - 2], ui);
        }
        z[i] = ui;
    }

    // Back substitution: L^T z = D^{-1} u
    for i in (0..n).rev() {
        let mut zi = z[i] / d[i];
        if i + 1 < n {
            zi = (-l1[i]).mul_add(z[i + 1], zi);
        }
        if i + 2 < n {
            zi = (-l2[i]).mul_add(z[i + 2], zi);
        }
        z[i] = zi;
    }
}

/// Estimate a smooth continuum baseline via Asymmetrically Reweighted Penalized Least
/// Squares (`arPLS`).
///
/// Solves each second-difference Whittaker system in $O(N)$ time via a banded pentadiagonal
/// $LDL^T$ factorization. Unlike asymmetric least squares (`AsLS`), `arPLS` estimates the baseline noise standard
/// deviation $\sigma_{d^-}$ from negative residuals $d^- = \{y_i - z_i < 0\}$ and applies a
/// smooth logistic roll-off two noise standard deviations above the reflected noise mean,
/// preventing systematic downward baseline bias in peak-free regions.
///
/// # Arguments
/// - `y`: Uniformly spaced 1D spectrum values ($N \ge 3$).
/// - `lambda`: Second-difference roughness penalty $\lambda > 0$ (typical range $10^3$–$10^8$).
/// - `max_iter`: Maximum IRLS reweighting iterations (default `50` when `>= 1`).
/// - `tol`: Relative weight-vector convergence tolerance $\|w^{(t)} - w^{(t-1)}\|_2 / \|w^{(t-1)}\|_2$
///   (e.g. `1e-6`).
///
/// # References
/// - Baek, S.-J., Park, A., Ahn, Y.-J., & Choo, J. (2015), *"Baseline correction using
///   asymmetrically reweighted penalized least squares smoothing"*, *Analyst* 140(1),
///   250–257 (<https://doi.org/10.1039/c4an01061b>).
/// - Eilers, P. H. C. (2003), *"A perfect smoother"*, *Anal. Chem.* 75(14), 3631–3636
///   (<https://doi.org/10.1021/ac034173t>).
pub fn arpls(y: &[f64], lambda: f64, max_iter: usize, tol: f64) -> Result<Vec<f64>> {
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err(FitError::InvalidConfig(
            "baseline::arpls requires finite lambda > 0",
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(FitError::InvalidConfig(
            "baseline::arpls requires finite tol > 0",
        ));
    }
    if max_iter == 0 {
        return Err(FitError::InvalidConfig(
            "baseline::arpls requires max_iter >= 1",
        ));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("arpls y"));
    }
    let n = y.len();
    if n < 3 {
        return Err(FitError::InvalidConfig(
            "baseline::arpls requires at least 3 data points",
        ));
    }

    // Precompute pentadiagonal bands of S = D_2^T D_2 where (D_2 z)_k = z_k - 2 z_{k+1} + z_{k+2}.
    let mut s0 = vec![0.0_f64; n];
    let mut s1 = vec![0.0_f64; n - 1];
    let mut s2 = vec![0.0_f64; n - 2];
    for k in 0..(n - 2) {
        s0[k] += 1.0;
        s0[k + 1] += 4.0;
        s0[k + 2] += 1.0;
        s1[k] -= 2.0;
        s1[k + 1] -= 2.0;
        s2[k] += 1.0;
    }

    let mut w = vec![1.0_f64; n];
    let mut w_new = vec![1.0_f64; n];
    let mut d_diag = vec![0.0_f64; n];
    let mut l1 = vec![0.0_f64; n];
    let mut l2 = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];

    for _iter in 0..max_iter {
        solve_pentadiagonal_whittaker(
            y,
            &w,
            lambda,
            &s0,
            &s1,
            &s2,
            &mut d_diag,
            &mut l1,
            &mut l2,
            &mut z,
        );
        if z.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteEvaluation);
        }

        let mut count_neg = 0_usize;
        let mut sum_neg = 0.0_f64;
        for i in 0..n {
            let di = y[i] - z[i];
            if di < 0.0 {
                count_neg += 1;
                sum_neg += di;
            }
        }
        if count_neg < 2 {
            break;
        }
        let mean_neg = sum_neg / (count_neg as f64);
        let mut var_acc = 0.0_f64;
        for i in 0..n {
            let di = y[i] - z[i];
            if di < 0.0 {
                let diff = di - mean_neg;
                var_acc = diff.mul_add(diff, var_acc);
            }
        }
        let std_neg = (var_acc / ((count_neg - 1) as f64)).sqrt();
        if !std_neg.is_finite() || std_neg <= 1e-15 {
            break;
        }

        let cutoff = 2.0f64.mul_add(std_neg, -mean_neg);
        if !cutoff.is_finite() {
            break;
        }
        let mut diff_sq = 0.0_f64;
        let mut w_sq = 0.0_f64;
        for i in 0..n {
            let di = y[i] - z[i];
            let arg = (2.0 * (di - cutoff) / std_neg).clamp(-500.0, 500.0);
            let wi = 1.0 / (1.0 + arg.exp());
            w_new[i] = wi;
            let dw = wi - w[i];
            diff_sq = dw.mul_add(dw, diff_sq);
            w_sq = w[i].mul_add(w[i], w_sq);
        }
        w.copy_from_slice(&w_new);
        if w_sq > 0.0 && (diff_sq / w_sq).sqrt() < tol {
            solve_pentadiagonal_whittaker(
                y,
                &w,
                lambda,
                &s0,
                &s1,
                &s2,
                &mut d_diag,
                &mut l1,
                &mut l2,
                &mut z,
            );
            if z.iter().any(|v| !v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }
            break;
        }
    }

    Ok(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arpls_and_snip_reject_overflowing_intermediate_evaluations() {
        let y_extreme = [-1e308, 0.0, 1e308, 1e308, 1e308];
        assert!(matches!(
            arpls(&[1.0, 2.0, 3.0, 2.0, 1.0], f64::MAX, 5, 1e-6),
            Err(FitError::NonFiniteEvaluation)
        ));
        assert!(matches!(
            arpls(&y_extreme, 1e4, 5, 1e-6),
            Err(FitError::NonFiniteEvaluation)
        ));
        assert!(matches!(
            snip(&y_extreme, 2, true, true),
            Err(FitError::NonFiniteEvaluation)
        ));
        // Non-LLS SNIP on extreme identical values should not overflow the midpoint average.
        let b_max = snip(&[f64::MAX; 5], 2, true, false).expect("non-LLS snip avoids sum overflow");
        assert!(b_max.iter().all(|v| v.is_finite()));
    }
}
