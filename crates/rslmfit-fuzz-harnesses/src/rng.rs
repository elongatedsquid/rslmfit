//! Two-regime (`Adversarial` / `Smooth`) random input primitives, 4-point central
//! finite-difference evaluators, and shared `FitReport` / `McmcChain` invariant assertions.

use arbitrary::Unstructured;
use nalgebra::DMatrix;
use rslmfit::{FitReport, McmcChain, Parameters, Tie};

/// Targeted IEEE-754 and branch-threshold dictionary used in [`Regime::Adversarial`].
const ADVERSARIAL_F64_DICT: [f64; 28] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::MIN_POSITIVE,
    -f64::MIN_POSITIVE,
    5e-324,
    -5e-324,
    f64::MAX,
    f64::MIN,
    1.0 - f64::EPSILON,
    1.0 + f64::EPSILON,
    0.46875,
    -0.46875,
    4.0,
    -4.0,
    -26.628,
    26.628,
    20.0,
    27.3,
    37.0,
    -37.0,
    1e153,
];

/// Input-generation regime separating unrestricted totality tests from well-conditioned
/// differential/metamorphic mathematical checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Regime {
    /// Unrestricted IEEE-754 bit patterns, edge dictionary values, and invalid shapes (~40%).
    Adversarial,
    /// Smooth interior physical domains suitable for AD-vs-FD and solver equivalence checks (~60%).
    Smooth,
}

/// Draw [`Regime::Adversarial`] with probability ~40% and [`Regime::Smooth`] with probability ~60%.
pub fn draw_regime(u: &mut Unstructured<'_>) -> arbitrary::Result<Regime> {
    let bucket = u.int_in_range(0_u8..=9)?;
    if bucket < 4 {
        Ok(Regime::Adversarial)
    } else {
        Ok(Regime::Smooth)
    }
}

/// Draw an unrestricted `f64` mixing raw 64-bit IEEE-754 bit patterns with targeted
/// special-function / floating-point boundary constants (including ULP neighbors).
pub fn draw_adversarial_f64(u: &mut Unstructured<'_>) -> arbitrary::Result<f64> {
    let mode = u.int_in_range(0_u8..=3)?;
    match mode {
        0 => {
            let idx = u.int_in_range(0..=ADVERSARIAL_F64_DICT.len() - 1)?;
            Ok(ADVERSARIAL_F64_DICT[idx])
        }
        1 => {
            let idx = u.int_in_range(0..=ADVERSARIAL_F64_DICT.len() - 1)?;
            let base = ADVERSARIAL_F64_DICT[idx];
            let delta = i64::from(u.int_in_range(-4_i8..=4)?);
            let bits = base.to_bits().wrapping_add_signed(delta);
            Ok(f64::from_bits(bits))
        }
        _ => Ok(f64::from_bits(u.arbitrary::<u64>()?)),
    }
}

/// Draw a finite `f64` uniformly across `[lo, hi]` with full 53-bit mantissa resolution.
pub fn draw_smooth_f64(u: &mut Unstructured<'_>, lo: f64, hi: f64) -> arbitrary::Result<f64> {
    let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    if (b - a).abs() == 0.0 {
        return Ok(a);
    }
    let bits: u64 = u.arbitrary()?;
    let scale = 1.0 / ((1_u64 << 53) as f64);
    let t = ((bits >> 11) as f64) * scale;
    Ok(((1.0 - t).mul_add(a, t * b)).clamp(a, b))
}

/// Draw `n` ascending coordinates inside `[lo, hi]` separated by at least `min_dx`.
pub fn draw_sorted_grid(
    u: &mut Unstructured<'_>,
    n: usize,
    lo: f64,
    hi: f64,
    min_dx: f64,
) -> arbitrary::Result<Vec<f64>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    if n == 1 {
        return Ok(vec![draw_smooth_f64(u, a, b)?]);
    }
    let dx = min_dx.max(0.0);
    let req_span = ((n - 1) as f64) * dx;
    let total_span = b - a;
    if total_span <= req_span {
        let step = if total_span > 0.0 {
            total_span / ((n - 1) as f64)
        } else {
            dx
        };
        return Ok((0..n).map(|i| (i as f64).mul_add(step, a)).collect());
    }
    let slack = total_span - req_span;
    let mut offsets = Vec::with_capacity(n);
    for _ in 0..n {
        offsets.push(draw_smooth_f64(u, 0.0, slack)?);
    }
    offsets.sort_by(f64::total_cmp);
    let mut grid = Vec::with_capacity(n);
    for (i, off) in offsets.into_iter().enumerate() {
        let val = ((i as f64).mul_add(dx, a + off)).clamp(a, b);
        grid.push(val);
    }
    Ok(grid)
}

/// Evaluate the 4-point $O(h^4)$ central finite-difference derivative of `f` at `x`
/// using step `h = 1e-6 * (1.0 + x.abs())`.
///
/// Returns `None` if `x` or any stencil evaluation is non-finite or exceeds `1e150` in magnitude.
pub fn central_fd_4pt(f: impl Fn(f64) -> f64, x: f64) -> Option<f64> {
    if !x.is_finite() {
        return None;
    }
    let h = 1e-6 * (1.0 + x.abs());
    if !h.is_finite() || h == 0.0 {
        return None;
    }
    let f0 = f(x);
    let fp1 = f(x + h);
    let fm1 = f(x - h);
    let fp2 = f(2.0_f64.mul_add(h, x));
    let fm2 = f((-2.0_f64).mul_add(h, x));
    for v in [f0, fp1, fm1, fp2, fm2] {
        if !v.is_finite() || v.abs() > 1e150 {
            return None;
        }
    }
    let deriv = 8.0_f64.mul_add(fp1 - fm1, fm2 - fp2) / (12.0 * h);
    (deriv.is_finite() && deriv.abs() <= 1e150).then_some(deriv)
}

/// Assert first-order derivative parity `|ad - fd| <= 1e-6 + 1e-5 * ad.abs().max(fd.abs())`.
pub fn assert_close_1st_deriv(ad: f64, fd: f64, ctx: &str) {
    let scale = ad.abs().max(fd.abs());
    let tol = 1e-5_f64.mul_add(scale, 1e-6);
    let diff = (ad - fd).abs();
    assert!(
        ad.is_finite() && fd.is_finite() && diff <= tol,
        "{ctx}: AD={ad:?} vs FD={fd:?} (diff={diff:?}, tol={tol:?})"
    );
}

fn check_covariance_matrix_invariants(cov: &DMatrix<f64>, corr: &DMatrix<f64>, n_params: usize) {
    assert_eq!(cov.nrows(), n_params, "covariance row count mismatch");
    assert_eq!(cov.ncols(), n_params, "covariance col count mismatch");
    assert_eq!(corr.nrows(), n_params, "correlation row count mismatch");
    assert_eq!(corr.ncols(), n_params, "correlation col count mismatch");

    for r in 0..n_params {
        let diag = cov[(r, r)];
        assert!(diag.is_finite(), "non-finite covariance diagonal at {r}: {diag:?}");
        assert!(diag >= -1e-12, "negative covariance diagonal at {r}: {diag:?}");

        let c_diag = corr[(r, r)];
        assert!(
            c_diag.is_finite() && (c_diag - 1.0).abs() <= 1e-11,
            "invalid correlation diagonal at {r}: {c_diag:?}"
        );

        for c in 0..n_params {
            let cij = cov[(r, c)];
            let cji = cov[(c, r)];
            assert!(cij.is_finite(), "non-finite covariance entry ({r}, {c}): {cij:?}");
            let scale = cov[(r, r)].abs().max(cov[(c, c)].abs()).max(cij.abs());
            assert!(
                (cij - cji).abs() <= 1e-10 * (1.0 + scale),
                "asymmetric covariance ({r}, {c}): {cij:?} vs {cji:?}"
            );

            let rij = corr[(r, c)];
            assert!(
                rij.is_finite() && (-1.0 - 1e-11..=1.0 + 1e-11).contains(&rij),
                "correlation ({r}, {c}) out of [-1, 1]: {rij:?}"
            );
        }
    }
}

/// Assert structural, finiteness, bound, fixed-value, tie, and covariance invariants on
/// any `Ok(FitReport)` returned by a solver.
pub fn assert_fit_report_invariants<X: Copy + Send + Sync + 'static>(
    report: &FitReport<X>,
    params: &Parameters,
    n_points: usize,
) {
    let n_compiled = report.param_names.len();
    check_covariance_matrix_invariants(&report.covariance, &report.correlation, n_compiled);
    assert_eq!(report.uncertainties.len(), n_compiled);

    for name in &report.param_names {
        let theta = report
            .value(name)
            .expect("compiled parameter must be present in report.params");
        assert!(
            theta.is_finite(),
            "non-finite fitted parameter `{name}` = {theta:?}"
        );
        let se = report
            .stderr(name)
            .expect("compiled parameter must be present in report.uncertainties");
        assert!(
            se.is_finite() && se >= 0.0,
            "invalid stderr for `{name}` = {se:?}"
        );

        if let Some(src) = params.get(name) {
            if let Some(tie) = &src.tie {
                let expected = match tie {
                    Tie::Alias(t) => report.value(t).expect("tie target present"),
                    Tie::Scale { target, factor } => {
                        factor * report.value(target).expect("tie target present")
                    }
                    Tie::Affine {
                        target,
                        scale,
                        offset,
                    } => scale.mul_add(
                        report.value(target).expect("tie target present"),
                        *offset,
                    ),
                    Tie::LinearComb { terms, offset } => terms.iter().fold(*offset, |acc, (t, c)| {
                        c.mul_add(report.value(t).expect("tie target present"), acc)
                    }),
                    Tie::Expr(nl) => {
                        let args: Vec<f64> = nl
                            .inputs
                            .iter()
                            .map(|t| report.value(t).expect("tie input present"))
                            .collect();
                        nl.kernel.eval_f64(&args)
                    }
                };
                let tol = 1e-11 * (1.0 + theta.abs().max(expected.abs()));
                assert!(
                    expected.is_finite() && (theta - expected).abs() <= tol,
                    "tied parameter `{name}` mismatch: got {theta:?}, expected {expected:?} (tol={tol:?})"
                );
            } else if !src.vary
                || (src.min.is_finite() && src.max.is_finite() && (src.max - src.min).abs() == 0.0)
            {
                assert!(
                    (theta - src.value).abs() <= 1e-15 * (1.0 + src.value.abs()),
                    "fixed parameter `{name}` mutated: got {theta:?}, expected {:?}",
                    src.value
                );
            } else {
                if src.min.is_finite() {
                    let lo = (-1e-12_f64).mul_add(1.0 + src.min.abs(), src.min);
                    assert!(
                        theta >= lo,
                        "parameter `{name}` = {theta:?} violated lower bound {:?} (lo={lo:?})",
                        src.min
                    );
                }
                if src.max.is_finite() {
                    let hi = 1e-12_f64.mul_add(1.0 + src.max.abs(), src.max);
                    assert!(
                        theta <= hi,
                        "parameter `{name}` = {theta:?} violated upper bound {:?} (hi={hi:?})",
                        src.max
                    );
                }
            }
        }
    }

    for (dname, dv) in &report.derived {
        assert!(
            dv.value.is_finite() && dv.stderr.is_finite() && dv.stderr >= 0.0,
            "invalid derived value `{dname}`: {dv:?}"
        );
    }

    assert!(
        report.n_data() <= n_points,
        "report.n_data() = {} exceeds n_points = {n_points}",
        report.n_data()
    );
    assert!(
        report.effective_dof.is_finite() && report.effective_dof >= 0.0,
        "invalid effective_dof = {:?}",
        report.effective_dof
    );
    assert!(
        report.rss.is_finite() && report.rss >= 0.0,
        "invalid rss = {:?}",
        report.rss
    );
    assert!(
        report.chisq.is_finite() && report.chisq >= -1e-12,
        "invalid chisq = {:?}",
        report.chisq
    );
    assert!(
        report.objective_cost().is_finite(),
        "non-finite objective_cost = {:?}",
        report.objective_cost()
    );
    assert!(
        !report.condition_number.is_nan() && report.condition_number >= 0.0,
        "invalid condition_number = {:?}",
        report.condition_number
    );
    if let Some(rc) = report.reduced_chisq {
        assert!(rc.is_finite() && rc >= -1e-12, "invalid reduced_chisq = {rc:?}");
    }
    if let Some(pv) = report.p_value {
        assert!(
            pv.is_finite() && (0.0..=1.0).contains(&pv),
            "invalid p_value = {pv:?}"
        );
    }
    assert!(report.r_squared.is_finite(), "non-finite r_squared");
    if let Some(ar2) = report.adj_r_squared {
        assert!(ar2.is_finite(), "non-finite adj_r_squared = {ar2:?}");
    }
    assert!(report.aic.is_finite(), "non-finite aic = {:?}", report.aic);
    assert!(report.bic.is_finite(), "non-finite bic = {:?}", report.bic);
    if let Some(aicc) = report.aicc {
        assert!(aicc.is_finite(), "non-finite aicc = {aicc:?}");
    }
    for &c in &report.cost_history {
        assert!(c.is_finite(), "non-finite cost_history entry = {c:?}");
    }
}

/// Assert structural and finiteness invariants on any `Ok(McmcChain)` returned by
/// [`rslmfit::EnsembleSampler`] or [`rslmfit::NutsSampler`].
pub fn assert_mcmc_chain_invariants(chain: &McmcChain) {
    let n_params = chain.param_names.len();
    assert!(!chain.samples.is_empty(), "McmcChain.samples must be non-empty");
    assert_eq!(
        chain.samples.len(),
        chain.log_prob.len(),
        "McmcChain samples/log_prob length mismatch"
    );
    assert!(
        chain.acceptance_fraction.is_finite()
            && (0.0..=1.0).contains(&chain.acceptance_fraction),
        "invalid McmcChain.acceptance_fraction: {:?}",
        chain.acceptance_fraction
    );
    for (row_idx, row) in chain.samples.iter().enumerate() {
        assert_eq!(
            row.len(),
            n_params,
            "McmcChain sample row {row_idx} length mismatch"
        );
        for (col_idx, &v) in row.iter().enumerate() {
            assert!(
                v.is_finite(),
                "non-finite McmcChain sample at ({row_idx}, {col_idx}): {v:?}"
            );
        }
    }
    for (idx, &lp) in chain.log_prob.iter().enumerate() {
        assert!(lp.is_finite(), "non-finite McmcChain.log_prob[{idx}]: {lp:?}");
    }
    assert_eq!(
        chain.summaries.len(),
        n_params,
        "McmcChain.summaries count mismatch"
    );
    for name in &chain.param_names {
        let s = chain
            .summaries
            .get(name)
            .unwrap_or_else(|| panic!("missing McmcParamSummary for `{name}`"));
        assert!(
            s.median.is_finite()
                && s.mean.is_finite()
                && s.std.is_finite()
                && s.std >= 0.0
                && s.q16.is_finite()
                && s.q84.is_finite()
                && s.q025.is_finite()
                && s.q975.is_finite()
                && s.ess.is_finite()
                && s.ess >= 0.0
                && !s.r_hat.is_nan(),
            "invalid McmcParamSummary for `{name}`: {s:?}"
        );
    }
}
