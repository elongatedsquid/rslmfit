//! Arbitrary-degree B-spline and penalized P-spline empirical baseline component ([`BSpline`]).
//!
//! All B-spline control weights are declared [`ParamLinearity::Linear`], so [`BSpline`]
//! composes directly with [`crate::VarPro`] for variable-projection separation of
//! nonparametric baselines from nonlinear signal peaks, and pairs cleanly with
//! [`crate::Prior::smoothness_l2`] (passing `spline.coeffs()`) for Eilers–Marx
//! penalized P-splines.

use nalgebra::DMatrix;

use crate::autodiff::Jet2;
use crate::component::{Component, ParamLinearity, ParamSpec};
use crate::error::{FitError, Result};
use crate::impl_model_ops;
use crate::models::polynomial::{coeff_name, ols_svd_solve};
use crate::params::{ParamId, Parameters};

/// Behavior of a [`BSpline`] outside its active knot domain `[knots[degree], knots[n_basis]]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BoundaryMode {
    /// Evaluate to `0.0` outside the active knot domain (classic compact B-spline support).
    #[default]
    Zero,
    /// Clamp out-of-range coordinates to the nearest domain endpoint (`x_min` or `x_max`),
    /// avoiding discontinuous cliff drops during ODR finite-differencing or convolution padding.
    Clamp,
}

/// Arbitrary-degree B-spline basis expansion
/// $f(x) = \sum_{k=0}^{K-1} c_k B_{k,d}(x)$ over a non-decreasing knot vector.
///
/// Use [`BSpline::uniform`] or [`BSpline::cubic_uniform`] for clamped uniform knots,
/// and combine with [`crate::Prior::smoothness_l2`] on [`BSpline::coeffs`] for
/// penalized P-splines (Eilers & Marx, *Stat. Sci.* 11(2), 89–121, 1996,
/// <https://doi.org/10.1214/ss/1038425655>).
#[derive(Debug, Clone)]
pub struct BSpline {
    prefix: String,
    knots: Vec<f64>,
    degree: usize,
    n_basis: usize,
    boundary_mode: BoundaryMode,
    specs: Vec<ParamSpec>,
}

impl BSpline {
    /// Construct a [`BSpline`] from an explicit non-decreasing `knots` vector and polynomial `degree`.
    ///
    /// Requires `knots.len() >= 2 * (degree + 1)`, all knots finite and non-decreasing,
    /// and a strictly positive active domain `knots[degree] < knots[n_basis]`, where
    /// `n_basis = knots.len() - degree - 1`.
    pub fn new(prefix: impl Into<String>, knots: Vec<f64>, degree: usize) -> Result<Self> {
        if knots.len() < 2 * (degree + 1) {
            return Err(FitError::InvalidConfig(
                "BSpline requires knots.len() >= 2 * (degree + 1)",
            ));
        }
        for &k in &knots {
            if !k.is_finite() {
                return Err(FitError::NonFiniteInput("BSpline knot"));
            }
        }
        for w in knots.windows(2) {
            if w[1] < w[0] {
                return Err(FitError::InvalidConfig(
                    "BSpline knots must be non-decreasing",
                ));
            }
        }
        // Reject knot multiplicity > degree + 1 (produces degenerate zero-width basis functions)
        let mut run = 1_usize;
        for w in knots.windows(2) {
            if w[1] == w[0] {
                run += 1;
                if run > degree + 1 {
                    return Err(FitError::InvalidConfig(
                        "BSpline knot multiplicity must not exceed degree + 1",
                    ));
                }
            } else {
                run = 1;
            }
        }
        let n_basis = knots.len() - degree - 1;
        if knots[degree] >= knots[n_basis] {
            return Err(FitError::InvalidConfig(
                "BSpline active domain [knots[degree], knots[n_basis]] must have positive width",
            ));
        }
        let specs = (0..n_basis)
            .map(|k| ParamSpec::new(coeff_name(k), 0.0, ParamLinearity::Linear))
            .collect();
        Ok(Self {
            prefix: prefix.into(),
            knots,
            degree,
            n_basis,
            boundary_mode: BoundaryMode::Zero,
            specs,
        })
    }

    /// Configure out-of-domain evaluation behavior ([`BoundaryMode::Zero`] or [`BoundaryMode::Clamp`]).
    #[must_use]
    pub const fn with_boundary_mode(mut self, mode: BoundaryMode) -> Self {
        self.boundary_mode = mode;
        self
    }

    /// Configured out-of-domain [`BoundaryMode`].
    #[inline]
    pub const fn boundary_mode(&self) -> BoundaryMode {
        self.boundary_mode
    }

    /// Construct a clamped (open) uniform [`BSpline`] on `[x_min, x_max]` with `n_basis`
    /// basis functions of polynomial `degree` (`n_basis >= degree + 1`).
    pub fn uniform(
        prefix: impl Into<String>,
        x_min: f64,
        x_max: f64,
        n_basis: usize,
        degree: usize,
    ) -> Result<Self> {
        if !x_min.is_finite() || !x_max.is_finite() || x_min >= x_max {
            return Err(FitError::InvalidConfig(
                "BSpline::uniform requires finite x_min < x_max",
            ));
        }
        if n_basis < degree + 1 {
            return Err(FitError::InvalidConfig(
                "BSpline::uniform requires n_basis >= degree + 1",
            ));
        }
        let n_internal = n_basis - degree - 1;
        let n_knots = n_basis + degree + 1;
        let mut knots = Vec::with_capacity(n_knots);
        for _ in 0..=degree {
            knots.push(x_min);
        }
        let span = x_max - x_min;
        let denom = (n_internal + 1) as f64;
        for i in 1..=n_internal {
            knots.push(((i as f64) / denom) * span + x_min);
        }
        for _ in 0..=degree {
            knots.push(x_max);
        }
        Self::new(prefix, knots, degree)
    }

    /// Shorthand for a clamped uniform cubic (`degree = 3`) B-spline on `[x_min, x_max]`
    /// with `n_basis >= 4` basis functions.
    pub fn cubic_uniform(
        prefix: impl Into<String>,
        x_min: f64,
        x_max: f64,
        n_basis: usize,
    ) -> Result<Self> {
        Self::uniform(prefix, x_min, x_max, n_basis, 3)
    }

    /// Number of B-spline basis functions (control weights).
    #[inline]
    pub const fn n_basis(&self) -> usize {
        self.n_basis
    }

    /// Polynomial degree $d$ of the B-spline.
    #[inline]
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// Borrow the full knot vector of length `n_basis + degree + 1`.
    #[inline]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Fallibly return the parameter handle for the $k$-th B-spline control weight (`c{k}`),
    /// or `None` if `k >= self.n_basis()`.
    pub fn try_coeff(&self, k: usize) -> Option<ParamId> {
        (k < self.n_basis).then(|| self.param_id(coeff_name(k)))
    }

    /// Parameter handle for the $k$-th B-spline control weight (`c{k}`).
    ///
    /// # Panics
    /// Panics if `k >= self.n_basis()`. Use [`BSpline::try_coeff`] for fallible access.
    pub fn coeff(&self, k: usize) -> ParamId {
        self.try_coeff(k).unwrap_or_else(|| {
            panic!(
                "BSpline::coeff({k}) out of bounds for n_basis {}",
                self.n_basis
            )
        })
    }

    /// Ordered parameter handles for all control weights `c0..c_{K-1}`.
    ///
    /// Pass directly to [`crate::Prior::smoothness_l2`] to form a penalized P-spline.
    pub fn coeffs(&self) -> Vec<ParamId> {
        (0..self.n_basis).map(|k| self.coeff(k)).collect()
    }

    /// Initialize this B-spline's control weights to a peak-stripped continuum baseline
    /// estimated via [`crate::baseline::arpls`] (Baek et al. 2015) with roughness penalty
    /// `lambda > 0`, returning the estimated baseline vector at `x`.
    ///
    /// Unlike [`Component::guess`], which projects raw `y` (including peaks) onto the spline,
    /// `guess_baseline` strips positive peaks first so joint peak-plus-continuum fits start
    /// on the underlying background.
    pub fn guess_baseline(
        &self,
        x: &[f64],
        y: &[f64],
        params: &mut Parameters,
        lambda: f64,
    ) -> Result<Vec<f64>> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        let bg = crate::baseline::arpls(y, lambda, 50, 1e-6)?;
        self.guess(x, &bg, params);
        Ok(bg)
    }

    /// Find the active knot span index `span` and effective coordinate `x_eff` such that
    /// `knots[span] <= x_eff <= knots[span + 1]`. Returns `None` outside support when
    /// `boundary_mode == BoundaryMode::Zero`.
    #[inline]
    fn find_span(&self, x: f64) -> Option<(usize, f64)> {
        if !x.is_finite() {
            return None;
        }
        let d = self.degree;
        let n = self.n_basis;
        let t_lo = self.knots[d];
        let t_hi = self.knots[n];
        let x_eff = match self.boundary_mode {
            BoundaryMode::Zero => {
                if x < t_lo || x > t_hi {
                    return None;
                }
                x
            }
            BoundaryMode::Clamp => x.clamp(t_lo, t_hi),
        };
        if x_eff == t_hi {
            let mut s = n - 1;
            while s > d && self.knots[s] == t_hi {
                s -= 1;
            }
            return Some((s, x_eff));
        }
        // Binary search in [d, n - 1].
        let mut lo = d;
        let mut hi = n;
        let mut mid = (lo + hi) / 2;
        while x_eff < self.knots[mid] || x_eff >= self.knots[mid + 1] {
            if x_eff < self.knots[mid] {
                hi = mid;
            } else {
                lo = mid;
            }
            mid = (lo + hi) / 2;
        }
        Some((mid, x_eff))
    }

    /// Evaluate the `degree + 1` non-zero B-spline basis functions at `x` for active `span`
    /// using the allocation-free Cox–de Boor algorithm (Algorithm A2.2 of Piegl & Tiller).
    ///
    /// Writes `degree + 1` basis values into `basis[..=degree]` corresponding to
    /// control weights `span - degree ..= span`.
    #[inline]
    fn eval_nonzero_basis(&self, x: f64, span: usize, basis: &mut [f64], left: &mut [f64], right: &mut [f64]) {
        let d = self.degree;
        basis[0] = 1.0;
        for j in 1..=d {
            left[j] = x - self.knots[span + 1 - j];
            right[j] = self.knots[span + j] - x;
            let mut saved = 0.0_f64;
            for r in 0..j {
                let denom = right[r + 1] + left[j - r];
                let temp = if denom > 0.0 { basis[r] / denom } else { 0.0 };
                basis[r] = right[r + 1] * temp + saved;
                saved = left[j - r] * temp;
            }
            basis[j] = saved;
        }
    }

    /// Evaluate the `degree + 1` non-zero B-spline basis functions AND (when `d > 0`) their
    /// first derivatives with respect to `x` at `x` for active `span` (Piegl & Tiller A2.2 + eq. 2.9).
    #[inline]
    fn eval_nonzero_basis_and_deriv(
        &self,
        x: f64,
        span: usize,
        p: &[f64],
        basis: &mut [f64],
        left: &mut [f64],
        right: &mut [f64],
    ) -> (f64, f64) {
        let d = self.degree;
        let start = span - d;
        if d == 0 {
            return (p[span], 0.0);
        }
        basis[0] = 1.0;
        for j in 1..d {
            left[j] = x - self.knots[span + 1 - j];
            right[j] = self.knots[span + j] - x;
            let mut saved = 0.0_f64;
            for r in 0..j {
                let denom = right[r + 1] + left[j - r];
                let temp = if denom > 0.0 { basis[r] / denom } else { 0.0 };
                basis[r] = right[r + 1] * temp + saved;
                saved = left[j - r] * temp;
            }
            basis[j] = saved;
        }
        // Final step j = d: basis[0..d] currently holds N_{span-d+1..=span, d-1}(x)!
        left[d] = x - self.knots[span + 1 - d];
        right[d] = self.knots[span + d] - x;
        let mut saved = 0.0_f64;
        let mut deriv = 0.0_f64;
        for r in 0..d {
            let denom = right[r + 1] + left[d - r];
            let temp = if denom > 0.0 { basis[r] / denom } else { 0.0 };
            deriv += (p[start + r + 1] - p[start + r]) * temp;
            basis[r] = right[r + 1] * temp + saved;
            saved = left[d - r] * temp;
        }
        basis[d] = saved;
        deriv *= d as f64;
        let mut val = 0.0_f64;
        for (r, &br) in basis.iter().enumerate().take(d + 1) {
            val += p[start + r] * br;
        }
        (val, deriv)
    }

    /// Evaluate all `n_basis` B-spline basis functions at `x` into `out` (`out.len() == n_basis`).
    pub fn eval_basis(&self, x: f64, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.n_basis);
        out.fill(0.0);
        let Some((span, x_eff)) = self.find_span(x) else {
            return;
        };
        let d = self.degree;
        if d < 16 {
            let mut basis = [0.0_f64; 16];
            let mut left = [0.0_f64; 16];
            let mut right = [0.0_f64; 16];
            self.eval_nonzero_basis(x_eff, span, &mut basis, &mut left, &mut right);
            let start = span - d;
            out[start..=span].copy_from_slice(&basis[..=d]);
        } else {
            let mut basis = vec![0.0_f64; d + 1];
            let mut left = vec![0.0_f64; d + 1];
            let mut right = vec![0.0_f64; d + 1];
            self.eval_nonzero_basis(x_eff, span, &mut basis, &mut left, &mut right);
            let start = span - d;
            out[start..=span].copy_from_slice(&basis[..=d]);
        }
    }
}

impl Component<f64> for BSpline {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "BSpline"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn guess(&self, x: &[f64], y: &[f64], params: &mut Parameters) {
        if x.is_empty() || x.len() != y.len() {
            return;
        }
        let m = x.len();
        let k = self.n_basis;
        let mut design = DMatrix::<f64>::zeros(m, k);
        let mut row = vec![0.0_f64; k];
        for (i, &xi) in x.iter().enumerate() {
            self.eval_basis(xi, &mut row);
            for j in 0..k {
                design[(i, j)] = row[j];
            }
        }
        if let Some(coeffs) = ols_svd_solve(design, y) {
            for j in 0..k {
                drop(params.set(self.coeff(j), coeffs[j]));
            }
        }
    }

    fn eval_into(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let d = self.degree;
        if d < 16 {
            let mut basis = [0.0_f64; 16];
            let mut left = [0.0_f64; 16];
            let mut right = [0.0_f64; 16];
            for (i, &xi) in x.iter().enumerate() {
                if let Some((span, x_eff)) = self.find_span(xi) {
                    self.eval_nonzero_basis(x_eff, span, &mut basis, &mut left, &mut right);
                    let start = span - d;
                    let mut sum = 0.0_f64;
                    for r in 0..=d {
                        sum += p[start + r] * basis[r];
                    }
                    out[i] = sum;
                } else {
                    out[i] = 0.0;
                }
            }
        } else {
            let mut basis = vec![0.0_f64; d + 1];
            let mut left = vec![0.0_f64; d + 1];
            let mut right = vec![0.0_f64; d + 1];
            for (i, &xi) in x.iter().enumerate() {
                if let Some((span, x_eff)) = self.find_span(xi) {
                    self.eval_nonzero_basis(x_eff, span, &mut basis, &mut left, &mut right);
                    let start = span - d;
                    let mut sum = 0.0_f64;
                    for r in 0..=d {
                        sum += p[start + r] * basis[r];
                    }
                    out[i] = sum;
                } else {
                    out[i] = 0.0;
                }
            }
        }
    }

    fn eval_and_jacobian_into(
        &self,
        x: &[f64],
        p: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = x.len();
        let d = self.degree;
        jac_col_major[..m * self.n_basis].fill(0.0);
        if d < 16 {
            let mut basis = [0.0_f64; 16];
            let mut left = [0.0_f64; 16];
            let mut right = [0.0_f64; 16];
            for (i, &xi) in x.iter().enumerate() {
                if let Some((span, x_eff)) = self.find_span(xi) {
                    self.eval_nonzero_basis(x_eff, span, &mut basis, &mut left, &mut right);
                    let start = span - d;
                    let mut sum = 0.0_f64;
                    for (r, &br) in basis.iter().enumerate().take(d + 1) {
                        let col = start + r;
                        jac_col_major[col * m + i] = br;
                        sum += p[col] * br;
                    }
                    out[i] = sum;
                } else {
                    out[i] = 0.0;
                }
            }
        } else {
            let mut basis = vec![0.0_f64; d + 1];
            let mut left = vec![0.0_f64; d + 1];
            let mut right = vec![0.0_f64; d + 1];
            for (i, &xi) in x.iter().enumerate() {
                if let Some((span, x_eff)) = self.find_span(xi) {
                    self.eval_nonzero_basis(x_eff, span, &mut basis, &mut left, &mut right);
                    let start = span - d;
                    let mut sum = 0.0_f64;
                    for (r, &br) in basis.iter().enumerate().take(d + 1) {
                        let col = start + r;
                        jac_col_major[col * m + i] = br;
                        sum += p[col] * br;
                    }
                    out[i] = sum;
                } else {
                    out[i] = 0.0;
                }
            }
        }
        true
    }

    fn eval_jet2_into(&self, x: &[f64], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let d = self.degree;
        if d < 16 {
            let mut basis = [0.0_f64; 16];
            let mut left = [0.0_f64; 16];
            let mut right = [0.0_f64; 16];
            for (i, &xi) in x.iter().enumerate() {
                if let Some((span, x_eff)) = self.find_span(xi) {
                    self.eval_nonzero_basis(x_eff, span, &mut basis, &mut left, &mut right);
                    let start = span - d;
                    let mut v = 0.0_f64;
                    let mut d1 = 0.0_f64;
                    let mut d2 = 0.0_f64;
                    for (r, &br) in basis.iter().enumerate().take(d + 1) {
                        let jet = local_jets[start + r];
                        v += jet.val * br;
                        d1 += jet.d1 * br;
                        d2 += jet.d2 * br;
                    }
                    out[i] = Jet2::new(v, d1, d2);
                } else {
                    out[i] = Jet2::constant(0.0);
                }
            }
        } else {
            let mut basis = vec![0.0_f64; d + 1];
            let mut left = vec![0.0_f64; d + 1];
            let mut right = vec![0.0_f64; d + 1];
            for (i, &xi) in x.iter().enumerate() {
                if let Some((span, x_eff)) = self.find_span(xi) {
                    self.eval_nonzero_basis(x_eff, span, &mut basis, &mut left, &mut right);
                    let start = span - d;
                    let mut v = 0.0_f64;
                    let mut d1 = 0.0_f64;
                    let mut d2 = 0.0_f64;
                    for (r, &br) in basis.iter().enumerate().take(d + 1) {
                        let jet = local_jets[start + r];
                        v += jet.val * br;
                        d1 += jet.d1 * br;
                        d2 += jet.d2 * br;
                    }
                    out[i] = Jet2::new(v, d1, d2);
                } else {
                    out[i] = Jet2::constant(0.0);
                }
            }
        }
        true
    }

    fn eval_x_deriv_into(
        &self,
        x: &[f64],
        p: &[f64],
        out_val: &mut [f64],
        out_df_dx: &mut [f64],
    ) -> bool {
        let d = self.degree;
        let t_lo = self.knots[d];
        let t_hi = self.knots[self.n_basis];
        if d < 16 {
            let mut basis = [0.0_f64; 16];
            let mut left = [0.0_f64; 16];
            let mut right = [0.0_f64; 16];
            for (i, &xi) in x.iter().enumerate() {
                if let Some((span, x_eff)) = self.find_span(xi) {
                    let (v, dv) = self.eval_nonzero_basis_and_deriv(
                        x_eff,
                        span,
                        p,
                        &mut basis,
                        &mut left,
                        &mut right,
                    );
                    out_val[i] = v;
                    // Under BoundaryMode::Clamp, S(x) is constant strictly outside [t_lo, t_hi],
                    // while on [t_lo, t_hi] (including the knot endpoints themselves!) dv is exact.
                    out_df_dx[i] = if self.boundary_mode == BoundaryMode::Clamp
                        && (xi < t_lo || xi > t_hi)
                    {
                        0.0
                    } else {
                        dv
                    };
                } else {
                    out_val[i] = 0.0;
                    out_df_dx[i] = 0.0;
                }
            }
        } else {
            let mut basis = vec![0.0_f64; d + 1];
            let mut left = vec![0.0_f64; d + 1];
            let mut right = vec![0.0_f64; d + 1];
            for (i, &xi) in x.iter().enumerate() {
                if let Some((span, x_eff)) = self.find_span(xi) {
                    let (v, dv) = self.eval_nonzero_basis_and_deriv(
                        x_eff,
                        span,
                        p,
                        &mut basis,
                        &mut left,
                        &mut right,
                    );
                    out_val[i] = v;
                    out_df_dx[i] = if self.boundary_mode == BoundaryMode::Clamp
                        && (xi < t_lo || xi > t_hi)
                    {
                        0.0
                    } else {
                        dv
                    };
                } else {
                    out_val[i] = 0.0;
                    out_df_dx[i] = 0.0;
                }
            }
        }
        true
    }
}

impl_model_ops!(BSpline);

fn coeff_2d_name(ix: usize, iy: usize) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize), &'static str>>> = OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&s) = guard.get(&(ix, iy)) {
        return s;
    }
    let leaked: &'static str = Box::leak(format!("c{iy}_{ix}").into_boxed_str());
    guard.insert((ix, iy), leaked);
    leaked
}

/// Two-dimensional arbitrary-degree tensor-product B-spline surface and anisotropic
/// penalized P-spline component
/// $S(x, y) = \sum_{j=0}^{K_y - 1} \sum_{i=0}^{K_x - 1} c_{j,i} B_{i, d_x}(x) B_{j, d_y}(y)$.
///
/// All $K_x \times K_y$ control weights are declared [`ParamLinearity::Linear`], enabling
/// exact variable-projection elimination via [`crate::VarPro`], sparse normal-equation
/// assembly via [`crate::SparseLm`], and automatic anisotropic $(\hat{\lambda}_x, \hat{\lambda}_y)$
/// REML / GCV / AICc selection via [`TensorBSpline2D::smoothness_priors`] +
/// [`crate::FitBuilder::fit_auto_smooth`].
///
/// # References
/// - Eilers, P. H. C., & Marx, B. D. (2003), *"Multivariate calibration with temperature
///   interaction using two-dimensional penalized signal regression"*, *Chemometrics Intell.
///   Lab. Syst.* 66(2), 159–174 (<https://doi.org/10.1016/S0169-7439(03)00029-7>).
/// - Wood, S. N. (2006), *"Low-rank scale-invariant tensor product smooths for generalized
///   additive mixed models"*, *Biometrics* 62(4), 1025–1036
///   (<https://doi.org/10.1111/j.1541-0420.2006.00574.x>).
#[derive(Debug, Clone)]
pub struct TensorBSpline2D {
    prefix: String,
    axis_x: BSpline,
    axis_y: BSpline,
    specs: Vec<ParamSpec>,
}

impl TensorBSpline2D {
    /// Construct a 2D tensor-product B-spline from explicit knot vectors and degrees along $x$ and $y$.
    pub fn new(
        prefix: impl Into<String>,
        knots_x: Vec<f64>,
        degree_x: usize,
        knots_y: Vec<f64>,
        degree_y: usize,
    ) -> Result<Self> {
        let prefix = prefix.into();
        let axis_x = BSpline::new("", knots_x, degree_x)?;
        let axis_y = BSpline::new("", knots_y, degree_y)?;
        let nx = axis_x.n_basis;
        let ny = axis_y.n_basis;
        let mut specs = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                specs.push(ParamSpec::new(
                    coeff_2d_name(ix, iy),
                    0.0,
                    ParamLinearity::Linear,
                ));
            }
        }
        Ok(Self {
            prefix,
            axis_x,
            axis_y,
            specs,
        })
    }

    /// Construct a clamped uniform 2D tensor-product B-spline over `[x_min, x_max] x [y_min, y_max]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "2D uniform tensor B-spline naturally takes prefix, x bounds/count/degree, and y bounds/count/degree"
    )]
    pub fn uniform(
        prefix: impl Into<String>,
        x_min: f64,
        x_max: f64,
        nx: usize,
        degree_x: usize,
        y_min: f64,
        y_max: f64,
        ny: usize,
        degree_y: usize,
    ) -> Result<Self> {
        let prefix = prefix.into();
        let axis_x = BSpline::uniform("", x_min, x_max, nx, degree_x)?;
        let axis_y = BSpline::uniform("", y_min, y_max, ny, degree_y)?;
        let mut specs = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                specs.push(ParamSpec::new(
                    coeff_2d_name(ix, iy),
                    0.0,
                    ParamLinearity::Linear,
                ));
            }
        }
        Ok(Self {
            prefix,
            axis_x,
            axis_y,
            specs,
        })
    }

    /// Shorthand for a clamped bicubic (`degree_x = 3, degree_y = 3`) uniform 2D tensor B-spline.
    pub fn cubic_uniform(
        prefix: impl Into<String>,
        x_min: f64,
        x_max: f64,
        nx: usize,
        y_min: f64,
        y_max: f64,
        ny: usize,
    ) -> Result<Self> {
        Self::uniform(prefix, x_min, x_max, nx, 3, y_min, y_max, ny, 3)
    }

    /// Configure out-of-domain evaluation behavior ([`BoundaryMode::Zero`] or [`BoundaryMode::Clamp`])
    /// along both axes.
    #[must_use]
    pub fn with_boundary_mode(mut self, mode: BoundaryMode) -> Self {
        self.axis_x = self.axis_x.with_boundary_mode(mode);
        self.axis_y = self.axis_y.with_boundary_mode(mode);
        self
    }

    /// Number of basis functions along $x$.
    #[inline]
    pub const fn nx(&self) -> usize {
        self.axis_x.n_basis
    }

    /// Number of basis functions along $y$.
    #[inline]
    pub const fn ny(&self) -> usize {
        self.axis_y.n_basis
    }

    /// Total number of 2D tensor control weights (`nx * ny`).
    #[inline]
    pub const fn n_basis(&self) -> usize {
        self.axis_x.n_basis * self.axis_y.n_basis
    }

    /// Polynomial degree along $x$.
    #[inline]
    pub const fn degree_x(&self) -> usize {
        self.axis_x.degree
    }

    /// Polynomial degree along $y$.
    #[inline]
    pub const fn degree_y(&self) -> usize {
        self.axis_y.degree
    }

    /// Fallibly return the parameter handle for control weight `(ix, iy)`.
    pub fn try_coeff(&self, ix: usize, iy: usize) -> Option<ParamId> {
        (ix < self.nx() && iy < self.ny()).then(|| self.param_id(coeff_2d_name(ix, iy)))
    }

    /// Parameter handle for control weight `(ix, iy)` (`0 <= ix < nx`, `0 <= iy < ny`).
    ///
    /// # Panics
    /// Panics if `ix >= nx` or `iy >= ny`.
    pub fn coeff(&self, ix: usize, iy: usize) -> ParamId {
        self.try_coeff(ix, iy).unwrap_or_else(|| {
            panic!(
                "TensorBSpline2D::coeff({ix}, {iy}) out of bounds for {}x{}",
                self.nx(),
                self.ny()
            )
        })
    }

    /// Ordered row-major (`iy * nx + ix`) parameter handles for all `nx * ny` control weights.
    pub fn coeffs_row_major(&self) -> Vec<ParamId> {
        let mut out = Vec::with_capacity(self.n_basis());
        for iy in 0..self.ny() {
            for ix in 0..self.nx() {
                out.push(self.coeff(ix, iy));
            }
        }
        out
    }

    /// Construct anisotropic $x$- and $y$-axis [`crate::Prior::SmoothnessGrid2D`] penalties
    /// (Eilers & Marx 2003; Wood 2006) compatible with [`crate::FitBuilder::priors`] and
    /// [`crate::FitBuilder::fit_auto_smooth`].
    pub fn smoothness_priors(
        &self,
        order: usize,
        lambda_x: f64,
        lambda_y: f64,
    ) -> [crate::Prior; 2] {
        let coeffs = self.coeffs_row_major();
        let nx = self.nx();
        let ny = self.ny();
        [
            crate::Prior::smoothness_grid_2d(
                coeffs.clone(),
                nx,
                ny,
                crate::prior::GridAxis::X,
                order,
                lambda_x,
            ),
            crate::Prior::smoothness_grid_2d(
                coeffs,
                nx,
                ny,
                crate::prior::GridAxis::Y,
                order,
                lambda_y,
            ),
        ]
    }
}

impl Component<[f64; 2]> for TensorBSpline2D {
    fn prefix(&self) -> &str {
        &self.prefix
    }

    fn kind_name(&self) -> &'static str {
        "TensorBSpline2D"
    }

    fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn guess(&self, xy: &[[f64; 2]], z: &[f64], params: &mut Parameters) {
        if xy.is_empty() || xy.len() != z.len() {
            return;
        }
        let m = xy.len();
        let nx = self.nx();
        let ny = self.ny();
        let k = nx * ny;
        let mut design = DMatrix::<f64>::zeros(m, k);
        let mut bx = vec![0.0_f64; nx];
        let mut by = vec![0.0_f64; ny];
        for (i, &[xi, yi]) in xy.iter().enumerate() {
            self.axis_x.eval_basis(xi, &mut bx);
            self.axis_y.eval_basis(yi, &mut by);
            for (iy, &vy) in by.iter().enumerate() {
                if vy == 0.0 {
                    continue;
                }
                let row_off = iy * nx;
                for (ix, &vx) in bx.iter().enumerate() {
                    if vx != 0.0 {
                        design[(i, row_off + ix)] = vx * vy;
                    }
                }
            }
        }
        if let Some(coeffs) = ols_svd_solve(design, z) {
            for iy in 0..ny {
                for ix in 0..nx {
                    drop(params.set(self.coeff(ix, iy), coeffs[iy * nx + ix]));
                }
            }
        }
    }

    fn eval_into(&self, xy: &[[f64; 2]], p: &[f64], out: &mut [f64]) {
        let dx = self.axis_x.degree;
        let dy = self.axis_y.degree;
        let nx = self.nx();
        let mut bx_stack = [0.0_f64; 16];
        let mut lx_stack = [0.0_f64; 16];
        let mut rx_stack = [0.0_f64; 16];
        let mut by_stack = [0.0_f64; 16];
        let mut ly_stack = [0.0_f64; 16];
        let mut ry_stack = [0.0_f64; 16];
        let mut bx_heap = Vec::new();
        let mut lx_heap = Vec::new();
        let mut rx_heap = Vec::new();
        let mut by_heap = Vec::new();
        let mut ly_heap = Vec::new();
        let mut ry_heap = Vec::new();

        let (bx, lx, rx): (&mut [f64], &mut [f64], &mut [f64]) = if dx < 16 {
            (&mut bx_stack[..=dx], &mut lx_stack[..=dx], &mut rx_stack[..=dx])
        } else {
            bx_heap.resize(dx + 1, 0.0);
            lx_heap.resize(dx + 1, 0.0);
            rx_heap.resize(dx + 1, 0.0);
            (&mut bx_heap, &mut lx_heap, &mut rx_heap)
        };
        let (by, ly, ry): (&mut [f64], &mut [f64], &mut [f64]) = if dy < 16 {
            (&mut by_stack[..=dy], &mut ly_stack[..=dy], &mut ry_stack[..=dy])
        } else {
            by_heap.resize(dy + 1, 0.0);
            ly_heap.resize(dy + 1, 0.0);
            ry_heap.resize(dy + 1, 0.0);
            (&mut by_heap, &mut ly_heap, &mut ry_heap)
        };

        for (i, &[xi, yi]) in xy.iter().enumerate() {
            let (Some((sx, xe)), Some((sy, ye))) =
                (self.axis_x.find_span(xi), self.axis_y.find_span(yi))
            else {
                out[i] = 0.0;
                continue;
            };
            self.axis_x.eval_nonzero_basis(xe, sx, bx, lx, rx);
            self.axis_y.eval_nonzero_basis(ye, sy, by, ly, ry);
            let x0 = sx - dx;
            let y0 = sy - dy;
            let mut sum = 0.0_f64;
            for (ry_i, &b_y) in by.iter().enumerate() {
                let row_off = (y0 + ry_i) * nx + x0;
                let mut row_sum = 0.0_f64;
                for (rx_i, &b_x) in bx.iter().enumerate() {
                    row_sum += p[row_off + rx_i] * b_x;
                }
                sum += b_y * row_sum;
            }
            out[i] = sum;
        }
    }

    fn eval_and_jacobian_into(
        &self,
        xy: &[[f64; 2]],
        p: &[f64],
        out: &mut [f64],
        jac_col_major: &mut [f64],
    ) -> bool {
        let m = xy.len();
        let dx = self.axis_x.degree;
        let dy = self.axis_y.degree;
        let nx = self.nx();
        let n_tot = self.n_basis();
        jac_col_major[..m * n_tot].fill(0.0);

        let mut bx_stack = [0.0_f64; 16];
        let mut lx_stack = [0.0_f64; 16];
        let mut rx_stack = [0.0_f64; 16];
        let mut by_stack = [0.0_f64; 16];
        let mut ly_stack = [0.0_f64; 16];
        let mut ry_stack = [0.0_f64; 16];
        let mut bx_heap = Vec::new();
        let mut lx_heap = Vec::new();
        let mut rx_heap = Vec::new();
        let mut by_heap = Vec::new();
        let mut ly_heap = Vec::new();
        let mut ry_heap = Vec::new();

        let (bx, lx, rx): (&mut [f64], &mut [f64], &mut [f64]) = if dx < 16 {
            (&mut bx_stack[..=dx], &mut lx_stack[..=dx], &mut rx_stack[..=dx])
        } else {
            bx_heap.resize(dx + 1, 0.0);
            lx_heap.resize(dx + 1, 0.0);
            rx_heap.resize(dx + 1, 0.0);
            (&mut bx_heap, &mut lx_heap, &mut rx_heap)
        };
        let (by, ly, ry): (&mut [f64], &mut [f64], &mut [f64]) = if dy < 16 {
            (&mut by_stack[..=dy], &mut ly_stack[..=dy], &mut ry_stack[..=dy])
        } else {
            by_heap.resize(dy + 1, 0.0);
            ly_heap.resize(dy + 1, 0.0);
            ry_heap.resize(dy + 1, 0.0);
            (&mut by_heap, &mut ly_heap, &mut ry_heap)
        };

        for (i, &[xi, yi]) in xy.iter().enumerate() {
            let (Some((sx, xe)), Some((sy, ye))) =
                (self.axis_x.find_span(xi), self.axis_y.find_span(yi))
            else {
                out[i] = 0.0;
                continue;
            };
            self.axis_x.eval_nonzero_basis(xe, sx, bx, lx, rx);
            self.axis_y.eval_nonzero_basis(ye, sy, by, ly, ry);
            let x0 = sx - dx;
            let y0 = sy - dy;
            let mut sum = 0.0_f64;
            for (ry_i, &b_y) in by.iter().enumerate() {
                let row_off = (y0 + ry_i) * nx + x0;
                for (rx_i, &b_x) in bx.iter().enumerate() {
                    let col = row_off + rx_i;
                    let w = b_x * b_y;
                    jac_col_major[col * m + i] = w;
                    sum += p[col] * w;
                }
            }
            out[i] = sum;
        }
        true
    }

    fn eval_jet2_into(&self, xy: &[[f64; 2]], local_jets: &[Jet2], out: &mut [Jet2]) -> bool {
        let dx = self.axis_x.degree;
        let dy = self.axis_y.degree;
        let nx = self.nx();
        let mut bx_stack = [0.0_f64; 16];
        let mut lx_stack = [0.0_f64; 16];
        let mut rx_stack = [0.0_f64; 16];
        let mut by_stack = [0.0_f64; 16];
        let mut ly_stack = [0.0_f64; 16];
        let mut ry_stack = [0.0_f64; 16];
        let mut bx_heap = Vec::new();
        let mut lx_heap = Vec::new();
        let mut rx_heap = Vec::new();
        let mut by_heap = Vec::new();
        let mut ly_heap = Vec::new();
        let mut ry_heap = Vec::new();

        let (bx, lx, rx): (&mut [f64], &mut [f64], &mut [f64]) = if dx < 16 {
            (&mut bx_stack[..=dx], &mut lx_stack[..=dx], &mut rx_stack[..=dx])
        } else {
            bx_heap.resize(dx + 1, 0.0);
            lx_heap.resize(dx + 1, 0.0);
            rx_heap.resize(dx + 1, 0.0);
            (&mut bx_heap, &mut lx_heap, &mut rx_heap)
        };
        let (by, ly, ry): (&mut [f64], &mut [f64], &mut [f64]) = if dy < 16 {
            (&mut by_stack[..=dy], &mut ly_stack[..=dy], &mut ry_stack[..=dy])
        } else {
            by_heap.resize(dy + 1, 0.0);
            ly_heap.resize(dy + 1, 0.0);
            ry_heap.resize(dy + 1, 0.0);
            (&mut by_heap, &mut ly_heap, &mut ry_heap)
        };

        for (i, &[xi, yi]) in xy.iter().enumerate() {
            let (Some((sx, xe)), Some((sy, ye))) =
                (self.axis_x.find_span(xi), self.axis_y.find_span(yi))
            else {
                out[i] = Jet2::constant(0.0);
                continue;
            };
            self.axis_x.eval_nonzero_basis(xe, sx, bx, lx, rx);
            self.axis_y.eval_nonzero_basis(ye, sy, by, ly, ry);
            let x0 = sx - dx;
            let y0 = sy - dy;
            let mut v = 0.0_f64;
            let mut d1 = 0.0_f64;
            let mut d2 = 0.0_f64;
            for (ry_i, &b_y) in by.iter().enumerate() {
                let row_off = (y0 + ry_i) * nx + x0;
                for (rx_i, &b_x) in bx.iter().enumerate() {
                    let w = b_x * b_y;
                    let jet = local_jets[row_off + rx_i];
                    v += jet.val * w;
                    d1 += jet.d1 * w;
                    d2 += jet.d2 * w;
                }
            }
            out[i] = Jet2::new(v, d1, d2);
        }
        true
    }
}

impl_model_ops!(TensorBSpline2D, [f64; 2]);
