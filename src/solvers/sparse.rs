//! Matrix-free / sparse Preconditioned Conjugate Gradient Levenberg-Marquardt
//! solver (`SparseLm`) and CSR [`SparseJacobian`] representation.
//!
//! Solves the damped normal equations $(J_w^T J_w + \lambda D^2)\Delta\phi = J_w^T r_w$
//! via Jacobi-preconditioned Conjugate Gradient using $O(\text{nnz}(J))$ sparse
//! matrix-vector products without ever forming the dense $p \times p$ normal matrix
//! $J_w^T J_w$, scaling cleanly to high-dimensional sparse problems ($p \gtrsim 200$).

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::prior::{append_quadratic_prior_rows, count_effective_prior_terms};
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{
    POISSON_MODEL_FLOOR, PrecomputedGram, assemble_problem_weighted_system, build_report,
    build_report_with_gram, cash_deviance_masked, eval_problem_cost, eval_scalar_cost,
    is_step_converged, prior_row_count, priors_are_quadratic,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Compressed Sparse Row (CSR) Jacobian representation for fast $J v$ and $J^T u$ products.
#[derive(Debug, Clone)]
pub struct SparseJacobian {
    /// Number of rows $m$.
    pub nrows: usize,
    /// Number of columns $p$.
    pub ncols: usize,
    /// Row pointer offsets of length `nrows + 1`.
    pub row_ptr: Vec<usize>,
    /// Column indices of non-zero entries.
    pub col_idx: Vec<usize>,
    /// Non-zero Jacobian values.
    pub values: Vec<f64>,
}

impl SparseJacobian {
    /// Compress a dense `(nrows x ncols)` matrix into CSR format, dropping exact zeros
    /// (entries with `|v| <= drop_tol`).
    pub fn from_dense(mat: &DMatrix<f64>, drop_tol: f64) -> Self {
        let nrows = mat.nrows();
        let ncols = mat.ncols();
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for i in 0..nrows {
            for j in 0..ncols {
                let v = mat[(i, j)];
                if v.abs() > drop_tol {
                    col_idx.push(j);
                    values.push(v);
                }
            }
            row_ptr.push(col_idx.len());
        }
        Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Number of stored non-zero entries.
    #[inline]
    pub const fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Compute $y = J x$ in $O(\text{nnz})$.
    pub fn matvec(&self, x: &[f64], y_out: &mut [f64]) {
        for (yi, win) in y_out
            .iter_mut()
            .zip(self.row_ptr.windows(2))
            .take(self.nrows)
        {
            let (start, end) = (win[0], win[1]);
            let vals = &self.values[start..end];
            let cols = &self.col_idx[start..end];
            let (v_chunks, v_rem) = vals.as_chunks::<4>();
            let (c_chunks, c_rem) = cols.as_chunks::<4>();
            let (mut a0, mut a1, mut a2, mut a3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (vc, cc) in v_chunks.iter().zip(c_chunks.iter()) {
                a0 += vc[0] * x[cc[0]];
                a1 += vc[1] * x[cc[1]];
                a2 += vc[2] * x[cc[2]];
                a3 += vc[3] * x[cc[3]];
            }
            let mut acc = (a0 + a1) + (a2 + a3);
            for (&val, &col) in v_rem.iter().zip(c_rem.iter()) {
                acc += val * x[col];
            }
            *yi = acc;
        }
    }

    /// Compute $x = J^T y$ in $O(\text{nnz})$.
    pub fn t_matvec(&self, y: &[f64], x_out: &mut [f64]) {
        x_out.fill(0.0);
        for (&yi, win) in y.iter().zip(self.row_ptr.windows(2)).take(self.nrows) {
            if yi == 0.0 {
                continue;
            }
            let (start, end) = (win[0], win[1]);
            for (&val, &col) in self.values[start..end]
                .iter()
                .zip(&self.col_idx[start..end])
            {
                x_out[col] += val * yi;
            }
        }
    }

    /// Compute $y = J^T (J x)$ in a single fused pass over CSR rows so each row's
    /// values and column indices stay hot in L1 cache and no intermediate $m$-vector
    /// is read or written.
    pub fn jt_j_matvec(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for win in self.row_ptr.windows(2).take(self.nrows) {
            let (start, end) = (win[0], win[1]);
            let vals = &self.values[start..end];
            let cols = &self.col_idx[start..end];
            let (v_chunks, v_rem) = vals.as_chunks::<4>();
            let (c_chunks, c_rem) = cols.as_chunks::<4>();
            let (mut a0, mut a1, mut a2, mut a3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (vc, cc) in v_chunks.iter().zip(c_chunks.iter()) {
                a0 += vc[0] * x[cc[0]];
                a1 += vc[1] * x[cc[1]];
                a2 += vc[2] * x[cc[2]];
                a3 += vc[3] * x[cc[3]];
            }
            let mut acc = (a0 + a1) + (a2 + a3);
            for (&val, &col) in v_rem.iter().zip(c_rem.iter()) {
                acc += val * x[col];
            }
            if acc != 0.0 {
                for (&val, &col) in vals.iter().zip(cols.iter()) {
                    out[col] += val * acc;
                }
            }
        }
    }

    /// Compute column Euclidean norms $\|J_{\cdot j}\|_2$ in $O(\text{nnz})$.
    pub fn col_norms(&self, out: &mut [f64]) {
        out.fill(0.0);
        for (&c, &v) in self.col_idx.iter().zip(self.values.iter()) {
            out[c] += v * v;
        }
        for s in out.iter_mut() {
            *s = s.sqrt();
        }
    }

    /// Compute the exact lower/upper half-bandwidth $b$ of the normal matrix $J^T J$:
    /// $b = \max_i (\max(\text{cols}_i) - \min(\text{cols}_i))$.
    /// Every non-zero entry $(r, c)$ of $J^T J$ satisfies $|r - c| \le b$.
    pub fn normal_half_bandwidth(&self) -> usize {
        let mut bw = 0_usize;
        for win in self.row_ptr.windows(2).take(self.nrows) {
            let cols = &self.col_idx[win[0]..win[1]];
            if cols.len() >= 2 {
                let mut lo = cols[0];
                let mut hi = cols[0];
                for &c in &cols[1..] {
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
                bw = bw.max(hi - lo);
            }
        }
        bw
    }

    /// Assemble the symmetric $p \times p$ Gram matrix $H = J^T J$ directly from CSR rows
    /// in $O(\sum_i \text{nnz}_i^2)$ without allocating a dense $m \times p$ matrix.
    pub fn gram_matrix(&self) -> DMatrix<f64> {
        let p = self.ncols;
        let mut h = DMatrix::<f64>::zeros(p, p);
        for row in 0..self.nrows {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            for ia in start..end {
                let ca = self.col_idx[ia];
                let va = self.values[ia];
                for ib in ia..end {
                    let cb = self.col_idx[ib];
                    if ca <= cb {
                        h[(ca, cb)] += va * self.values[ib];
                    } else {
                        h[(cb, ca)] += va * self.values[ib];
                    }
                }
            }
        }
        for r in 0..p {
            for c in 0..r {
                h[(r, c)] = h[(c, r)];
            }
        }
        h
    }

    /// Compute a greedy distance-2 column graph coloring of this Jacobian's sparsity pattern.
    ///
    /// Two columns $j_1 \ne j_2$ receive distinct colors whenever they both appear as
    /// non-zero entries in at least one row $i$. Returns `(n_colors, color_of_col)` where
    /// `color_of_col.len() == self.ncols` and every color is in `0..n_colors`.
    pub fn color_columns(&self) -> (usize, Vec<usize>) {
        let p = self.ncols;
        if p == 0 {
            return (0, Vec::new());
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); p];
        for row in 0..self.nrows {
            let cols = &self.col_idx[self.row_ptr[row]..self.row_ptr[row + 1]];
            for a in 0..cols.len() {
                let ca = cols[a];
                for &cb in &cols[(a + 1)..] {
                    if ca != cb {
                        adj[ca].push(cb);
                        adj[cb].push(ca);
                    }
                }
            }
        }
        for neighbors in &mut adj {
            neighbors.sort_unstable();
            neighbors.dedup();
        }

        // Largest-degree-first (Welsh–Powell) ordering for compact color counts.
        let mut order: Vec<usize> = (0..p).collect();
        order.sort_unstable_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then_with(|| a.cmp(&b)));

        let mut colors = vec![usize::MAX; p];
        let mut used = Vec::new();
        let mut n_colors = 0_usize;
        for &col in &order {
            used.clear();
            for &nb in &adj[col] {
                let c = colors[nb];
                if c != usize::MAX {
                    if c >= used.len() {
                        used.resize(c + 1, false);
                    }
                    used[c] = true;
                }
            }
            let color = used.iter().position(|&u| !u).unwrap_or(used.len());
            colors[col] = color;
            n_colors = n_colors.max(color + 1);
        }
        (n_colors, colors)
    }

    /// Evaluate a sparse Jacobian with the same CSR sparsity pattern as `self` using
    /// compressed finite differences along a distance-2 column coloring (`n_colors`
    /// evaluations instead of `ncols`).
    ///
    /// `f0` is the baseline evaluation vector of length `self.nrows` at `phi`.
    /// `eval_fn` evaluates the vector at a perturbed parameter slice into `out`.
    pub fn eval_colored_fd<F>(
        &self,
        phi: &[f64],
        f0: &[f64],
        n_colors: usize,
        color_of_col: &[usize],
        mut eval_fn: F,
    ) -> Result<Self>
    where
        F: FnMut(&[f64], &mut [f64]) -> Result<()>,
    {
        if phi.len() != self.ncols {
            return Err(FitError::LengthMismatch {
                field: "phi",
                expected: self.ncols,
                got: phi.len(),
            });
        }
        if f0.len() != self.nrows {
            return Err(FitError::LengthMismatch {
                field: "f0",
                expected: self.nrows,
                got: f0.len(),
            });
        }
        if color_of_col.len() != self.ncols {
            return Err(FitError::LengthMismatch {
                field: "color_of_col",
                expected: self.ncols,
                got: color_of_col.len(),
            });
        }

        let mut values = vec![0.0_f64; self.values.len()];
        let mut phi_try = phi.to_vec();
        let mut steps = vec![0.0_f64; self.ncols];
        let mut f_pert = vec![0.0_f64; self.nrows];

        for color in 0..n_colors {
            let mut any_in_color = false;
            for j in 0..self.ncols {
                if color_of_col[j] == color {
                    let h = 1.5e-8 * phi[j].abs().max(1.0);
                    steps[j] = h;
                    phi_try[j] = phi[j] + h;
                    any_in_color = true;
                }
            }
            if !any_in_color {
                continue;
            }

            eval_fn(&phi_try, &mut f_pert)?;

            for row in 0..self.nrows {
                let start = self.row_ptr[row];
                let end = self.row_ptr[row + 1];
                let df = f_pert[row] - f0[row];
                for idx in start..end {
                    let c = self.col_idx[idx];
                    if color_of_col[c] == color {
                        values[idx] = df / steps[c];
                    }
                }
            }

            for j in 0..self.ncols {
                if color_of_col[j] == color {
                    phi_try[j] = phi[j];
                }
            }
        }

        Ok(Self {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr: self.row_ptr.clone(),
            col_idx: self.col_idx.clone(),
            values,
        })
    }
}

/// Matrix-free / sparse Preconditioned Conjugate Gradient Levenberg-Marquardt solver (`SparseLm`).
#[derive(Debug, Clone)]
pub struct SparseLm {
    /// Maximum number of outer LM iterations (default `250`).
    pub max_iter: usize,
    /// Maximum inner CG iterations per LM step (default `200`).
    pub max_cg_iter: usize,
    /// Relative CG residual tolerance (inexact Newton forcing term, default `1e-4`).
    pub cg_tol: f64,
    /// Relative cost change stopping tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// Scaled gradient cosine-norm stopping tolerance (default `1e-10`).
    pub gtol: f64,
    /// Initial damping parameter $\lambda_0$ (default `1e-3`).
    pub initial_lambda: f64,
    /// Maximum allowed damping parameter (default `1e16`).
    pub max_lambda: f64,
    /// Evaluate the sparse Jacobian via distance-2 column-colored compressed finite
    /// differences ($1 + n_{\text{colors}}$ vector evaluations per iteration instead of
    /// full dense autodiff Jacobian storage; default `false`).
    pub colored_fd: bool,
}

impl Default for SparseLm {
    fn default() -> Self {
        Self {
            max_iter: 250,
            max_cg_iter: 200,
            cg_tol: 1e-4,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            initial_lambda: 1e-3,
            max_lambda: 1e16,
            colored_fd: false,
        }
    }
}

impl SparseLm {
    /// Set maximum outer iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the relative cost (`ftol`), step (`xtol`), and gradient (`gtol`) stopping tolerances.
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64, gtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self.gtol = gtol;
        self
    }

    /// Set inner CG tolerance and iteration cap.
    pub const fn with_cg(mut self, cg_tol: f64, max_cg_iter: usize) -> Self {
        self.cg_tol = cg_tol;
        self.max_cg_iter = max_cg_iter;
        self
    }

    /// Enable or disable distance-2 column-colored compressed finite-difference Jacobians.
    pub const fn with_colored_fd(mut self, enabled: bool) -> Self {
        self.colored_fd = enabled;
        self
    }

    /// Analyze a compiled model's structural Jacobian sparsity pattern across
    /// `compiled.initial_phi()` and two deterministic perturbed probe vectors (eliminating
    /// incidental zeros such as `amplitude == 0` or `x_i == center`), and compute a
    /// distance-2 column graph coloring.
    ///
    /// Returns `(pattern, n_colors, color_of_col)` where `pattern` is the CSR
    /// [`SparseJacobian`] populated with `initial_phi()`'s derivative entries at all
    /// structural non-zero positions.
    pub fn analyze_sparsity<X: Copy + Send + Sync + 'static>(
        compiled: &CompiledModel<X>,
        x: &[X],
    ) -> Result<(SparseJacobian, usize, Vec<usize>)> {
        let m = x.len();
        let p = compiled.n_free();
        let mut scratch = EvalScratch::new(compiled, m);
        let phi0 = compiled.initial_phi();
        let _ = compiled.eval_and_jacobian(&mut scratch, x, phi0)?;
        let base_jac = scratch.reg_jacs[..m * p].to_vec();

        // Union non-zero mask across phi0 + 2 deterministic jitter points (without allocating m x p DMatrix).
        let mut nz_cols_per_row: Vec<Vec<usize>> = (0..m)
            .map(|i| {
                let mut cols = Vec::new();
                for j in 0..p {
                    if base_jac[j * m + i].abs() > 0.0 {
                        cols.push(j);
                    }
                }
                cols
            })
            .collect();

        if p > 0 && m > 0 {
            let probes: [(f64, u64); 2] = [(1.37e-4, 0x9E37_79B9), (-2.71e-4, 0xBF58_476D)];
            let mut phi_probe = vec![0.0_f64; p];
            for (scale, salt) in probes {
                for j in 0..p {
                    let sign = if ((j as u64).wrapping_mul(salt) & 4) == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    phi_probe[j] = (scale * sign) * phi0[j].abs().max(1.0) + phi0[j];
                }
                if compiled
                    .eval_and_jacobian(&mut scratch, x, &phi_probe)
                    .is_ok()
                {
                    let p_jac = &scratch.reg_jacs[..m * p];
                    for (i, row_cols) in nz_cols_per_row.iter_mut().enumerate() {
                        for j in 0..p {
                            let v = p_jac[j * m + i];
                            if v.is_finite() && v.abs() > 0.0 && row_cols.binary_search(&j).is_err()
                            {
                                let pos = row_cols.partition_point(|&c| c < j);
                                row_cols.insert(pos, j);
                            }
                        }
                    }
                }
            }
        }

        let total_nnz: usize = nz_cols_per_row.iter().map(Vec::len).sum();
        let mut row_ptr = Vec::with_capacity(m + 1);
        let mut col_idx = Vec::with_capacity(total_nnz);
        let mut values = Vec::with_capacity(total_nnz);
        row_ptr.push(0);
        for (i, cols) in nz_cols_per_row.into_iter().enumerate() {
            for c in cols {
                col_idx.push(c);
                values.push(base_jac[c * m + i]);
            }
            row_ptr.push(col_idx.len());
        }
        let pattern = SparseJacobian {
            nrows: m,
            ncols: p,
            row_ptr,
            col_idx,
            values,
        };
        let (n_colors, colors) = pattern.color_columns();
        Ok((pattern, n_colors, colors))
    }
}

/// Maximum parameter dimension `p` for which `SparseLm` uses exact CSR-assembled Gram
/// Cholesky when the normal-matrix half-bandwidth exceeds [`BANDED_CHOLESKY_MAX_BW`]
/// (e.g., multi-peak spectra with global baseline columns that create an arrow sparsity pattern).
const DENSE_GRAM_CHOLESKY_MAX_P: usize = 192;

/// Maximum normal-matrix half-bandwidth for which `SparseLm` uses exact $O(p b^2)$
/// banded Cholesky factorization instead of Jacobi-PCG.
const BANDED_CHOLESKY_MAX_BW: usize = 64;

struct BandedWorkspace {
    h_band: Vec<f64>,
    l_band: Vec<f64>,
}

impl BandedWorkspace {
    const fn new() -> Self {
        Self {
            h_band: Vec::new(),
            l_band: Vec::new(),
        }
    }

    /// Assemble the lower triangle of $H = J^T J$ in column-major banded storage
    /// (`stride = bw + 1`, entry $(i, j)$ with $j \le i \le j + \text{bw}$ at `j * stride + (i - j)`).
    fn assemble_gram(&mut self, j_sparse: &SparseJacobian, bw: usize) {
        let p = j_sparse.ncols;
        let stride = bw + 1;
        let len = p * stride;
        self.h_band.clear();
        self.h_band.resize(len, 0.0);
        for win in j_sparse.row_ptr.windows(2).take(j_sparse.nrows) {
            let (start, end) = (win[0], win[1]);
            let cols = &j_sparse.col_idx[start..end];
            let vals = &j_sparse.values[start..end];
            for ia in 0..cols.len() {
                let ca = cols[ia];
                let va = vals[ia];
                for ib in ia..cols.len() {
                    let cb = cols[ib];
                    let (lo, hi) = if ca <= cb { (ca, cb) } else { (cb, ca) };
                    self.h_band[lo * stride + (hi - lo)] += va * vals[ib];
                }
            }
        }
    }

    /// Solve $(J^T J + \lambda \operatorname{diag}(d^2)) x = b$ via exact banded Cholesky ($L L^T$).
    /// Returns `false` if the damped matrix is not numerically positive definite.
    fn solve_damped(
        &mut self,
        p: usize,
        bw: usize,
        diag_scale: &[f64],
        lambda: f64,
        b: &[f64],
        x_out: &mut [f64],
    ) -> bool {
        let stride = bw + 1;
        let len = p * stride;
        self.l_band.clear();
        self.l_band.extend_from_slice(&self.h_band[..len]);
        for (j, &ds) in diag_scale.iter().enumerate().take(p) {
            self.l_band[j * stride] += lambda * ds * ds;
        }

        // In-place banded Cholesky factorization L * L^T = H + lambda * D^2
        for j in 0..p {
            let base = j * stride;
            let diag = self.l_band[base];
            if !diag.is_finite() || diag <= 1e-300 {
                return false;
            }
            let ljj = diag.sqrt();
            self.l_band[base] = ljj;
            let inv_ljj = 1.0 / ljj;
            let max_off = bw.min(p - 1 - j);
            for k in 1..=max_off {
                self.l_band[base + k] *= inv_ljj;
            }
            for c in 1..=max_off {
                let ljc = self.l_band[base + c];
                if ljc == 0.0 {
                    continue;
                }
                let col_base = (j + c) * stride;
                for r in c..=max_off {
                    self.l_band[col_base + (r - c)] -= self.l_band[base + r] * ljc;
                }
            }
        }

        // Forward substitution: L y = b
        x_out.copy_from_slice(b);
        for j in 0..p {
            let base = j * stride;
            let yj = x_out[j] / self.l_band[base];
            x_out[j] = yj;
            let max_off = bw.min(p - 1 - j);
            for k in 1..=max_off {
                x_out[j + k] -= self.l_band[base + k] * yj;
            }
        }

        // Backward substitution: L^T x = y
        for j in (0..p).rev() {
            let base = j * stride;
            let max_off = bw.min(p - 1 - j);
            let mut sum = x_out[j];
            for k in 1..=max_off {
                sum -= self.l_band[base + k] * x_out[j + k];
            }
            x_out[j] = sum / self.l_band[base];
        }
        x_out.iter().all(|v| v.is_finite())
    }
}

struct PcgWorkspace {
    r: Vec<f64>,
    z: Vec<f64>,
    d: Vec<f64>,
    a_d: Vec<f64>,
    m_inv: Vec<f64>,
}

impl PcgWorkspace {
    fn new(p: usize) -> Self {
        Self {
            r: vec![0.0; p],
            z: vec![0.0; p],
            d: vec![0.0; p],
            a_d: vec![0.0; p],
            m_inv: vec![1.0; p],
        }
    }
}

/// Solve $(J^T J + \lambda \operatorname{diag}(d^2)) x = b$ using Jacobi-preconditioned CG.
#[allow(clippy::too_many_arguments)]
fn pcg_solve(
    j_sparse: &SparseJacobian,
    diag_scale: &[f64],
    col_norms: &[f64],
    lambda: f64,
    b: &[f64],
    cg_tol: f64,
    max_cg_iter: usize,
    ws: &mut PcgWorkspace,
    x_out: &mut [f64],
) {
    let p = b.len();
    x_out.fill(0.0);

    let r = &mut ws.r[..p];
    let z = &mut ws.z[..p];
    let d = &mut ws.d[..p];
    let a_d = &mut ws.a_d[..p];
    let m_inv = &mut ws.m_inv[..p];

    r.copy_from_slice(b);

    let mut b_norm2 = 0.0_f64;
    let mut rz = 0.0_f64;
    for j in 0..p {
        let bj = b[j];
        b_norm2 += bj * bj;
        let ds = diag_scale[j];
        let cn = col_norms[j];
        let diag_a = lambda * ds * ds + cn * cn;
        let inv = if diag_a > 1e-30 { 1.0 / diag_a } else { 1.0 };
        m_inv[j] = inv;
        let zj = inv * bj;
        z[j] = zj;
        d[j] = zj;
        rz += bj * zj;
    }

    let b_norm = b_norm2.sqrt();
    if b_norm <= 1e-300 {
        return;
    }
    let tol = (cg_tol * b_norm).max(1e-14 * b_norm);
    let tol2 = tol * tol;

    for _ in 0..max_cg_iter.min(p.saturating_mul(2).max(20)) {
        // a_d = J^T (J d) + lambda * D^2 * d
        j_sparse.jt_j_matvec(d, a_d);
        let mut dad = 0.0_f64;
        for j in 0..p {
            let ds = diag_scale[j];
            let adj = a_d[j] + (lambda * ds * ds) * d[j];
            a_d[j] = adj;
            dad += d[j] * adj;
        }

        if !dad.is_finite() || dad <= 1e-300 {
            break;
        }
        let alpha = rz / dad;
        let mut r_norm2 = 0.0_f64;
        for j in 0..p {
            x_out[j] += alpha * d[j];
            let rj = r[j] - alpha * a_d[j];
            r[j] = rj;
            r_norm2 += rj * rj;
        }
        if r_norm2 <= tol2 {
            break;
        }
        let mut rz_next = 0.0_f64;
        for j in 0..p {
            let zj = m_inv[j] * r[j];
            z[j] = zj;
            rz_next += r[j] * zj;
        }
        if rz.abs() <= 1e-300 {
            break;
        }
        let beta = rz_next / rz;
        for j in 0..p {
            d[j] = beta * d[j] + z[j];
        }
        rz = rz_next;
    }
}

/// Compute per-observation IRLS/Fisher row weights `row_w[i]` and weighted residuals `rw_out[i]`
/// directly in $O(m)$ without allocating any dense $m \times p$ Jacobian matrix.
fn compute_sparse_data_weights_and_residuals<X: Copy + Send + Sync + 'static>(
    vals: &[f64],
    problem: &FitProblem<'_, X>,
    row_w: &mut [f64],
    rw_out: &mut [f64],
) -> Result<f64> {
    let m = problem.y.len();
    match &problem.objective {
        Objective::LeastSquares => {
            let mut cost_sum = 0.0_f64;
            if problem.loss.is_linear() {
                for i in 0..m {
                    let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                    row_w[i] = swi;
                    let r = swi * (problem.y[i] - vals[i]);
                    rw_out[i] = r;
                    cost_sum += r * r;
                }
            } else {
                for i in 0..m {
                    let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                    let r = swi * (problem.y[i] - vals[i]);
                    let (rho, rho_p) = problem.loss.eval_rho_and_deriv(r * r);
                    cost_sum += rho;
                    let w_s = swi * rho_p.max(0.0).sqrt();
                    row_w[i] = w_s;
                    rw_out[i] = w_s * (problem.y[i] - vals[i]);
                }
            }
            Ok(0.5 * cost_sum)
        }
        Objective::PoissonCash => {
            let dev = cash_deviance_masked(vals, problem.y, problem.sqrt_weights)?;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    row_w[i] = 0.0;
                    rw_out[i] = 0.0;
                    continue;
                }
                let inv_sqrt_f = 1.0 / vals[i].max(POISSON_MODEL_FLOOR).sqrt();
                row_w[i] = inv_sqrt_f;
                rw_out[i] = (problem.y[i] - vals[i]) * inv_sqrt_f;
            }
            Ok(0.5 * dev)
        }
        Objective::StudentT { nu } => {
            let cost = eval_scalar_cost(
                vals,
                problem.y,
                problem.sqrt_weights,
                problem.loss,
                &problem.objective,
            )?;
            for i in 0..m {
                let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                let r = swi * (problem.y[i] - vals[i]);
                let w_s = swi * ((nu + 1.0) / (nu + r * r)).sqrt();
                row_w[i] = w_s;
                rw_out[i] = w_s * (problem.y[i] - vals[i]);
            }
            Ok(cost)
        }
        Objective::NegativeBinomial { alpha } => {
            let cost = eval_scalar_cost(
                vals,
                problem.y,
                problem.sqrt_weights,
                problem.loss,
                &problem.objective,
            )?;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    row_w[i] = 0.0;
                    rw_out[i] = 0.0;
                    continue;
                }
                let fi = vals[i].max(POISSON_MODEL_FLOOR);
                let inv_sqrt_v = 1.0 / (fi * (alpha * fi + 1.0)).sqrt();
                row_w[i] = inv_sqrt_v;
                rw_out[i] = (problem.y[i] - fi) * inv_sqrt_v;
            }
            Ok(cost)
        }
        Objective::Binomial => {
            let cost = eval_scalar_cost(
                vals,
                problem.y,
                problem.sqrt_weights,
                problem.loss,
                &problem.objective,
            )?;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    row_w[i] = 0.0;
                    rw_out[i] = 0.0;
                    continue;
                }
                let ni = problem.sqrt_weights.map_or(1.0, |s| s[i] * s[i]);
                let fi = vals[i].clamp(1e-12, 1.0 - 1e-12);
                let w_s = (ni / (fi * (1.0 - fi))).sqrt();
                row_w[i] = w_s;
                rw_out[i] = w_s * (problem.y[i] - fi);
            }
            Ok(cost)
        }
        Objective::PoissonGaussianBg { bg, bg_sigma } => {
            let cost = eval_scalar_cost(
                vals,
                problem.y,
                problem.sqrt_weights,
                problem.loss,
                &problem.objective,
            )?;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    row_w[i] = 0.0;
                    rw_out[i] = 0.0;
                    continue;
                }
                let yi = problem.y[i];
                let fi = vals[i];
                let s2 = bg_sigma[i] * bg_sigma[i];
                let d = bg[i] - s2 - fi;
                let disc = (d * d + 4.0 * (s2 * yi + fi * (bg[i] - s2)))
                    .max(0.0);
                let b_hat = (0.5 * (d + disc.sqrt())).max(0.0);
                let mu = (fi + b_hat).max(POISSON_MODEL_FLOOR);
                let eff_var = if b_hat > 0.0 { mu + s2 } else { mu };
                let fisher_sqrt = 1.0 / eff_var.sqrt();
                row_w[i] = fisher_sqrt;
                rw_out[i] = ((yi - mu) / mu) / fisher_sqrt;
            }
            Ok(cost)
        }
        Objective::PoissonWStat {
            bg_counts,
            exposure_ratio,
        } => {
            let alpha = *exposure_ratio;
            let a2 = alpha * alpha;
            let mut cost = 0.0_f64;
            for i in 0..m {
                if let Some(sw) = problem.sqrt_weights
                    && sw[i] <= 0.0
                {
                    row_w[i] = 0.0;
                    rw_out[i] = 0.0;
                    continue;
                }
                let yi = problem.y[i];
                let (cost_i, mu_s, b_hat) =
                    crate::solvers::common::wstat_bin_profile(vals[i], yi, bg_counts[i], alpha)?;
                cost += cost_i;
                let eff_var = (a2 * b_hat + mu_s).max(POISSON_MODEL_FLOOR);
                let fisher_sqrt = 1.0 / eff_var.sqrt();
                let score_i = if yi > 0.0 {
                    (yi - mu_s) / mu_s.max(1e-300)
                } else {
                    -1.0
                };
                row_w[i] = fisher_sqrt;
                rw_out[i] = score_i / fisher_sqrt;
            }
            Ok(cost)
        }
        Objective::CensoredNormal { upper_limit } => {
            let cost = eval_scalar_cost(
                vals,
                problem.y,
                problem.sqrt_weights,
                problem.loss,
                &problem.objective,
            )?;
            for i in 0..m {
                let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                if problem.sqrt_weights.is_some() && swi <= 0.0 {
                    row_w[i] = 0.0;
                    rw_out[i] = 0.0;
                    continue;
                }
                let r = swi * (problem.y[i] - vals[i]);
                if upper_limit[i] {
                    let (_, mills) = crate::solvers::common::neg_log_phi_and_mills(r);
                    let h_w = (mills * (mills + r)).max(1e-12);
                    let w_s = swi * h_w.sqrt();
                    row_w[i] = w_s;
                    rw_out[i] = -mills / h_w.sqrt();
                } else {
                    row_w[i] = swi;
                    rw_out[i] = r;
                }
            }
            Ok(cost)
        }
    }
}

/// Append `n_prior_rows` quadratic prior pseudo-residual rows onto an `m`-row CSR [`SparseJacobian`].
fn append_prior_rows_to_csr(j_csr: &mut SparseJacobian, prior_jw: &DMatrix<f64>) {
    let n_prior = prior_jw.nrows();
    let p = prior_jw.ncols();
    for r in 0..n_prior {
        for c in 0..p {
            let v = prior_jw[(r, c)];
            if v.abs() > 0.0 {
                j_csr.col_idx.push(c);
                j_csr.values.push(v);
            }
        }
        j_csr.row_ptr.push(j_csr.col_idx.len());
    }
    j_csr.nrows += n_prior;
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for SparseLm {
    /// A bound-free recompute would materialize the dense m x p Jacobian SparseLm avoids.
    fn supports_unconstrained_covariance(&self) -> bool {
        false
    }

    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        let m = problem.x.len();
        let p = compiled.n_free();
        let n_total = compiled.n_total_params();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        if !priors_are_quadratic(problem.priors) {
            return Err(FitError::InvalidConfig(
                "SparseLm supports quadratic priors (Gaussian, HalfNormal, SmoothnessL2)",
            ));
        }
        let n_prior_rows = prior_row_count(problem.priors);
        let n_eff_priors = count_effective_prior_terms(problem.priors);
        if m + n_eff_priors < p {
            return Err(FitError::NotEnoughData {
                data_points: m,
                free_params: p,
            });
        }
        let n_rows = m + n_prior_rows;
        let use_dense_gls = problem.cov_cholesky.is_some();
        let mut gls_jw = if use_dense_gls {
            DMatrix::<f64>::zeros(n_rows, p)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let mut prior_jw = DMatrix::<f64>::zeros(n_prior_rows, p);
        let mut prior_rw = DVector::<f64>::zeros(n_prior_rows);
        let mut rw_vec = DVector::<f64>::zeros(n_rows);
        let mut row_w = vec![1.0_f64; m];

        // Optional colored-FD sparsity pattern & column coloring (never allocates m x p DMatrix).
        let colored_spec = if self.colored_fd && !use_dense_gls {
            Some(Self::analyze_sparsity(compiled, problem.x)?)
        } else {
            None
        };

        let mut phi = compiled.initial_phi().to_vec();
        let mut phi_try = vec![0.0_f64; p];
        let mut dphi = vec![0.0_f64; p];
        let mut grad = vec![0.0_f64; p];
        let mut col_norms = vec![1.0_f64; p];
        let mut col_thresh = vec![0.0_f64; p];
        let mut diag_scale = vec![1.0_f64; p];

        let mut lambda = self.initial_lambda;
        let mut nu = 2.0_f64;
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();
        let mut f0_buf = Vec::new();
        let mut pcg_ws = PcgWorkspace::new(p);
        let mut banded_ws = BandedWorkspace::new();
        let mut j_sparse = SparseJacobian {
            nrows: 0,
            ncols: p,
            row_ptr: Vec::with_capacity(n_rows + 1),
            col_idx: Vec::new(),
            values: Vec::new(),
        };

        for iter in 0..self.max_iter {
            niter = iter + 1;

            let cost = if use_dense_gls {
                let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
                nfev += 1;
                njev += 1;
                let c = assemble_problem_weighted_system(
                    &scratch.reg_vals[..m],
                    &scratch.reg_jacs[..m * p],
                    problem,
                    compiled,
                    scratch,
                    &mut gls_jw,
                    &mut rw_vec,
                )?;
                j_sparse = SparseJacobian::from_dense(&gls_jw, 1e-150);
                c
            } else if let Some((ref pattern, n_colors, ref colors)) = colored_spec {
                let vals = compiled.eval(scratch, problem.x, &phi)?;
                f0_buf.clear();
                f0_buf.extend_from_slice(vals);
                nfev += 1;
                let c_data = compute_sparse_data_weights_and_residuals(
                    &f0_buf,
                    problem,
                    &mut row_w,
                    &mut rw_vec.as_mut_slice()[..m],
                )?;
                let mut fd_evals = 0_usize;
                let mut j_csr =
                    pattern.eval_colored_fd(&phi, &f0_buf, n_colors, colors, |phi_pert, out| {
                        fd_evals += 1;
                        let v_p = compiled.eval(scratch, problem.x, phi_pert)?;
                        out.copy_from_slice(v_p);
                        Ok(())
                    })?;
                nfev += fd_evals;
                njev += 1;
                for row in 0..m {
                    let w = row_w[row];
                    for idx in j_csr.row_ptr[row]..j_csr.row_ptr[row + 1] {
                        j_csr.values[idx] *= w;
                    }
                }
                let mut c_prior = 0.0;
                if !problem.priors.is_empty() {
                    compiled.mapping.decode_values_and_jacobian(
                        &phi,
                        &mut scratch.theta[..n_total],
                        &mut scratch.m_jac[..n_total * p],
                        &mut scratch.tie_dual[..compiled.mapping.max_tie_arity.max(1)],
                    );
                    prior_jw.fill(0.0);
                    prior_rw.fill(0.0);
                    c_prior = append_quadratic_prior_rows(
                        problem.priors,
                        compiled.mapping(),
                        scratch,
                        0,
                        &mut prior_jw,
                        &mut prior_rw,
                    )?;
                    for r in 0..n_prior_rows {
                        rw_vec[m + r] = prior_rw[r];
                    }
                    append_prior_rows_to_csr(&mut j_csr, &prior_jw);
                }
                j_sparse = j_csr;
                c_data + c_prior
            } else {
                let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
                nfev += 1;
                njev += 1;
                let c_data = compute_sparse_data_weights_and_residuals(
                    &scratch.reg_vals[..m],
                    problem,
                    &mut row_w,
                    &mut rw_vec.as_mut_slice()[..m],
                )?;
                let jac = &scratch.reg_jacs[..m * p];
                // Compute per-column sub-ULP drop threshold (1e-16 * col_max) in a
                // contiguous column-major pass so far Gaussian/exponential tails that
                // contribute < 0.5 ULP to J^T J are not stored as dense non-zeros.
                for (c, thresh) in col_thresh.iter_mut().enumerate().take(p) {
                    let col = &jac[c * m..(c + 1) * m];
                    let mut cmax = 0.0_f64;
                    for (&v, &w) in col.iter().zip(row_w.iter()) {
                        cmax = cmax.max((w * v).abs());
                    }
                    *thresh = (1e-16 * cmax).max(1e-150);
                }
                j_sparse.nrows = m;
                j_sparse.ncols = p;
                j_sparse.row_ptr.clear();
                j_sparse.col_idx.clear();
                j_sparse.values.clear();
                j_sparse.row_ptr.push(0);
                for (i, &w) in row_w.iter().enumerate().take(m) {
                    if w != 0.0 {
                        for (c, &thresh) in col_thresh.iter().enumerate().take(p) {
                            let v = w * jac[c * m + i];
                            if v.abs() > thresh {
                                j_sparse.col_idx.push(c);
                                j_sparse.values.push(v);
                            }
                        }
                    }
                    j_sparse.row_ptr.push(j_sparse.col_idx.len());
                }
                let mut c_prior = 0.0;
                if !problem.priors.is_empty() {
                    prior_jw.fill(0.0);
                    prior_rw.fill(0.0);
                    c_prior = append_quadratic_prior_rows(
                        problem.priors,
                        compiled.mapping(),
                        scratch,
                        0,
                        &mut prior_jw,
                        &mut prior_rw,
                    )?;
                    for r in 0..n_prior_rows {
                        rw_vec[m + r] = prior_rw[r];
                    }
                    append_prior_rows_to_csr(&mut j_sparse, &prior_jw);
                }
                c_data + c_prior
            };

            j_sparse.col_norms(&mut col_norms);
            j_sparse.t_matvec(rw_vec.as_slice(), &mut grad);

            let r_norm = if cost > 1e-300 {
                (2.0 * cost).sqrt()
            } else {
                0.0
            };
            let mut max_cos = 0.0_f64;
            for j in 0..p {
                let cn = col_norms[j];
                if iter == 0 {
                    diag_scale[j] = if cn > 1e-30 { cn } else { 1.0 };
                } else if cn > 1e-30 {
                    diag_scale[j] = diag_scale[j].max(cn).min(cn * 1e6);
                }
                if cost > 1e-300
                    && cn > 1e-300
                    && !compiled
                        .mapping()
                        .is_free_active_bound_kkt(j, phi[j], grad[j])
                {
                    max_cos = max_cos.max(grad[j].abs() / (cn * r_norm));
                }
            }

            if problem.record_history {
                cost_history.push(cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost,
                    grad_norm: max_cos,
                    lambda,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if max_cos <= self.gtol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            let eff_cg_tol = self.cg_tol.min(max_cos.sqrt().clamp(1e-8, 1e-4));
            let eff_max_cg = self.max_cg_iter.max(2 * p);
            let bw = j_sparse.normal_half_bandwidth();
            let use_banded = bw <= BANDED_CHOLESKY_MAX_BW;
            let dense_gram = if use_banded {
                banded_ws.assemble_gram(&j_sparse, bw);
                None
            } else if p <= DENSE_GRAM_CHOLESKY_MAX_P {
                Some(j_sparse.gram_matrix())
            } else {
                None
            };
            let grad_vec = if dense_gram.is_some() {
                Some(DVector::from_column_slice(&grad))
            } else {
                None
            };
            let mut accepted = false;
            for _inner in 0..48 {
                if lambda > self.max_lambda {
                    break;
                }
                let solved_direct = if use_banded {
                    banded_ws.solve_damped(p, bw, &diag_scale, lambda, &grad, &mut dphi)
                } else if let (Some(h_base), Some(g_vec)) = (&dense_gram, &grad_vec) {
                    let mut h_damped = h_base.clone();
                    for (j, &ds) in diag_scale.iter().enumerate().take(p) {
                        h_damped[(j, j)] += lambda * ds * ds;
                    }
                    nalgebra::Cholesky::new(h_damped).is_some_and(|chol| {
                        let sol = chol.solve(g_vec);
                        if sol.iter().all(|v| v.is_finite()) {
                            dphi.copy_from_slice(sol.as_slice());
                            true
                        } else {
                            false
                        }
                    })
                } else {
                    false
                };
                if !solved_direct {
                    pcg_solve(
                        &j_sparse,
                        &diag_scale,
                        &col_norms,
                        lambda,
                        &grad,
                        eff_cg_tol,
                        eff_max_cg,
                        &mut pcg_ws,
                        &mut dphi,
                    );
                }

                if is_step_converged(&dphi, &phi, self.xtol) {
                    termination = TerminationReason::StepTolerance;
                    accepted = true;
                    break;
                }

                for j in 0..p {
                    phi_try[j] = phi[j] + dphi[j];
                }
                if compiled.eval(scratch, problem.x, &phi_try).is_err() {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                }
                nfev += 1;
                let Ok(cost_try) =
                    eval_problem_cost(&scratch.reg_vals[..m], problem, compiled, scratch)
                else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };

                let actual_red = cost - cost_try;
                let mut pred_red = 0.0_f64;
                for j in 0..p {
                    let d2 = (diag_scale[j] * diag_scale[j]).max(1e-60);
                    pred_red += dphi[j] * (lambda * d2 * dphi[j] + grad[j]);
                }
                pred_red *= 0.5;

                if actual_red > 0.0 && pred_red > 0.0 {
                    let rho = actual_red / pred_red;
                    phi.copy_from_slice(&phi_try);
                    let factor = (1.0 - (2.0f64 * rho + -1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-30);
                    nu = 2.0;
                    accepted = true;

                    let tol_scale = cost.max(1e-30);
                    if actual_red <= self.ftol * tol_scale
                        && pred_red <= self.ftol * tol_scale
                        && rho <= 2.0
                    {
                        termination = TerminationReason::CostTolerance;
                    }
                    break;
                }

                lambda *= nu;
                nu *= 2.0;
            }

            if !accepted {
                termination = TerminationReason::Stagnated;
                break;
            }
            if termination.is_converged() {
                break;
            }
        }

        let mut report = if use_dense_gls {
            build_report(
                compiled,
                problem,
                scratch,
                phi,
                niter,
                nfev,
                njev,
                termination,
            )?
        } else {
            // Assemble final p x p Gram matrix directly from CSR without allocating any m x p DMatrix.
            let mut j_data_csr = if let Some((ref pattern, n_colors, ref colors)) = colored_spec {
                let vals = compiled.eval(scratch, problem.x, &phi)?;
                f0_buf.clear();
                f0_buf.extend_from_slice(vals);
                let _ = compute_sparse_data_weights_and_residuals(
                    &f0_buf,
                    problem,
                    &mut row_w,
                    &mut rw_vec.as_mut_slice()[..m],
                )?;
                let mut fd_evals = 0_usize;
                let j_raw =
                    pattern.eval_colored_fd(&phi, &f0_buf, n_colors, colors, |phi_pert, out| {
                        fd_evals += 1;
                        let v_p = compiled.eval(scratch, problem.x, phi_pert)?;
                        out.copy_from_slice(v_p);
                        Ok(())
                    })?;
                nfev += fd_evals;
                j_raw
            } else {
                let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
                let _ = compute_sparse_data_weights_and_residuals(
                    &scratch.reg_vals[..m],
                    problem,
                    &mut row_w,
                    &mut rw_vec.as_mut_slice()[..m],
                )?;
                let jac = &scratch.reg_jacs[..m * p];
                let mut row_ptr = Vec::with_capacity(m + 1);
                let mut col_idx = Vec::new();
                let mut values = Vec::new();
                row_ptr.push(0);
                for i in 0..m {
                    for c in 0..p {
                        let v = jac[c * m + i];
                        if v.abs() > 0.0 {
                            col_idx.push(c);
                            values.push(v);
                        }
                    }
                    row_ptr.push(col_idx.len());
                }
                SparseJacobian {
                    nrows: m,
                    ncols: p,
                    row_ptr,
                    col_idx,
                    values,
                }
            };

            let _ = compiled.eval(scratch, problem.x, &phi)?;
            compiled.mapping.decode_values_and_jacobian(
                &phi,
                &mut scratch.theta[..n_total],
                &mut scratch.m_jac[..n_total * p],
                &mut scratch.tie_dual[..compiled.mapping.max_tie_arity.max(1)],
            );
            let total_cost = eval_problem_cost(&scratch.reg_vals[..m], problem, compiled, scratch)?;

            // Apply covariance row weights (using expected Fisher factor for StudentT { nu }).
            if let Objective::StudentT { nu } = problem.objective {
                let fisher_scale = ((nu + 1.0) / (nu + 3.0)).sqrt();
                for (i, rw_i) in row_w.iter_mut().enumerate().take(m) {
                    let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                    *rw_i = fisher_scale * swi;
                }
            }
            for row in 0..m {
                let w = row_w[row];
                for idx in j_data_csr.row_ptr[row]..j_data_csr.row_ptr[row + 1] {
                    j_data_csr.values[idx] *= w;
                }
            }
            let h_data_mat = j_data_csr.gram_matrix();
            let (h_full, h_data) = if problem.priors.is_empty() {
                (h_data_mat, None)
            } else {
                prior_jw.fill(0.0);
                prior_rw.fill(0.0);
                let _ = append_quadratic_prior_rows(
                    problem.priors,
                    compiled.mapping(),
                    scratch,
                    0,
                    &mut prior_jw,
                    &mut prior_rw,
                )?;
                append_prior_rows_to_csr(&mut j_data_csr, &prior_jw);
                (j_data_csr.gram_matrix(), Some(h_data_mat))
            };

            build_report_with_gram(
                compiled,
                problem,
                scratch,
                phi,
                niter,
                nfev,
                njev,
                termination,
                Some(PrecomputedGram {
                    h_full,
                    h_data,
                    total_cost,
                }),
            )?
        };
        report.cost_history = cost_history;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banded_cholesky_matches_dense_on_ill_conditioned_bvp() {
        // Tridiagonal J -> pentadiagonal J^T J with half-bandwidth 2.
        let p = 40;
        let mut dense_j = DMatrix::<f64>::zeros(p, p);
        for i in 0..p {
            dense_j[(i, i)] = 2.0 + 1e-3 * (i as f64);
            if i > 0 {
                dense_j[(i, i - 1)] = -1.0;
            }
            if i + 1 < p {
                dense_j[(i, i + 1)] = -1.0;
            }
        }
        let j_sparse = SparseJacobian::from_dense(&dense_j, 0.0);
        let bw = j_sparse.normal_half_bandwidth();
        assert_eq!(bw, 2);

        let diag_scale: Vec<f64> = (0..p).map(|i| 1.0 + 0.05 * (i as f64)).collect();
        let lambda = 1e-8;
        let b: Vec<f64> = (0..p).map(|i| ((i as f64) * 0.37).sin()).collect();

        let mut ws = BandedWorkspace::new();
        ws.assemble_gram(&j_sparse, bw);
        let mut x_band = vec![0.0; p];
        assert!(ws.solve_damped(p, bw, &diag_scale, lambda, &b, &mut x_band));

        let mut h_dense = dense_j.transpose() * &dense_j;
        for j in 0..p {
            h_dense[(j, j)] += lambda * diag_scale[j] * diag_scale[j];
        }
        let x_dense = h_dense
            .cholesky()
            .expect("SPD dense system")
            .solve(&DVector::from_column_slice(&b));

        let max_err = x_band
            .iter()
            .zip(x_dense.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let rel_err = max_err / x_dense.amax().max(1.0);
        assert!(rel_err < 1e-12, "rel_err = {rel_err:.3e}, max_err = {max_err:.3e}");
    }
}
