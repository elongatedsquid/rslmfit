//! Matrix-free / sparse Preconditioned Conjugate Gradient Levenberg-Marquardt
//! solver (`SparseLm`) and CSR [`SparseJacobian`] representation.
//!
//! Solves the damped normal equations $(J_w^T J_w + \lambda D^2)\Delta\phi = J_w^T r_w$
//! via Jacobi-preconditioned Conjugate Gradient using $O(\text{nnz}(J))$ sparse
//! matrix-vector products without ever forming the dense $p \times p$ normal matrix
//! $J_w^T J_w$, scaling cleanly to high-dimensional sparse problems ($p \gtrsim 200$).

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::report::{FitReport, TerminationReason};
use crate::solver::{FitProblem, Solver};
use crate::solvers::common::{
    assemble_problem_weighted_system, build_report, eval_problem_cost, is_step_converged,
    prior_row_count, priors_are_quadratic,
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
        for (i, yi) in y_out.iter_mut().enumerate().take(self.nrows) {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut acc = 0.0_f64;
            for idx in start..end {
                acc = self.values[idx].mul_add(x[self.col_idx[idx]], acc);
            }
            *yi = acc;
        }
    }

    /// Compute $x = J^T y$ in $O(\text{nnz})$.
    pub fn t_matvec(&self, y: &[f64], x_out: &mut [f64]) {
        x_out.fill(0.0);
        for (i, &yi) in y.iter().enumerate().take(self.nrows) {
            if yi == 0.0 {
                continue;
            }
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for idx in start..end {
                let c = self.col_idx[idx];
                x_out[c] = self.values[idx].mul_add(yi, x_out[c]);
            }
        }
    }

    /// Compute column Euclidean norms $\|J_{\cdot j}\|_2$ in $O(\text{nnz})$.
    pub fn col_norms(&self, out: &mut [f64]) {
        out.fill(0.0);
        for (&c, &v) in self.col_idx.iter().zip(self.values.iter()) {
            out[c] = v.mul_add(v, out[c]);
        }
        for s in out.iter_mut() {
            *s = s.sqrt();
        }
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
        }
    }
}

impl SparseLm {
    /// Set maximum outer iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set inner CG tolerance and iteration cap.
    pub const fn with_cg(mut self, cg_tol: f64, max_cg_iter: usize) -> Self {
        self.cg_tol = cg_tol;
        self.max_cg_iter = max_cg_iter;
        self
    }

    /// Analyze a compiled model's Jacobian sparsity pattern at its initial parameters
    /// and compute a distance-2 column graph coloring.
    ///
    /// Returns `(pattern, n_colors, color_of_col)` where `pattern` is the CSR
    /// [`SparseJacobian`] at `compiled.initial_phi()`.
    pub fn analyze_sparsity<X: Copy + Send + Sync + 'static>(
        compiled: &CompiledModel<X>,
        x: &[X],
    ) -> Result<(SparseJacobian, usize, Vec<usize>)> {
        let m = x.len();
        let p = compiled.n_free();
        let mut scratch = EvalScratch::new(compiled, m);
        let _ = compiled.eval_and_jacobian(&mut scratch, x, compiled.initial_phi())?;
        let j_dense = DMatrix::from_column_slice(m, p, &scratch.reg_jacs[..m * p]);
        let pattern = SparseJacobian::from_dense(&j_dense, 0.0);
        let (n_colors, colors) = pattern.color_columns();
        Ok((pattern, n_colors, colors))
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
    x_out: &mut [f64],
) {
    let p = b.len();
    let m = j_sparse.nrows;
    x_out.fill(0.0);

    let mut r = b.to_vec();
    let mut z = vec![0.0_f64; p];
    let mut d = vec![0.0_f64; p];
    let mut j_d = vec![0.0_f64; m];
    let mut a_d = vec![0.0_f64; p];
    let mut m_inv = vec![1.0_f64; p];

    for j in 0..p {
        let diag_a = lambda.mul_add(diag_scale[j] * diag_scale[j], col_norms[j] * col_norms[j]);
        m_inv[j] = if diag_a > 1e-30 { 1.0 / diag_a } else { 1.0 };
        z[j] = m_inv[j] * r[j];
        d[j] = z[j];
    }

    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    if b_norm <= 1e-300 {
        return;
    }
    let tol = (cg_tol * b_norm).max(1e-14 * b_norm);
    let mut rz: f64 = r.iter().zip(z.iter()).map(|(&ri, &zi)| ri * zi).sum();

    for _ in 0..max_cg_iter.min(p.saturating_mul(2).max(20)) {
        // a_d = J^T (J d) + lambda * D^2 * d
        j_sparse.matvec(&d, &mut j_d);
        j_sparse.t_matvec(&j_d, &mut a_d);
        for j in 0..p {
            a_d[j] = (lambda * diag_scale[j] * diag_scale[j]).mul_add(d[j], a_d[j]);
        }

        let dad: f64 = d.iter().zip(a_d.iter()).map(|(&di, &adi)| di * adi).sum();
        if !dad.is_finite() || dad <= 1e-300 {
            break;
        }
        let alpha = rz / dad;
        let mut r_norm2 = 0.0_f64;
        for j in 0..p {
            x_out[j] = alpha.mul_add(d[j], x_out[j]);
            r[j] = alpha.mul_add(-a_d[j], r[j]);
            r_norm2 = r[j].mul_add(r[j], r_norm2);
        }
        if r_norm2.sqrt() <= tol {
            break;
        }
        let mut rz_next = 0.0_f64;
        for j in 0..p {
            z[j] = m_inv[j] * r[j];
            rz_next = r[j].mul_add(z[j], rz_next);
        }
        if rz.abs() <= 1e-300 {
            break;
        }
        let beta = rz_next / rz;
        for j in 0..p {
            d[j] = beta.mul_add(d[j], z[j]);
        }
        rz = rz_next;
    }
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for SparseLm {
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        let m = problem.x.len();
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        if !priors_are_quadratic(problem.priors) {
            return Err(FitError::InvalidConfig(
                "SparseLm supports quadratic priors (Gaussian, SmoothnessL2)",
            ));
        }
        let n_prior_rows = prior_row_count(problem.priors);
        if m + n_prior_rows < p {
            return Err(FitError::NotEnoughData {
                data_points: m,
                free_params: p,
            });
        }
        let n_rows = m + n_prior_rows;
        let mut jw_mat = DMatrix::<f64>::zeros(n_rows, p);
        let mut rw_vec = DVector::<f64>::zeros(n_rows);

        let mut phi = compiled.initial_phi().to_vec();
        let mut phi_try = vec![0.0_f64; p];
        let mut dphi = vec![0.0_f64; p];
        let mut grad = vec![0.0_f64; p];
        let mut col_norms = vec![1.0_f64; p];
        let mut diag_scale = vec![1.0_f64; p];

        let mut lambda = self.initial_lambda;
        let mut nu = 2.0_f64;
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;

        for iter in 0..self.max_iter {
            niter = iter + 1;
            let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
            nfev += 1;
            njev += 1;

            let cost = assemble_problem_weighted_system(
                &scratch.reg_vals[..m],
                &scratch.reg_jacs[..m * p],
                problem,
                compiled,
                scratch,
                &mut jw_mat,
                &mut rw_vec,
            )?;

            let j_sparse = SparseJacobian::from_dense(&jw_mat, 0.0);
            j_sparse.col_norms(&mut col_norms);
            j_sparse.t_matvec(rw_vec.as_slice(), &mut grad);

            let r_norm = if cost > 1e-300 { (2.0 * cost).sqrt() } else { 0.0 };
            let mut max_cos = 0.0_f64;
            for j in 0..p {
                let cn = col_norms[j];
                diag_scale[j] = if iter == 0 {
                    if cn > 1e-30 { cn } else { 1.0 }
                } else {
                    diag_scale[j].max(cn)
                };
                if cost > 1e-300 && cn > 1e-300 {
                    max_cos = max_cos.max(grad[j].abs() / (cn * r_norm));
                }
            }
            if max_cos <= self.gtol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            let mut accepted = false;
            for _inner in 0..48 {
                if lambda > self.max_lambda {
                    break;
                }
                pcg_solve(
                    &j_sparse,
                    &diag_scale,
                    &col_norms,
                    lambda,
                    &grad,
                    self.cg_tol,
                    self.max_cg_iter,
                    &mut dphi,
                );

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
                    pred_red = dphi[j].mul_add(lambda.mul_add(d2 * dphi[j], grad[j]), pred_red);
                }
                pred_red *= 0.5;

                if actual_red > 0.0 && pred_red > 0.0 {
                    let rho = actual_red / pred_red;
                    phi.copy_from_slice(&phi_try);
                    let factor = (1.0 - 2.0f64.mul_add(rho, -1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-15);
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

        build_report(
            compiled,
            problem,
            scratch,
            phi,
            niter,
            nfev,
            njev,
            termination,
        )
    }
}
