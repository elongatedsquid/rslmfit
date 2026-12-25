//! Hidden white-box hooks exposing `pub(crate)` compiler, mapping, prior, and objective
//! internals to `rslmfit-fuzz-harnesses` when compiled with `--features fuzz-internals`.

#![allow(missing_docs)]

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::models::Constant;
use crate::objective::Objective;
use crate::params::{ParamMapping, Parameters};
use crate::prior::Prior;
use crate::solver::FitProblem;
use crate::tape::{CompiledModel, EvalScratch};

const fn check_phi_len(mapping: &ParamMapping, phi: &[f64]) -> Result<()> {
    if phi.len() != mapping.n_free() {
        return Err(FitError::LengthMismatch {
            field: "phi",
            expected: mapping.n_free(),
            got: phi.len(),
        });
    }
    Ok(())
}

const fn check_grad_len(mapping: &ParamMapping, grad_out: &[f64]) -> Result<()> {
    if grad_out.len() != mapping.n_free() {
        return Err(FitError::LengthMismatch {
            field: "grad_out",
            expected: mapping.n_free(),
            got: grad_out.len(),
        });
    }
    Ok(())
}

fn check_phi_finite(phi: &[f64]) -> Result<()> {
    if phi.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("phi"));
    }
    Ok(())
}

fn scratch_for_mapping(mapping: &ParamMapping) -> EvalScratch {
    let dummy_compiled = CompiledModel::<f64> {
        source_model: Model::leaf(Constant::new("__fuzz_")),
        source_params: Parameters::new(),
        mapping: mapping.clone(),
        leaves: Vec::new(),
        ops: Vec::new(),
        n_regs: 0,
        max_leaf_params: 0,
        is_additive: true,
        derived_specs: Vec::new(),
    };
    EvalScratch::new(&dummy_compiled, 0)
}

pub fn is_jointly_linear<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    param_indices: &[usize],
) -> bool {
    compiled.is_jointly_linear(param_indices)
}

pub fn log_jacobian_det(mapping: &ParamMapping, phi: &[f64]) -> Result<f64> {
    check_phi_len(mapping, phi)?;
    check_phi_finite(phi)?;
    let det = mapping.log_jacobian_det(phi);
    if !det.is_finite() {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(det)
}

pub fn log_jacobian_det_and_grad(
    mapping: &ParamMapping,
    phi: &[f64],
    grad_out: &mut [f64],
) -> Result<f64> {
    check_phi_len(mapping, phi)?;
    check_grad_len(mapping, grad_out)?;
    check_phi_finite(phi)?;
    grad_out.fill(0.0);
    let det = mapping.log_jacobian_det_and_grad(phi, grad_out);
    if !det.is_finite() || grad_out.iter().any(|g| !g.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(det)
}

pub fn eval_priors_cost_at_phi(
    priors: &[Prior],
    mapping: &ParamMapping,
    phi: &[f64],
) -> Result<f64> {
    check_phi_len(mapping, phi)?;
    check_phi_finite(phi)?;
    for prior in priors {
        prior.validate(mapping)?;
    }
    let mut scratch = scratch_for_mapping(mapping);
    mapping.decode_values(phi, &mut scratch.theta, &mut scratch.tie_f64);
    if scratch.theta.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }
    crate::prior::eval_priors_cost(priors, mapping, &scratch)
}

pub fn eval_priors_cost_and_grad_at_phi(
    priors: &[Prior],
    mapping: &ParamMapping,
    phi: &[f64],
    grad_out: &mut [f64],
) -> Result<f64> {
    check_phi_len(mapping, phi)?;
    check_grad_len(mapping, grad_out)?;
    check_phi_finite(phi)?;
    for prior in priors {
        prior.validate(mapping)?;
    }
    let mut scratch = scratch_for_mapping(mapping);
    mapping.decode_values_and_jacobian(
        phi,
        &mut scratch.theta,
        &mut scratch.m_jac,
        &mut scratch.tie_dual,
    );
    if scratch.theta.iter().any(|v| !v.is_finite())
        || scratch.m_jac.iter().any(|v| !v.is_finite())
    {
        return Err(FitError::NonFiniteEvaluation);
    }
    grad_out.fill(0.0);
    if mapping.n_free() == 0 {
        return crate::prior::eval_priors_cost(priors, mapping, &scratch);
    }
    let cost = crate::prior::add_priors_cost_and_grad(priors, mapping, &scratch, grad_out)?;
    if !cost.is_finite() || grad_out.iter().any(|g| !g.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(cost)
}

pub fn eval_priors_normal_equations_at_phi(
    priors: &[Prior],
    mapping: &ParamMapping,
    phi: &[f64],
    for_covariance: bool,
) -> Result<(f64, DMatrix<f64>, DVector<f64>)> {
    check_phi_len(mapping, phi)?;
    check_phi_finite(phi)?;
    for prior in priors {
        prior.validate(mapping)?;
    }
    let mut scratch = scratch_for_mapping(mapping);
    mapping.decode_values_and_jacobian(
        phi,
        &mut scratch.theta,
        &mut scratch.m_jac,
        &mut scratch.tie_dual,
    );
    if scratch.theta.iter().any(|v| !v.is_finite())
        || scratch.m_jac.iter().any(|v| !v.is_finite())
    {
        return Err(FitError::NonFiniteEvaluation);
    }
    let p = mapping.n_free();
    let mut h_mat = DMatrix::<f64>::zeros(p, p);
    let mut rhs = DVector::<f64>::zeros(p);
    if p == 0 {
        let cost = crate::prior::eval_priors_cost(priors, mapping, &scratch)?;
        return Ok((cost, h_mat, rhs));
    }
    let cost = if for_covariance {
        crate::prior::add_priors_covariance_hessian(priors, mapping, &scratch, &mut h_mat, &mut rhs)?
    } else {
        crate::prior::add_priors_normal_equations(priors, mapping, &scratch, &mut h_mat, &mut rhs)?
    };
    if !cost.is_finite()
        || h_mat.iter().any(|v| !v.is_finite())
        || rhs.iter().any(|v| !v.is_finite())
    {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok((cost, h_mat, rhs))
}

pub fn wstat_bin_profile(si: f64, yi: f64, bi: f64, alpha: f64) -> Result<(f64, f64, f64)> {
    if !yi.is_finite() || !bi.is_finite() || !alpha.is_finite() {
        return Err(FitError::NonFiniteInput("PoissonWStat"));
    }
    if yi < 0.0 || bi < 0.0 {
        return Err(FitError::NonFiniteInput("negative count in PoissonWStat"));
    }
    if alpha <= 0.0 {
        return Err(FitError::InvalidConfig(
            "Objective::PoissonWStat requires finite exposure_ratio > 0",
        ));
    }
    let (cost, mu_s, b_hat) = crate::solvers::common::wstat_bin_profile(si, yi, bi, alpha)?;
    if !cost.is_finite() || !mu_s.is_finite() || !b_hat.is_finite() {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok((cost, mu_s, b_hat))
}

pub fn neg_log_phi_and_mills(z: f64) -> (f64, f64) {
    crate::solvers::common::neg_log_phi_and_mills(z)
}

fn validate_problem_inputs<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    problem: &FitProblem<'_, X>,
) -> Result<()> {
    let m = problem.x.len();
    if m != problem.y.len() {
        return Err(FitError::LengthMismatch {
            field: "y",
            expected: m,
            got: problem.y.len(),
        });
    }
    if problem.y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("y"));
    }
    if let Some(sw) = problem.sqrt_weights {
        if sw.len() != m {
            return Err(FitError::LengthMismatch {
                field: "sqrt_weights",
                expected: m,
                got: sw.len(),
            });
        }
        if sw.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("sqrt_weights"));
        }
        if sw.iter().any(|&v| v < 0.0) {
            return Err(FitError::InvalidConfig("sqrt_weights must be non-negative"));
        }
    }
    if let Some(l) = problem.cov_cholesky {
        if l.nrows() != m || l.ncols() != m {
            return Err(FitError::LengthMismatch {
                field: "cov_cholesky",
                expected: m,
                got: l.nrows().max(l.ncols()),
            });
        }
        if l.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("cov_cholesky"));
        }
        if !matches!(
            problem.objective,
            Objective::LeastSquares | Objective::StudentT { .. }
        ) {
            return Err(FitError::InvalidConfig(
                "cov_cholesky is only supported with Objective::LeastSquares or Objective::StudentT",
            ));
        }
    }
    problem.loss.validate()?;
    if !problem.loss.is_linear() && problem.objective != Objective::LeastSquares {
        return Err(FitError::InvalidConfig(
            "non-linear robust Loss is only supported with Objective::LeastSquares",
        ));
    }
    problem.objective.validate(m)?;
    for prior in problem.priors {
        prior.validate(compiled.mapping())?;
    }
    Ok(())
}

pub fn eval_problem_cost_at_phi<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    problem: &FitProblem<'_, X>,
    scratch: &mut EvalScratch,
    phi: &[f64],
) -> Result<f64> {
    check_phi_len(compiled.mapping(), phi)?;
    check_phi_finite(phi)?;
    validate_problem_inputs(compiled, problem)?;
    let _ = compiled.eval(scratch, problem.x, phi)?;
    let m = problem.x.len();
    let cost = crate::solvers::common::eval_problem_cost(
        &scratch.reg_vals[..m],
        problem,
        compiled,
        scratch,
    )?;
    if !cost.is_finite() {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(cost)
}

pub fn eval_problem_cost_and_grad_at_phi<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    problem: &FitProblem<'_, X>,
    scratch: &mut EvalScratch,
    phi: &[f64],
    grad_out: &mut [f64],
) -> Result<f64> {
    check_phi_len(compiled.mapping(), phi)?;
    check_grad_len(compiled.mapping(), grad_out)?;
    check_phi_finite(phi)?;
    validate_problem_inputs(compiled, problem)?;
    grad_out.fill(0.0);
    let p = compiled.n_free();
    if p == 0 {
        return eval_problem_cost_at_phi(compiled, problem, scratch, phi);
    }
    let _ = compiled.eval_and_jacobian(scratch, problem.x, phi)?;
    let m = problem.x.len();
    let cost = crate::solvers::common::eval_problem_cost_and_grad(
        &scratch.reg_vals[..m],
        &scratch.reg_jacs[..m * p],
        problem,
        compiled,
        scratch,
        grad_out,
    )?;
    if !cost.is_finite() || grad_out.iter().any(|g| !g.is_finite()) {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok(cost)
}
