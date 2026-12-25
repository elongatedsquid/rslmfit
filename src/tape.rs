//! Flat post-order bytecode tape ([`CompiledModel<X>`]) and pre-allocated
//! contiguous register/Jacobian memory slab ([`EvalScratch`]).
//!
//! All parameter indices, tie topological orders, and register liveness slots
//! are resolved once at compile time so every solver iteration runs with
//! **zero heap allocations**.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::autodiff::{Dual, Jet2};
use crate::component::Component;
use crate::error::{FitError, Result};
use crate::expr::{BinaryOp, ExprNode, Model};
use crate::params::{CompiledTie, ParamMapping, ParamRole, Parameters};

#[derive(Debug, Clone)]
pub(crate) struct CompiledLeaf<X: Copy + Send + Sync + 'static> {
    pub(crate) component: Arc<dyn Component<X>>,
    /// Global parameter index for each local parameter `0..k`.
    pub(crate) param_indices: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum TapeOp {
    Leaf {
        leaf_idx: usize,
        dst_reg: usize,
    },
    Neg {
        reg: usize,
    },
    Copy {
        src_reg: usize,
        dst_reg: usize,
    },
    Binary {
        op: BinaryOp,
        lhs_reg: usize,
        rhs_reg: usize,
    },
}

/// Pre-resolved derived quantity specification stored on [`CompiledModel`] so
/// [`CompiledModel::compute_derived_values`] runs with zero `format!()` or
/// `HashMap` lookups per `FitReport`.
#[derive(Debug, Clone)]
pub(crate) struct CompiledDerivedSpec {
    pub(crate) full_name: String,
    pub(crate) param_indices: Vec<usize>,
    pub(crate) spec: crate::component::DerivedSpec,
}

/// Flat, compiled, `Send + Sync` model tape ready for zero-allocation evaluation,
/// Jacobian assembly, `Jet2` geodesic acceleration, and parallel batch fitting.
#[derive(Debug, Clone)]
pub struct CompiledModel<X = f64>
where
    X: Copy + Send + Sync + 'static,
{
    pub(crate) source_model: Model<X>,
    pub(crate) source_params: Parameters,
    pub(crate) mapping: ParamMapping,
    pub(crate) leaves: Vec<CompiledLeaf<X>>,
    pub(crate) ops: Vec<TapeOp>,
    pub(crate) n_regs: usize,
    pub(crate) max_leaf_params: usize,
    /// True when the top-level expression is purely additive/subtractive over leaves
    /// (enables exact VarPro linear-parameter projection in Phase 2).
    pub(crate) is_additive: bool,
    /// Pre-resolved component derived specifications (deduplicated left-to-right).
    pub(crate) derived_specs: Vec<CompiledDerivedSpec>,
}

impl<X: Copy + Send + Sync + 'static> CompiledModel<X> {
    /// Compile a [`Model<X>`] and [`Parameters`] into a flat bytecode tape.
    pub fn compile(model: &Model<X>, params: &Parameters) -> Result<Self> {
        // 1. Collect required parameter names in deterministic left-to-right order
        let raw_leaves = model.leaves();
        let mut required_names: Vec<String> = Vec::new();
        for leaf in &raw_leaves {
            let prefix = leaf.prefix();
            for spec in leaf.param_specs() {
                required_names.push(format!("{prefix}{}", spec.name));
            }
        }

        let mapping = ParamMapping::compile(&required_names, params)?;

        // 2. Detect shared Arc<ExprNode<X>> subexpressions for DAG CSE
        let mut node_counts: HashMap<usize, usize> = HashMap::new();
        count_expr_nodes(&model.root, &mut node_counts);
        let mut cse_slots: HashMap<usize, usize> = HashMap::new();
        let mut next_cache_reg = 1_usize;
        for (&ptr, &cnt) in &node_counts {
            if cnt > 1 {
                cse_slots.insert(ptr, next_cache_reg);
                next_cache_reg += 1;
            }
        }
        let n_cse = cse_slots.len();

        // 3. Flatten ExprNode DAG into post-order tape with stack register recycling + CSE cache
        let mut leaves: Vec<CompiledLeaf<X>> = Vec::with_capacity(raw_leaves.len());
        let mut ops: Vec<TapeOp> = Vec::new();
        let stack_base = if n_cse > 0 { 1 + n_cse } else { 0 };
        let mut stack_top = stack_base;
        let mut max_regs = stack_base;
        let mut max_leaf_params = 0_usize;
        let mut is_additive = true;
        let mut cse_computed: HashMap<usize, bool> = HashMap::new();

        let mut emit_ctx = EmitCtx {
            mapping: &mapping,
            leaves: &mut leaves,
            ops: &mut ops,
            stack_top: &mut stack_top,
            max_regs: &mut max_regs,
            max_leaf_params: &mut max_leaf_params,
            is_additive: &mut is_additive,
            cse_slots: &cse_slots,
            cse_computed: &mut cse_computed,
        };
        emit_node(&model.root, &mut emit_ctx)?;
        if n_cse > 0 {
            ops.push(TapeOp::Copy {
                src_reg: stack_base,
                dst_reg: 0,
            });
        }

        // Pre-resolve derived specs once at compile time so `build_report` avoids
        // per-fit `format!()` and `HashMap` lookups across batch/bootstrap/MultiStart runs.
        let mut derived_specs = Vec::new();
        let mut seen_derived = std::collections::HashSet::new();
        for leaf in &leaves {
            let direct_specs = leaf.component.derived_specs();
            if !direct_specs.is_empty() {
                let pfx = leaf.component.prefix();
                for &spec in direct_specs {
                    let full_name = format!("{pfx}{}", spec.name);
                    if seen_derived.insert(full_name.clone()) {
                        derived_specs.push(CompiledDerivedSpec {
                            full_name,
                            param_indices: leaf.param_indices.clone(),
                            spec,
                        });
                    }
                }
                continue;
            }
            for bspec in leaf.component.bound_derived_specs() {
                if !seen_derived.insert(bspec.full_name.clone()) {
                    continue;
                }
                let mut param_indices = Vec::with_capacity(bspec.param_names.len());
                let mut ok = true;
                for pname in &bspec.param_names {
                    if let Some(pi) = mapping.index_of(pname) {
                        param_indices.push(pi);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    derived_specs.push(CompiledDerivedSpec {
                        full_name: bspec.full_name,
                        param_indices,
                        spec: bspec.spec,
                    });
                }
            }
        }

        Ok(Self {
            source_model: model.clone(),
            source_params: params.clone(),
            mapping,
            leaves,
            ops,
            n_regs: max_regs.max(1),
            max_leaf_params: max_leaf_params.max(1),
            is_additive,
            derived_specs,
        })
    }

    /// Clone this compiled tape with all free-parameter transforms replaced by
    /// [`crate::params::BoundTransform::Unconstrained`] and `initial_phi` set to `phi_phys`.
    ///
    /// Avoids re-traversing the model DAG, rebuilding `ParamMapping`, and re-resolving
    /// derived specs when computing unconstrained physical-space covariance reports.
    pub(crate) fn with_unbounded_free_params(&self, phi_phys: Vec<f64>) -> Self {
        let mut cloned = self.clone();
        for role in &mut cloned.mapping.roles {
            if let crate::params::ParamRole::Free { transform, .. } = role {
                *transform = crate::params::BoundTransform::Unconstrained;
            }
        }
        cloned.mapping.initial_phi = phi_phys;
        cloned
    }

    /// Number of free (optimized) latent parameters `phi`.
    #[inline]
    pub const fn n_free(&self) -> usize {
        self.mapping.n_free()
    }

    /// Total number of model parameters (free, fixed, and tied).
    #[inline]
    pub const fn n_total_params(&self) -> usize {
        self.mapping.n_total()
    }

    /// Initial unconstrained latent parameter vector `phi` derived from the source [`Parameters`].
    #[inline]
    pub fn initial_phi(&self) -> &[f64] {
        self.mapping.initial_phi()
    }

    /// Return `true` if the top-level model expression is purely additive/subtractive over leaves.
    #[inline]
    pub const fn is_additive(&self) -> bool {
        self.is_additive
    }

    /// True if the overall compiled expression is affine/linear in `param_idx`
    /// (tracking transitive linear ties and checking every additive, subtractive,
    /// multiplicative, and divisive operation along the tape).
    pub fn is_linear_param(&self, param_idx: usize) -> bool {
        self.is_jointly_linear(&[param_idx])
    }

    /// Collect all bound derived quantity specifications exposed by leaves of this compiled model
    /// (including nested sub-models inside [`Model::convolve`](crate::expr::Model::convolve),
    /// [`Model::integrate_bins`](crate::expr::Model::integrate_bins), and
    /// [`Model::warp_x`](crate::expr::Model::warp_x)).
    pub(crate) fn all_bound_derived_specs(&self) -> Vec<crate::component::BoundDerivedSpec> {
        let mut out: Vec<crate::component::BoundDerivedSpec> = Vec::new();
        for leaf in &self.leaves {
            for item in leaf.component.bound_derived_specs() {
                if !out.iter().any(|d| d.full_name == item.full_name) {
                    out.push(item);
                }
            }
        }
        out
    }

    /// Evaluate all bound derived quantities and their delta-method $1\sigma$ standard errors
    /// against physical parameter vector `theta` and `covariance`.
    pub(crate) fn compute_derived_values(
        &self,
        theta: &[f64],
        covariance: &nalgebra::DMatrix<f64>,
    ) -> std::collections::BTreeMap<String, crate::report::DerivedValue> {
        let mut derived = std::collections::BTreeMap::new();
        if self.derived_specs.is_empty() {
            return derived;
        }
        let mut local_vals = Vec::new();
        let mut local_grad = Vec::new();
        for bspec in &self.derived_specs {
            let k = bspec.param_indices.len();
            local_vals.resize(k, 0.0);
            local_grad.resize(k, 0.0);
            for (slot, &pi) in bspec.param_indices.iter().enumerate() {
                local_vals[slot] = theta[pi];
            }
            let val = (bspec.spec.eval)(&local_vals);
            local_grad.fill(0.0);
            (bspec.spec.grad)(&local_vals, &mut local_grad);
            let mut var_g = 0.0_f64;
            for a in 0..k {
                let pa = bspec.param_indices[a];
                for b in 0..k {
                    let pb = bspec.param_indices[b];
                    var_g += (local_grad[a] * local_grad[b]) * covariance[(pa, pb)];
                }
            }
            derived.insert(
                bspec.full_name.clone(),
                crate::report::DerivedValue {
                    value: val,
                    stderr: var_g.max(0.0).sqrt(),
                },
            );
        }
        derived
    }

    /// Convert a component [`DerivedId`](crate::params::DerivedId) (or derived quantity name)
    /// into a differentiable [`Tie`](crate::params::Tie) backed by the component's analytical
    /// `DerivedSpec` evaluator and gradient, suitable for
    /// [`FitReport::profile_derived_interval`](crate::report::FitReport::profile_derived_interval),
    /// [`FitReport::eval_derived`](crate::report::FitReport::eval_derived), and
    /// [`McmcChain::eval_derived`](crate::mcmc::McmcChain::eval_derived).
    pub fn derived_tie(&self, key: impl crate::params::ParamKey) -> Result<crate::params::Tie> {
        #[derive(Debug)]
        struct DerivedSpecTieKernel {
            spec: crate::component::DerivedSpec,
        }

        impl crate::params::ScalarTieKernel for DerivedSpecTieKernel {
            fn eval_f64(&self, args: &[f64]) -> f64 {
                (self.spec.eval)(args)
            }

            fn eval_dual(&self, args: &[Dual]) -> Dual {
                let k = args.len();
                let mut vals = vec![0.0_f64; k];
                for (i, d) in args.iter().enumerate() {
                    vals[i] = d.re;
                }
                let val = (self.spec.eval)(&vals);
                let mut grad = vec![0.0_f64; k];
                (self.spec.grad)(&vals, &mut grad);
                let mut eps = 0.0_f64;
                for (g, d) in grad.iter().zip(args.iter()) {
                    eps += g * d.eps;
                }
                Dual::new(val, eps)
            }

            fn eval_jet2(&self, args: &[Jet2]) -> Jet2 {
                let k = args.len();
                let mut vals = vec![0.0_f64; k];
                let mut v1_norm_sq = 0.0_f64;
                let mut scale = 1.0_f64;
                for (i, j) in args.iter().enumerate() {
                    vals[i] = j.val;
                    v1_norm_sq += j.d1 * j.d1;
                    scale = scale.max(j.val.abs());
                }
                let val = (self.spec.eval)(&vals);
                let mut grad0 = vec![0.0_f64; k];
                (self.spec.grad)(&vals, &mut grad0);
                let mut d1 = 0.0_f64;
                let mut grad_dot_d2 = 0.0_f64;
                for (g, j) in grad0.iter().zip(args.iter()) {
                    d1 += g * j.d1;
                    grad_dot_d2 += g * j.d2;
                }
                let v1_norm = v1_norm_sq.sqrt();
                let hvv = if v1_norm > 1e-30 {
                    let h = (f64::EPSILON.cbrt() * scale) / v1_norm;
                    let mut vp = vec![0.0_f64; k];
                    let mut vm = vec![0.0_f64; k];
                    for i in 0..k {
                        vp[i] = h * args[i].d1 + vals[i];
                        vm[i] = (-h) * args[i].d1 + vals[i];
                    }
                    let mut gp = vec![0.0_f64; k];
                    let mut gm = vec![0.0_f64; k];
                    (self.spec.grad)(&vp, &mut gp);
                    (self.spec.grad)(&vm, &mut gm);
                    let mut acc = 0.0_f64;
                    for i in 0..k {
                        acc += ((gp[i] - gm[i]) / (2.0 * h)) * args[i].d1;
                    }
                    acc
                } else {
                    0.0
                };
                Jet2::new(val, d1, hvv + grad_dot_d2)
            }
        }

        let target = key.as_param_name();
        let found = self
            .all_bound_derived_specs()
            .into_iter()
            .find(|d| d.full_name == target)
            .ok_or_else(|| FitError::UnknownParameter(target.to_owned()))?;
        Ok(crate::params::Tie::expr(
            found.param_names,
            DerivedSpecTieKernel { spec: found.spec },
        ))
    }

    /// True if the overall compiled expression is **jointly** affine/linear in all
    /// parameters in `param_indices` (no two parameters in the set multiply each other,
    /// none appear in a denominator, and none enter a nonlinear parameter or nonlinear tie).
    pub(crate) fn is_jointly_linear(&self, param_indices: &[usize]) -> bool {
        if param_indices.is_empty() {
            return false;
        }
        let n_total = self.mapping.n_total();
        let mut reachable = vec![false; n_total];
        for &param_idx in param_indices {
            if param_idx >= n_total {
                return false;
            }
            if matches!(
                self.mapping.roles[param_idx],
                ParamRole::Tied(CompiledTie::Nonlinear { .. })
            ) {
                return false;
            }
            reachable[param_idx] = true;
        }
        // Trace forward reachability through parameter ties.
        for &idx in &self.mapping.eval_order {
            if let ParamRole::Tied(tie) = &self.mapping.roles[idx] {
                match tie {
                    CompiledTie::Linear { terms, .. } => {
                        if terms.iter().any(|&(ti, c)| c != 0.0 && reachable[ti]) {
                            reachable[idx] = true;
                        }
                    }
                    CompiledTie::Nonlinear { inputs, .. } => {
                        if inputs.iter().any(|&ti| reachable[ti]) {
                            return false;
                        }
                    }
                }
            }
        }

        // Propagate (depends_on_set, is_jointly_linear_in_set) through the register stack.
        let mut reg_dep = vec![false; self.n_regs];
        let mut reg_lin = vec![true; self.n_regs];
        for &op in &self.ops {
            match op {
                TapeOp::Leaf { leaf_idx, dst_reg } => {
                    let leaf = &self.leaves[leaf_idx];
                    let mut active_slots = Vec::new();
                    for (slot, &pi) in leaf.param_indices.iter().enumerate() {
                        if reachable[pi] {
                            active_slots.push(slot);
                        }
                    }
                    let dep = !active_slots.is_empty();
                    let lin = !dep
                        || leaf
                            .component
                            .are_local_params_jointly_linear(&active_slots);
                    reg_dep[dst_reg] = dep;
                    reg_lin[dst_reg] = lin;
                }
                TapeOp::Neg { .. } => {}
                TapeOp::Copy { src_reg, dst_reg } => {
                    reg_dep[dst_reg] = reg_dep[src_reg];
                    reg_lin[dst_reg] = reg_lin[src_reg];
                }
                TapeOp::Binary {
                    op,
                    lhs_reg,
                    rhs_reg,
                } => {
                    let dl = reg_dep[lhs_reg];
                    let dr = reg_dep[rhs_reg];
                    let ll = reg_lin[lhs_reg];
                    let lr = reg_lin[rhs_reg];
                    let (dep, lin) = match op {
                        BinaryOp::Add | BinaryOp::Sub => (dl || dr, ll && lr),
                        BinaryOp::Mul => {
                            // Jointly linear iff at most one operand depends on the set and it is linear.
                            let ok = if dl && dr {
                                false
                            } else if dl {
                                ll
                            } else if dr {
                                lr
                            } else {
                                true
                            };
                            (dl || dr, ok)
                        }
                        BinaryOp::Div => {
                            // Jointly linear iff denominator does not depend on the set and numerator is linear.
                            let ok = !dr && ll;
                            (dl || dr, ok)
                        }
                    };
                    reg_dep[lhs_reg] = dep;
                    reg_lin[lhs_reg] = lin;
                }
            }
        }

        reg_dep[0] && reg_lin[0]
    }

    /// Source [`Parameters`] snapshot used when compiling this tape.
    #[inline]
    pub const fn source_params(&self) -> &Parameters {
        &self.source_params
    }

    /// Return a cloned [`CompiledModel`] with its initial latent vector updated to `phi`
    /// and its `source_params` values synchronized to the decoded physical parameters.
    pub fn with_initial_phi(&self, phi: &[f64]) -> Result<Self> {
        self.validate_phi(phi)?;
        let mut cloned = self.clone();
        cloned.mapping.initial_phi.copy_from_slice(phi);
        let mut theta = vec![0.0_f64; self.n_total_params()];
        let mut tie_scratch = vec![0.0_f64; self.mapping.max_tie_arity.max(1)];
        self.mapping.decode_values(phi, &mut theta, &mut tie_scratch);
        for (idx, name) in self.mapping.names.iter().enumerate() {
            if let Ok(entry) = cloned.source_params.get_mut(name.as_str()) {
                entry.value = theta[idx];
            }
        }
        Ok(cloned)
    }

    const fn validate_phi(&self, phi: &[f64]) -> Result<()> {
        if phi.len() != self.n_free() {
            return Err(FitError::LengthMismatch {
                field: "phi",
                expected: self.n_free(),
                got: phi.len(),
            });
        }
        Ok(())
    }

    /// Compiled [`ParamMapping`] translating between latent `phi` and physical `theta`.
    #[inline]
    pub const fn mapping(&self) -> &ParamMapping {
        &self.mapping
    }

    /// Evaluate the compiled model at `x` for latent vector `phi` with **zero heap allocations**.
    ///
    /// Returns a slice `&[f64]` of length `x.len()` borrowed from `scratch`.
    pub fn eval<'s>(
        &self,
        scratch: &'s mut EvalScratch,
        x: &[X],
        phi: &[f64],
    ) -> Result<&'s [f64]> {
        self.validate_phi(phi)?;
        let m = x.len();
        scratch.ensure_len(self, m);
        self.mapping
            .decode_values(phi, &mut scratch.theta, &mut scratch.tie_f64);

        for &op in &self.ops {
            match op {
                TapeOp::Leaf { leaf_idx, dst_reg } => {
                    let leaf = &self.leaves[leaf_idx];
                    let k = leaf.param_indices.len();
                    for (slot, &pi) in leaf.param_indices.iter().enumerate() {
                        scratch.local_params[slot] = scratch.theta[pi];
                    }
                    let dst = &mut scratch.reg_vals[dst_reg * m..(dst_reg + 1) * m];
                    leaf.component
                        .eval_into(x, &scratch.local_params[..k], dst);
                }
                TapeOp::Neg { reg } => {
                    let dst = &mut scratch.reg_vals[reg * m..(reg + 1) * m];
                    for v in dst.iter_mut() {
                        *v = -*v;
                    }
                }
                TapeOp::Copy { src_reg, dst_reg } => {
                    if src_reg != dst_reg {
                        scratch
                            .reg_vals
                            .copy_within(src_reg * m..(src_reg + 1) * m, dst_reg * m);
                    }
                }
                TapeOp::Binary {
                    op,
                    lhs_reg,
                    rhs_reg,
                } => {
                    // Register stack guarantees lhs_reg < rhs_reg.
                    let (left_part, right_part) = scratch.reg_vals.split_at_mut(rhs_reg * m);
                    let u = &mut left_part[lhs_reg * m..(lhs_reg + 1) * m];
                    let v = &right_part[..m];
                    match op {
                        BinaryOp::Add => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui += vi;
                            }
                        }
                        BinaryOp::Sub => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui -= vi;
                            }
                        }
                        BinaryOp::Mul => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui *= vi;
                            }
                        }
                        BinaryOp::Div => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui /= vi;
                            }
                        }
                    }
                }
            }
        }

        let out = &scratch.reg_vals[..m];
        if out.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteEvaluation);
        }
        Ok(out)
    }

    /// Evaluate both model values `(&[f64], len = m)` AND the column-major
    /// Jacobian w.r.t. free latent parameters `(&[f64], len = m * n_free)`
    /// with **zero heap allocations**.
    pub fn eval_and_jacobian<'s>(
        &self,
        scratch: &'s mut EvalScratch,
        x: &[X],
        phi: &[f64],
    ) -> Result<(&'s [f64], &'s [f64])> {
        self.validate_phi(phi)?;
        let m = x.len();
        let n_free = self.n_free();
        let n_total = self.n_total_params();
        scratch.ensure_len(self, m);

        self.mapping.decode_values_and_jacobian(
            phi,
            &mut scratch.theta,
            &mut scratch.m_jac,
            &mut scratch.tie_dual,
        );

        let reg_j_stride = m * n_free;

        for &op in &self.ops {
            match op {
                TapeOp::Leaf { leaf_idx, dst_reg } => {
                    let leaf = &self.leaves[leaf_idx];
                    let k = leaf.param_indices.len();
                    for (slot, &pi) in leaf.param_indices.iter().enumerate() {
                        scratch.local_params[slot] = scratch.theta[pi];
                    }
                    let dst_v = &mut scratch.reg_vals[dst_reg * m..(dst_reg + 1) * m];
                    let analytic = leaf.component.eval_and_jacobian_into(
                        x,
                        &scratch.local_params[..k],
                        dst_v,
                        &mut scratch.local_jac[..k * m],
                    );
                    if !analytic {
                        // Central finite-difference fallback (zero alloc using scratch.fd_tmp)
                        leaf.component
                            .eval_into(x, &scratch.local_params[..k], dst_v);
                        let eps = f64::EPSILON.cbrt(); // optimal central-diff step (~6e-6)
                        for l in 0..k {
                            let p0 = scratch.local_params[l];
                            let h = eps * p0.abs().max(1.0);
                            scratch.local_params[l] = p0 + h;
                            leaf.component.eval_into(
                                x,
                                &scratch.local_params[..k],
                                &mut scratch.fd_plus[..m],
                            );
                            scratch.local_params[l] = p0 - h;
                            leaf.component.eval_into(
                                x,
                                &scratch.local_params[..k],
                                &mut scratch.fd_minus[..m],
                            );
                            scratch.local_params[l] = p0;
                            let inv_2h = 0.5 / h;
                            let jcol = &mut scratch.local_jac[l * m..(l + 1) * m];
                            for ((jc, &fp), &fm) in jcol
                                .iter_mut()
                                .zip(scratch.fd_plus[..m].iter())
                                .zip(scratch.fd_minus[..m].iter())
                            {
                                *jc = (fp - fm) * inv_2h;
                            }
                        }
                    }

                    // Project local Jacobian (m x k) through M (n_total x n_free) -> dst_j (m x n_free)
                    let dst_j = &mut scratch.reg_jacs[dst_reg * reg_j_stride..(dst_reg + 1) * reg_j_stride];
                    dst_j.fill(0.0);
                    for f in 0..n_free {
                        let m_col_off = f * n_total;
                        let dst_col = &mut dst_j[f * m..(f + 1) * m];
                        for (l, &pi) in leaf.param_indices.iter().enumerate() {
                            let coeff = scratch.m_jac[m_col_off + pi];
                            if coeff != 0.0 {
                                let src_col = &scratch.local_jac[l * m..(l + 1) * m];
                                for (dj, &sj) in dst_col.iter_mut().zip(src_col.iter()) {
                                    *dj += coeff * sj;
                                }
                            }
                        }
                    }
                }
                TapeOp::Neg { reg } => {
                    for v in &mut scratch.reg_vals[reg * m..(reg + 1) * m] {
                        *v = -*v;
                    }
                    for j in &mut scratch.reg_jacs[reg * reg_j_stride..(reg + 1) * reg_j_stride] {
                        *j = -*j;
                    }
                }
                TapeOp::Copy { src_reg, dst_reg } => {
                    if src_reg != dst_reg {
                        scratch
                            .reg_vals
                            .copy_within(src_reg * m..(src_reg + 1) * m, dst_reg * m);
                        scratch.reg_jacs.copy_within(
                            src_reg * reg_j_stride..(src_reg + 1) * reg_j_stride,
                            dst_reg * reg_j_stride,
                        );
                    }
                }
                TapeOp::Binary {
                    op,
                    lhs_reg,
                    rhs_reg,
                } => {
                    let (v_left, v_right) = scratch.reg_vals.split_at_mut(rhs_reg * m);
                    let u = &mut v_left[lhs_reg * m..(lhs_reg + 1) * m];
                    let v = &v_right[..m];

                    let (j_left, j_right) =
                        scratch.reg_jacs.split_at_mut(rhs_reg * reg_j_stride);
                    let ju = &mut j_left[lhs_reg * reg_j_stride..(lhs_reg + 1) * reg_j_stride];
                    let jv = &j_right[..reg_j_stride];

                    match op {
                        BinaryOp::Add => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui += vi;
                            }
                            for (jui, &jvi) in ju.iter_mut().zip(jv.iter()) {
                                *jui += jvi;
                            }
                        }
                        BinaryOp::Sub => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui -= vi;
                            }
                            for (jui, &jvi) in ju.iter_mut().zip(jv.iter()) {
                                *jui -= jvi;
                            }
                        }
                        BinaryOp::Mul => {
                            for f in 0..n_free {
                                let col_u = &mut ju[f * m..(f + 1) * m];
                                let col_v = &jv[f * m..(f + 1) * m];
                                for (((jui, &jvi), &ui), &vi) in col_u
                                    .iter_mut()
                                    .zip(col_v.iter())
                                    .zip(u.iter())
                                    .zip(v.iter())
                                {
                                    *jui = vi * *jui + ui * jvi;
                                }
                            }
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui *= vi;
                            }
                        }
                        BinaryOp::Div => {
                            for f in 0..n_free {
                                let col_u = &mut ju[f * m..(f + 1) * m];
                                let col_v = &jv[f * m..(f + 1) * m];
                                for (((jui, &jvi), &ui), &vi) in col_u
                                    .iter_mut()
                                    .zip(col_v.iter())
                                    .zip(u.iter())
                                    .zip(v.iter())
                                {
                                    let q = ui / vi;
                                    *jui = (q * -jvi + *jui) / vi;
                                }
                            }
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui /= vi;
                            }
                        }
                    }
                }
            }
        }

        let vals = &scratch.reg_vals[..m];
        let jac = &scratch.reg_jacs[..reg_j_stride];
        if vals.iter().any(|v| !v.is_finite()) || jac.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteEvaluation);
        }
        Ok((vals, jac))
    }

    /// Evaluate the exact directional second derivative $f_{vv}$ along latent
    /// velocity `velocity` using [`Jet2`] propagation (for Geodesic Acceleration)
    /// with **zero heap allocations**.
    ///
    /// Returns `Ok(Some(f_vv))` when all leaves support `Jet2`, or `Ok(None)` if
    /// any black-box leaf does not implement `eval_jet2_into` (callers can fall
    /// back to directional finite differences).
    pub fn eval_directional_d2<'s>(
        &self,
        scratch: &'s mut EvalScratch,
        x: &[X],
        phi: &[f64],
        velocity: &[f64],
    ) -> Result<Option<&'s [f64]>> {
        self.validate_phi(phi)?;
        if velocity.len() != self.n_free() {
            return Err(FitError::LengthMismatch {
                field: "velocity",
                expected: self.n_free(),
                got: velocity.len(),
            });
        }
        let m = x.len();
        scratch.ensure_len(self, m);

        self.mapping.decode_jet2(
            phi,
            velocity,
            &mut scratch.param_jets,
            &mut scratch.tie_jet,
        );

        if !self.run_jet2_tape(scratch, x) {
            return Ok(None);
        }

        for (slot, jet) in scratch.fd_plus[..m]
            .iter_mut()
            .zip(scratch.reg_jets[..m].iter())
        {
            if !jet.val.is_finite() || !jet.d1.is_finite() || !jet.d2.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            *slot = jet.d2;
        }
        Ok(Some(&scratch.fd_plus[..m]))
    }

    /// Evaluate full [`Jet2`] outputs across `x` when `self` was compiled with unconstrained,
    /// untied free parameters (used by composite operators `Convolve1D`, `IntegrateBins`, `WarpX`).
    pub(crate) fn eval_unconstrained_jets<'s>(
        &self,
        scratch: &'s mut EvalScratch,
        x: &[X],
        free_jets: &[Jet2],
    ) -> Option<&'s [Jet2]> {
        if free_jets.len() != self.n_free() {
            return None;
        }
        let m = x.len();
        scratch.ensure_len(self, m);
        for (idx, role) in self.mapping.roles.iter().enumerate() {
            match *role {
                ParamRole::Free { free_idx, .. } => {
                    scratch.param_jets[idx] = free_jets[free_idx];
                }
                ParamRole::Fixed(v) => {
                    scratch.param_jets[idx] = Jet2::constant(v);
                }
                ParamRole::Tied(_) => return None,
            }
        }
        if !self.run_jet2_tape(scratch, x) {
            return None;
        }
        let out = &scratch.reg_jets[..m];
        if out
            .iter()
            .any(|j| !j.val.is_finite() || !j.d1.is_finite() || !j.d2.is_finite())
        {
            return None;
        }
        Some(out)
    }

    fn run_jet2_tape(&self, scratch: &mut EvalScratch, x: &[X]) -> bool {
        let m = x.len();
        for &op in &self.ops {
            match op {
                TapeOp::Leaf { leaf_idx, dst_reg } => {
                    let leaf = &self.leaves[leaf_idx];
                    let k = leaf.param_indices.len();
                    for (slot, &pi) in leaf.param_indices.iter().enumerate() {
                        scratch.local_jets[slot] = scratch.param_jets[pi];
                    }
                    let dst = &mut scratch.reg_jets[dst_reg * m..(dst_reg + 1) * m];
                    if !leaf
                        .component
                        .eval_jet2_into(x, &scratch.local_jets[..k], dst)
                    {
                        return false;
                    }
                }
                TapeOp::Neg { reg } => {
                    for v in &mut scratch.reg_jets[reg * m..(reg + 1) * m] {
                        *v = -*v;
                    }
                }
                TapeOp::Copy { src_reg, dst_reg } => {
                    if src_reg != dst_reg {
                        scratch
                            .reg_jets
                            .copy_within(src_reg * m..(src_reg + 1) * m, dst_reg * m);
                    }
                }
                TapeOp::Binary {
                    op,
                    lhs_reg,
                    rhs_reg,
                } => {
                    let (left, right) = scratch.reg_jets.split_at_mut(rhs_reg * m);
                    let u = &mut left[lhs_reg * m..(lhs_reg + 1) * m];
                    let v = &right[..m];
                    match op {
                        BinaryOp::Add => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui += vi;
                            }
                        }
                        BinaryOp::Sub => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui -= vi;
                            }
                        }
                        BinaryOp::Mul => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui *= vi;
                            }
                        }
                        BinaryOp::Div => {
                            for (ui, &vi) in u.iter_mut().zip(v.iter()) {
                                *ui /= vi;
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// Evaluate every leaf component individually at `x` for latent vector `phi`.
    ///
    /// Keys use each component's `prefix()` (or `{kind_name}_{idx}` when empty);
    /// if two components share the same non-empty prefix, colliding keys are
    /// disambiguated as `{prefix}{kind_name}_{idx}`.
    pub fn eval_components(
        &self,
        scratch: &mut EvalScratch,
        x: &[X],
        phi: &[f64],
    ) -> Result<BTreeMap<String, Vec<f64>>> {
        self.validate_phi(phi)?;
        let m = x.len();
        scratch.ensure_len(self, m);
        self.mapping
            .decode_values(phi, &mut scratch.theta, &mut scratch.tie_f64);

        let mut out = BTreeMap::new();
        for (idx, leaf) in self.leaves.iter().enumerate() {
            let k = leaf.param_indices.len();
            for (slot, &pi) in leaf.param_indices.iter().enumerate() {
                scratch.local_params[slot] = scratch.theta[pi];
            }
            let mut buf = vec![0.0_f64; m];
            leaf.component
                .eval_into(x, &scratch.local_params[..k], &mut buf);
            if buf.iter().any(|v| !v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }
            let base_key = if leaf.component.prefix().is_empty() {
                format!("{}_{idx}", leaf.component.kind_name())
            } else {
                leaf.component.prefix().to_owned()
            };
            let key = if out.contains_key(&base_key) {
                format!("{base_key}{}_{idx}", leaf.component.kind_name())
            } else {
                base_key
            };
            out.insert(key, buf);
        }
        Ok(out)
    }
}

impl CompiledModel<f64> {
    /// Evaluate the coordinate derivative $\frac{\partial f}{\partial x}(x; \boldsymbol{\theta})$
    /// at `x` into `df_dx_out` (`len == x.len()`), using exact analytical coordinate derivatives
    /// on components implementing [`Component::eval_x_deriv_into`]
    /// (such as [`BSpline`](crate::models::BSpline) and PCHIP [`FixedCurve`](crate::component::FixedCurve))
    /// and 4th-order Richardson central differences on general smooth leaves.
    pub fn eval_x_deriv(
        &self,
        scratch: &mut EvalScratch,
        x: &[f64],
        phi: &[f64],
        df_dx_out: &mut [f64],
    ) -> Result<()> {
        self.eval_df_du(scratch, x, phi, df_dx_out)
    }

    /// Evaluate `df/du` at `u` alongside `f(u)` into `df_du_out` (`len == u.len()`).
    pub(crate) fn eval_df_du(
        &self,
        scratch: &mut EvalScratch,
        u: &[f64],
        phi: &[f64],
        df_du_out: &mut [f64],
    ) -> Result<()> {
        let m = u.len();
        if m == 0 {
            return Ok(());
        }
        // Single-leaf analytical fast path (e.g. FixedCurve::from_xy PCHIP where piecewise knots exist!)
        if self.leaves.len() == 1
            && self.ops.len() == 1
            && matches!(self.ops[0], TapeOp::Leaf { leaf_idx: 0, dst_reg: 0 })
        {
            scratch.ensure_len(self, m);
            self.mapping
                .decode_values(phi, &mut scratch.theta, &mut scratch.tie_f64);
            let leaf = &self.leaves[0];
            let k = leaf.param_indices.len();
            for (slot, &pi) in leaf.param_indices.iter().enumerate() {
                scratch.local_params[slot] = scratch.theta[pi];
            }
            if leaf.component.eval_x_deriv_into(
                u,
                &scratch.local_params[..k],
                &mut scratch.reg_vals[..m],
                df_du_out,
            ) {
                if df_du_out.iter().any(|v| !v.is_finite()) {
                    return Err(FitError::NonFiniteEvaluation);
                }
                return Ok(());
            }
        }

        // General tape: propagate (val, df/du) through all tape registers so mixed expressions
        // combining PCHIP FixedCurve templates and smooth models remain knot-exact!
        scratch.ensure_len(self, m);
        scratch.df_du_reg_d.resize(self.n_regs * m, 0.0);
        scratch.df_du_reg_d[..self.n_regs * m].fill(0.0);
        scratch.df_du_u_p1.resize(m, 0.0);
        scratch.df_du_u_m1.resize(m, 0.0);
        scratch.df_du_u_p2.resize(m, 0.0);
        scratch.df_du_u_m2.resize(m, 0.0);
        scratch.df_du_hs.resize(m, 0.0);
        scratch.df_du_fp1.resize(m, 0.0);
        scratch.df_du_fm1.resize(m, 0.0);
        scratch.df_du_fp2.resize(m, 0.0);
        scratch.df_du_fm2.resize(m, 0.0);

        let u_min = u.iter().copied().fold(f64::INFINITY, f64::min);
        let u_max = u.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span_scale = if u_min.is_finite() && u_max.is_finite() && u_max > u_min {
            (u_max - u_min) / (m.max(1) as f64)
        } else {
            0.0
        };
        let eps4 = f64::EPSILON.powf(0.2); // ~7.4e-4 optimal 4-point O(h^4) step
        for i in 0..m {
            let base = if span_scale > 0.0 {
                u[i].abs().max(span_scale)
            } else if u[i] != 0.0 {
                u[i].abs()
            } else {
                1.0
            };
            let h = eps4 * base.max(1e-30);
            scratch.df_du_hs[i] = h;
            scratch.df_du_u_p1[i] = u[i] + h;
            scratch.df_du_u_m1[i] = u[i] - h;
            scratch.df_du_u_p2[i] = 2.0f64 * h + u[i];
            scratch.df_du_u_m2[i] = (-2.0f64) * h + u[i];
        }

        self.mapping
            .decode_values(phi, &mut scratch.theta, &mut scratch.tie_f64);

        for &op in &self.ops {
            match op {
                TapeOp::Leaf { leaf_idx, dst_reg } => {
                    let leaf = &self.leaves[leaf_idx];
                    let k = leaf.param_indices.len();
                    for (slot, &pi) in leaf.param_indices.iter().enumerate() {
                        scratch.local_params[slot] = scratch.theta[pi];
                    }
                    let dst_v = &mut scratch.reg_vals[dst_reg * m..(dst_reg + 1) * m];
                    let dst_d = &mut scratch.df_du_reg_d[dst_reg * m..(dst_reg + 1) * m];
                    if !leaf.component.eval_x_deriv_into(
                        u,
                        &scratch.local_params[..k],
                        dst_v,
                        dst_d,
                    ) {
                        let lp = &scratch.local_params[..k];
                        let u_p1 = &scratch.df_du_u_p1[..m];
                        let u_m1 = &scratch.df_du_u_m1[..m];
                        let u_p2 = &scratch.df_du_u_p2[..m];
                        let u_m2 = &scratch.df_du_u_m2[..m];
                        let hs = &scratch.df_du_hs[..m];
                        let fp1 = &mut scratch.df_du_fp1[..m];
                        let fm1 = &mut scratch.df_du_fm1[..m];
                        let fp2 = &mut scratch.df_du_fp2[..m];
                        let fm2 = &mut scratch.df_du_fm2[..m];
                        leaf.component.eval_into(u, lp, dst_v);
                        leaf.component.eval_into(u_p1, lp, fp1);
                        leaf.component.eval_into(u_m1, lp, fm1);
                        leaf.component.eval_into(u_p2, lp, fp2);
                        leaf.component.eval_into(u_m2, lp, fm2);
                        for i in 0..m {
                            // 4th-order Richardson stencil: (-f(+2h) + 8 f(+h) - 8 f(-h) + f(-2h)) / (12 h)
                            let d4 = (8.0f64 * (fp1[i] - fm1[i]) + fm2[i] - fp2[i])
                                / (12.0 * hs[i]);
                            dst_d[i] = if d4.is_finite() {
                                d4
                            } else {
                                (fp1[i] - fm1[i]) / (2.0 * hs[i])
                            };
                        }
                    }
                }
                TapeOp::Neg { reg } => {
                    for v in &mut scratch.reg_vals[reg * m..(reg + 1) * m] {
                        *v = -*v;
                    }
                    for d in &mut scratch.df_du_reg_d[reg * m..(reg + 1) * m] {
                        *d = -*d;
                    }
                }
                TapeOp::Copy { src_reg, dst_reg } => {
                    if src_reg != dst_reg {
                        scratch
                            .reg_vals
                            .copy_within(src_reg * m..(src_reg + 1) * m, dst_reg * m);
                        scratch
                            .df_du_reg_d
                            .copy_within(src_reg * m..(src_reg + 1) * m, dst_reg * m);
                    }
                }
                TapeOp::Binary {
                    op,
                    lhs_reg,
                    rhs_reg,
                } => {
                    let (vl, vr) = scratch.reg_vals.split_at_mut(rhs_reg * m);
                    let u_v = &mut vl[lhs_reg * m..(lhs_reg + 1) * m];
                    let v_v = &vr[..m];
                    let (dl, dr) = scratch.df_du_reg_d.split_at_mut(rhs_reg * m);
                    let u_d = &mut dl[lhs_reg * m..(lhs_reg + 1) * m];
                    let v_d = &dr[..m];
                    match op {
                        BinaryOp::Add => {
                            for i in 0..m {
                                u_v[i] += v_v[i];
                                u_d[i] += v_d[i];
                            }
                        }
                        BinaryOp::Sub => {
                            for i in 0..m {
                                u_v[i] -= v_v[i];
                                u_d[i] -= v_d[i];
                            }
                        }
                        BinaryOp::Mul => {
                            for i in 0..m {
                                u_d[i] = u_d[i] * v_v[i] + u_v[i] * v_d[i];
                                u_v[i] *= v_v[i];
                            }
                        }
                        BinaryOp::Div => {
                            for i in 0..m {
                                let q = u_v[i] / v_v[i];
                                u_d[i] = (q * -v_d[i] + u_d[i]) / v_v[i];
                                u_v[i] = q;
                            }
                        }
                    }
                }
            }
        }
        df_du_out.copy_from_slice(&scratch.df_du_reg_d[..m]);
        if df_du_out.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteEvaluation);
        }
        Ok(())
    }
}

fn count_expr_nodes<X: Copy + Send + Sync + 'static>(
    node: &Arc<ExprNode<X>>,
    counts: &mut HashMap<usize, usize>,
) {
    let ptr = Arc::as_ptr(node) as usize;
    let entry = counts.entry(ptr).or_insert(0);
    *entry += 1;
    if *entry > 1 {
        // Already traversed this shared subtree once.
        return;
    }
    match node.as_ref() {
        ExprNode::Leaf(_) => {}
        ExprNode::Neg(inner) => count_expr_nodes(inner, counts),
        ExprNode::Binary { lhs, rhs, .. } => {
            count_expr_nodes(lhs, counts);
            count_expr_nodes(rhs, counts);
        }
    }
}

struct EmitCtx<'a, X: Copy + Send + Sync + 'static> {
    mapping: &'a ParamMapping,
    leaves: &'a mut Vec<CompiledLeaf<X>>,
    ops: &'a mut Vec<TapeOp>,
    stack_top: &'a mut usize,
    max_regs: &'a mut usize,
    max_leaf_params: &'a mut usize,
    is_additive: &'a mut bool,
    cse_slots: &'a HashMap<usize, usize>,
    cse_computed: &'a mut HashMap<usize, bool>,
}

fn emit_node<X: Copy + Send + Sync + 'static>(
    node: &Arc<ExprNode<X>>,
    ctx: &mut EmitCtx<'_, X>,
) -> Result<()> {
    let ptr = Arc::as_ptr(node) as usize;
    if let Some(&cache_reg) = ctx.cse_slots.get(&ptr)
        && ctx.cse_computed.get(&ptr).copied().unwrap_or(false)
    {
        let dst_reg = *ctx.stack_top;
        *ctx.stack_top += 1;
        *ctx.max_regs = (*ctx.max_regs).max(*ctx.stack_top);
        ctx.ops.push(TapeOp::Copy {
            src_reg: cache_reg,
            dst_reg,
        });
        return Ok(());
    }

    match node.as_ref() {
        ExprNode::Leaf(comp) => {
            let prefix = comp.prefix();
            let specs = comp.param_specs();
            let mut param_indices = Vec::with_capacity(specs.len());
            for spec in specs {
                let full = format!("{prefix}{}", spec.name);
                let idx = ctx
                    .mapping
                    .index_of(&full)
                    .ok_or(FitError::UnknownParameter(full))?;
                param_indices.push(idx);
            }
            *ctx.max_leaf_params = (*ctx.max_leaf_params).max(param_indices.len());
            let leaf_idx = ctx.leaves.len();
            ctx.leaves.push(CompiledLeaf {
                component: Arc::clone(comp),
                param_indices,
            });
            let dst_reg = *ctx.stack_top;
            *ctx.stack_top += 1;
            *ctx.max_regs = (*ctx.max_regs).max(*ctx.stack_top);
            ctx.ops.push(TapeOp::Leaf { leaf_idx, dst_reg });
        }
        ExprNode::Neg(inner) => {
            emit_node(inner, ctx)?;
            let reg = *ctx.stack_top - 1;
            ctx.ops.push(TapeOp::Neg { reg });
        }
        ExprNode::Binary { op, lhs, rhs } => {
            if matches!(op, BinaryOp::Mul | BinaryOp::Div) {
                *ctx.is_additive = false;
            }
            emit_node(lhs, ctx)?;
            emit_node(rhs, ctx)?;
            let rhs_reg = *ctx.stack_top - 1;
            let lhs_reg = *ctx.stack_top - 2;
            *ctx.stack_top -= 1;
            ctx.ops.push(TapeOp::Binary {
                op: *op,
                lhs_reg,
                rhs_reg,
            });
        }
    }

    if let Some(&cache_reg) = ctx.cse_slots.get(&ptr) {
        let result_reg = *ctx.stack_top - 1;
        ctx.ops.push(TapeOp::Copy {
            src_reg: result_reg,
            dst_reg: cache_reg,
        });
        ctx.cse_computed.insert(ptr, true);
    }

    Ok(())
}

/// Pre-allocated contiguous register & Jacobian scratchpad reused across every
/// solver iteration so inner evaluation performs **zero heap allocations**.
#[derive(Debug, Clone)]
pub struct EvalScratch {
    n_points: usize,
    pub(crate) theta: Vec<f64>,
    pub(crate) m_jac: Vec<f64>,
    pub(crate) param_jets: Vec<Jet2>,
    pub(crate) local_params: Vec<f64>,
    pub(crate) local_jets: Vec<Jet2>,
    pub(crate) local_jac: Vec<f64>,
    pub(crate) tie_f64: Vec<f64>,
    pub(crate) tie_dual: Vec<Dual>,
    pub(crate) tie_jet: Vec<Jet2>,
    pub(crate) reg_vals: Vec<f64>,
    pub(crate) reg_jacs: Vec<f64>,
    pub(crate) reg_jets: Vec<Jet2>,
    pub(crate) fd_plus: Vec<f64>,
    pub(crate) fd_minus: Vec<f64>,
    // Lazily sized scratch buffers for `eval_df_du` (zero overhead when unused).
    df_du_reg_d: Vec<f64>,
    df_du_u_p1: Vec<f64>,
    df_du_u_m1: Vec<f64>,
    df_du_u_p2: Vec<f64>,
    df_du_u_m2: Vec<f64>,
    df_du_hs: Vec<f64>,
    df_du_fp1: Vec<f64>,
    df_du_fm1: Vec<f64>,
    df_du_fp2: Vec<f64>,
    df_du_fm2: Vec<f64>,
}

impl EvalScratch {
    /// Allocate a scratchpad sized for `compiled` and `n_points`.
    pub fn new<X: Copy + Send + Sync + 'static>(
        compiled: &CompiledModel<X>,
        n_points: usize,
    ) -> Self {
        let n_total = compiled.n_total_params();
        let n_free = compiled.n_free();
        let n_regs = compiled.n_regs;
        let max_k = compiled.max_leaf_params;
        let max_tie = compiled.mapping.max_tie_arity.max(1);

        Self {
            n_points,
            theta: vec![0.0; n_total],
            m_jac: vec![0.0; n_total * n_free],
            param_jets: vec![Jet2::constant(0.0); n_total],
            local_params: vec![0.0; max_k],
            local_jets: vec![Jet2::constant(0.0); max_k],
            local_jac: vec![0.0; max_k * n_points],
            tie_f64: vec![0.0; max_tie],
            tie_dual: vec![Dual::constant(0.0); max_tie],
            tie_jet: vec![Jet2::constant(0.0); max_tie],
            reg_vals: vec![0.0; n_regs * n_points],
            reg_jacs: vec![0.0; n_regs * n_free * n_points],
            reg_jets: vec![Jet2::constant(0.0); n_regs * n_points],
            fd_plus: vec![0.0; n_points],
            fd_minus: vec![0.0; n_points],
            df_du_reg_d: Vec::new(),
            df_du_u_p1: Vec::new(),
            df_du_u_m1: Vec::new(),
            df_du_u_p2: Vec::new(),
            df_du_u_m2: Vec::new(),
            df_du_hs: Vec::new(),
            df_du_fp1: Vec::new(),
            df_du_fm1: Vec::new(),
            df_du_fp2: Vec::new(),
            df_du_fm2: Vec::new(),
        }
    }

    /// Resize buffers if any dimension of `compiled` or `n_points` exceeds current capacity
    /// (zero-overhead no-op when reusing across matching or smaller dimensions).
    fn ensure_len<X: Copy + Send + Sync + 'static>(
        &mut self,
        compiled: &CompiledModel<X>,
        n_points: usize,
    ) {
        let n_total = compiled.n_total_params();
        let n_free = compiled.n_free();
        let n_regs = compiled.n_regs;
        let max_k = compiled.max_leaf_params;
        let max_tie = compiled.mapping.max_tie_arity.max(1);

        if n_points <= self.n_points
            && self.theta.len() >= n_total
            && self.m_jac.len() >= n_total * n_free
            && self.param_jets.len() >= n_total
            && self.local_params.len() >= max_k
            && self.local_jets.len() >= max_k
            && self.local_jac.len() >= max_k * n_points
            && self.tie_f64.len() >= max_tie
            && self.tie_dual.len() >= max_tie
            && self.tie_jet.len() >= max_tie
            && self.reg_vals.len() >= n_regs * n_points
            && self.reg_jacs.len() >= n_regs * n_free * n_points
            && self.reg_jets.len() >= n_regs * n_points
            && self.fd_plus.len() >= n_points
            && self.fd_minus.len() >= n_points
        {
            return;
        }
        let new_n_points = n_points.max(self.n_points);
        let new_total = n_total.max(self.theta.len());
        let new_free = n_free.max(if self.theta.is_empty() {
            0
        } else {
            self.m_jac.len() / self.theta.len().max(1)
        });
        let new_regs = n_regs.max(if self.n_points == 0 {
            1
        } else {
            self.reg_vals.len() / self.n_points.max(1)
        });
        let new_max_k = max_k.max(self.local_params.len());
        let new_max_tie = max_tie.max(self.tie_f64.len());

        self.n_points = new_n_points;
        self.theta.resize(new_total, 0.0);
        self.m_jac.resize(new_total * new_free, 0.0);
        self.param_jets.resize(new_total, Jet2::constant(0.0));
        self.local_params.resize(new_max_k, 0.0);
        self.local_jets.resize(new_max_k, Jet2::constant(0.0));
        self.local_jac.resize(new_max_k * new_n_points, 0.0);
        self.tie_f64.resize(new_max_tie, 0.0);
        self.tie_dual.resize(new_max_tie, Dual::constant(0.0));
        self.tie_jet.resize(new_max_tie, Jet2::constant(0.0));
        self.reg_vals.resize(new_regs * new_n_points, 0.0);
        self.reg_jacs.resize(new_regs * new_free * new_n_points, 0.0);
        self.reg_jets
            .resize(new_regs * new_n_points, Jet2::constant(0.0));
        self.fd_plus.resize(new_n_points, 0.0);
        self.fd_minus.resize(new_n_points, 0.0);
    }
}
