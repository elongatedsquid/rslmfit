//! Target 08 (`solvers_and_smoothing`): Layer 4 solver and auto-smoothing fuzzing.
//!
//! - Regime A routes arbitrary problems into all 19 solvers (`TrustRegionLm`, `Trf`,
//!   `Dogbox`, `CubicRegularization`, `PoissonFisher`, `SparseLm`, `VarPro`, `NnlsLasso`,
//!   `Lbfgs`, `LbfgsB`, `NelderMead`, `DfoLs`, `Sqp`, `DifferentialEvolution`, `CmaEs`,
//!   `DualAnnealing`, `BayesOpt`, `MultiStart`, `BasinHopping`) plus `AugmentedLagrangian` and
//!   `FitBuilder::fit_auto_smooth` (`RemlFellnerSchall`, `Gcv`, `Aicc`) under strict resource caps,
//!   asserting bounded termination and `FitReport` invariants on every `Ok`.
//! - Regime B runs four structured differential checks: (a) `SparseJacobian` CSR products,
//!   Gram matrix, and distance-2 coloring vs dense algebra, plus `SparseLm` vs `TrustRegionLm`;
//!   (b) `VarPro` vs `TrustRegionLm` on separable `Gaussian + Linear` problems (optional GLS and
//!   quadratic priors); (c) `NnlsLasso` non-negativity and KKT optimality on positive basis
//!   unmixing; (d) `PoissonFisher` deviance decrease (and `Lbfgs` agreement) on `PoissonCash` and
//!   `PoissonWStat` synthetic spectra.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use arbitrary::Unstructured;
use nalgebra::{DMatrix, DVector};
use rslmfit::__fuzz_internals::eval_problem_cost_at_phi;
use rslmfit::models::{Constant, Gaussian, Linear};
use rslmfit::{
    Acquisition, AugmentedLagrangian, AutoSmoothConfig, BasinHopping, BayesOpt, CallbackAction,
    CmaEs, Constraint, CubicRegularization, DfoLs, DifferentialEvolution, Dogbox, DualAnnealing,
    EvalScratch, FitBuilder, FitProblem, FitReport, Lbfgs, LbfgsB, Loss, Model, MultiStart,
    NelderMead, NnlsLasso, Objective, Parameter, Parameters, PoissonFisher, Prior,
    SamplingStrategy, SmoothCriterion, SparseJacobian, SparseLm, Sqp, TerminationReason, Trf,
    TrustRegionLm, TrustRegionScale, TrustRegionStep, VarPro, Weights, constraint_expr,
};

use crate::model_gen::draw_builtin_leaf_1d;
use crate::rng::{
    Regime, assert_fit_report_invariants, draw_adversarial_f64, draw_regime, draw_smooth_f64,
    draw_sorted_grid,
};
use crate::targets::t07_objectives_common::{
    draw_adv_vec, draw_adversarial_loss, draw_adversarial_objective, draw_adversarial_priors,
    draw_adversarial_weights, draw_near_len, draw_spd_cholesky,
};

/// Maximum number of data points drawn per execution.
const MAX_POINTS: usize = 24;
/// Maximum number of free parameters per problem.
const MAX_FREE: usize = 6;
/// Maximum local-solver iteration budget.
const MAX_ITER: usize = 20;
/// Number of solver routes in Regime A (19 solvers + `AugmentedLagrangian` + auto-smoothing).
const N_ROUTES: u8 = 21;

fn draw_smooth_vec(
    u: &mut Unstructured<'_>,
    n: usize,
    lo: f64,
    hi: f64,
) -> arbitrary::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(draw_smooth_f64(u, lo, hi)?);
    }
    Ok(out)
}

fn insert_param(params: &mut Parameters, name: &str, value: f64) {
    params
        .insert(Parameter::new(name, value))
        .expect("generated parameter names are distinct");
}

/// `TrustRegionLm` with default settings and `max_iter = MAX_ITER`.
fn capped_lm() -> TrustRegionLm {
    let mut s = TrustRegionLm::default();
    s.max_iter = MAX_ITER;
    s
}

fn assert_close(lhs: f64, rhs: f64, abs_tol: f64, rel_tol: f64, ctx: &str) {
    let scale = lhs.abs().max(rhs.abs());
    let tol = rel_tol.mul_add(scale, abs_tol);
    let diff = (lhs - rhs).abs();
    assert!(
        lhs.is_finite() && rhs.is_finite() && diff <= tol,
        "{ctx}: lhs={lhs:?} vs rhs={rhs:?} (diff={diff:?}, tol={tol:?})"
    );
}

// ---------------------------------------------------------------------------------------------
// Regime A: all solvers + AugmentedLagrangian + auto-smoothing totality
// ---------------------------------------------------------------------------------------------

/// Draw a stopping tolerance: usually a sane value, occasionally adversarial (`NaN`, `< 0`, `inf`).
fn draw_tol(u: &mut Unstructured<'_>) -> arbitrary::Result<f64> {
    Ok(match u.int_in_range(0_u8..=5)? {
        0 => draw_adversarial_f64(u)?,
        1 => 0.0,
        _ => 10.0_f64.powf(-draw_smooth_f64(u, 4.0, 12.0)?),
    })
}

/// Draw a positive configuration scalar in `[lo, hi]`, or an adversarial value (~1/4 of draws).
fn draw_cfg(u: &mut Unstructured<'_>, lo: f64, hi: f64) -> arbitrary::Result<f64> {
    if u.int_in_range(0_u8..=3)? == 0 {
        draw_adversarial_f64(u)
    } else {
        draw_smooth_f64(u, lo, hi)
    }
}

fn draw_inner_lm(u: &mut Unstructured<'_>) -> arbitrary::Result<TrustRegionLm> {
    let mut s = TrustRegionLm::default();
    s.max_iter = u.int_in_range(0..=MAX_ITER)?;
    s.ftol = draw_tol(u)?;
    s.xtol = draw_tol(u)?;
    s.gtol = draw_tol(u)?;
    s.geodesic_acceleration = u.arbitrary()?;
    s.qr_step = u.arbitrary()?;
    s.large_residual = u.arbitrary()?;
    s.broyden_updates = u.arbitrary()?;
    s.scale = if u.arbitrary()? {
        TrustRegionScale::Isotropic
    } else {
        TrustRegionScale::Jacobian
    };
    s.step_strategy = if u.arbitrary()? {
        TrustRegionStep::MoreSorensen
    } else {
        TrustRegionStep::NielsenDamping
    };
    Ok(s)
}

/// Owned adversarial problem specification shared by every Regime A solver route.
#[derive(Debug)]
struct AdvProblem {
    model: Model<f64>,
    params: Parameters,
    x: Vec<f64>,
    y: Vec<f64>,
    weights: Weights,
    objective: Objective,
    loss: Loss,
    priors: Vec<Prior>,
    stop_at: Option<usize>,
}

impl AdvProblem {
    fn builder(&self, stop_flag: &Arc<AtomicBool>) -> FitBuilder<'_, f64> {
        self.builder_with_y(&self.y, stop_flag)
    }

    fn builder_with_y<'a>(
        &'a self,
        y: &'a [f64],
        stop_flag: &Arc<AtomicBool>,
    ) -> FitBuilder<'a, f64> {
        let b = self
            .model
            .fit(&self.params, &self.x, y)
            .weights(self.weights.clone())
            .objective(self.objective.clone())
            .loss(self.loss)
            .priors(self.priors.clone());
        match self.stop_at {
            Some(k) => {
                let flag = Arc::clone(stop_flag);
                b.callback(move |info| {
                    if info.iter >= k {
                        flag.store(true, Ordering::SeqCst);
                        CallbackAction::Stop
                    } else {
                        CallbackAction::Continue
                    }
                })
            }
            None => b,
        }
    }

    fn check(
        &self,
        res: rslmfit::Result<FitReport<f64>>,
        iter_cap: Option<usize>,
        stop_flag: &AtomicBool,
        ctx: &str,
    ) {
        if let Ok(rep) = res {
            assert_fit_report_invariants(&rep, &self.params, self.x.len());
            if let Some(cap) = iter_cap {
                assert!(
                    rep.niter <= cap.max(1),
                    "{ctx}: niter={} exceeded max_iter={cap}",
                    rep.niter
                );
            }
            if stop_flag.load(Ordering::SeqCst) {
                assert!(
                    rep.termination == TerminationReason::UserStopped
                        || rep.termination.is_converged(),
                    "{ctx}: callback Stop ignored (termination = {:?})",
                    rep.termination
                );
            }
        }
    }
}

/// Decide whether one problem component is drawn adversarially, given the per-execution
/// `chaos` level (`0` = never, `1` = ~1/8 of components, `2` = ~1/2 of components). Mixing levels
/// keeps a meaningful fraction of Regime A problems valid so `Ok(FitReport)` invariants are hit.
fn coin(u: &mut Unstructured<'_>, chaos: u8) -> arbitrary::Result<bool> {
    Ok(match chaos {
        0 => false,
        1 => u.int_in_range(0_u8..=7)? == 0,
        _ => u.arbitrary::<bool>()?,
    })
}

fn draw_adversarial_problem(u: &mut Unstructured<'_>) -> arbitrary::Result<AdvProblem> {
    let chaos = u.int_in_range(0_u8..=2)?;
    let leaf_regime = if coin(u, chaos)? {
        Regime::Adversarial
    } else {
        Regime::Smooth
    };
    let (leaf, vals) = draw_builtin_leaf_1d(u, "a_", leaf_regime)?;
    let mut params = Parameters::new();
    for (name, v) in vals {
        let _ = params.insert(Parameter::new(name, v));
    }
    let model = match u.int_in_range(0_u8..=2)? {
        0 => {
            let slope = if coin(u, chaos)? {
                draw_adversarial_f64(u)?
            } else {
                draw_smooth_f64(u, -2.0, 2.0)?
            };
            insert_param(&mut params, "l_slope", slope);
            insert_param(&mut params, "l_intercept", draw_smooth_f64(u, -5.0, 5.0)?);
            leaf + Model::leaf(Linear::new("l_"))
        }
        1 => {
            insert_param(&mut params, "c_c0", draw_smooth_f64(u, -5.0, 5.0)?);
            leaf + Model::leaf(Constant::new("c_"))
        }
        _ => leaf,
    };

    // Cap free parameters at MAX_FREE and exercise adversarial bounds / fixed parameters.
    let mut n_free = 0_usize;
    for name in params.names() {
        let fix = n_free >= MAX_FREE || u.int_in_range(0_u8..=7)? == 0;
        let adv_bounds = !fix && coin(u, chaos)? && u.arbitrary::<bool>()?;
        let p = params.get_mut(name.as_str()).expect("present");
        if fix {
            p.vary(false);
            continue;
        }
        n_free += 1;
        if adv_bounds {
            let _ = p.bounds(draw_adversarial_f64(u)?, draw_adversarial_f64(u)?);
        }
    }

    let n = if chaos == 0 {
        u.int_in_range(8_usize..=MAX_POINTS)?
    } else {
        u.int_in_range(0_usize..=MAX_POINTS)?
    };
    let x = if coin(u, chaos)? {
        draw_adv_vec(u, n)?
    } else if u.arbitrary::<bool>()? {
        draw_sorted_grid(u, n, 0.35, 7.5, 1e-3)?
    } else {
        draw_sorted_grid(u, n, -6.0, 6.0, 1e-3)?
    };
    let y = if coin(u, chaos)? {
        let k = draw_near_len(u, n)?;
        draw_adv_vec(u, k)?
    } else {
        draw_smooth_vec(u, n, -10.0, 10.0)?
    };
    let weights = if coin(u, chaos)? {
        draw_adversarial_weights(u, n)?
    } else {
        Weights::Unweighted
    };
    let objective = if coin(u, chaos)? {
        draw_adversarial_objective(u, n)?
    } else {
        Objective::LeastSquares
    };
    let loss = if coin(u, chaos)? {
        draw_adversarial_loss(u)?
    } else {
        Loss::Linear
    };
    let names = params.names();
    let mut priors = if coin(u, chaos)? {
        draw_adversarial_priors(u, &names)?
    } else {
        Vec::new()
    };
    if u.arbitrary::<bool>()? && names.len() >= 2 {
        let order = u.int_in_range(1_usize..=2)?;
        let lam = if coin(u, chaos)? {
            draw_adversarial_f64(u)?
        } else {
            draw_smooth_f64(u, 1e-3, 10.0)?
        };
        priors.push(Prior::smoothness_l2(names, order, lam));
    }
    let stop_at = if u.arbitrary::<bool>()? {
        Some(u.int_in_range(0_usize..=3)?)
    } else {
        None
    };
    Ok(AdvProblem {
        model,
        params,
        x,
        y,
        weights,
        objective,
        loss,
        priors,
        stop_at,
    })
}

fn draw_constraints(
    u: &mut Unstructured<'_>,
    names: &[String],
) -> arbitrary::Result<Vec<Constraint>> {
    let k = u.int_in_range(0_usize..=2)?;
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let name = if names.is_empty() || u.int_in_range(0_u8..=7)? == 0 {
            "__unknown_param".to_owned()
        } else {
            names[u.int_in_range(0..=names.len() - 1)?].clone()
        };
        let c = draw_adversarial_f64(u)?;
        let offset = draw_adversarial_f64(u)?;
        out.push(match u.int_in_range(0_u8..=3)? {
            0 => Constraint::linear_leq([(name.as_str(), c)], offset),
            1 => Constraint::linear_eq([(name.as_str(), c)], offset),
            2 => constraint_expr!(leq[name.as_str()], |v| v[0]
                .mul_add(v[0], -S::constant(4.0))),
            _ => constraint_expr!(eq [name.as_str()] => |a| a.sin() - S::constant(0.25)),
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
fn run_route(u: &mut Unstructured<'_>, prob: &AdvProblem, route: u8) -> arbitrary::Result<()> {
    let flag = Arc::new(AtomicBool::new(false));
    let b = prob.builder(&flag);
    match route {
        0 => {
            let s = draw_inner_lm(u)?;
            let cap = s.max_iter;
            prob.check(b.solver(s).run(), Some(cap), &flag, "TrustRegionLm");
        }
        1 => {
            let s = Trf {
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
                scale: if u.arbitrary()? {
                    TrustRegionScale::Isotropic
                } else {
                    TrustRegionScale::Jacobian
                },
                step_strategy: if u.arbitrary()? {
                    TrustRegionStep::MoreSorensen
                } else {
                    TrustRegionStep::NielsenDamping
                },
                ..Trf::default()
            };
            let cap = s.max_iter;
            prob.check(b.solver(s).run(), Some(cap), &flag, "Trf");
        }
        2 => {
            let s = PoissonFisher {
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
                ..PoissonFisher::default()
            };
            let cap = s.max_iter;
            if u.arbitrary::<bool>()? {
                // Route Poisson objectives with non-negative integer counts so the Fisher
                // scoring path (not just its IncompatibleObjective guard) is exercised.
                let counts: Vec<f64> = prob.y.iter().map(|v| v.abs().round()).collect();
                let objective = if u.arbitrary::<bool>()? {
                    Objective::PoissonCash
                } else {
                    Objective::PoissonWStat {
                        bg_counts: counts.iter().map(|c| (c * 0.5).round()).collect(),
                        exposure_ratio: draw_cfg(u, 0.1, 3.0)?,
                    }
                };
                let res = prob
                    .builder_with_y(&counts, &flag)
                    .objective(objective)
                    .solver(s)
                    .run();
                prob.check(res, Some(cap), &flag, "PoissonFisher");
            } else {
                prob.check(b.solver(s).run(), Some(cap), &flag, "PoissonFisher");
            }
        }
        3 => {
            let s = SparseLm {
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                max_cg_iter: u.int_in_range(0..=MAX_ITER)?,
                cg_tol: draw_tol(u)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
                colored_fd: u.arbitrary()?,
                ..SparseLm::default()
            };
            let cap = s.max_iter;
            prob.check(b.solver(s).run(), Some(cap), &flag, "SparseLm");
        }
        4 => {
            let s = VarPro {
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
                ..VarPro::default()
            };
            prob.check(b.solver(s).run(), None, &flag, "VarPro");
        }
        5 => {
            let s = NnlsLasso {
                l1_lambda: draw_cfg(u, 0.0, 2.0)?,
                l2_lambda: draw_cfg(u, 0.0, 2.0)?,
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
                polish_active_set: u.arbitrary()?,
                ..NnlsLasso::default()
            };
            prob.check(b.solver(s).run(), None, &flag, "NnlsLasso");
        }
        6 => {
            let s = Lbfgs {
                history_size: u.int_in_range(0_usize..=8)?,
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
            };
            let cap = s.max_iter;
            prob.check(b.solver(s).run(), Some(cap), &flag, "Lbfgs");
        }
        7 => {
            let s = LbfgsB {
                history_size: u.int_in_range(0_usize..=8)?,
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
            };
            let cap = s.max_iter;
            prob.check(b.solver(s).run(), Some(cap), &flag, "LbfgsB");
        }
        8 => {
            let s = NelderMead {
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                initial_step: draw_cfg(u, 0.01, 2.0)?,
            };
            let cap = s.max_iter;
            prob.check(b.solver(s).run(), Some(cap), &flag, "NelderMead");
        }
        9 => {
            let s = DifferentialEvolution {
                pop_factor: u.int_in_range(0_usize..=1)?,
                max_generations: u.int_in_range(0_usize..=6)?,
                mutation_factor: draw_cfg(u, 0.1, 2.0)?,
                crossover_prob: draw_cfg(u, 0.05, 1.0)?,
                tol: draw_tol(u)?,
                unconstrained_radius: draw_cfg(u, 0.1, 10.0)?,
                seed: u.arbitrary()?,
                polish: u.arbitrary()?,
            };
            prob.check(b.solver(s).run(), None, &flag, "DifferentialEvolution");
        }
        10 => {
            let s = MultiStart {
                inner: draw_inner_lm(u)?,
                n_starts: u.int_in_range(0_usize..=4)?,
                strategy: if u.arbitrary()? {
                    SamplingStrategy::Sobol
                } else {
                    SamplingStrategy::LatinHypercube
                },
                unconstrained_radius: draw_cfg(u, 0.1, 10.0)?,
                seed: u.arbitrary()?,
            };
            prob.check(b.solver(s).run(), None, &flag, "MultiStart");
        }
        11 => {
            let s = BasinHopping {
                inner: draw_inner_lm(u)?,
                n_iter: u.int_in_range(0_usize..=3)?,
                step_size: draw_cfg(u, 0.01, 2.0)?,
                temperature: draw_cfg(u, 0.01, 10.0)?,
                seed: u.arbitrary()?,
            };
            prob.check(b.solver(s).run(), None, &flag, "BasinHopping");
        }
        12 => {
            let names = prob.params.names();
            let s = AugmentedLagrangian {
                inner: draw_inner_lm(u)?,
                constraints: draw_constraints(u, &names)?,
                max_outer_iter: u.int_in_range(0_usize..=4)?,
                initial_rho: draw_cfg(u, 0.1, 100.0)?,
                rho_scale: draw_cfg(u, 1.5, 10.0)?,
                max_rho: draw_cfg(u, 100.0, 1e8)?,
                tol: draw_tol(u)?,
            };
            prob.check(b.solver(s).run(), None, &flag, "AugmentedLagrangian");
        }
        13 => {
            let s = Dogbox {
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
                scale: if u.arbitrary()? {
                    TrustRegionScale::Isotropic
                } else {
                    TrustRegionScale::Jacobian
                },
                initial_radius: if u.arbitrary()? {
                    Some(draw_cfg(u, 0.05, 10.0)?)
                } else {
                    None
                },
            };
            let cap = s.max_iter;
            prob.check(b.solver(s).run(), Some(cap), &flag, "Dogbox");
        }
        14 => {
            let s = CubicRegularization {
                max_iter: u.int_in_range(0..=MAX_ITER)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
                initial_sigma: draw_cfg(u, 0.01, 100.0)?,
                scale: if u.arbitrary()? {
                    TrustRegionScale::Isotropic
                } else {
                    TrustRegionScale::Jacobian
                },
                large_residual: u.arbitrary()?,
                ..CubicRegularization::default()
            };
            let cap = s.max_iter;
            prob.check(b.solver(s).run(), Some(cap), &flag, "CubicRegularization");
        }
        15 => {
            let s = DfoLs {
                max_evals: u.int_in_range(0..=40)?,
                initial_radius: draw_cfg(u, 0.05, 2.0)?,
                min_radius: draw_tol(u)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
            };
            prob.check(b.solver(s).run(), None, &flag, "DfoLs");
        }
        16 => {
            let names = prob.params.names();
            let s = Sqp {
                constraints: draw_constraints(u, &names)?,
                max_iter: u.int_in_range(0..=12)?,
                ftol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                gtol: draw_tol(u)?,
                constraint_tol: draw_tol(u)?,
            };
            let cap = s.max_iter;
            prob.check(b.solver(s).run(), Some(cap), &flag, "Sqp");
        }
        17 => {
            let s = CmaEs {
                max_generations: u.int_in_range(0..=6)?,
                population_size: Some(u.int_in_range(4..=8)?),
                initial_sigma: draw_cfg(u, 0.05, 3.0)?,
                tol: draw_tol(u)?,
                xtol: draw_tol(u)?,
                seed: u.arbitrary()?,
                polish: u.arbitrary()?,
            };
            prob.check(b.solver(s).run(), None, &flag, "CmaEs");
        }
        18 => {
            let s = DualAnnealing {
                max_iter: u.int_in_range(0..=8)?,
                initial_temp: draw_cfg(u, 10.0, 5230.0)?,
                restart_temp_ratio: draw_cfg(u, 1e-5, 0.2)?,
                visit: draw_cfg(u, 1.1, 2.9)?,
                accept: draw_cfg(u, -10.0, 0.5)?,
                search_radius: draw_cfg(u, 0.5, 6.0)?,
                seed: u.arbitrary()?,
                polish: u.arbitrary()?,
            };
            prob.check(b.solver(s).run(), None, &flag, "DualAnnealing");
        }
        19 => {
            let acq = if u.arbitrary()? {
                Acquisition::ExpectedImprovement {
                    xi: draw_cfg(u, 0.0, 0.2)?,
                }
            } else {
                Acquisition::LowerConfidenceBound {
                    kappa: draw_cfg(u, 0.1, 4.0)?,
                }
            };
            let s = BayesOpt {
                n_initial: u.int_in_range(2..=6)?,
                n_iter: u.int_in_range(0..=4)?,
                acquisition: acq,
                n_candidates: u.int_in_range(16..=64)?,
                search_radius: draw_cfg(u, 0.5, 6.0)?,
                seed: u.arbitrary()?,
                polish: u.arbitrary()?,
            };
            prob.check(b.solver(s).run(), None, &flag, "BayesOpt");
        }
        _ => {
            let criterion = match u.int_in_range(0_u8..=2)? {
                0 => SmoothCriterion::RemlFellnerSchall,
                1 => SmoothCriterion::Gcv,
                _ => SmoothCriterion::Aicc,
            };
            let max_outer = u.int_in_range(0_usize..=8)?;
            let config = AutoSmoothConfig::default()
                .with_criterion(criterion)
                .with_lambda_bounds(draw_cfg(u, 1e-8, 1e-2)?, draw_cfg(u, 1.0, 1e8)?)
                .with_max_outer_iter(max_outer)
                .with_tol_log_lambda(draw_cfg(u, 1e-4, 1e-1)?);
            let inner = draw_inner_lm(u)?;
            if let Ok(rep) = b.solver(inner).fit_auto_smooth(&config) {
                assert_fit_report_invariants(&rep.report, &prob.params, prob.x.len());
                assert!(
                    rep.outer_iters <= max_outer,
                    "auto-smooth outer_iters={} exceeded max_outer_iter={max_outer} ({criterion:?})",
                    rep.outer_iters
                );
                assert!(
                    rep.lambdas.iter().all(|l| l.is_finite() && *l > 0.0),
                    "invalid auto-smooth lambdas {:?}",
                    rep.lambdas
                );
                // `+inf` is the documented "criterion undefined" sentinel for GCV (`n - EDF <= 1e-6`)
                // and AICc (`aicc == None`); it must never appear otherwise, and never as NaN.
                let undefined = match criterion {
                    SmoothCriterion::Gcv => {
                        rep.report.n_data() as f64 - rep.report.effective_dof <= 1e-6
                    }
                    SmoothCriterion::Aicc => rep.report.aicc.is_none(),
                    _ => false,
                };
                assert!(
                    rep.criterion_value.is_finite()
                        || (undefined && rep.criterion_value == f64::INFINITY),
                    "invalid auto-smooth criterion {:?} ({criterion:?}, undefined={undefined})",
                    rep.criterion_value
                );
            }
        }
    }
    Ok(())
}

fn run_adversarial(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let prob = draw_adversarial_problem(u)?;
    let selector = u.int_in_range(0_u8..=N_ROUTES)?;
    if selector == N_ROUTES {
        for route in 0..N_ROUTES {
            run_route(u, &prob, route)?;
        }
    } else {
        run_route(u, &prob, selector)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Regime B: structured differential checks
// ---------------------------------------------------------------------------------------------

/// Ratio `sigma_min / sigma_max` of a matrix `mat`.
fn singular_value_ratio_mat(mat: &DMatrix<f64>) -> f64 {
    if mat.nrows() == 0 || mat.ncols() == 0 || mat.nrows() < mat.ncols() {
        return 0.0;
    }
    let sv = mat.singular_values();
    let max = sv.iter().copied().fold(0.0_f64, f64::max);
    let min = sv.iter().copied().fold(f64::INFINITY, f64::min);
    if max > 0.0 && max.is_finite() {
        min / max
    } else {
        0.0
    }
}

/// Compute the whitened latent Jacobian of `model` at the converged parameters of `report` and
/// return its `sigma_min / sigma_max` conditioning ratio.
fn conditioning_at_report(
    model: &Model<f64>,
    report: &FitReport<f64>,
    x: &[f64],
    sqrt_weights: Option<&[f64]>,
    chol: Option<&DMatrix<f64>>,
) -> f64 {
    let Ok(compiled) = model.compile(&report.params) else {
        return 0.0;
    };
    let mut scratch = EvalScratch::new(&compiled, x.len());
    let p = compiled.n_free();
    let Ok((_, jac)) = compiled.eval_and_jacobian(&mut scratch, x, compiled.initial_phi()) else {
        return 0.0;
    };
    let mut j_mat = DMatrix::from_column_slice(x.len(), p, jac);
    if let Some(sw) = sqrt_weights {
        for r in 0..x.len() {
            for c in 0..p {
                j_mat[(r, c)] *= sw[r];
            }
        }
    } else if let Some(l) = chol {
        let Some(whitened) = l.solve_lower_triangular(&j_mat) else {
            return 0.0;
        };
        j_mat = whitened;
    }
    singular_value_ratio_mat(&j_mat)
}

/// Whether two reports landed in the same basin of attraction (every parameter within
/// `10%` of the combined magnitude), so their optimal costs are comparable.
fn same_basin(a: &FitReport<f64>, b: &FitReport<f64>) -> bool {
    a.param_names.iter().all(|name| {
        let ta = a.value(name.as_str()).unwrap_or(f64::NAN);
        let tb = b.value(name.as_str()).unwrap_or(f64::NAN);
        (ta - tb).abs() <= 0.1 * (1.0 + ta.abs() + tb.abs())
    })
}

/// Compare two converged reports that landed in the same basin: optimal costs always;
/// parameter vectors only when the converged whitened Jacobian conditioning guard
/// `sigma_min / sigma_max >= 1e-5` holds (with a conditioning-scaled tolerance strictly tighter
/// than `same_basin`).
fn compare_converged(a: &FitReport<f64>, b: &FitReport<f64>, ratio: f64, ctx: &str) {
    if !(a.termination.is_converged() && b.termination.is_converged()) || !same_basin(a, b) {
        return;
    }
    let ca = a.objective_cost();
    let cb = b.objective_cost();
    let detail = format!(
        "{ctx}: optimal cost (a: {:?} niter={} params={:?}; b: {:?} niter={} params={:?})",
        a.termination, a.niter, a.params, b.termination, b.niter, b.params
    );
    assert_close(ca, cb, 1e-8, 1e-6, &detail);
    if ratio >= 1e-5 {
        for name in &a.param_names {
            let ta = a.value(name.as_str()).expect("present");
            let tb = b.value(name.as_str()).expect("present");
            let tol = (1e-6 / ratio).min(0.05) * (1.0 + ta.abs().max(tb.abs()));
            assert!(
                (ta - tb).abs() <= tol,
                "{ctx}: `{name}` {ta:?} vs {tb:?} (tol={tol:?}, ratio={ratio:?})"
            );
        }
    }
}

/// (a) `SparseJacobian` CSR algebra + coloring vs dense, and `SparseLm` vs `TrustRegionLm`.
fn check_sparse(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let m = u.int_in_range(1_usize..=MAX_POINTS)?;
    let p = u.int_in_range(1_usize..=MAX_FREE)?;
    let mut dense = DMatrix::<f64>::zeros(m, p);
    for v in dense.iter_mut() {
        if u.arbitrary::<bool>()? {
            *v = draw_smooth_f64(u, -5.0, 5.0)?;
        }
    }
    let sp = SparseJacobian::from_dense(&dense, 0.0);
    assert_eq!((sp.nrows, sp.ncols), (m, p));
    assert_eq!(sp.row_ptr.len(), m + 1);
    assert_eq!(sp.nnz(), dense.iter().filter(|v| **v != 0.0).count());

    let v = draw_smooth_vec(u, p, -3.0, 3.0)?;
    let w = draw_smooth_vec(u, m, -3.0, 3.0)?;
    let mut jv = vec![0.0_f64; m];
    sp.matvec(&v, &mut jv);
    let jv_dense = &dense * DVector::from_column_slice(&v);
    let mut jtw = vec![0.0_f64; p];
    sp.t_matvec(&w, &mut jtw);
    let jtw_dense = dense.transpose() * DVector::from_column_slice(&w);
    for i in 0..m {
        assert_close(jv[i], jv_dense[i], 1e-12, 1e-12, &format!("J*v[{i}]"));
    }
    for j in 0..p {
        assert_close(jtw[j], jtw_dense[j], 1e-12, 1e-12, &format!("J^T*u[{j}]"));
    }
    let gram = sp.gram_matrix();
    let gram_dense = dense.transpose() * &dense;
    let mut norms = vec![0.0_f64; p];
    sp.col_norms(&mut norms);
    for r in 0..p {
        assert_close(
            norms[r],
            gram_dense[(r, r)].sqrt(),
            1e-12,
            1e-12,
            &format!("colnorm[{r}]"),
        );
        for c in 0..p {
            assert_close(
                gram[(r, c)],
                gram_dense[(r, c)],
                1e-11,
                1e-12,
                &format!("J^T J[{r},{c}]"),
            );
        }
    }

    // Distance-2 coloring: CPR compressed products J * (sum_{color(j)=k} e_j) recover J exactly.
    let (n_colors, colors) = sp.color_columns();
    assert_eq!(colors.len(), p);
    assert!(colors.iter().all(|&c| c < n_colors) && n_colors <= p);
    for k in 0..n_colors {
        let seed: Vec<f64> = colors
            .iter()
            .map(|&c| if c == k { 1.0 } else { 0.0 })
            .collect();
        let mut compressed = vec![0.0_f64; m];
        sp.matvec(&seed, &mut compressed);
        for i in 0..m {
            let hits: Vec<usize> = (0..p)
                .filter(|&j| colors[j] == k && dense[(i, j)] != 0.0)
                .collect();
            assert!(
                hits.len() <= 1,
                "color {k} shares row {i} across columns {hits:?}"
            );
            let expected = hits.first().map_or(0.0, |&j| dense[(i, j)]);
            assert_close(
                compressed[i],
                expected,
                0.0,
                0.0,
                &format!("CPR row {i} color {k}"),
            );
        }
    }

    // SparseLm (dense or colored FD) vs TrustRegionLm on a two-block Gaussian problem.
    let n = u.int_in_range(16_usize..=MAX_POINTS)?;
    let x = draw_dense_grid(u, n)?;
    let model = Model::leaf(Gaussian::new("g_")) + Model::leaf(Gaussian::new("h_"));
    let truth = [
        ("g_amplitude", draw_smooth_f64(u, 1.0, 10.0)?),
        ("g_center", draw_smooth_f64(u, -5.0, -3.0)?),
        ("g_sigma", draw_smooth_f64(u, 0.8, 1.5)?),
        ("h_amplitude", draw_smooth_f64(u, 1.0, 10.0)?),
        ("h_center", draw_smooth_f64(u, 3.0, 5.0)?),
        ("h_sigma", draw_smooth_f64(u, 0.8, 1.5)?),
    ];
    let mut tparams = Parameters::new();
    for (name, v) in truth {
        insert_param(&mut tparams, name, v);
    }
    let y = synth_y(u, &model, &tparams, &x, 0.05)?;
    let start = perturbed(u, &tparams, 0.05)?;
    let lm = model.fit(&start, &x, &y).solver(capped_lm()).run();
    let sparse = model
        .fit(&start, &x, &y)
        .solver(SparseLm {
            max_iter: MAX_ITER,
            colored_fd: u.arbitrary()?,
            ..SparseLm::default()
        })
        .run();
    if let (Ok(a), Ok(b)) = (&lm, &sparse) {
        assert_fit_report_invariants(a, &start, n);
        assert_fit_report_invariants(b, &start, n);
        let ratio = conditioning_at_report(&model, a, &x, None, None);
        compare_converged(a, b, ratio, "SparseLm vs TrustRegionLm");
    }
    Ok(())
}

/// Draw `n` ascending, near-uniform coordinates over `[-6, 6]` (jitter `<= 30%` of spacing)
/// so every Regime B peak is densely sampled.
fn draw_dense_grid(u: &mut Unstructured<'_>, n: usize) -> arbitrary::Result<Vec<f64>> {
    let step = 12.0 / n as f64;
    let mut x = Vec::with_capacity(n);
    for i in 0..n {
        let jitter = draw_smooth_f64(u, -0.3, 0.3)? * step;
        x.push((i as f64 + 0.5).mul_add(step, -6.0) + jitter);
    }
    Ok(x)
}

/// Evaluate `model` at `params` on `x` and add uniform noise of half-width `noise`.
fn synth_y(
    u: &mut Unstructured<'_>,
    model: &Model<f64>,
    params: &Parameters,
    x: &[f64],
    noise: f64,
) -> arbitrary::Result<Vec<f64>> {
    let compiled = model.compile(params).expect("synthetic model compiles");
    let mut scratch = EvalScratch::new(&compiled, x.len());
    let vals = compiled
        .eval(&mut scratch, x, compiled.initial_phi())
        .expect("synthetic model evaluates")
        .to_vec();
    let mut y = Vec::with_capacity(vals.len());
    for f in vals {
        y.push(f + draw_smooth_f64(u, -noise, noise)?);
    }
    Ok(y)
}

/// Copy `params`, multiplying every varying value by `1 + U(-rel, rel)`.
fn perturbed(
    u: &mut Unstructured<'_>,
    params: &Parameters,
    rel: f64,
) -> arbitrary::Result<Parameters> {
    let mut out = params.clone();
    for name in params.names() {
        let p = out.get_mut(name.as_str()).expect("present");
        if p.vary {
            p.value *= 1.0 + draw_smooth_f64(u, -rel, rel)?;
        }
    }
    Ok(out)
}

/// (b) `VarPro` vs `TrustRegionLm` optimal cost on well-conditioned `Gaussian + Linear`.
fn check_varpro(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let n = u.int_in_range(12_usize..=MAX_POINTS)?;
    let x = draw_dense_grid(u, n)?;
    let model = Model::leaf(Gaussian::new("g_")) + Model::leaf(Linear::new("l_"));
    let mut tparams = Parameters::new();
    insert_param(&mut tparams, "g_amplitude", draw_smooth_f64(u, 2.0, 10.0)?);
    insert_param(&mut tparams, "g_center", draw_smooth_f64(u, -3.0, 3.0)?);
    insert_param(&mut tparams, "g_sigma", draw_smooth_f64(u, 1.0, 2.5)?);
    insert_param(&mut tparams, "l_slope", draw_smooth_f64(u, -1.0, 1.0)?);
    insert_param(&mut tparams, "l_intercept", draw_smooth_f64(u, -3.0, 3.0)?);
    let y = synth_y(u, &model, &tparams, &x, 0.1)?;
    let start = perturbed(u, &tparams, 0.05)?;

    let (weights, chol) = match u.int_in_range(0_u8..=2)? {
        0 => (Weights::Unweighted, None),
        1 => (Weights::Sigma(draw_smooth_vec(u, n, 0.5, 2.0)?), None),
        _ => {
            let l = draw_spd_cholesky(u, n)?;
            (Weights::Covariance(&l * l.transpose()), Some(l))
        }
    };
    let mut priors = Vec::new();
    if u.arbitrary::<bool>()? {
        let v = tparams.value("g_center").expect("present");
        priors.push(Prior::gaussian(
            "g_center",
            v,
            draw_smooth_f64(u, 0.5, 3.0)?,
        ));
    }
    if u.arbitrary::<bool>()? {
        priors.push(Prior::gaussian(
            "l_slope",
            0.0,
            draw_smooth_f64(u, 0.5, 3.0)?,
        ));
    }

    let compiled = model.compile(&start).expect("Gaussian + Linear compiles");
    let sw: Option<Vec<f64>> = match &weights {
        Weights::Sigma(s) => Some(s.iter().map(|&si| 1.0 / si).collect()),
        _ => None,
    };
    let problem = FitProblem {
        x: &x,
        y: &y,
        sqrt_weights: sw.as_deref(),
        cov_cholesky: chol.as_ref(),
        loss: Loss::Linear,
        objective: Objective::LeastSquares,
        priors: &priors,
        scale_covar: false,
        callback: None,
        record_history: false,
    };
    let mut scratch = EvalScratch::new(&compiled, n);
    let init_cost =
        eval_problem_cost_at_phi(&compiled, &problem, &mut scratch, compiled.initial_phi())
            .expect("finite initial VarPro cost");

    let mk = || {
        model
            .fit(&start, &x, &y)
            .weights(weights.clone())
            .priors(priors.clone())
    };
    let vp = mk()
        .solver(VarPro {
            max_iter: MAX_ITER,
            ..VarPro::default()
        })
        .run()
        .unwrap_or_else(|e| panic!("VarPro failed on well-conditioned problem: {e:?}"));
    assert_fit_report_invariants(&vp, &start, n);
    assert!(
        vp.objective_cost() <= (2.0 * init_cost).mul_add(1.0 + 1e-10, 1e-10),
        "VarPro increased cost: {} > 2 * {init_cost}",
        vp.objective_cost()
    );
    if let Ok(lm) = mk().solver(capped_lm()).run() {
        assert_fit_report_invariants(&lm, &start, n);
        let ratio = conditioning_at_report(&model, &lm, &x, sw.as_deref(), chol.as_ref());
        compare_converged(&vp, &lm, ratio, "VarPro vs TrustRegionLm");
    }
    Ok(())
}

/// (c) `NnlsLasso` exact non-negativity and KKT optimality on positive Gaussian basis unmixing.
fn check_nnls(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let k = u.int_in_range(1_usize..=4)?;
    let n = u.int_in_range((3 * k).max(8)..=MAX_POINTS)?;
    let x = draw_dense_grid(u, n)?;
    let mut model: Option<Model<f64>> = None;
    let mut params = Parameters::new();
    let mut basis_params = Parameters::new();
    let mut true_amp = Vec::with_capacity(k);
    let spacing = 12.0 / k as f64;
    for j in 0..k {
        let pfx = format!("b{j}_");
        let center = (j as f64 + 0.5).mul_add(spacing, -6.0) + draw_smooth_f64(u, -0.2, 0.2)?;
        let sigma = draw_smooth_f64(u, 0.5, 1.2)?;
        let amp = if u.int_in_range(0_u8..=2)? == 0 {
            0.0
        } else {
            draw_smooth_f64(u, 0.5, 5.0)?
        };
        true_amp.push(amp);
        let leaf = Model::leaf(Gaussian::new(pfx.as_str()));
        model = Some(match model {
            Some(m) => m + leaf,
            None => leaf,
        });
        let mut pa = Parameter::new(format!("{pfx}amplitude"), draw_smooth_f64(u, 0.0, 3.0)?);
        pa.bounds(0.0, f64::INFINITY).expect("valid bounds");
        params.insert(pa).expect("distinct");
        insert_param(&mut basis_params, &format!("{pfx}amplitude"), 1.0);
        for (nm, v) in [("center", center), ("sigma", sigma)] {
            let mut pf = Parameter::new(format!("{pfx}{nm}"), v);
            pf.vary(false);
            params.insert(pf.clone()).expect("distinct");
            basis_params.insert(pf).expect("distinct");
        }
    }
    let model = model.expect("k >= 1");

    // Linear basis matrix B (m x k) from the unbounded-amplitude Jacobian.
    let bcomp = model.compile(&basis_params).expect("basis compiles");
    let mut bscratch = EvalScratch::new(&bcomp, n);
    let bmat = {
        let (_, jac) = bcomp
            .eval_and_jacobian(&mut bscratch, &x, bcomp.initial_phi())
            .expect("basis Jacobian");
        DMatrix::from_column_slice(n, k, jac)
    };
    let a_true = DVector::from_vec(true_amp);
    let mut y: Vec<f64> = (&bmat * &a_true).iter().copied().collect();
    for yi in &mut y {
        *yi += draw_smooth_f64(u, -0.05, 0.05)?;
    }

    let l1 = if u.arbitrary::<bool>()? {
        0.0
    } else {
        draw_smooth_f64(u, 0.0, 1.0)?
    };
    let l2 = if u.arbitrary::<bool>()? {
        0.0
    } else {
        draw_smooth_f64(u, 0.0, 0.5)?
    };
    let solver = NnlsLasso {
        max_iter: MAX_ITER,
        polish_active_set: u.arbitrary()?,
        ..NnlsLasso::elastic_net(l1, l2)
    };
    let rep = match model.fit(&params, &x, &y).solver(solver).run() {
        Ok(r) => r,
        Err(e) => panic!("NnlsLasso failed on well-posed unmixing: {e:?}"),
    };
    assert_fit_report_invariants(&rep, &params, n);
    let mut a_hat = Vec::with_capacity(k);
    for j in 0..k {
        let a = rep
            .value(format!("b{j}_amplitude").as_str())
            .expect("present");
        assert!(a >= 0.0, "NnlsLasso amplitude b{j} = {a:?} < 0");
        a_hat.push(a);
    }
    if !rep.termination.is_converged() {
        return Ok(());
    }
    let a_vec = DVector::from_vec(a_hat.clone());
    let yv = DVector::from_vec(y);
    let r = &yv - &bmat * &a_vec;
    let g_data = -(bmat.transpose() * &r);
    let scale = (bmat.transpose() * &yv).amax() + l1 + 1.0;
    let tol = 1e-5 * scale;
    for j in 0..k {
        let g = l2.mul_add(a_hat[j], g_data[j] + l1);
        if a_hat[j] > 0.0 {
            // Positive coordinates use the subgradient l1 * sign(a) = +l1.
            assert!(
                g.abs() <= tol,
                "NnlsLasso KKT stationarity violated for b{j}: a={} g={g:?} g_data={:?} \
                 l1={l1:?} l2={l2:?} tol={tol:?} ({:?}, niter={})",
                a_hat[j],
                g_data[j],
                rep.termination,
                rep.niter
            );
        } else {
            assert!(
                g >= -tol,
                "NnlsLasso KKT dual feasibility violated for b{j}: g={g:?} g_data={:?} \
                 l1={l1:?} l2={l2:?} tol={tol:?} ({:?}, niter={})",
                g_data[j],
                rep.termination,
                rep.niter
            );
        }
    }
    Ok(())
}

/// (d) `PoissonFisher` deviance decrease on `PoissonCash` / `PoissonWStat` synthetic spectra and
/// optimal-cost agreement with `Lbfgs` when both converge.
fn check_poisson_fisher(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    let n = u.int_in_range(12_usize..=MAX_POINTS)?;
    let x = draw_dense_grid(u, n)?;
    let model = Model::leaf(Gaussian::new("g_")) + Model::leaf(Constant::new("c_"));
    let mut tparams = Parameters::new();
    insert_param(&mut tparams, "g_amplitude", draw_smooth_f64(u, 2.0, 30.0)?);
    insert_param(&mut tparams, "g_center", draw_smooth_f64(u, -3.0, 3.0)?);
    insert_param(&mut tparams, "g_sigma", draw_smooth_f64(u, 1.0, 2.5)?);
    insert_param(&mut tparams, "c_c0", draw_smooth_f64(u, 1.0, 5.0)?);
    let tcomp = model.compile(&tparams).expect("rate model compiles");
    let mut tscratch = EvalScratch::new(&tcomp, n);
    let rate = tcomp
        .eval(&mut tscratch, &x, tcomp.initial_phi())
        .expect("rate model evaluates")
        .to_vec();

    let objective = if u.arbitrary::<bool>()? {
        Objective::PoissonCash
    } else {
        let alpha = draw_smooth_f64(u, 0.2, 2.0)?;
        let mut bg = Vec::with_capacity(n);
        for _ in 0..n {
            bg.push(f64::from(u.int_in_range(0_u8..=10)?));
        }
        Objective::PoissonWStat {
            bg_counts: bg,
            exposure_ratio: alpha,
        }
    };
    let mut y = Vec::with_capacity(n);
    for &r in &rate {
        let bg_rate = match &objective {
            Objective::PoissonWStat {
                bg_counts,
                exposure_ratio,
            } => exposure_ratio * bg_counts[y.len()],
            _ => 0.0,
        };
        y.push(
            ((r + bg_rate) * draw_smooth_f64(u, 0.7, 1.3)?)
                .round()
                .max(0.0),
        );
    }
    let start = perturbed(u, &tparams, 0.2)?;
    let compiled = model.compile(&start).expect("rate model compiles");
    let problem = FitProblem {
        x: &x,
        y: &y,
        sqrt_weights: None,
        cov_cholesky: None,
        loss: Loss::Linear,
        objective: objective.clone(),
        priors: &[],
        scale_covar: false,
        callback: None,
        record_history: false,
    };
    let mut scratch = EvalScratch::new(&compiled, n);
    let init_cost =
        eval_problem_cost_at_phi(&compiled, &problem, &mut scratch, compiled.initial_phi())
            .expect("finite initial Poisson deviance");

    let pf = model
        .fit(&start, &x, &y)
        .objective(objective.clone())
        .solver(PoissonFisher {
            max_iter: MAX_ITER,
            ..PoissonFisher::default()
        })
        .run()
        .unwrap_or_else(|e| panic!("PoissonFisher failed on synthetic spectrum: {e:?}"));
    assert_fit_report_invariants(&pf, &start, n);
    assert!(
        pf.objective_cost() <= (2.0 * init_cost).mul_add(1.0 + 1e-10, 1e-10),
        "PoissonFisher increased deviance: {} > 2 * {init_cost} ({})",
        pf.objective_cost(),
        objective.name()
    );
    if let Ok(lb) = model
        .fit(&start, &x, &y)
        .objective(objective)
        .solver(Lbfgs {
            max_iter: MAX_ITER,
            ..Lbfgs::default()
        })
        .run()
    {
        assert_fit_report_invariants(&lb, &start, n);
        // Only compare interior optima: once `c0 -> 0` the tail rates hit the Poisson model floor
        // and the deviance becomes flat / non-smooth, so stopping points legitimately differ.
        let interior = |r: &FitReport<f64>| {
            r.value("c_c0").is_ok_and(|c| c >= 0.1)
                && r.value("g_amplitude").is_ok_and(|a| a >= 0.0)
        };
        if pf.termination.is_converged()
            && lb.termination.is_converged()
            && same_basin(&pf, &lb)
            && interior(&pf)
            && interior(&lb)
        {
            assert_close(
                pf.objective_cost(),
                lb.objective_cost(),
                1e-6,
                1e-5,
                &format!(
                    "PoissonFisher vs Lbfgs optimal deviance (pf: {:?} niter={} {:?}; lbfgs: {:?} \
                     niter={} {:?})",
                    pf.termination, pf.niter, pf.params, lb.termination, lb.niter, lb.params
                ),
            );
        }
    }
    Ok(())
}

fn run_smooth(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match u.int_in_range(0_u8..=3)? {
        0 => check_sparse(u),
        1 => check_varpro(u),
        2 => check_nnls(u),
        _ => check_poisson_fisher(u),
    }
}

/// Fuzz entrypoint for Target 08 (`solvers_and_smoothing`).
pub fn fuzz_solvers_and_smoothing(u: &mut Unstructured<'_>) -> arbitrary::Result<()> {
    match draw_regime(u)? {
        Regime::Adversarial => run_adversarial(u),
        Regime::Smooth => run_smooth(u),
    }
}
