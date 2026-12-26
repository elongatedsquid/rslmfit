//! Reusable 1D built-in model generators and `Arc`-aliased vs unshared expression DAG builders
//! shared across Layer 3 fuzz targets (Targets 04, 05, and 06).

use arbitrary::Unstructured;
use rslmfit::models::{
    BSpline, BiExponential, BilateralHypermet, Bortel, BoseEinstein, BoundaryMode, Chebyshev,
    Constant, CrystalBall, DampedSine, DoniachSunjic, ErfcStep, Exponential, Fano, FermiDirac,
    Gaussian, Hill, Hypermet,
    Linear, LogPolynomial, LogisticStep, Lorentzian, MichaelisMenten, Moffat, PearsonVII, Planck,
    Polynomial, PowerLaw, PseudoVoigt, Quadratic, ResolutionCurve, Sine, SkewedGaussian,
    SplitGaussian, StretchedExponential, StudentsTPeak, Voigt,
};
use rslmfit::{BinaryOp, Model, Parameter, Parameters};

use crate::rng::{Regime, draw_adversarial_f64, draw_smooth_f64};

/// Structurally equivalent pair of 1D expression graphs for CSE differential testing.
///
/// `shared_dag` may reuse `Arc<ExprNode<f64>>` subtrees (exercising bytecode tape CSE)
/// while `unshared_tree` is deep-rebuilt with distinct `Arc` allocations (`n_cse == 0`).
#[derive(Debug, Clone)]
pub struct GeneratedDag1D {
    /// Expression DAG that may share `Arc<ExprNode<f64>>` subtrees across branches.
    pub shared_dag: Model<f64>,
    /// Structurally identical expression tree with distinct `Arc<ExprNode<f64>>` allocations.
    pub unshared_tree: Model<f64>,
    /// Parameter table covering every leaf parameter in both `shared_dag` and `unshared_tree`.
    pub params: Parameters,
}

impl GeneratedDag1D {
    /// Return `(x_kink, exclusion_margin)` pairs for every `SplitGaussian` center and
    /// `CrystalBall` Gaussian/power-law join present in this DAG.
    pub fn kink_x_coords(&self) -> Vec<(f64, f64)> {
        model_kink_x_coords(&self.shared_dag, &self.params)
    }
}

/// Collect `(x_kink, exclusion_margin)` pairs for `SplitGaussian` and `CrystalBall` leaves
/// so finite-difference checks skip $C^1$ join discontinuities.
pub(crate) fn model_kink_x_coords(model: &Model<f64>, params: &Parameters) -> Vec<(f64, f64)> {
    let mut kinks = Vec::new();
    for leaf in model.leaves() {
        let pfx = leaf.prefix();
        match leaf.kind_name() {
            "SplitGaussian" => {
                if let (Ok(mu), Ok(sl), Ok(sr)) = (
                    params.value(format!("{pfx}center")),
                    params.value(format!("{pfx}sigma_left")),
                    params.value(format!("{pfx}sigma_right")),
                ) {
                    kinks.push((mu, 0.08 * sl.max(sr).max(1.0)));
                }
            }
            "CrystalBall" => {
                if let (Ok(mu), Ok(sig), Ok(alpha)) = (
                    params.value(format!("{pfx}center")),
                    params.value(format!("{pfx}sigma")),
                    params.value(format!("{pfx}alpha")),
                ) {
                    let join_x = alpha.mul_add(-sig, mu);
                    kinks.push((join_x, 0.08 * sig.max(1.0)));
                }
            }
            _ => {}
        }
    }
    kinks
}

#[derive(Debug, Clone)]
enum LeafKind1D {
    Bortel,
    Gaussian,
    SplitGaussian,
    SkewedGaussian,
    Hill,
    MichaelisMenten,
    StretchedExponential,
    Planck,
    FermiDirac,
    BoseEinstein,
    Lorentzian,
    PseudoVoigt,
    Sine,
    DampedSine,
    Exponential,
    BiExponential,
    PowerLaw,
    LogPolynomial {
        degree: usize,
        pivot: f64,
    },
    ResolutionCurve,
    Constant,
    Linear {
        pivot: f64,
    },
    Quadratic {
        pivot: f64,
    },
    Polynomial {
        degree: usize,
        pivot: f64,
    },
    Chebyshev {
        degree: usize,
        x_min: f64,
        x_max: f64,
    },
    DoniachSunjic,
    Fano,
    PearsonVII,
    StudentsTPeak,
    Moffat,
    CrystalBall,
    Hypermet,
    BilateralHypermet,
    BSpline {
        degree: usize,
        n_basis: usize,
        x_min: f64,
        x_max: f64,
        mode: BoundaryMode,
    },
    ErfcStep,
    LogisticStep,
    Voigt,
}

impl LeafKind1D {
    fn instantiate(&self, prefix: &str) -> Model<f64> {
        match *self {
            Self::Bortel => Model::leaf(Bortel::new(prefix)),
            Self::Gaussian => Model::leaf(Gaussian::new(prefix)),
            Self::SplitGaussian => Model::leaf(SplitGaussian::new(prefix)),
            Self::SkewedGaussian => Model::leaf(SkewedGaussian::new(prefix)),
            Self::Hill => Model::leaf(Hill::new(prefix)),
            Self::MichaelisMenten => Model::leaf(MichaelisMenten::new(prefix)),
            Self::StretchedExponential => Model::leaf(StretchedExponential::new(prefix)),
            Self::Planck => Model::leaf(Planck::new(prefix)),
            Self::FermiDirac => Model::leaf(FermiDirac::new(prefix)),
            Self::BoseEinstein => Model::leaf(BoseEinstein::new(prefix)),
            Self::Lorentzian => Model::leaf(Lorentzian::new(prefix)),
            Self::PseudoVoigt => Model::leaf(PseudoVoigt::new(prefix)),
            Self::Sine => Model::leaf(Sine::new(prefix)),
            Self::DampedSine => Model::leaf(DampedSine::new(prefix)),
            Self::Exponential => Model::leaf(Exponential::new(prefix)),
            Self::BiExponential => Model::leaf(BiExponential::new(prefix)),
            Self::PowerLaw => Model::leaf(PowerLaw::new(prefix)),
            Self::LogPolynomial { degree, pivot } => {
                Model::leaf(LogPolynomial::new(prefix, degree).with_pivot(pivot))
            }
            Self::ResolutionCurve => Model::leaf(ResolutionCurve::new(prefix)),
            Self::Constant => Model::leaf(Constant::new(prefix)),
            Self::Linear { pivot } => Model::leaf(Linear::new(prefix).with_pivot(pivot)),
            Self::Quadratic { pivot } => Model::leaf(Quadratic::new(prefix).with_pivot(pivot)),
            Self::Polynomial { degree, pivot } => {
                Model::leaf(Polynomial::new(prefix, degree).with_pivot(pivot))
            }
            Self::Chebyshev {
                degree,
                x_min,
                x_max,
            } => Model::leaf(Chebyshev::new(prefix, degree).with_window(x_min, x_max)),
            Self::DoniachSunjic => Model::leaf(DoniachSunjic::new(prefix)),
            Self::Fano => Model::leaf(Fano::new(prefix)),
            Self::PearsonVII => Model::leaf(PearsonVII::new(prefix)),
            Self::StudentsTPeak => Model::leaf(StudentsTPeak::new(prefix)),
            Self::Moffat => Model::leaf(Moffat::new(prefix)),
            Self::CrystalBall => Model::leaf(CrystalBall::new(prefix)),
            Self::Hypermet => Model::leaf(Hypermet::new(prefix)),
            Self::BilateralHypermet => Model::leaf(BilateralHypermet::new(prefix)),
            Self::BSpline {
                degree,
                n_basis,
                x_min,
                x_max,
                mode,
            } => Model::leaf(
                BSpline::uniform(prefix, x_min, x_max, n_basis, degree)
                    .expect("valid uniform BSpline")
                    .with_boundary_mode(mode),
            ),
            Self::ErfcStep => Model::leaf(ErfcStep::new(prefix)),
            Self::LogisticStep => Model::leaf(LogisticStep::new(prefix)),
            Self::Voigt => Model::leaf(Voigt::new(prefix)),
        }
    }
}

#[derive(Debug, Clone)]
struct LeafSpec1D {
    prefix: String,
    kind: LeafKind1D,
}

impl LeafSpec1D {
    fn instantiate(&self) -> Model<f64> {
        self.kind.instantiate(&self.prefix)
    }
}

/// Draw a smooth parameter value respecting each built-in component's physical domain
/// (strictly positive widths/scales/temperatures, interior fractions, bounded exponents).
fn draw_smooth_leaf_param(
    u: &mut Unstructured<'_>,
    kind: &LeafKind1D,
    local_name: &str,
) -> arbitrary::Result<f64> {
    match (kind, local_name) {
        (LeafKind1D::SkewedGaussian, "gamma") => draw_smooth_f64(u, -2.5, 2.5),
        (LeafKind1D::DoniachSunjic, "alpha") => draw_smooth_f64(u, 0.1, 0.85),
        (
            _,
            "sigma" | "sigma_left" | "sigma_right" | "gamma" | "hwhm" | "alpha" | "tau"
            | "high_tau" | "width" | "temperature" | "kt" | "k_half" | "k_m",
        ) => draw_smooth_f64(u, 0.25, 4.0),
        (LeafKind1D::PseudoVoigt, "fraction")
        | (LeafKind1D::Hypermet, "tail_fraction") => draw_smooth_f64(u, 0.1, 0.9),
        (LeafKind1D::BilateralHypermet, "tail_fraction" | "high_tail_fraction") => {
            draw_smooth_f64(u, 0.05, 0.4)
        }
        (LeafKind1D::CrystalBall, "n") => draw_smooth_f64(u, 1.35, 5.0),
        (LeafKind1D::Hill, "n") => draw_smooth_f64(u, 0.5, 3.5),
        (LeafKind1D::StretchedExponential, "beta") => draw_smooth_f64(u, 0.4, 2.5),
        (LeafKind1D::PearsonVII, "m") => draw_smooth_f64(u, 0.8, 4.5),
        (LeafKind1D::StudentsTPeak, "nu") => draw_smooth_f64(u, 0.6, 6.0),
        (LeafKind1D::Moffat, "beta") => draw_smooth_f64(u, 0.6, 4.5),
        (LeafKind1D::BoseEinstein, "mu") => draw_smooth_f64(u, -3.5, -0.35),
        (LeafKind1D::Sine | LeafKind1D::DampedSine, "frequency") => draw_smooth_f64(u, 0.25, 3.0),
        (LeafKind1D::DampedSine, "decay")
        | (LeafKind1D::BiExponential, "decay_1" | "decay_2") => draw_smooth_f64(u, 0.1, 1.2),
        (LeafKind1D::Exponential, "decay") => draw_smooth_f64(u, -0.3, 0.8),
        (LeafKind1D::PowerLaw, "exponent") => draw_smooth_f64(u, -2.0, 2.0),
        (LeafKind1D::LogPolynomial { degree, .. }, _) => {
            let cap = if *degree >= 3 { 0.2 } else { 0.5 };
            draw_smooth_f64(u, -cap, cap)
        }
        (LeafKind1D::ResolutionCurve, "a" | "b" | "c") => draw_smooth_f64(u, 0.3, 2.5),
        (
            LeafKind1D::Polynomial { .. } | LeafKind1D::Chebyshev { .. },
            name,
        ) if name.starts_with('c') => draw_smooth_f64(u, -0.6, 0.6),
        (
            LeafKind1D::Bortel
            | LeafKind1D::Voigt
            | LeafKind1D::Hypermet
            | LeafKind1D::BilateralHypermet,
            "area",
        ) => draw_smooth_f64(u, 0.5, 6.0),
        (
            LeafKind1D::Gaussian
            | LeafKind1D::SplitGaussian
            | LeafKind1D::SkewedGaussian
            | LeafKind1D::Lorentzian
            | LeafKind1D::PseudoVoigt
            | LeafKind1D::Planck
            | LeafKind1D::FermiDirac
            | LeafKind1D::BoseEinstein
            | LeafKind1D::PearsonVII
            | LeafKind1D::StudentsTPeak
            | LeafKind1D::Moffat
            | LeafKind1D::CrystalBall,
            "amplitude",
        )
        | (LeafKind1D::Hypermet | LeafKind1D::BilateralHypermet, "step_amplitude") => {
            draw_smooth_f64(u, 0.5, 6.0)
        }
        (_, "center" | "mu") => draw_smooth_f64(u, -2.5, 2.5),
        (LeafKind1D::Fano, "q") => draw_smooth_f64(u, -3.0, 3.0),
        _ => draw_smooth_f64(u, -3.0, 3.0),
    }
}

fn draw_leaf_spec_1d(
    u: &mut Unstructured<'_>,
    prefix: &str,
    regime: Regime,
    tag: u8,
) -> arbitrary::Result<LeafSpec1D> {
    let kind = match tag % 36 {
        0 => LeafKind1D::Bortel,
        1 => LeafKind1D::Gaussian,
        2 => LeafKind1D::SplitGaussian,
        3 => LeafKind1D::SkewedGaussian,
        4 => LeafKind1D::Hill,
        5 => LeafKind1D::MichaelisMenten,
        6 => LeafKind1D::StretchedExponential,
        7 => LeafKind1D::Planck,
        8 => LeafKind1D::FermiDirac,
        9 => LeafKind1D::BoseEinstein,
        10 => LeafKind1D::Lorentzian,
        11 => LeafKind1D::PseudoVoigt,
        12 => LeafKind1D::Sine,
        13 => LeafKind1D::DampedSine,
        14 => LeafKind1D::Exponential,
        15 => LeafKind1D::BiExponential,
        16 => LeafKind1D::PowerLaw,
        17 => LeafKind1D::LogPolynomial {
            degree: u.int_in_range(0_usize..=4)?,
            pivot: match regime {
                Regime::Adversarial => draw_adversarial_f64(u)?,
                Regime::Smooth => draw_smooth_f64(u, 0.75, 3.5)?,
            },
        },
        18 => LeafKind1D::ResolutionCurve,
        19 => LeafKind1D::Constant,
        20 => LeafKind1D::Linear {
            pivot: match regime {
                Regime::Adversarial => draw_adversarial_f64(u)?,
                Regime::Smooth => draw_smooth_f64(u, -2.0, 2.0)?,
            },
        },
        21 => LeafKind1D::Quadratic {
            pivot: match regime {
                Regime::Adversarial => draw_adversarial_f64(u)?,
                Regime::Smooth => draw_smooth_f64(u, -2.0, 2.0)?,
            },
        },
        22 => LeafKind1D::Polynomial {
            degree: u.int_in_range(0_usize..=6)?,
            pivot: match regime {
                Regime::Adversarial => draw_adversarial_f64(u)?,
                Regime::Smooth => draw_smooth_f64(u, -1.5, 1.5)?,
            },
        },
        23 => {
            let x_min = -8.0_f64;
            let x_max = 8.0_f64;
            LeafKind1D::Chebyshev {
                degree: u.int_in_range(0_usize..=6)?,
                x_min,
                x_max,
            }
        }
        24 => LeafKind1D::DoniachSunjic,
        25 => LeafKind1D::Fano,
        26 => LeafKind1D::PearsonVII,
        27 => LeafKind1D::StudentsTPeak,
        28 => LeafKind1D::Moffat,
        29 => LeafKind1D::CrystalBall,
        30 => LeafKind1D::Hypermet,
        35 => LeafKind1D::BilateralHypermet,
        31 => {
            let degree = u.int_in_range(0_usize..=3)?;
            let n_basis = degree + 1 + u.int_in_range(0_usize..=3)?;
            let mode = if u.arbitrary::<bool>()? {
                BoundaryMode::Zero
            } else {
                BoundaryMode::Clamp
            };
            LeafKind1D::BSpline {
                degree,
                n_basis,
                x_min: -8.0,
                x_max: 8.0,
                mode,
            }
        }
        32 => LeafKind1D::ErfcStep,
        33 => LeafKind1D::LogisticStep,
        _ => LeafKind1D::Voigt,
    };
    Ok(LeafSpec1D {
        prefix: prefix.to_owned(),
        kind,
    })
}

fn leaf_params_for_spec(
    u: &mut Unstructured<'_>,
    spec: &LeafSpec1D,
    model: &Model<f64>,
    regime: Regime,
) -> arbitrary::Result<Vec<(String, f64)>> {
    let leaves = model.leaves();
    let leaf = &leaves[0];
    let pfx = leaf.prefix();
    let mut out = Vec::with_capacity(leaf.param_specs().len());
    for ps in leaf.param_specs() {
        let full = format!("{pfx}{}", ps.name);
        let val = match regime {
            Regime::Adversarial => draw_adversarial_f64(u)?,
            Regime::Smooth => draw_smooth_leaf_param(u, &spec.kind, ps.name)?,
        };
        out.push((full, val));
    }
    Ok(out)
}

type LeafWithParams = (Model<f64>, Vec<(String, f64)>);

/// Draw one of the 35 built-in 1D model components across all 11 families in
/// `rslmfit::models`, returning `(Model<f64>, Vec<(full_param_name, value)>)`.
#[allow(clippy::type_complexity)]
pub fn draw_builtin_leaf_1d(
    u: &mut Unstructured<'_>,
    prefix: &str,
    regime: Regime,
) -> arbitrary::Result<(Model<f64>, Vec<(String, f64)>)> {
    let tag = u.int_in_range(0_u8..=34)?;
    draw_builtin_leaf_1d_by_tag(u, prefix, regime, tag)
}

/// Instantiate the built-in 1D leaf selected by `tag % 35` with parameters drawn under `regime`.
pub(crate) fn draw_builtin_leaf_1d_by_tag(
    u: &mut Unstructured<'_>,
    prefix: &str,
    regime: Regime,
    tag: u8,
) -> arbitrary::Result<LeafWithParams> {
    let spec = draw_leaf_spec_1d(u, prefix, regime, tag)?;
    let model = spec.instantiate();
    let vals = leaf_params_for_spec(u, &spec, &model, regime)?;
    Ok((model, vals))
}

/// Draw a strictly positive smooth 1D leaf (`Gaussian` or `Lorentzian` with positive amplitude)
/// plus a constant offset so denominators in `Smooth` division nodes stay well away from zero.
fn draw_safe_positive_leaf(
    u: &mut Unstructured<'_>,
    prefix: &str,
) -> arbitrary::Result<(LeafSpec1D, LeafWithParams)> {
    let tag = if u.arbitrary::<bool>()? { 1_u8 } else { 10_u8 };
    let spec = draw_leaf_spec_1d(u, prefix, Regime::Smooth, tag)?;
    let model = spec.instantiate();
    let vals = leaf_params_for_spec(u, &spec, &model, Regime::Smooth)?;
    Ok((spec, (model, vals)))
}

#[derive(Debug, Clone, Copy)]
enum ExprSpec {
    Leaf(usize),
    Const(f64),
    Neg(usize),
    Binary {
        op: BinaryOp,
        lhs: usize,
        rhs: usize,
    },
}

struct DagBuilder {
    leaves: Vec<LeafSpec1D>,
    leaf_param_vals: Vec<(String, f64)>,
    specs: Vec<ExprSpec>,
    shared: Vec<Model<f64>>,
    heights: Vec<usize>,
    max_leaves: usize,
}

impl DagBuilder {
    const fn new(max_leaves: usize) -> Self {
        Self {
            leaves: Vec::new(),
            leaf_param_vals: Vec::new(),
            specs: Vec::new(),
            shared: Vec::new(),
            heights: Vec::new(),
            max_leaves,
        }
    }

    fn push_leaf(&mut self, spec: LeafSpec1D, model: Model<f64>, vals: Vec<(String, f64)>) -> usize {
        let leaf_idx = self.leaves.len();
        self.leaves.push(spec);
        self.leaf_param_vals.extend(vals);
        let node_idx = self.specs.len();
        self.specs.push(ExprSpec::Leaf(leaf_idx));
        self.shared.push(model);
        self.heights.push(0);
        node_idx
    }

    fn push_const(&mut self, c: f64) -> usize {
        let node_idx = self.specs.len();
        self.specs.push(ExprSpec::Const(c));
        self.shared.push(Model::constant(c));
        self.heights.push(0);
        node_idx
    }

    fn push_neg(&mut self, inner: usize) -> usize {
        let node_idx = self.specs.len();
        let h = self.heights[inner] + 1;
        let model = -self.shared[inner].clone();
        self.specs.push(ExprSpec::Neg(inner));
        self.shared.push(model);
        self.heights.push(h);
        node_idx
    }

    fn push_binary(&mut self, op: BinaryOp, lhs: usize, rhs: usize) -> usize {
        let node_idx = self.specs.len();
        let h = self.heights[lhs].max(self.heights[rhs]) + 1;
        let a = self.shared[lhs].clone();
        let b = self.shared[rhs].clone();
        let model = match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
        };
        self.specs.push(ExprSpec::Binary { op, lhs, rhs });
        self.shared.push(model);
        self.heights.push(h);
        node_idx
    }

    fn pick_existing_under(&self, u: &mut Unstructured<'_>, max_height: usize) -> arbitrary::Result<Option<usize>> {
        let count = self
            .heights
            .iter()
            .filter(|&&h| h <= max_height)
            .count();
        if count == 0 {
            return Ok(None);
        }
        let target = u.int_in_range(0..=count - 1)?;
        let mut seen = 0_usize;
        for (idx, &h) in self.heights.iter().enumerate() {
            if h <= max_height {
                if seen == target {
                    return Ok(Some(idx));
                }
                seen += 1;
            }
        }
        Ok(None)
    }

    fn build_unshared(&self, node_idx: usize) -> Model<f64> {
        match self.specs[node_idx] {
            ExprSpec::Leaf(leaf_idx) => self.leaves[leaf_idx].instantiate(),
            ExprSpec::Const(c) => Model::constant(c),
            ExprSpec::Neg(inner) => -self.build_unshared(inner),
            ExprSpec::Binary { op, lhs, rhs } => {
                let a = self.build_unshared(lhs);
                let b = self.build_unshared(rhs);
                match op {
                    BinaryOp::Add => a + b,
                    BinaryOp::Sub => a - b,
                    BinaryOp::Mul => a * b,
                    BinaryOp::Div => a / b,
                }
            }
        }
    }

    fn build_node(
        &mut self,
        u: &mut Unstructured<'_>,
        rem_depth: usize,
        regime: Regime,
    ) -> arbitrary::Result<usize> {
        // With probability 0.5, alias an already-built node whose height preserves `rem_depth`
        // so the resulting DAG exercises bytecode tape CSE register recycling.
        if !self.shared.is_empty() && u.arbitrary::<bool>()?
            && let Some(idx) = self.pick_existing_under(u, rem_depth)?
        {
            return Ok(idx);
        }

        if rem_depth == 0 || self.leaves.len() >= self.max_leaves || u.is_empty() {
            if self.leaves.len() < self.max_leaves && (self.leaves.is_empty() || u.int_in_range(0_u8..=3)? < 3) {
                let prefix = format!("l{}_", self.leaves.len());
                let tag = u.int_in_range(0_u8..=34)?;
                let spec = draw_leaf_spec_1d(u, &prefix, regime, tag)?;
                let model = spec.instantiate();
                let vals = leaf_params_for_spec(u, &spec, &model, regime)?;
                return Ok(self.push_leaf(spec, model, vals));
            }
            let c = match regime {
                Regime::Adversarial => draw_adversarial_f64(u)?,
                Regime::Smooth => draw_smooth_f64(u, -2.5, 2.5)?,
            };
            return Ok(self.push_const(c));
        }

        let choice = u.int_in_range(0_u8..=9)?;
        if choice == 0 {
            let inner = self.build_node(u, rem_depth - 1, regime)?;
            return Ok(self.push_neg(inner));
        }
        let op = match u.int_in_range(0_u8..=3)? {
            0 => BinaryOp::Add,
            1 => BinaryOp::Sub,
            2 => BinaryOp::Mul,
            _ => BinaryOp::Div,
        };
        let lhs = self.build_node(u, rem_depth - 1, regime)?;
        let rhs = if op == BinaryOp::Div && regime == Regime::Smooth {
            // Keep smooth division denominators strictly bounded away from zero (>= 1.5).
            if self.leaves.len() < self.max_leaves && u.arbitrary::<bool>()? {
                let prefix = format!("l{}_", self.leaves.len());
                let (spec, (model, vals)) = draw_safe_positive_leaf(u, &prefix)?;
                let pos_idx = self.push_leaf(spec, model, vals);
                let c_idx = self.push_const(draw_smooth_f64(u, 1.5, 4.0)?);
                self.push_binary(BinaryOp::Add, pos_idx, c_idx)
            } else {
                self.push_const(draw_smooth_f64(u, 1.5, 4.0)?)
            }
        } else {
            self.build_node(u, rem_depth - 1, regime)?
        };
        Ok(self.push_binary(op, lhs, rhs))
    }
}

/// Draw a random 1D expression DAG bounded by `max_depth` and `max_leaves`, returning both
/// the `Arc`-aliased `shared_dag` and a structurally identical unshared deep-rebuilt `unshared_tree`.
pub fn draw_dag_1d(
    u: &mut Unstructured<'_>,
    max_depth: usize,
    max_leaves: usize,
    regime: Regime,
) -> arbitrary::Result<GeneratedDag1D> {
    let cap_depth = max_depth.min(4);
    let cap_leaves = max_leaves.clamp(1, 6);
    let mut builder = DagBuilder::new(cap_leaves);
    let depth = u.int_in_range(0_usize..=cap_depth)?;
    let root_idx = builder.build_node(u, depth, regime)?;

    let shared_dag = builder.shared[root_idx].clone();
    let unshared_tree = builder.build_unshared(root_idx);

    let mut params = Parameters::new();
    for (name, val) in builder.leaf_param_vals {
        let p = Parameter::new(name, val);
        params
            .insert(p)
            .expect("generated leaf prefixes are strictly distinct");
    }

    Ok(GeneratedDag1D {
        shared_dag,
        unshared_tree,
        params,
    })
}
