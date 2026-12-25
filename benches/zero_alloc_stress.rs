//! Dedicated zero-allocation verification and allocation-audit stress benchmark.
//!
//! Installs a thin `CountingAlloc` wrapper around `std::alloc::System` to measure
//! exact heap allocation counts and bytes in hot loops across:
//! - Compiled bytecode tape (`eval`, `eval_and_jacobian`, `eval_directional_d2`)
//!   for all 11 built-in model families, ties, bounds, and `EvalScratch` reuse,
//! - 1D & 2D DAG operators (`warp_x`, `integrate_bins`, `integrate_bins_2d`,
//!   `convolve`, `convolve_grid`, `convolve_2d`, `convolve_grid_2d`, `FixedCurve`),
//! - `special` (`erf`, `erfc`, `erfcx`, `faddeeva_w`) and `autodiff` (`Dual`, `Jet2`),
//! - Allocation audit for `OdeComponent` (`DormandPrince`, `TrBdf2`) and
//!   `Pde1DComponent` / `Pde2DComponent`.

#![allow(
    clippy::cargo_common_metadata,
    clippy::multiple_crate_versions,
    clippy::suboptimal_flops
)]

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::TAU;
use std::hint::black_box;
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use common::{BenchConfig, make_grid_2d, parse_args};
use rslmfit::models::{
    BSpline, BiExponential, Bortel, BoseEinstein, Chebyshev, Constant, CrystalBall, DampedSine,
    DoniachSunjic, ErfcStep, Exponential, Fano, FermiDirac, Gaussian, Gaussian2D, Hill, Hypermet,
    Linear, LogPolynomial, LogisticStep, Lorentzian, MichaelisMenten, Moffat, PearsonVII, Planck,
    Polynomial, PowerLaw, PseudoVoigt, Quadratic, ResolutionCurve, Sine, SkewedGaussian,
    SplitGaussian, StretchedExponential, StudentsTPeak, TensorBSpline2D, Voigt,
};
use rslmfit::special::{erf, erfc, erfcx, faddeeva_w};
use rslmfit::{
    CompiledModel, Dual, EvalScratch, Extrapolation, FixedCurve, GaussOrder, Jet2, Model,
    OdeConfig, OdeMethod, ParamLinearity, ParamSpec, Pde1DConfig, Pde2DConfig, PdeBoundary, Scalar,
    Tie, bin_intervals, bin_intervals_2d, ode_component, pde_1d_component, pde_2d_component,
    tie_expr,
};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Debug, Clone)]
struct AllocRow {
    name: String,
    mode: &'static str,
    iters: usize,
    total_allocs: usize,
    total_bytes: usize,
    elapsed: Duration,
    passed: bool,
}

struct ZeroAllocRunner {
    config: BenchConfig,
    registered: Vec<String>,
    rows: Vec<AllocRow>,
}

impl ZeroAllocRunner {
    const fn new(config: BenchConfig) -> Self {
        Self {
            config,
            registered: Vec::new(),
            rows: Vec::new(),
        }
    }

    fn run_checked<T, F>(&mut self, name: &str, require_zero: bool, default_iters: usize, mut f: F)
    where
        F: FnMut() -> T,
    {
        self.registered.push(name.to_owned());
        if self.config.list_only || !self.config.matches(name) {
            return;
        }

        let iters = self.config.resolve_iters(default_iters);
        for _ in 0..self.config.warmup.max(1) {
            black_box(f());
        }

        let allocs_before = ALLOC_COUNT.load(Ordering::SeqCst);
        let bytes_before = ALLOC_BYTES.load(Ordering::SeqCst);
        let start = Instant::now();
        for _ in 0..iters {
            black_box(f());
        }
        let elapsed = start.elapsed();
        let total_allocs = ALLOC_COUNT.load(Ordering::SeqCst) - allocs_before;
        let total_bytes = ALLOC_BYTES.load(Ordering::SeqCst) - bytes_before;

        let enforced = require_zero || self.config.strict;
        let passed = !enforced || total_allocs == 0;
        self.rows.push(AllocRow {
            name: name.to_owned(),
            mode: if enforced { "STRICT=0" } else { "AUDIT" },
            iters,
            total_allocs,
            total_bytes,
            elapsed,
            passed,
        });
    }

    fn finish(self) {
        if self.config.list_only {
            for name in &self.registered {
                println!("{name}");
            }
            return;
        }

        for req in &self.config.scenarios {
            if req != "all" && !self.registered.iter().any(|r| r == req) {
                eprintln!(
                    "error: unknown scenario '{req}' for {}. Available: {}",
                    self.config.bin_name,
                    self.registered.join(", ")
                );
                process::exit(2);
            }
        }

        println!(
            "\n=== {} (scale={}, strict={}) ===",
            self.config.bin_name,
            self.config.scale.as_str(),
            self.config.strict
        );
        println!(
            "{:<36} {:<9} {:>6} {:>10} {:>12} {:>12} {:>6}",
            "scenario", "mode", "iters", "allocs", "bytes", "per_iter_us", "status"
        );
        println!("{}", "-".repeat(98));

        let mut failures = 0_usize;
        for row in &self.rows {
            let per_iter_us = (row.elapsed.as_secs_f64() * 1e6) / (row.iters as f64);
            let status = if row.passed { "PASS" } else { "FAIL" };
            if !row.passed {
                failures += 1;
            }
            println!(
                "{:<36} {:<9} {:>6} {:>10} {:>12} {:>12.2} {:>6}",
                row.name,
                row.mode,
                row.iters,
                row.total_allocs,
                row.total_bytes,
                per_iter_us,
                status
            );
        }

        if failures > 0 {
            eprintln!(
                "\nZERO-ALLOC VERIFICATION FAILED: {failures} scenario(s) allocated on the heap!"
            );
            process::exit(1);
        }
    }
}

fn eval_all_tape_modes<X>(
    compiled: &CompiledModel<X>,
    scratch: &mut EvalScratch,
    x: &[X],
    phi: &[f64],
    vel: &[f64],
) -> f64
where
    X: Copy + Send + Sync + 'static,
{
    let v = compiled.eval(scratch, x, phi).unwrap();
    let s0 = v[0] + v[v.len() - 1];
    let (vj, jac) = compiled.eval_and_jacobian(scratch, x, phi).unwrap();
    let s1 = vj[0] + jac.first().copied().unwrap_or(0.0);
    let s2 = compiled
        .eval_directional_d2(scratch, x, phi, vel)
        .unwrap()
        .map_or(0.0, |d2| d2[0]);
    s0 + s1 + s2
}

fn main() {
    let config = parse_args("zero_alloc_stress");
    let scale = config.scale;
    let mut runner = ZeroAllocRunner::new(config);

    let n1d = scale.pick(128_usize, 512, 2048);
    let x1d: Vec<f64> = (0..n1d)
        .map(|i| 1.0 + 99.0 * (i as f64) / ((n1d - 1) as f64))
        .collect();

    // 1. Composite multi-peak spectroscopy model with ties (alias + tie_expr!) & bounds
    {
        let g = Gaussian::new("g_");
        let l = Lorentzian::new("l_");
        let v = Voigt::new("v_");
        let b = Bortel::new("b_");
        let h = Hypermet::new("h_");
        let bg = Linear::new("bg_");
        let model = g.clone() + l.clone() + v.clone() + b.clone() + h.clone() + bg;
        let mut p = model.make_params().unwrap();
        p.set(g.center(), 20.0).unwrap().bounds(5.0, 95.0).unwrap();
        p.set(g.sigma(), 2.2).unwrap().bounds(0.2, 10.0).unwrap();
        p.set(l.center(), 35.0).unwrap().bounds(5.0, 95.0).unwrap();
        p.tie(l.gamma(), Tie::alias(g.sigma())).unwrap();
        p.set(v.center(), 50.0).unwrap().bounds(5.0, 95.0).unwrap();
        p.set(b.center(), 65.0).unwrap().bounds(5.0, 95.0).unwrap();
        p.set(h.center(), 80.0).unwrap().bounds(5.0, 95.0).unwrap();
        p.tie(h.sigma(), tie_expr!([g.sigma()], |v| v[0] * 0.5 + 0.4))
            .unwrap();
        let compiled = model.compile(&p).unwrap();
        let phi = compiled.initial_phi().to_vec();
        let vel = vec![0.01_f64; compiled.n_free()];
        let mut scratch = EvalScratch::new(&compiled, x1d.len());

        runner.run_checked("composite_tied_bounded", true, scale.pick(40, 120, 300), || {
            eval_all_tape_modes(&compiled, &mut scratch, &x1d, &phi, &vel)
        });
    }

    // 2. All remaining peak & spectroscopy models
    {
        let pv = PseudoVoigt::new("pv_");
        let sg = SkewedGaussian::new("sg_");
        let sp = SplitGaussian::new("sp_");
        let cb = CrystalBall::new("cb_");
        let ds = DoniachSunjic::new("ds_");
        let fn_m = Fano::new("fn_");
        let mf = Moffat::new("mf_");
        let p7 = PearsonVII::new("p7_");
        let st = StudentsTPeak::new("st_");
        let model = pv.clone()
            + sg.clone()
            + sp.clone()
            + cb.clone()
            + ds.clone()
            + fn_m.clone()
            + mf.clone()
            + p7.clone()
            + st.clone();
        let mut p = model.make_params().unwrap();
        for (idx, center_key) in [
            pv.center(),
            sg.center(),
            sp.center(),
            cb.center(),
            ds.center(),
            fn_m.center(),
            mf.center(),
            p7.center(),
            st.center(),
        ]
        .into_iter()
        .enumerate()
        {
            p.set(center_key, 10.0 + 9.0 * (idx as f64)).unwrap();
        }
        let compiled = model.compile(&p).unwrap();
        let phi = compiled.initial_phi().to_vec();
        let vel = vec![0.01_f64; compiled.n_free()];
        let mut scratch = EvalScratch::new(&compiled, x1d.len());

        runner.run_checked("all_peak_and_spectroscopy", true, scale.pick(30, 80, 200), || {
            eval_all_tape_modes(&compiled, &mut scratch, &x1d, &phi, &vel)
        });
    }

    // 3. Physics, kinetics, periodic, step, and polynomial families
    {
        let x_pos: Vec<f64> = (0..n1d)
            .map(|i| 0.5 + 9.5 * (i as f64) / ((n1d - 1) as f64))
            .collect();
        let model = Exponential::new("ex_")
            + BiExponential::new("bi_")
            + PowerLaw::new("pw_")
            + LogPolynomial::new("lp_", 3)
            + ResolutionCurve::new("rc_")
            + Sine::new("sn_")
            + DampedSine::new("dm_")
            + Hill::new("hl_")
            + MichaelisMenten::new("mm_")
            + StretchedExponential::new("se_")
            + Planck::new("pl_")
            + FermiDirac::new("fd_")
            + BoseEinstein::new("be_")
            + ErfcStep::new("es_")
            + LogisticStep::new("ls_")
            + Constant::new("c0_")
            + Quadratic::new("qd_")
            + Polynomial::new("po_", 4)
            + Chebyshev::new("ch_", 4);
        let p = model.make_params().unwrap();
        let compiled = model.compile(&p).unwrap();
        let phi = compiled.initial_phi().to_vec();
        let vel = vec![0.01_f64; compiled.n_free()];
        let mut scratch = EvalScratch::new(&compiled, x_pos.len());

        runner.run_checked(
            "physics_kinetics_step_poly",
            true,
            scale.pick(25, 70, 180),
            || eval_all_tape_modes(&compiled, &mut scratch, &x_pos, &phi, &vel),
        );
    }

    // 4. 1D BSpline, 2D TensorBSpline2D, and Gaussian2D
    {
        let bs = BSpline::uniform("bs_", 1.0, 100.0, 14, 3).unwrap();
        let m1 = Model::leaf(bs);
        let p1 = m1.make_params().unwrap();
        let c1 = m1.compile(&p1).unwrap();
        let phi1 = c1.initial_phi().to_vec();
        let vel1 = vec![0.01_f64; c1.n_free()];
        let mut sc1 = EvalScratch::new(&c1, x1d.len());

        let nx = scale.pick(12_usize, 24, 48);
        let ny = scale.pick(12_usize, 24, 48);
        let xy = make_grid_2d(nx, ny, -2.0, -2.0, 4.0 / (nx as f64), 4.0 / (ny as f64));
        let tbs =
            TensorBSpline2D::uniform("tb_", -2.0, 2.0, 6, 3, -2.0, 2.0, 6, 3).unwrap();
        let g2 = Gaussian2D::new("g2_");
        let m_g2 = Model::leaf(g2);
        let p_g2 = m_g2.make_params().unwrap();
        let c_g2 = m_g2.compile(&p_g2).unwrap();
        let phi_g2 = c_g2.initial_phi().to_vec();
        let vel_g2 = vec![0.01_f64; c_g2.n_free()];
        let mut sc_g2 = EvalScratch::new(&c_g2, xy.len());

        let m_tbs = Model::leaf(tbs);
        let p_tbs = m_tbs.make_params().unwrap();
        let c_tbs = m_tbs.compile(&p_tbs).unwrap();
        let phi_tbs = c_tbs.initial_phi().to_vec();
        let vel_tbs = vec![0.01_f64; c_tbs.n_free()];
        let mut sc_tbs = EvalScratch::new(&c_tbs, xy.len());

        runner.run_checked("gaussian_2d", true, scale.pick(30, 80, 200), || {
            eval_all_tape_modes(&c_g2, &mut sc_g2, &xy, &phi_g2, &vel_g2)
        });
        runner.run_checked("bspline_1d", true, scale.pick(20, 60, 150), || {
            eval_all_tape_modes(&c1, &mut sc1, &x1d, &phi1, &vel1)
        });
        runner.run_checked("audit_tensor_bspline_2d", false, scale.pick(20, 60, 150), || {
            eval_all_tape_modes(&c_tbs, &mut sc_tbs, &xy, &phi_tbs, &vel_tbs)
        });
    }

    // 5. 1D DAG operators (isolated individually to pinpoint exact allocations)
    {
        let g = Gaussian::new("g_");
        let cal = Linear::new("cal_");
        let m_warp = Model::leaf(g).warp_x(Model::leaf(cal)).unwrap();
        let p_warp = m_warp.make_params().unwrap();
        let c_warp = m_warp.compile(&p_warp).unwrap();
        let phi_warp = c_warp.initial_phi().to_vec();
        let vel_warp = vec![0.01_f64; c_warp.n_free()];
        let mut sc_warp = EvalScratch::new(&c_warp, x1d.len());

        let curve_y: Vec<f64> = x1d.iter().map(|&v| v.sin() + 2.0).collect();
        let m_curve = Model::leaf(
            FixedCurve::from_xy("fc_", &x1d, &curve_y, Extrapolation::Clamp).unwrap(),
        );
        let p_curve = m_curve.make_params().unwrap();
        let c_curve = m_curve.compile(&p_curve).unwrap();
        let phi_curve = c_curve.initial_phi().to_vec();
        let vel_curve = vec![0.01_f64; c_curve.n_free()];
        let mut sc_curve = EvalScratch::new(&c_curve, x1d.len());

        let dx = x1d[1] - x1d[0];
        let m_bins = Model::leaf(Gaussian::new("gb_"))
            .integrate_bins(dx, GaussOrder::Five)
            .unwrap();
        let p_bins = m_bins.make_params().unwrap();
        let c_bins = m_bins.compile(&p_bins).unwrap();
        let phi_bins = c_bins.initial_phi().to_vec();
        let vel_bins = vec![0.01_f64; c_bins.n_free()];
        let mut sc_bins = EvalScratch::new(&c_bins, x1d.len());

        let m_edges = Model::leaf(Gaussian::new("ge_"))
            .integrate_bin_edges(GaussOrder::Five, true)
            .unwrap();
        let p_edges = m_edges.make_params().unwrap();
        let c_edges = m_edges.compile(&p_edges).unwrap();
        let phi_edges = c_edges.initial_phi().to_vec();
        let vel_edges = vec![0.01_f64; c_edges.n_free()];
        let edges: Vec<f64> = (0..=n1d)
            .map(|i| 1.0 + 99.0 * (i as f64) / (n1d as f64))
            .collect();
        let bins = bin_intervals(&edges).unwrap();
        let mut sc_edges = EvalScratch::new(&c_edges, bins.len());

        let sig = Gaussian::new("cs_");
        let kern = Gaussian::new("ck_");
        let m_conv_fft = Model::leaf(sig.clone())
            .convolve_grid(Model::leaf(kern.clone()), dx, 16)
            .unwrap();
        let mut p_cf = m_conv_fft.make_params().unwrap();
        p_cf.set(sig.center(), 50.0).unwrap();
        p_cf.fix(kern.center(), 0.0).unwrap();
        let c_cf = m_conv_fft.compile(&p_cf).unwrap();
        let phi_cf = c_cf.initial_phi().to_vec();
        let vel_cf = vec![0.01_f64; c_cf.n_free()];
        let mut sc_cf = EvalScratch::new(&c_cf, x1d.len());

        let m_conv_quad = Model::leaf(Gaussian::new("qs_"))
            .convolve(Model::leaf(Gaussian::new("qk_")), 4.0, 9)
            .unwrap();
        let p_cq = m_conv_quad.make_params().unwrap();
        let c_cq = m_conv_quad.compile(&p_cq).unwrap();
        let phi_cq = c_cq.initial_phi().to_vec();
        let vel_cq = vec![0.01_f64; c_cq.n_free()];
        let mut sc_cq = EvalScratch::new(&c_cq, x1d.len());

        runner.run_checked("fixed_curve_pchip", true, scale.pick(30, 80, 200), || {
            eval_all_tape_modes(&c_curve, &mut sc_curve, &x1d, &phi_curve, &vel_curve)
        });
        runner.run_checked("audit_warp_x", false, scale.pick(20, 60, 150), || {
            eval_all_tape_modes(&c_warp, &mut sc_warp, &x1d, &phi_warp, &vel_warp)
        });
        runner.run_checked("integrate_bins_1d", true, scale.pick(20, 60, 150), || {
            let a = eval_all_tape_modes(&c_bins, &mut sc_bins, &x1d, &phi_bins, &vel_bins);
            let b = eval_all_tape_modes(&c_edges, &mut sc_edges, &bins, &phi_edges, &vel_edges);
            a + b
        });
        runner.run_checked("audit_convolve_1d_fft", false, scale.pick(15, 40, 100), || {
            eval_all_tape_modes(&c_cf, &mut sc_cf, &x1d, &phi_cf, &vel_cf)
        });
        runner.run_checked("audit_convolve_1d_quad", false, scale.pick(15, 40, 100), || {
            eval_all_tape_modes(&c_cq, &mut sc_cq, &x1d, &phi_cq, &vel_cq)
        });
    }

    // 6. 2D DAG operators (isolated individually)
    {
        let nx = scale.pick(12_usize, 20, 32);
        let ny = scale.pick(12_usize, 20, 32);
        let dx = 0.25;
        let dy = 0.25;
        let xy = make_grid_2d(nx, ny, -1.5, -1.5, dx, dy);

        let sig = Gaussian2D::new("s2_");
        let psf = Gaussian2D::new("k2_");
        let m_fft2 = Model::leaf(sig)
            .convolve_grid_2d(Model::leaf(psf.clone()), dx, dy, 8, 8)
            .unwrap();
        let mut p_fft2 = m_fft2.make_params().unwrap();
        p_fft2.fix(psf.amplitude(), 1.0 / (TAU * 0.5 * 0.5)).unwrap();
        p_fft2.fix(psf.center_x(), 0.0).unwrap();
        p_fft2.fix(psf.center_y(), 0.0).unwrap();
        p_fft2.fix(psf.sigma_x(), 0.5).unwrap();
        p_fft2.fix(psf.sigma_y(), 0.5).unwrap();
        p_fft2.fix(psf.theta(), 0.0).unwrap();
        let c_fft2 = m_fft2.compile(&p_fft2).unwrap();
        let phi_fft2 = c_fft2.initial_phi().to_vec();
        let vel_fft2 = vec![0.01_f64; c_fft2.n_free()];
        let mut sc_fft2 = EvalScratch::new(&c_fft2, xy.len());

        let m_bins2 = Model::leaf(Gaussian2D::new("b2_"))
            .integrate_bin_edges_2d(GaussOrder::Three, true)
            .unwrap();
        let p_bins2 = m_bins2.make_params().unwrap();
        let c_bins2 = m_bins2.compile(&p_bins2).unwrap();
        let phi_bins2 = c_bins2.initial_phi().to_vec();
        let vel_bins2 = vec![0.01_f64; c_bins2.n_free()];
        let ex: Vec<f64> = (0..=nx).map(|i| dx.mul_add(i as f64, -1.5)).collect();
        let ey: Vec<f64> = (0..=ny).map(|i| dy.mul_add(i as f64, -1.5)).collect();
        let bins2 = bin_intervals_2d(&ex, &ey).unwrap();
        let mut sc_bins2 = EvalScratch::new(&c_bins2, bins2.len());

        runner.run_checked("audit_convolve_2d_fft", false, scale.pick(10, 30, 80), || {
            eval_all_tape_modes(&c_fft2, &mut sc_fft2, &xy, &phi_fft2, &vel_fft2)
        });
        runner.run_checked("integrate_bins_2d", true, scale.pick(10, 30, 80), || {
            eval_all_tape_modes(&c_bins2, &mut sc_bins2, &bins2, &phi_bins2, &vel_bins2)
        });
    }

    // 7. Special functions & autodiff (Dual, Jet2) tight loops
    {
        let n_eval = scale.pick(512_usize, 2048, 8192);
        runner.run_checked("special_and_autodiff", true, scale.pick(50, 150, 400), || {
            let mut acc = 0.0_f64;
            for i in 0..n_eval {
                let t = -4.0 + 8.0 * (i as f64) / (n_eval as f64);
                let (wr, wi) = faddeeva_w(t, 0.75);
                let d = Dual::variable(t).exp()
                    / (Dual::variable(t) * Dual::variable(t) + Dual::constant(1.0));
                let j = Jet2::new(t, 1.0, 0.25).sin() * Jet2::new(t, 0.5, -0.1).exp();
                acc += erf(t) + erfc(t) + erfcx(t.abs()) + wr + wi + d.eps + j.d2;
            }
            acc
        });
    }

    // 8. Allocation audit: ODE (Dormand-Prince & stiff TR-BDF2)
    {
        let t_grid: Vec<f64> = (0..scale.pick(32_usize, 64, 128))
            .map(|i| 0.1 * (i as f64))
            .collect();

        let ode_dp = ode_component!(
            prefix: "dp_",
            name: "BatemanDP",
            states: 3,
            t0: 0.0,
            params: [
                ParamSpec::new("a0", 10.0, ParamLinearity::Linear).with_min(0.0),
                ParamSpec::new("k1", 0.8, ParamLinearity::Nonlinear).with_min(1e-5),
                ParamSpec::new("k2", 0.3, ParamLinearity::Nonlinear).with_min(1e-5),
            ],
            init: |p| [p[0], S::constant(0.0), S::constant(0.0)],
            rhs: |_t, y, p| [-p[1] * y[0], p[1] * y[0] - p[2] * y[1], p[2] * y[1]],
        )
        .with_output_state(1)
        .with_config(OdeConfig::default().with_method(OdeMethod::Dopri5));

        let m_dp = Model::leaf(ode_dp);
        let p_dp = m_dp.make_params().unwrap();
        let c_dp = m_dp.compile(&p_dp).unwrap();
        let phi_dp = c_dp.initial_phi().to_vec();
        let vel_dp = vec![0.01_f64; c_dp.n_free()];
        let mut sc_dp = EvalScratch::new(&c_dp, t_grid.len());

        runner.run_checked("audit_ode_dormand_prince", false, scale.pick(10, 30, 80), || {
            eval_all_tape_modes(&c_dp, &mut sc_dp, &t_grid, &phi_dp, &vel_dp)
        });

        let ode_stiff = ode_component!(
            prefix: "st_",
            name: "StiffDecay",
            states: 2,
            t0: 0.0,
            params: [
                ParamSpec::new("a0", 1.0, ParamLinearity::Linear).with_min(0.0),
                ParamSpec::new("k_fast", 50.0, ParamLinearity::Nonlinear).with_min(1e-3),
                ParamSpec::new("k_slow", 0.5, ParamLinearity::Nonlinear).with_min(1e-4),
            ],
            init: |p| [p[0], S::constant(0.0)],
            rhs: |_t, y, p| [-p[1] * y[0], p[1] * y[0] - p[2] * y[1]],
        )
        .with_output_state(1)
        .with_config(OdeConfig::default().with_method(OdeMethod::StiffTrBdf2));

        let m_st = Model::leaf(ode_stiff);
        let p_st = m_st.make_params().unwrap();
        let c_st = m_st.compile(&p_st).unwrap();
        let phi_st = c_st.initial_phi().to_vec();
        let vel_st = vec![0.01_f64; c_st.n_free()];
        let mut sc_st = EvalScratch::new(&c_st, t_grid.len());

        runner.run_checked("audit_ode_stiff_trbdf2", false, scale.pick(5, 15, 40), || {
            eval_all_tape_modes(&c_st, &mut sc_st, &t_grid, &phi_st, &vel_st)
        });
    }

    // 9. Allocation audit: PDE 1D & PDE 2D
    {
        let pde1 = pde_1d_component!(
            prefix: "p1_",
            name: "Heat1D",
            x_domain: (0.0, 1.0),
            t0: 0.0,
            params: [
                ParamSpec::new("diff", 0.05, ParamLinearity::Nonlinear).with_min(1e-4),
                ParamSpec::new("amp", 1.0, ParamLinearity::Linear).with_min(0.0),
            ],
            init: |x, p| p[1] * S::constant((std::f64::consts::PI * x).sin()),
            diffusivity: |p| p[0],
            advection: |_p| S::constant(0.0),
            boundaries: |_t, _p| (
                PdeBoundary::Dirichlet(S::constant(0.0)),
                PdeBoundary::Dirichlet(S::constant(0.0)),
            ),
            reaction: |_x, _t, _u, _p| S::constant(0.0),
        )
        .with_config(Pde1DConfig {
            nx: 25,
            dt_max: 0.05,
            ..Pde1DConfig::default()
        });

        let m_p1 = Model::leaf(pde1);
        let p_p1 = m_p1.make_params().unwrap();
        let c_p1 = m_p1.compile(&p_p1).unwrap();
        let phi_p1 = c_p1.initial_phi().to_vec();
        let vel_p1 = vec![0.01_f64; c_p1.n_free()];
        let xt: Vec<[f64; 2]> = (1..=8).map(|i| [0.5, 0.05 * (i as f64)]).collect();
        let mut sc_p1 = EvalScratch::new(&c_p1, xt.len());

        runner.run_checked("audit_pde_1d", false, scale.pick(5, 15, 40), || {
            eval_all_tape_modes(&c_p1, &mut sc_p1, &xt, &phi_p1, &vel_p1)
        });

        let pde2 = pde_2d_component!(
            prefix: "p2_",
            name: "Heat2D",
            domain: ((0.0, 1.0), (0.0, 1.0)),
            t0: 0.0,
            params: [
                ParamSpec::new("diff", 0.05, ParamLinearity::Nonlinear).with_min(1e-4),
                ParamSpec::new("amp", 1.0, ParamLinearity::Linear).with_min(0.0),
            ],
            init: |x, y, p| {
                p[1] * S::constant(
                    (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin(),
                )
            },
            diffusivity: |p| (p[0], p[0]),
            advection: |_p| (S::constant(0.0), S::constant(0.0)),
            x_boundaries: |_y, _t, _p| (
                PdeBoundary::Dirichlet(S::constant(0.0)),
                PdeBoundary::Dirichlet(S::constant(0.0)),
            ),
            y_boundaries: |_x, _t, _p| (
                PdeBoundary::Dirichlet(S::constant(0.0)),
                PdeBoundary::Dirichlet(S::constant(0.0)),
            ),
            reaction: |_x, _y, _t, _u, _p| S::constant(0.0),
        )
        .with_config(Pde2DConfig {
            nx: 11,
            ny: 11,
            dt_max: 0.05,
            ..Pde2DConfig::default()
        });

        let m_p2 = Model::leaf(pde2);
        let p_p2 = m_p2.make_params().unwrap();
        let c_p2 = m_p2.compile(&p_p2).unwrap();
        let phi_p2 = c_p2.initial_phi().to_vec();
        let vel_p2 = vec![0.01_f64; c_p2.n_free()];
        let xyt: Vec<[f64; 3]> = (1..=6).map(|i| [0.5, 0.5, 0.05 * (i as f64)]).collect();
        let mut sc_p2 = EvalScratch::new(&c_p2, xyt.len());

        runner.run_checked("audit_pde_2d", false, scale.pick(3, 10, 25), || {
            eval_all_tape_modes(&c_p2, &mut sc_p2, &xyt, &phi_p2, &vel_p2)
        });
    }

    runner.finish();
}
