//! Shared deterministic harness, CLI parser, PRNG, and synthetic workload
//! generators for the `rslmfit` profiling and zero-allocation benchmark suite.

#![allow(dead_code)]

use std::env;
use std::f64::consts::TAU;
use std::hint::black_box;
use std::process;
use std::time::{Duration, Instant};

use rslmfit::models::{Gaussian, Linear};
use rslmfit::{Model, Parameters, Tie};

/// Problem-size scaling tier for benchmark workloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    /// Fast smoke scale (runs in seconds; ideal for CI and quick verification).
    Small,
    /// Balanced profiling scale (default; produces rich `perf` & `heaptrack` signal).
    Medium,
    /// Heavy stress scale (large `N`, more iterations, higher memory pressure).
    Large,
}

impl Scale {
    /// Parses a scale string (`small`, `medium`, `large`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "small" | "s" => Ok(Self::Small),
            "medium" | "m" => Ok(Self::Medium),
            "large" | "l" => Ok(Self::Large),
            other => Err(format!(
                "invalid --scale '{other}'; expected one of: small, medium, large"
            )),
        }
    }

    /// Human-readable label for summary tables.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }

    /// Selects a size parameter based on scale.
    pub const fn pick<T: Copy>(self, small: T, medium: T, large: T) -> T {
        match self {
            Self::Small => small,
            Self::Medium => medium,
            Self::Large => large,
        }
    }
}

/// Parsed CLI configuration for a `harness = false` benchmark binary.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    /// Name of the benchmark binary.
    pub bin_name: String,
    /// Requested scenario filter (empty means run all).
    pub scenarios: Vec<String>,
    /// Workload scale tier.
    pub scale: Scale,
    /// Optional explicit iteration count override.
    pub iters_override: Option<usize>,
    /// Number of warmup iterations before timing.
    pub warmup: usize,
    /// If true, print available scenario names and exit.
    pub list_only: bool,
    /// If true, treat audit-only allocation scenarios as strict zero-alloc failures.
    pub strict: bool,
}

impl BenchConfig {
    /// Returns true if the given scenario should be executed.
    pub fn matches(&self, name: &str) -> bool {
        self.scenarios.is_empty() || self.scenarios.iter().any(|s| s == "all" || s == name)
    }

    /// Resolves the iteration count for a scenario.
    pub fn resolve_iters(&self, default_iters: usize) -> usize {
        self.iters_override.unwrap_or(default_iters).max(1)
    }
}

/// Parses standard CLI flags for a benchmark binary, exiting non-zero on invalid args.
///
/// Ignores Cargo's injected `--bench` flag so `cargo bench --bench <name> -- ...` works.
pub fn parse_args(bin_name: &str) -> BenchConfig {
    let mut cfg = BenchConfig {
        bin_name: bin_name.to_owned(),
        scenarios: Vec::new(),
        scale: Scale::Medium,
        iters_override: None,
        warmup: 2,
        list_only: false,
        strict: false,
    };

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => {}
            "--list" => cfg.list_only = true,
            "--strict" => cfg.strict = true,
            "--help" | "-h" => {
                eprintln!(
                    "Usage: {bin_name} [--scenario <name|all>] [--scale <small|medium|large>] \
                     [--iters <n>] [--warmup <n>] [--list] [--strict]"
                );
                process::exit(0);
            }
            "--scenario" | "-s" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --scenario requires a value");
                    process::exit(2);
                };
                for part in val.split(',').filter(|p| !p.is_empty()) {
                    cfg.scenarios.push(part.to_owned());
                }
            }
            "--scale" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --scale requires a value");
                    process::exit(2);
                };
                match Scale::parse(&val) {
                    Ok(s) => cfg.scale = s,
                    Err(e) => {
                        eprintln!("error: {e}");
                        process::exit(2);
                    }
                }
            }
            "--iters" | "-n" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --iters requires a positive integer");
                    process::exit(2);
                };
                match val.parse::<usize>() {
                    Ok(n) if n > 0 => cfg.iters_override = Some(n),
                    _ => {
                        eprintln!("error: invalid --iters '{val}'; expected positive integer");
                        process::exit(2);
                    }
                }
            }
            "--warmup" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --warmup requires a non-negative integer");
                    process::exit(2);
                };
                match val.parse::<usize>() {
                    Ok(n) => cfg.warmup = n,
                    Err(_) => {
                        eprintln!("error: invalid --warmup '{val}'; expected integer");
                        process::exit(2);
                    }
                }
            }
            other => {
                eprintln!("error: unknown argument '{other}' (use --help)");
                process::exit(2);
            }
        }
    }

    cfg
}

/// Deterministic SplitMix64 PRNG with zero external dependencies.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a new deterministic PRNG from a 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next `u64`.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a uniform float in `(0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64)
    }

    /// Generates a Gaussian variate `N(mean, std^2)` using Box–Muller.
    pub fn normal(&mut self, mean: f64, std: f64) -> f64 {
        let u1 = self.next_f64().clamp(1e-15, 1.0 - 1e-15);
        let u2 = self.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
        std.mul_add(z, mean)
    }

    /// Generates a Poisson count with mean `lambda` (Knuth for small `lambda`,
    /// Gaussian approximation clamped at 0 for large `lambda`).
    pub fn poisson(&mut self, lambda: f64) -> f64 {
        if lambda <= 0.0 {
            return 0.0;
        }
        if lambda > 40.0 {
            return self.normal(lambda, lambda.sqrt()).round().max(0.0);
        }
        let threshold = (-lambda).exp();
        let mut k = 0_u64;
        let mut prod = 1.0_f64;
        loop {
            k += 1;
            prod *= self.next_f64();
            if prod <= threshold {
                break;
            }
        }
        (k - 1) as f64
    }
}

/// Recorded timing result for a single benchmark scenario.
#[derive(Debug, Clone)]
pub struct ScenarioResult {
    /// Scenario identifier.
    pub name: String,
    /// Number of measured iterations.
    pub iters: usize,
    /// Total elapsed wall-clock time across all measured iterations.
    pub elapsed: Duration,
}

/// Minimal, zero-bloat benchmark runner for `harness = false` targets.
#[derive(Debug)]
pub struct BenchRunner {
    config: BenchConfig,
    registered: Vec<String>,
    results: Vec<ScenarioResult>,
}

impl BenchRunner {
    /// Creates a new runner for the parsed CLI config.
    pub const fn new(config: BenchConfig) -> Self {
        Self {
            config,
            registered: Vec::new(),
            results: Vec::new(),
        }
    }

    /// Returns the active workload scale.
    pub const fn scale(&self) -> Scale {
        self.config.scale
    }

    /// Returns the active CLI config.
    pub const fn config(&self) -> &BenchConfig {
        &self.config
    }

    /// Runs a benchmark scenario if it matches the CLI filter.
    pub fn run<T, F>(&mut self, name: &str, default_iters: usize, mut f: F)
    where
        F: FnMut() -> T,
    {
        self.registered.push(name.to_owned());
        if self.config.list_only || !self.config.matches(name) {
            return;
        }

        let iters = self.config.resolve_iters(default_iters);
        for _ in 0..self.config.warmup {
            black_box(f());
        }

        let start = Instant::now();
        for _ in 0..iters {
            black_box(f());
        }
        let elapsed = start.elapsed();

        self.results.push(ScenarioResult {
            name: name.to_owned(),
            iters,
            elapsed,
        });
    }

    /// Validates scenario filters and prints the formatted summary table.
    pub fn finish(self) {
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
            "\n=== {} (scale={}) ===",
            self.config.bin_name,
            self.config.scale.as_str()
        );
        println!(
            "{:<38} {:>8} {:>12} {:>14}",
            "scenario", "iters", "total_ms", "per_iter_us"
        );
        println!("{}", "-".repeat(76));
        for res in &self.results {
            let total_ms = res.elapsed.as_secs_f64() * 1e3;
            let per_iter_us = (res.elapsed.as_secs_f64() * 1e6) / (res.iters as f64);
            println!(
                "{:<38} {:>8} {:>12.3} {:>14.2}",
                res.name, res.iters, total_ms, per_iter_us
            );
        }
    }
}

/// Builds a deterministic 1D multi-peak Gaussian + linear baseline spectrum,
/// returning `(model, initial_params, x, y)`.
pub fn make_multi_gaussian_spectrum(
    n_points: usize,
    n_peaks: usize,
    noise_std: f64,
    seed: u64,
) -> (Model<f64>, Parameters, Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n_points)
        .map(|i| 100.0 * (i as f64) / ((n_points - 1).max(1) as f64))
        .collect();

    let mut components: Vec<Gaussian> = Vec::with_capacity(n_peaks);
    let bkg = Linear::new("bkg_");
    let mut model = Model::leaf(bkg.clone());
    for k in 0..n_peaks {
        let g = Gaussian::new(format!("p{k}_"));
        model += Model::leaf(g.clone());
        components.push(g);
    }

    let mut true_params = model.make_params().unwrap();
    true_params.set(bkg.slope(), 0.08).unwrap();
    true_params.set(bkg.intercept(), 12.0).unwrap();

    let step = 80.0 / (n_peaks as f64 + 1.0);
    for (k, g) in components.iter().enumerate() {
        let center = 10.0 + step * (k as f64 + 1.0);
        let amp = 80.0 + 35.0 * ((k % 3) as f64);
        let sigma = 1.6 + 0.35 * ((k % 4) as f64);
        true_params.set(g.amplitude(), amp).unwrap();
        true_params.set(g.center(), center).unwrap();
        true_params.set(g.sigma(), sigma).unwrap();
    }

    let clean = model.eval(&true_params, &x).unwrap();
    let mut rng = Rng::new(seed);
    let y: Vec<f64> = clean
        .iter()
        .map(|&v| v + rng.normal(0.0, noise_std))
        .collect();

    let mut init_params = model.make_params().unwrap();
    init_params.set(bkg.slope(), 0.05).unwrap();
    init_params.set(bkg.intercept(), 10.0).unwrap();
    for (k, g) in components.iter().enumerate() {
        let center = 10.0 + step * (k as f64 + 1.0) + if k % 2 == 0 { 0.6 } else { -0.5 };
        let amp = (80.0 + 35.0 * ((k % 3) as f64)) * 0.85;
        let sigma = (1.6 + 0.35 * ((k % 4) as f64)) * 1.15;
        init_params
            .set(g.amplitude(), amp)
            .unwrap()
            .bounds(0.0, 2000.0)
            .unwrap();
        init_params
            .set(g.center(), center)
            .unwrap()
            .bounds(0.0, 100.0)
            .unwrap();
        init_params
            .set(g.sigma(), sigma)
            .unwrap()
            .bounds(0.2, 15.0)
            .unwrap();
        if k > 0 && k % 3 == 0 {
            init_params
                .tie(g.sigma(), Tie::alias(components[0].sigma()))
                .unwrap();
        }
    }

    (model, init_params, x, y)
}

/// Builds a deterministic 2D row-major regular grid `[x, y]` of shape `ny x nx`.
pub fn make_grid_2d(nx: usize, ny: usize, x_min: f64, y_min: f64, dx: f64, dy: f64) -> Vec<[f64; 2]> {
    let mut pts = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let y = dy.mul_add(iy as f64, y_min);
        for ix in 0..nx {
            pts.push([dx.mul_add(ix as f64, x_min), y]);
        }
    }
    pts
}

/// Builds a normalized 2D Gaussian PSF kernel of size `ky x kx`.
pub fn make_gaussian_psf_2d(ky: usize, kx: usize, sigma_y: f64, sigma_x: f64) -> Vec<f64> {
    let cy = (ky / 2) as f64;
    let cx = (kx / 2) as f64;
    let mut psf = Vec::with_capacity(ky * kx);
    let mut sum = 0.0_f64;
    for iy in 0..ky {
        let dy = ((iy as f64) - cy) / sigma_y;
        for ix in 0..kx {
            let dx = ((ix as f64) - cx) / sigma_x;
            let v = (-0.5 * dy.mul_add(dy, dx * dx)).exp();
            psf.push(v);
            sum += v;
        }
    }
    for v in &mut psf {
        *v /= sum;
    }
    psf
}
