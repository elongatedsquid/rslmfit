//! Fuzz target modules spanning Layers 1–6 of `rslmfit`.

pub mod t01_special_autodiff;
pub mod t02_serde_wire;
pub mod t03_params_ties_priors;
pub mod t04_models_components;
pub mod t05_dag_tape_operators;
pub mod t06_tape_zero_alloc;
pub mod t07_objectives_common;
pub mod t08_solvers_smoothing;
pub mod t09_ode_pde;
pub mod t10_deconv2d_baseline;
pub mod t11_gaussian_process;
pub mod t12_global_inference;
