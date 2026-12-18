//! Audit 2 Milestone 9 tests:
//! - F16: Spectroscopy peak profiles (`DoniachSunjic`, `Fano`, `PearsonVII`,
//!   `StudentsTPeak`, `Moffat`, `CrystalBall`)
//! - F17: Kinetics, relaxation & statistical-mechanics models (`Hill`,
//!   `MichaelisMenten`, `StretchedExponential`, `Planck`, `FermiDirac`, `BoseEinstein`)

use rslmfit::autodiff::Jet2;
use rslmfit::component::Component;
use rslmfit::models::{
    BoseEinstein, CrystalBall, DoniachSunjic, Fano, FermiDirac, Hill, MichaelisMenten, Moffat,
    PearsonVII, Planck, StretchedExponential, StudentsTPeak,
};
use rslmfit::Model;

/// Check that a component's analytical Jacobian and Jet2 directional second derivative
/// match central finite differences to high accuracy.
fn assert_exact_derivatives(comp: &dyn Component<f64>, x: &[f64], p: &[f64], name: &str) {
    let m = x.len();
    let k = p.len();
    let mut vals = vec![0.0_f64; m];
    let mut jac = vec![0.0_f64; m * k];
    comp.eval_and_jacobian_into(x, p, &mut vals, &mut jac);

    let mut f_plus = vec![0.0_f64; m];
    let mut f_minus = vec![0.0_f64; m];
    for j in 0..k {
        let h = 1e-6 * p[j].abs().max(1.0);
        let mut pp = p.to_vec();
        let mut pm = p.to_vec();
        pp[j] += h;
        pm[j] -= h;
        comp.eval_into(x, &pp, &mut f_plus);
        comp.eval_into(x, &pm, &mut f_minus);
        for i in 0..m {
            let fd = (f_plus[i] - f_minus[i]) / (2.0 * h);
            let exact = jac[j * m + i];
            let scale = exact.abs().max(fd.abs()).max(1.0);
            assert!(
                (exact - fd).abs() <= 1e-5 * scale,
                "{name}: Jacobian mismatch at col {j}, row {i}: exact={exact}, fd={fd}"
            );
        }
    }

    // Check Jet2 directional 2nd derivative along v = [0.3, -0.2, 0.15, ...]
    let v: Vec<f64> = (0..k)
        .map(|j| if j % 2 == 0 { 0.25 } else { -0.15 })
        .collect();
    let jets: Vec<Jet2> = p
        .iter()
        .zip(&v)
        .map(|(&pi, &vi)| Jet2::new(pi, vi, 0.0))
        .collect();
    let mut j_out = vec![Jet2::constant(0.0); m];
    assert!(comp.eval_jet2_into(x, &jets, &mut j_out));

    let h = 1e-6_f64;
    let pp: Vec<f64> = p.iter().zip(&v).map(|(&pi, &vi)| h.mul_add(vi, pi)).collect();
    let pm: Vec<f64> = p.iter().zip(&v).map(|(&pi, &vi)| (-h).mul_add(vi, pi)).collect();
    let mut vp = vec![0.0_f64; m];
    let mut vm = vec![0.0_f64; m];
    let mut jp = vec![0.0_f64; m * k];
    let mut jm = vec![0.0_f64; m * k];
    assert!(comp.eval_and_jacobian_into(x, &pp, &mut vp, &mut jp));
    assert!(comp.eval_and_jacobian_into(x, &pm, &mut vm, &mut jm));

    for i in 0..m {
        let mut d1_p = 0.0_f64;
        let mut d1_m = 0.0_f64;
        for j in 0..k {
            d1_p = jp[j * m + i].mul_add(v[j], d1_p);
            d1_m = jm[j * m + i].mul_add(v[j], d1_m);
        }
        let d2_fd = (d1_p - d1_m) / (2.0 * h);
        let scale = j_out[i].d2.abs().max(d2_fd.abs()).max(1.0);
        assert!(
            (j_out[i].d2 - d2_fd).abs() <= 1e-4 * scale,
            "{name}: Jet2 d2 mismatch at row {i}: exact={}, fd={d2_fd}",
            j_out[i].d2
        );
    }
}

#[test]
fn f16_spectroscopy_models_derivatives_and_fits() {
    let x: Vec<f64> = (0..100).map(|i| (i as f64).mul_add(0.2, -10.0)).collect();

    // 1. DoniachSunjic
    {
        let ds = DoniachSunjic::new("ds_");
        let p_true = [5.0, 1.2, 0.8, 0.25];
        assert_exact_derivatives(&ds, &x, &p_true, "DoniachSunjic");
        let mut y = vec![0.0; x.len()];
        ds.eval_into(&x, &p_true, &mut y);
        let model = Model::from(ds.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x, &y, &mut params);
        let report = model.fit(&params, &x, &y).run().unwrap();
        assert!(report.converged());
        assert!((report.value(ds.center()).unwrap() - 1.2).abs() < 1e-4);
        assert!((report.value(ds.alpha()).unwrap() - 0.25).abs() < 1e-4);
    }

    // 2. Fano
    {
        let fano = Fano::new("fn_");
        let p_true = [3.5, -0.5, 1.1, 2.2];
        assert_exact_derivatives(&fano, &x, &p_true, "Fano");
        let mut y = vec![0.0; x.len()];
        fano.eval_into(&x, &p_true, &mut y);
        let model = Model::from(fano.clone());
        let mut params = model.make_params().unwrap();
        params.set(fano.amplitude(), 2.5).unwrap();
        params.set(fano.center(), 0.0).unwrap();
        params.set(fano.gamma(), 1.5).unwrap();
        params.set(fano.q(), 1.5).unwrap();
        let report = model.fit(&params, &x, &y).run().unwrap();
        assert!(report.converged());
        assert!((report.value(fano.center()).unwrap() - (-0.5)).abs() < 1e-4);
        assert!((report.value(fano.q()).unwrap() - 2.2).abs() < 1e-4);
    }

    // 3. PearsonVII + derived fwhm
    {
        let pv = PearsonVII::new("pv_");
        let p_true = [8.0, 0.7, 1.4, 2.5];
        assert_exact_derivatives(&pv, &x, &p_true, "PearsonVII");
        let mut y = vec![0.0; x.len()];
        pv.eval_into(&x, &p_true, &mut y);
        let model = Model::from(pv.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x, &y, &mut params);
        let report = model.fit(&params, &x, &y).run().unwrap();
        assert!(report.converged());
        let fwhm = report.derived(pv.fwhm()).unwrap().value;
        // At x = center + fwhm/2, value must equal amplitude / 2
        let mut half = [0.0];
        pv.eval_into(&[0.5f64.mul_add(fwhm, 0.7)], &p_true, &mut half);
        assert!((half[0] - 4.0).abs() < 1e-4);
    }

    // 4. StudentsTPeak + derived fwhm
    {
        let st = StudentsTPeak::new("st_");
        let p_true = [6.0, -1.0, 1.2, 4.0];
        assert_exact_derivatives(&st, &x, &p_true, "StudentsTPeak");
        let mut y = vec![0.0; x.len()];
        st.eval_into(&x, &p_true, &mut y);
        let model = Model::from(st.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x, &y, &mut params);
        let report = model.fit(&params, &x, &y).run().unwrap();
        assert!(report.converged());
        let fwhm = report.derived(st.fwhm()).unwrap().value;
        let mut half = [0.0];
        st.eval_into(&[0.5f64.mul_add(fwhm, -1.0)], &p_true, &mut half);
        assert!((half[0] - 3.0).abs() < 1e-4);
    }

    // 5. Moffat + derived fwhm
    {
        let mf = Moffat::new("mf_");
        let p_true = [10.0, 1.5, 1.6, 3.0];
        assert_exact_derivatives(&mf, &x, &p_true, "Moffat");
        let mut y = vec![0.0; x.len()];
        mf.eval_into(&x, &p_true, &mut y);
        let model = Model::from(mf.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x, &y, &mut params);
        let report = model.fit(&params, &x, &y).run().unwrap();
        assert!(report.converged());
        let fwhm = report.derived(mf.fwhm()).unwrap().value;
        let mut half = [0.0];
        mf.eval_into(&[0.5f64.mul_add(fwhm, 1.5)], &p_true, &mut half);
        assert!((half[0] - 5.0).abs() < 1e-4);
    }

    // 6. CrystalBall (check both Gaussian core and power-law left tail;
    //    offset grid by 0.03 so no grid point lands identically on the C^1 knot z == -alpha
    //    where the second derivative has a known piecewise jump discontinuity)
    {
        let cb = CrystalBall::new("cb_");
        let p_true = [12.0, 2.0, 1.5, 1.2, 3.5];
        let x_cb: Vec<f64> = x.iter().map(|&xi| xi + 0.03).collect();
        assert_exact_derivatives(&cb, &x_cb, &p_true, "CrystalBall");
        let mut y = vec![0.0; x.len()];
        cb.eval_into(&x, &p_true, &mut y);
        let model = Model::from(cb.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x, &y, &mut params);
        let report = model.fit(&params, &x, &y).run().unwrap();
        assert!(report.converged());
        assert!((report.value(cb.center()).unwrap() - 2.0).abs() < 1e-4);
        assert!((report.value(cb.alpha()).unwrap() - 1.2).abs() < 1e-3);
        assert!((report.value(cb.n()).unwrap() - 3.5).abs() < 1e-2);
    }
}

#[test]
fn f17_kinetics_and_statmech_models_derivatives_and_fits() {
    let x_pos: Vec<f64> = (1..=80).map(|i| (i as f64) * 0.25).collect();

    // 1. Hill
    {
        let hill = Hill::new("h_");
        let p_true = [12.0, 4.5, 2.3];
        assert_exact_derivatives(&hill, &x_pos, &p_true, "Hill");
        let mut y = vec![0.0; x_pos.len()];
        hill.eval_into(&x_pos, &p_true, &mut y);
        let model = Model::from(hill.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x_pos, &y, &mut params);
        let report = model.fit(&params, &x_pos, &y).run().unwrap();
        assert!(report.converged());
        assert!((report.value(hill.v_max()).unwrap() - 12.0).abs() < 1e-4);
        assert!((report.value(hill.k_half()).unwrap() - 4.5).abs() < 1e-4);
        assert!((report.value(hill.n()).unwrap() - 2.3).abs() < 1e-4);
    }

    // 2. MichaelisMenten
    {
        let mm = MichaelisMenten::new("mm_");
        let p_true = [8.5, 3.2];
        assert_exact_derivatives(&mm, &x_pos, &p_true, "MichaelisMenten");
        let mut y = vec![0.0; x_pos.len()];
        mm.eval_into(&x_pos, &p_true, &mut y);
        let model = Model::from(mm.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x_pos, &y, &mut params);
        let report = model.fit(&params, &x_pos, &y).run().unwrap();
        assert!(report.converged());
        assert!((report.value(mm.v_max()).unwrap() - 8.5).abs() < 1e-4);
        assert!((report.value(mm.k_m()).unwrap() - 3.2).abs() < 1e-4);
    }

    // 3. StretchedExponential
    {
        let se = StretchedExponential::new("se_");
        let p_true = [5.0, 4.0, 0.65];
        assert_exact_derivatives(&se, &x_pos, &p_true, "StretchedExponential");
        let mut y = vec![0.0; x_pos.len()];
        se.eval_into(&x_pos, &p_true, &mut y);
        let model = Model::from(se.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x_pos, &y, &mut params);
        let report = model.fit(&params, &x_pos, &y).run().unwrap();
        assert!(report.converged());
        assert!((report.value(se.amplitude()).unwrap() - 5.0).abs() < 1e-4);
        assert!((report.value(se.tau()).unwrap() - 4.0).abs() < 1e-4);
        assert!((report.value(se.beta()).unwrap() - 0.65).abs() < 1e-4);
    }

    // 4. Planck
    {
        let pl = Planck::new("pl_");
        let p_true = [2.5, 3.2];
        assert_exact_derivatives(&pl, &x_pos, &p_true, "Planck");
        let mut y = vec![0.0; x_pos.len()];
        pl.eval_into(&x_pos, &p_true, &mut y);
        let model = Model::from(pl.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x_pos, &y, &mut params);
        let report = model.fit(&params, &x_pos, &y).run().unwrap();
        assert!(report.converged());
        assert!((report.value(pl.amplitude()).unwrap() - 2.5).abs() < 1e-4);
        assert!((report.value(pl.temperature()).unwrap() - 3.2).abs() < 1e-4);
    }

    // 5. FermiDirac
    {
        let x_fd: Vec<f64> = (0..80).map(|i| (i as f64).mul_add(0.2, -8.0)).collect();
        let fd = FermiDirac::new("fd_");
        let p_true = [4.0, 1.3, 0.9];
        assert_exact_derivatives(&fd, &x_fd, &p_true, "FermiDirac");
        let mut y = vec![0.0; x_fd.len()];
        fd.eval_into(&x_fd, &p_true, &mut y);
        let model = Model::from(fd.clone());
        let mut params = model.make_params().unwrap();
        model.guess(&x_fd, &y, &mut params);
        let report = model.fit(&params, &x_fd, &y).run().unwrap();
        assert!(report.converged());
        assert!((report.value(fd.amplitude()).unwrap() - 4.0).abs() < 1e-4);
        assert!((report.value(fd.mu()).unwrap() - 1.3).abs() < 1e-4);
        assert!((report.value(fd.kt()).unwrap() - 0.9).abs() < 1e-4);
    }

    // 6. BoseEinstein
    {
        let x_be: Vec<f64> = (1..=80).map(|i| (i as f64).mul_add(0.2, 1.5)).collect();
        let be = BoseEinstein::new("be_");
        let p_true = [3.0, 1.0, 2.2];
        assert_exact_derivatives(&be, &x_be, &p_true, "BoseEinstein");
        let mut y = vec![0.0; x_be.len()];
        be.eval_into(&x_be, &p_true, &mut y);
        let model = Model::from(be.clone());
        let mut params = model.make_params().unwrap();
        params.set(be.amplitude(), 2.0).unwrap();
        params.set(be.mu(), 0.8).unwrap().bounds(-5.0, 1.4).unwrap();
        params.set(be.kt(), 1.8).unwrap();
        let report = model.fit(&params, &x_be, &y).run().unwrap();
        assert!(report.converged());
        assert!((report.value(be.amplitude()).unwrap() - 3.0).abs() < 1e-4);
        assert!((report.value(be.mu()).unwrap() - 1.0).abs() < 1e-4);
        assert!((report.value(be.kt()).unwrap() - 2.2).abs() < 1e-4);
    }
}
