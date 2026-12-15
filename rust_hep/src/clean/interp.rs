//! MNE spherical-spline EEG interpolation (`mne.channels.interpolation`).

use super::linalg::{pinv, Mat};
use super::montage::{fit_sphere_to_headshape, ChanPos};
use anyhow::{bail, Result};
use once_cell::sync::Lazy;
use rayon::prelude::*;

/// `[0] + factors` of `_calc_g(cosang, stiffness=4, n_legendre_terms=50)`.
static G_COEFS: Lazy<Vec<f64>> = Lazy::new(|| {
    let mut c = vec![0.0];
    for n in 1u64..=50 {
        let den_int = n.pow(4) * (n + 1).pow(4) * 4; // exact integer (< 2^53)
        let den = den_int as f64 * std::f64::consts::PI;
        c.push((2 * n + 1) as f64 / den);
    }
    c
});

/// `numpy.polynomial.legendre.legval(x, c)` (Clenshaw recursion, numpy's operation order).
pub fn legval(x: f64, c: &[f64]) -> f64 {
    let n = c.len();
    if n == 1 {
        return c[0];
    }
    if n == 2 {
        return c[0] + c[1] * x;
    }
    let mut c0 = c[n - 2];
    let mut c1 = c[n - 1];
    let mut nd = n as f64;
    for i in 3..=n {
        let tmp = c0;
        nd -= 1.0;
        c0 = c[n - i] - (c1 * (nd - 1.0)) / nd;
        c1 = tmp + (c1 * x * (2.0 * nd - 1.0)) / nd;
    }
    c0 + c1 * x
}

pub fn calc_g(cosang: f64) -> f64 {
    legval(cosang, &G_COEFS)
}

/// `mne.surface._normalize_vectors`
fn normalize(p: &[[f64; 3]]) -> Vec<[f64; 3]> {
    p.iter()
        .map(|v| {
            let n = ((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]).sqrt();
            if n > 0.0 {
                [v[0] / n, v[1] / n, v[2] / n]
            } else {
                *v
            }
        })
        .collect()
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `_make_interpolation_matrix(pos_from, pos_to, alpha=1e-5)` -> (n_to x n_from).
pub fn make_interpolation_matrix(pos_from: &[[f64; 3]], pos_to: &[[f64; 3]]) -> Mat {
    let pf = normalize(pos_from);
    let pt = normalize(pos_to);
    let nf = pf.len();
    let mut c = vec![vec![0.0; nf + 1]; nf + 1];
    for i in 0..nf {
        for j in 0..nf {
            c[i][j] = calc_g(dot3(&pf[i], &pf[j]));
        }
        c[i][i] += 1e-5;
        c[i][nf] = 1.0;
        c[nf][i] = 1.0;
    }
    let cinv = pinv(&c);
    pt.iter()
        .map(|p| {
            let row: Vec<f64> = pf.iter().map(|q| calc_g(dot3(p, q))).chain(std::iter::once(1.0)).collect();
            (0..nf)
                .map(|j| {
                    let mut s = 0.0;
                    for k in 0..=nf {
                        s += row[k] * cinv[k][j];
                    }
                    s
                })
                .collect()
        })
        .collect()
}

/// out = W @ data[goods] written into data[bads].
pub fn apply_interp(data: &mut [Vec<f64>], w: &Mat, goods: &[usize], bads: &[usize]) {
    let n_t = data[0].len();
    let new: Vec<Vec<f64>> = w
        .par_iter()
        .map(|wr| {
            let mut out = vec![0.0; n_t];
            for (k, &g) in goods.iter().enumerate() {
                let c = wr[k];
                let x = &data[g];
                for t in 0..n_t {
                    out[t] += c * x[t];
                }
            }
            out
        })
        .collect();
    for (b, row) in bads.iter().zip(new) {
        data[*b] = row;
    }
}

/// `inst.interpolate_bads(reset_bads=..., origin='auto')` for an all-EEG (or EEG-flagged) Raw:
/// spherical spline from good to bad EEG channels around the fitted head origin.
/// Returns Ok(false) when there was nothing to interpolate ("Doing nothing..." warning).
pub fn interpolate_bads_raw(
    data: &mut [Vec<f64>],
    names: &[String],
    is_eeg: &[bool],
    bads: &[String],
    pos: &ChanPos,
) -> Result<bool> {
    // invalid positions -> on_bad_position='raise'
    let mut invalid = vec![];
    for b in bads {
        let i = names.iter().position(|n| n == b).unwrap();
        let l = pos.loc[i];
        if l.iter().any(|v| v.is_nan()) || l.iter().all(|v| v.abs() <= 1e-16) {
            invalid.push(b.clone());
        }
    }
    if !invalid.is_empty() {
        bail!("Channel(s) {:?} have invalid sensor position(s). Interpolation cannot proceed correctly.", invalid);
    }
    let picks: Vec<usize> = (0..names.len()).filter(|&i| is_eeg[i]).collect();
    let bad_idx: Vec<usize> = picks.iter().copied().filter(|&i| bads.contains(&names[i])).collect();
    if picks.is_empty() || bad_idx.is_empty() {
        return Ok(false);
    }
    let (_r, origin) = fit_sphere_to_headshape(pos)?;
    let good_idx: Vec<usize> = picks.iter().copied().filter(|i| !bad_idx.contains(i)).collect();
    let sub = |i: &usize| {
        let l = pos.loc[*i];
        [l[0] - origin[0], l[1] - origin[1], l[2] - origin[2]]
    };
    let pg: Vec<[f64; 3]> = good_idx.iter().map(sub).collect();
    let pb: Vec<[f64; 3]> = bad_idx.iter().map(sub).collect();
    let w = make_interpolation_matrix(&pg, &pb);
    apply_interp(data, &w, &good_idx, &bad_idx);
    Ok(true)
}
