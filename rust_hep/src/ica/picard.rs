//! Port of python-picard 0.8.3 `picard(X, ortho=False, extended=True, whiten=False,
//! random_state=RandomState(42), max_iter=500)` as called by `mne.preprocessing.ICA._fit`
//! (`_core_picard.core_picard`, `_line_search`, `_loss`, `_l_bfgs_direction`,
//! `_regularize_hessian`, `_solve_hessian`, `_tools._sym_decorrelation`, `densities.Tanh`).
//!
//! Data are k x T (k <= 15 components, T ~ 1e5-1e6 samples). The per-iteration statistics
//! (`G = psi(Y) Y^T / T`, `h = psi'(Y) (Y^2)^T / T`, the loss) are accumulated over fixed
//! sample chunks in parallel and combined in chunk order, so the result does not depend on the
//! thread count. Summation order differs from numpy/OpenBLAS, so iterates agree with Python to
//! rounding (~1e-15 relative per step), not bit for bit.

use super::rng::GaussRng;
use crate::dsp::numeric::np_sum;
use nalgebra::{DMatrix, SymmetricEigen};
use rayon::prelude::*;

pub type Mat = Vec<Vec<f64>>;

const CHUNK: usize = 4096;

#[derive(Clone, Debug)]
pub struct PicardOut {
    /// Unmixing matrix W (k x k) such that sources = W X.
    pub w: Mat,
    /// `infos['n_iterations']` (MNE stores n_iter_ = this + 1).
    pub n_iter: usize,
    pub converged: bool,
    pub gradient_norm: f64,
    pub signs: Vec<f64>,
    /// Random initial rotation (after symmetric decorrelation).
    pub w_init: Mat,
    /// Loss after every accepted step (diagnostics).
    pub losses: Vec<f64>,
}

fn eye(n: usize) -> Mat {
    (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect()
}

fn matmul(a: &Mat, b: &Mat) -> Mat {
    let (n, m, p) = (a.len(), b.len(), b[0].len());
    let mut c = vec![vec![0.0; p]; n];
    for i in 0..n {
        for k in 0..m {
            let aik = a[i][k];
            for j in 0..p {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

fn transpose(a: &Mat) -> Mat {
    let (n, m) = (a.len(), a[0].len());
    (0..m).map(|j| (0..n).map(|i| a[i][j]).collect()).collect()
}

/// `np.sum(a * b)` over two k x k matrices (C-order flattening, pairwise summation).
fn sum_prod(a: &Mat, b: &Mat) -> f64 {
    let flat: Vec<f64> = a.iter().zip(b).flat_map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x * y)).collect();
    np_sum(&flat)
}

/// `log|det(W)|` through LU with partial pivoting (LAPACK getrf, as numpy's slogdet).
pub fn logabsdet(w: &Mat) -> f64 {
    let n = w.len();
    let mut a = w.clone();
    let mut acc = 0.0;
    for c in 0..n {
        let mut p = c;
        for r in c + 1..n {
            if a[r][c].abs() > a[p][c].abs() {
                p = r;
            }
        }
        a.swap(c, p);
        let piv = a[c][c];
        if piv == 0.0 {
            return f64::NEG_INFINITY;
        }
        for r in c + 1..n {
            let f = a[r][c] / piv;
            if f != 0.0 {
                for j in c + 1..n {
                    a[r][j] -= f * a[c][j];
                }
            }
        }
        acc += piv.abs().ln();
    }
    acc
}

/// `_sym_decorrelation(W)`: (W W^T)^{-1/2} W via `np.linalg.eigh`.
pub fn sym_decorrelation(w: &Mat) -> Mat {
    let k = w.len();
    let wwt = matmul(w, &transpose(w));
    let eig = SymmetricEigen::new(DMatrix::from_fn(k, k, |i, j| wwt[i][j]));
    let u = &eig.eigenvectors;
    let s = &eig.eigenvalues;
    // (u * (1/sqrt(s))) @ u.T @ W
    let mut m = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0.0;
            for l in 0..k {
                acc += u[(i, l)] * (1.0 / s[l].sqrt()) * u[(j, l)];
            }
            m[i][j] = acc;
        }
    }
    matmul(&m, w)
}

/// Sum of a slice with 4 interleaved accumulators (vectorisable; deterministic).
#[inline]
fn lane_sum4(acc: [f64; 4]) -> f64 {
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

#[inline]
fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0; 4];
    let n = a.len();
    let m = n - n % 4;
    let mut s = 0;
    while s < m {
        for l in 0..4 {
            acc[l] += a[s + l] * b[s + l];
        }
        s += 4;
    }
    let mut r = lane_sum4(acc);
    while s < n {
        r += a[s] * b[s];
        s += 1;
    }
    r
}

#[inline]
fn sum4(a: &[f64]) -> f64 {
    let mut acc = [0.0; 4];
    let n = a.len();
    let m = n - n % 4;
    let mut s = 0;
    while s < m {
        for l in 0..4 {
            acc[l] += a[s + l];
        }
        s += 4;
    }
    let mut r = lane_sum4(acc);
    while s < n {
        r += a[s];
        s += 1;
    }
    r
}

/// For one row chunk: em = expm1(-2|y|) (cached for the next score evaluation), and the loss
/// sums `sum(|y| + log1p(exp(-2|y|)))` (Tanh.log_lik, alpha=1) and `sum(y^2)`.
#[inline]
fn row_loss(y: &[f64], em: &mut [f64]) -> (f64, f64) {
    let mut ll = 0.0;
    for (v, e) in y.iter().zip(em.iter_mut()) {
        let av = v.abs();
        let m = (-2.0 * av).exp_m1();
        *e = m;
        ll += av + (1.0 + m).ln_1p();
    }
    (ll, dot4(y, y))
}

/// Y_new = A Y (A k x k, Y k x T row-major) with the loss sums of `_loss` per row and the
/// expm1 cache of Y_new.
fn transform_with_sums(a: &Mat, y: &[f64], k: usize, t: usize, out: &mut [f64], em_out: &mut [f64]) -> (Vec<f64>, Vec<f64>) {
    let n_chunks = (t + CHUNK - 1) / CHUNK;
    let out_ptr = out.as_mut_ptr() as usize;
    let em_ptr = em_out.as_mut_ptr() as usize;
    let partial: Vec<(Vec<f64>, Vec<f64>)> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let lo = c * CHUNK;
            let hi = (lo + CHUNK).min(t);
            let n = hi - lo;
            let mut ll = vec![0.0; k];
            let mut sq = vec![0.0; k];
            for i in 0..k {
                // SAFETY: rows i, samples lo..hi are written by this chunk only.
                let row = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f64).add(i * t + lo), n) };
                let emr = unsafe { std::slice::from_raw_parts_mut((em_ptr as *mut f64).add(i * t + lo), n) };
                row.iter_mut().for_each(|v| *v = 0.0);
                for l in 0..k {
                    let al = a[i][l];
                    let yl = &y[l * t + lo..l * t + hi];
                    for (o, &v) in row.iter_mut().zip(yl) {
                        *o += al * v;
                    }
                }
                let (a1, a2) = row_loss(row, emr);
                ll[i] = a1;
                sq[i] = a2;
            }
            (ll, sq)
        })
        .collect();
    let mut ll = vec![0.0; k];
    let mut sq = vec![0.0; k];
    for (l, s) in partial {
        for i in 0..k {
            ll[i] += l[i];
            sq[i] += s[i];
        }
    }
    (ll, sq)
}

/// Loss sums of the current Y (fills the expm1 cache).
fn loss_sums(y: &[f64], k: usize, t: usize, em_out: &mut [f64]) -> (Vec<f64>, Vec<f64>) {
    let n_chunks = (t + CHUNK - 1) / CHUNK;
    let em_ptr = em_out.as_mut_ptr() as usize;
    let partial: Vec<(Vec<f64>, Vec<f64>)> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let lo = c * CHUNK;
            let hi = (lo + CHUNK).min(t);
            let mut ll = vec![0.0; k];
            let mut sq = vec![0.0; k];
            for i in 0..k {
                // SAFETY: disjoint per chunk.
                let emr = unsafe { std::slice::from_raw_parts_mut((em_ptr as *mut f64).add(i * t + lo), hi - lo) };
                let (a1, a2) = row_loss(&y[i * t + lo..i * t + hi], emr);
                ll[i] = a1;
                sq[i] = a2;
            }
            (ll, sq)
        })
        .collect();
    let mut ll = vec![0.0; k];
    let mut sq = vec![0.0; k];
    for (l, s) in partial {
        for i in 0..k {
            ll[i] += l[i];
            sq[i] += s[i];
        }
    }
    (ll, sq)
}

/// `_loss(Y, W, Tanh, signs, ortho=False, extended=True)` from precomputed sums.
fn loss_from(w: &Mat, ll: &[f64], sq: &[f64], signs: &[f64], t: usize) -> f64 {
    let mut loss = -logabsdet(w);
    for i in 0..ll.len() {
        loss += signs[i] * (ll[i] / t as f64);
        loss += 0.5 * (sq[i] / t as f64);
    }
    loss
}

/// Per-iteration statistics: G = psi Y^T, H = psi' (Y^2)^T, sum psi', sum Y^2 (all unnormalised),
/// with psi = tanh(y) = sign(y) * (-em) / (2 + em) from the expm1 cache em = expm1(-2|y|).
fn score_stats(y: &[f64], em: &[f64], k: usize, t: usize) -> (Mat, Mat, Vec<f64>, Vec<f64>) {
    let n_chunks = (t + CHUNK - 1) / CHUNK;
    let partial: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let lo = c * CHUNK;
            let hi = (lo + CHUNK).min(t);
            let n = hi - lo;
            let mut g = vec![0.0; k * k];
            let mut h = vec![0.0; k * k];
            let mut psid_sum = vec![0.0; k];
            let mut ysq_sum = vec![0.0; k];
            let mut psi = vec![0.0; n];
            let mut psid = vec![0.0; n];
            let mut ysq: Vec<Vec<f64>> = vec![vec![0.0; n]; k];
            for j in 0..k {
                let yj = &y[j * t + lo..j * t + hi];
                for s in 0..n {
                    ysq[j][s] = yj[s] * yj[s];
                }
                ysq_sum[j] = sum4(&ysq[j]);
            }
            for i in 0..k {
                let yi = &y[i * t + lo..i * t + hi];
                let ei = &em[i * t + lo..i * t + hi];
                for s in 0..n {
                    let m = ei[s];
                    let p = (-m / (2.0 + m)).copysign(yi[s]);
                    psi[s] = p;
                    psid[s] = 1.0 - p * p;
                }
                psid_sum[i] = sum4(&psid);
                for j in 0..k {
                    g[i * k + j] = dot4(&psi, &y[j * t + lo..j * t + hi]);
                    h[i * k + j] = dot4(&psid, &ysq[j]);
                }
            }
            (g, h, psid_sum, ysq_sum)
        })
        .collect();
    let mut g = vec![vec![0.0; k]; k];
    let mut h = vec![vec![0.0; k]; k];
    let mut psid = vec![0.0; k];
    let mut ysq = vec![0.0; k];
    for (pg, ph, pp, py) in partial {
        for i in 0..k {
            for j in 0..k {
                g[i][j] += pg[i * k + j];
                h[i][j] += ph[i * k + j];
            }
            psid[i] += pp[i];
            ysq[i] += py[i];
        }
    }
    (g, h, psid, ysq)
}

fn regularize_hessian(h: &mut Mat, h_off: &[f64], lambda_min: f64) {
    let k = h.len();
    let mut eig = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            let d = h[i][j] - h[j][i];
            let discr = (d * d + 4.0 * h_off[i] * h_off[j]).sqrt();
            eig[i][j] = 0.5 * (h[i][j] + h[j][i] - discr);
        }
    }
    for i in 0..k {
        for j in 0..k {
            if i != j && eig[i][j] < lambda_min {
                h[i][j] += lambda_min - eig[i][j];
            }
        }
    }
    for i in 0..k {
        h[i][i] = h[i][i].max(lambda_min - h_off[i]);
    }
}

fn solve_hessian(h: &Mat, h_off: &[f64], g: &Mat) -> Mat {
    let k = h.len();
    let mut out = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            if i == j {
                out[i][i] = g[i][i] / (h[i][i] + h_off[i]);
            } else {
                let det = h[i][j] * h[j][i] - h_off[i] * h_off[j];
                out[i][j] = (h[j][i] * g[i][j] - h_off[i] * g[j][i]) / det;
            }
        }
    }
    out
}

fn l_bfgs_direction(g: &Mat, h: &Mat, h_off: &[f64], s_list: &[Mat], y_list: &[Mat], r_list: &[f64]) -> Mat {
    let k = g.len();
    let mut q = g.clone();
    let mut a_list = Vec::new();
    for idx in (0..s_list.len()).rev() {
        let alpha = r_list[idx] * sum_prod(&s_list[idx], &q);
        a_list.push(alpha);
        for i in 0..k {
            for j in 0..k {
                q[i][j] -= alpha * y_list[idx][i][j];
            }
        }
    }
    let mut z = solve_hessian(h, h_off, &q);
    for (n, idx) in (0..s_list.len()).enumerate() {
        let alpha = a_list[a_list.len() - 1 - n];
        let beta = r_list[idx] * sum_prod(&y_list[idx], &z);
        for i in 0..k {
            for j in 0..k {
                z[i][j] += (alpha - beta) * s_list[idx][i][j];
            }
        }
    }
    z.iter().map(|r| r.iter().map(|v| -v).collect()).collect()
}

struct LineSearch {
    converged: bool,
    loss: f64,
    direction: Mat,
    w: Mat,
}

/// `_line_search` (non-ortho). On success the new Y is in `y_new`.
#[allow(clippy::too_many_arguments)]
fn line_search(
    y: &[f64],
    y_new: &mut [f64],
    em: &mut [f64],
    em_new: &mut [f64],
    w: &Mat,
    direction: &Mat,
    signs: &[f64],
    current_loss: Option<f64>,
    ls_tries: usize,
    k: usize,
    t: usize,
) -> LineSearch {
    let current_loss = match current_loss {
        Some(l) => l,
        None => {
            let (ll, sq) = loss_sums(y, k, t, em);
            loss_from(w, &ll, &sq, signs, t)
        }
    };
    let mut alpha = 1.0;
    for _ in 0..ls_tries {
        let mut transform = eye(k);
        for i in 0..k {
            for j in 0..k {
                transform[i][j] += alpha * direction[i][j];
            }
        }
        let (ll, sq) = transform_with_sums(&transform, y, k, t, y_new, em_new);
        let w_new = matmul(&transform, w);
        let new_loss = loss_from(&w_new, &ll, &sq, signs, t);
        if new_loss.is_finite() && new_loss < current_loss {
            let d = direction.iter().map(|r| r.iter().map(|v| alpha * v).collect()).collect();
            return LineSearch { converged: true, loss: new_loss, direction: d, w: w_new };
        }
        alpha /= 2.0;
    }
    LineSearch { converged: false, loss: current_loss, direction: vec![vec![0.0; k]; k], w: w.clone() }
}

/// `core_picard(X, Tanh(), ortho=False, extended=True, m, max_iter, tol, lambda_min, ls_tries,
/// covariance=None)`; `y` (k x T row-major) is consumed (holds the final sources on return).
#[allow(clippy::too_many_arguments)]
fn core_picard(
    mut y: Vec<f64>,
    k: usize,
    t: usize,
    m: usize,
    max_iter: usize,
    tol: f64,
    lambda_min: f64,
    ls_tries: usize,
) -> (Mat, usize, bool, f64, Vec<f64>, Vec<f64>) {
    let tf = t as f64;
    let mut w = eye(k);
    let mut y_new = vec![0.0; k * t];
    let mut em = vec![0.0; k * t];
    let mut em_new = vec![0.0; k * t];
    let _ = loss_sums(&y, k, t, &mut em);
    let mut s_list: Vec<Mat> = vec![];
    let mut y_list: Vec<Mat> = vec![];
    let mut r_list: Vec<f64> = vec![];
    let mut signs = vec![1.0; k];
    let mut old_signs = vec![1.0; k];
    let mut current_loss: Option<f64> = None;
    let mut requested_tolerance = false;
    let mut gradient_norm = 1.0;
    let mut losses = vec![];
    // covariance = X X^T / T (extended, no whitening by picard)
    let covariance: Mat = {
        let n_chunks = (t + CHUNK - 1) / CHUNK;
        let parts: Vec<Vec<f64>> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let lo = c * CHUNK;
                let hi = (lo + CHUNK).min(t);
                let mut acc = vec![0.0; k * k];
                for i in 0..k {
                    for j in 0..k {
                        let mut s = 0.0;
                        for q in lo..hi {
                            s += y[i * t + q] * y[j * t + q];
                        }
                        acc[i * k + j] = s;
                    }
                }
                acc
            })
            .collect();
        let mut cov = vec![vec![0.0; k]; k];
        for p in parts {
            for i in 0..k {
                for j in 0..k {
                    cov[i][j] += p[i * k + j];
                }
            }
        }
        cov.iter().map(|r| r.iter().map(|v| v / tf).collect()).collect()
    };
    let mut c = covariance.clone();
    let mut g_old: Mat = vec![vec![0.0; k]; k];
    let mut direction: Mat = vec![vec![0.0; k]; k];
    let h_off = vec![1.0; k];
    let mut n = 0;
    while n < max_iter {
        let (g_raw, h_raw, psid_sum, ysq_sum) = score_stats(&y, &em, k, t);
        let mut g: Mat = g_raw.iter().map(|r| r.iter().map(|v| v / tf).collect()).collect();
        // extended: kurtosis signs
        let kk: Vec<f64> = (0..k).map(|i| (psid_sum[i] / tf) * c[i][i] - g[i][i]).collect();
        signs = kk
            .iter()
            .map(|&v| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else if v == 0.0 { 0.0 } else { f64::NAN })
            .collect();
        let sign_change = n > 0 && signs.iter().zip(&old_signs).any(|(a, b)| a != b);
        old_signs = signs.clone();
        for i in 0..k {
            for j in 0..k {
                g[i][j] *= signs[i];
                g[i][j] += c[i][j];
            }
        }
        // h = inner(signs*psid + 1, Y^2) / T
        let mut h: Mat = (0..k)
            .map(|i| (0..k).map(|j| (signs[i] * h_raw[i][j] + ysq_sum[j]) / tf).collect())
            .collect();
        regularize_hessian(&mut h, &h_off, lambda_min);
        for i in 0..k {
            g[i][i] -= 1.0;
        }
        gradient_norm = g.iter().flatten().fold(0.0f64, |a, v| if v.abs() > a || v.is_nan() { v.abs() } else { a });
        if gradient_norm < tol {
            requested_tolerance = true;
            break;
        }
        if n > 0 {
            let yd: Mat = (0..k).map(|i| (0..k).map(|j| g[i][j] - g_old[i][j]).collect()).collect();
            let s_y = sum_prod(&direction, &yd);
            if s_y.is_finite() && s_y > f64::MIN_POSITIVE {
                s_list.push(direction.clone());
                y_list.push(yd);
                r_list.push(1.0 / s_y);
                if s_list.len() > m {
                    s_list.remove(0);
                    y_list.remove(0);
                    r_list.remove(0);
                }
            }
        }
        g_old = g.clone();
        if sign_change {
            current_loss = None;
            s_list.clear();
            y_list.clear();
            r_list.clear();
        }
        direction = l_bfgs_direction(&g, &h, &h_off, &s_list, &y_list, &r_list);
        let mut ls = line_search(&y, &mut y_new, &mut em, &mut em_new, &w, &direction, &signs, current_loss, ls_tries, k, t);
        if !ls.converged {
            direction = g.iter().map(|r| r.iter().map(|v| -v).collect()).collect();
            s_list.clear();
            y_list.clear();
            r_list.clear();
            ls = line_search(&y, &mut y_new, &mut em, &mut em_new, &w, &direction, &signs, current_loss, ls_tries, k, t);
            if !ls.converged {
                break;
            }
        }
        direction = ls.direction;
        std::mem::swap(&mut y, &mut y_new);
        std::mem::swap(&mut em, &mut em_new);
        w = ls.w;
        c = matmul(&matmul(&w, &covariance), &transpose(&w));
        current_loss = Some(ls.loss);
        losses.push(ls.loss);
        n += 1;
    }
    let n_iter = if n == max_iter { max_iter - 1 } else { n };
    (w, n_iter, requested_tolerance, gradient_norm, signs, losses)
}

/// `picard(X, ortho=False, extended=True, whiten=False, max_iter, random_state=rng)` with
/// defaults tol=1e-7, m=7, ls_tries=10, lambda_min=0.01, centering=True. `x` is k x T.
pub fn picard(x: &[Vec<f64>], rng: &mut GaussRng, max_iter: usize) -> PicardOut {
    let k = x.len();
    let t = x[0].len();
    // centering: X1 -= X1.mean(axis=-1) (F-ordered copy -> sequential accumulation over samples)
    let mut x1 = vec![0.0; k * t];
    for i in 0..k {
        let mut s = 0.0;
        for &v in &x[i] {
            s += v;
        }
        let mean = s / t as f64;
        for q in 0..t {
            x1[i * t + q] = x[i][q] - mean;
        }
    }
    // w_init = sym_decorrelation(random_state.normal(size=(k, k)))
    let raw: Mat = (0..k).map(|_| (0..k).map(|_| rng.normal()).collect()).collect();
    let w_init = sym_decorrelation(&raw);
    // Y0 = w_init @ X1
    let mut y0 = vec![0.0; k * t];
    {
        let y0_ptr = y0.as_mut_ptr() as usize;
        let n_chunks = (t + CHUNK - 1) / CHUNK;
        (0..n_chunks).into_par_iter().for_each(|c| {
            let lo = c * CHUNK;
            let hi = (lo + CHUNK).min(t);
            let out = y0_ptr as *mut f64;
            for i in 0..k {
                for q in lo..hi {
                    let mut v = 0.0;
                    for l in 0..k {
                        v += w_init[i][l] * x1[l * t + q];
                    }
                    // SAFETY: disjoint writes per chunk.
                    unsafe { *out.add(i * t + q) = v };
                }
            }
        });
    }
    drop(x1);
    let (w, n_iter, converged, gradient_norm, signs, losses) = core_picard(y0, k, t, 7, max_iter, 1e-7, 0.01, 10);
    let w = matmul(&w, &w_init);
    PicardOut { w, n_iter, converged, gradient_norm, signs, w_init, losses }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn logdet_matches_simple() {
        let w = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        assert!((logabsdet(&w) - 5f64.ln()).abs() < 1e-15);
    }
}
