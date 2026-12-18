//! The parts of neurokit2 0.3.0 used by `compute_brain_heart_coupling`:
//!
//! * `nk.ecg_clean(method='neurokit')`: `butter(5, 0.5, 'highpass', output='sos', fs)` +
//!   `sosfiltfilt`, then the "powerline" moving average (`filtfilt(ones(int(fs/50)), [len], 'pad')`).
//! * `nk.ecg_peaks(method='neurokit')` (`_ecg_findpeaks_neurokit`: `np.gradient`, boxcar smoothing with
//!   `scipy.ndimage.uniform_filter1d(mode='nearest')`, QRS windows, `find_peaks` prominences) and,
//!   inside `ecg_process`, `correct_artifacts=True` (`signal_fixpeaks(method='Kubios')`, iterative,
//!   pandas centred rolling median / quantiles).
//! * `nk.ecg_quality(method='averageQRS')`: `ecg_segment` (heart rate from `signal_rate` with PCHIP
//!   interpolation, `epochs_create`), `epochs_to_df(...).pivot`, `standardize`, `distance('mean')`,
//!   `rescale`, `signal_interpolate(method='previous')`.
//! * `nk.ecg_process` as far as it decides the returned `ECG_Clean` / `ECG_Quality` and whether it
//!   raises (the caller then falls back to `ecg_clean` with quality 1).
//!
//! Reduction orders follow numpy/pandas: pairwise sums for contiguous 1-D reductions, sequential
//! accumulation for `axis=0` reductions of 2-D arrays (`standardize`) and for pandas' row means.

use crate::dsp::numeric::{np_mean, np_sum};
use crate::dsp::scipy_signal::{lfilter, lfilter_zi, local_maxima, peak_prominences};
use crate::hep::npops::{cdiv, cmul_arr, csqrt, filtfilt_fir, np_poly};
use anyhow::{bail, Result};
use rustfft::num_complex::Complex64 as C64;

// ============================================================================ filters

/// C `pow` (glibc), as called by Python's float `**` and numpy's scalar `**`. `f64::powf` with a
/// constant exponent 2 is rewritten to `x * x` by LLVM, which rounds differently in ~0.1% of cases.
pub fn c_pow(x: f64, y: f64) -> f64 {
    std::hint::black_box(x).powf(std::hint::black_box(y))
}

/// numpy complex multiply in reductions (`np.prod`) / scalar math: plain formula.
fn cmul_plain(a: C64, b: C64) -> C64 {
    C64::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

fn np_prod_c(v: &[C64]) -> C64 {
    v.iter().fold(C64::new(1.0, 0.0), |acc, &x| cmul_plain(acc, x))
}

/// `scipy.signal.butter(order, cutoff, btype='highpass', output='sos', fs=fs)`.
/// buttap -> lp2hp_zpk -> bilinear_zpk -> zpk2sos(pairing='nearest').
pub fn butter_highpass_sos(order: usize, cutoff: f64, fs: f64) -> Result<Vec<[f64; 6]>> {
    let pi = std::f64::consts::PI;
    let wn = cutoff / (fs / 2.0);
    if !(wn > 0.0 && wn < 1.0) {
        bail!("Digital filter critical frequencies must be 0 < Wn < fs/2 (fs={fs} -> fs/2={})", fs / 2.0);
    }
    let n = order as f64;
    // buttap
    let p: Vec<C64> = (0..order)
        .map(|i| {
            let m = -n + 1.0 + 2.0 * i as f64;
            let num = cmul_arr(C64::new(0.0, pi), C64::new(m, 0.0));
            let arg = cdiv(num, C64::new(2.0 * n, 0.0));
            -arg.exp()
        })
        .collect();
    let fs_int = 2.0f64;
    let warped = 2.0 * fs_int * (pi * wn / fs_int).tan();
    // lp2hp_zpk: z_hp = zeros(degree), p_hp = wo / p, k_hp = k * real(prod(-z) / prod(-p))
    let wo = C64::new(warped, 0.0);
    let p_hp: Vec<C64> = p.iter().map(|&v| cdiv(wo, v)).collect();
    let neg_p: Vec<C64> = p.iter().map(|&v| -v).collect();
    let k_hp = 1.0 * cdiv(C64::new(1.0, 0.0), np_prod_c(&neg_p)).re;
    let z_hp = vec![0.0f64; order];
    // bilinear_zpk(fs=2)
    let fs2 = 2.0 * fs_int;
    let z_z: Vec<f64> = z_hp.iter().map(|&z| (fs2 + z) / (fs2 - z)).collect();
    let p_z: Vec<C64> = p_hp.iter().map(|&v| cdiv(C64::new(fs2 + v.re, v.im), C64::new(fs2 - v.re, -v.im))).collect();
    let prod_z = z_hp.iter().fold(1.0f64, |a, &z| a * (fs2 - z));
    let fs2_minus_p: Vec<C64> = p_hp.iter().map(|&v| C64::new(fs2 - v.re, -v.im)).collect();
    let k_z = k_hp * cdiv(C64::new(prod_z, 0.0), np_prod_c(&fs2_minus_p)).re;
    Ok(zpk2sos_real_zeros(z_z, p_z, k_z))
}

/// `_cplxreal` for complex input (sorting, conjugate averaging); returns (zc, zr).
fn cplxreal(z: &[C64]) -> (Vec<C64>, Vec<f64>) {
    let tol = 100.0 * f64::EPSILON;
    let mut z = z.to_vec();
    // lexsort((abs(imag), real)): primary real, secondary |imag| (stable)
    z.sort_by(|a, b| a.re.partial_cmp(&b.re).unwrap().then(a.im.abs().partial_cmp(&b.im.abs()).unwrap()));
    let is_real: Vec<bool> = z.iter().map(|v| v.im.abs() <= tol * v.re.hypot(v.im)).collect();
    let zr: Vec<f64> = z.iter().zip(&is_real).filter(|(_, r)| **r).map(|(v, _)| v.re).collect();
    let zc_all: Vec<C64> = z.iter().zip(&is_real).filter(|(_, r)| !**r).map(|(v, _)| *v).collect();
    let zp: Vec<C64> = zc_all.iter().filter(|v| v.im > 0.0).copied().collect();
    let zn: Vec<C64> = zc_all.iter().filter(|v| v.im < 0.0).copied().collect();
    // (runs of equal real part are re-sorted by |imag| in scipy; Butterworth poles have distinct
    // real parts so the order above already matches)
    let zc: Vec<C64> = zp
        .iter()
        .zip(&zn)
        .map(|(a, b)| {
            let s = C64::new(a.re + b.re, a.im + (-b.im));
            cdiv(s, C64::new(2.0, 0.0))
        })
        .collect();
    (zc, zr)
}

fn poly_real(roots: &[f64]) -> Vec<f64> {
    // np.poly on real roots: repeated np.convolve(a, [1, -r]) (exact for the 0/1 roots used here)
    let mut a = vec![1.0];
    for &r in roots {
        let k = [1.0, -r];
        let mut out = vec![0.0; a.len() + 1];
        for (i, &ai) in a.iter().enumerate() {
            for (j, &kj) in k.iter().enumerate() {
                out[i + j] += ai * kj;
            }
        }
        a = out;
    }
    a
}

/// `zpk2sos(z, p, k, pairing='nearest')` for real zeros (Butterworth high/low-pass).
fn zpk2sos_real_zeros(z: Vec<f64>, p: Vec<C64>, k: f64) -> Vec<[f64; 6]> {
    let mut z = z;
    let mut p = p;
    if p.len() % 2 == 1 {
        p.push(C64::new(0.0, 0.0));
        z.push(0.0);
    }
    let n_sections = (p.len().max(z.len()) + 1) / 2;
    // z = concatenate(_cplxreal(z)) -> real zeros sorted ascending
    z.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (pc, pr) = cplxreal(&p);
    let mut p: Vec<C64> = pc.iter().copied().chain(pr.iter().map(|&r| C64::new(r, 0.0))).collect();
    let isreal = |v: &C64| v.im == 0.0;
    let idx_worst = |p: &[C64]| -> usize {
        let d: Vec<f64> = p.iter().map(|v| (1.0 - v.re.hypot(v.im)).abs()).collect();
        crate::dsp::numeric::argmin(&d)
    };
    let nearest = |z: &[f64], to: C64| -> usize {
        // argsort(abs(z - to))[0]; equal distances only occur for equal zeros (same value)
        let d: Vec<f64> = z.iter().map(|&v| (v - to.re).hypot(-to.im)).collect();
        crate::dsp::numeric::argmin(&d)
    };
    let mut sos = vec![[0.0f64; 6]; n_sections];
    let single = |zs: &[f64], ps: &[C64]| -> [f64; 6] {
        let b = poly_real(zs);
        let a: Vec<f64> = np_poly(ps).iter().map(|c| c.re).collect();
        let mut s = [0.0; 6];
        s[3 - b.len()..3].copy_from_slice(&b);
        s[6 - a.len()..6].copy_from_slice(&a);
        s
    };
    for si in (0..n_sections).rev() {
        let i1 = idx_worst(&p);
        let p1 = p.remove(i1);
        let n_real_p = p.iter().filter(|v| isreal(v)).count();
        if isreal(&p1) && n_real_p == 0 {
            let zi = nearest(&z, p1);
            let z1 = z.remove(zi);
            sos[si] = single(&[z1, 0.0], &[p1, C64::new(0.0, 0.0)]);
        } else {
            let p2 = if isreal(&p1) {
                let real_idx: Vec<usize> = (0..p.len()).filter(|&i| isreal(&p[i])).collect();
                let sub: Vec<C64> = real_idx.iter().map(|&i| p[i]).collect();
                let j = real_idx[idx_worst(&sub)];
                p.remove(j)
            } else {
                p1.conj()
            };
            if !z.is_empty() {
                let zi = nearest(&z, p1);
                let z1 = z.remove(zi);
                if !z.is_empty() {
                    let zj = nearest(&z, p1);
                    let z2 = z.remove(zj);
                    sos[si] = single(&[z1, z2], &[p1, p2]);
                } else {
                    sos[si] = single(&[z1], &[p1, p2]);
                }
            } else {
                sos[si] = single(&[], &[p1, p2]);
            }
        }
    }
    for v in sos[0][..3].iter_mut() {
        *v *= k;
    }
    sos
}

/// Same as `hep::npops::butter_exact` but with Python's float `**` (C `pow`) for `wo**2` and
/// `bw**degree` / `wo**degree` (`powi` rounds differently for degree > 2).
/// `scipy.signal.butter(N, Wn, btype)` (digital, 'ba'), following scipy's buttap -> lp2bp_zpk /
/// lp2lp_zpk / lp2hp_zpk -> bilinear_zpk -> zpk2tf with numpy's complex arithmetic.
pub fn butter_ba(order: usize, wn: &[f64], btype: &str) -> (Vec<f64>, Vec<f64>) {
    let pi = std::f64::consts::PI;
    let n = order as f64;
    // buttap: p = -exp(1j*pi*m/(2N)), m = arange(-N+1, N, 2)
    let p: Vec<C64> = (0..order)
        .map(|i| {
            let m = -(order as f64) + 1.0 + 2.0 * i as f64;
            let num = cmul_arr(C64::new(0.0, pi), C64::new(m, 0.0));
            let arg = cdiv(num, C64::new(2.0 * n, 0.0));
            let e = arg.exp();
            -e
        })
        .collect();
    let fs = 2.0f64;
    let warped: Vec<f64> = wn.iter().map(|&w| 2.0 * fs * (pi * w / fs).tan()).collect();
    let k = 1.0f64;
    let (z2, p2, k2): (Vec<C64>, Vec<C64>, f64) = match btype {
        "band" | "bandpass" => {
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            let degree = p.len();
            let p_lp: Vec<C64> = p.iter().map(|&v| cdiv(cmul_arr(v, C64::new(bw, 0.0)), C64::new(2.0, 0.0))).collect();
            let wo2 = c_pow(wo, 2.0);
            let mut p_bp = Vec::with_capacity(2 * degree);
            for &v in &p_lp {
                let sq = cmul_arr(v, v);
                p_bp.push(v + csqrt(C64::new(sq.re - wo2, sq.im)));
            }
            for &v in &p_lp {
                let sq = cmul_arr(v, v);
                p_bp.push(v - csqrt(C64::new(sq.re - wo2, sq.im)));
            }
            (vec![C64::new(0.0, 0.0); degree], p_bp, k * c_pow(bw, degree as f64))
        }
        "low" | "lowpass" => {
            let wo = warped[0];
            let degree = p.len();
            let p_lp: Vec<C64> = p.iter().map(|&v| cmul_arr(C64::new(wo, 0.0), v)).collect();
            (vec![], p_lp, k * c_pow(wo, degree as f64))
        }
        _ => panic!("unsupported btype {btype}"),
    };
    // bilinear_zpk
    let fs2 = 2.0 * fs;
    let f2 = C64::new(fs2, 0.0);
    let degree = p2.len() - z2.len();
    let mut z_z: Vec<C64> = z2.iter().map(|&v| cdiv(f2 + v, f2 - v)).collect();
    let p_z: Vec<C64> = p2.iter().map(|&v| cdiv(f2 + v, f2 - v)).collect();
    z_z.extend(std::iter::repeat(C64::new(-1.0, 0.0)).take(degree));
    let num = z2.iter().fold(C64::new(1.0, 0.0), |acc, &v| cmul_plain(acc, f2 - v));
    let den = p2.iter().fold(C64::new(1.0, 0.0), |acc, &v| cmul_plain(acc, f2 - v));
    let k_z = k2 * cdiv(num, den).re;
    let b: Vec<f64> = np_poly(&z_z).iter().map(|c| k_z * c.re).collect();
    let a: Vec<f64> = np_poly(&p_z).iter().map(|c| c.re).collect();
    (b, a)
}


// ----------------------------------------------------------------------------- lfilter_zi / filtfilt

type Dgesv64 = unsafe extern "C" fn(*const i64, *const i64, *mut f64, *const i64, *mut i64, *mut f64, *const i64, *mut i64);

/// numpy's own LAPACK `dgesv` (the `scipy_dgesv_64_` of the OpenBLAS bundled with numpy), loaded at
/// runtime from `COBRAD_NUMPY_OPENBLAS` (same variable as `clean::blas`). `np.linalg.solve` of the
/// ill-conditioned `lfilter_zi` system of a 0.5 Hz band-pass only matches numpy bit-for-bit with it.
static NP_DGESV: once_cell::sync::Lazy<Option<(libloading::Library, Dgesv64)>> = once_cell::sync::Lazy::new(|| {
    let p = std::env::var_os("COBRAD_NUMPY_OPENBLAS")?;
    unsafe {
        let lib = libloading::Library::new(p).ok()?;
        let f: libloading::Symbol<Dgesv64> = lib.get(b"scipy_dgesv_64_\0").ok()?;
        let f = *f;
        Some((lib, f))
    }
});

/// Whether `lfilter_zi` uses numpy's LAPACK (bit-exact) or the pure-Rust LU solve.
pub fn exact_lapack_available() -> bool {
    NP_DGESV.is_some()
}

/// `scipy.signal.lfilter_zi(b, a)` (`np.linalg.solve(I - companion(a).T, b[1:] - a[1:] * b[0])`).
pub fn lfilter_zi_np(b: &[f64], a: &[f64]) -> Vec<f64> {
    let Some((_, dgesv)) = NP_DGESV.as_ref() else {
        return lfilter_zi(b, a);
    };
    let mut a: Vec<f64> = a.to_vec();
    while a.len() > 1 && a[0] == 0.0 {
        a.remove(0);
    }
    let mut b = b.to_vec();
    if a[0] != 1.0 {
        let a0 = a[0];
        b.iter_mut().for_each(|v| *v /= a0);
        a.iter_mut().for_each(|v| *v /= a0);
    }
    let n = a.len().max(b.len());
    a.resize(n, 0.0);
    b.resize(n, 0.0);
    let m = n - 1;
    if m == 0 {
        return vec![];
    }
    // column-major I - companion(a).T: (C.T)[i][j] = C[j][i]; C[0][k] = -a[k+1] / a[0]; C[k][k-1] = 1
    let mut mat = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..m {
            let c_ji = if j == 0 { -a[i + 1] / a[0] } else if i + 1 == j { 1.0 } else { 0.0 };
            mat[j * m + i] = (if i == j { 1.0 } else { 0.0 }) - c_ji;
        }
    }
    let mut rhs: Vec<f64> = (0..m).map(|i| b[i + 1] - a[i + 1] * b[0]).collect();
    let (nn, nrhs, lda) = (m as i64, 1i64, m as i64);
    let mut ipiv = vec![0i64; m];
    let mut info = 0i64;
    unsafe { dgesv(&nn, &nrhs, mat.as_mut_ptr(), &lda, ipiv.as_mut_ptr(), rhs.as_mut_ptr(), &lda, &mut info) };
    rhs
}

/// `scipy.signal.filtfilt(b, a, x)` (padtype='odd', method='pad') with [`lfilter_zi_np`].
pub fn filtfilt_ba(b: &[f64], a: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let padlen = 3 * b.len().max(a.len());
    let n = x.len();
    if n <= padlen {
        bail!("The length of the input vector x must be greater than padlen, which is {padlen}.");
    }
    let mut ext = Vec::with_capacity(n + 2 * padlen);
    for i in (1..=padlen).rev() {
        ext.push(2.0 * x[0] - x[i]);
    }
    ext.extend_from_slice(x);
    for i in 0..padlen {
        ext.push(2.0 * x[n - 1] - x[n - 2 - i]);
    }
    let zi = lfilter_zi_np(b, a);
    let z0: Vec<f64> = zi.iter().map(|&v| v * ext[0]).collect();
    let (y, _) = lfilter(b, a, &ext, Some(&z0));
    let y0 = *y.last().unwrap();
    let yr: Vec<f64> = y.iter().rev().copied().collect();
    let z1: Vec<f64> = zi.iter().map(|&v| v * y0).collect();
    let (y2, _) = lfilter(b, a, &yr, Some(&z1));
    Ok(y2.iter().rev().skip(padlen).take(n).copied().collect())
}

/// `scipy.signal.sosfilt(sos, x, zi=zi)` (returns y; zi updated in place).
pub fn sosfilt(sos: &[[f64; 6]], x: &[f64], zi: &mut [[f64; 2]]) -> Vec<f64> {
    let mut y = Vec::with_capacity(x.len());
    for &xv in x {
        let mut x_cur = xv;
        for (s, c) in sos.iter().enumerate() {
            let x_new = c[0] * x_cur + zi[s][0];
            zi[s][0] = c[1] * x_cur - c[4] * x_new + zi[s][1];
            zi[s][1] = c[2] * x_cur - c[5] * x_new;
            x_cur = x_new;
        }
        y.push(x_cur);
    }
    y
}

/// `scipy.signal.sosfilt_zi(sos)`
pub fn sosfilt_zi(sos: &[[f64; 6]]) -> Vec<[f64; 2]> {
    let mut scale = 1.0;
    let mut out = Vec::with_capacity(sos.len());
    for c in sos {
        let b = &c[..3];
        let a = &c[3..];
        let zi = lfilter_zi_np(b, a);
        out.push([scale * zi[0], scale * zi[1]]);
        scale *= ((b[0] + b[1]) + b[2]) / ((a[0] + a[1]) + a[2]);
    }
    out
}

/// `scipy.signal.sosfiltfilt(sos, x)` (padtype='odd').
pub fn sosfiltfilt(sos: &[[f64; 6]], x: &[f64]) -> Result<Vec<f64>> {
    let mut ntaps = 2 * sos.len() + 1;
    let nb0 = sos.iter().filter(|c| c[2] == 0.0).count();
    let na0 = sos.iter().filter(|c| c[5] == 0.0).count();
    ntaps -= nb0.min(na0);
    let edge = 3 * ntaps;
    let n = x.len();
    if n <= edge {
        bail!("The length of the input vector x must be greater than padlen, which is {edge}.");
    }
    let mut ext = Vec::with_capacity(n + 2 * edge);
    for i in (1..=edge).rev() {
        ext.push(2.0 * x[0] - x[i]);
    }
    ext.extend_from_slice(x);
    for i in 0..edge {
        ext.push(2.0 * x[n - 1] - x[n - 2 - i]);
    }
    let zi = sosfilt_zi(sos);
    let x0 = ext[0];
    let mut z: Vec<[f64; 2]> = zi.iter().map(|v| [v[0] * x0, v[1] * x0]).collect();
    let y = sosfilt(sos, &ext, &mut z);
    let y0 = *y.last().unwrap();
    let yr: Vec<f64> = y.iter().rev().copied().collect();
    let mut z: Vec<[f64; 2]> = zi.iter().map(|v| [v[0] * y0, v[1] * y0]).collect();
    let y2 = sosfilt(sos, &yr, &mut z);
    Ok(y2.iter().rev().skip(edge).take(n).copied().collect())
}

/// `nk.ecg_clean(x, sampling_rate, method='neurokit')` (input must be finite).
pub fn ecg_clean(x: &[f64], fs: i64) -> Result<Vec<f64>> {
    let sos = butter_highpass_sos(5, 0.5, fs as f64)?;
    let hp = sosfiltfilt(&sos, x)?;
    // powerline: b = ones(int(fs / 50)) if fs >= 100 else ones(2); a = [len(b)]
    let nb = if fs >= 100 { (fs as f64 / 50.0) as usize } else { 2 };
    let padlen = 3 * nb.max(1);
    if hp.len() <= padlen {
        bail!("The length of the input vector x must be greater than padlen, which is {padlen}.");
    }
    let b: Vec<f64> = vec![1.0 / nb as f64; nb];
    Ok(filtfilt_fir(&b, &hp))
}

// ============================================================================ R-peaks

/// `np.gradient(x)` (unit spacing, edge_order=1).
pub fn gradient(x: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    if n < 2 {
        bail!("Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.");
    }
    let mut g = vec![0.0; n];
    for i in 1..n - 1 {
        g[i] = (x[i + 1] - x[i - 1]) / 2.0;
    }
    g[0] = (x[1] - x[0]) / 1.0;
    g[n - 1] = (x[n - 1] - x[n - 2]) / 1.0;
    Ok(g)
}

/// `scipy.ndimage.uniform_filter1d(x, size, mode='nearest')` (running sum as in `NI_UniformFilter1D`).
pub fn uniform_filter1d_nearest(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    let size1 = size / 2;
    let size2 = size - size1 - 1;
    let at = |i: isize| -> f64 {
        if i < 0 {
            x[0]
        } else if i as usize >= n {
            x[n - 1]
        } else {
            x[i as usize]
        }
    };
    let mut out = vec![0.0; n];
    if n == 0 {
        return out;
    }
    let mut tmp = 0.0;
    for l in -(size1 as isize)..=(size2 as isize) {
        tmp += at(l);
    }
    let fsz = size as f64;
    out[0] = tmp / fsz;
    for l in 1..n as isize {
        tmp += at(l + size2 as isize) - at(l - size1 as isize - 1);
        out[l as usize] = tmp / fsz;
    }
    out
}

/// `_ecg_findpeaks_neurokit(signal, sampling_rate)` (default parameters).
pub fn ecg_findpeaks_neurokit(signal: &[f64], fs: i64) -> Result<Vec<i64>> {
    let sr = fs as f64;
    let grad = gradient(signal)?;
    let absgrad: Vec<f64> = grad.iter().map(|v| v.abs()).collect();
    let smooth_kernel = (0.1 * sr).round_ties_even() as i64;
    let avg_kernel = (0.75 * sr).round_ties_even() as i64;
    let n = signal.len() as i64;
    for &k in &[smooth_kernel, avg_kernel] {
        if k > n || k < 1 {
            bail!("NeuroKit error: signal_smooth(): 'size' should be between 1 and length of the signal.");
        }
    }
    let smoothgrad = uniform_filter1d_nearest(&absgrad, smooth_kernel as usize);
    let avggrad = uniform_filter1d_nearest(&smoothgrad, avg_kernel as usize);
    let mindelay = (sr * 0.3).round_ties_even() as i64;
    let qrs: Vec<bool> = smoothgrad.iter().zip(&avggrad).map(|(s, a)| *s > 1.5 * a).collect();
    let mut beg = Vec::new();
    let mut end = Vec::new();
    for i in 0..qrs.len().saturating_sub(1) {
        if !qrs[i] && qrs[i + 1] {
            beg.push(i as i64);
        }
        if qrs[i] && !qrs[i + 1] {
            end.push(i as i64);
        }
    }
    if beg.is_empty() {
        return Ok(vec![]);
    }
    let b0 = beg[0];
    end.retain(|&e| e > b0);
    let num_qrs = beg.len().min(end.len());
    let lens: Vec<f64> = (0..num_qrs).map(|i| (end[i] - beg[i]) as f64).collect();
    // np.mean of the int differences (exact integer sum) * minlenweight; NaN when empty
    let min_len = if num_qrs == 0 { f64::NAN } else { np_sum(&lens) / num_qrs as f64 * 0.4 };
    let mut peaks: Vec<i64> = vec![0];
    for i in 0..num_qrs {
        let (b, e) = (beg[i], end[i]);
        let len_qrs = (e - b) as f64;
        if len_qrs < min_len {
            continue;
        }
        let data = &signal[b as usize..e as usize];
        let locmax = local_maxima(data);
        if !locmax.is_empty() {
            let (prom, _, _) = peak_prominences(data, &locmax);
            let am = crate::dsp::numeric::argmax(&prom);
            let peak = b + locmax[am] as i64;
            if peak - *peaks.last().unwrap() > mindelay {
                peaks.push(peak);
            }
        }
    }
    peaks.remove(0);
    Ok(peaks)
}

// ----------------------------------------------------------------------------- pandas rolling

fn rolling_centered<F: Fn(&[f64]) -> f64>(x: &[f64], window: usize, f: F) -> Vec<f64> {
    let n = x.len();
    let offset = (window - 1) / 2;
    let mut buf = Vec::with_capacity(window);
    (0..n)
        .map(|i| {
            let end = (i + 1 + offset).min(n);
            let start = (i + 1 + offset).saturating_sub(window).min(n);
            buf.clear();
            buf.extend(x[start..end].iter().copied().filter(|v| !v.is_nan()));
            buf.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if buf.is_empty() {
                f64::NAN // min_periods=1
            } else {
                f(&buf)
            }
        })
        .collect()
}

/// pandas `rolling(w, center=True, min_periods=1).median()` (`roll_median_c`).
pub fn rolling_median_centered(x: &[f64], window: usize) -> Vec<f64> {
    rolling_centered(x, window, |s| {
        let nobs = s.len();
        let mid = nobs / 2;
        let r = if nobs % 2 == 1 { s[mid] } else { (s[mid] + s[mid - 1]) / 2.0 };
        if r == 0.0 { 0.0 } else { r }
    })
}

/// pandas `rolling(w, center=True, min_periods=1).quantile(q)` (linear interpolation, `roll_quantile`).
pub fn rolling_quantile_centered(x: &[f64], window: usize, q: f64) -> Vec<f64> {
    rolling_centered(x, window, |s| {
        let nobs = s.len();
        if nobs == 1 {
            return s[0];
        }
        let idxf = q * (nobs - 1) as f64;
        let idx = idxf as usize;
        if idxf == idx as f64 {
            return s[idx];
        }
        let (lo, hi) = (s[idx], s[idx + 1]);
        lo + (hi - lo) * (idxf - idx as f64)
    })
}

// ----------------------------------------------------------------------------- Kubios

#[derive(Default, Debug, Clone)]
struct Artifacts {
    ectopic: Vec<i64>,
    missed: Vec<i64>,
    extra: Vec<i64>,
    longshort: Vec<i64>,
}

impl Artifacts {
    fn count(&self) -> usize {
        self.ectopic.len() + self.missed.len() + self.extra.len() + self.longshort.len()
    }
}

fn compute_threshold(sig: &[f64], alpha: f64, window: usize) -> Vec<f64> {
    let a: Vec<f64> = sig.iter().map(|v| v.abs()).collect();
    let q1 = rolling_quantile_centered(&a, window, 0.25);
    let q3 = rolling_quantile_centered(&a, window, 0.75);
    q1.iter().zip(&q3).map(|(l, h)| alpha * ((h - l) / 2.0)).collect()
}

fn reflect_index(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let mut k = i.rem_euclid(period);
    if k >= n as isize {
        k = period - k;
    }
    k as usize
}

fn np_max2(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}
fn np_min2(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

fn find_artifacts(peaks: &[i64], sr: f64) -> Artifacts {
    let (c1, c2, alpha, ww, medfilt_order) = (0.13, 0.17, 5.2, 91usize, 11usize);
    let n = peaks.len().max(1);
    let mut rr = vec![0.0; n];
    for i in 1..peaks.len() {
        rr[i] = (peaks[i] - peaks[i - 1]) as f64 / sr;
    }
    if rr.len() > 1 {
        rr[0] = np_mean(&rr[1..]);
    } else {
        rr[0] = 1.0;
    }
    let mut drrs = vec![0.0; rr.len()];
    for i in 1..rr.len() {
        drrs[i] = rr[i] - rr[i - 1];
    }
    if drrs.len() > 1 {
        drrs[0] = np_mean(&drrs[1..]);
    } else {
        drrs[0] = 0.0;
    }
    let th1 = compute_threshold(&drrs, alpha, ww);
    for i in 0..drrs.len() {
        drrs[i] = if th1[i] != 0.0 { drrs[i] / th1[i] } else { f64::NAN };
    }
    let m = drrs.len();
    let pad = |d: isize| drrs[reflect_index(d - 2, m)];
    let mut s12 = vec![0.0; m];
    let mut s22 = vec![0.0; m];
    for k in 0..m {
        let d = k as isize + 2;
        let v = pad(d);
        if v > 0.0 {
            s12[k] = np_max2(pad(d - 1), pad(d + 1));
        } else if v < 0.0 {
            s12[k] = np_min2(pad(d - 1), pad(d + 1));
        }
        if v >= 0.0 {
            s22[k] = np_min2(pad(d + 1), pad(d + 2));
        } else if v < 0.0 {
            s22[k] = np_max2(pad(d + 1), pad(d + 2));
        }
    }
    let medrr = rolling_median_centered(&rr, medfilt_order);
    let mut mrrs: Vec<f64> = rr.iter().zip(&medrr).map(|(a, b)| a - b).collect();
    for v in mrrs.iter_mut() {
        if *v < 0.0 {
            *v *= 2.0;
        }
    }
    let th2 = compute_threshold(&mrrs, alpha, ww);
    for i in 0..m {
        mrrs[i] = if th2[i] != 0.0 { mrrs[i] / th2[i] } else { f64::NAN };
    }
    let mut art = Artifacts::default();
    let mut i: usize = 0;
    let size = rr.len() as isize;
    while (i as isize) < size - 2 {
        if drrs[i].abs() <= 1.0 {
            i += 1;
            continue;
        }
        let eq1 = drrs[i] > 1.0 && s12[i] < (-c1 * drrs[i] - c2);
        let eq2 = drrs[i] < -1.0 && s12[i] > (-c1 * drrs[i] + c2);
        if eq1 || eq2 {
            art.ectopic.push(i as i64);
            i += 1;
            continue;
        }
        if !(drrs[i].abs() > 1.0 || mrrs[i].abs() > 3.0) {
            i += 1;
            continue;
        }
        let mut cands = vec![i];
        if drrs[i + 1].abs() < drrs[i + 2].abs() {
            cands.push(i + 1);
        }
        for &j in &cands {
            let eq3 = drrs[j] > 1.0 && s22[j] < -1.0;
            let eq4 = mrrs[j].abs() > 3.0;
            let eq5 = drrs[j] < -1.0 && s22[j] > 1.0;
            if !(eq3 || eq4 || eq5) {
                i += 1;
                continue;
            }
            let eq6 = (rr[j] / 2.0 - medrr[j]).abs() < th2[j];
            let eq7 = (rr[j] + rr[j + 1] - medrr[j]).abs() < th2[j];
            if eq5 && eq7 {
                art.extra.push(j as i64);
                i += 1;
                continue;
            }
            if eq3 && eq6 {
                art.missed.push(j as i64);
                i += 1;
                continue;
            }
            art.longshort.push(j as i64);
            i += 1;
        }
    }
    art
}

fn update_indices(source: &[i64], update: &[i64], upd: i64) -> Vec<i64> {
    if update.is_empty() {
        return update.to_vec();
    }
    let mut u = update.to_vec();
    for &s in source {
        u = u.iter().map(|&x| if x > s { x + upd } else { x }).collect();
    }
    u.sort_unstable();
    u.dedup();
    u
}

fn np_delete(peaks: &[i64], idx: &[i64]) -> Vec<i64> {
    peaks.iter().enumerate().filter(|(i, _)| !idx.contains(&(*i as i64))).map(|(_, &p)| p).collect()
}

fn correct_missed(missed: &[i64], peaks: &[i64]) -> Vec<i64> {
    let len = peaks.len() as i64;
    let valid: Vec<i64> = missed.iter().copied().filter(|&m| m > 1 && m < len).collect();
    // added = prev + (next - prev) / 2 (float) -> np.insert into an int array (truncation)
    let mut ins: Vec<(i64, i64)> = valid
        .iter()
        .map(|&m| {
            let prev = peaks[(m - 1) as usize];
            let next = peaks[m as usize];
            let v = prev as f64 + (next - prev) as f64 / 2.0;
            (m, v as i64)
        })
        .collect();
    ins.sort_by_key(|t| t.0); // stable (mergesort)
    let mut out = Vec::with_capacity(peaks.len() + ins.len());
    let mut k = 0;
    for (i, &p) in peaks.iter().enumerate() {
        while k < ins.len() && ins[k].0 == i as i64 {
            out.push(ins[k].1);
            k += 1;
        }
        out.push(p);
    }
    while k < ins.len() {
        out.push(ins[k].1);
        k += 1;
    }
    out
}

fn correct_misaligned(mis: &[i64], peaks: &[i64]) -> Vec<i64> {
    let len = peaks.len() as i64;
    let valid: Vec<i64> = mis.iter().copied().filter(|&m| m > 1 && m < len - 1).collect();
    let interp: Vec<f64> = valid
        .iter()
        .map(|&m| {
            let prev = peaks[(m - 1) as usize];
            let next = peaks[(m + 1) as usize];
            let half = (next - prev) as f64 / 2.0;
            prev as f64 + half
        })
        .collect();
    let mut out = np_delete(peaks, &valid);
    out.extend(interp.iter().map(|&v| v as i64));
    out.sort(); // mergesort (stable; ints)
    out
}

fn correct_artifacts(a: &Artifacts, peaks: &[i64]) -> Vec<i64> {
    let mut peaks = peaks.to_vec();
    let mut missed = a.missed.clone();
    let mut ectopic = a.ectopic.clone();
    let mut longshort = a.longshort.clone();
    if !a.extra.is_empty() {
        peaks = np_delete(&peaks, &a.extra);
        missed = update_indices(&a.extra, &missed, -1);
        ectopic = update_indices(&a.extra, &ectopic, -1);
        longshort = update_indices(&a.extra, &longshort, -1);
    }
    if !missed.is_empty() {
        peaks = correct_missed(&missed, &peaks);
        ectopic = update_indices(&missed, &ectopic, 1);
        longshort = update_indices(&missed, &longshort, 1);
    }
    if !ectopic.is_empty() {
        peaks = correct_misaligned(&ectopic, &peaks);
    }
    if !longshort.is_empty() {
        peaks = correct_misaligned(&longshort, &peaks);
    }
    peaks
}

/// `signal_fixpeaks(peaks, sampling_rate, method='Kubios', iterative=True)[1]`
pub fn fixpeaks_kubios(peaks: &[i64], fs: i64) -> Vec<i64> {
    let sr = fs as f64;
    let art = find_artifacts(peaks, sr);
    let mut clean = correct_artifacts(&art, peaks);
    let mut cur = art.count();
    loop {
        let new = find_artifacts(&clean, sr);
        let prev = cur;
        cur = new.count();
        if cur >= prev {
            break;
        }
        clean = correct_artifacts(&new, &clean);
    }
    clean
}

// ============================================================================ rate / quality

/// scipy `PchipInterpolator(x, y, extrapolate=True)(xs)` (x strictly increasing, len >= 2).
pub fn pchip(x: &[f64], y: &[f64], xs: &[f64]) -> Vec<f64> {
    let n = x.len();
    let hk: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let mk: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / hk[i]).collect();
    let mut dk = vec![0.0; n];
    if n == 2 {
        dk[0] = mk[0];
        dk[1] = mk[0];
    } else {
        let sign = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else if v == 0.0 { 0.0 } else { f64::NAN };
        for k in 1..n - 1 {
            let cond = sign(mk[k]) != sign(mk[k - 1]) || mk[k] == 0.0 || mk[k - 1] == 0.0;
            if cond {
                dk[k] = 0.0;
            } else {
                let w1 = 2.0 * hk[k] + hk[k - 1];
                let w2 = hk[k] + 2.0 * hk[k - 1];
                let whmean = (w1 / mk[k - 1] + w2 / mk[k]) / (w1 + w2);
                dk[k] = 1.0 / whmean;
            }
        }
        let edge = |h0: f64, h1: f64, m0: f64, m1: f64| -> f64 {
            let d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
            let mask = sign(d) != sign(m0);
            let mask2 = sign(m0) != sign(m1) && d.abs() > 3.0 * m0.abs();
            if mask {
                0.0
            } else if mask2 {
                3.0 * m0
            } else {
                d
            }
        };
        dk[0] = edge(hk[0], hk[1], mk[0], mk[1]);
        dk[n - 1] = edge(hk[n - 2], hk[n - 3], mk[n - 2], mk[n - 3]);
    }
    // CubicHermiteSpline coefficients
    let mut c = vec![[0.0f64; 4]; n - 1];
    for i in 0..n - 1 {
        let dx = hk[i];
        let slope = (y[i + 1] - y[i]) / dx;
        let t = (dk[i] + dk[i + 1] - 2.0 * slope) / dx;
        c[i] = [t / dx, (slope - dk[i]) / dx - t, dk[i], y[i]];
    }
    xs.iter()
        .map(|&xv| {
            // find_interval (extrapolate): a[i] <= x < a[i+1], clamped to [0, n-2]
            let i = if xv < x[0] {
                0
            } else if xv >= x[n - 1] {
                n - 2
            } else {
                match x.binary_search_by(|p| p.partial_cmp(&xv).unwrap()) {
                    Ok(j) => j.min(n - 2),
                    Err(j) => j - 1,
                }
            };
            let s = xv - x[i];
            let mut res = 0.0;
            let mut z = 1.0;
            for kp in 0..4 {
                res = res + c[i][3 - kp] * z * 1.0;
                if kp < 3 {
                    z *= s;
                }
            }
            res
        })
        .collect()
}

/// `signal_rate(peaks, sampling_rate, desired_length)` (monotone_cubic). NaN vector for <= 3 peaks.
pub fn signal_rate(peaks: &[i64], fs: i64, desired_length: usize) -> Result<Vec<f64>> {
    if peaks.len() <= 3 {
        return Ok(vec![f64::NAN; desired_length]);
    }
    if desired_length as i64 <= *peaks.last().unwrap() {
        bail!("NeuroKit error: desired_length must be None or larger than the index of the last peak.");
    }
    let sr = fs as f64;
    let mut period = vec![0.0; peaks.len()];
    for i in 1..peaks.len() {
        period[i] = (peaks[i] - peaks[i - 1]) as f64 / sr;
    }
    period[0] = np_mean(&period[1..]);
    let xs: Vec<f64> = (0..desired_length).map(|v| v as f64).collect();
    let mut xv: Vec<f64> = peaks.iter().map(|&p| p as f64).collect();
    let mut yv = period;
    if xv.windows(2).any(|w| w[0] == w[1]) {
        // _signal_interpolate_average_duplicates: np.unique + bincount mean
        let mut ux: Vec<f64> = Vec::new();
        let mut sy: Vec<f64> = Vec::new();
        let mut cnt: Vec<f64> = Vec::new();
        let mut order: Vec<usize> = (0..xv.len()).collect();
        order.sort_by(|&a, &b| xv[a].partial_cmp(&xv[b]).unwrap());
        for &k in &order {
            if ux.last() == Some(&xv[k]) {
                *sy.last_mut().unwrap() += yv[k];
                *cnt.last_mut().unwrap() += 1.0;
            } else {
                ux.push(xv[k]);
                sy.push(yv[k]);
                cnt.push(1.0);
            }
        }
        yv = sy.iter().zip(&cnt).map(|(s, c)| s / c).collect();
        xv = ux;
    }
    let mut period = if xv.len() == 1 {
        vec![yv[0]; desired_length]
    } else {
        pchip(&xv, &yv, &xs)
    };
    let (x0, xl) = (xv[0], *xv.last().unwrap());
    let (y0, yl) = (yv[0], *yv.last().unwrap());
    for (i, v) in period.iter_mut().enumerate() {
        let x = i as f64;
        if x < x0 {
            *v = y0;
        }
        if x > xl {
            *v = yl;
        }
    }
    Ok(period.iter().map(|p| 60.0 / p).collect())
}

/// numpy `linspace(start, stop, num)` (endpoint=True)
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    crate::dsp::numeric::linspace(start, stop, num)
}

/// `_ecg_quality_averageQRS(ecg_cleaned, rpeaks, sampling_rate)`.
pub fn ecg_quality_average_qrs(clean: &[f64], rpeaks: &[i64], fs: i64) -> Result<Vec<f64>> {
    let n = clean.len();
    if rpeaks.is_empty() {
        return Ok(vec![f64::NAN; n]);
    }
    let sr = fs as f64;
    // ecg_segment
    if (n as f64) < sr * 4.0 {
        bail!("The data length is too small to be segmented.");
    }
    let rate = signal_rate(rpeaks, fs, n)?;
    let heart_rate = np_mean(&rate);
    let window_size = 60.0 / heart_rate;
    let epochs_start = -(0.35 * window_size);
    let epochs_end = (1.0 - 0.35) * window_size;
    // epochs_create
    let duration = epochs_end - epochs_start;
    let dur_samples = duration * sr;
    if !dur_samples.is_finite() {
        bail!("cannot convert float NaN to integer");
    }
    let buffer = dur_samples as i64; // int()
    let total = n as i64 + 2 * buffer;
    let value_at = |k: i64| -> f64 {
        // concatenated data: NaN buffer, signal, NaN buffer
        if k < buffer || k >= buffer + n as i64 { f64::NAN } else { clean[(k - buffer) as usize] }
    };
    struct Beat {
        times: Vec<f64>,
        vals: Vec<f64>,
    }
    let mut beats: Vec<Beat> = Vec::with_capacity(rpeaks.len());
    for &rp in rpeaks {
        let onset = (rp + buffer) as f64;
        let start = onset + epochs_start * sr;
        let end = onset + epochs_end * sr;
        let (s, e) = (start as i64, end as i64);
        // iloc slicing clamps to [0, total]
        let s_c = s.clamp(0, total);
        let e_c = e.clamp(0, total).max(s_c);
        let len = (e_c - s_c) as usize;
        let mut vals: Vec<f64> = (s_c..e_c).map(value_at).collect();
        // ecg_segment: the *last* heartbeat (by label) gets NaN where Index >= len(ecg)
        let _ = &mut vals;
        beats.push(Beat { times: linspace(epochs_start, epochs_end, len), vals });
    }
    if let Some(last) = beats.last_mut() {
        let rp = *rpeaks.last().unwrap();
        let onset = (rp + buffer) as f64;
        let s = ((onset + epochs_start * sr) as i64).clamp(0, total);
        for (k, v) in last.vals.iter_mut().enumerate() {
            let index = s + k as i64 - buffer;
            if index >= n as i64 {
                *v = f64::NAN;
            }
        }
    }
    // pivot(index=Label, columns=Time): union of all time values (sorted)
    let mut union: Vec<f64> = beats.iter().flat_map(|b| b.times.iter().copied()).collect();
    union.sort_by(|a, b| a.partial_cmp(b).unwrap());
    union.dedup_by(|a, b| a.to_bits() == b.to_bits() || *a == *b);
    let nonmissing: Vec<usize> = (0..beats.len())
        .filter(|&i| {
            let b = &beats[i];
            b.times.len() == union.len() && b.times.iter().zip(&union).all(|(t, u)| t == u) && b.vals.iter().all(|v| !v.is_nan())
        })
        .collect();
    let nb = beats.len();
    let mut quality = vec![0.0; nb];
    if !nonmissing.is_empty() {
        let nt = union.len();
        let rows: Vec<&Vec<f64>> = nonmissing.iter().map(|&i| &beats[i].vals).collect();
        let nr = rows.len();
        // standardize: column-wise nanmean / nanstd(ddof=1), sequential over rows
        let mut mean = rows[0].clone();
        for r in &rows[1..] {
            for t in 0..nt {
                mean[t] += r[t];
            }
        }
        for v in mean.iter_mut() {
            *v /= nr as f64;
        }
        let mut var = vec![0.0; nt];
        for (ri, r) in rows.iter().enumerate() {
            for t in 0..nt {
                let d = r[t] - mean[t];
                let sq = d * d;
                var[t] = if ri == 0 { sq } else { var[t] + sq };
            }
        }
        let std: Vec<f64> = var.iter().map(|v| (v / (nr as f64 - 1.0)).sqrt()).collect();
        // Z.mean(axis=1): sequential over the time columns
        let dist: Vec<f64> = rows
            .iter()
            .map(|r| {
                let mut acc = 0.0;
                for t in 0..nt {
                    let z = (r[t] - mean[t]) / std[t];
                    acc = if t == 0 { z } else { acc + z };
                }
                acc / nt as f64
            })
            .collect();
        // rescale(np.abs(dist), to=[0, 1]); np.abs(dist - 1)
        let ad: Vec<f64> = dist.iter().map(|v| v.abs()).collect();
        let finite: Vec<f64> = ad.iter().copied().filter(|v| !v.is_nan()).collect();
        let (mn, mx) = if finite.is_empty() {
            (f64::NAN, f64::NAN)
        } else {
            (finite.iter().cloned().fold(f64::INFINITY, f64::min), finite.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
        };
        let f = 1.0 / (mx - mn);
        for (k, &i) in nonmissing.iter().enumerate() {
            let r = f * (ad[k] - mn) + 0.0;
            quality[i] = (r - 1.0).abs();
        }
    }
    // signal_interpolate(rpeaks, quality, x_new=arange(n), method='previous')
    Ok(interpolate_previous(rpeaks, &quality, n))
}

/// `signal_interpolate(x, y, x_new=np.arange(n), method='previous')` (interp1d kind='previous',
/// fill_value=(y[0], y[-1])).
fn interpolate_previous(x: &[i64], y: &[f64], n: usize) -> Vec<f64> {
    let mut xv: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let mut yv = y.to_vec();
    if xv.windows(2).any(|w| w[0] == w[1]) {
        let mut ux: Vec<f64> = Vec::new();
        let mut sy: Vec<f64> = Vec::new();
        let mut cnt: Vec<f64> = Vec::new();
        let mut order: Vec<usize> = (0..xv.len()).collect();
        order.sort_by(|&a, &b| xv[a].partial_cmp(&xv[b]).unwrap());
        for &k in &order {
            if ux.last() == Some(&xv[k]) {
                *sy.last_mut().unwrap() += yv[k];
                *cnt.last_mut().unwrap() += 1.0;
            } else {
                ux.push(xv[k]);
                sy.push(yv[k]);
                cnt.push(1.0);
            }
        }
        yv = sy.iter().zip(&cnt).map(|(s, c)| s / c).collect();
        xv = ux;
    }
    if xv.len() == 1 {
        return vec![yv[0]; n];
    }
    let (x0, xl) = (xv[0], *xv.last().unwrap());
    let mut out = Vec::with_capacity(n);
    let mut k = 0usize; // number of x <= t
    for t in 0..n {
        let tv = t as f64;
        while k < xv.len() && xv[k] <= tv {
            k += 1;
        }
        if tv < x0 {
            out.push(yv[0]);
        } else if tv > xl {
            out.push(*yv.last().unwrap());
        } else {
            out.push(yv[k - 1]);
        }
    }
    out
}

// ============================================================================ ecg_process

/// What `compute_brain_heart_coupling` uses from `nk.ecg_process`.
#[derive(Clone, Debug)]
pub struct EcgProcess {
    pub clean: Vec<f64>,
    pub quality: Vec<f64>,
    /// `info['ECG_R_Peaks']` (Kubios-corrected)
    pub rpeaks: Vec<i64>,
}

/// `nk.ecg_process(x, sampling_rate)`; `Err` when Python raises.
///
/// Not emulated: exceptions raised only inside `ecg_delineate` (DWT) / `ecg_phase`, which do not
/// influence `ECG_Clean` or `ECG_Quality` when they do not raise.
pub fn ecg_process(x: &[f64], fs: i64) -> Result<EcgProcess> {
    let clean = ecg_clean(x, fs)?;
    let peaks = ecg_findpeaks_neurokit(&clean, fs)?;
    let rpeaks = fixpeaks_kubios(&peaks, fs);
    // signal_rate(info, desired_length=len): raises only if a peak lies beyond the signal
    if rpeaks.len() > 3 && *rpeaks.last().unwrap() >= clean.len() as i64 {
        bail!("NeuroKit error: desired_length must be None or larger than the index of the last peak.");
    }
    let quality = ecg_quality_average_qrs(&clean, &rpeaks, fs)?;
    Ok(EcgProcess { clean, quality, rpeaks })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sos_256_matches_scipy() {
        let want = [
            "0x1.f5ef0c77d3e9ap-1", "-0x1.f5ef0c77d3e9ap-1", "0x0.0p+0", "0x1.0000000000000p+0", "-0x1.f9c14b45dc420p-1", "0x0.0p+0",
            "0x1.0000000000000p+0", "-0x1.0000000000000p+1", "0x1.0000000000000p+0", "0x1.0000000000000p+0", "-0x1.faedc07bf76ecp+0",
            "0x1.f5ef0c77e6a9dp-1", "0x1.0000000000000p+0", "-0x1.0000000000000p+1", "0x1.0000000000000p+0", "0x1.0000000000000p+0",
            "-0x1.fe07016cc154fp+0", "0x1.fc21acef11d2ap-1",
        ];
        let sos = butter_highpass_sos(5, 0.5, 256.0).unwrap();
        let got: Vec<f64> = sos.iter().flat_map(|s| s.iter().copied()).collect();
        let parse = |s: &str| -> f64 {
            let neg = s.starts_with('-');
            let s = s.trim_start_matches('-').trim_start_matches("0x");
            let (mant, exp) = s.split_once('p').unwrap();
            let (ip, fp) = mant.split_once('.').unwrap();
            let m = u64::from_str_radix(&format!("{ip}{fp}"), 16).unwrap() as f64 / 16f64.powi(fp.len() as i32);
            let v = m * 2f64.powi(exp.parse::<i32>().unwrap());
            if neg { -v } else { v }
        };
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(g.to_bits(), parse(w).to_bits(), "{g} vs {w}");
        }
    }
}
