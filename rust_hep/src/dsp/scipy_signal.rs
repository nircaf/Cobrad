//! Ports of the scipy.signal / scipy.ndimage routines used by the pipeline.

use super::fft::rfft;
use super::numeric::{np_mean, np_median, np_sum};
use super::windows::get_window;
use rustfft::num_complex::Complex64;

// ----------------------------------------------------------------------------- butter

fn poly(roots: &[Complex64]) -> Vec<Complex64> {
    let mut a = vec![Complex64::new(1.0, 0.0)];
    for r in roots {
        let mut na = vec![Complex64::new(0.0, 0.0); a.len() + 1];
        for (i, &c) in a.iter().enumerate() {
            na[i] += c;
            na[i + 1] += -c * r;
        }
        a = na;
    }
    a
}

/// `scipy.signal.butter(N, Wn, btype)` returning (b, a). Wn normalised to Nyquist (fs=2).
pub fn butter(order: usize, wn: &[f64], btype: &str) -> (Vec<f64>, Vec<f64>) {
    let pi = std::f64::consts::PI;
    // buttap
    let p: Vec<Complex64> = (0..order)
        .map(|i| {
            let m = -(order as f64) + 1.0 + 2.0 * i as f64;
            -(Complex64::new(0.0, pi * m / (2.0 * order as f64))).exp()
        })
        .collect();
    let z: Vec<Complex64> = vec![];
    let k = 1.0f64;
    let fs = 2.0f64;
    let warped: Vec<f64> = wn.iter().map(|&w| 2.0 * fs * (pi * w / fs).tan()).collect();
    let (z2, p2, k2) = match btype {
        "band" | "bandpass" => {
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            let degree = p.len() - z.len();
            let p_lp: Vec<Complex64> = p.iter().map(|&v| v * bw / 2.0).collect();
            let mut p_bp = Vec::new();
            for &v in &p_lp {
                p_bp.push(v + (v * v - wo * wo).sqrt());
            }
            for &v in &p_lp {
                p_bp.push(v - (v * v - wo * wo).sqrt());
            }
            let z_bp = vec![Complex64::new(0.0, 0.0); degree];
            (z_bp, p_bp, k * bw.powi(degree as i32))
        }
        "low" | "lowpass" => {
            let wo = warped[0];
            let degree = p.len() - z.len();
            let p_lp: Vec<Complex64> = p.iter().map(|&v| v * wo).collect();
            (vec![], p_lp, k * wo.powi(degree as i32))
        }
        "high" | "highpass" => {
            let wo = warped[0];
            let degree = p.len() - z.len();
            let p_hp: Vec<Complex64> = p.iter().map(|&v| Complex64::new(wo, 0.0) / v).collect();
            let z_hp = vec![Complex64::new(0.0, 0.0); degree];
            let prod_p = p.iter().fold(Complex64::new(1.0, 0.0), |acc, &v| acc * (-v));
            let kk = k * (Complex64::new(1.0, 0.0) / prod_p).re;
            (z_hp, p_hp, kk)
        }
        _ => panic!("btype"),
    };
    // bilinear_zpk
    let fs2 = 2.0 * fs;
    let degree = p2.len() - z2.len();
    let mut z_z: Vec<Complex64> = z2.iter().map(|&v| (fs2 + v) / (fs2 - v)).collect();
    let p_z: Vec<Complex64> = p2.iter().map(|&v| (fs2 + v) / (fs2 - v)).collect();
    z_z.extend(std::iter::repeat(Complex64::new(-1.0, 0.0)).take(degree));
    let num = z2.iter().fold(Complex64::new(1.0, 0.0), |acc, &v| acc * (fs2 - v));
    let den = p2.iter().fold(Complex64::new(1.0, 0.0), |acc, &v| acc * (fs2 - v));
    let k_z = k2 * (num / den).re;
    // zpk2tf
    let b: Vec<f64> = poly(&z_z).iter().map(|c| k_z * c.re).collect();
    let a: Vec<f64> = poly(&p_z).iter().map(|c| c.re).collect();
    (b, a)
}

// ----------------------------------------------------------------------------- lfilter

/// Direct-form II transposed `scipy.signal.lfilter(b, a, x, zi)`.
pub fn lfilter(b: &[f64], a: &[f64], x: &[f64], zi: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let n = b.len().max(a.len());
    let mut bb = vec![0.0; n];
    let mut aa = vec![0.0; n];
    bb[..b.len()].copy_from_slice(b);
    aa[..a.len()].copy_from_slice(a);
    let a0 = aa[0];
    if a0 != 1.0 {
        for v in bb.iter_mut() {
            *v /= a0;
        }
        for v in aa.iter_mut() {
            *v /= a0;
        }
    }
    let mut z = vec![0.0; n - 1];
    if let Some(zi) = zi {
        z.copy_from_slice(zi);
    }
    let mut y = vec![0.0; x.len()];
    for (t, &xn) in x.iter().enumerate() {
        let yn = if n > 1 { z[0] + bb[0] * xn } else { bb[0] * xn };
        if n > 1 {
            for k in 0..n - 2 {
                z[k] = z[k + 1] + xn * bb[k + 1] - yn * aa[k + 1];
            }
            z[n - 2] = xn * bb[n - 1] - yn * aa[n - 1];
        }
        y[t] = yn;
    }
    (y, z)
}

fn solve_dense(mut m: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Vec<f64> {
    let n = rhs.len();
    for c in 0..n {
        let mut piv = c;
        for r in c + 1..n {
            if m[r][c].abs() > m[piv][c].abs() {
                piv = r;
            }
        }
        m.swap(c, piv);
        rhs.swap(c, piv);
        for r in c + 1..n {
            let f = m[r][c] / m[c][c];
            for k in c..n {
                m[r][k] -= f * m[c][k];
            }
            rhs[r] -= f * rhs[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        for k in r + 1..n {
            s -= m[r][k] * x[k];
        }
        x[r] = s / m[r][r];
    }
    x
}

/// `scipy.signal.lfilter_zi(b, a)`
pub fn lfilter_zi(b: &[f64], a: &[f64]) -> Vec<f64> {
    let n = b.len().max(a.len());
    let mut bb = vec![0.0; n];
    let mut aa = vec![0.0; n];
    bb[..b.len()].copy_from_slice(b);
    aa[..a.len()].copy_from_slice(a);
    let a0 = aa[0];
    if a0 != 1.0 {
        for v in bb.iter_mut() {
            *v /= a0;
        }
        for v in aa.iter_mut() {
            *v /= a0;
        }
    }
    let m = n - 1;
    // companion(a).T : companion first row = -a[1:]/a[0]; subdiag ones
    let mut iminus = vec![vec![0.0; m]; m];
    for i in 0..m {
        for j in 0..m {
            let comp_ji = if j == 0 { -aa[i + 1] } else if i == j - 1 { 1.0 } else { 0.0 };
            // companion C: C[0][k] = -a[k+1]; C[k][k-1] = 1. (C.T)[i][j] = C[j][i]
            let _ = comp_ji;
            let c_ji = if j == 0 { -aa[i + 1] } else if i + 1 == j { 1.0 } else { 0.0 };
            iminus[i][j] = (if i == j { 1.0 } else { 0.0 }) - c_ji;
        }
    }
    let rhs: Vec<f64> = (0..m).map(|i| bb[i + 1] - aa[i + 1] * bb[0]).collect();
    solve_dense(iminus, rhs)
}

/// `scipy.signal.filtfilt(b, a, x)` (padtype='odd', padlen=3*max(len(a),len(b)), method='pad').
pub fn filtfilt(b: &[f64], a: &[f64], x: &[f64]) -> Vec<f64> {
    let ntaps = b.len().max(a.len());
    let padlen = 3 * ntaps;
    assert!(x.len() > padlen, "The length of the input vector x must be greater than padlen");
    let n = x.len();
    let mut ext = Vec::with_capacity(n + 2 * padlen);
    let x0 = x[0];
    for i in (1..=padlen).rev() {
        ext.push(2.0 * x0 - x[i]);
    }
    ext.extend_from_slice(x);
    let xl = x[n - 1];
    for i in 0..padlen {
        ext.push(2.0 * xl - x[n - 2 - i]);
    }
    let zi = lfilter_zi(b, a);
    let z0: Vec<f64> = zi.iter().map(|&v| v * ext[0]).collect();
    let (y, _) = lfilter(b, a, &ext, Some(&z0));
    let y0 = *y.last().unwrap();
    let yr: Vec<f64> = y.iter().rev().copied().collect();
    let z1: Vec<f64> = zi.iter().map(|&v| v * y0).collect();
    let (y2, _) = lfilter(b, a, &yr, Some(&z1));
    let out: Vec<f64> = y2.iter().rev().copied().collect();
    out[padlen..padlen + n].to_vec()
}

// ----------------------------------------------------------------------------- savgol

fn lstsq_min_norm(a_rows: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    // underdetermined A (m x n, m<n): x = A^T (A A^T)^{-1} y via SVD-backed pseudo-inverse
    let m = a_rows.len();
    let n = a_rows[0].len();
    let a = nalgebra::DMatrix::from_fn(m, n, |i, j| a_rows[i][j]);
    let yv = nalgebra::DVector::from_column_slice(y);
    let svd = a.svd(true, true);
    let x = svd.solve(&yv, 1e-14).expect("lstsq");
    x.iter().copied().collect()
}

/// `scipy.signal.savgol_coeffs(window_length, polyorder)` (deriv=0, use='conv')
pub fn savgol_coeffs(window_length: usize, polyorder: usize) -> Vec<f64> {
    let pos = window_length / 2;
    let mut x: Vec<f64> = (0..window_length).map(|i| i as f64 - pos as f64).collect();
    x.reverse();
    let a: Vec<Vec<f64>> = (0..=polyorder).map(|o| x.iter().map(|&v| v.powi(o as i32)).collect()).collect();
    let mut y = vec![0.0; polyorder + 1];
    y[0] = 1.0;
    lstsq_min_norm(&a, &y)
}

fn polyfit_eval(xs: &[f64], ys: &[f64], order: usize, eval_at: &[f64]) -> Vec<f64> {
    let n = xs.len();
    let a = nalgebra::DMatrix::from_fn(n, order + 1, |i, j| xs[i].powi((order - j) as i32));
    let yv = nalgebra::DVector::from_column_slice(ys);
    let svd = a.svd(true, true);
    let c = svd.solve(&yv, 1e-14).expect("polyfit");
    eval_at
        .iter()
        .map(|&t| {
            let mut acc = 0.0;
            for j in 0..=order {
                acc = acc * t + c[j];
            }
            acc
        })
        .collect()
}

/// `scipy.signal.savgol_filter(x, window_length, polyorder, mode='interp')`
pub fn savgol_filter(x: &[f64], window_length: usize, polyorder: usize) -> Vec<f64> {
    let n = x.len();
    let coeffs = savgol_coeffs(window_length, polyorder);
    let half = window_length / 2;
    // convolve1d(x, coeffs, mode='constant'): out[i] = sum_j c[j] * x[i + half - j]
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..window_length {
            let idx = i as isize + half as isize - j as isize;
            if idx >= 0 && (idx as usize) < n {
                acc += coeffs[j] * x[idx as usize];
            }
        }
        y[i] = acc;
    }
    if window_length <= n {
        let xs: Vec<f64> = (0..window_length).map(|v| v as f64).collect();
        let left: Vec<f64> = (0..half).map(|v| v as f64).collect();
        let lv = polyfit_eval(&xs, &x[..window_length], polyorder, &left);
        y[..half].copy_from_slice(&lv);
        let right: Vec<f64> = (window_length - half..window_length).map(|v| v as f64).collect();
        let rv = polyfit_eval(&xs, &x[n - window_length..], polyorder, &right);
        y[n - half..].copy_from_slice(&rv);
    }
    y
}

// ----------------------------------------------------------------------------- median filter

/// `scipy.ndimage.median_filter(x, size)` with mode='reflect' (1-D).
pub fn median_filter(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    let half = size / 2;
    let reflect = |i: isize| -> f64 {
        let nn = n as isize;
        let mut k = i;
        // 'reflect' (d c b a | a b c d | d c b a)
        loop {
            if k < 0 {
                k = -k - 1;
            } else if k >= nn {
                k = 2 * nn - k - 1;
            } else {
                break;
            }
        }
        x[k as usize]
    };
    let mut win = vec![0.0; size];
    (0..n)
        .map(|i| {
            for j in 0..size {
                win[j] = reflect(i as isize + j as isize - half as isize);
            }
            win.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            win[size / 2]
        })
        .collect()
}

// ----------------------------------------------------------------------------- find_peaks

/// `_local_maxima_1d` -> midpoints of local maxima (plateau aware).
pub fn local_maxima(x: &[f64]) -> Vec<usize> {
    let n = x.len();
    let mut out = Vec::new();
    if n < 3 {
        return out;
    }
    let i_max = n - 1;
    let mut i = 1;
    while i < i_max {
        if x[i - 1] < x[i] {
            let mut ahead = i + 1;
            while ahead < i_max && x[ahead] == x[i] {
                ahead += 1;
            }
            if x[ahead] < x[i] {
                out.push((i + ahead - 1) / 2);
                i = ahead;
            }
        }
        i += 1;
    }
    out
}

/// `scipy.signal.peak_prominences(x, peaks)` (wlen=None) -> (prominences, left_bases, right_bases)
pub fn peak_prominences(x: &[f64], peaks: &[usize]) -> (Vec<f64>, Vec<usize>, Vec<usize>) {
    let n = x.len();
    let mut prom = Vec::with_capacity(peaks.len());
    let mut lb = Vec::with_capacity(peaks.len());
    let mut rb = Vec::with_capacity(peaks.len());
    for &p in peaks {
        let mut left_min = x[p];
        let mut left_base = p;
        let mut i = p as isize;
        while i >= 0 && x[i as usize] <= x[p] {
            if x[i as usize] < left_min {
                left_min = x[i as usize];
                left_base = i as usize;
            }
            i -= 1;
        }
        let mut right_min = x[p];
        let mut right_base = p;
        let mut i = p;
        while i < n && x[i] <= x[p] {
            if x[i] < right_min {
                right_min = x[i];
                right_base = i;
            }
            i += 1;
        }
        prom.push(x[p] - left_min.max(right_min));
        lb.push(left_base);
        rb.push(right_base);
    }
    (prom, lb, rb)
}

#[derive(Default, Clone)]
pub struct PeakOpts {
    pub height: Option<f64>,
    pub distance: Option<f64>,
    pub prominence: Option<f64>,
}

pub struct Peaks {
    pub peaks: Vec<usize>,
    pub prominences: Vec<f64>,
}

/// `scipy.signal.find_peaks(x, height=, distance=, prominence=)` (min-only conditions).
pub fn find_peaks(x: &[f64], opts: &PeakOpts) -> Peaks {
    let mut peaks = local_maxima(x);
    if let Some(h) = opts.height {
        peaks.retain(|&p| x[p] >= h);
    }
    if let Some(d) = opts.distance {
        let dist = d.ceil() as usize;
        let np_ = peaks.len();
        let mut keep = vec![true; np_];
        let mut order: Vec<usize> = (0..np_).collect();
        order.sort_by(|&a, &b| x[peaks[a]].partial_cmp(&x[peaks[b]]).unwrap_or(std::cmp::Ordering::Equal));
        for ii in (0..np_).rev() {
            let j = order[ii];
            if !keep[j] {
                continue;
            }
            let mut k = j as isize - 1;
            while k >= 0 && peaks[j] - peaks[k as usize] < dist {
                keep[k as usize] = false;
                k -= 1;
            }
            let mut k = j + 1;
            while k < np_ && peaks[k] - peaks[j] < dist {
                keep[k] = false;
                k += 1;
            }
        }
        peaks = peaks.iter().zip(keep).filter(|(_, k)| *k).map(|(p, _)| *p).collect();
    }
    let mut prominences = vec![];
    if let Some(pmin) = opts.prominence {
        let (pr, _, _) = peak_prominences(x, &peaks);
        let mut np2 = vec![];
        for (i, &p) in peaks.iter().enumerate() {
            if pr[i] >= pmin {
                np2.push(p);
                prominences.push(pr[i]);
            }
        }
        peaks = np2;
    }
    Peaks { peaks, prominences }
}

// ----------------------------------------------------------------------------- welch

/// `scipy.signal.welch(x, fs, window, nperseg, average)` with detrend='constant', density, onesided.
pub fn welch(x: &[f64], fs: f64, window: &str, nperseg: usize, average: &str) -> (Vec<f64>, Vec<f64>) {
    let nperseg = nperseg.min(x.len());
    let noverlap = nperseg / 2;
    let nfft = nperseg;
    let win = get_window(window, nperseg, true);
    let w2: Vec<f64> = win.iter().map(|w| w * w).collect();
    let scale = 1.0 / (fs * np_sum(&w2));
    let step = nperseg - noverlap;
    let nseg = (x.len() - noverlap) / step;
    let nf = nfft / 2 + 1;
    let mut per_seg: Vec<Vec<f64>> = Vec::with_capacity(nseg);
    let mut seg = vec![0.0; nperseg];
    for s in 0..nseg {
        let chunk = &x[s * step..s * step + nperseg];
        let m = np_mean(chunk);
        for i in 0..nperseg {
            seg[i] = (chunk[i] - m) * win[i];
        }
        let xf = rfft(&seg, nfft);
        // numpy's complex multiply of conj(X)*X uses FMA: re = fma(a, a, b*b)
        let mut p: Vec<f64> = xf.iter().map(|c| crate::yasa::npcomplex::abs2(*c) * scale).collect();
        if nfft % 2 == 0 {
            for v in p[1..nf - 1].iter_mut() {
                *v *= 2.0;
            }
        } else {
            for v in p[1..].iter_mut() {
                *v *= 2.0;
            }
        }
        per_seg.push(p);
    }
    let mut psd = vec![0.0; nf];
    let mut col = vec![0.0; nseg];
    for f in 0..nf {
        for s in 0..nseg {
            col[s] = per_seg[s][f];
        }
        psd[f] = if average == "median" {
            let bias = {
                let mut acc = Vec::new();
                let mut k = 1.0;
                while k <= ((nseg as f64 - 1.0) / 2.0).floor() {
                    let ii2 = 2.0 * k;
                    acc.push(1.0 / (ii2 + 1.0) - 1.0 / ii2);
                    k += 1.0;
                }
                1.0 + np_sum(&acc)
            };
            np_median(&col) / bias
        } else {
            np_mean(&col)
        };
    }
    let val = 1.0 / (nfft as f64 * (1.0 / fs));
    let freqs: Vec<f64> = (0..nf).map(|i| i as f64 * val).collect();
    (freqs, psd)
}

/// np.trapz(y, x)
pub fn trapz(y: &[f64], x: &[f64]) -> f64 {
    if y.len() < 2 {
        return 0.0;
    }
    let terms: Vec<f64> = (0..y.len() - 1).map(|i| (x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2.0).collect();
    np_sum(&terms)
}

/// np.trapz(y, dx=dx)
pub fn trapz_dx(y: &[f64], dx: f64) -> f64 {
    if y.len() < 2 {
        return 0.0;
    }
    let terms: Vec<f64> = (0..y.len() - 1).map(|i| dx * (y[i + 1] + y[i]) / 2.0).collect();
    np_sum(&terms)
}
