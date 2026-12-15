//! PyPREP line-noise removal: `mne.filter.notch_filter(x, Fs, freqs, method='spectrum_fit',
//! mt_bandwidth=2, p_value=0.01, filter_length='10s')` (`_mt_spectrum_proc` with explicit
//! line frequencies: DPSS tapers, constant-overlap-add with a periodic Hann window).

use crate::dsp::fft::rfft;
use crate::dsp::numeric::np_sum;
use crate::dsp::windows::get_window;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Mutex;

/// Sturm count: number of eigenvalues of the symmetric tridiagonal (d, e) that are < x.
fn sturm_count(d: &[f64], e2: &[f64], x: f64) -> usize {
    let mut cnt = 0;
    let mut q = d[0] - x;
    if q < 0.0 {
        cnt += 1;
    }
    for i in 1..d.len() {
        let qq = if q == 0.0 { f64::EPSILON * (d[i].abs() + 1.0) } else { q };
        q = d[i] - x - e2[i - 1] / qq;
        if q < 0.0 {
            cnt += 1;
        }
    }
    cnt
}

/// k-th smallest eigenvalue (0-based) by bisection.
fn eig_bisect(d: &[f64], e: &[f64], e2: &[f64], k: usize) -> f64 {
    let n = d.len();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..n {
        let r = if i > 0 { e[i - 1].abs() } else { 0.0 } + if i + 1 < n { e[i].abs() } else { 0.0 };
        lo = lo.min(d[i] - r);
        hi = hi.max(d[i] + r);
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if sturm_count(d, e2, mid) > k {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Solve (T - lam I) x = b, tridiagonal Gaussian elimination with partial pivoting.
fn tri_solve_shifted(d: &[f64], e: &[f64], lam: f64, b: &[f64]) -> Vec<f64> {
    let n = d.len();
    // rows: (sub, diag, sup, sup2) after pivoting
    let mut a: Vec<f64> = d.iter().map(|v| v - lam).collect(); // diag
    let mut c: Vec<f64> = e.to_vec(); // super
    let mut s2 = vec![0.0; n]; // second super (fill-in)
    let mut sub: Vec<f64> = e.to_vec(); // sub
    let mut x = b.to_vec();
    let tiny = f64::EPSILON * d.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1.0);
    for i in 0..n - 1 {
        if sub[i].abs() > a[i].abs() {
            // swap rows i and i+1
            let (ai, ci, si) = (a[i], c[i], s2[i]);
            let (bi1, ai1, ci1) = (sub[i], a[i + 1], if i + 1 < n - 1 { c[i + 1] } else { 0.0 });
            a[i] = bi1;
            c[i] = ai1;
            s2[i] = ci1;
            sub[i] = ai;
            a[i + 1] = ci;
            if i + 1 < n - 1 {
                c[i + 1] = si;
            }
            x.swap(i, i + 1);
        }
        if a[i] == 0.0 {
            a[i] = tiny;
        }
        let f = sub[i] / a[i];
        a[i + 1] -= f * c[i];
        if i + 1 < n - 1 {
            c[i + 1] -= f * s2[i];
        }
        x[i + 1] -= f * x[i];
    }
    if a[n - 1] == 0.0 {
        a[n - 1] = tiny;
    }
    x[n - 1] /= a[n - 1];
    if n >= 2 {
        x[n - 2] = (x[n - 2] - c[n - 2] * x[n - 1]) / a[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        x[i] = (x[i] - c[i] * x[i + 1] - s2[i] * x[i + 2]) / a[i];
    }
    x
}

/// `scipy.signal.windows.dpss(N, NW, Kmax, sym=False, norm=2)` (MNE `dpss_windows`, low_bias=False).
pub fn dpss(n: usize, nw: f64, kmax: usize) -> Vec<Vec<f64>> {
    let m = n + 1; // sym=False -> extend
    let w = nw / m as f64;
    let cw = (2.0 * std::f64::consts::PI * w).cos();
    let d: Vec<f64> = (0..m).map(|i| ((m as f64 - 1.0 - 2.0 * i as f64) / 2.0).powi(2) * cw).collect();
    let e: Vec<f64> = (1..m).map(|i| (i as f64) * ((m - i) as f64) / 2.0).collect();
    let e2: Vec<f64> = e.iter().map(|v| v * v).collect();
    let lams: Vec<f64> = (0..kmax).into_par_iter().map(|j| eig_bisect(&d, &e, &e2, m - 1 - j)).collect();
    let mut wins: Vec<Vec<f64>> = Vec::with_capacity(kmax);
    for &lam in lams.iter() {
        let mut x: Vec<f64> = (0..m).map(|i| 1.0 + 0.01 * ((i * 7919) % 101) as f64 / 101.0).collect();
        for _ in 0..4 {
            for v in wins.iter() {
                let p: f64 = v.iter().zip(&x).map(|(a, b)| a * b).sum();
                for (xi, vi) in x.iter_mut().zip(v) {
                    *xi -= p * vi;
                }
            }
            x = tri_solve_shifted(&d, &e, lam, &x);
            let nrm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in x.iter_mut() {
                *v /= nrm;
            }
        }
        for v in wins.iter() {
            let p: f64 = v.iter().zip(&x).map(|(a, b)| a * b).sum();
            for (xi, vi) in x.iter_mut().zip(v) {
                *xi -= p * vi;
            }
        }
        let nrm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in x.iter_mut() {
            *v /= nrm;
        }
        wins.push(x);
    }
    // sign conventions
    for (k, wv) in wins.iter_mut().enumerate() {
        if k % 2 == 0 {
            if np_sum(wv) < 0.0 {
                wv.iter_mut().for_each(|v| *v = -*v);
            }
        } else {
            let thresh = (1e-7f64).max(1.0 / m as f64);
            if let Some(&f) = wv.iter().find(|&&v| v * v > thresh) {
                if f < 0.0 {
                    wv.iter_mut().for_each(|v| *v = -*v);
                }
            }
        }
    }
    for wv in wins.iter_mut() {
        wv.truncate(n);
    }
    wins
}

static DPSS_CACHE: once_cell::sync::Lazy<Mutex<HashMap<(usize, u64), std::sync::Arc<Vec<Vec<f64>>>>>> =
    once_cell::sync::Lazy::new(|| Mutex::new(HashMap::new()));

/// `_compute_mt_params(n_times, sfreq, bandwidth=2, low_bias=False)` window functions (cached).
pub fn mt_windows(n_times: usize, sfreq: f64) -> std::sync::Arc<Vec<Vec<f64>>> {
    let key = (n_times, sfreq.to_bits());
    if let Some(v) = DPSS_CACHE.lock().unwrap().get(&key) {
        return v.clone();
    }
    let half_nbw = 2.0 * n_times as f64 / (2.0 * sfreq);
    let kmax = (2.0 * half_nbw) as usize;
    let w = std::sync::Arc::new(dpss(n_times, half_nbw, kmax));
    DPSS_CACHE.lock().unwrap().insert(key, w.clone());
    w
}

/// `_mt_spectrum_remove(x, sfreq, line_freqs, notch_widths, window_fun, ...)` (explicit freqs).
fn mt_spectrum_remove(x: &[f64], sfreq: f64, line_freqs: &[f64], notch_widths: &[f64]) -> Vec<f64> {
    let n = x.len();
    let win = mt_windows(n, sfreq);
    let n_tapers = win.len();
    let odd: Vec<usize> = (0..n_tapers).step_by(2).collect();
    let h0: Vec<f64> = odd.iter().map(|&k| np_sum(&win[k])).collect();
    let h0_sq: f64 = h0.iter().map(|v| v * v).sum();
    let m = np_sum(x) / n as f64;
    let xd: Vec<f64> = x.iter().map(|v| v - m).collect();
    let nf = n / 2 + 1;
    let val = 1.0 / (n as f64 * (1.0 / sfreq));
    let freqs: Vec<f64> = (0..nf).map(|i| i as f64 * val).collect();
    // indices to remove
    let mut idx: Vec<usize> = vec![];
    for &lf in line_freqs {
        let mut best = 0;
        for i in 0..nf {
            if (freqs[i] - lf).abs() < (freqs[best] - lf).abs() {
                best = i;
            }
        }
        idx.push(best);
    }
    for i in 0..nf {
        if line_freqs.iter().zip(notch_widths).any(|(&lf, &nw)| freqs[i] > lf - nw / 2.0 && freqs[i] < lf + nw / 2.0) {
            idx.push(i);
        }
    }
    idx.sort();
    idx.dedup();
    if idx.is_empty() {
        return x.to_vec();
    }
    let inv_sqrt2 = 1.0 / 2.0f64.sqrt();
    // x_p_H0 at the needed frequencies, summing over the odd tapers in order
    let mut acc_re = vec![0.0; idx.len()];
    let mut acc_im = vec![0.0; idx.len()];
    let mut tap = vec![0.0; n];
    for (oi, &k) in odd.iter().enumerate() {
        for t in 0..n {
            tap[t] = xd[t] * win[k][t];
        }
        let xf = rfft(&tap, n);
        for (j, &f) in idx.iter().enumerate() {
            let mut c = xf[f];
            if f == 0 || (n % 2 == 0 && f == nf - 1) {
                c = rustfft::num_complex::Complex64::new(c.re * inv_sqrt2, c.im * inv_sqrt2);
            }
            let (re, im) = (c.re * h0[oi], c.im * h0[oi]);
            if oi == 0 {
                acc_re[j] = re;
                acc_im[j] = im;
            } else {
                acc_re[j] += re;
                acc_im[j] += im;
            }
        }
    }
    let scl = 1.0 / h0_sq;
    let amps: Vec<(f64, f64, f64)> = idx
        .iter()
        .enumerate()
        .map(|(j, &f)| {
            let (cr, ci) = (2.0 * (acc_re[j] * scl), 2.0 * (acc_im[j] * scl));
            (cr.hypot(ci), ci.atan2(cr), freqs[f])
        })
        .collect();
    let two_pi = 2.0 * std::f64::consts::PI;
    (0..n)
        .map(|t| {
            let rads = two_pi * (t as f64 / sfreq);
            let mut fit = 0.0;
            for (j, &(a, ph, f)) in amps.iter().enumerate() {
                let v = a * (f * rads + ph).cos();
                if j == 0 {
                    fit = v;
                } else {
                    fit += v;
                }
            }
            x[t] - fit
        })
        .collect()
}

/// `_mt_spectrum_remove_win` (COLA with periodic Hann, n_overlap=(n+1)//2) for one channel.
pub fn spectrum_fit_1d(x: &[f64], sfreq: f64, line_freqs: &[f64]) -> Vec<f64> {
    let notch_widths: Vec<f64> = line_freqs.iter().map(|f| f / 200.0).collect();
    let n_total = x.len();
    let n_samples = ((10.0 * sfreq).ceil() as usize).max(1).min(n_total);
    let n_overlap = (n_samples + 1) / 2;
    let step = n_samples - n_overlap;
    let mut window = get_window("hann", n_samples, (n_samples - 1) % 2 == 1);
    // _check_cola
    let nb = n_samples / step;
    let mut binsums = vec![0.0; step];
    for ii in 0..nb {
        for j in 0..step {
            if ii == 0 {
                binsums[j] = window[j];
            } else {
                binsums[j] += window[ii * step + j];
            }
        }
    }
    if n_samples % step != 0 {
        let r = n_samples % step;
        for j in 0..r {
            binsums[j] += window[n_samples - r + j];
        }
    }
    let cst = crate::dsp::numeric::np_median(&binsums);
    for v in window.iter_mut() {
        *v /= cst;
    }
    let mut starts = vec![];
    let mut s = 0;
    while s + n_samples <= n_total {
        starts.push(s);
        s += step;
    }
    let mut stops: Vec<usize> = starts.iter().map(|s| s + n_samples).collect();
    *stops.last_mut().unwrap() = n_total;
    let nchunks = starts.len();
    let outs: Vec<(usize, Vec<f64>)> = (0..nchunks)
        .into_par_iter()
        .map(|ci| {
            let (st, sp) = (starts[ci], stops[ci]);
            let this_len = sp - st;
            let mut w = window.clone();
            if ci == nchunks - 1 {
                w.resize(this_len, 0.0);
                let mut shift = step;
                while shift < this_len {
                    let n_use = this_len - shift;
                    for k in 0..n_use {
                        w[shift + k] += window[k];
                    }
                    shift += step;
                }
            }
            if ci == 0 {
                let mut n_use = n_samples as isize - step as isize;
                while n_use > 0 {
                    let nu = n_use as usize;
                    for k in 0..nu {
                        w[k] += window[n_samples - nu + k];
                    }
                    n_use -= step as isize;
                }
            }
            let out = mt_spectrum_remove(&x[st..sp], sfreq, line_freqs, &notch_widths);
            (st, out.iter().zip(&w).map(|(a, b)| a * b).collect())
        })
        .collect();
    let mut y = vec![0.0; n_total];
    for (st, o) in outs {
        for (k, v) in o.iter().enumerate() {
            y[st + k] += v;
        }
    }
    y
}
