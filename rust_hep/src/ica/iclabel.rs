//! ICLabel feature extraction of mne_icalabel 0.10.0 (`get_iclabel_features` for a Raw):
//! topographic maps (`_eeg_topoplot` / `_topoplotFast` / `_gdatav4` biharmonic spline on
//! EEGLAB-style polar electrode coordinates), the PSD feature (`_eeg_rpsd`, 1 s Hamming
//! windows with 50 % overlap, median across windows, dB, line-noise notch fix, max-normalised)
//! and the autocorrelation feature (`_eeg_autocorr_welch`, 3 s windows, FFT power average,
//! resample_poly to 100 lags). Feature arrays are float32 as in Python (`* 0.99` in float32).
//!
//! The network itself is in `iclabel_net.rs`.

use super::fit::{apply_matrix, IcaFit};
use crate::clean::linalg::{lstsq, pinv};
use crate::dsp::fft::{irfft, rfft};
use crate::dsp::numeric::{linspace, np_sum};
use anyhow::{bail, Result};
use rayon::prelude::*;

pub type Mat = Vec<Vec<f64>>;

/// ICLabel classes in network output order (`ICLABEL_NUMERICAL_TO_STRING`).
pub const ICLABEL_CLASSES: [&str; 7] =
    ["brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise", "other"];

/// Features for n components: topo n x 32 x 32 (row i, col j as `topo[i, j, 0, it]`),
/// psd n x 100, autocorr n x 100 (all already multiplied by 0.99 in float32).
#[derive(Clone, Debug)]
pub struct IcLabelFeatures {
    pub topo: Vec<Vec<f32>>,
    pub psd: Vec<Vec<f32>>,
    pub autocorr: Vec<Vec<f32>>,
}

/// `_retrieve_eeglab_icawinv(ica)` -> (icawinv n_ch x k, weights k x n_ch).
pub fn eeglab_icawinv(ica: &IcaFit) -> (Mat, Mat) {
    let k = ica.n_components;
    let s: Vec<f64> = ica.pca_explained_variance[..k].iter().map(|v| v.sqrt()).collect();
    let n_ch = ica.pca_components.len();
    // u = unmixing / s ; weights = (u * s) @ V[:k]
    let us: Mat = ica.unmixing.iter().map(|r| r.iter().zip(&s).map(|(w, sv)| (w / sv) * sv).collect()).collect();
    let mut weights = vec![vec![0.0; n_ch]; k];
    for i in 0..k {
        for l in 0..k {
            let a = us[i][l];
            for j in 0..n_ch {
                weights[i][j] += a * ica.pca_components[l][j];
            }
        }
    }
    (pinv(&weights), weights)
}

/// `_mne_to_eeglab_locs`: (rd, th in degrees) from head-frame positions.
pub fn eeglab_locs(pos: &[[f64; 3]]) -> Result<(Vec<f64>, Vec<f64>)> {
    if pos.iter().any(|p| p.iter().all(|v| v.is_nan())) {
        bail!("Channel position is missing. Please check the montage set, the channel names, and ensure that every channel has a position.");
    }
    let mut rd = vec![];
    let mut th = vec![];
    for p in pos {
        let (x, y, z) = (p[1], -p[0], p[2]);
        let azimuth = y.atan2(x);
        let elevation = z.atan2((x * x + y * y).sqrt());
        let angle = -azimuth;
        let radius = (std::f64::consts::FRAC_PI_2 - elevation) / std::f64::consts::PI;
        rd.push(radius);
        th.push(angle * (180.0 / std::f64::consts::PI));
    }
    Ok((rd, th))
}

fn spacing(v: f64) -> f64 {
    let a = v.abs();
    f64::from_bits(a.to_bits() + 1) - a
}

/// `_mergepoints2D` + `_mergesimpts(..., 'average')`: points sorted by y, near-duplicates averaged.
fn merge_points(x: &[f64], y: &[f64], v: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.len();
    let rng = |a: &[f64]| a.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - a.iter().cloned().fold(f64::INFINITY, f64::min);
    let epsx = spacing(0.5 * rng(x)).powf(1.0 / 3.0);
    let epsy = spacing(0.5 * rng(y)).powf(1.0 / 3.0);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| y[a].partial_cmp(&y[b]).unwrap());
    let d: Vec<[f64; 3]> = order.iter().map(|&i| [y[i], x[i], v[i]]).collect();
    let mut ready = vec![false; n];
    let (mut xo, mut yo, mut vo) = (vec![], vec![], vec![]);
    for p in 0..n {
        if ready[p] {
            continue;
        }
        let sim: Vec<usize> = (0..n)
            .filter(|&q| !ready[q] && (d[q][0] - d[p][0]).abs() < epsy && (d[q][1] - d[p][1]).abs() < epsx)
            .collect();
        let mut m = [0.0; 3];
        for &q in &sim {
            ready[q] = true;
            for c in 0..3 {
                m[c] += d[q][c];
            }
        }
        let cnt = sim.len() as f64;
        yo.push(m[0] / cnt);
        xo.push(m[1] / cnt);
        vo.push(m[2] / cnt);
    }
    (xo, yo, vo)
}

fn green(d: f64) -> f64 {
    d * d * (d.ln() - 1.0)
}

/// `_gdatav4(x, y, v, XQ, YQ)` on the meshgrid of `xi` (columns) and `yi` (rows): vq[i][j]
/// is the value at (xi[j], yi[i]).
fn gdatav4(x: &[f64], y: &[f64], v: &[f64], xi: &[f64], yi: &[f64]) -> Mat {
    let (x, y, v) = merge_points(x, y, v);
    let n = x.len();
    let mut g = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                g[i][j] = green((x[i] - x[j]).hypot(y[i] - y[j]));
            }
        }
    }
    let w = lstsq(&g, &v, f64::EPSILON);
    let mut vq = vec![vec![0.0; xi.len()]; yi.len()];
    for i in 0..yi.len() {
        for j in 0..xi.len() {
            let mut acc = 0.0;
            for q in 0..n {
                let d = (xi[j] - x[q]).hypot(yi[i] - y[q]);
                let gq = if d.abs() <= 1e-8 { 0.0 } else { green(d) };
                acc += gq * w[q];
            }
            vq[i][j] = acc;
        }
    }
    vq
}

/// `_topoplotFast(values, rd, th)`; `rd` is squeezed in place like the Python array.
fn topoplot_fast(values: &[f64], rd: &mut [f64], th: &[f64]) -> Mat {
    const GRID: usize = 32;
    let rmax = 0.5;
    let mut x: Vec<f64> = th.iter().zip(rd.iter()).map(|(t, r)| r * t.cos()).collect();
    let mut y: Vec<f64> = th.iter().zip(rd.iter()).map(|(t, r)| r * t.sin()).collect();
    let maxrd = rd.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let plotrad = (1.0f64).min(maxrd * 1.02).max(0.5);
    let squeezefac = rmax / plotrad;
    for v in rd.iter_mut() {
        *v *= squeezefac;
    }
    for v in x.iter_mut() {
        *v *= squeezefac;
    }
    for v in y.iter_mut() {
        *v *= squeezefac;
    }
    let mn = |a: &[f64]| a.iter().cloned().fold(f64::INFINITY, f64::min);
    let mx = |a: &[f64]| a.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let xmin = (-rmax as f64).min(mn(&x));
    let xmax = rmax.max(mx(&x));
    let ymin = (-rmax as f64).min(mn(&y));
    let ymax = rmax.max(mx(&y));
    let xi = linspace(xmin, xmax, GRID);
    let yi = linspace(ymin, ymax, GRID);
    let vq = gdatav4(&x, &y, values, &xi, &yi);
    // Zi = vq.T ; mask from the (untransposed) grid
    let mut zi = vec![vec![0.0; GRID]; GRID];
    for i in 0..GRID {
        for j in 0..GRID {
            let inside = (xi[j].powi(2) + yi[i].powi(2)).sqrt() <= rmax;
            zi[i][j] = if inside { vq[j][i] } else { f64::NAN };
        }
    }
    zi
}

/// `np.hamming(m)`
fn np_hamming(m: usize) -> Vec<f64> {
    if m == 1 {
        return vec![1.0];
    }
    (0..m)
        .map(|i| {
            let n = 1.0 - m as f64 + 2.0 * i as f64;
            0.54 + 0.46 * (std::f64::consts::PI * n / (m as f64 - 1.0)).cos()
        })
        .collect()
}

/// Segment starts `np.ceil(np.arange(0, cutoff - n_points + n_points / 2, n_points / 2))`.
fn segment_starts(n_times: usize, n_points: usize) -> Vec<usize> {
    let cutoff = (n_times / n_points * n_points) as f64;
    let step = n_points as f64 / 2.0;
    let stop = cutoff - n_points as f64 + step;
    let cnt = ((stop - 0.0) / step).ceil();
    if !(cnt > 0.0) {
        return vec![];
    }
    (0..cnt as usize).map(|i| (i as f64 * step).ceil() as usize).collect()
}

/// numpy `log10` of a (real, imag~0) complex value: glibc `clog` real part * LOG10E.
fn np_complex_log10_real(re: f64) -> f64 {
    let ax = re.abs();
    let ln = if ax == 1.0 {
        0.0
    } else if (ax > 1.0 && ax < 2.0) || (ax < 1.0 && ax >= 0.5) {
        ((ax - 1.0) * (ax + 1.0)).ln_1p() / 2.0
    } else {
        ax.ln()
    };
    ln * std::f64::consts::LOG10_E
}

/// `_eeg_rpsd` (constants, psdmed, format) -> n x 100 float64 (before float32 cast).
fn eeg_rpsd(icaact: &Mat, sfreq: f64) -> Mat {
    let n_times = icaact[0].len();
    let nyquist = (sfreq / 2.0).floor() as usize;
    let nfreqs = if nyquist < 100 { nyquist } else { 100 };
    let n_points = n_times.min(sfreq as usize);
    let window = np_hamming(n_points);
    let wsq: Vec<f64> = window.iter().map(|w| w * w).collect();
    let denominator = sfreq * np_sum(&wsq);
    let starts = segment_starts(n_times, n_points);
    let mut psd: Mat = icaact
        .par_iter()
        .map(|act| {
            // per frequency, the power of every segment
            let mut per_f: Vec<Vec<f64>> = vec![Vec::with_capacity(starts.len()); nfreqs];
            for &s in &starts {
                let seg: Vec<f64> = (0..n_points).map(|q| act[s + q] * window[q]).collect();
                let spec = rfft(&seg, n_points);
                for f in 0..nfreqs {
                    let mut p = crate::yasa::npcomplex::abs2(spec[f + 1]) * 2.0 / denominator;
                    if nfreqs == nyquist && f == nfreqs - 1 {
                        p /= 2.0;
                    }
                    per_f[f].push(p);
                }
            }
            per_f
                .into_iter()
                .map(|mut v| {
                    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let m = v.len();
                    let med = if m % 2 == 1 { v[m / 2] } else { (v[m / 2 - 1] + v[m / 2]) / 2.0 };
                    20.0 * np_complex_log10_real(med)
                })
                .collect()
        })
        .collect();
    // _eeg_rpsd_format
    for row in psd.iter_mut() {
        let last = *row.last().unwrap();
        while row.len() < 100 {
            row.push(last);
        }
        for ln in [50usize, 60] {
            let li = ln - 1;
            let (a, b) = (li - 1, li + 1);
            if 5.0 < row[a] - row[li] && 5.0 < row[b] - row[li] {
                row[li] = (row[a] + row[b]) / 2.0;
            }
        }
        let m = row.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        for v in row.iter_mut() {
            *v /= m;
        }
    }
    psd
}

/// `scipy.special.i0` by its power series (|x| <= ~10 here).
fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1.0;
    while term > sum * 1e-18 {
        term *= q / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// `scipy.signal.firwin(numtaps, cutoff, window=('kaiser', beta))` (low-pass, scale=True, fs=2).
fn firwin_kaiser(numtaps: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let alpha = 0.5 * (numtaps as f64 - 1.0);
    let sinc = |v: f64| {
        let y = std::f64::consts::PI * if v == 0.0 { 1.0e-20 } else { v };
        y.sin() / y
    };
    let i0b = bessel_i0(beta);
    let mut h: Vec<f64> = (0..numtaps)
        .map(|i| {
            let m = i as f64 - alpha;
            let mut v = cutoff * sinc(cutoff * m);
            v -= 0.0 * sinc(0.0 * m);
            let r = (i as f64 - alpha) / alpha;
            let w = bessel_i0(beta * (1.0 - r.powf(2.0)).sqrt()) / i0b;
            v * w
        })
        .collect();
    let s = np_sum(&h);
    for v in h.iter_mut() {
        *v /= s;
    }
    h
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// `scipy.signal.resample_poly(x, up, down)` (window=('kaiser', 5.0), padtype='constant').
pub fn resample_poly(x: &[f64], up: usize, down: usize) -> Vec<f64> {
    let g = gcd(up, down);
    let (up, down) = (up / g, down / g);
    if up == 1 && down == 1 {
        return x.to_vec();
    }
    let n_in = x.len();
    let n_out = n_in * up / down + usize::from((n_in * up) % down != 0);
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let mut h = firwin_kaiser(2 * half_len + 1, 1.0 / max_rate as f64, 5.0);
    for v in h.iter_mut() {
        *v *= up as f64;
    }
    let n_pre_pad = down - half_len % down;
    let mut n_post_pad = 0;
    let n_pre_remove = (half_len + n_pre_pad) / down;
    let out_len = |len_h: usize| ((n_in - 1) * up + len_h - 1) / down + 1;
    while out_len(h.len() + n_pre_pad + n_post_pad) < n_out + n_pre_remove {
        n_post_pad += 1;
    }
    let mut hp = vec![0.0; n_pre_pad];
    hp.extend_from_slice(&h);
    hp.extend(std::iter::repeat(0.0).take(n_post_pad));
    // upfirdn: y[i] = sum_j hp[j] * u[i*down - j], u[m] = x[m/up] when m % up == 0
    let u_len = (n_in - 1) * up + 1;
    (n_pre_remove..n_pre_remove + n_out)
        .map(|i| {
            let t = i * down;
            let mut acc = 0.0;
            // j such that t - j = m*up, 0 <= m*up < u_len
            let j0 = t % up;
            let mut j = j0;
            while j < hp.len() {
                if t >= j {
                    let mpos = t - j;
                    if mpos < u_len {
                        acc += hp[j] * x[mpos / up];
                    }
                } else {
                    break;
                }
                j += up;
            }
            acc
        })
        .collect()
}

/// `_eeg_autocorr_welch(raw, ica, icaact)` -> n x 100 float64 (before float32 cast).
fn eeg_autocorr_welch(icaact: &Mat, sfreq: f64) -> Mat {
    let n_times = icaact[0].len();
    let n_points = n_times.min((sfreq * 3.0) as usize);
    let nfft = (2 * n_points - 1).next_power_of_two();
    let starts = segment_starts(n_times, n_points);
    let fs_i = sfreq as usize;
    icaact
        .par_iter()
        .map(|act| {
            let nb = nfft / 2 + 1;
            let mut pw: Vec<Vec<f64>> = vec![Vec::with_capacity(starts.len()); nb];
            for &s in &starts {
                let spec = rfft(&act[s..s + n_points], nfft);
                for f in 0..nb {
                    let a = spec[f].re.hypot(spec[f].im);
                    pw[f].push(a * a);
                }
            }
            let nseg = starts.len() as f64;
            let mean: Vec<rustfft::num_complex::Complex64> =
                pw.iter().map(|v| rustfft::num_complex::Complex64::new(np_sum(v) / nseg, 0.0)).collect();
            let ac_full = irfft(&mean, nfft);
            let mut ac: Vec<f64> = ac_full[..fs_i + 1].to_vec();
            let mut arr1: Vec<f64> = (0..fs_i).map(|q| (n_points - q) as f64).collect();
            arr1.push((n_points as f64 - fs_i as f64).max(1.0));
            let ac0 = ac[0];
            for (q, v) in ac.iter_mut().enumerate() {
                let den = ac0 * arr1[q] / n_points as f64;
                *v /= den;
            }
            let mut down = fs_i;
            if 101.0 < ac.len() as f64 * 100.0 / down as f64 {
                down += 1;
            }
            let r = resample_poly(&ac, 100, down);
            r[1..].to_vec()
        })
        .collect()
}

/// `get_iclabel_features(raw_filt, ica)`; `data` are the ICA channels of the fitting raw
/// (volts), `pos` their head-frame positions.
pub fn iclabel_features(ica: &IcaFit, data: &[&[f64]], pos: &[[f64; 3]], sfreq: f64) -> Result<IcLabelFeatures> {
    let (icawinv, weights) = eeglab_icawinv(ica);
    let scaled: Vec<Vec<f64>> = data.iter().map(|r| r.iter().map(|v| v * 1e6).collect()).collect();
    let sr: Vec<&[f64]> = scaled.iter().map(|r| r.as_slice()).collect();
    let icaact = apply_matrix(&weights, &sr);
    drop(scaled);
    let k = ica.n_components;
    // topo
    let (mut rd, th_deg) = eeglab_locs(pos)?;
    let th: Vec<f64> = th_deg.iter().map(|t| std::f64::consts::PI / 180.0 * t).collect();
    let mut topo = Vec::with_capacity(k);
    for it in 0..k {
        let vals: Vec<f64> = icawinv.iter().map(|r| r[it]).collect();
        let zi = topoplot_fast(&vals, &mut rd, &th);
        let flat: Vec<f64> = zi.iter().flatten().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
        let m = flat.iter().fold(0.0f64, |a, v| if v.abs() > a { v.abs() } else { a });
        topo.push(flat.iter().map(|v| ((v / m) as f32) * 0.99f32).collect());
    }
    let psd = eeg_rpsd(&icaact, sfreq);
    let n_times = data[0].len();
    if !(5.0 < n_times as f64 / sfreq) {
        bail!("short recordings (<= 5 s) use _eeg_autocorr, which is not ported");
    }
    let ac = eeg_autocorr_welch(&icaact, sfreq);
    let to32 = |m: Mat| -> Vec<Vec<f32>> { m.into_iter().map(|r| r.into_iter().map(|v| (v as f32) * 0.99f32).collect()).collect() };
    Ok(IcLabelFeatures { topo, psd: to32(psd), autocorr: to32(ac) })
}
