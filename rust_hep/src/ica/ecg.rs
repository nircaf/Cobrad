//! `ICA.find_bads_ecg(raw, ch_name, method='correlation')` (mne 1.13.2) with its defaults
//! threshold='auto' (-> 3.0 for measure='zscore'), l_freq=8, h_freq=16:
//! `_find_bads_ch` -> `score_sources(target=ecg, score_func='pearsonr', l_freq=8, h_freq=16)`
//! (`_band_pass_filter`: FIR, phase='zero-double', filter_length='10s', fir_window='hann',
//! l/h_trans_bandwidth=0.5, fir_design='firwin2') -> `_find_outliers(scores, 3.0)`
//! (iterated |z|-score, max_iter=2) -> indices sorted by |score| descending.

use crate::dsp::fft::{irfft, rfft};
use crate::dsp::mne_filter::{next_fast_len, smart_pad};
use crate::dsp::numeric::{interp, linspace, np_sum};
use crate::dsp::windows::get_window;
use anyhow::{bail, Result};
use rayon::prelude::*;
use rustfft::num_complex::Complex64;

/// `scipy.signal.firwin2(numtaps, freq, gain, window)` with fs=2 (freq normalised to Nyquist=1),
/// antisymmetric=False, nfreqs=None.
pub fn firwin2(numtaps: usize, freq: &[f64], gain: &[f64], window: &str) -> Result<Vec<f64>> {
    let nyq = 1.0;
    if freq.len() != gain.len() {
        bail!("freq and gain must be of same length.");
    }
    if freq[0] != 0.0 || *freq.last().unwrap() != nyq {
        bail!("freq must start with 0 and end with fs/2.");
    }
    let ftype2 = numtaps % 2 == 0;
    if ftype2 && *gain.last().unwrap() != 0.0 {
        bail!("A Type II filter must have zero gain at the Nyquist frequency.");
    }
    let nfreqs = 1 + 2usize.pow(((numtaps as f64).ln() / 2f64.ln()).ceil() as u32);
    let mut freq = freq.to_vec();
    if freq.windows(2).any(|w| w[0] == w[1]) {
        let eps = f64::EPSILON * nyq;
        for k in 0..freq.len() - 1 {
            if freq[k] == freq[k + 1] {
                freq[k] -= eps;
                freq[k + 1] += eps;
            }
        }
    }
    let x = linspace(0.0, nyq, nfreqs);
    let fx = interp(&x, &freq, gain);
    // shift = exp(-(numtaps - 1) / 2. * 1j * pi * x / nyq): purely imaginary exponent
    let c = -((numtaps as f64 - 1.0) / 2.0) * std::f64::consts::PI;
    let fx2: Vec<Complex64> = x
        .iter()
        .zip(&fx)
        .map(|(&xv, &f)| {
            let theta = c * xv / nyq;
            let (s, co) = theta.sin_cos();
            Complex64::new(f * co, f * s)
        })
        .collect();
    let out_full = irfft(&fx2, 2 * (nfreqs - 1));
    let wind = get_window(window, numtaps, false);
    Ok((0..numtaps).map(|i| out_full[i] * wind[i]).collect())
}

/// `create_filter(x, sfreq, l_freq, h_freq, filter_length='10s', l_trans_bandwidth=0.5,
/// h_trans_bandwidth=0.5, fir_window='hann', fir_design='firwin2', phase='zero-double')`.
pub fn ecg_band_filter(sfreq: f64, l_freq: f64, h_freq: f64, n_times: usize) -> Result<Vec<f64>> {
    let nyq = sfreq / 2.0;
    if h_freq >= nyq {
        bail!("lowpass frequency {h_freq} must be less than Nyquist ({nyq})");
    }
    let (ltb, htb) = (0.5, 0.5);
    let f_s1 = l_freq - ltb;
    let f_s2 = h_freq + htb;
    if f_s1 < 0.0 {
        bail!("Filter specification invalid: Lower stop frequency negative");
    }
    if f_s2 > nyq {
        bail!("Effective band-stop frequency ({f_s2}) is too high");
    }
    // '10s' -> ceil(10 * sfreq) samples; firwin2 + zero-double: no odd forcing; next power of 2
    let mut n = ((10.0 * sfreq).ceil() as usize).max(1);
    n = 2usize.pow((n as f64).log2().ceil() as u32);
    let _ = n_times; // filter_length > len_x only warns in MNE
    let mut f = vec![f_s1, l_freq, h_freq, f_s2];
    let mut g = vec![0.0, 1.0, 1.0, 0.0];
    if f_s2 != nyq {
        f.push(nyq);
        g.push(0.0);
    }
    if f_s1 != 0.0 {
        f.insert(0, 0.0);
        g.insert(0, 0.0);
    }
    let fnorm: Vec<f64> = f.iter().map(|v| v / nyq).collect();
    // _check_zero_phase_length(N, 'zero-double', gain[-1]): even N kept when gain_nyq == 0
    if n % 2 == 0 && *g.last().unwrap() == 1.0 {
        n += 1;
    }
    firwin2(n, &fnorm, &g, "hann")
}

fn choose_nfft(n_h: usize, n_x: usize) -> usize {
    let min_fft = 2 * n_h - 1;
    if n_x >= min_fft {
        let lo = (min_fft as f64).log2().ceil() as u32;
        let hi = (n_x as f64).log2().ceil() as u32;
        let mut best = 0;
        let mut best_cost = f64::INFINITY;
        for e in lo..=hi {
            let nn = 2usize.pow(e);
            let nf = nn as f64;
            let mut cost = (n_x as f64 / ((nn - n_h + 1) as f64)).ceil() * nf * (nf.log2() + 1.0);
            cost += 4e-5 * nf * n_x as f64;
            if cost < best_cost {
                best_cost = cost;
                best = nn;
            }
        }
        best
    } else {
        next_fast_len(min_fft)
    }
}

/// `_overlap_add_filter(x, h, phase='zero-double', pad='reflect_limited')` on rows.
pub fn filter_zero_double(rows: &[&[f64]], h: &[f64]) -> Vec<Vec<f64>> {
    let n_times = rows[0].len();
    let n_edge = h.len().min(n_times).saturating_sub(1);
    let n_x = n_times + 2 * n_edge;
    // h = np.convolve(h, h[::-1])
    let nh = h.len();
    let mut h2 = vec![0.0; 2 * nh - 1];
    for (i, &a) in h.iter().enumerate() {
        for (j, &b) in h.iter().rev().enumerate() {
            h2[i + j] += a * b;
        }
    }
    let n_h = h2.len();
    let n_fft = choose_nfft(n_h, n_x);
    let h_fft = rfft(&h2, n_fft);
    rows.par_iter()
        .map(|x| {
            let x_ext = smart_pad(x, n_edge, n_edge);
            let n_x = x_ext.len();
            let mut out = vec![0.0; n_x];
            let n_seg = n_fft - n_h + 1;
            let n_segments = (n_x + n_seg - 1) / n_seg;
            let shift = (n_h - 1) / 2 + n_edge;
            for seg_idx in 0..n_segments {
                let start = seg_idx * n_seg;
                let stop = ((seg_idx + 1) * n_seg).min(n_x);
                let mut xf = rfft(&x_ext[start..stop], n_fft);
                crate::yasa::npcomplex::mul_assign(&mut xf, &h_fft);
                let prod = irfft(&xf, n_fft);
                let start_filt = (start as isize - shift as isize).max(0) as usize;
                let stop_filt = ((start as isize - shift as isize + n_fft as isize).min(n_x as isize)).max(0) as usize;
                let start_prod = (shift as isize - start as isize).max(0) as usize;
                for q in 0..stop_filt.saturating_sub(start_filt) {
                    out[start_filt + q] += prod[start_prod + q];
                }
            }
            out.truncate(n_x - 2 * n_edge);
            out
        })
        .collect()
}

/// `scipy.stats.pearsonr(x, y).statistic` (scipy 1.15 formulation).
pub fn pearsonr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let xmean = np_sum(x) / n;
    let ymean = np_sum(y) / n;
    let xm: Vec<f64> = x.iter().map(|v| v - xmean).collect();
    let ym: Vec<f64> = y.iter().map(|v| v - ymean).collect();
    let xmax = xm.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let ymax = ym.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let norm = |v: &[f64], m: f64| {
        let s: Vec<f64> = v.iter().map(|a| (a / m) * (a / m)).collect();
        m * np_sum(&s).sqrt()
    };
    let normxm = norm(&xm, xmax);
    let normym = norm(&ym, ymax);
    let prod: Vec<f64> = xm.iter().zip(&ym).map(|(a, b)| a / normxm * b / normym).collect();
    np_sum(&prod).clamp(-1.0, 1.0)
}

/// `mne.preprocessing.bads._find_outliers(X, threshold, max_iter=2, tail=0)`.
pub fn find_outliers(x: &[f64], threshold: f64, max_iter: usize) -> Vec<usize> {
    let mut mask = vec![false; x.len()];
    for _ in 0..max_iter {
        let idx: Vec<usize> = (0..x.len()).filter(|&i| !mask[i]).collect();
        let vals: Vec<f64> = idx.iter().map(|&i| x[i]).collect();
        let n = vals.len() as f64;
        let mean = np_sum(&vals) / n;
        let sq: Vec<f64> = vals.iter().map(|v| (v - mean) * (v - mean)).collect();
        let sd = (np_sum(&sq) / n).sqrt();
        let mut any = false;
        for (&i, &v) in idx.iter().zip(&vals) {
            if ((v - mean) / sd).abs() > threshold {
                mask[i] = true;
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    (0..x.len()).filter(|&i| mask[i]).collect()
}

/// Result of `find_bads_ecg(method='correlation')`.
#[derive(Clone, Debug)]
pub struct EcgScores {
    /// `ica.labels_['ecg']`: outlier components sorted by |score| descending.
    pub inds: Vec<usize>,
    pub scores: Vec<f64>,
}

/// Scores of `sources` (k x T, from `ica._transform_raw(raw)`) against the ECG channel.
pub fn find_bads_ecg(sources: &[Vec<f64>], ecg: &[f64], sfreq: f64) -> Result<EcgScores> {
    let h = ecg_band_filter(sfreq, 8.0, 16.0, ecg.len())?;
    let mut rows: Vec<&[f64]> = sources.iter().map(|r| r.as_slice()).collect();
    rows.push(ecg);
    let filt = filter_zero_double(&rows, &h);
    let (target, srcs) = filt.split_last().unwrap();
    let scores: Vec<f64> = srcs.par_iter().map(|s| pearsonr(s, target)).collect();
    let mut idx = find_outliers(&scores, 3.0, 2);
    // idx_[np.abs(scores_).argsort()[::-1]] (unique, order kept)
    idx.sort_by(|&a, &b| scores[a].abs().partial_cmp(&scores[b].abs()).unwrap().then(a.cmp(&b)));
    idx.reverse();
    Ok(EcgScores { inds: idx, scores })
}
