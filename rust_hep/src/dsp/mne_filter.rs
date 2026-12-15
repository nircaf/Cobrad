//! Port of MNE's FIR filtering path (`mne.filter.filter_data` / `notch_filter`, method='fir',
//! phase='zero', fir_window='hamming', fir_design='firwin', filter_length='auto',
//! pad='reflect_limited') including `_triage_filter_params`, `_firwin_design` and
//! `_overlap_add_filter`.

use super::fft::{irfft, rfft};
use super::numeric::np_sum;
use super::windows::get_window;
use anyhow::{bail, Result};
use rayon::prelude::*;
use rustfft::num_complex::Complex64;

const HAMMING_LENGTH_FACTOR: f64 = 3.3;

fn np_sinc(x: f64) -> f64 {
    let y = std::f64::consts::PI * if x == 0.0 { 1.0e-20 } else { x };
    y.sin() / y
}

/// `scipy.signal.firwin(numtaps, cutoff, window='hamming', pass_zero=True, fs=2)`
/// where `cutoff` is already normalised to Nyquist=1.
pub fn firwin_lowpass(numtaps: usize, cutoff: f64, window: &str) -> Vec<f64> {
    let alpha = 0.5 * (numtaps as f64 - 1.0);
    let m: Vec<f64> = (0..numtaps).map(|i| i as f64 - alpha).collect();
    let mut h: Vec<f64> = vec![0.0; numtaps];
    // bands = [(0, cutoff)]: h += right*sinc(right*m); h -= left*sinc(left*m)
    for i in 0..numtaps {
        h[i] += cutoff * np_sinc(cutoff * m[i]);
        h[i] -= 0.0 * np_sinc(0.0 * m[i]);
    }
    let win = get_window(window, numtaps, false);
    for i in 0..numtaps {
        h[i] *= win[i];
    }
    // scale at DC: c = cos(0) = 1
    let hc: Vec<f64> = h.iter().map(|&v| v * (std::f64::consts::PI * 0.0).cos()).collect();
    let s = np_sum(&hc);
    for v in h.iter_mut() {
        *v /= s;
    }
    h
}

/// `mne.filter._firwin_design` (freq normalised to Nyquist, gain in {0,1}).
fn firwin_design(n: usize, freq: &[f64], gain: &[f64], sfreq: f64) -> Result<Vec<f64>> {
    assert!(freq[0] == 0.0 && n % 2 == 1);
    let mut h = vec![0.0; n];
    let mut prev_freq = *freq.last().unwrap();
    let mut prev_gain = *gain.last().unwrap();
    if prev_gain == 1.0 {
        h[n / 2] = 1.0;
    }
    for k in (0..freq.len() - 1).rev() {
        let this_freq = freq[k];
        let this_gain = gain[k];
        if this_gain != prev_gain {
            let transition = (prev_freq - this_freq) / 2.0;
            let mut this_n = (HAMMING_LENGTH_FACTOR / transition).round_ties_even() as i64;
            this_n += 1 - this_n.rem_euclid(2);
            let this_n = this_n as usize;
            if this_n > n {
                bail!(
                    "The requested filter length {} is too short for the requested {:.2} Hz transition band, which requires {} samples",
                    n,
                    transition * sfreq,
                    this_n
                );
            }
            let this_h = firwin_lowpass(this_n, (prev_freq + this_freq) / 2.0, "hamming");
            let offset = (n - this_n) / 2;
            for i in 0..this_n {
                if this_gain == 0.0 {
                    h[offset + i] -= this_h[i];
                } else {
                    h[offset + i] += this_h[i];
                }
            }
        }
        prev_gain = this_gain;
        prev_freq = this_freq;
    }
    Ok(h)
}

/// Python-style formatting round trip used by MNE: f"{x}s" then float(...) -> identical value.
fn auto_filter_length(min_tb: f64, sfreq: f64) -> usize {
    let secs = HAMMING_LENGTH_FACTOR * 1.0 / min_tb;
    let mut n = ((secs * sfreq).ceil() as i64).max(1);
    n += (n - 1).rem_euclid(2); // firwin: make odd
    n += (n - 1).rem_euclid(2);
    n as usize
}

fn construct_fir(sfreq: f64, freq: &[f64], gain: &[f64], filter_length: usize) -> Result<Vec<f64>> {
    let nyq = sfreq / 2.0;
    let f: Vec<f64> = freq.iter().map(|&v| v / nyq).collect();
    if f[0] != 0.0 || *f.last().unwrap() != 1.0 {
        bail!("freq must start at 0 and end at Nyquist");
    }
    if filter_length % 2 == 0 {
        bail!("filter_length must be odd if phase=\"zero\"");
    }
    firwin_design(filter_length, &f, gain, sfreq)
}

/// `create_filter(data, sfreq, l_freq, h_freq)` with method='fir' and auto parameters.
pub fn create_filter(sfreq: f64, l_freq: Option<f64>, h_freq: Option<f64>, _n_times: usize) -> Result<Vec<f64>> {
    let nyq = sfreq / 2.0;
    if let Some(h) = h_freq {
        if h >= nyq {
            bail!("lowpass frequency {h} must be less than Nyquist ({nyq})");
        }
    }
    if let Some(l) = l_freq {
        if l <= 0.0 {
            bail!("highpass frequency {l} must be greater than zero");
        }
    }
    let l_tb = l_freq.map(|l| (0.25 * l).max(2.0).min(l));
    let h_tb = h_freq.map(|h| (0.25 * h).max(2.0).min(nyq - h));
    let min_tb = [l_tb, h_tb].iter().flatten().copied().fold(f64::INFINITY, f64::min);
    let (freq, gain): (Vec<f64>, Vec<f64>) = match (l_freq, h_freq) {
        (None, None) => return Ok(vec![1.0]),
        (None, Some(h)) => {
            let f_s = h + h_tb.unwrap();
            if f_s > nyq {
                bail!("Effective band-stop frequency too high");
            }
            let mut f = vec![0.0, h, f_s];
            let mut g = vec![1.0, 1.0, 0.0];
            if f_s != nyq {
                f.push(nyq);
                g.push(0.0);
            }
            (f, g)
        }
        (Some(l), None) => {
            let stop = l - l_tb.unwrap();
            if stop < 0.0 {
                bail!("Lower stop frequency negative");
            }
            let mut f = vec![stop, l, nyq];
            let mut g = vec![0.0, 1.0, 1.0];
            if stop != 0.0 {
                f.insert(0, 0.0);
                g.insert(0, 0.0);
            }
            (f, g)
        }
        (Some(l), Some(h)) => {
            if l < h {
                let f_s1 = l - l_tb.unwrap();
                let f_s2 = h + h_tb.unwrap();
                if f_s1 < 0.0 {
                    bail!("Lower stop frequency negative");
                }
                if f_s2 > nyq {
                    bail!("Effective band-stop frequency too high");
                }
                let mut f = vec![f_s1, l, h, f_s2];
                let mut g = vec![0.0, 1.0, 1.0, 0.0];
                if f_s2 != nyq {
                    f.push(nyq);
                    g.push(0.0);
                }
                if f_s1 != 0.0 {
                    f.insert(0, 0.0);
                    g.insert(0, 0.0);
                }
                (f, g)
            } else {
                bail!("scalar band-stop filtering is not used by the pipeline");
            }
        }
    };
    let n = auto_filter_length(min_tb, sfreq);
    construct_fir(sfreq, &freq, &gain, n)
}

/// Band-stop with array bands (as used by notch_filter): `filter_data(x, Fs, highs, lows, ...,
/// l_trans_bandwidth=tb_2, h_trans_bandwidth=tb_2)`.
/// Here `l_freqs` are the band *upper* edges (`highs`) and `h_freqs` the *lower* edges (`lows`).
fn create_bandstop(
    sfreq: f64,
    l_freqs: &[f64],
    h_freqs: &[f64],
    l_tb: f64,
    h_tb: f64,
    _x: Option<()>,
) -> Result<Vec<f64>> {
    let nyq = sfreq / 2.0;
    // _triage_filter_params(x, sfreq, h_freq(=lows), l_freq(=highs), h_tb, l_tb, reverse=True)
    // inside: "l_freq" := lows, "h_freq" := highs.
    let lows = h_freqs;
    let highs = l_freqs;
    let (ltb, htb) = (h_tb, l_tb);
    for &l in lows {
        if l <= 0.0 {
            bail!("highpass frequency must be greater than zero");
        }
    }
    for &h in highs {
        if h >= nyq {
            bail!("lowpass frequency {h} must be less than Nyquist ({nyq})");
        }
    }
    // l component (lows)
    let mut l_stop: Vec<f64> = lows.iter().map(|&l| l - ltb).collect();
    let mut l_pass: Vec<f64> = lows.to_vec();
    for i in 0..lows.len() {
        l_stop[i] += ltb;
        l_pass[i] += ltb;
        if l_stop[i] < 0.0 {
            bail!("Lower stop frequency negative");
        }
    }
    let mut h_stop: Vec<f64> = highs.iter().map(|&h| h + htb).collect();
    let mut h_pass: Vec<f64> = highs.to_vec();
    for i in 0..highs.len() {
        h_stop[i] -= htb;
        h_pass[i] -= htb;
        if h_stop[i] > nyq {
            bail!("Effective band-stop frequency ({}) is too high", h_stop[i]);
        }
    }
    let min_tb = ltb.min(htb);
    let n = auto_filter_length(min_tb, sfreq);
    // returned (f_s1, f_s2, f_p1, f_p2) = (l_freq, h_freq, l_stop, h_stop)
    let f_s1 = &l_pass;
    let f_s2 = &h_pass;
    let f_p1 = &l_stop;
    let f_p2 = &h_stop;
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    for &v in f_p1.iter() {
        pairs.push((v, 1.0));
    }
    for &v in f_s1.iter() {
        pairs.push((v, 0.0));
    }
    for &v in f_s2.iter() {
        pairs.push((v, 0.0));
    }
    for &v in f_p2.iter() {
        pairs.push((v, 1.0));
    }
    // np.argsort (quicksort, but values distinct in practice) -> stable sort by freq
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    order.sort_by(|&a, &b| pairs[a].0.partial_cmp(&pairs[b].0).unwrap());
    let mut freq: Vec<f64> = order.iter().map(|&i| pairs[i].0).collect();
    let mut gain: Vec<f64> = order.iter().map(|&i| pairs[i].1).collect();
    if freq[0] != 0.0 {
        freq.insert(0, 0.0);
        gain.insert(0, 1.0);
    }
    if *freq.last().unwrap() != nyq {
        freq.push(nyq);
        gain.push(1.0);
    }
    for i in 0..gain.len().saturating_sub(2) {
        if (gain[i + 2] - 2.0 * gain[i + 1] + gain[i]).abs() > 1.0 {
            bail!("Stop bands are not sufficiently separated.");
        }
    }
    construct_fir(sfreq, &freq, &gain, n)
}

/// `notch_filter(x, Fs, freqs)` method='fir' defaults: notch_widths=freqs/200, trans_bandwidth=1.
pub fn create_notch(sfreq: f64, freqs: &[f64], _n_times: usize) -> Result<Vec<f64>> {
    let tb_2 = 1.0 / 2.0;
    let widths: Vec<f64> = freqs.iter().map(|&f| f / 200.0).collect();
    let lows: Vec<f64> = freqs.iter().zip(&widths).map(|(&f, &nw)| f - nw / 2.0 - tb_2).collect();
    let highs: Vec<f64> = freqs.iter().zip(&widths).map(|(&f, &nw)| f + nw / 2.0 + tb_2).collect();
    // filter_data(x, Fs, l_freq=highs, h_freq=lows, l_tb=tb_2, h_tb=tb_2) -> band-stop branch
    create_bandstop(sfreq, &highs, &lows, tb_2, tb_2, None)
}

/// `mne.cuda._smart_pad(x, (n, n), 'reflect_limited')`
pub fn smart_pad(x: &[f64], n_pad_l: usize, n_pad_r: usize) -> Vec<f64> {
    if n_pad_l == 0 && n_pad_r == 0 {
        return x.to_vec();
    }
    let n = x.len();
    let lz = (n_pad_l as isize - n as isize + 1).max(0) as usize;
    let rz = (n_pad_r as isize - n as isize + 1).max(0) as usize;
    let mut out = Vec::with_capacity(n + n_pad_l + n_pad_r);
    out.extend(std::iter::repeat(0.0).take(lz));
    // 2*x[0] - x[n_pad_l:0:-1]
    let x0 = x[0];
    let mut i = n_pad_l.min(n.saturating_sub(1)) as isize;
    while i > 0 {
        out.push(2.0 * x0 - x[i as usize]);
        i -= 1;
    }
    out.extend_from_slice(x);
    // 2*x[-1] - x[-2:-n_pad_r-2:-1]
    let xl = x[n - 1];
    let start = n as isize - 2;
    let stop = n as isize - n_pad_r as isize - 2; // exclusive
    let mut j = start;
    while j > stop && j >= 0 {
        out.push(2.0 * xl - x[j as usize]);
        j -= 1;
    }
    out.extend(std::iter::repeat(0.0).take(rz));
    out
}

/// Choose n_fft like `_overlap_add_filter`.
fn choose_nfft(n_h: usize, n_x: usize) -> usize {
    let min_fft = 2 * n_h - 1;
    let max_fft = n_x;
    if max_fft >= min_fft {
        let lo = (min_fft as f64).log2().ceil() as u32;
        let hi = (max_fft as f64).log2().ceil() as u32;
        let mut best = None;
        let mut best_cost = f64::INFINITY;
        for e in lo..=hi {
            let nn = 2usize.pow(e);
            let nf = nn as f64;
            let mut cost = (n_x as f64 / ((nn - n_h + 1) as f64)).ceil() * nf * (nf.log2() + 1.0);
            cost += 4e-5 * nf * n_x as f64;
            if cost < best_cost {
                best_cost = cost;
                best = Some(nn);
            }
        }
        best.unwrap()
    } else {
        next_fast_len(min_fft)
    }
}

/// 5-smooth number >= target (mne.filter.next_fast_len)
pub fn next_fast_len(target: usize) -> usize {
    if target <= 6 {
        return target;
    }
    let mut n = target;
    loop {
        let mut m = n;
        for p in [2, 3, 5] {
            while m % p == 0 {
                m /= p;
            }
        }
        if m == 1 {
            return n;
        }
        n += 1;
    }
}

pub struct FirPlan {
    pub n_h: usize,
    pub n_fft: usize,
    pub h_fft: Vec<Complex64>,
}

impl FirPlan {
    pub fn new(h: &[f64], n_times: usize) -> FirPlan {
        let n_edge = (h.len().min(n_times)).saturating_sub(1);
        let n_x = n_times + 2 * n_edge;
        let n_fft = choose_nfft(h.len(), n_x);
        FirPlan { n_h: h.len(), n_fft, h_fft: rfft(h, n_fft) }
    }
}

/// `_1d_overlap_filter(x, n_h, n_edge, 'zero', ..., pad='reflect_limited', n_fft)`
pub fn overlap_filter_1d(x: &[f64], plan: &FirPlan) -> Vec<f64> {
    let n_h = plan.n_h;
    if n_h == 1 {
        return x.to_vec();
    }
    let n_edge = (n_h.min(x.len())).saturating_sub(1);
    let x_ext = smart_pad(x, n_edge, n_edge);
    let n_x = x_ext.len();
    let n_fft = plan.n_fft;
    let mut out = vec![0.0; n_x];
    let n_seg = n_fft - n_h + 1;
    let n_segments = (n_x + n_seg - 1) / n_seg;
    let shift = (n_h - 1) / 2 + n_edge;
    for seg_idx in 0..n_segments {
        let start = seg_idx * n_seg;
        let stop = ((seg_idx + 1) * n_seg).min(n_x);
        let seg = &x_ext[start..stop];
        let mut xf = rfft(seg, n_fft);
        for (a, b) in xf.iter_mut().zip(plan.h_fft.iter()) {
            *a *= *b;
        }
        let prod = irfft(&xf, n_fft);
        let start_filt = (start as isize - shift as isize).max(0) as usize;
        let stop_filt = ((start as isize - shift as isize + n_fft as isize).min(n_x as isize)).max(0) as usize;
        let start_prod = (shift as isize - start as isize).max(0) as usize;
        if stop_filt > start_filt {
            let len = stop_filt - start_filt;
            for k in 0..len {
                out[start_filt + k] += prod[start_prod + k];
            }
        }
    }
    out.truncate(n_x - 2 * n_edge);
    out
}

/// Apply FIR `h` to the selected rows in parallel.
pub fn apply_fir_parallel(data: &mut [Vec<f64>], picks: &[usize], h: &[f64]) {
    if data.is_empty() {
        return;
    }
    let n_times = data[0].len();
    let plan = FirPlan::new(h, n_times);
    let pick_set: std::collections::HashSet<usize> = picks.iter().copied().collect();
    data.par_iter_mut().enumerate().for_each(|(i, row)| {
        if pick_set.contains(&i) {
            *row = overlap_filter_1d(row, &plan);
        }
    });
}

/// `mne.filter.filter_data(x, sfreq, l, h)` on a single 1-D array.
pub fn filter_data_1d(x: &[f64], sfreq: f64, l_freq: Option<f64>, h_freq: Option<f64>) -> Result<Vec<f64>> {
    let h = create_filter(sfreq, l_freq, h_freq, x.len())?;
    let plan = FirPlan::new(&h, x.len());
    Ok(overlap_filter_1d(x, &plan))
}
