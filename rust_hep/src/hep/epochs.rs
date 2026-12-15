//! HEP averaging: `compute_hep_avg`, `_valid_hep_window_mask`, `_epoch_spectral_power_ratio_hf_lf`
//! and `compute_ecg_hep_avg` (pynapple 0.8.5 `compute_perievent_continuous` semantics).

use super::npops::nanstd;
use crate::dsp::fft::rfft;
use crate::dsp::numeric::{np_mean, np_sum};
use crate::dsp::windows::get_window;
use crate::raw::Raw;
use anyhow::{bail, Result};
use rayon::prelude::*;

pub const MAX_SPECTRAL_POWER_RATIO: f64 = 0.4;
pub const HEP_WINDOW_MIN_PTP_UV: f64 = 0.05;
pub const HEP_WINDOW_MIN_STD_UV: f64 = 0.01;
pub const HEP_WINDOW_MAX_ABS_UV: f64 = 5000.0;
pub const HEP_WINDOW_MAX_ROUGHNESS: f64 = 2.2;
pub const HEP_WINDOW_MAX_BAD_CHANNEL_FRACTION: f64 = 0.35;

/// Python `round()` (half to even) -> int.
pub fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// The channel selection of `compute_hep_avg`: 'eeg' in lower OR any of FP,F,C,P,O,T,A in upper.
pub fn hep_channel_indices(ch_names: &[String]) -> Vec<usize> {
    ch_names
        .iter()
        .enumerate()
        .filter(|(_, ch)| {
            let up = ch.to_uppercase();
            ch.to_lowercase().contains("eeg") || ["FP", "F", "C", "P", "O", "T", "A"].iter().any(|e| up.contains(e))
        })
        .map(|(i, _)| i)
        .collect()
}

/// Precomputed welch setup for one epoch length.
pub struct SpectralSetup {
    nperseg: usize,
    win: Vec<f64>,
    scale: f64,
    freqs: Vec<f64>,
    low: (usize, usize),
    high: (usize, usize),
    valid: bool,
}

impl SpectralSetup {
    pub fn new(sfreq: f64, n_times: usize) -> SpectralSetup {
        let nperseg = (py_round(sfreq * 0.5).max(8) as usize).min(n_times);
        let win = get_window("hann", nperseg, true);
        let w2: Vec<f64> = win.iter().map(|w| w * w).collect();
        let scale = 1.0 / (sfreq * np_sum(&w2));
        let nf = nperseg / 2 + 1;
        let val = 1.0 / (nperseg as f64 * (1.0 / sfreq));
        let freqs: Vec<f64> = (0..nf).map(|i| i as f64 * val).collect();
        let band = |lo: f64, hi: f64| -> (usize, usize) {
            let hi = hi.min(sfreq / 2.0);
            let idx: Vec<usize> = (0..nf).filter(|&i| freqs[i] >= lo && freqs[i] <= hi).collect();
            if idx.is_empty() {
                (0, 0)
            } else {
                (idx[0], idx[idx.len() - 1] + 1)
            }
        };
        let low = band(1.0, 30.0);
        let high = band(30.0, 80.0);
        let valid = low.1 > low.0 && high.1 > high.0;
        SpectralSetup { nperseg, win, scale, freqs, low, high, valid }
    }

    /// `welch(x, fs, nperseg)` (hann, detrend='constant', density, mean) on one epoch.
    fn psd(&self, x: &[f64]) -> Vec<f64> {
        let nperseg = self.nperseg;
        let noverlap = nperseg / 2;
        let step = nperseg - noverlap;
        let nseg = (x.len() - nperseg) / step + 1;
        let nf = nperseg / 2 + 1;
        let mut per_seg: Vec<Vec<f64>> = Vec::with_capacity(nseg);
        let mut seg = vec![0.0; nperseg];
        for s in 0..nseg {
            let chunk = &x[s * step..s * step + nperseg];
            let m = np_mean(chunk);
            for i in 0..nperseg {
                seg[i] = self.win[i] * (chunk[i] - m);
            }
            let xf = rfft(&seg, nperseg);
            let mut p: Vec<f64> = xf.iter().map(|c| (c.re * c.re + c.im * c.im) * self.scale).collect();
            if nperseg % 2 == 1 {
                for v in p[1..].iter_mut() {
                    *v *= 2.0;
                }
            } else {
                for v in p[1..nf - 1].iter_mut() {
                    *v *= 2.0;
                }
            }
            per_seg.push(p);
        }
        if nseg == 1 {
            return per_seg.pop().unwrap();
        }
        let mut col = vec![0.0; nseg];
        (0..nf)
            .map(|f| {
                for s in 0..nseg {
                    col[s] = per_seg[s][f];
                }
                np_mean(&col)
            })
            .collect()
    }

    fn trapz(&self, psd: &[f64], r: (usize, usize)) -> f64 {
        let y = &psd[r.0..r.1];
        let x = &self.freqs[r.0..r.1];
        if y.len() < 2 {
            return 0.0;
        }
        let terms: Vec<f64> = (0..y.len() - 1).map(|i| (x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2.0).collect();
        np_sum(&terms)
    }

    /// High/low spectral power ratio of one epoch (NaN when undefined).
    pub fn ratio(&self, x: &[f64]) -> f64 {
        if x.len() < 4 || !self.valid {
            return f64::NAN;
        }
        let psd = self.psd(x);
        let low = self.trapz(&psd, self.low);
        let high = self.trapz(&psd, self.high);
        if low.is_finite() && low > 0.0 {
            high / (low + 1e-18)
        } else {
            f64::NAN
        }
    }
}

/// Per-channel bad flag of one epoch-channel trace (`bad_by_ch` incl. the spectral check).
fn trace_is_bad(x: &[f64], spec: &SpectralSetup) -> bool {
    let mut mx = f64::NEG_INFINITY;
    let mut mn = f64::INFINITY;
    let mut amax = f64::NEG_INFINITY;
    let mut any_nan = false;
    for &v in x {
        if v.is_nan() {
            any_nan = true;
            continue;
        }
        if v > mx {
            mx = v;
        }
        if v < mn {
            mn = v;
        }
        if v.abs() > amax {
            amax = v.abs();
        }
    }
    let ptp_uv = if any_nan { f64::NAN } else { (mx - mn) * 1e6 };
    let trace_std = nanstd(x);
    let std_uv = trace_std * 1e6;
    let max_abs_uv = if amax == f64::NEG_INFINITY { f64::NAN } else { amax * 1e6 };
    let d: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let diff_std = nanstd(&d);
    let rough = diff_std / (trace_std + 1e-12);
    let bad = !ptp_uv.is_finite()
        || !std_uv.is_finite()
        || ptp_uv < HEP_WINDOW_MIN_PTP_UV
        || std_uv < HEP_WINDOW_MIN_STD_UV
        || max_abs_uv > HEP_WINDOW_MAX_ABS_UV
        || (rough.is_finite() && rough > HEP_WINDOW_MAX_ROUGHNESS);
    if bad {
        return true;
    }
    let r = spec.ratio(x);
    !r.is_finite() || r >= MAX_SPECTRAL_POWER_RATIO
}

/// `_valid_hep_window_mask(epochs, sfreq)` for epochs[k][c] traces.
pub fn valid_hep_window_mask(epochs: &[Vec<Vec<f64>>], sfreq: f64) -> Vec<bool> {
    if epochs.is_empty() {
        return vec![];
    }
    let n_ch = epochs[0].len();
    let n_t = epochs[0].first().map(|v| v.len()).unwrap_or(0);
    let spec = SpectralSetup::new(sfreq, n_t);
    epochs
        .par_iter()
        .map(|ep| {
            let nbad = ep.iter().filter(|tr| trace_is_bad(tr, &spec)).count();
            let frac = nbad as f64 / n_ch as f64;
            frac <= HEP_WINDOW_MAX_BAD_CHANNEL_FRACTION
        })
        .collect()
}

/// Output of `compute_hep_avg`.
#[derive(Clone, Debug, Default)]
pub struct HepAvg {
    /// None when no valid / kept windows (Python returns None).
    pub mean: Option<Vec<Vec<f64>>>,
    pub times: Option<Vec<f64>>,
    pub ch_names: Option<Vec<String>>,
    pub eeg_indices: Vec<usize>,
    pub n_valid_windows: usize,
    pub n_kept_windows: usize,
    pub keep_mask: Vec<bool>,
}

/// `compute_hep_avg(raw, rpeaks, sfreq, minmax)`
pub fn compute_hep_avg(raw: &Raw, rpeaks: &[i64], sfreq: f64, minmax: (f64, f64)) -> HepAvg {
    let (tmin, tmax) = minmax;
    let eeg = hep_channel_indices(&raw.ch_names);
    if eeg.is_empty() {
        return HepAvg::default();
    }
    let names: Vec<String> = eeg.iter().map(|&i| raw.ch_names[i].clone()).collect();
    let pre = py_round(tmin.abs() * sfreq);
    let post = py_round(tmax * sfreq);
    let offsets: Vec<i64> = (-pre..post + 1).collect();
    let times: Vec<f64> = offsets.iter().map(|&o| o as f64 / sfreq).collect();
    let n_times = raw.n_times() as i64;
    let valid: Vec<i64> = rpeaks.iter().copied().filter(|&r| r - pre >= 0 && r + post < n_times).collect();
    let mut out = HepAvg { times: Some(times), ch_names: Some(names), eeg_indices: eeg.clone(), ..Default::default() };
    out.n_valid_windows = valid.len();
    if valid.is_empty() {
        return out;
    }
    let len = offsets.len();
    let epochs: Vec<Vec<Vec<f64>>> = valid
        .iter()
        .map(|&r| {
            let s = (r - pre) as usize;
            eeg.iter().map(|&c| raw.data[c][s..s + len].to_vec()).collect()
        })
        .collect();
    let mask = valid_hep_window_mask(&epochs, sfreq);
    let nk = mask.iter().filter(|m| **m).count();
    out.n_kept_windows = nk;
    out.keep_mask = mask.clone();
    if nk == 0 {
        return out;
    }
    // np.nanmean(epochs[keep], axis=0): sequential accumulation over windows, NaN -> 0, / count
    let n_ch = eeg.len();
    let mut tot = vec![vec![0.0f64; len]; n_ch];
    let mut cnt = vec![vec![0usize; len]; n_ch];
    let mut first = true;
    for (k, ep) in epochs.iter().enumerate() {
        if !mask[k] {
            continue;
        }
        for c in 0..n_ch {
            for t in 0..len {
                let v = ep[c][t];
                let (v, nn) = if v.is_nan() { (0.0, 0) } else { (v, 1) };
                if first {
                    tot[c][t] = v;
                } else {
                    tot[c][t] += v;
                }
                cnt[c][t] += nn;
            }
        }
        first = false;
    }
    let mean: Vec<Vec<f64>> = (0..n_ch).map(|c| (0..len).map(|t| tot[c][t] / cnt[c][t] as f64).collect()).collect();
    out.mean = Some(mean);
    out
}

/// `np.around(x, 9)` (pynapple time-index precision)
pub fn around9(x: f64) -> f64 {
    (x * 1e9).round_ties_even() / 1e9
}

/// `np.arange(0, stop, step)` values i*step (length ceil(stop/step)).
fn arange0(stop: f64, step: f64) -> Vec<f64> {
    let n = (stop / step).ceil();
    if !(n > 0.0) {
        return vec![];
    }
    let n = n as usize;
    // numpy fill: buffer[0]=0, buffer[1]=0+step, delta = buffer[1]-buffer[0], x[i] = 0 + i*delta
    let delta = (0.0 + step) - 0.0;
    (0..n).map(|i| 0.0 + i as f64 * delta).collect()
}

/// Output of `compute_ecg_hep_avg`.
#[derive(Clone, Debug, Default)]
pub struct EcgHep {
    pub mean: Option<Vec<f64>>,
    /// `perievent.t` (rounded pynapple time index)
    pub times: Option<Vec<f64>>,
    pub ch_names: Option<Vec<String>>,
}

/// ECG channel index: first channel whose lower-case name contains 'ecg' or 'ekg'.
pub fn ecg_index(ch_names: &[String]) -> Option<usize> {
    ch_names.iter().position(|c| {
        let l = c.to_lowercase();
        l.contains("ecg") || l.contains("ekg")
    })
}

/// `compute_ecg_hep_avg(raw, rpeaks, sfreq, minmax, rpeak_ts)` reproducing pynapple 0.8.5
/// `compute_perievent_continuous` (nearest-sample alignment on rounded `raw.times`, NaN-padded edge
/// windows, the column-placement loop that raises on mixed left-edge windows, restriction of the
/// output to the [-|tmin|, tmax] time support) followed by `nanmean(axis=1)`.
pub fn compute_ecg_hep_avg(raw: &Raw, rpeaks: &[i64], sfreq: f64, minmax: (f64, f64)) -> Result<EcgHep> {
    let ecg = match ecg_index(&raw.ch_names) {
        Some(i) => i,
        None => return Ok(EcgHep::default()),
    };
    let data = &raw.data[ecg];
    let n = data.len();
    if n < 2 {
        bail!("index 1 is out of bounds for axis 0 with size {n}");
    }
    // TsdFrame(t=raw.times): time index rounded to 1e-9 s
    let time_array: Vec<f64> = (0..n).map(|i| around9(i as f64 / sfreq)).collect();
    let targets: Vec<f64> = rpeaks.iter().map(|&r| around9(r as f64 / sfreq)).collect();
    let (start, end) = (time_array[0], time_array[n - 1]);
    let w0 = around9(minmax.0).abs();
    let w1 = around9(minmax.1).abs();
    let bin = time_array[1] - time_array[0];
    let a1 = arange0(w0 + bin, bin);
    let a2 = arange0(w1 + bin, bin);
    // idx1 = -a1[::-1][:-1]; idx2 = a2[1:]
    let idx1: Vec<f64> = a1.iter().rev().take(a1.len().saturating_sub(1)).map(|v| -v).collect();
    let idx2: Vec<f64> = a2.iter().skip(1).copied().collect();
    let n1 = idx1.len();
    let n2 = idx2.len();
    let mut time_idx = idx1.clone();
    time_idx.push(0.0);
    time_idx.extend_from_slice(&idx2);
    let wlen = n1 + n2 + 1;

    // restrict targets to the time support [start, end] (inclusive)
    let tgt: Vec<f64> = targets.iter().copied().filter(|&t| t >= start && t <= end).collect();
    let nt = tgt.len();
    // _jitcontinuous_perievent
    let mut slice_idx: Vec<(usize, usize)> = vec![(0, 0); nt];
    let mut w_starts: Vec<usize> = vec![0; nt];
    if nt > 0 {
        let maxt = n;
        let mut t = 0usize;
        for i in 0..nt {
            let mut interval = (time_array[t] - tgt[i]).abs();
            let mut t_pos = t;
            t += 1;
            while t < maxt {
                let ni = (time_array[t] - tgt[i]).abs();
                if ni > interval {
                    break;
                }
                interval = ni;
                t_pos = t;
                t += 1;
            }
            let left = n1.min(t_pos);
            let right = n2.min(maxt - t_pos - 1);
            slice_idx[i] = (t_pos - left, t_pos + right + 1);
            w_starts[i] = n1 - left;
            t -= 1;
        }
    }
    // _perievent_continuous placement loop (numpy fancy-assignment semantics)
    let mut arr = vec![vec![f64::NAN; nt]; wlen]; // [row][trial]
    let w_sizes: Vec<usize> = slice_idx.iter().map(|(a, b)| b - a).collect();
    let mut uniq_sizes = w_sizes.clone();
    uniq_sizes.sort_unstable();
    uniq_sizes.dedup();
    let mut uniq_starts = w_starts.clone();
    uniq_starts.sort_unstable();
    uniq_starts.dedup();
    for &ws in &uniq_sizes {
        let cols: Vec<usize> = (0..nt).filter(|&i| w_sizes[i] == ws).collect();
        for &st in &uniq_starts {
            let stop = (st + ws).min(wlen);
            let rows = stop.saturating_sub(st);
            if rows != ws && ws != 1 {
                bail!(
                    "shape mismatch: value array of shape ({ws},{},1) could not be broadcast to indexing result of shape ({rows},{},1)",
                    cols.len(),
                    cols.len()
                );
            }
            for r in 0..rows {
                let src = if ws == 1 { 0 } else { r };
                for &c in &cols {
                    arr[st + r][c] = data[slice_idx[c].0 + src];
                }
            }
        }
    }
    // TsdTensor(t=time_idx, time_support=IntervalSet(-w0, w1)): rows restricted to the support
    let ts_lo = around9(-w0);
    let ts_hi = around9(w1);
    let keep_rows: Vec<usize> = (0..wlen)
        .filter(|&r| {
            let t = around9(time_idx[r]);
            t >= ts_lo && t <= ts_hi
        })
        .collect();
    let times: Vec<f64> = keep_rows.iter().map(|&r| around9(time_idx[r])).collect();
    // nanmean over trials (axis=1, contiguous -> pairwise)
    let mean: Vec<f64> = keep_rows
        .iter()
        .map(|&r| {
            let row = &arr[r];
            let z: Vec<f64> = row.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
            let cnt = row.iter().filter(|v| !v.is_nan()).count();
            np_sum(&z) / cnt as f64
        })
        .collect();
    Ok(EcgHep { mean: Some(mean), times: Some(times), ch_names: Some(vec![raw.ch_names[ecg].clone()]) })
}
