//! Port of `utils.eeg_utils.eeg_data_to_features(raw, window_size_sec=5, min_duration_sec=5)`.
//!
//! Reproduced numerics (validated with `src/bin/features_check.rs` against
//! `validation/eeg_features_reference.py`):
//! * per window and channel `mne.time_frequency.psd_array_welch(win, sf, fmin=1, fmax=40,
//!   n_fft=int(sf))` (scipy spectrogram, hamming, n_overlap=0, constant detrend, segments averaged
//!   with `np.nanmean` = sequential sum / count), MPF = `np.sum(psd*freqs)/np.sum(psd)` and the
//!   dominant frequency `freqs[np.argmax(psd)]`;
//! * `np.abs(np.fft.fft(win))` (bit-exact port of pocketfft's complex plan, `cfft.rs`);
//! * band powers: `scipy.signal.welch(data, sf, nperseg=int(5*sf))` (hann, 50 % overlap, segments
//!   averaged sequentially along the strided axis) + `np.trapz` over the band bins (sequential
//!   sum: `psd[:, idx]` is Fortran-ordered);
//! * pandas `Series.skew()` / `Series.kurt()` (`nanops.nanskew` / `nankurt`, including the
//!   `_zero_out_fperr` 1e-14 cut-offs);
//! * every `mean()` / `std()` / `np.median` over the same flattened arrays numpy reduces
//!   (pairwise summation inside 8192-element blocks, blocks added in order: [`np_sum`]).
//!
//! Python behaviour reproduced on purpose:
//! * `spectral_connectivity` is `mne_connectivity.SpectralConnectivity` (a class), so the call
//!   always raises `TypeError` and `conn_df` is empty: no connectivity columns.
//! * the per-window network features (`compute_network_features`, i == 0 only) are computed by
//!   Python but never reach `meta`; they are not computed here.
//! * PSWE: channels without any low-MPF window get the Python ints `0` (int64 column dtype), and
//!   `overall_pswe_avg_length` is the int `0` when no sequence exists at all (`meta_is_int`).
//!   `find_consecutive_sequences` keeps every interrupted run (even of length 1) and only
//!   requires >= 5 events for the final run.

use crate::clean::np::np_median;
use crate::dsp::fft::rfft;
use crate::dsp::numeric::{argmax, np_sum as pairwise_sum};
use crate::dsp::windows::get_window;
use crate::raw::{ChType, Raw};
use crate::yasa::npcomplex::abs2;
use anyhow::{bail, Result};
use rayon::prelude::*;

/// `power_bands` of eeg_utils.py.
pub const POWER_BANDS: [(&str, f64, f64); 5] =
    [("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 12.0), ("beta", 12.0, 30.0), ("gamma", 30.0, 100.0)];

/// Message Python prints when the connectivity call fails (it always does).
pub const CONNECTIVITY_ERROR: &str =
    "Connectivity computation failed: SpectralConnectivity.__init__() missing 2 required positional arguments: 'freqs' and 'n_nodes'";

/// Output of [`eeg_data_to_features`].
#[derive(Clone, Debug, Default)]
pub struct EegFeatures {
    /// The `meta` dict, in Python insertion order.
    pub meta: Vec<(String, f64)>,
    /// True where Python stores an `int` (the PSWE zeros), i.e. an int64 column in pandas.
    pub meta_is_int: Vec<bool>,
    /// EEG channel names (`raw.copy().pick_types(eeg=True).ch_names`).
    pub ch_names: Vec<String>,
    pub sfreq: f64,
    /// `int(window_size_sec * sf)`
    pub window_size: usize,
    /// Window start samples (`range(0, n - window_size + 1, window_size)`).
    pub window_starts: Vec<usize>,
    /// psd_array_welch frequencies (1..40 Hz).
    pub freqs: Vec<f64>,
    /// [channel][window]
    pub mpf: Vec<Vec<f64>>,
    pub dominant_freq: Vec<Vec<f64>>,
    /// [channel][window][freq]
    pub psd: Vec<Vec<Vec<f64>>>,
    /// Mean MPF of each channel's PSWE windows (NaN when none) -- `pswe_mpf_avg`.
    pub pswe_mpf_avg: Vec<f64>,
    /// Start times (s) of each channel's PSWE windows.
    pub pswe_events: Vec<Vec<f64>>,
    /// Per-channel band powers (delta..gamma) -- `band_powers[name]`.
    pub band_powers: Vec<[f64; 5]>,
}

impl EegFeatures {
    pub fn get(&self, key: &str) -> Option<f64> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
    }
}

// ----------------------------------------------------------------------------- numpy helpers

/// Elements per inner-loop call of numpy's buffered reductions (`np.sum` / `mean` / `std` of a
/// contiguous float64 array): numpy 2.1 adds the pairwise sums of consecutive 8192-element
/// blocks sequentially (verified against the installed numpy; the pairwise tree alone only
/// matches up to 8192 elements).
pub const NP_REDUCE_BLOCK: usize = 8192;

/// `np.sum(a)` of a contiguous float64 array.
pub fn np_sum(a: &[f64]) -> f64 {
    if a.len() <= NP_REDUCE_BLOCK {
        return pairwise_sum(a);
    }
    let mut acc = 0.0;
    for c in a.chunks(NP_REDUCE_BLOCK) {
        acc += pairwise_sum(c);
    }
    acc
}

/// `np.mean(a)`
pub fn np_mean(a: &[f64]) -> f64 {
    np_sum(a) / a.len() as f64
}

/// `np.std(a, ddof)`
pub fn np_std(a: &[f64], ddof: usize) -> f64 {
    let m = np_mean(a);
    let sq: Vec<f64> = a.iter().map(|&v| {
        let d = v - m;
        d * d
    }).collect();
    (np_sum(&sq) / (a.len() as f64 - ddof as f64)).sqrt()
}

fn np_min(a: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &v in a {
        if v.is_nan() {
            return f64::NAN;
        }
        if v < m {
            m = v;
        }
    }
    if a.is_empty() {
        f64::NAN
    } else {
        m
    }
}

fn np_max(a: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &v in a {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > m {
            m = v;
        }
    }
    if a.is_empty() {
        f64::NAN
    } else {
        m
    }
}

fn zero_out_fperr(x: f64) -> f64 {
    if x.abs() < 1e-14 {
        0.0
    } else {
        x
    }
}

/// pandas `Series(x).skew()` (`nanops.nanskew`, skipna=True).
pub fn pandas_skew(x: &[f64]) -> f64 {
    let vals: Vec<f64> = x.iter().map(|&v| if v.is_nan() { 0.0 } else { v }).collect();
    let mask: Vec<bool> = x.iter().map(|v| v.is_nan()).collect();
    let count = (x.len() - mask.iter().filter(|m| **m).count()) as f64;
    let mean = np_sum(&vals) / count;
    let adj: Vec<f64> = vals.iter().zip(&mask).map(|(&v, &m)| if m { 0.0 } else { v - mean }).collect();
    let a2: Vec<f64> = adj.iter().map(|&a| a * a).collect();
    let a3: Vec<f64> = a2.iter().zip(&adj).map(|(&s, &a)| s * a).collect();
    let m2 = zero_out_fperr(np_sum(&a2));
    let m3 = zero_out_fperr(np_sum(&a3));
    let result = (count * (count - 1.0).powf(0.5) / (count - 2.0)) * (m3 / m2.powf(1.5));
    let result = if m2 == 0.0 { 0.0 } else { result };
    if count < 3.0 {
        return f64::NAN;
    }
    result
}

/// pandas `Series(x).kurt()` (`nanops.nankurt`, skipna=True).
pub fn pandas_kurt(x: &[f64]) -> f64 {
    let vals: Vec<f64> = x.iter().map(|&v| if v.is_nan() { 0.0 } else { v }).collect();
    let mask: Vec<bool> = x.iter().map(|v| v.is_nan()).collect();
    let count = (x.len() - mask.iter().filter(|m| **m).count()) as f64;
    let mean = np_sum(&vals) / count;
    let adj: Vec<f64> = vals.iter().zip(&mask).map(|(&v, &m)| if m { 0.0 } else { v - mean }).collect();
    let a2: Vec<f64> = adj.iter().map(|&a| a * a).collect();
    let a4: Vec<f64> = a2.iter().map(|&s| s * s).collect();
    let m2 = np_sum(&a2);
    let m4 = np_sum(&a4);
    let adjv = 3.0 * (count - 1.0).powf(2.0) / ((count - 2.0) * (count - 3.0));
    let numerator = zero_out_fperr(count * (count + 1.0) * (count - 1.0) * m4);
    let denominator = zero_out_fperr((count - 2.0) * (count - 3.0) * m2.powf(2.0));
    if count < 4.0 {
        return f64::NAN;
    }
    if denominator == 0.0 {
        return 0.0;
    }
    numerator / denominator - adjv
}

// ----------------------------------------------------------------------------- spectra

/// `mne.time_frequency.psd_array_welch(x, sfreq, fmin, fmax, n_fft)` for one 1-D signal
/// (n_per_seg = n_fft, n_overlap = 0, window='hamming', average='mean', remove_dc=True).
pub struct MneWelch {
    n_fft: usize,
    lo: usize,
    hi: usize,
    win: Vec<f64>,
    scale: f64,
    pub freqs: Vec<f64>,
}

impl MneWelch {
    pub fn new(sfreq: f64, fmin: f64, fmax: f64, n_fft: usize, n_times: usize) -> Result<MneWelch> {
        if n_fft > n_times {
            bail!(
                "ValueError: If n_per_seg is None n_fft is not allowed to be > n_times. If you want zero-padding, you have to set n_per_seg to relevant length. Got n_fft of {n_fft} while signal length is {n_times}."
            );
        }
        let nf = n_fft / 2 + 1;
        let step = sfreq / n_fft as f64;
        let all: Vec<f64> = (0..nf).map(|i| i as f64 * step).collect();
        let sel: Vec<usize> = (0..nf).filter(|&i| all[i] >= fmin && all[i] <= fmax).collect();
        if sel.is_empty() {
            bail!("ValueError: No frequencies found between fmin={fmin} and fmax={fmax}");
        }
        let (lo, hi) = (sel[0], sel[sel.len() - 1] + 1);
        let win = get_window("hamming", n_fft, true);
        let w2: Vec<f64> = win.iter().map(|w| w * w).collect();
        let scale = 1.0 / (sfreq * np_sum(&w2));
        Ok(MneWelch { n_fft, lo, hi, win, scale, freqs: all[lo..hi].to_vec() })
    }

    pub fn psd(&self, x: &[f64]) -> Vec<f64> {
        let n = self.n_fft;
        let nf = n / 2 + 1;
        let n_seg = 1 + (x.len() - n) / n;
        let mut acc = vec![0.0; self.hi - self.lo];
        let mut seg = vec![0.0; n];
        for s in 0..n_seg {
            let chunk = &x[s * n..(s + 1) * n];
            let m = np_mean(chunk);
            for i in 0..n {
                seg[i] = self.win[i] * (chunk[i] - m);
            }
            let xf = rfft(&seg, n);
            for f in self.lo..self.hi {
                let mut v = abs2(xf[f]) * self.scale;
                let doubled = if n % 2 == 0 { f >= 1 && f < nf - 1 } else { f >= 1 };
                if doubled {
                    v *= 2.0;
                }
                if s == 0 {
                    acc[f - self.lo] = v;
                } else {
                    acc[f - self.lo] += v;
                }
            }
        }
        acc.iter().map(|v| v / n_seg as f64).collect()
    }
}

/// `scipy.signal.welch(x, fs, nperseg=nperseg)` (hann, noverlap=nperseg//2, nfft=nperseg,
/// constant detrend, density, average='mean'). The mean over segments runs along the strided
/// time axis of the spectrogram, which numpy reduces sequentially.
pub fn scipy_welch(x: &[f64], fs: f64, nperseg: usize) -> (Vec<f64>, Vec<f64>) {
    let nperseg = nperseg.min(x.len());
    let noverlap = nperseg / 2;
    let nfft = nperseg;
    let win = get_window("hann", nperseg, true);
    let w2: Vec<f64> = win.iter().map(|w| w * w).collect();
    let scale = 1.0 / (fs * np_sum(&w2));
    let step = nperseg - noverlap;
    let nseg = (x.len() - nperseg) / step + 1;
    let nf = nfft / 2 + 1;
    let mut acc = vec![0.0; nf];
    let mut seg = vec![0.0; nperseg];
    for s in 0..nseg {
        let chunk = &x[s * step..s * step + nperseg];
        let m = np_mean(chunk);
        for i in 0..nperseg {
            seg[i] = win[i] * (chunk[i] - m);
        }
        let xf = rfft(&seg, nfft);
        for f in 0..nf {
            let mut v = abs2(xf[f]) * scale;
            let doubled = if nfft % 2 == 0 { f >= 1 && f < nf - 1 } else { f >= 1 };
            if doubled {
                v *= 2.0;
            }
            if s == 0 {
                acc[f] = v;
            } else {
                acc[f] += v;
            }
        }
    }
    let psd: Vec<f64> = acc.iter().map(|v| v / nseg as f64).collect();
    let val = 1.0 / (nfft as f64 * (1.0 / fs));
    let freqs: Vec<f64> = (0..nf).map(|i| i as f64 * val).collect();
    (freqs, psd)
}

/// `np.trapz(psd[:, idx], freqs[idx], axis=1)[row]` (numpy: `add.reduce(d * (y[:, 1:] +
/// y[:, :-1]) / 2.0, axis=1)`). `psd[:, idx]` is Fortran-ordered (advanced index on axis 1), so
/// with two or more rows numpy's reduction runs its inner loop across rows and adds the terms of
/// a row sequentially; with a single row the array is also C-contiguous and the sum is pairwise.
fn trapz_rows(y: &[f64], x: &[f64], n_rows: usize) -> f64 {
    if y.len() < 2 {
        return 0.0;
    }
    let terms: Vec<f64> = (0..y.len() - 1).map(|i| (x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2.0).collect();
    if n_rows >= 2 {
        let mut acc = 0.0;
        for t in terms {
            acc += t;
        }
        acc
    } else {
        np_sum(&terms)
    }
}

/// `find_consecutive_sequences(events, min_duration_sec)` -> run lengths.
pub fn find_consecutive_sequences(events: &[f64], min_duration_sec: f64) -> Vec<usize> {
    let mut seqs = Vec::new();
    if events.is_empty() {
        return seqs;
    }
    let mut temp: Vec<f64> = vec![events[0]];
    for i in 1..events.len() {
        if events[i] == events[i - 1] + min_duration_sec {
            temp.push(events[i]);
        } else {
            // sum(np.diff(temp_seq)) with Python's sequential sum
            let mut sd = 0.0;
            for w in temp.windows(2) {
                sd += w[1] - w[0];
            }
            if min_duration_sec < 5.0 {
                if sd >= 5.0 {
                    seqs.push(temp.len());
                }
            } else {
                seqs.push(temp.len());
            }
            temp = vec![events[i]];
        }
    }
    if temp.len() >= 5 {
        seqs.push(temp.len());
    }
    seqs
}

/// `np.histogram(times, bins=np.arange(0, n_bins + 1) * 60)` counts.
fn minute_histogram(times: &[f64], n_bins: usize) -> Vec<usize> {
    let mut counts = vec![0usize; n_bins];
    let last = (n_bins * 60) as f64;
    for &t in times {
        if !(t >= 0.0 && t <= last) || n_bins == 0 {
            continue;
        }
        let mut b = (t / 60.0).floor() as usize;
        // numpy searchsorted on the integer edges: [e_k, e_k+1), last bin closed
        while b > 0 && t < (b * 60) as f64 {
            b -= 1;
        }
        while b + 1 < n_bins && t >= ((b + 1) * 60) as f64 {
            b += 1;
        }
        counts[b.min(n_bins - 1)] += 1;
    }
    counts
}

struct ChannelWindows {
    psd: Vec<Vec<f64>>,
    fft_abs: Vec<f64>,
    mpf: Vec<f64>,
    df: Vec<f64>,
    pswe: Vec<f64>,
    pswe_mpf: Vec<f64>,
}

/// Port of `eeg_data_to_features(raw, window_size_sec, min_duration_sec)`.
pub fn eeg_data_to_features(raw: &Raw, window_size_sec: f64, min_duration_sec: f64) -> Result<EegFeatures> {
    let picks = raw.picks_of(ChType::Eeg);
    let data: Vec<&[f64]> = picks.iter().map(|&i| raw.data[i].as_slice()).collect();
    let ch_names: Vec<String> = picks.iter().map(|&i| raw.ch_names[i].clone()).collect();
    let sf = raw.sfreq;
    let n_ch = data.len();
    let n = raw.n_times();
    let window_size = (window_size_sec * sf) as usize;
    let starts: Vec<usize> = if window_size == 0 {
        bail!("ValueError: range() arg 3 must not be zero");
    } else if n >= window_size {
        (0..=(n - window_size)).step_by(window_size).collect()
    } else {
        vec![]
    };
    let welch = if starts.is_empty() { None } else { Some(MneWelch::new(sf, 1.0, 40.0, sf as usize, window_size)?) };
    let freqs = welch.as_ref().map(|w| w.freqs.clone()).unwrap_or_default();

    // ---- per channel, per window
    let per_ch: Vec<ChannelWindows> = data
        .par_iter()
        .map(|x| {
            let mut cw = ChannelWindows {
                psd: Vec::with_capacity(starts.len()),
                fft_abs: Vec::with_capacity(starts.len() * window_size),
                mpf: Vec::with_capacity(starts.len()),
                df: Vec::with_capacity(starts.len()),
                pswe: vec![],
                pswe_mpf: vec![],
            };
            for &st in &starts {
                let win = &x[st..st + window_size];
                let w = welch.as_ref().unwrap();
                let p = w.psd(win);
                let full = super::cfft::fft_abs_real(win).unwrap_or_else(|| {
                    // lengths without a ported c2c plan: real transform, |X[n-k]| = |X[k]|
                    let spec = rfft(win, window_size);
                    let nh = spec.len();
                    let mut full = vec![0.0; window_size];
                    for k in 0..nh {
                        full[k] = super::cfft::np_cabs(spec[k].re, spec[k].im);
                    }
                    for k in nh..window_size {
                        full[k] = full[window_size - k];
                    }
                    full
                });
                cw.fft_abs.extend_from_slice(&full);
                let pf: Vec<f64> = p.iter().zip(&w.freqs).map(|(a, b)| a * b).collect();
                let mpf = np_sum(&pf) / np_sum(&p);
                let dfreq = w.freqs[argmax(&p)];
                if mpf < 6.0 {
                    cw.pswe.push(st as f64 / sf);
                    cw.pswe_mpf.push(mpf);
                }
                cw.psd.push(p);
                cw.mpf.push(mpf);
                cw.df.push(dfreq);
            }
            cw
        })
        .collect();

    let nwin = starts.len();
    let nfq = freqs.len();
    let pswe_mpf_avg: Vec<f64> =
        per_ch.iter().map(|c| if c.pswe_mpf.is_empty() { f64::NAN } else { np_mean(&c.pswe_mpf) }).collect();
    let dfv: Vec<f64> = per_ch.iter().map(|c| np_std(&c.df, 0)).collect();
    // flattened arrays as np.array(list) builds them
    let psd_flat: Vec<f64> = per_ch.iter().flat_map(|c| c.psd.iter().flatten().cloned()).collect();
    let mpf_flat: Vec<f64> = per_ch.iter().flat_map(|c| c.mpf.iter().cloned()).collect();
    let df_flat: Vec<f64> = per_ch.iter().flat_map(|c| c.df.iter().cloned()).collect();
    let fft_flat: Vec<f64> = per_ch.iter().flat_map(|c| c.fft_abs.iter().cloned()).collect();
    let eeg_flat: Vec<f64> = data.iter().flat_map(|x| x.iter().cloned()).collect();
    let _ = nfq;

    // ---- PSWE stats
    let total_duration = n as f64 / sf;
    // (pct, events_per_minute, avg_len, is_python_int_zero)
    let mut pswe_stats: Vec<(f64, f64, f64, bool)> = Vec::with_capacity(n_ch);
    let mut overall_durs: Vec<f64> = Vec::new();
    for c in &per_ch {
        if c.pswe.is_empty() {
            pswe_stats.push((0.0, 0.0, 0.0, true));
            continue;
        }
        let seqs = find_consecutive_sequences(&c.pswe, min_duration_sec);
        let durations: Vec<f64> = seqs.iter().map(|&l| l as f64 * min_duration_sec).collect();
        let n_bins = (total_duration / 60.0).ceil() as usize;
        let counts = minute_histogram(&c.pswe, n_bins);
        let total: f64 = durations.iter().sum();
        let pct = (total / total_duration) * 100.0;
        let avg_len = if durations.is_empty() { 0.0 } else { np_mean(&durations) };
        let epm = if n_bins == 0 { 0.0 } else { np_mean(&counts.iter().map(|&c| c as f64).collect::<Vec<_>>()) };
        pswe_stats.push((pct, epm, avg_len, false));
        overall_durs.extend(durations);
    }
    let overall_median = if overall_durs.is_empty() { 0.0 } else { np_median(&overall_durs) };
    let overall_pct = (overall_median / total_duration) * 100.0;
    let overall_evpm = overall_durs.len() as f64 / ((total_duration * n_ch as f64) / 60.0);
    let (overall_avg, overall_avg_int) =
        if overall_durs.is_empty() { (0.0, true) } else { (np_mean(&overall_durs), false) };

    // ---- band powers
    let nperseg = (window_size_sec * sf) as usize;
    let band_powers: Vec<[f64; 5]> = data
        .par_iter()
        .map(|x| {
            let (f, p) = scipy_welch(x, sf, nperseg);
            let mut out = [0.0; 5];
            for (b, &(_, lo, hi)) in POWER_BANDS.iter().enumerate() {
                let idx: Vec<usize> = (0..f.len()).filter(|&i| f[i] >= lo && f[i] <= hi).collect();
                let yy: Vec<f64> = idx.iter().map(|&i| p[i]).collect();
                let xx: Vec<f64> = idx.iter().map(|&i| f[i]).collect();
                out[b] = trapz_rows(&yy, &xx, n_ch);
            }
            out
        })
        .collect();
    let band_mean = |b: usize| np_mean(&band_powers.iter().map(|v| v[b]).collect::<Vec<_>>());

    // ---- time-domain stats
    let sk: Vec<(f64, f64)> = data.par_iter().map(|x| (pandas_skew(x), pandas_kurt(x))).collect();
    let skew: Vec<f64> = sk.iter().map(|v| v.0).collect();
    let kurt: Vec<f64> = sk.iter().map(|v| v.1).collect();

    // ---- connectivity: always fails in Python (class instead of function)
    println!("{CONNECTIVITY_ERROR}");

    // ---- meta
    let mut meta: Vec<(String, f64)> = Vec::new();
    let mut is_int: Vec<bool> = Vec::new();
    let mut put = |k: String, v: f64, i: bool| {
        meta.push((k, v));
        is_int.push(i);
    };
    put("overall_pswe_median_percentage".into(), overall_pct, false);
    put("overall_pswe_events_per_minute".into(), overall_evpm, false);
    put("overall_pswe_avg_length".into(), overall_avg, overall_avg_int);
    put("overall_min".into(), np_min(&eeg_flat), false);
    put("overall_max".into(), np_max(&eeg_flat), false);
    put("overall_mean".into(), np_mean(&eeg_flat), false);
    put("overall_median".into(), np_median(&eeg_flat), false);
    put("overall_std".into(), np_std(&eeg_flat, 0), false);
    put("overall_psd_mean".into(), np_mean(&psd_flat), false);
    put("overall_psd_std".into(), np_std(&psd_flat, 0), false);
    put("overall_fft_mean".into(), np_mean(&fft_flat), false);
    put("overall_fft_std".into(), np_std(&fft_flat, 0), false);
    for (b, (name, _, _)) in POWER_BANDS.iter().enumerate() {
        put(format!("overall_{name}_power"), band_mean(b), false);
    }
    put("overall_skewness".into(), np_mean(&skew), false);
    put("overall_kurtosis".into(), np_mean(&kurt), false);
    put("overall_mpf_mean".into(), np_mean(&mpf_flat), false);
    put("overall_mpf_median".into(), np_median(&mpf_flat), false);
    put("overall_df_mean".into(), np_mean(&df_flat), false);
    put("overall_dfv_std".into(), np_mean(&dfv), false);
    for (i, ch) in ch_names.iter().enumerate() {
        let c = &per_ch[i];
        let psd_i: Vec<f64> = c.psd.iter().flatten().cloned().collect();
        put(format!("min_EEG {ch}"), np_min(data[i]), false);
        put(format!("max_EEG {ch}"), np_max(data[i]), false);
        put(format!("mean_EEG {ch}"), np_mean(data[i]), false);
        put(format!("median_EEG {ch}"), np_median(data[i]), false);
        put(format!("std_EEG {ch}"), np_std(data[i], 0), false);
        put(format!("psd_mean_EEG {ch}"), np_mean(&psd_i), false);
        put(format!("psd_std_EEG {ch}"), np_std(&psd_i, 0), false);
        put(format!("fft_mean_EEG {ch}"), np_mean(&c.fft_abs), false);
        put(format!("fft_std_EEG {ch}"), np_std(&c.fft_abs, 0), false);
        for (b, (name, _, _)) in POWER_BANDS.iter().enumerate() {
            put(format!("{name}_power_EEG {ch}"), band_powers[i][b], false);
        }
        put(format!("skewness_EEG {ch}"), skew[i], false);
        put(format!("kurtosis_EEG {ch}"), kurt[i], false);
        put(format!("mean_mpf_EEG {ch}"), np_mean(&c.mpf), false);
        put(format!("median_mpf_EEG {ch}"), np_median(&c.mpf), false);
        put(format!("dfv_mean_EEG {ch}"), np_mean(&c.df), false);
        put(format!("dfv_std_EEG {ch}"), dfv[i], false);
        let (pct, epm, avg, zi) = pswe_stats[i];
        put(format!("pswe_percentage_EEG {ch}"), pct, zi);
        put(format!("pswe_events_per_minute_EEG {ch}"), epm, zi);
        put(format!("pswe_avg_length_EEG {ch}"), avg, zi);
    }
    let _ = nwin;
    Ok(EegFeatures {
        meta,
        meta_is_int: is_int,
        ch_names,
        sfreq: sf,
        window_size,
        window_starts: starts,
        freqs,
        mpf: per_ch.iter().map(|c| c.mpf.clone()).collect(),
        dominant_freq: per_ch.iter().map(|c| c.df.clone()).collect(),
        psd: per_ch.iter().map(|c| c.psd.clone()).collect(),
        pswe_mpf_avg,
        pswe_events: per_ch.iter().map(|c| c.pswe.clone()).collect(),
        band_powers,
    })
}
