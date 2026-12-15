//! ECG polarity fix, cleaning and robust R-peak detection
//! (`fix_inverted_ecg`, `clean_ecg_high_fidelity`, `detect_rpeaks_robust` in 6_hep_group_comparison.py).

use super::xqrs;
use crate::dsp::numeric::{np_mean, np_median, np_std};
use super::npops::savgol_filter_interp;
use super::npops::butter_exact as butter;
use crate::dsp::scipy_signal::{filtfilt, find_peaks, median_filter, PeakOpts};
use anyhow::{bail, Result};

/// Percentage of repetitive R-peaks above which the patient is flagged as "skipped" in the log.
pub const REPETITIVE_RPEAK_EXCLUDE_PERC: f64 = 20.0;

/// `scipy.signal.butter` raises when a normalised critical frequency is not in (0, 1).
fn check_wn(wn: &[f64]) -> Result<()> {
    for &w in wn {
        if !(w > 0.0 && w < 1.0) {
            bail!("Digital filter critical frequencies must be 0 < Wn < 1");
        }
    }
    Ok(())
}

/// `scipy.signal.filtfilt` (padtype='odd'): raises when len(x) <= padlen.
pub fn filtfilt_checked(b: &[f64], a: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let padlen = 3 * b.len().max(a.len());
    if x.len() <= padlen {
        bail!("The length of the input vector x must be greater than padlen, which is {padlen}.");
    }
    Ok(filtfilt(b, a, x))
}

/// `bandpass_ecg(x, fs, lo=3, hi=40, order=4)`
pub fn bandpass_ecg(x: &[f64], fs: f64) -> Result<Vec<f64>> {
    let nyq = 0.5 * fs;
    let wn = [3.0 / nyq, 40.0 / nyq];
    check_wn(&wn)?;
    let (b, a) = butter(4, &wn, "bandpass");
    filtfilt_checked(&b, &a, x)
}

/// `scipy.signal.savgol_filter(x, w, polyorder, mode='interp')` with its argument checks.
pub fn savgol_checked(x: &[f64], window: usize, polyorder: usize) -> Result<Vec<f64>> {
    if polyorder >= window {
        bail!("polyorder must be less than window_length.");
    }
    if window > x.len() {
        bail!("If mode is 'interp', window_length must be less than or equal to the size of x.");
    }
    Ok(savgol_filter_interp(x, window, polyorder))
}

/// `detect_rpeaks_abs(x_filt, fs)` (returns the smoothed envelope too, for validation).
pub fn detect_rpeaks_abs(x_filt: &[f64], fs: f64) -> Result<(Vec<usize>, Vec<f64>)> {
    let x: Vec<f64> = x_filt.iter().map(|v| v.abs()).collect();
    let win = ((0.08 * fs) as i64).max(3) | 1;
    let x_smooth = savgol_checked(&x, win as usize, 2)?;
    let med = np_median(&x_smooth);
    let dev: Vec<f64> = x_smooth.iter().map(|v| (v - med).abs()).collect();
    let mad = np_median(&dev) + 1e-12;
    let thr = med + 3.5 * mad;
    let distance = (0.25 * fs) as i64;
    let opts = PeakOpts {
        height: Some(thr),
        distance: if distance >= 1 { Some(distance as f64) } else { None },
        prominence: None,
    };
    if distance < 1 {
        bail!("`distance` must be greater or equal to 1");
    }
    Ok((find_peaks(&x_smooth, &opts).peaks, x_smooth))
}

/// `decide_inversion_from_template(x_filt, rpeaks, fs, qrs_ms=120)` -> inverted flag.
pub fn decide_inversion_from_template(x_filt: &[f64], rpeaks: &[usize], fs: f64) -> bool {
    let half = ((120.0 / 1000.0) * fs) as usize;
    if rpeaks.len() < 5 {
        return false;
    }
    let n = x_filt.len();
    let kept: Vec<usize> = rpeaks.iter().copied().filter(|&p| p > half && p + half < n).collect();
    if kept.len() < 5 {
        return false;
    }
    let w = 2 * half + 1;
    let mut col = vec![0.0; kept.len()];
    let mut pos_peak = f64::NEG_INFINITY;
    let mut neg_peak = f64::INFINITY;
    let mut any_nan = false;
    for j in 0..w {
        for (k, &p) in kept.iter().enumerate() {
            col[k] = x_filt[p - half + j];
        }
        let m = np_median(&col);
        if m.is_nan() {
            any_nan = true;
        }
        if m > pos_peak {
            pos_peak = m;
        }
        if m < neg_peak {
            neg_peak = m;
        }
    }
    if any_nan {
        // np.max / np.min propagate NaN -> comparison False
        return false;
    }
    neg_peak.abs() > 0.9 * pos_peak.abs()
}

pub struct FixInfo {
    pub inverted: bool,
    pub rpeaks_abs: Vec<usize>,
    pub bandpassed: Vec<f64>,
    pub smoothed: Vec<f64>,
}

/// `fix_inverted_ecg(ecg, fs)`
pub fn fix_inverted_ecg(ecg: &[f64], fs: f64) -> Result<(Vec<f64>, FixInfo)> {
    let ecg_f = bandpass_ecg(ecg, fs)?;
    let (rpeaks, smoothed) = detect_rpeaks_abs(&ecg_f, fs)?;
    let inverted = decide_inversion_from_template(&ecg_f, &rpeaks, fs);
    let fixed: Vec<f64> = if inverted { ecg.iter().map(|v| -v).collect() } else { ecg.to_vec() };
    Ok((fixed, FixInfo { inverted, rpeaks_abs: rpeaks, bandpassed: ecg_f, smoothed }))
}

/// `clean_ecg_high_fidelity(ecg, fs)` (median 20 ms -> Butterworth(2) 0.5-40 Hz filtfilt -> z>5 clipping).
pub fn clean_ecg_high_fidelity(ecg: &[f64], fs: f64) -> Vec<f64> {
    if ecg.is_empty() {
        return vec![];
    }
    let mut mw = (20.0 * fs / 1000.0).round_ties_even() as i64;
    if mw % 2 == 0 {
        mw += 1;
    }
    let mut cleaned = median_filter(ecg, mw.max(3) as usize);
    let nyq = 0.5 * fs;
    let wn = [0.5 / nyq, 40.0 / nyq];
    if check_wn(&wn).is_ok() {
        let (b, a) = butter(2, &wn, "bandpass");
        if let Ok(f) = filtfilt_checked(&b, &a, &cleaned) {
            cleaned = f;
        }
    }
    let mean = np_mean(&cleaned);
    let std = np_std(&cleaned, 0);
    if std > 0.0 {
        let lim = 5.0 * std;
        for v in cleaned.iter_mut() {
            let z = (*v - mean) / std;
            if z.abs() > 5.0 {
                let s = if *v > 0.0 {
                    1.0
                } else if *v < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                *v = s * lim;
            }
        }
    }
    cleaned
}

/// The `log_msg` dict of `detect_rpeaks_robust`.
#[derive(Clone, Debug, serde::Serialize)]
pub struct RpeakLog {
    pub total: usize,
    pub removed: usize,
    pub perc: f64,
    pub info: Vec<String>,
    pub skipped: bool,
}

/// Intermediates of the robust detector (for validation).
#[derive(Default, Clone, Debug)]
pub struct RobustDebug {
    pub xqrs: Vec<usize>,
    pub corrected: Vec<i64>,
    pub unique: Vec<i64>,
}

/// `np.unique(..., return_counts=True)` on f64 (sorted, exact equality).
fn unique_counts(v: &[f64]) -> Vec<(f64, usize)> {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut out: Vec<(f64, usize)> = Vec::new();
    for x in s {
        match out.last_mut() {
            Some((u, c)) if *u == x => *c += 1,
            _ => out.push((x, 1)),
        }
    }
    out
}

/// `detect_rpeaks_robust(ecg_clean, sfreq, return_log=True)`.
/// Any Python exception inside the original is swallowed and yields `([], None)`.
pub fn detect_rpeaks_robust(sig: &[f64], sfreq: f64, dbg: Option<&mut RobustDebug>) -> (Vec<i64>, Option<RpeakLog>) {
    match detect_rpeaks_robust_inner(sig, sfreq, dbg) {
        Ok(r) => r,
        Err(_) => (vec![], None),
    }
}

fn detect_rpeaks_robust_inner(
    sig: &[f64],
    sfreq: f64,
    dbg: Option<&mut RobustDebug>,
) -> Result<(Vec<i64>, Option<RpeakLog>)> {
    let det = xqrs::xqrs_detect(sig, sfreq)?;
    if det.is_empty() {
        // `rpeaks` is unbound -> UnboundLocalError -> except branch
        bail!("UnboundLocalError: rpeaks");
    }
    let corrected = xqrs::correct_peaks(sig, &det, (0.05 * sfreq) as i64, (0.1 * sfreq) as i64)?;
    let mut rpeaks = corrected.clone();
    rpeaks.sort_unstable();
    rpeaks.dedup();
    if let Some(d) = dbg {
        d.xqrs = det.clone();
        d.corrected = corrected;
        d.unique = rpeaks.clone();
    }
    let rsec: Vec<f64> = rpeaks.iter().map(|&r| r as f64 / sfreq).collect();
    let rr: Vec<f64> = rsec.windows(2).map(|w| w[1] - w[0]).collect();
    let mut mask = vec![true; rpeaks.len()];
    let mut info = Vec::new();
    let nrr = rr.len();
    for (val, count) in unique_counts(&rr) {
        if (count as f64) > nrr as f64 * 0.1 {
            let perc = count as f64 / nrr as f64 * 100.0;
            info.push(format!("RR interval {:.3}s appears {} times ({:.1}%)", val, count, perc));
            for (i, &x) in rr.iter().enumerate() {
                if x == val {
                    mask[i + 1] = false;
                }
            }
        }
    }
    let removed = mask.iter().filter(|m| !**m).count();
    let removed_perc = removed as f64 / mask.len() as f64 * 100.0;
    let log = if !info.is_empty() || removed_perc > 0.0 {
        Some(RpeakLog {
            total: mask.len(),
            removed,
            perc: removed_perc,
            info,
            skipped: removed_perc > REPETITIVE_RPEAK_EXCLUDE_PERC,
        })
    } else {
        None
    };
    let kept: Vec<i64> = rpeaks.iter().zip(&mask).filter(|(_, m)| **m).map(|(r, _)| *r).collect();
    let min_dist = (0.4 * sfreq) as i64;
    let mut out: Vec<i64> = Vec::with_capacity(kept.len());
    for &r in &kept {
        match out.last() {
            None => out.push(r),
            Some(&last) => {
                if r - last >= min_dist {
                    out.push(r)
                }
            }
        }
    }
    Ok((out, log))
}
