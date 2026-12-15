//! Per-patient HEP computation of `6_hep_group_comparison.py`
//! (`_process_patient_worker((f_path, pid, apply_ica=False, group))`, static spectral filter).
//!
//! Pipeline: `drop_non_eeg_channels` -> `process_file_data` (ECG polarity fix, cleaning, WFDB XQRS
//! + correct_peaks R-peaks, cleaned ECG written back into the raw) -> `process_and_invert_hep`
//! (`compute_hep_avg`, `compute_ecg_hep_avg`, R-peak window polarity flip, recomputation).

pub mod ecg;
pub mod epochs;
pub mod flip;
pub mod npops;
pub mod xqrs;

use crate::raw::Raw;
use anyhow::Result;
pub use ecg::RpeakLog;

/// `minmax` used by `process_file_data`.
pub const HEP_MINMAX: (f64, f64) = (-0.3, 0.4);

/// Result tuple of `_process_patient_worker`
/// `(pid, hep_data, times, ch_names, rpeaks, ecg_hep, ecg_ch_names, log_msg, flipped)` plus counts.
#[derive(Clone, Debug)]
pub struct HepResult {
    pub patient_id: String,
    /// n_ch x n_times average in volts; None when no window survived (Python returns None).
    pub hep_data: Option<Vec<Vec<f64>>>,
    pub times: Option<Vec<f64>>,
    pub ch_names: Option<Vec<String>>,
    pub rpeaks: Vec<i64>,
    /// Unique corrected detections before repetitive-RR removal and the 0.4 s min distance.
    pub n_rpeaks_detected: usize,
    /// 1 x n_times ECG average (volts) as returned by pynapple (`perievent.nanmean(axis=1)`).
    pub ecg_hep: Option<Vec<f64>>,
    /// `perievent.t` (not returned by the Python worker, kept for reference).
    pub ecg_times: Option<Vec<f64>>,
    pub ecg_ch_names: Option<Vec<String>>,
    pub log: Option<RpeakLog>,
    pub flipped_channels: Vec<String>,
    /// Number of R-peak windows fully inside the recording (candidate windows).
    pub n_total_windows: usize,
    /// Number of windows kept by `_valid_hep_window_mask`.
    pub n_kept_windows: usize,
    pub sfreq: f64,
}

impl HepResult {
    /// Repetitive-RR log values as (removed, removed_pct, skipped); zeros/false when Python's
    /// `log_msg` is None.
    pub fn rpeak_log_values(&self) -> (usize, f64, bool) {
        match &self.log {
            Some(l) => (l.removed, l.perc, l.skipped),
            None => (0, 0.0, false),
        }
    }
}

/// `drop_non_eeg_channels(raw)`
pub fn drop_non_eeg_channels(raw: &mut Raw) {
    let mut to_drop: Vec<String> =
        ["LOC", "SpO2", "eog"].iter().filter(|c| raw.ch_names.iter().any(|n| n == *c)).map(|c| c.to_string()).collect();
    let prefixes = ["el", "trx", "png", "beat", "pul"];
    for ch in raw.ch_names.clone() {
        let l = ch.to_lowercase();
        if prefixes.iter().any(|p| l.starts_with(p)) && !to_drop.contains(&ch) {
            to_drop.push(ch);
        }
    }
    if !to_drop.is_empty() {
        raw.drop_channels(&to_drop);
    }
}

/// Intermediates of `process_file_data` (for validation).
#[derive(Default, Clone, Debug)]
pub struct FileDataDebug {
    pub ecg_uv: Vec<f64>,
    pub bandpassed: Vec<f64>,
    pub smoothed: Vec<f64>,
    pub abs_rpeaks: Vec<usize>,
    pub inverted: bool,
    pub ecg_clean: Vec<f64>,
    pub robust: ecg::RobustDebug,
}

/// Output of `process_file_data`: R-peaks (sample indices) and the repetitive-RR log.
#[derive(Clone, Debug)]
pub struct FileData {
    pub rpeaks: Vec<i64>,
    /// Unique corrected XQRS detections before the repetitive-RR / 0.4 s filtering.
    pub n_detected: usize,
    pub log: Option<RpeakLog>,
}

/// `process_file_data(raw, pid)`. Writes the cleaned ECG back into `raw` (volts).
/// `Ok(None)`: Python returns None (no ECG / fewer than 2 R-peaks). `Err`: Python raised.
pub fn process_file_data(raw: &mut Raw, dbg: Option<&mut FileDataDebug>) -> Result<Option<FileData>> {
    let sfreq = raw.sfreq;
    let ecg_idx = match epochs::ecg_index(&raw.ch_names) {
        Some(i) => i,
        None => return Ok(None),
    };
    let ecg_uv: Vec<f64> = raw.data[ecg_idx].iter().map(|v| v * 1e6).collect();
    let (fixed, info) = ecg::fix_inverted_ecg(&ecg_uv, sfreq)?;
    let clean = ecg::clean_ecg_high_fidelity(&fixed, sfreq);
    let mut rdbg = ecg::RobustDebug::default();
    let (rpeaks, log) = ecg::detect_rpeaks_robust(&clean, sfreq, Some(&mut rdbg));
    let n_detected = rdbg.unique.len();
    raw.data[ecg_idx] = clean.iter().map(|v| v / 1e6).collect();
    if let Some(d) = dbg {
        d.ecg_uv = ecg_uv;
        d.bandpassed = info.bandpassed;
        d.smoothed = info.smoothed;
        d.abs_rpeaks = info.rpeaks_abs;
        d.inverted = info.inverted;
        d.ecg_clean = clean;
        d.robust = rdbg;
    }
    if rpeaks.len() < 2 {
        return Ok(None);
    }
    Ok(Some(FileData { rpeaks, n_detected, log }))
}

/// Per-channel flip diagnostics of the last run.
#[derive(Clone, Debug, Default)]
pub struct InvertDebug {
    pub hep_before_flip: Option<Vec<Vec<f64>>>,
    pub keep_mask: Vec<bool>,
    pub flip_info: Vec<(String, Option<flip::FlipInfo>)>,
}

/// Output of `process_and_invert_hep`.
pub struct InvertOut {
    pub hep: epochs::HepAvg,
    pub ecg: epochs::EcgHep,
    pub flipped: Vec<String>,
}

/// `process_and_invert_hep(raw, rpeaks, sfreq, minmax, ...)`; flips `raw` channels in place.
pub fn process_and_invert_hep(
    raw: &mut Raw,
    rpeaks: &[i64],
    minmax: (f64, f64),
    dbg: Option<&mut InvertDebug>,
) -> Result<InvertOut> {
    let sfreq = raw.sfreq;
    let mut hep = epochs::compute_hep_avg(raw, rpeaks, sfreq, minmax);
    let mut ecg = epochs::compute_ecg_hep_avg(raw, rpeaks, sfreq, minmax)?;
    let mut d = InvertDebug { keep_mask: hep.keep_mask.clone(), hep_before_flip: hep.mean.clone(), ..Default::default() };
    let mean = match &hep.mean {
        Some(m) => m.clone(),
        None => {
            if let Some(o) = dbg {
                *o = d;
            }
            return Ok(InvertOut { hep, ecg, flipped: vec![] });
        }
    };
    let times = hep.times.clone().unwrap();
    let names = hep.ch_names.clone().unwrap();
    let cand = flip::flip_candidate_indices(&names);
    let mut flipped = Vec::new();
    for idx in cand {
        if idx >= mean.len() || mean[idx].is_empty() {
            continue;
        }
        let (f, info) = flip::should_flip_eeg_around_r_peak(&mean[idx], &times);
        d.flip_info.push((names[idx].clone(), info));
        if f {
            if let Some(ri) = raw.idx(&names[idx]) {
                for v in raw.data[ri].iter_mut() {
                    *v = -*v;
                }
                flipped.push(names[idx].clone());
            }
        }
    }
    if !flipped.is_empty() {
        hep = epochs::compute_hep_avg(raw, rpeaks, sfreq, minmax);
        ecg = epochs::compute_ecg_hep_avg(raw, rpeaks, sfreq, minmax)?;
    }
    if let Some(o) = dbg {
        *o = d;
    }
    Ok(InvertOut { hep, ecg, flipped })
}

/// Full worker. `Ok(None)` = `process_file_data` returned None; `Err` = the Python worker caught an
/// exception (it also returns None).
pub fn process_patient_detailed(
    mut raw: Raw,
    patient_id: &str,
    fdbg: Option<&mut FileDataDebug>,
    idbg: Option<&mut InvertDebug>,
) -> Result<Option<HepResult>> {
    drop_non_eeg_channels(&mut raw);
    let fd = match process_file_data(&mut raw, fdbg)? {
        Some(f) => f,
        None => return Ok(None),
    };
    let out = process_and_invert_hep(&mut raw, &fd.rpeaks, HEP_MINMAX, idbg)?;
    Ok(Some(HepResult {
        patient_id: patient_id.to_string(),
        hep_data: out.hep.mean,
        times: out.hep.times,
        ch_names: out.hep.ch_names,
        rpeaks: fd.rpeaks,
        n_rpeaks_detected: fd.n_detected,
        ecg_hep: out.ecg.mean,
        ecg_times: out.ecg.times,
        ecg_ch_names: out.ecg.ch_names,
        log: fd.log,
        flipped_channels: out.flipped,
        n_total_windows: out.hep.n_valid_windows,
        n_kept_windows: out.hep.n_kept_windows,
        sfreq: raw.sfreq,
    }))
}

/// `_process_patient_worker((f_path, patient_id, False, group))` on an already loaded raw.
/// Returns None exactly when the Python worker returns None.
pub fn process_patient(raw: Raw, patient_id: &str) -> Option<HepResult> {
    match process_patient_detailed(raw, patient_id, None, None) {
        Ok(r) => r,
        Err(_) => None,
    }
}
