//! Thin adapter between the orchestration (pipeline.rs) and the three ported processing stages
//! (YASA staging + segment choice, clean_mne_raw, HEP extraction).

use crate::raw::Raw;
use anyhow::{bail, Result};

/// Outcome of one staging candidate electrode (for the per-electrode log lines).
#[derive(Clone, Debug)]
pub struct Candidate {
    pub electrode: String,
    pub n_stage_epochs: usize,
    pub lon_start: Option<usize>,
    pub lon_len: usize,
    pub error: Option<String>,
}

pub struct StagingOk {
    pub electrode: String,
    pub raw_staged: Raw,
    pub preds: Vec<String>,
    /// Candidate segments in seconds (before "longest, capped to 1200 s").
    pub segments: Vec<(f64, f64)>,
    pub lon_len: usize,
}

pub struct Staging {
    pub candidates: Vec<String>,
    pub results: Vec<Candidate>,
    pub eog_name: Option<String>,
    pub emg_name: Option<String>,
    pub selected: Option<StagingOk>,
    /// Full staging outcome (raw_staged moved into `selected`); used for the hypnogram tables.
    pub outcome: crate::yasa::StagingOutcome,
}

/// HEP outputs of one cleaned segment (6_hep_group_comparison._process_patient_worker).
#[derive(Clone, Debug, Default)]
pub struct HepOut {
    pub sfreq: f64,
    pub times: Vec<f64>,
    pub ch_names: Vec<String>,
    pub hep: Vec<Vec<f64>>,
    pub flipped: Vec<String>,
    pub ecg_ch_names: Vec<String>,
    pub ecg_times: Vec<f64>,
    pub ecg_hep: Vec<Vec<f64>>,
    pub rpeaks: Vec<i64>,
    pub rpeaks_detected: i64,
    pub rpeaks_removed: i64,
    pub rpeaks_removed_pct: f64,
    pub rpeak_log_skipped: bool,
    pub n_windows_total: i64,
    pub n_windows_kept: i64,
}

pub fn stage(raw: Raw, stage: &str, n1_duration_min: u32) -> Result<Staging> {
    let mut o = crate::yasa::stage_and_select_owned(raw, stage, n1_duration_min)?;
    let results = o
        .results
        .iter()
        .map(|r| Candidate {
            electrode: r.electrode.clone(),
            n_stage_epochs: r.n_stage_epochs(),
            lon_start: r.longest_start,
            lon_len: r.longest_len,
            error: r.error.clone(),
        })
        .collect();
    let selected = match (o.chosen.clone(), o.raw_staged.take()) {
        (Some(e), Some(raw_staged)) => Some(StagingOk {
            electrode: e,
            lon_len: o.chosen_lon_len().unwrap_or(0),
            segments: o.stage_segments_f64(),
            preds: o.predicted_stages.as_ref().map(|p| crate::yasa::stages_to_strings(p)).unwrap_or_default(),
            raw_staged,
        }),
        _ => None,
    };
    Ok(Staging { candidates: o.candidates.clone(), results, eog_name: o.eog_name.clone(), emg_name: o.emg_name.clone(), selected, outcome: o })
}

pub fn clean(raw: Raw, filename: &str) -> Result<Option<Raw>> {
    crate::clean::clean_mne_raw(raw, filename)
}

/// `clean` that also returns the cleaning report (bad channels, PREP, AutoReject) for the QC tables.
pub fn clean_with_report(raw: Raw, filename: &str) -> (Result<Option<Raw>>, crate::clean::CleanReport) {
    let mut rep = crate::clean::CleanReport::default();
    let opts = crate::clean::CleanOptions { keep_ar_input: true, ..Default::default() };
    let r = crate::clean::clean_mne_raw_with(raw, filename, &opts, &mut rep);
    (r, rep)
}

pub fn hep(raw: Raw, patient_id: &str) -> Result<Option<HepOut>> {
    match crate::hep::process_patient_detailed(raw, patient_id, None, None) {
        Ok(Some(r)) => Ok(Some(hep_out(r))),
        Ok(None) => Ok(None),
        Err(e) => bail!("{e}"),
    }
}

/// HEP worker with `apply_ica=True` (ICA ECG-artifact removal + ICLabel before HEP averaging).
pub fn hep_ica(raw: Raw, patient_id: &str) -> Result<(Option<HepOut>, Option<crate::ica::IcaReport>)> {
    match crate::ica::process_patient_ica_detailed(raw, patient_id) {
        Ok((r, rep)) => Ok((r.map(hep_out), rep)),
        Err(e) => bail!("{e}"),
    }
}

fn hep_out(r: crate::hep::HepResult) -> HepOut {
    let (removed, pct, skipped) = r.rpeak_log_values();
    HepOut {
        sfreq: r.sfreq,
        times: r.times.unwrap_or_default(),
        ch_names: r.ch_names.unwrap_or_default(),
        hep: r.hep_data.unwrap_or_default(),
        flipped: r.flipped_channels,
        ecg_ch_names: vec![r.ecg_ch_names.as_ref().and_then(|v| v.first().cloned()).unwrap_or_else(|| "ECG".into())],
        ecg_times: r.ecg_times.unwrap_or_default(),
        ecg_hep: r.ecg_hep.map(|v| vec![v]).unwrap_or_default(),
        rpeaks: r.rpeaks,
        rpeaks_detected: r.n_rpeaks_detected as i64,
        rpeaks_removed: removed as i64,
        rpeaks_removed_pct: pct,
        rpeak_log_skipped: skipped,
        n_windows_total: r.n_total_windows as i64,
        n_windows_kept: r.n_kept_windows as i64,
    }
}
