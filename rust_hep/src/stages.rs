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
    let _ = (raw, stage, n1_duration_min);
    bail!("YASA staging not wired yet")
}

pub fn clean(raw: Raw, filename: &str) -> Result<Option<Raw>> {
    let _ = (raw, filename);
    bail!("clean_mne_raw not wired yet")
}

pub fn hep(raw: Raw, patient_id: &str) -> Result<Option<HepOut>> {
    let _ = (raw, patient_id);
    bail!("HEP not wired yet")
}
