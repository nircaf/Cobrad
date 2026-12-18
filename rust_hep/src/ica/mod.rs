//! ICA variant of the per-patient HEP worker of `6_hep_group_comparison.py`:
//! `_apply_ica_ecg_removal(raw, patient_id)` and `_process_patient_worker((f, pid, True, group))`.
//!
//! Steps (mne 1.13.2, python-picard 0.8.3, mne_icalabel 0.10.0):
//! 1. ECG channel = first name containing "ecg"/"ekg" (case-insensitive); EEG picks;
//!    `n_components = min(15, n_eeg - 1)`.
//! 2. `raw_filt = raw.copy().filter(1, 100, picks=eeg)`, `set_montage('standard_1020')`,
//!    `set_eeg_reference('average', projection=False)`.
//! 3. `ICA(n_components, method='picard', fit_params=dict(ortho=False, extended=True),
//!    random_state=42, max_iter=500).fit(raw_filt, picks=eeg)` (`fit.rs`, `picard.rs`).
//! 4. `ica.find_bads_ecg(raw, ch_name=ecg, method='correlation')` on the unfiltered raw (`ecg.rs`).
//! 5. `label_components(raw_filt, ica, method='iclabel')` (`iclabel.rs`, `iclabel_net.rs`).
//!    The Python worker then keeps components whose label is in
//!    {'muscle', 'eye', 'heart', 'line_noise', 'channel_noise'}. mne_icalabel's labels are
//!    'muscle artifact', 'eye blink', 'heart beat', 'line noise', 'channel noise', so no label
//!    ever matches and ICLabel never adds an exclusion. This is reproduced as is (the labels and
//!    probabilities are still reported).
//! 6. Fallback: no ECG component -> exclude `argmax(|scores|)`; `ica.apply(raw)` with the union.
//!
//! Any error in steps 1-6 is caught like Python's outer `except`: the raw is returned unchanged.

pub mod ecg;
pub mod fit;
pub mod iclabel;
pub mod iclabel_net;
pub mod picard;
pub mod rng;

use crate::clean::montage;
use crate::hep::{self, HepResult};
use crate::raw::{ChType, Raw};
use anyhow::Result;
pub use fit::IcaFit;
pub use iclabel::{IcLabelFeatures, ICLABEL_CLASSES};
use std::time::Instant;

/// ICA settings of `_apply_ica_ecg_removal`.
pub const ICA_SEED: u32 = 42;
pub const ICA_MAX_ITER: usize = 500;
pub const ICA_MAX_COMPONENTS: usize = 15;

/// What `_apply_ica_ecg_removal` decided, plus the fitted decomposition.
#[derive(Clone, Debug, Default)]
pub struct IcaReport {
    pub patient_id: String,
    /// "picard" (python-picard installed, as in production) — the only method ported.
    pub method: String,
    /// True when `ica.apply` modified the raw.
    pub applied: bool,
    /// Set when ICA was skipped (no ECG channel / fewer than 2 EEG channels).
    pub skipped: Option<String>,
    /// Exception caught by the outer `except` (raw returned unchanged).
    pub error: Option<String>,
    pub ecg_channel: Option<String>,
    /// ICA channels (EEG picks) in order.
    pub ch_names: Vec<String>,
    pub n_components: usize,
    /// MNE `n_iter_` (picard iterations + 1).
    pub n_iter: usize,
    pub converged: bool,
    pub gradient_norm: f64,
    /// `find_bads_ecg` correlation scores (one per component, sorted component order).
    pub ecg_scores: Vec<f64>,
    /// `find_bads_ecg` indices (|z| > 3 outliers, by |score| descending).
    pub ecg_inds: Vec<usize>,
    /// Top-|score| component used when `ecg_inds` is empty.
    pub ecg_fallback: Option<usize>,
    /// ICLabel label / max probability / full probability row per component.
    pub iclabel_labels: Vec<String>,
    pub iclabel_max_proba: Vec<f32>,
    pub iclabel_proba: Vec<[f32; 7]>,
    pub iclabel_inds: Vec<usize>,
    pub iclabel_error: Option<String>,
    /// Components removed by `ica.apply` (sorted).
    pub excluded: Vec<usize>,
    /// The `[ICA] ...` lines Python prints, in order.
    pub messages: Vec<String>,
    pub fit: Option<IcaFit>,
    pub features: Option<IcLabelFeatures>,
    /// Seconds: fit, find_bads_ecg, ICLabel, total.
    pub t_fit: f64,
    pub t_ecg: f64,
    pub t_iclabel: f64,
    pub t_total: f64,
}

fn py_list<T: std::fmt::Display>(v: &[T], np_int: bool) -> String {
    let items: Vec<String> = v.iter().map(|x| if np_int { format!("np.int64({x})") } else { x.to_string() }).collect();
    format!("[{}]", items.join(", "))
}

/// `raw.set_eeg_reference('average', projection=False)` on the given rows.
fn average_reference(data: &mut [Vec<f64>], picks: &[usize]) {
    if picks.is_empty() {
        return;
    }
    let t = data[picks[0]].len();
    let mut refd = vec![0.0; t];
    for &p in picks {
        for (r, v) in refd.iter_mut().zip(&data[p]) {
            *r += v;
        }
    }
    let n = picks.len() as f64;
    for r in refd.iter_mut() {
        *r /= n;
    }
    for &p in picks {
        for (v, r) in data[p].iter_mut().zip(&refd) {
            *v -= r;
        }
    }
}

struct Decision {
    excluded: Vec<usize>,
}

fn run(raw: &Raw, pid: &str, rep: &mut IcaReport) -> Result<Option<Decision>> {
    let t0 = Instant::now();
    let ecg_idx = match hep::epochs::ecg_index(&raw.ch_names) {
        Some(i) => i,
        None => {
            let m = format!("[ICA] No ECG channel found for {pid}, skipping ICA.");
            rep.skipped = Some(m.clone());
            rep.messages.push(m);
            return Ok(None);
        }
    };
    rep.ecg_channel = Some(raw.ch_names[ecg_idx].clone());
    let eeg: Vec<usize> = raw.picks_of(ChType::Eeg);
    if eeg.len() < 2 {
        let m = format!("[ICA] Not enough EEG channels for ICA in {pid}, skipping.");
        rep.skipped = Some(m.clone());
        rep.messages.push(m);
        return Ok(None);
    }
    let n_components = ICA_MAX_COMPONENTS.min(eeg.len() - 1);
    rep.n_components = n_components;
    rep.method = "picard".into();
    // raw_filt: 1-100 Hz on EEG, standard_1020 montage, CAR
    let mut filt = raw.clone();
    filt.filter(Some(1.0), Some(100.0), Some(&eeg))?;
    let is_eeg: Vec<bool> = filt.ch_types.iter().map(|t| *t == ChType::Eeg).collect();
    let pos = montage::set_montage(&filt.ch_names, &is_eeg, None, true)?;
    average_reference(&mut filt.data, &eeg);
    let names: Vec<String> = eeg.iter().map(|&i| raw.ch_names[i].clone()).collect();
    rep.ch_names = names.clone();
    let fdata: Vec<&[f64]> = eeg.iter().map(|&i| filt.data[i].as_slice()).collect();
    let tf = Instant::now();
    let ica = IcaFit::fit(&names, &fdata, n_components, ICA_SEED, ICA_MAX_ITER)?;
    rep.t_fit = tf.elapsed().as_secs_f64();
    rep.n_iter = ica.n_iter;
    rep.converged = ica.picard.converged;
    rep.gradient_norm = ica.picard.gradient_norm;

    // ECG-based detection on the unfiltered raw
    let te = Instant::now();
    let rdata: Vec<&[f64]> = eeg.iter().map(|&i| raw.data[i].as_slice()).collect();
    let sources = ica.transform(&rdata);
    let sc = ecg::find_bads_ecg(&sources, &raw.data[ecg_idx], raw.sfreq)?;
    drop(sources);
    rep.t_ecg = te.elapsed().as_secs_f64();
    rep.ecg_scores = sc.scores.clone();
    rep.ecg_inds = sc.inds.clone();
    rep.messages.push(format!("[ICA] {pid}: ECG-based components: {}", py_list(&sc.inds, true)));

    // ICLabel-based detection
    let ti = Instant::now();
    let ic_pos: Vec<[f64; 3]> = eeg.iter().map(|&i| pos.loc[i]).collect();
    let mut iclabel_inds: Vec<usize> = vec![];
    match iclabel::iclabel_features(&ica, &fdata, &ic_pos, filt.sfreq) {
        Ok(feat) => {
            let proba = iclabel_net::run_iclabel(&feat);
            let mut labels = vec![];
            let mut maxp = vec![];
            for p in &proba {
                // np.argmax (first max)
                let mut best = 0;
                for o in 1..7 {
                    if p[o] > p[best] {
                        best = o;
                    }
                }
                labels.push(ICLABEL_CLASSES[best].to_string());
                maxp.push(p[best]);
            }
            const EXCLUDE: [&str; 5] = ["muscle", "eye", "heart", "line_noise", "channel_noise"];
            let mut failed = None;
            for (idx, lbl) in labels.iter().enumerate() {
                if EXCLUDE.contains(&lbl.as_str()) {
                    // `max(prob)` on a numpy float32 scalar raises in Python -> ICLabel failed.
                    let _ = idx;
                    failed = Some("'numpy.float32' object is not iterable".to_string());
                    break;
                }
            }
            rep.iclabel_labels = labels.clone();
            rep.iclabel_max_proba = maxp;
            rep.iclabel_proba = proba;
            rep.features = Some(feat);
            match failed {
                None => {
                    let sel: Vec<String> = iclabel_inds.iter().map(|&i: &usize| format!("'{}'", labels[i])).collect();
                    rep.messages.push(format!(
                        "[ICA] {pid}: ICLabel-based components: {} (labels: [{}])",
                        py_list(&iclabel_inds, false),
                        sel.join(", ")
                    ));
                }
                Some(e) => {
                    iclabel_inds.clear();
                    rep.iclabel_error = Some(e.clone());
                    rep.messages.push(format!("[ICA] {pid}: ICLabel failed, using ECG-only: {e}"));
                }
            }
        }
        Err(e) => {
            rep.iclabel_error = Some(e.to_string());
            rep.messages.push(format!("[ICA] {pid}: ICLabel failed, using ECG-only: {e}"));
        }
    }
    rep.iclabel_inds = iclabel_inds.clone();
    rep.t_iclabel = ti.elapsed().as_secs_f64();

    // combine
    let mut ecg_inds = sc.inds.clone();
    let mut np_ints = true;
    if ecg_inds.is_empty() && !sc.scores.is_empty() {
        let mut top = 0;
        for (i, s) in sc.scores.iter().enumerate() {
            if s.abs() > sc.scores[top].abs() {
                top = i;
            }
        }
        rep.messages.push(format!(
            "[ICA] {pid}: correlation found no components, using top-scoring fallback: {top} (score={:.4})",
            sc.scores[top]
        ));
        rep.ecg_fallback = Some(top);
        ecg_inds = vec![top];
        np_ints = false;
    }
    let mut excl: Vec<usize> = ecg_inds.iter().chain(iclabel_inds.iter()).copied().collect();
    excl.sort_unstable();
    excl.dedup();
    if !excl.is_empty() {
        rep.messages.push(format!("[ICA] {pid}: removed {} component(s) total: {}", excl.len(), py_list(&excl, np_ints)));
    } else {
        rep.messages.push(format!("[ICA] {pid}: no artifact components identified."));
    }
    rep.excluded = excl.clone();
    rep.fit = Some(ica);
    rep.t_total = t0.elapsed().as_secs_f64();
    Ok(Some(Decision { excluded: excl }))
}

/// `_apply_ica_ecg_removal(raw, patient_id)`: returns the cleaned raw (EEG channels replaced by
/// the ICA reconstruction without the excluded components) and the report. On a skip or an
/// error the input raw is returned unchanged.
pub fn apply_ica_ecg_removal(mut raw: Raw, patient_id: &str) -> (Raw, IcaReport) {
    let mut rep = IcaReport { patient_id: patient_id.to_string(), method: "picard".into(), ..Default::default() };
    let t0 = Instant::now();
    match run(&raw, patient_id, &mut rep) {
        Ok(Some(d)) if !d.excluded.is_empty() => {
            let ica = rep.fit.as_ref().unwrap();
            let eeg: Vec<usize> = raw.picks_of(ChType::Eeg);
            let rows: Vec<&[f64]> = eeg.iter().map(|&i| raw.data[i].as_slice()).collect();
            let cleaned = ica.pick_sources(&rows, &d.excluded);
            for (&i, row) in eeg.iter().zip(cleaned) {
                raw.data[i] = row;
            }
            rep.applied = true;
        }
        Ok(_) => {}
        Err(e) => {
            rep.error = Some(e.to_string());
            rep.messages.push(format!("[ICA] Error during ICA for {patient_id}: {e}"));
        }
    }
    rep.t_total = t0.elapsed().as_secs_f64();
    (raw, rep)
}

/// `_process_patient_worker((f_path, patient_id, True, group))` on a loaded raw, also returning
/// the ICA report (None when `process_file_data` returned None before ICA).
pub fn process_patient_ica_detailed(mut raw: Raw, patient_id: &str) -> Result<(Option<HepResult>, Option<IcaReport>)> {
    hep::drop_non_eeg_channels(&mut raw);
    let fd = match hep::process_file_data(&mut raw, None)? {
        Some(f) => f,
        None => return Ok((None, None)),
    };
    let (mut raw, rep) = apply_ica_ecg_removal(raw, patient_id);
    let out = hep::process_and_invert_hep(&mut raw, &fd.rpeaks, hep::HEP_MINMAX, None)?;
    let res = HepResult {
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
    };
    Ok((Some(res), Some(rep)))
}

/// `_process_patient_worker((f_path, patient_id, True, group))` on an already loaded raw.
/// `Ok(None)`: Python returns None because `process_file_data` returned None; `Err`: the Python
/// worker caught an exception (and returns None).
pub fn process_patient_ica(raw: Raw, patient_id: &str) -> Result<Option<HepResult>> {
    Ok(process_patient_ica_detailed(raw, patient_id)?.0)
}
