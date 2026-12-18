//! Port of `edf_cleaning.clean_mne_raw(raw, filename)` (resample, filter, montage,
//! standardisation, PyPREP bad-channel repair, PREP robust reference, AutoReject epoch rejection).
//!
//! Library internals reproduced: MNE 1.13.2 (set_montage, spherical-spline interpolation,
//! fit_sphere_to_headshape, spectrum_fit notch, welch PSD), PyPREP 0.9.0 (NoisyChannels,
//! RANSAC, Reference, PrepPipeline), autoreject 0.5.2 (thresholds with StratifiedShuffleSplit +
//! Bayesian optimisation, consensus/n_interpolate KFold grid search), scikit-learn split logic
//! and numpy's legacy MT19937 RandomState.
//!
//! Reproducibility (validated with `clean_check` against Python dumps, see `rust_hep/validation`):
//! continuous outputs agree to ~1e-12 relative and every discrete decision (bad channels per
//! detector, robust-reference outcome, AutoReject consensus / n_interpolate / bad epochs) is
//! identical. Not bit-reproducible by construction:
//! * RANSAC subsets: Python draws them from numpy's unseeded global RNG (`ransac.rs`); Rust uses
//!   `CleanOptions::ransac_seed`, matching Python whenever its RNG is seeded the same way.
//! * AutoReject `bayes_opt` proposals: the GP is numerically singular (cond ~1e11), so proposals
//!   depend on LAPACK rounding. With `COBRAD_SCIPY_OPENBLAS` / `COBRAD_NUMPY_OPENBLAS` set
//!   (`blas.rs`) the same OpenBLAS routines are used and traces match except where ~1e-15 input
//!   differences flip a near-tie; the chosen thresholds agree to ~1e-12 either way.

pub mod autoreject;
pub mod blas;
pub mod interp;
pub mod linalg;
pub mod linenoise;
pub mod montage;
pub mod noisy;
pub mod np;
pub mod prep;
pub mod psd;
pub mod ransac;
pub mod rng;

use crate::channels::{detect_line_frequency, rename_channels};
use crate::raw::{arange, ChType, Raw};
use anyhow::{bail, Result};
use montage::{set_montage, ChanPos};
use noisy::{find_all_bads, NoisyInput, NoisyResult};
use std::collections::BTreeSet;

/// `eeg_list` of edf_cleaning.py (case-insensitive EEG name list used for the type mapping).
pub const EEG_LIST: &[&str] = &[
    "Fp1", "Fp2", "Fpz", "F3", "F4", "F7", "F8", "Fz", "C3", "C4", "Cz", "T3", "T4", "T5", "T6", "T7", "T8", "P7", "P8",
    "P3", "P4", "Pz", "O1", "O2", "Oz", "A1", "A2", "M1", "M2", "AFp1", "AFp2", "AF3", "AF4", "AF7", "AF8", "AFz",
    "FC1", "FC2", "FC3", "FC4", "FC5", "FC6", "FCz", "FT7", "FT8", "FT9", "FT10", "CP1", "CP2", "CP3", "CP4", "CP5",
    "CP6", "CPz", "TP7", "TP8", "TP9", "TP10", "PO1", "PO2", "PO3", "PO4", "PO7", "PO8", "POz",
];

#[derive(Clone, Debug)]
pub struct CleanOptions {
    /// Seed of the MT19937 stream used by RANSAC in fix_bad_eeg_channels (Python uses numpy's
    /// unseeded global RandomState there, see `ransac.rs`).
    pub ransac_seed: u32,
    /// Keep copies of intermediate signals in the report (for validation).
    pub keep_intermediates: bool,
    /// Keep only the AutoReject input (`ar_in`, needed by the per-epoch QC table).
    pub keep_ar_input: bool,
}

impl Default for CleanOptions {
    fn default() -> Self {
        CleanOptions { ransac_seed: 0, keep_intermediates: false, keep_ar_input: false }
    }
}

/// Intermediates of one clean_mne_raw call (for validation against the Python dumps).
#[derive(Clone, Debug, Default)]
pub struct CleanReport {
    pub line_freq: f64,
    pub eeg_names: Vec<String>,
    pub eeg_loc: Vec<[f64; 3]>,
    pub fixbad_in: Vec<Vec<f64>>,
    pub fixbad_noisy: Option<NoisyResult>,
    pub fixbad_noisy_error: Option<String>,
    pub fixbad_bad_stat: Vec<String>,
    /// robust z-scores (0.6745 (x - median) / MAD) of per-channel std / peak-to-peak used for
    /// `fixbad_bad_stat` (|z| > 5), in `eeg_names` order
    pub fixbad_std_z: Vec<f64>,
    pub fixbad_ptp_z: Vec<f64>,
    pub fixbad_bads: Vec<String>,
    pub fixbad_interp_error: Option<String>,
    pub fixbad_out: Vec<Vec<f64>>,
    pub prep: prep::PrepReport,
    pub prep_error: Option<String>,
    pub ar_in: Vec<Vec<f64>>,
    pub ar: autoreject::ArReport,
    pub timings: Vec<(String, f64)>,
}

/// `edf_cleaning.clean_mne_raw(raw, filename)`; Ok(None) where Python returns None.
pub fn clean_mne_raw(raw: Raw, filename: &str) -> Result<Option<Raw>> {
    clean_mne_raw_with(raw, filename, &CleanOptions::default(), &mut CleanReport::default())
}

fn robust_z(x: &[f64]) -> Vec<f64> {
    let med = np::median(x);
    let dev: Vec<f64> = x.iter().map(|v| (v - med).abs()).collect();
    let mad = np::median(&dev) + 1e-12;
    x.iter().map(|v| 0.6745 * (v - med) / mad).collect()
}

/// `fix_bad_eeg_channels(raw)` on the EEG-typed channels -> (EEG data, EEG names, positions, bads)
fn fix_bad_eeg_channels(
    raw: &Raw,
    pos_all: &ChanPos,
    opts: &CleanOptions,
    rep: &mut CleanReport,
) -> Result<(Vec<Vec<f64>>, Vec<String>, ChanPos, Vec<String>)> {
    let eeg_picks = raw.picks_of(ChType::Eeg);
    if eeg_picks.is_empty() {
        bail!("No EEG channels found.");
    }
    let names: Vec<String> = eeg_picks.iter().map(|&i| raw.ch_names[i].clone()).collect();
    let data: Vec<Vec<f64>> = eeg_picks.iter().map(|&i| raw.data[i].clone()).collect();
    let pos = set_montage(&names, &vec![true; names.len()], Some(&pos_all.pick(&eeg_picks)), false)?;
    let use_ransac = names.len() >= 16;
    if !use_ransac {
        println!(
            "[fix_bad_eeg_channels] Only {} EEG channels — RANSAC disabled (requires 16+). Using non-RANSAC detection.",
            names.len()
        );
    }
    let mut rng = rng::RandomState::new(opts.ransac_seed);
    let nc = find_all_bads(
        &NoisyInput { data: &data, names: &names, sfreq: raw.sfreq, bads_manual: &[], pos: &pos.loc, do_detrend: true },
        use_ransac,
        Some(&mut rng),
    );
    let bad_pyprep: BTreeSet<String> = match nc {
        Ok(r) => {
            let s = r.all();
            rep.fixbad_noisy = Some(r);
            s
        }
        Err(e) => {
            let msg = e.to_string();
            if msg.starts_with("OSError") {
                return Err(e);
            }
            println!("[fix_bad_eeg_channels] PyPREP bad-channel detection error: {msg}. Continuing with amplitude checks only.");
            rep.fixbad_noisy_error = Some(msg);
            BTreeSet::new()
        }
    };
    let stds: Vec<f64> = data.iter().map(|x| np::np_std(x, 0)).collect();
    let ptps: Vec<f64> = data.iter().map(|x| np::ptp(x)).collect();
    let (zs, zp) = (robust_z(&stds), robust_z(&ptps));
    let mut bad_stat = BTreeSet::new();
    for i in 0..names.len() {
        if zs[i].abs() > 5.0 || zp[i].abs() > 5.0 {
            bad_stat.insert(names[i].clone());
        }
    }
    rep.fixbad_bad_stat = bad_stat.iter().cloned().collect();
    rep.fixbad_std_z = zs.clone();
    rep.fixbad_ptp_z = zp.clone();
    let bad_all: Vec<String> = bad_pyprep.union(&bad_stat).filter(|c| names.contains(c)).cloned().collect();
    let mut out = data;
    if let Err(e) = interp::interpolate_bads_raw(&mut out, &names, &vec![true; names.len()], &bad_all, &pos) {
        println!("[fix_bad_eeg_channels] Interpolation skipped: {e}. Returning EEG with bad-channel labels only.");
        rep.fixbad_interp_error = Some(e.to_string());
    }
    Ok((out, names, pos, bad_all))
}

/// `interpolate_nans(signal)` for (channels x times).
fn interpolate_nans(sig: &mut [Vec<f64>]) {
    for row in sig.iter_mut() {
        if !row.iter().any(|v| v.is_nan()) {
            continue;
        }
        let valid: Vec<usize> = (0..row.len()).filter(|&i| !row[i].is_nan()).collect();
        if valid.len() < 2 {
            for v in row.iter_mut() {
                if v.is_nan() {
                    *v = 0.0;
                }
            }
        } else {
            let xp: Vec<f64> = valid.iter().map(|&i| i as f64).collect();
            let fp: Vec<f64> = valid.iter().map(|&i| row[i]).collect();
            let x: Vec<f64> = (0..row.len()).map(|i| i as f64).collect();
            *row = crate::dsp::numeric::interp(&x, &xp, &fp);
        }
    }
}

pub fn clean_mne_raw_with(mut raw: Raw, filename: &str, opts: &CleanOptions, rep: &mut CleanReport) -> Result<Option<Raw>> {
    use std::time::Instant;
    let t0 = Instant::now();
    let tick = |rep: &mut CleanReport, name: &str, t: &mut Instant| {
        rep.timings.push((name.to_string(), t.elapsed().as_secs_f64()));
        *t = Instant::now();
    };
    let mut t = Instant::now();
    rename_channels(&mut raw)?;
    raw.resample(256.0);
    let nyq = raw.sfreq / 2.0;
    let picks = raw.picks_of(ChType::Eeg);
    if picks.is_empty() {
        println!("No EEG channels found after picking. Skipping this file.");
        return Ok(None);
    }
    raw.filter(Some(0.5), Some(nyq - 0.1), Some(&picks))?;
    raw.notch_filter(&arange(50.0, nyq, 50.0), Some(&picks))?;
    // compute_psd(tmax=30) with MNE's default n_fft=2048 raises on shorter data
    let n30 = (((30.0 * raw.sfreq).round_ties_even() as usize) + 1).min(raw.n_times());
    if n30 < 2048 {
        bail!("ValueError: If n_per_seg is None n_fft is not allowed to be > n_times (detect_line_frequency: {n30} samples)");
    }
    let line_freq = detect_line_frequency(&raw);
    rep.line_freq = line_freq;
    tick(rep, "resample+filter+notch", &mut t);
    // channel-type mapping
    let eeg_lower: Vec<String> = EEG_LIST.iter().map(|s| s.to_lowercase()).collect();
    for i in 0..raw.n_channels() {
        let l = raw.ch_names[i].to_lowercase();
        raw.ch_types[i] = if eeg_lower.contains(&l) {
            ChType::Eeg
        } else if l.contains("ecg") {
            ChType::Ecg
        } else if l.contains("emg") {
            ChType::Emg
        } else if l.contains("eog") {
            ChType::Eog
        } else {
            ChType::Misc
        };
    }
    let is_eeg: Vec<bool> = raw.ch_types.iter().map(|t| *t == ChType::Eeg).collect();
    let pos_all = set_montage(&raw.ch_names, &is_eeg, None, false)?;
    // standardise EEG rows
    for i in 0..raw.n_channels() {
        if !is_eeg[i] {
            continue;
        }
        let x = &raw.data[i];
        let mut sd = np::np_std(x, 0);
        if sd == 0.0 {
            sd = 1.0;
        }
        let m = np::np_mean(x);
        raw.data[i] = x.iter().map(|v| ((v - m) / sd) * 1e-5).collect();
    }
    let non_eeg: Vec<usize> = (0..raw.n_channels())
        .filter(|&i| matches!(raw.ch_types[i], ChType::Ecg | ChType::Emg | ChType::Eog | ChType::Misc | ChType::Stim))
        .collect();
    let non_eeg_raw = if non_eeg.is_empty() { None } else { Some(raw.pick(&non_eeg)) };
    if let Some(r) = &non_eeg_raw {
        println!("[clean_mne_raw] Preserving {} non-EEG channel(s): {:?}", non_eeg.len(), r.ch_names);
    }
    if opts.keep_intermediates {
        rep.fixbad_in = raw.data.clone();
    }

    // ---- fix_bad_eeg_channels
    let (eeg, names, pos, bads) = fix_bad_eeg_channels(&raw, &pos_all, opts, rep)?;
    rep.eeg_names = names.clone();
    rep.eeg_loc = pos.loc.clone();
    rep.fixbad_bads = bads.clone();
    if opts.keep_intermediates {
        rep.fixbad_out = eeg.clone();
    }
    tick(rep, "fix_bad_eeg_channels", &mut t);

    // ---- PrepPipeline (exceptions are caught by clean_mne_raw)
    let line_freqs = arange(line_freq, nyq, line_freq);
    let (mut data, eeg_bads) = match prep::prep_pipeline(&eeg, &names, raw.sfreq, &line_freqs, &mut rep.prep) {
        Ok(o) => (o.data, o.bads),
        Err(e) => {
            println!("[clean_mne_raw] PrepPipeline failed ({e}), continuing without PREP re-referencing.");
            rep.prep_error = Some(e.to_string());
            (eeg, vec![])
        }
    };
    tick(rep, "PrepPipeline", &mut t);
    // raw.interpolate_bads() (not caught)
    let pos_eeg = set_montage(&names, &vec![true; names.len()], Some(&pos), false)?;
    interp::interpolate_bads_raw(&mut data, &names, &vec![true; names.len()], &eeg_bads, &pos_eeg)?;
    if opts.keep_intermediates || opts.keep_ar_input {
        rep.ar_in = data.clone();
    }

    // ---- apply_autoreject_to_signal
    let pos3: Vec<[f64; 3]> = pos_eeg.loc.clone();
    let bad_epochs = autoreject::autoreject_bad_epochs(&data, &names, &pos3, raw.sfreq, &mut rep.ar)?;
    let spe = (2.0 * raw.sfreq).round_ties_even() as usize;
    let n_times = data[0].len();
    let mut cleaned = data;
    for (e, &b) in bad_epochs.iter().enumerate() {
        if !b {
            continue;
        }
        let start = e * spe;
        let stop = n_times.min(start + spe);
        for row in cleaned.iter_mut() {
            for v in row[start..stop].iter_mut() {
                *v = f64::NAN;
            }
        }
    }
    interpolate_nans(&mut cleaned);
    println!(
        "[{filename}] AutoReject marked {} bad epochs using {} EEG channels.",
        bad_epochs.iter().filter(|b| **b).count(),
        names.len()
    );
    tick(rep, "AutoReject", &mut t);

    // ---- re-attach non-EEG channels
    let mut out = Raw { data: cleaned, ch_names: names.clone(), ch_types: vec![ChType::Eeg; names.len()], sfreq: raw.sfreq };
    if let Some(ne) = non_eeg_raw {
        let n = out.n_times();
        for (i, row) in ne.data.into_iter().enumerate() {
            let mut r = row;
            r.resize(n, 0.0);
            out.add_channel(&ne.ch_names[i], ne.ch_types[i], r);
        }
        println!("[clean_mne_raw] Re-added non-EEG channels. Final channels: {:?}", out.ch_names);
    }
    rep.timings.push(("total".into(), t0.elapsed().as_secs_f64()));
    Ok(Some(out))
}
