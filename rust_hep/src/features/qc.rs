//! Cleaning QC tables from a [`crate::clean::CleanReport`] (`clean_mne_raw_with`).
//!
//! * Per channel (EEG channels entering `fix_bad_eeg_channels`, `CleanReport::eeg_names` order):
//!   the PyPREP NoisyChannels flags of the first detection call (`fixbad_*`: nan, flat, deviation,
//!   hf_noise, correlation, SNR, dropout, psd, ransac) and its continuous scores (robust deviation
//!   z, HF-noise z, fraction of bad correlation windows, PSD z, RANSAC bad-window fraction), the
//!   robust z-scores of std / peak-to-peak and the resulting amplitude flag (|z| > 5), whether the
//!   channel was interpolated by `fix_bad_eeg_channels`, the PREP outcome (robust-reference bad
//!   set, bad before interpolation, interpolated, still noisy = re-interpolated by
//!   `raw.interpolate_bads()` afterwards), and the AutoReject threshold and per-channel counts.
//! * Per AutoReject epoch (2 s fixed-length epochs of the data entering AutoReject): the bad-epoch
//!   mask, the number of channels whose peak-to-peak exceeds their threshold, and the number of
//!   channels AutoReject's reject log would interpolate (`min(n_over, n_interpolate)`, labels == 2).
//!   NOTE: `clean_mne_raw` only uses the bad-epoch mask (bad epochs are set to NaN and linearly
//!   interpolated in time); channel interpolation inside good epochs is *not* applied to the
//!   output. The ptp-based columns need `CleanOptions::keep_intermediates` (`ar_in`), else null.
//! * Summary: one row with the counts / durations.

use crate::clean::np::ptp;
use crate::clean::CleanReport;
use crate::features::research_table::{rep, Col, Table};
use anyhow::Result;
use std::collections::BTreeSet;
use std::path::Path;

pub const DETECTORS: [&str; 9] =
    ["bad_by_nan", "bad_by_flat", "bad_by_deviation", "bad_by_hf_noise", "bad_by_correlation", "bad_by_SNR", "bad_by_dropout", "bad_by_psd", "bad_by_ransac"];

#[derive(Clone, Debug, Default)]
pub struct ChannelQc {
    pub name: String,
    pub ch_type: String,
    /// fix_bad NoisyChannels flags in DETECTORS order (None when detection raised)
    pub detector_flags: Option<[bool; 9]>,
    pub deviation_z: f64,
    pub hf_noise_z: f64,
    pub correlation_bad_frac: f64,
    pub psd_z: f64,
    pub ransac_bad_frac: f64,
    pub std_robust_z: f64,
    pub ptp_robust_z: f64,
    pub bad_by_amplitude_stat: bool,
    pub bad_fixbad: bool,
    pub interpolated_fixbad: bool,
    pub prep_robust_reference_bad: bool,
    pub prep_bad_before_interpolation: bool,
    pub prep_interpolated: bool,
    pub prep_still_noisy: bool,
    pub ar_threshold_v: f64,
    pub ar_n_epochs_over_threshold: Option<i64>,
    pub ar_n_epochs_interpolated: Option<i64>,
}

#[derive(Clone, Debug, Default)]
pub struct EpochQc {
    pub epoch: i64,
    pub onset_s: f64,
    pub bad: bool,
    pub n_channels_over_threshold: Option<i64>,
    pub n_channels_interpolated_ar: Option<i64>,
    pub channels_over_threshold: Option<String>,
    pub channels_interpolated_ar: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct QcSummary {
    pub line_freq: f64,
    pub n_eeg_channels: i64,
    pub n_bad_channels_fixbad: i64,
    pub n_bad_channels_prep: i64,
    /// union of fix_bad interpolated, PREP interpolated and PREP still-noisy channels
    pub n_bad_channels: i64,
    pub bad_channels: String,
    pub prep_iterations: i64,
    pub prep_error: Option<String>,
    pub noisy_error: Option<String>,
    pub fixbad_interp_error: Option<String>,
    pub ar_consensus: f64,
    pub ar_n_interpolate: i64,
    pub n_ar_epochs: i64,
    pub n_bad_epochs: i64,
    pub pct_rejected: f64,
    /// seconds of data replaced by temporal interpolation (bad AutoReject epochs)
    pub rejected_s: f64,
    /// original segment duration minus cleaned duration (the pipeline's "Snipped" value)
    pub snipped_s: f64,
}

#[derive(Clone, Debug, Default)]
pub struct CleanQc {
    pub channels: Vec<ChannelQc>,
    pub epochs: Vec<EpochQc>,
    pub summary: QcSummary,
}

/// AutoReject epoch starts / length as in `autoreject_bad_epochs` (`make_fixed_length_epochs(duration=2)`).
fn ar_epochs(n_times: usize, sfreq: f64) -> (Vec<usize>, usize) {
    let dur = (sfreq * 2.0).round_ties_even() as usize;
    if n_times < dur {
        return (vec![], 0);
    }
    let stop = n_times - dur;
    let mut starts = vec![];
    let mut k = 0usize;
    loop {
        let v = k as f64 * sfreq * 2.0;
        if v >= (stop + 1) as f64 {
            break;
        }
        starts.push(v as usize);
        k += 1;
    }
    let ep_len = ((2.0 - 1.0 / sfreq) * sfreq).round_ties_even() as usize + 1;
    (starts, ep_len)
}

/// Build the QC tables. `sfreq` is the cleaning rate (256 Hz); `original_s` / `cleaned_s` are the
/// segment durations before / after cleaning (for `snipped_s`, NaN if unknown).
pub fn clean_qc(r: &CleanReport, sfreq: f64, original_s: f64, cleaned_s: f64) -> CleanQc {
    let names = &r.eeg_names;
    let nch = names.len();
    let set = |v: &[String]| -> BTreeSet<String> { v.iter().cloned().collect() };
    let fixbad = set(&r.fixbad_bads);
    let stat = set(&r.fixbad_bad_stat);
    let robust = set(&r.prep.robust_bad_all);
    let before = set(&r.prep.bad_before_interpolation);
    let interp = set(&r.prep.interpolated_channels);
    let still = set(&r.prep.still_noisy_channels);
    let ar = &r.ar;
    let n_interp = ar.n_interpolate;

    // ---- AutoReject per-epoch votes
    let have_ar = !r.ar_in.is_empty() && !ar.threshes.is_empty() && r.ar_in.len() == ar.threshes.len();
    let (starts, ep_len) = if !r.ar_in.is_empty() { ar_epochs(r.ar_in[0].len(), sfreq) } else { (vec![], 0) };
    let n_ep = if have_ar { starts.len() } else { ar.bad_epochs.len() };
    // labels[e][c]: 0 good, 1 over threshold, 2 interpolated
    let mut labels: Vec<Vec<u8>> = vec![];
    if have_ar {
        for &s in &starts {
            let peaks: Vec<f64> = r.ar_in.iter().map(|row| ptp(&row[s..s + ep_len])).collect();
            let mut lab: Vec<u8> = (0..nch).map(|c| u8::from(peaks[c] > ar.threshes[c])).collect();
            let nb = lab.iter().filter(|&&v| v == 1).count();
            if nb > 0 {
                if nb <= n_interp {
                    for v in lab.iter_mut() {
                        if *v == 1 {
                            *v = 2;
                        }
                    }
                } else {
                    let mut order: Vec<usize> = (0..nch).filter(|&c| lab[c] == 1).collect();
                    order.sort_by(|&a, &b| peaks[b].partial_cmp(&peaks[a]).unwrap());
                    for &c in order.iter().take(n_interp) {
                        lab[c] = 2;
                    }
                }
            }
            labels.push(lab);
        }
    }
    let mut epochs = vec![];
    for e in 0..n_ep {
        let bad = ar.bad_epochs.get(e).copied().unwrap_or(false);
        let (no, ni, lo, li) = if have_ar {
            let l = &labels[e];
            let over: Vec<String> = (0..nch).filter(|&c| l[c] >= 1).map(|c| names[c].clone()).collect();
            let int: Vec<String> = (0..nch).filter(|&c| l[c] == 2).map(|c| names[c].clone()).collect();
            (Some(over.len() as i64), Some(int.len() as i64), Some(over.join(",")), Some(int.join(",")))
        } else {
            (None, None, None, None)
        };
        epochs.push(EpochQc {
            epoch: e as i64,
            onset_s: e as f64 * 2.0,
            bad,
            n_channels_over_threshold: no,
            n_channels_interpolated_ar: ni,
            channels_over_threshold: lo,
            channels_interpolated_ar: li,
        });
    }

    // ---- channels
    let nr = r.fixbad_noisy.as_ref();
    let mut channels = vec![];
    for (c, n) in names.iter().enumerate() {
        let flags = nr.map(|nr| {
            let lists = [
                &nr.bad_by_nan,
                &nr.bad_by_flat,
                &nr.bad_by_deviation,
                &nr.bad_by_hf_noise,
                &nr.bad_by_correlation,
                &nr.bad_by_snr,
                &nr.bad_by_dropout,
                &nr.bad_by_psd,
                &nr.bad_by_ransac,
            ];
            let mut f = [false; 9];
            for (k, l) in lists.iter().enumerate() {
                f[k] = l.contains(n);
            }
            f
        });
        let pick = |v: Option<&Vec<f64>>| v.and_then(|v| v.get(c).copied()).unwrap_or(f64::NAN);
        let (n_over, n_int) = if have_ar {
            (
                Some(labels.iter().filter(|l| l[c] >= 1).count() as i64),
                Some(labels.iter().filter(|l| l[c] == 2).count() as i64),
            )
        } else {
            (None, None)
        };
        channels.push(ChannelQc {
            name: n.clone(),
            ch_type: "eeg".into(),
            detector_flags: flags,
            deviation_z: pick(nr.map(|x| &x.deviation_z)),
            hf_noise_z: pick(nr.map(|x| &x.hf_z)),
            correlation_bad_frac: pick(nr.map(|x| &x.corr_bad_frac)),
            psd_z: pick(nr.map(|x| &x.psd_z)),
            ransac_bad_frac: pick(nr.and_then(|x| x.ransac_frac.as_ref())),
            std_robust_z: r.fixbad_std_z.get(c).copied().unwrap_or(f64::NAN),
            ptp_robust_z: r.fixbad_ptp_z.get(c).copied().unwrap_or(f64::NAN),
            bad_by_amplitude_stat: stat.contains(n),
            bad_fixbad: fixbad.contains(n),
            interpolated_fixbad: fixbad.contains(n) && r.fixbad_interp_error.is_none(),
            prep_robust_reference_bad: robust.contains(n),
            prep_bad_before_interpolation: before.contains(n),
            prep_interpolated: interp.contains(n),
            prep_still_noisy: still.contains(n),
            ar_threshold_v: ar.threshes.get(c).copied().unwrap_or(f64::NAN),
            ar_n_epochs_over_threshold: n_over,
            ar_n_epochs_interpolated: n_int,
        });
    }

    // ---- summary
    let mut all_bad: BTreeSet<String> = fixbad.clone();
    all_bad.extend(interp.iter().cloned());
    all_bad.extend(still.iter().cloned());
    let n_bad_ep = ar.bad_epochs.iter().filter(|b| **b).count();
    let spe = (2.0 * sfreq).round_ties_even() as usize;
    let n_times = r.ar_in.first().map(|v| v.len());
    let rejected_samples: usize = ar
        .bad_epochs
        .iter()
        .enumerate()
        .filter(|(_, b)| **b)
        .map(|(e, _)| {
            let s = e * spe;
            match n_times {
                Some(n) => n.min(s + spe).saturating_sub(s),
                None => spe,
            }
        })
        .sum();
    let summary = QcSummary {
        line_freq: r.line_freq,
        n_eeg_channels: nch as i64,
        n_bad_channels_fixbad: fixbad.len() as i64,
        n_bad_channels_prep: interp.len() as i64,
        n_bad_channels: all_bad.len() as i64,
        bad_channels: all_bad.iter().cloned().collect::<Vec<_>>().join(","),
        prep_iterations: r.prep.iterations as i64,
        prep_error: r.prep_error.clone(),
        noisy_error: r.fixbad_noisy_error.clone(),
        fixbad_interp_error: r.fixbad_interp_error.clone(),
        ar_consensus: ar.consensus,
        ar_n_interpolate: n_interp as i64,
        n_ar_epochs: ar.bad_epochs.len() as i64,
        n_bad_epochs: n_bad_ep as i64,
        pct_rejected: if ar.bad_epochs.is_empty() { f64::NAN } else { n_bad_ep as f64 / ar.bad_epochs.len() as f64 * 100.0 },
        rejected_s: rejected_samples as f64 / sfreq,
        snipped_s: original_s - cleaned_s,
    };
    CleanQc { channels, epochs, summary }
}

pub fn channels_table(project: &str, stage: &str, pid: &str, q: &CleanQc) -> Table {
    let n = q.channels.len();
    let ch = &q.channels;
    let mut t = Table::new("Per-channel cleaning QC (PyPREP NoisyChannels, amplitude robust z, PREP, AutoReject)");
    t.push("project", "", Col::Str(rep(project, n)));
    t.push("stage", "", Col::Str(rep(stage, n)));
    t.push("patient_id", "", Col::Str(rep(pid, n)));
    t.push("channel", "", Col::Str(ch.iter().map(|c| c.name.clone()).collect()));
    t.push("ch_type", "", Col::Str(ch.iter().map(|c| c.ch_type.clone()).collect()));
    for (k, d) in DETECTORS.iter().enumerate() {
        // fixbad_<detector>_bad; false when NoisyChannels raised (see summary.noisy_error)
        let name = format!("fixbad_{}_bad", d.trim_start_matches("bad_by_").to_lowercase());
        t.push(&name, "", Col::Bool(ch.iter().map(|c| c.detector_flags.is_some_and(|f| f[k])).collect()));
    }
    t.push("deviation_z", "robust z", Col::F64N(ch.iter().map(|c| c.deviation_z).collect()));
    t.push("hf_noise_z", "robust z", Col::F64N(ch.iter().map(|c| c.hf_noise_z).collect()));
    t.push("correlation_bad_frac", "fraction of 1 s windows", Col::F64N(ch.iter().map(|c| c.correlation_bad_frac).collect()));
    t.push("psd_z", "robust z", Col::F64N(ch.iter().map(|c| c.psd_z).collect()));
    t.push("ransac_bad_frac", "fraction of windows", Col::F64N(ch.iter().map(|c| c.ransac_bad_frac).collect()));
    t.push("std_robust_z", "robust z", Col::F64N(ch.iter().map(|c| c.std_robust_z).collect()));
    t.push("ptp_robust_z", "robust z", Col::F64N(ch.iter().map(|c| c.ptp_robust_z).collect()));
    t.push("bad_by_amplitude_stat", "", Col::Bool(ch.iter().map(|c| c.bad_by_amplitude_stat).collect()));
    t.push("bad_fixbad", "", Col::Bool(ch.iter().map(|c| c.bad_fixbad).collect()));
    t.push("interpolated_fixbad", "", Col::Bool(ch.iter().map(|c| c.interpolated_fixbad).collect()));
    t.push("prep_robust_reference_bad", "", Col::Bool(ch.iter().map(|c| c.prep_robust_reference_bad).collect()));
    t.push("prep_bad_before_interpolation", "", Col::Bool(ch.iter().map(|c| c.prep_bad_before_interpolation).collect()));
    t.push("prep_interpolated", "", Col::Bool(ch.iter().map(|c| c.prep_interpolated).collect()));
    t.push("prep_still_noisy", "", Col::Bool(ch.iter().map(|c| c.prep_still_noisy).collect()));
    t.push("ar_threshold_v", "V (peak-to-peak)", Col::F64N(ch.iter().map(|c| c.ar_threshold_v).collect()));
    t.push("ar_n_epochs_over_threshold", "count", Col::I64N(ch.iter().map(|c| c.ar_n_epochs_over_threshold).collect()));
    t.push("ar_n_epochs_interpolated", "count", Col::I64N(ch.iter().map(|c| c.ar_n_epochs_interpolated).collect()));
    t
}

pub fn epochs_table(project: &str, stage: &str, pid: &str, q: &CleanQc) -> Table {
    let n = q.epochs.len();
    let e = &q.epochs;
    let mut t = Table::new("Per AutoReject epoch (2 s) QC: bad-epoch mask and channel votes");
    t.push("project", "", Col::Str(rep(project, n)));
    t.push("stage", "", Col::Str(rep(stage, n)));
    t.push("patient_id", "", Col::Str(rep(pid, n)));
    t.push("epoch", "index", Col::I64(e.iter().map(|x| x.epoch).collect()));
    t.push("onset_s", "s (from segment start)", Col::F64(e.iter().map(|x| x.onset_s).collect()));
    t.push("duration_s", "s", Col::F64(vec![2.0; n]));
    t.push("bad", "", Col::Bool(e.iter().map(|x| x.bad).collect()));
    t.push("n_channels_over_threshold", "count", Col::I64N(e.iter().map(|x| x.n_channels_over_threshold).collect()));
    t.push("n_channels_interpolated_ar", "count", Col::I64N(e.iter().map(|x| x.n_channels_interpolated_ar).collect()));
    t.push("channels_over_threshold", "comma-separated", Col::StrN(e.iter().map(|x| x.channels_over_threshold.clone()).collect()));
    t.push("channels_interpolated_ar", "comma-separated", Col::StrN(e.iter().map(|x| x.channels_interpolated_ar.clone()).collect()));
    t
}

pub fn summary_table(project: &str, stage: &str, pid: &str, q: &CleanQc) -> Table {
    let s = &q.summary;
    let mut t = Table::new("Cleaning QC summary per patient-stage");
    t.push("project", "", Col::Str(vec![project.into()]));
    t.push("stage", "", Col::Str(vec![stage.into()]));
    t.push("patient_id", "", Col::Str(vec![pid.into()]));
    t.push("line_freq", "Hz", Col::F64(vec![s.line_freq]));
    t.push("n_eeg_channels", "count", Col::I64(vec![s.n_eeg_channels]));
    t.push("n_bad_channels_fixbad", "count", Col::I64(vec![s.n_bad_channels_fixbad]));
    t.push("n_bad_channels_prep", "count", Col::I64(vec![s.n_bad_channels_prep]));
    t.push("n_bad_channels", "count", Col::I64(vec![s.n_bad_channels]));
    t.push("bad_channels", "comma-separated", Col::Str(vec![s.bad_channels.clone()]));
    t.push("prep_iterations", "count", Col::I64(vec![s.prep_iterations]));
    t.push("prep_error", "", Col::StrN(vec![s.prep_error.clone()]));
    t.push("noisy_error", "", Col::StrN(vec![s.noisy_error.clone()]));
    t.push("fixbad_interp_error", "", Col::StrN(vec![s.fixbad_interp_error.clone()]));
    t.push("ar_consensus", "fraction of channels", Col::F64(vec![s.ar_consensus]));
    t.push("ar_n_interpolate", "count", Col::I64(vec![s.ar_n_interpolate]));
    t.push("n_ar_epochs", "count", Col::I64(vec![s.n_ar_epochs]));
    t.push("n_bad_epochs", "count", Col::I64(vec![s.n_bad_epochs]));
    t.push("pct_rejected", "%", Col::F64N(vec![s.pct_rejected]));
    t.push("rejected_s", "s", Col::F64(vec![s.rejected_s]));
    t.push("snipped_s", "s", Col::F64N(vec![s.snipped_s]));
    t
}

pub fn write_qc(dir: &Path, project: &str, stage: &str, pid: &str, q: &CleanQc) -> Result<()> {
    channels_table(project, stage, pid, q).write(&dir.join(format!("{pid}_qc_channels.parquet")), &[])?;
    epochs_table(project, stage, pid, q).write(&dir.join(format!("{pid}_qc_epochs.parquet")), &[])?;
    summary_table(project, stage, pid, q).write(&dir.join(format!("{pid}_qc_summary.parquet")), &[])
}
