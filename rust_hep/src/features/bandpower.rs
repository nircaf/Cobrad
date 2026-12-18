//! Per-epoch EEG spectral features of the cleaned stage segment.
//!
//! For every non-overlapping 30 s epoch (a trailing partial epoch is dropped) and every EEG
//! channel:
//! * band power exactly as yasa 0.6.5 `bandpower(data_uV, sf, win_sec=4, relative=...)`: Welch PSD
//!   (`scipy.signal.welch`, Hamming window, nperseg = int(4*sf), 50 % overlap, constant detrend,
//!   **median** averaging), frequencies restricted to [0.5, 40] Hz, Simpson integration with
//!   `dx = FreqRes`, band masks `b0 <= f <= b1` (inclusive at both ends, so neighbouring bands share
//!   their edge bin), relative power = band / `TotalAbsPow` (Simpson over 0.5-40 Hz);
//!   data in µV as yasa reads an MNE Raw (`get_data(units='uV')`), so absolute powers are µV²;
//! * spectral entropy = `antropy.spectral_entropy(x, sf, method='welch', nperseg=int(4*sf),
//!   normalize=True)` (Hann window, mean averaging, normalised by log2(n_freqs));
//! * Hjorth parameters = `antropy.hjorth_params(x)` (mobility and complexity per sample, sf=None)
//!   plus the activity `np.var(x)` (µV²);
//! * 1/f aperiodic fit: ordinary least squares of log10(PSD) on log10(f) over 2 <= f <= 40 Hz of
//!   the yasa Welch PSD above (`np.polyfit(log10 f, log10 psd, 1)`); `aperiodic_slope` is the
//!   fitted slope (negative of the 1/f exponent), `aperiodic_offset` the intercept
//!   (log10 µV²/Hz at 1 Hz), `aperiodic_r2` the coefficient of determination.

use crate::dsp::numeric::{np_mean, np_sum, np_var};
use crate::features::hrv::{linfit, welch_full};
use crate::features::research_table::{rep, Col, Table};
use crate::raw::{ChType, Raw};
use crate::yasa::ops::simpson;
use anyhow::Result;
use rayon::prelude::*;
use std::path::Path;

pub const BANDS: [(f64, f64, &str); 6] =
    [(0.5, 4.0, "delta"), (4.0, 8.0, "theta"), (8.0, 12.0, "alpha"), (12.0, 16.0, "sigma"), (16.0, 30.0, "beta"), (30.0, 40.0, "gamma")];

pub const EPOCH_SEC: f64 = 30.0;
pub const SLOPE_FMIN: f64 = 2.0;
pub const SLOPE_FMAX: f64 = 40.0;

/// Features of one (epoch, channel).
#[derive(Clone, Debug, Default)]
pub struct EpochFeatures {
    /// absolute band power (µV²), BANDS order
    pub abs: [f64; 6],
    /// relative band power (fraction of TotalAbsPow)
    pub rel: [f64; 6],
    pub total_abs_pow: f64,
    pub freq_res: f64,
    pub spectral_entropy: f64,
    pub hjorth_activity: f64,
    pub hjorth_mobility: f64,
    pub hjorth_complexity: f64,
    pub aperiodic_slope: f64,
    pub aperiodic_offset: f64,
    pub aperiodic_r2: f64,
}

/// `yasa.bandpower_from_psd` on one PSD row -> (abs per band, total, freq_res).
pub fn yasa_bandpower_from_psd(freqs: &[f64], psd: &[f64]) -> ([f64; 6], f64, f64) {
    let fmin = BANDS.iter().map(|b| b.0).fold(f64::INFINITY, f64::min);
    let fmax = BANDS.iter().map(|b| b.1).fold(f64::NEG_INFINITY, f64::max);
    let good: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] >= fmin && freqs[i] <= fmax).collect();
    let f: Vec<f64> = good.iter().map(|&i| freqs[i]).collect();
    let p: Vec<f64> = good.iter().map(|&i| psd[i]).collect();
    let res = f[1] - f[0];
    let total = simpson(&p, res);
    let mut bp = [0.0; 6];
    for (k, (b0, b1, _)) in BANDS.iter().enumerate() {
        let pb: Vec<f64> = (0..f.len()).filter(|&i| f[i] >= *b0 && f[i] <= *b1).map(|i| p[i]).collect();
        bp[k] = simpson(&pb, res);
    }
    (bp, total, res)
}

/// `antropy.spectral_entropy(x, sf, method='welch', nperseg, normalize=True)`
pub fn spectral_entropy(x: &[f64], sf: f64, nperseg: usize) -> f64 {
    let nperseg = nperseg.min(x.len());
    let (_, psd) = welch_full(x, sf, "hann", nperseg, nperseg / 2, nperseg, true, false);
    let s = np_sum(&psd);
    let ln2 = 2f64.ln();
    let xl: Vec<f64> = psd
        .iter()
        .map(|p| {
            let v = p / s;
            if v > 0.0 {
                v * v.ln() / ln2
            } else if v == 0.0 {
                0.0
            } else {
                f64::NAN
            }
        })
        .collect();
    let se = -np_sum(&xl);
    se / (psd.len() as f64).log2()
}

/// `antropy.hjorth_params(x)` -> (activity = var(x), mobility, complexity).
pub fn hjorth(x: &[f64]) -> (f64, f64, f64) {
    let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let ddx: Vec<f64> = dx.windows(2).map(|w| w[1] - w[0]).collect();
    let xv = np_var(x, 0);
    let dv = np_var(&dx, 0);
    let ddv = np_var(&ddx, 0);
    let mob = (dv / xv).sqrt();
    let com = (ddv / dv).sqrt() / mob;
    (xv, mob, com)
}

/// Aperiodic log-log fit -> (slope, offset, r2).
pub fn aperiodic_fit(freqs: &[f64], psd: &[f64]) -> (f64, f64, f64) {
    let idx: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] >= SLOPE_FMIN && freqs[i] <= SLOPE_FMAX && psd[i] > 0.0).collect();
    if idx.len() < 2 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let lx: Vec<f64> = idx.iter().map(|&i| freqs[i].log10()).collect();
    let ly: Vec<f64> = idx.iter().map(|&i| psd[i].log10()).collect();
    let (b, a) = linfit(&lx, &ly);
    let ym = np_mean(&ly);
    let ss_res: Vec<f64> = lx.iter().zip(&ly).map(|(x, y)| (y - (b * x + a)).powi(2)).collect();
    let ss_tot: Vec<f64> = ly.iter().map(|y| (y - ym).powi(2)).collect();
    (b, a, 1.0 - np_sum(&ss_res) / np_sum(&ss_tot))
}

/// All features of one epoch of one channel (`x` in µV).
pub fn epoch_features(x: &[f64], sf: f64) -> EpochFeatures {
    let win = (4.0 * sf) as usize;
    let nper = win.min(x.len());
    let (freqs, psd) = welch_full(x, sf, "hamming", nper, nper / 2, nper, true, true);
    let (abs, total, res) = yasa_bandpower_from_psd(&freqs, &psd);
    let mut rel = [0.0; 6];
    for k in 0..6 {
        rel[k] = abs[k] / total;
    }
    let (act, mob, com) = hjorth(x);
    let (slope, off, r2) = aperiodic_fit(&freqs, &psd);
    EpochFeatures {
        abs,
        rel,
        total_abs_pow: total,
        freq_res: res,
        spectral_entropy: spectral_entropy(x, sf, win),
        hjorth_activity: act,
        hjorth_mobility: mob,
        hjorth_complexity: com,
        aperiodic_slope: slope,
        aperiodic_offset: off,
        aperiodic_r2: r2,
    }
}

/// Per-epoch features of all EEG channels of a segment.
#[derive(Clone, Debug, Default)]
pub struct SegmentBandpower {
    pub sfreq: f64,
    pub channels: Vec<String>,
    pub n_epochs: usize,
    /// start of the segment in the recording (s), from the segment metadata
    /// `cobrad.segment_start_s` (NaN when unknown); gives `onset_recording_s`
    pub segment_start_s: f64,
    /// feats[epoch][channel]
    pub feats: Vec<Vec<EpochFeatures>>,
}

/// Compute per-epoch features for every EEG channel of `raw` (volts; converted to µV).
pub fn segment_bandpower(raw: &Raw) -> SegmentBandpower {
    let picks: Vec<usize> = (0..raw.ch_names.len()).filter(|&i| raw.ch_types[i] == ChType::Eeg).collect();
    let sf = raw.sfreq;
    let spe = (EPOCH_SEC * sf).round() as usize;
    let n_times = raw.data.first().map_or(0, |d| d.len());
    let n_epochs = if spe == 0 { 0 } else { n_times / spe };
    let uv: Vec<Vec<f64>> = picks.iter().map(|&i| raw.data[i].iter().map(|v| v * 1e6).collect()).collect();
    let feats: Vec<Vec<EpochFeatures>> =
        (0..n_epochs).into_par_iter().map(|e| uv.iter().map(|x| epoch_features(&x[e * spe..(e + 1) * spe], sf)).collect()).collect();
    SegmentBandpower { sfreq: sf, channels: picks.iter().map(|&i| raw.ch_names[i].clone()).collect(), n_epochs, segment_start_s: f64::NAN, feats }
}

/// [`segment_bandpower`] of a segment Parquet written by the pipeline (`output::write_segment`),
/// with `segment_start_s` taken from its metadata.
pub fn segment_bandpower_file(path: &Path) -> Result<SegmentBandpower> {
    let (raw, kv) = crate::output::read_segment(path)?;
    let mut sb = segment_bandpower(&raw);
    sb.segment_start_s = kv.get("cobrad.segment_start_s").and_then(|v| v.parse().ok()).unwrap_or(f64::NAN);
    Ok(sb)
}

type Getter = fn(&EpochFeatures) -> f64;

fn feature_columns() -> Vec<(String, &'static str, Getter)> {
    let mut v: Vec<(String, &'static str, Getter)> = vec![];
    let abs_g: [Getter; 6] = [|f| f.abs[0], |f| f.abs[1], |f| f.abs[2], |f| f.abs[3], |f| f.abs[4], |f| f.abs[5]];
    let rel_g: [Getter; 6] = [|f| f.rel[0], |f| f.rel[1], |f| f.rel[2], |f| f.rel[3], |f| f.rel[4], |f| f.rel[5]];
    for (k, b) in BANDS.iter().enumerate() {
        v.push((format!("abs_{}", b.2), "uV^2", abs_g[k]));
    }
    for (k, b) in BANDS.iter().enumerate() {
        v.push((format!("rel_{}", b.2), "fraction of TotalAbsPow", rel_g[k]));
    }
    v.push(("TotalAbsPow".into(), "uV^2", |f| f.total_abs_pow));
    v.push(("FreqRes".into(), "Hz", |f| f.freq_res));
    v.push(("spectral_entropy".into(), "normalised (0-1)", |f| f.spectral_entropy));
    v.push(("hjorth_activity".into(), "uV^2", |f| f.hjorth_activity));
    v.push(("hjorth_mobility".into(), "1/sample", |f| f.hjorth_mobility));
    v.push(("hjorth_complexity".into(), "1", |f| f.hjorth_complexity));
    v.push(("aperiodic_slope".into(), "log10(uV^2/Hz)/log10(Hz)", |f| f.aperiodic_slope));
    v.push(("aperiodic_offset".into(), "log10(uV^2/Hz)", |f| f.aperiodic_offset));
    v.push(("aperiodic_r2".into(), "1", |f| f.aperiodic_r2));
    v
}

/// Long table: one row per (epoch, channel).
pub fn epochs_table(project: &str, stage: &str, pid: &str, sb: &SegmentBandpower) -> Table {
    let n = sb.n_epochs * sb.channels.len();
    let mut t = Table::new("Per-epoch (30 s) EEG band power (yasa.bandpower), spectral entropy, Hjorth, 1/f slope");
    t.push("project", "", Col::Str(rep(project, n)));
    t.push("stage", "", Col::Str(rep(stage, n)));
    t.push("patient_id", "", Col::Str(rep(pid, n)));
    let mut ep = vec![];
    let mut ch = vec![];
    let mut on = vec![];
    for e in 0..sb.n_epochs {
        for c in &sb.channels {
            ep.push(e as i64);
            ch.push(c.clone());
            on.push(e as f64 * EPOCH_SEC);
        }
    }
    t.push("epoch", "index", Col::I64(ep));
    let onr: Vec<f64> = on.iter().map(|o| o + sb.segment_start_s).collect();
    t.push("onset_s", "s (from segment start)", Col::F64(on));
    t.push("onset_recording_s", "s (from recording start)", Col::F64N(onr));
    t.push("channel", "", Col::Str(ch));
    for (name, unit, g) in feature_columns() {
        let v: Vec<f64> = sb.feats.iter().flat_map(|row| row.iter().map(g)).collect();
        t.push(&name, unit, Col::F64N(v));
    }
    t
}

/// Whole-segment summary: one row per channel, mean over epochs (NaN-ignoring) of every feature.
pub fn summary_table(project: &str, stage: &str, pid: &str, sb: &SegmentBandpower) -> Table {
    let n = sb.channels.len();
    let mut t = Table::new("Per-channel mean over 30 s epochs of the per-epoch spectral features");
    t.push("project", "", Col::Str(rep(project, n)));
    t.push("stage", "", Col::Str(rep(stage, n)));
    t.push("patient_id", "", Col::Str(rep(pid, n)));
    t.push("channel", "", Col::Str(sb.channels.clone()));
    t.push("n_epochs", "count", Col::I64(vec![sb.n_epochs as i64; n]));
    for (name, unit, g) in feature_columns() {
        let v: Vec<f64> = (0..n)
            .map(|c| {
                let col: Vec<f64> = sb.feats.iter().map(|row| g(&row[c])).filter(|v| !v.is_nan()).collect();
                if col.is_empty() {
                    f64::NAN
                } else {
                    np_mean(&col)
                }
            })
            .collect();
        t.push(&format!("mean_{name}"), unit, Col::F64N(v));
    }
    t
}

pub fn write_bandpower(dir_epochs: &Path, dir_summary: &Path, project: &str, stage: &str, pid: &str, sb: &SegmentBandpower) -> Result<()> {
    epochs_table(project, stage, pid, sb).write(dir_epochs, &[])?;
    summary_table(project, stage, pid, sb).write(dir_summary, &[])
}
