//! Port of `HEP_parquet_generation.compute_brain_heart_coupling` (EEG network metrics and HRV
//! Poincaré indices over sliding windows, averaged across the stage segments of one patient).
//!
//! Per segment (`raw`):
//! 1. `sfreq = int(raw.info['sfreq'])`; the first channel whose lower-cased name contains `ecg`
//!    or `ekg` is the ECG (none: the segment is skipped).
//! 2. `_ensure_finite_1d(_interpolate_nans_1d(ecg))`, `clean_ecg_signal` (Butterworth(4)
//!    0.5-40 Hz band-pass, `filtfilt`), `_ensure_finite_1d` again.
//! 3. `nk.ecg_process` -> `ECG_Clean`, `ECG_Quality`; if it raises, `nk.ecg_clean` with quality 1.
//! 4. `filter_by_ecg_quality` (samples with quality <= 0.5 linearly interpolated from the others),
//!    then `nk.ecg_peaks` (neurokit method, no artefact correction) -> R-peaks.
//! 5. EEG channels in the order of the config's `eeg_channels` (none: skipped).
//! 6. Windows of `int(15 * sfreq)` samples every `int(step_sec * sfreq)` samples,
//!    `n_windows = max(int((n - w) / step) + 1, 0)` (so a segment slightly shorter than 15 s still
//!    gets one truncated window). Per window and band: `compute_network_features`; per window:
//!    SD1 = `std(diff(ibi)) / sqrt(2)`, SD2 = `sqrt(max(0, 2 std(ibi)^2 - 0.5 std(diff(ibi))^2))`
//!    from the R-peaks with `t0 <= r/sfreq <= t1` (NaN with fewer than 3 peaks).
//! 7. Windows with NaN SD1/SD2 are dropped; one table per band.
//!
//! Across segments, per band: rows are aligned by position (after the NaN filtering), padded with
//! NaN to the longest table, `np.nanmean` over segments where at least `n_files / 2` segments have a
//! value, and rows that are NaN in every column are dropped.
//!
//! Python quirks kept on purpose:
//! * `eff, clu, mod, ass = compute_network_features(...)` unpacks a function that *returns*
//!   `(efficiency, clustering, assortativity, modularity)`: the `Modularity` column holds the degree
//!   assortativity and the `Assortativity` column holds the label-propagation modularity.
//! * The column order of the averaged DataFrame is `list(set(columns))`, i.e. it depends on
//!   `PYTHONHASHSEED` (string hashing is randomised per process). The Rust tables use the fixed
//!   order of [`COLUMNS`] (the order of the per-file DataFrame constructor) plus `window_start_s`.
//!
//! `window_start_s` is an addition: the start (seconds from the segment start) of the window a row
//! comes from, taken from the first segment that has that row (rows are aligned by position across
//! segments, so with several segments the start times of the other segments may differ).

use super::network::network_features_multi;
use super::nk;
use crate::channels::CONFIG;
use crate::dsp::numeric::{interp, np_std};
use crate::hep::npops::nanmean;
use crate::raw::Raw;
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// `utils.eeg_utils.power_bands` (insertion order).
pub const BANDS: [(&str, f64, f64); 5] =
    [("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 12.0), ("beta", 12.0, 30.0), ("gamma", 30.0, 100.0)];

/// Fixed column order of the output tables (Python's order is `list(set(...))`, hash dependent).
pub const COLUMNS: [&str; 6] = ["Efficiency", "Clustering", "Modularity", "Assortativity", "Vagal_SD1", "Sympathetic_SD2"];

/// One averaged per-band table.
#[derive(Clone, Debug, Default)]
pub struct BandTable {
    /// rows of the 6 [`COLUMNS`]
    pub rows: Vec<[f64; 6]>,
    /// start of the window of each row in seconds (see module docs)
    pub window_start_s: Vec<f64>,
}

impl BandTable {
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }
    pub fn row(&self, i: usize) -> Vec<f64> {
        self.rows[i].to_vec()
    }
    pub fn column(&self, name: &str) -> Option<Vec<f64>> {
        let k = COLUMNS.iter().position(|c| *c == name)?;
        Some(self.rows.iter().map(|r| r[k]).collect())
    }
}

/// Per-segment intermediates (for validation).
#[derive(Clone, Debug, Default)]
pub struct BhDebug {
    /// `Some("no_ecg" | "no_eeg")` when the segment was skipped
    pub skipped: Option<String>,
    pub ecg_filt: Vec<f64>,
    pub fallback: bool,
    pub nk_clean: Vec<f64>,
    pub quality: Vec<f64>,
    pub rpeaks_process: Vec<i64>,
    pub ecg_quality_filtered: Vec<f64>,
    pub rpeaks: Vec<i64>,
    /// per window: SD1, SD2, then (Efficiency, Clustering, Modularity, Assortativity) per band, with
    /// Python's column semantics (see module docs)
    pub windows: Vec<Vec<f64>>,
}

/// `_interpolate_nans_1d(arr)`
pub fn interpolate_nans_1d(arr: &[f64]) -> Vec<f64> {
    if !arr.iter().any(|v| v.is_nan()) {
        return arr.to_vec();
    }
    let good: Vec<usize> = (0..arr.len()).filter(|&i| !arr[i].is_nan()).collect();
    if good.is_empty() {
        return vec![0.0; arr.len()];
    }
    let xp: Vec<f64> = good.iter().map(|&i| i as f64).collect();
    let fp: Vec<f64> = good.iter().map(|&i| arr[i]).collect();
    let bad: Vec<usize> = (0..arr.len()).filter(|&i| arr[i].is_nan()).collect();
    let xb: Vec<f64> = bad.iter().map(|&i| i as f64).collect();
    let vals = interp(&xb, &xp, &fp);
    let mut out = arr.to_vec();
    for (k, &i) in bad.iter().enumerate() {
        out[i] = vals[k];
    }
    out
}

/// `_ensure_finite_1d(arr)`
pub fn ensure_finite_1d(arr: &[f64]) -> Vec<f64> {
    let a: Vec<f64> = arr.iter().map(|&v| if v.is_finite() { v } else { f64::NAN }).collect();
    let mut a = interpolate_nans_1d(&a);
    if a.iter().any(|v| !v.is_finite()) {
        let mut m = nanmean(&a);
        if !m.is_finite() {
            m = 0.0;
        }
        for v in a.iter_mut() {
            if !v.is_finite() {
                *v = m;
            }
        }
    }
    a
}

/// `clean_ecg_signal(ecg, sfreq, 0.5, 40, 4)`: Butterworth band-pass + `filtfilt`.
pub fn clean_ecg_signal(x: &[f64], sfreq: i64) -> Result<Vec<f64>> {
    let nyq = 0.5 * sfreq as f64;
    let wn = [0.5 / nyq, 40.0 / nyq];
    if wn.iter().any(|&w| !(w > 0.0 && w < 1.0)) {
        bail!("Digital filter critical frequencies must be 0 < Wn < 1");
    }
    let (b, a) = nk::butter_ba(4, &wn, "bandpass");
    nk::filtfilt_ba(&b, &a, x)
}

/// `filter_by_ecg_quality(ecg_clean, data_all, ecg_quality, threshold=0.5)[0]`
pub fn filter_by_ecg_quality(clean: &[f64], quality: &[f64], threshold: f64) -> Result<Vec<f64>> {
    let mask: Vec<bool> = quality.iter().map(|&q| q > threshold).collect();
    if mask.iter().all(|&m| m) {
        return Ok(clean.to_vec());
    }
    let good: Vec<usize> = (0..mask.len()).filter(|&i| mask[i]).collect();
    if good.is_empty() {
        bail!("array of sample points is empty");
    }
    let xp: Vec<f64> = good.iter().map(|&i| i as f64).collect();
    let fp: Vec<f64> = good.iter().map(|&i| clean[i]).collect();
    let bad: Vec<usize> = (0..mask.len()).filter(|&i| !mask[i]).collect();
    let xb: Vec<f64> = bad.iter().map(|&i| i as f64).collect();
    let vals = interp(&xb, &xp, &fp);
    let mut out = clean.to_vec();
    for (k, &i) in bad.iter().enumerate() {
        out[i] = vals[k];
    }
    Ok(out)
}

/// SD1 / SD2 of the R-peaks inside `[t0, t1]` (seconds); NaN with fewer than 3 peaks.
fn sd1_sd2(rpeaks: &[i64], r_times: &[f64], sfreq: i64, t0: f64, t1: f64) -> (f64, f64) {
    let idx: Vec<usize> = (0..r_times.len()).filter(|&i| r_times[i] >= t0 && r_times[i] <= t1).collect();
    if idx.len() <= 2 {
        return (f64::NAN, f64::NAN);
    }
    let sr = sfreq as f64;
    let ibi: Vec<f64> = idx.windows(2).map(|w| (rpeaks[w[1]] - rpeaks[w[0]]) as f64 / sr).collect();
    let dibi: Vec<f64> = ibi.windows(2).map(|w| w[1] - w[0]).collect();
    let sd_d = np_std(&dibi, 0);
    let sd_i = np_std(&ibi, 0);
    let sd1 = sd_d / 2f64.sqrt();
    let v = 2.0 * nk::c_pow(sd_i, 2.0) - 0.5 * nk::c_pow(sd_d, 2.0); // numpy scalar `**` calls pow()
    let sd2 = if v > 0.0 { v.sqrt() } else { 0.0 };
    (sd1, sd2)
}

/// Per-file band rows before averaging: (window start sample, [6 columns]).
type FileRows = Vec<(usize, [f64; 6])>;

fn process_file(raw: &Raw, step_sec: f64, dbg: Option<&mut BhDebug>) -> Result<(i64, Option<[FileRows; 5]>)> {
    let mut local = BhDebug::default();
    let sfreq = raw.sfreq as i64; // int(raw.info['sfreq'])
    let ecg_idx = raw.ch_names.iter().position(|c| {
        let l = c.to_lowercase();
        l.contains("ecg") || l.contains("ekg")
    });
    let finish = |local: BhDebug, dbg: Option<&mut BhDebug>| {
        if let Some(d) = dbg {
            *d = local;
        }
    };
    let Some(ecg_idx) = ecg_idx else {
        local.skipped = Some("no_ecg".into());
        finish(local, dbg);
        return Ok((sfreq, None));
    };
    let ecg = ensure_finite_1d(&interpolate_nans_1d(&raw.data[ecg_idx]));
    let filt = clean_ecg_signal(&ecg, sfreq)?;
    let filt = ensure_finite_1d(&interpolate_nans_1d(&filt));
    let (clean, quality, rp_proc, fallback) = match nk::ecg_process(&filt, sfreq) {
        Ok(p) => (p.clean, p.quality, p.rpeaks, false),
        Err(_) => {
            let c = nk::ecg_clean(&filt, sfreq)?;
            let q = vec![1.0; c.len()];
            (c, q, vec![], true)
        }
    };
    local.ecg_filt = filt;
    local.fallback = fallback;
    local.nk_clean = clean;
    local.quality = quality;
    local.rpeaks_process = rp_proc;
    // keep the intermediates in the debug record even when a later step raises
    let ecg_q = match filter_by_ecg_quality(&local.nk_clean, &local.quality, 0.5) {
        Ok(v) => v,
        Err(e) => {
            finish(local, dbg);
            return Err(e);
        }
    };
    let rpeaks = match nk::ecg_findpeaks_neurokit(&ecg_q, sfreq) {
        Ok(v) => v,
        Err(e) => {
            local.ecg_quality_filtered = ecg_q;
            finish(local, dbg);
            return Err(e);
        }
    };
    local.ecg_quality_filtered = ecg_q;
    local.rpeaks = rpeaks.clone();

    let eeg_idx: Vec<usize> = CONFIG.eeg_channels.iter().filter_map(|c| raw.ch_names.iter().position(|n| n == c)).collect();
    if eeg_idx.is_empty() {
        local.skipped = Some("no_eeg".into());
        finish(local, dbg);
        return Ok((sfreq, None));
    }
    let n_samples = raw.data[eeg_idx[0]].len();
    let w_eeg = (15.0 * sfreq as f64) as i64;
    let step = (step_sec * sfreq as f64) as i64;
    if step == 0 {
        bail!("division by zero");
    }
    let n_windows = (((n_samples as i64 - w_eeg) as f64 / step as f64) as i64 + 1).max(0) as usize;
    let r_times: Vec<f64> = rpeaks.iter().map(|&r| r as f64 / sfreq as f64).collect();
    let bands: Vec<(f64, f64)> = BANDS.iter().map(|b| (b.1, b.2)).collect();

    // windows in parallel; each shares its channel spectra across pairs and bands
    let wins: Vec<Vec<f64>> = (0..n_windows)
        .into_par_iter()
        .map(|w| {
            let start = w * step as usize;
            let end = start + w_eeg as usize;
            let stop = end.min(n_samples);
            let rows: Vec<&[f64]> = eeg_idx.iter().map(|&c| &raw.data[c][start.min(stop)..stop]).collect();
            let feats = network_features_multi(&rows, sfreq as f64, &bands, 0.2);
            let (sd1, sd2) = sd1_sd2(&rpeaks, &r_times, sfreq, start as f64 / sfreq as f64, end as f64 / sfreq as f64);
            let mut out = vec![sd1, sd2];
            for (eff, clu, assort, modul) in feats {
                // eff, clu, mod, ass = (efficiency, clustering, assortativity, modularity)
                out.extend_from_slice(&[eff, clu, assort, modul]);
            }
            out
        })
        .collect();

    let mut per_band: [FileRows; 5] = Default::default();
    let any_valid = wins.iter().any(|r| !r[0].is_nan() && !r[1].is_nan());
    if any_valid {
        for (w, r) in wins.iter().enumerate() {
            if r[0].is_nan() || r[1].is_nan() {
                continue;
            }
            for b in 0..5 {
                let m = &r[2 + 4 * b..2 + 4 * b + 4];
                per_band[b].push((w * step as usize, [m[0], m[1], m[2], m[3], r[0], r[1]]));
            }
        }
    }
    local.windows = wins;
    finish(local, dbg);
    Ok((sfreq, if any_valid { Some(per_band) } else { None }))
}

/// `compute_brain_heart_coupling(data_all, patient_id, step_sec)` with per-segment intermediates.
pub fn compute_brain_heart_coupling_debug(
    raws: &[Raw],
    _patient_id: &str,
    step_sec: f64,
    mut dbg: Option<&mut Vec<BhDebug>>,
) -> Result<BTreeMap<String, BandTable>> {
    // band -> list of (sfreq, rows) per file that had valid windows
    let mut band_dfs: Vec<Vec<(i64, FileRows)>> = vec![Vec::new(); 5];
    for raw in raws {
        let mut d = BhDebug::default();
        let res = process_file(raw, step_sec, Some(&mut d));
        if let Some(v) = dbg.as_deref_mut() {
            v.push(d);
        }
        let (sfreq, rows) = res?;
        if let Some(pb) = rows {
            for (b, r) in pb.into_iter().enumerate() {
                band_dfs[b].push((sfreq, r));
            }
        }
    }
    let mut out = BTreeMap::new();
    for (b, dfs) in band_dfs.iter().enumerate() {
        let mut t = BandTable::default();
        if !dfs.is_empty() {
            let n_files = dfs.len();
            let max_len = dfs.iter().map(|d| d.1.len()).max().unwrap();
            for i in 0..max_len {
                let mut row = [f64::NAN; 6];
                for c in 0..6 {
                    // np.nanmean over files (NaN -> 0, sequential sum, / count)
                    let mut tot = 0.0;
                    let mut cnt = 0usize;
                    for (k, (_, rows)) in dfs.iter().enumerate() {
                        let v = rows.get(i).map(|r| r.1[c]).unwrap_or(f64::NAN);
                        let v0 = if v.is_nan() { 0.0 } else { v };
                        tot = if k == 0 { v0 } else { tot + v0 };
                        if !v.is_nan() {
                            cnt += 1;
                        }
                    }
                    let mean = tot / cnt as f64;
                    row[c] = if cnt as f64 >= n_files as f64 / 2.0 { mean } else { f64::NAN };
                }
                if row.iter().all(|v| v.is_nan()) {
                    continue; // dropna(how='all')
                }
                let start = dfs.iter().find_map(|(sf, rows)| rows.get(i).map(|r| r.0 as f64 / *sf as f64)).unwrap_or(f64::NAN);
                t.rows.push(row);
                t.window_start_s.push(start);
            }
        }
        out.insert(BANDS[b].0.to_string(), t);
    }
    Ok(out)
}

/// `compute_brain_heart_coupling(data_all, patient_id, step_sec=step_sec)`; one table per band.
pub fn compute_brain_heart_coupling(raws: &[Raw], patient_id: &str, step_sec: f64) -> Result<BTreeMap<String, BandTable>> {
    compute_brain_heart_coupling_debug(raws, patient_id, step_sec, None)
}

/// Output path used by the Python pipeline:
/// `<temps_dir>/<project>_<stage>/<patient_id>_<stage>_results_<band>.parquet`
/// (`TEMPS_DIR = "parquets_HEP"`).
pub fn results_path(temps_dir: &Path, project: &str, stage: &str, patient_id: &str, band: &str) -> PathBuf {
    temps_dir.join(format!("{project}_{stage}")).join(format!("{patient_id}_{stage}_results_{band}.parquet"))
}

/// Write one band table as Parquet (no index, like `results_df.to_parquet(path, index=False)`):
/// Float64 columns in [`COLUMNS`] order plus `window_start_s`. An empty band (Python writes an
/// empty `pd.DataFrame()`) is written as a zero-row table with the same columns.
pub fn write_band_table(path: &Path, table: &BandTable) -> Result<()> {
    use arrow::array::{ArrayRef, Float64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut fields: Vec<Field> = COLUMNS.iter().map(|c| Field::new(*c, DataType::Float64, true)).collect();
    fields.push(Field::new("window_start_s", DataType::Float64, true));
    let schema = Arc::new(Schema::new(fields));
    let mut cols: Vec<ArrayRef> = (0..6)
        .map(|k| Arc::new(Float64Array::from(table.rows.iter().map(|r| r[k]).collect::<Vec<f64>>())) as ArrayRef)
        .collect();
    cols.push(Arc::new(Float64Array::from(table.window_start_s.clone())));
    let batch = RecordBatch::try_new(schema.clone(), cols)?;
    let f = std::fs::File::create(path)?;
    let mut w = ArrowWriter::try_new(f, schema, None)?;
    w.write(&batch)?;
    w.close()?;
    Ok(())
}

/// Write all band tables of one patient/stage (`HEP_parquet_generation` layout); returns the paths.
pub fn write_results(
    temps_dir: &Path,
    project: &str,
    stage: &str,
    patient_id: &str,
    tables: &BTreeMap<String, BandTable>,
) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for (band, _, _) in BANDS.iter() {
        let empty = BandTable::default();
        let t = tables.get(*band).unwrap_or(&empty);
        let p = results_path(temps_dir, project, stage, patient_id, band);
        write_band_table(&p, t)?;
        paths.push(p);
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_layout() {
        let p = results_path(Path::new("parquets_HEP"), "EDF", "light_sleep", "0345-010", "alpha");
        assert_eq!(p, PathBuf::from("parquets_HEP/EDF_light_sleep/0345-010_light_sleep_results_alpha.parquet"));
        let dir = std::env::temp_dir().join(format!("bh_writer_test_{}", std::process::id()));
        let mut tables = BTreeMap::new();
        tables.insert(
            "alpha".to_string(),
            BandTable { rows: vec![[0.5, 0.25, -0.1, 0.3, 0.02, 0.05], [0.4, 0.2, 0.0, 0.1, 0.01, 0.04]], window_start_s: vec![0.0, 5.0] },
        );
        let paths = write_results(&dir, "EDF", "light_sleep", "P1", &tables).unwrap();
        assert_eq!(paths.len(), 5);
        let f = std::fs::File::open(dir.join("EDF_light_sleep/P1_light_sleep_results_alpha.parquet")).unwrap();
        let r = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(f).unwrap().build().unwrap();
        let batches: Vec<_> = r.map(|b| b.unwrap()).collect();
        assert_eq!(batches[0].num_rows(), 2);
        let names: Vec<String> = batches[0].schema().fields().iter().map(|f| f.name().clone()).collect();
        assert_eq!(names, ["Efficiency", "Clustering", "Modularity", "Assortativity", "Vagal_SD1", "Sympathetic_SD2", "window_start_s"]);
        assert!(dir.join("EDF_light_sleep/P1_light_sleep_results_gamma.parquet").exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn nan_helpers() {
        let v = ensure_finite_1d(&[f64::NAN, 1.0, f64::INFINITY, 3.0, f64::NAN]);
        assert_eq!(v, vec![1.0, 1.0, 2.0, 3.0, 3.0]);
        assert_eq!(interpolate_nans_1d(&[f64::NAN, f64::NAN]), vec![0.0, 0.0]);
        assert!(filter_by_ecg_quality(&[1.0, 2.0], &[0.1, 0.2], 0.5).is_err());
        assert_eq!(filter_by_ecg_quality(&[1.0, 5.0, 3.0], &[1.0, 0.2, 1.0], 0.5).unwrap(), vec![1.0, 2.0, 3.0]);
    }
}
