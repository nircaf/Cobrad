//! Compare the Rust research feature families (src/features/*) with the Python references
//! written by `validation/research_features_reference.py`, and write the Rust Parquet outputs.
//!
//! Usage:
//!   research_check hrv RPEAKS.npy REF.json OUT_DIR [--sfreq 256]
//!   research_check hypno EDF PY_DUMP_DIR REF.json OUT_DIR [--stage light_sleep]
//!   research_check bandpower SEGMENT.parquet REF.json OUT_DIR
//!   research_check qc CLEAN_DUMP_DIR REF.json OUT_DIR [--seed 0]
//! Prints a JSON report (max relative difference per column, discrete mismatches, timings).

use anyhow::{bail, Context, Result};
use cobrad_hep::features::{bandpower, hrv, hypnogram, qc};
use cobrad_hep::raw::{ChType, Raw};
use cobrad_hep::*;
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn load_json(p: &Path) -> Result<Value> {
    Ok(serde_json::from_str(&std::fs::read_to_string(p).with_context(|| format!("read {p:?}"))?)?)
}

fn f(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::String(s) if s == "nan" => f64::NAN,
        Value::String(s) => s.parse().unwrap_or(f64::NAN),
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => f64::NAN,
    }
}

/// relative difference |a-b| / max(|b|, tiny); 0 when both NaN or equal infinities, inf when
/// exactly one is NaN.
fn rel(a: f64, b: f64) -> f64 {
    if a.is_nan() && b.is_nan() {
        return 0.0;
    }
    if a.is_nan() || b.is_nan() {
        return f64::INFINITY;
    }
    if a == b {
        return 0.0;
    }
    (a - b).abs() / b.abs().max(1e-300)
}

#[derive(Default)]
struct ColStats {
    cols: Map<String, Value>,
    worst: f64,
}

impl ColStats {
    fn add(&mut self, name: &str, r: f64) {
        let cur = self.cols.get(name).map(f).unwrap_or(0.0);
        let v = cur.max(r);
        self.cols.insert(name.to_string(), json!(if v.is_finite() { json!(v) } else { json!("inf") }));
        if r > self.worst || r.is_nan() {
            self.worst = r;
        }
    }
    fn report(self) -> Value {
        json!({"max_rel_diff_per_column": self.cols, "worst": if self.worst.is_finite() { json!(self.worst) } else { json!("inf") }})
    }
}

fn read_i64_npy(p: &Path) -> Result<Vec<i64>> {
    let (d, _) = npy::read_f64(p)?;
    Ok(d.into_iter().map(|v| v as i64).collect())
}

/// numpy unicode array ('<Un').
fn read_str_npy(path: &Path) -> Result<Vec<String>> {
    let mut buf = Vec::new();
    std::fs::File::open(path).with_context(|| format!("open {path:?}"))?.read_to_end(&mut buf)?;
    let (hlen, off) = if buf[6] == 1 {
        (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize, 12)
    };
    let h = std::str::from_utf8(&buf[off..off + hlen])?;
    let descr = h.split("'descr':").nth(1).unwrap().split('\'').nth(1).unwrap();
    let n: usize = match descr.strip_prefix("<U") {
        Some(v) => v.parse()?,
        None => bail!("not a unicode array: {descr}"),
    };
    Ok(buf[off + hlen..]
        .chunks_exact(4 * n)
        .map(|c| c.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).take_while(|&u| u != 0).filter_map(char::from_u32).collect())
        .collect())
}

// ----------------------------------------------------------------------------- hrv

fn check_hrv(args: &[String]) -> Result<Value> {
    let peaks = read_i64_npy(Path::new(&args[0]))?;
    let refj = load_json(Path::new(&args[1]))?;
    let out = PathBuf::from(&args[2]);
    let sf: f64 = opt(args, "--sfreq").map(|s| s.parse().unwrap()).unwrap_or(256.0);
    let t = Instant::now();
    let res = hrv::hrv_all(&peaks, sf);
    let secs = t.elapsed().as_secs_f64();
    let mut cs = ColStats::default();
    let mut missing_in_rust = vec![];
    let mut detail = Map::new();
    for fam in ["time", "frequency", "nonlinear"] {
        for (k, v) in refj[fam].as_object().unwrap() {
            match res.get(k) {
                Some(r) => {
                    let d = rel(r, f(v));
                    cs.add(k, d);
                    if d > 1e-9 {
                        detail.insert(k.clone(), json!({"rust": r, "python": v}));
                    }
                }
                None => missing_in_rust.push(k.clone()),
            }
        }
    }
    // interpolated RR series
    let (_, y) = hrv::rr_interpolated(&peaks, sf)?;
    let n_py = refj["interp"]["n"].as_u64().unwrap() as usize;
    let head: Vec<f64> = refj["interp"]["head"].as_array().unwrap().iter().map(f).collect();
    let tail: Vec<f64> = refj["interp"]["tail"].as_array().unwrap().iter().map(f).collect();
    let scale = head.iter().chain(&tail).fold(0.0f64, |m, v| m.max(v.abs()));
    let mut worst_interp = 0.0f64;
    if y.len() == n_py {
        for (a, b) in y.iter().zip(&head) {
            worst_interp = worst_interp.max((a - b).abs() / scale);
        }
        for (a, b) in y[y.len() - tail.len()..].iter().zip(&tail) {
            worst_interp = worst_interp.max((a - b).abs() / scale);
        }
    }
    let pid = Path::new(&args[0]).file_stem().unwrap().to_string_lossy().trim_start_matches("rpeaks_").to_string();
    hrv::write_hrv(&out.join(format!("{pid}_hrv.parquet")), &[("validation".into(), "light_sleep".into(), pid.clone(), res.clone())])?;
    hrv::write_beats(&out.join(format!("{pid}_beats.parquet")), "validation", "light_sleep", &pid, &hrv::beat_table(&peaks, sf))?;
    Ok(json!({
        "family": "hrv", "input": args[0], "n_rpeaks": peaks.len(), "rust_seconds": secs,
        "interp_len_rust": y.len(), "interp_len_python": n_py, "interp_max_abs_over_max": worst_interp,
        "columns": cs.report(), "not_ported": missing_in_rust, "over_1e-9": detail,
    }))
}

// ----------------------------------------------------------------------------- hypnogram

fn check_hypno(args: &[String]) -> Result<Value> {
    let edf_path = Path::new(&args[0]);
    let dump = Path::new(&args[1]);
    let refj = load_json(Path::new(&args[2]))?;
    let out = PathBuf::from(&args[3]);
    let stage = opt(args, "--stage").unwrap_or_else(|| "light_sleep".into());
    let t = Instant::now();
    let mut raw = edf::read_edf(edf_path)?;
    let lf = channels::detect_line_frequency(&raw);
    let freqs = raw::arange(lf, raw.sfreq / 2.0, lf);
    raw.notch_filter(&freqs, None)?;
    let h = raw.sfreq / 2.0 - 0.1;
    raw.filter(Some(0.5), Some(h), None)?;
    raw.resample(256.0);
    channels::rename_channels(&mut raw)?;
    let outcome = yasa::stage_and_select(&raw, &stage, 10)?;
    let t_stage = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let epochs = hypnogram::hypnogram_epochs(&outcome);
    let stats = hypnogram::sleep_stats_rows(&outcome);
    let t_feat = t.elapsed().as_secs_f64();
    let pid = edf_path.file_stem().unwrap().to_string_lossy().to_string();
    hypnogram::epochs_table("validation", &stage, &pid, &epochs).write(&out.join(format!("{pid}_hypnogram.parquet")), &[])?;
    hypnogram::stats_table("validation", &stage, &pid, &stats).write(&out.join(format!("{pid}_sleep_stats.parquet")), &[])?;

    let mut per_el = Map::new();
    let mut cs = ColStats::default();
    for r in &outcome.results {
        let el = &r.electrode;
        let Some(pred) = &r.prediction else { continue };
        let mut m = Map::new();
        let py_preds_path = dump.join(format!("yasa_preds_{el}.npy"));
        if py_preds_path.exists() {
            let py = read_str_npy(&py_preds_path)?;
            let rs = yasa::stages_to_strings(&pred.preds);
            m.insert("n_epochs_rust".into(), json!(rs.len()));
            m.insert("n_epochs_python".into(), json!(py.len()));
            m.insert("preds_identical".into(), json!(rs == py));
            // probabilities (classes N1 N2 N3 R W in both)
            let (pp, sh) = npy::read_f64(&dump.join(format!("yasa_proba_{el}.npy")))?;
            if sh[0] == pred.proba.len() {
                let mut w = 0.0f64;
                for (e, row) in pred.proba.iter().enumerate() {
                    for (c, v) in row.iter().enumerate() {
                        w = w.max((v - pp[e * sh[1] + c]).abs());
                    }
                }
                m.insert("proba_max_abs_diff".into(), json!(w));
            }
        }
        // sleep statistics vs yasa on the Python labels
        if let Some(pyel) = refj.get(el.as_str()) {
            for row in stats.iter().filter(|s| &s.electrode == el) {
                let refk = &pyel[&row.hypnogram];
                let labels_py: Vec<String> =
                    pyel[format!("{}_labels", row.hypnogram)].as_array().map(|a| a.iter().map(|s| s.as_str().unwrap().to_string()).collect()).unwrap_or_default();
                let labels_rs: Vec<String> = match row.hypnogram.as_str() {
                    "pred" => yasa::stages_to_strings(&pred.preds),
                    "after_bridge" => yasa::stages_to_strings(&r.preds_mutated),
                    _ => yasa::stages_to_strings(outcome.smooth_stages.as_ref().unwrap()),
                };
                m.insert(format!("{}_labels_identical", row.hypnogram), json!(labels_py == labels_rs));
                if labels_py != labels_rs {
                    // the Python dump is from another recording (or staging differs): stats not comparable
                    continue;
                }
                let mut worst = 0.0f64;
                for (k, v) in &row.stats {
                    let d = rel(*v, f(&refk[k]));
                    worst = worst.max(d);
                    cs.add(&format!("{}:{}", row.hypnogram, hypnogram::stat_col_name(k)), d);
                }
                m.insert(format!("{}_stats_max_rel", row.hypnogram), json!(worst));
            }
        }
        per_el.insert(el.clone(), Value::Object(m));
    }
    // epoch table sanity: chosen electrode in-segment epochs count
    let n_inseg = epochs.in_selected_segment.iter().filter(|b| **b).count();
    Ok(json!({
        "family": "hypnogram", "edf": args[0], "chosen": outcome.chosen, "segment": outcome.segment,
        "epoch_rows": epochs.epoch.len(), "in_selected_segment_epochs": n_inseg,
        "stage_and_select_seconds": t_stage, "feature_seconds": t_feat,
        "electrodes": per_el, "sleep_stats": cs.report(),
    }))
}

// ----------------------------------------------------------------------------- bandpower

fn check_bandpower(args: &[String]) -> Result<Value> {
    let seg = Path::new(&args[0]);
    let refj = load_json(Path::new(&args[1]))?;
    let out = PathBuf::from(&args[2]);
    let (raw, _) = output::read_segment(seg)?;
    let t = Instant::now();
    let sb = bandpower::segment_bandpower(&raw);
    let secs = t.elapsed().as_secs_f64();
    let pid = seg.file_stem().unwrap().to_string_lossy().split('_').next().unwrap().to_string();
    bandpower::write_bandpower(&out.join(format!("{pid}_bandpower_epochs.parquet")), &out.join(format!("{pid}_bandpower_summary.parquet")), "validation", "light_sleep", &pid, &sb)?;
    let tab = bandpower::epochs_table("validation", "light_sleep", &pid, &sb);
    let mut cs = ColStats::default();
    let n_py = refj["n_epochs"].as_u64().unwrap() as usize;
    if n_py != sb.n_epochs {
        bail!("epoch count differs: rust {} python {n_py}", sb.n_epochs);
    }
    let ch_py: Vec<String> = refj["channels"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
    if ch_py != sb.channels {
        bail!("channel lists differ");
    }
    let nch = sb.channels.len();
    for (name, _, col) in &tab.columns {
        let cobrad_hep::features::research_table::Col::F64N(v) = col else { continue };
        let key = name.as_str();
        if refj["epochs"][0][0].get(key).is_none() {
            continue;
        }
        for e in 0..n_py {
            for c in 0..nch {
                cs.add(key, rel(v[e * nch + c], f(&refj["epochs"][e][c][key])));
            }
        }
    }
    Ok(json!({"family": "bandpower", "segment": args[0], "n_epochs": sb.n_epochs, "n_channels": nch, "rust_seconds": secs, "columns": cs.report()}))
}

// ----------------------------------------------------------------------------- qc

fn ty(s: &str) -> ChType {
    match s {
        "eeg" => ChType::Eeg,
        "ecg" => ChType::Ecg,
        "eog" => ChType::Eog,
        "emg" => ChType::Emg,
        "stim" => ChType::Stim,
        _ => ChType::Misc,
    }
}

fn strset(v: &Value) -> BTreeSet<String> {
    v.as_array().map(|a| a.iter().filter_map(|s| s.as_str().map(|x| x.to_string())).collect()).unwrap_or_default()
}

fn check_qc(args: &[String]) -> Result<Value> {
    let dump = Path::new(&args[0]);
    let refj = load_json(Path::new(&args[1]))?;
    let out = PathBuf::from(&args[2]);
    let seed: u32 = opt(args, "--seed").map(|s| s.parse().unwrap()).unwrap_or(0);
    let meta = load_json(&dump.join("input.json"))?;
    let data = npy::read_2d(&dump.join("input.npy"))?;
    let raw = Raw {
        data,
        ch_names: meta["ch_names"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect(),
        ch_types: meta["types"].as_array().unwrap().iter().map(|s| ty(s.as_str().unwrap())).collect(),
        sfreq: meta["sfreq"].as_f64().unwrap(),
    };
    let original_s = (raw.data[0].len() as f64 - 1.0) / raw.sfreq;
    let opts = clean::CleanOptions { ransac_seed: seed, keep_intermediates: true };
    let mut rep = clean::CleanReport::default();
    let t = Instant::now();
    let cleaned = clean::clean_mne_raw_with(raw, "fixture", &opts, &mut rep)?;
    let t_clean = t.elapsed().as_secs_f64();
    let cleaned_s = cleaned.as_ref().map_or(f64::NAN, |c| (c.data[0].len() as f64 - 1.0) / c.sfreq);
    let t = Instant::now();
    let q = qc::clean_qc(&rep, 256.0, original_s, cleaned_s);
    let t_qc = t.elapsed().as_secs_f64();
    let pid = dump.file_name().unwrap().to_string_lossy().to_string();
    qc::write_qc(&out, "validation", "fixture", &pid, &q)?;

    let mut mism: Vec<String> = vec![];
    // detector flags vs noisy_0.json
    let n0 = &refj["noisy0"];
    for (k, d) in qc::DETECTORS.iter().enumerate() {
        let py = strset(&n0["bads"][d]);
        let rs: BTreeSet<String> = q.channels.iter().filter(|c| c.detector_flags.is_some_and(|f| f[k])).map(|c| c.name.clone()).collect();
        if py != rs {
            mism.push(format!("{d}: py {py:?} rs {rs:?}"));
        }
    }
    let mut cs = ColStats::default();
    let py_names: Vec<String> = n0["ch_names"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
    for (key, pykey) in [("deviation_z", "deviation_z"), ("hf_noise_z", "hf_z"), ("correlation_bad_frac", "corr_bad_frac"), ("psd_z", "psd_z"), ("ransac_bad_frac", "ransac_frac")] {
        if let Some(arr) = n0[pykey].as_array() {
            for (i, n) in py_names.iter().enumerate() {
                let c = q.channels.iter().find(|c| &c.name == n).context("channel")?;
                let v = match key {
                    "deviation_z" => c.deviation_z,
                    "hf_noise_z" => c.hf_noise_z,
                    "correlation_bad_frac" => c.correlation_bad_frac,
                    "psd_z" => c.psd_z,
                    _ => c.ransac_bad_frac,
                };
                cs.add(key, rel(v, f(&arr[i])));
            }
        }
    }
    for (i, c) in q.channels.iter().enumerate() {
        // absolute differences: after clean_mne_raw's per-channel standardisation every EEG std is
        // 1e-5 up to rounding, so the std MAD is ~0 (+1e-12) and the z-scores are rounding noise
        // of order 1e-9 around 0 in both implementations
        cs.add("std_robust_z (abs diff)", (c.std_robust_z - f(&refj["std_z"][i])).abs());
        cs.add("ptp_robust_z (abs diff)", (c.ptp_robust_z - f(&refj["ptp_z"][i])).abs());
        cs.add("ar_threshold_v", rel(c.ar_threshold_v, f(&refj["ar"]["threshes"][&c.name])));
    }
    let fb_py = strset(&refj["fixbad_bads"]);
    let fb_rs: BTreeSet<String> = q.channels.iter().filter(|c| c.bad_fixbad).map(|c| c.name.clone()).collect();
    if fb_py != fb_rs {
        mism.push(format!("fixbad bads: py {fb_py:?} rs {fb_rs:?}"));
    }
    let prep = &refj["prep"];
    let prep_err_py = prep.get("robust_reference_error").and_then(|v| v.as_str()).map(|s| s.to_string());
    if prep_err_py.is_some() != q.summary.prep_error.is_some() {
        mism.push(format!("prep error: py {prep_err_py:?} rs {:?}", q.summary.prep_error));
    }
    for (key, get) in [
        ("interpolated_channels", (|c: &qc::ChannelQc| c.prep_interpolated) as fn(&qc::ChannelQc) -> bool),
        ("still_noisy_channels", |c| c.prep_still_noisy),
        ("bad_before_interpolation", |c| c.prep_bad_before_interpolation),
    ] {
        if prep.get(key).is_none() {
            continue;
        }
        let py = strset(&prep[key]);
        let rs: BTreeSet<String> = q.channels.iter().filter(|c| get(c)).map(|c| c.name.clone()).collect();
        if py != rs {
            mism.push(format!("prep {key}: py {py:?} rs {rs:?}"));
        }
    }
    if let Some(rn) = prep.get("robust_noisy") {
        let py = strset(&rn["bad_all"]);
        let rs: BTreeSet<String> = q.channels.iter().filter(|c| c.prep_robust_reference_bad).map(|c| c.name.clone()).collect();
        if py != rs {
            mism.push(format!("prep robust bad_all: py {py:?} rs {rs:?}"));
        }
    }
    // epochs
    let bad_py: Vec<bool> = refj["ar"]["bad_epochs"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let bad_rs: Vec<bool> = q.epochs.iter().map(|e| e.bad).collect();
    if bad_py != bad_rs {
        mism.push("bad_epochs differ".into());
    }
    let mut epoch_label_mism = 0usize;
    if let Some(labels) = refj.get("reject_log").map(|r| &r["labels"]) {
        let rl_bad: Vec<bool> = refj["reject_log"]["bad_epochs"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
        if rl_bad != bad_rs {
            mism.push("reject_log bad_epochs (recomputed with autoreject) differ".into());
        }
        for (e, ep) in q.epochs.iter().enumerate() {
            let row: Vec<i64> = labels[e].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
            let over = row.iter().filter(|&&v| v >= 1).count() as i64;
            let int = row.iter().filter(|&&v| v == 2).count() as i64;
            if Some(over) != ep.n_channels_over_threshold || Some(int) != ep.n_channels_interpolated_ar {
                epoch_label_mism += 1;
            }
        }
    }
    Ok(json!({
        "family": "qc", "dump": args[0], "clean_seconds": t_clean, "qc_seconds": t_qc,
        "n_channels": q.channels.len(), "n_epochs": q.epochs.len(),
        "summary": {"n_bad_channels": q.summary.n_bad_channels, "bad_channels": q.summary.bad_channels, "n_bad_epochs": q.summary.n_bad_epochs,
                    "pct_rejected": q.summary.pct_rejected, "rejected_s": q.summary.rejected_s, "snipped_s": q.summary.snipped_s},
        "discrete_mismatches": mism, "epoch_vote_mismatches": epoch_label_mism, "columns": cs.report(),
    }))
}

fn opt(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1).cloned())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        bail!("usage: research_check (hrv|hypno|bandpower|qc) ...");
    }
    let rest = &args[2..];
    let out_dir = match args[1].as_str() {
        "hypno" => rest.get(3),
        _ => rest.get(2),
    }
    .context("missing OUT_DIR")?;
    std::fs::create_dir_all(out_dir)?;
    let rep = match args[1].as_str() {
        "hrv" => check_hrv(rest)?,
        "hypno" => check_hypno(rest)?,
        "bandpower" => check_bandpower(rest)?,
        "qc" => check_qc(rest)?,
        o => bail!("unknown family {o}"),
    };
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}
