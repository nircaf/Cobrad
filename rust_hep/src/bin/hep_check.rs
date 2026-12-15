//! Validate the Rust HEP port against dumps of the Python worker.
//!
//! Usage: hep_check <segment.npy> <segment.json> <ref_dir> [--pid PID] [--repeat N]
//!
//! `ref_dir` holds the outputs of `validation/hep_reference_dump.py` (result.json, hep.npy,
//! hep_times.npy, rpeaks.npy, ecg_hep.npy, int_*.npy) or the original run_python_reference.py dump
//! (hep_<pid>.npy, hep_times_<pid>.npy, rpeaks_<pid>.npy, ecg_hep_<pid>.npy, summary.json).
//! Prints a JSON line with the comparison and exits non-zero on any discrete mismatch.

use cobrad_hep::hep::{self, FileDataDebug, InvertDebug};
use cobrad_hep::npy;
use cobrad_hep::raw::{ChType, Raw};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn ch_type(name: &str, t: Option<&str>) -> ChType {
    match t.unwrap_or(match name {
        "ECG" => "ecg",
        "LOC" | "ROC" | "LOC-ROC" => "misc",
        "emg" => "emg",
        _ => "eeg",
    }) {
        "ecg" => ChType::Ecg,
        "eog" => ChType::Eog,
        "emg" => ChType::Emg,
        "misc" => ChType::Misc,
        "stim" => ChType::Stim,
        _ => ChType::Eeg,
    }
}

fn load_raw(npy_p: &Path, json_p: &Path) -> anyhow::Result<Raw> {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(json_p)?)?;
    let names: Vec<String> = meta["ch_names"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let types: Vec<ChType> = names
        .iter()
        .enumerate()
        .map(|(i, n)| ch_type(n, meta.get("types").and_then(|t| t.get(i)).and_then(|t| t.as_str())))
        .collect();
    let data = npy::read_2d(npy_p)?;
    Ok(Raw { data, ch_names: names, ch_types: types, sfreq: meta["sfreq"].as_f64().unwrap() })
}

fn read_opt(p: &Path) -> Option<(Vec<f64>, Vec<usize>)> {
    if p.exists() {
        npy::read_f64(p).ok()
    } else {
        None
    }
}

fn diff_stats(a: &[f64], b: &[f64]) -> Value {
    if a.len() != b.len() {
        return json!({"len_mismatch": [a.len(), b.len()]});
    }
    let mut maxabs = 0.0f64;
    let mut scale = 0.0f64;
    let mut nan_mismatch = 0usize;
    let mut identical = 0usize;
    for (x, y) in a.iter().zip(b) {
        if x.is_nan() || y.is_nan() {
            if x.is_nan() != y.is_nan() {
                nan_mismatch += 1;
            } else {
                identical += 1;
            }
            continue;
        }
        if x == y {
            identical += 1;
        }
        maxabs = maxabs.max((x - y).abs());
        scale = scale.max(y.abs());
    }
    json!({"n": a.len(), "max_abs_diff": maxabs, "max_rel_diff": if scale > 0.0 { maxabs / scale } else { 0.0 },
           "ref_scale": scale, "nan_mismatch": nan_mismatch, "bit_identical_frac": identical as f64 / a.len().max(1) as f64})
}

fn idx_eq(a: &[i64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| *x as f64 == *y)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--butter") {
        // hep_check --butter ORDER W1 [W2] : print (b, a) for comparison with scipy.signal.butter
        let order: usize = args[2].parse()?;
        let wn: Vec<f64> = args[3..].iter().map(|s| s.parse().unwrap()).collect();
        let bt = if wn.len() == 2 { "bandpass" } else { "lowpass" };
        let (b, a) = cobrad_hep::dsp::scipy_signal::butter(order, &wn, bt);
        let (be, ae) = cobrad_hep::hep::npops::butter_exact(order, &wn, bt);
        println!("{}", json!({"b": b, "a": a, "b_exact": be, "a_exact": ae}));
        return Ok(());
    }
    if args.get(1).map(|s| s.as_str()) == Some("--xqrs-consts") {
        // hep_check --xqrs-consts FS : ricker wavelet + gains, for comparison with wfdb
        let fs: f64 = args[2].parse()?;
        use cobrad_hep::hep::xqrs::{get_filter_gain, ricker};
        let qw = (0.1 * fs) as usize;
        let wav = ricker(qw, 4.0);
        let (b, a) = cobrad_hep::hep::npops::butter_exact(2, &[5.0 * 2.0 / fs, 20.0 * 2.0 / fs], "bandpass");
        println!("{}", json!({"ricker": wav, "filter_gain": get_filter_gain(&b, &a, 12.5, fs) * 2.0,
            "mwi_gain": get_filter_gain(&wav, &[1.0], 12.5, fs) * 2.0, "ricker_learn": ricker(((0.05*fs) as usize) * 2, 4.0)}));
        return Ok(());
    }
    let npy_p = PathBuf::from(&args[1]);
    let json_p = PathBuf::from(&args[2]);
    let refd = PathBuf::from(&args[3]);
    let mut pid = "VAL-001".to_string();
    let mut repeat = 1usize;
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--pid" => {
                pid = args[i + 1].clone();
                i += 1;
            }
            "--repeat" => {
                repeat = args[i + 1].parse()?;
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    let t_load = Instant::now();
    let raw = load_raw(&npy_p, &json_p)?;
    let load_s = t_load.elapsed().as_secs_f64();

    // reference layout
    let orig_layout = refd.join(format!("rpeaks_{pid}.npy")).exists();
    let f = |base: &str| -> PathBuf {
        if orig_layout {
            refd.join(format!("{base}_{pid}.npy"))
        } else {
            refd.join(format!("{base}.npy"))
        }
    };
    let (ref_none, ref_info): (bool, Value) = if orig_layout {
        let s: Value = serde_json::from_str(&std::fs::read_to_string(refd.join("summary.json"))?)?;
        let r = s["results"][&pid].clone();
        (r.is_null(), r)
    } else {
        let s: Value = serde_json::from_str(&std::fs::read_to_string(refd.join("result.json"))?)?;
        (s["result"].is_null(), s["result"].clone())
    };

    let mut fdbg = FileDataDebug::default();
    let mut idbg = InvertDebug::default();
    let t0 = Instant::now();
    let res = hep::process_patient_detailed(raw.clone(), &pid, Some(&mut fdbg), Some(&mut idbg));
    let mut run_s = t0.elapsed().as_secs_f64();
    if repeat > 1 {
        let t = Instant::now();
        for _ in 0..repeat {
            let _ = hep::process_patient(raw.clone(), &pid);
        }
        run_s = t.elapsed().as_secs_f64() / repeat as f64;
    }
    let mut ok = true;
    let mut out = json!({"pid": pid, "load_s": load_s, "rust_worker_s": run_s});
    let err_str = match &res {
        Err(e) => Some(e.to_string()),
        _ => None,
    };
    let res = res.ok().flatten();
    out["rust_result_none"] = json!(res.is_none());
    out["rust_error"] = json!(err_str);
    out["py_result_none"] = json!(ref_none);
    if res.is_none() != ref_none {
        ok = false;
    }

    // ---- intermediates
    let mut ints = json!({});
    let cmp_f = |name: &str, v: &[f64], ints: &mut Value| {
        if let Some((r, _)) = read_opt(&refd.join(format!("int_{name}.npy"))) {
            ints[name] = diff_stats(v, &r);
        }
    };
    if !fdbg.ecg_uv.is_empty() {
        cmp_f("ecg_uv", &fdbg.ecg_uv, &mut ints);
        cmp_f("bandpassed", &fdbg.bandpassed, &mut ints);
        cmp_f("smoothed", &fdbg.smoothed, &mut ints);
        cmp_f("ecg_clean", &fdbg.ecg_clean, &mut ints);
    }
    let mut cmp_i = |name: &str, v: Vec<i64>, ints: &mut Value| -> bool {
        if let Some((r, _)) = read_opt(&refd.join(format!("int_{name}.npy"))) {
            let eq = idx_eq(&v, &r);
            ints[name] = json!({"identical": eq, "n_rust": v.len(), "n_py": r.len()});
            return eq;
        }
        true
    };
    if !fdbg.ecg_uv.is_empty() {
        ok &= cmp_i("abs_rpeaks", fdbg.abs_rpeaks.iter().map(|&v| v as i64).collect(), &mut ints);
        ok &= cmp_i("xqrs", fdbg.robust.xqrs.iter().map(|&v| v as i64).collect(), &mut ints);
        ok &= cmp_i("corrected", fdbg.robust.corrected.clone(), &mut ints);
        if let Ok(s) = std::fs::read_to_string(refd.join("result.json")) {
            let v: Value = serde_json::from_str(&s)?;
            if let Some(inv) = v["intermediates"]["inverted"].as_bool() {
                ints["inverted"] = json!({"rust": fdbg.inverted, "py": inv});
                ok &= inv == fdbg.inverted;
            }
        }
        // XQRS internals (re-run on the cleaned ECG)
        if let Ok(x) = hep::xqrs::Xqrs::detect(&fdbg.ecg_clean, raw.sfreq) {
            cmp_f("sig_f", &x.sig_f, &mut ints);
            cmp_f("sig_i", &x.sig_i, &mut ints);
            ok &= cmp_i("peak_inds_i", x.peak_inds_i.iter().map(|&v| v as i64).collect(), &mut ints);
            ints["xqrs_state"] = json!({"learned": x.learned_init_params, "transform_gain": x.transform_gain,
                "qrs_thr_final": x.qrs_thr, "rr_recent_final": x.rr_recent, "n_backsearch": x.backsearch_qrs_inds.len()});
        }
    }
    if !idbg.keep_mask.is_empty() {
        ok &= cmp_i("mask0", idbg.keep_mask.iter().map(|&b| b as i64).collect(), &mut ints);
    }
    out["intermediates"] = ints;

    if let Some(r) = &res {
        // rpeaks
        if let Some((rp, _)) = read_opt(&f("rpeaks")) {
            let eq = idx_eq(&r.rpeaks, &rp);
            out["rpeaks"] = json!({"identical": eq, "n_rust": r.rpeaks.len(), "n_py": rp.len()});
            ok &= eq;
        }
        // hep
        if let (Some(h), Some((hp, shp))) = (&r.hep_data, read_opt(&f("hep"))) {
            let flat: Vec<f64> = h.iter().flatten().copied().collect();
            out["hep"] = diff_stats(&flat, &hp);
            out["hep"]["shape_py"] = json!(shp);
            out["hep"]["shape_rust"] = json!([h.len(), h.first().map(|v| v.len()).unwrap_or(0)]);
        } else {
            out["hep"] = json!({"rust_none": r.hep_data.is_none(), "py_none": ref_info.get("hep_is_none")});
            if let Some(b) = ref_info.get("hep_is_none").and_then(|v| v.as_bool()) {
                ok &= b == r.hep_data.is_none();
            }
        }
        if let (Some(t), Some((tp, _))) = (&r.times, read_opt(&f("hep_times"))) {
            out["times"] = diff_stats(t, &tp);
        }
        if let (Some(e), Some((ep, _))) = (&r.ecg_hep, read_opt(&f("ecg_hep"))) {
            out["ecg_hep"] = diff_stats(e, &ep);
        }
        let py_flip: Vec<String> =
            ref_info["flipped"].as_array().map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect()).unwrap_or_default();
        let fl_eq = py_flip == r.flipped_channels;
        out["flipped"] = json!({"identical": fl_eq, "rust": r.flipped_channels, "py": py_flip});
        ok &= fl_eq;
        let py_ch: Option<Vec<String>> =
            ref_info["ch_names"].as_array().map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect());
        let ch_eq = py_ch.as_ref() == r.ch_names.as_ref();
        out["ch_names"] = json!({"identical": ch_eq, "rust": r.ch_names});
        ok &= ch_eq;
        out["ecg_ch_names"] = json!(r.ecg_ch_names);
        out["windows"] = json!({"total": r.n_total_windows, "kept": r.n_kept_windows});
        out["log"] = json!(r.log);
        out["log_py"] = ref_info.get("log_msg").cloned().unwrap_or(Value::Null);
        if let Some(lp) = ref_info.get("log_msg") {
            if lp.is_object() {
                let l = r.log.as_ref();
                let eq = l.map(|l| {
                    lp["total"].as_u64() == Some(l.total as u64)
                        && lp["removed"].as_u64() == Some(l.removed as u64)
                        && (lp["perc_repr"].as_str() == Some(format!("{}", l.perc).as_str())
                            || (lp["perc_repr"].is_null() && lp["perc"].as_f64().map(|p| (p - l.perc).abs() <= 1e-12 * p.abs()) == Some(true)))
                        && lp["skipped"].as_bool() == Some(l.skipped)
                        && lp["info"].as_array().map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect::<Vec<_>>())
                            == Some(l.info.clone())
                });
                out["log_identical"] = json!(eq == Some(true));
                ok &= eq == Some(true);
            } else if lp.is_null() && !orig_layout {
                out["log_identical"] = json!(r.log.is_none());
                ok &= r.log.is_none();
            }
        }
    }
    out["ALL_DISCRETE_MATCH"] = json!(ok);
    println!("{}", serde_json::to_string(&out)?);
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
