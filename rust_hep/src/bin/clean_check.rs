//! Validate the Rust `clean_mne_raw` port against a Python dump written by
//! `validation/dump_clean_intermediates.py`.
//!
//! Usage: clean_check DUMP_DIR [--seed N] [--json OUT.json]
use cobrad_hep::clean::{self, CleanOptions, CleanReport};
use cobrad_hep::npy;
use cobrad_hep::raw::{ChType, Raw};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;

fn load_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|_| panic!("read {:?}", p))).unwrap()
}

fn f(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::String(s) if s == "nan" => f64::NAN,
        Value::Null => f64::NAN,
        _ => panic!("not a float: {v}"),
    }
}

fn strs(v: &Value) -> BTreeSet<String> {
    v.as_array().map(|a| a.iter().map(|s| s.as_str().unwrap().to_string()).collect()).unwrap_or_default()
}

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

/// (max abs diff, max abs diff / max abs ref) over rows
fn cmp_rows(a: &[Vec<f64>], b: &[Vec<f64>]) -> (f64, f64, Vec<(f64, f64)>) {
    let mut per = vec![];
    let (mut wa, mut wr) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len(), "length mismatch");
        let scale = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let d = x.iter().zip(y).fold(0.0f64, |m, (p, q)| {
            if p.is_nan() && q.is_nan() {
                m
            } else {
                m.max((p - q).abs())
            }
        });
        let r = if scale > 0.0 { d / scale } else { d };
        per.push((d, r));
        wa = wa.max(d);
        wr = wr.max(r);
    }
    (wa, wr, per)
}

fn noisy_cmp(py: &Value, rs: &clean::noisy::NoisyResult) -> Value {
    let mut same = true;
    let mut detail = serde_json::Map::new();
    for (k, list) in rs.as_pairs() {
        let p = strs(&py["bads"][k]);
        let r: BTreeSet<String> = list.iter().cloned().collect();
        if p != r {
            same = false;
            detail.insert(k.to_string(), json!({"py": p, "rs": r}));
        }
    }
    let zdiff = |key: &str, v: &[f64]| -> f64 {
        match py[key].as_array() {
            Some(a) => a.iter().zip(v).fold(0.0f64, |m, (p, r)| {
                let p = f(p);
                if p.is_nan() && r.is_nan() {
                    m
                } else {
                    m.max((p - r).abs())
                }
            }),
            None => f64::NAN,
        }
    };
    json!({
        "identical_bads": same,
        "mismatch": detail,
        "max_abs_diff_deviation_z": zdiff("deviation_z", &rs.deviation_z),
        "max_abs_diff_hf_z": zdiff("hf_z", &rs.hf_z),
        "max_abs_diff_corr_bad_frac": zdiff("corr_bad_frac", &rs.corr_bad_frac),
        "max_abs_diff_psd_z": zdiff("psd_z", &rs.psd_z),
        "max_abs_diff_ransac_frac": rs.ransac_frac.as_ref().map(|v| zdiff("ransac_frac", v)),
        "bads_rs": rs.all(),
    })
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "--np-exp-test" {
        // rows: [x, np.exp(x)] -> number of mismatches of blas::np_exp
        let rows = cobrad_hep::npy::read_2d(Path::new(&args[2]))?;
        let bad = rows[0].iter().zip(&rows[1]).filter(|(x, y)| cobrad_hep::clean::blas::np_exp(**x).to_bits() != y.to_bits()).count();
        println!("np_exp mismatches: {bad} / {}", rows[0].len());
        return Ok(());
    }
    let dump = Path::new(&args[1]);
    let mut seed = 0u32;
    let mut out_json: Option<String> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                seed = args[i + 1].parse()?;
                i += 1;
            }
            "--json" => {
                out_json = Some(args[i + 1].clone());
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    let meta = load_json(&dump.join("input.json"));
    let data = npy::read_2d(&dump.join("input.npy"))?;
    let raw = Raw {
        data,
        ch_names: meta["ch_names"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect(),
        ch_types: meta["types"].as_array().unwrap().iter().map(|s| ty(s.as_str().unwrap())).collect(),
        sfreq: meta["sfreq"].as_f64().unwrap(),
    };
    let opts = CleanOptions { ransac_seed: seed, keep_intermediates: true, keep_ar_input: true };
    let mut rep = CleanReport::default();
    let t = std::time::Instant::now();
    let res = clean::clean_mne_raw_with(raw, "fixture", &opts, &mut rep);
    let rust_secs = t.elapsed().as_secs_f64();
    let timing = load_json(&dump.join("timing.json"));
    let mut report = serde_json::Map::new();
    report.insert("dump".into(), json!(dump.to_string_lossy()));
    report.insert("rust_seconds".into(), json!(rust_secs));
    report.insert("python_seconds".into(), timing["clean_mne_raw_seconds"].clone());
    report.insert("rust_stage_seconds".into(), json!(rep.timings));
    let py_err = timing["error"].as_str().map(|s| s.to_string());
    report.insert("python_error".into(), json!(py_err));
    report.insert("rust_error".into(), json!(res.as_ref().err().map(|e| e.to_string())));

    // ---- montage
    if dump.join("montage.json").exists() {
        let m = load_json(&dump.join("montage.json"));
        let mut worst = 0.0f64;
        for (k, n) in rep.eeg_names.iter().enumerate() {
            let pl = &m["loc"][n];
            for d in 0..3 {
                let p = f(&pl[d]);
                let r = rep.eeg_loc[k][d];
                if !(p.is_nan() && r.is_nan()) {
                    worst = worst.max((p - r).abs());
                }
            }
        }
        report.insert("montage_loc_max_abs_diff_m".into(), json!(worst));
    }
    // ---- fix_bad input
    if dump.join("fixbad_in.npy").exists() && !rep.fixbad_in.is_empty() {
        let py = npy::read_2d(&dump.join("fixbad_in.npy"))?;
        let (a, r, _) = cmp_rows(&rep.fixbad_in, &py);
        report.insert("fixbad_in".into(), json!({"max_abs": a, "max_rel": r}));
    }
    // ---- noisy channels calls: 0 = fix_bad, then PREP calls
    let mut rs_calls = vec![];
    if let Some(n) = &rep.fixbad_noisy {
        rs_calls.push(n.clone());
    }
    rs_calls.extend(rep.prep.noisy_calls.iter().cloned());
    let mut ncmp = vec![];
    let mut k = 0;
    while dump.join(format!("noisy_{k}.json")).exists() {
        let py = load_json(&dump.join(format!("noisy_{k}.json")));
        match rs_calls.get(k) {
            Some(r) => ncmp.push(noisy_cmp(&py, r)),
            None => ncmp.push(json!({"missing_in_rust": true})),
        }
        k += 1;
    }
    report.insert("noisy_calls_python".into(), json!(k));
    report.insert("noisy_calls_rust".into(), json!(rs_calls.len()));
    report.insert("noisy".into(), json!(ncmp));
    // ---- fix_bad output
    if dump.join("fixbad_out.json").exists() {
        let fo = load_json(&dump.join("fixbad_out.json"));
        let pb = strs(&fo["bads"]);
        let rb: BTreeSet<String> = rep.fixbad_bads.iter().cloned().collect();
        let py = npy::read_2d(&dump.join("fixbad_out.npy"))?;
        let (a, r, _) = if rep.fixbad_out.is_empty() { (f64::NAN, f64::NAN, vec![]) } else { cmp_rows(&rep.fixbad_out, &py) };
        report.insert(
            "fixbad_out".into(),
            json!({"bads_py": pb, "bads_rs": rb, "identical": pb == rb, "max_abs": a, "max_rel": r}),
        );
    }
    // ---- PREP
    let prep = load_json(&dump.join("prep.json"));
    let mut pj = serde_json::Map::new();
    pj.insert("python_error".into(), prep["robust_reference_error"].clone());
    pj.insert("rust_error".into(), json!(rep.prep_error));
    pj.insert(
        "same_outcome".into(),
        json!(prep["robust_reference_error"].as_str().map(|s| s.to_string()).is_some() == rep.prep_error.is_some()),
    );
    if dump.join("prep_line_clean.npy").exists() && !rep.prep.line_clean.is_empty() {
        let py = npy::read_2d(&dump.join("prep_line_clean.npy"))?;
        let (a, r, _) = cmp_rows(&rep.prep.line_clean, &py);
        pj.insert("line_clean".into(), json!({"max_abs": a, "max_rel": r}));
    }
    if prep.get("still_noisy_channels").is_some() {
        pj.insert("still_noisy_py".into(), prep["still_noisy_channels"].clone());
        pj.insert("still_noisy_rs".into(), json!(rep.prep.still_noisy_channels));
        pj.insert("interpolated_py".into(), prep["interpolated_channels"].clone());
        pj.insert("interpolated_rs".into(), json!(rep.prep.interpolated_channels));
        pj.insert("robust_bad_all_py".into(), prep["robust_noisy"]["bad_all"].clone());
        pj.insert("robust_bad_all_rs".into(), json!(rep.prep.robust_bad_all));
    }
    report.insert("prep".into(), Value::Object(pj));
    // ---- AutoReject input
    if dump.join("ar_in.npy").exists() && !rep.ar_in.is_empty() {
        let py = npy::read_2d(&dump.join("ar_in.npy"))?;
        let (a, r, _) = cmp_rows(&rep.ar_in, &py);
        report.insert("ar_in".into(), json!({"max_abs": a, "max_rel": r}));
    }
    // ---- AutoReject
    let ar = load_json(&dump.join("autoreject.json"));
    if ar.get("threshes").is_some() && !rep.ar.threshes.is_empty() {
        let mut th = vec![];
        let mut worst = 0.0f64;
        let mut n_eq = 0;
        for (c, n) in rep.ar.ch_names.iter().enumerate() {
            let p = f(&ar["threshes"][n]);
            let r = rep.ar.threshes[c];
            if p == r {
                n_eq += 1;
            }
            worst = worst.max(((p - r) / p).abs());
            th.push(json!({"ch": n, "py": p, "rs": r}));
        }
        let pc = f(&ar["consensus"]["eeg"]);
        let pn = ar["n_interpolate"]["eeg"].as_u64().unwrap() as usize;
        let pbe: Vec<bool> = ar["bad_epochs"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
        let n_diff_epochs = pbe.iter().zip(&rep.ar.bad_epochs).filter(|(a, b)| a != b).count();
        // BO traces
        let mut bo_same = 0;
        let mut bo_first_diff = vec![];
        let mut bo_max_rel = 0.0f64;
        for (c, ev) in rep.ar.bo_evals.iter().enumerate() {
            let pe: Vec<(f64, f64)> =
                ar["bo"][c]["evals"].as_array().unwrap().iter().map(|p| (f(&p[0]), f(&p[1]))).collect();
            // the BO proposes points from the threshold candidate grid; compare traces with a
            // relative tolerance (candidates themselves carry ~1e-15 relative noise)
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs());
            let d = ev
                .iter()
                .zip(&pe)
                .position(|(r, p)| !(close(r.0, p.0) && close(r.1, p.1)))
                .or(if ev.len() != pe.len() { Some(ev.len().min(pe.len())) } else { None });
            for (r, p) in ev.iter().zip(&pe) {
                bo_max_rel = bo_max_rel.max(((r.0 - p.0) / p.0).abs()).max(((r.1 - p.1) / p.1).abs());
            }
            match d {
                None => {
                    bo_same += 1;
                    bo_first_diff.push(json!(null));
                }
                Some(d) => bo_first_diff.push(json!(d)),
            }
        }
        // loss
        let mut lw = 0.0f64;
        for (ci, row) in rep.ar.loss.iter().enumerate() {
            for (ji, folds) in row.iter().enumerate() {
                for (fi, &v) in folds.iter().enumerate() {
                    let p = f(&ar["loss"]["eeg"][ci][ji][fi]);
                    if p.is_finite() || v.is_finite() {
                        lw = lw.max(((p - v) / p).abs());
                    }
                }
            }
        }
        report.insert(
            "autoreject".into(),
            json!({
                "thresholds_identical": n_eq, "n_channels": rep.ar.ch_names.len(),
                "thresholds_max_rel_diff": worst, "thresholds": th,
                "consensus_py": pc, "consensus_rs": rep.ar.consensus,
                "n_interpolate_py": pn, "n_interpolate_rs": rep.ar.n_interpolate,
                "loss_max_rel_diff": lw,
                "bad_epochs_py": pbe.iter().filter(|b| **b).count(),
                "bad_epochs_rs": rep.ar.bad_epochs.iter().filter(|b| **b).count(),
                "bad_epochs_n_differing": n_diff_epochs,
                "exact_lapack_backend": cobrad_hep::clean::blas::exact().is_some(), "bo_traces_identical": bo_same, "bo_max_rel_diff": bo_max_rel, "bo_first_diff_index": bo_first_diff,
            }),
        );
    }
    // ---- final output
    if let Ok(Some(out)) = &res {
        if dump.join("cleaned.npy").exists() {
            let cj = load_json(&dump.join("cleaned.json"));
            let py = npy::read_2d(&dump.join("cleaned.npy"))?;
            let pn: Vec<String> = cj["ch_names"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
            let pt: Vec<String> = cj["types"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
            let rt: Vec<String> = out.ch_types.iter().map(|t| t.as_str().to_string()).collect();
            let (a, r, per) = cmp_rows(&out.data, &py);
            let perj: Vec<Value> = per
                .iter()
                .zip(&out.ch_names)
                .map(|((d, rr), n)| json!({"ch": n, "max_abs": d, "max_rel": rr}))
                .collect();
            report.insert(
                "cleaned".into(),
                json!({"names_identical": pn == out.ch_names, "types_identical": pt == rt,
                       "max_abs": a, "max_rel": r, "per_channel": perj}),
            );
        }
    }
    let rj = Value::Object(report);
    let s = serde_json::to_string_pretty(&rj)?;
    if let Some(p) = out_json {
        std::fs::write(p, &s)?;
    }
    println!("{s}");
    Ok(())
}

