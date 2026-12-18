//! Validate `features::network` and `features::brain_heart` against Python dumps.
//!
//! Usage:
//!   brain_heart_check graphs  <graphs.json>             (validation/network_reference.py)
//!   brain_heart_check network <network.json dir>        (validation/network_reference.py)
//!   brain_heart_check bh <ref_dir> <segment.parquet>... [--pid PID]   (validation/brain_heart_reference.py)
//!
//! Prints a JSON summary and exits non-zero on any mismatch of discrete outputs.

use cobrad_hep::features::brain_heart::{self, BhDebug, BANDS};
use cobrad_hep::features::network::{self, Graph};
use cobrad_hep::npy;
use cobrad_hep::output::read_segment;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn jf(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) if s == "nan" => f64::NAN,
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::String(s) => s.parse::<f64>().unwrap(),
        Value::Null => f64::NAN,
        _ => panic!("not a float: {v}"),
    }
}

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

fn rel(a: f64, b: f64) -> f64 {
    if same(a, b) {
        0.0
    } else if a.is_nan() || b.is_nan() {
        f64::INFINITY
    } else {
        (a - b).abs() / a.abs().max(b.abs()).max(1e-300)
    }
}

fn check_graphs(path: &Path) -> bool {
    let gs: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut bad = 0;
    let mut worst = [0.0f64; 4];
    let t0 = Instant::now();
    for (k, g) in gs.iter().enumerate() {
        let n = g["n"].as_u64().unwrap() as usize;
        let mut adj = vec![vec![false; n]; n];
        for e in g["edges"].as_array().unwrap() {
            let (u, v) = (e[0].as_u64().unwrap() as usize, e[1].as_u64().unwrap() as usize);
            adj[u][v] = true;
            adj[v][u] = true;
        }
        let gr = Graph::from_adj(&adj);
        let tr = network::transitivity(&gr);
        let ge = network::global_efficiency(&gr);
        let asr = network::degree_assortativity(&gr);
        let comms = network::label_propagation(&gr, 100_000).unwrap();
        let md = network::modularity(&gr, &comms);
        let py_comms: Vec<Vec<usize>> = g["communities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect())
            .collect();
        let pa = match &g["assortativity"] {
            Value::String(s) if s.starts_with("exception") => f64::NAN,
            v => jf(v),
        };
        let vals = [(tr, jf(&g["transitivity"])), (ge, jf(&g["global_efficiency"])), (asr, pa), (md, jf(&g["modularity"]))];
        let mut ok = comms == py_comms;
        for (i, (r, p)) in vals.iter().enumerate() {
            worst[i] = worst[i].max(rel(*r, *p));
            ok &= same(*r, *p);
        }
        if !ok {
            bad += 1;
            if bad <= 5 {
                eprintln!("graph {k} (n={n}): rust {:?} py {:?} comms_eq={}", vals.map(|v| v.0), vals.map(|v| v.1), comms == py_comms);
            }
        }
    }
    println!(
        "{}",
        json!({"mode": "graphs", "n_graphs": gs.len(), "mismatching_graphs": bad,
               "max_rel": {"transitivity": worst[0], "global_efficiency": worst[1], "assortativity": worst[2], "modularity": worst[3]},
               "rust_s": t0.elapsed().as_secs_f64()})
    );
    bad == 0
}

fn check_network(dir: &Path) -> bool {
    let wins: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(dir.join("network.json")).unwrap()).unwrap();
    let mut bad = 0;
    let mut worst = 0.0f64;
    let t0 = Instant::now();
    for w in &wins {
        let x = npy::read_2d(&dir.join(w["file"].as_str().unwrap())).unwrap();
        let sf = w["sfreq"].as_f64().unwrap();
        let rows: Vec<&[f64]> = x.iter().map(|r| r.as_slice()).collect();
        let bands: Vec<(f64, f64)> = BANDS.iter().map(|b| (b.1, b.2)).collect();
        let res = network::network_features_multi(&rows, sf, &bands, 0.2);
        for (bi, b) in BANDS.iter().enumerate() {
            let py: Vec<f64> = w["result"][b.0].as_array().unwrap().iter().map(jf).collect();
            let r = [res[bi].0, res[bi].1, res[bi].2, res[bi].3];
            for k in 0..4 {
                worst = worst.max(rel(r[k], py[k]));
            }
            if !(0..4).all(|k| same(r[k], py[k])) {
                bad += 1;
                if bad <= 5 {
                    eprintln!("{} {}: rust {:?} py {:?}", w["file"], b.0, r, py);
                }
            }
        }
    }
    // single-band API on the first window
    let x = npy::read_2d(&dir.join(wins[0]["file"].as_str().unwrap())).unwrap();
    let single = network::compute_network_features(&x, 256.0, (8.0, 12.0), 0.2);
    let py: Vec<f64> = wins[0]["result"]["alpha"].as_array().unwrap().iter().map(jf).collect();
    let single_ok = same(single.0, py[0]) && same(single.1, py[1]) && same(single.2, py[2]) && same(single.3, py[3]);
    println!(
        "{}",
        json!({"mode": "network", "n_windows": wins.len(), "mismatching_window_bands": bad, "max_rel": worst,
               "single_band_api_ok": single_ok, "rust_s": t0.elapsed().as_secs_f64()})
    );
    bad == 0 && single_ok
}

fn read_npy_or_empty(p: &Path) -> Vec<f64> {
    if p.exists() {
        npy::read_f64(p).map(|v| v.0).unwrap_or_default()
    } else {
        vec![]
    }
}

fn check_bh(refdir: &Path, segs: &[PathBuf], pid: &str) -> bool {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(refdir.join("reference.json")).unwrap()).unwrap();
    let raws: Vec<_> = segs.iter().map(|p| read_segment(p).unwrap().0).collect();
    let t0 = Instant::now();
    let mut dbg: Vec<BhDebug> = Vec::new();
    let step = meta["step_sec"].as_f64().unwrap_or(5.0);
    let res = brain_heart::compute_brain_heart_coupling_debug(&raws, pid, step, Some(&mut dbg));
    let rust_s = t0.elapsed().as_secs_f64();
    let mut all_ok = true;
    let mut files = Vec::new();
    for (fi, fm) in meta["files"].as_array().unwrap().iter().enumerate() {
        if fi >= dbg.len() {
            all_ok = false;
            files.push(json!({"missing_rust_file": fi}));
            continue;
        }
        let d = &dbg[fi];
        let pre = refdir.join(format!("f{fi}_"));
        let p = |s: &str| PathBuf::from(format!("{}{}", pre.display(), s));
        let mut rep = serde_json::Map::new();
        rep.insert("skipped_py".into(), fm["skipped"].clone());
        rep.insert("skipped_rust".into(), json!(d.skipped.clone()));
        if fm["skipped"].is_string() || d.skipped.is_some() {
            all_ok &= fm["skipped"].as_str() == d.skipped.as_deref();
            files.push(Value::Object(rep));
            continue;
        }
        let maxrel = |a: &[f64], b: &[f64]| -> f64 {
            if a.len() != b.len() {
                return f64::INFINITY;
            }
            let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
            a.iter().zip(b).fold(0.0f64, |m, (x, y)| if same(*x, *y) { m } else { m.max((x - y).abs() / scale) })
        };
        let ecg_filt = read_npy_or_empty(&p("ecg_filt.npy"));
        let nk_clean = read_npy_or_empty(&p("nk_clean.npy"));
        let quality = read_npy_or_empty(&p("quality.npy"));
        let ecg_q = read_npy_or_empty(&p("ecg_quality_filtered.npy"));
        let rp_proc = read_npy_or_empty(&p("rpeaks_process.npy"));
        let rp = read_npy_or_empty(&p("rpeaks.npy"));
        let rp_rust: Vec<f64> = d.rpeaks.iter().map(|&v| v as f64).collect();
        let rpp_rust: Vec<f64> = d.rpeaks_process.iter().map(|&v| v as f64).collect();
        let fallback_py = fm["fallback"].as_bool().unwrap_or(false);
        rep.insert("fallback_py".into(), json!(fallback_py));
        rep.insert("fallback_rust".into(), json!(d.fallback));
        rep.insert("ecg_filt_max_rel".into(), json!(maxrel(&d.ecg_filt, &ecg_filt)));
        rep.insert("ecg_clean_max_rel".into(), json!(maxrel(&d.nk_clean, &nk_clean)));
        let qrel = maxrel(&d.quality, &quality);
        rep.insert("quality_max_abs".into(), json!(qrel));
        let qmask_py: Vec<bool> = quality.iter().map(|&q| q > 0.5).collect();
        let qmask_rs: Vec<bool> = d.quality.iter().map(|&q| q > 0.5).collect();
        let qmask_eq = qmask_py == qmask_rs;
        rep.insert("quality_mask_equal".into(), json!(qmask_eq));
        rep.insert("quality_bad_samples".into(), json!(qmask_py.iter().filter(|m| !**m).count()));
        rep.insert("ecg_quality_filtered_max_rel".into(), json!(maxrel(&d.ecg_quality_filtered, &ecg_q)));
        let rpp_eq = rp_proc == rpp_rust;
        let rp_eq = rp == rp_rust;
        rep.insert("rpeaks_process_equal".into(), json!(rpp_eq));
        rep.insert("n_rpeaks_process".into(), json!(rp_proc.len()));
        rep.insert("rpeaks_equal".into(), json!(rp_eq));
        rep.insert("n_rpeaks".into(), json!(rp.len()));
        // per-window metrics
        let win = npy::read_2d(&p("windows.npy")).unwrap_or_default(); // rows: [sd1, sd2, (eff, clu, mod, ass) x 5]
        let mut n_win_bad = 0;
        let mut worst_metric = 0.0f64;
        let mut worst_hrv = 0.0f64;
        if win.len() != d.windows.len() {
            n_win_bad = usize::MAX;
        } else {
            for (wi, row) in win.iter().enumerate() {
                let r = &d.windows[wi];
                let mut ok = true;
                for k in 0..2 {
                    worst_hrv = worst_hrv.max(rel(r[k], row[k]));
                    ok &= same(r[k], row[k]);
                }
                for k in 2..row.len() {
                    worst_metric = worst_metric.max(rel(r[k], row[k]));
                    ok &= same(r[k], row[k]);
                }
                if !ok {
                    n_win_bad += 1;
                    if n_win_bad <= 3 {
                        eprintln!("file {fi} window {wi}: rust {:?}\n   py {:?}", r, row);
                    }
                }
            }
        }
        rep.insert("n_windows".into(), json!(win.len()));
        rep.insert("windows_not_bit_identical".into(), json!(n_win_bad));
        rep.insert("window_metric_max_rel".into(), json!(worst_metric));
        rep.insert("window_sd_max_rel".into(), json!(worst_hrv));
        all_ok &= rpp_eq && rp_eq && qmask_eq && n_win_bad == 0 && fallback_py == d.fallback;
        files.push(Value::Object(rep));
    }
    // averaged tables
    let mut tables = serde_json::Map::new();
    match &res {
        Ok(map) => {
            for b in BANDS.iter() {
                let t = &map[b.0];
                let p = refdir.join(format!("avg_{}.npy", b.0));
                let py = if p.exists() { npy::read_2d(&p).unwrap() } else { vec![] };
                let ok = py.len() == t.n_rows()
                    && py.iter().enumerate().all(|(i, row)| {
                        let r = t.row(i);
                        row.iter().zip(r.iter()).all(|(a, b)| same(*a, *b))
                    });
                all_ok &= ok;
                tables.insert(b.0.to_string(), json!({"rows_py": py.len(), "rows_rust": t.n_rows(), "identical": ok}));
            }
        }
        Err(e) => {
            // Python raised too, with the same message
            all_ok &= meta["error"].as_str().is_some_and(|m| m.contains(&e.to_string()));
            tables.insert("error".into(), json!(e.to_string()));
        }
    }
    println!(
        "{}",
        json!({"mode": "bh", "pid": pid, "exact_lapack": cobrad_hep::features::nk::exact_lapack_available(), "files": files, "tables": tables, "python_s": meta["python_s"],
               "rust_s": rust_s, "all_ok": all_ok})
    );
    all_ok
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ok = match args.get(1).map(|s| s.as_str()) {
        Some("graphs") => check_graphs(Path::new(&args[2])),
        Some("network") => check_network(Path::new(&args[2])),
        Some("bh") => {
            let refdir = PathBuf::from(&args[2]);
            let mut segs = Vec::new();
            let mut pid = "PID".to_string();
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--pid" {
                    pid = args[i + 1].clone();
                    i += 2;
                } else {
                    segs.push(PathBuf::from(&args[i]));
                    i += 1;
                }
            }
            check_bh(&refdir, &segs, &pid)
        }
        _ => {
            eprintln!("usage: brain_heart_check graphs|network|bh ...");
            false
        }
    };
    std::process::exit(if ok { 0 } else { 1 });
}
