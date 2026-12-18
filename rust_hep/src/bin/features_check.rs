//! Validate the Rust port of `eeg_data_to_features` / `read_edf_mne` / `process_file` against
//! dumps of the original Python code (`validation/eeg_features_reference.py`).
//!
//! Usage:
//!   features_check features  SEGMENT.parquet PY_DIR        (PY_DIR from `... features X.pkl PY_DIR`)
//!   features_check edfmeta   FILE.edf        PY_DIR        (PY_DIR from `... metadata FILE.edf PY_DIR`)
//!   features_check recording PROJECT_DIR PY_WORKDIR RUST_OUT [--files a.edf,b.edf]
//!       runs `process_recording` on every EDF of PROJECT_DIR and compares each parquet row with
//!       PY_WORKDIR/parquet_results/<project>/<name>.parquet (column names, order, arrow types,
//!       values), and the cleaned chunk with PY_WORKDIR/pickles_parquet/<project>/<name>.parquet
//!       (the Python pickle converted by pickle_to_segment_parquet.py) when present.
use arrow::array::{Array, AsArray};
use arrow::datatypes::{DataType, Float64Type, Int64Type, TimestampNanosecondType};
use cobrad_hep::features::recording::PyVal;
use cobrad_hep::features::{self, eeg_data_to_features, process_recording, read_edf_mne, RecordingOptions};
use cobrad_hep::{npy, output};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn rel(a: f64, b: f64) -> f64 {
    if a.is_nan() && b.is_nan() {
        return 0.0;
    }
    if a == b {
        return 0.0;
    }
    let d = (a - b).abs();
    let m = a.abs().max(b.abs());
    if m == 0.0 {
        d
    } else {
        d / m
    }
}

/// Column family: the column name with the channel suffix (" EEG <ch>" / "_EEG <ch>") removed.
fn family(name: &str) -> String {
    match name.find("_EEG ") {
        Some(i) => format!("{}_EEG *", &name[..i]),
        None => name.to_string(),
    }
}

#[derive(Default)]
struct Stats {
    // family -> (n, n_exact, max_rel)
    fam: BTreeMap<String, (usize, usize, f64)>,
    failures: Vec<String>,
}

impl Stats {
    fn num(&mut self, name: &str, a: f64, b: f64) {
        let r = rel(a, b);
        let e = self.fam.entry(family(name)).or_insert((0, 0, 0.0));
        e.0 += 1;
        if a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) {
            e.1 += 1;
        }
        if r > e.2 {
            e.2 = r;
        }
        if r > 1e-9 {
            self.failures.push(format!("{name}: rust {a:e} python {b:e} rel {r:e}"));
        }
    }
    fn scaled(&mut self, fam: &str, name: &str, a: f64, b: f64, scale: f64) {
        let r = if a == b { 0.0 } else { (a - b).abs() / scale.abs() };
        let e = self.fam.entry(fam.to_string()).or_insert((0, 0, 0.0));
        e.0 += 1;
        if a.to_bits() == b.to_bits() {
            e.1 += 1;
        }
        e.2 = e.2.max(r);
        if !(r <= 1e-9) {
            self.failures.push(format!("{name}: rust {a:e} python {b:e} |diff|/std {r:e}"));
        }
    }
    fn exact(&mut self, name: &str, ok: bool, msg: String) {
        let e = self.fam.entry(family(name)).or_insert((0, 0, 0.0));
        e.0 += 1;
        if ok {
            e.1 += 1;
        } else {
            e.2 = f64::INFINITY;
            self.failures.push(msg);
        }
    }
    fn print(&self, title: &str) -> bool {
        println!("== {title}");
        println!("  {:<44} {:>6} {:>8} {:>10}", "column (family)", "n", "bitexact", "max rel");
        for (k, (n, ex, r)) in &self.fam {
            println!("  {:<44} {:>6} {:>8} {:>10.2e}", k, n, ex, r);
        }
        for f in self.failures.iter().take(30) {
            println!("  FAIL {f}");
        }
        if self.failures.len() > 30 {
            println!("  ... {} more failures", self.failures.len() - 30);
        }
        println!("  -> {}", if self.failures.is_empty() { "OK" } else { "MISMATCH" });
        self.failures.is_empty()
    }
}

fn load_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|_| panic!("read {:?}", p))).unwrap()
}

fn jf(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) => match s.as_str() {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            s => s.parse().unwrap(),
        },
        _ => f64::NAN,
    }
}

fn cmd_features(seg: &Path, py: &Path) -> bool {
    let (raw, _) = output::read_segment(seg).expect("read segment");
    let t0 = std::time::Instant::now();
    let f = eeg_data_to_features(&raw, 5.0, 5.0).expect("features");
    let dt = t0.elapsed().as_secs_f64();
    let meta = load_json(&py.join("meta.json"));
    let meta = meta.as_array().unwrap();
    let mut st = Stats::default();
    st.exact("<key count>", meta.len() == f.meta.len(), format!("key count rust {} python {}", f.meta.len(), meta.len()));
    for (i, e) in meta.iter().enumerate() {
        let k = e[0].as_str().unwrap();
        let ty = e[1].as_str().unwrap();
        let Some((rk, rv)) = f.meta.get(i) else { break };
        st.exact("<key order>", rk == k, format!("key {i}: rust {rk} python {k}"));
        let py_int = ty == "int";
        st.exact("<int/float type>", py_int == f.meta_is_int[i], format!("{k}: python type {ty}, rust is_int {}", f.meta_is_int[i]));
        st.num(k, *rv, jf(&e[2]));
    }
    // per-window arrays
    let (psd, pshape) = npy::read_f64(&py.join("psd.npy")).unwrap();
    let (mpf, _) = npy::read_f64(&py.join("mpf.npy")).unwrap();
    let (dfq, _) = npy::read_f64(&py.join("dominant_freq.npy")).unwrap();
    let (freqs, _) = npy::read_f64(&py.join("freqs.npy")).unwrap();
    let nwin = f.window_starts.len();
    let nf = f.freqs.len();
    st.exact("<window shape>", pshape == vec![f.ch_names.len() * nwin, nf], format!("psd shape python {:?}", pshape));
    for (k, &fr) in freqs.iter().enumerate() {
        st.num("window freqs", f.freqs[k], fr);
    }
    let mut w = Stats::default();
    for c in 0..f.ch_names.len() {
        for j in 0..nwin {
            for k in 0..nf {
                w.num("window psd", f.psd[c][j][k], psd[(c * nwin + j) * nf + k]);
            }
            w.num("window mpf", f.mpf[c][j], mpf[c * nwin + j]);
            w.num("window dominant_freq", f.dominant_freq[c][j], dfq[c * nwin + j]);
        }
    }
    let py_t = load_json(&py.join("timing.json"));
    println!(
        "{}: {} EEG channels x {} windows; rust {:.3} s, python {:.2} s (network features stubbed: {})",
        seg.display(),
        f.ch_names.len(),
        nwin,
        dt,
        jf(&py_t["seconds"]),
        py_t["stub_network"]
    );
    let a = st.print("meta");
    let b = w.print("per-window arrays");
    a && b
}

fn cmd_edfmeta(edf: &Path, py: &Path) -> bool {
    let (m, _) = read_edf_mne(edf).expect("read");
    let pj = load_json(&py.join("edf_meta.json"));
    let pj = pj.as_array().unwrap();
    let mut st = Stats::default();
    st.exact("<key count>", pj.len() == m.0.len(), format!("rust {} python {}", m.0.len(), pj.len()));
    for (i, e) in pj.iter().enumerate() {
        let k = e[0].as_str().unwrap();
        let ty = e[1].as_str().unwrap();
        let (rk, rv) = &m.0[i];
        st.exact("<key order>", rk == k, format!("key {i}: rust {rk} python {k}"));
        match (ty, rv) {
            ("float", PyVal::Float(x)) => st.num(k, *x, jf(&e[2])),
            ("int", PyVal::Int(x)) => st.exact(k, Some(*x) == e[2].as_i64(), format!("{k}: {x} vs {}", e[2])),
            ("int64", PyVal::NpInt(x)) => st.exact(k, x.to_string() == e[2].as_str().unwrap(), format!("{k}: {x} vs {}", e[2])),
            ("str", PyVal::Str(s)) | ("datetime", PyVal::Str(s)) => st.exact(k, s == e[2].as_str().unwrap(), format!("{k}: {s:?} vs {}", e[2])),
            ("datetime", PyVal::DateTimeUtc(_)) | ("Annotations", PyVal::Str(_)) | ("none", _) | ("list", _) => {
                let rs = match rv {
                    PyVal::Str(s) => s.clone(),
                    PyVal::None => "None".into(),
                    other => other.py_str(),
                };
                let ps = match &e[2] {
                    Value::Null => "None".to_string(),
                    Value::String(s) => s.clone(),
                    Value::Array(a) => features::pyfmt::py_str_list(&a.iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>()),
                    v => v.to_string(),
                };
                let tok = match (ty, rv) {
                    ("none", PyVal::None) | ("list", PyVal::StrList(_)) | ("datetime", PyVal::DateTimeUtc(_)) | ("Annotations", PyVal::Str(_)) => true,
                    _ => false,
                };
                st.exact(k, tok && rs == ps, format!("{k}: rust {rs:?} ({rv:?}) python {ps:?} ({ty})"));
            }
            _ => st.exact(k, false, format!("{k}: type mismatch python {ty} rust {rv:?}")),
        }
    }
    st.print(&format!("read_edf_mne {}", edf.display()))
}

/// One parquet row as (name, arrow type, value).
fn read_row(path: &Path) -> Vec<(String, DataType, PyVal)> {
    let f = std::fs::File::open(path).unwrap_or_else(|_| panic!("open {:?}", path));
    let rd = ParquetRecordBatchReaderBuilder::try_new(f).unwrap().build().unwrap();
    let mut out = Vec::new();
    for b in rd {
        let b = b.unwrap();
        let schema = b.schema();
        for (i, fld) in schema.fields().iter().enumerate() {
            let c = b.column(i);
            let v = match fld.data_type() {
                DataType::Float64 => PyVal::Float(c.as_primitive::<Float64Type>().value(0)),
                DataType::Int64 => PyVal::Int(c.as_primitive::<Int64Type>().value(0)),
                DataType::Utf8 => PyVal::Str(c.as_string::<i32>().value(0).to_string()),
                DataType::LargeUtf8 => PyVal::Str(c.as_string::<i64>().value(0).to_string()),
                DataType::Null => PyVal::None,
                DataType::Boolean => PyVal::Bool(c.as_boolean().value(0)),
                DataType::Timestamp(_, _) => {
                    let ns = c.as_primitive::<TimestampNanosecondType>().value(0);
                    PyVal::DateTimeUtc(chrono::DateTime::from_timestamp_nanos(ns).naive_utc())
                }
                DataType::List(_) => {
                    let l = c.as_list::<i32>().value(0);
                    if l.data_type() == &DataType::Null {
                        PyVal::StrList(vec![])
                    } else {
                        let s = l.as_string::<i32>();
                        PyVal::StrList((0..s.len()).map(|j| s.value(j).to_string()).collect())
                    }
                }
                t => PyVal::Str(format!("<unsupported {t:?}>")),
            };
            out.push((fld.name().clone(), fld.data_type().clone(), v));
        }
    }
    out
}

fn compare_rows(rust: &[(String, DataType, PyVal)], py: &[(String, DataType, PyVal)], st: &mut Stats) {
    st.exact("<column count>", rust.len() == py.len(), format!("columns rust {} python {}", rust.len(), py.len()));
    for (i, (pk, pt, pv)) in py.iter().enumerate() {
        let Some((rk, rt, rv)) = rust.get(i) else { break };
        st.exact("<column order>", rk == pk, format!("column {i}: rust {rk} python {pk}"));
        st.exact("<arrow type>", rt == pt, format!("{pk}: type rust {rt:?} python {pt:?}"));
        match (rv, pv) {
            (PyVal::Float(a), PyVal::Float(b)) => {
                // Channel means of the (high-passed, ~zero-mean) cleaned signal are pure rounding
                // noise (~1e-22 V vs a std of ~1e-5 V); a relative diff is meaningless there, so
                // these columns are scored as |diff| / std of the same channel.
                if let Some(std_key) = mean_scale_key(pk) {
                    let s = py.iter().find(|c| c.0 == std_key).and_then(|c| if let PyVal::Float(v) = c.2 { Some(v) } else { None });
                    if let Some(s) = s {
                        st.scaled(&format!("{} (|diff|/std)", family(pk)), pk, *a, *b, s);
                        continue;
                    }
                }
                st.num(pk, *a, *b)
            }
            (a, b) => st.exact(pk, a == b, format!("{pk}: rust {a:?} python {b:?}")),
        }
    }
}

fn mean_scale_key(k: &str) -> Option<String> {
    if k == "overall_mean" {
        Some("overall_std".into())
    } else {
        k.strip_prefix("mean_EEG ").map(|ch| format!("std_EEG {ch}"))
    }
}

/// Features computed by Rust from the *Python* cleaned chunk vs the Python parquet row: isolates
/// `eeg_data_to_features` from ulp-level differences in the cleaning pipeline.
fn compare_features_on_py_chunk(f: &features::EegFeatures, py: &[(String, DataType, PyVal)], st: &mut Stats) {
    for (k, v) in &f.meta {
        match py.iter().find(|c| &c.0 == k) {
            Some((_, _, PyVal::Float(b))) => st.num(k, *v, *b),
            Some((_, _, PyVal::Int(b))) => st.exact(k, *v == *b as f64, format!("{k}: rust {v} python {b}")),
            other => st.exact(k, false, format!("{k}: python {other:?}")),
        }
    }
}

fn cmd_recording(proj: &Path, pyw: &Path, out: &Path, files: Option<Vec<String>>) -> bool {
    let project = proj.file_name().unwrap().to_string_lossy().to_string();
    let proj = std::fs::canonicalize(proj).unwrap();
    let mut edfs: Vec<PathBuf> = std::fs::read_dir(&proj)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x.eq_ignore_ascii_case("edf")).unwrap_or(false))
        .collect();
    edfs.sort();
    if let Some(fl) = &files {
        edfs.retain(|p| fl.contains(&p.file_name().unwrap().to_string_lossy().to_string()));
    }
    let opts = RecordingOptions { out_dir: out.to_path_buf(), skip_existing: false, ..Default::default() };
    let py_timing = std::fs::read_to_string(pyw.join("py_timing.json")).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok());
    let mut all_ok = true;
    let mut rows_st = Stats::default();
    let mut seg_st = Stats::default();
    let mut pyc_st = Stats::default();
    for edf in &edfs {
        let t0 = std::time::Instant::now();
        let rows = process_recording(edf, &project, &opts).expect("process_recording");
        let dt = t0.elapsed().as_secs_f64();
        let fname = edf.file_name().unwrap().to_string_lossy().to_string();
        let pyt = py_timing.as_ref().and_then(|v| v.get(&fname)).map(jf).unwrap_or(f64::NAN);
        println!("{fname}: {} row(s); rust {dt:.1} s, python {pyt:.1} s", rows.len());
        for r in &rows {
            let pyp = pyw.join("parquet_results").join(&project).join(format!("{}.parquet", r.name));
            if !pyp.exists() {
                println!("  {}: no python parquet", r.name);
                all_ok = false;
                continue;
            }
            let rr = read_row(&r.parquet_path);
            let pr = read_row(&pyp);
            let mut st = Stats::default();
            compare_rows(&rr, &pr, &mut st);
            let n_float = pr.iter().filter(|c| matches!(c.2, PyVal::Float(_))).count();
            let max_rel = st.fam.values().filter(|v| v.2.is_finite()).map(|v| v.2).fold(0.0, f64::max);
            println!(
                "  {}: {} columns ({} float), schema {}, failures {}, max rel {:.2e}  [clean {:.1} s, features {:.2} s]",
                r.name,
                pr.len(),
                n_float,
                if st.failures.iter().any(|f| f.contains("type") || f.contains("column")) { "DIFFERS" } else { "identical" },
                st.failures.len(),
                max_rel,
                r.seconds_clean,
                r.seconds_features
            );
            for f in st.failures.iter().take(10) {
                println!("    FAIL {f}");
            }
            compare_rows(&rr, &pr, &mut rows_st);
            // cleaned segment
            let pseg = pyw.join("pickles_parquet").join(&project).join(format!("{}.parquet", r.name));
            if let (Some(cp), true) = (&r.cleaned_path, pseg.exists()) {
                let (a, _) = output::read_segment(cp).unwrap();
                let (b, _) = output::read_segment(&pseg).unwrap();
                seg_st.exact("cleaned ch_names", a.ch_names == b.ch_names, format!("{}: {:?} vs {:?}", r.name, a.ch_names, b.ch_names));
                seg_st.exact("cleaned n_times", a.n_times() == b.n_times(), format!("{}: {} vs {}", r.name, a.n_times(), b.n_times()));
                let mut m = 0.0f64;
                let mut scale = 0.0f64;
                for (x, y) in a.data.iter().zip(&b.data) {
                    for (p, q) in x.iter().zip(y) {
                        m = m.max((p - q).abs());
                        scale = scale.max(q.abs());
                    }
                }
                let r_ = if scale > 0.0 { m / scale } else { m };
                println!("    cleaned chunk vs python pickle: max |diff| / max |x| = {r_:.2e}");
                let fp = eeg_data_to_features(&b, 5.0, 5.0).expect("features on python chunk");
                let mut st1 = Stats::default();
                compare_features_on_py_chunk(&fp, &pr, &mut st1);
                let nb: usize = st1.fam.values().map(|v| v.1).sum();
                let nn: usize = st1.fam.values().map(|v| v.0).sum();
                println!("    features(rust) on python cleaned chunk vs python row: {nb}/{nn} bit-exact, failures {}", st1.failures.len());
                compare_features_on_py_chunk(&fp, &pr, &mut pyc_st);
                let e = seg_st.fam.entry("cleaned data: max|diff|/max|x|".into()).or_insert((0, 0, 0.0));
                e.0 += 1;
                if m == 0.0 {
                    e.1 += 1;
                }
                e.2 = e.2.max(r_);
                if r_ > 1e-9 {
                    seg_st.failures.push(format!("{}: cleaned data rel {r_:e}", r.name));
                }
            }
        }
    }
    all_ok &= rows_st.print("recording rows (all files / chunks)");
    if !seg_st.fam.is_empty() {
        all_ok &= seg_st.print("cleaned chunks");
        all_ok &= pyc_st.print("features (rust) on the python cleaned chunk vs python row");
    }
    all_ok
}

/// `np.abs(np.fft.fft(x))` dumps x_N.npy / a_N.npy in DIR.
fn cmd_fft(dir: &Path) -> bool {
    let mut st = Stats::default();
    let mut ns: Vec<usize> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| {
            let n = e.ok()?.file_name().to_string_lossy().to_string();
            n.strip_prefix("x_")?.strip_suffix(".npy")?.parse().ok()
        })
        .collect();
    ns.sort();
    for n in ns {
        let (x, _) = npy::read_f64(&dir.join(format!("x_{n}.npy"))).unwrap();
        let (a, _) = npy::read_f64(&dir.join(format!("a_{n}.npy"))).unwrap();
        match features::cfft::fft_abs_real(&x) {
            Some(r) => {
                let ex = r.iter().zip(&a).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
                let mr = r.iter().zip(&a).map(|(p, q)| rel(*p, *q)).fold(0.0, f64::max);
                println!("  n={n}: {ex}/{n} bit-identical, max rel {mr:.2e}");
                for (p, q) in r.iter().zip(&a) {
                    st.num(&format!("|fft| n={n}"), *p, *q);
                }
            }
            None => println!("  n={n}: no c2c plan (fallback to the real transform)"),
        }
    }
    st.print("np.abs(np.fft.fft(x))")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ok = match a.get(1).map(|s| s.as_str()) {
        Some("features") => cmd_features(Path::new(&a[2]), Path::new(&a[3])),
        Some("fft") => cmd_fft(Path::new(&a[2])),
        Some("welch-dump") => {
            // debug: scipy.signal.welch(eeg_row, sf, nperseg=5*sf) of every EEG row -> DIR/welch.npy
            let (raw, _) = output::read_segment(Path::new(&a[2])).unwrap();
            let picks = raw.picks_of(cobrad_hep::raw::ChType::Eeg);
            let mut rows = Vec::new();
            for &i in &picks {
                let (_, p) = features::eeg_features::scipy_welch(&raw.data[i], raw.sfreq, (5.0 * raw.sfreq) as usize);
                rows.push(p);
            }
            npy::write_2d(&Path::new(&a[3]).join("welch.npy"), &rows).unwrap();
            true
        }
        Some("edfmeta") => cmd_edfmeta(Path::new(&a[2]), Path::new(&a[3])),
        Some("recording") => {
            let files = a.iter().position(|x| x == "--files").map(|i| a[i + 1].split(',').map(|s| s.to_string()).collect());
            cmd_recording(Path::new(&a[2]), Path::new(&a[3]), Path::new(&a[4]), files)
        }
        _ => {
            eprintln!("usage: features_check features SEG PYDIR | edfmeta EDF PYDIR | recording PROJ PYWORK OUT [--files ..]");
            std::process::exit(2);
        }
    };
    std::process::exit(if ok { 0 } else { 1 });
}
