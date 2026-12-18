//! Static, self-contained HTML results dashboard (no server, no external assets).
//!
//! Collects everything from an output directory written by `cobrad-hep run`:
//!   results/<project>_<stage>/summary.json + run_status.json
//!   hep/<project>/<stage>/<pid>.parquet
//!   logs/hep_parquet_generation.log
//! and writes `<out>/dashboard.html`.

use crate::output::SummaryRow;
use anyhow::Result;
use arrow::array::{Array, Float64Array, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn read_json(p: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
}

/// Read the per-channel HEP averages of one patient parquet: channel -> (times, values).
fn read_hep_traces(p: &Path, kind_wanted: &str) -> Result<BTreeMap<String, (Vec<f64>, Vec<f64>)>> {
    let f = std::fs::File::open(p)?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(f)?.build()?;
    let mut out: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for batch in reader {
        let b = batch?;
        let col = |n: &str| b.column_by_name(n).cloned();
        let (Some(ch), Some(kind), Some(t), Some(a)) = (col("channel"), col("kind"), col("time_s"), col("amplitude_v")) else {
            continue;
        };
        let ch = ch.as_any().downcast_ref::<StringArray>().unwrap().clone();
        let kind = kind.as_any().downcast_ref::<StringArray>().unwrap().clone();
        let t = t.as_any().downcast_ref::<Float64Array>().unwrap().clone();
        let a = a.as_any().downcast_ref::<Float64Array>().unwrap().clone();
        for i in 0..b.num_rows() {
            if kind.value(i) != kind_wanted {
                continue;
            }
            let e = out.entry(ch.value(i).to_string()).or_default();
            e.0.push(t.value(i));
            e.1.push(if a.is_null(i) { f64::NAN } else { a.value(i) });
        }
    }
    Ok(out)
}

fn r6(x: f64) -> Value {
    if x.is_finite() {
        json!((x * 1e6 * 1000.0).round() / 1000.0) // µV, 3 decimals
    } else {
        Value::Null
    }
}

pub fn collect(out_dir: &Path) -> Result<Value> {
    let mut groups = vec![];
    let mut hep = Map::new();
    let results = out_dir.join("results");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&results)
        .map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()).collect())
        .unwrap_or_default();
    dirs.sort();
    for d in dirs {
        let rows: Vec<SummaryRow> = read_json(&d.join("summary.json"))
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let status = read_json(&d.join("run_status.json")).unwrap_or(json!({}));
        let meta = read_json(&d.join("run_meta.json")).unwrap_or(json!({}));
        let name = d.file_name().unwrap().to_string_lossy().to_string();
        let (project, stage) = match (meta.get("project"), meta.get("stage")) {
            (Some(p), Some(s)) => (p.as_str().unwrap_or("").to_string(), s.as_str().unwrap_or("").to_string()),
            _ => match name.rsplit_once('_') {
                Some((p, s)) => (p.to_string(), s.to_string()),
                None => (name.clone(), String::new()),
            },
        };
        let total = meta.get("total_patients").and_then(|v| v.as_u64()).unwrap_or(rows.len() as u64);

        // HEP traces of successful patients.
        let mut chan: BTreeMap<String, (Vec<f64>, Vec<String>, Vec<Vec<Value>>)> = BTreeMap::new();
        let mut ecg: (Vec<f64>, Vec<String>, Vec<Vec<Value>>) = Default::default();
        for r in rows.iter().filter(|r| r.status == "success" && !r.hep_file.is_empty()) {
            let p = out_dir.join(&r.hep_file);
            if let Ok(tr) = read_hep_traces(&p, "hep") {
                for (c, (t, v)) in tr {
                    let e = chan.entry(c).or_default();
                    if e.0.is_empty() {
                        e.0 = t.clone();
                    }
                    if t.len() == e.0.len() {
                        e.1.push(r.patient_id.clone());
                        e.2.push(v.iter().map(|x| r6(*x)).collect());
                    }
                }
            }
            if let Ok(tr) = read_hep_traces(&p, "ecg_hep") {
                if let Some((t, v)) = tr.into_iter().next().map(|(_, x)| x) {
                    if ecg.0.is_empty() {
                        ecg.0 = t.clone();
                    }
                    if t.len() == ecg.0.len() {
                        ecg.1.push(r.patient_id.clone());
                        ecg.2.push(v.iter().map(|x| r6(*x)).collect());
                    }
                }
            }
        }
        let mut chans = Map::new();
        for (c, (t, p, v)) in chan {
            chans.insert(c, json!({"times": t.iter().map(|x| (x*1e4).round()/1e4).collect::<Vec<_>>(), "pids": p, "traces": v}));
        }
        if !ecg.0.is_empty() {
            chans.insert(
                "ECG-HEP".into(),
                json!({"times": ecg.0.iter().map(|x| (x*1e4).round()/1e4).collect::<Vec<_>>(), "pids": ecg.1, "traces": ecg.2}),
            );
        }
        hep.insert(name.clone(), Value::Object(chans));
        groups.push(json!({
            "key": name, "project": project, "stage": stage, "total": total,
            "rows": rows, "status": status, "meta": meta,
            "research": read_json(&d.join("research_rows.json")).unwrap_or(json!({})),
        }));
    }
    let log_path = out_dir.join("logs").join("hep_parquet_generation.log");
    let log_tail: Vec<String> = std::fs::read_to_string(&log_path)
        .map(|s| {
            let lines: Vec<&str> = s.lines().collect();
            lines[lines.len().saturating_sub(200)..].iter().map(|l| l.to_string()).collect()
        })
        .unwrap_or_default();
    Ok(json!({
        "updated": chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
        "groups": groups,
        "hep": hep,
        "log_tail": log_tail,
    }))
}

pub fn render(data: &Value, refresh_sec: Option<u32>) -> String {
    let payload = serde_json::to_string(data).unwrap().replace("</", "<\\/");
    let refresh = refresh_sec.map(|s| format!("<meta http-equiv=\"refresh\" content=\"{s}\">")).unwrap_or_default();
    TEMPLATE.replace("{{REFRESH}}", &refresh).replace("{{DATA}}", &payload)
}

pub fn write(out_dir: &Path, refresh_sec: Option<u32>) -> Result<PathBuf> {
    let data = collect(out_dir)?;
    let html = render(&data, refresh_sec);
    let p = out_dir.join("dashboard.html");
    let tmp = out_dir.join("dashboard.html.tmp");
    std::fs::write(&tmp, html)?;
    std::fs::rename(&tmp, &p)?;
    Ok(p)
}

const TEMPLATE: &str = include_str!("dashboard_template.html");
