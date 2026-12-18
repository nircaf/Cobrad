//! `recordings` mode: port of `edf_cleaning.eeg_edf_cleaning_pipeline()`.
//!
//! Every EDF (deduplicated by file name, like `df.drop_duplicates(subset='file_name')`) is read,
//! split into 60-minute chunks, cleaned with `clean_mne_raw` and turned into one
//! `eeg_data_to_features` row per chunk (`features::recording::process_recording`). Outputs:
//!
//! ```text
//! parquet_results/<project>/<file>[_3600_k].parquet          one feature row (Python schema)
//! parquet_results/<project>_windows/<name>_{windows,psd}.parquet  per-window MPF / PSWE / PSD
//! cleaned_segments/<project>/<name>.parquet                  cleaned EEG (output::write_segment)
//! features/qc/<project>/recordings/<name>_qc_{channels,epochs,summary}.parquet  cleaning QC
//! <project>.parquet                                          all rows, `parquet_file_name` first
//! results/<project>_recordings/recordings_status.json        per-file status / timings
//! ```

use crate::features::recording::{process_recording, RecordingOptions};
use crate::logging::Logger;
use anyhow::{anyhow, Result};
use arrow::array::{new_null_array, Array, ArrayRef, StringArray};
use arrow::compute::{cast, concat};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use rayon::prelude::*;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct RecordingsConfig {
    pub inputs: Vec<PathBuf>,
    pub out: PathBuf,
    pub project: Option<String>,
    pub window_size_sec: f64,
    pub min_duration_sec: f64,
    pub write_cleaned: bool,
    pub write_windows: bool,
    pub jobs: usize,
    pub quiet: bool,
}

fn find_edfs(inputs: &[PathBuf]) -> Vec<PathBuf> {
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(d) else { return };
        let mut v: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        v.sort();
        for p in v {
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("edf")) {
                out.push(p);
            }
        }
    }
    let mut all = vec![];
    for i in inputs {
        if i.is_dir() {
            walk(i, &mut all);
        } else {
            all.push(i.clone());
        }
    }
    // drop_duplicates(subset='file_name') keeps the first occurrence
    let mut seen = std::collections::HashSet::new();
    all.retain(|p| seen.insert(p.file_name().map(|s| s.to_os_string())));
    all
}

pub fn run(cfg: &RecordingsConfig) -> Result<()> {
    let first = cfg.inputs.first().ok_or_else(|| anyhow!("no EDF input given"))?;
    let project = cfg.project.clone().unwrap_or_else(|| crate::discovery::project_name(first));
    let ts = chrono::Local::now().format("%Y%m%d_%H%M%S");
    let log = Logger::new(&cfg.out.join("logs"), &format!("recordings_{project}_{ts}.log"), cfg.quiet)?;
    log.info(&format!("--- STARTED RECORDINGS RUN --- {cfg:?}"));
    let files = find_edfs(&cfg.inputs);
    log.info(&format!("Processing {} files (project {project}).", files.len()));
    let res_dir = cfg.out.join("results").join(format!("{project}_recordings"));
    std::fs::create_dir_all(&res_dir)?;
    let opts = RecordingOptions {
        out_dir: cfg.out.clone(),
        window_size_sec: cfg.window_size_sec,
        min_duration_sec: cfg.min_duration_sec,
        write_cleaned: cfg.write_cleaned,
        write_windows: cfg.write_windows,
        write_qc: true,
        clean: crate::clean::CleanOptions { keep_ar_input: true, ..Default::default() },
        ..Default::default()
    };
    let status: Mutex<BTreeMap<String, serde_json::Value>> = Mutex::new(BTreeMap::new());
    let work = |f: &PathBuf| {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let t0 = std::time::Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| process_recording(f, &project, &opts)))
            .unwrap_or_else(|_| Err(anyhow!("panic while processing")));
        let v = match r {
            Ok(rows) => {
                log.info(&format!("[recordings] {name}: wrote {} row(s) in {:.1}s", rows.len(), t0.elapsed().as_secs_f64()));
                json!({"status": "success", "rows": rows.iter().map(|r| json!({
                    "name": r.name, "parquet": r.parquet_path, "cleaned": r.cleaned_path,
                    "seconds_clean": r.seconds_clean, "seconds_features": r.seconds_features})).collect::<Vec<_>>(),
                    "seconds": t0.elapsed().as_secs_f64()})
            }
            Err(e) => {
                log.error(&format!("[recordings] {name}: error: {e}"));
                json!({"status": "failed", "error": e.to_string(), "seconds": t0.elapsed().as_secs_f64()})
            }
        };
        let mut st = status.lock().unwrap();
        st.insert(f.to_string_lossy().to_string(), v);
        let _ = std::fs::write(res_dir.join("recordings_status.json"), serde_json::to_string_pretty(&*st).unwrap());
    };
    if cfg.jobs > 1 {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(cfg.jobs).build()?;
        pool.install(|| files.par_iter().with_max_len(1).for_each(work));
    } else {
        files.iter().for_each(work);
    }

    // Combine all per-file rows (Python: batches of os.listdir(temp_dir), pd.concat, then
    // `parquet_file_name` moved first, written to `<project>.parquet`).
    let temp_dir = cfg.out.join("parquet_results").join(&project);
    let mut parts: Vec<PathBuf> = std::fs::read_dir(&temp_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "parquet"))
        .collect();
    parts.sort();
    let combined = cfg.out.join(format!("{project}.parquet"));
    match combine_parquets(&parts, &combined) {
        Ok(n) => log.info(&format!("[recordings] combined {n} row(s) into {}", combined.display())),
        Err(e) => log.error(&format!("[recordings] failed to combine rows: {e}")),
    }
    Ok(())
}

/// Concatenate single-/multi-row parquet files with possibly different schemas, like
/// `pd.concat`: union of columns in first-seen order, missing values null; a column whose type
/// differs between files is cast to Float64 when all its types are numeric, else to Utf8.
pub fn combine_parquets(files: &[PathBuf], out: &Path) -> Result<usize> {
    let mut batches: Vec<(String, RecordBatch)> = vec![];
    for f in files {
        let rd = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(f)?)?.build()?;
        for b in rd {
            batches.push((f.file_name().unwrap().to_string_lossy().to_string(), b?));
        }
    }
    anyhow::ensure!(!batches.is_empty(), "no rows to combine");
    let mut order: Vec<String> = vec![];
    let mut types: BTreeMap<String, Vec<DataType>> = BTreeMap::new();
    for (_, b) in &batches {
        for fld in b.schema().fields() {
            if !types.contains_key(fld.name()) {
                order.push(fld.name().clone());
            }
            let t = types.entry(fld.name().clone()).or_default();
            if !t.contains(fld.data_type()) {
                t.push(fld.data_type().clone());
            }
        }
    }
    let target = |name: &str| -> DataType {
        let t = &types[name];
        if t.len() == 1 {
            t[0].clone()
        } else if t.iter().all(|d| d.is_numeric() || *d == DataType::Boolean) {
            DataType::Float64
        } else {
            DataType::Utf8
        }
    };
    let n_rows: usize = batches.iter().map(|(_, b)| b.num_rows()).sum();
    let mut fields = vec![Field::new("parquet_file_name", DataType::Utf8, true)];
    let mut cols: Vec<ArrayRef> = vec![Arc::new(StringArray::from(
        batches.iter().flat_map(|(n, b)| std::iter::repeat_n(n.clone(), b.num_rows())).collect::<Vec<_>>(),
    ))];
    for name in order.iter().filter(|n| *n != "parquet_file_name") {
        let dt = target(name);
        let mut pieces: Vec<ArrayRef> = vec![];
        for (_, b) in &batches {
            let a = match b.column_by_name(name) {
                Some(a) if a.data_type() == &dt => a.clone(),
                Some(a) => cast(a, &dt).or_else(|_| {
                    // e.g. list -> Utf8 is not a supported cast: use the debug representation
                    let s: Vec<Option<String>> = (0..a.len())
                        .map(|i| if a.is_null(i) { None } else { Some(arrow::util::display::array_value_to_string(a, i).unwrap_or_default()) })
                        .collect();
                    Ok::<ArrayRef, anyhow::Error>(Arc::new(StringArray::from(s)))
                })?,
                None => new_null_array(&dt, b.num_rows()),
            };
            pieces.push(a);
        }
        let refs: Vec<&dyn Array> = pieces.iter().map(|a| a.as_ref()).collect();
        let a = concat(&refs)?;
        fields.push(Field::new(name, a.data_type().clone(), true));
        cols.push(a);
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), cols)?;
    let mut w = ArrowWriter::try_new(std::fs::File::create(out)?, schema, None)?;
    w.write(&batch)?;
    w.close()?;
    Ok(n_rows)
}
