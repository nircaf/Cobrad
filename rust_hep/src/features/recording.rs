//! Port of the `edf_cleaning.py` whole-recording mode: `read_edf_mne` metadata, `process_file`
//! (60-minute chunking, `clean_mne_raw`, `eeg_data_to_features`, one wide parquet row per file
//! or chunk) and a parquet writer whose schema matches what `pandas.DataFrame([row]).to_parquet`
//! writes for the same row.
//!
//! Python behaviour reproduced on purpose (see `VALIDATION.md` / the module docs of
//! `eeg_features.rs` for the feature part):
//! * `metadata.update(row)` appends the file-listing columns `file_path`, `size` and
//!   `patient_number` after the read_edf_mne keys (`file_name` keeps its position).
//! * Recordings longer than 60 min (`raw.times[-1] > 3600`) are cropped into
//!   `ceil(duration / 3600)` chunks named `{file_name}_3600_{i+1}`; `stop = min((i+1)*3600,
//!   raw.times[-1])` keeps Python's int-or-float type, so `end_time` / `duration_sec` are int64
//!   for full chunks and float64 for the last one.
//! * Chunk rows go through `{k: str(v) if not isinstance(v, (int, float, bool)) else v}`: lists,
//!   datetimes, None and numpy ints (`n_samples` is `raw.n_times`, a numpy int64) become strings.
//!   The stringified dict is carried over to the next chunk, so a key of an earlier chunk that the
//!   next chunk does not overwrite stays in its row.
//! * Single-file rows keep the Python objects: `start_date` -> timestamp[ns, UTC],
//!   `signal_labels` -> list<string>, `bad_channels` ([]) -> list<null>, `n_samples` -> int64;
//!   only `annotations` is stringified.
//! * A chunk whose parquet already exists is skipped; for a short file the check is
//!   `{file_name}.parquet in os.listdir(temp_dir)`.

use super::eeg_features::{eeg_data_to_features, EegFeatures};
use super::pyfmt::{annotations_repr, py_str_datetime_utc, py_str_list};
use crate::clean::{clean_mne_raw_with, CleanOptions, CleanReport};
use crate::edf::{read_edf, read_edf_info};
use crate::raw::Raw;
use anyhow::{Context, Result};
use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, ListBuilder, NullArray, StringArray, StringBuilder};
use arrow::array::{Array, TimestampNanosecondArray, UInt32Array};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A Python value as it sits in the metadata dict.
#[derive(Clone, Debug, PartialEq)]
pub enum PyVal {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    None,
    /// UTC datetime (a `datetime.datetime` with tzinfo=UTC)
    DateTimeUtc(chrono::NaiveDateTime),
    StrList(Vec<String>),
    /// numpy integer: not an `int` instance, so it gets stringified in the chunk branch
    NpInt(i64),
}

impl PyVal {
    /// Python `str(v)`.
    pub fn py_str(&self) -> String {
        match self {
            PyVal::Int(i) | PyVal::NpInt(i) => i.to_string(),
            PyVal::Float(f) => crate::features::pyfmt::py_repr_float(*f),
            PyVal::Bool(b) => if *b { "True".into() } else { "False".into() },
            PyVal::Str(s) => s.clone(),
            PyVal::None => "None".into(),
            PyVal::DateTimeUtc(d) => py_str_datetime_utc(d),
            PyVal::StrList(v) => py_str_list(v),
        }
    }
    /// `str(v) if not isinstance(v, (int, float, bool)) else v`
    pub fn stringified(&self) -> PyVal {
        match self {
            PyVal::Int(_) | PyVal::Float(_) | PyVal::Bool(_) => self.clone(),
            _ => PyVal::Str(self.py_str()),
        }
    }
}

/// An insertion-ordered dict (`dict.update` keeps the position of existing keys).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PyDict(pub Vec<(String, PyVal)>);

impl PyDict {
    pub fn set(&mut self, k: &str, v: PyVal) {
        if let Some(e) = self.0.iter_mut().find(|(kk, _)| kk == k) {
            e.1 = v;
        } else {
            self.0.push((k.to_string(), v));
        }
    }
    pub fn get(&self, k: &str) -> Option<&PyVal> {
        self.0.iter().find(|(kk, _)| kk == k).map(|(_, v)| v)
    }
    pub fn update(&mut self, other: &[(String, PyVal)]) {
        for (k, v) in other {
            self.set(k, v.clone());
        }
    }
}

/// `read_edf_mne(path)` -> (metadata, raw). The raw is `mne.io.read_raw_edf(path, preload=True,
/// encoding='latin1')` (every channel typed EEG, stim channels STIM).
pub fn read_edf_mne(path: &Path) -> Result<(PyDict, Raw)> {
    let raw = read_edf(path)?;
    let info = read_edf_info(path)?;
    let file_name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let dur = raw.last_time();
    let mut m = PyDict::default();
    m.set("file_name", PyVal::Str(file_name));
    m.set("start_date", info.meas_date.map(PyVal::DateTimeUtc).unwrap_or(PyVal::None));
    m.set("duration_sec", PyVal::Float(dur));
    m.set("duration_min", PyVal::Float(dur / 60.0));
    m.set("number_of_signals", PyVal::Int(raw.n_channels() as i64));
    m.set("signal_labels", PyVal::StrList(raw.ch_names.clone()));
    m.set("sampling_frequency", PyVal::Float(raw.sfreq));
    m.set("highpass", PyVal::Float(info.highpass));
    m.set("lowpass", PyVal::Float(info.lowpass));
    // `raw.annotations if raw.annotations else None` (an Annotations object; only ever str()-ed)
    let ann = if info.annotations.is_empty() { PyVal::None } else { PyVal::Str(annotations_repr(&info.annotations)) };
    m.set("annotations", ann);
    m.set("n_samples", PyVal::NpInt(raw.n_times() as i64));
    m.set("bad_channels", PyVal::StrList(vec![]));
    Ok((m, raw))
}

/// `patient_number` of `list_files_and_find_duplicates`:
/// `re.search(r'\d{3}-(\d{3})', name).group(1)` or `name.split('.')[0]`.
pub fn patient_number(file_name: &str) -> String {
    let c: Vec<char> = file_name.chars().collect();
    let dig = |i: usize| c.get(i).map(|x| x.is_ascii_digit()).unwrap_or(false);
    for i in 0..c.len() {
        if dig(i) && dig(i + 1) && dig(i + 2) && c.get(i + 3) == Some(&'-') && dig(i + 4) && dig(i + 5) && dig(i + 6) {
            return c[i + 4..i + 7].iter().collect();
        }
    }
    file_name.split('.').next().unwrap_or("").to_string()
}

#[derive(Clone, Debug)]
pub struct RecordingOptions {
    /// Output root: `parquet_results/<project>/`, `cleaned_segments/<project>/` and
    /// `parquet_results/<project>_windows/` are created below it.
    pub out_dir: PathBuf,
    pub window_size_sec: f64,
    pub min_duration_sec: f64,
    /// Skip files / chunks whose parquet already exists (Python always does).
    pub skip_existing: bool,
    /// Write the cleaned chunk (replaces `pickles/<project>/<name>.pkl`).
    pub write_cleaned: bool,
    /// Write the per-window long tables (`<name>_windows.parquet`, `<name>_psd.parquet`).
    pub write_windows: bool,
    /// `file_path` column value; defaults to the path as given.
    pub file_path_override: Option<String>,
    pub clean: CleanOptions,
    /// Write the cleaning QC tables (`features/qc/<project>/recordings/<name>_qc_*.parquet`).
    pub write_qc: bool,
}

impl Default for RecordingOptions {
    fn default() -> Self {
        RecordingOptions {
            out_dir: PathBuf::from("."),
            window_size_sec: 5.0,
            min_duration_sec: 5.0,
            skip_existing: true,
            write_cleaned: true,
            write_windows: true,
            file_path_override: None,
            clean: CleanOptions::default(),
            write_qc: false,
        }
    }
}

/// One written row (one parquet file).
#[derive(Clone, Debug)]
pub struct RecordingRow {
    /// `X.edf` or `X.edf_3600_k`
    pub name: String,
    pub columns: PyDict,
    pub parquet_path: PathBuf,
    pub features: EegFeatures,
    pub cleaned_path: Option<PathBuf>,
    /// seconds spent in clean_mne_raw / eeg_data_to_features
    pub seconds_clean: f64,
    pub seconds_features: f64,
}

fn feature_vals(f: &EegFeatures) -> Vec<(String, PyVal)> {
    f.meta
        .iter()
        .zip(&f.meta_is_int)
        .map(|((k, v), &i)| (k.clone(), if i { PyVal::Int(*v as i64) } else { PyVal::Float(*v) }))
        .collect()
}

/// `analyze_eeg_data(raw, is_prod, filename)` without the pickle: clean, write the cleaned
/// segment, extract the features. Ok(None) where Python returns (None, None).
fn analyze(raw: Raw, name: &str, project: &str, opts: &RecordingOptions) -> Result<Option<(EegFeatures, Option<PathBuf>, f64, f64)>> {
    let t0 = std::time::Instant::now();
    let mut rep = CleanReport::default();
    let cleaned = match clean_mne_raw_with(raw, name, &opts.clean, &mut rep)? {
        Some(r) => r,
        None => return Ok(None),
    };
    let t_clean = t0.elapsed().as_secs_f64();
    if opts.write_qc {
        let q = crate::features::qc::clean_qc(&rep, cleaned.sfreq, f64::NAN, cleaned.last_time());
        let d = opts.out_dir.join("features").join("qc").join(project).join("recordings");
        std::fs::create_dir_all(&d)?;
        crate::features::qc::write_qc(&d, project, "recording", name, &q)?;
    }
    let mut cpath = None;
    if opts.write_cleaned {
        let p = opts.out_dir.join("cleaned_segments").join(project).join(format!("{name}.parquet"));
        crate::output::write_segment(&p, &cleaned, &[("cobrad.source_name".into(), name.to_string())])?;
        cpath = Some(p);
    }
    let t1 = std::time::Instant::now();
    let f = eeg_data_to_features(&cleaned, opts.window_size_sec, opts.min_duration_sec)?;
    Ok(Some((f, cpath, t_clean, t1.elapsed().as_secs_f64())))
}

/// Port of `edf_cleaning.process_file(row, filename, is_prod)` for one EDF.
pub fn process_recording(path: &Path, project: &str, opts: &RecordingOptions) -> Result<Vec<RecordingRow>> {
    let file_name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    println!("Processing {file_name}");
    let (mut metadata, raw) = read_edf_mne(path)?;
    let size = std::fs::metadata(path)?.len() as i64;
    let file_path = opts.file_path_override.clone().unwrap_or_else(|| path.to_string_lossy().to_string());
    metadata.update(&[
        ("file_path".into(), PyVal::Str(file_path)),
        ("size".into(), PyVal::Int(size)),
        ("file_name".into(), PyVal::Str(file_name.clone())),
        ("patient_number".into(), PyVal::Str(patient_number(&file_name))),
    ]);
    let temp_dir = opts.out_dir.join("parquet_results").join(project);
    std::fs::create_dir_all(&temp_dir)?;
    if opts.skip_existing && temp_dir.join(format!("{file_name}.parquet")).exists() {
        println!("{file_name}.parquet already exists");
        return Ok(vec![]);
    }
    let mut rows = Vec::new();
    let duration_s = raw.last_time();
    let max_duration_s: i64 = 3600;
    if duration_s > max_duration_s as f64 {
        let n_segments = (duration_s / max_duration_s as f64).ceil() as i64;
        for i in 0..n_segments {
            let seg_name = format!("{file_name}_{max_duration_s}_{}", i + 1);
            let seg_path = temp_dir.join(format!("{seg_name}.parquet"));
            if opts.skip_existing && seg_path.exists() {
                continue;
            }
            let start = i * max_duration_s;
            let full = (i + 1) * max_duration_s;
            // Python min(int, np.float64): the float only when it is strictly smaller
            let stop = if raw.last_time() < full as f64 { PyVal::Float(raw.last_time()) } else { PyVal::Int(full) };
            let stop_f = match stop {
                PyVal::Float(f) => f,
                PyVal::Int(i) => i as f64,
                _ => unreachable!(),
            };
            let seg = raw.crop(start as f64, stop_f)?;
            let Some((feat, cpath, tc, tf)) = analyze(seg, &seg_name, project, opts)? else { continue };
            metadata.update(&feature_vals(&feat));
            metadata = PyDict(metadata.0.iter().map(|(k, v)| (k.clone(), v.stringified())).collect());
            let mut sm = metadata.clone();
            sm.set("segment", PyVal::Int(i + 1));
            sm.set("start_time", PyVal::Int(start));
            sm.set("end_time", stop.clone());
            let (dsec, dmin) = match stop {
                PyVal::Int(s) => (PyVal::Int(s - start), PyVal::Float((s - start) as f64 / 60.0)),
                _ => {
                    let d = stop_f - start as f64;
                    (PyVal::Float(d), PyVal::Float(d / 60.0))
                }
            };
            sm.set("duration_sec", dsec);
            sm.set("duration_min", dmin);
            write_row_parquet(&seg_path, &sm)?;
            if opts.write_windows {
                write_window_tables(&opts.out_dir.join("parquet_results").join(format!("{project}_windows")), &seg_name, &feat)?;
            }
            rows.push(RecordingRow {
                name: seg_name,
                columns: sm,
                parquet_path: seg_path,
                features: feat,
                cleaned_path: cpath,
                seconds_clean: tc,
                seconds_features: tf,
            });
        }
    } else {
        let Some((feat, cpath, tc, tf)) = analyze(raw, &file_name, project, opts)? else {
            println!("Error processing {file_name}");
            return Ok(vec![]);
        };
        metadata.update(&feature_vals(&feat));
        let ann = metadata.get("annotations").cloned().unwrap_or(PyVal::None);
        metadata.set("annotations", PyVal::Str(ann.py_str()));
        let p = temp_dir.join(format!("{file_name}.parquet"));
        write_row_parquet(&p, &metadata)?;
        if opts.write_windows {
            write_window_tables(&opts.out_dir.join("parquet_results").join(format!("{project}_windows")), &file_name, &feat)?;
        }
        rows.push(RecordingRow {
            name: file_name,
            columns: metadata,
            parquet_path: p,
            features: feat,
            cleaned_path: cpath,
            seconds_clean: tc,
            seconds_features: tf,
        });
    }
    Ok(rows)
}

// ----------------------------------------------------------------------------------- parquet

fn writer_props() -> WriterProperties {
    WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap())).build()
}

/// Arrow column for one Python value, typed the way pyarrow infers it from a one-row pandas
/// object / numeric column.
fn column(v: &PyVal) -> (DataType, ArrayRef) {
    match v {
        PyVal::Int(i) | PyVal::NpInt(i) => (DataType::Int64, Arc::new(Int64Array::from(vec![*i]))),
        PyVal::Float(f) => (DataType::Float64, Arc::new(Float64Array::from(vec![*f]))),
        PyVal::Bool(b) => (DataType::Boolean, Arc::new(BooleanArray::from(vec![*b]))),
        PyVal::Str(s) => (DataType::Utf8, Arc::new(StringArray::from(vec![s.as_str()]))),
        PyVal::None => (DataType::Null, Arc::new(NullArray::new(1))),
        PyVal::DateTimeUtc(d) => {
            let ns = d.and_utc().timestamp_nanos_opt().unwrap_or(i64::MIN);
            let a = TimestampNanosecondArray::from(vec![ns]).with_timezone("UTC");
            (DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())), Arc::new(a))
        }
        PyVal::StrList(items) if items.is_empty() => {
            // pyarrow infers list<element: null> for a column holding []
            let item = Arc::new(Field::new("element", DataType::Null, true));
            let a = arrow::array::ListArray::new(item.clone(), OffsetBuffer::from_lengths([0usize]), Arc::new(NullArray::new(0)), None);
            (DataType::List(item), Arc::new(a))
        }
        PyVal::StrList(items) => {
            let mut b = ListBuilder::new(StringBuilder::new()).with_field(Field::new("element", DataType::Utf8, true));
            for s in items {
                b.values().append_value(s);
            }
            b.append(true);
            let a = b.finish();
            (a.data_type().clone(), Arc::new(a))
        }
    }
}

/// `pd.DataFrame([row]).to_parquet(path, index=False)`
pub fn write_row_parquet(path: &Path, row: &PyDict) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut fields = Vec::with_capacity(row.0.len());
    let mut cols = Vec::with_capacity(row.0.len());
    for (k, v) in &row.0 {
        let (dt, a) = column(v);
        fields.push(Field::new(k, dt, true));
        cols.push(a);
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)?;
    let tmp = path.with_extension("parquet.tmp");
    let f = std::fs::File::create(&tmp).with_context(|| format!("create {:?}", tmp))?;
    let mut w = ArrowWriter::try_new(f, batch.schema(), Some(writer_props()))?;
    w.write(&batch)?;
    w.close()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Per-window outputs as long tables:
/// `<dir>/<name>_windows.parquet`: channel, window, start_s, mpf, dominant_freq, pswe
/// `<dir>/<name>_psd.parquet`:     channel, window, freq_hz, psd
pub fn write_window_tables(dir: &Path, name: &str, f: &EegFeatures) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let nw = f.window_starts.len();
    let mut ch = Vec::new();
    let mut wi: Vec<u32> = Vec::new();
    let mut st = Vec::new();
    let mut mpf = Vec::new();
    let mut df = Vec::new();
    let mut pswe = Vec::new();
    for (c, name_c) in f.ch_names.iter().enumerate() {
        for w in 0..nw {
            ch.push(name_c.as_str());
            wi.push(w as u32);
            st.push(f.window_starts[w] as f64 / f.sfreq);
            mpf.push(f.mpf[c][w]);
            df.push(f.dominant_freq[c][w]);
            pswe.push(f.mpf[c][w] < 6.0);
        }
    }
    let schema = Schema::new(vec![
        Field::new("channel", DataType::Utf8, false),
        Field::new("window", DataType::UInt32, false),
        Field::new("start_s", DataType::Float64, false),
        Field::new("mpf", DataType::Float64, false),
        Field::new("dominant_freq", DataType::Float64, false),
        Field::new("pswe", DataType::Boolean, false),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(StringArray::from(ch)),
            Arc::new(UInt32Array::from(wi)),
            Arc::new(Float64Array::from(st)),
            Arc::new(Float64Array::from(mpf)),
            Arc::new(Float64Array::from(df)),
            Arc::new(BooleanArray::from(pswe)),
        ],
    )?;
    write_batch(&dir.join(format!("{name}_windows.parquet")), batch)?;
    let mut ch = Vec::new();
    let mut wi: Vec<u32> = Vec::new();
    let mut fq = Vec::new();
    let mut ps = Vec::new();
    for (c, name_c) in f.ch_names.iter().enumerate() {
        for w in 0..nw {
            for (k, &fr) in f.freqs.iter().enumerate() {
                ch.push(name_c.as_str());
                wi.push(w as u32);
                fq.push(fr);
                ps.push(f.psd[c][w][k]);
            }
        }
    }
    let schema = Schema::new(vec![
        Field::new("channel", DataType::Utf8, false),
        Field::new("window", DataType::UInt32, false),
        Field::new("freq_hz", DataType::Float64, false),
        Field::new("psd", DataType::Float64, false),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![Arc::new(StringArray::from(ch)), Arc::new(UInt32Array::from(wi)), Arc::new(Float64Array::from(fq)), Arc::new(Float64Array::from(ps))],
    )?;
    write_batch(&dir.join(format!("{name}_psd.parquet")), batch)
}

fn write_batch(path: &Path, batch: RecordBatch) -> Result<()> {
    let tmp = path.with_extension("parquet.tmp");
    let f = std::fs::File::create(&tmp)?;
    let mut w = ArrowWriter::try_new(f, batch.schema(), Some(writer_props()))?;
    w.write(&batch)?;
    w.close()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}
