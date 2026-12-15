//! Parquet outputs: cleaned stage segments (replacing the Python pickles), HEP waveforms and
//! per-patient summary tables.

use crate::raw::{ChType, Raw};
use anyhow::{Context, Result};
use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

fn props(meta: Vec<(String, String)>) -> WriterProperties {
    let kv = meta.into_iter().map(|(k, v)| parquet::format::KeyValue::new(k, v)).collect();
    WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
        .set_key_value_metadata(Some(kv))
        .build()
}

fn write_batch(path: &Path, batch: RecordBatch, meta: Vec<(String, String)>) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension("parquet.tmp");
    let f = std::fs::File::create(&tmp)?;
    let mut w = ArrowWriter::try_new(f, batch.schema(), Some(props(meta)))?;
    w.write(&batch)?;
    w.close()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Cleaned segment = one Float64 column per channel (volts), metadata: sfreq, channel types, extra.
pub fn write_segment(path: &Path, raw: &Raw, extra: &[(String, String)]) -> Result<()> {
    let fields: Vec<Field> = raw.ch_names.iter().map(|n| Field::new(n, DataType::Float64, false)).collect();
    let cols: Vec<ArrayRef> = raw.data.iter().map(|d| Arc::new(Float64Array::from(d.clone())) as ArrayRef).collect();
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)?;
    let mut meta = vec![
        ("cobrad.sfreq".to_string(), format!("{:?}", raw.sfreq)),
        ("cobrad.ch_types".to_string(), serde_json::to_string(&raw.ch_types.iter().map(|t| t.as_str()).collect::<Vec<_>>())?),
        ("cobrad.ch_names".to_string(), serde_json::to_string(&raw.ch_names)?),
    ];
    meta.extend(extra.iter().cloned());
    write_batch(path, batch, meta)
}

pub fn read_segment(path: &Path) -> Result<(Raw, HashMap<String, String>)> {
    let f = std::fs::File::open(path).with_context(|| format!("open {:?}", path))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(f)?;
    let kv: HashMap<String, String> = builder
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .map(|v| v.iter().map(|k| (k.key.clone(), k.value.clone().unwrap_or_default())).collect())
        .unwrap_or_default();
    let reader = builder.build()?;
    let mut data: Vec<Vec<f64>> = vec![];
    let mut names = vec![];
    for batch in reader {
        let batch = batch?;
        if names.is_empty() {
            names = batch.schema().fields().iter().map(|f| f.name().clone()).collect();
            data = vec![vec![]; names.len()];
        }
        for (i, c) in batch.columns().iter().enumerate() {
            let a = c.as_any().downcast_ref::<Float64Array>().context("f64 column")?;
            data[i].extend_from_slice(a.values());
        }
    }
    let sfreq: f64 = kv.get("cobrad.sfreq").context("sfreq")?.parse()?;
    let types: Vec<String> = serde_json::from_str(kv.get("cobrad.ch_types").context("types")?)?;
    let ch_types = types
        .iter()
        .map(|t| match t.as_str() {
            "eeg" => ChType::Eeg,
            "ecg" => ChType::Ecg,
            "eog" => ChType::Eog,
            "emg" => ChType::Emg,
            "stim" => ChType::Stim,
            _ => ChType::Misc,
        })
        .collect();
    let ch_names: Vec<String> = match kv.get("cobrad.ch_names") {
        Some(s) => serde_json::from_str(s)?,
        None => names,
    };
    Ok((Raw { data, ch_names, ch_types, sfreq }, kv))
}

/// Long-format HEP table rows.
#[derive(Default)]
pub struct HepTable {
    pub project: Vec<String>,
    pub stage: Vec<String>,
    pub patient_id: Vec<String>,
    pub channel: Vec<String>,
    pub kind: Vec<String>,
    pub flipped: Vec<bool>,
    pub sample: Vec<i64>,
    pub time_s: Vec<f64>,
    pub amplitude_v: Vec<f64>,
}

impl HepTable {
    pub fn len(&self) -> usize {
        self.time_s.len()
    }
    pub fn is_empty(&self) -> bool {
        self.time_s.is_empty()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn push_trace(&mut self, project: &str, stage: &str, pid: &str, ch: &str, kind: &str, flipped: bool, times: &[f64], vals: &[f64]) {
        for (i, (&t, &v)) in times.iter().zip(vals).enumerate() {
            self.project.push(project.into());
            self.stage.push(stage.into());
            self.patient_id.push(pid.into());
            self.channel.push(ch.into());
            self.kind.push(kind.into());
            self.flipped.push(flipped);
            self.sample.push(i as i64);
            self.time_s.push(t);
            self.amplitude_v.push(v);
        }
    }
    pub fn extend(&mut self, o: HepTable) {
        self.project.extend(o.project);
        self.stage.extend(o.stage);
        self.patient_id.extend(o.patient_id);
        self.channel.extend(o.channel);
        self.kind.extend(o.kind);
        self.flipped.extend(o.flipped);
        self.sample.extend(o.sample);
        self.time_s.extend(o.time_s);
        self.amplitude_v.extend(o.amplitude_v);
    }
    pub fn write(&self, path: &Path) -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("project", DataType::Utf8, false),
            Field::new("stage", DataType::Utf8, false),
            Field::new("patient_id", DataType::Utf8, false),
            Field::new("channel", DataType::Utf8, false),
            Field::new("kind", DataType::Utf8, false),
            Field::new("flipped", DataType::Boolean, false),
            Field::new("sample", DataType::Int64, false),
            Field::new("time_s", DataType::Float64, false),
            Field::new("amplitude_v", DataType::Float64, true),
        ]);
        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(self.project.clone())),
            Arc::new(StringArray::from(self.stage.clone())),
            Arc::new(StringArray::from(self.patient_id.clone())),
            Arc::new(StringArray::from(self.channel.clone())),
            Arc::new(StringArray::from(self.kind.clone())),
            Arc::new(BooleanArray::from(self.flipped.clone())),
            Arc::new(Int64Array::from(self.sample.clone())),
            Arc::new(Float64Array::from(self.time_s.clone())),
            Arc::new(Float64Array::from(
                self.amplitude_v.iter().map(|v| if v.is_nan() { None } else { Some(*v) }).collect::<Vec<_>>(),
            )),
        ];
        write_batch(path, RecordBatch::try_new(Arc::new(schema), cols)?, vec![])
    }
}

/// One row per patient-stage.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SummaryRow {
    pub project: String,
    pub stage: String,
    pub patient_id: String,
    pub status: String,
    pub reason: String,
    pub detail: String,
    pub source_file: String,
    pub staging_electrode: String,
    pub segment_start_s: f64,
    pub segment_end_s: f64,
    pub segment_duration_s: f64,
    pub cleaned_duration_s: f64,
    pub n_channels: i64,
    pub sfreq: f64,
    pub n_rpeaks: i64,
    pub rpeaks_detected: i64,
    pub rpeaks_removed: i64,
    pub rpeaks_removed_pct: f64,
    pub rpeak_log_skipped: bool,
    pub n_windows_total: i64,
    pub n_windows_kept: i64,
    pub hep_channels: String,
    pub flipped_channels: String,
    pub segment_file: String,
    pub hep_file: String,
    pub seconds_staging_cleaning: f64,
    pub seconds_hep: f64,
    pub timestamp: String,
}

pub fn write_summary(path: &Path, rows: &[SummaryRow]) -> Result<()> {
    macro_rules! s {
        ($f:ident) => {
            Arc::new(StringArray::from(rows.iter().map(|r| r.$f.clone()).collect::<Vec<_>>())) as ArrayRef
        };
    }
    macro_rules! f {
        ($f:ident) => {
            Arc::new(Float64Array::from(rows.iter().map(|r| if r.$f.is_nan() { None } else { Some(r.$f) }).collect::<Vec<_>>())) as ArrayRef
        };
    }
    macro_rules! i {
        ($f:ident) => {
            Arc::new(Int64Array::from(rows.iter().map(|r| r.$f).collect::<Vec<_>>())) as ArrayRef
        };
    }
    let names_types: Vec<(&str, DataType)> = vec![
        ("project", DataType::Utf8),
        ("stage", DataType::Utf8),
        ("patient_id", DataType::Utf8),
        ("status", DataType::Utf8),
        ("reason", DataType::Utf8),
        ("detail", DataType::Utf8),
        ("source_file", DataType::Utf8),
        ("staging_electrode", DataType::Utf8),
        ("segment_start_s", DataType::Float64),
        ("segment_end_s", DataType::Float64),
        ("segment_duration_s", DataType::Float64),
        ("cleaned_duration_s", DataType::Float64),
        ("n_channels", DataType::Int64),
        ("sfreq", DataType::Float64),
        ("n_rpeaks", DataType::Int64),
        ("rpeaks_detected", DataType::Int64),
        ("rpeaks_removed", DataType::Int64),
        ("rpeaks_removed_pct", DataType::Float64),
        ("rpeak_log_skipped", DataType::Boolean),
        ("n_windows_total", DataType::Int64),
        ("n_windows_kept", DataType::Int64),
        ("hep_channels", DataType::Utf8),
        ("flipped_channels", DataType::Utf8),
        ("segment_file", DataType::Utf8),
        ("hep_file", DataType::Utf8),
        ("seconds_staging_cleaning", DataType::Float64),
        ("seconds_hep", DataType::Float64),
        ("timestamp", DataType::Utf8),
    ];
    let cols: Vec<ArrayRef> = vec![
        s!(project),
        s!(stage),
        s!(patient_id),
        s!(status),
        s!(reason),
        s!(detail),
        s!(source_file),
        s!(staging_electrode),
        f!(segment_start_s),
        f!(segment_end_s),
        f!(segment_duration_s),
        f!(cleaned_duration_s),
        i!(n_channels),
        f!(sfreq),
        i!(n_rpeaks),
        i!(rpeaks_detected),
        i!(rpeaks_removed),
        f!(rpeaks_removed_pct),
        Arc::new(BooleanArray::from(rows.iter().map(|r| r.rpeak_log_skipped).collect::<Vec<_>>())) as ArrayRef,
        i!(n_windows_total),
        i!(n_windows_kept),
        s!(hep_channels),
        s!(flipped_channels),
        s!(segment_file),
        s!(hep_file),
        f!(seconds_staging_cleaning),
        f!(seconds_hep),
        s!(timestamp),
    ];
    let fields: Vec<Field> = names_types
        .into_iter()
        .map(|(n, t)| {
            let nullable = matches!(t, DataType::Float64);
            Field::new(n, t, nullable)
        })
        .collect();
    write_batch(path, RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)?, vec![])
}
