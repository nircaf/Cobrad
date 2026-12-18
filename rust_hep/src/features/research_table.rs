//! Minimal column-oriented table + Parquet writer shared by the research feature families.
//!
//! Every table carries `cobrad.units` (JSON: column -> unit) and `cobrad.description` key-value
//! metadata so the files are self-describing. NaN floats are written as nulls only where a column
//! is declared nullable (`F64N`), otherwise kept as NaN.

use anyhow::{bail, Result};
use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum Col {
    /// Float64, NaN kept as NaN
    F64(Vec<f64>),
    /// Float64, NaN written as null
    F64N(Vec<f64>),
    I64(Vec<i64>),
    /// Int64 with nulls
    I64N(Vec<Option<i64>>),
    Str(Vec<String>),
    /// Utf8 with nulls
    StrN(Vec<Option<String>>),
    Bool(Vec<bool>),
}

impl Col {
    pub fn len(&self) -> usize {
        match self {
            Col::F64(v) | Col::F64N(v) => v.len(),
            Col::I64(v) => v.len(),
            Col::I64N(v) => v.len(),
            Col::Str(v) => v.len(),
            Col::StrN(v) => v.len(),
            Col::Bool(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A table: ordered (name, unit, column).
#[derive(Clone, Debug, Default)]
pub struct Table {
    pub columns: Vec<(String, String, Col)>,
    pub description: String,
}

impl Table {
    pub fn new(description: &str) -> Table {
        Table { columns: vec![], description: description.to_string() }
    }
    pub fn push(&mut self, name: &str, unit: &str, col: Col) {
        self.columns.push((name.to_string(), unit.to_string(), col));
    }
    pub fn n_rows(&self) -> usize {
        self.columns.first().map(|c| c.2.len()).unwrap_or(0)
    }
    pub fn get(&self, name: &str) -> Option<&Col> {
        self.columns.iter().find(|c| c.0 == name).map(|c| &c.2)
    }
    pub fn write(&self, path: &Path, extra_meta: &[(String, String)]) -> Result<()> {
        let n = self.n_rows();
        let mut fields = vec![];
        let mut arrays: Vec<ArrayRef> = vec![];
        let mut units = serde_json::Map::new();
        for (name, unit, col) in &self.columns {
            if col.len() != n {
                bail!("column {name}: {} rows, expected {n}", col.len());
            }
            units.insert(name.clone(), serde_json::Value::String(unit.clone()));
            let (dt, nullable, arr): (DataType, bool, ArrayRef) = match col {
                Col::F64(v) => (DataType::Float64, false, Arc::new(Float64Array::from(v.clone()))),
                Col::F64N(v) => (
                    DataType::Float64,
                    true,
                    Arc::new(Float64Array::from(v.iter().map(|x| if x.is_nan() { None } else { Some(*x) }).collect::<Vec<_>>())),
                ),
                Col::I64(v) => (DataType::Int64, false, Arc::new(Int64Array::from(v.clone()))),
                Col::I64N(v) => (DataType::Int64, true, Arc::new(Int64Array::from(v.clone()))),
                Col::Str(v) => (DataType::Utf8, false, Arc::new(StringArray::from(v.clone()))),
                Col::StrN(v) => (DataType::Utf8, true, Arc::new(StringArray::from(v.clone()))),
                Col::Bool(v) => (DataType::Boolean, false, Arc::new(BooleanArray::from(v.clone()))),
            };
            fields.push(Field::new(name, dt, nullable));
            arrays.push(arr);
        }
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)?;
        let mut kv = vec![
            parquet::format::KeyValue::new("cobrad.units".to_string(), serde_json::Value::Object(units).to_string()),
            parquet::format::KeyValue::new("cobrad.description".to_string(), self.description.clone()),
        ];
        for (k, v) in extra_meta {
            kv.push(parquet::format::KeyValue::new(k.clone(), v.clone()));
        }
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
            .set_key_value_metadata(Some(kv))
            .build();
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = path.with_extension("parquet.tmp");
        let f = std::fs::File::create(&tmp)?;
        let mut w = ArrowWriter::try_new(f, batch.schema(), Some(props))?;
        w.write(&batch)?;
        w.close()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

/// Repeat a string `n` times (identifier columns).
pub fn rep(s: &str, n: usize) -> Vec<String> {
    vec![s.to_string(); n]
}
