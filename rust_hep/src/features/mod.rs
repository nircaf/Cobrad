//! Research feature tables (Parquet) computed from the pipeline products: HRV from R-peaks,
//! hypnograms + sleep statistics from YASA staging, per-epoch EEG band power / spectral features
//! from the cleaned segment, and cleaning QC from the `clean_mne_raw` report.
//!
//! Each family has a pure function returning plain structs and a Parquet writer; the reference
//! implementations (neurokit2 0.3.0, yasa 0.6.5, antropy 0.2.3) are compared by
//! `src/bin/research_check.rs` against `validation/research_features_reference.py`.

pub mod bandpower;
pub mod hrv;
pub mod hypnogram;
pub mod qc;
pub mod research_table;
