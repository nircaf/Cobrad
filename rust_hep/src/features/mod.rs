//! Research feature tables (Parquet) computed from the pipeline products: HRV from R-peaks,
//! hypnograms + sleep statistics from YASA staging, per-epoch EEG band power / spectral features
//! from the cleaned segment, cleaning QC from the `clean_mne_raw` report, brain-heart coupling
//! (`compute_brain_heart_coupling`, networkx graph metrics, neurokit2 ECG subset).
//!
//! Each family has a pure function returning plain structs and a Parquet writer; the reference
//! implementations (neurokit2 0.3.0, yasa 0.6.5, antropy 0.2.3, networkx) are compared by the
//! `src/bin/*_check.rs` tools against the scripts in `validation/`.

pub mod bandpower;
pub mod brain_heart;
pub mod hrv;
pub mod hypnogram;
pub mod network;
pub mod nk;
pub mod qc;
pub mod research_table;
