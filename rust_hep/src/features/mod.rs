//! Whole-recording EEG features (`edf_cleaning.py` / `utils.eeg_utils.eeg_data_to_features`).
pub mod cfft;
pub mod eeg_features;
pub mod pyfmt;
pub mod recording;

pub use eeg_features::{eeg_data_to_features, EegFeatures};
pub use recording::{process_recording, read_edf_mne, RecordingOptions, RecordingRow};
