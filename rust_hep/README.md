# cobrad-hep (Rust)

A Rust port of the Cobrad sleep-stage HEP pipeline. It takes EDF files or folders and writes
Parquet tables plus a self-contained HTML dashboard. It ports the following Python code:

| Python | Rust |
|---|---|
| `HEP_parquet_generation.process_patients_n1_stage_hep` (EDF read, line-noise detection, notch, band-pass, 256 Hz resample, `rename_channels`, ECG/EEG checks, EOG/EMG choice, YASA staging over Cz/C3/C4, streak selection, crop) | `src/pipeline.rs`, `src/edf.rs`, `src/channels.rs`, `src/yasa/` |
| `edf_cleaning.clean_mne_raw` (PyPREP NoisyChannels, interpolation, PrepPipeline, AutoReject) | `src/clean/` |
| `6_hep_group_comparison._process_patient_worker` (ECG cleaning, R-peaks, HEP and ECG-HEP averages, polarity flip) | `src/hep/` |
| `6_hep_group_comparison._process_patient_worker(apply_ica=True)` / `_apply_ica_ecg_removal` (picard ICA, `find_bads_ecg`, ICLabel) | `src/ica/` (`--ica`) |
| `compute_brain_heart_coupling`, `compute_network_features` (networkx metrics, neurokit2 `ecg_process`) | `src/features/{brain_heart,network,nk}.rs` |
| `edf_cleaning.eeg_edf_cleaning_pipeline` / `process_file` (60-minute chunks, `clean_mne_raw`, `utils.eeg_utils.eeg_data_to_features`) | `src/recordings.rs`, `src/features/{recording,eeg_features}.rs` (`recordings` subcommand) |
| Research tables (new): neurokit2 HRV, YASA hypnogram + `sleep_statistics`, per-epoch `yasa.bandpower` / antropy features, cleaning QC, cohort table | `src/features/{hrv,hypnogram,bandpower,qc}.rs`, `src/research.rs` |
| `HEP_parquet_generation_dashboard.py` | `src/dashboard.rs` (static HTML) |
| `RunStatusTracker`, log format, `clean_duplicate_pickles` | `src/tracker.rs`, `src/logging.rs`, `src/pipeline.rs` |

The MNE, SciPy and NumPy primitives it uses are re-implemented in `src/dsp/`: FIR design, overlap-add filtering, FFT resampling, Butterworth/`filtfilt`, Savitzky-Golay, `find_peaks`, Welch and NumPy pairwise sums.

## Build

```bash
cd rust_hep
cargo build --release          # binary: target/release/cobrad-hep
```

## Usage

```bash
# one or more EDF files / directories (recursive). Project = folder after EDF_Format.
cobrad-hep run EDF_Format/Berkeley_data -o rust_hep_output --stage light_sleep
cobrad-hep run a.edf b.edf -o out --stage N3,R,W,light_sleep --jobs 2

# also compute the ICA variant of the HEP (slower: picard ICA per patient)
cobrad-hep run EDF_Format/Berkeley_data -o out --stage light_sleep --ica

# whole-recording cleaning + feature extraction (edf_cleaning.py): one row per file / 60-min chunk
cobrad-hep recordings EDF_Format/Berkeley_data -o out --jobs 4

# rebuild the dashboard from existing results
cobrad-hep dashboard -o rust_hep_output --refresh 60
```

The options match the Python CLI: `--step-sec`, `--n1-duration-min`, `--rerun-failed`, `--reverse`,
`--patient-ids-file`, `--excluded-csv`, and the `HEP_MINIMUM_USABLE_STREAK_EPOCHS` environment variable. Additions:
`--jobs` (patients processed at once), `--skip-hep`, `--skip-features` (no research tables), `--ica`,
`--no-dashboard` and `--rename-upper`.
Patient IDs always come from the upper-cased file names, as in Python. Files are only renamed
on disk when you pass `--rename-upper`.

## Outputs

```
out/
  segments/<project>/<stage>/<pid>_<stage>_<dur>_<step>.parquet  cleaned segment (replaces the pickle)
                                                                 one Float64 column per channel (volts);
                                                                 metadata: sfreq, ch_types, source file, electrode, start/end
  hep/<project>/<stage>/<pid>.parquet                            long format: project, stage, patient_id, channel,
                                                                 kind (hep | ecg_hep | rpeak), flipped, sample, time_s, amplitude_v
  results/<project>_<stage>/run_status.json                      same schema and skip rules as the Python tracker
  results/<project>_<stage>/summary.parquet|json                 one row per patient (status, reason, electrode,
                                                                 segment, R-peak stats, flipped channels, timings)
  results/<project>_<stage>/hep_all.parquet                      every patient's HEP in one table
  results/<project>_<stage>/research_table.parquet|csv           ONE ROW PER PATIENT: summary columns + every scalar
                                                                 feature below (sleep_*, qc_*, eeg_*, HRV_*, bhc_*, ica_*)
  hep_ica/<project>/<stage>/<pid>.parquet                        HEP after ICA ECG-component removal (--ica)
  features/hypnogram/<project>/<stage>/<pid>_hypnogram.parquet   per 30 s epoch and candidate electrode: YASA stage,
                                                                 bridged/smoothed stage, 5 class probabilities, confidence
  features/sleep_stats/<project>/<stage>/<pid>_sleep_stats.parquet  yasa.sleep_statistics (TIB, TST, SE, latencies, %stage)
  features/qc/<project>/<stage>/<pid>_qc_{channels,epochs,summary}.parquet  cleaning QC: bad channels and why
                                                                 (RANSAC / deviation / correlation / flat ...), AutoReject
                                                                 votes and bad epochs, % rejected, snipped seconds
  features/bandpower/<project>/<stage>/<pid>_bandpower_{epochs,summary}.parquet  per epoch x channel: abs/rel band power
                                                                 (delta..gamma), total power, spectral entropy, Hjorth,
                                                                 aperiodic 1/f slope/offset
  features/hrv/<project>/<stage>/<pid>_{hrv,beats}.parquet       neurokit2 HRV (time, frequency, non-linear; 90+ indices),
                                                                 beat table (R-peak sample/time, RR interval)
  features/brain_heart/<project>_<stage>/<pid>_<stage>_results_<band>.parquet  compute_brain_heart_coupling per
                                                                 15 s window: graph efficiency/clustering/modularity/
                                                                 assortativity + vagal SD1 / sympathetic SD2
  features/ica/<project>/<stage>/<pid>_ica_components.parquet    ICA components: ECG score, ICLabel label + probabilities,
                                                                 excluded flag (--ica)
  logs/hep_parquet_generation.log, logs/run_<project>_stage_<stage>_<ts>.log   Python log format and messages
  dashboard.html
```

Recordings mode (`cobrad-hep recordings`, port of `edf_cleaning.py`):

```
out/
  parquet_results/<project>/<file>.edf[_3600_k].parquet          eeg_data_to_features row, same columns/dtypes as Python
                                                                 (read by 5_streamlit_view.py)
  parquet_results/<project>_windows/<name>_{windows,psd}.parquet  per 5 s window: MPF, dominant frequency, PSWE flag; PSD
  cleaned_segments/<project>/<name>.parquet                      cleaned EEG (same format as segments/)
  features/qc/<project>/recordings/<name>_qc_*.parquet           cleaning QC
  <project>.parquet                                              all rows combined, parquet_file_name first (as Python)
  results/<project>_recordings/recordings_status.json            per-file status and timings
```

See `RESEARCH_FEATURES.md` for column-level schemas and units.

The pipeline restarts where it left off, like the Python version. Patients the tracker marks as
done are skipped. Existing segment files are loaded instead of re-reading the EDF. Duplicate
segments are reduced to the longest one.

## Validation

`validation/` holds the Python reference harness and the comparison tools:

* `make_synthetic_edf.py` generates a synthetic PSG fixture.
* `run_python_reference.py` runs the original Python pipeline with probes and saves every intermediate result as `.npy`.
* `src/bin/*check.rs` compare each Rust stage with those dumps.

See `VALIDATION.md` for the full results. In summary, on every test recording and stage the discrete
decisions and the log lines are identical to Python. The cleaned segments are bit-identical, and the HEP waveforms differ by at most 4e-15
relative, and the full pipeline runs 2.5 to 4.4 times faster than Python.

Reading segment metadata from Python: `pyarrow.parquet.read_metadata(path).metadata` gives `cobrad.sfreq`,
`cobrad.ch_types`, `cobrad.ch_names` and the other `cobrad.*` keys.

## Performance notes

* Channels are filtered and resampled in parallel with rayon, and staging candidates run in parallel.
  Use `--jobs N` to process several patients at once.
* EDF files are memory-mapped and decoded in parallel.
* mimalloc is the global allocator. The overlap-add filter allocates large FFT buffers, and glibc's
  mmap/munmap for those made parallel filtering about 3 times slower.
* The FFT is a pocketfft port that produces exactly scipy's results, which keeps decisions such as YASA's
  zero-crossing features identical. It covers every length, including generic radix and Bluestein, and matches scipy bit-for-bit on 196 tested lengths. It is about 2 to 7 times slower than realfft, which is the cost of bit-exactness.
