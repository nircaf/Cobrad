# cobrad-hep (Rust)

A Rust port of the Cobrad sleep-stage HEP pipeline. It takes EDF files or folders and writes
Parquet tables plus a self-contained HTML dashboard. It ports the following Python code:

| Python | Rust |
|---|---|
| `HEP_parquet_generation.process_patients_n1_stage_hep` (EDF read, line-noise detection, notch, band-pass, 256 Hz resample, `rename_channels`, ECG/EEG checks, EOG/EMG choice, YASA staging over Cz/C3/C4, streak selection, crop) | `src/pipeline.rs`, `src/edf.rs`, `src/channels.rs`, `src/yasa/` |
| `edf_cleaning.clean_mne_raw` (PyPREP NoisyChannels, interpolation, PrepPipeline, AutoReject) | `src/clean/` |
| `6_hep_group_comparison._process_patient_worker` (ECG cleaning, R-peaks, HEP and ECG-HEP averages, polarity flip) | `src/hep/` |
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

# rebuild the dashboard from existing results
cobrad-hep dashboard -o rust_hep_output --refresh 60
```

The options match the Python CLI: `--step-sec`, `--n1-duration-min`, `--rerun-failed`, `--reverse`,
`--patient-ids-file`, `--excluded-csv`, and the `HEP_MINIMUM_USABLE_STREAK_EPOCHS` environment variable. Additions:
`--jobs` (patients processed at once), `--skip-hep`, `--no-dashboard` and `--rename-upper`.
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
  logs/hep_parquet_generation.log, logs/run_<project>_stage_<stage>_<ts>.log   Python log format and messages
  dashboard.html
```

The pipeline restarts where it left off, like the Python version. Patients the tracker marks as
done are skipped. Existing segment files are loaded instead of re-reading the EDF. Duplicate
segments are reduced to the longest one.

## Validation

`validation/` holds the Python reference harness and the comparison tools:

* `make_synthetic_edf.py` generates a synthetic PSG fixture.
* `run_python_reference.py` runs the original Python pipeline with probes and saves every intermediate result as `.npy`.
* `src/bin/*check.rs` compare each Rust stage with those dumps.

See `VALIDATION.md` for the full results. In summary, on every test recording and stage the discrete
decisions and the log lines are identical to Python. The cleaned segments and HEP waveforms differ by at most 5e-15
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
  zero-crossing features identical. It is about 2 to 3 times slower than rustfft, which is the cost of bit-exactness.
