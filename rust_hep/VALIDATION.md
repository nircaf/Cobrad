# Validation: Rust vs Python

These tests compare the Rust pipeline with the original Python pipeline:
`HEP_parquet_generation.py`, then `edf_cleaning.clean_mne_raw`, then
`6_hep_group_comparison._process_patient_worker`.

Python reference environment: mne 1.13.2, yasa 0.6.5 (with yasa 0.7 `find_stage_epochs` breaks), pyprep 0.9.0,
autoreject 0.5.2, wfdb 6.3.0, neurokit2 0.3.0, pynapple 0.8.5, scipy 1.18.1, numpy 2.5.3.
Machine: 4 vCPU (AVX-512).

## End-to-end (EDF in, cleaned segment and HEP out)

`validation/e2e_compare.sh` runs `cobrad-hep run` and compares its output with
`run_python_reference.py` dumps. It checks the cleaned segments against the Python pickles, and the HEP, ECG-HEP and
R-peaks against the worker outputs.

| Recording | Stage | Segment (channels × samples) | Segment max rel. diff | HEP / ECG-HEP max rel. diff | Discrete outputs* | Python | Rust | Speed-up |
|---|---|---|---|---|---|---|---|---|
| SYN-001 (12 EEG, 512 Hz, 2 h) | light_sleep | 17 × 230403 | 1.6e-15 | 4.8e-15 / 4.4e-15 | identical | 19.7 s | 5.3 s | 3.7× |
| SYN-001 | W | 17 × 307203 | 2.0e-15 | 1.7e-15 / 1.4e-15 | identical | 19.2 s | 6.1 s | 3.2× |
| SYN2-001 (19 EEG, 2.5 h) | W | 24 × 307203 | 1.4e-15 | 2.2e-15 / 1.3e-15 | identical | 47.7 s | 13.6 s | 3.5× |
| SYN2-001 | N3 | no N3 found; tracker `no_segments` in both | – | – | identical | 30.3 s | 6.8 s | 4.4× |
| MULTI-001 (19 EEG, 500 Hz, 60 Hz line) + MULTI-002 (12 EEG, 256 Hz) | light_sleep | 24 × 230403, 17 × 245763 | 2.3e-15 | 3.5e-15 / 3.3e-15 | identical | 45.4 s | 18.1 s | 2.5× |

\* Discrete outputs are the line frequency, the channel renames and types, the staging candidates and the per-electrode
longest streaks, the chosen electrode, the stage counts and the segment start and end. For cleaning they are the
bad channels from each detector, the PREP outcome, the AutoReject thresholds and bad epochs, and the output channel
order and types. For HEP they are the R-peaks, the RR-cleaning log, the kept windows and the flipped channels.
The `run_status.json` reasons are compared too.

The INFO log lines that describe decisions (electrodes, streaks, stage counts, segment times, snip percentage,
patient summaries) are identical to Python's log, line for line.

`--jobs 2` gives the same outputs; MULTI drops to 16.9 s.

**Update: the cleaned segments are now bit-identical.** Two fixes made this possible. The pocketfft
port now covers every FFT length (generic radix passes and Bluestein), so the 500 Hz resample no
longer falls back to rustfft. `np_sum` now uses numpy's 8192-element blocked pairwise reduction.

| Recording | Stage | Segment max rel. diff | HEP / ECG-HEP max rel. diff | Rust |
|---|---|---|---|---|
| SYN-001 | light_sleep | **0** (bit-identical) | 3.6e-15 / 3.1e-15 | 4.0 s |
| MULTI-001 + MULTI-002 | light_sleep | **0** (bit-identical, both) | 2.9e-15 / 2.8e-15 | 11.8 s |

YASA features, probabilities and labels on MULTI-001 are now bit-identical too (before this, `nzc`
differed by 1 in some epochs and the probabilities by up to 6e-3). The remaining HEP differences of
about 3e-15 come from the HEP stage's own reductions.

## Per-stage checks (by each porting step; tools in `src/bin/*_check.rs`)

* **Preprocessing** (EDF read, line-frequency detection, notch, band-pass, resample to 256 Hz, rename): bit-identical to MNE.
  This holds because the FFT is a port of pocketfft (scipy's FFT library) that gives the same bits, and the
  complex multiplies round like numpy's FMA-based ones.
* **YASA** (4 runs: light_sleep, W ×2, N3): `prep_for_yasa` output bit-identical; all 116 float32 features identical;
  probabilities and labels identical; the electrode, streak and segment choice is identical.
* **clean_mne_raw** (5 synthetic inputs with 12 and 19 EEG channels, flat, noisy and swapped channels): every
  NoisyChannels bad set, every RANSAC decision (seeded), every PREP outcome and every AutoReject consensus,
  `n_interpolate` and bad epoch is identical. The output differs by at most 2.6e-12 relative.
* **HEP** (the reference patient plus 24 edge cases: inverted ECG, edge R-peaks, short or flat or noisy ECG,
  sampling rates of 200, 250 and 500 Hz, other montages): R-peaks, keep masks, flipped channels, the log and the
  None-vs-result outcome are all identical. The waveforms differ by at most 9e-14 relative.

## What cannot be bit-identical, and why

1. **Floating-point rounding (~1e-15 relative).** Some operations in numpy, BLAS and LAPACK do their arithmetic in a
   different order than the Rust code: matrix products, pseudo-inverses, `lfilter_zi`'s LU solve, and the
   least-squares fit in savgol. That leaves differences of about 1 ulp, which never changed a decision in these tests.
2. **RANSAC (PyPREP).** `edf_cleaning` creates `NoisyChannels` without a seed, so Python's own result depends on the
   OS-seeded global RNG and can change between Python runs. Rust uses an exact copy of numpy's legacy MT19937 with
   seed 0, so it matches Python whenever Python is seeded the same way. On these inputs the final bad set was the same
   for every seed tried.
3. **AutoReject's Bayesian optimisation.** The Gaussian-process kernel matrix is nearly singular (condition number
   about 4e11), so the proposed thresholds depend on LAPACK's exact rounding. This also differs between machines
   running Python. The chosen thresholds agreed to about 1e-12 and the bad epochs were identical on every input,
   but that is not guaranteed for every recording. Setting `COBRAD_SCIPY_OPENBLAS` / `COBRAD_NUMPY_OPENBLAS` to
   the OpenBLAS libraries that ship with scipy and numpy makes Rust call the same LAPACK routines.
4. **CPU-dependent numpy kernels.** numpy's `exp` (SVML), its dot product (the OpenBLAS AVX-512 kernel) and its FMA
   use depend on the CPU. The Rust code reproduces the AVX-512, FMA-enabled behaviour. On older CPUs, Python itself
   would differ from these results at the ulp level.
5. **Output container.** The cleaned segments are written as Parquet (one float64 column per channel, plus
   key-value metadata for sfreq, types and source) instead of pickled `mne.io.Raw` objects.
   `validation/pickle_to_segment_parquet.py` converts existing pickles, so Rust can resume from or re-run HEP on
   segments that Python produced.

## Reproduce

```bash
python validation/make_synthetic_edf.py data/EDF_Format/SYN/SYN-001.edf
python validation/run_python_reference.py --edf-root data/EDF_Format/SYN --stage light_sleep \
       --workdir pyref --dump pyref/py_dump
cargo build --release
validation/e2e_compare.sh target/release/cobrad-hep /tmp/rust_out data/EDF_Format/SYN:light_sleep:pyref
```

## ICA variant of the HEP worker (`apply_ica=True`, `src/ica/`)

Ports `_apply_ica_ecg_removal` and the ICA path of `_process_patient_worker`: 1–100 Hz copy +
standard_1020 montage + CAR, `mne.preprocessing.ICA(method='picard', fit_params=dict(ortho=False,
extended=True), random_state=42, max_iter=500)` (python-picard 0.8.3; production uses picard when it is
installed), `find_bads_ecg(method='correlation')` with the top-score fallback, ICLabel
(mne_icalabel 0.10.0 features + the ONNX network weights exported by
`validation/export_iclabel_weights.py` to `assets/iclabel/`), `ica.apply`, then the normal HEP worker.

Note: the Python worker excludes ICLabel labels in `{'muscle', 'eye', 'heart', 'line_noise',
'channel_noise'}`, but mne_icalabel returns `'muscle artifact'`, `'eye blink'`, `'heart beat'`,
`'line noise'`, `'channel noise'`. No label ever matches, so ICLabel never adds an exclusion in Python.
The port reproduces this; the labels and probabilities are still reported in `IcaReport`.

Reference: `validation/ica_reference.py` (runs the real worker with spies), compared by
`src/bin/ica_check.rs`. Results (all four test segments, Python-cleaned pickles at 256 Hz):

| Segment | EEG / comps | picard iters Py / Rust | ECG inds | excluded | labels | unmixing max rel | ICLabel prob max abs | cleaned EEG max rel | HEP max rel | ECG-HEP max rel |
|---|---|---|---|---|---|---|---|---|---|---|
| SYN-001 light | 12 / 11 | 106 / 106 | [] (fallback 0) | [0] = | identical | 3.6e-7 | 7.3e-7 | 6.5e-8 | 1.3e-9 | 3.1e-15 |
| MULTI-001 light | 19 / 15 | 228 / 246 | [0] = | [0] = | identical | 1.2e-3 | 1.6e-3 | 1.3e-4 | 2.4e-6 | 1.3e-15 |
| MULTI-002 light | 12 / 11 | 101 / 104 | [] (fallback 0) | [0] = | identical | 4.0e-4 | 3.9e-4 | 2.9e-5 | 2.2e-7 | 2.8e-15 |
| SYN2-001 W | 19 / 15 | 153 / 154 | [0] = | [0] = | identical | 3.6e-4 | 2.9e-4 | 2.8e-5 | 4.5e-7 | 2.7e-15 |

Pre-whitener and PCA mean are bit-identical; PCA explained variance agrees to 3e-15 and PCA
components to 5e-13. Component order and signs after MNE's variance sort are identical in every case.
The `[ICA] ...` lines, R-peaks and flipped channels are identical.

What is not exact: picard is an iterative L-BFGS solver stopped at a gradient norm of 1e-7. Its
statistics are sums over ~2e5 samples, which Rust accumulates in a different order from
numpy/OpenBLAS (and Rust's tanh/exp differ from numpy's SIMD versions by an ulp). These 1e-16 differences
change the line-search path, so the iteration counts differ by up to 8 % and the final unmixing
matrices agree only to the solver tolerance divided by the conditioning of the problem. The synthetic
sources are close to Gaussian, so that is 1e-7 to 1e-3. Running the Rust picard on Python's exact whitened input
gives the same spread (1e-8 to 1.3e-3), so the spread comes from the solver's sensitivity and is not a
porting error. The ICLabel network runs in float32 (onnxruntime in Python), so its probabilities
differ by float32 rounding on top of the feature differences.

Timing (machine shared, load average 8–10 on 4 cores, dev build): whole ICA step Rust 11–54 s vs
Python 12–47 s; picard alone Rust 8–32 s vs Python 11–44 s. Under this load each process gets roughly
one core, so the Rust timings show almost no gain from parallelism. The cost is dominated by the
`exp`/`log1p` calls in the loss (glibc scalar; numpy uses SIMD), and ICLabel's convolutions take
3–6 s against 1–2 s for onnxruntime.

Reproduce:
```bash
python validation/ica_reference.py --pkl SEG.pkl --out ref_dir
python validation/pickle_to_segment_parquet.py SEG.pkl seg.parquet
cargo run --bin ica_check -- seg.parquet ref_dir
```

## Brain-heart coupling and network features (`src/features/{brain_heart,network,nk}.rs`)

References: `validation/network_reference.py` and `validation/brain_heart_reference.py` (real
`compute_brain_heart_coupling`, networkx 3.7, neurokit2 0.3.0), compared by
`src/bin/brain_heart_check.rs {graphs|network|bh}`.

* **networkx ports** (transitivity, global efficiency, degree assortativity, label-propagation modularity): 600/600 random and edge-case graphs give identical values and communities.
* **`compute_network_features`**: 40 random EEG windows × 5 bands are bit-identical, including zero-variance channels, duplicate channels and NaNs.
* **`compute_brain_heart_coupling`**: 15 cases, including 250/500 Hz, an inverted ECG, NaN gaps, several EDFs averaged and step 2.5 s. R-peaks, quality masks and every window of every band table are bit-identical. The flat-ECG, no-ECG and no-EEG cases fail or skip the same way as Python.
* **Not exact:** the only difference is scipy's `lfilter_zi`, which solves an ill-conditioned system with OpenBLAS. It changes the start transient of the cleaned ECG by up to 2e-8 relative, and no output changes. Setting `COBRAD_NUMPY_OPENBLAS=<numpy.libs/libscipy_openblas64_*.so>` loads numpy's own solver and makes it exact.
* **Speed:** 0.15–0.6 s in Rust vs 44–256 s in Python per patient.

## Whole-recording features (`recordings` subcommand; `src/features/{eeg_features,recording}.rs`)

Reference: `validation/eeg_features_reference.py` (real `edf_cleaning.process_file` and
`eeg_data_to_features`), compared by `src/bin/features_check.rs {features|edfmeta|recording|fft}`
and by the `cobrad-hep recordings` CLI.

* **`eeg_data_to_features` on the same cleaned data:** every column (299–460 per row) and every per-window PSD/MPF value is bit-identical, with the same key order and int/float types.
* **EDF header metadata** (MNE `raw.info` keys, annotations repr, highpass/lowpass, meas_date): identical on all fixtures.
* **End-to-end from raw EDF** (`cobrad-hep recordings`):

| Recording | Rows | Columns and dtypes | Worst relative diff | Rust | Python |
|---|---|---|---|---|---|
| FEAT-001 (25 min, 12 EEG) | 1 | identical (314) | 1.4e-12 (median) | 4.9 s | 67 s |
| 0345-042 (65 min, 200 Hz, 19 EEG) | 2 chunks | identical (478) | 5.5e-13 (skewness) | 38 s | 494 s |
| SYN-001 (>60 min) | 2 chunks | identical (317) | 5.9e-12 (kurtosis) | 31 s | 388 s |

  Those differences came from the 1e-15 cleaning differences propagating through higher moments. Since the
  `np_sum` / FFT fixes, the FEAT-001 row is **bit-identical** (all 314 columns, worst relative diff 0). Channel means of zero-mean cleaned EEG are rounding noise, so they are scored relative to the channel standard deviation (worst 2.5e-16).

## Research tables written by the pipeline

Validated per family in `RESEARCH_FEATURES.md` (`src/bin/research_check.rs` against neurokit2 / yasa / antropy). Running them inside `cobrad-hep run` leaves the stage outputs unchanged: SYN light_sleep segment max_rel 1.63e-15, HEP 4.75e-15, identical decisions.
