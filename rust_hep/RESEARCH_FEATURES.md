# Research feature tables (`src/features/`)

Four feature families computed from the pipeline products, each a pure function plus a Parquet
writer. Every file carries `cobrad.units` (JSON column -> unit) and `cobrad.description` in its
key-value metadata (`pyarrow.parquet.read_metadata(path).metadata`).

| Family | Input | API | Tables |
|---|---|---|---|
| HRV | `HepResult.rpeaks`, sfreq | `hrv::hrv_all`, `hrv_time`, `hrv_frequency`, `hrv_nonlinear`, `beat_table` | `hrv_table` / `write_hrv`, `beat_table_parquet` / `write_beats` |
| Hypnogram | `yasa::StagingOutcome` | `hypnogram::hypnogram_epochs`, `sleep_statistics`, `sleep_stats_rows` | `epochs_table` / `write_hypnogram`, `stats_table` / `write_sleep_stats` |
| Band power | cleaned segment (`output::read_segment`) | `bandpower::segment_bandpower(&Raw)`, `segment_bandpower_file(path)`, `epoch_features` | `epochs_table`, `summary_table`, `write_bandpower` |
| Cleaning QC | `clean::CleanReport` (`clean_mne_raw_with`, `keep_intermediates: true` for the AutoReject votes) | `qc::clean_qc(&report, 256.0, original_s, cleaned_s)` | `channels_table`, `epochs_table`, `summary_table`, `write_qc` |

| Brain-heart coupling | cleaned segments (all of the patient's), ECG | `brain_heart::compute_brain_heart_coupling(&[Raw], pid, step_sec)`, `network::compute_network_features` | `write_results` (one table per band) |
| Whole-recording features | EDF (`recordings` subcommand) | `recording::process_recording`, `eeg_features::eeg_data_to_features` | `write_row_parquet`, `write_window_tables` |
| ICA | cleaned segment (`--ica`) | `ica::process_patient_ica_detailed` -> `IcaReport` | `research::write_ica_features` |

All tables start with `project, stage, patient_id`.

## How the pipeline writes them (`src/research.rs`)

`cobrad-hep run` writes every family per patient as it finishes (pass `--skip-features` to turn
this off) and keeps one row of scalar summaries per patient in
`results/<project>_<stage>/research_rows.json`. From that it rewrites
`results/<project>_<stage>/research_table.parquet` and `.csv` after every patient: one row per
patient with the run summary columns followed by

| Prefix | Content |
|---|---|
| `sleep_*` | `yasa.sleep_statistics` of the chosen electrode's smoothed hypnogram |
| `qc_*` | cleaning QC summary (bad channels, AutoReject epochs, % rejected) |
| `eeg_*` | channel mean of the per-channel epoch means of the band-power / spectral features |
| `hrv_*`, `HRV_*` | neurokit2 HRV indices of the HEP R-peaks |
| `bhc_<band>_*` | mean over windows of the brain-heart coupling table (and its number of windows) |
| `ica_*` | ICA summary (components, iterations, excluded) with `--ica` |

Hypnogram, sleep statistics and QC need the staging and cleaning reports, which exist only when a
segment is computed in the run. A resumed run that loads a saved segment keeps the values stored in
`research_rows.json` and recomputes the others. The dashboard has a "Research features" section that
shows these scalars by family.

Python quirks the ports keep (see `VALIDATION.md`): in `compute_brain_heart_coupling` the
`Modularity` and `Assortativity` columns are swapped (tuple-unpacking order). `eeg_data_to_features`
never produces connectivity columns (`spectral_connectivity` is bound to the `SpectralConnectivity`
class and always raises). The ICA worker's ICLabel exclusion never matches, because
`mne_icalabel` labels are 'muscle artifact', 'eye blink', ..., not 'muscle', 'eye', ...

## Schemas

**HRV** (one row per patient-stage): `n_rpeaks`, `duration_s`, then neurokit2's column names:
`HRV_MeanNN, SDNN, SDANN1, SDNNI1, SDANN2, SDNNI2, SDANN5, SDNNI5, RMSSD, SDSD, CVNN, CVSD, MedianNN,
MadNN, MCVNN, IQRNN, SDRMSSD, Prc20NN, Prc80NN, pNN50, pNN20, MinNN, MaxNN, HTI, TINN` (ms, %, or
unitless), `HRV_ULF, VLF, LF, HF, VHF, TP, LFHF, LFn, HFn, LnHF` (normalised PSD units, see below),
`HRV_SD1, SD2, SD1SD2, S, CSI, CVI, CSI_Modified, PIP, IALS, PSS, PAS, GI, SI, AI, PI, C1d, C1a, SD1d,
SD1a, C2d, C2a, SD2d, SD2a, Cd, Ca, SDNNd, SDNNa, DFA_alpha1, DFA_alpha2, ApEn, SampEn, ShanEn`.
NaN is written as null.

**Beats** (one row per R-peak): `beat, rpeak_sample (segment samples), rpeak_time_s, rr_ms`
(interval ending at this beat, null for the first beat).

**Hypnogram** (one row per 30 s epoch per staged candidate electrode): `electrode, epoch, onset_s,
stage_pred, stage_after_bridge, stage_smoothed (chosen electrode only, else null), proba_N1, proba_N2,
proba_N3, proba_R, proba_W, confidence (max proba), chosen, in_selected_segment`.

**Sleep statistics** (one row per electrode x hypnogram variant `pred | after_bridge | smoothed`, the
last for the chosen electrode only): `electrode, hypnogram, chosen, n_epochs, TIB, SPT, WASO, TST, N1,
N2, N3, REM, NREM, SOL, Lat_N1, Lat_N2, Lat_N3, Lat_REM` (minutes), `pct_N1, pct_N2, pct_N3, pct_REM,
pct_NREM, SE, SME` (%; yasa's `%N1` etc. renamed `pct_*`).

**Band power, per epoch** (one row per 30 s epoch x EEG channel): `epoch, onset_s, onset_recording_s,
channel, abs_{delta,theta,alpha,sigma,beta,gamma}` (µV²), `rel_*` (fraction of `TotalAbsPow`),
`TotalAbsPow` (µV², 0.5-40 Hz), `FreqRes` (Hz), `spectral_entropy` (0-1), `hjorth_activity` (µV²),
`hjorth_mobility` (1/sample), `hjorth_complexity`, `aperiodic_slope`, `aperiodic_offset`,
`aperiodic_r2`. Bands: delta 0.5-4, theta 4-8, alpha 8-12, sigma 12-16, beta 16-30, gamma 30-40 Hz.
**Band power, summary**: one row per channel, `n_epochs` and `mean_<feature>` (NaN-ignoring mean
over epochs).

**QC channels** (one row per EEG channel): `channel, ch_type, fixbad_{nan,flat,deviation,hf_noise,
correlation,snr,dropout,psd,ransac}_bad, deviation_z, hf_noise_z, correlation_bad_frac, psd_z,
ransac_bad_frac, std_robust_z, ptp_robust_z, bad_by_amplitude_stat, bad_fixbad, interpolated_fixbad,
prep_robust_reference_bad, prep_bad_before_interpolation, prep_interpolated, prep_still_noisy,
ar_threshold_v, ar_n_epochs_over_threshold, ar_n_epochs_interpolated`.
**QC epochs** (one row per 2 s AutoReject epoch): `epoch, onset_s, duration_s, bad,
n_channels_over_threshold, n_channels_interpolated_ar, channels_over_threshold,
channels_interpolated_ar`.
**QC summary** (one row): `line_freq, n_eeg_channels, n_bad_channels_fixbad, n_bad_channels_prep,
n_bad_channels, bad_channels, prep_iterations, prep_error, noisy_error, fixbad_interp_error,
ar_consensus, ar_n_interpolate, n_ar_epochs, n_bad_epochs, pct_rejected, rejected_s, snipped_s`.

## Reference behaviour reproduced (and its quirks)

* **HRV (neurokit2 0.3.0).** RR = `diff(peaks)/sfreq*1000`; RR times are `cumsum(rr/1000)`.
  `pNN50/pNN20` divide by `len(diff)+1`. `SDANN*/SDNNI*` are NaN when fewer than 3 (rounded) windows
  fit. TINN: neurokit never resets its inner `m` loop, so only the first `N` candidate is evaluated;
  reproduced. Frequency domain: quadratic B-spline interpolation at 100 Hz (scipy `interp1d`,
  constant fill with the first/last RR beyond the last beat), Welch with nperseg = N/2, nfft = 2*nperseg,
  Hann, no detrend, mean removed once, PSD **normalised to its maximum** (neurokit default, so the
  band powers are relative units, not ms²), band power by trapezoid on `lo <= f < hi`, 0 -> NaN. With
  `min_frequency = 4/duration`, ULF is NaN for segments shorter than ~20 min (always here). DFA alpha2
  uses `linspace(12, int((n+1)/10), int((n+1)/10)-11).astype(int)` scales (duplicates kept) and is NaN
  for < 129 intervals. ApEn/SampEn: m=2, r=0.2*SD (ddof 1), Chebyshev, `<=`, self-matches counted
  (sklearn KDTree). ShanEn: Shannon entropy (bits) of the distinct RR values (RR is quantised to
  1000/sfreq ms). HRV is computed on the pipeline's R-peaks as they are; when the RR log removed beats,
  intervals spanning gaps are kept (neurokit sees no "missing" interval with peak input).
  Not ported: FuzzyEn, MSEn, CMSEn, RCMSEn, CD, HFD, KFD, LZC, MFDFA_*, Symbolic_*.
* **Sleep statistics (yasa 0.6.5).** Counts / 2 (epochs per minute), latencies from the recording
  start, % of TST, NaN latency when a stage is absent; yasa raises when there is no sleep at all, the
  port returns NaN for every column.
* **Band power (yasa.bandpower).** Median-averaged Hamming Welch (4 s), bands inclusive at both
  ends, Simpson integration; `rel_*` = band / Simpson total over 0.5-40 Hz (bands overlap at their
  edges, so `rel_*` do not sum to exactly 1). Spectral entropy uses antropy's Welch (Hann, mean,
  nperseg 4 s), normalised by log2(n_freqs). Hjorth per sample (antropy `sf=None`). Aperiodic slope:
  OLS of log10 PSD (the yasa Welch PSD) on log10 f over 2-40 Hz; the slope is negative (−exponent).
  A trailing partial epoch (< 30 s) is dropped.
* **QC.** Only the bad-epoch mask of AutoReject is used by `clean_mne_raw` (bad 2 s epochs set to NaN
  and linearly interpolated in time); `n_channels_interpolated_ar` is what AutoReject's reject log
  would interpolate (`min(n_over, n_interpolate)` worst channels) and is not applied to the output.
  `std_robust_z` is numerically meaningless after `clean_mne_raw` standardises every EEG channel to
  std 1e-5 (MAD ~ 0 + 1e-12, so the z-scores are ±1e-9 rounding noise in both implementations).
  `snipped_s` follows the pipeline (`original.last_time - cleaned.last_time`; can be a few ms
  negative/positive when the input rate is not 256 Hz).

## Validation (`src/bin/research_check.rs`, `validation/research_features_reference.py`)

`validation/run_research_validation.sh PY_DUMP EDF_DIR SEGMENTS CLEAN_DUMPS WORK` runs everything.
Maximum relative difference per column vs the Python libraries:

| Family | Data | Result |
|---|---|---|
| HRV time domain (25 cols) | MULTI-001 (815 peaks), multi-002 (992), synthetic 60/400/3000 beats | 0.0 (bit-identical) |
| HRV frequency (10 cols) | same | ≤ 6.2e-14 (VLF of multi-002); interpolated RR series ≤ 4.5e-16 of its max |
| HRV nonlinear (32 cols) | same | 0.0 (bit-identical) except DFA_alpha1/2 ≤ 4.3e-14 (least-squares rounding vs np.polyfit) |
| Sleep statistics | MULTI-001 (Cz), multi-002 (C3, C4); pred / after_bridge / smoothed | identical (0.0); labels identical |
| Band power + spectral | 2 cleaned light-sleep segments (30 x 19, 32 x 12 epoch-channels) | abs ≤ 5.7e-16, rel / TotalAbsPow ≤ 1.8e-15, spectral entropy ≤ 6e-16, Hjorth 0.0, slope ≤ 1.5e-15, offset ≤ 3.0e-15 |
| QC | 5 clean fixtures (fx12, fx_bad12, fx_bad19, fx_decorr19, fx_smooth19) | every detector flag, fix_bad bad set, PREP sets / error, bad-epoch mask and every per-epoch AutoReject vote (recomputed with autoreject's `get_reject_log`) identical; z-scores ≤ 6e-11 rel, AR thresholds ≤ 4e-12 rel |
