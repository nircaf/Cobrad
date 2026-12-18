//! Port of the YASA sleep staging + segment selection part of `HEP_parquet_generation.py`
//! (yasa 0.6.5 `SleepStaging`, `prep_for_yasa`, `find_stage_epochs`, streak search, electrode
//! choice, W-run logic, 1200 s cap).

pub mod features;
pub mod lgbm;
pub mod models;
pub mod npcomplex;
pub mod ops;
pub mod pocketfft;
mod pocketfft_cplx;
pub mod prep;
pub mod selection;

use crate::raw::{ChType, Raw};
use anyhow::{bail, Result};
use features::{compute_features, Features, Kind};
use rayon::prelude::*;

pub use prep::{prep_for_yasa, resolve_eog_emg};
pub use selection::{find_longest_stage_streak, find_stage_epochs, smooth_sleep_stages};

/// `_YASA_EEG_PRIORITY`
pub const YASA_EEG_PRIORITY: [&str; 3] = ["Cz", "C3", "C4"];
pub const EPOCH_SEC: i64 = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    N1,
    N2,
    N3,
    R,
    W,
}

impl Stage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Stage::N1 => "N1",
            Stage::N2 => "N2",
            Stage::N3 => "N3",
            Stage::R => "R",
            Stage::W => "W",
        }
    }
    pub fn parse(s: &str) -> Option<Stage> {
        Some(match s {
            "N1" => Stage::N1,
            "N2" => Stage::N2,
            "N3" => Stage::N3,
            "R" => Stage::R,
            "W" => Stage::W,
            _ => return None,
        })
    }
}

/// Target labels for a pipeline stage name (`['N1','N2']` for light_sleep, else `[stage]`).
pub fn target_stages(stage: &str) -> Vec<Stage> {
    if stage == "light_sleep" {
        vec![Stage::N1, Stage::N2]
    } else {
        Stage::parse(stage).into_iter().collect()
    }
}

/// Output of `SleepStaging(...).predict()` (+ `predict_proba`).
#[derive(Clone, Debug)]
pub struct StagingPrediction {
    pub model: &'static str,
    pub features: Features,
    /// `clf.classes_`
    pub classes: Vec<Stage>,
    /// (n_epochs, n_classes)
    pub proba: Vec<Vec<f64>>,
    pub preds: Vec<Stage>,
}

/// `yasa.SleepStaging(raw, eeg_name, eog_name=, emg_name=).predict()` (yasa 0.6.5, auto model).
pub fn sleep_staging(raw: &Raw, eeg_name: &str, eog_name: Option<&str>, emg_name: Option<&str>) -> Result<StagingPrediction> {
    let mut names = vec![eeg_name];
    let mut kinds = vec![Kind::Eeg];
    if let Some(e) = eog_name {
        names.push(e);
        kinds.push(Kind::Eog);
    }
    if let Some(e) = emg_name {
        names.push(e);
        kinds.push(Kind::Emg);
    }
    let mut idx = Vec::new();
    for n in &names {
        match raw.idx(n) {
            Some(i) => idx.push(i),
            None => bail!("{n} does not exist"),
        }
    }
    let mut pick = raw.pick(&idx);
    if !(raw.sfreq > 80.0) {
        bail!("Sampling frequency must be at least 80 Hz.");
    }
    if pick.sfreq != 100.0 {
        pick.resample(100.0);
    }
    // get_data(units=dict(eeg="uV", emg="uV", eog="uV", ecg="uV")): misc channels stay in V
    for (row, t) in pick.data.iter_mut().zip(&pick.ch_types) {
        if matches!(t, ChType::Eeg | ChType::Emg | ChType::Eog | ChType::Ecg) {
            row.iter_mut().for_each(|v| *v *= 1e6);
        }
    }
    let feats = compute_features(&pick.data, &kinds, pick.sfreq)?;
    let model = models::get_model(eog_name.is_some(), emg_name.is_some())?;
    // _validate_predict + X = features[clf.feature_name_]
    let mut cols = Vec::with_capacity(model.feature_names.len());
    for f in &model.feature_names {
        match feats.names.iter().position(|n| n == f) {
            Some(i) => cols.push(i),
            None => bail!("feature {f} present in the classifier but not in the current feature set"),
        }
    }
    if cols.len() != feats.names.len() {
        bail!("current feature set has features not present in the classifier");
    }
    let classes: Vec<Stage> = model
        .classes
        .iter()
        .map(|c| Stage::parse(c).ok_or_else(|| anyhow::anyhow!("unknown class {c}")))
        .collect::<Result<_>>()?;
    let proba: Vec<Vec<f64>> = (0..feats.n_epochs)
        .into_par_iter()
        .map(|e| {
            let row: Vec<f64> = cols.iter().map(|&c| feats.values[c][e]).collect();
            model.booster.predict_proba(&row)
        })
        .collect();
    let preds = proba.iter().map(|p| classes[crate::dsp::numeric::argmax(p)]).collect();
    Ok(StagingPrediction { model: model.name, features: feats, classes, proba, preds })
}

/// Result of evaluating one EEG candidate (`evaluate_candidate` in the pipeline).
#[derive(Clone, Debug)]
pub struct CandidateResult {
    pub electrode: String,
    /// `Err` text when prep_for_yasa / SleepStaging failed (the pipeline logs and skips it)
    pub error: Option<String>,
    pub prediction: Option<StagingPrediction>,
    /// predictions after `find_stage_epochs` mutated them (bridged gaps relabelled)
    pub preds_mutated: Vec<Stage>,
    pub stage_epochs: Vec<usize>,
    pub longest_start: Option<usize>,
    pub longest_len: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FailureReason {
    /// no channel containing 'ecg'/'ekg'
    NoEcg,
    /// no channel of `eeg_channels`
    NoEeg,
    /// no candidate reached the usable streak (`no_stage`)
    NoStage,
    /// `no_continuous` (non-W stage without a segment; unreachable in practice)
    NoContinuous,
    /// W stage with no qualifying W run: the pipeline's `max([])` raises -> processing_error
    ProcessingError(String),
}

impl FailureReason {
    pub fn as_str(&self) -> &str {
        match self {
            FailureReason::NoEcg => "no_ecg",
            FailureReason::NoEeg => "no_eeg",
            FailureReason::NoStage => "no_stage",
            FailureReason::NoContinuous => "no_continuous",
            FailureReason::ProcessingError(_) => "processing_error",
        }
    }
}

#[derive(Clone, Debug)]
pub struct StagingOutcome {
    pub eog_name: Option<String>,
    pub emg_name: Option<String>,
    /// ordered candidates (`_YASA_EEG_PRIORITY` filtered by availability)
    pub candidates: Vec<String>,
    /// one entry per candidate, in candidate order
    pub results: Vec<CandidateResult>,
    pub minimum_usable_streak: usize,
    pub min_stage_epochs: usize,
    pub tried_electrodes: Vec<String>,
    pub chosen: Option<String>,
    /// the 100 Hz `prep_for_yasa` output of the chosen electrode (`raw = raw_staged`)
    pub raw_staged: Option<Raw>,
    /// predictions of the chosen electrode after find_stage_epochs mutation
    pub predicted_stages: Option<Vec<Stage>>,
    pub smooth_stages: Option<Vec<Stage>>,
    /// `stage_segments_in_file` before the longest/cap step
    pub stage_segments: Vec<(i64, i64)>,
    /// final (start_sec, end_sec): longest segment, end capped at start + 1200
    pub segment: Option<(i64, i64)>,
    pub failure: Option<FailureReason>,
}

/// `minimum_usable_streak = max(10, int(os.environ.get("HEP_MINIMUM_USABLE_STREAK_EPOCHS", "15")))`
pub fn minimum_usable_streak() -> Result<usize> {
    let v = std::env::var("HEP_MINIMUM_USABLE_STREAK_EPOCHS").unwrap_or_else(|_| "15".into());
    let n: i64 = v.trim().replace('_', "").parse().map_err(|_| anyhow::anyhow!("invalid literal for int(): {v:?}"))?;
    Ok(n.max(10) as usize)
}

/// Sleep staging + segment selection of `process_patients_n1_stage_hep` on the preprocessed
/// (notch/filter/resample/rename) `raw`, for `stage` in {light_sleep, N1, N2, N3, R, W}.
pub fn stage_and_select(raw: &Raw, stage: &str, n1_duration_min: u32) -> Result<StagingOutcome> {
    stage_and_select_owned(raw.clone(), stage, n1_duration_min)
}

/// Labels as strings (`'N1'`, ..., `'W'`), e.g. for the `preds` of the orchestration adapter.
pub fn stages_to_strings(s: &[Stage]) -> Vec<String> {
    s.iter().map(|x| x.as_str().to_string()).collect()
}

impl CandidateResult {
    /// `len(s_epochs)` of the pipeline (epochs of the target stage after bridging)
    pub fn n_stage_epochs(&self) -> usize {
        self.stage_epochs.len()
    }
}

impl StagingOutcome {
    /// `stage_segments` as float seconds (start_sec, end_sec)
    pub fn stage_segments_f64(&self) -> Vec<(f64, f64)> {
        self.stage_segments.iter().map(|&(a, b)| (a as f64, b as f64)).collect()
    }
    /// longest streak (epochs) of the chosen electrode
    pub fn chosen_lon_len(&self) -> Option<usize> {
        let c = self.chosen.as_ref()?;
        self.results.iter().find(|r| &r.electrode == c).map(|r| r.longest_len)
    }
}

/// Same as [`stage_and_select`] but takes the Raw by value (avoids one full copy). No logging.
pub fn stage_and_select_owned(raw: Raw, stage: &str, n1_duration_min: u32) -> Result<StagingOutcome> {
    let mut out = StagingOutcome {
        eog_name: None,
        emg_name: None,
        candidates: vec![],
        results: vec![],
        minimum_usable_streak: minimum_usable_streak()?,
        min_stage_epochs: (n1_duration_min as f64 * 60.0 / EPOCH_SEC as f64) as usize,
        tried_electrodes: vec![],
        chosen: None,
        raw_staged: None,
        predicted_stages: None,
        smooth_stages: None,
        stage_segments: vec![],
        segment: None,
        failure: None,
    };
    if !raw.ch_names.iter().any(|c| {
        let l = c.to_lowercase();
        l.contains("ecg") || l.contains("ekg")
    }) {
        out.failure = Some(FailureReason::NoEcg);
        return Ok(out);
    }
    let eeg_channels = &crate::channels::CONFIG.eeg_channels;
    let available: Vec<String> = raw.ch_names.iter().filter(|c| eeg_channels.contains(c)).cloned().collect();
    if available.is_empty() {
        out.failure = Some(FailureReason::NoEeg);
        return Ok(out);
    }
    let mut raw = raw;
    let (eog, emg) = resolve_eog_emg(&mut raw);
    out.eog_name = eog.clone();
    out.emg_name = emg.clone();
    out.candidates = YASA_EEG_PRIORITY.iter().filter(|c| available.iter().any(|a| a == *c)).map(|s| s.to_string()).collect();
    let targets = target_stages(stage);

    let preps = prep::prep_for_yasa_many(&raw, &out.candidates);
    let evaluated: Vec<(CandidateResult, Option<Raw>)> = out
        .candidates
        .par_iter()
        .zip(preps.into_par_iter())
        .map(|(cand, prep)| {
            let fail = |e: String| {
                (
                    CandidateResult {
                        electrode: cand.clone(),
                        error: Some(e),
                        prediction: None,
                        preds_mutated: vec![],
                        stage_epochs: vec![],
                        longest_start: None,
                        longest_len: 0,
                    },
                    None,
                )
            };
            let raw_try = match prep {
                Ok(Some(r)) => r,
                Ok(None) => return fail("prep_for_yasa returned None (flat channel)".into()),
                Err(e) => return fail(e.to_string()),
            };
            let pred = match sleep_staging(&raw_try, cand, eog.as_deref(), emg.as_deref()) {
                Ok(p) => p,
                Err(e) => return fail(e.to_string()),
            };
            let mut mutated = pred.preds.clone();
            let s_epochs = find_stage_epochs(&mut mutated, &targets, 6);
            let (ls, ll) = find_longest_stage_streak(&s_epochs, 3);
            (
                CandidateResult {
                    electrode: cand.clone(),
                    error: None,
                    prediction: Some(pred),
                    preds_mutated: mutated,
                    stage_epochs: s_epochs,
                    longest_start: ls,
                    longest_len: ll,
                },
                Some(raw_try),
            )
        })
        .collect();
    let (results, mut raws): (Vec<CandidateResult>, Vec<Option<Raw>>) = evaluated.into_iter().unzip();
    out.results = results;

    // failures are logged first (as_completed), then candidates sorted by
    // (lon_len, -priority index) descending
    for r in &out.results {
        if r.error.is_some() {
            out.tried_electrodes.push(r.electrode.clone());
        }
    }
    let mut order: Vec<usize> = (0..out.results.len()).filter(|&i| out.results[i].error.is_none()).collect();
    order.sort_by(|&a, &b| (out.results[b].longest_len, std::cmp::Reverse(b)).cmp(&(out.results[a].longest_len, std::cmp::Reverse(a))));
    let mut usable: Vec<usize> = Vec::new();
    for &i in &order {
        let r = &out.results[i];
        if r.stage_epochs.is_empty() {
            out.tried_electrodes.push(r.electrode.clone());
            continue;
        }
        if r.longest_len >= out.minimum_usable_streak {
            usable.push(i);
        } else {
            out.tried_electrodes.push(r.electrode.clone());
        }
    }
    // max(usable, key=lon_len): first maximum in the sorted order
    let mut best: Option<usize> = None;
    for &i in &usable {
        if best.map_or(true, |b| out.results[i].longest_len > out.results[b].longest_len) {
            best = Some(i);
        }
    }
    let best = match best {
        Some(b) => b,
        None => {
            out.failure = Some(FailureReason::NoStage);
            return Ok(out);
        }
    };
    let br = &out.results[best];
    let ls = br.longest_start.unwrap() as i64;
    let seg = (ls * EPOCH_SEC, (ls + br.longest_len as i64) * EPOCH_SEC);
    out.chosen = Some(br.electrode.clone());
    out.raw_staged = raws[best].take();
    let predicted = br.preds_mutated.clone();
    let smooth = smooth_sleep_stages(&predicted);
    out.stage_segments = if stage == "W" { selection::wake_segments(&smooth, EPOCH_SEC) } else { vec![seg] };
    out.predicted_stages = Some(predicted);
    out.smooth_stages = Some(smooth);
    if stage != "W" && out.stage_segments.is_empty() {
        out.failure = Some(FailureReason::NoContinuous);
        return Ok(out);
    }
    // longest = max(segments, key=duration) (first on ties); cap at 1200 s
    let mut longest: Option<(i64, i64)> = None;
    for &s in &out.stage_segments {
        if longest.map_or(true, |l| s.1 - s.0 > l.1 - l.0) {
            longest = Some(s);
        }
    }
    match longest {
        Some((a, b)) => out.segment = Some((a, b.min(a + 1200))),
        None => out.failure = Some(FailureReason::ProcessingError("max() iterable argument is empty".into())),
    }
    Ok(out)
}
