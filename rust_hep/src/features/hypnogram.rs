//! Hypnogram tables from [`crate::yasa::StagingOutcome`] and a port of yasa 0.6.5
//! `sleep_statistics(hypno, sf_hyp=1/30)`.
//!
//! Epoch table: one row per 30 s epoch per candidate electrode that was staged successfully.
//! * `stage_pred`: `SleepStaging.predict()` labels;
//! * `stage_after_bridge`: the labels after `find_stage_epochs` relabelled bridged gaps
//!   (`CandidateResult::preds_mutated`, what the pipeline selects segments from);
//! * `stage_smoothed`: `smooth_sleep_stages` of the chosen electrode (null for the others);
//! * `proba_<stage>`: `predict_proba` columns (classes N1, N2, N3, R, W), `confidence` = max proba;
//! * `in_selected_segment`: the epoch lies inside the final selected segment `[start, end)` (chosen
//!   electrode only; false for the others).
//!
//! Sleep statistics follow yasa exactly: integer hypnogram W=0, N1=1, N2=2, N3=3, R=4; every count
//! divided by `60 * sf_hyp` (= 2.0 epochs per minute); percentages of TST; SE = TST/TIB, SME =
//! TST/SPT; SOL and latencies from the start of the recording (minutes), NaN when the stage never
//! occurs. yasa raises IndexError when there is no sleep epoch at all; all statistics are NaN then.

use crate::features::research_table::{Col, Table};
use crate::yasa::{Stage, StagingOutcome, EPOCH_SEC};
use anyhow::Result;
use std::path::Path;

pub const STAGE_ORDER: [Stage; 5] = [Stage::N1, Stage::N2, Stage::N3, Stage::R, Stage::W];

#[derive(Clone, Debug, Default)]
pub struct HypnogramEpochs {
    pub electrode: Vec<String>,
    pub epoch: Vec<i64>,
    pub onset_s: Vec<f64>,
    pub stage_pred: Vec<String>,
    pub stage_after_bridge: Vec<String>,
    pub stage_smoothed: Vec<Option<String>>,
    /// proba[k][row] for k in STAGE_ORDER
    pub proba: [Vec<f64>; 5],
    pub confidence: Vec<f64>,
    pub chosen: Vec<bool>,
    pub in_selected_segment: Vec<bool>,
}

/// Build the per-epoch hypnogram table of all successfully staged candidates.
pub fn hypnogram_epochs(out: &StagingOutcome) -> HypnogramEpochs {
    let mut h = HypnogramEpochs::default();
    for r in &out.results {
        let Some(pred) = &r.prediction else { continue };
        let chosen = out.chosen.as_deref() == Some(r.electrode.as_str());
        let col_of: Vec<Option<usize>> = STAGE_ORDER.iter().map(|s| pred.classes.iter().position(|c| c == s)).collect();
        for (e, st) in pred.preds.iter().enumerate() {
            h.electrode.push(r.electrode.clone());
            h.epoch.push(e as i64);
            let onset = (e as i64 * EPOCH_SEC) as f64;
            h.onset_s.push(onset);
            h.stage_pred.push(st.as_str().to_string());
            h.stage_after_bridge.push(r.preds_mutated.get(e).map(|s| s.as_str().to_string()).unwrap_or_default());
            let sm = if chosen { out.smooth_stages.as_ref().and_then(|s| s.get(e)).map(|s| s.as_str().to_string()) } else { None };
            h.stage_smoothed.push(sm);
            let row = &pred.proba[e];
            let mut conf = f64::NEG_INFINITY;
            for (k, c) in col_of.iter().enumerate() {
                let v = c.map_or(f64::NAN, |i| row[i]);
                h.proba[k].push(v);
            }
            for v in row {
                if *v > conf {
                    conf = *v;
                }
            }
            h.confidence.push(conf);
            h.chosen.push(chosen);
            let inseg = chosen
                && out.segment.is_some_and(|(a, b)| {
                    let on = e as i64 * EPOCH_SEC;
                    on >= a && on + EPOCH_SEC <= b
                });
            h.in_selected_segment.push(inseg);
        }
    }
    h
}

/// yasa integer coding (W=0, N1=1, N2=2, N3=3, R=4).
pub fn stage_to_int(s: Stage) -> i32 {
    match s {
        Stage::W => 0,
        Stage::N1 => 1,
        Stage::N2 => 2,
        Stage::N3 => 3,
        Stage::R => 4,
    }
}

pub const SLEEP_STAT_COLUMNS: &[&str] = &[
    "TIB", "SPT", "WASO", "TST", "N1", "N2", "N3", "REM", "NREM", "SOL", "Lat_N1", "Lat_N2", "Lat_N3", "Lat_REM", "%N1", "%N2",
    "%N3", "%REM", "%NREM", "SE", "SME",
];

/// `yasa.sleep_statistics(hypno, sf_hyp)` -> values in [`SLEEP_STAT_COLUMNS`] order.
pub fn sleep_statistics(hypno: &[i32], sf_hyp: f64) -> Vec<(String, f64)> {
    let nan = || SLEEP_STAT_COLUMNS.iter().map(|c| (c.to_string(), f64::NAN)).collect();
    let Some(first) = hypno.iter().position(|&v| v > 0) else { return nan() };
    let last = hypno.iter().rposition(|&v| v > 0).unwrap();
    let hs = &hypno[first..=last];
    let cnt = |a: &[i32], v: i32| a.iter().filter(|&&x| x == v).count() as f64;
    let lat = |v: i32| hypno.iter().position(|&x| x == v).map_or(f64::NAN, |i| i as f64);
    let (n1, n2, n3, rem) = (cnt(hypno, 1), cnt(hypno, 2), cnt(hypno, 3), cnt(hypno, 4));
    let raw = [
        hypno.len() as f64,
        hs.len() as f64,
        cnt(hs, 0),
        hs.iter().filter(|&&x| x > 0).count() as f64,
        n1,
        n2,
        n3,
        rem,
        n1 + n2 + n3,
        first as f64,
        lat(1),
        lat(2),
        lat(3),
        lat(4),
    ];
    let div = 60.0 * sf_hyp;
    let v: Vec<f64> = raw.iter().map(|x| x / div).collect();
    let (tib, spt, tst) = (v[0], v[1], v[3]);
    let mut out: Vec<(String, f64)> = SLEEP_STAT_COLUMNS[..14].iter().zip(&v).map(|(k, x)| (k.to_string(), *x)).collect();
    out.push(("%N1".into(), 100.0 * v[4] / tst));
    out.push(("%N2".into(), 100.0 * v[5] / tst));
    out.push(("%N3".into(), 100.0 * v[6] / tst));
    out.push(("%REM".into(), 100.0 * v[7] / tst));
    out.push(("%NREM".into(), 100.0 * v[8] / tst));
    out.push(("SE".into(), 100.0 * tst / tib));
    out.push(("SME".into(), 100.0 * tst / spt));
    out
}

/// One sleep-statistics row.
#[derive(Clone, Debug)]
pub struct SleepStatsRow {
    pub electrode: String,
    /// `pred` | `after_bridge` | `smoothed`
    pub hypnogram: String,
    pub chosen: bool,
    pub n_epochs: usize,
    pub stats: Vec<(String, f64)>,
}

/// Sleep statistics of every staged candidate (`pred`, `after_bridge`) and of the chosen
/// electrode's smoothed hypnogram.
pub fn sleep_stats_rows(out: &StagingOutcome) -> Vec<SleepStatsRow> {
    let sf = 1.0 / 30.0;
    let mut rows = vec![];
    for r in &out.results {
        let Some(pred) = &r.prediction else { continue };
        let chosen = out.chosen.as_deref() == Some(r.electrode.as_str());
        let mut kinds: Vec<(&str, Vec<i32>)> = vec![
            ("pred", pred.preds.iter().map(|s| stage_to_int(*s)).collect()),
            ("after_bridge", r.preds_mutated.iter().map(|s| stage_to_int(*s)).collect()),
        ];
        if chosen {
            if let Some(sm) = &out.smooth_stages {
                kinds.push(("smoothed", sm.iter().map(|s| stage_to_int(*s)).collect()));
            }
        }
        for (k, h) in kinds {
            rows.push(SleepStatsRow {
                electrode: r.electrode.clone(),
                hypnogram: k.into(),
                chosen,
                n_epochs: h.len(),
                stats: sleep_statistics(&h, sf),
            });
        }
    }
    rows
}

fn stat_unit(c: &str) -> &'static str {
    if c.starts_with('%') || c == "SE" || c == "SME" {
        "%"
    } else {
        "min"
    }
}

/// Column name used in Parquet for a yasa statistic (`%N1` -> `pct_N1`).
pub fn stat_col_name(c: &str) -> String {
    match c.strip_prefix('%') {
        Some(s) => format!("pct_{s}"),
        None => c.to_string(),
    }
}

pub fn epochs_table(project: &str, stage: &str, pid: &str, h: &HypnogramEpochs) -> Table {
    let n = h.epoch.len();
    let mut t = Table::new("Per-epoch YASA hypnogram per candidate electrode (30 s epochs)");
    t.push("project", "", Col::Str(vec![project.to_string(); n]));
    t.push("stage", "", Col::Str(vec![stage.to_string(); n]));
    t.push("patient_id", "", Col::Str(vec![pid.to_string(); n]));
    t.push("electrode", "", Col::Str(h.electrode.clone()));
    t.push("epoch", "index", Col::I64(h.epoch.clone()));
    t.push("onset_s", "s", Col::F64(h.onset_s.clone()));
    t.push("stage_pred", "", Col::Str(h.stage_pred.clone()));
    t.push("stage_after_bridge", "", Col::Str(h.stage_after_bridge.clone()));
    t.push("stage_smoothed", "", Col::StrN(h.stage_smoothed.clone()));
    for (k, s) in STAGE_ORDER.iter().enumerate() {
        t.push(&format!("proba_{}", s.as_str()), "probability", Col::F64(h.proba[k].clone()));
    }
    t.push("confidence", "probability", Col::F64(h.confidence.clone()));
    t.push("chosen", "", Col::Bool(h.chosen.clone()));
    t.push("in_selected_segment", "", Col::Bool(h.in_selected_segment.clone()));
    t
}

pub fn stats_table(project: &str, stage: &str, pid: &str, rows: &[SleepStatsRow]) -> Table {
    let n = rows.len();
    let mut t = Table::new("yasa.sleep_statistics(hypno, sf_hyp=1/30) per electrode and hypnogram variant");
    t.push("project", "", Col::Str(vec![project.to_string(); n]));
    t.push("stage", "", Col::Str(vec![stage.to_string(); n]));
    t.push("patient_id", "", Col::Str(vec![pid.to_string(); n]));
    t.push("electrode", "", Col::Str(rows.iter().map(|r| r.electrode.clone()).collect()));
    t.push("hypnogram", "", Col::Str(rows.iter().map(|r| r.hypnogram.clone()).collect()));
    t.push("chosen", "", Col::Bool(rows.iter().map(|r| r.chosen).collect()));
    t.push("n_epochs", "count", Col::I64(rows.iter().map(|r| r.n_epochs as i64).collect()));
    for (i, c) in SLEEP_STAT_COLUMNS.iter().enumerate() {
        t.push(&stat_col_name(c), stat_unit(c), Col::F64N(rows.iter().map(|r| r.stats[i].1).collect()));
    }
    t
}

pub fn write_hypnogram(path: &Path, project: &str, stage: &str, pid: &str, out: &StagingOutcome) -> Result<()> {
    epochs_table(project, stage, pid, &hypnogram_epochs(out)).write(path, &[])
}

pub fn write_sleep_stats(path: &Path, project: &str, stage: &str, pid: &str, out: &StagingOutcome) -> Result<()> {
    stats_table(project, stage, pid, &sleep_stats_rows(out)).write(path, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_statistics_matches_yasa() {
        // yasa.sleep_statistics(np.array([0,0,1,2,2,0,4,3,0]), sf_hyp=1/30)
        let s = sleep_statistics(&[0, 0, 1, 2, 2, 0, 4, 3, 0], 1.0 / 30.0);
        let want = [
            4.5, 3.0, 0.5, 2.5, 0.5, 1.0, 0.5, 0.5, 2.0, 1.0, 1.0, 1.5, 3.5, 3.0, 20.0, 40.0, 20.0, 20.0, 80.0, 55.55555555555556,
            83.33333333333333,
        ];
        for ((k, v), w) in s.iter().zip(want) {
            assert_eq!(*v, w, "{k}");
        }
        assert!(sleep_statistics(&[0, 0, 0], 1.0 / 30.0).iter().all(|(_, v)| v.is_nan()));
    }
}
