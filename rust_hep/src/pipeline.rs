//! Port of `HEP_parquet_generation.process_patients_n1_stage_hep` followed by the HEP extraction
//! of `6_hep_group_comparison._process_patient_worker`, writing Parquet instead of pickles.
//!
//! Output layout (`--out DIR`):
//!   segments/<project>/<stage>/<pid>_<stage>_<dur>_<step>.parquet   cleaned stage segment
//!   hep/<project>/<stage>/<pid>.parquet                              HEP waveforms (long format)
//!   results/<project>_<stage>/run_status.json                        RunStatusTracker
//!   results/<project>_<stage>/summary.{parquet,json}                 one row per patient
//!   results/<project>_<stage>/hep_all.parquet                        all patients' HEP
//!   logs/hep_parquet_generation.log, logs/run_<project>_stage_<stage>_<ts>.log
//!   dashboard.html

use crate::discovery::{self, extract_patient_id, parse_segment_name};
use crate::logging::Logger;
use crate::output::{self, HepTable, SummaryRow};
use crate::raw::Raw;
use crate::stages::{self, HepOut};
use crate::tracker::{now_iso, RunStatusTracker};
use crate::{channels, edf, raw};
use anyhow::{anyhow, Result};
use rayon::prelude::*;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct RunConfig {
    pub edf_roots: Vec<PathBuf>,
    pub out: PathBuf,
    pub stage: String,
    pub step_sec: i64,
    pub n1_duration_min: u32,
    pub rerun_failed: bool,
    pub reverse: bool,
    pub patient_ids: Option<Vec<String>>,
    pub excluded_csv: Option<PathBuf>,
    pub jobs: usize,
    pub rename_upper: bool,
    pub skip_hep: bool,
    /// Write the research feature tables (features/<family>/...) and research_table.
    pub features: bool,
    /// Also run the ICA HEP variant (hep_ica/, features/ica/).
    pub ica: bool,
    pub quiet: bool,
    pub dashboard: bool,
}

/// Python repr of a flat {str: int} dict.
pub fn py_dict(m: &serde_json::Map<String, serde_json::Value>) -> String {
    format!("{{{}}}", m.iter().map(|(k, v)| format!("'{k}': {v}")).collect::<Vec<_>>().join(", "))
}

/// Python-repr of a list of strings: ['a', 'b']
pub fn py_list(v: &[String]) -> String {
    format!("[{}]", v.iter().map(|s| format!("'{s}'")).collect::<Vec<_>>().join(", "))
}

/// `pd.Series(x).value_counts().to_dict()` repr: counts descending, ties by first appearance.
pub fn value_counts_repr(x: &[String]) -> String {
    let mut order: Vec<(String, usize)> = vec![];
    for s in x {
        match order.iter_mut().find(|(k, _)| k == s) {
            Some(e) => e.1 += 1,
            None => order.push((s.clone(), 1)),
        }
    }
    order.sort_by(|a, b| b.1.cmp(&a.1));
    format!("{{{}}}", order.iter().map(|(k, v)| format!("'{k}': {v}")).collect::<Vec<_>>().join(", "))
}

/// EDF read + `detect_line_frequency` + notch + band-pass + resample(256) + rename_channels.
pub fn load_and_preprocess(path: &Path) -> Result<Raw> {
    let mut raw = edf::read_edf(path)?;
    let lf = channels::detect_line_frequency(&raw);
    let freqs = raw::arange(lf, raw.sfreq / 2.0, lf);
    raw.notch_filter(&freqs, None)?;
    let h = raw.sfreq / 2.0 - 0.1;
    raw.filter(Some(0.5), Some(h), None)?;
    raw.resample(256.0);
    channels::rename_channels(&mut raw)?;
    Ok(raw)
}

#[derive(Default, Clone, serde::Serialize)]
struct FileStats {
    no_ecg: i64,
    no_eeg: i64,
    no_stage: i64,
    no_continuous: i64,
    too_short: i64,
    processing_error: i64,
    successful: i64,
}

struct Segment {
    raw: Option<Raw>,
    path: Option<PathBuf>,
    source: String,
    electrode: String,
    start: f64,
    end: f64,
    /// YASA outcome (fresh runs only; None when the segment was loaded from disk)
    staging: Option<crate::yasa::StagingOutcome>,
    /// clean_mne_raw report (fresh runs only)
    clean_report: Option<crate::clean::CleanReport>,
}

struct Ctx<'a> {
    cfg: &'a RunConfig,
    log: &'a Logger,
    project: String,
    seg_dir: PathBuf,
    hep_dir: PathBuf,
    hep_ica_dir: PathBuf,
    res_dir: PathBuf,
    tracker: Mutex<RunStatusTracker>,
    summary: Mutex<BTreeMap<String, SummaryRow>>,
    feat: crate::research::FeatureDirs,
    research: Mutex<crate::research::ResearchRows>,
}

impl Ctx<'_> {
    fn ls(&self, msg: &str, pid: Option<&str>, file: Option<&Path>, level: &str) {
        self.log.stage(&self.cfg.stage, msg, pid, file, level);
    }

    fn flush_summary(&self) {
        let rows: Vec<SummaryRow> = self.summary.lock().unwrap().values().cloned().collect();
        let _ = std::fs::write(self.res_dir.join("summary.json"), serde_json::to_string_pretty(&rows).unwrap());
        if let Err(e) = output::write_summary(&self.res_dir.join("summary.parquet"), &rows) {
            self.log.error(&format!("Failed to write summary parquet: {e}"));
        }
        if self.cfg.features {
            let rr = self.research.lock().unwrap();
            if let Err(e) = crate::research::write_research_table(&self.res_dir, &rows, &rr) {
                self.log.error(&format!("Failed to write research table: {e}"));
            }
        }
        if self.cfg.dashboard {
            if let Err(e) = crate::dashboard::write(&self.cfg.out, Some(60)) {
                self.log.error(&format!("Failed to write dashboard: {e}"));
            }
        }
    }
}

fn rel(base: &Path, p: &Path) -> String {
    p.strip_prefix(base).unwrap_or(p).to_string_lossy().to_string()
}

/// Remove duplicate segment files of one patient+stage, keeping the longest (clean_duplicate_pickles).
pub fn clean_duplicate_segments(base: &Path, log: &Logger) {
    let mut files = vec![];
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out)
                } else if p.extension().map(|x| x == "parquet").unwrap_or(false) {
                    out.push(p)
                }
            }
        }
    }
    walk(base, &mut files);
    let ses = regex::Regex::new(r"(?i)_SES-[^_]+").unwrap();
    let mut groups: BTreeMap<(String, String, PathBuf), Vec<(i64, PathBuf)>> = BTreeMap::new();
    for f in files {
        let Some((pid, stage, dur, _)) = parse_segment_name(&f.file_name().unwrap().to_string_lossy()) else { continue };
        let key = if ses.is_match(&pid) { pid.to_uppercase() } else { extract_patient_id(&pid) };
        groups.entry((key, stage, f.parent().unwrap().to_path_buf())).or_default().push((dur, f));
    }
    for ((pid, stage, _), mut items) in groups {
        if items.len() > 1 {
            items.sort_by(|a, b| b.0.cmp(&a.0));
            log.info(&format!("Cleaning duplicates for patient {pid} in stage {stage}:"));
            log.info(&format!("  Keeping: {} (duration={})", items[0].1.display(), items[0].0));
            for (d, f) in &items[1..] {
                log.info(&format!("  Removing: {} (duration={d})", f.display()));
                if let Err(e) = std::fs::remove_file(f) {
                    log.error(&format!("  Failed to remove {}: {e}", f.display()));
                }
            }
        }
    }
}

pub fn run(cfg: &RunConfig) -> Result<()> {
    let first_root = cfg.edf_roots.first().ok_or_else(|| anyhow!("no EDF input given"))?;
    let project = discovery::project_name(first_root);
    let ts = chrono::Local::now().format("%Y%m%d_%H%M%S");
    let log = Logger::new(&cfg.out.join("logs"), &format!("run_{project}_stage_{}_{ts}.log", cfg.stage), cfg.quiet)?;
    log.info("--- STARTED NEW RUN ---");
    log.info(&format!("Arguments: {cfg:?}"));

    clean_duplicate_segments(&cfg.out.join("segments"), &log);
    if cfg.rename_upper {
        for r in &cfg.edf_roots {
            discovery::rename_edfs_to_upper(r);
        }
    }

    let res_dir = cfg.out.join("results").join(format!("{project}_{}", cfg.stage));
    std::fs::create_dir_all(&res_dir)?;
    let ctx = Ctx {
        cfg,
        log: &log,
        seg_dir: cfg.out.join("segments").join(&project).join(&cfg.stage),
        hep_dir: cfg.out.join("hep").join(&project).join(&cfg.stage),
        hep_ica_dir: cfg.out.join("hep_ica").join(&project).join(&cfg.stage),
        tracker: Mutex::new(RunStatusTracker::load(&res_dir.join("run_status.json"))),
        summary: Mutex::new(
            std::fs::read_to_string(res_dir.join("summary.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<Vec<SummaryRow>>(&s).ok())
                .unwrap_or_default()
                .into_iter()
                .map(|r| (r.patient_id.clone(), r))
                .collect(),
        ),
        feat: crate::research::FeatureDirs::new(&cfg.out, &project, &cfg.stage),
        research: Mutex::new(crate::research::load_rows(&res_dir.join("research_rows.json"))),
        res_dir: res_dir.clone(),
        project: project.clone(),
    };

    ctx.ls(
        &format!(
            "Starting patient-stage HEP processing. edf_root={}, step_sec={}, n1_duration_min={}, temps_dir={}",
            cfg.edf_roots.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(","),
            cfg.step_sec,
            cfg.n1_duration_min,
            res_dir.display()
        ),
        None,
        None,
        "INFO",
    );

    {
        let mut tr = ctx.tracker.lock().unwrap();
        let summ = tr.summary();
        if !summ.is_empty() {
            ctx.ls(&format!("Run status from previous runs: {}", py_dict(&summ)), None, None, "INFO");
            let failed = tr.failed();
            if !failed.is_empty() {
                ctx.ls(&format!("Previously failed patients ({}): {}", failed.len(), py_list(&failed)), None, None, "INFO");
            }
        }
        // sync from existing segment files
        let mut pids = vec![];
        if let Ok(rd) = std::fs::read_dir(&ctx.seg_dir) {
            for e in rd.flatten() {
                if let Some((pid, st, _, _)) = parse_segment_name(&e.file_name().to_string_lossy()) {
                    if st == cfg.stage {
                        pids.push(pid);
                    }
                }
            }
        }
        let synced = tr.sync_from_segments(&pids);
        if synced > 0 {
            ctx.ls(&format!("Synced {synced} patients from existing segments in {}.", ctx.seg_dir.display()), None, None, "INFO");
            ctx.ls(&format!("Updated run status: {}", py_dict(&tr.summary())), None, None, "INFO");
        }
        let removed = tr.cleanup_transient_failures();
        if removed > 0 {
            ctx.ls(&format!("Cleared {removed} stale transient-failure entries from tracker (will be retried)."), None, None, "INFO");
        }
    }

    ctx.ls("Stage 1/6: scanning EDF files and grouping by patient.", None, None, "INFO");
    let mut groups = discovery::group_edf_files(&cfg.edf_roots, true);
    let excl_path = cfg.excluded_csv.clone().unwrap_or_else(|| cfg.out.join("segments").join("excluded_patients.csv"));
    let excluded = discovery::read_excluded(&excl_path);
    if !excluded.is_empty() {
        let before = groups.len();
        groups.retain(|k, _| !excluded.contains(k));
        let n = before - groups.len();
        if n > 0 {
            ctx.ls(&format!("Excluded {n} patients from excluded_patients.csv (out of {before} found)."), None, None, "INFO");
        }
    }
    if let Some(ids) = &cfg.patient_ids {
        let before = groups.len();
        groups.retain(|k, _| ids.contains(k));
        let uniq: std::collections::HashSet<&String> = ids.iter().collect();
        ctx.ls(
            &format!(
                "Restricted to --patient-ids-file list: {} of {before} found patients matched ({} requested).",
                groups.len(),
                uniq.len()
            ),
            None,
            None,
            "INFO",
        );
    }
    if groups.is_empty() {
        println!("No EDF files found under {}.", first_root.display());
        return Ok(());
    }
    std::fs::write(
        res_dir.join("run_meta.json"),
        serde_json::to_string_pretty(&json!({
            "project": project, "stage": cfg.stage, "total_patients": groups.len(),
            "edf_roots": cfg.edf_roots, "step_sec": cfg.step_sec, "n1_duration_min": cfg.n1_duration_min,
            "started": now_iso(),
        }))?,
    )?;
    ctx.ls("Stage 2/6: checking which patients were already processed.", None, None, "INFO");

    let mut patients: Vec<(String, Vec<PathBuf>)> = groups.into_iter().collect(); // BTreeMap = sorted
    if cfg.reverse {
        patients.reverse();
    }

    let work = |(pid, files): &(String, Vec<PathBuf>)| {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| process_patient(&ctx, pid, files)));
        if let Err(e) = r {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            ctx.ls(&format!("CRASHED (panic): {msg}"), Some(pid), None, "ERROR");
        }
        ctx.flush_summary();
    };
    if cfg.jobs > 1 {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(cfg.jobs).build()?;
        pool.install(|| patients.par_iter().with_max_len(1).for_each(work));
    } else {
        patients.iter().for_each(work);
    }

    // Combined HEP table across patients
    let rows: Vec<SummaryRow> = ctx.summary.lock().unwrap().values().cloned().collect();
    let mut all = HepTable::default();
    for r in rows.iter().filter(|r| !r.hep_file.is_empty()) {
        if let Ok(t) = read_hep_table(&cfg.out.join(&r.hep_file)) {
            all.extend(t);
        }
    }
    if !all.is_empty() {
        all.write(&res_dir.join("hep_all.parquet"))?;
    }
    ctx.flush_summary();
    let tr = ctx.tracker.lock().unwrap();
    ctx.ls(&format!("Run finished. Run status: {}", py_dict(&tr.summary())), None, None, "INFO");
    Ok(())
}

fn read_hep_table(p: &Path) -> Result<HepTable> {
    use arrow::array::{BooleanArray, Float64Array, Int64Array, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let mut t = HepTable::default();
    for b in ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(p)?)?.build()? {
        let b = b?;
        let s = |n: &str| b.column_by_name(n).unwrap().as_any().downcast_ref::<StringArray>().unwrap().clone();
        let (pr, st, pi, ch, kd) = (s("project"), s("stage"), s("patient_id"), s("channel"), s("kind"));
        let fl = b.column_by_name("flipped").unwrap().as_any().downcast_ref::<BooleanArray>().unwrap().clone();
        let sa = b.column_by_name("sample").unwrap().as_any().downcast_ref::<Int64Array>().unwrap().clone();
        let tm = b.column_by_name("time_s").unwrap().as_any().downcast_ref::<Float64Array>().unwrap().clone();
        let am = b.column_by_name("amplitude_v").unwrap().as_any().downcast_ref::<Float64Array>().unwrap().clone();
        use arrow::array::Array;
        for i in 0..b.num_rows() {
            t.project.push(pr.value(i).into());
            t.stage.push(st.value(i).into());
            t.patient_id.push(pi.value(i).into());
            t.channel.push(ch.value(i).into());
            t.kind.push(kd.value(i).into());
            t.flipped.push(fl.value(i));
            t.sample.push(sa.value(i));
            t.time_s.push(tm.value(i));
            t.amplitude_v.push(if am.is_null(i) { f64::NAN } else { am.value(i) });
        }
    }
    Ok(t)
}

enum FileOutcome {
    Segment(Segment),
    NoEcg,
    NoEeg,
    NoStage,
    NoContinuous,
}

fn process_file(ctx: &Ctx, pid: &str, file: &Path) -> Result<FileOutcome> {
    let cfg = ctx.cfg;
    let stage = cfg.stage.as_str();
    let fp = Some(file);
    ctx.ls("Stage 4/6: reading EDF and preparing channels for staging.", Some(pid), fp, "INFO");
    let tp = Instant::now();
    let raw = load_and_preprocess(file)?;
    ctx.log.debug(&format!("[{stage}] [patient={pid}] timing: read+preprocess {:.2}s", tp.elapsed().as_secs_f64()));

    if !raw.ch_names.iter().any(|c| {
        let l = c.to_lowercase();
        l.contains("ecg") || l.contains("ekg")
    }) {
        ctx.ls("No ECG channel found. Skipping file.", Some(pid), fp, "WARNING");
        return Ok(FileOutcome::NoEcg);
    }
    let eeg_set = &channels::CONFIG.eeg_channels;
    let n_eeg = raw.ch_names.iter().filter(|c| eeg_set.contains(c)).count();
    if n_eeg == 0 {
        ctx.ls("No suitable EEG channels found. Skipping file.", Some(pid), fp, "WARNING");
        return Ok(FileOutcome::NoEeg);
    }
    ctx.ls(&format!("Detected ECG plus {n_eeg} candidate EEG channel(s) for YASA staging."), Some(pid), fp, "INFO");
    ctx.ls("Stage 5/6: running YASA sleep staging and searching for a valid segment.", Some(pid), fp, "INFO");

    let tp = Instant::now();
    let mut st = stages::stage(raw, stage, cfg.n1_duration_min)?;
    let staging_outcome = std::mem::replace(&mut st.outcome, empty_outcome());
    ctx.log.debug(&format!("[{stage}] [patient={pid}] timing: yasa staging {:.2}s", tp.elapsed().as_secs_f64()));
    ctx.log.debug(&format!("[{stage}] EOG channel: {}", st.eog_name.clone().unwrap_or("None".into())));
    ctx.log.debug(&format!("[{stage}] EMG channel: {}", st.emg_name.clone().unwrap_or("None".into())));
    for c in &st.candidates {
        ctx.ls(&format!("Trying EEG electrode '{c}' for staging."), Some(pid), fp, "INFO");
    }
    let min_stage_epochs = (cfg.n1_duration_min as i64 * 60) / 30;
    let minimum_usable_streak = crate_min_usable_streak();
    let mut tried: Vec<String> = vec![];
    for r in st.results.iter().filter(|r| r.error.is_some()) {
        ctx.ls(&format!("YASA failed with electrode '{}': {}", r.electrode, r.error.as_ref().unwrap()), Some(pid), fp, "WARNING");
        tried.push(r.electrode.clone());
    }
    // sorted by (lon_len, -priority) descending
    let mut ok: Vec<&stages::Candidate> = st.results.iter().filter(|r| r.error.is_none()).collect();
    let prio = |e: &str| st.candidates.iter().position(|c| c == e).unwrap_or(usize::MAX);
    ok.sort_by(|a, b| b.lon_len.cmp(&a.lon_len).then(prio(&a.electrode).cmp(&prio(&b.electrode))));
    for r in ok {
        if r.n_stage_epochs == 0 {
            ctx.ls(&format!("No {stage} epochs found with electrode '{}'.", r.electrode), Some(pid), fp, "WARNING");
            tried.push(r.electrode.clone());
            continue;
        }
        ctx.ls(
            &format!(
                "Electrode '{}' produced longest streak of {} epochs ({:.1} min).",
                r.electrode,
                r.lon_len,
                r.lon_len as f64 * 30.0 / 60.0
            ),
            Some(pid),
            fp,
            "INFO",
        );
        if r.lon_len < minimum_usable_streak {
            tried.push(r.electrode.clone());
        }
    }
    let Some(sel) = st.selected else {
        ctx.ls(
            &format!("All electrodes exhausted — YASA found no usable {stage} streak. Tried: {}. Skipping file.", py_list(&tried)),
            Some(pid),
            fp,
            "WARNING",
        );
        return Ok(FileOutcome::NoStage);
    };
    ctx.ls(
        &format!(
            "Selected best electrode '{}' with longest usable streak of {} epochs ({:.1} min). Requested minimum was {} epochs; usable threshold was > {}.",
            sel.electrode,
            sel.lon_len,
            sel.lon_len as f64 * 30.0 / 60.0,
            min_stage_epochs,
            minimum_usable_streak
        ),
        Some(pid),
        fp,
        "INFO",
    );
    ctx.ls(
        &format!("Accepted final staging electrode '{}'. Stage counts: {}", sel.electrode, value_counts_repr(&sel.preds)),
        Some(pid),
        fp,
        "INFO",
    );
    if stage != "W" && sel.segments.is_empty() {
        ctx.ls(&format!("No continuous {stage} epochs found after electrode retry. Skipping file."), Some(pid), fp, "WARNING");
        return Ok(FileOutcome::NoContinuous);
    }
    // longest segment, capped at 1200 s (Python: max() on an empty W list raises -> crash)
    let longest = sel
        .segments
        .iter()
        .copied()
        .reduce(|a, b| if (b.1 - b.0) > (a.1 - a.0) { b } else { a })
        .ok_or_else(|| anyhow!("max() arg is an empty sequence"))?;
    let (start, end) = (longest.0, longest.1.min(longest.0 + 1200.0));

    let res: Result<Segment> = (|| {
        let seg = sel.raw_staged.crop(start, end)?;
        drop(sel.raw_staged);
        let original = seg.last_time();
        ctx.ls(
            &format!("Stage 6/6: cleaning selected segment {start:.1}s-{end:.1}s (duration {:.1} min).", original / 60.0),
            Some(pid),
            fp,
            "INFO",
        );
        let tp = Instant::now();
        let (cleaned, clean_report) = stages::clean_with_report(seg, &file.to_string_lossy());
        let cleaned = cleaned?;
        ctx.log.debug(&format!("[{stage}] [patient={pid}] timing: clean_mne_raw {:.2}s", tp.elapsed().as_secs_f64()));
        match &cleaned {
            Some(c) => {
                let cd = c.last_time();
                let snipped = original - cd;
                let pct = if original > 0.0 { snipped / original * 100.0 } else { 0.0 };
                ctx.ls(
                    &format!("Cleaned segment successfully. Snipped {snipped:.1}s ({pct:.1}%). Remaining {:.1} min.", cd / 60.0),
                    Some(pid),
                    fp,
                    "INFO",
                );
            }
            None => ctx.ls("clean_mne_raw returned None for the selected segment.", Some(pid), fp, "ERROR"),
        }
        let duration = (end - start) as i64;
        let path = ctx.seg_dir.join(format!("{pid}_{stage}_{duration}_{}.parquet", cfg.step_sec));
        let mut written = None;
        if let Some(c) = &cleaned {
            let meta = vec![
                ("cobrad.patient_id".to_string(), pid.to_string()),
                ("cobrad.stage".to_string(), stage.to_string()),
                ("cobrad.source_file".to_string(), file.to_string_lossy().to_string()),
                ("cobrad.staging_electrode".to_string(), sel.electrode.clone()),
                ("cobrad.segment_start_s".to_string(), format!("{start:?}")),
                ("cobrad.segment_end_s".to_string(), format!("{end:?}")),
            ];
            output::write_segment(&path, c, &meta)?;
            ctx.ls(&format!("Saved cleaned MNE raw to {}", path.display()), Some(pid), fp, "INFO");
            written = Some(path);
        }
        ctx.ls(
            &format!("Added cleaned {stage} segment: {start:.1}s - {end:.1}s ({:.1}s duration).", end - start),
            Some(pid),
            fp,
            "INFO",
        );
        Ok(Segment {
            raw: cleaned,
            path: written,
            source: file.to_string_lossy().to_string(),
            electrode: sel.electrode.clone(),
            start,
            end,
            staging: Some(staging_outcome),
            clean_report: Some(clean_report),
        })
    })();
    match res {
        Ok(s) => Ok(FileOutcome::Segment(s)),
        Err(e) => {
            ctx.ls(&format!("Error processing segment {start:.1}s-{end:.1}s: {e}"), Some(pid), fp, "ERROR");
            Err(anyhow!("__segment_error__"))
        }
    }
}

fn empty_outcome() -> crate::yasa::StagingOutcome {
    crate::yasa::StagingOutcome {
        eog_name: None,
        emg_name: None,
        candidates: vec![],
        results: vec![],
        minimum_usable_streak: 0,
        min_stage_epochs: 0,
        tried_electrodes: vec![],
        chosen: None,
        raw_staged: None,
        predicted_stages: None,
        smooth_stages: None,
        stage_segments: vec![],
        segment: None,
        failure: None,
    }
}

fn crate_min_usable_streak() -> usize {
    let v: i64 = std::env::var("HEP_MINIMUM_USABLE_STREAK_EPOCHS").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(15);
    v.max(10) as usize
}

fn process_patient(ctx: &Ctx, pid: &str, files: &[PathBuf]) {
    let cfg = ctx.cfg;
    let stage = cfg.stage.as_str();
    let t0 = Instant::now();
    ctx.ls(&format!("Stage 3/6: starting patient processing with {} EDF file(s).", files.len()), Some(pid), None, "INFO");

    let existing: Vec<PathBuf> = std::fs::read_dir(&ctx.seg_dir)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| {
                    let n = p.file_name().unwrap().to_string_lossy();
                    n.starts_with(&format!("{pid}_{stage}_")) && n.ends_with(".parquet")
                })
                .collect()
        })
        .unwrap_or_default();

    {
        let tr = ctx.tracker.lock().unwrap();
        if tr.is_done(pid, cfg.rerun_failed) {
            let success = tr.status(pid).as_deref() == Some("success");
            let reason = tr.reason(pid);
            drop(tr);
            let hep_missing = !ctx.hep_dir.join(format!("{pid}.parquet")).exists();
            if success && hep_missing && !existing.is_empty() && !cfg.skip_hep {
                ctx.ls("Patient already succeeded (run tracker); HEP output missing -> computing HEP from saved segment.", Some(pid), None, "WARNING");
            } else {
                if success {
                    ctx.ls("Patient already succeeded (run tracker). Skipping.", Some(pid), None, "WARNING");
                } else {
                    ctx.ls(
                        &format!(
                            "Patient has no qualifying {stage} stage (reason: {}). Skipping permanently. Pass --rerun-failed to force retry.",
                            if reason.is_empty() { "unknown".to_string() } else { reason }
                        ),
                        Some(pid),
                        None,
                        "WARNING",
                    );
                }
                return;
            }
        }
    }

    let mut stats = FileStats::default();
    let mut segments: Vec<Segment> = vec![];
    let mut last_error: Option<String> = None;
    if !existing.is_empty() {
        ctx.ls(
            &format!(
                "Stage 4/6: found {} existing cleaned segment file(s) in {}. Loading segments directly and skipping EDF extraction.",
                existing.len(),
                ctx.seg_dir.display()
            ),
            Some(pid),
            None,
            "INFO",
        );
        for p in &existing {
            match output::read_segment(p) {
                Ok((r, kv)) => {
                    let g = |k: &str| kv.get(k).cloned().unwrap_or_default();
                    segments.push(Segment {
                        raw: Some(r),
                        path: Some(p.clone()),
                        source: g("cobrad.source_file"),
                        electrode: g("cobrad.staging_electrode"),
                        start: g("cobrad.segment_start_s").parse().unwrap_or(f64::NAN),
                        end: g("cobrad.segment_end_s").parse().unwrap_or(f64::NAN),
                        staging: None,
                        clean_report: None,
                    });
                    stats.successful += 1;
                    ctx.ls("Loaded cleaned stage segment from parquet.", Some(pid), Some(p), "INFO");
                }
                Err(e) => {
                    ctx.ls(&format!("Error loading segment: {e}"), Some(pid), Some(p), "ERROR");
                    stats.processing_error += 1;
                }
            }
        }
    } else {
        for f in files {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| process_file(ctx, pid, f)))
                .unwrap_or_else(|e| {
                    let m = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                    Err(anyhow!("panic: {m}"))
                });
            match r {
                Ok(FileOutcome::Segment(s)) => {
                    stats.successful += 1;
                    segments.push(s);
                }
                Ok(FileOutcome::NoEcg) => stats.no_ecg += 1,
                Ok(FileOutcome::NoEeg) => stats.no_eeg += 1,
                Ok(FileOutcome::NoStage) => stats.no_stage += 1,
                Ok(FileOutcome::NoContinuous) => stats.no_continuous += 1,
                Err(e) => {
                    stats.processing_error += 1;
                    if e.to_string() != "__segment_error__" {
                        ctx.ls(&format!("CRASHED while processing file: {e}"), Some(pid), Some(f), "ERROR");
                        ctx.log.error(&format!("[{stage}] Patient {pid}: CRASHED during processing {}. Error: {e:?}", f.display()));
                    }
                    last_error = Some(e.to_string());
                }
            }
        }
    }
    let t_clean = t0.elapsed().as_secs_f64();
    ctx.ls(
        &format!(
            "Patient summary: successful_segments={}, errors={}, no_ecg={}, no_eeg={}, no_stage={}, no_continuous={}, too_short={}.",
            stats.successful, stats.processing_error, stats.no_ecg, stats.no_eeg, stats.no_stage, stats.no_continuous, stats.too_short
        ),
        Some(pid),
        None,
        "INFO",
    );
    let fs = serde_json::to_value(&stats).unwrap();
    let mut row = SummaryRow {
        project: ctx.project.clone(),
        stage: stage.to_string(),
        patient_id: pid.to_string(),
        segment_start_s: f64::NAN,
        segment_end_s: f64::NAN,
        segment_duration_s: f64::NAN,
        cleaned_duration_s: f64::NAN,
        sfreq: f64::NAN,
        rpeaks_removed_pct: f64::NAN,
        seconds_staging_cleaning: t_clean,
        seconds_hep: f64::NAN,
        source_file: files.iter().map(|f| f.display().to_string()).collect::<Vec<_>>().join(";"),
        timestamp: now_iso(),
        ..Default::default()
    };
    if stats.successful > 0 {
        if existing.is_empty() || ctx.tracker.lock().unwrap().status(pid).as_deref() != Some("success") {
            ctx.tracker.lock().unwrap().mark_success(pid, fs);
        }
        row.status = "success".into();
    } else {
        let reason = if stats.processing_error > 0 {
            "processing_error"
        } else if stats.no_ecg > 0 {
            "no_ecg"
        } else if stats.no_eeg > 0 {
            "no_eeg"
        } else if stats.no_continuous > 0 || stats.too_short > 0 {
            "no_valid_segments"
        } else {
            "no_segments"
        };
        ctx.tracker.lock().unwrap().mark_failed(pid, reason, fs, None);
        row.status = if reason == "processing_error" { "failed".into() } else { "skipped".into() };
        row.reason = reason.into();
        row.detail = last_error.unwrap_or_default();
    }

    let mut feats = crate::research::Scalars::new();
    if cfg.features {
        let raws: Vec<Raw> = segments.iter().filter_map(|s| s.raw.clone()).collect();
        if !raws.is_empty() {
            let tb = Instant::now();
            ctx.ls("Brain-heart coupling: computing windowed EEG network metrics and HRV (SD1/SD2).", Some(pid), None, "INFO");
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::research::write_brain_heart_features(&ctx.feat, pid, &raws, cfg.step_sec as f64)
            }))
            .unwrap_or_else(|_| Err(anyhow!("panic in brain-heart coupling")));
            match r {
                Ok(v) => feats.extend(v),
                Err(e) => ctx.ls(&format!("Brain-heart coupling: error: {e}"), Some(pid), None, "WARNING"),
            }
            ctx.log.debug(&format!("[{stage}] [patient={pid}] timing: brain-heart coupling {:.2}s", tb.elapsed().as_secs_f64()));
        }
    }
    // HEP stage on the (single) longest cleaned segment.
    if let Some(seg) = segments.into_iter().max_by(|a, b| (a.end - a.start).total_cmp(&(b.end - b.start))) {
        row.staging_electrode = seg.electrode.clone();
        if !seg.source.is_empty() {
            row.source_file = seg.source.clone();
        }
        row.segment_start_s = seg.start;
        row.segment_end_s = seg.end;
        row.segment_duration_s = seg.end - seg.start;
        row.segment_file = seg.path.as_ref().map(|p| rel(&cfg.out, p)).unwrap_or_default();
        let feat_err = |fam: &str, e: anyhow::Error| ctx.ls(&format!("Features: failed to write {fam}: {e}"), Some(pid), None, "ERROR");
        if cfg.features {
            if let Some(st) = &seg.staging {
                match crate::research::write_staging_features(&ctx.feat, pid, st) {
                    Ok(v) => feats.extend(v),
                    Err(e) => feat_err("hypnogram/sleep_stats", e),
                }
            }
        }
        match seg.raw {
            None => {
                row.detail = "clean_mne_raw returned None".into();
            }
            Some(r) => {
                row.cleaned_duration_s = r.last_time();
                row.n_channels = r.data.len() as i64;
                row.sfreq = r.sfreq;
                if cfg.features {
                    let tf = Instant::now();
                    if let Some(rep) = &seg.clean_report {
                        match crate::research::write_qc_features(&ctx.feat, pid, rep, r.sfreq, seg.end - seg.start, r.last_time()) {
                            Ok(v) => feats.extend(v),
                            Err(e) => feat_err("qc", e),
                        }
                    }
                    match crate::research::write_bandpower_features(&ctx.feat, pid, &r, seg.start) {
                        Ok(v) => feats.extend(v),
                        Err(e) => feat_err("bandpower", e),
                    }
                    ctx.log.debug(&format!("[{stage}] [patient={pid}] timing: segment features {:.2}s", tf.elapsed().as_secs_f64()));
                }
                if !cfg.skip_hep {
                    let th = Instant::now();
                    ctx.ls("HEP: computing heartbeat-evoked potentials.", Some(pid), None, "INFO");
                    if cfg.ica {
                        let ti = Instant::now();
                        ctx.ls("HEP (ICA): removing ECG components with ICA and computing heartbeat-evoked potentials.", Some(pid), None, "INFO");
                        let rc = r.clone();
                        let hr = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| stages::hep_ica(rc, pid)))
                            .unwrap_or_else(|_| Err(anyhow!("panic in ICA HEP computation")));
                        match hr {
                            Ok((h, rep)) => {
                                if let Some(rep) = &rep {
                                    for m in &rep.messages {
                                        ctx.ls(&format!("HEP (ICA): {m}"), Some(pid), None, "INFO");
                                    }
                                    if cfg.features {
                                        match crate::research::write_ica_features(&ctx.feat, pid, rep) {
                                            Ok(v) => feats.extend(v),
                                            Err(e) => feat_err("ica", e),
                                        }
                                    }
                                }
                                match h {
                                    Some(h) => {
                                        let p = ctx.hep_ica_dir.join(format!("{pid}.parquet"));
                                        match write_hep(&p, &ctx.project, stage, pid, &h) {
                                            Ok(()) => ctx.ls(&format!("HEP (ICA): saved {} channel averages to {}", h.ch_names.len(), p.display()), Some(pid), None, "INFO"),
                                            Err(e) => ctx.ls(&format!("HEP (ICA): failed to write parquet: {e}"), Some(pid), None, "ERROR"),
                                        }
                                    }
                                    None => ctx.ls("HEP (ICA): no result (insufficient R-peaks / ECG).", Some(pid), None, "WARNING"),
                                }
                            }
                            Err(e) => ctx.ls(&format!("HEP (ICA): error: {e}"), Some(pid), None, "ERROR"),
                        }
                        ctx.log.debug(&format!("[{stage}] [patient={pid}] timing: ICA HEP {:.2}s", ti.elapsed().as_secs_f64()));
                    }
                    let hr = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| stages::hep(r, pid)))
                        .unwrap_or_else(|_| Err(anyhow!("panic in HEP computation")));
                    row.seconds_hep = th.elapsed().as_secs_f64();
                    match hr {
                        Ok(Some(h)) => {
                            let p = ctx.hep_dir.join(format!("{pid}.parquet"));
                            match write_hep(&p, &ctx.project, stage, pid, &h) {
                                Ok(()) => {
                                    row.hep_file = rel(&cfg.out, &p);
                                    ctx.ls(&format!("HEP: saved {} channel averages to {}", h.ch_names.len(), p.display()), Some(pid), None, "INFO");
                                }
                                Err(e) => ctx.ls(&format!("HEP: failed to write parquet: {e}"), Some(pid), None, "ERROR"),
                            }
                            if cfg.features {
                                match crate::research::write_hrv_features(&ctx.feat, pid, &h.rpeaks, h.sfreq) {
                                    Ok(v) => feats.extend(v),
                                    Err(e) => feat_err("hrv", e),
                                }
                            }
                            row.n_rpeaks = h.rpeaks.len() as i64;
                            row.rpeaks_detected = h.rpeaks_detected;
                            row.rpeaks_removed = h.rpeaks_removed;
                            row.rpeaks_removed_pct = h.rpeaks_removed_pct;
                            row.rpeak_log_skipped = h.rpeak_log_skipped;
                            row.n_windows_total = h.n_windows_total;
                            row.n_windows_kept = h.n_windows_kept;
                            row.hep_channels = h.ch_names.join(",");
                            row.flipped_channels = h.flipped.join(",");
                        }
                        Ok(None) => {
                            ctx.ls("HEP: no result (insufficient R-peaks / ECG).", Some(pid), None, "WARNING");
                            row.detail = "hep_none".into();
                        }
                        Err(e) => {
                            ctx.ls(&format!("HEP: error: {e}"), Some(pid), None, "ERROR");
                            row.detail = format!("hep_error: {e}");
                        }
                    }
                }
            }
        }
    }
    if !feats.is_empty() {
        ctx.ls(&format!("Features: wrote {} scalar research features.", feats.len()), Some(pid), None, "INFO");
        crate::research::merge_into(&mut ctx.research.lock().unwrap(), pid, &feats);
    }
    ctx.summary.lock().unwrap().insert(pid.to_string(), row);
}

pub fn write_hep(path: &Path, project: &str, stage: &str, pid: &str, h: &HepOut) -> Result<()> {
    let mut t = HepTable::default();
    for (c, v) in h.ch_names.iter().zip(&h.hep) {
        t.push_trace(project, stage, pid, c, "hep", h.flipped.contains(c), &h.times, v);
    }
    for (c, v) in h.ecg_ch_names.iter().zip(&h.ecg_hep) {
        t.push_trace(project, stage, pid, c, "ecg_hep", false, &h.ecg_times, v);
    }
    for &s in &h.rpeaks {
        t.project.push(project.into());
        t.stage.push(stage.into());
        t.patient_id.push(pid.into());
        t.channel.push("ECG".into());
        t.kind.push("rpeak".into());
        t.flipped.push(false);
        t.sample.push(s);
        t.time_s.push(s as f64 / h.sfreq);
        t.amplitude_v.push(f64::NAN);
    }
    t.write(path)
}
