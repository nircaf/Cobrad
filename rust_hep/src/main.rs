#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::Result;
use clap::{Parser, Subcommand};
use cobrad_hep::{dashboard, discovery::VALID_SLEEP_STAGES, pipeline};
use std::path::PathBuf;

/// Rust port of the Cobrad EDF cleaning + sleep-stage HEP pipeline
/// (HEP_parquet_generation.py + edf_cleaning.py + 6_hep_group_comparison.py).
#[derive(Parser)]
#[command(name = "cobrad-hep", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Process EDF files / directories: staging, cleaning, HEP -> Parquet + dashboard.
    Run {
        /// EDF files or directories (searched recursively). Project name = folder after EDF_Format.
        #[arg(required = true)]
        edf: Vec<PathBuf>,
        /// Output directory.
        #[arg(short, long, default_value = "rust_hep_output")]
        out: PathBuf,
        /// Sleep stage(s) to extract: N3, R, W, light_sleep (repeat or comma-separate).
        #[arg(long, default_value = "light_sleep", value_delimiter = ',')]
        stage: Vec<String>,
        #[arg(short = 's', long, default_value_t = 5)]
        step_sec: i64,
        #[arg(long, default_value_t = 10)]
        n1_duration_min: u32,
        /// Re-process patients that previously failed for sleep-stage reasons.
        #[arg(long)]
        rerun_failed: bool,
        /// Process patients in reverse order (Z->A).
        #[arg(long)]
        reverse: bool,
        /// Text file with patient IDs (one per line) to restrict processing to.
        #[arg(long)]
        patient_ids_file: Option<PathBuf>,
        /// CSV with a patient_id column of patients to exclude (default: <out>/segments/excluded_patients.csv).
        #[arg(long)]
        excluded_csv: Option<PathBuf>,
        /// Patients processed concurrently (each patient's DSP is already multi-threaded).
        #[arg(short, long, default_value_t = 1)]
        jobs: usize,
        /// Rename *.edf files to upper case on disk like the Python script (off by default:
        /// patient IDs are computed from the upper-cased names either way).
        #[arg(long)]
        rename_upper: bool,
        /// Stop after cleaning (no HEP).
        #[arg(long)]
        skip_hep: bool,
        /// Do not write the research feature tables (features/ and research_table).
        #[arg(long)]
        skip_features: bool,
        /// Also compute the ICA variant of the HEP (picard ICA, ECG components removed;
        /// `_process_patient_worker(apply_ica=True)`), written to hep_ica/ and features/ica/.
        #[arg(long)]
        ica: bool,
        /// Do not regenerate dashboard.html after every patient.
        #[arg(long)]
        no_dashboard: bool,
        #[arg(short, long)]
        quiet: bool,
    },
    /// Whole-recording cleaning + feature extraction (port of edf_cleaning.py): every EDF is cut
    /// into 60-minute chunks, cleaned with clean_mne_raw and summarised by eeg_data_to_features.
    Recordings {
        /// EDF files or directories (searched recursively).
        #[arg(required = true)]
        edf: Vec<PathBuf>,
        #[arg(short, long, default_value = "rust_hep_output")]
        out: PathBuf,
        /// Project name (default: derived from the first input like the stage pipeline).
        #[arg(long)]
        project: Option<String>,
        /// eeg_data_to_features window size (s).
        #[arg(long, default_value_t = 5.0)]
        window_size_sec: f64,
        /// eeg_data_to_features minimum duration (s).
        #[arg(long, default_value_t = 5.0)]
        min_duration_sec: f64,
        /// Do not write the cleaned EEG parquet per chunk.
        #[arg(long)]
        no_cleaned: bool,
        /// Do not write the per-window MPF / PSWE / PSD tables.
        #[arg(long)]
        no_windows: bool,
        /// Files processed in parallel.
        #[arg(short, long, default_value_t = 1)]
        jobs: usize,
        #[arg(short, long)]
        quiet: bool,
    },
    /// (Re)generate <out>/dashboard.html from existing results.
    Dashboard {
        #[arg(short, long, default_value = "rust_hep_output")]
        out: PathBuf,
        /// Add an auto-refresh meta tag (seconds).
        #[arg(long)]
        refresh: Option<u32>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Run {
            edf,
            out,
            stage,
            step_sec,
            n1_duration_min,
            rerun_failed,
            reverse,
            patient_ids_file,
            excluded_csv,
            jobs,
            rename_upper,
            skip_hep,
            skip_features,
            ica,
            no_dashboard,
            quiet,
        } => {
            for s in &stage {
                anyhow::ensure!(VALID_SLEEP_STAGES.contains(&s.as_str()), "invalid stage {s:?}; choose from {VALID_SLEEP_STAGES:?}");
            }
            let patient_ids = match patient_ids_file {
                Some(p) => Some(
                    std::fs::read_to_string(p)?.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect(),
                ),
                None => None,
            };
            std::fs::create_dir_all(&out)?;
            for s in stage {
                let cfg = pipeline::RunConfig {
                    edf_roots: edf.clone(),
                    out: out.clone(),
                    stage: s,
                    step_sec,
                    n1_duration_min,
                    rerun_failed,
                    reverse,
                    patient_ids: patient_ids.clone(),
                    excluded_csv: excluded_csv.clone(),
                    jobs: jobs.max(1),
                    rename_upper,
                    skip_hep,
                    features: !skip_features,
                    ica,
                    quiet,
                    dashboard: !no_dashboard,
                };
                pipeline::run(&cfg)?;
            }
            let p = dashboard::write(&out, None)?;
            println!("Dashboard: {}", p.display());
        }
        Cmd::Recordings { edf, out, project, window_size_sec, min_duration_sec, no_cleaned, no_windows, jobs, quiet } => {
            std::fs::create_dir_all(&out)?;
            cobrad_hep::recordings::run(&cobrad_hep::recordings::RecordingsConfig {
                inputs: edf,
                out,
                project,
                window_size_sec,
                min_duration_sec,
                write_cleaned: !no_cleaned,
                write_windows: !no_windows,
                jobs: jobs.max(1),
                quiet,
            })?;
        }
        Cmd::Dashboard { out, refresh } => {
            let p = dashboard::write(&out, refresh)?;
            println!("Dashboard: {}", p.display());
        }
    }
    Ok(())
}
