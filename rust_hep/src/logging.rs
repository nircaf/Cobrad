//! Python-`logging`-compatible log files so the existing HEP dashboard log parsers keep working.
//! Format: `%(asctime)s - HEP_parquet_generation - LEVEL - message`.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub struct Logger {
    files: Mutex<Vec<std::fs::File>>,
    pub run_log: PathBuf,
    pub quiet: bool,
}

impl Logger {
    pub fn new(log_dir: &Path, run_log_name: &str, quiet: bool) -> anyhow::Result<Logger> {
        std::fs::create_dir_all(log_dir)?;
        let main = OpenOptions::new().create(true).append(true).open(log_dir.join("hep_parquet_generation.log"))?;
        let run_log = log_dir.join(run_log_name);
        let run = OpenOptions::new().create(true).append(true).open(&run_log)?;
        Ok(Logger { files: Mutex::new(vec![main, run]), run_log, quiet })
    }

    pub fn log(&self, level: &str, msg: &str) {
        let ts = chrono::Local::now().format("%Y-%m-%d %H:%M:%S,%3f");
        let line = format!("{ts} - HEP_parquet_generation - {level} - {msg}\n");
        let mut f = self.files.lock().unwrap();
        for (i, h) in f.iter_mut().enumerate() {
            // the shared log is INFO+ (Python basicConfig level), run log is DEBUG+
            if i == 0 && level == "DEBUG" {
                continue;
            }
            let _ = h.write_all(line.as_bytes());
        }
    }
    pub fn info(&self, msg: &str) {
        self.log("INFO", msg)
    }
    pub fn warning(&self, msg: &str) {
        self.log("WARNING", msg)
    }
    pub fn error(&self, msg: &str) {
        self.log("ERROR", msg)
    }
    pub fn debug(&self, msg: &str) {
        self.log("DEBUG", msg)
    }

    /// `log_stage` helper from process_patients_n1_stage_hep: prints + logs with prefixes.
    pub fn stage(&self, stage: &str, msg: &str, patient: Option<&str>, file: Option<&Path>, level: &str) {
        let mut parts = vec![format!("[{stage}]")];
        if let Some(p) = patient {
            parts.push(format!("[patient={p}]"));
        }
        if let Some(f) = file {
            parts.push(format!("[file={}]", f.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()));
        }
        let text = format!("{} {}", parts.join(" "), msg);
        if !self.quiet {
            println!("{text}");
        }
        self.log(level, &text);
    }
}
