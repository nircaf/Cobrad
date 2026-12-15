//! Port of `RunStatusTracker` (persistent `<temps_dir>/run_status.json`, same schema & skip rules).

use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub const PERMANENT_SKIP_REASONS: [&str; 5] = ["no_stage", "no_valid_segments", "no_segments", "too_short", "no_continuous"];

pub fn now_iso() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S%.6f").to_string()
}

pub struct RunStatusTracker {
    pub path: PathBuf,
    pub data: Map<String, Value>,
}

impl RunStatusTracker {
    pub fn load(path: &Path) -> Self {
        let data = std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        RunStatusTracker { path: path.to_path_buf(), data }
    }

    fn save(&self) {
        if let Some(d) = self.path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        // json.dump(indent=2): serde_json pretty uses 2 spaces as well
        let s = serde_json::to_string_pretty(&Value::Object(self.data.clone())).unwrap();
        let tmp = self.path.with_extension("json.tmp");
        if std::fs::write(&tmp, s).is_ok() {
            let _ = std::fs::rename(&tmp, &self.path);
        }
    }

    pub fn status(&self, pid: &str) -> Option<String> {
        self.data.get(pid).and_then(|e| e.get("status")).and_then(|s| s.as_str()).map(|s| s.to_string())
    }
    pub fn reason(&self, pid: &str) -> String {
        self.data.get(pid).and_then(|e| e.get("reason")).and_then(|s| s.as_str()).unwrap_or("").to_string()
    }

    pub fn is_done(&self, pid: &str, rerun_failed: bool) -> bool {
        match self.status(pid).as_deref() {
            None => false,
            Some("success") => true,
            Some("failed") => PERMANENT_SKIP_REASONS.contains(&self.reason(pid).as_str()) && !rerun_failed,
            _ => false,
        }
    }

    pub fn mark_success(&mut self, pid: &str, file_stats: Value) {
        self.data.insert(pid.to_string(), json!({"status": "success", "timestamp": now_iso(), "file_stats": file_stats}));
        self.save();
    }

    pub fn mark_failed(&mut self, pid: &str, reason: &str, file_stats: Value, error: Option<String>) {
        self.data.insert(
            pid.to_string(),
            json!({"status": "failed", "reason": reason, "error": error, "timestamp": now_iso(), "file_stats": file_stats}),
        );
        self.save();
    }

    pub fn summary(&self) -> Map<String, Value> {
        let mut m = Map::new();
        for v in self.data.values() {
            if let Some(s) = v.get("status").and_then(|s| s.as_str()) {
                let c = m.get(s).and_then(|c| c.as_u64()).unwrap_or(0) + 1;
                m.insert(s.to_string(), json!(c));
            }
        }
        m
    }

    pub fn failed(&self) -> Vec<String> {
        self.data.iter().filter(|(_, v)| v.get("status").and_then(|s| s.as_str()) == Some("failed")).map(|(k, _)| k.clone()).collect()
    }

    /// `sync_from_pickles`: patients with an existing cleaned segment but no entry become success.
    pub fn sync_from_segments(&mut self, pids: &[String]) -> usize {
        let mut n = 0;
        for p in pids {
            if !self.data.contains_key(p) {
                self.data.insert(
                    p.clone(),
                    json!({"status": "success", "timestamp": now_iso(), "file_stats": {}, "source": "synced_from_pickles"}),
                );
                n += 1;
            }
        }
        if n > 0 {
            self.save();
        }
        n
    }

    pub fn cleanup_transient_failures(&mut self) -> usize {
        let rm: Vec<String> = self
            .data
            .iter()
            .filter(|(_, e)| {
                e.get("status").and_then(|s| s.as_str()) == Some("failed")
                    && !PERMANENT_SKIP_REASONS.contains(&e.get("reason").and_then(|s| s.as_str()).unwrap_or(""))
            })
            .map(|(k, _)| k.clone())
            .collect();
        for k in &rm {
            self.data.shift_remove(k);
        }
        if !rm.is_empty() {
            self.save();
        }
        rm.len()
    }
}
