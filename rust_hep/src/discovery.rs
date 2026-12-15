//! EDF discovery and patient-ID rules from HEP_parquet_generation.py.

use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const VALID_SLEEP_STAGES: [&str; 4] = ["N3", "R", "W", "light_sleep"];

static RE_SUB: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)(SUB-I\d+)").unwrap());
static RE_COB: Lazy<Regex> = Lazy::new(|| Regex::new(r"(\d{4}-\d{3})").unwrap());

/// `_extract_patient_id_from_name`
pub fn extract_patient_id(name: &str) -> String {
    if let Some(m) = RE_SUB.captures(name) {
        return m[1].to_uppercase();
    }
    if let Some(m) = RE_COB.captures(name) {
        return m[1].to_string();
    }
    let base = Path::new(name).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    base.split('.').next().unwrap_or("").to_string()
}

/// `get_project_name`: first folder after EDF_Format, else basename.
pub fn project_name(path: &Path) -> String {
    let comps: Vec<String> = path.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect();
    if let Some(i) = comps.iter().position(|c| c == "EDF_Format") {
        if i + 1 < comps.len() {
            return comps[i + 1].clone();
        }
    }
    path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    // os.walk top-down, directory listing order (not sorted), like Python
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut subdirs = vec![];
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            subdirs.push(p);
        } else if p.extension().map(|x| x.to_string_lossy().to_lowercase() == "edf").unwrap_or(false) {
            out.push(p);
        }
    }
    for d in subdirs {
        walk(&d, out);
    }
}

/// `group_edf_files_by_patient_edf` over one or more roots (files or directories).
/// `upper_ids`: compute the patient ID from the upper-cased file name, which is what the Python
/// pipeline sees after `rename_edfs_to_upper` (without renaming anything on disk).
pub fn group_edf_files(roots: &[PathBuf], upper_ids: bool) -> BTreeMap<String, Vec<PathBuf>> {
    let mut map: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for root in roots {
        let mut files = vec![];
        if root.is_file() {
            if root.extension().map(|x| x.to_string_lossy().to_lowercase() == "edf").unwrap_or(false) {
                files.push(root.clone());
            }
        } else {
            walk(root, &mut files);
        }
        for f in files {
            let name = f.file_name().unwrap().to_string_lossy().to_string();
            let name = if upper_ids { name.to_uppercase() } else { name };
            map.entry(extract_patient_id(&name)).or_default().push(f);
        }
    }
    map
}

/// `rename_edfs_to_upper` (opt-in; the Python script always does this on disk).
pub fn rename_edfs_to_upper(root: &Path) -> usize {
    let mut files = vec![];
    if root.is_file() {
        files.push(root.to_path_buf());
    } else {
        walk(root, &mut files);
    }
    let mut n = 0;
    for f in files {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        if name != name.to_uppercase() {
            let np = f.with_file_name(name.to_uppercase());
            if !np.exists() && std::fs::rename(&f, &np).is_ok() {
                println!("Renamed: {} -> {}", name, name.to_uppercase());
                n += 1;
            }
        }
    }
    n
}

/// Parse `<patient>_<stage>_<duration>_<step>.<ext>`
pub fn parse_segment_name(file: &str) -> Option<(String, String, i64, String)> {
    let stem = file.rsplit_once('.')?.0;
    let mut stages: Vec<&str> = VALID_SLEEP_STAGES.to_vec();
    stages.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for st in stages {
        let re = Regex::new(&format!(r"^(.+)_{}_(\d+)_([^_]+)$", regex::escape(st))).unwrap();
        if let Some(c) = re.captures(stem) {
            return Some((c[1].to_string(), st.to_string(), c[2].parse().ok()?, c[3].to_string()));
        }
    }
    None
}

pub fn read_excluded(csv: &Path) -> Vec<String> {
    let Ok(s) = std::fs::read_to_string(csv) else { return vec![] };
    let mut lines = s.lines();
    let Some(header) = lines.next() else { return vec![] };
    let cols: Vec<&str> = header.split(',').map(|c| c.trim()).collect();
    let Some(ix) = cols.iter().position(|c| *c == "patient_id") else { return vec![] };
    lines.filter_map(|l| l.split(',').nth(ix).map(|v| v.trim().to_string())).filter(|v| !v.is_empty()).collect()
}
