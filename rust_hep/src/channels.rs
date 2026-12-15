//! Port of `utils.eeg_utils.rename_channels`, `eeg_channels`, `eeg_dict_convertion`
//! and `detect_line_frequency`.

use crate::raw::{ChType, Raw};
use once_cell::sync::Lazy;
use std::collections::HashSet;

pub struct Config {
    pub eeg_channels: Vec<String>,
    /// ordered like the Python dict (JSON insertion order, last duplicate value wins)
    pub eeg_dict_convertion: Vec<(String, String)>,
}

pub static CONFIG: Lazy<Config> = Lazy::new(|| {
    let v: serde_json::Value = serde_json::from_str(include_str!("../assets/config.json")).expect("config.json");
    let eeg_channels = v["eeg_channels"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
    let eeg_dict_convertion = v["eeg_dict_convertion"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
        .collect();
    Config { eeg_channels, eeg_dict_convertion }
});

/// Python str.strip()
fn py_strip(s: &str) -> String {
    s.trim().to_string()
}

/// Python str.capitalize()
pub fn py_capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(),
    }
}

/// MNE `rename_channels(mapping)`: simultaneous rename; error if result not unique.
fn mne_rename(raw: &mut Raw, mapping: &[(String, String)]) -> Result<(), String> {
    let mut new_names = raw.ch_names.clone();
    for (from, to) in mapping {
        if let Some(i) = raw.ch_names.iter().position(|c| c == from) {
            new_names[i] = to.clone();
        } else {
            return Err(format!("Invalid channel name(s) {from} is not present"));
        }
    }
    let set: HashSet<&String> = new_names.iter().collect();
    if set.len() != new_names.len() {
        return Err("New channel names are not unique, renaming failed".into());
    }
    raw.ch_names = new_names;
    Ok(())
}

fn try_block(raw: &mut Raw) -> Result<(), String> {
    // 1. remove 'EEG' and strip
    let m1: Vec<(String, String)> = raw.ch_names.iter().map(|c| (c.clone(), py_strip(&c.replace("EEG", "")))).collect();
    mne_rename(raw, &m1)?;
    // 2. channels containing 'EEG' get last word capitalized (none remain after step 1)
    let m2: Vec<(String, String)> = raw
        .ch_names
        .iter()
        .map(|c| {
            if c.contains("EEG") {
                let parts: Vec<&str> = c.split(' ').collect();
                let n = parts.len();
                let new = parts
                    .iter()
                    .enumerate()
                    .map(|(i, p)| if i == n - 1 { py_capitalize(p) } else { p.to_string() })
                    .collect::<Vec<_>>()
                    .join(" ");
                (c.clone(), new)
            } else {
                (c.clone(), c.clone())
            }
        })
        .collect();
    mne_rename(raw, &m2)?;
    // 3. dictionary renames
    let valid: HashSet<String> = raw.ch_names.iter().cloned().collect();
    let mut dict: Vec<(String, String)> =
        CONFIG.eeg_dict_convertion.iter().filter(|(k, _)| valid.contains(k)).cloned().collect();
    if dict.len() < 6 {
        println!(
            "Warning: Only {} valid channel renames found. Check eeg_dict_convertion and raw channel names.",
            dict.len()
        );
        return Err("Not enough valid channel renames found.".into());
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut dupes: Vec<String> = vec![];
    for (src, tgt) in &dict {
        if seen.contains(tgt) {
            dupes.push(src.clone());
        } else {
            seen.insert(tgt.clone());
        }
    }
    let existing: HashSet<String> = raw.ch_names.iter().cloned().collect();
    for (src, tgt) in dict.clone() {
        if existing.contains(&tgt) && src != tgt && !dupes.contains(&src) {
            dupes.push(src.clone());
        }
    }
    if !dupes.is_empty() {
        dict.retain(|(k, _)| !dupes.contains(k));
        let present: Vec<String> = dupes.iter().filter(|d| raw.ch_names.contains(d)).cloned().collect();
        raw.drop_channels(&present);
    }
    mne_rename(raw, &dict)?;
    Ok(())
}

/// `rename_channels(raw)` from utils/eeg_utils.py
pub fn rename_channels(raw: &mut Raw) -> anyhow::Result<()> {
    if try_block(raw).is_err() {
        println!("Error in rename_channels, proceeding without renaming. Error details:");
    }
    let eeg_lower: Vec<String> = CONFIG.eeg_channels.iter().map(|c| c.to_lowercase()).collect();
    let snapshot = raw.ch_names.clone();
    for channel in snapshot {
        let low = channel.to_lowercase();
        if eeg_lower.contains(&low) {
            let i = raw.idx(&channel).ok_or_else(|| anyhow::anyhow!("missing {channel}"))?;
            raw.ch_types[i] = ChType::Eeg;
            let mut channel_name = channel.clone();
            if low.starts_with("fp") {
                channel_name = py_capitalize(&channel_name);
                mne_rename(raw, &[(channel.clone(), channel_name.clone())]).map_err(anyhow::Error::msg)?;
            }
            if channel_name.to_lowercase().ends_with('z') {
                let mut chars: Vec<char> = channel_name.chars().collect();
                let last = chars.pop().unwrap();
                let new: String = chars.into_iter().collect::<String>() + &last.to_lowercase().to_string();
                mne_rename(raw, &[(channel_name.clone(), new)]).map_err(anyhow::Error::msg)?;
            }
        } else if ["eog", "ecg", "ekg", "emg"].contains(&low.as_str()) {
            let mut ch = channel.clone();
            let t = if low == "eog" {
                ChType::Eog
            } else if low == "ecg" || low == "ekg" {
                if low == "ekg" {
                    mne_rename(raw, &[(channel.clone(), "ECG".into())]).map_err(anyhow::Error::msg)?;
                    ch = "ECG".into();
                }
                ChType::Ecg
            } else {
                ChType::Emg
            };
            println!("Setting channel type to {} for {}", t.as_str(), ch);
            let i = raw.idx(&ch).unwrap();
            raw.ch_types[i] = t;
        } else {
            let i = raw.idx(&channel).unwrap();
            raw.ch_types[i] = ChType::Misc;
        }
    }
    if raw.ch_names.iter().any(|c| c.to_lowercase() == "ecg") {
        let m: Vec<(String, String)> =
            raw.ch_names.iter().filter(|c| c.to_lowercase() == "ecg").map(|c| (c.clone(), "ECG".to_string())).collect();
        mne_rename(raw, &m).map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

/// `detect_line_frequency(raw)`: Welch PSD (MNE `compute_psd(method='welch')` defaults:
/// n_fft=2048, hamming, no overlap, per-segment mean removal) on the first 30 s of the "data" (EEG-typed, non-bad) channels; 50 if P(50) > P(60) else 60.
pub fn detect_line_frequency(raw: &Raw) -> f64 {
    use crate::dsp::fft::rfft;
    use crate::dsp::numeric::np_sum;
    use crate::dsp::windows::get_window;
    let picks = raw.data_picks();
    let sf = raw.sfreq;
    let stop = (((30.0 * sf).round_ties_even() as usize) + 1).min(raw.n_times());
    // MNE raises when n_fft (2048) > n_times; callers that must mirror that check it first.
    let n_fft = 2048usize.min(stop);
    let win = get_window("hamming", n_fft, true);
    let w2: Vec<f64> = win.iter().map(|w| w * w).collect();
    let scale = 1.0 / (sf * np_sum(&w2));
    let nf = n_fft / 2 + 1;
    let n_seg = stop / n_fft;
    let freqs: Vec<f64> = (0..nf).map(|i| i as f64 * (1.0 / (n_fft as f64 * (1.0 / sf)))).collect();
    let mut mean_psd = vec![0.0; nf];
    if picks.is_empty() || n_seg == 0 {
        return 60.0;
    }
    for &p in &picks {
        let x = &raw.data[p];
        let mut acc = vec![0.0; nf];
        for s in 0..n_seg {
            let chunk = &x[s * n_fft..(s + 1) * n_fft];
            let m = crate::dsp::numeric::np_mean(chunk);
            let seg: Vec<f64> = (0..n_fft).map(|i| (chunk[i] - m) * win[i]).collect();
            let xf = rfft(&seg, n_fft);
            for f in 0..nf {
                let mut v = (xf[f].conj() * xf[f]).re * scale;
                if f > 0 && !(n_fft % 2 == 0 && f == nf - 1) {
                    v *= 2.0;
                }
                acc[f] += v / n_seg as f64;
            }
        }
        for f in 0..nf {
            mean_psd[f] += acc[f] / picks.len() as f64;
        }
    }
    let nearest = |target: f64| -> usize {
        let mut best = 0;
        for i in 0..nf {
            if (freqs[i] - target).abs() < (freqs[best] - target).abs() {
                best = i;
            }
        }
        best
    };
    let (p50, p60) = (mean_psd[nearest(50.0)], mean_psd[nearest(60.0)]);
    let lf = if p50 > p60 { 50.0 } else { 60.0 };
    println!("Detected Line Frequency: {}Hz (Power ratio {:.2})", lf, p50 / p60);
    lf
}
