//! EDF/EDF+/BDF reader reproducing `mne.io.read_raw_edf(path, preload=True, encoding='latin1')`.
//!
//! * physical value = (digital * cal + offset) * unit_gain, with
//!   cal = (pmax - pmin) / (dmax - dmin), offset = pmin - dmin * cal (same op order as MNE)
//! * unit_gain: "uV"/"µV"/"μV" -> 1e-6, "mV" -> 1e-3, everything else -> 1
//! * all channels typed EEG (MNE default `infer_types=False`), annotation channels dropped
//! * channels sampled slower than the fastest one are upsampled with MNE's FFT resampler (npad=0)
//! * duplicated names get MNE running suffixes (`name-0`, `name-1`, ...)
//!
//! The file is memory mapped and channels are decoded in parallel.

use crate::raw::{ChType, Raw};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::path::Path;

fn field(buf: &[u8], off: &mut usize, len: usize) -> String {
    let s: String = buf[*off..*off + len].iter().map(|&b| b as char).collect(); // latin-1
    *off += len;
    s
}

/// Python `bytes.strip()` (ASCII whitespace) followed by latin-1 decode.
fn py_strip(s: &str) -> String {
    s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'))
        .to_string()
}

fn parse_f64(s: &str) -> f64 {
    let t = py_strip(s);
    t.parse::<f64>().unwrap_or_else(|_| t.replace(',', ".").parse::<f64>().unwrap_or(f64::NAN))
}

pub struct EdfHeader {
    pub labels: Vec<String>,
    pub units: Vec<String>,
    pub pmin: Vec<f64>,
    pub pmax: Vec<f64>,
    pub dmin: Vec<f64>,
    pub dmax: Vec<f64>,
    pub n_samps: Vec<usize>,
    pub n_records: usize,
    pub record_length: f64,
    pub header_bytes: usize,
    pub bytes_per_sample: usize,
}

fn unique_channel_names(names: &mut [String]) {
    use std::collections::{BTreeSet, HashMap};
    let mut counts: HashMap<String, usize> = HashMap::new();
    for n in names.iter() {
        *counts.entry(n.clone()).or_default() += 1;
    }
    let dups: BTreeSet<String> = counts.iter().filter(|(_, &c)| c > 1).map(|(k, _)| k.clone()).collect();
    for stem in dups {
        let overlaps: Vec<usize> = names.iter().enumerate().filter(|(_, n)| **n == stem).map(|(i, _)| i).collect();
        for (idx, &ci) in overlaps.iter().enumerate() {
            let mut cand = format!("{}-{}", stem, idx);
            if names.contains(&cand) {
                for c in 'a'..='z' {
                    cand = format!("{}-{}", stem, c);
                    if !names.contains(&cand) {
                        break;
                    }
                }
            }
            names[ci] = cand;
        }
    }
}

pub fn read_header(buf: &[u8]) -> Result<EdfHeader> {
    if buf.len() < 256 {
        bail!("file too small for EDF header");
    }
    let bdf = buf[0] == 0xFF;
    let mut off = 0usize;
    let _version = field(buf, &mut off, 8);
    let _patient = field(buf, &mut off, 80);
    let _recording = field(buf, &mut off, 80);
    let _date = field(buf, &mut off, 8);
    let _time = field(buf, &mut off, 8);
    let header_bytes = parse_f64(&field(buf, &mut off, 8)) as usize;
    let _reserved = field(buf, &mut off, 44);
    let n_records_hdr = parse_f64(&field(buf, &mut off, 8)) as i64;
    let mut record_length = parse_f64(&field(buf, &mut off, 8));
    if record_length == 0.0 {
        record_length = 1.0;
    }
    let ns = parse_f64(&field(buf, &mut off, 4)) as usize;
    let rd = |off: &mut usize, len: usize| -> Vec<String> { (0..ns).map(|_| field(buf, off, len)).collect() };
    let labels: Vec<String> = rd(&mut off, 16).iter().map(|s| py_strip(s)).collect();
    let _transducer = rd(&mut off, 80);
    let units: Vec<String> = rd(&mut off, 8).iter().map(|s| py_strip(s)).collect();
    let pmin: Vec<f64> = rd(&mut off, 8).iter().map(|s| parse_f64(s)).collect();
    let pmax: Vec<f64> = rd(&mut off, 8).iter().map(|s| parse_f64(s)).collect();
    let dmin: Vec<f64> = rd(&mut off, 8).iter().map(|s| parse_f64(s)).collect();
    let dmax: Vec<f64> = rd(&mut off, 8).iter().map(|s| parse_f64(s)).collect();
    let _prefilter = rd(&mut off, 80);
    let n_samps: Vec<usize> = rd(&mut off, 8).iter().map(|s| parse_f64(s) as usize).collect();
    let bytes_per_sample = if bdf { 3 } else { 2 };
    let rec_bytes: usize = n_samps.iter().sum::<usize>() * bytes_per_sample;
    let n_records = if n_records_hdr < 0 {
        (buf.len().saturating_sub(header_bytes)) / rec_bytes.max(1)
    } else {
        // MNE trusts the header but cannot read past EOF
        (n_records_hdr as usize).min(buf.len().saturating_sub(header_bytes) / rec_bytes.max(1))
    };
    Ok(EdfHeader {
        labels,
        units,
        pmin,
        pmax,
        dmin,
        dmax,
        n_samps,
        n_records,
        record_length,
        header_bytes,
        bytes_per_sample,
    })
}

fn unit_gain(u: &str) -> f64 {
    match u {
        "\u{03bc}V" | "\u{00b5}V" | "uV" => 1e-6,
        // latin-1 decode of b"\x83\xcaV" (sjis mu)
        "\u{0083}\u{00ca}V" => 1e-6,
        "mV" => 1e-3,
        _ => 1.0,
    }
}

/// Read an EDF file into a [`Raw`] (volts, float64), matching MNE.
pub fn read_edf(path: &Path) -> Result<Raw> {
    let file = std::fs::File::open(path).with_context(|| format!("open {:?}", path))?;
    let mmap = unsafe { memmap2::Mmap::map(&file)? };
    let buf: &[u8] = &mmap;
    let h = read_header(buf)?;
    let ns = h.labels.len();
    let is_tal = |l: &str| l == "EDF Annotations" || l == "BDF Annotations";
    let keep: Vec<usize> = (0..ns).filter(|&i| !is_tal(&h.labels[i])).collect();
    if keep.is_empty() {
        bail!("no signal channels");
    }
    let buf_len = keep.iter().map(|&i| h.n_samps[i]).max().unwrap();
    let sfreq = buf_len as f64 / h.record_length;
    let n_times = buf_len * h.n_records;
    let mut ch_offsets = vec![0usize; ns + 1];
    for i in 0..ns {
        ch_offsets[i + 1] = ch_offsets[i] + h.n_samps[i];
    }
    let rec_samples = ch_offsets[ns];
    let bps = h.bytes_per_sample;
    let data_start = h.header_bytes;
    let stim_names = ["status", "trigger"];

    let data: Vec<Vec<f64>> = keep
        .par_iter()
        .map(|&ci| {
            let ns_ci = h.n_samps[ci];
            let mut prange = h.pmax[ci] - h.pmin[ci];
            let mut drange = h.dmax[ci] - h.dmin[ci];
            if !drange.is_finite() || drange == 0.0 {
                drange = 1.0;
            }
            if prange == 0.0 {
                prange = 1.0;
            }
            let is_stim = stim_names.contains(&h.labels[ci].to_lowercase().as_str());
            let (cal, offset, gain) = if is_stim {
                (1.0, h.pmin[ci] - h.dmin[ci] * 1.0, 1.0)
            } else {
                let cal = prange / drange;
                (cal, h.pmin[ci] - h.dmin[ci] * cal, unit_gain(&h.units[ci]))
            };
            let mut out = Vec::with_capacity(ns_ci * h.n_records);
            for r in 0..h.n_records {
                let base = data_start + (r * rec_samples + ch_offsets[ci]) * bps;
                for s in 0..ns_ci {
                    let p = base + s * bps;
                    let d = if bps == 2 {
                        i16::from_le_bytes([buf[p], buf[p + 1]]) as f64
                    } else {
                        let v = (buf[p] as i32) | ((buf[p + 1] as i32) << 8) | ((buf[p + 2] as i32) << 16);
                        ((v << 8) >> 8) as f64
                    };
                    let mut x = d * cal;
                    x += offset;
                    x *= gain;
                    if is_stim {
                        x = ((x as i64) & ((1 << 17) - 1)) as f64;
                    }
                    out.push(x);
                }
            }
            if ns_ci != buf_len {
                out = crate::dsp::resample::mne_resample_1d(&out, n_times as f64, out.len() as f64, 0, "reflect_limited");
            }
            out
        })
        .collect();
    let mut names: Vec<String> = keep.iter().map(|&i| h.labels[i].clone()).collect();
    unique_channel_names(&mut names);
    let ch_types = keep
        .iter()
        .map(|&i| {
            if stim_names.contains(&h.labels[i].to_lowercase().as_str()) {
                ChType::Stim
            } else {
                ChType::Eeg
            }
        })
        .collect();
    Ok(Raw { data, ch_names: names, ch_types, sfreq })
}

// ----------------------------------------------------------------------------------------------
// Header metadata + EDF+ annotations (what `read_raw_edf` puts in `raw.info` / `raw.annotations`)
// ----------------------------------------------------------------------------------------------

/// One annotation of `raw.annotations` (after `set_annotations` pruned / cropped it).
#[derive(Clone, Debug, PartialEq)]
pub struct EdfAnnotation {
    pub onset: f64,
    pub duration: f64,
    pub description: String,
    pub ch_names: Vec<String>,
}

/// `raw.info` fields of `mne.io.read_raw_edf(path, encoding='latin1')` that `read_raw_edf` does not
/// need for the signal itself, plus the EDF+ annotations.
#[derive(Clone, Debug)]
pub struct EdfInfo {
    /// `info['meas_date']` (UTC), None when MNE cannot parse the header date.
    pub meas_date: Option<chrono::NaiveDateTime>,
    pub highpass: f64,
    pub lowpass: f64,
    pub sfreq: f64,
    pub n_times: usize,
    pub ch_names: Vec<String>,
    pub annotations: Vec<EdfAnnotation>,
}

/// Python `str.isspace()` (latin-1 range plus the common Unicode spaces).
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python `str.strip()`.
fn py_str_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// MNE `_edf_str`: latin-1 decode, cut at the first NUL.
fn edf_str(buf: &[u8]) -> String {
    let s: String = buf.iter().map(|&b| b as char).collect();
    match s.find('\0') {
        Some(i) => s[..i].to_string(),
        None => s,
    }
}

/// Python `int(s)` for the small header fields (whitespace and a sign allowed, digits only).
fn py_int(s: &str) -> Option<i64> {
    let t = py_str_strip(s);
    let t = t.replace('_', ""); // int() accepts single underscores between digits; close enough here
    if t.is_empty() {
        return None;
    }
    let (neg, d) = match t.as_bytes()[0] {
        b'+' => (false, &t[1..]),
        b'-' => (true, &t[1..]),
        _ => (false, &t[..]),
    };
    if d.is_empty() || !d.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let v: i64 = d.parse().ok()?;
    Some(if neg { -v } else { v })
}

/// `_parse_prefilter_string` for one key ("HP" / "LP"): value of the last `KEY:\s*([a-zA-Z0-9,.]+)`
/// match with "Hz" removed and "," -> "." ("" when there is no match).
fn parse_prefilter(filt: &str, key: &str) -> String {
    let chars: Vec<char> = filt.chars().collect();
    let pat: Vec<char> = format!("{key}:").chars().collect();
    let in_class = |c: char| c.is_ascii_alphanumeric() || c == ',' || c == '.';
    let mut value = String::new();
    let mut i = 0;
    while i + pat.len() <= chars.len() {
        if chars[i..i + pat.len()] == pat[..] {
            let mut j = i + pat.len();
            while j < chars.len() && py_isspace(chars[j]) {
                j += 1;
            }
            let s = j;
            while j < chars.len() && in_class(chars[j]) {
                j += 1;
            }
            if j > s {
                let m: String = chars[s..j].iter().collect();
                value = m.replace("Hz", "").replace(',', ".");
                i = j;
                continue;
            }
        }
        i += 1;
    }
    value
}

/// `_prefilter_float`
fn prefilter_float(s: &str) -> f64 {
    if s == "DC" {
        return 0.0;
    }
    let once = s.replacen('.', "", 1);
    if !once.is_empty() && once.chars().all(|c| c.is_ascii_digit()) {
        return s.parse::<f64>().unwrap_or(f64::NAN);
    }
    f64::NAN
}

/// `_set_prefilter(info, edf_info, ch_idxs, key)` -> Some(value) when info[key] is overwritten.
fn set_prefilter(values_all: &[String], ch_idxs: &[usize], highpass: bool) -> Option<f64> {
    if values_all.is_empty() {
        return None;
    }
    // MNE quirk: `values` covers every header channel (annotation channels included) but is
    // indexed with positions among the selected channels.
    let values: Vec<&String> = values_all.iter().enumerate().filter(|(i, _)| ch_idxs.contains(i)).map(|(_, v)| v).collect();
    let mut uniq: Vec<&String> = values.clone();
    uniq.sort();
    uniq.dedup();
    let value = if uniq.len() > 1 {
        let fl: Vec<f64> = values.iter().map(|v| prefilter_float(v)).filter(|v| !v.is_nan()).collect();
        if fl.is_empty() {
            f64::NAN
        } else if highpass {
            fl.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        } else {
            fl.iter().cloned().fold(f64::INFINITY, f64::min)
        }
    } else {
        prefilter_float(values.first()?)
    };
    if !value.is_nan() && value != 0.0 {
        Some(value)
    } else {
        None
    }
}

/// meas_date as `_read_edf_header` derives it (recording field "Startdate dd-MMM-yyyy ...", else the
/// dd.mm.yy date field; hh.mm.ss time field; UTC).
fn parse_meas_date(recording: &str, date: &str, time: &str) -> Option<chrono::NaiveDateTime> {
    use chrono::NaiveDate;
    let rec = recording.trim_end_matches(py_isspace);
    let parts: Vec<&str> = rec.split(' ').collect();
    let mut d: Option<NaiveDate> = None;
    if parts.len() == 5 {
        // datetime.strptime(rec_info[1], "%d-%b-%Y")
        let p: Vec<&str> = parts[1].split('-').collect();
        if p.len() == 3 && (1..=2).contains(&p[0].len()) && p[0].bytes().all(|b| b.is_ascii_digit())
            && p[2].len() == 4 && p[2].bytes().all(|b| b.is_ascii_digit())
        {
            const MON: [&str; 12] = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
            if let Some(m) = MON.iter().position(|m| *m == p[1].to_lowercase()) {
                d = NaiveDate::from_ymd_opt(p[2].parse().ok()?, m as u32 + 1, p[0].parse().ok()?);
            }
        }
    }
    if d.is_none() {
        let p: Vec<Option<i64>> = date.split('.').map(py_int).collect();
        if p.len() == 3 && p.iter().all(|x| x.is_some()) {
            let (day, month, mut year) = (p[0].unwrap(), p[1].unwrap(), p[2].unwrap());
            year = if year < 85 { year + 2000 } else { year + 1900 };
            if (1..=12).contains(&month) && day >= 1 && day <= 31 {
                d = NaiveDate::from_ymd_opt(year as i32, month as u32, day as u32);
            }
        }
    }
    let d = d?;
    let t: Vec<Option<i64>> = time.split('.').map(py_int).collect();
    let (h, m, s) = if t.len() == 3 && t.iter().all(|x| x.is_some()) {
        (t[0].unwrap(), t[1].unwrap(), t[2].unwrap())
    } else {
        (0, 0, 0)
    };
    // datetime.replace raises on out-of-range values -> MNE does not catch that; treat as None
    d.and_hms_opt(h.try_into().ok()?, m.try_into().ok()?, s.try_into().ok()?)
}

/// Python `float()` of the TAL onset / duration strings matched by MNE's regex.
fn tal_float(s: &[u8]) -> f64 {
    let s = std::str::from_utf8(s).unwrap_or("");
    let t = s.strip_suffix('.').unwrap_or(s);
    t.parse::<f64>().unwrap_or(f64::NAN)
}

/// Annotation bytes of all TAL channels, in the order MNE concatenates them
/// (`_read_segment_file`: chunks of records, every TAL channel per chunk).
fn tal_bytes(buf: &[u8], h: &EdfHeader, tal_idx: &[usize]) -> Vec<u8> {
    let ns = h.labels.len();
    let mut ch_off = vec![0usize; ns + 1];
    for i in 0..ns {
        ch_off[i + 1] = ch_off[i] + h.n_samps[i];
    }
    let rec_bytes = ch_off[ns] * h.bytes_per_sample;
    let n_per = ((10 * 1024 * 1024) / rec_bytes.max(1)).max(1);
    let mut out = Vec::new();
    let mut r0 = 0;
    while r0 < h.n_records {
        let r1 = (r0 + n_per).min(h.n_records);
        for &ci in tal_idx {
            for r in r0..r1 {
                let a = h.header_bytes + r * rec_bytes + ch_off[ci] * h.bytes_per_sample;
                let b = a + h.n_samps[ci] * h.bytes_per_sample;
                if b <= buf.len() {
                    out.extend_from_slice(&buf[a..b]);
                }
            }
        }
        r0 = r1;
    }
    out
}

/// `_read_annotations_edf(tal_data, ch_names)` -> (onset, duration, description, ch_names).
pub fn parse_tal(tals: &[u8], ch_names: &[String]) -> Vec<EdfAnnotation> {
    // MNE: re.findall(pat, tals.decode('latin1')); latin-1 is 1:1 with bytes, '\d' only matches
    // ASCII digits in the latin-1 range and '.' excludes '\n' in both engines.
    let re = regex::bytes::Regex::new(r"(?-u)([+-]\d+\.?\d*)(\x15(\d+\.?\d*))?(\x14.*?)\x14\x00").unwrap();
    // events dict: key -> index into `ev`; keys compare like the f-string keys
    // f"{onset}_{duration}_{description}" (+ "_{k}" suffix), duration 0 (int) != 0.0 (float)
    #[derive(PartialEq, Eq, Hash, Clone)]
    struct Key(u64, Option<u64>, String, Option<usize>);
    let mut index: std::collections::HashMap<Key, usize> = std::collections::HashMap::new();
    let mut ev: Vec<EdfAnnotation> = Vec::new();
    let mut offset = 0.0f64;
    for (k, cap) in re.captures_iter(tals).enumerate() {
        let onset = tal_float(&cap[1]) + offset;
        let dur_str = cap.get(3).map(|m| m.as_bytes()).unwrap_or(b"");
        let (duration, dkey) = if dur_str.is_empty() { (0.0, None) } else {
            let d = tal_float(dur_str);
            (d, Some(d.to_bits()))
        };
        let desc_all: String = cap[4].iter().map(|&b| b as char).collect();
        for description in desc_all.split('\u{14}').skip(1) {
            if !description.is_empty() {
                let parts: Vec<&str> = description.split("@@").collect();
                let (desc, ch_name) = if description.contains("@@") && parts.len() >= 2 && ch_names.iter().any(|c| c == parts[1]) {
                    (parts[0].to_string(), Some(parts[1].to_string()))
                } else {
                    (description.to_string(), None)
                };
                let mut key = Key(onset.to_bits(), dkey, desc.clone(), None);
                if ch_name.is_none() && index.contains_key(&key) {
                    key.3 = Some(k);
                }
                match (index.get(&key), &ch_name) {
                    (Some(&i), Some(c)) => ev[i].ch_names.push(c.clone()),
                    (found, _) => {
                        let a = EdfAnnotation { onset, duration, description: desc, ch_names: ch_name.into_iter().collect() };
                        match found {
                            Some(&i) => ev[i] = a,
                            None => {
                                index.insert(key, ev.len());
                                ev.push(a);
                            }
                        }
                    }
                }
            } else if k == 0 {
                offset = -onset;
            }
        }
    }
    ev
}

/// Python `timedelta(seconds=x)` resolution (microseconds, round half to even).
fn to_us(x: f64) -> i64 {
    (x * 1e6).round_ties_even() as i64
}

/// `raw.set_annotations(annotations, on_missing='warn')` for annotations with orig_time=None:
/// channel names not in the recording are pruned, then `crop(0, times[-1] + 1/sfreq)`.
fn set_annotations(ann: Vec<EdfAnnotation>, ch_names: &[String], n_times: usize, sfreq: f64) -> Vec<EdfAnnotation> {
    let end = (n_times as f64 - 1.0) / sfreq + 1.0 / sfreq;
    let tmax = to_us(end);
    let mut out = Vec::new();
    for mut a in ann {
        a.ch_names.retain(|c| ch_names.contains(c));
        let dur = if a.duration.is_nan() { 0.0 } else { a.duration };
        let on = to_us(a.onset);
        let off = on + to_us(dur);
        if on > tmax || off < 0 {
            continue;
        }
        let (con, coff) = (on.max(0), off.min(tmax));
        if con != on || coff != off {
            a.duration = (coff - con) as f64 / 1e6;
        }
        // onsets come back from timedelta arithmetic: rounded to the microsecond
        a.onset = con as f64 / 1e6;
        out.push(a);
    }
    out
}

/// Header metadata and annotations of `mne.io.read_raw_edf(path, preload=True, encoding='latin1')`.
pub fn read_edf_info(path: &Path) -> Result<EdfInfo> {
    let file = std::fs::File::open(path).with_context(|| format!("open {:?}", path))?;
    let mmap = unsafe { memmap2::Mmap::map(&file)? };
    let buf: &[u8] = &mmap;
    let h = read_header(buf)?;
    let ns = h.labels.len();
    let recording = edf_str(&buf[88..168]);
    let date = edf_str(&buf[168..176]);
    let time = edf_str(&buf[176..184]);
    let meas_date = parse_meas_date(&recording, &date, &time);
    let is_tal = |l: &str| l == "EDF Annotations" || l == "BDF Annotations";
    let tal_idx: Vec<usize> = (0..ns).filter(|&i| is_tal(&h.labels[i])).collect();
    let sel: Vec<usize> = (0..ns).filter(|&i| !is_tal(&h.labels[i])).collect();
    let mut names: Vec<String> = sel.iter().map(|&i| h.labels[i].clone()).collect();
    unique_channel_names(&mut names);
    let stim: Vec<usize> = (0..sel.len()).filter(|&j| ["status", "trigger"].contains(&names[j].to_lowercase().as_str())).collect();
    let not_stim: Vec<usize> = (0..sel.len()).filter(|j| !stim.contains(j)).collect();
    let max_samp = sel.iter().map(|&i| h.n_samps[i]).max().unwrap_or(0);
    let sfreq_samp = if not_stim.is_empty() { max_samp } else { not_stim.iter().map(|&j| h.n_samps[sel[j]]).max().unwrap() };
    let sfreq = sfreq_samp as f64 * 1.0 / h.record_length;
    let n_times = h.n_records * max_samp;
    // prefiltering strings of every header channel
    let pre_off = 256 + ns * (16 + 80 + 8 + 8 * 4);
    let prefilt: Vec<String> = (0..ns)
        .map(|i| py_str_strip(&edf_str(&buf[pre_off + 80 * i..pre_off + 80 * (i + 1)])).to_string())
        .collect();
    let hp_all: Vec<String> = prefilt.iter().map(|p| parse_prefilter(p, "HP")).collect();
    let lp_all: Vec<String> = prefilt.iter().map(|p| parse_prefilter(p, "LP")).collect();
    let mut highpass = 0.0;
    let mut lowpass = sfreq / 2.0;
    if !not_stim.is_empty() {
        if let Some(v) = set_prefilter(&hp_all, &not_stim, true) {
            highpass = v;
        }
        if let Some(v) = set_prefilter(&lp_all, &not_stim, false) {
            lowpass = v;
        }
    }
    if lowpass.is_nan() || lowpass <= 0.0 {
        lowpass = sfreq / 2.0;
    }
    if highpass > lowpass {
        highpass = 0.0;
        lowpass = sfreq / 2.0;
    }
    let annotations = if tal_idx.is_empty() {
        vec![]
    } else {
        let tals = tal_bytes(buf, &h, &tal_idx);
        set_annotations(parse_tal(&tals, &names), &names, n_times, sfreq)
    };
    Ok(EdfInfo { meas_date, highpass, lowpass, sfreq, n_times, ch_names: names, annotations })
}
