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
