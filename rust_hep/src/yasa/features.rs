//! `yasa.SleepStaging.fit()` (yasa 0.6.5): per-epoch features, smoothing, normalisation,
//! temporal features, float32 downcast and sorted column names.

use super::ops::*;
use crate::dsp::mne_filter::filter_data_1d;
use crate::dsp::numeric::np_std;
use crate::dsp::scipy_signal::{trapz_dx, welch};
use crate::dsp::windows::get_window;
use anyhow::{bail, Result};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Eeg,
    Eog,
    Emg,
}

impl Kind {
    pub fn prefix(&self) -> &'static str {
        match self {
            Kind::Eeg => "eeg",
            Kind::Eog => "eog",
            Kind::Emg => "emg",
        }
    }
}

const BANDS: [(f64, f64, &str); 6] = [
    (0.4, 1.0, "sdelta"),
    (1.0, 4.0, "fdelta"),
    (4.0, 8.0, "theta"),
    (8.0, 12.0, "alpha"),
    (12.0, 16.0, "sigma"),
    (16.0, 30.0, "beta"),
];

/// One feature column before the float32 downcast.
#[derive(Clone, Debug)]
pub struct Column {
    pub name: String,
    pub values: Vec<f64>,
    /// integer dtype in pandas (num_zerocross) -> not downcast to float32
    pub is_int: bool,
}

/// Output of `fit()`: sorted columns, `values64` = before downcast, `values` = as LightGBM sees
/// them (float32-rounded floats converted back to f64, ints exact).
#[derive(Clone, Debug)]
pub struct Features {
    pub n_epochs: usize,
    pub names: Vec<String>,
    pub values64: Vec<Vec<f64>>,
    pub values: Vec<Vec<f64>>,
}

impl Features {
    pub fn column(&self, name: &str) -> Option<&[f64]> {
        self.names.iter().position(|n| n == name).map(|i| self.values[i].as_slice())
    }
}

/// `yasa.sliding_window(x, sf, window)` -> (times, epoch start indices, epoch len)
fn sliding_window(n: usize, sf: f64, window_sec: f64) -> Result<(Vec<f64>, usize, usize)> {
    if sf.fract() != 0.0 {
        bail!("sf must be a whole number");
    }
    let sf_i = sf as usize;
    let window = (window_sec * sf_i as f64) as usize;
    let step = window;
    if window >= n {
        bail!("Sliding window size may not exceed size of selected axis");
    }
    let n_ep = (n as f64 / step as f64 - window as f64 / step as f64 + 1.0).floor() as usize;
    let times: Vec<f64> = (0..n_ep).map(|i| i as f64 * (step as f64 / sf_i as f64)).collect();
    Ok((times, n_ep, window))
}

/// Per-channel features in yasa's dict order.
fn channel_features(x: &[f64], sf: f64, kind: Kind) -> Result<(Vec<Column>, Vec<f64>)> {
    let filt = filter_data_1d(x, sf, Some(0.4), Some(30.0))?;
    let (times, n_ep, win_len) = sliding_window(filt.len(), sf, 30.0)?;
    let nperseg = (5.0 * sf) as usize;
    let mut names: Vec<&str> = vec!["std", "iqr", "skew", "kurt", "nzc", "hmob", "hcomp"];
    if kind != Kind::Emg {
        names.extend(BANDS.iter().map(|b| b.2));
    }
    if kind == Kind::Eeg {
        names.extend(["dt", "ds", "db", "at"]);
    }
    names.extend(["abspow", "perm", "higuchi", "petrosian"]);
    let rows: Vec<Vec<f64>> = (0..n_ep)
        .into_par_iter()
        .map(|e| {
            let ep = &filt[e * win_len..(e + 1) * win_len];
            let mut r = Vec::with_capacity(names.len());
            r.push(np_std(ep, 1));
            r.push(iqr(ep));
            let (sk, ku) = skew_kurt(ep);
            r.push(sk);
            r.push(ku);
            r.push(num_zerocross(ep) as f64);
            let dx = diff(ep);
            let (mob, com) = hjorth(ep, &dx);
            r.push(mob);
            r.push(com);
            let (freqs, psd) = welch(ep, sf, "hamming", nperseg, "median");
            if kind != Kind::Emg {
                let good: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] >= 0.4 && freqs[i] <= 30.0).collect();
                let fg: Vec<f64> = good.iter().map(|&i| freqs[i]).collect();
                let pg: Vec<f64> = good.iter().map(|&i| psd[i]).collect();
                let res = fg[1] - fg[0];
                let total = simpson(&pg, res);
                let mut bp = [0.0f64; 6];
                for (j, &(b0, b1, _)) in BANDS.iter().enumerate() {
                    let sel: Vec<f64> = (0..fg.len()).filter(|&i| fg[i] >= b0 && fg[i] <= b1).map(|i| pg[i]).collect();
                    bp[j] = simpson(&sel, res) / total;
                }
                r.extend_from_slice(&bp);
                if kind == Kind::Eeg {
                    let delta = bp[0] + bp[1];
                    r.push(delta / bp[2]);
                    r.push(delta / bp[4]);
                    r.push(delta / bp[5]);
                    r.push(bp[3] / bp[2]);
                }
            }
            let broad: Vec<f64> = (0..freqs.len()).filter(|&i| freqs[i] >= 0.4 && freqs[i] <= 30.0).map(|i| psd[i]).collect();
            r.push(trapz_dx(&broad, freqs[1] - freqs[0]));
            r.push(perm_entropy3(ep));
            r.push(higuchi_fd(ep, 10));
            r.push(petrosian_fd(ep.len(), &dx));
            r
        })
        .collect();
    let cols = names
        .iter()
        .enumerate()
        .map(|(j, n)| Column {
            name: format!("{}_{}", kind.prefix(), n),
            values: rows.iter().map(|r| r[j]).collect(),
            is_int: *n == "nzc",
        })
        .collect();
    Ok((cols, times))
}

/// `SleepStaging.fit()` on data already picked/resampled/converted to µV (`data[i]` <-> `kinds[i]`).
pub fn compute_features(data: &[Vec<f64>], kinds: &[Kind], sf: f64) -> Result<Features> {
    let per: Vec<Result<(Vec<Column>, Vec<f64>)>> =
        data.par_iter().zip(kinds.par_iter()).map(|(x, &k)| channel_features(x, sf, k)).collect();
    let mut base: Vec<Column> = Vec::new();
    let mut times = Vec::new();
    for r in per {
        let (c, t) = r?;
        base.extend(c);
        times = t;
    }
    let n_ep = times.len();
    let tri = get_window("triang", 15, false);
    // rolling + robust_scale (each column independent)
    let derived: Vec<(Column, Column)> = base
        .par_iter()
        .map(|c| {
            let rc = robust_scale_column(&rolling_weighted_mean_centered(&c.values, &tri, 1));
            let rp = robust_scale_column(&rolling_mean_trailing(&c.values, 4, 1));
            (
                Column { name: format!("{}_c7min_norm", c.name), values: rc, is_int: false },
                Column { name: format!("{}_p2min_norm", c.name), values: rp, is_int: false },
            )
        })
        .collect();
    let mut all = base;
    for (a, b) in derived {
        all.push(a);
        all.push(b);
    }
    let last = times.last().copied().unwrap_or(f64::NAN);
    all.push(Column { name: "time_hour".into(), values: times.iter().map(|t| t / 3600.0).collect(), is_int: false });
    all.push(Column { name: "time_norm".into(), values: times.iter().map(|t| t / last).collect(), is_int: false });
    all.sort_by(|a, b| a.name.cmp(&b.name));
    let names = all.iter().map(|c| c.name.clone()).collect();
    let values = all
        .iter()
        .map(|c| if c.is_int { c.values.clone() } else { c.values.iter().map(|&v| v as f32 as f64).collect() })
        .collect();
    let values64 = all.into_iter().map(|c| c.values).collect();
    Ok(Features { n_epochs: n_ep, names, values64, values })
}
