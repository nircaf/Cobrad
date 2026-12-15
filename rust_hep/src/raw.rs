//! In-memory equivalent of an `mne.io.Raw` object (preloaded, float64, volts).

use crate::dsp::{mne_filter, resample};
use anyhow::{bail, Result};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ChType {
    Eeg,
    Ecg,
    Eog,
    Emg,
    Misc,
    Stim,
}

impl ChType {
    pub fn as_str(&self) -> &'static str {
        match self {
            ChType::Eeg => "eeg",
            ChType::Ecg => "ecg",
            ChType::Eog => "eog",
            ChType::Emg => "emg",
            ChType::Misc => "misc",
            ChType::Stim => "stim",
        }
    }
    /// MNE "data" channel types (picks=None for filter / notch / psd). Only EEG among ours.
    pub fn is_data(&self) -> bool {
        matches!(self, ChType::Eeg)
    }
}

#[derive(Clone, Debug)]
pub struct Raw {
    pub data: Vec<Vec<f64>>,
    pub ch_names: Vec<String>,
    pub ch_types: Vec<ChType>,
    pub sfreq: f64,
}

impl Raw {
    pub fn n_times(&self) -> usize {
        self.data.first().map(|d| d.len()).unwrap_or(0)
    }
    pub fn n_channels(&self) -> usize {
        self.data.len()
    }
    pub fn idx(&self, name: &str) -> Option<usize> {
        self.ch_names.iter().position(|c| c == name)
    }
    /// `raw.times[-1]`
    pub fn last_time(&self) -> f64 {
        if self.n_times() == 0 {
            0.0
        } else {
            (self.n_times() - 1) as f64 / self.sfreq
        }
    }
    pub fn picks_of(&self, t: ChType) -> Vec<usize> {
        (0..self.n_channels()).filter(|&i| self.ch_types[i] == t).collect()
    }
    pub fn data_picks(&self) -> Vec<usize> {
        (0..self.n_channels()).filter(|&i| self.ch_types[i].is_data()).collect()
    }

    pub fn pick(&self, idx: &[usize]) -> Raw {
        Raw {
            data: idx.iter().map(|&i| self.data[i].clone()).collect(),
            ch_names: idx.iter().map(|&i| self.ch_names[i].clone()).collect(),
            ch_types: idx.iter().map(|&i| self.ch_types[i]).collect(),
            sfreq: self.sfreq,
        }
    }

    pub fn drop_channels(&mut self, names: &[String]) {
        let keep: Vec<usize> = (0..self.n_channels()).filter(|&i| !names.contains(&self.ch_names[i])).collect();
        *self = self.pick(&keep);
    }

    pub fn rename(&mut self, from: &str, to: &str) {
        if let Some(i) = self.idx(from) {
            self.ch_names[i] = to.to_string();
        }
    }

    /// `raw.crop(tmin, tmax)` with include_tmax=True (MNE `_time_mask` semantics, errors included).
    pub fn crop(&self, tmin: f64, tmax: f64) -> Result<Raw> {
        let sf = self.sfreq;
        let max_time = (self.n_times() as f64 - 1.0) / sf;
        if tmin > tmax {
            bail!("tmin ({tmin}) must be less than tmax ({tmax})");
        }
        if tmin < 0.0 {
            bail!("tmin ({tmin}) must be >= 0");
        }
        if tmax > max_time {
            bail!("tmax ({tmax}) must be less than or equal to the max time ({max_time:.4} s)");
        }
        let lo = (tmin * sf).round_ties_even() / sf - 0.5 / sf;
        let mut hi = (tmax * sf).round_ties_even() / sf;
        hi += 0.5 / sf;
        let n = self.n_times();
        let mut smin = None;
        let mut smax = None;
        for i in 0..n {
            let t = i as f64 / sf;
            if t >= lo && t <= hi {
                if smin.is_none() {
                    smin = Some(i);
                }
                smax = Some(i);
            }
        }
        let (a, b) = match (smin, smax) {
            (Some(a), Some(b)) => (a, b),
            _ => bail!("No samples remain when using tmin={tmin} and tmax={tmax}"),
        };
        Ok(Raw {
            data: self.data.iter().map(|d| d[a..=b].to_vec()).collect(),
            ch_names: self.ch_names.clone(),
            ch_types: self.ch_types.clone(),
            sfreq: sf,
        })
    }

    /// `raw.resample(sfreq)` (npad='auto', window='auto', method='fft'); all channels.
    pub fn resample(&mut self, new_sfreq: f64) {
        let o = self.sfreq;
        if (new_sfreq - o).abs() <= 1e-6 * o.abs().max(new_sfreq.abs()) {
            // _check_resamp_noop: np.isclose(sfreq, o_sfreq, rtol=1e-6, atol=0)
            if (new_sfreq - o).abs() <= 1e-6 * o.abs() {
                return;
            }
        }
        let stim: Vec<bool> = self.ch_types.iter().map(|t| *t == ChType::Stim).collect();
        let n_old = self.n_times();
        let new_data: Vec<Vec<f64>> = self
            .data
            .par_iter()
            .zip(stim.par_iter())
            .map(|(x, &is_stim)| {
                if is_stim {
                    resample::resample_stim(x, new_sfreq, o)
                } else {
                    resample::mne_resample_auto(x, new_sfreq, o)
                }
            })
            .collect();
        let _ = n_old;
        self.data = new_data;
        self.sfreq = new_sfreq;
    }

    /// `raw.filter(l_freq, h_freq, picks=picks)` with FIR defaults (firwin, hamming, zero phase).
    pub fn filter(&mut self, l_freq: Option<f64>, h_freq: Option<f64>, picks: Option<&[usize]>) -> Result<()> {
        let picks: Vec<usize> = match picks {
            Some(p) => p.to_vec(),
            None => self.data_picks(),
        };
        if picks.is_empty() {
            return Ok(());
        }
        let h = mne_filter::create_filter(self.sfreq, l_freq, h_freq, self.n_times())?;
        mne_filter::apply_fir_parallel(&mut self.data, &picks, &h);
        Ok(())
    }

    /// `raw.notch_filter(freqs, picks=picks)` (method='fir').
    pub fn notch_filter(&mut self, freqs: &[f64], picks: Option<&[usize]>) -> Result<()> {
        let picks: Vec<usize> = match picks {
            Some(p) => p.to_vec(),
            None => self.data_picks(),
        };
        if picks.is_empty() || freqs.is_empty() {
            return Ok(());
        }
        let h = mne_filter::create_notch(self.sfreq, freqs, self.n_times())?;
        mne_filter::apply_fir_parallel(&mut self.data, &picks, &h);
        Ok(())
    }

    /// Append a channel (like `add_channels`).
    pub fn add_channel(&mut self, name: &str, t: ChType, data: Vec<f64>) {
        self.ch_names.push(name.to_string());
        self.ch_types.push(t);
        self.data.push(data);
    }
}

/// `np.arange(start, stop, step)` for floats (length = ceil((stop-start)/step)).
pub fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil();
    if !(n > 0.0) {
        return vec![];
    }
    (0..n as usize).map(|i| start + i as f64 * step).collect()
}
