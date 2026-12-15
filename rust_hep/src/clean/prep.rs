//! Port of PyPREP 0.9.0 `PrepPipeline(raw, prep_params, montage='standard_1020', ransac=False).fit()`
//! for an all-EEG Raw: line-noise removal + `Reference.perform_reference(max_iterations=4)`.

use super::interp::interpolate_bads_raw;
use super::linenoise::spectrum_fit_1d;
use super::montage::{set_montage, ChanPos};
use super::noisy::{find_all_bads, remove_trend, NoisyInput, NoisyResult};
use super::np::{nanmean_axis0, nanmedian_axis0};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::BTreeSet;

#[derive(Clone, Debug, Default)]
pub struct PrepReport {
    pub line_freqs: Vec<f64>,
    pub noisy_calls: Vec<NoisyResult>,
    pub robust_bad_all: Vec<String>,
    pub iterations: usize,
    pub interpolated_channels: Vec<String>,
    pub still_noisy_channels: Vec<String>,
    pub bad_before_interpolation: Vec<String>,
    /// EEG after line-noise removal (PrepPipeline.EEG)
    pub line_clean: Vec<Vec<f64>>,
}

pub struct PrepOut {
    pub data: Vec<Vec<f64>>,
    /// info['bads'] of prep.raw (= still noisy channels)
    pub bads: Vec<String>,
}

fn remove_reference(signal: &[Vec<f64>], reference: &[f64], index: &[usize]) -> Vec<Vec<f64>> {
    let mut out = signal.to_vec();
    for &i in index {
        out[i] = signal[i].iter().zip(reference).map(|(a, b)| a - b).collect();
    }
    out
}

fn rows_of<'a>(d: &'a [Vec<f64>], idx: &[usize]) -> Vec<&'a [f64]> {
    idx.iter().map(|&i| d[i].as_slice()).collect()
}

/// Runs the pipeline; any error corresponds to an exception raised by Python's `prep.fit()`
/// (or `PrepPipeline(...)`), which clean_mne_raw catches.
pub fn prep_pipeline(
    data: &[Vec<f64>],
    names: &[String],
    sfreq: f64,
    line_freqs: &[f64],
    report: &mut PrepReport,
) -> Result<PrepOut> {
    let n = names.len();
    let all_eeg = vec![true; n];
    // self.raw_eeg.set_montage(montage) -> on_missing='raise'
    let pos: ChanPos = set_montage(names, &all_eeg, None, true)?;
    report.line_freqs = line_freqs.to_vec();
    // ---- remove_line_noise
    let eeg: Vec<Vec<f64>> = if !line_freqs.is_empty() {
        let eeg_new = remove_trend(data, sfreq)?;
        let mut prof = super::noisy::Prof::new();
        let eeg_clean: Vec<Vec<f64>> = eeg_new.par_iter().map(|x| spectrum_fit_1d(x, sfreq, line_freqs)).collect();
        prof.tick("spectrum_fit");
        (0..n)
            .map(|i| {
                data[i].iter().zip(&eeg_new[i]).zip(&eeg_clean[i]).map(|((r, nw), c)| (r - nw) + c).collect()
            })
            .collect()
    } else {
        data.to_vec()
    };
    report.line_clean = eeg.clone();
    let all_idx: Vec<usize> = (0..n).collect();
    let noisy = |d: &[Vec<f64>], bads: &[String], detrend: bool, rep: &mut PrepReport| -> Result<NoisyResult> {
        let r = find_all_bads(
            &NoisyInput { data: d, names, sfreq, bads_manual: bads, pos: &pos.loc, do_detrend: detrend },
            false,
            None,
        )?;
        rep.noisy_calls.push(r.clone());
        Ok(r)
    };

    // ================= robust_reference
    let signal = remove_trend(&eeg, sfreq)?;
    let nd = noisy(&signal, &[], false, report)?;
    let mut unusable: BTreeSet<String> = BTreeSet::new();
    unusable.extend(nd.bad_by_nan.iter().cloned());
    unusable.extend(nd.bad_by_flat.iter().cloned());
    unusable.extend(nd.bad_by_snr.iter().cloned());
    let ref_idx: Vec<usize> = (0..n).filter(|&i| !unusable.contains(&names[i])).collect();
    // cumulative noisy dict (keys in get_bads order) + bad_all
    let keys = [
        "bad_by_nan",
        "bad_by_flat",
        "bad_by_deviation",
        "bad_by_hf_noise",
        "bad_by_correlation",
        "bad_by_SNR",
        "bad_by_dropout",
        "bad_by_psd",
        "bad_by_ransac",
        "bad_by_manual",
    ];
    let mut cum: Vec<BTreeSet<String>> = vec![BTreeSet::new(); keys.len()];
    cum[0].extend(nd.bad_by_nan.iter().cloned());
    cum[1].extend(nd.bad_by_flat.iter().cloned());
    let mut reference_signal = nanmedian_axis0(&rows_of(&signal, &ref_idx));
    let mut signal_tmp = remove_reference(&signal, &reference_signal, &ref_idx);
    let mut raw_tmp_data: Vec<Vec<f64>>;
    let mut raw_tmp_bads: Vec<String> = vec![];
    let mut iterations = 0usize;
    let mut previous: BTreeSet<String> = BTreeSet::new();
    let max_iterations = 4usize;
    let bad_all: BTreeSet<String>;
    loop {
        raw_tmp_data = signal_tmp.clone();
        let nn = noisy(&raw_tmp_data, &raw_tmp_bads, false, report)?;
        let mut bad_chans: BTreeSet<String> = BTreeSet::new();
        for (k, (key, list)) in nn.as_pairs().into_iter().enumerate() {
            cum[k].extend(list.iter().cloned());
            if key != "bad_by_SNR" {
                bad_chans.extend(cum[k].iter().cloned());
            }
        }
        // noisy['bad_by_manual'] = self.bads_manual (= [])
        cum[9].clear();
        if (iterations > 1 && (bad_chans.is_empty() || bad_chans == previous)) || iterations > max_iterations {
            bad_all = bad_chans;
            break;
        }
        previous = bad_chans.clone();
        if n - bad_chans.len() < 2 || n < bad_chans.len() {
            bail!("RobustReference:TooManyBad Could not perform a robust reference -- not enough good channels");
        }
        if !bad_chans.is_empty() {
            raw_tmp_data = signal.clone();
            raw_tmp_bads = bad_chans.iter().cloned().collect();
            let did = interpolate_bads_raw(&mut raw_tmp_data, names, &all_eeg, &raw_tmp_bads, &pos)?;
            if did {
                raw_tmp_bads.clear(); // reset_bads=True
            }
        }
        reference_signal = nanmean_axis0(&rows_of(&raw_tmp_data, &ref_idx));
        signal_tmp = remove_reference(&signal, &reference_signal, &ref_idx);
        iterations += 1;
    }
    report.iterations = iterations;
    report.robust_bad_all = bad_all.iter().cloned().collect();

    // ================= perform_reference
    let mut dummy = eeg.clone();
    let dummy_bads: Vec<String> = bad_all.iter().cloned().collect();
    if !dummy_bads.is_empty() {
        interpolate_bads_raw(&mut dummy, names, &all_eeg, &dummy_bads, &pos)?;
    }
    let ref_sig = nanmean_axis0(&rows_of(&dummy, &all_idx));
    drop(dummy);
    let eeg_ref = remove_reference(&eeg, &ref_sig, &all_idx);
    let nd2 = noisy(&eeg_ref, &[], true, report)?;
    let before: BTreeSet<String> = nd2.all();
    report.bad_before_interpolation = before.iter().cloned().collect();
    let mut bad_channels: BTreeSet<String> = before.clone();
    bad_channels.extend(unusable.iter().cloned());
    // ---- interpolate_bads
    let mut raw_data = eeg_ref;
    let mut raw_bads: Vec<String> = bad_channels.iter().cloned().collect();
    if !raw_bads.is_empty() {
        let did = interpolate_bads_raw(&mut raw_data, names, &all_eeg, &raw_bads, &pos)?;
        if did {
            raw_bads.clear();
        }
    }
    report.interpolated_channels = bad_channels.iter().cloned().collect();
    let ref_corr = nanmean_axis0(&rows_of(&raw_data, &all_idx));
    let raw_data = remove_reference(&raw_data, &ref_corr, &all_idx);
    let nd3 = noisy(&raw_data, &raw_bads, true, report)?;
    let still: Vec<String> = nd3.all().into_iter().collect();
    report.still_noisy_channels = still.clone();
    Ok(PrepOut { data: raw_data, bads: still })
}
