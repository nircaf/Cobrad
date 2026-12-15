//! Port of PyPREP 0.9.0 `find_bad_by_ransac` (window-wise, matlab_strict=False).
//!
//! NOTE on reproducibility: `NoisyChannels(raw)` is created with `random_state=None` in
//! edf_cleaning.fix_bad_eeg_channels, i.e. Python draws the RANSAC channel subsets from numpy's
//! *global* RandomState, seeded from OS entropy -> the Python result is not deterministic.
//! This port uses a bit-exact MT19937 (`RandomState`) with an explicit seed, so it reproduces
//! Python exactly whenever Python's RNG is in the same state (e.g. `np.random.seed(seed)` /
//! `RandomState(seed)` before `find_all_bads`).

use super::interp::make_interpolation_matrix;
use super::np::{corr_pair, median_inplace, round_half_even};
use super::rng::RandomState;
use anyhow::{bail, Result};
use rayon::prelude::*;

/// `pyprep.utils._get_random_subset(x, size, rand_state)`
fn random_subset(x: &[usize], size: usize, rng: &mut RandomState) -> Vec<usize> {
    let mut remaining = x.to_vec();
    let vals = rng.rand(size);
    let mut out = Vec::with_capacity(size);
    for v in vals {
        let index = round_half_even(1.0 + (remaining.len() as f64 - 1.0) * v) as i64 - 1;
        let idx = if index < 0 { (remaining.len() as i64 + index) as usize } else { index as usize };
        out.push(remaining.remove(idx));
    }
    out
}

/// Returns (bad channel names, correlations [window][usable channel]).
pub fn find_bad_by_ransac(
    data: &[&[f64]],
    sample_rate: f64,
    labels: &[String],
    pos: &[[f64; 3]],
    exclude: &[String],
    rng: &mut RandomState,
) -> Result<(Vec<String>, Vec<Vec<f64>>)> {
    let n_samples_r = 50usize;
    let sample_prop = 0.25;
    let corr_thresh = 0.75;
    let frac_bad = 0.4;
    let corr_window_secs = 5.0;
    if pos.iter().any(|p| p.iter().any(|v| v.is_nan())) {
        bail!("Found NaN in channel positions. Did you supply a montage for the raw data?");
    }
    let good_idx: Vec<usize> = (0..labels.len()).filter(|&i| !exclude.contains(&labels[i])).collect();
    let n_good = good_idx.len();
    let pos_good: Vec<[f64; 3]> = good_idx.iter().map(|&i| pos[i]).collect();
    let n_chans = data.len();
    let n_pred = round_half_even(sample_prop * n_chans as f64) as usize;
    if n_pred <= 3 {
        bail!("OSError: Too few channels in the original data to reliably perform RANSAC(minimum 16 for a sample size of 25%).");
    } else if n_good < n_pred + 1 {
        bail!(
            "OSError: Too many noisy channels in the data to reliably perform RANSAC (only {} good channels remaining, need at least {}).",
            n_good,
            n_pred + 1
        );
    }
    let good_chans: Vec<usize> = (0..n_good).collect();
    let picks: Vec<Vec<usize>> = (0..n_samples_r).map(|_| random_subset(&good_chans, n_pred, rng)).collect();
    // interpolation matrices (n_good x n_pred) for each sample, columns = picks
    let mats: Vec<Vec<Vec<f64>>> = picks
        .par_iter()
        .map(|s| {
            let sub: Vec<[f64; 3]> = s.iter().map(|&k| pos_good[k]).collect();
            make_interpolation_matrix(&sub, &pos_good)
        })
        .collect();
    let corr_frames = corr_window_secs * sample_rate;
    let signal_frames = data[0].len() as f64;
    let win_count = {
        let n = ((signal_frames - corr_frames) / corr_frames).ceil();
        if n > 0.0 {
            n as usize
        } else {
            0
        }
    };
    let win = corr_frames as usize;
    let gdata: Vec<&[f64]> = good_idx.iter().map(|&i| data[i]).collect();
    let corr_good: Vec<Vec<f64>> = (0..win_count)
        .into_par_iter()
        .map(|w| {
            let (s, e) = (w * win, (w + 1) * win);
            // preds[(c * win + t) * n_samples_r + si]
            let mut preds = vec![0.0f64; win * n_good * n_samples_r];
            for (si, (m, pk)) in mats.iter().zip(picks.iter()).enumerate() {
                let cols: Vec<&[f64]> = pk.iter().map(|&g| &gdata[g][s..e]).collect();
                for c in 0..n_good {
                    let row = &m[c];
                    for t in 0..win {
                        let mut acc = 0.0;
                        for (k, col) in cols.iter().enumerate() {
                            acc += row[k] * col[t];
                        }
                        preds[(c * win + t) * n_samples_r + si] = acc;
                    }
                }
            }
            (0..n_good)
                .map(|c| {
                    let predicted: Vec<f64> = (0..win)
                        .map(|t| {
                            let o = (c * win + t) * n_samples_r;
                            let v = &mut preds[o..o + n_samples_r];
                            if v.iter().any(|x| x.is_nan()) {
                                f64::NAN
                            } else {
                                median_inplace(v)
                            }
                        })
                        .collect();
                    corr_pair(&gdata[c][s..e], &predicted)
                })
                .collect()
        })
        .collect();
    let mut corr = vec![vec![1.0; labels.len()]; win_count];
    for w in 0..win_count {
        for (k, &g) in good_idx.iter().enumerate() {
            corr[w][g] = corr_good[w][k];
        }
    }
    let mut bads = vec![];
    for i in 0..labels.len() {
        let c = (0..win_count).filter(|&w| corr[w][i] < corr_thresh).count();
        if (c as f64 / win_count as f64) > frac_bad {
            bads.push(labels[i].clone());
        }
    }
    Ok((bads, corr))
}
