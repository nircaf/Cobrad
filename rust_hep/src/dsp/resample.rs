//! Port of `mne.filter.resample(..., method='fft')` (`_resample_fft` + `cuda._fft_resample`).

use super::fft::{irfft, rfft};
use super::mne_filter::smart_pad;

fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Resample with `npad` given as an integer (`npad=0` is used by the EDF reader).
pub fn mne_resample_1d(x: &[f64], up: f64, down: f64, npad: usize, _pad: &str) -> Vec<f64> {
    resample_impl(x, up, down, [npad, npad])
}

/// Resample with `npad='auto'` (Raw.resample default), window='auto' (boxcar).
pub fn mne_resample_auto(x: &[f64], up: f64, down: f64) -> Vec<f64> {
    let x_len = x.len();
    let min_add = (x_len / 8).min(100) * 2;
    let total = 2usize.pow(((x_len + min_add) as f64).log2().ceil() as u32) - x_len;
    let npad = total / 2;
    let extra = total % 2;
    resample_impl(x, up, down, [npad, npad + extra])
}

fn resample_impl(x: &[f64], up: f64, down: f64, npads: [usize; 2]) -> Vec<f64> {
    let ratio = up / down;
    let x_len = x.len();
    let final_len = py_round(ratio * x_len as f64).max(1) as usize;
    if x_len == 0 {
        return vec![];
    }
    let orig_len = x_len + npads[0] + npads[1];
    let new_len = py_round(ratio * orig_len as f64).max(1) as usize;
    let rem0 = py_round(ratio * npads[0] as f64);
    let rem1 = new_len as i64 - final_len as i64 - rem0;
    // boxcar window: W = ones * new_len/orig_len, then symmetrised (no-op for constant W)
    let w = new_len as f64 / orig_len as f64;
    let xp = smart_pad(x, npads[0], npads[1]);
    let old_len = xp.len();
    let shorter = new_len < old_len;
    let use_len = if shorter { new_len } else { old_len };
    let mut xf = rfft(&xp, old_len);
    if use_len % 2 == 0 {
        let nyq = use_len / 2;
        if nyq < xf.len() {
            let f = if shorter { 2.0 } else { 0.5 };
            xf[nyq] *= f;
        }
    }
    let rfft_len_w = orig_len / 2 + 1;
    for (i, v) in xf.iter_mut().enumerate() {
        if i < rfft_len_w {
            *v *= w;
        }
    }
    let y = irfft(&xf, new_len);
    if rem0 > 0 || rem1 > 0 {
        let a = rem0.max(0) as usize;
        let b = (y.len() as i64 - rem1) as usize;
        y[a..b].to_vec()
    } else {
        y
    }
}

/// `_resample_stim_channels`
pub fn resample_stim(x: &[f64], up: f64, down: f64) -> Vec<f64> {
    let n = x.len();
    let ratio = up / down;
    let rn = py_round(n as f64 * ratio) as usize;
    let picks: Vec<usize> = (0..rn).map(|i| ((i as f64 / ratio) as usize).min(n - 1)).collect();
    (0..rn)
        .map(|i| {
            let a = picks[i];
            let b = if i + 1 < rn { picks[i + 1] } else { n };
            let win = &x[a..b.max(a)];
            win.iter().copied().find(|&v| v != 0.0).unwrap_or(x[a])
        })
        .collect()
}
