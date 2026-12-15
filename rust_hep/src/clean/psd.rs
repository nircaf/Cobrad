//! `raw.compute_psd(method='welch')` defaults (n_fft=2048, n_overlap=0, hamming, remove_dc=True,
//! average='mean') as MNE runs it through `scipy.signal.spectrogram`.

use crate::dsp::fft::rfft;
use crate::dsp::numeric::{np_mean, np_sum};
use crate::dsp::windows::get_window;

/// Returns (freqs within [fmin, fmax], psd per row).
pub fn psd_welch(rows: &[&[f64]], sfreq: f64, fmin: f64, fmax: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n_times = rows[0].len();
    let n_fft = 2048usize;
    assert!(n_times >= n_fft, "n_fft is not allowed to be > n_times");
    let nf = n_fft / 2 + 1;
    let all_freqs: Vec<f64> = (0..nf).map(|i| i as f64 * (sfreq / n_fft as f64)).collect();
    let sel: Vec<usize> = (0..nf).filter(|&i| all_freqs[i] >= fmin && all_freqs[i] <= fmax).collect();
    let (lo, hi) = (sel[0], *sel.last().unwrap() + 1);
    let freqs = all_freqs[lo..hi].to_vec();
    let win = get_window("hamming", n_fft, true);
    let w2: Vec<f64> = win.iter().map(|w| w * w).collect();
    let scale = 1.0 / (sfreq * np_sum(&w2));
    let n_seg = 1 + (n_times - n_fft) / n_fft;
    use rayon::prelude::*;
    let psd = rows
        .par_iter()
        .map(|x| {
            let mut acc = vec![0.0; hi - lo];
            let mut seg = vec![0.0; n_fft];
            for s in 0..n_seg {
                let chunk = &x[s * n_fft..(s + 1) * n_fft];
                let m = np_mean(chunk);
                for i in 0..n_fft {
                    seg[i] = win[i] * (chunk[i] - m);
                }
                let xf = rfft(&seg, n_fft);
                for f in lo..hi {
                    let c = xf[f];
                    let mut v = (c.re * c.re + c.im * c.im) * scale;
                    if f > 0 && f < nf - 1 {
                        v *= 2.0;
                    }
                    if s == 0 {
                        acc[f - lo] = v;
                    } else {
                        acc[f - lo] += v;
                    }
                }
            }
            acc.iter().map(|v| v / n_seg as f64).collect()
        })
        .collect();
    (freqs, psd)
}
