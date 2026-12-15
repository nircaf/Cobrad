//! Port of PyPREP 0.9.0 `NoisyChannels` (find_noisy_channels.py) + `removeTrend` + `_filter_design`.

use super::np::*;
use super::psd::psd_welch;
use super::ransac::find_bad_by_ransac;
use super::rng::RandomState;
use crate::dsp::mne_filter;
use anyhow::Result;
use rayon::prelude::*;
use std::collections::BTreeSet;

/// `pyprep.removeTrend.removeTrend(EEG, sfreq)` (default 'high pass', 1 Hz, matlab_strict=False):
/// `mne.filter.filter_data(EEG, sfreq, l_freq=1, h_freq=None)` on all rows.
pub fn remove_trend(data: &[Vec<f64>], sfreq: f64) -> Result<Vec<Vec<f64>>> {
    let mut out = data.to_vec();
    if out.is_empty() {
        return Ok(out);
    }
    let h = mne_filter::create_filter(sfreq, Some(1.0), None, out[0].len())?;
    let picks: Vec<usize> = (0..out.len()).collect();
    mne_filter::apply_fir_parallel(&mut out, &picks, &h);
    Ok(out)
}

/// scipy.interpolate.PchipInterpolator(x, y)(xi) for strictly increasing x.
fn pchip(x: &[f64], y: &[f64], xi: &[f64]) -> Vec<f64> {
    let n = x.len();
    let h: Vec<f64> = (0..n - 1).map(|k| x[k + 1] - x[k]).collect();
    let m: Vec<f64> = (0..n - 1).map(|k| (y[k + 1] - y[k]) / h[k]).collect();
    let sign = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
    let mut d = vec![0.0; n];
    if n == 2 {
        d[0] = m[0];
        d[1] = m[0];
    } else {
        for k in 1..n - 1 {
            let (mk0, mk1) = (m[k - 1], m[k]);
            let cond = sign(mk1) != sign(mk0) || mk1 == 0.0 || mk0 == 0.0;
            if cond {
                d[k] = 0.0;
            } else {
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                let whmean = (w1 / mk0 + w2 / mk1) / (w1 + w2);
                d[k] = 1.0 / whmean;
            }
        }
        let edge = |h0: f64, h1: f64, m0: f64, m1: f64| {
            let mut dd = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
            if sign(dd) != sign(m0) {
                dd = 0.0;
            } else if sign(m0) != sign(m1) && dd.abs() > 3.0 * m0.abs() {
                dd = 3.0 * m0;
            }
            dd
        };
        d[0] = edge(h[0], h[1], m[0], m[1]);
        d[n - 1] = edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
    }
    // CubicHermiteSpline -> PPoly coefficients
    let coefs: Vec<[f64; 4]> = (0..n - 1)
        .map(|k| {
            let slope = (y[k + 1] - y[k]) / h[k];
            let t = (d[k] + d[k + 1] - 2.0 * slope) / h[k];
            [t / h[k], (slope - d[k]) / h[k] - t, d[k], y[k]]
        })
        .collect();
    xi.iter()
        .map(|&v| {
            // interval: x[k] <= v < x[k+1], last interval closed
            let mut k = x.partition_point(|&b| b <= v);
            k = k.saturating_sub(1).min(n - 2);
            let s = v - x[k];
            let c = &coefs[k];
            let mut res = 0.0;
            let mut z = 1.0;
            for kp in 0..4 {
                res += c[3 - kp] * z * 1.0;
                if kp < 3 {
                    z *= s;
                }
            }
            res
        })
        .collect()
}

/// `pyprep.utils._filter_design(N_order=100, amp=[1,1,0,0], freq=[0, 90/sr, 100/sr, 1])`.
pub fn filter_design(sample_rate: f64) -> Vec<f64> {
    use rustfft::num_complex::Complex64;
    let n_order = 100usize;
    let nfft = 512.0f64; // max(512, 2**ceil(log2(100)))
    let freq = [0.0, 90.0 / sample_rate, 100.0 / sample_rate, 1.0];
    let amp = [1.0, 1.0, 0.0, 0.0];
    let hamming: Vec<f64> = (0..=n_order)
        .map(|i| 0.54 - 0.46 * ((2.0 * std::f64::consts::PI * i as f64) / n_order as f64).cos())
        .collect();
    let xs: Vec<f64> = freq.iter().map(|f| (nfft * f).round_ties_even()).collect();
    let grid: Vec<f64> = (0..=512).map(|i| i as f64).collect();
    let fr = pchip(&xs, &amp, &grid);
    // -(0.5 * N) * 1j * pi  -> imaginary part b; phase_k = (b * k) / nfft
    let b = -(0.5 * n_order as f64) * std::f64::consts::PI;
    let spec: Vec<Complex64> = fr
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            let ph = (b * k as f64) / nfft;
            Complex64::new(p * ph.cos(), p * ph.sin())
        })
        .collect();
    let mut full: Vec<Complex64> = spec.clone();
    for k in (1..=511).rev() {
        full.push(spec[k].conj());
    }
    let n = full.len();
    let mut planner = rustfft::FftPlanner::<f64>::new();
    planner.plan_fft_inverse(n).process(&mut full);
    (0..=n_order).map(|i| (full[i].re / n as f64) * hamming[i]).collect()
}

/// scipy.signal.filtfilt(b, 1, x) for an FIR `b` (padtype='odd', padlen=3*len(b)); lfilter's
/// FIR path is `np.convolve(b, x)` with `zi` added afterwards.
pub fn fir_filtfilt(b: &[f64], x: &[f64]) -> Vec<f64> {
    let nb = b.len();
    let padlen = 3 * nb;
    let n = x.len();
    assert!(n > padlen, "The length of the input vector x must be greater than padlen");
    let mut ext = Vec::with_capacity(n + 2 * padlen);
    for i in (1..=padlen).rev() {
        ext.push(2.0 * x[0] - x[i]);
    }
    ext.extend_from_slice(x);
    for i in 0..padlen {
        ext.push(2.0 * x[n - 1] - x[n - 2 - i]);
    }
    // lfilter_zi for FIR: zi[k] = sum_{j>k} b[j]
    let mut zi = vec![0.0; nb - 1];
    zi[nb - 2] = b[nb - 1];
    for k in (0..nb - 2).rev() {
        zi[k] = b[k + 1] + zi[k + 1];
    }
    let fir = |sig: &[f64], z0: f64| -> Vec<f64> {
        let m = sig.len();
        let mut y = vec![0.0; m];
        for t in 0..m {
            let kmax = t.min(nb - 1);
            let mut s = 0.0;
            // ascending input index (descending tap index) like np.correlate
            for k in (0..=kmax).rev() {
                s += sig[t - k] * b[k];
            }
            y[t] = s;
        }
        for k in 0..nb - 1 {
            y[k] += zi[k] * z0;
        }
        y
    };
    let y = fir(&ext, ext[0]);
    let yr: Vec<f64> = y.iter().rev().copied().collect();
    let y2 = fir(&yr, yr[0]);
    let out: Vec<f64> = y2.iter().rev().copied().collect();
    out[padlen..padlen + n].to_vec()
}

#[derive(Clone, Debug, Default)]
pub struct NoisyResult {
    pub ch_names: Vec<String>,
    pub usable: Vec<bool>,
    pub bad_by_nan: Vec<String>,
    pub bad_by_flat: Vec<String>,
    pub bad_by_deviation: Vec<String>,
    pub bad_by_hf_noise: Vec<String>,
    pub bad_by_correlation: Vec<String>,
    pub bad_by_snr: Vec<String>,
    pub bad_by_dropout: Vec<String>,
    pub bad_by_psd: Vec<String>,
    pub bad_by_ransac: Vec<String>,
    pub bad_by_manual: Vec<String>,
    pub deviation_z: Vec<f64>,
    pub hf_z: Vec<f64>,
    pub corr_bad_frac: Vec<f64>,
    pub psd_z: Vec<f64>,
    pub ransac_frac: Option<Vec<f64>>,
}

impl NoisyResult {
    /// `get_bads()` as a set.
    pub fn all(&self) -> BTreeSet<String> {
        let mut s = BTreeSet::new();
        for l in [
            &self.bad_by_nan,
            &self.bad_by_flat,
            &self.bad_by_deviation,
            &self.bad_by_hf_noise,
            &self.bad_by_correlation,
            &self.bad_by_snr,
            &self.bad_by_dropout,
            &self.bad_by_psd,
            &self.bad_by_ransac,
            &self.bad_by_manual,
        ] {
            s.extend(l.iter().cloned());
        }
        s
    }
    /// (name, list) pairs in get_bads(as_dict=True) key order (without bad_all).
    pub fn as_pairs(&self) -> Vec<(&'static str, &Vec<String>)> {
        vec![
            ("bad_by_nan", &self.bad_by_nan),
            ("bad_by_flat", &self.bad_by_flat),
            ("bad_by_deviation", &self.bad_by_deviation),
            ("bad_by_hf_noise", &self.bad_by_hf_noise),
            ("bad_by_correlation", &self.bad_by_correlation),
            ("bad_by_SNR", &self.bad_by_snr),
            ("bad_by_dropout", &self.bad_by_dropout),
            ("bad_by_psd", &self.bad_by_psd),
            ("bad_by_ransac", &self.bad_by_ransac),
            ("bad_by_manual", &self.bad_by_manual),
        ]
    }
}

fn names_where(names: &[String], mask: &[bool]) -> Vec<String> {
    names.iter().zip(mask).filter(|(_, m)| **m).map(|(n, _)| n.clone()).collect()
}

pub struct NoisyInput<'a> {
    pub data: &'a [Vec<f64>],
    pub names: &'a [String],
    pub sfreq: f64,
    /// raw.info['bads'] (+ bad_by_manual)
    pub bads_manual: &'a [String],
    /// head-frame positions of every channel (needed by RANSAC only)
    pub pos: &'a [[f64; 3]],
    pub do_detrend: bool,
}

/// `NoisyChannels(raw, do_detrend, random_state).find_all_bads(ransac=ransac)`.
/// `rng` is used only when `ransac` is true.
pub fn find_all_bads(inp: &NoisyInput, ransac: bool, rng: Option<&mut RandomState>) -> Result<NoisyResult> {
    let names = inp.names;
    let n_orig = names.len();
    let sr = inp.sfreq;
    let detrended;
    let raw_data: &[Vec<f64>] = if inp.do_detrend {
        detrended = remove_trend(inp.data, sr)?;
        &detrended
    } else {
        inp.data
    };
    let mut r = NoisyResult { ch_names: names.to_vec(), ..Default::default() };
    let manual: BTreeSet<String> = inp.bads_manual.iter().cloned().collect();
    r.bad_by_manual = manual.iter().cloned().collect();

    let mut prof = Prof::new();
    // ---- find_bad_by_nan_flat
    let nan_mask: Vec<bool> = raw_data.iter().map(|x| np_sum(x).is_nan()).collect();
    let flat_mask: Vec<bool> = raw_data.par_iter().map(|x| mad(x) < 1e-15 || np_std(x, 0) < 1e-15).collect();
    r.bad_by_nan = names_where(names, &nan_mask);
    r.bad_by_flat = names_where(names, &flat_mask);
    let usable: Vec<bool> = (0..n_orig)
        .map(|i| !(manual.contains(&names[i]) || nan_mask[i] || flat_mask[i]))
        .collect();
    r.usable = usable.clone();
    let uidx: Vec<usize> = (0..n_orig).filter(|&i| usable[i]).collect();
    let eeg: Vec<&[f64]> = uidx.iter().map(|&i| raw_data[i].as_slice()).collect();
    let n_samples = raw_data[0].len();

    // ---- EEGFiltered
    prof.tick("before EEGFiltered");
    let filtered: Vec<Vec<f64>> = if sr <= 100.0 {
        eeg.iter().map(|x| x.to_vec()).collect()
    } else {
        let k = filter_design(sr);
        eeg.par_iter().map(|x| fir_filtfilt(&k, x)).collect()
    };
    let filt: Vec<&[f64]> = filtered.iter().map(|v| v.as_slice()).collect();

    // ---- deviation
    prof.tick("before deviation");
    const IQR_TO_SD: f64 = 0.7413;
    let chan_amp: Vec<f64> = eeg.par_iter().map(|x| mat_iqr(x) * IQR_TO_SD).collect();
    let amp_sd = mat_iqr(&chan_amp) * IQR_TO_SD;
    let amp_median = nanmedian(&chan_amp);
    let mut dev_z = vec![0.0; n_orig];
    for (k, &i) in uidx.iter().enumerate() {
        dev_z[i] = (chan_amp[k] - amp_median) / amp_sd;
    }
    let dev_mask: Vec<bool> = dev_z.iter().map(|z| z.is_nan() || z.abs() > 5.0).collect();
    r.bad_by_deviation = names_where(names, &dev_mask);
    r.deviation_z = dev_z;

    // ---- HF noise
    prof.tick("before HF noise");
    const MAD_TO_SD: f64 = 1.4826;
    let mut hf_z = vec![0.0; n_orig];
    if sr > 100.0 {
        let noisiness: Vec<f64> = (0..eeg.len())
            .into_par_iter()
            .map(|k| {
                let diff: Vec<f64> = eeg[k].iter().zip(filt[k]).map(|(a, b)| a - b).collect();
                mad(&diff) / mad(filt[k])
            })
            .collect();
        let nmed = nanmedian(&noisiness);
        let dev: Vec<f64> = noisiness.iter().map(|v| (v - nmed).abs()).collect();
        let nsd = np_median(&dev) * MAD_TO_SD;
        for (k, &i) in uidx.iter().enumerate() {
            hf_z[i] = (noisiness[k] - nmed) / nsd;
        }
    }
    let hf_mask: Vec<bool> = hf_z.iter().map(|z| z.is_nan() || *z > 5.0).collect();
    r.bad_by_hf_noise = names_where(names, &hf_mask);
    r.hf_z = hf_z;

    // ---- correlation (+ dropout)
    prof.tick("before correlation (+ dropout)");
    let win = (1.0 * sr) as usize;
    let win_count = if n_samples > win + 1 { (n_samples - win - 1 + win - 1) / win } else { 0 };
    let per_win: Vec<(Vec<f64>, Vec<bool>)> = (0..win_count)
        .into_par_iter()
        .map(|w| {
            let (s, e) = (w * win, (w + 1) * win);
            let mut maxc = vec![1.0; n_orig];
            let mut drop = vec![false; n_orig];
            let amps: Vec<f64> = filt.iter().map(|f| mad(&f[s..e])).collect();
            let mut keep_rows: Vec<&[f64]> = vec![];
            let mut keep_ch: Vec<usize> = vec![];
            for (k, &i) in uidx.iter().enumerate() {
                if amps[k] == 0.0 {
                    drop[i] = true;
                }
                if amps[k] > 0.0 {
                    keep_rows.push(&filt[k][s..e]);
                    keep_ch.push(i);
                }
            }
            if !keep_rows.is_empty() {
                let c = corrcoef(&keep_rows);
                let m = keep_rows.len();
                for j in 0..m {
                    let col: Vec<f64> = (0..m).map(|i| (c[i][j] - if i == j { c[j][j] } else { 0.0 }).abs()).collect();
                    maxc[keep_ch[j]] = mat_quantile(&col, 0.98);
                }
            }
            for i in 0..n_orig {
                if drop[i] {
                    maxc[i] = 0.0;
                }
            }
            (maxc, drop)
        })
        .collect();
    let mut corr_frac = vec![0.0; n_orig];
    let mut drop_frac = vec![0.0; n_orig];
    for i in 0..n_orig {
        let mut a = 0.0;
        let mut d = 0.0;
        for (mc, dr) in &per_win {
            if mc[i] < 0.4 {
                a += 1.0;
            }
            if dr[i] {
                d += 1.0;
            }
        }
        corr_frac[i] = a / win_count as f64;
        drop_frac[i] = d / win_count as f64;
    }
    r.bad_by_correlation = names_where(names, &corr_frac.iter().map(|f| *f > 0.01).collect::<Vec<_>>());
    r.bad_by_dropout = names_where(names, &drop_frac.iter().map(|f| *f > 0.01).collect::<Vec<_>>());
    r.corr_bad_frac = corr_frac;

    // ---- SNR
    prof.tick("before SNR");
    let hf: BTreeSet<&String> = r.bad_by_hf_noise.iter().collect();
    r.bad_by_snr = r.bad_by_correlation.iter().filter(|c| hf.contains(c)).cloned().collect();

    // ---- PSD
    prof.tick("before PSD");
    {
        let (freqs, psd) = psd_welch(&filt, sr, 1.0, 45.0);
        let lo: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] >= 1.0 && freqs[i] < 15.0).collect();
        let mid: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] >= 15.0 && freqs[i] < 30.0).collect();
        let high: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] >= 30.0 && freqs[i] <= 45.0).collect();
        let band = |p: &Vec<f64>, idx: &[usize]| {
            let v: Vec<f64> = idx.iter().map(|&i| 10.0 * p[i].log10()).collect();
            np_sum(&v)
        };
        let bl: Vec<f64> = psd.iter().map(|p| band(p, &lo)).collect();
        let bm: Vec<f64> = psd.iter().map(|p| band(p, &mid)).collect();
        let bh: Vec<f64> = psd.iter().map(|p| band(p, &high)).collect();
        let rz = |v: &[f64]| -> Vec<f64> {
            let med = np_median(v);
            let sd = mad(v) * MAD_TO_SD;
            if sd > 0.0 {
                v.iter().map(|x| (x - med) / sd).collect()
            } else {
                vec![0.0; v.len()]
            }
        };
        let (zl, zm, zh) = (rz(&bl), rz(&bm), rz(&bh));
        let mut mask = vec![false; n_orig];
        let mut psd_z = vec![0.0; n_orig];
        for (k, &i) in uidx.iter().enumerate() {
            mask[i] = zl[k] > 3.0 || zm[k] > 3.0 || zh[k] > 3.0 || bh[k] > bl[k];
            psd_z[i] = zl[k].abs().max(zm[k].abs().max(zh[k].abs()));
        }
        r.bad_by_psd = names_where(names, &mask);
        r.psd_z = psd_z;
    }

    // ---- RANSAC
    prof.tick("before RANSAC");
    if ransac {
        let mut exclude: Vec<String> = r.bad_by_correlation.clone();
        exclude.extend(r.bad_by_deviation.iter().cloned());
        exclude.extend(r.bad_by_dropout.iter().cloned());
        let unames: Vec<String> = uidx.iter().map(|&i| names[i].clone()).collect();
        let upos: Vec<[f64; 3]> = uidx.iter().map(|&i| inp.pos[i]).collect();
        let rng = rng.expect("RANSAC needs an RNG");
        let (bads, corr) = find_bad_by_ransac(&filt, sr, &unames, &upos, &exclude, rng)?;
        r.bad_by_ransac = bads;
        let nwin = corr.len();
        let mut frac = vec![0.0; n_orig];
        for (k, &i) in uidx.iter().enumerate() {
            let c = corr.iter().filter(|row| row[k] < 0.75).count();
            frac[i] = c as f64 / nwin as f64;
        }
        r.ransac_frac = Some(frac);
    }
    prof.tick("end (RANSAC or PSD)");
    Ok(r)
}

/// Sub-stage timer printed to stderr when COBRAD_CLEAN_PROFILE is set (development aid).
pub(crate) struct Prof {
    on: bool,
    t: std::time::Instant,
}
impl Prof {
    pub(crate) fn new() -> Prof {
        Prof { on: std::env::var_os("COBRAD_CLEAN_PROFILE").is_some(), t: std::time::Instant::now() }
    }
    pub(crate) fn tick(&mut self, what: &str) {
        if self.on {
            eprintln!("[profile] {what}: {:.3}s", self.t.elapsed().as_secs_f64());
            self.t = std::time::Instant::now();
        }
    }
}
