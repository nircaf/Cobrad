//! Port of wfdb 6.3 `wfdb.processing.xqrs_detect` (class XQRS, default Conf, learn=True)
//! and `wfdb.processing.correct_peaks`.

use super::ecg::filtfilt_checked;
use super::npops::{cmul_arr, ddot, filtfilt_fir, np_convolve, np_correlate_valid};
use crate::dsp::numeric::{np_mean, np_sum};
use super::npops::butter_exact as butter;
use anyhow::{bail, Result};
use rustfft::num_complex::Complex64;

/// `wfdb.processing.qrs.ricker(points, a)` (copy of the removed scipy.signal.ricker).
pub fn ricker(points: usize, a: f64) -> Vec<f64> {
    let big_a = 2.0 / ((3.0 * a).sqrt() * std::f64::consts::PI.powf(0.25));
    let wsq = a * a;
    let c = (points as f64 - 1.0) / 2.0;
    (0..points)
        .map(|i| {
            let v = i as f64 - c;
            let xsq = v * v;
            let m = 1.0 - xsq / wsq;
            let g = (-xsq / (2.0 * wsq)).exp();
            big_a * m * g
        })
        .collect()
}

/// numpy complex division (Smith's algorithm, as in npy_math / numpy loops).
fn cdiv(a: Complex64, b: Complex64) -> Complex64 {
    let (in1r, in1i, in2r, in2i) = (a.re, a.im, b.re, b.im);
    let in2r_abs = in2r.abs();
    let in2i_abs = in2i.abs();
    if in2r_abs >= in2i_abs {
        if in2r_abs == 0.0 && in2i_abs == 0.0 {
            return Complex64::new(in1r / in2r_abs, in1i / in2i_abs);
        }
        let rat = in2i / in2r;
        let scl = 1.0 / (in2r + in2i * rat);
        Complex64::new((in1r + in1i * rat) * scl, (in1i - in1r * rat) * scl)
    } else {
        let rat = in2r / in2i;
        let scl = 1.0 / (in2i + in2r * rat);
        Complex64::new((in1r * rat + in1i) * scl, (in1i * rat - in1r) * scl)
    }
}

/// numpy.polynomial.polynomial.polyval(x, c) (Horner, increasing-order coefficients).
fn polyval_c(x: Complex64, c: &[f64]) -> Complex64 {
    let z0 = cmul_arr(x, Complex64::new(0.0, 0.0));
    let mut c0 = Complex64::new(c[c.len() - 1] + z0.re, z0.im);
    for i in 2..=c.len() {
        let m = cmul_arr(c0, x);
        c0 = Complex64::new(c[c.len() - i] + m.re, m.im);
    }
    c0
}

/// `wfdb.processing.basic.get_filter_gain(b, a, f_gain, fs)` (scipy.signal.freqz at one frequency).
pub fn get_filter_gain(b: &[f64], a: &[f64], f_gain: f64, fs: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let w_gain = f_gain * 2.0 * std::f64::consts::PI / fs;
    // freqz(worN=[w]) with default fs=2*pi: w = 2*pi*w/fs
    let w = two_pi * w_gain / two_pi;
    let zm1 = Complex64::new(0.0, -w).exp();
    let h = cdiv(polyval_c(zm1, b), polyval_c(zm1, a));
    h.re.hypot(h.im)
}

/// `wfdb.processing.peaks.find_local_peaks(sig, radius)` for float signals.
pub fn find_local_peaks(sig: &[f64], radius: usize) -> Vec<usize> {
    let n = sig.len();
    if n == 0 {
        return vec![];
    }
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    let mut has_nan = false;
    for &v in sig {
        if v.is_nan() {
            has_nan = true;
        }
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    if has_nan {
        // np.min/np.max propagate NaN; NaN == NaN is False so the flat check passes, and
        // the NaN-aware branch excludes every sample within `radius` of a NaN.
    } else if mn == mx {
        return vec![];
    }
    let step = radius.max(1);
    // sliding-window max (maximum_filter1d, mode='nearest', size=2r+1) with NaN -> -inf
    let val = |i: usize| -> f64 {
        let v = sig[i];
        if v.is_nan() {
            f64::NEG_INFINITY
        } else {
            v
        }
    };
    let mut is_cand = vec![false; n];
    // monotone deque sliding max over [i-r, i+r] clipped (nearest padding doesn't change the max)
    let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut nan_dq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut hi_added = 0usize; // next index to add
    for i in 0..n {
        let hi = (i + radius).min(n - 1);
        while hi_added <= hi {
            let v = val(hi_added);
            while let Some(&b) = dq.back() {
                if val(b) <= v {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(hi_added);
            if sig[hi_added].is_nan() {
                nan_dq.push_back(hi_added);
            }
            hi_added += 1;
        }
        let lo = i.saturating_sub(radius);
        while let Some(&f) = dq.front() {
            if f < lo {
                dq.pop_front();
            } else {
                break;
            }
        }
        while let Some(&f) = nan_dq.front() {
            if f < lo {
                nan_dq.pop_front();
            } else {
                break;
            }
        }
        let wmax = val(*dq.front().unwrap());
        is_cand[i] = sig[i] == wmax && nan_dq.is_empty();
    }
    let mut peaks = Vec::new();
    let mut next_allowed = 0usize;
    let mut i = 0;
    while i < n {
        if is_cand[i] {
            let rs = i;
            while i < n && is_cand[i] {
                i += 1;
            }
            let re = i;
            let first = rs.max(next_allowed);
            if first < re {
                let mut p = first;
                let mut last = first;
                while p < re {
                    peaks.push(p);
                    last = p;
                    p += step;
                }
                next_allowed = last + step;
            }
        } else {
            i += 1;
        }
    }
    peaks
}

/// `x / np.linalg.norm(x)` (norm = sqrt(x.dot(x)) through BLAS ddot)
fn normalize(x: &[f64]) -> Vec<f64> {
    let nrm = ddot(x, x).sqrt();
    x.iter().map(|v| v / nrm).collect()
}

/// Internal state + intermediates of one XQRS run.
#[derive(Default, Debug, Clone)]
pub struct Xqrs {
    pub fs: f64,
    pub sig_len: usize,
    pub rr_init: f64,
    pub rr_max: f64,
    pub rr_min: f64,
    pub qrs_width: usize,
    pub qrs_radius: usize,
    pub qrs_thr_init: f64,
    pub qrs_thr_min: f64,
    pub ref_period: f64,
    pub t_inspect_period: f64,
    pub sig_f: Vec<f64>,
    pub sig_i: Vec<f64>,
    pub filter_gain: f64,
    pub mwi_gain: f64,
    pub transform_gain: f64,
    pub peak_inds_i: Vec<usize>,
    pub learned_init_params: bool,
    pub qrs_amp_recent: f64,
    pub noise_amp_recent: f64,
    pub qrs_thr: f64,
    pub rr_recent: f64,
    pub last_qrs_ind: f64,
    pub last_qrs_peak_num: Option<usize>,
    pub init_qrs_amp: f64,
    pub init_noise_amp: f64,
    pub init_rr: f64,
    pub init_last_qrs_ind: f64,
    pub qrs_inds: Vec<usize>,
    pub backsearch_qrs_inds: Vec<usize>,
    peak_num: usize,
    backsearch_peak_num: i64,
}

impl Xqrs {
    fn set_conf(&mut self, fs: f64) {
        // Conf(hr_init=75, hr_max=200, hr_min=25, qrs_width=0.1, qrs_thr_init=0.13,
        //      qrs_thr_min=0, ref_period=0.2, t_inspect_period=0)
        self.fs = fs;
        self.rr_init = 60.0 * fs / 75.0;
        self.rr_max = 60.0 * fs / 25.0;
        self.rr_min = 60.0 * fs / 200.0;
        self.qrs_width = (0.1 * fs) as usize;
        self.qrs_radius = ((0.1 / 2.0) * fs) as usize;
        self.qrs_thr_init = 0.13;
        self.qrs_thr_min = 0.0;
        self.ref_period = ((0.2 * fs) as i64) as f64;
        self.t_inspect_period = ((0.0 * fs) as i64) as f64;
    }

    fn set_init_params(&mut self, qrs_amp: f64, noise_amp: f64, rr_recent: f64, last_qrs_ind: f64) {
        self.qrs_amp_recent = qrs_amp;
        self.noise_amp_recent = noise_amp;
        let a = 0.25 * qrs_amp + 0.75 * noise_amp;
        let b = self.qrs_thr_min * self.transform_gain;
        // Python max(a, b): returns a unless b > a
        self.qrs_thr = if b > a { b } else { a };
        self.rr_recent = rr_recent;
        self.last_qrs_ind = last_qrs_ind;
        self.last_qrs_peak_num = None;
        self.init_qrs_amp = qrs_amp;
        self.init_noise_amp = noise_amp;
        self.init_rr = rr_recent;
        self.init_last_qrs_ind = last_qrs_ind;
    }

    fn set_default_init_params(&mut self) {
        let qrs_thr_init = self.qrs_thr_init * self.transform_gain;
        let qrs_amp = 27.0 / 40.0 * qrs_thr_init;
        let noise_amp = qrs_amp / 10.0;
        let rr = self.rr_init;
        self.set_init_params(qrs_amp, noise_amp, rr, 0.0);
        self.learned_init_params = false;
    }

    fn learn_init_params(&mut self, n_calib_beats: usize) {
        let peak_inds_f = find_local_peaks(&self.sig_f, self.qrs_radius);
        let qw = self.qrs_width;
        let r_first = peak_inds_f.iter().position(|&p| p > qw);
        let l_last = peak_inds_f.iter().rposition(|&p| (p as i64) <= self.sig_len as i64 - qw as i64);
        let (r0, l1) = match (r_first, l_last) {
            (Some(a), Some(b)) if !peak_inds_f.is_empty() => (a, b),
            _ => {
                self.set_default_init_params();
                return;
            }
        };
        let r = self.qrs_radius;
        let widths = [
            {
                let w = qw as f64 / 9.0;
                if w > 4.0 {
                    w
                } else {
                    4.0
                }
            },
            {
                let w = qw as f64 / 8.0;
                if w > 4.5 {
                    w
                } else {
                    4.5
                }
            },
        ];
        let mut qrs_inds: Vec<usize> = Vec::new();
        let mut qrs_amps: Vec<f64> = Vec::new();
        let mut noise_amps: Vec<f64> = Vec::new();
        for &width in &widths {
            let wav = ricker(r * 2, width);
            let mut last_qrs_ind: f64 = -self.rr_max;
            qrs_inds.clear();
            qrs_amps.clear();
            noise_amps.clear();
            let mut pn = r0;
            while pn < l1 {
                let i = peak_inds_f[pn];
                let seg = normalize(&self.sig_f[i - r..i + r]);
                let xcorr = np_correlate_valid(&seg, &wav)[0];
                if xcorr > 0.6 && (i as f64 - last_qrs_ind) > self.rr_min {
                    last_qrs_ind = i as f64;
                    qrs_inds.push(i);
                    qrs_amps.push(self.sig_i[i]);
                } else {
                    noise_amps.push(self.sig_i[i]);
                }
                if qrs_inds.len() == n_calib_beats {
                    break;
                }
                pn += 1;
            }
            if qrs_inds.len() == n_calib_beats {
                break;
            }
        }
        if qrs_inds.len() == n_calib_beats {
            let qrs_amp = np_mean(&qrs_amps);
            let noise_amp = if !noise_amps.is_empty() { np_mean(&noise_amps) } else { qrs_amp / 10.0 };
            let rr: Vec<f64> = qrs_inds
                .windows(2)
                .map(|w| (w[1] as i64 - w[0] as i64) as f64)
                .filter(|&d| d < self.rr_max)
                .collect();
            let rr_recent = if rr.iter().any(|&d| d != 0.0) { np_sum(&rr) / rr.len() as f64 } else { self.rr_init };
            let cand = qrs_inds[0] as f64 - self.rr_min - 1.0;
            // Python min(0, cand): returns 0 unless cand < 0
            let last = if cand < 0.0 { cand } else { 0.0 };
            self.set_init_params(qrs_amp, noise_amp, rr_recent, last);
            self.learned_init_params = true;
        } else {
            self.set_default_init_params();
        }
    }

    fn is_twave(&self, peak_num: usize) -> bool {
        let i = self.peak_inds_i[peak_num];
        if self.last_qrs_ind - (self.qrs_radius as f64) < 0.0 {
            return false;
        }
        let r = self.qrs_radius;
        let seg = normalize(&self.sig_f[i - r..i]);
        let l = self.last_qrs_ind as usize;
        let last_seg = &self.sig_f[l - r..l];
        let seg_slope = seg.windows(2).map(|w| w[1] - w[0]).fold(f64::NEG_INFINITY, f64::max);
        let last_slope = last_seg.windows(2).map(|w| (w[1] - w[0]).abs()).fold(f64::NEG_INFINITY, f64::max);
        seg_slope < 0.5 * last_slope
    }

    fn is_qrs(&self, peak_num: usize, backsearch: bool) -> bool {
        let i = self.peak_inds_i[peak_num];
        let thr = if backsearch { self.qrs_thr / 2.0 } else { self.qrs_thr };
        let d = i as f64 - self.last_qrs_ind;
        if d > self.ref_period && self.sig_i[i] > thr {
            if d < self.t_inspect_period && self.is_twave(peak_num) {
                return false;
            }
            return true;
        }
        false
    }

    fn update_qrs(&mut self, peak_num: usize, backsearch: bool) {
        let i = self.peak_inds_i[peak_num];
        let rr_new = i as f64 - self.last_qrs_ind;
        if rr_new < self.rr_max {
            self.rr_recent = 0.875 * self.rr_recent + 0.125 * rr_new;
        }
        self.qrs_inds.push(i);
        self.last_qrs_ind = i as f64;
        self.last_qrs_peak_num = Some(self.peak_num);
        if backsearch {
            self.backsearch_qrs_inds.push(i);
            self.qrs_amp_recent = 0.75 * self.qrs_amp_recent + 0.25 * self.sig_i[i];
        } else {
            self.qrs_amp_recent = 0.875 * self.qrs_amp_recent + 0.125 * self.sig_i[i];
        }
        let a = 0.25 * self.qrs_amp_recent + 0.75 * self.noise_amp_recent;
        self.qrs_thr = if self.qrs_thr_min > a { self.qrs_thr_min } else { a };
    }

    fn update_noise(&mut self, peak_num: usize) {
        let i = self.peak_inds_i[peak_num];
        self.noise_amp_recent = 0.875 * self.noise_amp_recent + 0.125 * self.sig_i[i];
    }

    fn require_backsearch(&self) -> bool {
        if self.peak_num == self.peak_inds_i.len() - 1 {
            return false;
        }
        let next = self.peak_inds_i[self.peak_num + 1] as f64;
        next - self.last_qrs_ind > self.rr_recent * 1.66
    }

    fn backsearch(&mut self) {
        if let Some(lq) = self.last_qrs_peak_num {
            let start = (lq as i64).max(self.backsearch_peak_num) + 1;
            let mut pn = start;
            while pn <= self.peak_num as i64 {
                if self.is_qrs(pn as usize, true) {
                    self.update_qrs(pn as usize, true);
                }
                pn += 1;
            }
            self.backsearch_peak_num = self.peak_num as i64;
        }
    }

    fn run_detection(&mut self) {
        self.qrs_inds.clear();
        self.backsearch_qrs_inds.clear();
        self.backsearch_peak_num = -1;
        for pn in 0..self.peak_inds_i.len() {
            self.peak_num = pn;
            if self.is_qrs(pn, false) {
                self.update_qrs(pn, false);
            } else {
                self.update_noise(pn);
            }
            if self.require_backsearch() {
                self.backsearch();
            }
        }
    }

    /// `XQRS(sig, fs).detect(learn=True, verbose=False)`; Err mirrors a Python exception.
    pub fn detect(sig: &[f64], fs: f64) -> Result<Xqrs> {
        let mut x = Xqrs { sig_len: sig.len(), ..Default::default() };
        x.set_conf(fs);
        if sig.is_empty() {
            bail!("zero-size array to reduction operation maximum which has no identity");
        }
        let has_nan = sig.iter().any(|v| v.is_nan());
        let mx = sig.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mn = sig.iter().copied().fold(f64::INFINITY, f64::min);
        if !has_nan && mx == mn {
            return Ok(x); // flat signal: qrs_inds = []
        }
        // _bandpass
        let wn = [5.0 * 2.0 / fs, 20.0 * 2.0 / fs];
        for &w in &wn {
            if !(w > 0.0 && w < 1.0) {
                bail!("Digital filter critical frequencies must be 0 < Wn < 1");
            }
        }
        let (b, a) = butter(2, &wn, "bandpass");
        x.sig_f = filtfilt_checked(&b, &a, sig)?;
        let fmid = np_mean(&[5.0, 20.0]);
        x.filter_gain = get_filter_gain(&b, &a, fmid, fs) * 2.0;
        // _mwi
        let wavelet = ricker(x.qrs_width, 4.0);
        if x.sig_f.len() <= 3 * wavelet.len() {
            bail!("The length of the input vector x must be greater than padlen, which is {}.", 3 * wavelet.len());
        }
        let fi = filtfilt_fir(&wavelet, &x.sig_f);
        x.sig_i = fi.iter().map(|v| v * v).collect();
        x.mwi_gain = get_filter_gain(&wavelet, &[1.0], fmid, fs) * 2.0;
        x.transform_gain = x.filter_gain * x.mwi_gain;
        x.peak_inds_i = find_local_peaks(&x.sig_i, x.qrs_radius);
        x.learn_init_params(8);
        x.run_detection();
        Ok(x)
    }
}

/// `wfdb.processing.xqrs_detect(sig, fs, verbose=False)`
pub fn xqrs_detect(sig: &[f64], fs: f64) -> Result<Vec<usize>> {
    Ok(Xqrs::detect(sig, fs)?.qrs_inds)
}

/// `np.convolve(sig, np.ones(w)/w, mode='same')` (wfdb.processing.basic.smooth)
pub fn smooth(sig: &[f64], window_size: usize) -> Vec<f64> {
    let bx = vec![1.0 / window_size as f64; window_size];
    np_convolve(sig, &bx, 1)
}

fn shift_peaks(sig: &[f64], peak_inds: &[usize], search_radius: i64, peak_up: bool) -> Vec<i64> {
    let n = sig.len() as i64;
    peak_inds
        .iter()
        .map(|&p| {
            let ind = p as i64;
            let lo = (ind - search_radius).max(0);
            let hi = (ind + search_radius + 1).min(n);
            let local = &sig[lo as usize..hi.max(lo) as usize];
            let mut best = 0usize;
            if !local.is_empty() {
                for k in 0..local.len() {
                    let v = local[k];
                    if v.is_nan() {
                        best = k;
                        break;
                    }
                    if (peak_up && v > local[best]) || (!peak_up && v < local[best]) {
                        best = k;
                    }
                }
            }
            let mut s = best as i64;
            if ind < search_radius {
                s += search_radius - ind;
            }
            ind + s - search_radius
        })
        .collect()
}

/// `wfdb.processing.correct_peaks(sig, peak_inds, search_radius, smooth_window_size)` (peak_dir='compare')
pub fn correct_peaks(sig: &[f64], peak_inds: &[usize], search_radius: i64, smooth_window_size: i64) -> Result<Vec<i64>> {
    if smooth_window_size <= 0 {
        bail!("smooth window must be positive");
    }
    let sm = smooth(sig, smooth_window_size as usize);
    let d: Vec<f64> = sig.iter().zip(&sm).map(|(a, b)| a - b).collect();
    let up = shift_peaks(&d, peak_inds, search_radius, true);
    let down = shift_peaks(&d, peak_inds, search_radius, false);
    let n = d.len() as i64;
    let pick = |v: &[i64]| -> Vec<f64> {
        v.iter()
            .map(|&i| {
                let ii = if i < 0 { i + n } else { i };
                d[ii as usize].abs()
            })
            .collect()
    };
    let up_dist = np_mean(&pick(&up));
    let down_dist = np_mean(&pick(&down));
    Ok(if up_dist >= down_dist { up } else { down })
}
