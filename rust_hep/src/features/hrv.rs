//! Heart-rate variability from R-peak sample indices: ports of neurokit2 0.3.0 `hrv_time`,
//! `hrv_frequency` (defaults) and the main `hrv_nonlinear` indices, plus a per-beat table.
//!
//! Reproduced neurokit behaviour (all defaults):
//! * RR intervals: `np.diff(peaks) / sampling_rate * 1000` (ms); RR times
//!   `np.nancumsum(rri / 1000)` (s, first interval ends at its own length, not at the peak time).
//!   With peak input no interval is ever "missing", so the `_intervals_successive` masks are no-ops.
//! * `hrv_time`: `pNN50/pNN20` divide by `len(diff) + 1`; `SDANN*`/`SDNNI*` are NaN when the
//!   rounded number of windows is < 3; `MadNN` uses the 1.4826 constant; `TINN` reproduces the
//!   neurokit search loop whose inner `m` counter is never reset, so only the first `N` candidate
//!   is evaluated (TINN = 0 when the inner loop never runs).
//! * `hrv_frequency`: RR series interpolated at 100 Hz with `scipy.interpolate.interp1d(kind=
//!   'quadratic')` (B-spline k=2 with "Greville not-a-knot" knots, constant fill with the first /
//!   last RR beyond the data) on `np.arange(t0, t_end + 0.01, 0.01)`; Welch PSD with
//!   `min_frequency = 2*100/(N/2)`, `nperseg = int(2/min_frequency*100)` (= N/2), `nfft =
//!   2*nperseg`, Hann window, no detrending (signal mean removed once), mean averaging; PSD
//!   normalised to its maximum (`normalize=True`, so band powers are in arbitrary units);
//!   frequencies < min_frequency or > 0.5 Hz dropped; band power = `np.trapezoid` over
//!   `lo <= f < hi`, 0 -> NaN (ULF is NaN for recordings shorter than ~20 min because
//!   min_frequency > 0.0033 Hz). `TP` is the nansum of the five bands.
//! * `hrv_nonlinear`: Poincaré (SD1, SD2, ...), fragmentation (PIP, IALS, PSS with segments of
//!   length < 3, PAS with alternation runs >= 4), heart-rate asymmetry (GI, SI, AI, PI, C1d/C1a,
//!   SD1d/a, C2d/C2a, SD2d/a, Cd/Ca, SDNNd/a), DFA alpha1 (scales 4..11) / alpha2 (scales
//!   `linspace(12, int((n+1)/10), int((n+1)/10 - 11)).astype(int)`, NaN when < 12 RR or too short),
//!   ApEn / SampEn (m=2, delay 1, Chebyshev, r = 0.2*SD(ddof=1), counts include the template
//!   itself as sklearn's KDTree `query_radius` does with `<=`), ShanEn (base 2 over the distinct
//!   RR values, as `entropy_shannon(symbolize=None)`).
//!   Not ported (dropped from the output): FuzzyEn, MSEn, CMSEn, RCMSEn, CD, HFD, KFD, LZC,
//!   MFDFA_*, Symbolic_*.

use crate::dsp::numeric::{np_mean, np_median, np_std, np_sum, percentile_sorted};
use crate::features::research_table::{rep, Col, Table};
use anyhow::Result;
use std::path::Path;

// ----------------------------------------------------------------------------- numpy helpers

fn sorted(x: &[f64]) -> Vec<f64> {
    let mut v = x.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v
}

/// numpy `np.std(x, ddof)` / `np.nanstd` on NaN-free data; NaN when n - ddof <= 0.
fn std_dd(x: &[f64], ddof: usize) -> f64 {
    if x.len() <= ddof {
        return f64::NAN;
    }
    np_std(x, ddof)
}

fn mean_or_nan(x: &[f64]) -> f64 {
    if x.is_empty() {
        f64::NAN
    } else {
        np_mean(x)
    }
}

/// np.nanmean
fn nanmean(x: &[f64]) -> f64 {
    let v: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    mean_or_nan(&v)
}

/// np.nanstd(x, ddof)
fn nanstd(x: &[f64], ddof: usize) -> f64 {
    let v: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    std_dd(&v, ddof)
}

/// numpy `np.arange(start, stop, step)` for floats (DOUBLE_fill: x[i] = start + i*((start+step)-start)).
pub fn np_arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let len = ((stop - start) / step).ceil();
    if len.is_nan() || len <= 0.0 {
        return vec![];
    }
    let len = len as usize;
    let mut out = Vec::with_capacity(len);
    out.push(start);
    if len == 1 {
        return out;
    }
    let second = start + step;
    let delta = second - start;
    out.push(second);
    for i in 2..len {
        out.push(start + i as f64 * delta);
    }
    out
}

/// Least-squares line (slope, intercept) of y on x (np.polyfit(x, y, 1) up to rounding).
pub fn linfit(x: &[f64], y: &[f64]) -> (f64, f64) {
    let xm = np_mean(x);
    let ym = np_mean(y);
    let sxy: Vec<f64> = x.iter().zip(y).map(|(a, b)| (a - xm) * (b - ym)).collect();
    let sxx: Vec<f64> = x.iter().map(|a| (a - xm) * (a - xm)).collect();
    let slope = np_sum(&sxy) / np_sum(&sxx);
    (slope, ym - slope * xm)
}

// ----------------------------------------------------------------------------- RR intervals

/// (rri ms, rri_time s) as `_hrv_get_rri` + `_intervals_sanitize`.
pub fn rr_intervals(peaks: &[i64], sampling_rate: f64) -> (Vec<f64>, Vec<f64>) {
    let rri: Vec<f64> = peaks.windows(2).map(|w| (w[1] - w[0]) as f64 / sampling_rate * 1000.0).collect();
    let mut t = Vec::with_capacity(rri.len());
    let mut acc = 0.0;
    for &r in &rri {
        acc += r / 1000.0;
        t.push(acc);
    }
    (rri, t)
}

/// Per-beat table: one row per R-peak.
#[derive(Clone, Debug, Default)]
pub struct BeatTable {
    pub rpeak_sample: Vec<i64>,
    pub rpeak_time_s: Vec<f64>,
    /// RR interval ending at this beat (ms), NaN for the first beat
    pub rr_ms: Vec<f64>,
}

pub fn beat_table(peaks: &[i64], sampling_rate: f64) -> BeatTable {
    let (rri, _) = rr_intervals(peaks, sampling_rate);
    let mut rr_ms = vec![f64::NAN];
    rr_ms.extend(rri);
    rr_ms.truncate(peaks.len());
    BeatTable {
        rpeak_sample: peaks.to_vec(),
        rpeak_time_s: peaks.iter().map(|&p| p as f64 / sampling_rate).collect(),
        rr_ms,
    }
}

// ----------------------------------------------------------------------------- hrv_time

fn window_bounds(rri: &[f64], rri_time: &[f64], window_min: f64) -> Option<Vec<(usize, usize)>> {
    let ws = window_min * 60.0 * 1000.0;
    let cums: Vec<f64> = rri_time.iter().map(|t| (t - rri_time[0]) * 1000.0 + rri[0]).collect();
    let nw = crate::clean::np::round_half_even(cums[cums.len() - 1] / ws);
    if nw < 3.0 {
        return None;
    }
    let mut out = vec![];
    for i in 0..nw as usize {
        let start = i as f64 * ws;
        let s = cums.iter().position(|&c| c >= start)?;
        let e = cums.iter().rposition(|&c| c < start + ws)?;
        out.push((s, e));
    }
    Some(out)
}

fn slice_incl(x: &[f64], s: usize, e: usize) -> &[f64] {
    if e + 1 <= s {
        &x[0..0]
    } else {
        &x[s..e + 1]
    }
}

fn sdann(rri: &[f64], t: &[f64], w: f64) -> f64 {
    match window_bounds(rri, t, w) {
        None => f64::NAN,
        Some(b) => {
            let avg: Vec<f64> = b.iter().map(|&(s, e)| nanmean(slice_incl(rri, s, e))).collect();
            nanstd(&avg, 1)
        }
    }
}

fn sdnni(rri: &[f64], t: &[f64], w: f64) -> f64 {
    match window_bounds(rri, t, w) {
        None => f64::NAN,
        Some(b) => {
            let sd: Vec<f64> = b.iter().map(|&(s, e)| nanstd(slice_incl(rri, s, e), 1)).collect();
            nanmean(&sd)
        }
    }
}

/// np.histogram(a, bins) with explicit (sorted) bin edges.
fn histogram(a: &[f64], edges: &[f64]) -> Vec<f64> {
    let s = sorted(a);
    let ss_left = |v: f64| s.partition_point(|x| *x < v);
    let ss_right = |v: f64| s.partition_point(|x| *x <= v);
    let nb = edges.len() - 1;
    let mut cum: Vec<usize> = edges[..nb].iter().map(|&e| ss_left(e)).collect();
    cum.push(ss_right(edges[nb]));
    (0..nb).map(|i| (cum[i + 1] - cum[i]) as f64).collect()
}

fn tinn(rri: &[f64], bar_x: &[f64], bar_y: &[f64], binsize: f64) -> f64 {
    let mut min_error = f64::INFINITY;
    let am = crate::dsp::numeric::argmax(bar_y);
    let x_peak = bar_x[am];
    let y_peak = bar_y[am];
    let rmin = rri.iter().cloned().fold(f64::INFINITY, f64::min);
    let rmax = rri.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let idx = match bar_x.iter().position(|&b| b - rmin > 0.0) {
        Some(i) => i,
        None => return f64::NAN,
    };
    let mut n = bar_x[idx];
    let mut m = x_peak + binsize;
    let (mut big_n, mut big_m) = (0.0, 0.0);
    let find = |v: f64| bar_x.iter().position(|&b| b == v);
    while n < x_peak {
        while m < rmax {
            let (Some(n_start), Some(n_end), Some(m_end)) = (find(n), find(x_peak), find(m)) else {
                // numpy would raise IndexError here; never reached with exact binsize multiples
                return f64::NAN;
            };
            let m_start = n_end;
            let mut q = vec![0.0; bar_x.len()];
            // np.polyfit([n, X], [0, Y], 1) then np.polyval
            let p0 = y_peak / (x_peak - n);
            let p1 = -p0 * n;
            for i in n_start..=n_end {
                q[i] = p0 * bar_x[i] + p1;
            }
            let p0 = (0.0 - y_peak) / (m - x_peak);
            let p1 = y_peak - p0 * x_peak;
            for i in m_start..=m_end {
                q[i] = p0 * bar_x[i] + p1;
            }
            let sq: Vec<f64> = (n_start..=m_end).map(|i| (bar_y[i] - q[i]).powi(2)).collect();
            let error = np_sum(&sq);
            if error < min_error {
                big_n = n;
                big_m = m;
                min_error = error;
            }
            m += binsize;
        }
        n += binsize;
    }
    big_m - big_n
}

pub const HRV_TIME_COLUMNS: &[&str] = &[
    "HRV_MeanNN", "HRV_SDNN", "HRV_SDANN1", "HRV_SDNNI1", "HRV_SDANN2", "HRV_SDNNI2", "HRV_SDANN5", "HRV_SDNNI5",
    "HRV_RMSSD", "HRV_SDSD", "HRV_CVNN", "HRV_CVSD", "HRV_MedianNN", "HRV_MadNN", "HRV_MCVNN", "HRV_IQRNN",
    "HRV_SDRMSSD", "HRV_Prc20NN", "HRV_Prc80NN", "HRV_pNN50", "HRV_pNN20", "HRV_MinNN", "HRV_MaxNN", "HRV_HTI",
    "HRV_TINN",
];

/// `nk.hrv_time(peaks, sampling_rate)` -> ordered (column, value).
pub fn hrv_time(peaks: &[i64], sampling_rate: f64) -> Vec<(String, f64)> {
    let (rri, t) = rr_intervals(peaks, sampling_rate);
    let mut out: Vec<(String, f64)> = vec![];
    let mut put = |k: &str, v: f64| out.push((format!("HRV_{k}"), v));
    if rri.len() < 2 {
        return HRV_TIME_COLUMNS.iter().map(|c| (c.to_string(), f64::NAN)).collect();
    }
    let diff: Vec<f64> = rri.windows(2).map(|w| w[1] - w[0]).collect();
    let mean_nn = nanmean(&rri);
    let sdnn = nanstd(&rri, 1);
    put("MeanNN", mean_nn);
    put("SDNN", sdnn);
    for w in [1.0, 2.0, 5.0] {
        put(&format!("SDANN{}", w as i32), sdann(&rri, &t, w));
        put(&format!("SDNNI{}", w as i32), sdnni(&rri, &t, w));
    }
    let d2: Vec<f64> = diff.iter().map(|d| d * d).collect();
    let rmssd = nanmean(&d2).sqrt();
    put("RMSSD", rmssd);
    put("SDSD", nanstd(&diff, 1));
    put("CVNN", sdnn / mean_nn);
    put("CVSD", rmssd / mean_nn);
    let median_nn = np_median(&rri);
    put("MedianNN", median_nn);
    let absdev: Vec<f64> = rri.iter().map(|r| (r - median_nn).abs()).collect();
    let mad = np_median(&absdev) * 1.4826;
    put("MadNN", mad);
    put("MCVNN", mad / median_nn);
    let s = sorted(&rri);
    put("IQRNN", percentile_sorted(&s, 75.0) - percentile_sorted(&s, 25.0));
    put("SDRMSSD", sdnn / rmssd);
    put("Prc20NN", percentile_sorted(&s, 20.0));
    put("Prc80NN", percentile_sorted(&s, 80.0));
    let nn50 = diff.iter().filter(|d| d.abs() > 50.0).count() as f64;
    let nn20 = diff.iter().filter(|d| d.abs() > 20.0).count() as f64;
    put("pNN50", nn50 / (diff.len() as f64 + 1.0) * 100.0);
    put("pNN20", nn20 / (diff.len() as f64 + 1.0) * 100.0);
    put("MinNN", s[0]);
    put("MaxNN", s[s.len() - 1]);
    let binsize = (1.0 / 128.0) * 1000.0;
    let edges = np_arange(0.0, s[s.len() - 1] + binsize, binsize);
    let bar_y = histogram(&rri, &edges);
    let ymax = bar_y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    put("HTI", rri.len() as f64 / ymax);
    put("TINN", tinn(&rri, &edges, &bar_y, binsize));
    out
}

// ----------------------------------------------------------------------------- interpolation

/// LAPACK dgbtf2 + dgbtrs (kl = ku = k) on a square banded system stored densely by row band.
fn solve_banded(n: usize, kl: usize, ku: usize, a: &mut [Vec<f64>], b: &mut [f64]) -> Result<()> {
    // a[i][j] dense (n x n) but only the band is touched; n is small enough (few thousand) for
    // storing each row as a (kl+ku+kl+1)-wide window: we use a HashMap-free offset layout.
    // a[i] holds columns i-kl ..= i+ku+kl (fill-in) at offset (j + kl - i).
    let w = 2 * kl + ku + 1;
    let get = |a: &[Vec<f64>], i: usize, j: usize| -> f64 {
        if j + kl < i || j > i + ku + kl {
            0.0
        } else {
            a[i][j + kl - i]
        }
    };
    let mut piv = vec![0usize; n];
    for j in 0..n {
        let km = kl.min(n - 1 - j);
        // pivot: first max |a| in rows j..=j+km of column j
        let mut p = j;
        let mut best = get(a, j, j).abs();
        for i in j + 1..=j + km {
            let v = get(a, i, j).abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        piv[j] = p;
        if get(a, p, j) == 0.0 {
            anyhow::bail!("Colocation matrix is singular.");
        }
        let ju_end = (j + ku + kl).min(n - 1);
        if p != j {
            for c in j..=ju_end {
                let (vp, vj) = (get(a, p, c), get(a, j, c));
                if c + kl >= p && c <= p + ku + kl {
                    a[p][c + kl - p] = vj;
                }
                if c + kl >= j && c <= j + ku + kl {
                    a[j][c + kl - j] = vp;
                }
            }
        }
        if km > 0 {
            let r = 1.0 / get(a, j, j);
            for i in j + 1..=j + km {
                a[i][j + kl - i] *= r;
            }
            for c in j + 1..=ju_end {
                let u = get(a, j, c);
                if u != 0.0 {
                    for i in j + 1..=j + km {
                        let l = a[i][j + kl - i];
                        a[i][c + kl - i] -= l * u;
                    }
                }
            }
        }
        let _ = w;
    }
    // forward: L (unit) with row interchanges, as dgbtrs
    for j in 0..n {
        let km = kl.min(n - 1 - j);
        if piv[j] != j {
            b.swap(piv[j], j);
        }
        let bj = b[j];
        for i in j + 1..=j + km {
            b[i] -= a[i][j + kl - i] * bj;
        }
    }
    // backward: U (bandwidth ku+kl), column oriented (dtbsv)
    for j in (0..n).rev() {
        b[j] /= get(a, j, j);
        let t = b[j];
        let lo = j.saturating_sub(ku + kl);
        for i in lo..j {
            b[i] -= t * get(a, i, j);
        }
    }
    Ok(())
}

/// `_find_interval` of scipy's B-spline evaluation (extrapolate=True).
fn find_interval(t: &[f64], k: usize, x: f64, prev: usize) -> usize {
    let n = t.len() - k - 1;
    let mut l = if k <= prev && prev < n { prev } else { k };
    while x < t[l] && l != k {
        l -= 1;
    }
    l += 1;
    while x >= t[l] && l != n {
        l += 1;
    }
    l - 1
}

/// de Boor non-zero basis values at x in interval l (scipy `_deBoor_D`, m=0).
fn deboor(t: &[f64], x: f64, k: usize, l: usize) -> Vec<f64> {
    let mut h = vec![0.0; k + 1];
    let mut hh = vec![0.0; k + 1];
    h[0] = 1.0;
    for j in 1..=k {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for n in 1..=j {
            let ind = l + n;
            let xb = t[ind];
            let xa = t[ind - j];
            if xb == xa {
                h[n] = 0.0;
                continue;
            }
            let w = hh[n - 1] / (xb - xa);
            h[n - 1] += w * (xb - x);
            h[n] = w * (x - xa);
        }
    }
    h
}

/// `scipy.interpolate.interp1d(x, y, kind='quadratic', bounds_error=False,
/// fill_value=([y[0]], [y[-1]]))(x_new)`.
pub fn interp1d_quadratic(x: &[f64], y: &[f64], x_new: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    if n < 3 {
        anyhow::bail!("x and y arrays must have at least 3 entries");
    }
    let k = 2usize;
    let mut t = vec![x[0]; k + 1];
    for i in 1..n - 2 {
        t.push((x[i + 1] + x[i]) / 2.0);
    }
    t.extend(std::iter::repeat(x[n - 1]).take(k + 1));
    // collocation matrix, band storage per row
    let (kl, ku) = (k, k);
    let w = 2 * kl + ku + 1;
    let mut a = vec![vec![0.0; w]; n];
    let mut l = k;
    for (j, &xv) in x.iter().enumerate() {
        l = find_interval(&t, k, xv, l);
        let h = deboor(&t, xv, k, l);
        for (aa, hv) in h.iter().enumerate() {
            let col = l - k + aa;
            if col + kl < j || col > j + ku + kl {
                anyhow::bail!("collocation outside band");
            }
            a[j][col + kl - j] = *hv;
        }
    }
    let mut c = y.to_vec();
    solve_banded(n, kl, ku, &mut a, &mut c)?;
    let mut out = Vec::with_capacity(x_new.len());
    let mut l = k;
    for &xv in x_new {
        if xv < x[0] {
            out.push(y[0]);
            continue;
        }
        if xv > x[n - 1] {
            out.push(y[n - 1]);
            continue;
        }
        l = find_interval(&t, k, xv, l);
        let h = deboor(&t, xv, k, l);
        let mut s = 0.0;
        for (aa, hv) in h.iter().enumerate() {
            s += c[l + aa - k] * hv;
        }
        out.push(s);
    }
    Ok(out)
}

// ----------------------------------------------------------------------------- welch

/// `scipy.signal.welch` (onesided, density) with explicit nperseg / noverlap / nfft / detrend.
pub fn welch_full(x: &[f64], fs: f64, window: &str, nperseg: usize, noverlap: usize, nfft: usize, detrend_constant: bool, median: bool) -> (Vec<f64>, Vec<f64>) {
    use crate::dsp::windows::get_window;
    let win = get_window(window, nperseg, true);
    let w2: Vec<f64> = win.iter().map(|w| w * w).collect();
    let scale = 1.0 / (fs * np_sum(&w2));
    let step = nperseg - noverlap;
    let nseg = if x.len() < nperseg { 0 } else { (x.len() - noverlap) / step };
    let nf = nfft / 2 + 1;
    let mut per_seg: Vec<Vec<f64>> = Vec::with_capacity(nseg);
    let mut seg = vec![0.0; nperseg];
    for s in 0..nseg {
        let chunk = &x[s * step..s * step + nperseg];
        let m = if detrend_constant { np_mean(chunk) } else { 0.0 };
        for i in 0..nperseg {
            seg[i] = if detrend_constant { (chunk[i] - m) * win[i] } else { chunk[i] * win[i] };
        }
        let xf = crate::dsp::fft::rfft(&seg, nfft);
        let mut p: Vec<f64> = xf.iter().map(|c| crate::yasa::npcomplex::abs2(*c) * scale).collect();
        let end = if nfft % 2 == 0 { nf - 1 } else { nf };
        for v in p[1..end].iter_mut() {
            *v *= 2.0;
        }
        per_seg.push(p);
    }
    let mut psd = vec![0.0; nf];
    let mut col = vec![0.0; nseg];
    let bias = {
        let mut acc = Vec::new();
        let mut k = 1.0;
        while k <= ((nseg as f64 - 1.0) / 2.0).floor() {
            let ii2 = 2.0 * k;
            acc.push(1.0 / (ii2 + 1.0) - 1.0 / ii2);
            k += 1.0;
        }
        1.0 + np_sum(&acc)
    };
    for f in 0..nf {
        for s in 0..nseg {
            col[s] = per_seg[s][f];
        }
        psd[f] = if nseg == 1 {
            col[0]
        } else if median {
            np_median(&col) / bias
        } else {
            np_mean(&col)
        };
    }
    let val = 1.0 / (nfft as f64 * (1.0 / fs));
    let freqs: Vec<f64> = (0..nf).map(|i| i as f64 * val).collect();
    (freqs, psd)
}

// ----------------------------------------------------------------------------- hrv_frequency

pub const HRV_FREQ_COLUMNS: &[&str] =
    &["HRV_ULF", "HRV_VLF", "HRV_LF", "HRV_HF", "HRV_VHF", "HRV_TP", "HRV_LFHF", "HRV_LFn", "HRV_HFn", "HRV_LnHF"];

/// Interpolated RR series of `intervals_process(..., interpolate=True, interpolation_rate=100)`.
pub fn rr_interpolated(peaks: &[i64], sampling_rate: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let (rri, t) = rr_intervals(peaks, sampling_rate);
    let rate = 100.0;
    let x_new = np_arange(t[0], t[t.len() - 1] + 1.0 / rate, 1.0 / rate);
    let y = interp1d_quadratic(&t, &rri, &x_new)?;
    Ok((x_new, y))
}

/// `nk.hrv_frequency(peaks, sampling_rate)` (all defaults).
pub fn hrv_frequency(peaks: &[i64], sampling_rate: f64) -> Vec<(String, f64)> {
    match hrv_frequency_inner(peaks, sampling_rate) {
        Ok(v) => v,
        Err(_) => HRV_FREQ_COLUMNS.iter().map(|c| (c.to_string(), f64::NAN)).collect(),
    }
}

fn hrv_frequency_inner(peaks: &[i64], sampling_rate: f64) -> Result<Vec<(String, f64)>> {
    let (_, sig) = rr_interpolated(peaks, sampling_rate)?;
    let rate = 100.0f64;
    let m = np_mean(&sig);
    let sig: Vec<f64> = sig.iter().map(|v| v - m).collect();
    let n = sig.len();
    let mut min_frequency = (2.0 * rate) / (n as f64 / 2.0);
    if min_frequency == 0.0 {
        min_frequency = 0.001;
    }
    let mut nperseg = ((2.0 / min_frequency) * rate) as usize;
    if nperseg as f64 > n as f64 / 2.0 {
        nperseg = (n as f64 / 2.0) as usize;
    }
    let nfft = 2 * nperseg;
    let (freq, mut power) = welch_full(&sig, rate, "hann", nperseg, nperseg / 2, nfft, false, false);
    let mx = power.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    for p in power.iter_mut() {
        *p /= mx;
    }
    let bands = [(0.0, 0.0033), (0.0033, 0.04), (0.04, 0.15), (0.15, 0.4), (0.4, 0.5)];
    let max_frequency = 0.5;
    let keep: Vec<usize> = (0..freq.len())
        .filter(|&i| freq[i] >= min_frequency && freq[i] <= max_frequency && freq[i] >= 0.0 && freq[i] <= 0.5)
        .collect();
    let mut vals = vec![];
    for (lo, hi) in bands {
        let idx: Vec<usize> = keep.iter().copied().filter(|&i| freq[i] >= lo && freq[i] < hi).collect();
        let f: Vec<f64> = idx.iter().map(|&i| freq[i]).collect();
        let p: Vec<f64> = idx.iter().map(|&i| power[i]).collect();
        let pw = crate::dsp::scipy_signal::trapz(&p, &f);
        vals.push(if pw == 0.0 { f64::NAN } else { pw });
    }
    let names = ["ULF", "VLF", "LF", "HF", "VHF"];
    let mut out: Vec<(String, f64)> = names.iter().zip(&vals).map(|(k, v)| (format!("HRV_{k}"), *v)).collect();
    let finite: Vec<f64> = vals.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
    let tp = np_sum(&finite);
    let (lf, hf) = (vals[2], vals[3]);
    out.push(("HRV_TP".into(), tp));
    out.push(("HRV_LFHF".into(), lf / hf));
    out.push(("HRV_LFn".into(), lf / tp));
    out.push(("HRV_HFn".into(), hf / tp));
    out.push(("HRV_LnHF".into(), hf.ln()));
    Ok(out)
}

// ----------------------------------------------------------------------------- hrv_nonlinear

pub const HRV_NONLINEAR_COLUMNS: &[&str] = &[
    "HRV_SD1", "HRV_SD2", "HRV_SD1SD2", "HRV_S", "HRV_CSI", "HRV_CVI", "HRV_CSI_Modified", "HRV_PIP", "HRV_IALS",
    "HRV_PSS", "HRV_PAS", "HRV_GI", "HRV_SI", "HRV_AI", "HRV_PI", "HRV_C1d", "HRV_C1a", "HRV_SD1d", "HRV_SD1a",
    "HRV_C2d", "HRV_C2a", "HRV_SD2d", "HRV_SD2a", "HRV_Cd", "HRV_Ca", "HRV_SDNNd", "HRV_SDNNa", "HRV_DFA_alpha1",
    "HRV_DFA_alpha2", "HRV_ApEn", "HRV_SampEn", "HRV_ShanEn",
];

fn find_consecutive(x: &[usize]) -> Vec<usize> {
    // lengths of runs of consecutive integers
    let mut out = vec![];
    let mut i = 0;
    while i < x.len() {
        let mut j = i + 1;
        while j < x.len() && x[j] == x[j - 1] + 1 {
            j += 1;
        }
        out.push(j - i);
        i = j;
    }
    out
}

fn np_sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        v
    }
}

fn sum_idx(x: &[f64], idx: &[usize]) -> f64 {
    let v: Vec<f64> = idx.iter().map(|&i| x[i]).collect();
    np_sum(&v)
}

/// Chebyshev neighbour counts (<= r, self included) of the delay-1 embedding of dimension `m`,
/// using the first `rows` embedding vectors as both templates and candidates.
fn embed_counts(x: &[f64], m: usize, rows: usize, r: f64) -> Vec<f64> {
    let mut counts = vec![0.0; rows];
    for i in 0..rows {
        let mut c = 0usize;
        for j in 0..rows {
            let mut d = 0.0f64;
            for k in 0..m {
                let v = (x[i + k] - x[j + k]).abs();
                if v > d {
                    d = v;
                }
            }
            if d <= r {
                c += 1;
            }
        }
        counts[i] = c as f64;
    }
    counts
}

fn isclose0(v: f64) -> bool {
    v.abs() <= 1e-8
}

/// `nk.entropy_approximate(x, delay=1, dimension=2, tolerance=r)`
pub fn entropy_approximate(x: &[f64], m: usize, r: f64) -> f64 {
    let n = x.len();
    if n < m + 1 {
        return f64::NAN;
    }
    let r1 = n - (m - 1);
    let r2 = n - m;
    let c1 = embed_counts(x, m, r1, r);
    let c2 = embed_counts(x, m + 1, r2, r);
    let l1: Vec<f64> = c1.iter().map(|c| (c / r1 as f64).ln()).collect();
    let l2: Vec<f64> = c2.iter().map(|c| (c / r2 as f64).ln()).collect();
    (np_mean(&l1) - np_mean(&l2)).abs()
}

/// `nk.entropy_sample(x, delay=1, dimension=2, tolerance=r)`
pub fn entropy_sample(x: &[f64], m: usize, r: f64) -> f64 {
    let n = x.len();
    if n < m + 2 {
        return f64::NAN;
    }
    let r1 = n - (m - 1) - 1;
    let r2 = n - m;
    let c1 = embed_counts(x, m, r1, r);
    let c2 = embed_counts(x, m + 1, r2, r);
    let p1: Vec<f64> = c1.iter().map(|c| (c - 1.0) / (r1 as f64 - 1.0)).collect();
    let p2: Vec<f64> = c2.iter().map(|c| (c - 1.0) / (r2 as f64 - 1.0)).collect();
    let (phi0, phi1) = (np_mean(&p1), np_mean(&p2));
    if isclose0(phi0) {
        return f64::NEG_INFINITY;
    }
    let div = phi1 / phi0;
    if isclose0(div) {
        return f64::INFINITY;
    }
    if div < 0.0 {
        return f64::NAN;
    }
    -div.ln()
}

/// `nk.entropy_shannon(x)` (base 2, values as symbols)
pub fn entropy_shannon(x: &[f64]) -> f64 {
    let s = sorted(x);
    let mut counts = vec![];
    let mut i = 0;
    while i < s.len() {
        let mut j = i + 1;
        while j < s.len() && s[j] == s[i] {
            j += 1;
        }
        counts.push((j - i) as f64);
        i = j;
    }
    let tot = np_sum(&counts);
    let ent: Vec<f64> = counts
        .iter()
        .map(|c| {
            let p = 1.0 * c / tot;
            if p > 0.0 {
                -p * p.ln()
            } else {
                0.0
            }
        })
        .collect();
    np_sum(&ent) / 2f64.ln()
}

/// `nk.fractal_dfa(x, scale=scales, overlap=True, integrate=True, order=1, q=2)` alpha.
pub fn fractal_dfa(x: &[f64], scales: &[usize]) -> f64 {
    let n = x.len();
    if scales.len() < 2 || *scales.iter().min().unwrap() < 2 || *scales.iter().max().unwrap() >= n {
        return f64::NAN;
    }
    let m = np_mean(x);
    let mut y = Vec::with_capacity(n);
    let mut acc = 0.0;
    for v in x {
        acc += v - m;
        y.push(acc);
    }
    let mut lx = vec![];
    let mut ly = vec![];
    for &w in scales {
        let step = w / 2;
        let xs: Vec<f64> = (0..w).map(|i| i as f64).collect();
        let mut vars = vec![];
        let mut s = 0;
        while s < n - w {
            let seg = &y[s..s + w];
            let (b, a) = linfit(&xs, seg);
            let det: Vec<f64> = seg.iter().zip(&xs).map(|(v, xx)| v - (b * xx + a)).collect();
            vars.push(crate::dsp::numeric::np_var(&det, 0));
            s += step;
        }
        let vmax = vars.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let vars: Vec<f64> = vars.into_iter().filter(|v| *v > 1e-08 * vmax).collect();
        let f = if vars.is_empty() { f64::NAN } else { np_mean(&vars).powf(1.0 / 2.0) };
        lx.push((w as f64).log2());
        ly.push(f.log2());
    }
    linfit(&lx, &ly).0
}

/// DFA scales used by `_hrv_dfa` (None when not computed).
pub fn dfa_scales(n_rri: usize) -> (Option<Vec<usize>>, Option<Vec<usize>>) {
    if n_rri < 12 {
        return (None, None);
    }
    let short: Vec<usize> = crate::dsp::numeric::linspace(4.0, 11.0, 8).iter().map(|v| *v as usize).collect();
    let max_beats = (n_rri as f64 + 1.0) / 10.0;
    if max_beats < 12.0 + 1.0 {
        return (Some(short), None);
    }
    let n_long = (max_beats - 12.0 + 1.0) as usize;
    let long: Vec<usize> = crate::dsp::numeric::linspace(12.0, (max_beats as i64) as f64, n_long).iter().map(|v| *v as usize).collect();
    (Some(short), Some(long))
}

/// `nk.hrv_nonlinear(peaks, sampling_rate)` restricted to [`HRV_NONLINEAR_COLUMNS`].
pub fn hrv_nonlinear(peaks: &[i64], sampling_rate: f64) -> Vec<(String, f64)> {
    let (rri, _) = rr_intervals(peaks, sampling_rate);
    let nan_all = || HRV_NONLINEAR_COLUMNS.iter().map(|c| (c.to_string(), f64::NAN)).collect();
    if rri.len() < 4 {
        return nan_all();
    }
    let mut out: Vec<(String, f64)> = vec![];
    let mut put = |k: &str, v: f64| out.push((format!("HRV_{k}"), v));
    let sq2 = 2f64.sqrt();
    // Poincaré
    let x = &rri[..rri.len() - 1];
    let y = &rri[1..];
    let x1: Vec<f64> = x.iter().zip(y).map(|(a, b)| (a - b) / sq2).collect();
    let x2: Vec<f64> = x.iter().zip(y).map(|(a, b)| (a + b) / sq2).collect();
    let sd1 = std_dd(&x1, 1);
    let sd2 = std_dd(&x2, 1);
    put("SD1", sd1);
    put("SD2", sd2);
    put("SD1SD2", sd1 / sd2);
    put("S", std::f64::consts::PI * sd1 * sd2);
    let (tt, ll) = (4.0 * sd1, 4.0 * sd2);
    put("CSI", ll / tt);
    put("CVI", (ll * tt).log10());
    put("CSI_Modified", ll.powi(2) / tt);
    // fragmentation
    let diff: Vec<f64> = rri.windows(2).map(|w| w[1] - w[0]).collect();
    let sg: Vec<f64> = diff.iter().map(|v| np_sign(*v)).collect();
    let zc: Vec<usize> = (0..sg.len().saturating_sub(1)).filter(|&i| (sg[i + 1] - sg[i]).abs() > 0.0).collect();
    let nfr = diff.len() as f64 + 1.0;
    put("PIP", zc.len() as f64 / nfr);
    let acc: Vec<usize> = (0..diff.len()).filter(|&i| diff[i] > 0.0).collect();
    let dec: Vec<usize> = (0..diff.len()).filter(|&i| diff[i] < 0.0).collect();
    let mut lengths = find_consecutive(&acc);
    lengths.extend(find_consecutive(&dec));
    let lf: Vec<f64> = lengths.iter().map(|&l| l as f64).collect();
    put("IALS", 1.0 / mean_or_nan(&lf));
    let short: Vec<f64> = lf.iter().copied().filter(|&l| l < 3.0).collect();
    put("PSS", np_sum(&short) / np_sum(&lf));
    let alt = find_consecutive(&zc);
    let n4 = alt.iter().filter(|&&l| l >= 4).count() as f64;
    put("PAS", n4 / alt.len() as f64);
    // heart rate asymmetry
    let n = (rri.len() - 1) as f64;
    let d: Vec<f64> = x.iter().zip(y).map(|(a, b)| b - a).collect();
    let dec_i: Vec<usize> = (0..d.len()).filter(|&i| d[i] > 0.0).collect();
    let acc_i: Vec<usize> = (0..d.len()).filter(|&i| d[i] < 0.0).collect();
    let noch_i: Vec<usize> = (0..d.len()).filter(|&i| d[i] == 0.0).collect();
    let cx = np_mean(x);
    let cy = np_mean(y);
    let dist_l2: Vec<f64> = x.iter().zip(y).map(|(a, b)| ((a - cx) + (b - cy)).abs() / sq2).collect();
    let dist_all: Vec<f64> = x.iter().zip(y).map(|(a, b)| (b - a).abs() / sq2).collect();
    let theta: Vec<f64> = x.iter().zip(y).map(|(a, b)| (1f64.atan() - (b / a).atan()).abs()).collect();
    let s_all: Vec<f64> = x.iter().zip(y).zip(&theta).map(|((a, b), th)| 1.0 / 2.0 * th * (a * a + b * b).sqrt().powi(2)).collect();
    put("GI", (sum_idx(&dist_all, &dec_i) / np_sum(&dist_all)) * 100.0);
    put("SI", (sum_idx(&theta, &dec_i) / np_sum(&theta)) * 100.0);
    put("AI", (sum_idx(&s_all, &dec_i) / np_sum(&s_all)) * 100.0);
    let m = n - noch_i.len() as f64;
    put("PI", (acc_i.len() as f64 / m) * 100.0);
    let sq_idx = |v: &[f64], idx: &[usize]| -> f64 {
        let t: Vec<f64> = idx.iter().map(|&i| v[i] * v[i]).collect();
        np_sum(&t)
    };
    let sd1d = (sq_idx(&dist_all, &dec_i) / (n - 1.0)).sqrt();
    let sd1a = (sq_idx(&dist_all, &acc_i) / (n - 1.0)).sqrt();
    let sd1i = (sd1d.powi(2) + sd1a.powi(2)).sqrt();
    put("C1d", (sd1d / sd1i).powi(2));
    put("C1a", (sd1a / sd1i).powi(2));
    put("SD1d", sd1d);
    put("SD1a", sd1a);
    let lt_dec = sq_idx(&dist_l2, &dec_i) / (n - 1.0);
    let lt_acc = sq_idx(&dist_l2, &acc_i) / (n - 1.0);
    let lt_no = sq_idx(&dist_l2, &noch_i) / (n - 1.0);
    let sd2d = (lt_dec + 0.5 * lt_no).sqrt();
    let sd2a = (lt_acc + 0.5 * lt_no).sqrt();
    let sd2i = (sd2d.powi(2) + sd2a.powi(2)).sqrt();
    put("C2d", (sd2d / sd2i).powi(2));
    put("C2a", (sd2a / sd2i).powi(2));
    put("SD2d", sd2d);
    put("SD2a", sd2a);
    let sdnnd = (0.5 * (sd1d.powi(2) + sd2d.powi(2))).sqrt();
    let sdnna = (0.5 * (sd1a.powi(2) + sd2a.powi(2))).sqrt();
    let sdnn = (sdnnd.powi(2) + sdnna.powi(2)).sqrt();
    put("Cd", (sdnnd / sdnn).powi(2));
    put("Ca", (sdnna / sdnn).powi(2));
    put("SDNNd", sdnnd);
    put("SDNNa", sdnna);
    // DFA
    let (s_short, s_long) = dfa_scales(rri.len());
    put("DFA_alpha1", s_short.map_or(f64::NAN, |s| fractal_dfa(&rri, &s)));
    put("DFA_alpha2", s_long.map_or(f64::NAN, |s| fractal_dfa(&rri, &s)));
    // entropies
    let tol = 0.2 * std_dd(&rri, 1);
    put("ApEn", entropy_approximate(&rri, 2, tol));
    put("SampEn", entropy_sample(&rri, 2, tol));
    put("ShanEn", entropy_shannon(&rri));
    out
}

// ----------------------------------------------------------------------------- tables

/// All HRV indices of one recording / stage segment.
#[derive(Clone, Debug, Default)]
pub struct HrvResult {
    pub n_rpeaks: usize,
    pub duration_s: f64,
    /// ordered (neurokit column name, value)
    pub values: Vec<(String, f64)>,
}

impl HrvResult {
    pub fn get(&self, k: &str) -> Option<f64> {
        self.values.iter().find(|(n, _)| n == k).map(|(_, v)| *v)
    }
}

/// `hrv_time` + `hrv_frequency` + `hrv_nonlinear` (neurokit's `nk.hrv` column order).
pub fn hrv_all(peaks: &[i64], sampling_rate: f64) -> HrvResult {
    let mut values = hrv_time(peaks, sampling_rate);
    values.extend(hrv_frequency(peaks, sampling_rate));
    values.extend(hrv_nonlinear(peaks, sampling_rate));
    let duration_s = if peaks.len() >= 2 { (peaks[peaks.len() - 1] - peaks[0]) as f64 / sampling_rate } else { 0.0 };
    HrvResult { n_rpeaks: peaks.len(), duration_s, values }
}

/// Units of the HRV columns.
pub fn hrv_unit(col: &str) -> &'static str {
    let c = col.trim_start_matches("HRV_");
    match c {
        "MeanNN" | "SDNN" | "SDANN1" | "SDNNI1" | "SDANN2" | "SDNNI2" | "SDANN5" | "SDNNI5" | "RMSSD" | "SDSD" | "MedianNN"
        | "MadNN" | "IQRNN" | "Prc20NN" | "Prc80NN" | "MinNN" | "MaxNN" | "TINN" | "SD1" | "SD2" | "SD1d" | "SD1a" | "SD2d"
        | "SD2a" | "SDNNd" | "SDNNa" => "ms",
        "S" => "ms^2",
        "pNN50" | "pNN20" | "GI" | "SI" | "AI" | "PI" => "%",
        "ULF" | "VLF" | "LF" | "HF" | "VHF" | "TP" => "a.u. (PSD normalised to its max, integrated over Hz)",
        "ShanEn" => "bits",
        "CSI_Modified" => "ms",
        "CVI" => "log10(ms^2)",
        _ => "1",
    }
}

/// One row per (project, stage, patient) with neurokit's column names.
pub fn hrv_table(rows: &[(String, String, String, HrvResult)]) -> Table {
    let mut t = Table::new("HRV indices per patient-stage (neurokit2 0.3.0 hrv_time/hrv_frequency/hrv_nonlinear port)");
    t.push("project", "", Col::Str(rows.iter().map(|r| r.0.clone()).collect()));
    t.push("stage", "", Col::Str(rows.iter().map(|r| r.1.clone()).collect()));
    t.push("patient_id", "", Col::Str(rows.iter().map(|r| r.2.clone()).collect()));
    t.push("n_rpeaks", "count", Col::I64(rows.iter().map(|r| r.3.n_rpeaks as i64).collect()));
    t.push("duration_s", "s", Col::F64(rows.iter().map(|r| r.3.duration_s).collect()));
    let names: Vec<String> = HRV_TIME_COLUMNS.iter().chain(HRV_FREQ_COLUMNS).chain(HRV_NONLINEAR_COLUMNS).map(|s| s.to_string()).collect();
    for n in names {
        let v: Vec<f64> = rows.iter().map(|r| r.3.get(&n).unwrap_or(f64::NAN)).collect();
        t.push(&n, hrv_unit(&n), Col::F64N(v));
    }
    t
}

pub fn beat_table_parquet(project: &str, stage: &str, pid: &str, b: &BeatTable) -> Table {
    let n = b.rpeak_sample.len();
    let mut t = Table::new("R-peaks of the stage segment: sample index (segment sfreq), time and preceding RR interval");
    t.push("project", "", Col::Str(rep(project, n)));
    t.push("stage", "", Col::Str(rep(stage, n)));
    t.push("patient_id", "", Col::Str(rep(pid, n)));
    t.push("beat", "index", Col::I64((0..n as i64).collect()));
    t.push("rpeak_sample", "sample", Col::I64(b.rpeak_sample.clone()));
    t.push("rpeak_time_s", "s", Col::F64(b.rpeak_time_s.clone()));
    t.push("rr_ms", "ms", Col::F64N(b.rr_ms.clone()));
    t
}

pub fn write_hrv(path: &Path, rows: &[(String, String, String, HrvResult)]) -> Result<()> {
    hrv_table(rows).write(path, &[])
}

pub fn write_beats(path: &Path, project: &str, stage: &str, pid: &str, b: &BeatTable) -> Result<()> {
    beat_table_parquet(project, stage, pid, b).write(path, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arange_like_numpy() {
        // len(np.arange(0.3, 10.31, 0.01)) == 1001
        assert_eq!(np_arange(0.3, 10.31, 0.01).len(), 1001);
    }

    #[test]
    fn quadratic_spline_reproduces_quadratics() {
        let x: Vec<f64> = (0..12).map(|i| i as f64 * 0.7 + (i as f64).sqrt() * 0.1).collect();
        let q = |v: f64| 2.0 * v * v - 3.0 * v + 1.5;
        let y: Vec<f64> = x.iter().map(|&v| q(v)).collect();
        let xn: Vec<f64> = (0..50).map(|i| x[0] + i as f64 * (x[11] - x[0]) / 49.0).collect();
        let out = interp1d_quadratic(&x, &y, &xn).unwrap();
        for (a, b) in out.iter().zip(&xn) {
            assert!((a - q(*b)).abs() < 1e-10, "{a} vs {}", q(*b));
        }
        // constant fill outside the data range
        let o = interp1d_quadratic(&x, &y, &[x[0] - 1.0, x[11] + 1.0]).unwrap();
        assert_eq!(o, vec![y[0], y[11]]);
    }
}
