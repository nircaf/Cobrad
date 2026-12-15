//! R-peak polarity check of EEG HEP channels (`should_flip_eeg_around_r_peak` and helpers).

use super::npops::{ddot, nanmean, nanmedian, savgol_filter_interp};
use crate::dsp::scipy_signal::median_filter;
use regex::Regex;

/// `_smooth_rpeak_window(values, times, smooth_ms=25)`
pub fn smooth_rpeak_window(values: &[f64], times: &[f64]) -> Vec<f64> {
    let n = values.len();
    if n < 5 {
        return values.to_vec();
    }
    let dt = if times.len() > 1 {
        let d: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
        nanmedian(&d)
    } else {
        0.0
    };
    let mf = || median_filter(values, 3.min(n));
    if !dt.is_finite() || dt <= 0.0 {
        return mf();
    }
    let mut win = ((25.0 / 1000.0) / dt).round_ties_even() as i64;
    win = win.max(5);
    if win % 2 == 0 {
        win += 1;
    }
    if win >= n as i64 {
        win = if n % 2 == 0 { n as i64 - 1 } else { n as i64 };
    }
    if win < 5 {
        return mf();
    }
    savgol_filter_interp(values, win as usize, 2)
}

/// `_linear_slope(x, y)`
pub fn linear_slope(x: &[f64], y: &[f64]) -> f64 {
    let (xs, ys): (Vec<f64>, Vec<f64>) =
        x.iter().zip(y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(a, b)| (*a, *b)).unzip();
    if xs.len() < 2 {
        return f64::NAN;
    }
    let mx = nanmean(&xs);
    let xc: Vec<f64> = xs.iter().map(|v| v - mx).collect();
    let denom = ddot(&xc, &xc);
    if denom <= 1e-18 {
        return f64::NAN;
    }
    let my = nanmean(&ys);
    let yc: Vec<f64> = ys.iter().map(|v| v - my).collect();
    ddot(&xc, &yc) / denom
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ShapeEval {
    pub is_clear: bool,
    pub reason: String,
    pub prominence: f64,
    pub prominence_threshold: f64,
    pub slope_threshold: f64,
    pub left_slope: f64,
    pub right_slope: f64,
}

fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

fn nanmax(v: &[f64]) -> f64 {
    let mut m = f64::NAN;
    for &x in v {
        if !x.is_nan() && (m.is_nan() || x > m) {
            m = x;
        }
    }
    m
}
fn nanmin(v: &[f64]) -> f64 {
    let mut m = f64::NAN;
    for &x in v {
        if !x.is_nan() && (m.is_nan() || x < m) {
            m = x;
        }
    }
    m
}

/// `_evaluate_rpeak_extremum_shape(times, values, idx, kind, flank_ms=35)`; valley when `valley`.
pub fn evaluate_rpeak_extremum_shape(times: &[f64], values: &[f64], idx: usize, valley: bool) -> ShapeEval {
    let n = values.len();
    let not_clear = |reason: &str| ShapeEval {
        is_clear: false,
        reason: reason.to_string(),
        prominence: 0.0,
        left_slope: f64::NAN,
        right_slope: f64::NAN,
        ..Default::default()
    };
    if idx <= 1 || idx + 2 >= n {
        return not_clear("edge_candidate");
    }
    let center_t = times[idx];
    let flank = 35.0 / 1000.0;
    let mut left: Vec<usize> = (0..n).filter(|&i| times[i] >= center_t - flank && times[i] < center_t).collect();
    let mut right: Vec<usize> = (0..n).filter(|&i| times[i] > center_t && times[i] <= center_t + flank).collect();
    if left.len() < 2 {
        left = (idx.saturating_sub(3)..idx).collect();
    }
    if right.len() < 2 {
        right = (idx + 1..n.min(idx + 4)).collect();
    }
    if left.len() < 2 || right.len() < 2 {
        return not_clear("insufficient_flank_points");
    }
    let lt: Vec<f64> = left.iter().map(|&i| times[i]).collect();
    let lv: Vec<f64> = left.iter().map(|&i| values[i]).collect();
    let rt: Vec<f64> = right.iter().map(|&i| times[i]).collect();
    let rv: Vec<f64> = right.iter().map(|&i| values[i]).collect();
    let left_slope = linear_slope(&lt, &lv);
    let right_slope = linear_slope(&rt, &rv);
    let center = values[idx];
    let left_level = nanmedian(&lv);
    let right_level = nanmedian(&rv);
    let local_range = nanmax(values) - nanmin(values);
    let noise = if n > 3 {
        let d: Vec<f64> = values.windows(2).map(|w| w[1] - w[0]).collect();
        let md = nanmedian(&d);
        let ad: Vec<f64> = d.iter().map(|v| (v - md).abs()).collect();
        nanmedian(&ad)
    } else {
        0.0
    };
    let pthr = py_max(py_max(2.5 * noise, 0.12 * local_range), 1e-12);
    let sthr = pthr / py_max(flank, 1e-6) * 0.20;
    let (prominence, has_shape) = if valley {
        (
            py_min(left_level - center, right_level - center),
            left_slope.is_finite() && right_slope.is_finite() && left_slope < -sthr && right_slope > sthr,
        )
    } else {
        (
            py_min(center - left_level, center - right_level),
            left_slope.is_finite() && right_slope.is_finite() && left_slope > sthr && right_slope < -sthr,
        )
    };
    let is_clear = has_shape && prominence >= pthr;
    ShapeEval {
        is_clear,
        reason: if is_clear { "clear_shape" } else { "weak_or_noisy_shape" }.to_string(),
        prominence: py_max(prominence, 0.0),
        prominence_threshold: pthr,
        slope_threshold: sthr,
        left_slope,
        right_slope,
    }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct FlipInfo {
    pub flip: bool,
    pub reason: String,
    pub window_min_amp: f64,
    pub window_max_amp: f64,
    pub valley: ShapeEval,
    pub peak: ShapeEval,
}

fn nanargmin(v: &[f64]) -> usize {
    crate::dsp::numeric::nanargmin(v)
}
fn nanargmax(v: &[f64]) -> usize {
    crate::dsp::numeric::nanargmax(v)
}

/// `should_flip_eeg_around_r_peak(trace, times, 0.10, 0.10)`
pub fn should_flip_eeg_around_r_peak(trace: &[f64], times: &[f64]) -> (bool, Option<FlipInfo>) {
    if trace.len() != times.len() {
        return (false, None);
    }
    let sel: Vec<usize> = (0..times.len()).filter(|&i| times[i] >= -0.10 && times[i] <= 0.10).collect();
    if sel.is_empty() {
        return (false, None);
    }
    let fin: Vec<usize> = sel.into_iter().filter(|&i| trace[i].is_finite()).collect();
    if fin.is_empty() {
        return (false, None);
    }
    let wt: Vec<f64> = fin.iter().map(|&i| times[i]).collect();
    let wv: Vec<f64> = fin.iter().map(|&i| trace[i]).collect();
    if wv.len() < 5 {
        return (false, None);
    }
    let sm = smooth_rpeak_window(&wv, &wt);
    if sm.iter().all(|v| v.is_nan()) {
        // np.nanargmin raises ValueError on an all-NaN slice
        return (false, None);
    }
    let min_idx = nanargmin(&sm);
    let max_idx = nanargmax(&sm);
    let valley = evaluate_rpeak_extremum_shape(&wt, &sm, min_idx, true);
    let peak = evaluate_rpeak_extremum_shape(&wt, &sm, max_idx, false);
    let (flip, reason) = match (valley.is_clear, peak.is_clear) {
        (true, false) => (true, "clear_r_peak_valley"),
        (false, true) => (false, "clear_r_peak_peak"),
        (true, true) => {
            let f = valley.prominence > peak.prominence;
            (f, if f { "valley_stronger_than_peak" } else { "peak_stronger_than_valley" })
        }
        _ => (false, "no_clear_r_peak_extremum"),
    };
    (
        flip,
        Some(FlipInfo {
            flip,
            reason: reason.to_string(),
            window_min_amp: sm[min_idx],
            window_max_amp: sm[max_idx],
            valley,
            peak,
        }),
    )
}

/// Indices (into the HEP channel list) of standard 10-20 style names used by the flip step.
pub fn flip_candidate_indices(ch_names: &[String]) -> Vec<usize> {
    let r1 = Regex::new(r"^[A-Za-z]{1,3}[0-9]+$").unwrap();
    let r2 = Regex::new(r"(?i)^[A-Za-z]{1,2}z$").unwrap();
    ch_names
        .iter()
        .enumerate()
        .filter(|(_, c)| r1.is_match(c) || r2.is_match(c))
        .map(|(i, _)| i)
        .collect()
}
