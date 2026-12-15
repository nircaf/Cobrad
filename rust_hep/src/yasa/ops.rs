//! Bit-faithful ports of the numpy / scipy / antropy / pandas / sklearn primitives used by
//! `yasa.SleepStaging.fit` (yasa 0.6.5, antropy 0.2.3, scipy 1.15, pandas 2.2, sklearn 1.10).

use crate::dsp::numeric::{np_mean, np_sum, np_var, percentile_sorted};

fn sort_f64(v: &mut [f64]) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
}

/// `np.percentile(x, q)` (linear) for several q at once; NaN if x contains NaN.
pub fn percentiles(x: &[f64], qs: &[f64]) -> Vec<f64> {
    if x.iter().any(|v| v.is_nan()) {
        return vec![f64::NAN; qs.len()];
    }
    let mut v = x.to_vec();
    sort_f64(&mut v);
    qs.iter().map(|&q| percentile_sorted(&v, q)).collect()
}

/// `np.percentile(x, q)` via selection (same result as a full sort, O(n)).
pub fn percentile_select(x: &[f64], q: f64) -> f64 {
    let n = x.len();
    if n == 0 || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let virt = (n as f64 - 1.0) * (q / 100.0);
    let lo = virt.floor();
    let lo_i = (lo as isize).clamp(0, n as isize - 1) as usize;
    let mut v = x.to_vec();
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap();
    let (_, &mut a, right) = v.select_nth_unstable_by(lo_i, cmp);
    let b = if lo_i + 1 < n { right.iter().copied().fold(f64::INFINITY, f64::min) } else { a };
    let t = virt - lo;
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// `scipy.stats.iqr(x, rng=(25, 75))`
pub fn iqr(x: &[f64]) -> f64 {
    let p = percentiles(x, &[25.0, 75.0]);
    p[1] - p[0]
}

/// `scipy.stats.skew(x)` and `scipy.stats.kurtosis(x)` (bias=True, fisher=True) sharing the mean.
pub fn skew_kurt(x: &[f64]) -> (f64, f64) {
    let mean = np_mean(x);
    let a0: Vec<f64> = x.iter().map(|&v| v - mean).collect();
    let s2: Vec<f64> = a0.iter().map(|&v| v * v).collect();
    let s3: Vec<f64> = s2.iter().zip(&a0).map(|(&s, &a)| s * a).collect();
    let s4: Vec<f64> = s2.iter().map(|&s| s * s).collect();
    let m2 = np_mean(&s2);
    let m3 = np_mean(&s3);
    let m4 = np_mean(&s4);
    let e = f64::EPSILON * mean;
    let zero = m2 <= e * e;
    let skew = if zero { f64::NAN } else { m3 / m2.powf(1.5) };
    let kurt = (if zero { f64::NAN } else { m4 / (m2 * m2) }) - 3.0;
    (skew, kurt)
}

/// `antropy.num_zerocross(x)` = sum(diff(signbit(x)))
pub fn num_zerocross(x: &[f64]) -> usize {
    x.windows(2).filter(|w| w[0].is_sign_negative() != w[1].is_sign_negative()).count()
}

pub fn diff(x: &[f64]) -> Vec<f64> {
    x.windows(2).map(|w| w[1] - w[0]).collect()
}

/// `antropy.hjorth_params(x)` -> (mobility, complexity)
pub fn hjorth(x: &[f64], dx: &[f64]) -> (f64, f64) {
    let ddx = diff(dx);
    let x_var = np_var(x, 0);
    let dx_var = np_var(dx, 0);
    let ddx_var = np_var(&ddx, 0);
    let mob = (dx_var / x_var).sqrt();
    let com = (ddx_var / dx_var).sqrt() / mob;
    (mob, com)
}

/// `antropy.perm_entropy(x, order=3, delay=1, normalize=True)` (1-D fast path).
pub fn perm_entropy3(x: &[f64]) -> f64 {
    if x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let n_embed = x.len() - 2;
    // bit_key -> ordinal via _PE3_REMAP[_PE3_LOOKUP[bit_key]]
    const KEY_TO_ORD: [usize; 8] = [0, 1, 0, 4, 2, 0, 3, 5];
    let mut counts = [0u64; 6];
    for i in 0..n_embed {
        let (c0, c1, c2) = (x[i], x[i + 1], x[i + 2]);
        let key = ((c0 <= c1) as usize) << 2 | ((c0 <= c2) as usize) << 1 | (c1 <= c2) as usize;
        counts[KEY_TO_ORD[key]] += 1;
    }
    let mut s = 0.0f64;
    for &c in &counts {
        let p = c as f64 / n_embed as f64;
        let lp = if p > 0.0 { p.log2() } else { 0.0 };
        s += p * lp;
    }
    let mut r = -s;
    r /= 6f64.log2();
    r.max(0.0).min(1.0)
}

/// `antropy.higuchi_fd(x, kmax=10)` (numba loop order).
pub fn higuchi_fd(x: &[f64], kmax: usize) -> f64 {
    let n_times = x.len();
    let mut x_reg = vec![0.0; kmax];
    let mut y_reg = vec![0.0; kmax];
    for k in 1..=kmax {
        let mut lm = vec![0.0; k];
        for m in 0..k {
            let mut ll = 0.0f64;
            let n_max = ((n_times - m - 1) as f64 / k as f64).floor() as usize;
            for j in 1..=n_max {
                ll += (x[m + j * k] - x[m + (j - 1) * k]).abs();
            }
            ll /= k as f64;
            ll *= (n_times - 1) as f64 / (k * n_max) as f64;
            lm[m] = ll;
        }
        let mut m_lm = 0.0f64;
        for &v in &lm {
            m_lm += v;
        }
        m_lm /= k as f64;
        x_reg[k - 1] = (1.0 / k as f64).ln();
        y_reg[k - 1] = if m_lm > 0.0 { m_lm.ln() } else { f64::NEG_INFINITY };
    }
    // antropy.utils._linear_regression
    let n = kmax as f64;
    let (mut sx2, mut sx, mut sy, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for j in 0..kmax {
        sx2 += x_reg[j] * x_reg[j];
        sx += x_reg[j];
        sxy += x_reg[j] * y_reg[j];
        sy += y_reg[j];
    }
    let den = n * sx2 - sx * sx;
    let num = n * sxy - sx * sy;
    num / (den + 1e-9)
}

/// `antropy.petrosian_fd(x)` given dx = diff(x)
pub fn petrosian_fd(n: usize, dx: &[f64]) -> f64 {
    let nzc = num_zerocross(dx) as f64;
    let nn = n as f64;
    let l = nn.log10();
    l / (l + (nn / (nn + 0.4 * nzc)).log10())
}

/// `scipy.integrate.simpson(y, dx=dx)` for a 1-D array.
pub fn simpson(y: &[f64], dx: f64) -> f64 {
    let n = y.len();
    let basic = |stop: usize| -> f64 {
        // slices [0:stop:2], [1:stop+1:2], [2:stop+2:2]
        let mut t = Vec::with_capacity(stop / 2 + 1);
        let mut i = 0;
        while i < stop {
            t.push(y[i] + 4.0 * y[i + 1] + y[i + 2]);
            i += 2;
        }
        let mut r = np_sum(&t);
        r *= dx / 3.0;
        r
    };
    if n % 2 == 0 {
        let mut result = 0.0f64;
        let mut val = 0.0f64;
        if n == 2 {
            val += 0.5 * dx * (y[1] + y[0]);
        } else {
            result = basic(n - 3);
            let (h0, h1) = (dx, dx);
            let den = 6.0 * (h1 + h0);
            let alpha = if den != 0.0 { (2.0 * (h1 * h1) + 3.0 * h0 * h1) / den } else { 0.0 };
            let den = 6.0 * h0;
            let beta = if den != 0.0 { ((h1 * h1) + 3.0 * h0 * h1) / den } else { 0.0 };
            let den = 6.0 * h0 * (h0 + h1);
            let eta = if den != 0.0 { (1.0 * h1.powf(3.0)) / den } else { 0.0 };
            result += alpha * y[n - 1] + beta * y[n - 2] - eta * y[n - 3];
        }
        result + val
    } else if n < 3 {
        // N == 1: _basic_simpson over an empty slice -> 0
        0.0
    } else {
        basic(n - 2)
    }
}

/// pandas `_prep_values`: float64 with +-inf replaced by NaN.
fn prep_values(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&v| if v.is_infinite() { f64::NAN } else { v }).collect()
}

/// `Series.rolling(window=len(weights), center=True, min_periods=1, win_type=...).mean()`
/// (pandas `Window._apply` + `roll_weighted_mean`).
pub fn rolling_weighted_mean_centered(values: &[f64], weights: &[f64], minp: usize) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return vec![];
    }
    let win_n = weights.len();
    let offset = (win_n - 1) / 2;
    let mut x = prep_values(values);
    x.extend(std::iter::repeat(f64::NAN).take(offset));
    let in_n = x.len();
    let mut output = vec![0.0f64; in_n];
    let mut counts = vec![0.0f64; in_n];
    let mut tot_wgt = vec![0.0f64; in_n];
    let minp = minp.max(1).min(win_n);
    for win_i in 0..win_n {
        let val_win = weights[win_i];
        if val_win.is_nan() {
            continue;
        }
        let upper = in_n as isize - (win_n - win_i) as isize + 1;
        for in_i in 0..upper.max(0) as usize {
            let val_in = x[in_i];
            if !val_in.is_nan() {
                let o = in_i + (win_n - win_i) - 1;
                output[o] += val_in * val_win;
                counts[o] += 1.0;
                tot_wgt[o] += val_win;
            }
        }
    }
    for i in 0..in_n {
        if counts[i] < minp as f64 {
            output[i] = f64::NAN;
        } else {
            output[i] /= tot_wgt[i];
        }
    }
    output[offset..offset + n].to_vec()
}

/// `Series.rolling(window, min_periods=minp).mean()` (pandas `roll_mean`, Kahan add/remove).
pub fn rolling_mean_trailing(values: &[f64], window: usize, minp: usize) -> Vec<f64> {
    let x = prep_values(values);
    let n = x.len();
    let mut out = vec![0.0; n];
    let (mut nobs, mut neg_ct) = (0i64, 0i64);
    let (mut sum_x, mut comp_add, mut comp_rem) = (0.0f64, 0.0f64, 0.0f64);
    let mut num_same = 0i64;
    let mut prev_value = 0.0f64;
    let start = |i: usize| (i + 1).saturating_sub(window);
    let end = |i: usize| i + 1;
    fn add(val: f64, nobs: &mut i64, sum_x: &mut f64, neg_ct: &mut i64, comp: &mut f64, num_same: &mut i64, prev: &mut f64) {
        if !val.is_nan() {
            *nobs += 1;
            let y = val - *comp;
            let t = *sum_x + y;
            *comp = t - *sum_x - y;
            *sum_x = t;
            if val.is_sign_negative() {
                *neg_ct += 1;
            }
            if val == *prev {
                *num_same += 1;
            } else {
                *num_same = 1;
            }
            *prev = val;
        }
    }
    fn remove(val: f64, nobs: &mut i64, sum_x: &mut f64, neg_ct: &mut i64, comp: &mut f64) {
        if !val.is_nan() {
            *nobs -= 1;
            let y = -val - *comp;
            let t = *sum_x + y;
            *comp = t - *sum_x - y;
            *sum_x = t;
            if val.is_sign_negative() {
                *neg_ct -= 1;
            }
        }
    }
    for i in 0..n {
        let (s, e) = (start(i), end(i));
        if i == 0 || s >= end(i - 1) {
            comp_add = 0.0;
            comp_rem = 0.0;
            sum_x = 0.0;
            nobs = 0;
            neg_ct = 0;
            prev_value = x[s];
            num_same = 0;
            for j in s..e {
                add(x[j], &mut nobs, &mut sum_x, &mut neg_ct, &mut comp_add, &mut num_same, &mut prev_value);
            }
        } else {
            for j in start(i - 1)..s {
                remove(x[j], &mut nobs, &mut sum_x, &mut neg_ct, &mut comp_rem);
            }
            for j in end(i - 1)..e {
                add(x[j], &mut nobs, &mut sum_x, &mut neg_ct, &mut comp_add, &mut num_same, &mut prev_value);
            }
        }
        out[i] = if nobs >= minp as i64 && nobs > 0 {
            let mut r = sum_x / nobs as f64;
            if num_same >= nobs {
                r = prev_value;
            } else if neg_ct == 0 && r < 0.0 {
                r = 0.0;
            } else if neg_ct == nobs && r > 0.0 {
                r = 0.0;
            }
            r
        } else {
            f64::NAN
        };
    }
    out
}

/// `sklearn.preprocessing.robust_scale(col, quantile_range=(5, 95))` for one column.
pub fn robust_scale_column(x: &[f64]) -> Vec<f64> {
    let mut v: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    sort_f64(&mut v);
    let (center, q5, q95) = if v.is_empty() {
        (f64::NAN, f64::NAN, f64::NAN)
    } else {
        let n = v.len();
        let med = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
        (med, percentile_sorted(&v, 5.0), percentile_sorted(&v, 95.0))
    };
    let mut scale = q95 - q5;
    if scale < 10.0 * f64::EPSILON {
        scale = 1.0;
    }
    x.iter().map(|&xi| (xi - center) / scale).collect()
}
