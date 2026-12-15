//! NumPy-faithful helpers used by the cleaning port (reductions, quantiles, corrcoef, ...).
//!
//! Reduction order matters for bit-level agreement:
//! * reductions along a contiguous axis (`axis=-1` of a C array, or a flat array) use numpy's
//!   pairwise summation (`np_sum`);
//! * reductions along `axis=0` of a C-contiguous 2-D array add the rows sequentially.

pub use crate::dsp::numeric::{np_mean, np_std, np_sum, np_var};

fn cmp_f(a: &f64, b: &f64) -> std::cmp::Ordering {
    a.partial_cmp(b).unwrap()
}

/// np.median (NaN-propagating). Selection instead of a full sort: the order statistics, and
/// hence the result, are identical to numpy's partition-based median.
pub fn np_median(a: &[f64]) -> f64 {
    let n = a.len();
    if n == 0 || a.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut v = a.to_vec();
    median_inplace(&mut v)
}

/// median of a NaN-free buffer (reordered in place).
pub fn median_inplace(v: &mut [f64]) -> f64 {
    let n = v.len();
    let (left, hi, _) = v.select_nth_unstable_by(n / 2, cmp_f);
    let hi = *hi;
    if n % 2 == 1 {
        hi
    } else {
        // np.mean of the two middle values
        let lo = left.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (lo + hi) / 2.0
    }
}

/// k-th smallest of a NaN-free buffer (reordered in place).
fn kth(v: &mut [f64], k: usize) -> f64 {
    *v.select_nth_unstable_by(k, cmp_f).1
}

/// Sort with NaN last (numpy sort order).
pub fn sort_nan_last(v: &mut [f64]) {
    v.sort_by(|a, b| match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ => a.partial_cmp(b).unwrap(),
    });
}

/// np.median (NaN-propagating).
pub fn median(a: &[f64]) -> f64 {
    np_median(a)
}

/// np.nanmedian of a 1-D array.
pub fn nanmedian(a: &[f64]) -> f64 {
    let v: Vec<f64> = a.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    np_median(&v)
}

/// pyprep.utils._mad of a 1-D array: median(|x - median(x)|).
pub fn mad(x: &[f64]) -> f64 {
    let m = np_median(x);
    if m.is_nan() {
        return f64::NAN;
    }
    let mut d: Vec<f64> = x.iter().map(|v| (v - m).abs()).collect();
    median_inplace(&mut d)
}

/// pyprep.utils._mat_quantile for a single 1-D vector (MATLAB-style quantile).
pub fn mat_quantile(arr: &[f64], q: f64) -> f64 {
    if arr.is_empty() {
        return f64::NAN;
    }
    let n = arr.iter().filter(|v| v.is_finite()).count();
    if n > 1 && !arr.iter().any(|v| v.is_nan()) {
        let mut s = arr.to_vec();
        let nf = n as f64;
        let q_adj = (q - 0.5) * nf / (nf - 1.0) + 0.5;
        let exact_idx = (nf - 1.0) * q_adj.clamp(0.0, 1.0);
        let pre_idx = exact_idx.floor();
        let post_idx = exact_idx.ceil();
        let pre = kth(&mut s, pre_idx as usize);
        let post = if post_idx == pre_idx { pre } else { kth(&mut s, post_idx as usize) };
        return pre + (post - pre) * (exact_idx - pre_idx);
    }
    let mut s = arr.to_vec();
    sort_nan_last(&mut s);
    if n > 1 {
        let nf = n as f64;
        let q_adj = (q - 0.5) * nf / (nf - 1.0) + 0.5;
        let exact_idx = (nf - 1.0) * q_adj.clamp(0.0, 1.0);
        let pre_idx = exact_idx.floor();
        let post_idx = exact_idx.ceil();
        let pre = s[pre_idx as usize];
        let post = s[post_idx as usize];
        pre + (post - pre) * (exact_idx - pre_idx)
    } else {
        s[0]
    }
}

/// pyprep.utils._mat_iqr of a 1-D vector.
pub fn mat_iqr(arr: &[f64]) -> f64 {
    mat_quantile(arr, 0.75) - mat_quantile(arr, 0.25)
}

/// np.ptp
pub fn ptp(a: &[f64]) -> f64 {
    let mut mx = f64::NEG_INFINITY;
    let mut mn = f64::INFINITY;
    for &v in a {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > mx {
            mx = v;
        }
        if v < mn {
            mn = v;
        }
    }
    mx - mn
}

/// Sum of rows, added sequentially (numpy reduction along axis 0 of a C array).
pub fn sum_axis0(rows: &[&[f64]]) -> Vec<f64> {
    let mut out = rows[0].to_vec();
    for r in &rows[1..] {
        for (o, v) in out.iter_mut().zip(r.iter()) {
            *o += *v;
        }
    }
    out
}

/// np.mean(rows, axis=0)
pub fn mean_axis0(rows: &[&[f64]]) -> Vec<f64> {
    let n = rows.len() as f64;
    let mut s = sum_axis0(rows);
    for v in s.iter_mut() {
        *v /= n;
    }
    s
}

/// np.nanmean(rows, axis=0): NaNs replaced by 0, sum, divide by count of non-NaN.
pub fn nanmean_axis0(rows: &[&[f64]]) -> Vec<f64> {
    let t = rows[0].len();
    let mut tot = vec![0.0; t];
    let mut cnt = vec![0usize; t];
    for (ri, r) in rows.iter().enumerate() {
        for j in 0..t {
            let v = r[j];
            let (x, c) = if v.is_nan() { (0.0, 0) } else { (v, 1) };
            if ri == 0 {
                tot[j] = x;
            } else {
                tot[j] += x;
            }
            cnt[j] += c;
        }
    }
    tot.iter().zip(cnt.iter()).map(|(s, &c)| s / c as f64).collect()
}

/// np.nanmedian(rows, axis=0) (small-axis masked path: (low + high) / 2 over non-NaN values).
pub fn nanmedian_axis0(rows: &[&[f64]]) -> Vec<f64> {
    let t = rows[0].len();
    let mut col = Vec::with_capacity(rows.len());
    (0..t)
        .map(|j| {
            col.clear();
            for r in rows {
                if !r[j].is_nan() {
                    col.push(r[j]);
                }
            }
            if col.is_empty() {
                return f64::NAN;
            }
            col.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let n = col.len();
            let h = n / 2;
            let l = if n % 2 == 1 { h } else { h - 1 };
            (col[l] + col[h]) / 2.0
        })
        .collect()
}

/// np.median(rows, axis=0) for many rows (NaN-propagating).
pub fn median_axis0(rows: &[&[f64]]) -> Vec<f64> {
    let t = rows[0].len();
    let mut col = vec![0.0; rows.len()];
    (0..t)
        .map(|j| {
            for (i, r) in rows.iter().enumerate() {
                col[i] = r[j];
            }
            np_median(&col)
        })
        .collect()
}

/// `np.corrcoef(x)` for the given rows -> full matrix (cov via dot products, multiplied by 1/(N-1),
/// divided by stddev[:,None] then stddev[None,:], clipped to [-1, 1]).
pub fn corrcoef(rows: &[&[f64]]) -> Vec<Vec<f64>> {
    let n = rows.len();
    let t = rows[0].len();
    let centered: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| {
            let m = np_sum(r) / t as f64;
            r.iter().map(|v| v - m).collect()
        })
        .collect();
    let fact = 1.0 / (t as f64 - 1.0);
    let mut c = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0;
            for k in 0..t {
                s += centered[i][k] * centered[j][k];
            }
            c[i][j] = s * fact;
            c[j][i] = c[i][j];
        }
    }
    let sd: Vec<f64> = (0..n).map(|i| c[i][i].sqrt()).collect();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let v = c[i][j] / sd[i] / sd[j];
            out[i][j] = if v.is_nan() { v } else { v.clamp(-1.0, 1.0) };
        }
    }
    out
}

/// Pearson correlation of a with b as `np.corrcoef(a, b)[0, 1]` would compute it.
pub fn corr_pair(a: &[f64], b: &[f64]) -> f64 {
    let t = a.len();
    let ma = np_sum(a) / t as f64;
    let mb = np_sum(b) / t as f64;
    let mut saa = 0.0;
    let mut sbb = 0.0;
    let mut sab = 0.0;
    for k in 0..t {
        let x = a[k] - ma;
        let y = b[k] - mb;
        saa += x * x;
        sbb += y * y;
        sab += x * y;
    }
    let fact = 1.0 / (t as f64 - 1.0);
    let (caa, cbb, cab) = (saa * fact, sbb * fact, sab * fact);
    let v = cab / caa.sqrt() / cbb.sqrt();
    if v.is_nan() {
        v
    } else {
        v.clamp(-1.0, 1.0)
    }
}

/// numpy linspace(start, stop, num, endpoint=False)
pub fn linspace_noend(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let step = (stop - start) / num as f64;
    (0..num).map(|i| i as f64 * step + start).collect()
}

/// np.argmin (first occurrence; NaN wins like numpy).
pub fn argmin(a: &[f64]) -> usize {
    crate::dsp::numeric::argmin(a)
}

/// np.searchsorted(a, v, side='right') on a sorted array.
pub fn searchsorted_right(a: &[f64], v: f64) -> usize {
    a.partition_point(|&x| x <= v)
}

/// Python / numpy round-half-to-even.
pub fn round_half_even(x: f64) -> f64 {
    x.round_ties_even()
}
