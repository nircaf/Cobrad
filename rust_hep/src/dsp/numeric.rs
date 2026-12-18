//! NumPy-faithful reductions (pairwise summation, mean/var/std, median, percentile).

/// `np.sum` / `np.add.reduce` of a 1-D float64 array: the reduction runs over buffers of
/// 8192 elements (NPY_BUFSIZE), each summed pairwise and accumulated into 0.0 in order.
pub fn np_sum(a: &[f64]) -> f64 {
    let mut s = 0.0;
    for chunk in a.chunks(8192) {
        s += pairwise_sum(chunk);
    }
    s
}

/// numpy's pairwise summation (`pairwise_sum` in umath loops, PW_BLOCKSIZE=128, 8-way unroll).
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

pub fn np_mean(a: &[f64]) -> f64 {
    np_sum(a) / a.len() as f64
}

/// np.var(a, ddof)
pub fn np_var(a: &[f64], ddof: usize) -> f64 {
    let m = np_mean(a);
    let sq: Vec<f64> = a.iter().map(|&v| {
        let d = v - m;
        d * d
    }).collect();
    np_sum(&sq) / (a.len() as f64 - ddof as f64)
}

pub fn np_std(a: &[f64], ddof: usize) -> f64 {
    np_var(a, ddof).sqrt()
}

/// np.nanmean / np.nanstd helpers (ignore NaN).
pub fn nan_filter(a: &[f64]) -> Vec<f64> {
    a.iter().copied().filter(|v| !v.is_nan()).collect()
}

pub fn np_median(a: &[f64]) -> f64 {
    let n = a.len();
    if n == 0 {
        return f64::NAN;
    }
    if a.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut v = a.to_vec();
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
    if n % 2 == 1 {
        v[n / 2]
    } else {
        // np.mean of the two middle values
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

pub fn np_nanmedian(a: &[f64]) -> f64 {
    np_median(&nan_filter(a))
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    // numpy _lerp: diff_b_a = b - a; lerp = a + diff*t; where t>=0.5 -> b - diff*(1-t)
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// np.percentile(a, q) with the default 'linear' method, on a pre-sorted slice.
pub fn percentile_sorted(v: &[f64], q: f64) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let virt = (n as f64 - 1.0) * (q / 100.0);
    let lo = virt.floor();
    let lo_i = (lo as isize).clamp(0, n as isize - 1) as usize;
    let hi_i = (lo_i + 1).min(n - 1);
    let t = virt - lo;
    lerp(v[lo_i], v[hi_i], t)
}

pub fn np_percentile(a: &[f64], q: f64) -> f64 {
    let mut v = a.to_vec();
    v.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    percentile_sorted(&v, q)
}

/// numpy linspace
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return vec![];
    }
    if num == 1 {
        return vec![start];
    }
    let div = (num - 1) as f64;
    let step = (stop - start) / div;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    y[num - 1] = stop;
    y
}

/// np.argmax (first occurrence), NaN-propagating like numpy (first NaN wins).
pub fn argmax(a: &[f64]) -> usize {
    let mut best = 0;
    for i in 0..a.len() {
        if a[i].is_nan() {
            return i;
        }
        if a[i] > a[best] {
            best = i;
        }
    }
    best
}

pub fn argmin(a: &[f64]) -> usize {
    let mut best = 0;
    for i in 0..a.len() {
        if a[i].is_nan() {
            return i;
        }
        if a[i] < a[best] {
            best = i;
        }
    }
    best
}

/// np.nanargmax / np.nanargmin
pub fn nanargmax(a: &[f64]) -> usize {
    let mut best: Option<usize> = None;
    for i in 0..a.len() {
        if a[i].is_nan() {
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) if a[i] > a[b] => best = Some(i),
            _ => {}
        }
    }
    best.unwrap_or(0)
}

pub fn nanargmin(a: &[f64]) -> usize {
    let mut best: Option<usize> = None;
    for i in 0..a.len() {
        if a[i].is_nan() {
            continue;
        }
        match best {
            None => best = Some(i),
            Some(b) if a[i] < a[b] => best = Some(i),
            _ => {}
        }
    }
    best.unwrap_or(0)
}

/// np.interp(x, xp, fp) for increasing xp.
pub fn interp(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let n = xp.len();
    x.iter()
        .map(|&xv| {
            if n == 1 {
                return fp[0];
            }
            if xv <= xp[0] {
                return fp[0];
            }
            if xv >= xp[n - 1] {
                return fp[n - 1];
            }
            // binary search: j such that xp[j] <= xv < xp[j+1]
            let j = match xp.binary_search_by(|p| p.partial_cmp(&xv).unwrap()) {
                Ok(j) => return fp[j],
                Err(j) => j - 1,
            };
            let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
            let r = slope * (xv - xp[j]) + fp[j];
            if r.is_nan() {
                let r2 = slope * (xv - xp[j + 1]) + fp[j + 1];
                if r2.is_nan() && fp[j] == fp[j + 1] {
                    return fp[j];
                }
                return r2;
            }
            r
        })
        .collect()
}
