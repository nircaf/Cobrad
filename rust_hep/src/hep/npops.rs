//! Bit-level emulation of the numpy / scipy kernels whose summation order matters for the
//! HEP stage: `np.dot` (OpenBLAS ddot), `np.convolve` / `np.correlate`, scipy's FIR `lfilter`
//! path, `scipy.ndimage.convolve1d` (used by `savgol_filter`), `np.polyfit`, `np.nanmean`, ...
//!
//! numpy 2.x wheels link scipy-openblas (0.3.27, DYNAMIC_ARCH). On an AVX-512 CPU its ddot is
//! the SkylakeX kernel: blocks of 32 with four 8-lane FMA accumulators, then blocks of 16 with
//! four 4-lane FMA accumulators, a fixed horizontal reduction and an FMA scalar tail. The
//! emulation below reproduces `np.dot` bit-for-bit on that hardware (checked against numpy).

use crate::dsp::numeric::np_sum;

#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

#[inline(always)]
fn ddot_impl(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let n1 = n & !15usize;
    let mut dot = 0.0f64;
    if n1 > 0 {
        let mut acc = [[0.0f64; 4]; 4];
        let mut i = 0usize;
        let n32 = n1 & !31usize;
        if n32 > 0 {
            let mut acc5 = [[0.0f64; 8]; 4];
            while i < n32 {
                for b in 0..4 {
                    for l in 0..8 {
                        let k = i + 8 * b + l;
                        acc5[b][l] = fma(x[k], y[k], acc5[b][l]);
                    }
                }
                i += 32;
            }
            for b in 0..4 {
                for l in 0..4 {
                    acc[b][l] = acc5[b][l] + acc5[b][l + 4];
                }
            }
        }
        while i < n1 {
            for b in 0..4 {
                for l in 0..4 {
                    let k = i + 4 * b + l;
                    acc[b][l] = fma(x[k], y[k], acc[b][l]);
                }
            }
            i += 16;
        }
        let mut a = [0.0f64; 4];
        for l in 0..4 {
            a[l] = ((acc[0][l] + acc[1][l]) + acc[2][l]) + acc[3][l];
        }
        let h0 = a[0] + a[2];
        let h1 = a[1] + a[3];
        dot = h0 + h1;
    }
    for i in n1..n {
        dot = fma(y[i], x[i], dot);
    }
    dot
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn ddot_fma(x: &[f64], y: &[f64]) -> f64 {
    ddot_impl(x, y)
}

/// `np.dot(x, y)` for contiguous 1-D float64 vectors (OpenBLAS SkylakeX ddot emulation).
pub fn ddot(x: &[f64], y: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("fma") {
            return unsafe { ddot_fma(x, y) };
        }
    }
    ddot_impl(x, y)
}

/// numpy `small_correlate` path (kernel length <= 11): plain sequential multiply-add.
fn small_dot(x: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..x.len() {
        s += x[i] * y[i];
    }
    s
}

/// `np.correlate(a, v, mode)` core (`_pyarray_correlate`) for real inputs with len(a) >= len(v).
/// mode: 0 = valid, 1 = same, 2 = full.
fn pyarray_correlate(a: &[f64], v: &[f64], mode: u8) -> Vec<f64> {
    let n1 = a.len();
    let n = v.len();
    let (n_left, n_right, length) = match mode {
        0 => (0usize, 0usize, n1 - n + 1),
        1 => (n / 2, n - n / 2 - 1, n1),
        _ => (n - 1, n - 1, n1 + n - 1),
    };
    let mut out = Vec::with_capacity(length);
    // first n_left outputs: a[0..m] . v[n_left - i ..]
    let mut m = n - n_left;
    for i in 0..n_left {
        let off = n_left - i;
        out.push(ddot(&a[..m], &v[off..off + m]));
        m += 1;
    }
    // middle: full overlaps
    let mid = n1 - n + 1;
    if n <= 11 {
        for i in 0..mid {
            out.push(small_dot(&a[i..i + n], v));
        }
    } else {
        for i in 0..mid {
            out.push(ddot(&a[i..i + n], v));
        }
    }
    // last n_right outputs
    let mut m = n;
    for i in 0..n_right {
        m -= 1;
        let st = mid + i;
        out.push(ddot(&a[st..st + m], &v[..m]));
    }
    out
}

/// `np.convolve(a, v, mode)` (mode 1 = 'same', 2 = 'full').
pub fn np_convolve(a: &[f64], v: &[f64], mode: u8) -> Vec<f64> {
    let (a, v) = if v.len() > a.len() { (v, a) } else { (a, v) };
    let vr: Vec<f64> = v.iter().rev().copied().collect();
    pyarray_correlate(a, &vr, mode)
}

/// `np.correlate(a, v)` (mode='valid') for len(a) >= len(v).
pub fn np_correlate_valid(a: &[f64], v: &[f64]) -> Vec<f64> {
    pyarray_correlate(a, v, 0)
}

/// `scipy.signal.lfilter(b, [1], x, zi)` (the FIR / np.convolve branch).
pub fn lfilter_fir(b: &[f64], x: &[f64], zi: &[f64]) -> Vec<f64> {
    let mut full = np_convolve(b, x, 2);
    for (k, z) in zi.iter().enumerate() {
        if k < full.len() {
            full[k] += z;
        }
    }
    full.truncate(full.len() + 1 - b.len());
    full
}

/// `scipy.signal.lfilter_zi(b, [1])`: solution of (I - companion(a).T) zi = b[1:]
/// (upper bidiagonal system -> back substitution, as LAPACK gesv does for it).
pub fn lfilter_zi_fir(b: &[f64]) -> Vec<f64> {
    let m = b.len() - 1;
    let mut zi = vec![0.0; m];
    if m == 0 {
        return zi;
    }
    let rhs: Vec<f64> = (0..m).map(|i| b[i + 1] - 0.0 * b[0]).collect();
    zi[m - 1] = rhs[m - 1];
    for k in (0..m - 1).rev() {
        zi[k] = rhs[k] - (-1.0) * zi[k + 1];
    }
    zi
}

/// `scipy.signal.filtfilt(b, [1], x)` (padtype='odd', padlen=3*len(b)); caller checks the length.
pub fn filtfilt_fir(b: &[f64], x: &[f64]) -> Vec<f64> {
    let padlen = 3 * b.len().max(1);
    let n = x.len();
    let mut ext = Vec::with_capacity(n + 2 * padlen);
    let x0 = x[0];
    for i in (1..=padlen).rev() {
        ext.push(2.0 * x0 - x[i]);
    }
    ext.extend_from_slice(x);
    let xl = x[n - 1];
    for i in 0..padlen {
        ext.push(2.0 * xl - x[n - 2 - i]);
    }
    let zi = lfilter_zi_fir(b);
    let z0: Vec<f64> = zi.iter().map(|&v| v * ext[0]).collect();
    let y = lfilter_fir(b, &ext, &z0);
    let y0 = *y.last().unwrap();
    let yr: Vec<f64> = y.iter().rev().copied().collect();
    let z1: Vec<f64> = zi.iter().map(|&v| v * y0).collect();
    let y2 = lfilter_fir(b, &yr, &z1);
    let out: Vec<f64> = y2.iter().rev().copied().collect();
    out[padlen..padlen + n].to_vec()
}

/// `np.nanmean(a)` for a 1-D contiguous array (NaN -> 0 then pairwise sum / count).
pub fn nanmean(a: &[f64]) -> f64 {
    let z: Vec<f64> = a.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
    let cnt = a.iter().filter(|v| !v.is_nan()).count();
    np_sum(&z) / cnt as f64
}

/// `np.nanstd(a)` (ddof=0) for a 1-D contiguous array, numpy `_nanvar` arithmetic.
pub fn nanstd(a: &[f64]) -> f64 {
    let mut arr: Vec<f64> = a.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
    let cnt = a.iter().filter(|v| !v.is_nan()).count();
    let avg = np_sum(&arr) / cnt as f64;
    for (i, v) in arr.iter_mut().enumerate() {
        if a[i].is_nan() {
            *v = 0.0;
        } else {
            let d = *v - avg;
            *v = d * d;
        }
    }
    (np_sum(&arr) / cnt as f64).sqrt()
}

/// `np.nanmedian` for small 1-D arrays.
pub fn nanmedian(a: &[f64]) -> f64 {
    crate::dsp::numeric::np_nanmedian(a)
}

// ----------------------------------------------------------------------------- savgol

/// Min-norm least squares (scipy.linalg.lstsq / gelsd equivalent up to rounding).
fn lstsq(a: &nalgebra::DMatrix<f64>, y: &nalgebra::DVector<f64>, rcond: f64) -> Vec<f64> {
    let svd = a.clone().svd(true, true);
    let smax = svd.singular_values.iter().cloned().fold(0.0, f64::max);
    let x = svd.solve(y, rcond * smax).expect("lstsq");
    x.iter().copied().collect()
}

/// `scipy.signal.savgol_coeffs(window_length, polyorder)` (deriv=0, use='conv', pos=centre).
pub fn savgol_coeffs(window_length: usize, polyorder: usize) -> Vec<f64> {
    let halflen = window_length / 2;
    let pos = if window_length % 2 == 0 { halflen as f64 - 0.5 } else { halflen as f64 };
    let mut x: Vec<f64> = (0..window_length).map(|i| -pos + i as f64).collect();
    x.reverse();
    let a = nalgebra::DMatrix::from_fn(polyorder + 1, window_length, |o, j| x[j].powi(o as i32));
    let mut y = nalgebra::DVector::zeros(polyorder + 1);
    y[0] = 1.0;
    let rcond = f64::EPSILON * window_length.max(polyorder + 1) as f64;
    lstsq(&a, &y, rcond)
}

/// `scipy.ndimage.convolve1d(x, w, mode='constant', cval=0)` incl. NI_Correlate1D's
/// symmetric / antisymmetric fast paths (summation order matters at the ulp level).
pub fn ndimage_convolve1d_constant(x: &[f64], weights: &[f64]) -> Vec<f64> {
    let fw: Vec<f64> = weights.iter().rev().copied().collect();
    let flen = fw.len();
    let size1 = flen / 2;
    let size2 = flen - size1 - 1;
    // convolve1d: origin = -0; even length -> origin -= 1. correlate1d origin shifts the window.
    let origin: isize = if flen % 2 == 0 { -1 } else { 0 };
    let mut symmetric = 0i32;
    if flen & 1 == 1 {
        symmetric = 1;
        for ii in 1..=flen / 2 {
            if (fw[ii + size1] - fw[size1 - ii]).abs() > f64::EPSILON {
                symmetric = 0;
                break;
            }
        }
        if symmetric == 0 {
            symmetric = -1;
            for ii in 1..=flen / 2 {
                if (fw[size1 + ii] + fw[size1 - ii]).abs() > f64::EPSILON {
                    symmetric = 0;
                    break;
                }
            }
        }
    }
    let n = x.len() as isize;
    let get = |k: isize| -> f64 {
        if k < 0 || k >= n {
            0.0
        } else {
            x[k as usize]
        }
    };
    let c = size1 as isize;
    (0..n)
        .map(|ll| {
            let base = ll + origin;
            let il = |jj: isize| get(base + jj);
            let w = |jj: isize| fw[(c + jj) as usize];
            if symmetric > 0 {
                let mut o = il(0) * w(0);
                for jj in -c..0 {
                    o += (il(jj) + il(-jj)) * w(jj);
                }
                o
            } else if symmetric < 0 {
                let mut o = il(0) * w(0);
                for jj in -c..0 {
                    o += (il(jj) - il(-jj)) * w(jj);
                }
                o
            } else {
                let s2 = size2 as isize;
                let mut o = il(s2) * w(s2);
                for jj in -c..s2 {
                    o += il(jj) * w(jj);
                }
                o
            }
        })
        .collect()
}

/// `np.polyfit(arange(len(y)), y, deg)` followed by `np.polyval(c, at)`.
fn polyfit_polyval(y: &[f64], deg: usize, at: &[f64]) -> Vec<f64> {
    let n = y.len();
    let order = deg + 1;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 + 0.0).collect();
    // vander(x, order): columns x^(order-1) ... x^0
    let mut lhs: Vec<Vec<f64>> = (0..n).map(|i| (0..order).map(|j| xs[i].powi((order - 1 - j) as i32)).collect()).collect();
    let scale: Vec<f64> = (0..order)
        .map(|j| {
            let col: Vec<f64> = (0..n).map(|i| lhs[i][j] * lhs[i][j]).collect();
            np_sum(&col).sqrt()
        })
        .collect();
    for row in lhs.iter_mut() {
        for j in 0..order {
            row[j] /= scale[j];
        }
    }
    let a = nalgebra::DMatrix::from_fn(n, order, |i, j| lhs[i][j]);
    let yv = nalgebra::DVector::from_column_slice(y);
    let rcond = n as f64 * f64::EPSILON;
    let c0 = lstsq(&a, &yv, rcond);
    let c: Vec<f64> = c0.iter().zip(&scale).map(|(c, s)| c / s).collect();
    at.iter()
        .map(|&t| {
            let mut acc = 0.0 * t;
            for &pv in &c {
                acc = acc * t + pv;
            }
            acc
        })
        .collect()
}

/// `scipy.signal.savgol_filter(x, window_length, polyorder, mode='interp')` (caller checks sizes).
pub fn savgol_filter_interp(x: &[f64], window_length: usize, polyorder: usize) -> Vec<f64> {
    let coeffs = savgol_coeffs(window_length, polyorder);
    let mut y = ndimage_convolve1d_constant(x, &coeffs);
    let n = x.len();
    let half = window_length / 2;
    let left_at: Vec<f64> = (0..half).map(|v| v as f64).collect();
    let lv = polyfit_polyval(&x[..window_length], polyorder, &left_at);
    y[..half].copy_from_slice(&lv);
    let right_at: Vec<f64> = (window_length - half..window_length).map(|v| v as f64).collect();
    let rv = polyfit_polyval(&x[n - window_length..], polyorder, &right_at);
    y[n - half..].copy_from_slice(&rv);
    y
}

// ----------------------------------------------------------------------------- butter (bit-exact)

use rustfft::num_complex::Complex64 as C64;

/// numpy complex division (Smith's algorithm, numpy `@TYPE@_divide` loop).
pub fn cdiv(a: C64, b: C64) -> C64 {
    let (in1r, in1i, in2r, in2i) = (a.re, a.im, b.re, b.im);
    let in2r_abs = in2r.abs();
    let in2i_abs = in2i.abs();
    if in2r_abs >= in2i_abs {
        if in2r_abs == 0.0 && in2i_abs == 0.0 {
            return C64::new(in1r / in2r_abs, in1i / in2i_abs);
        }
        let rat = in2i / in2r;
        let scl = 1.0 / (in2r + in2i * rat);
        C64::new((in1r + in1i * rat) * scl, (in1i - in1r * rat) * scl)
    } else {
        let rat = in2r / in2i;
        let scl = 1.0 / (in2i + in2r * rat);
        C64::new((in1r * rat + in1i) * scl, (in1i * rat - in1r) * scl)
    }
}

/// numpy complex multiply of *array* operands (AVX-512 SIMD loop: fused multiply-adds).
#[inline]
pub fn cmul_arr(a: C64, b: C64) -> C64 {
    C64::new(a.re.mul_add(b.re, -(a.im * b.im)), a.re.mul_add(b.im, a.im * b.re))
}

/// numpy complex multiply in reductions (`np.prod`) / scalar math: plain formula.
#[inline]
fn cmul(a: C64, b: C64) -> C64 {
    C64::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// glibc `csqrt` (algebraic form, no scaling needed for the magnitudes used here).
pub fn csqrt(x: C64) -> C64 {
    let (re, im) = (x.re, x.im);
    if im == 0.0 {
        if re < 0.0 {
            return C64::new(0.0, (-re).sqrt().copysign(im));
        }
        return C64::new(re.abs().sqrt(), 0.0f64.copysign(im));
    }
    if re == 0.0 {
        let r = (0.5 * im.abs()).sqrt();
        return C64::new(r, r.copysign(im));
    }
    let d = re.hypot(im);
    let (r, s) = if re > 0.0 {
        let r = (0.5 * (d + re)).sqrt();
        (r, 0.5 * (im / r))
    } else {
        let s = (0.5 * (d - re)).sqrt();
        ((0.5 * (im / s)).abs(), s)
    };
    C64::new(r, s.copysign(im))
}

/// `numpy.poly(roots)` via repeated `np.convolve(a, [1, -z])` (complex dot = OpenBLAS zdotu).
pub fn np_poly(roots: &[C64]) -> Vec<C64> {
    let mut a = vec![C64::new(1.0, 0.0)];
    // zdotu over (x, y) pairs in order, 4 accumulators, real = d0 - d1, imag = d2 + d3
    let zdotu = |xs: &[C64], ys: &[C64]| -> C64 {
        let (mut d0, mut d1, mut d2, mut d3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (x, y) in xs.iter().zip(ys) {
            d0 = x.re.mul_add(y.re, d0);
            d1 = x.im.mul_add(y.im, d1);
            d2 = x.re.mul_add(y.im, d2);
            d3 = x.im.mul_add(y.re, d3);
        }
        C64::new(d0 - d1, d2 + d3)
    };
    for &z in roots {
        let k = [C64::new(1.0, 0.0), -z];
        let (long, short): (Vec<C64>, Vec<C64>) =
            if k.len() > a.len() { (k.to_vec(), a.clone()) } else { (a.clone(), k.to_vec()) };
        let vr: Vec<C64> = short.iter().rev().copied().collect();
        let n1 = long.len();
        let n = vr.len();
        let mut out = Vec::with_capacity(n1 + n - 1);
        let n_left = n - 1;
        let mut m = n - n_left;
        for i in 0..n_left {
            let off = n_left - i;
            out.push(zdotu(&long[..m], &vr[off..off + m]));
            m += 1;
        }
        for i in 0..(n1 - n + 1) {
            out.push(zdotu(&long[i..i + n], &vr));
        }
        let mid = n1 - n + 1;
        let mut m = n;
        for i in 0..n_left {
            m -= 1;
            out.push(zdotu(&long[mid + i..mid + i + m], &vr[..m]));
        }
        a = out;
    }
    a
}

/// `scipy.signal.butter(N, Wn, btype)` (digital, 'ba'), following scipy's buttap -> lp2bp_zpk /
/// lp2lp_zpk / lp2hp_zpk -> bilinear_zpk -> zpk2tf with numpy's complex arithmetic.
pub fn butter_exact(order: usize, wn: &[f64], btype: &str) -> (Vec<f64>, Vec<f64>) {
    let pi = std::f64::consts::PI;
    let n = order as f64;
    // buttap: p = -exp(1j*pi*m/(2N)), m = arange(-N+1, N, 2)
    let p: Vec<C64> = (0..order)
        .map(|i| {
            let m = -(order as f64) + 1.0 + 2.0 * i as f64;
            let num = cmul_arr(C64::new(0.0, pi), C64::new(m, 0.0));
            let arg = cdiv(num, C64::new(2.0 * n, 0.0));
            let e = arg.exp();
            -e
        })
        .collect();
    let fs = 2.0f64;
    let warped: Vec<f64> = wn.iter().map(|&w| 2.0 * fs * (pi * w / fs).tan()).collect();
    let k = 1.0f64;
    let (z2, p2, k2): (Vec<C64>, Vec<C64>, f64) = match btype {
        "band" | "bandpass" => {
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            let degree = p.len();
            let p_lp: Vec<C64> = p.iter().map(|&v| cdiv(cmul_arr(v, C64::new(bw, 0.0)), C64::new(2.0, 0.0))).collect();
            let wo2 = wo.powi(2);
            let mut p_bp = Vec::with_capacity(2 * degree);
            for &v in &p_lp {
                let sq = cmul_arr(v, v);
                p_bp.push(v + csqrt(C64::new(sq.re - wo2, sq.im)));
            }
            for &v in &p_lp {
                let sq = cmul_arr(v, v);
                p_bp.push(v - csqrt(C64::new(sq.re - wo2, sq.im)));
            }
            (vec![C64::new(0.0, 0.0); degree], p_bp, k * bw.powi(degree as i32))
        }
        "low" | "lowpass" => {
            let wo = warped[0];
            let degree = p.len();
            let p_lp: Vec<C64> = p.iter().map(|&v| cmul_arr(C64::new(wo, 0.0), v)).collect();
            (vec![], p_lp, k * wo.powi(degree as i32))
        }
        _ => panic!("unsupported btype {btype}"),
    };
    // bilinear_zpk
    let fs2 = 2.0 * fs;
    let f2 = C64::new(fs2, 0.0);
    let degree = p2.len() - z2.len();
    let mut z_z: Vec<C64> = z2.iter().map(|&v| cdiv(f2 + v, f2 - v)).collect();
    let p_z: Vec<C64> = p2.iter().map(|&v| cdiv(f2 + v, f2 - v)).collect();
    z_z.extend(std::iter::repeat(C64::new(-1.0, 0.0)).take(degree));
    let num = z2.iter().fold(C64::new(1.0, 0.0), |acc, &v| cmul(acc, f2 - v));
    let den = p2.iter().fold(C64::new(1.0, 0.0), |acc, &v| cmul(acc, f2 - v));
    let k_z = k2 * cdiv(num, den).re;
    let b: Vec<f64> = np_poly(&z_z).iter().map(|c| k_z * c.re).collect();
    let a: Vec<f64> = np_poly(&p_z).iter().map(|c| c.re).collect();
    (b, a)
}
