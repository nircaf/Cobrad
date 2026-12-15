//! numpy's complex128 multiply as executed on FMA-capable x86-64 (numpy >= 2 SIMD loops):
//! re = fma(ar, br, -(ai*bi)), im = fma(ar, bi, ai*br). Verified bit-for-bit against numpy for
//! all lengths (SIMD body and tails). Used by the MNE overlap-add (`x_fft *= h_fft`) and by
//! scipy's PSD (`conj(X) * X`).

use rustfft::num_complex::Complex64;

#[inline(always)]
pub fn mul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re.mul_add(b.re, -(a.im * b.im)), a.re.mul_add(b.im, a.im * b.re))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn mul_assign_fma(a: &mut [Complex64], b: &[Complex64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x = mul(*x, *y);
    }
}

/// `a *= b` elementwise with numpy rounding (hardware FMA when available, same results).
pub fn mul_assign(a: &mut [Complex64], b: &[Complex64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("fma") {
            unsafe { mul_assign_fma(a, b) };
            return;
        }
    }
    for (x, y) in a.iter_mut().zip(b) {
        *x = mul(*x, *y);
    }
}

/// `(np.conjugate(x) * x).real` = fma(a, a, b*b)
#[inline(always)]
pub fn abs2(x: Complex64) -> f64 {
    x.re.mul_add(x.re, x.im * x.im)
}
