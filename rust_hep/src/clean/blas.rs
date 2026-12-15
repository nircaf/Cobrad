//! Optional bit-exact LAPACK/BLAS backend for the AutoReject Gaussian process.
//!
//! autoreject's `bayes_opt` fits a GP with kernel `exp(-0.5 d^2)` on thresholds of order 1e-5,
//! so the kernel matrix is ones + O(1e-10) (condition number ~1e11). Its Cholesky factor and the
//! expected-improvement argmin are dominated by rounding: any other (equally accurate) Cholesky
//! picks different proposal points. To reproduce Python's choices exactly, the same OpenBLAS
//! builds that scipy (`dpotrf`/`dpotrs`/`dtrtrs`) and numpy (`cblas_dgemv` for `K @ alpha`) use
//! can be loaded at runtime:
//!
//! * `COBRAD_SCIPY_OPENBLAS` = path to scipy's `libscipy_openblas-*.so` (LP64, `scipy_` prefix)
//! * `COBRAD_NUMPY_OPENBLAS` = path to numpy's `libscipy_openblas64_-*.so` (ILP64)
//!
//! When unset (or loading fails) the pure-Rust GP is used; its BO proposals then agree with Python
//! only up to rounding (see module docs of `autoreject`).

use libloading::{Library, Symbol};
use once_cell::sync::Lazy;
use std::os::raw::c_char;

type Potrf = unsafe extern "C" fn(*const c_char, *const i32, *mut f64, *const i32, *mut i32, usize);
type Potrs =
    unsafe extern "C" fn(*const c_char, *const i32, *const i32, *const f64, *const i32, *mut f64, *const i32, *mut i32, usize);
type Trtrs = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    *const i32,
    *const i32,
    *const f64,
    *const i32,
    *mut f64,
    *const i32,
    *mut i32,
    usize,
    usize,
    usize,
);
type Gemv64 = unsafe extern "C" fn(i32, i32, i64, i64, f64, *const f64, i64, *const f64, i64, f64, *mut f64, i64);

pub struct ExactLapack {
    _scipy: Library,
    _numpy: Library,
    potrf: Potrf,
    potrs: Potrs,
    trtrs: Trtrs,
    gemv: Gemv64,
}

fn load() -> Option<ExactLapack> {
    let sp = std::env::var_os("COBRAD_SCIPY_OPENBLAS")?;
    let npp = std::env::var_os("COBRAD_NUMPY_OPENBLAS")?;
    unsafe {
        let scipy = Library::new(sp).ok()?;
        let numpy = Library::new(npp).ok()?;
        let potrf: Symbol<Potrf> = scipy.get(b"scipy_dpotrf_\0").ok()?;
        let potrs: Symbol<Potrs> = scipy.get(b"scipy_dpotrs_\0").ok()?;
        let trtrs: Symbol<Trtrs> = scipy.get(b"scipy_dtrtrs_\0").ok()?;
        let gemv: Symbol<Gemv64> = numpy.get(b"scipy_cblas_dgemv64_\0").ok()?;
        let (potrf, potrs, trtrs, gemv) = (*potrf, *potrs, *trtrs, *gemv);
        Some(ExactLapack { _scipy: scipy, _numpy: numpy, potrf, potrs, trtrs, gemv })
    }
}

pub static EXACT: Lazy<Option<ExactLapack>> = Lazy::new(load);

pub fn exact() -> Option<&'static ExactLapack> {
    EXACT.as_ref()
}

impl ExactLapack {
    /// scipy.linalg.cholesky(a, lower=True): `a` column-major n x n, overwritten by L.
    /// Returns LAPACK info.
    pub fn potrf_lower(&self, n: usize, a: &mut [f64]) -> i32 {
        let (n32, mut info) = (n as i32, 0i32);
        unsafe { (self.potrf)(b"L".as_ptr() as _, &n32, a.as_mut_ptr(), &n32, &mut info, 1) };
        info
    }
    /// cho_solve((L, True), b) for one right-hand side.
    pub fn potrs_lower(&self, n: usize, l: &[f64], b: &mut [f64]) -> i32 {
        let (n32, one, mut info) = (n as i32, 1i32, 0i32);
        unsafe { (self.potrs)(b"L".as_ptr() as _, &n32, &one, l.as_ptr(), &n32, b.as_mut_ptr(), &n32, &mut info, 1) };
        info
    }
    /// solve_triangular(L, B, lower=True): B column-major n x nrhs, overwritten.
    pub fn trtrs_lower(&self, n: usize, nrhs: usize, l: &[f64], b: &mut [f64]) -> i32 {
        let (n32, r32, mut info) = (n as i32, nrhs as i32, 0i32);
        unsafe {
            (self.trtrs)(
                b"L".as_ptr() as _,
                b"N".as_ptr() as _,
                b"N".as_ptr() as _,
                &n32,
                &r32,
                l.as_ptr(),
                &n32,
                b.as_mut_ptr(),
                &n32,
                &mut info,
                1,
                1,
                1,
            )
        };
        info
    }
    /// numpy `A @ x` with A C-contiguous m x n (cblas_dgemv RowMajor, NoTrans).
    pub fn gemv_rowmajor(&self, m: usize, n: usize, a: &[f64], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; m];
        unsafe { (self.gemv)(101, 111, m as i64, n as i64, 1.0, a.as_ptr(), n as i64, x.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1) };
        y
    }
}

/// numpy 2.x `einsum('ij,ij->j', V, V)` for F-contiguous V: per column, a 2-lane (SSE2
/// baseline) accumulator fed in blocks of 8 in reverse sub-block order, mul then add (no FMA),
/// a zero-padded tail, then lane0 + lane1, added to the 0-initialised output.
pub fn einsum_colsumsq(col: &[f64]) -> f64 {
    let n = col.len();
    let mut acc = [0.0f64; 2];
    let mut i = 0;
    while n - i >= 8 {
        for blk in [3usize, 2, 1, 0] {
            for t in 0..2 {
                let v = col[i + blk * 2 + t];
                acc[t] += v * v;
            }
        }
        i += 8;
    }
    while i < n {
        for t in 0..2 {
            let v = if i + t < n { col[i + t] } else { 0.0 };
            acc[t] += v * v;
        }
        i += 2;
    }
    0.0 + (acc[0] + acc[1])
}

// ----------------------------------------------------------------------------- numpy exp

const SVML_T: [u64; 16] = [
    0x3ff0000000000000, 0x3ff0b5586cf9890f, 0x3ff172b83c7d517b, 0x3ff2387a6e756238,
    0x3ff306fe0a31b715, 0x3ff3dea64c123422, 0x3ff4bfdad5362a27, 0x3ff5ab07dd485429,
    0x3ff6a09e667f3bcd, 0x3ff7a11473eb0187, 0x3ff8ace5422aa0db, 0x3ff9c49182a3f090,
    0x3ffae89f995ad3ad, 0x3ffc199bdd85529c, 0x3ffd5818dcfba487, 0x3ffea4afa2a490da,
];

/// fma(a, b, c) rounded toward zero (software: RN fma corrected with the exact residual sign).
fn fma_rz(a: f64, b: f64, c: f64) -> f64 {
    let r = a.mul_add(b, c);
    if !r.is_finite() || r == 0.0 {
        return r;
    }
    // exact a*b = ph + pl
    let ph = a * b;
    let pl = a.mul_add(b, -ph);
    // two-sum ph + c = s + e
    let s = ph + c;
    let bb = s - ph;
    let e = (ph - (s - bb)) + (c - bb);
    let d = (s - r) + (e + pl); // sign of (exact - r)
    if d != 0.0 && (d > 0.0) != (r > 0.0) {
        // exact lies between r and zero -> step one ulp toward zero
        f64::from_bits(r.to_bits() - 1)
    } else {
        r
    }
}

const SVML_TAIL: [u64; 16] = [
    0x0000000000000000, 0x3c979aa65d837b6d, 0xbc801b15eaa59348, 0x3c968efde3a8a894,
    0x3c834d754db0abb6, 0x3c859f48a72a4c6d, 0x3c7690cebb7aafb0, 0x3c9063e1e21c5409,
    0xbc93b3efbf5e2228, 0xbc7b32dcb94da51d, 0x3c8db72fc1f0eab4, 0x3c71affc2b91ce27,
    0x3c8c1a7792cb3387, 0x3c736eae30af0cb3, 0x3c74a385a63d07a7, 0xbc8ff7128fd391f0,
];

/// numpy 2.x `np.exp` for float64 on AVX512_SKX CPUs: Intel SVML `__svml_exp8_ha` (main path,
/// ported lane-wise from the disassembly of numpy's `_multiarray_umath`). Not always correctly
/// rounded, so it differs from libm `exp` by 1 ulp for some arguments. |x| >= 707.70 and
/// non-finite inputs (SVML's rare path) fall back to libm.
pub fn np_exp(x: f64) -> f64 {
    if !(x.abs() < 707.7032713517042) {
        return x.exp();
    }
    let k = |u: u64| f64::from_bits(u);
    let shifter = k(0x42f8000000003ff0);
    let m = fma_rz(x, k(0x3ff71547652b82fe), shifter);
    let n = m - shifter; // multiple of 1/16
    let j = (m.to_bits() & 15) as usize;
    let (t, tail) = (k(SVML_T[j]), k(SVML_TAIL[j]));
    let r = (-n).mul_add(k(0x3fe62e42fefa39ef), x);
    let r = (-k(0x3c7abc9e3b39803f)).mul_add(n, r);
    let r = k(r.to_bits() & 0xbfffffffffffffff);
    let r2 = r * r;
    let p12 = k(0x3f57411836940c04).mul_add(r, k(0x3f81101cbbc265c0));
    let p9 = k(0x3fa55557242d68fe).mul_add(r, k(0x3fc5555553939732));
    let p11 = k(0x3fe000000000d008).mul_add(r, k(0x3fefffffffffff70));
    let p12 = r2.mul_add(p12, p9);
    let p12 = r2.mul_add(p12, p11);
    let p3 = p12.mul_add(r, tail);
    let res = t.mul_add(p3, t);
    // vscalefpd: res * 2^floor(n)
    res * 2f64.powi(n.floor() as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// reference bits from numpy 2.1.3 `np.exp` on an AVX512_SKX CPU
    #[test]
    fn np_exp_matches_numpy() {
        let cases: [(f64, u64); 8] = [
            (-1.5490658110979183e-10, 0x3fefffffffeab5b5),
            (-2.7, 0x3fb13461675400c2),
            (0.5, 0x3ffa61298e1e069c),
            (3.3, 0x403b1cd5e7807b7b),
            (-700.0, 0x00d14f2b0fb9307f),
            (123.456, 0x4b11428e1cbc0143),
            (-0.001, 0x3feff7cfe56f1a9e),
            (7.25e-05, 0x3ff0004c0646abcd),
        ];
        for (x, bits) in cases {
            assert_eq!(np_exp(x).to_bits(), bits, "np_exp({x})");
        }
    }
}
