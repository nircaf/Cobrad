//! Bit-exact port of pocketfft's complex forward transform (`cfftp`, the C++ header vendored by
//! numpy.fft), used for `np.fft.fft(x)` of a real window: numpy casts the real input to complex
//! and runs the c2c plan (passes 2, 3, 4, 5 and 8, twiddles from `sincos_2pibyn`).
//!
//! `np.abs` of the result follows numpy's SIMD complex-absolute kernel ([`np_cabs`]).
//!
//! Lengths whose plan would need pass7 / pass11 / the generic pass, or Bluestein, return None;
//! the caller then falls back to the real transform (|X[n-k]| = |X[k]|, equal up to rounding).

use crate::yasa::pocketfft::{cost_guess, good_size_cmplx, largest_prime_factor, SinCos};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct C {
    r: f64,
    i: f64,
}

impl std::ops::Add for C {
    type Output = C;
    #[inline(always)]
    fn add(self, o: C) -> C {
        C { r: self.r + o.r, i: self.i + o.i }
    }
}
impl std::ops::Sub for C {
    type Output = C;
    #[inline(always)]
    fn sub(self, o: C) -> C {
        C { r: self.r - o.r, i: self.i - o.i }
    }
}

const HSQT2: f64 = 0.7071067811865476;
const TW3I: f64 = -0.8660254037844386; // fwd
const TW5_1R: f64 = 0.30901699437494745;
const TW5_1I: f64 = -0.9510565162951535;
const TW5_2R: f64 = -0.8090169943749475;
const TW5_2I: f64 = -0.5877852522924731;

#[inline(always)]
fn scale(a: C, t: f64) -> C {
    C { r: a.r * t, i: a.i * t }
}
#[inline(always)]
fn smul(v1: C, v2: C) -> C {
    // special_mul<fwd=true>
    C { r: v1.r * v2.r + v1.i * v2.i, i: v1.i * v2.r - v1.r * v2.i }
}
#[inline(always)]
fn rotx90(a: &mut C) {
    let t = -a.r;
    a.r = a.i;
    a.i = t;
}
#[inline(always)]
fn rotx45(a: &mut C) {
    let t = a.r;
    a.r = HSQT2 * (a.r + a.i);
    a.i = HSQT2 * (a.i - t);
}
#[inline(always)]
fn rotx135(a: &mut C) {
    let t = a.r;
    a.r = HSQT2 * (a.i - a.r);
    a.i = HSQT2 * (-t - a.i);
}
#[inline(always)]
fn pm(c: C, d: C) -> (C, C) {
    (c + d, c - d)
}
#[inline(always)]
fn pminplace(a: &mut C, b: &mut C) {
    let t = *a;
    *a = *a + *b;
    *b = t - *b;
}

struct Plan {
    length: usize,
    fact: Vec<(usize, Vec<C>)>,
}

impl Plan {
    fn new(length: usize) -> Option<Plan> {
        if length == 0 {
            return None;
        }
        // pocketfft_c: packed plan or Bluestein
        let tmp = if length < 50 { 0 } else { largest_prime_factor(length) };
        if tmp * tmp > length {
            let comp1 = cost_guess(length);
            let comp2 = 2.0 * cost_guess(good_size_cmplx(2 * length - 1)) * 1.5;
            if comp2 < comp1 {
                return None; // Bluestein: not ported
            }
        }
        let mut fct = Vec::new();
        let mut len = length;
        while len & 7 == 0 {
            fct.push(8);
            len >>= 3;
        }
        while len & 3 == 0 {
            fct.push(4);
            len >>= 2;
        }
        if len & 1 == 0 {
            len >>= 1;
            fct.push(2);
            let last = fct.len() - 1;
            fct.swap(0, last);
        }
        let mut d = 3;
        while d * d <= len {
            while len % d == 0 {
                fct.push(d);
                len /= d;
            }
            d += 2;
        }
        if len > 1 {
            fct.push(len);
        }
        if fct.iter().any(|&f| ![2, 3, 4, 5, 8].contains(&f)) {
            return None;
        }
        let sc = SinCos::new(length);
        let mut l1 = 1;
        let mut out = Vec::new();
        for &ip in &fct {
            let ido = length / (l1 * ip);
            let mut tw = vec![C::default(); (ip - 1) * (ido.max(1) - 1)];
            for j in 1..ip {
                for i in 1..ido {
                    let (r, im) = sc.get(j * l1 * i);
                    tw[(j - 1) * (ido - 1) + i - 1] = C { r, i: im };
                }
            }
            out.push((ip, tw));
            l1 *= ip;
        }
        Some(Plan { length, fact: out })
    }

    fn exec(&self, c: &mut Vec<C>) {
        let n = self.length;
        if n == 1 {
            return;
        }
        let mut ch = vec![C::default(); n];
        let mut l1 = 1;
        for (ip, tw) in &self.fact {
            let ip = *ip;
            let ido = n / (ip * l1);
            match ip {
                2 => pass2(ido, l1, c, &mut ch, tw),
                3 => pass3(ido, l1, c, &mut ch, tw),
                4 => pass4(ido, l1, c, &mut ch, tw),
                5 => pass5(ido, l1, c, &mut ch, tw),
                8 => pass8(ido, l1, c, &mut ch, tw),
                _ => unreachable!(),
            }
            std::mem::swap(c, &mut ch);
            l1 *= ip;
        }
    }
}

fn pass2(ido: usize, l1: usize, cc: &[C], ch: &mut [C], wa: &[C]) {
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 2 * c);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let wa_ = |x: usize, i: usize| wa[i - 1 + x * (ido - 1)];
    for k in 0..l1 {
        ch[chi(0, k, 0)] = cc[cci(0, 0, k)] + cc[cci(0, 1, k)];
        ch[chi(0, k, 1)] = cc[cci(0, 0, k)] - cc[cci(0, 1, k)];
        for i in 1..ido {
            ch[chi(i, k, 0)] = cc[cci(i, 0, k)] + cc[cci(i, 1, k)];
            ch[chi(i, k, 1)] = smul(cc[cci(i, 0, k)] - cc[cci(i, 1, k)], wa_(0, i));
        }
    }
}

fn pass3(ido: usize, l1: usize, cc: &[C], ch: &mut [C], wa: &[C]) {
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 3 * c);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let wa_ = |x: usize, i: usize| wa[i - 1 + x * (ido - 1)];
    let twr = -0.5;
    let twi = TW3I;
    for k in 0..l1 {
        for i in 0..ido {
            let t0 = cc[cci(i, 0, k)];
            let (t1, t2) = pm(cc[cci(i, 1, k)], cc[cci(i, 2, k)]);
            ch[chi(i, k, 0)] = t0 + t1;
            let ca = t0 + scale(t1, twr);
            let cb = C { r: -t2.i * twi, i: t2.r * twi };
            if i == 0 {
                let (a, b) = pm(ca, cb);
                ch[chi(0, k, 1)] = a;
                ch[chi(0, k, 2)] = b;
            } else {
                ch[chi(i, k, 1)] = smul(ca + cb, wa_(0, i));
                ch[chi(i, k, 2)] = smul(ca - cb, wa_(1, i));
            }
        }
    }
}

fn pass4(ido: usize, l1: usize, cc: &[C], ch: &mut [C], wa: &[C]) {
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 4 * c);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let wa_ = |x: usize, i: usize| wa[i - 1 + x * (ido - 1)];
    for k in 0..l1 {
        {
            let (t2, t1) = pm(cc[cci(0, 0, k)], cc[cci(0, 2, k)]);
            let (t3, mut t4) = pm(cc[cci(0, 1, k)], cc[cci(0, 3, k)]);
            rotx90(&mut t4);
            let (a, b) = pm(t2, t3);
            ch[chi(0, k, 0)] = a;
            ch[chi(0, k, 2)] = b;
            let (a, b) = pm(t1, t4);
            ch[chi(0, k, 1)] = a;
            ch[chi(0, k, 3)] = b;
        }
        for i in 1..ido {
            let (cc0, cc1, cc2, cc3) = (cc[cci(i, 0, k)], cc[cci(i, 1, k)], cc[cci(i, 2, k)], cc[cci(i, 3, k)]);
            let (t2, t1) = pm(cc0, cc2);
            let (t3, mut t4) = pm(cc1, cc3);
            rotx90(&mut t4);
            ch[chi(i, k, 0)] = t2 + t3;
            ch[chi(i, k, 1)] = smul(t1 + t4, wa_(0, i));
            ch[chi(i, k, 2)] = smul(t2 - t3, wa_(1, i));
            ch[chi(i, k, 3)] = smul(t1 - t4, wa_(2, i));
        }
    }
}

fn pass5(ido: usize, l1: usize, cc: &[C], ch: &mut [C], wa: &[C]) {
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 5 * c);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let wa_ = |x: usize, i: usize| wa[i - 1 + x * (ido - 1)];
    for k in 0..l1 {
        for i in 0..ido {
            let t0 = cc[cci(i, 0, k)];
            let (t1, t4) = pm(cc[cci(i, 1, k)], cc[cci(i, 4, k)]);
            let (t2, t3) = pm(cc[cci(i, 2, k)], cc[cci(i, 3, k)]);
            ch[chi(i, k, 0)] = C { r: t0.r + t1.r + t2.r, i: t0.i + t1.i + t2.i };
            // PARTSTEP5(1,4, tw1r,tw2r, +tw1i,+tw2i)
            let ca = C { r: t0.r + TW5_1R * t1.r + TW5_2R * t2.r, i: t0.i + TW5_1R * t1.i + TW5_2R * t2.i };
            let cb = C { i: TW5_1I * t4.r + TW5_2I * t3.r, r: -(TW5_1I * t4.i + TW5_2I * t3.i) };
            if i == 0 {
                let (a, b) = pm(ca, cb);
                ch[chi(0, k, 1)] = a;
                ch[chi(0, k, 4)] = b;
            } else {
                ch[chi(i, k, 1)] = smul(ca + cb, wa_(0, i));
                ch[chi(i, k, 4)] = smul(ca - cb, wa_(3, i));
            }
            // PARTSTEP5(2,3, tw2r,tw1r, +tw2i,-tw1i)
            let ca = C { r: t0.r + TW5_2R * t1.r + TW5_1R * t2.r, i: t0.i + TW5_2R * t1.i + TW5_1R * t2.i };
            let cb = C { i: TW5_2I * t4.r - TW5_1I * t3.r, r: -(TW5_2I * t4.i - TW5_1I * t3.i) };
            if i == 0 {
                let (a, b) = pm(ca, cb);
                ch[chi(0, k, 2)] = a;
                ch[chi(0, k, 3)] = b;
            } else {
                ch[chi(i, k, 2)] = smul(ca + cb, wa_(1, i));
                ch[chi(i, k, 3)] = smul(ca - cb, wa_(2, i));
            }
        }
    }
}

fn pass8(ido: usize, l1: usize, cc: &[C], ch: &mut [C], wa: &[C]) {
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 8 * c);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let wa_ = |x: usize, i: usize| wa[i - 1 + x * (ido - 1)];
    for k in 0..l1 {
        {
            let (mut a1, mut a5) = pm(cc[cci(0, 1, k)], cc[cci(0, 5, k)]);
            let (mut a3, mut a7) = pm(cc[cci(0, 3, k)], cc[cci(0, 7, k)]);
            pminplace(&mut a1, &mut a3);
            rotx90(&mut a3);
            rotx90(&mut a7);
            pminplace(&mut a5, &mut a7);
            rotx45(&mut a5);
            rotx135(&mut a7);
            let (a0, a4) = pm(cc[cci(0, 0, k)], cc[cci(0, 4, k)]);
            let (a2, mut a6) = pm(cc[cci(0, 2, k)], cc[cci(0, 6, k)]);
            let (x, y) = pm(a0 + a2, a1);
            ch[chi(0, k, 0)] = x;
            ch[chi(0, k, 4)] = y;
            let (x, y) = pm(a0 - a2, a3);
            ch[chi(0, k, 2)] = x;
            ch[chi(0, k, 6)] = y;
            rotx90(&mut a6);
            let (x, y) = pm(a4 + a6, a5);
            ch[chi(0, k, 1)] = x;
            ch[chi(0, k, 5)] = y;
            let (x, y) = pm(a4 - a6, a7);
            ch[chi(0, k, 3)] = x;
            ch[chi(0, k, 7)] = y;
        }
        for i in 1..ido {
            let (mut a1, mut a5) = pm(cc[cci(i, 1, k)], cc[cci(i, 5, k)]);
            let (mut a3, mut a7) = pm(cc[cci(i, 3, k)], cc[cci(i, 7, k)]);
            rotx90(&mut a7);
            pminplace(&mut a1, &mut a3);
            rotx90(&mut a3);
            pminplace(&mut a5, &mut a7);
            rotx45(&mut a5);
            rotx135(&mut a7);
            let (mut a0, mut a4) = pm(cc[cci(i, 0, k)], cc[cci(i, 4, k)]);
            let (mut a2, mut a6) = pm(cc[cci(i, 2, k)], cc[cci(i, 6, k)]);
            pminplace(&mut a0, &mut a2);
            ch[chi(i, k, 0)] = a0 + a1;
            ch[chi(i, k, 4)] = smul(a0 - a1, wa_(3, i));
            ch[chi(i, k, 2)] = smul(a2 + a3, wa_(1, i));
            ch[chi(i, k, 6)] = smul(a2 - a3, wa_(5, i));
            rotx90(&mut a6);
            pminplace(&mut a4, &mut a6);
            ch[chi(i, k, 1)] = smul(a4 + a5, wa_(0, i));
            ch[chi(i, k, 5)] = smul(a4 - a5, wa_(4, i));
            ch[chi(i, k, 3)] = smul(a6 + a7, wa_(2, i));
            ch[chi(i, k, 7)] = smul(a6 - a7, wa_(6, i));
        }
    }
}

thread_local! {
    static PLANS: RefCell<HashMap<usize, Option<Rc<Plan>>>> = RefCell::new(HashMap::new());
}

/// `np.abs(np.fft.fft(x))` for real x, bit-exact for every length (always Some).
pub fn fft_abs_real(x: &[f64]) -> Option<Vec<f64>> {
    let n = x.len();
    let Some(plan) = PLANS.with(|p| p.borrow_mut().entry(n).or_insert_with(|| Plan::new(n).map(Rc::new)).clone()) else {
        // pass7/pass11/generic/Bluestein lengths: the full pocketfft c2c port (also bit-exact)
        let c: Vec<rustfft::num_complex::Complex64> = x.iter().map(|&v| rustfft::num_complex::Complex64::new(v, 0.0)).collect();
        return Some(crate::yasa::pocketfft::cfft(&c, true, 1.0).iter().map(|z| np_cabs(z.re, z.im)).collect());
    };
    let mut c: Vec<C> = x.iter().map(|&v| C { r: v, i: 0.0 }).collect();
    plan.exec(&mut c);
    Some(c.iter().map(|z| np_cabs(z.r, z.i)).collect())
}

/// `np.absolute` of a complex128 as numpy's SIMD loop computes it (loops_unary_complex):
/// `larger * sqrt(fma(smaller/larger, smaller/larger, 1))` -- not libm `hypot`.
#[inline]
pub fn np_cabs(re: f64, im: f64) -> f64 {
    let (mut re, mut im) = (re.abs(), im.abs());
    let (re_inf, im_inf) = (re == f64::INFINITY, im == f64::INFINITY);
    if re_inf {
        im = f64::INFINITY;
    }
    if im_inf {
        re = f64::INFINITY;
    }
    let (re_nan, im_nan) = (re.is_nan(), im.is_nan());
    if re_nan {
        im = f64::NAN;
    }
    if im_nan {
        re = f64::NAN;
    }
    if re.is_nan() || im.is_nan() {
        return f64::NAN;
    }
    let larger = re.max(im);
    let smaller = im.min(re);
    let ratio = if larger == 0.0 || smaller == f64::INFINITY { 0.0 } else { smaller / larger };
    ratio.mul_add(ratio, 1.0).sqrt() * larger
}
