//! Bit-exact port of pocketfft's real FFT (`rfftp`, C++ header-only version vendored by
//! scipy.fft / numpy.fft) for every length: `pocketfft_r` plan choice, packed plan with
//! radf2-5/radb2-5 and the generic radfg/radbg, and the Bluestein path (`fftblue` over the
//! complex `cfftp` plan, see `pocketfft_cplx.rs`).
//!
//! Reproducing scipy's FFT rounding exactly matters for the YASA features: the FIR-filtered
//! epochs start/end with samples that are ~0 up to FFT rounding noise (reflect-limited
//! padding), and their sign decides `num_zerocross` -> nzc features -> LightGBM.
//!
//! Twiddles follow `sincos_2pibyn` (angle 0.25L*pi/n computed in x87 long double, octant
//! reduction, two-table product); constants are the long-double literals rounded to double;
//! the normalisation factor of the inverse transform is `T(1/ldbl_t(N))`.

use rustfft::num_complex::Complex64;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use super::pocketfft_cplx::{BluePlan, CfftPlan, Cx};

/// value = m * 2^e (m: 64-bit mantissa), divided by n, rounded to an x87 long double (64-bit
/// mantissa, RNE) and then to double (RNE) -- i.e. `double(ldbl(m*2^e) / ldbl(n))`.
pub(super) fn ld_div_to_f64(m: u64, e: i32, n: u64) -> f64 {
    let num = (m as u128) << 64;
    let q = num / n as u128;
    let r = num % n as u128;
    let bits = 128 - q.leading_zeros() as i32;
    let shift = bits - 64;
    let (mut mant, mut exp) = if shift > 0 {
        let mant = (q >> shift) as u64;
        let rem = q & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        let up = rem > half || (rem == half && (r != 0 || mant & 1 == 1));
        let (mut mant, mut sh) = (mant as u128 + up as u128, shift);
        if mant >> 64 != 0 {
            mant >>= 1;
            sh += 1;
        }
        (mant as u64, e - 64 + sh)
    } else {
        // q fits in 64 bits: exact if r == 0, otherwise need more precision (not reached for
        // the arguments used here since m has its top bit set and n < 2^63)
        let mant = (q << (-shift)) as u64;
        (mant, e - 64 + shift)
    };
    // round 64 -> 53 bits
    let low = mant & 0x7FF;
    let mut m53 = mant >> 11;
    if low > 0x400 || (low == 0x400 && m53 & 1 == 1) {
        m53 += 1;
    }
    exp += 11;
    if m53 >> 53 != 0 {
        m53 >>= 1;
        exp += 1;
    }
    mant = m53;
    (mant as f64) * 2f64.powi(exp)
}

/// `sincos_2pibyn<double>`
pub(crate) struct SinCos {
    n: usize,
    mask: usize,
    shift: usize,
    v1: Vec<(f64, f64)>,
    v2: Vec<(f64, f64)>,
}

impl SinCos {
    fn calc(x: usize, n: usize, ang: f64) -> (f64, f64) {
        let mut x = x << 3;
        if x < 4 * n {
            if x < 2 * n {
                if x < n {
                    return ((x as f64 * ang).cos(), (x as f64 * ang).sin());
                }
                return (((2 * n - x) as f64 * ang).sin(), ((2 * n - x) as f64 * ang).cos());
            }
            x -= 2 * n;
            if x < n {
                return (-(x as f64 * ang).sin(), (x as f64 * ang).cos());
            }
            (-((2 * n - x) as f64 * ang).cos(), ((2 * n - x) as f64 * ang).sin())
        } else {
            x = 8 * n - x;
            if x < 2 * n {
                if x < n {
                    return ((x as f64 * ang).cos(), -(x as f64 * ang).sin());
                }
                return (((2 * n - x) as f64 * ang).sin(), -((2 * n - x) as f64 * ang).cos());
            }
            x -= 2 * n;
            if x < n {
                return (-(x as f64 * ang).sin(), -(x as f64 * ang).cos());
            }
            (-((2 * n - x) as f64 * ang).cos(), -((2 * n - x) as f64 * ang).sin())
        }
    }

    pub(crate) fn new(n: usize) -> SinCos {
        // 0.25L*pi/n ; pi as long double = 0xC90FDAA22168C235 * 2^-62
        let ang = ld_div_to_f64(0xC90F_DAA2_2168_C235, -64, n as u64);
        let nval = (n + 2) / 2;
        let mut shift = 1usize;
        while (1usize << shift) * (1usize << shift) < nval {
            shift += 1;
        }
        let mask = (1usize << shift) - 1;
        let mut v1 = vec![(1.0, 0.0); mask + 1];
        for (i, v) in v1.iter_mut().enumerate().skip(1) {
            *v = Self::calc(i, n, ang);
        }
        let mut v2 = vec![(1.0, 0.0); (nval + mask) / (mask + 1)];
        for (i, v) in v2.iter_mut().enumerate().skip(1) {
            *v = Self::calc(i * (mask + 1), n, ang);
        }
        SinCos { n, mask, shift, v1, v2 }
    }

    pub(crate) fn get(&self, idx: usize) -> (f64, f64) {
        if 2 * idx <= self.n {
            let x1 = self.v1[idx & self.mask];
            let x2 = self.v2[idx >> self.shift];
            return (x1.0 * x2.0 - x1.1 * x2.1, x1.0 * x2.1 + x1.1 * x2.0);
        }
        let idx = self.n - idx;
        let x1 = self.v1[idx & self.mask];
        let x2 = self.v2[idx >> self.shift];
        (x1.0 * x2.0 - x1.1 * x2.1, -(x1.0 * x2.1 + x1.1 * x2.0))
    }
}

const TAUR: f64 = -0.5;
const TAUI: f64 = 0.8660254037844386;
const HSQT2: f64 = 0.7071067811865476;
const SQRT2: f64 = 1.4142135623730951;
const TR11: f64 = 0.30901699437494745;
const TI11: f64 = 0.9510565162951535;
const TR12: f64 = -0.8090169943749475;
const TI12: f64 = 0.5877852522924731;

#[inline(always)]
fn pm(c: f64, d: f64) -> (f64, f64) {
    (c + d, c - d)
}
/// (a+ib) = conj(c+id) * (e+if)
#[inline(always)]
fn mulpm(c: f64, d: f64, e: f64, f: f64) -> (f64, f64) {
    (c * e + d * f, c * f - d * e)
}

pub struct RfftPlan {
    length: usize,
    fact: Vec<(usize, usize, usize)>, // (factor, twiddle offset, tws offset (ip > 5 only))
    mem: Vec<f64>,
}

pub(crate) fn largest_prime_factor(mut n: usize) -> usize {
    let mut res = 1;
    while n & 1 == 0 {
        res = 2;
        n >>= 1;
    }
    let mut x = 3;
    while x * x <= n {
        while n % x == 0 {
            res = x;
            n /= x;
        }
        x += 2;
    }
    if n > 1 {
        res = n;
    }
    res
}

pub(crate) fn cost_guess(mut n: usize) -> f64 {
    let lfp = 1.1;
    let ni = n;
    let mut result = 0.0;
    while n & 1 == 0 {
        result += 2.0;
        n >>= 1;
    }
    let mut x = 3;
    while x * x <= n {
        while n % x == 0 {
            result += if x <= 5 { x as f64 } else { lfp * x as f64 };
            n /= x;
        }
        x += 2;
    }
    if n > 1 {
        result += if n <= 5 { n as f64 } else { lfp * n as f64 };
    }
    result * ni as f64
}

/// `util::good_size_cmplx`: smallest 2^a 3^b 5^c 7^d 11^e >= n
pub(crate) fn good_size_cmplx(n: usize) -> usize {
    if n <= 12 {
        return n;
    }
    let mut bestfac = 2 * n;
    let mut f11 = 1;
    while f11 < bestfac {
        let mut f117 = f11;
        while f117 < bestfac {
            let mut f1175 = f117;
            while f1175 < bestfac {
                let mut x = f1175;
                while x < n {
                    x *= 2;
                }
                loop {
                    if x < n {
                        x *= 3;
                    } else if x > n {
                        if x < bestfac {
                            bestfac = x;
                        }
                        if x & 1 != 0 {
                            break;
                        }
                        x >>= 1;
                    } else {
                        return n;
                    }
                }
                f1175 *= 5;
            }
            f117 *= 7;
        }
        f11 *= 11;
    }
    bestfac
}

/// `pocketfft_r` plan choice: true when Bluestein is used for this length.
pub(super) fn use_bluestein(length: usize, real: bool) -> bool {
    let tmp = if length < 50 { 0 } else { largest_prime_factor(length) };
    if tmp * tmp <= length {
        return false;
    }
    let comp1 = if real { 0.5 * cost_guess(length) } else { cost_guess(length) };
    let mut comp2 = 2.0 * cost_guess(good_size_cmplx(2 * length - 1));
    comp2 *= 1.5;
    comp2 < comp1
}

impl RfftPlan {
    /// `rfftp(length)` (packed FFTPACK plan, any factorisation).
    pub fn new(length: usize) -> RfftPlan {
        assert!(length > 0, "zero-length FFT requested");
        if length == 1 {
            return RfftPlan { length, fact: vec![], mem: vec![] };
        }
        // factorize
        let mut fact: Vec<usize> = Vec::new();
        let mut len = length;
        while len % 4 == 0 {
            fact.push(4);
            len >>= 2;
        }
        if len % 2 == 0 {
            len >>= 1;
            fact.push(2);
            let last = fact.len() - 1;
            fact.swap(0, last);
        }
        let mut d = 3;
        while d * d <= len {
            while len % d == 0 {
                fact.push(d);
                len /= d;
            }
            d += 2;
        }
        if len > 1 {
            fact.push(len);
        }
        // twiddles
        let twid = SinCos::new(length);
        let mut mem = Vec::new();
        let mut out = Vec::with_capacity(fact.len());
        let mut l1 = 1;
        for (k, &ip) in fact.iter().enumerate() {
            let ido = length / (l1 * ip);
            let off = mem.len();
            if k < fact.len() - 1 {
                mem.resize(off + (ip - 1) * (ido - 1), 0.0);
                for j in 1..ip {
                    for i in 1..=(ido - 1) / 2 {
                        let t = twid.get(j * l1 * i);
                        mem[off + (j - 1) * (ido - 1) + 2 * i - 2] = t.0;
                        mem[off + (j - 1) * (ido - 1) + 2 * i - 1] = t.1;
                    }
                }
            }
            let offs = mem.len();
            if ip > 5 {
                mem.resize(offs + 2 * ip, 0.0);
                let tws = &mut mem[offs..];
                tws[0] = 1.0;
                tws[1] = 0.0;
                let (mut i, mut ic) = (2usize, 2 * ip - 2);
                while i <= ic {
                    let t = twid.get(i / 2 * (length / ip));
                    tws[i] = t.0;
                    tws[i + 1] = t.1;
                    tws[ic] = t.0;
                    tws[ic + 1] = -t.1;
                    i += 2;
                    ic -= 2;
                }
            }
            out.push((ip, off, offs));
            l1 *= ip;
        }
        RfftPlan { length, fact: out, mem }
    }

    /// `rfftp::exec(c, fct, r2hc)`
    pub fn exec(&self, c: &mut [f64], fct: f64, r2hc: bool) {
        let length = self.length;
        if length == 1 {
            c[0] *= fct;
            return;
        }
        let nf = self.fact.len();
        let mut chv = vec![0.0f64; length];
        let ch = &mut chv[..];
        let c = &mut c[..length];
        // p1/p2 ping-pong: `in_c` tells whether the current data lives in c
        let mut in_c = true;
        if r2hc {
            let mut l1 = length;
            for k1 in 0..nf {
                let k = nf - k1 - 1;
                let (ip, off, offs) = self.fact[k];
                let ido = length / l1;
                l1 /= ip;
                let wa = &self.mem[off..];
                let (src, dst): (&mut [f64], &mut [f64]) = if in_c { (&mut *c, &mut *ch) } else { (&mut *ch, &mut *c) };
                match ip {
                    4 => radf4(ido, l1, src, dst, wa),
                    2 => radf2(ido, l1, src, dst, wa),
                    3 => radf3(ido, l1, src, dst, wa),
                    5 => radf5(ido, l1, src, dst, wa),
                    _ => {
                        radfg(ido, ip, l1, src, dst, wa, &self.mem[offs..offs + 2 * ip]);
                        in_c = !in_c;
                    }
                }
                in_c = !in_c;
            }
        } else {
            let mut l1 = 1;
            for k in 0..nf {
                let (ip, off, offs) = self.fact[k];
                let ido = length / (ip * l1);
                let wa = &self.mem[off..];
                let (src, dst): (&mut [f64], &mut [f64]) = if in_c { (&mut *c, &mut *ch) } else { (&mut *ch, &mut *c) };
                match ip {
                    4 => radb4(ido, l1, src, dst, wa),
                    2 => radb2(ido, l1, src, dst, wa),
                    3 => radb3(ido, l1, src, dst, wa),
                    5 => radb5(ido, l1, src, dst, wa),
                    _ => radbg(ido, ip, l1, src, dst, wa, &self.mem[offs..offs + 2 * ip]),
                }
                in_c = !in_c;
                l1 *= ip;
            }
        }
        // copy_and_norm
        if !in_c {
            if fct != 1.0 {
                for i in 0..length {
                    c[i] = fct * ch[i];
                }
            } else {
                c.copy_from_slice(ch);
            }
        } else if fct != 1.0 {
            for v in c.iter_mut() {
                *v *= fct;
            }
        }
    }
}

/// generic odd-factor forward pass (`rfftp::radfg`); result ends up in `cc`.
fn radfg(ido: usize, ip: usize, l1: usize, cc: &mut [f64], ch: &mut [f64], wa: &[f64], csarr: &[f64]) {
    let cdim = ip;
    let ipph = (ip + 1) / 2;
    let idl1 = ido * l1;
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + cdim * c);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let c1i = chi;
    let c2i = |a: usize, b: usize| a + idl1 * b;

    if ido > 1 {
        let mut j = 1;
        let mut jc = ip - 1;
        while j < ipph {
            let is = (j - 1) * (ido - 1);
            let is2 = (jc - 1) * (ido - 1);
            for k in 0..l1 {
                let mut idij = is;
                let mut idij2 = is2;
                let mut i = 1;
                while i + 2 <= ido {
                    let t1 = cc[c1i(i, k, j)];
                    let t2 = cc[c1i(i + 1, k, j)];
                    let t3 = cc[c1i(i, k, jc)];
                    let t4 = cc[c1i(i + 1, k, jc)];
                    let x1 = wa[idij] * t1 + wa[idij + 1] * t2;
                    let x2 = wa[idij] * t2 - wa[idij + 1] * t1;
                    let x3 = wa[idij2] * t3 + wa[idij2 + 1] * t4;
                    let x4 = wa[idij2] * t4 - wa[idij2 + 1] * t3;
                    cc[c1i(i, k, j)] = x3 + x1;
                    cc[c1i(i + 1, k, jc)] = x3 - x1;
                    cc[c1i(i + 1, k, j)] = x2 + x4;
                    cc[c1i(i, k, jc)] = x2 - x4;
                    idij += 2;
                    idij2 += 2;
                    i += 2;
                }
            }
            j += 1;
            jc -= 1;
        }
    }

    {
        let mut j = 1;
        let mut jc = ip - 1;
        while j < ipph {
            for k in 0..l1 {
                // MPINPLACE(a=C1(0,k,jc), b=C1(0,k,j))
                let t = cc[c1i(0, k, jc)];
                let b = cc[c1i(0, k, j)];
                cc[c1i(0, k, jc)] = t - b;
                cc[c1i(0, k, j)] = t + b;
            }
            j += 1;
            jc -= 1;
        }
    }

    {
        let mut l = 1;
        let mut lc = ip - 1;
        while l < ipph {
            for ik in 0..idl1 {
                ch[c2i(ik, l)] = cc[c2i(ik, 0)] + csarr[2 * l] * cc[c2i(ik, 1)] + csarr[4 * l] * cc[c2i(ik, 2)];
                ch[c2i(ik, lc)] = csarr[2 * l + 1] * cc[c2i(ik, ip - 1)] + csarr[4 * l + 1] * cc[c2i(ik, ip - 2)];
            }
            let mut iang = 2 * l;
            let mut j = 3;
            let mut jc = ip - 3;
            while j + 3 < ipph {
                iang += l;
                if iang >= ip {
                    iang -= ip;
                }
                let (ar1, ai1) = (csarr[2 * iang], csarr[2 * iang + 1]);
                iang += l;
                if iang >= ip {
                    iang -= ip;
                }
                let (ar2, ai2) = (csarr[2 * iang], csarr[2 * iang + 1]);
                iang += l;
                if iang >= ip {
                    iang -= ip;
                }
                let (ar3, ai3) = (csarr[2 * iang], csarr[2 * iang + 1]);
                iang += l;
                if iang >= ip {
                    iang -= ip;
                }
                let (ar4, ai4) = (csarr[2 * iang], csarr[2 * iang + 1]);
                for ik in 0..idl1 {
                    let s = ar1 * cc[c2i(ik, j)] + ar2 * cc[c2i(ik, j + 1)] + ar3 * cc[c2i(ik, j + 2)] + ar4 * cc[c2i(ik, j + 3)];
                    ch[c2i(ik, l)] += s;
                    let s = ai1 * cc[c2i(ik, jc)] + ai2 * cc[c2i(ik, jc - 1)] + ai3 * cc[c2i(ik, jc - 2)] + ai4 * cc[c2i(ik, jc - 3)];
                    ch[c2i(ik, lc)] += s;
                }
                j += 4;
                jc -= 4;
            }
            while j + 1 < ipph {
                iang += l;
                if iang >= ip {
                    iang -= ip;
                }
                let (ar1, ai1) = (csarr[2 * iang], csarr[2 * iang + 1]);
                iang += l;
                if iang >= ip {
                    iang -= ip;
                }
                let (ar2, ai2) = (csarr[2 * iang], csarr[2 * iang + 1]);
                for ik in 0..idl1 {
                    let s = ar1 * cc[c2i(ik, j)] + ar2 * cc[c2i(ik, j + 1)];
                    ch[c2i(ik, l)] += s;
                    let s = ai1 * cc[c2i(ik, jc)] + ai2 * cc[c2i(ik, jc - 1)];
                    ch[c2i(ik, lc)] += s;
                }
                j += 2;
                jc -= 2;
            }
            while j < ipph {
                iang += l;
                if iang >= ip {
                    iang -= ip;
                }
                let (ar, ai) = (csarr[2 * iang], csarr[2 * iang + 1]);
                for ik in 0..idl1 {
                    ch[c2i(ik, l)] += ar * cc[c2i(ik, j)];
                    ch[c2i(ik, lc)] += ai * cc[c2i(ik, jc)];
                }
                j += 1;
                jc -= 1;
            }
            l += 1;
            lc -= 1;
        }
    }
    for ik in 0..idl1 {
        ch[c2i(ik, 0)] = cc[c2i(ik, 0)];
    }
    for j in 1..ipph {
        for ik in 0..idl1 {
            ch[c2i(ik, 0)] += cc[c2i(ik, j)];
        }
    }

    for k in 0..l1 {
        for i in 0..ido {
            cc[cci(i, 0, k)] = ch[chi(i, k, 0)];
        }
    }
    {
        let mut j = 1;
        let mut jc = ip - 1;
        while j < ipph {
            let j2 = 2 * j - 1;
            for k in 0..l1 {
                cc[cci(ido - 1, j2, k)] = ch[chi(0, k, j)];
                cc[cci(0, j2 + 1, k)] = ch[chi(0, k, jc)];
            }
            j += 1;
            jc -= 1;
        }
    }
    if ido == 1 {
        return;
    }
    let mut j = 1;
    let mut jc = ip - 1;
    while j < ipph {
        let j2 = 2 * j - 1;
        for k in 0..l1 {
            let mut i = 1;
            let mut ic = ido - 3;
            while i + 2 <= ido {
                cc[cci(i, j2 + 1, k)] = ch[chi(i, k, j)] + ch[chi(i, k, jc)];
                cc[cci(ic, j2, k)] = ch[chi(i, k, j)] - ch[chi(i, k, jc)];
                cc[cci(i + 1, j2 + 1, k)] = ch[chi(i + 1, k, j)] + ch[chi(i + 1, k, jc)];
                cc[cci(ic + 1, j2, k)] = ch[chi(i + 1, k, jc)] - ch[chi(i + 1, k, j)];
                i += 2;
                ic = ic.wrapping_sub(2);
            }
        }
        j += 1;
        jc -= 1;
    }
}

/// generic odd-factor backward pass (`rfftp::radbg`); result ends up in `ch`.
fn radbg(ido: usize, ip: usize, l1: usize, cc: &mut [f64], ch: &mut [f64], wa: &[f64], csarr: &[f64]) {
    let cdim = ip;
    let ipph = (ip + 1) / 2;
    let idl1 = ido * l1;
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + cdim * c);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let c1i = chi;
    let c2i = |a: usize, b: usize| a + idl1 * b;

    for k in 0..l1 {
        for i in 0..ido {
            ch[chi(i, k, 0)] = cc[cci(i, 0, k)];
        }
    }
    {
        let mut j = 1;
        let mut jc = ip - 1;
        while j < ipph {
            let j2 = 2 * j - 1;
            for k in 0..l1 {
                ch[chi(0, k, j)] = 2.0 * cc[cci(ido - 1, j2, k)];
                ch[chi(0, k, jc)] = 2.0 * cc[cci(0, j2 + 1, k)];
            }
            j += 1;
            jc -= 1;
        }
    }
    if ido != 1 {
        let mut j = 1;
        let mut jc = ip - 1;
        while j < ipph {
            let j2 = 2 * j - 1;
            for k in 0..l1 {
                let mut i = 1;
                let mut ic = ido - 3;
                while i + 2 <= ido {
                    ch[chi(i, k, j)] = cc[cci(i, j2 + 1, k)] + cc[cci(ic, j2, k)];
                    ch[chi(i, k, jc)] = cc[cci(i, j2 + 1, k)] - cc[cci(ic, j2, k)];
                    ch[chi(i + 1, k, j)] = cc[cci(i + 1, j2 + 1, k)] - cc[cci(ic + 1, j2, k)];
                    ch[chi(i + 1, k, jc)] = cc[cci(i + 1, j2 + 1, k)] + cc[cci(ic + 1, j2, k)];
                    i += 2;
                    ic = ic.wrapping_sub(2);
                }
            }
            j += 1;
            jc -= 1;
        }
    }
    {
        let mut l = 1;
        let mut lc = ip - 1;
        while l < ipph {
            for ik in 0..idl1 {
                cc[c2i(ik, l)] = ch[c2i(ik, 0)] + csarr[2 * l] * ch[c2i(ik, 1)] + csarr[4 * l] * ch[c2i(ik, 2)];
                cc[c2i(ik, lc)] = csarr[2 * l + 1] * ch[c2i(ik, ip - 1)] + csarr[4 * l + 1] * ch[c2i(ik, ip - 2)];
            }
            let mut iang = 2 * l;
            let mut j = 3;
            let mut jc = ip - 3;
            while j + 3 < ipph {
                iang += l;
                if iang > ip {
                    iang -= ip;
                }
                let (ar1, ai1) = (csarr[2 * iang], csarr[2 * iang + 1]);
                iang += l;
                if iang > ip {
                    iang -= ip;
                }
                let (ar2, ai2) = (csarr[2 * iang], csarr[2 * iang + 1]);
                iang += l;
                if iang > ip {
                    iang -= ip;
                }
                let (ar3, ai3) = (csarr[2 * iang], csarr[2 * iang + 1]);
                iang += l;
                if iang > ip {
                    iang -= ip;
                }
                let (ar4, ai4) = (csarr[2 * iang], csarr[2 * iang + 1]);
                for ik in 0..idl1 {
                    let s = ar1 * ch[c2i(ik, j)] + ar2 * ch[c2i(ik, j + 1)] + ar3 * ch[c2i(ik, j + 2)] + ar4 * ch[c2i(ik, j + 3)];
                    cc[c2i(ik, l)] += s;
                    let s = ai1 * ch[c2i(ik, jc)] + ai2 * ch[c2i(ik, jc - 1)] + ai3 * ch[c2i(ik, jc - 2)] + ai4 * ch[c2i(ik, jc - 3)];
                    cc[c2i(ik, lc)] += s;
                }
                j += 4;
                jc -= 4;
            }
            while j + 1 < ipph {
                iang += l;
                if iang > ip {
                    iang -= ip;
                }
                let (ar1, ai1) = (csarr[2 * iang], csarr[2 * iang + 1]);
                iang += l;
                if iang > ip {
                    iang -= ip;
                }
                let (ar2, ai2) = (csarr[2 * iang], csarr[2 * iang + 1]);
                for ik in 0..idl1 {
                    let s = ar1 * ch[c2i(ik, j)] + ar2 * ch[c2i(ik, j + 1)];
                    cc[c2i(ik, l)] += s;
                    let s = ai1 * ch[c2i(ik, jc)] + ai2 * ch[c2i(ik, jc - 1)];
                    cc[c2i(ik, lc)] += s;
                }
                j += 2;
                jc -= 2;
            }
            while j < ipph {
                iang += l;
                if iang > ip {
                    iang -= ip;
                }
                let (war, wai) = (csarr[2 * iang], csarr[2 * iang + 1]);
                for ik in 0..idl1 {
                    cc[c2i(ik, l)] += war * ch[c2i(ik, j)];
                    cc[c2i(ik, lc)] += wai * ch[c2i(ik, jc)];
                }
                j += 1;
                jc -= 1;
            }
            l += 1;
            lc -= 1;
        }
    }
    for j in 1..ipph {
        for ik in 0..idl1 {
            ch[c2i(ik, 0)] += ch[c2i(ik, j)];
        }
    }
    {
        let mut j = 1;
        let mut jc = ip - 1;
        while j < ipph {
            for k in 0..l1 {
                let a = cc[c1i(0, k, j)];
                let b = cc[c1i(0, k, jc)];
                ch[chi(0, k, jc)] = a + b;
                ch[chi(0, k, j)] = a - b;
            }
            j += 1;
            jc -= 1;
        }
    }
    if ido == 1 {
        return;
    }
    {
        let mut j = 1;
        let mut jc = ip - 1;
        while j < ipph {
            for k in 0..l1 {
                let mut i = 1;
                while i + 2 <= ido {
                    ch[chi(i, k, j)] = cc[c1i(i, k, j)] - cc[c1i(i + 1, k, jc)];
                    ch[chi(i, k, jc)] = cc[c1i(i, k, j)] + cc[c1i(i + 1, k, jc)];
                    ch[chi(i + 1, k, j)] = cc[c1i(i + 1, k, j)] + cc[c1i(i, k, jc)];
                    ch[chi(i + 1, k, jc)] = cc[c1i(i + 1, k, j)] - cc[c1i(i, k, jc)];
                    i += 2;
                }
            }
            j += 1;
            jc -= 1;
        }
    }
    for j in 1..ip {
        let is = (j - 1) * (ido - 1);
        for k in 0..l1 {
            let mut idij = is;
            let mut i = 1;
            while i + 2 <= ido {
                let t1 = ch[chi(i, k, j)];
                let t2 = ch[chi(i + 1, k, j)];
                ch[chi(i, k, j)] = wa[idij] * t1 - wa[idij + 1] * t2;
                ch[chi(i + 1, k, j)] = wa[idij] * t2 + wa[idij + 1] * t1;
                idij += 2;
                i += 2;
            }
        }
    }
}

fn radf2(ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: &[f64]) {
    let cc_ = |a: usize, b: usize, c: usize| unsafe { *cc.get_unchecked(a + ido * (b + l1 * c)) };
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + 2 * c);
    let wa_ = |x: usize, i: usize| unsafe { *wa.get_unchecked(i + x * (ido - 1)) };
    for k in 0..l1 {
        let (a, b) = pm(cc_(0, k, 0), cc_(0, k, 1));
        unsafe { *ch.get_unchecked_mut(chi(0, 0, k)) = a; }
        unsafe { *ch.get_unchecked_mut(chi(ido - 1, 1, k)) = b; }
    }
    if ido & 1 == 0 {
        for k in 0..l1 {
            unsafe { *ch.get_unchecked_mut(chi(0, 1, k)) = -cc_(ido - 1, k, 1); }
            unsafe { *ch.get_unchecked_mut(chi(ido - 1, 0, k)) = cc_(ido - 1, k, 0); }
        }
    }
    if ido <= 2 {
        return;
    }
    for k in 0..l1 {
        let mut i = 2;
        while i < ido {
            let ic = ido - i;
            let (tr2, ti2) = mulpm(wa_(0, i - 2), wa_(0, i - 1), cc_(i - 1, k, 1), cc_(i, k, 1));
            let (a, b) = pm(cc_(i - 1, k, 0), tr2);
            unsafe { *ch.get_unchecked_mut(chi(i - 1, 0, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic - 1, 1, k)) = b; }
            let (a, b) = pm(ti2, cc_(i, k, 0));
            unsafe { *ch.get_unchecked_mut(chi(i, 0, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic, 1, k)) = b; }
            i += 2;
        }
    }
}

fn radf3(ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: &[f64]) {
    let cc_ = |a: usize, b: usize, c: usize| unsafe { *cc.get_unchecked(a + ido * (b + l1 * c)) };
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + 3 * c);
    let wa_ = |x: usize, i: usize| unsafe { *wa.get_unchecked(i + x * (ido - 1)) };
    for k in 0..l1 {
        let cr2 = cc_(0, k, 1) + cc_(0, k, 2);
        unsafe { *ch.get_unchecked_mut(chi(0, 0, k)) = cc_(0, k, 0) + cr2; }
        unsafe { *ch.get_unchecked_mut(chi(0, 2, k)) = TAUI * (cc_(0, k, 2) - cc_(0, k, 1)); }
        unsafe { *ch.get_unchecked_mut(chi(ido - 1, 1, k)) = cc_(0, k, 0) + TAUR * cr2; }
    }
    if ido == 1 {
        return;
    }
    for k in 0..l1 {
        let mut i = 2;
        while i < ido {
            let ic = ido - i;
            let (mut dr2, mut di2) = mulpm(wa_(0, i - 2), wa_(0, i - 1), cc_(i - 1, k, 1), cc_(i, k, 1));
            let (mut dr3, mut di3) = mulpm(wa_(1, i - 2), wa_(1, i - 1), cc_(i - 1, k, 2), cc_(i, k, 2));
            // REARRANGE(dr2, di2, dr3, di3)
            let (t1, t2, t3, t4) = (dr2 + dr3, dr3 - dr2, di2 + di3, di2 - di3);
            dr2 = t1;
            di2 = t3;
            dr3 = t4;
            di3 = t2;
            unsafe { *ch.get_unchecked_mut(chi(i - 1, 0, k)) = cc_(i - 1, k, 0) + dr2; }
            unsafe { *ch.get_unchecked_mut(chi(i, 0, k)) = cc_(i, k, 0) + di2; }
            let tr2 = cc_(i - 1, k, 0) + TAUR * dr2;
            let ti2 = cc_(i, k, 0) + TAUR * di2;
            let tr3 = TAUI * dr3;
            let ti3 = TAUI * di3;
            let (a, b) = pm(tr2, tr3);
            unsafe { *ch.get_unchecked_mut(chi(i - 1, 2, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic - 1, 1, k)) = b; }
            let (a, b) = pm(ti3, ti2);
            unsafe { *ch.get_unchecked_mut(chi(i, 2, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic, 1, k)) = b; }
            i += 2;
        }
    }
}

fn radf4(ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: &[f64]) {
    let cc_ = |a: usize, b: usize, c: usize| unsafe { *cc.get_unchecked(a + ido * (b + l1 * c)) };
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + 4 * c);
    let wa_ = |x: usize, i: usize| unsafe { *wa.get_unchecked(i + x * (ido - 1)) };
    for k in 0..l1 {
        let (tr1, b) = pm(cc_(0, k, 3), cc_(0, k, 1));
        unsafe { *ch.get_unchecked_mut(chi(0, 2, k)) = b; }
        let (tr2, b) = pm(cc_(0, k, 0), cc_(0, k, 2));
        unsafe { *ch.get_unchecked_mut(chi(ido - 1, 1, k)) = b; }
        let (a, b) = pm(tr2, tr1);
        unsafe { *ch.get_unchecked_mut(chi(0, 0, k)) = a; }
        unsafe { *ch.get_unchecked_mut(chi(ido - 1, 3, k)) = b; }
    }
    if ido & 1 == 0 {
        for k in 0..l1 {
            let ti1 = -HSQT2 * (cc_(ido - 1, k, 1) + cc_(ido - 1, k, 3));
            let tr1 = HSQT2 * (cc_(ido - 1, k, 1) - cc_(ido - 1, k, 3));
            let (a, b) = pm(cc_(ido - 1, k, 0), tr1);
            unsafe { *ch.get_unchecked_mut(chi(ido - 1, 0, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ido - 1, 2, k)) = b; }
            let (a, b) = pm(ti1, cc_(ido - 1, k, 2));
            unsafe { *ch.get_unchecked_mut(chi(0, 3, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(0, 1, k)) = b; }
        }
    }
    if ido <= 2 {
        return;
    }
    for k in 0..l1 {
        let mut i = 2;
        while i < ido {
            let ic = ido - i;
            let (cr2, ci2) = mulpm(wa_(0, i - 2), wa_(0, i - 1), cc_(i - 1, k, 1), cc_(i, k, 1));
            let (cr3, ci3) = mulpm(wa_(1, i - 2), wa_(1, i - 1), cc_(i - 1, k, 2), cc_(i, k, 2));
            let (cr4, ci4) = mulpm(wa_(2, i - 2), wa_(2, i - 1), cc_(i - 1, k, 3), cc_(i, k, 3));
            let (tr1, tr4) = pm(cr4, cr2);
            let (ti1, ti4) = pm(ci2, ci4);
            let (tr2, tr3) = pm(cc_(i - 1, k, 0), cr3);
            let (ti2, ti3) = pm(cc_(i, k, 0), ci3);
            let (a, b) = pm(tr2, tr1);
            unsafe { *ch.get_unchecked_mut(chi(i - 1, 0, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic - 1, 3, k)) = b; }
            let (a, b) = pm(ti1, ti2);
            unsafe { *ch.get_unchecked_mut(chi(i, 0, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic, 3, k)) = b; }
            let (a, b) = pm(tr3, ti4);
            unsafe { *ch.get_unchecked_mut(chi(i - 1, 2, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic - 1, 1, k)) = b; }
            let (a, b) = pm(tr4, ti3);
            unsafe { *ch.get_unchecked_mut(chi(i, 2, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic, 1, k)) = b; }
            i += 2;
        }
    }
}

fn radf5(ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: &[f64]) {
    let cc_ = |a: usize, b: usize, c: usize| unsafe { *cc.get_unchecked(a + ido * (b + l1 * c)) };
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + 5 * c);
    let wa_ = |x: usize, i: usize| unsafe { *wa.get_unchecked(i + x * (ido - 1)) };
    for k in 0..l1 {
        let (cr2, ci5) = pm(cc_(0, k, 4), cc_(0, k, 1));
        let (cr3, ci4) = pm(cc_(0, k, 3), cc_(0, k, 2));
        unsafe { *ch.get_unchecked_mut(chi(0, 0, k)) = cc_(0, k, 0) + cr2 + cr3; }
        unsafe { *ch.get_unchecked_mut(chi(ido - 1, 1, k)) = cc_(0, k, 0) + TR11 * cr2 + TR12 * cr3; }
        unsafe { *ch.get_unchecked_mut(chi(0, 2, k)) = TI11 * ci5 + TI12 * ci4; }
        unsafe { *ch.get_unchecked_mut(chi(ido - 1, 3, k)) = cc_(0, k, 0) + TR12 * cr2 + TR11 * cr3; }
        unsafe { *ch.get_unchecked_mut(chi(0, 4, k)) = TI12 * ci5 - TI11 * ci4; }
    }
    if ido == 1 {
        return;
    }
    for k in 0..l1 {
        let mut i = 2;
        let mut ic = ido - 2;
        while i < ido {
            let (mut dr2, mut di2) = mulpm(wa_(0, i - 2), wa_(0, i - 1), cc_(i - 1, k, 1), cc_(i, k, 1));
            let (mut dr3, mut di3) = mulpm(wa_(1, i - 2), wa_(1, i - 1), cc_(i - 1, k, 2), cc_(i, k, 2));
            let (mut dr4, mut di4) = mulpm(wa_(2, i - 2), wa_(2, i - 1), cc_(i - 1, k, 3), cc_(i, k, 3));
            let (mut dr5, mut di5) = mulpm(wa_(3, i - 2), wa_(3, i - 1), cc_(i - 1, k, 4), cc_(i, k, 4));
            {
                let (t1, t2, t3, t4) = (dr2 + dr5, dr5 - dr2, di2 + di5, di2 - di5);
                dr2 = t1;
                di2 = t3;
                dr5 = t4;
                di5 = t2;
            }
            {
                let (t1, t2, t3, t4) = (dr3 + dr4, dr4 - dr3, di3 + di4, di3 - di4);
                dr3 = t1;
                di3 = t3;
                dr4 = t4;
                di4 = t2;
            }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, 0, k)) = cc_(i - 1, k, 0) + dr2 + dr3; }
            unsafe { *ch.get_unchecked_mut(chi(i, 0, k)) = cc_(i, k, 0) + di2 + di3; }
            let tr2 = cc_(i - 1, k, 0) + TR11 * dr2 + TR12 * dr3;
            let ti2 = cc_(i, k, 0) + TR11 * di2 + TR12 * di3;
            let tr3 = cc_(i - 1, k, 0) + TR12 * dr2 + TR11 * dr3;
            let ti3 = cc_(i, k, 0) + TR12 * di2 + TR11 * di3;
            let tr5 = TI11 * dr5 + TI12 * dr4;
            let ti5 = TI11 * di5 + TI12 * di4;
            let tr4 = TI12 * dr5 - TI11 * dr4;
            let ti4 = TI12 * di5 - TI11 * di4;
            let (a, b) = pm(tr2, tr5);
            unsafe { *ch.get_unchecked_mut(chi(i - 1, 2, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic - 1, 1, k)) = b; }
            let (a, b) = pm(ti5, ti2);
            unsafe { *ch.get_unchecked_mut(chi(i, 2, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic, 1, k)) = b; }
            let (a, b) = pm(tr3, tr4);
            unsafe { *ch.get_unchecked_mut(chi(i - 1, 4, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic - 1, 3, k)) = b; }
            let (a, b) = pm(ti4, ti3);
            unsafe { *ch.get_unchecked_mut(chi(i, 4, k)) = a; }
            unsafe { *ch.get_unchecked_mut(chi(ic, 3, k)) = b; }
            i += 2;
            ic = ic.wrapping_sub(2);
        }
    }
}

fn radb2(ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: &[f64]) {
    let cc_ = |a: usize, b: usize, c: usize| unsafe { *cc.get_unchecked(a + ido * (b + 2 * c)) };
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let wa_ = |x: usize, i: usize| unsafe { *wa.get_unchecked(i + x * (ido - 1)) };
    for k in 0..l1 {
        let (a, b) = pm(cc_(0, 0, k), cc_(ido - 1, 1, k));
        unsafe { *ch.get_unchecked_mut(chi(0, k, 0)) = a; }
        unsafe { *ch.get_unchecked_mut(chi(0, k, 1)) = b; }
    }
    if ido & 1 == 0 {
        for k in 0..l1 {
            unsafe { *ch.get_unchecked_mut(chi(ido - 1, k, 0)) = 2.0 * cc_(ido - 1, 0, k); }
            unsafe { *ch.get_unchecked_mut(chi(ido - 1, k, 1)) = -2.0 * cc_(0, 1, k); }
        }
    }
    if ido <= 2 {
        return;
    }
    for k in 0..l1 {
        let mut i = 2;
        while i < ido {
            let ic = ido - i;
            let (a, tr2) = pm(cc_(i - 1, 0, k), cc_(ic - 1, 1, k));
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 0)) = a; }
            let (ti2, b) = pm(cc_(i, 0, k), cc_(ic, 1, k));
            unsafe { *ch.get_unchecked_mut(chi(i, k, 0)) = b; }
            let (x, y) = mulpm(wa_(0, i - 2), wa_(0, i - 1), ti2, tr2);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 1)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 1)) = y; }
            i += 2;
        }
    }
}

fn radb3(ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: &[f64]) {
    let cc_ = |a: usize, b: usize, c: usize| unsafe { *cc.get_unchecked(a + ido * (b + 3 * c)) };
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let wa_ = |x: usize, i: usize| unsafe { *wa.get_unchecked(i + x * (ido - 1)) };
    for k in 0..l1 {
        let tr2 = 2.0 * cc_(ido - 1, 1, k);
        let cr2 = cc_(0, 0, k) + TAUR * tr2;
        unsafe { *ch.get_unchecked_mut(chi(0, k, 0)) = cc_(0, 0, k) + tr2; }
        let ci3 = (2.0 * TAUI) * cc_(0, 2, k);
        let (a, b) = pm(cr2, ci3);
        unsafe { *ch.get_unchecked_mut(chi(0, k, 2)) = a; }
        unsafe { *ch.get_unchecked_mut(chi(0, k, 1)) = b; }
    }
    if ido == 1 {
        return;
    }
    for k in 0..l1 {
        let mut i = 2;
        let mut ic = ido - 2;
        while i < ido {
            let tr2 = cc_(i - 1, 2, k) + cc_(ic - 1, 1, k);
            let ti2 = cc_(i, 2, k) - cc_(ic, 1, k);
            let cr2 = cc_(i - 1, 0, k) + TAUR * tr2;
            let ci2 = cc_(i, 0, k) + TAUR * ti2;
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 0)) = cc_(i - 1, 0, k) + tr2; }
            unsafe { *ch.get_unchecked_mut(chi(i, k, 0)) = cc_(i, 0, k) + ti2; }
            let cr3 = TAUI * (cc_(i - 1, 2, k) - cc_(ic - 1, 1, k));
            let ci3 = TAUI * (cc_(i, 2, k) + cc_(ic, 1, k));
            let (dr3, dr2) = pm(cr2, ci3);
            let (di2, di3) = pm(ci2, cr3);
            let (x, y) = mulpm(wa_(0, i - 2), wa_(0, i - 1), di2, dr2);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 1)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 1)) = y; }
            let (x, y) = mulpm(wa_(1, i - 2), wa_(1, i - 1), di3, dr3);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 2)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 2)) = y; }
            i += 2;
            ic = ic.wrapping_sub(2);
        }
    }
}

fn radb4(ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: &[f64]) {
    let cc_ = |a: usize, b: usize, c: usize| unsafe { *cc.get_unchecked(a + ido * (b + 4 * c)) };
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let wa_ = |x: usize, i: usize| unsafe { *wa.get_unchecked(i + x * (ido - 1)) };
    for k in 0..l1 {
        let (tr2, tr1) = pm(cc_(0, 0, k), cc_(ido - 1, 3, k));
        let tr3 = 2.0 * cc_(ido - 1, 1, k);
        let tr4 = 2.0 * cc_(0, 2, k);
        let (a, b) = pm(tr2, tr3);
        unsafe { *ch.get_unchecked_mut(chi(0, k, 0)) = a; }
        unsafe { *ch.get_unchecked_mut(chi(0, k, 2)) = b; }
        let (a, b) = pm(tr1, tr4);
        unsafe { *ch.get_unchecked_mut(chi(0, k, 3)) = a; }
        unsafe { *ch.get_unchecked_mut(chi(0, k, 1)) = b; }
    }
    if ido & 1 == 0 {
        for k in 0..l1 {
            let (ti1, ti2) = pm(cc_(0, 3, k), cc_(0, 1, k));
            let (tr2, tr1) = pm(cc_(ido - 1, 0, k), cc_(ido - 1, 2, k));
            unsafe { *ch.get_unchecked_mut(chi(ido - 1, k, 0)) = tr2 + tr2; }
            unsafe { *ch.get_unchecked_mut(chi(ido - 1, k, 1)) = SQRT2 * (tr1 - ti1); }
            unsafe { *ch.get_unchecked_mut(chi(ido - 1, k, 2)) = ti2 + ti2; }
            unsafe { *ch.get_unchecked_mut(chi(ido - 1, k, 3)) = -SQRT2 * (tr1 + ti1); }
        }
    }
    if ido <= 2 {
        return;
    }
    for k in 0..l1 {
        let mut i = 2;
        while i < ido {
            let ic = ido - i;
            let (tr2, tr1) = pm(cc_(i - 1, 0, k), cc_(ic - 1, 3, k));
            let (ti1, ti2) = pm(cc_(i, 0, k), cc_(ic, 3, k));
            let (tr4, ti3) = pm(cc_(i, 2, k), cc_(ic, 1, k));
            let (tr3, ti4) = pm(cc_(i - 1, 2, k), cc_(ic - 1, 1, k));
            let (a, cr3) = pm(tr2, tr3);
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 0)) = a; }
            let (a, ci3) = pm(ti2, ti3);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 0)) = a; }
            let (cr4, cr2) = pm(tr1, tr4);
            let (ci2, ci4) = pm(ti1, ti4);
            let (x, y) = mulpm(wa_(0, i - 2), wa_(0, i - 1), ci2, cr2);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 1)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 1)) = y; }
            let (x, y) = mulpm(wa_(1, i - 2), wa_(1, i - 1), ci3, cr3);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 2)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 2)) = y; }
            let (x, y) = mulpm(wa_(2, i - 2), wa_(2, i - 1), ci4, cr4);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 3)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 3)) = y; }
            i += 2;
        }
    }
}

fn radb5(ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: &[f64]) {
    let cc_ = |a: usize, b: usize, c: usize| unsafe { *cc.get_unchecked(a + ido * (b + 5 * c)) };
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let wa_ = |x: usize, i: usize| unsafe { *wa.get_unchecked(i + x * (ido - 1)) };
    for k in 0..l1 {
        let ti5 = cc_(0, 2, k) + cc_(0, 2, k);
        let ti4 = cc_(0, 4, k) + cc_(0, 4, k);
        let tr2 = cc_(ido - 1, 1, k) + cc_(ido - 1, 1, k);
        let tr3 = cc_(ido - 1, 3, k) + cc_(ido - 1, 3, k);
        unsafe { *ch.get_unchecked_mut(chi(0, k, 0)) = cc_(0, 0, k) + tr2 + tr3; }
        let cr2 = cc_(0, 0, k) + TR11 * tr2 + TR12 * tr3;
        let cr3 = cc_(0, 0, k) + TR12 * tr2 + TR11 * tr3;
        let (ci5, ci4) = mulpm(ti5, ti4, TI11, TI12);
        let (a, b) = pm(cr2, ci5);
        unsafe { *ch.get_unchecked_mut(chi(0, k, 4)) = a; }
        unsafe { *ch.get_unchecked_mut(chi(0, k, 1)) = b; }
        let (a, b) = pm(cr3, ci4);
        unsafe { *ch.get_unchecked_mut(chi(0, k, 3)) = a; }
        unsafe { *ch.get_unchecked_mut(chi(0, k, 2)) = b; }
    }
    if ido == 1 {
        return;
    }
    for k in 0..l1 {
        let mut i = 2;
        let mut ic = ido - 2;
        while i < ido {
            let (tr2, tr5) = pm(cc_(i - 1, 2, k), cc_(ic - 1, 1, k));
            let (ti5, ti2) = pm(cc_(i, 2, k), cc_(ic, 1, k));
            let (tr3, tr4) = pm(cc_(i - 1, 4, k), cc_(ic - 1, 3, k));
            let (ti4, ti3) = pm(cc_(i, 4, k), cc_(ic, 3, k));
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 0)) = cc_(i - 1, 0, k) + tr2 + tr3; }
            unsafe { *ch.get_unchecked_mut(chi(i, k, 0)) = cc_(i, 0, k) + ti2 + ti3; }
            let cr2 = cc_(i - 1, 0, k) + TR11 * tr2 + TR12 * tr3;
            let ci2 = cc_(i, 0, k) + TR11 * ti2 + TR12 * ti3;
            let cr3 = cc_(i - 1, 0, k) + TR12 * tr2 + TR11 * tr3;
            let ci3 = cc_(i, 0, k) + TR12 * ti2 + TR11 * ti3;
            let (cr5, cr4) = mulpm(tr5, tr4, TI11, TI12);
            let (ci5, ci4) = mulpm(ti5, ti4, TI11, TI12);
            let (dr4, dr3) = pm(cr3, ci4);
            let (di3, di4) = pm(ci3, cr4);
            let (dr5, dr2) = pm(cr2, ci5);
            let (di2, di5) = pm(ci2, cr5);
            let (x, y) = mulpm(wa_(0, i - 2), wa_(0, i - 1), di2, dr2);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 1)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 1)) = y; }
            let (x, y) = mulpm(wa_(1, i - 2), wa_(1, i - 1), di3, dr3);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 2)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 2)) = y; }
            let (x, y) = mulpm(wa_(2, i - 2), wa_(2, i - 1), di4, dr4);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 3)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 3)) = y; }
            let (x, y) = mulpm(wa_(3, i - 2), wa_(3, i - 1), di5, dr5);
            unsafe { *ch.get_unchecked_mut(chi(i, k, 4)) = x; }
            unsafe { *ch.get_unchecked_mut(chi(i - 1, k, 4)) = y; }
            i += 2;
            ic = ic.wrapping_sub(2);
        }
    }
}

/// `pocketfft_r<double>`: packed FFTPACK plan or Bluestein, chosen exactly like pocketfft.
pub(super) enum RPlan {
    Packed(RfftPlan),
    Blue(BluePlan),
}

impl RPlan {
    pub fn new(n: usize) -> RPlan {
        if use_bluestein(n, true) {
            RPlan::Blue(BluePlan::new(n))
        } else {
            RPlan::Packed(RfftPlan::new(n))
        }
    }
    pub fn exec(&self, c: &mut [f64], fct: f64, r2hc: bool) {
        match self {
            RPlan::Packed(p) => p.exec(c, fct, r2hc),
            RPlan::Blue(p) => p.exec_r(c, fct, r2hc),
        }
    }
}

thread_local! {
    static PLANS: RefCell<HashMap<usize, Rc<RPlan>>> = RefCell::new(HashMap::new());
}

fn plan(n: usize) -> Rc<RPlan> {
    PLANS.with(|p| p.borrow_mut().entry(n).or_insert_with(|| Rc::new(RPlan::new(n))).clone())
}

/// `pocketfft_c<double>`: packed complex plan or Bluestein.
enum CPlan {
    Packed(CfftPlan),
    Blue(BluePlan),
}

thread_local! {
    static CPLANS: RefCell<HashMap<usize, Rc<CPlan>>> = RefCell::new(HashMap::new());
}

/// Complex FFT exactly as pocketfft's `c2c` (numpy.fft.fft / ifft, scipy.fft.fft / ifft):
/// `forward` selects the sign, `fct` the normalisation (1.0 for fft, `1/n` for ifft --
/// pass the same value numpy/scipy would, e.g. `inverse_norm_factor(n)`).
pub fn cfft(x: &[Complex64], forward: bool, fct: f64) -> Vec<Complex64> {
    let n = x.len();
    if n == 0 {
        return vec![];
    }
    let p = CPLANS.with(|p| {
        p.borrow_mut()
            .entry(n)
            .or_insert_with(|| {
                Rc::new(if use_bluestein(n, false) { CPlan::Blue(BluePlan::new(n)) } else { CPlan::Packed(CfftPlan::new(n)) })
            })
            .clone()
    });
    let mut c: Vec<Cx> = x.iter().map(|v| Cx::new(v.re, v.im)).collect();
    match &*p {
        CPlan::Packed(pl) => pl.exec(&mut c, fct, forward),
        CPlan::Blue(pl) => pl.exec(&mut c, fct, forward),
    }
    c.into_iter().map(|v| Complex64::new(v.r, v.i)).collect()
}

/// pocketfft's backward normalisation factor `T(1/ldbl_t(n))` (scipy.fft / numpy.fft ifft, irfft).
pub fn inverse_norm_factor(n: usize) -> f64 {
    ld_div_to_f64(1u64 << 63, -63, n as u64)
}

/// Lengths planned so far on this thread with their plan kind (debug aid):
/// "radix2345" (packed, factors 2-5 only), "generic" (packed with radfg/radbg), "bluestein".
pub fn planned_lengths() -> Vec<(usize, &'static str)> {
    let mut v: Vec<(usize, &'static str)> = PLANS.with(|p| {
        p.borrow()
            .iter()
            .map(|(&n, pl)| {
                let kind = match &**pl {
                    RPlan::Blue(_) => "bluestein",
                    RPlan::Packed(r) if r.fact.iter().any(|f| f.0 > 5) => "generic",
                    RPlan::Packed(_) => "radix2345",
                };
                (n, kind)
            })
            .collect()
    });
    v.sort();
    v
}

/// `scipy.fft.rfft(x, n)` exactly (any n >= 1).
pub fn rfft(x: &[f64], n: usize) -> Vec<Complex64> {
    let p = plan(n);
    let mut t = vec![0.0f64; n];
    let m = x.len().min(n);
    t[..m].copy_from_slice(&x[..m]);
    p.exec(&mut t, 1.0, true);
    let mut out = Vec::with_capacity(n / 2 + 1);
    out.push(Complex64::new(t[0], 0.0));
    let mut i = 1;
    while i + 1 < n {
        out.push(Complex64::new(t[i], t[i + 1]));
        i += 2;
    }
    if i < n {
        out.push(Complex64::new(t[i], 0.0));
    }
    out
}

/// `scipy.fft.irfft(X, n)` (norm='backward') exactly (any n >= 1).
pub fn irfft(xf: &[Complex64], n: usize) -> Vec<f64> {
    let p = plan(n);
    let nb = n / 2 + 1;
    let get = |k: usize| if k < xf.len() && k < nb { xf[k] } else { Complex64::new(0.0, 0.0) };
    let mut t = vec![0.0f64; n];
    t[0] = get(0).re;
    let mut i = 1;
    let mut ii = 1;
    while i + 1 < n {
        let c = get(ii);
        t[i] = c.re;
        t[i + 1] = c.im;
        i += 2;
        ii += 1;
    }
    if i < n {
        t[i] = get(ii).re;
    }
    p.exec(&mut t, inverse_norm_factor(n), false);
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ld_div_matches_known_values() {
        // values checked against numpy.longdouble on x86-64
        assert_eq!(ld_div_to_f64(0xC90F_DAA2_2168_C235, -64, 256), 0.0030679615757712823);
        assert_eq!(ld_div_to_f64(0xC90F_DAA2_2168_C235, -64, 500), 0.0015707963267948967);
        assert_eq!(ld_div_to_f64(0xC90F_DAA2_2168_C235, -64, 819200), 9.587379924285258e-07);
        assert_eq!(ld_div_to_f64(0xC90F_DAA2_2168_C235, -64, 3), 0.26179938779914946);
        assert_eq!(ld_div_to_f64(0xC90F_DAA2_2168_C235, -64, 1000003), 7.853958072100267e-07);
        assert_eq!(ld_div_to_f64(1 << 63, -63, 1000003), 9.99997000009e-07);
        assert_eq!(ld_div_to_f64(1 << 63, -63, 3), 1.0 / 3.0);
    }
}
