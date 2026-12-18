//! Bit-exact port of pocketfft's complex FFTPACK plan (`cfftp`: pass2/3/4/5/7/8/11 + passg) and
//! of the Bluestein transform (`fftblue`) used by `pocketfft_r` for lengths with a large prime
//! factor. Operation order follows `pocketfft_hdronly.h` (scipy 1.15) exactly; no FMA.

#![allow(unused_unsafe)]

use super::pocketfft::{good_size_cmplx, SinCos};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Cx {
    pub(super) r: f64,
    pub(super) i: f64,
}

impl Cx {
    #[inline(always)]
    pub(super) fn new(r: f64, i: f64) -> Cx {
        Cx { r, i }
    }
    #[inline(always)]
    fn add(self, o: Cx) -> Cx {
        Cx::new(self.r + o.r, self.i + o.i)
    }
    #[inline(always)]
    fn sub(self, o: Cx) -> Cx {
        Cx::new(self.r - o.r, self.i - o.i)
    }
    #[inline(always)]
    fn scale(self, f: f64) -> Cx {
        Cx::new(self.r * f, self.i * f)
    }
}

#[inline(always)]
fn pm(c: Cx, d: Cx) -> (Cx, Cx) {
    (c.add(d), c.sub(d))
}

/// `special_mul<fwd>(v, w)`
#[inline(always)]
fn smul<const FWD: bool>(v: Cx, w: Cx) -> Cx {
    if FWD {
        Cx::new(v.r * w.r + v.i * w.i, v.i * w.r - v.r * w.i)
    } else {
        Cx::new(v.r * w.r - v.i * w.i, v.r * w.i + v.i * w.r)
    }
}

#[inline(always)]
fn rotx90<const FWD: bool>(a: Cx) -> Cx {
    if FWD {
        Cx::new(a.i, -a.r)
    } else {
        Cx::new(-a.i, a.r)
    }
}

const HSQT2: f64 = 0.707106781186547524400844362104849;

#[inline(always)]
fn rotx45<const FWD: bool>(a: Cx) -> Cx {
    if FWD {
        Cx::new(HSQT2 * (a.r + a.i), HSQT2 * (a.i - a.r))
    } else {
        Cx::new(HSQT2 * (a.r - a.i), HSQT2 * (a.i + a.r))
    }
}

#[inline(always)]
fn rotx135<const FWD: bool>(a: Cx) -> Cx {
    if FWD {
        Cx::new(HSQT2 * (a.i - a.r), HSQT2 * (-a.r - a.i))
    } else {
        Cx::new(HSQT2 * (-a.r - a.i), HSQT2 * (a.r - a.i))
    }
}

#[inline(always)]
fn sgn<const FWD: bool>(x: f64) -> f64 {
    if FWD {
        -x
    } else {
        x
    }
}

/// `cfftp<double>`
pub(super) struct CfftPlan {
    length: usize,
    fact: Vec<(usize, usize, usize)>, // (factor, tw offset, tws offset (ip > 11))
    mem: Vec<Cx>,
}

macro_rules! idx {
    ($v:expr, $i:expr) => {
        unsafe { *$v.get_unchecked($i) }
    };
}
macro_rules! set {
    ($v:expr, $i:expr, $x:expr) => {
        unsafe { *$v.get_unchecked_mut($i) = $x }
    };
}

impl CfftPlan {
    pub(super) fn new(length: usize) -> CfftPlan {
        assert!(length > 0, "zero-length FFT requested");
        if length == 1 {
            return CfftPlan { length, fact: vec![], mem: vec![] };
        }
        let mut fact: Vec<usize> = Vec::new();
        let mut len = length;
        while len & 7 == 0 {
            fact.push(8);
            len >>= 3;
        }
        while len & 3 == 0 {
            fact.push(4);
            len >>= 2;
        }
        if len & 1 == 0 {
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
        let twiddle = SinCos::new(length);
        let mut mem: Vec<Cx> = Vec::new();
        let mut out = Vec::with_capacity(fact.len());
        let mut l1 = 1;
        for &ip in &fact {
            let ido = length / (l1 * ip);
            let off = mem.len();
            mem.resize(off + (ip - 1) * (ido - 1), Cx::default());
            for j in 1..ip {
                for i in 1..ido {
                    let t = twiddle.get(j * l1 * i);
                    mem[off + (j - 1) * (ido - 1) + i - 1] = Cx::new(t.0, t.1);
                }
            }
            let offs = mem.len();
            if ip > 11 {
                mem.resize(offs + ip, Cx::default());
                for j in 0..ip {
                    let t = twiddle.get(j * l1 * ido);
                    mem[offs + j] = Cx::new(t.0, t.1);
                }
            }
            out.push((ip, off, offs));
            l1 *= ip;
        }
        CfftPlan { length, fact: out, mem }
    }

    pub(super) fn exec(&self, c: &mut [Cx], fct: f64, fwd: bool) {
        if fwd {
            self.pass_all::<true>(c, fct)
        } else {
            self.pass_all::<false>(c, fct)
        }
    }

    fn pass_all<const FWD: bool>(&self, c: &mut [Cx], fct: f64) {
        let length = self.length;
        if length == 1 {
            c[0] = c[0].scale(fct);
            return;
        }
        let c = &mut c[..length];
        let mut chv = vec![Cx::default(); length];
        let ch = &mut chv[..];
        let mut in_c = true;
        let mut l1 = 1;
        for &(ip, off, offs) in &self.fact {
            let l2 = ip * l1;
            let ido = length / l2;
            let wa = &self.mem[off..];
            let (p1, p2): (&mut [Cx], &mut [Cx]) = if in_c { (&mut *c, &mut *ch) } else { (&mut *ch, &mut *c) };
            match ip {
                4 => pass4::<FWD>(ido, l1, p1, p2, wa),
                8 => pass8::<FWD>(ido, l1, p1, p2, wa),
                2 => pass2::<FWD>(ido, l1, p1, p2, wa),
                3 => pass3::<FWD>(ido, l1, p1, p2, wa),
                5 => pass5::<FWD>(ido, l1, p1, p2, wa),
                7 => pass7::<FWD>(ido, l1, p1, p2, wa),
                11 => pass11::<FWD>(ido, l1, p1, p2, wa),
                _ => {
                    passg::<FWD>(ido, ip, l1, p1, p2, wa, &self.mem[offs..offs + ip]);
                    in_c = !in_c;
                }
            }
            in_c = !in_c;
            l1 = l2;
        }
        if !in_c {
            if fct != 1.0 {
                for i in 0..length {
                    c[i] = ch[i].scale(fct);
                }
            } else {
                c.copy_from_slice(ch);
            }
        } else if fct != 1.0 {
            for v in c.iter_mut() {
                *v = v.scale(fct);
            }
        }
    }
}

fn pass2<const FWD: bool>(ido: usize, l1: usize, cc: &[Cx], ch: &mut [Cx], wa: &[Cx]) {
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 2 * c);
    let wai = |x: usize, i: usize| i - 1 + x * (ido - 1);
    for k in 0..l1 {
        let (a, b) = pm(idx!(cc, cci(0, 0, k)), idx!(cc, cci(0, 1, k)));
        set!(ch, chi(0, k, 0), a);
        set!(ch, chi(0, k, 1), b);
        for i in 1..ido {
            let (x, y) = (idx!(cc, cci(i, 0, k)), idx!(cc, cci(i, 1, k)));
            set!(ch, chi(i, k, 0), x.add(y));
            set!(ch, chi(i, k, 1), smul::<FWD>(x.sub(y), idx!(wa, wai(0, i))));
        }
    }
}

fn pass3<const FWD: bool>(ido: usize, l1: usize, cc: &[Cx], ch: &mut [Cx], wa: &[Cx]) {
    let tw1r = -0.5;
    let tw1i = sgn::<FWD>(0.8660254037844386467637231707529362);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 3 * c);
    let wai = |x: usize, i: usize| i - 1 + x * (ido - 1);
    for k in 0..l1 {
        for i in 0..ido {
            let t0 = idx!(cc, cci(i, 0, k));
            let (t1, t2) = pm(idx!(cc, cci(i, 1, k)), idx!(cc, cci(i, 2, k)));
            set!(ch, chi(i, k, 0), t0.add(t1));
            let ca = t0.add(t1.scale(tw1r));
            let cb = Cx::new(-t2.i * tw1i, t2.r * tw1i);
            if i == 0 {
                let (a, b) = pm(ca, cb);
                set!(ch, chi(0, k, 1), a);
                set!(ch, chi(0, k, 2), b);
            } else {
                set!(ch, chi(i, k, 1), smul::<FWD>(ca.add(cb), idx!(wa, wai(0, i))));
                set!(ch, chi(i, k, 2), smul::<FWD>(ca.sub(cb), idx!(wa, wai(1, i))));
            }
        }
    }
}

fn pass4<const FWD: bool>(ido: usize, l1: usize, cc: &[Cx], ch: &mut [Cx], wa: &[Cx]) {
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 4 * c);
    let wai = |x: usize, i: usize| i - 1 + x * (ido - 1);
    for k in 0..l1 {
        {
            let (t2, t1) = pm(idx!(cc, cci(0, 0, k)), idx!(cc, cci(0, 2, k)));
            let (t3, t4) = pm(idx!(cc, cci(0, 1, k)), idx!(cc, cci(0, 3, k)));
            let t4 = rotx90::<FWD>(t4);
            let (a, b) = pm(t2, t3);
            set!(ch, chi(0, k, 0), a);
            set!(ch, chi(0, k, 2), b);
            let (a, b) = pm(t1, t4);
            set!(ch, chi(0, k, 1), a);
            set!(ch, chi(0, k, 3), b);
        }
        for i in 1..ido {
            let (cc0, cc1, cc2, cc3) =
                (idx!(cc, cci(i, 0, k)), idx!(cc, cci(i, 1, k)), idx!(cc, cci(i, 2, k)), idx!(cc, cci(i, 3, k)));
            let (t2, t1) = pm(cc0, cc2);
            let (t3, t4) = pm(cc1, cc3);
            let t4 = rotx90::<FWD>(t4);
            set!(ch, chi(i, k, 0), t2.add(t3));
            set!(ch, chi(i, k, 1), smul::<FWD>(t1.add(t4), idx!(wa, wai(0, i))));
            set!(ch, chi(i, k, 2), smul::<FWD>(t2.sub(t3), idx!(wa, wai(1, i))));
            set!(ch, chi(i, k, 3), smul::<FWD>(t1.sub(t4), idx!(wa, wai(2, i))));
        }
    }
}

fn pass5<const FWD: bool>(ido: usize, l1: usize, cc: &[Cx], ch: &mut [Cx], wa: &[Cx]) {
    let tw1r = 0.3090169943749474241022934171828191;
    let tw1i = sgn::<FWD>(0.9510565162951535721164393333793821);
    let tw2r = -0.8090169943749474241022934171828191;
    let tw2i = sgn::<FWD>(0.5877852522924731291687059546390728);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 5 * c);
    let wai = |x: usize, i: usize| i - 1 + x * (ido - 1);
    for k in 0..l1 {
        for i in 0..ido {
            let t0 = idx!(cc, cci(i, 0, k));
            let (t1, t4) = pm(idx!(cc, cci(i, 1, k)), idx!(cc, cci(i, 4, k)));
            let (t2, t3) = pm(idx!(cc, cci(i, 2, k)), idx!(cc, cci(i, 3, k)));
            set!(ch, chi(i, k, 0), Cx::new(t0.r + t1.r + t2.r, t0.i + t1.i + t2.i));
            let mut step = |u1: usize, u2: usize, twar: f64, twbr: f64, twai: f64, twbi: f64| {
                let ca = Cx::new(t0.r + twar * t1.r + twbr * t2.r, t0.i + twar * t1.i + twbr * t2.i);
                let cb = Cx::new(-(twai * t4.i + twbi * t3.i), twai * t4.r + twbi * t3.r);
                if i == 0 {
                    let (a, b) = pm(ca, cb);
                    set!(ch, chi(0, k, u1), a);
                    set!(ch, chi(0, k, u2), b);
                } else {
                    set!(ch, chi(i, k, u1), smul::<FWD>(ca.add(cb), idx!(wa, wai(u1 - 1, i))));
                    set!(ch, chi(i, k, u2), smul::<FWD>(ca.sub(cb), idx!(wa, wai(u2 - 1, i))));
                }
            };
            step(1, 4, tw1r, tw2r, tw1i, tw2i);
            step(2, 3, tw2r, tw1r, tw2i, -tw1i);
        }
    }
}

fn pass7<const FWD: bool>(ido: usize, l1: usize, cc: &[Cx], ch: &mut [Cx], wa: &[Cx]) {
    let tw1r = 0.6234898018587335305250048840042398;
    let tw1i = sgn::<FWD>(0.7818314824680298087084445266740578);
    let tw2r = -0.2225209339563144042889025644967948;
    let tw2i = sgn::<FWD>(0.9749279121818236070181316829939312);
    let tw3r = -0.9009688679024191262361023195074451;
    let tw3i = sgn::<FWD>(0.433883739117558120475768332848359);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 7 * c);
    let wai = |x: usize, i: usize| i - 1 + x * (ido - 1);
    for k in 0..l1 {
        for i in 0..ido {
            let t1 = idx!(cc, cci(i, 0, k));
            let (t2, t7) = pm(idx!(cc, cci(i, 1, k)), idx!(cc, cci(i, 6, k)));
            let (t3, t6) = pm(idx!(cc, cci(i, 2, k)), idx!(cc, cci(i, 5, k)));
            let (t4, t5) = pm(idx!(cc, cci(i, 3, k)), idx!(cc, cci(i, 4, k)));
            set!(ch, chi(i, k, 0), Cx::new(t1.r + t2.r + t3.r + t4.r, t1.i + t2.i + t3.i + t4.i));
            let mut step = |u1: usize, u2: usize, x1: f64, x2: f64, x3: f64, y1: f64, y2: f64, y3: f64| {
                let ca = Cx::new(t1.r + x1 * t2.r + x2 * t3.r + x3 * t4.r, t1.i + x1 * t2.i + x2 * t3.i + x3 * t4.i);
                let cb = Cx::new(-(y1 * t7.i + y2 * t6.i + y3 * t5.i), y1 * t7.r + y2 * t6.r + y3 * t5.r);
                let (da, db) = pm(ca, cb);
                if i == 0 {
                    set!(ch, chi(0, k, u1), da);
                    set!(ch, chi(0, k, u2), db);
                } else {
                    set!(ch, chi(i, k, u1), smul::<FWD>(da, idx!(wa, wai(u1 - 1, i))));
                    set!(ch, chi(i, k, u2), smul::<FWD>(db, idx!(wa, wai(u2 - 1, i))));
                }
            };
            step(1, 6, tw1r, tw2r, tw3r, tw1i, tw2i, tw3i);
            step(2, 5, tw2r, tw3r, tw1r, tw2i, -tw3i, -tw1i);
            step(3, 4, tw3r, tw1r, tw2r, tw3i, -tw1i, tw2i);
        }
    }
}

fn pass8<const FWD: bool>(ido: usize, l1: usize, cc: &[Cx], ch: &mut [Cx], wa: &[Cx]) {
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 8 * c);
    let wai = |x: usize, i: usize| i - 1 + x * (ido - 1);
    for k in 0..l1 {
        {
            let (mut a1, mut a5) = pm(idx!(cc, cci(0, 1, k)), idx!(cc, cci(0, 5, k)));
            let (mut a3, mut a7) = pm(idx!(cc, cci(0, 3, k)), idx!(cc, cci(0, 7, k)));
            let t = a1;
            a1 = a1.add(a3);
            a3 = t.sub(a3);
            a3 = rotx90::<FWD>(a3);
            a7 = rotx90::<FWD>(a7);
            let t = a5;
            a5 = a5.add(a7);
            a7 = t.sub(a7);
            a5 = rotx45::<FWD>(a5);
            a7 = rotx135::<FWD>(a7);
            let (a0, a4) = pm(idx!(cc, cci(0, 0, k)), idx!(cc, cci(0, 4, k)));
            let (a2, a6) = pm(idx!(cc, cci(0, 2, k)), idx!(cc, cci(0, 6, k)));
            let (x, y) = pm(a0.add(a2), a1);
            set!(ch, chi(0, k, 0), x);
            set!(ch, chi(0, k, 4), y);
            let (x, y) = pm(a0.sub(a2), a3);
            set!(ch, chi(0, k, 2), x);
            set!(ch, chi(0, k, 6), y);
            let a6 = rotx90::<FWD>(a6);
            let (x, y) = pm(a4.add(a6), a5);
            set!(ch, chi(0, k, 1), x);
            set!(ch, chi(0, k, 5), y);
            let (x, y) = pm(a4.sub(a6), a7);
            set!(ch, chi(0, k, 3), x);
            set!(ch, chi(0, k, 7), y);
        }
        for i in 1..ido {
            let (mut a1, mut a5) = pm(idx!(cc, cci(i, 1, k)), idx!(cc, cci(i, 5, k)));
            let (mut a3, mut a7) = pm(idx!(cc, cci(i, 3, k)), idx!(cc, cci(i, 7, k)));
            a7 = rotx90::<FWD>(a7);
            let t = a1;
            a1 = a1.add(a3);
            a3 = t.sub(a3);
            a3 = rotx90::<FWD>(a3);
            let t = a5;
            a5 = a5.add(a7);
            a7 = t.sub(a7);
            a5 = rotx45::<FWD>(a5);
            a7 = rotx135::<FWD>(a7);
            let (mut a0, mut a4) = pm(idx!(cc, cci(i, 0, k)), idx!(cc, cci(i, 4, k)));
            let (mut a2, mut a6) = pm(idx!(cc, cci(i, 2, k)), idx!(cc, cci(i, 6, k)));
            let t = a0;
            a0 = a0.add(a2);
            a2 = t.sub(a2);
            set!(ch, chi(i, k, 0), a0.add(a1));
            set!(ch, chi(i, k, 4), smul::<FWD>(a0.sub(a1), idx!(wa, wai(3, i))));
            set!(ch, chi(i, k, 2), smul::<FWD>(a2.add(a3), idx!(wa, wai(1, i))));
            set!(ch, chi(i, k, 6), smul::<FWD>(a2.sub(a3), idx!(wa, wai(5, i))));
            a6 = rotx90::<FWD>(a6);
            let t = a4;
            a4 = a4.add(a6);
            a6 = t.sub(a6);
            set!(ch, chi(i, k, 1), smul::<FWD>(a4.add(a5), idx!(wa, wai(0, i))));
            set!(ch, chi(i, k, 5), smul::<FWD>(a4.sub(a5), idx!(wa, wai(4, i))));
            set!(ch, chi(i, k, 3), smul::<FWD>(a6.add(a7), idx!(wa, wai(2, i))));
            set!(ch, chi(i, k, 7), smul::<FWD>(a6.sub(a7), idx!(wa, wai(6, i))));
        }
    }
}

fn pass11<const FWD: bool>(ido: usize, l1: usize, cc: &[Cx], ch: &mut [Cx], wa: &[Cx]) {
    let tw1r = 0.8412535328311811688618116489193677;
    let tw1i = sgn::<FWD>(0.5406408174555975821076359543186917);
    let tw2r = 0.4154150130018864255292741492296232;
    let tw2i = sgn::<FWD>(0.9096319953545183714117153830790285);
    let tw3r = -0.1423148382732851404437926686163697;
    let tw3i = sgn::<FWD>(0.9898214418809327323760920377767188);
    let tw4r = -0.6548607339452850640569250724662936;
    let tw4i = sgn::<FWD>(0.7557495743542582837740358439723444);
    let tw5r = -0.9594929736144973898903680570663277;
    let tw5i = sgn::<FWD>(0.2817325568414296977114179153466169);
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + 11 * c);
    let wai = |x: usize, i: usize| i - 1 + x * (ido - 1);
    for k in 0..l1 {
        for i in 0..ido {
            let t1 = idx!(cc, cci(i, 0, k));
            let (t2, t11) = pm(idx!(cc, cci(i, 1, k)), idx!(cc, cci(i, 10, k)));
            let (t3, t10) = pm(idx!(cc, cci(i, 2, k)), idx!(cc, cci(i, 9, k)));
            let (t4, t9) = pm(idx!(cc, cci(i, 3, k)), idx!(cc, cci(i, 8, k)));
            let (t5, t8) = pm(idx!(cc, cci(i, 4, k)), idx!(cc, cci(i, 7, k)));
            let (t6, t7) = pm(idx!(cc, cci(i, 5, k)), idx!(cc, cci(i, 6, k)));
            set!(
                ch,
                chi(i, k, 0),
                Cx::new(t1.r + t2.r + t3.r + t4.r + t5.r + t6.r, t1.i + t2.i + t3.i + t4.i + t5.i + t6.i)
            );
            let mut step = |u1: usize, u2: usize, x: [f64; 5], y: [f64; 5]| {
                let ca = t1.add(t2.scale(x[0])).add(t3.scale(x[1])).add(t4.scale(x[2])).add(t5.scale(x[3])).add(t6.scale(x[4]));
                let cb = Cx::new(
                    -(y[0] * t11.i + y[1] * t10.i + y[2] * t9.i + y[3] * t8.i + y[4] * t7.i),
                    y[0] * t11.r + y[1] * t10.r + y[2] * t9.r + y[3] * t8.r + y[4] * t7.r,
                );
                let (da, db) = pm(ca, cb);
                if i == 0 {
                    set!(ch, chi(0, k, u1), da);
                    set!(ch, chi(0, k, u2), db);
                } else {
                    set!(ch, chi(i, k, u1), smul::<FWD>(da, idx!(wa, wai(u1 - 1, i))));
                    set!(ch, chi(i, k, u2), smul::<FWD>(db, idx!(wa, wai(u2 - 1, i))));
                }
            };
            step(1, 10, [tw1r, tw2r, tw3r, tw4r, tw5r], [tw1i, tw2i, tw3i, tw4i, tw5i]);
            step(2, 9, [tw2r, tw4r, tw5r, tw3r, tw1r], [tw2i, tw4i, -tw5i, -tw3i, -tw1i]);
            step(3, 8, [tw3r, tw5r, tw2r, tw1r, tw4r], [tw3i, -tw5i, -tw2i, tw1i, tw4i]);
            step(4, 7, [tw4r, tw3r, tw1r, tw5r, tw2r], [tw4i, -tw3i, tw1i, tw5i, -tw2i]);
            step(5, 6, [tw5r, tw1r, tw4r, tw2r, tw3r], [tw5i, -tw1i, tw4i, -tw2i, tw3i]);
        }
    }
}

/// generic prime factor (`cfftp::passg`); result ends up in `cc`.
fn passg<const FWD: bool>(ido: usize, ip: usize, l1: usize, cc: &mut [Cx], ch: &mut [Cx], wa: &[Cx], csarr: &[Cx]) {
    let cdim = ip;
    let ipph = (ip + 1) / 2;
    let idl1 = ido * l1;
    let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
    let cci = |a: usize, b: usize, c: usize| a + ido * (b + cdim * c);
    let cxi = chi;
    let x2i = |a: usize, b: usize| a + idl1 * b;

    let mut wal = vec![Cx::default(); ip];
    wal[0] = Cx::new(1.0, 0.0);
    for i in 1..ip {
        wal[i] = Cx::new(csarr[i].r, if FWD { -csarr[i].i } else { csarr[i].i });
    }
    for k in 0..l1 {
        for i in 0..ido {
            ch[chi(i, k, 0)] = cc[cci(i, 0, k)];
        }
    }
    let (mut j, mut jc) = (1, ip - 1);
    while j < ipph {
        for k in 0..l1 {
            for i in 0..ido {
                let (a, b) = pm(cc[cci(i, j, k)], cc[cci(i, jc, k)]);
                ch[chi(i, k, j)] = a;
                ch[chi(i, k, jc)] = b;
            }
        }
        j += 1;
        jc -= 1;
    }
    for k in 0..l1 {
        for i in 0..ido {
            let mut tmp = ch[chi(i, k, 0)];
            for j in 1..ipph {
                tmp = tmp.add(ch[chi(i, k, j)]);
            }
            cc[cxi(i, k, 0)] = tmp;
        }
    }
    let (mut l, mut lc) = (1, ip - 1);
    while l < ipph {
        let (wl, w2l) = (wal[l], wal[2 * l]);
        for ik in 0..idl1 {
            let (h0, h1, h2) = (ch[x2i(ik, 0)], ch[x2i(ik, 1)], ch[x2i(ik, 2)]);
            let (hm1, hm2) = (ch[x2i(ik, ip - 1)], ch[x2i(ik, ip - 2)]);
            cc[x2i(ik, l)] = Cx::new(h0.r + wl.r * h1.r + w2l.r * h2.r, h0.i + wl.r * h1.i + w2l.r * h2.i);
            cc[x2i(ik, lc)] = Cx::new(-wl.i * hm1.i - w2l.i * hm2.i, wl.i * hm1.r + w2l.i * hm2.r);
        }
        let mut iwal = 2 * l;
        let (mut j, mut jc) = (3, ip - 3);
        while j + 1 < ipph {
            iwal += l;
            if iwal > ip {
                iwal -= ip;
            }
            let xwal = wal[iwal];
            iwal += l;
            if iwal > ip {
                iwal -= ip;
            }
            let xwal2 = wal[iwal];
            for ik in 0..idl1 {
                let (hj, hj1) = (ch[x2i(ik, j)], ch[x2i(ik, j + 1)]);
                let (hjc, hjc1) = (ch[x2i(ik, jc)], ch[x2i(ik, jc - 1)]);
                let a = &mut cc[x2i(ik, l)];
                a.r += hj.r * xwal.r + hj1.r * xwal2.r;
                a.i += hj.i * xwal.r + hj1.i * xwal2.r;
                let b = &mut cc[x2i(ik, lc)];
                b.r -= hjc.i * xwal.i + hjc1.i * xwal2.i;
                b.i += hjc.r * xwal.i + hjc1.r * xwal2.i;
            }
            j += 2;
            jc -= 2;
        }
        while j < ipph {
            iwal += l;
            if iwal > ip {
                iwal -= ip;
            }
            let xwal = wal[iwal];
            for ik in 0..idl1 {
                let hj = ch[x2i(ik, j)];
                let hjc = ch[x2i(ik, jc)];
                let a = &mut cc[x2i(ik, l)];
                a.r += hj.r * xwal.r;
                a.i += hj.i * xwal.r;
                let b = &mut cc[x2i(ik, lc)];
                b.r -= hjc.i * xwal.i;
                b.i += hjc.r * xwal.i;
            }
            j += 1;
            jc -= 1;
        }
        l += 1;
        lc -= 1;
    }
    // shuffling and twiddling
    let (mut j, mut jc) = (1, ip - 1);
    while j < ipph {
        if ido == 1 {
            for ik in 0..idl1 {
                let (a, b) = pm(cc[x2i(ik, j)], cc[x2i(ik, jc)]);
                cc[x2i(ik, j)] = a;
                cc[x2i(ik, jc)] = b;
            }
        } else {
            for k in 0..l1 {
                let (a, b) = pm(cc[cxi(0, k, j)], cc[cxi(0, k, jc)]);
                cc[cxi(0, k, j)] = a;
                cc[cxi(0, k, jc)] = b;
                for i in 1..ido {
                    let (x1, x2) = pm(cc[cxi(i, k, j)], cc[cxi(i, k, jc)]);
                    cc[cxi(i, k, j)] = smul::<FWD>(x1, wa[(j - 1) * (ido - 1) + i - 1]);
                    cc[cxi(i, k, jc)] = smul::<FWD>(x2, wa[(jc - 1) * (ido - 1) + i - 1]);
                }
            }
        }
        j += 1;
        jc -= 1;
    }
}

/// `fftblue<double>`
pub(super) struct BluePlan {
    n: usize,
    n2: usize,
    plan: CfftPlan,
    bk: Vec<Cx>,
    bkf: Vec<Cx>,
}

impl BluePlan {
    pub(super) fn new(n: usize) -> BluePlan {
        let n2 = good_size_cmplx(n * 2 - 1);
        let plan = CfftPlan::new(n2);
        let tmp = SinCos::new(2 * n);
        let mut bk = vec![Cx::default(); n];
        bk[0] = Cx::new(1.0, 0.0);
        let mut coeff = 0usize;
        for m in 1..n {
            coeff += 2 * m - 1;
            if coeff >= 2 * n {
                coeff -= 2 * n;
            }
            let t = tmp.get(coeff);
            bk[m] = Cx::new(t.0, t.1);
        }
        let mut tbkf = vec![Cx::default(); n2];
        let xn2 = 1.0 / n2 as f64;
        tbkf[0] = bk[0].scale(xn2);
        for m in 1..n {
            let v = bk[m].scale(xn2);
            tbkf[m] = v;
            tbkf[n2 - m] = v;
        }
        for v in tbkf[n..=(n2 - n)].iter_mut() {
            *v = Cx::new(0.0, 0.0);
        }
        plan.exec(&mut tbkf, 1.0, true);
        let bkf = tbkf[..n2 / 2 + 1].to_vec();
        BluePlan { n, n2, plan, bk, bkf }
    }

    fn fft<const FWD: bool>(&self, c: &mut [Cx], fct: f64) {
        let (n, n2) = (self.n, self.n2);
        let mut akf = vec![Cx::default(); n2];
        for m in 0..n {
            akf[m] = smul::<FWD>(c[m], self.bk[m]);
        }
        let zero = akf[0].scale(0.0);
        for v in akf[n..].iter_mut() {
            *v = zero;
        }
        self.plan.exec(&mut akf, 1.0, true);
        akf[0] = smul_neg::<FWD>(akf[0], self.bkf[0]);
        for m in 1..(n2 + 1) / 2 {
            akf[m] = smul_neg::<FWD>(akf[m], self.bkf[m]);
            akf[n2 - m] = smul_neg::<FWD>(akf[n2 - m], self.bkf[m]);
        }
        if n2 & 1 == 0 {
            akf[n2 / 2] = smul_neg::<FWD>(akf[n2 / 2], self.bkf[n2 / 2]);
        }
        self.plan.exec(&mut akf, 1.0, false);
        for m in 0..n {
            c[m] = smul::<FWD>(akf[m], self.bk[m]).scale(fct);
        }
    }

    /// `fftblue::exec` (complex in/out)
    pub(super) fn exec(&self, c: &mut [Cx], fct: f64, fwd: bool) {
        if fwd {
            self.fft::<true>(c, fct)
        } else {
            self.fft::<false>(c, fct)
        }
    }

    /// `fftblue::exec_r` (halfcomplex in/out like `rfftp::exec`)
    pub(super) fn exec_r(&self, c: &mut [f64], fct: f64, fwd: bool) {
        let n = self.n;
        let mut tmp = vec![Cx::default(); n];
        if fwd {
            let zero = 0.0 * c[0];
            for m in 0..n {
                tmp[m] = Cx::new(c[m], zero);
            }
            self.fft::<true>(&mut tmp, fct);
            c[0] = tmp[0].r;
            for k in 1..n {
                let t = tmp[(k + 1) / 2];
                c[k] = if k % 2 == 1 { t.r } else { t.i };
            }
        } else {
            tmp[0] = Cx::new(c[0], c[0] * 0.0);
            for k in 1..n {
                let t = &mut tmp[(k + 1) / 2];
                if k % 2 == 1 {
                    t.r = c[k];
                } else {
                    t.i = c[k];
                }
            }
            if n & 1 == 0 {
                tmp[n / 2].i = 0.0 * c[0];
            }
            let mut m = 1;
            while 2 * m < n {
                tmp[n - m] = Cx::new(tmp[m].r, -tmp[m].i);
                m += 1;
            }
            self.fft::<false>(&mut tmp, fct);
            for m in 0..n {
                c[m] = tmp[m].r;
            }
        }
    }
}

/// `special_mul<!fwd>` (const-generic negation helper)
#[inline(always)]
fn smul_neg<const FWD: bool>(v: Cx, w: Cx) -> Cx {
    if FWD {
        smul::<false>(v, w)
    } else {
        smul::<true>(v, w)
    }
}

