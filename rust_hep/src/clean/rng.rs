//! Bit-exact port of numpy's legacy `np.random.RandomState` (MT19937) for the calls the
//! cleaning pipeline makes: `RandomState(int)`, `rand(n)`, `permutation`, `shuffle`,
//! `choice(..., replace=False)`.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908b0df;
const UPPER: u32 = 0x80000000;
const LOWER: u32 = 0x7fffffff;

#[derive(Clone)]
pub struct RandomState {
    key: [u32; N],
    pos: usize,
}

impl RandomState {
    /// `np.random.RandomState(seed)` with an integer seed (legacy `mt19937_seed`).
    pub fn new(seed: u32) -> Self {
        let mut key = [0u32; N];
        let mut s = seed;
        key[0] = s;
        for i in 1..N {
            s = 1812433253u32.wrapping_mul(s ^ (s >> 30)).wrapping_add(i as u32);
            key[i] = s;
        }
        RandomState { key, pos: N }
    }

    fn gen(&mut self) {
        let k = &mut self.key;
        let mut i = 0;
        while i < N - M {
            let y = (k[i] & UPPER) | (k[i + 1] & LOWER);
            k[i] = k[i + M] ^ (y >> 1) ^ ((!(y & 1)).wrapping_add(1) & MATRIX_A);
            i += 1;
        }
        while i < N - 1 {
            let y = (k[i] & UPPER) | (k[i + 1] & LOWER);
            k[i] = k[i + M - N] ^ (y >> 1) ^ ((!(y & 1)).wrapping_add(1) & MATRIX_A);
            i += 1;
        }
        let y = (k[N - 1] & UPPER) | (k[0] & LOWER);
        k[N - 1] = k[M - 1] ^ (y >> 1) ^ ((!(y & 1)).wrapping_add(1) & MATRIX_A);
        self.pos = 0;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.pos == N {
            self.gen();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        y
    }

    pub fn next_u64(&mut self) -> u64 {
        let hi = self.next_u32() as u64;
        let lo = self.next_u32() as u64;
        (hi << 32) | lo
    }

    /// `random_sample()` / one element of `rand(n)`.
    pub fn next_double(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) / 9007199254740992.0
    }

    pub fn rand(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.next_double()).collect()
    }

    /// legacy `random_interval(max)`
    pub fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        if max <= 0xffff_ffff {
            loop {
                let v = (self.next_u32() as u64) & mask;
                if v <= max {
                    return v;
                }
            }
        } else {
            loop {
                let v = self.next_u64() & mask;
                if v <= max {
                    return v;
                }
            }
        }
    }

    /// `RandomState.shuffle(x)` for a 1-D array.
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        let n = x.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.interval(i as u64) as usize;
            x.swap(i, j);
        }
    }

    /// `RandomState.permutation(n)`
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        self.shuffle(&mut v);
        v
    }

    /// `RandomState.permutation(list)`
    pub fn permute_vec<T: Clone>(&mut self, x: &[T]) -> Vec<T> {
        let mut v = x.to_vec();
        self.shuffle(&mut v);
        v
    }

    /// `RandomState.choice(a, size, replace=False)` (p=None): `permutation(len(a))[:size]`.
    pub fn choice_no_replace<T: Clone>(&mut self, a: &[T], size: usize) -> Vec<T> {
        let p = self.permutation(a.len());
        p[..size].iter().map(|&i| a[i].clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mt_reference() {
        // np.random.RandomState(42).rand(3)
        let mut r = RandomState::new(42);
        let v = r.rand(3);
        assert_eq!(v[0], 0.3745401188473625);
        assert_eq!(v[1], 0.9507143064099162);
        assert_eq!(v[2], 0.7319939418114051);
        // np.random.RandomState(0).permutation(10)
        let mut r = RandomState::new(0);
        assert_eq!(r.permutation(10), vec![2, 8, 4, 9, 1, 6, 7, 3, 0, 5]);
    }
}
