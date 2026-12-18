//! `np.random.RandomState(seed).normal(...)`: legacy Box-Muller polar method (`legacy_gauss`)
//! on top of the bit-exact MT19937 port in `crate::clean::rng`.

use crate::clean::rng::RandomState;

pub struct GaussRng {
    rs: RandomState,
    has_gauss: bool,
    gauss: f64,
}

impl GaussRng {
    pub fn new(seed: u32) -> Self {
        GaussRng { rs: RandomState::new(seed), has_gauss: false, gauss: 0.0 }
    }

    /// `legacy_gauss` (numpy/random/src/legacy/legacy-distributions.c).
    pub fn gauss(&mut self) -> f64 {
        if self.has_gauss {
            self.has_gauss = false;
            let t = self.gauss;
            self.gauss = 0.0;
            return t;
        }
        loop {
            let x1 = 2.0 * self.rs.next_double() - 1.0;
            let x2 = 2.0 * self.rs.next_double() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * r2.ln() / r2).sqrt();
                self.gauss = f * x1;
                self.has_gauss = true;
                return f * x2;
            }
        }
    }

    /// `normal(loc=0, scale=1)` = loc + scale * gauss.
    pub fn normal(&mut self) -> f64 {
        0.0 + 1.0 * self.gauss()
    }
}
