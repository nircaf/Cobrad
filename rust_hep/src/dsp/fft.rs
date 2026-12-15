//! Real FFT helpers with numpy/scipy `rfft(x, n)` / `irfft(X, n)` semantics, plan caching per thread.

use realfft::RealFftPlanner;
use rustfft::num_complex::Complex64;
use std::cell::RefCell;

thread_local! {
    static PLANNER: RefCell<RealFftPlanner<f64>> = RefCell::new(RealFftPlanner::new());
}

/// `scipy.fft.rfft(x, n)`: zero-pad / truncate x to n, return n//2+1 bins.
pub fn rfft(x: &[f64], n: usize) -> Vec<Complex64> {
    // bit-exact pocketfft port when the length is covered (scipy rounding reproduced)
    if let Some(out) = crate::yasa::pocketfft::rfft(x, n) {
        return out;
    }
    let mut input = vec![0.0; n];
    let m = x.len().min(n);
    input[..m].copy_from_slice(&x[..m]);
    PLANNER.with(|p| {
        let r2c = p.borrow_mut().plan_fft_forward(n);
        let mut out = r2c.make_output_vec();
        r2c.process(&mut input, &mut out).expect("rfft");
        out
    })
}

/// `scipy.fft.irfft(X, n)`: crop / zero-pad spectrum to n//2+1, ignore imag of DC & Nyquist.
pub fn irfft(xf: &[Complex64], n: usize) -> Vec<f64> {
    if let Some(out) = crate::yasa::pocketfft::irfft(xf, n) {
        return out;
    }
    let nb = n / 2 + 1;
    let mut spec = vec![Complex64::new(0.0, 0.0); nb];
    let m = xf.len().min(nb);
    spec[..m].copy_from_slice(&xf[..m]);
    spec[0].im = 0.0;
    if n % 2 == 0 {
        spec[nb - 1].im = 0.0;
    }
    PLANNER.with(|p| {
        let c2r = p.borrow_mut().plan_fft_inverse(n);
        let mut out = c2r.make_output_vec();
        let _ = c2r.process(&mut spec, &mut out);
        let s = 1.0 / n as f64;
        for v in out.iter_mut() {
            *v *= s;
        }
        out
    })
}

/// Full complex FFT (numpy.fft.fft) of a real signal.
pub fn fft_real(x: &[f64]) -> Vec<Complex64> {
    use rustfft::FftPlanner;
    let n = x.len();
    let mut buf: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    let mut planner = FftPlanner::<f64>::new();
    planner.plan_fft_forward(n).process(&mut buf);
    buf
}
