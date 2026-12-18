//! Real FFT helpers with numpy/scipy `rfft(x, n)` / `irfft(X, n)` semantics, plan caching per thread.

use rustfft::num_complex::Complex64;


/// `scipy.fft.rfft(x, n)`: zero-pad / truncate x to n, return n//2+1 bins.
/// Bit-exact port of scipy's pocketfft (all lengths, incl. generic radix and Bluestein).
pub fn rfft(x: &[f64], n: usize) -> Vec<Complex64> {
    crate::yasa::pocketfft::rfft(x, n)
}

/// `scipy.fft.irfft(X, n)`: crop / zero-pad spectrum to n//2+1, ignore imag of DC & Nyquist.
pub fn irfft(xf: &[Complex64], n: usize) -> Vec<f64> {
    crate::yasa::pocketfft::irfft(xf, n)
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
