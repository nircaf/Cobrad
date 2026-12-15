use cobrad_hep::dsp::{fft, mne_filter};
use std::time::Instant;
fn main() {
    let n = 4_608_000usize;
    let x: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 1000.0).collect();
    let h: Vec<f64> = (0..3381).map(|i| (i as f64 * 0.01).sin() / 3381.0).collect();
    let plan = mne_filter::FirPlan::new(&h, n);
    let t = Instant::now(); let y = mne_filter::overlap_filter_1d(&x, &plan); std::hint::black_box(y);
    println!("overlap_filter_1d one channel: {:?}", t.elapsed());
    let t = Instant::now(); let hn = mne_filter::create_notch(512.0, &cobrad_hep::raw::arange(50.0, 256.0, 50.0), n).unwrap(); println!("create_notch: {:?} len {}", t.elapsed(), hn.len());
    let t = Instant::now(); let hf = mne_filter::create_filter(512.0, Some(0.5), Some(255.9), n).unwrap(); println!("create_filter: {:?} len {}", t.elapsed(), hf.len());
    let t = Instant::now(); let _p = mne_filter::FirPlan::new(&hn, n); println!("FirPlan notch: {:?}", t.elapsed());
    let seg = &x[..29388];
    let t = Instant::now(); let mut xf = vec![]; for _ in 0..100 { xf = fft::rfft(seg, 32768); } println!("rfft 32768: {:?}", t.elapsed() / 100);
    let t = Instant::now(); for _ in 0..100 { let y = fft::irfft(&xf, 32768); std::hint::black_box(y);} println!("irfft 32768: {:?}", t.elapsed() / 100);
    let t = Instant::now(); for _ in 0..100 { cobrad_hep::yasa::npcomplex::mul_assign(&mut xf, &plan.h_fft); } println!("mul: {:?}", t.elapsed() / 100);
}
#[allow(dead_code)]
fn unused() {}
