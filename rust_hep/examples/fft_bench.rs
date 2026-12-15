use std::time::Instant;
fn main() {
    for &n in &[4096usize, 8192, 16384, 8388608] {
        let x: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 1000.0).collect();
        let reps = (50_000_000 / n).max(2);
        let t = Instant::now();
        for _ in 0..reps { let y = cobrad_hep::yasa::pocketfft::rfft(&x, n).unwrap(); std::hint::black_box(y); }
        let tp = t.elapsed().as_secs_f64() / reps as f64;
        let mut pl = realfft::RealFftPlanner::<f64>::new(); let r = pl.plan_fft_forward(n);
        let t = Instant::now();
        for _ in 0..reps { let mut xi = x.clone(); let mut o = r.make_output_vec(); r.process(&mut xi, &mut o).unwrap(); std::hint::black_box(o); }
        let tr = t.elapsed().as_secs_f64() / reps as f64;
        println!("n={n} pocketfft {:.3}ms realfft {:.3}ms ratio {:.2}", tp*1e3, tr*1e3, tp/tr);
    }
}
