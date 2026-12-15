#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use cobrad_hep::*;
use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let edf = Path::new(&args[1]);
    let dump = Path::new(&args[2]);
    let t = Instant::now();
    let mut raw = edf::read_edf(edf)?;
    println!("read {:?} {}x{} sf={} in {:?}", raw.ch_names, raw.n_channels(), raw.n_times(), raw.sfreq, t.elapsed());
    let lf = channels::detect_line_frequency(&raw);
    let freqs = raw::arange(lf, raw.sfreq / 2.0, lf);
    let t = Instant::now();
    raw.notch_filter(&freqs, None)?;
    println!("notch {:?}", t.elapsed());
    let t = Instant::now();
    let h = raw.sfreq / 2.0 - 0.1;
    raw.filter(Some(0.5), Some(h), None)?;
    println!("filter {:?}", t.elapsed());
    let t = Instant::now();
    raw.resample(256.0);
    println!("resample {:?}", t.elapsed());
    channels::rename_channels(&mut raw)?;
    println!("{:?} {:?}", raw.ch_names, raw.ch_types);
    let py = npy::read_2d(&dump.join("preprocessed_raw.npy"))?;
    let mut worst = 0.0f64;
    for (i, (a, b)) in raw.data.iter().zip(py.iter()).enumerate() {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let d = a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        println!("ch{i} {} maxabs={:.3e} maxdiff={:.3e} rel={:.3e}", raw.ch_names[i], scale, d, d / scale);
        worst = worst.max(d / scale);
    }
    println!("WORST rel diff {:.3e}", worst);
    Ok(())
}
