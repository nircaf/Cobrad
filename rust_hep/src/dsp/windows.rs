//! scipy.signal.get_window equivalents.
use super::numeric::linspace;

fn general_cosine(m: usize, a: &[f64]) -> Vec<f64> {
    let fac = linspace(-std::f64::consts::PI, std::f64::consts::PI, m);
    let mut w = vec![0.0; m];
    for (k, &ak) in a.iter().enumerate() {
        for i in 0..m {
            w[i] += ak * (k as f64 * fac[i]).cos();
        }
    }
    w
}

/// `scipy.signal.get_window(name, m, fftbins)`; supports hamming, hann, boxcar, triang.
pub fn get_window(name: &str, m: usize, fftbins: bool) -> Vec<f64> {
    if m == 1 {
        return vec![1.0];
    }
    let sym = !fftbins;
    let mm = if sym { m } else { m + 1 };
    let mut w = match name {
        "hamming" => general_cosine(mm, &[0.54, 1.0 - 0.54]),
        "hann" | "hanning" => general_cosine(mm, &[0.5, 0.5]),
        "boxcar" => vec![1.0; mm],
        "triang" => triang(mm),
        _ => panic!("unsupported window {name}"),
    };
    if !sym {
        w.truncate(m);
    }
    w
}

/// scipy.signal.windows.triang(M, sym=True)
pub fn triang(m: usize) -> Vec<f64> {
    let half = (m + 1) / 2;
    let n: Vec<f64> = (1..=half).map(|v| v as f64).collect();
    let w1: Vec<f64> = if m % 2 == 0 {
        n.iter().map(|&v| (2.0 * v - 1.0) / m as f64).collect()
    } else {
        n.iter().map(|&v| 2.0 * v / (m as f64 + 1.0)).collect()
    };
    let mut w = w1.clone();
    if m % 2 == 0 {
        w.extend(w1.iter().rev());
    } else {
        w.extend(w1.iter().rev().skip(1));
    }
    w
}
