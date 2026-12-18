//! Validate the Rust YASA staging + segment selection against Python dumps.
//!
//! Usage: yasa_check EDF DUMP_DIR STAGE
//!   DUMP_DIR from validation/yasa_reference_dump.py (or run_python_reference.py: features64,
//!   mutated preds and selection.json are then simply skipped).
//! Runs the devcheck preprocessing (read EDF, notch, 0.5 Hz-Nyquist filter, resample 256, rename),
//! then `yasa::stage_and_select`, and compares every intermediate.

use anyhow::{bail, Context, Result};
use cobrad_hep::yasa::{self, Stage};
use cobrad_hep::*;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

/// Read a numpy unicode string array ('<Un').
fn read_str_npy(path: &Path) -> Result<Vec<String>> {
    let mut buf = Vec::new();
    std::fs::File::open(path).with_context(|| format!("open {path:?}"))?.read_to_end(&mut buf)?;
    let (hlen, off) = if buf[6] == 1 {
        (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize, 12)
    };
    let h = std::str::from_utf8(&buf[off..off + hlen])?;
    let descr = h.split("'descr':").nth(1).unwrap().split('\'').nth(1).unwrap();
    let n: usize = match descr.strip_prefix("<U") {
        Some(v) => v.parse()?,
        None => bail!("not a unicode array: {descr}"),
    };
    let body = &buf[off + hlen..];
    Ok(body
        .chunks_exact(4 * n)
        .map(|c| {
            c.chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .take_while(|&u| u != 0)
                .filter_map(char::from_u32)
                .collect()
        })
        .collect())
}

/// Read a 2-D f64 npy (C or Fortran order) into rows.
fn read_2d_any(path: &Path) -> Result<Vec<Vec<f64>>> {
    let mut buf = Vec::new();
    std::fs::File::open(path).with_context(|| format!("open {path:?}"))?.read_to_end(&mut buf)?;
    let (hlen, off) = if buf[6] == 1 {
        (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize, 12)
    };
    let h = std::str::from_utf8(&buf[off..off + hlen])?;
    if !h.contains("'descr': '<f8'") {
        return npy::read_2d(path);
    }
    let fortran = h.contains("'fortran_order': True");
    let sh = h.split("'shape':").nth(1).unwrap();
    let sh = &sh[sh.find('(').unwrap() + 1..sh.find(')').unwrap()];
    let shape: Vec<usize> = sh.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let d: Vec<f64> = buf[off + hlen..].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    if shape.len() == 1 {
        return Ok(vec![d]);
    }
    let (n, m) = (shape[0], shape[1]);
    Ok((0..n).map(|i| (0..m).map(|j| if fortran { d[j * n + i] } else { d[i * m + j] }).collect()).collect())
}

fn rel(a: f64, b: f64) -> f64 {
    let d = (a - b).abs();
    if d == 0.0 || (a.is_nan() && b.is_nan()) {
        0.0
    } else {
        d / a.abs().max(b.abs())
    }
}

struct Diff {
    max_abs: f64,
    max_rel: f64,
    n_neq: usize,
}

fn diff(a: &[f64], b: &[f64]) -> Diff {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let mut d = Diff { max_abs: 0.0, max_rel: 0.0, n_neq: 0 };
    for (&x, &y) in a.iter().zip(b) {
        if x.is_nan() && y.is_nan() {
            continue;
        }
        if x != y {
            d.n_neq += 1;
        }
        let ad = (x - y).abs();
        d.max_abs = d.max_abs.max(if ad.is_nan() { f64::INFINITY } else { ad });
        d.max_rel = d.max_rel.max(rel(x, y));
    }
    d
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "--probe-fir" {
        // dump FIR designs for a bitwise comparison with MNE (debug aid)
        let out = Path::new(&args[2]);
        use cobrad_hep::dsp::mne_filter::{create_filter, create_notch};
        let h = create_filter(100.0, Some(0.4), Some(30.0), 720000)?;
        npy::write_f64(&out.join("h_100_0.4_30.npy"), &h, &[h.len()])?;
        let h = create_filter(256.0, Some(0.1), Some(40.0), 1843200)?;
        npy::write_f64(&out.join("h_256_0.1_40.npy"), &h, &[h.len()])?;
        let h = create_filter(512.0, Some(0.5), Some(255.9), 3686400)?;
        npy::write_f64(&out.join("h_512_0.5_255.9.npy"), &h, &[h.len()])?;
        let h = create_filter(500.0, Some(0.5), Some(249.9), 3600000)?;
        npy::write_f64(&out.join("h_500_0.5_249.9.npy"), &h, &[h.len()])?;
        let f = raw::arange(50.0, 256.0, 50.0);
        let h = create_notch(512.0, &f, 3686400)?;
        npy::write_f64(&out.join("h_notch512.npy"), &h, &[h.len()])?;
        return Ok(());
    }
    if args.len() == 4 && args[1] == "--probe-cfft" {
        // complex fft / ifft of IN_re.npy + IN_im.npy -> OUT_{fre,fim,ire,iim}.npy (debug aid)
        let re = npy::read_f64(Path::new(&format!("{}_re.npy", args[2])))?.0;
        let im = npy::read_f64(Path::new(&format!("{}_im.npy", args[2])))?.0;
        let n = re.len();
        let x: Vec<rustfft::num_complex::Complex64> =
            re.iter().zip(&im).map(|(&a, &b)| rustfft::num_complex::Complex64::new(a, b)).collect();
        let f = yasa::pocketfft::cfft(&x, true, 1.0);
        let i = yasa::pocketfft::cfft(&x, false, yasa::pocketfft::inverse_norm_factor(n));
        for (tag, v) in [("fre", f.iter().map(|c| c.re).collect::<Vec<_>>()), ("fim", f.iter().map(|c| c.im).collect()),
                         ("ire", i.iter().map(|c| c.re).collect()), ("iim", i.iter().map(|c| c.im).collect())] {
            npy::write_f64(Path::new(&format!("{}_{tag}.npy", args[3])), &v, &[n])?;
        }
        return Ok(());
    }
    if args.len() == 3 && args[1] == "--bench-fft" {
        // time rfft+irfft of length N: pocketfft port (scipy-exact) vs realfft/rustfft
        let n: usize = args[2].parse()?;
        let x: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 1000.0 - 0.5).collect();
        let _ = dsp::fft::irfft(&dsp::fft::rfft(&x, n), n); // plan
        let t = Instant::now();
        for _ in 0..3 {
            let _ = dsp::fft::irfft(&dsp::fft::rfft(&x, n), n);
        }
        let tp = t.elapsed() / 3;
        let mut planner = realfft::RealFftPlanner::<f64>::new();
        let (f, b) = (planner.plan_fft_forward(n), planner.plan_fft_inverse(n));
        let t = Instant::now();
        for _ in 0..3 {
            let mut inp = x.clone();
            let mut sp = f.make_output_vec();
            f.process(&mut inp, &mut sp)?;
            let mut out = b.make_output_vec();
            let _ = b.process(&mut sp, &mut out);
        }
        let tr = t.elapsed() / 3;
        println!("n={n}: pocketfft port {tp:?}  realfft {tr:?}");
        return Ok(());
    }
    if args.len() == 4 && args[1] == "--probe-fft" {
        // rfft / irfft of IN.npy for its own length -> OUT_{re,im,inv}.npy (debug aid)
        let x = npy::read_f64(Path::new(&args[2]))?.0;
        let n = x.len();
        let xf = dsp::fft::rfft(&x, n);
        let re: Vec<f64> = xf.iter().map(|c| c.re).collect();
        let im: Vec<f64> = xf.iter().map(|c| c.im).collect();
        let inv = dsp::fft::irfft(&xf, n);
        npy::write_f64(Path::new(&format!("{}_re.npy", args[3])), &re, &[re.len()])?;
        npy::write_f64(Path::new(&format!("{}_im.npy", args[3])), &im, &[im.len()])?;
        npy::write_f64(Path::new(&format!("{}_inv.npy", args[3])), &inv, &[n])?;
        return Ok(());
    }
    if args.len() == 4 && args[1] == "--probe-prep" {
        // dump each preprocessing step (debug aid)
        let out = Path::new(&args[3]);
        let mut raw = edf::read_edf(Path::new(&args[2]))?;
        npy::write_2d(&out.join("p_read.npy"), &raw.data)?;
        let lf = channels::detect_line_frequency(&raw);
        let freqs = raw::arange(lf, raw.sfreq / 2.0, lf);
        raw.notch_filter(&freqs, None)?;
        npy::write_2d(&out.join("p_notch.npy"), &raw.data)?;
        let h = raw.sfreq / 2.0 - 0.1;
        raw.filter(Some(0.5), Some(h), None)?;
        npy::write_2d(&out.join("p_filter.npy"), &raw.data)?;
        raw.resample(256.0);
        npy::write_2d(&out.join("p_resample.npy"), &raw.data)?;
        // FFT lengths planned on this (main) thread; worker threads plan their own copies
        println!("fft plans (main thread): {:?}", yasa::pocketfft::planned_lengths());
        return Ok(());
    }
    if args.len() < 4 {
        bail!("usage: yasa_check EDF DUMP_DIR STAGE");
    }
    let edf_path = Path::new(&args[1]);
    let dump = Path::new(&args[2]);
    let stage = args[3].as_str();

    // ---------------------------------------------------------------- preprocessing (devcheck)
    let t = Instant::now();
    let mut raw = edf::read_edf(edf_path)?;
    let lf = channels::detect_line_frequency(&raw);
    let freqs = raw::arange(lf, raw.sfreq / 2.0, lf);
    raw.notch_filter(&freqs, None)?;
    let h = raw.sfreq / 2.0 - 0.1;
    raw.filter(Some(0.5), Some(h), None)?;
    raw.resample(256.0);
    channels::rename_channels(&mut raw)?;
    println!("preprocessing {:?}  channels {:?}", t.elapsed(), raw.ch_names);
    if dump.join("preprocessed_raw.npy").exists() {
        let py = npy::read_2d(&dump.join("preprocessed_raw.npy"))?;
        let worst = raw
            .data
            .iter()
            .zip(&py)
            .map(|(a, b)| diff(a, b).max_abs / b.iter().fold(0.0f64, |m, v| m.max(v.abs())))
            .fold(0.0, f64::max);
        println!("preprocessed_raw worst max|d|/max|x| {worst:.3e}");
    }

    // ---------------------------------------------------------------- staging + selection
    let t = Instant::now();
    let outcome = yasa::stage_and_select(&raw, stage, 10)?;
    let t_stage = t.elapsed();
    println!("stage_and_select({stage}) took {t_stage:?}");
    println!("eog={:?} emg={:?} candidates={:?}", outcome.eog_name, outcome.emg_name, outcome.candidates);

    let mut all_ok = true;
    let mut raw_bip = raw.clone();
    yasa::resolve_eog_emg(&mut raw_bip);
    for r in &outcome.results {
        let c = &r.electrode;
        println!("\n=== candidate {c}: error={:?} longest_start={:?} longest_len={}", r.error, r.longest_start, r.longest_len);
        // prep_for_yasa output (single-candidate path) vs Python
        let inp = dump.join(format!("yasa_input_{c}.npy"));
        let prep_single = yasa::prep_for_yasa(&raw_bip, c)?;
        if let (true, Some(p)) = (inp.exists(), prep_single.as_ref()) {
            let py = npy::read_2d(&inp)?;
            let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dump.join(format!("yasa_input_{c}.json")))?)?;
            let names: Vec<String> = meta["ch_names"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
            if names != p.ch_names {
                println!("  !! yasa_input channel names differ: py={names:?} rs={:?}", p.ch_names);
                all_ok = false;
            }
            let mut worst = 0.0f64;
            for (i, (a, b)) in p.data.iter().zip(&py).enumerate() {
                let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let d = diff(a, b);
                worst = worst.max(d.max_abs / scale);
                if i == p.idx(c).unwrap() || p.ch_names[i] == "LOC-ROC" {
                    println!("  yasa_input {:8} max|d|/max|x| = {:.3e}", p.ch_names[i], d.max_abs / scale);
                }
            }
            println!("  yasa_input worst (max|d|/max|x|) over {} channels = {worst:.3e}", p.n_channels());
        }
        if Some(c) == outcome.chosen.as_ref() {
            let staged = outcome.raw_staged.as_ref().unwrap();
            let same = prep_single.as_ref().map(|p| p.data == staged.data).unwrap_or(false);
            println!("  raw_staged (shared-resample path) bit-identical to prep_for_yasa(): {same}");
            all_ok &= same;
        }
        let pred = match &r.prediction {
            Some(p) => p,
            None => continue,
        };
        println!("  model {}  n_epochs {}", pred.model, pred.features.n_epochs);
        // features (float32 as LightGBM sees them)
        let fpath = dump.join(format!("yasa_features_{c}.npy"));
        if fpath.exists() {
            let names: Vec<String> = serde_json::from_str(&std::fs::read_to_string(dump.join(format!("yasa_features_{c}.json")))?)?;
            if names != pred.features.names {
                println!("  !! feature names differ");
                all_ok = false;
            }
            let py = read_2d_any(&fpath)?;
            let mut worst = ("", 0.0f64, 0usize);
            let mut n_neq_total = 0;
            for (j, n) in names.iter().enumerate() {
                let col_py: Vec<f64> = py.iter().map(|row| row[j]).collect();
                let d = diff(pred.features.column(n).unwrap(), &col_py);
                n_neq_total += d.n_neq;
                if d.n_neq > 0 {
                    println!("  f32 feature {n:28} n_diff={} max_abs={:.3e} max_rel={:.3e}", d.n_neq, d.max_abs, d.max_rel);
                }
                if d.max_rel > worst.1 {
                    worst = (n, d.max_rel, d.n_neq);
                }
            }
            println!(
                "  f32 features: {} columns, {} differing values in total, worst column {} rel={:.3e}",
                names.len(),
                n_neq_total,
                worst.0,
                worst.1
            );
        }
        let f64path = dump.join(format!("yasa_features64_{c}.npy"));
        if f64path.exists() {
            let names: Vec<String> = serde_json::from_str(&std::fs::read_to_string(dump.join(format!("yasa_features64_{c}.json")))?)?;
            let py = read_2d_any(&f64path)?;
            let mut worst_rel = 0.0f64;
            let mut lines = Vec::new();
            for (j, n) in names.iter().enumerate() {
                let i = pred.features.names.iter().position(|x| x == n).unwrap();
                let col_py: Vec<f64> = py.iter().map(|row| row[j]).collect();
                let d = diff(&pred.features.values64[i], &col_py);
                worst_rel = worst_rel.max(d.max_rel);
                lines.push((d.max_rel, format!("  f64 feature {n:28} n_diff={:4} max_abs={:.3e} max_rel={:.3e}", d.n_neq, d.max_abs, d.max_rel)));
            }
            let n_bitwise = lines.iter().filter(|l| l.1.contains("n_diff=   0")).count();
            println!("  f64 features: {n_bitwise}/{} columns bit-identical before the float32 cast", lines.len());
            for (_, l) in &lines {
                if !l.contains("_norm") && !l.contains("n_diff=   0") {
                    println!("  (raw){l}");
                }
            }
            lines.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            for (_, l) in lines.iter().take(8) {
                println!("{l}");
            }
            println!("  f64 features: worst rel diff over all columns {worst_rel:.3e}");
        }
        // proba
        let ppath = dump.join(format!("yasa_proba_{c}.npy"));
        if ppath.exists() {
            let py = read_2d_any(&ppath)?;
            let a: Vec<f64> = pred.proba.iter().flatten().copied().collect();
            let b: Vec<f64> = py.iter().flatten().copied().collect();
            let d = diff(&a, &b);
            println!("  proba: max_abs={:.3e} max_rel={:.3e}", d.max_abs, d.max_rel);
        }
        // preds
        let cmp_preds = |name: &str, rs: &[Stage]| -> Result<bool> {
            let p = dump.join(format!("{name}_{c}.npy"));
            if !p.exists() {
                return Ok(true);
            }
            let py = read_str_npy(&p)?;
            let n_diff = py.iter().zip(rs).filter(|(a, b)| a.as_str() != b.as_str()).count() + py.len().abs_diff(rs.len());
            println!("  {name}: {} epochs, {} label mismatches", py.len(), n_diff);
            Ok(n_diff == 0)
        };
        all_ok &= cmp_preds("yasa_preds", &pred.preds)?;
        all_ok &= cmp_preds("yasa_preds_mutated", &r.preds_mutated)?;
    }

    println!(
        "\nRust selection: chosen={:?} segment={:?} failure={:?} stage_segments={:?} tried={:?}",
        outcome.chosen, outcome.segment, outcome.failure, outcome.stage_segments, outcome.tried_electrodes
    );
    let sel = dump.join("selection.json");
    if sel.exists() {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&sel)?)?;
        println!("Python selection: {v}");
        let py_chosen = v["selected"].as_str().map(|s| s.to_string());
        let py_seg = v["segment"].as_array().map(|a| (a[0].as_f64().unwrap() as i64, a[1].as_f64().unwrap() as i64));
        let py_fail = v["failure"].as_str().map(|s| s.split(':').next().unwrap().to_string());
        let rs_fail = outcome.failure.as_ref().map(|f| f.as_str().to_string());
        let mut ok = py_chosen == outcome.chosen && py_seg == outcome.segment && py_fail == rs_fail;
        if let Some(m) = v["candidates"].as_object() {
            for r in &outcome.results {
                if let Some(n) = m.get(&r.electrode) {
                    ok &= n.as_u64() == Some(r.longest_len as u64);
                }
            }
        }
        println!("selection identical: {ok}");
        all_ok &= ok;
    }
    println!("\nALL DISCRETE CHECKS OK: {all_ok}");
    Ok(())
}
