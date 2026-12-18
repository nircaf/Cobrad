//! Validate the Rust ICA HEP path (`cobrad_hep::ica`) against `validation/ica_reference.py` dumps.
//!
//! Usage: ica_check <segment.parquet> <ref_dir> [--pid PID]
//!
//! 1. Full worker: `process_patient_ica_detailed` on the segment (Python-cleaned pickle converted
//!    by `pickle_to_segment_parquet.py`) vs the Python worker (`hep.npy`, `rpeaks.npy`, ...).
//! 2. ICA step alone on Python's exact pre-ICA raw (`raw_in.npy`): PCA, picard unmixing (aligned for
//!    sign and permutation), sources, ECG scores / indices, ICLabel features / probabilities /
//!    labels, excluded set, cleaned EEG.
//! 3. picard alone on Python's whitened input (`picard_X.npy`) vs `picard_W.npy`.
//!
//! Prints one JSON object; exits non-zero on a discrete mismatch (excluded set, ECG indices,
//! labels, R-peaks, flipped channels).

use cobrad_hep::ica::{self, picard::picard, rng::GaussRng, IcaFit};
use cobrad_hep::npy;
use cobrad_hep::output::read_segment;
use cobrad_hep::raw::{ChType, Raw};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn rd(dir: &Path, name: &str) -> Option<(Vec<f64>, Vec<usize>)> {
    let p = dir.join(format!("{name}.npy"));
    if p.exists() {
        npy::read_f64(&p).ok()
    } else {
        None
    }
}

fn rows(v: &[f64], shape: &[usize]) -> Vec<Vec<f64>> {
    let c = *shape.last().unwrap_or(&1);
    v.chunks(c.max(1)).map(|r| r.to_vec()).collect()
}

/// max |a - b| / max |b| plus max abs diff.
fn rel(a: &[f64], b: &[f64]) -> Value {
    if a.len() != b.len() {
        return json!({"len_mismatch": [a.len(), b.len()]});
    }
    let mut d = 0.0f64;
    let mut s = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        if x.is_nan() && y.is_nan() {
            continue;
        }
        d = d.max((x - y).abs());
        s = s.max(y.abs());
    }
    json!({"max_abs": d, "max_rel": if s > 0.0 { d / s } else { d }})
}

fn flat(m: &[Vec<f64>]) -> Vec<f64> {
    m.iter().flatten().copied().collect()
}

/// Align rows of `a` to rows of `b` (|cosine| assignment, greedy) and sign; returns
/// (permutation p with a[i] ~ s_i b[p[i]], signs, aligned a).
fn align_rows(a: &[Vec<f64>], b: &[Vec<f64>]) -> (Vec<usize>, Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut used = vec![false; n];
    let mut perm = vec![0; n];
    let mut signs = vec![1.0; n];
    for i in 0..n {
        let mut best = (0usize, -1.0f64, 1.0f64);
        for j in 0..n {
            if used[j] {
                continue;
            }
            let c: f64 = a[i].iter().zip(&b[j]).map(|(x, y)| x * y).sum::<f64>() / (norm(&a[i]) * norm(&b[j]));
            if c.abs() > best.1 {
                best = (j, c.abs(), c.signum());
            }
        }
        used[best.0] = true;
        perm[i] = best.0;
        signs[i] = best.2;
    }
    let mut aligned = vec![vec![]; n];
    for i in 0..n {
        aligned[perm[i]] = a[i].iter().map(|v| v * signs[i]).collect();
    }
    (perm, signs, aligned)
}

fn load_raw_in(dir: &Path) -> anyhow::Result<Raw> {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("raw_in.json"))?)?;
    let names: Vec<String> = meta["ch_names"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let types: Vec<ChType> = meta["types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| match t.as_str().unwrap() {
            "eeg" => ChType::Eeg,
            "ecg" => ChType::Ecg,
            "eog" => ChType::Eog,
            "emg" => ChType::Emg,
            "stim" => ChType::Stim,
            _ => ChType::Misc,
        })
        .collect();
    let data = npy::read_2d(&dir.join("raw_in.npy"))?;
    Ok(Raw { data, ch_names: names, ch_types: types, sfreq: meta["sfreq"].as_f64().unwrap() })
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: ica_check <segment.parquet> <ref_dir> [--pid PID]");
        std::process::exit(2);
    }
    let seg = PathBuf::from(&args[1]);
    let dir = PathBuf::from(&args[2]);
    let refj: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("result.json"))?)?;
    let pid = args
        .iter()
        .position(|a| a == "--pid")
        .map(|i| args[i + 1].clone())
        .unwrap_or_else(|| refj["pid"].as_str().unwrap().to_string());
    let mut ok = true;
    let mut out = serde_json::Map::new();
    out.insert("pid".into(), json!(pid));

    // ---------------- 1. full worker
    let (raw, _) = read_segment(&seg)?;
    let t0 = Instant::now();
    let (res, rep) = ica::process_patient_ica_detailed(raw, &pid)?;
    let t_worker = t0.elapsed().as_secs_f64();
    let mut full = serde_json::Map::new();
    full.insert("t_worker_rust_s".into(), json!(t_worker));
    full.insert("t_worker_python_s".into(), refj["t_worker_s"].clone());
    if let Some(rep) = &rep {
        full.insert("excluded".into(), json!(rep.excluded));
        full.insert("ecg_inds".into(), json!(rep.ecg_inds));
        full.insert("labels".into(), json!(rep.iclabel_labels));
        full.insert("n_iter".into(), json!(rep.n_iter));
        full.insert("messages".into(), json!(rep.messages));
        full.insert("t_ica_rust_s".into(), json!(rep.t_total));
        full.insert("t_fit_rust_s".into(), json!(rep.t_fit));
        let py_msgs: Vec<String> = refj["ica_stdout"].as_str().unwrap_or("").lines().map(|s| s.to_string()).collect();
        let same_msgs = py_msgs == rep.messages;
        full.insert("messages_identical".into(), json!(same_msgs));
        let ex_ok = refj["exclude"].as_array().map(|a| a.iter().map(|v| v.as_u64().unwrap() as usize).collect::<Vec<_>>()) == Some(rep.excluded.clone());
        full.insert("excluded_identical".into(), json!(ex_ok));
        ok &= ex_ok;
    }
    full.insert("t_ica_python_s".into(), refj["t_ica_step"].clone());
    match (&res, refj["result"].is_null()) {
        (None, true) => {
            full.insert("result".into(), json!("both None"));
        }
        (Some(r), false) => {
            let rp = rd(&dir, "rpeaks").map(|(v, _)| v.iter().map(|x| *x as i64).collect::<Vec<_>>()).unwrap_or_default();
            let rp_ok = rp == r.rpeaks;
            ok &= rp_ok;
            full.insert("rpeaks_identical".into(), json!(rp_ok));
            let pf: Vec<String> = refj["result"]["flipped"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
            let fl_ok = pf == r.flipped_channels;
            ok &= fl_ok;
            full.insert("flipped_rust".into(), json!(r.flipped_channels));
            full.insert("flipped_python".into(), json!(pf));
            if let (Some(h), Some((ph, _))) = (&r.hep_data, rd(&dir, "hep")) {
                full.insert("hep".into(), rel(&flat(h), &ph));
            }
            if let (Some(e), Some((pe, _))) = (&r.ecg_hep, rd(&dir, "ecg_hep")) {
                full.insert("ecg_hep".into(), rel(e, &pe));
            }
        }
        _ => {
            ok = false;
            full.insert("result".into(), json!("None mismatch"));
        }
    }
    out.insert("full_worker".into(), Value::Object(full));

    // ---------------- 2. ICA step on Python's exact pre-ICA raw
    if dir.join("raw_in.npy").exists() {
        let raw_in = load_raw_in(&dir)?;
        let t1 = Instant::now();
        let (raw_out, rep) = ica::apply_ica_ecg_removal(raw_in, &pid);
        let t_ica = t1.elapsed().as_secs_f64();
        let mut st = serde_json::Map::new();
        st.insert("t_rust_s".into(), json!(t_ica));
        st.insert("t_python_s".into(), refj["t_ica_step"].clone());
        st.insert("t_fit_rust_s".into(), json!(rep.t_fit));
        st.insert("t_fit_python_s".into(), refj["t_fit"].clone());
        st.insert("t_ecg_rust_s".into(), json!(rep.t_ecg));
        st.insert("t_iclabel_rust_s".into(), json!(rep.t_iclabel));
        st.insert("t_iclabel_python_s".into(), refj["t_iclabel"].clone());
        st.insert("error".into(), json!(rep.error));
        st.insert("n_iter_rust".into(), json!(rep.n_iter));
        st.insert("n_iter_python".into(), refj["ica"]["n_iter_"].clone());
        st.insert("converged_rust".into(), json!(rep.converged));
        if let Some(fit) = &rep.fit {
            if let Some((pw, _)) = rd(&dir, "pre_whitener") {
                st.insert("pre_whitener".into(), rel(&[fit.pre_whitener], &pw[..1]));
            }
            if let Some((m, _)) = rd(&dir, "pca_mean") {
                st.insert("pca_mean".into(), rel(&fit.pca_mean, &m));
            }
            if let Some((ev, _)) = rd(&dir, "pca_explained_variance") {
                let k = fit.n_components;
                st.insert("pca_explained_variance".into(), rel(&fit.pca_explained_variance[..k], &ev[..k]));
            }
            if let Some((v, sh)) = rd(&dir, "pca_components") {
                let k = fit.n_components;
                let pv = rows(&v, &sh);
                st.insert("pca_components".into(), rel(&flat(&fit.pca_components[..k]), &flat(&pv[..k])));
            }
            if let Some((u, sh)) = rd(&dir, "unmixing") {
                let pu = rows(&u, &sh);
                let (perm, signs, al) = align_rows(&fit.unmixing, &pu);
                let identity = perm.iter().enumerate().all(|(i, &p)| i == p);
                st.insert("unmixing_perm".into(), json!(perm));
                st.insert("unmixing_signs".into(), json!(signs));
                st.insert("unmixing_same_order".into(), json!(identity));
                st.insert("unmixing".into(), rel(&flat(&al), &flat(&pu)));
            }
            if let Some((m, sh)) = rd(&dir, "mixing") {
                st.insert("mixing".into(), rel(&flat(&fit.mixing), &m));
                let _ = sh;
            }
            if let Some((w, sh)) = rd(&dir, "picard_W") {
                let pwm = rows(&w, &sh);
                let (_, _, al) = align_rows(&fit.picard.w, &pwm);
                st.insert("picard_W".into(), rel(&flat(&al), &flat(&pwm)));
            }
            // sources on Python's raw_filt
            if let Some((rf, sh)) = rd(&dir, "raw_filt") {
                let rfr = rows(&rf, &sh);
                let rr: Vec<&[f64]> = rfr.iter().map(|r| r.as_slice()).collect();
                let src = fit.transform(&rr);
                if let Some((ps, _)) = rd(&dir, "sources_filt") {
                    st.insert("sources_filt".into(), rel(&flat(&src), &ps));
                }
            }
        }
        if let Some((s, _)) = rd(&dir, "ecg_scores") {
            st.insert("ecg_scores".into(), rel(&rep.ecg_scores, &s));
        }
        let py_ecg: Vec<usize> = refj["ecg_inds"].as_array().map(|a| a.iter().map(|v| v.as_u64().unwrap() as usize).collect()).unwrap_or_default();
        let ecg_ok = py_ecg == rep.ecg_inds;
        ok &= ecg_ok;
        st.insert("ecg_inds_rust".into(), json!(rep.ecg_inds));
        st.insert("ecg_inds_python".into(), json!(py_ecg));
        let py_ex: Vec<usize> = refj["exclude"].as_array().map(|a| a.iter().map(|v| v.as_u64().unwrap() as usize).collect()).unwrap_or_default();
        let ex_ok = py_ex == rep.excluded;
        ok &= ex_ok;
        st.insert("excluded_rust".into(), json!(rep.excluded));
        st.insert("excluded_python".into(), json!(py_ex));
        let py_lab: Vec<String> = refj["ic_labels"].as_array().map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect()).unwrap_or_default();
        let lab_ok = py_lab == rep.iclabel_labels;
        ok &= lab_ok;
        st.insert("labels_identical".into(), json!(lab_ok));
        if !lab_ok {
            st.insert("labels_rust".into(), json!(rep.iclabel_labels));
            st.insert("labels_python".into(), json!(py_lab));
        }
        if let Some(f) = &rep.features {
            let tf: Vec<f64> = f.topo.iter().flatten().map(|v| *v as f64).collect();
            let pf: Vec<f64> = f.psd.iter().flatten().map(|v| *v as f64).collect();
            let af: Vec<f64> = f.autocorr.iter().flatten().map(|v| *v as f64).collect();
            if let Some((t, sh)) = rd(&dir, "ic_topo") {
                // python (32, 32, 1, n) -> n x 32 x 32
                let n = sh[3];
                let mut tt = vec![0.0; n * 1024];
                for i in 0..32 {
                    for j in 0..32 {
                        for c in 0..n {
                            tt[c * 1024 + i * 32 + j] = t[(i * 32 + j) * n + c];
                        }
                    }
                }
                st.insert("ic_topo".into(), rel(&tf, &tt));
            }
            for (name, mine) in [("ic_psd", &pf), ("ic_autocorr", &af)] {
                if let Some((t, sh)) = rd(&dir, name) {
                    // python (1, 100, 1, n) -> n x 100
                    let n = sh[3];
                    let mut tt = vec![0.0; n * 100];
                    for fq in 0..100 {
                        for c in 0..n {
                            tt[c * 100 + fq] = t[fq * n + c];
                        }
                    }
                    st.insert(name.into(), rel(mine, &tt));
                }
            }
            let pr: Vec<f64> = rep.iclabel_proba.iter().flatten().map(|v| *v as f64).collect();
            if let Some((p, _)) = rd(&dir, "ic_proba") {
                st.insert("ic_proba".into(), rel(&pr, &p));
            }
        }
        // cleaned EEG
        if let Some((ro, sh)) = rd(&dir, "raw_out") {
            let pr = rows(&ro, &sh);
            let eeg = raw_out.picks_of(ChType::Eeg);
            let a: Vec<f64> = eeg.iter().flat_map(|&i| raw_out.data[i].iter().copied()).collect();
            let b: Vec<f64> = eeg.iter().flat_map(|&i| pr[i].iter().copied()).collect();
            st.insert("cleaned_eeg".into(), rel(&a, &b));
            let other: Vec<usize> = (0..raw_out.n_channels()).filter(|i| !eeg.contains(i)).collect();
            let same_other = other.iter().all(|&i| raw_out.data[i] == pr[i]);
            st.insert("non_eeg_untouched".into(), json!(same_other));
        }
        st.insert("messages_rust".into(), json!(rep.messages));
        out.insert("ica_step".into(), Value::Object(st));
    }

    // ---------------- 3. picard alone on Python's whitened data
    if let (Some((x, sh)), Some((w, wsh))) = (rd(&dir, "picard_X"), rd(&dir, "picard_W")) {
        let xr = rows(&x, &sh);
        let t2 = Instant::now();
        let mut rng = GaussRng::new(ica::ICA_SEED);
        let p = picard(&xr, &mut rng, ica::ICA_MAX_ITER);
        let pw = rows(&w, &wsh);
        let (perm, _, al) = align_rows(&p.w, &pw);
        out.insert(
            "picard_only".into(),
            json!({"t_rust_s": t2.elapsed().as_secs_f64(), "t_python_s": refj["t_picard"], "n_iter_rust": p.n_iter,
                   "n_iter_python": refj["picard_n_iter"], "converged": p.converged, "gradient_norm": p.gradient_norm,
                   "perm": perm, "W": rel(&flat(&al), &flat(&pw))}),
        );
    }
    let _ = IcaFit::fit; // keep the type in the public API surface used by this tool
    out.insert("ok".into(), json!(ok));
    println!("{}", serde_json::to_string_pretty(&Value::Object(out))?);
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
