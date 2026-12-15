use cobrad_hep::{output::SummaryRow, pipeline::write_hep, stages::HepOut};
use std::path::PathBuf;
fn main() -> anyhow::Result<()> {
    let out = PathBuf::from(std::env::args().nth(1).unwrap());
    let res = out.join("results/DEMO_N3"); std::fs::create_dir_all(&res)?;
    let mut rows = vec![];
    for p in 0..6 {
        let pid = format!("DEMO-{p:03}");
        let times: Vec<f64> = (0..180).map(|i| -0.3 + i as f64 / 256.0).collect();
        let chs = vec!["Cz".to_string(), "C3".into(), "Fz".into()];
        let hep = chs.iter().enumerate().map(|(c, _)| times.iter().map(|t| 1e-6 * ((t * 20.0 + p as f64).sin() * (1.0 + c as f64) + (-((t - 0.25) / 0.05).powi(2)).exp() * 3.0)).collect()).collect();
        let h = HepOut { sfreq: 256.0, times: times.clone(), ch_names: chs.clone(), hep, flipped: vec!["C3".into()], ecg_ch_names: vec!["ECG".into()], ecg_times: times.clone(), ecg_hep: vec![times.iter().map(|t| 1e-4 * (-(t / 0.02).powi(2)).exp()).collect()], rpeaks: vec![100, 300], ..Default::default() };
        let f = format!("hep/DEMO/N3/{pid}.parquet");
        write_hep(&out.join(&f), "DEMO", "N3", &pid, &h)?;
        rows.push(SummaryRow { project: "DEMO".into(), stage: "N3".into(), patient_id: pid, status: if p == 5 { "skipped".into() } else { "success".into() }, reason: if p == 5 { "no_stage".into() } else { "".into() }, hep_file: if p == 5 { "".into() } else { f }, n_rpeaks: 500 + p, seconds_hep: 1.2, seconds_staging_cleaning: 4.0, segment_start_s: 600.0, segment_duration_s: 900.0, rpeaks_removed_pct: 12.5, ..Default::default() });
    }
    std::fs::write(res.join("summary.json"), serde_json::to_string(&rows)?)?;
    std::fs::write(res.join("run_meta.json"), r#"{"project":"DEMO","stage":"N3","total_patients":8}"#)?;
    cobrad_hep::dashboard::write(&out, None)?; Ok(())
}
