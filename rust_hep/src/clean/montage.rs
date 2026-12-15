//! MNE `standard_1020` montage -> head-frame channel positions (`info['chs'][i]['loc'][:3]`)
//! and EEG dig points, plus `fit_sphere_to_headshape` (origin='auto').
//!
//! Reproduces `make_standard_montage('standard_1020')` + `_set_montage(info, montage,
//! match_case=True, match_alias=False)`: the montage (MRI frame) is transformed to the head
//! frame with `get_ras_to_neuromag_trans(nasion, lpa, rpa)`; channel matching is
//! case-sensitive and exact; EEG channels missing from the montage get NaN positions
//! (on_missing='warn') or raise (on_missing='raise'). info['dig'] holds the 3 fiducials and the
//! montage EEG points whose name is an EEG channel of info (montage order).

use super::linalg::lstsq;
use anyhow::{bail, Result};
use once_cell::sync::Lazy;

pub struct Montage {
    pub names: Vec<String>,
    /// head-frame positions (m)
    pub pos: Vec<[f64; 3]>,
}

fn bits3(v: &serde_json::Value) -> [f64; 3] {
    let a = v.as_array().unwrap();
    [0, 1, 2].map(|i| f64::from_bits(a[i].as_u64().unwrap()))
}

/// numpy float32 3-vector dot (OpenBLAS sdot ordering observed: (p1 + p2) + p0, no FMA).
fn dot3f(a: [f32; 3], b: [f32; 3]) -> f32 {
    let p = [a[0] * b[0], a[1] * b[1], a[2] * b[2]];
    (p[1] + p[2]) + p[0]
}
fn sub3f(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `mne.transforms.get_ras_to_neuromag_trans` -> (rotation rows, translation).
///
/// MNE stores montage dig points as float32, so the rotation is computed in float32 arithmetic
/// (emulated here exactly; verified bit-identical to `compute_native_head_t(montage)['trans']`).
/// The translation column `rot @ -origin` is float64.
fn ras_to_neuromag(nasion: [f64; 3], lpa: [f64; 3], rpa: [f64; 3]) -> ([[f64; 3]; 3], [f64; 3]) {
    let (nasion, lpa, rpa) = (nasion.map(|v| v as f32), lpa.map(|v| v as f32), rpa.map(|v| v as f32));
    let right = sub3f(rpa, lpa);
    let rn = dot3f(right, right).sqrt();
    let right_unit = right.map(|v| v / rn);
    let d = dot3f(sub3f(nasion, lpa), right_unit);
    let origin = [0, 1, 2].map(|i| lpa[i] + d * right_unit[i]);
    let anterior = sub3f(nasion, origin);
    let an = dot3f(anterior, anterior).sqrt();
    let anterior_unit = anterior.map(|v| v / an);
    let (r, a) = (right_unit, anterior_unit);
    let superior_unit = [r[1] * a[2] - r[2] * a[1], r[2] * a[0] - r[0] * a[2], r[0] * a[1] - r[1] * a[0]];
    let rot = [right_unit, anterior_unit, superior_unit].map(|row| row.map(|v| v as f64));
    let o = origin.map(|v| -(v as f64));
    // trans = rot_trans @ translation(-origin): last column = rot @ (-origin)
    let t = [0, 1, 2].map(|j| rot[j][2].mul_add(o[2], rot[j][1].mul_add(o[1], rot[j][0] * o[0])));
    (rot, t)
}

pub static STANDARD_1020: Lazy<Montage> = Lazy::new(|| {
    let v: serde_json::Value =
        serde_json::from_str(include_str!("../../assets/standard_1020.json")).expect("standard_1020.json");
    let names: Vec<String> = v["ch_names"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
    let f = &v["fiducials_bits"];
    let (rot, t) = ras_to_neuromag(bits3(&f["nasion"]), bits3(&f["lpa"]), bits3(&f["rpa"]));
    let pos = v["ch_pos_bits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let p = bits3(p);
            // apply_trans (BLAS dgemm, FMA accumulation) then + translation
            [0, 1, 2].map(|j| p[2].mul_add(rot[j][2], p[1].mul_add(rot[j][1], p[0] * rot[j][0])) + t[j])
        })
        .collect();
    Montage { names, pos }
});

/// Positions info: per channel loc[:3] (None = not an EEG channel / never set) and EEG dig points.
#[derive(Clone, Debug, Default)]
pub struct ChanPos {
    /// loc[:3] for every channel of the Raw (NaN for EEG channels missing from the montage).
    pub loc: Vec<[f64; 3]>,
    /// head-frame EEG dig points (kind=EEG), in montage order.
    pub dig_eeg: Vec<[f64; 3]>,
}

impl ChanPos {
    pub fn pick(&self, idx: &[usize]) -> ChanPos {
        ChanPos { loc: idx.iter().map(|&i| self.loc[i]).collect(), dig_eeg: self.dig_eeg.clone() }
    }
}

/// `raw.set_montage('standard_1020', on_missing=...)` for the channels flagged EEG.
/// Non-EEG channels keep `prev` (NaN when none).
pub fn set_montage(names: &[String], is_eeg: &[bool], prev: Option<&ChanPos>, raise_missing: bool) -> Result<ChanPos> {
    let m = &*STANDARD_1020;
    let mut loc: Vec<[f64; 3]> = match prev {
        Some(p) => p.loc.clone(),
        None => vec![[f64::NAN; 3]; names.len()],
    };
    let mut missing = vec![];
    for (i, n) in names.iter().enumerate() {
        if !is_eeg[i] {
            continue;
        }
        match m.names.iter().position(|x| x == n) {
            Some(k) => loc[i] = m.pos[k],
            None => {
                missing.push(n.clone());
                loc[i] = [f64::NAN; 3];
            }
        }
    }
    if !missing.is_empty() && raise_missing {
        bail!(
            "DigMontage is only a subset of info. There are {} channel positions not present in the DigMontage. The channels missing from the montage are: {:?}",
            missing.len(),
            missing
        );
    }
    let eeg_names: Vec<&String> = names.iter().zip(is_eeg).filter(|(_, e)| **e).map(|(n, _)| n).collect();
    let dig_eeg = m
        .names
        .iter()
        .zip(m.pos.iter())
        .filter(|(n, _)| eeg_names.contains(n))
        .map(|(_, p)| *p)
        .collect();
    Ok(ChanPos { loc, dig_eeg })
}

/// `mne.bem._fit_sphere`: linear least squares sphere fit -> (radius, origin).
pub fn fit_sphere(points: &[[f64; 3]]) -> (f64, [f64; 3]) {
    let a: Vec<Vec<f64>> = points.iter().map(|p| vec![2.0 * p[0], 2.0 * p[1], 2.0 * p[2], 1.0]).collect();
    let b: Vec<f64> = points.iter().map(|p| (p[0] * p[0] + p[1] * p[1]) + p[2] * p[2]).collect();
    let x = lstsq(&a, &b, 1e-6);
    let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3]).sqrt();
    (r, [x[0], x[1], x[2]])
}

/// `fit_sphere_to_headshape(info, dig_kinds='auto', units='m')` -> origin in head frame.
/// No 'extra' points exist, so the EEG dig points are used; low frontal points
/// (z < -1e-6 and y > 1e-6) are excluded; fewer than 4 points raise.
pub fn fit_sphere_to_headshape(pos: &ChanPos) -> Result<(f64, [f64; 3])> {
    if pos.dig_eeg.is_empty() {
        bail!("No digitization points found for dig_kinds=[4, 3]");
    }
    let hsp: Vec<[f64; 3]> = pos.dig_eeg.iter().copied().filter(|p| !(p[2] < -1e-6 && p[1] > 1e-6)).collect();
    if hsp.len() < 4 {
        bail!("Only {} head digitization points of the specified kinds (\"eeg\", \"extra\",), at least 4 required", hsp.len());
    }
    Ok(fit_sphere(&hsp))
}
