//! ICLabel network forward pass (the ONNX graph shipped with mne_icalabel 0.10.0,
//! `ICLabelNet.onnx`, exported to `assets/iclabel/` by `validation/export_iclabel_weights.py`).
//!
//! Graph: image branch 3 x (Conv 4x4 stride 2 pad 1 + LeakyReLU 0.2) on 32x32 topomaps
//! (1 -> 128 -> 256 -> 512 channels, 4x4 output); PSD and autocorrelation branches
//! 3 x (Conv 1x3 pad 1 + LeakyReLU 0.2) on 1x100 vectors (1 -> 128 -> 256 -> 1); the 100 PSD and
//! 100 autocorrelation outputs are broadcast to 4x4 maps and concatenated with the image features
//! (712 channels); Conv 4x4 (712 -> 7) + Softmax; the 4 augmented copies of every component
//! (topo, -topo, left-right flipped topo, -flipped) are averaged.
//!
//! Activations are float32 like onnxruntime; each convolution output is accumulated in float64 and
//! rounded once, so probabilities agree with onnxruntime to float32 rounding (~1e-7), not bit for
//! bit (MLAS uses a different float32 summation order).

use super::iclabel::IcLabelFeatures;
use once_cell::sync::Lazy;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::Read;

struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

struct Net {
    t: HashMap<String, Tensor>,
}

static NET: Lazy<Net> = Lazy::new(|| {
    let meta: serde_json::Value =
        serde_json::from_str(include_str!("../../assets/iclabel/iclabel_net.json")).expect("iclabel_net.json");
    let gz: &[u8] = include_bytes!("../../assets/iclabel/iclabel_net.bin.gz");
    let mut blob = Vec::new();
    flate2::read::GzDecoder::new(gz).read_to_end(&mut blob).expect("iclabel weights");
    let mut t = HashMap::new();
    for e in meta["initializers"].as_array().unwrap() {
        let Some(off) = e.get("offset").and_then(|o| o.as_u64()) else { continue };
        let shape: Vec<usize> = e["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let n: usize = shape.iter().product();
        let off = off as usize;
        let data = (0..n)
            .map(|i| f32::from_le_bytes(blob[off + 4 * i..off + 4 * i + 4].try_into().unwrap()))
            .collect();
        t.insert(e["name"].as_str().unwrap().to_string(), Tensor { shape, data });
    }
    Net { t }
});

/// Conv2d (NCHW, single image) with symmetric padding; f64 accumulation, f32 output.
fn conv2d(x: &[f32], c_in: usize, h: usize, w: usize, wt: &Tensor, b: &Tensor, stride: (usize, usize), pad: (usize, usize)) -> (Vec<f32>, usize, usize) {
    let (c_out, kc, kh, kw) = (wt.shape[0], wt.shape[1], wt.shape[2], wt.shape[3]);
    assert_eq!(kc, c_in);
    let ho = (h + 2 * pad.0 - kh) / stride.0 + 1;
    let wo = (w + 2 * pad.1 - kw) / stride.1 + 1;
    let mut out = vec![0f32; c_out * ho * wo];
    out.par_chunks_mut(ho * wo).enumerate().for_each(|(o, dst)| {
        let mut acc = vec![b.data[o] as f64; ho * wo];
        for c in 0..c_in {
            let xin = &x[c * h * w..(c + 1) * h * w];
            for ky in 0..kh {
                for kx in 0..kw {
                    let wv = wt.data[((o * c_in + c) * kh + ky) * kw + kx] as f64;
                    for oy in 0..ho {
                        let iy = (oy * stride.0 + ky) as isize - pad.0 as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let row = &xin[iy as usize * w..(iy as usize + 1) * w];
                        let arow = &mut acc[oy * wo..(oy + 1) * wo];
                        for ox in 0..wo {
                            let ix = (ox * stride.1 + kx) as isize - pad.1 as isize;
                            if ix >= 0 && ix < w as isize {
                                arow[ox] += wv * row[ix as usize] as f64;
                            }
                        }
                    }
                }
            }
        }
        for (d, a) in dst.iter_mut().zip(acc) {
            *d = a as f32;
        }
    });
    (out, ho, wo)
}

fn leaky(x: &mut [f32]) {
    let alpha = 0.2f32;
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= alpha;
        }
    }
}

fn branch(net: &Net, prefix: &str, x: &[f32], h: usize, w: usize, stride: (usize, usize), pad: (usize, usize)) -> Vec<f32> {
    let mut cur = x.to_vec();
    let (mut c, mut hh, mut ww) = (1usize, h, w);
    for l in 1..=3 {
        let wt = &net.t[&format!("{prefix}.conv{l}.weight")];
        let b = &net.t[&format!("{prefix}.conv{l}.bias")];
        let (o, ho, wo) = conv2d(&cur, c, hh, ww, wt, b, stride, pad);
        cur = o;
        leaky(&mut cur);
        c = wt.shape[0];
        hh = ho;
        ww = wo;
    }
    cur
}

/// Run ICLabel on the features; returns n x 7 probabilities (float32) in class order
/// `ICLABEL_CLASSES`.
pub fn run_iclabel(f: &IcLabelFeatures) -> Vec<[f32; 7]> {
    let net = &*NET;
    let n = f.topo.len();
    let wf = &net.t["conv.weight"];
    let bf = &net.t["conv.bias"];
    (0..n)
        .map(|q| {
            let psd = branch(net, "psds_conv", &f.psd[q], 1, 100, (1, 1), (0, 1));
            let ac = branch(net, "autocorr_conv", &f.autocorr[q], 1, 100, (1, 1), (0, 1));
            let img = &f.topo[q];
            let variants: [Vec<f32>; 4] = [
                img.clone(),
                img.iter().map(|v| -v).collect(),
                (0..32 * 32).map(|p| img[(p / 32) * 32 + (31 - p % 32)]).collect(),
                (0..32 * 32).map(|p| -img[(p / 32) * 32 + (31 - p % 32)]).collect(),
            ];
            let mut probs = [[0f32; 7]; 4];
            for (r, v) in variants.iter().enumerate() {
                let feat = branch(net, "img_conv", v, 32, 32, (2, 2), (1, 1)); // 512 x 4 x 4
                let mut logits = [0f32; 7];
                for o in 0..7 {
                    let mut acc = bf.data[o] as f64;
                    for c in 0..712 {
                        for p in 0..16 {
                            let xv = if c < 512 {
                                feat[c * 16 + p]
                            } else if c < 612 {
                                psd[c - 512]
                            } else {
                                ac[c - 612]
                            };
                            acc += wf.data[(o * 712 + c) * 16 + p] as f64 * xv as f64;
                        }
                    }
                    logits[o] = acc as f32;
                }
                let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
                let s: f32 = e.iter().sum();
                for o in 0..7 {
                    probs[r][o] = e[o] / s;
                }
            }
            let mut out = [0f32; 7];
            for o in 0..7 {
                out[o] = (((probs[0][o] + probs[1][o]) + probs[2][o]) + probs[3][o]) / 4.0;
            }
            out
        })
        .collect()
}
