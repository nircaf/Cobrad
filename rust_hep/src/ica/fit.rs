//! `mne.preprocessing.ICA` (mne 1.13.2) fit / transform / apply for the configuration used by
//! `_apply_ica_ecg_removal`: EEG-only picks, `noise_cov=None`, `n_components=int`,
//! `n_pca_components=None`, `method='picard'`, `random_state=42`.
//!
//! * `_compute_pre_whitener` / `_pre_whiten`: one scalar `np.std(data)` for the EEG channel type.
//! * `_PCA(whiten=True).fit_transform(data.T)`: centring, SVD, `svd_flip(u_based_decision=True)`,
//!   `U * sqrt(n_samples - 1)`. The SVD is obtained from the symmetric eigendecomposition of the
//!   n_ch x n_ch Gram matrix (U = X V / S); this equals LAPACK's gesdd result up to rounding for
//!   every component with a non-negligible singular value (the rank-deficient CAR component is
//!   only ever used as a kept residual in `apply`, where its sign and scale cancel).
//! * picard on the first `n_components` columns, `unmixing /= sqrt(explained_variance)`,
//!   `mixing = pinv(unmixing)`, then `_sort_components` by `_ica_explained_variance` on the
//!   fitting data.

use super::picard::{picard, PicardOut};
use super::rng::GaussRng;
use crate::clean::linalg::pinv;
use crate::dsp::numeric::np_sum;
use anyhow::{bail, Result};
use nalgebra::{DMatrix, SymmetricEigen};
use rayon::prelude::*;

pub type Mat = Vec<Vec<f64>>;

const CHUNK: usize = 8192;

#[derive(Clone, Debug)]
pub struct IcaFit {
    pub ch_names: Vec<String>,
    /// `n_components_`
    pub n_components: usize,
    /// `pre_whitener_` (same value for every EEG channel).
    pub pre_whitener: f64,
    pub pca_mean: Vec<f64>,
    /// `pca_components_` (n_ch x n_ch, rows are components).
    pub pca_components: Mat,
    pub pca_explained_variance: Vec<f64>,
    /// `unmixing_matrix_` (k x k, sorted).
    pub unmixing: Mat,
    /// `mixing_matrix_` (k x k, sorted).
    pub mixing: Mat,
    /// `n_iter_` (picard iterations + 1).
    pub n_iter: usize,
    pub n_samples: usize,
    /// Sort order applied after fitting (`var.argsort()[::-1]`).
    pub sort_order: Vec<usize>,
    /// Explained variance used for sorting (unsorted component order).
    pub sort_variance: Vec<f64>,
    pub picard: PicardOut,
}

/// `np.std(data)` over all elements (C-order flattening, pairwise sums).
fn std_all(data: &[Vec<f64>]) -> f64 {
    let flat: Vec<f64> = data.iter().flat_map(|r| r.iter().copied()).collect();
    let n = flat.len() as f64;
    let mean = np_sum(&flat) / n;
    let sq: Vec<f64> = flat.iter().map(|&v| {
        let d = v - mean;
        d * d
    }).collect();
    (np_sum(&sq) / n).sqrt()
}

fn matmul(a: &Mat, b: &Mat) -> Mat {
    let (n, m, p) = (a.len(), b.len(), b[0].len());
    let mut c = vec![vec![0.0; p]; n];
    for i in 0..n {
        for k in 0..m {
            let aik = a[i][k];
            for j in 0..p {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

/// Y = A X for A (r x n) and X (n x T) rows, parallel over sample chunks.
pub fn apply_matrix(a: &Mat, x: &[&[f64]]) -> Mat {
    let r = a.len();
    let n = x.len();
    let t = x[0].len();
    let mut out = vec![vec![0.0; t]; r];
    let ptrs: Vec<usize> = out.iter_mut().map(|row| row.as_mut_ptr() as usize).collect();
    let n_chunks = (t + CHUNK - 1) / CHUNK;
    (0..n_chunks).into_par_iter().for_each(|c| {
        let lo = c * CHUNK;
        let hi = (lo + CHUNK).min(t);
        for i in 0..r {
            let o = ptrs[i] as *mut f64;
            for s in lo..hi {
                let mut v = 0.0;
                for l in 0..n {
                    v += a[i][l] * x[l][s];
                }
                // SAFETY: each (i, s) written by exactly one chunk.
                unsafe { *o.add(s) = v };
            }
        }
    });
    out
}

impl IcaFit {
    /// `ICA(n_components, method='picard', fit_params=dict(ortho=False, extended=True),
    /// random_state=seed, max_iter).fit(raw, picks)` on the picked data rows (volts).
    pub fn fit(ch_names: &[String], data: &[&[f64]], n_components: usize, seed: u32, max_iter: usize) -> Result<IcaFit> {
        let n_ch = data.len();
        if n_ch == 0 {
            bail!("No channels to fit");
        }
        let t = data[0].len();
        if n_components > n_ch {
            bail!("ica.n_components ({n_components}) cannot be greater than len(picks) ({n_ch})");
        }
        if n_components == 1 {
            bail!("Selecting one component with n_components=1 is not supported");
        }
        if data.iter().any(|r| r.iter().any(|v| !v.is_finite())) {
            bail!("Input data contains non-finite values (NaN/Inf). ");
        }
        if n_components > n_ch.min(t) {
            bail!("n_components={n_components} must be between 0 and min(n_samples, n_features)");
        }
        // pre-whitener + _pre_whiten
        let owned: Vec<Vec<f64>> = data.iter().map(|r| r.to_vec()).collect();
        let pw = std_all(&owned);
        let mut x: Vec<Vec<f64>> = owned.into_iter().map(|r| r.into_iter().map(|v| v / pw).collect()).collect();
        // PCA mean (axis=0 of the T x n_ch copy: sequential accumulation over samples)
        let mean: Vec<f64> = x
            .iter()
            .map(|r| {
                let mut s = 0.0;
                for &v in r {
                    s += v;
                }
                s / t as f64
            })
            .collect();
        for (r, &m) in x.iter_mut().zip(&mean) {
            for v in r.iter_mut() {
                *v -= m;
            }
        }
        // Gram matrix X^T X (n_ch x n_ch) by chunks
        let n_chunks = (t + CHUNK - 1) / CHUNK;
        let parts: Vec<Vec<f64>> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let lo = c * CHUNK;
                let hi = (lo + CHUNK).min(t);
                let mut acc = vec![0.0; n_ch * n_ch];
                for i in 0..n_ch {
                    for j in i..n_ch {
                        let (a, b) = (&x[i][lo..hi], &x[j][lo..hi]);
                        let mut s = 0.0;
                        for q in 0..a.len() {
                            s += a[q] * b[q];
                        }
                        acc[i * n_ch + j] = s;
                    }
                }
                acc
            })
            .collect();
        let mut gram = DMatrix::<f64>::zeros(n_ch, n_ch);
        for p in parts {
            for i in 0..n_ch {
                for j in i..n_ch {
                    gram[(i, j)] += p[i * n_ch + j];
                }
            }
        }
        for i in 0..n_ch {
            for j in 0..i {
                gram[(i, j)] = gram[(j, i)];
            }
        }
        let eig = SymmetricEigen::new(gram);
        let mut order: Vec<usize> = (0..n_ch).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[b].partial_cmp(&eig.eigenvalues[a]).unwrap());
        let s: Vec<f64> = order.iter().map(|&i| eig.eigenvalues[i].max(0.0).sqrt()).collect();
        let mut v: Mat = order.iter().map(|&i| (0..n_ch).map(|c| eig.eigenvectors[(c, i)]).collect()).collect();
        // projections X v_j (unnormalised U columns) for svd_flip and the whitened data
        let xr: Vec<&[f64]> = x.iter().map(|r| r.as_slice()).collect();
        let mut proj = apply_matrix(&v, &xr);
        for j in 0..n_ch {
            // argmax |U[:, j]| (first occurrence), sign of that entry
            let mut best = 0usize;
            let mut bv = -1.0f64;
            for (q, &val) in proj[j].iter().enumerate() {
                if val.abs() > bv {
                    bv = val.abs();
                    best = q;
                }
            }
            if proj[j][best] < 0.0 {
                for c in v[j].iter_mut() {
                    *c = -*c;
                }
                for val in proj[j].iter_mut() {
                    *val = -*val;
                }
            }
        }
        drop(x);
        let ev: Vec<f64> = s.iter().map(|&sv| sv * sv / (t as f64 - 1.0)).collect();
        let k = n_components;
        let scale = (t as f64 - 1.0).sqrt();
        let whitened: Vec<Vec<f64>> = proj
            .into_iter()
            .take(k)
            .zip(&s)
            .map(|(row, &sv)| row.into_iter().map(|val| (val / sv) * scale).collect())
            .collect();
        let mut rng = GaussRng::new(seed);
        let pic = picard(&whitened, &mut rng, max_iter);
        drop(whitened);
        let norms: Vec<f64> = ev[..k].iter().map(|&e| if e.sqrt() == 0.0 { 1.0 } else { e.sqrt() }).collect();
        let unmixing: Mat = pic.w.iter().map(|r| r.iter().zip(&norms).map(|(w, n)| w / n).collect()).collect();
        let mixing = pinv(&unmixing);
        let mut fit = IcaFit {
            ch_names: ch_names.to_vec(),
            n_components: k,
            pre_whitener: pw,
            pca_mean: mean,
            pca_components: v,
            pca_explained_variance: ev,
            unmixing,
            mixing,
            n_iter: pic.n_iter + 1,
            n_samples: t,
            sort_order: (0..k).collect(),
            sort_variance: vec![],
            picard: pic,
        };
        // _ica_explained_variance on the fitting data + _sort_components
        let src = fit.transform(data);
        let n_samp = t as f64;
        let var: Vec<f64> = (0..k)
            .map(|j| {
                let mut colsq = 0.0;
                for i in 0..k {
                    colsq += fit.mixing[i][j] * fit.mixing[i][j];
                }
                let sq: Vec<f64> = src[j].iter().map(|v| v * v).collect();
                colsq * np_sum(&sq) / (k as f64 * n_samp - 1.0)
            })
            .collect();
        let mut ord: Vec<usize> = (0..k).collect();
        ord.sort_by(|&a, &b| var[a].partial_cmp(&var[b]).unwrap().then(a.cmp(&b)));
        ord.reverse();
        fit.mixing = fit.mixing.iter().map(|r| ord.iter().map(|&j| r[j]).collect()).collect();
        fit.unmixing = ord.iter().map(|&i| fit.unmixing[i].clone()).collect();
        fit.sort_order = ord;
        fit.sort_variance = var;
        Ok(fit)
    }

    /// `ICA._transform(data)`: sources (k x T) of the picked rows (volts).
    pub fn transform(&self, data: &[&[f64]]) -> Mat {
        let k = self.n_components;
        let pw = self.pre_whitener;
        let pre: Vec<Vec<f64>> = data
            .iter()
            .zip(&self.pca_mean)
            .map(|(r, &m)| r.iter().map(|&v| v / pw - m).collect())
            .collect();
        let pca_data = matmul(&self.unmixing, &self.pca_components[..k].to_vec());
        let pr: Vec<&[f64]> = pre.iter().map(|r| r.as_slice()).collect();
        apply_matrix(&pca_data, &pr)
    }

    /// `ICA._pick_sources(data, include=None, exclude, n_pca_components=None)`.
    pub fn pick_sources(&self, data: &[&[f64]], exclude: &[usize]) -> Mat {
        let k = self.n_components;
        let n = self.pca_components.len();
        let pw = self.pre_whitener;
        let pre: Vec<Vec<f64>> = data
            .iter()
            .zip(&self.pca_mean)
            .map(|(r, &m)| r.iter().map(|&v| v / pw - m).collect())
            .collect();
        // unmixing_full = blockdiag(unmixing, I) @ V ; mixing_full = V^T @ blockdiag(mixing, I)
        let mut um = vec![vec![0.0; n]; n];
        let mut mm = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                if i < k && j < k {
                    um[i][j] = self.unmixing[i][j];
                    mm[i][j] = self.mixing[i][j];
                } else if i == j {
                    um[i][j] = 1.0;
                    mm[i][j] = 1.0;
                }
            }
        }
        let v = &self.pca_components;
        let unmixing_full = matmul(&um, v);
        let vt: Mat = (0..n).map(|j| (0..n).map(|i| v[i][j]).collect()).collect();
        let mixing_full = matmul(&vt, &mm);
        let mut sel: Vec<usize> = (0..k).filter(|c| !exclude.contains(c)).collect();
        sel.extend(k..n);
        let mut proj = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for &c in &sel {
                    acc += mixing_full[i][c] * unmixing_full[c][j];
                }
                proj[i][j] = acc;
            }
        }
        let pr: Vec<&[f64]> = pre.iter().map(|r| r.as_slice()).collect();
        let mut out = apply_matrix(&proj, &pr);
        for (row, &m) in out.iter_mut().zip(&self.pca_mean) {
            for val in row.iter_mut() {
                *val = (*val + m) * pw;
            }
        }
        out
    }
}
