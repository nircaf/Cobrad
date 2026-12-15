//! Small dense linear algebra helpers (row-major `Vec<Vec<f64>>`).

use nalgebra::DMatrix;

pub type Mat = Vec<Vec<f64>>;

fn to_dm(a: &Mat) -> DMatrix<f64> {
    let m = a.len();
    let n = if m > 0 { a[0].len() } else { 0 };
    DMatrix::from_fn(m, n, |i, j| a[i][j])
}

fn from_dm(d: &DMatrix<f64>) -> Mat {
    (0..d.nrows()).map(|i| (0..d.ncols()).map(|j| d[(i, j)]).collect()).collect()
}

/// `scipy.linalg.pinv(a)` (atol=0, rtol=max(M, N) * eps; singular values > rtol * s_max kept).
pub fn pinv(a: &Mat) -> Mat {
    let d = to_dm(a);
    let (m, n) = (d.nrows(), d.ncols());
    let svd = d.svd(true, true);
    let u = svd.u.unwrap();
    let vt = svd.v_t.unwrap();
    let s = svd.singular_values;
    let smax = s.iter().cloned().fold(0.0f64, f64::max);
    let cut = (m.max(n) as f64) * f64::EPSILON * smax;
    let k = s.len();
    // B = V diag(1/s) U^T
    let mut b = vec![vec![0.0; m]; n];
    for r in 0..k {
        if !(s[r] > cut) {
            continue;
        }
        let inv = 1.0 / s[r];
        for i in 0..n {
            let vi = vt[(r, i)] * inv;
            if vi == 0.0 {
                continue;
            }
            for j in 0..m {
                b[i][j] += vi * u[(j, r)];
            }
        }
    }
    b
}

/// `np.linalg.lstsq(a, b, rcond)` minimum-norm least squares via SVD.
pub fn lstsq(a: &Mat, b: &[f64], rcond: f64) -> Vec<f64> {
    let d = to_dm(a);
    let svd = d.svd(true, true);
    let s = &svd.singular_values;
    let smax = s.iter().cloned().fold(0.0f64, f64::max);
    let u = svd.u.as_ref().unwrap();
    let vt = svd.v_t.as_ref().unwrap();
    let n = a[0].len();
    let mut x = vec![0.0; n];
    for r in 0..s.len() {
        if !(s[r] > rcond * smax) {
            continue;
        }
        let mut c = 0.0;
        for j in 0..b.len() {
            c += u[(j, r)] * b[j];
        }
        c /= s[r];
        for i in 0..n {
            x[i] += c * vt[(r, i)];
        }
    }
    x
}

/// C = A B
pub fn matmul(a: &Mat, b: &Mat) -> Mat {
    let n = b[0].len();
    a.iter()
        .map(|ar| {
            let mut out = vec![0.0; n];
            for (k, &av) in ar.iter().enumerate() {
                if av == 0.0 {
                    continue;
                }
                let br = &b[k];
                for j in 0..n {
                    out[j] += av * br[j];
                }
            }
            out
        })
        .collect()
}

pub fn transpose(a: &Mat) -> Mat {
    if a.is_empty() {
        return vec![];
    }
    let (m, n) = (a.len(), a[0].len());
    (0..n).map(|j| (0..m).map(|i| a[i][j]).collect()).collect()
}

/// out[r] = sum_k w[r][k] * x[k]  for multichannel signals (rows of x), i.e. W @ X.
pub fn apply_matrix(w: &Mat, x: &[&[f64]]) -> Vec<Vec<f64>> {
    let t = if x.is_empty() { 0 } else { x[0].len() };
    w.iter()
        .map(|wr| {
            let mut out = vec![0.0; t];
            for (k, &c) in wr.iter().enumerate() {
                if c == 0.0 {
                    continue;
                }
                let xr = x[k];
                for j in 0..t {
                    out[j] += c * xr[j];
                }
            }
            out
        })
        .collect()
}

/// Lower Cholesky factor following the unblocked LAPACK/OpenBLAS `potf2` (lower) recurrence:
/// a_jj -= dot(L[j,:j], L[j,:j]); a_ij -= L[i,:j]·L[j,:j] (column-wise accumulation);
/// column scaled by the reciprocal of the pivot. Returns None if not positive definite.
pub fn cholesky_lower(a: &Mat) -> Option<Mat> {
    let n = a.len();
    let mut l = a.clone();
    for i in 0..n {
        for j in (i + 1)..n {
            l[i][j] = 0.0;
        }
    }
    for j in 0..n {
        let mut dot = 0.0;
        for k in 0..j {
            dot += l[j][k] * l[j][k];
        }
        let ajj = l[j][j] - dot;
        if !(ajj > 0.0) {
            return None;
        }
        let ajj = ajj.sqrt();
        l[j][j] = ajj;
        // gemv: y -= A x, accumulated column by column
        for k in 0..j {
            let t = -l[j][k];
            for i in (j + 1)..n {
                l[i][j] += t * l[i][k];
            }
        }
        let r = 1.0 / ajj;
        for i in (j + 1)..n {
            l[i][j] *= r;
        }
    }
    Some(l)
}

/// Solve L x = b (L lower triangular), forward substitution.
pub fn solve_lower(l: &Mat, b: &[f64]) -> Vec<f64> {
    let n = l.len();
    let mut x = b.to_vec();
    for j in 0..n {
        x[j] /= l[j][j];
        let xj = x[j];
        for i in (j + 1)..n {
            x[i] -= xj * l[i][j];
        }
    }
    x
}

/// Solve L^T x = b.
pub fn solve_lower_t(l: &Mat, b: &[f64]) -> Vec<f64> {
    let n = l.len();
    let mut x = b.to_vec();
    for j in (0..n).rev() {
        let mut s = x[j];
        for i in (j + 1)..n {
            s -= l[i][j] * x[i];
        }
        x[j] = s / l[j][j];
    }
    x
}
