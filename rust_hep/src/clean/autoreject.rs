//! Port of autoreject 0.5.2 `AutoReject(random_state=42, verbose=False).fit(epochs)` +
//! `get_reject_log(epochs).bad_epochs` for an all-EEG epochs object (MNE < 1.14 code paths:
//! autoreject's own `_interpolate_bads_eeg`, spherical splines without origin shift).

use super::blas;
use super::interp::make_interpolation_matrix;
use super::linalg::{cholesky_lower, solve_lower, solve_lower_t, Mat};
use super::np::{argmin, linspace_noend, np_median, np_sum, ptp, searchsorted_right};
use super::rng::RandomState;
use anyhow::{bail, Result};
use rayon::prelude::*;

#[derive(Clone, Debug, Default)]
pub struct ArReport {
    pub ch_names: Vec<String>,
    pub threshes: Vec<f64>,
    pub consensus: f64,
    pub n_interpolate: usize,
    pub n_interpolate_grid: Vec<usize>,
    pub consensus_grid: Vec<f64>,
    /// loss[consensus][n_interp][fold]
    pub loss: Vec<Vec<Vec<f64>>>,
    pub bad_epochs: Vec<bool>,
    /// per channel: sequence of (x, f(x)) evaluated by bayes_opt (initial points twice, as Python)
    pub bo_evals: Vec<Vec<(f64, f64)>>,
    /// per channel: the sorted candidate thresholds (`all_x` of bayes_opt)
    pub bo_all_x: Vec<Vec<f64>>,
}

// ----------------------------------------------------------------------------- scipy.special.ndtr

fn polevl(x: f64, c: &[f64]) -> f64 {
    let mut a = c[0];
    for &v in &c[1..] {
        a = a * x + v;
    }
    a
}
fn p1evl(x: f64, c: &[f64]) -> f64 {
    let mut a = x + c[0];
    for &v in &c[1..] {
        a = a * x + v;
    }
    a
}
const T_: [f64; 5] = [9.60497373987051638749E0, 9.00260197203842689217E1, 2.23200534594684319226E3, 7.00332514112805075473E3, 5.55923013010394962768E4];
const U_: [f64; 5] = [3.35617141647503099647E1, 5.21357949780152679795E2, 4.59432382970980127987E3, 2.26290000613890934246E4, 4.92673942608635921086E4];
const P_: [f64; 9] = [
    2.46196981473530512524E-10, 5.64189564831068821977E-1, 7.46321056442269912687E0, 4.86371970985681366614E1,
    1.96520832956077098242E2, 5.26445194995477358631E2, 9.34528527171957607540E2, 1.02755188689515710272E3,
    5.57535335369399327526E2,
];
const Q_: [f64; 8] = [
    1.32281951154744992508E1, 8.67072140885989742329E1, 3.54937778887819891062E2, 9.75708501743205489753E2,
    1.82390916687909736289E3, 2.24633760818710981792E3, 1.65666309194161350182E3, 5.57535340817727675546E2,
];
const R_: [f64; 6] = [5.64189583547755073984E-1, 1.27536670759978104416E0, 5.01905042251180477414E0, 6.16021097993053585195E0, 7.40974269950448939160E0, 2.97886665372100240670E0];
const S_: [f64; 6] = [2.26052863220117276590E0, 9.39603524938001434673E0, 1.20489539808096656605E1, 1.70814450747565897222E1, 9.60896809063285878198E0, 3.36907645100081516050E0];

fn cephes_erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.abs() > 1.0 {
        return 1.0 - cephes_erfc(x);
    }
    let z = x * x;
    x * polevl(z, &T_) / p1evl(z, &U_)
}
fn cephes_erfc(a: f64) -> f64 {
    if a.is_nan() {
        return a;
    }
    let x = a.abs();
    if x < 1.0 {
        return 1.0 - cephes_erf(a);
    }
    let z = -a * a;
    let under = || if a < 0.0 { 2.0 } else { 0.0 };
    if z < -7.09782712893383996843E2 {
        return under();
    }
    let z = z.exp();
    let (p, q) = if x < 8.0 { (polevl(x, &P_), p1evl(x, &Q_)) } else { (polevl(x, &R_), p1evl(x, &S_)) };
    let mut y = (z * p) / q;
    if a < 0.0 {
        y = 2.0 - y;
    }
    if y == 0.0 {
        return under();
    }
    y
}
/// scipy.special.ndtr
pub fn ndtr(a: f64) -> f64 {
    if a.is_nan() {
        return a;
    }
    let x = a * std::f64::consts::FRAC_1_SQRT_2;
    let z = x.abs();
    if z < std::f64::consts::FRAC_1_SQRT_2 {
        0.5 + 0.5 * cephes_erf(x)
    } else {
        let mut y = 0.5 * cephes_erfc(z);
        if x > 0.0 {
            y = 1.0 - y;
        }
        y
    }
}
fn norm_pdf(x: f64) -> f64 {
    // scipy `_norm_pdf`: np.exp(-x**2 / 2.0) / sqrt(2 pi)
    blas::np_exp(-(x * x) / 2.0) / (2.0 * std::f64::consts::PI).sqrt()
}

// ----------------------------------------------------------------------------- bayes_opt

struct Gp {
    x: Vec<f64>,
    /// pure-Rust factor (row-major rows)
    l: Mat,
    /// column-major factor from the exact LAPACK backend
    lc: Option<Vec<f64>>,
    alpha: Vec<f64>,
}

/// `np.exp(-0.5 * (a - b) ** 2)` (numpy's SIMD exp, see `blas::np_exp`)
fn kernel(a: f64, b: f64) -> f64 {
    let d = a - b;
    blas::np_exp(-0.5 * (d * d))
}

impl Gp {
    fn fit(x: &[f64], y: &[f64]) -> Result<Gp> {
        let n = x.len();
        if let Some(lp) = blas::exact() {
            // column-major K (symmetric)
            let mut k = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..n {
                    k[i + j * n] = kernel(x[i], x[j]);
                }
                k[j + j * n] += 1e-10;
            }
            let info = lp.potrf_lower(n, &mut k);
            if info > 0 {
                bail!("LinAlgError: {info}-th leading minor of the array is not positive definite (autoreject bayes_opt GP)");
            }
            let mut alpha = y.to_vec();
            lp.potrs_lower(n, &k, &mut alpha);
            return Ok(Gp { x: x.to_vec(), l: vec![], lc: Some(k), alpha });
        }
        let mut k = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                k[i][j] = kernel(x[i], x[j]);
            }
            k[i][i] += 1e-10;
        }
        let l = match cholesky_lower(&k) {
            Some(l) => l,
            None => bail!("LinAlgError: leading minor not positive definite (autoreject bayes_opt GP)"),
        };
        let alpha = solve_lower_t(&l, &solve_lower(&l, y));
        Ok(Gp { x: x.to_vec(), l, lc: None, alpha })
    }
    fn predict(&self, xs: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.x.len();
        let m = xs.len();
        // K_trans (m x n, C order) == K_trans.T (n x m, Fortran order) in memory
        let mut kt = vec![0.0; m * n];
        for (r, &v) in xs.iter().enumerate() {
            for (c, &xt) in self.x.iter().enumerate() {
                kt[r * n + c] = kernel(v, xt);
            }
        }
        let var_of = |sumsq: f64| (1.0 - sumsq).max(0.0).sqrt();
        if let (Some(lp), Some(lc)) = (blas::exact(), self.lc.as_ref()) {
            let mean = lp.gemv_rowmajor(m, n, &kt, &self.alpha);
            let mut v = kt;
            lp.trtrs_lower(n, m, lc, &mut v);
            let std = (0..m).map(|j| var_of(blas::einsum_colsumsq(&v[j * n..(j + 1) * n]))).collect();
            return (mean, std);
        }
        let mut mean = Vec::with_capacity(m);
        let mut std = Vec::with_capacity(m);
        for r in 0..m {
            let row = &kt[r * n..(r + 1) * n];
            let mut s = 0.0;
            for i in 0..n {
                s += row[i] * self.alpha[i];
            }
            mean.push(s);
            let vv = solve_lower(&self.l, row);
            std.push(var_of(blas::einsum_colsumsq(&vv)));
        }
        (mean, std)
    }
}

fn expected_improvement(gp: &Gp, best_y: f64, xs: &[f64]) -> Vec<f64> {
    let (y, s) = gp.predict(xs);
    y.iter()
        .zip(s.iter())
        .map(|(&yv, &sv)| {
            let z = (yv - best_y) / (sv + 1e-12);
            (yv - best_y) * ndtr(z) + sv * norm_pdf(z)
        })
        .collect()
}

/// `autoreject.bayesopt.bayes_opt(f, initial_x, all_x, expected_improvement, max_iter)`.
fn bayes_opt(f: &dyn Fn(f64) -> f64, initial_x: &[f64], all_x: &[f64], max_iter: usize, evals: &mut Vec<(f64, f64)>) -> Result<f64> {
    let mut xs = vec![];
    let mut ys = vec![];
    for &x in initial_x {
        let v = f(x);
        evals.push((x, v));
        if !v.is_infinite() {
            let v2 = f(x);
            evals.push((x, v2));
            ys.push(v2);
            xs.push(x);
        }
    }
    let i0 = argmin(&ys);
    let mut best_x = xs[i0];
    let mut best_f = ys[i0];
    for _ in 0..max_iter {
        let gp = Gp::fit(&xs, &ys)?;
        let ei = expected_improvement(&gp, best_f, all_x);
        let new_x = all_x[argmin(&ei)];
        let new_f = f(new_x);
        evals.push((new_x, new_f));
        if !new_f.is_infinite() {
            xs.push(new_x);
            ys.push(new_f);
            if new_f < best_f {
                best_f = new_f;
                best_x = new_x;
            }
        }
    }
    Ok(best_x)
}

// ----------------------------------------------------------------------------- CV splitters

/// sklearn `_approximate_mode(class_counts, n_draws, rng)`
fn approximate_mode(counts: &[usize], n_draws: usize, rng: &mut RandomState) -> Vec<usize> {
    let total: usize = counts.iter().sum();
    let cont: Vec<f64> = counts.iter().map(|&c| c as f64 / total as f64 * n_draws as f64).collect();
    let mut floored: Vec<f64> = cont.iter().map(|c| c.floor()).collect();
    let mut need = (n_draws as f64 - floored.iter().sum::<f64>()) as i64;
    if need > 0 {
        let rem: Vec<f64> = cont.iter().zip(&floored).map(|(c, f)| c - f).collect();
        let mut vals = rem.clone();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        vals.dedup();
        vals.reverse();
        for v in vals {
            let inds: Vec<usize> = (0..rem.len()).filter(|&i| rem[i] == v).collect();
            let add_now = inds.len().min(need as usize);
            let chosen = rng.choice_no_replace(&inds, add_now);
            for i in chosen {
                floored[i] += 1.0;
            }
            need -= add_now as i64;
            if need == 0 {
                break;
            }
        }
    }
    floored.iter().map(|&f| f as usize).collect()
}

/// StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=seed).split(X, y) with
/// y = [0]*n + [1]*n.
fn stratified_shuffle_split(n_per_class: usize, seed: u32) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    let n_samples = 2 * n_per_class;
    let n_test = (0.2 * n_samples as f64).ceil() as usize;
    let n_train = n_samples - n_test;
    if n_train < 2 || n_test < 2 || n_per_class < 2 {
        bail!("StratifiedShuffleSplit: not enough samples ({n_samples}) for 2 classes");
    }
    let counts = [n_per_class, n_per_class];
    let class_indices: [Vec<usize>; 2] = [(0..n_per_class).collect(), (n_per_class..n_samples).collect()];
    let mut rng = RandomState::new(seed);
    let mut out = vec![];
    for _ in 0..10 {
        let n_i = approximate_mode(&counts, n_train, &mut rng);
        let rem: Vec<usize> = counts.iter().zip(&n_i).map(|(c, n)| c - n).collect();
        let t_i = approximate_mode(&rem, n_test, &mut rng);
        let mut train = vec![];
        let mut test = vec![];
        for c in 0..2 {
            let perm = rng.permutation(counts[c]);
            let pic: Vec<usize> = perm.iter().map(|&p| class_indices[c][p]).collect();
            train.extend_from_slice(&pic[..n_i[c]]);
            test.extend_from_slice(&pic[n_i[c]..n_i[c] + t_i[c]]);
        }
        let train = rng.permute_vec(&train);
        let test = rng.permute_vec(&test);
        out.push((train, test));
    }
    Ok(out)
}

/// KFold(n_splits=10) without shuffling.
fn kfold(n: usize, k: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if k > n {
        bail!("Cannot have number of splits n_splits={k} greater than the number of samples: n_samples={n}.");
    }
    let mut out = vec![];
    let mut cur = 0;
    for f in 0..k {
        let size = n / k + if f < n % k { 1 } else { 0 };
        let test: Vec<usize> = (cur..cur + size).collect();
        let train: Vec<usize> = (0..n).filter(|i| *i < cur || *i >= cur + size).collect();
        out.push((train, test));
        cur += size;
    }
    Ok(out)
}

// ----------------------------------------------------------------------------- thresholds

/// `_thresh_cv_loss(this_data, cv, y, threshes)`; data: rows = epochs.
fn thresh_cv_loss(data: &[&[f64]], splits: &[(Vec<usize>, Vec<usize>)], threshes: &[f64]) -> Vec<f64> {
    let nt = data[0].len();
    let per_fold: Vec<Vec<f64>> = splits
        .iter()
        .map(|(train, test)| {
            let deltas_u: Vec<f64> = train.iter().map(|&i| ptp(data[i])).collect();
            let mut order: Vec<usize> = (0..train.len()).collect();
            order.sort_by(|&a, &b| deltas_u[a].partial_cmp(&deltas_u[b]).unwrap_or(std::cmp::Ordering::Equal));
            let deltas: Vec<f64> = order.iter().map(|&o| deltas_u[o]).collect();
            // median of the test epochs per time point
            let mut col = vec![0.0; test.len()];
            let median: Vec<f64> = (0..nt)
                .map(|t| {
                    for (k, &i) in test.iter().enumerate() {
                        col[k] = data[i][t];
                    }
                    np_median(&col)
                })
                .collect();
            // cumulative means and their losses
            let mut csum = vec![0.0; nt];
            let mut loss_k = Vec::with_capacity(train.len());
            let mut sq = vec![0.0; nt];
            for (k, &o) in order.iter().enumerate() {
                let row = data[train[o]];
                if k == 0 {
                    csum.copy_from_slice(row);
                } else {
                    for t in 0..nt {
                        csum[t] += row[t];
                    }
                }
                let div = (k + 1) as f64;
                for t in 0..nt {
                    let m = csum[t] / div;
                    let d = median[t] - m;
                    sq[t] = d * d;
                }
                let mut l = (np_sum(&sq) / nt as f64).sqrt();
                if l.is_nan() {
                    l = f64::INFINITY;
                }
                loss_k.push(l);
            }
            threshes
                .iter()
                .map(|&th| {
                    let n_keep = searchsorted_right(&deltas, th.max(deltas[0]));
                    loss_k[n_keep - 1]
                })
                .collect()
        })
        .collect();
    // np.mean(losses, axis=0): sequential over folds
    let nf = per_fold.len() as f64;
    (0..threshes.len())
        .map(|j| {
            let mut s = per_fold[0][j];
            for f in &per_fold[1..] {
                s += f[j];
            }
            s / nf
        })
        .collect()
}

/// `_compute_thresh(this_data, method='bayesian_optimization', cv=StratifiedShuffleSplit(...))`
fn compute_thresh(
    data: &[&[f64]],
    splits: &[(Vec<usize>, Vec<usize>)],
    evals: &mut Vec<(f64, f64)>,
    all_out: &mut Vec<f64>,
) -> Result<f64> {
    let mut all: Vec<f64> = data.iter().map(|r| ptp(r)).collect();
    all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let losses = thresh_cv_loss(data, splits, &all);
    let n = all.len();
    let mut idx: Vec<usize> = linspace_noend(0.0, n as f64, 40).iter().map(|v| *v as usize).collect();
    idx.push(n - 1);
    idx.sort();
    idx.dedup();
    let initial: Vec<f64> = idx.iter().map(|&i| all[i]).collect();
    let f = |th: f64| losses[searchsorted_right(&all, th) - 1];
    let r = bayes_opt(&f, &initial, &all, 10, evals);
    *all_out = all;
    r
}


// ----------------------------------------------------------------------------- local reject

fn get_bad_epochs(counts: &[usize], consensus: f64, n_channels: usize) -> Vec<bool> {
    let n_cons = consensus * n_channels as f64;
    let mx = counts.iter().copied().max().unwrap_or(0);
    let mut bad = vec![false; counts.len()];
    if mx as f64 >= n_cons {
        for (i, &c) in counts.iter().enumerate() {
            if c as f64 >= n_cons {
                bad[i] = true;
            }
        }
    }
    bad
}

/// labels: 0 good, 1 bad, 2 interpolated (NaN never occurs: all channels are picks).
fn get_epochs_interpolation(labels: &[Vec<u8>], peaks: &[Vec<f64>], n_interp: usize) -> Vec<Vec<u8>> {
    let mut out = labels.to_vec();
    for (e, lab) in out.iter_mut().enumerate() {
        let n_bads: usize = lab.iter().map(|&v| v as usize).sum();
        if n_bads == 0 {
            continue;
        }
        let mut mask: Vec<bool> = lab.iter().map(|&v| v == 1).collect();
        if n_bads > n_interp {
            // keep the n_interp channels with the largest peak-to-peak among those labelled 1
            let mut cand: Vec<(f64, usize)> = (0..lab.len()).filter(|&c| mask[c]).map(|c| (peaks[e][c], c)).collect();
            cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(b.1.cmp(&a.1)));
            for (r, &(_, c)) in cand.iter().enumerate() {
                if r >= n_interp {
                    mask[c] = false;
                }
            }
        }
        for c in 0..lab.len() {
            if mask[c] {
                lab[c] = 2;
            }
        }
    }
    out
}

/// AutoReject's per-epoch interpolation of the channels labelled 2 (accurate mode, EEG).
fn interpolate_bad_epochs(x: &[Vec<Vec<f64>>], labels: &[Vec<u8>], pos: &[[f64; 3]]) -> Vec<Vec<Vec<f64>>> {
    use std::collections::HashMap;
    let mut groups: Vec<(Vec<usize>, Vec<usize>)> = vec![];
    let mut gidx: HashMap<Vec<usize>, usize> = HashMap::new();
    for (e, lab) in labels.iter().enumerate() {
        let bads: Vec<usize> = (0..lab.len()).filter(|&c| lab[c] == 2).collect();
        if bads.is_empty() {
            continue;
        }
        match gidx.get(&bads) {
            Some(&g) => groups[g].1.push(e),
            None => {
                gidx.insert(bads.clone(), groups.len());
                groups.push((bads, vec![e]));
            }
        }
    }
    let mut out = x.to_vec();
    let n_ch = pos.len();
    let mats: Vec<Mat> = groups
        .par_iter()
        .map(|(bads, _)| {
            let goods: Vec<usize> = (0..n_ch).filter(|c| !bads.contains(c)).collect();
            let pg: Vec<[f64; 3]> = goods.iter().map(|&c| pos[c]).collect();
            let pb: Vec<[f64; 3]> = bads.iter().map(|&c| pos[c]).collect();
            make_interpolation_matrix(&pg, &pb)
        })
        .collect();
    for ((bads, epochs), m) in groups.iter().zip(mats.iter()) {
        let goods: Vec<usize> = (0..n_ch).filter(|c| !bads.contains(c)).collect();
        let nt = x[0][0].len();
        for &e in epochs {
            for (bi, &b) in bads.iter().enumerate() {
                let mut row = vec![0.0; nt];
                for (gi, &g) in goods.iter().enumerate() {
                    let w = m[bi][gi];
                    let src = &x[e][g];
                    for t in 0..nt {
                        row[t] += w * src[t];
                    }
                }
                out[e][b] = row;
            }
        }
    }
    out
}

/// Fit AutoReject on the fixed-length epochs of `data` (all channels EEG with positions `pos`),
/// return the reject log's `bad_epochs`.
pub fn autoreject_bad_epochs(data: &[Vec<f64>], names: &[String], pos: &[[f64; 3]], sfreq: f64, report: &mut ArReport) -> Result<Vec<bool>> {
    let n_ch = data.len();
    let n_times = data[0].len();
    // make_fixed_length_epochs(duration=2.0)
    let dur_samp = (sfreq * 2.0).round_ties_even() as usize;
    let step = sfreq * 2.0;
    if n_times < dur_samp {
        bail!("No events produced, check the values of start, stop, and duration");
    }
    let stop = n_times - dur_samp;
    let mut starts = vec![];
    let mut k = 0usize;
    loop {
        let v = k as f64 * step;
        if v >= (stop + 1) as f64 {
            break;
        }
        starts.push(v as usize);
        k += 1;
    }
    let ep_len = ((2.0 - 1.0 / sfreq) * sfreq).round_ties_even() as usize + 1;
    let n_ep = starts.len();
    if n_ep == 0 {
        bail!("not enough data for AutoReject epochs");
    }
    // _check_data: valid positions
    let all_zero = pos.iter().all(|p| p.iter().all(|v| *v == 0.0));
    let nonfinite = pos.iter().any(|p| p.iter().any(|v| !v.is_finite()));
    let near_zero = pos.iter().all(|p| p.iter().all(|v| v.abs() <= 1e-8));
    if all_zero || nonfinite || near_zero {
        bail!("Valid channel positions are needed for autoreject to work");
    }
    if n_ch < 4 {
        bail!("Too few channels. autoreject is unlikely to be effective");
    }
    let x: Vec<Vec<Vec<f64>>> = starts.iter().map(|&s| data.iter().map(|r| r[s..s + ep_len].to_vec()).collect()).collect();
    let max_interp = (n_ch - 1).min(32);
    let n_interpolate = vec![1usize, 4, max_interp];
    let consensus: Vec<f64> = crate::dsp::numeric::linspace(0.0, 1.0, 11);
    let cv = kfold(n_ep, 10)?;

    // ---- thresholds: augment with leave-one-out interpolation
    let loo: Mat = (0..n_ch)
        .into_par_iter()
        .map(|c| {
            let goods: Vec<usize> = (0..n_ch).filter(|&k| k != c).collect();
            let pg: Vec<[f64; 3]> = goods.iter().map(|&k| pos[k]).collect();
            let w = make_interpolation_matrix(&pg, &[pos[c]]);
            let mut row = vec![0.0; n_ch];
            for (gi, &g) in goods.iter().enumerate() {
                row[g] = w[0][gi];
            }
            row
        })
        .collect();
    let x_aug: Vec<Vec<Vec<f64>>> = x
        .par_iter()
        .map(|ep| {
            (0..n_ch)
                .map(|c| {
                    let mut row = vec![0.0; ep_len];
                    for k in 0..n_ch {
                        let w = loo[c][k];
                        for t in 0..ep_len {
                            row[t] += w * ep[k][t];
                        }
                    }
                    row
                })
                .collect()
        })
        .collect();
    let splits = stratified_shuffle_split(n_ep, 42)?;
    #[allow(clippy::type_complexity)]
    let th_res: Vec<Result<(f64, Vec<(f64, f64)>, Vec<f64>)>> = (0..n_ch)
        .into_par_iter()
        .map(|c| {
            let rows: Vec<&[f64]> = x.iter().map(|ep| ep[c].as_slice()).chain(x_aug.iter().map(|ep| ep[c].as_slice())).collect();
            let (mut ev, mut all) = (vec![], vec![]);
            let th = compute_thresh(&rows, &splits, &mut ev, &mut all)?;
            Ok((th, ev, all))
        })
        .collect();
    let mut threshes = vec![];
    report.bo_evals.clear();
    report.bo_all_x.clear();
    for r in th_res {
        let (t, ev, all) = r?;
        threshes.push(t);
        report.bo_evals.push(ev);
        report.bo_all_x.push(all);
    }
    drop(x_aug);

    // ---- _vote_bad_epochs
    let peaks: Vec<Vec<f64>> = x.iter().map(|ep| ep.iter().map(|r| ptp(r)).collect()).collect();
    let mut labels: Vec<Vec<u8>> = peaks.iter().map(|p| (0..n_ch).map(|c| if p[c] > threshes[c] { 1 } else { 0 }).collect()).collect();
    let counts: Vec<usize> = labels.iter().map(|l| l.iter().filter(|&&v| v == 1).count()).collect();

    // ---- _run_local_reject_cv
    let medians: Vec<Vec<Vec<f64>>> = cv
        .par_iter()
        .map(|(_, test)| {
            (0..n_ch)
                .map(|c| {
                    let mut col = vec![0.0; test.len()];
                    (0..ep_len)
                        .map(|t| {
                            for (k, &e) in test.iter().enumerate() {
                                col[k] = x[e][c][t];
                            }
                            np_median(&col)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut loss = vec![vec![vec![0.0; cv.len()]; n_interpolate.len()]; consensus.len()];
    for (jdx, &n_interp) in n_interpolate.iter().enumerate() {
        labels = get_epochs_interpolation(&labels, &peaks, n_interp);
        let x_interp = interpolate_bad_epochs(&x, &labels, pos);
        let vals: Vec<(usize, usize, f64)> = (0..cv.len())
            .into_par_iter()
            .flat_map_iter(|fold| {
                let (train, _) = &cv[fold];
                let counts_train: Vec<usize> = train.iter().map(|&e| counts[e]).collect();
                let median = &medians[fold];
                let x_interp = &x_interp;
                consensus.iter().enumerate().map(move |(idx, &cons)| {
                    if cons * n_ch as f64 <= n_interp as f64 {
                        return (idx, fold, f64::INFINITY);
                    }
                    let bad = get_bad_epochs(&counts_train, cons, n_ch);
                    let good: Vec<usize> = (0..train.len()).filter(|&i| !bad[i]).map(|i| train[i]).collect();
                    if good.is_empty() {
                        return (idx, fold, f64::INFINITY);
                    }
                    let ng = good.len() as f64;
                    let mut sq = Vec::with_capacity(n_ch * ep_len);
                    for c in 0..n_ch {
                        let mut acc = x_interp[good[0]][c].clone();
                        for &e in &good[1..] {
                            let r = &x_interp[e][c];
                            for t in 0..ep_len {
                                acc[t] += r[t];
                            }
                        }
                        for t in 0..ep_len {
                            let d = median[c][t] - acc[t] / ng;
                            sq.push(d * d);
                        }
                    }
                    let l = (np_sum(&sq) / sq.len() as f64).sqrt();
                    (idx, fold, if l.is_nan() { f64::INFINITY } else { l })
                })
            })
            .collect();
        for (idx, fold, v) in vals {
            loss[idx][jdx][fold] = v;
        }
    }
    let mean_loss: Vec<f64> = loss.iter().flat_map(|row| row.iter().map(|folds| np_sum(folds) / folds.len() as f64)).collect();
    let best = argmin(&mean_loss);
    let (best_idx, best_jdx) = (best / n_interpolate.len(), best % n_interpolate.len());
    let cons = consensus[best_idx];
    let bad_epochs = get_bad_epochs(&counts, cons, n_ch);
    *report = ArReport {
        ch_names: names.to_vec(),
        threshes,
        consensus: cons,
        n_interpolate: n_interpolate[best_jdx],
        n_interpolate_grid: n_interpolate,
        consensus_grid: consensus,
        loss,
        bad_epochs: bad_epochs.clone(),
        bo_evals: std::mem::take(&mut report.bo_evals),
        bo_all_x: std::mem::take(&mut report.bo_all_x),
    };
    Ok(bad_epochs)
}
