//! Port of `utils.eeg_utils.compute_network_features` (coherence graph metrics).
//!
//! Python reference (numpy 2.x, scipy 1.18, networkx 3.7):
//!
//! * For every channel pair: `scipy.signal.coherence(x, y, fs=int(sfreq), window=windows.hann(w),
//!   nperseg=w, noverlap=w//2)` with `w = min(int(sfreq), 512)`, then the mean of the finite `Cxy`
//!   values inside `[fmin, fmax]`, clipped to [0, 1]. Pairs where either channel has
//!   `np.std < 1e-10` or `np.allclose(x, y, atol=1e-10)` get 0. If `coherence` raises (only when the
//!   window is longer than the signal) `|np.corrcoef(x, y)[0, 1]|` is used.
//! * Binarisation: the `int(0.2 * n(n-1)/2)`-th largest upper-triangle value is the threshold
//!   (`np.sort(triu)[-n_edges]`, or 0 if `n_edges == 0`), `coh >= thr`, zero diagonal.
//! * `nx.transitivity`, `nx.global_efficiency`, `nx.degree_pearson_correlation_coefficient` and
//!   `nx.community.modularity(G, nx.community.label_propagation_communities(G))` on
//!   `nx.from_numpy_array(binarized)`; non-finite results and exceptions become 0.
//!
//! Bit-level details reproduced:
//!
//! * scipy's `_spectral_helper`: per-segment `detrend='constant'` (pairwise mean of the contiguous
//!   segment), `win * (x - mean)`, pocketfft `rfft`, `conj(X) * Y` with numpy's FMA complex multiply,
//!   `*= scale`, interior bins `*= 2`, then `.mean(axis=-1)` over the segment axis -- which numpy
//!   evaluates as a *sequential* accumulation (the reduced axis is not the contiguous one) followed
//!   by `/ nseg` for the real PSD and by the complex division `sum / (nseg + 0j)`, i.e.
//!   `sum * (1 / nseg)`, for the cross spectrum. `np.abs` is numpy's SIMD complex absolute (see [`np_cabs`]), `**2` is `x * x`.
//! * The spectra of each channel (and its PSD) depend only on that channel, so they are computed once
//!   per window and shared by all pairs and all bands; Python recomputes them 3 x 5 x (n-1) times.
//!   The operations and their order are the same, so the bits are the same.
//! * networkx: `from_numpy_array` inserts edges in row-major order of `A.nonzero()`, so every
//!   adjacency dict iterates neighbours in ascending order; BFS (`_single_shortest_path_length`)
//!   order therefore matches a BFS over sorted neighbour lists, which fixes the summation order of
//!   `global_efficiency` (a plain `+=` loop).
//! * `degree_pearson_correlation_coefficient`: `node_degree_xy` iterates `set(G)` (small ints in a
//!   set iterate in ascending order) and each node's edges in adjacency order, then
//!   `scipy.stats.pearsonr` (pairwise means, `xmax * norm(xm / xmax)`, `sum(xm/normxm * ym/normym)`,
//!   clip, NaN for constant input).
//! * Label propagation: `greedy_color(strategy='largest_first')` is `sorted(G, key=degree,
//!   reverse=True)` (stable), colours are first used in ascending order so `coloring.items()` visits
//!   colours 0, 1, 2, ...; the iteration order *inside* a colour class (a Python set) does not
//!   matter because nodes of one colour are pairwise non-adjacent, so updating one cannot change the
//!   neighbour labels of another. `_most_frequent_labels` / Prec-Max (`max(high_labels)`) only use
//!   set membership and max, so no hash order leaks into the result. The communities come out in
//!   order of the first node (by index) carrying each label (`defaultdict` insertion order).
//! * `modularity`: integer degree sums, `L_c / m - out * in * norm` per community, summed with the
//!   builtin `sum`, which since CPython 3.12 uses Neumaier compensated summation for floats.

use crate::dsp::fft::rfft;
use crate::dsp::numeric::{np_mean, np_std, np_sum};
use crate::dsp::windows::get_window;
use crate::yasa::npcomplex::{abs2, mul as cmul};
use rustfft::num_complex::Complex64;

// ============================================================================ coherence

/// Precomputed `scipy.signal.coherence` setup for one segment length / sampling rate.
#[derive(Clone, Debug)]
pub struct CohSetup {
    pub fs: f64,
    pub nperseg: usize,
    pub noverlap: usize,
    pub win: Vec<f64>,
    pub scale: f64,
    pub freqs: Vec<f64>,
}

impl CohSetup {
    /// `fs` is the integer sampling rate used by Python (`int(sfreq)`).
    pub fn new(fs_int: i64) -> CohSetup {
        let nperseg = (fs_int.min(512)).max(0) as usize;
        let noverlap = nperseg / 2;
        let win = if nperseg == 0 { vec![] } else { get_window("hann", nperseg, false) };
        let fs = fs_int as f64;
        let w2: Vec<f64> = win.iter().map(|w| w * w).collect();
        let scale = 1.0 / (fs * np_sum(&w2));
        let nf = nperseg / 2 + 1;
        // scipy.fft.rfftfreq(n, d=1/fs): arange(N) * (1.0 / (n * d))
        let d = 1.0 / fs;
        let val = 1.0 / (nperseg as f64 * d);
        let freqs = (0..nf).map(|k| k as f64 * val).collect();
        CohSetup { fs, nperseg, noverlap, win, scale, freqs }
    }
    pub fn nfreq(&self) -> usize {
        self.nperseg / 2 + 1
    }
}

/// Per-channel quantities of one window: `np.std`, the windowed segment spectra and the Welch PSD.
#[derive(Clone, Debug)]
pub struct ChannelSpec {
    pub std: f64,
    /// `None` when the window is shorter than `nperseg` (scipy raises -> corrcoef fallback).
    pub segs: Option<Vec<Vec<Complex64>>>,
    pub pxx: Vec<f64>,
}

/// `_fft_helper` for one channel (detrend, window, rfft) and `welch` (`(conj(X)*X).real`, scale,
/// one-sided doubling, sequential mean over segments).
pub fn channel_spec(x: &[f64], st: &CohSetup) -> ChannelSpec {
    let std = np_std(x, 0);
    let n = x.len();
    let nps = st.nperseg;
    if nps == 0 || n < nps {
        return ChannelSpec { std, segs: None, pxx: vec![] };
    }
    let step = nps - st.noverlap;
    let nseg = (n - nps) / step + 1;
    let nf = st.nfreq();
    let mut segs = Vec::with_capacity(nseg);
    let mut buf = vec![0.0; nps];
    let mut acc = vec![0.0; nf];
    for s in 0..nseg {
        let chunk = &x[s * step..s * step + nps];
        let m = np_mean(chunk);
        for i in 0..nps {
            buf[i] = st.win[i] * (chunk[i] - m);
        }
        let xf = rfft(&buf, nps);
        for f in 0..nf {
            let mut p = abs2(xf[f]) * st.scale;
            if f > 0 && (nps % 2 == 1 || f < nf - 1) {
                p *= 2.0;
            }
            acc[f] = if s == 0 { p } else { acc[f] + p };
        }
        segs.push(xf);
    }
    let pxx = acc.iter().map(|v| v / nseg as f64).collect();
    ChannelSpec { std, segs: Some(segs), pxx }
}

/// `Cxy = np.abs(Pxy)**2 / Pxx / Pyy` for a pair whose spectra are available.
pub fn coherence_from_specs(a: &ChannelSpec, b: &ChannelSpec, st: &CohSetup) -> Vec<f64> {
    let sa = a.segs.as_ref().unwrap();
    let sb = b.segs.as_ref().unwrap();
    let nseg = sa.len();
    let nf = st.nfreq();
    let nps = st.nperseg;
    let mut re = vec![0.0; nf];
    let mut im = vec![0.0; nf];
    for s in 0..nseg {
        let (xa, xb) = (&sa[s], &sb[s]);
        for f in 0..nf {
            let c = cmul(xa[f].conj(), xb[f]);
            // result *= scale (complex * (scale + 0j)): exact component scaling
            let (mut r, mut i) = (c.re * st.scale, c.im * st.scale);
            if f > 0 && (nps % 2 == 1 || f < nf - 1) {
                r *= 2.0;
                i *= 2.0;
            }
            if s == 0 {
                re[f] = r;
                im[f] = i;
            } else {
                re[f] += r;
                im[f] += i;
            }
        }
    }
    // complex mean: sum / (nseg + 0j) -> numpy Smith division: (re + im*0) * (1/nseg)
    let scl = 1.0 / (nseg as f64 + 0.0 * 0.0);
    (0..nf)
        .map(|f| {
            let pr = (re[f] + im[f] * 0.0) * scl;
            let pi = (im[f] - re[f] * 0.0) * scl;
            let h = np_cabs(pr, pi);
            h * h / a.pxx[f] / b.pxx[f]
        })
        .collect()
}

/// numpy 2.x SIMD `np.abs` of a complex128 array (AVX-512 loop): `max * sqrt(fma(r, r, 1))` with
/// `r = min / max` (this is not `hypot`; it differs in ~35% of cases by 1 ulp).
pub fn np_cabs(re: f64, im: f64) -> f64 {
    let (a, b) = (re.abs(), im.abs());
    if a.is_nan() || b.is_nan() {
        return if a.is_infinite() || b.is_infinite() { f64::INFINITY } else { f64::NAN };
    }
    let (mx, mn) = if a >= b { (a, b) } else { (b, a) };
    if mx == 0.0 {
        return 0.0;
    }
    if mx.is_infinite() {
        return f64::INFINITY;
    }
    let r = mn / mx;
    mx * r.mul_add(r, 1.0).sqrt()
}

/// `np.allclose(x, y, rtol=1e-5, atol=1e-10)` (finite inputs).
fn allclose(x: &[f64], y: &[f64], atol: f64) -> bool {
    let rtol = 1e-5;
    x.iter().zip(y).all(|(&a, &b)| ((a - b).abs() <= atol + rtol * b.abs() && b.is_finite()) || a == b)
}

/// `np.corrcoef(x, y)[0, 1]` (fallback path; not bit-exact with numpy's BLAS dot, never reached by
/// the brain-heart windows because the window is always longer than `nperseg`).
fn corrcoef(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return f64::NAN;
    }
    let mx = np_mean(x);
    let my = np_mean(y);
    let xm: Vec<f64> = x.iter().map(|v| v - mx).collect();
    let ym: Vec<f64> = y.iter().map(|v| v - my).collect();
    let dot = |a: &[f64], b: &[f64]| crate::hep::npops::ddot(a, b);
    let d = (n - 1) as f64;
    let cxx = dot(&xm, &xm) / d;
    let cyy = dot(&ym, &ym) / d;
    let cxy = dot(&xm, &ym) / d;
    let r = cxy / cxx.sqrt() / cyy.sqrt();
    r.clamp(-1.0, 1.0)
}

/// Full-band information for one pair, shared by all frequency bands.
#[derive(Clone, Debug)]
pub enum PairCoh {
    /// skipped (zero variance / allclose): coherence 0 in every band
    Zero,
    /// `coherence` raised: |corrcoef| (or 0 if not finite) in every band
    Fallback(f64),
    /// `Cxy` over `CohSetup::freqs`
    Cxy(Vec<f64>),
}

/// Pairwise full-band coherence of all channel pairs (`combinations(range(n), 2)` order).
/// `data` rows must already be finite (`np.nan_to_num` applied by the caller when needed).
pub fn pair_coherences(data: &[&[f64]], specs: &[ChannelSpec], st: &CohSetup) -> Vec<PairCoh> {
    let n = data.len();
    let mut out = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            if specs[i].std < 1e-10 || specs[j].std < 1e-10 || allclose(data[i], data[j], 1e-10) {
                out.push(PairCoh::Zero);
                continue;
            }
            if specs[i].segs.is_none() || specs[j].segs.is_none() {
                let c = corrcoef(data[i], data[j]);
                out.push(PairCoh::Fallback(if c.is_finite() { c.abs() } else { 0.0 }));
                continue;
            }
            out.push(PairCoh::Cxy(coherence_from_specs(&specs[i], &specs[j], st)));
        }
    }
    out
}

/// Band mean of one pair's coherence (mask, finite filter, `np.mean`, `np.clip(0, 1)`).
pub fn band_value(pc: &PairCoh, freqs: &[f64], band: (f64, f64)) -> f64 {
    match pc {
        PairCoh::Zero => 0.0,
        PairCoh::Fallback(v) => *v,
        PairCoh::Cxy(c) => {
            let sel: Vec<f64> = freqs
                .iter()
                .zip(c)
                .filter(|(f, v)| **f >= band.0 && **f <= band.1 && v.is_finite())
                .map(|(_, v)| *v)
                .collect();
            if sel.is_empty() {
                0.0
            } else {
                let m = np_mean(&sel);
                // np.clip(m, 0, 1) (NaN propagates; cannot occur for finite values)
                if m.is_nan() { m } else { m.max(0.0).min(1.0) }
            }
        }
    }
}

/// Coherence matrix (`n x n`, zero diagonal) for one band.
pub fn coh_matrix(n: usize, pcs: &[PairCoh], freqs: &[f64], band: (f64, f64)) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; n]; n];
    let mut k = 0;
    for i in 0..n {
        for j in i + 1..n {
            let v = band_value(&pcs[k], freqs, band);
            m[i][j] = v;
            m[j][i] = v;
            k += 1;
        }
    }
    m
}

// ============================================================================ binarisation

/// Density thresholding + binarisation; returns the adjacency matrix.
pub fn binarize(coh: &[Vec<f64>], density: f64) -> Vec<Vec<bool>> {
    let n = coh.len();
    let n_possible = (n * (n - 1)) as f64 / 2.0;
    let n_edges = (density * n_possible) as i64; // int() truncation
    let mut triu = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            triu.push(coh[i][j]);
        }
    }
    let thresh = if n_edges > 0 {
        let mut s = triu.clone();
        // np.sort: NaN last (never present here)
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan())));
        s[s.len() - n_edges as usize]
    } else {
        0.0
    };
    let mut adj = vec![vec![false; n]; n];
    for i in 0..n {
        for j in 0..n {
            adj[i][j] = i != j && coh[i][j] >= thresh;
        }
    }
    adj
}

// ============================================================================ graph

/// Simple undirected graph with ascending neighbour lists (networkx `from_numpy_array` order).
#[derive(Clone, Debug)]
pub struct Graph {
    pub nbrs: Vec<Vec<usize>>,
}

impl Graph {
    pub fn from_adj(adj: &[Vec<bool>]) -> Graph {
        let n = adj.len();
        let nbrs = (0..n).map(|i| (0..n).filter(|&j| j != i && (adj[i][j] || adj[j][i])).collect()).collect();
        Graph { nbrs }
    }
    pub fn n(&self) -> usize {
        self.nbrs.len()
    }
    pub fn degree(&self, v: usize) -> usize {
        self.nbrs[v].len()
    }
    fn has_edge(&self, u: usize, v: usize) -> bool {
        self.nbrs[u].binary_search(&v).is_ok()
    }
}

/// `nx.transitivity(G)`
pub fn transitivity(g: &Graph) -> f64 {
    if g.n() == 0 {
        return 0.0;
    }
    let mut triangles: u64 = 0;
    let mut contri: u64 = 0;
    for v in 0..g.n() {
        let vs = &g.nbrs[v];
        let d = vs.len() as u64;
        for &w in vs {
            triangles += vs.iter().filter(|&&u| g.has_edge(w, u)).count() as u64;
        }
        contri += d * d.saturating_sub(1);
    }
    if triangles == 0 {
        0.0
    } else {
        triangles as f64 / contri as f64
    }
}

/// `nx.global_efficiency(G)`
pub fn global_efficiency(g: &Graph) -> f64 {
    let n = g.n();
    let denom = n * n.saturating_sub(1);
    if denom == 0 {
        return 0.0;
    }
    let mut g_eff = 0.0f64;
    let mut seen = vec![false; n];
    for src in 0..n {
        seen.iter_mut().for_each(|s| *s = false);
        seen[src] = true;
        let mut nseen = 1;
        let mut next = vec![src];
        let mut level = 0usize;
        'bfs: while !next.is_empty() {
            level += 1;
            let this = std::mem::take(&mut next);
            for &v in &this {
                for &w in &g.nbrs[v] {
                    if !seen[w] {
                        seen[w] = true;
                        nseen += 1;
                        next.push(w);
                        g_eff += 1.0 / level as f64;
                    }
                }
                if nseen == n {
                    break 'bfs;
                }
            }
        }
    }
    g_eff / denom as f64
}

/// `scipy.stats.pearsonr(x, y)[0]` (float64 inputs; NaN for constant input).
pub fn pearsonr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let const_x = x.iter().all(|&v| v == x[0]);
    let const_y = y.iter().all(|&v| v == y[0]);
    let xmean = np_sum(x) / n as f64;
    let ymean = np_sum(y) / n as f64;
    let xm: Vec<f64> = x.iter().map(|v| v - xmean).collect();
    let ym: Vec<f64> = y.iter().map(|v| v - ymean).collect();
    let amax = |v: &[f64]| v.iter().fold(f64::NEG_INFINITY, |m, &a| if a.abs() > m || a.is_nan() { a.abs() } else { m });
    let xmax = amax(&xm);
    let ymax = amax(&ym);
    let norm = |v: &[f64], mx: f64| {
        let sq: Vec<f64> = v.iter().map(|a| {
            let t = a / mx;
            t * t
        }).collect();
        mx * np_sum(&sq).sqrt()
    };
    let normxm = norm(&xm, xmax);
    let normym = norm(&ym, ymax);
    let terms: Vec<f64> = (0..n).map(|i| xm[i] / normxm * ym[i] / normym).collect();
    let mut r = np_sum(&terms);
    if !r.is_nan() {
        r = r.max(-1.0).min(1.0);
    }
    if const_x || const_y {
        r = f64::NAN;
    }
    if n == 2 {
        r = r.round_ties_even();
    }
    r
}

/// `nx.degree_pearson_correlation_coefficient(G)` (NaN when fewer than 2 (x, y) pairs).
pub fn degree_assortativity(g: &Graph) -> f64 {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for u in 0..g.n() {
        let du = g.degree(u) as f64;
        for &v in &g.nbrs[u] {
            xs.push(du);
            ys.push(g.degree(v) as f64);
        }
    }
    if xs.len() < 2 {
        return f64::NAN;
    }
    pearsonr(&xs, &ys)
}

/// `nx.community.label_propagation_communities(G)` as a list of communities (each a sorted node
/// list), in networkx's output order. `None` if the propagation did not converge within
/// `max_rounds` (networkx would loop forever).
pub fn label_propagation(g: &Graph, max_rounds: usize) -> Option<Vec<Vec<usize>>> {
    let n = g.n();
    if n == 0 {
        return Some(vec![]);
    }
    // greedy_color(strategy='largest_first')
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| g.degree(b).cmp(&g.degree(a))); // stable, descending
    let mut color = vec![usize::MAX; n];
    let mut ncolors = 0;
    for &u in &order {
        let used: Vec<usize> = g.nbrs[u].iter().filter(|&&v| color[v] != usize::MAX).map(|&v| color[v]).collect();
        let mut c = 0;
        while used.contains(&c) {
            c += 1;
        }
        color[u] = c;
        ncolors = ncolors.max(c + 1);
    }
    let mut classes: Vec<Vec<usize>> = vec![vec![]; ncolors];
    for &u in &order {
        classes[color[u]].push(u);
    }
    let mut label: Vec<usize> = (0..n).collect();
    // most frequent neighbour labels (set semantics: sorted unique list)
    let most_frequent = |v: usize, label: &[usize], cnt: &mut Vec<usize>| -> Vec<usize> {
        if g.nbrs[v].is_empty() {
            return vec![label[v]];
        }
        for &q in &g.nbrs[v] {
            cnt[label[q]] += 1;
        }
        let maxf = g.nbrs[v].iter().map(|&q| cnt[label[q]]).max().unwrap();
        let mut high: Vec<usize> = g.nbrs[v].iter().map(|&q| label[q]).filter(|&l| cnt[l] == maxf).collect();
        for &q in &g.nbrs[v] {
            cnt[label[q]] = 0;
        }
        high.sort_unstable();
        high.dedup();
        high
    };
    let mut cnt = vec![0usize; n];
    let complete = |label: &[usize], cnt: &mut Vec<usize>| -> bool {
        (0..n).filter(|&v| !g.nbrs[v].is_empty()).all(|v| most_frequent(v, label, cnt).contains(&label[v]))
    };
    let mut rounds = 0;
    while !complete(&label, &mut cnt) {
        rounds += 1;
        if rounds > max_rounds {
            return None;
        }
        for class in &classes {
            for &v in class {
                let high = most_frequent(v, &label, &mut cnt);
                if high.len() == 1 {
                    label[v] = high[0];
                } else if high.len() > 1 && !high.contains(&label[v]) {
                    label[v] = *high.last().unwrap();
                }
            }
        }
    }
    // clusters = defaultdict(set) filled in node order -> first-appearance order of labels
    let mut order_labels: Vec<usize> = Vec::new();
    let mut comms: Vec<Vec<usize>> = Vec::new();
    for v in 0..n {
        match order_labels.iter().position(|&l| l == label[v]) {
            Some(k) => comms[k].push(v),
            None => {
                order_labels.push(label[v]);
                comms.push(vec![v]);
            }
        }
    }
    Some(comms)
}

/// CPython >= 3.12 builtin `sum()` over Python floats, starting from the int 0
/// (Neumaier compensated summation).
pub fn py_fsum_builtin(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0; // int 0
    }
    let mut f = 0.0 + xs[0];
    let mut c = 0.0f64;
    for &x in &xs[1..] {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// `nx.community.modularity(G, communities)` (unweighted: every edge weight is the int 1).
pub fn modularity(g: &Graph, comms: &[Vec<usize>]) -> f64 {
    let deg: Vec<u64> = (0..g.n()).map(|v| g.degree(v) as u64).collect();
    let deg_sum: u64 = deg.iter().sum();
    if deg_sum == 0 {
        return 0.0; // m == 0 -> int 0
    }
    let m = deg_sum as f64 / 2.0;
    let norm = 1.0 / (deg_sum * deg_sum) as f64;
    let mut inside = vec![false; g.n()];
    let contribs: Vec<f64> = comms
        .iter()
        .map(|c| {
            for &u in c {
                inside[u] = true;
            }
            let mut l_c: u64 = 0;
            for &u in c {
                for &v in &g.nbrs[u] {
                    if inside[v] && v > u {
                        l_c += 1;
                    }
                }
            }
            let s: u64 = c.iter().map(|&u| deg[u]).sum();
            for &u in c {
                inside[u] = false;
            }
            l_c as f64 / m - (s * s) as f64 * norm
        })
        .collect();
    py_fsum_builtin(&contribs)
}

/// Graph metrics of one binarised matrix: (efficiency, clustering, assortativity, modularity),
/// each mapped to 0 when not finite (or when networkx would raise).
pub fn graph_metrics(adj: &[Vec<bool>]) -> (f64, f64, f64, f64) {
    let g = Graph::from_adj(adj);
    let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
    let clustering = fin(transitivity(&g));
    let efficiency = fin(global_efficiency(&g));
    let assortativity = fin(degree_assortativity(&g));
    let modularity = match label_propagation(&g, 100_000) {
        Some(c) => fin(modularity(&g, &c)),
        None => 0.0,
    };
    (efficiency, clustering, assortativity, modularity)
}

// ============================================================================ public API

/// Replace non-finite values by 0 (`np.nan_to_num(nan=0, posinf=0, neginf=0)`) when any is present.
pub fn finite_rows(data: &[&[f64]]) -> Option<Vec<Vec<f64>>> {
    if data.iter().all(|r| r.iter().all(|v| v.is_finite())) {
        return None;
    }
    Some(data.iter().map(|r| r.iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect()).collect())
}

/// Network features of several bands of one window, sharing the spectra across pairs and bands.
/// Returns one `(efficiency, clustering, assortativity, modularity)` tuple per band.
pub fn network_features_multi(data: &[&[f64]], sfreq: f64, bands: &[(f64, f64)], density: f64) -> Vec<(f64, f64, f64, f64)> {
    let n = data.len();
    if n < 2 {
        return vec![(0.0, 0.0, 0.0, 0.0); bands.len()];
    }
    let fixed = finite_rows(data);
    let rows: Vec<&[f64]> = match &fixed {
        Some(f) => f.iter().map(|r| r.as_slice()).collect(),
        None => data.to_vec(),
    };
    let st = CohSetup::new(sfreq as i64);
    let specs: Vec<ChannelSpec> = rows.iter().map(|r| channel_spec(r, &st)).collect();
    let pcs = pair_coherences(&rows, &specs, &st);
    bands
        .iter()
        .map(|&b| {
            let coh = coh_matrix(n, &pcs, &st.freqs, b);
            graph_metrics(&binarize(&coh, density))
        })
        .collect()
}

/// `compute_network_features(eeg_data, sfreq, freq_band, threshold_density)`:
/// returns `(efficiency, clustering, assortativity, modularity)` in Python's return order.
pub fn compute_network_features(data: &[Vec<f64>], sfreq: f64, band: (f64, f64), density: f64) -> (f64, f64, f64, f64) {
    let rows: Vec<&[f64]> = data.iter().map(|r| r.as_slice()).collect();
    network_features_multi(&rows, sfreq, &[band], density)[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(n: usize, edges: &[(usize, usize)]) -> Graph {
        let mut adj = vec![vec![false; n]; n];
        for &(u, v) in edges {
            adj[u][v] = true;
            adj[v][u] = true;
        }
        Graph::from_adj(&adj)
    }

    #[test]
    fn complete_graph() {
        let n = 5;
        let e: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
        let g = graph(n, &e);
        assert_eq!(transitivity(&g), 1.0);
        assert_eq!(global_efficiency(&g), 1.0);
        assert!(degree_assortativity(&g).is_nan());
        let c = label_propagation(&g, 1000).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(modularity(&g, &c), 0.0);
    }

    #[test]
    fn empty_graph() {
        let g = graph(4, &[]);
        assert_eq!(transitivity(&g), 0.0);
        assert_eq!(global_efficiency(&g), 0.0);
        assert!(degree_assortativity(&g).is_nan());
        assert_eq!(modularity(&g, &label_propagation(&g, 10).unwrap()), 0.0);
    }

    #[test]
    fn neumaier() {
        assert_eq!(py_fsum_builtin(&[1e100, 1.0, -1e100]), 1.0);
    }
}
