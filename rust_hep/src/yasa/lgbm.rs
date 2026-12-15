//! LightGBM text-model parser and tree inference (numerical splits only), reproducing
//! `LGBMClassifier.predict_proba` / `predict` for the YASA multiclass models.
//!
//! * `Tree::NumericalDecision`: NaN -> 0.0 unless missing_type == NaN; missing_type Zero/NaN
//!   routes by the default_left bit; otherwise `fval <= threshold` goes left.
//! * Dense rows are fed like `RowFunctionFromDenseMatric`: |v| <= kZeroThreshold (1e-35f) -> 0.
//! * Raw scores: `output[k] += tree[i * num_tree_per_iteration + k]` in iteration order.
//! * Multiclass `ConvertOutput` = `Common::Softmax` (max-subtracted exp, sequential sum).

use anyhow::{anyhow, bail, Context, Result};

const K_ZERO_THRESHOLD: f64 = 1e-35f32 as f64;
const CATEGORICAL_MASK: u8 = 1;
const DEFAULT_LEFT_MASK: u8 = 2;

#[derive(Clone, Debug)]
pub struct Tree {
    split_feature: Vec<usize>,
    threshold: Vec<f64>,
    decision_type: Vec<u8>,
    left_child: Vec<i32>,
    right_child: Vec<i32>,
    leaf_value: Vec<f64>,
}

impl Tree {
    #[inline]
    fn numerical_decision(&self, mut fval: f64, node: usize) -> i32 {
        let dt = self.decision_type[node];
        let missing_type = (dt >> 2) & 3;
        if fval.is_nan() && missing_type != 2 {
            fval = 0.0;
        }
        let is_zero = fval >= -K_ZERO_THRESHOLD && fval <= K_ZERO_THRESHOLD;
        if (missing_type == 1 && is_zero) || (missing_type == 2 && fval.is_nan()) {
            if dt & DEFAULT_LEFT_MASK != 0 {
                self.left_child[node]
            } else {
                self.right_child[node]
            }
        } else if fval <= self.threshold[node] {
            self.left_child[node]
        } else {
            self.right_child[node]
        }
    }

    #[inline]
    pub fn predict(&self, x: &[f64]) -> f64 {
        if self.split_feature.is_empty() {
            return self.leaf_value[0];
        }
        let mut node: i32 = 0;
        while node >= 0 {
            let n = node as usize;
            node = self.numerical_decision(x[self.split_feature[n]], n);
        }
        self.leaf_value[(!node) as usize]
    }
}

#[derive(Clone, Debug)]
pub struct Booster {
    pub num_class: usize,
    pub num_tree_per_iteration: usize,
    pub feature_names: Vec<String>,
    pub trees: Vec<Tree>,
}

fn parse_vec<T: std::str::FromStr>(s: &str, key: &str) -> Result<Vec<T>> {
    s.split_ascii_whitespace()
        .map(|t| t.parse::<T>().map_err(|_| anyhow!("bad value {t:?} in {key}")))
        .collect()
}

impl Booster {
    /// Parse `Booster.model_to_string()` output.
    pub fn from_text(text: &str) -> Result<Booster> {
        let mut lines = text.lines().peekable();
        let mut num_class = None;
        let mut ntpi = None;
        let mut feature_names = Vec::new();
        // header
        while let Some(l) = lines.peek() {
            if l.starts_with("Tree=") {
                break;
            }
            let l = lines.next().unwrap();
            if let Some(v) = l.strip_prefix("num_class=") {
                num_class = Some(v.trim().parse::<usize>()?);
            } else if let Some(v) = l.strip_prefix("num_tree_per_iteration=") {
                ntpi = Some(v.trim().parse::<usize>()?);
            } else if let Some(v) = l.strip_prefix("feature_names=") {
                feature_names = v.split_ascii_whitespace().map(|s| s.to_string()).collect();
            }
        }
        let num_class = num_class.context("num_class missing")?;
        let num_tree_per_iteration = ntpi.context("num_tree_per_iteration missing")?;
        let mut trees = Vec::new();
        while let Some(l) = lines.next() {
            if l.starts_with("end of trees") {
                break;
            }
            if !l.starts_with("Tree=") {
                continue;
            }
            let mut num_leaves = 0usize;
            let (mut sf, mut th, mut dt, mut lc, mut rc, mut lv) = (vec![], vec![], vec![], vec![], vec![], vec![]);
            for l in lines.by_ref() {
                if l.is_empty() {
                    break;
                }
                let (k, v) = match l.split_once('=') {
                    Some(kv) => kv,
                    None => continue,
                };
                match k {
                    "num_leaves" => num_leaves = v.trim().parse()?,
                    "num_cat" => {
                        if v.trim() != "0" {
                            bail!("categorical splits are not supported (num_cat={v})");
                        }
                    }
                    "is_linear" => {
                        if v.trim() != "0" {
                            bail!("linear trees are not supported");
                        }
                    }
                    "split_feature" => sf = parse_vec::<usize>(v, k)?,
                    "threshold" => th = parse_vec::<f64>(v, k)?,
                    "decision_type" => dt = parse_vec::<u8>(v, k)?,
                    "left_child" => lc = parse_vec::<i32>(v, k)?,
                    "right_child" => rc = parse_vec::<i32>(v, k)?,
                    "leaf_value" => lv = parse_vec::<f64>(v, k)?,
                    _ => {}
                }
            }
            if num_leaves > 1 {
                let n = num_leaves - 1;
                if sf.len() != n || th.len() != n || dt.len() != n || lc.len() != n || rc.len() != n {
                    bail!("inconsistent tree {} arrays", trees.len());
                }
                if dt.iter().any(|d| d & CATEGORICAL_MASK != 0) {
                    bail!("categorical decision_type in tree {}", trees.len());
                }
            } else {
                sf.clear();
            }
            if lv.len() != num_leaves.max(1) {
                bail!("leaf_value count mismatch in tree {}", trees.len());
            }
            trees.push(Tree { split_feature: sf, threshold: th, decision_type: dt, left_child: lc, right_child: rc, leaf_value: lv });
        }
        if trees.len() % num_tree_per_iteration != 0 {
            bail!("number of trees not a multiple of num_tree_per_iteration");
        }
        Ok(Booster { num_class, num_tree_per_iteration, feature_names, trees })
    }

    /// Raw scores for one dense row (already in model feature order).
    pub fn predict_raw(&self, row: &[f64]) -> Vec<f64> {
        let x: Vec<f64> = row.iter().map(|&v| if v.abs() > K_ZERO_THRESHOLD || v.is_nan() { v } else { 0.0 }).collect();
        let k_n = self.num_tree_per_iteration;
        let mut out = vec![0.0f64; k_n];
        for it in self.trees.chunks(k_n) {
            for k in 0..k_n {
                out[k] += it[k].predict(&x);
            }
        }
        out
    }

    /// `predict(raw_score=False)` for a multiclass softmax model.
    pub fn predict_proba(&self, row: &[f64]) -> Vec<f64> {
        softmax(&self.predict_raw(row))
    }
}

/// LightGBM `Common::Softmax`.
pub fn softmax(input: &[f64]) -> Vec<f64> {
    let mut wmax = input[0];
    for &v in &input[1..] {
        wmax = v.max(wmax);
    }
    let mut out = vec![0.0; input.len()];
    let mut wsum = 0.0f64;
    for i in 0..input.len() {
        out[i] = (input[i] - wmax).exp();
        wsum += out[i];
    }
    for v in out.iter_mut() {
        *v /= wsum;
    }
    out
}
