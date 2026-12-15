//! Segment-selection helpers of HEP_parquet_generation.py (verbatim ports).

use super::Stage;

/// `smooth_sleep_stages`: merge runs shorter than 3 epochs (not the first run) into the prior label.
pub fn smooth_sleep_stages(predicted: &[Stage]) -> Vec<Stage> {
    let mut s = predicted.to_vec();
    let n = s.len();
    if n > 0 {
        let mut current = s[0];
        let mut run_start = 0usize;
        for i in 1..n {
            if s[i] != current {
                let run_length = i - run_start;
                if run_length < 3 && run_start > 0 {
                    let prev = s[run_start - 1];
                    for v in &mut s[run_start..i] {
                        *v = prev;
                    }
                }
                run_start = i;
                current = s[i];
            }
        }
        let run_length = n - run_start;
        if run_length < 3 && run_start > 0 {
            let prev = s[run_start - 1];
            for v in &mut s[run_start..] {
                *v = prev;
            }
        }
    }
    s
}

/// `find_stage_epochs(preds, target_stages, bridge_gap)`. NOTE: mutates `preds` exactly like the
/// Python version (bridged gaps take the label of the epoch before the gap).
pub fn find_stage_epochs(preds: &mut [Stage], targets: &[Stage], bridge_gap: usize) -> Vec<usize> {
    let n = preds.len();
    let mut mask: Vec<bool> = preds.iter().map(|p| targets.contains(p)).collect();
    let mut i = 0usize;
    while i < n {
        if !mask[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && mask[j] {
            j += 1;
        }
        let mut k = j;
        while k < n && !mask[k] {
            k += 1;
        }
        if k < n && 0 < (k - j) && (k - j) <= bridge_gap {
            for m in j..k {
                mask[m] = true;
            }
            let fill = preds[j - 1];
            for m in j..k {
                preds[m] = fill;
            }
            i = j;
        } else {
            i = if k > i { k } else { i + 1 };
        }
    }
    (0..n).filter(|&i| mask[i]).collect()
}

/// `find_longest_stage_streak(stage_epochs, max_gap=3)` -> (start epoch, length in epochs)
pub fn find_longest_stage_streak(stage_epochs: &[usize], max_gap: usize) -> (Option<usize>, usize) {
    if stage_epochs.is_empty() {
        return (None, 0);
    }
    let mut longest_start = None;
    let mut longest_length = 0usize;
    let mut current_start = stage_epochs[0];
    let mut current_length = 1usize;
    let mut current_end = stage_epochs[0];
    for &e in &stage_epochs[1..] {
        let gap = e - current_end;
        if gap <= max_gap + 1 {
            current_length += 1;
            current_end = e;
        } else {
            if current_length > longest_length {
                longest_start = Some(current_start);
                longest_length = current_length;
            }
            current_start = e;
            current_length = 1;
            current_end = e;
        }
    }
    if current_length > longest_length {
        longest_start = Some(current_start);
        longest_length = current_length;
    }
    (longest_start, longest_length)
}

/// W-stage segments: runs of the smoothed hypnogram longer than `min_non_w_epochs`
/// (ceil(5 min / 30 s) = 10) whose label is W, as (start_sec, end_sec).
pub fn wake_segments(smooth: &[Stage], epoch_sec: i64) -> Vec<(i64, i64)> {
    let min_non_w_epochs = ((5.0 * 60.0) / epoch_sec as f64).ceil() as usize;
    let mut runs: Vec<(Stage, usize, usize)> = Vec::new();
    if !smooth.is_empty() {
        let (mut cur, mut start, mut len) = (smooth[0], 0usize, 1usize);
        for (i, &s) in smooth.iter().enumerate().skip(1) {
            if s == cur {
                len += 1;
            } else {
                runs.push((cur, start, len));
                cur = s;
                start = i;
                len = 1;
            }
        }
        runs.push((cur, start, len));
    }
    runs.into_iter()
        .filter(|r| r.2 > min_non_w_epochs && r.0 == Stage::W)
        .map(|r| (r.1 as i64 * epoch_sec, (r.1 + r.2) as i64 * epoch_sec))
        .collect()
}
