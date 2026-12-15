"""Run the ORIGINAL per-patient HEP worker of 6_hep_group_comparison.py on a cleaned segment
(.npy data in volts + .json with ch_names / sfreq / optional types) and dump the result plus
the intermediates the Rust port (`hep_check`) compares against.

Usage: python hep_reference_dump.py --npy X.npy --json X.json --out DIR [--pid PID]

Outputs in DIR:
  raw.pkl                  pickled mne.io.RawArray fed to _process_patient_worker
  result.json              worker result summary (None -> {"result": null}) + timing
  hep.npy / hep_times.npy / rpeaks.npy / ecg_hep.npy   worker outputs
  int_*.npy / int.json     intermediates (ECG bandpass, savgol envelope, abs peaks, inversion,
                           cleaned ECG, XQRS sig_f / sig_i / MWI peaks / learned params / detections,
                           correct_peaks output, window keep masks, flip decisions)
"""
import argparse, importlib.util, json, os, pickle, sys, time, copy
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_TYPES = {'ECG': 'ecg', 'LOC': 'misc', 'ROC': 'misc', 'LOC-ROC': 'misc', 'emg': 'emg'}


def load_hep6():
    sys.argv = ['x']
    spec = importlib.util.spec_from_file_location('hep6', os.path.join(REPO, '6_hep_group_comparison.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npy', required=True)
    ap.add_argument('--json', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pid', default='VAL-001')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import mne
    mne.set_log_level('ERROR')
    hep6 = load_hep6()
    import wfdb.processing as wp

    data = np.load(a.npy)
    meta = json.load(open(a.json))
    ch_names = meta['ch_names']
    sfreq = float(meta['sfreq'])
    types = meta.get('types') or [DEFAULT_TYPES.get(c, 'eeg') for c in ch_names]
    info = mne.create_info(ch_names, sfreq, types)
    raw = mne.io.RawArray(data, info, verbose=False)
    pkl = os.path.join(a.out, 'raw.pkl')
    with open(pkl, 'wb') as f:
        pickle.dump(raw, f)

    def save(name, arr):
        np.save(os.path.join(a.out, name + '.npy'), np.asarray(arr))

    # ---- capture keep masks + flip decisions during the real worker run
    masks = []
    orig_mask = hep6._valid_hep_window_mask

    def mask_spy(epochs, sfreq):
        m = orig_mask(epochs, sfreq)
        masks.append(np.asarray(m))
        return m
    hep6._valid_hep_window_mask = mask_spy
    flips = []
    orig_flip = hep6.should_flip_eeg_around_r_peak

    def flip_spy(trace, times, **kw):
        f, inf = orig_flip(trace, times, **kw)
        flips.append({'flip': bool(f), 'reason': inf.get('flip_reason'),
                      'min': inf.get('window_min_amp'), 'max': inf.get('window_max_amp'),
                      'valley': {k: v for k, v in inf.get('valley', {}).items() if k in ('is_clear', 'prominence', 'prominence_threshold', 'left_slope', 'right_slope')},
                      'peak': {k: v for k, v in inf.get('peak', {}).items() if k in ('is_clear', 'prominence', 'prominence_threshold', 'left_slope', 'right_slope')}})
        return f, inf
    hep6.should_flip_eeg_around_r_peak = flip_spy

    t0 = time.perf_counter()
    res = hep6._process_patient_worker((pkl, a.pid, False, 'VAL'))
    t_worker = time.perf_counter() - t0
    hep6._valid_hep_window_mask = orig_mask
    hep6.should_flip_eeg_around_r_peak = orig_flip

    summary = {'t_worker_s': t_worker, 'masks_n': len(masks), 'flips': flips}
    if res is None:
        summary['result'] = None
    else:
        (pid, hep_data, times, chn, rpeaks, ecg_hep, ecg_ch, log_msg, flipped) = res
        save('hep', hep_data if hep_data is not None else np.zeros(0))
        save('hep_times', times if times is not None else np.zeros(0))
        save('rpeaks', np.asarray(rpeaks, dtype=np.int64))
        save('ecg_hep', ecg_hep if ecg_hep is not None else np.zeros(0))
        lm = None
        if log_msg is not None:
            lm = {'total': int(log_msg['total']), 'removed': int(log_msg['removed']),
                  'perc': float(log_msg['perc']), 'perc_repr': repr(float(log_msg['perc'])), 'info': list(log_msg['info']),
                  'skipped': bool(log_msg['skipped'])}
        summary['result'] = {'hep_is_none': hep_data is None, 'ch_names': list(chn) if chn is not None else None,
                             'ecg_ch_names': list(ecg_ch) if ecg_ch is not None else None,
                             'flipped': list(flipped), 'n_rpeaks': int(len(rpeaks)), 'log_msg': lm}
    for i, m in enumerate(masks):
        save(f'int_mask{i}', m.astype(np.int64))

    # ---- intermediates (recomputed step by step on a fresh copy)
    ints = {}
    try:
        r2 = copy.deepcopy(raw)
        r2 = hep6.drop_non_eeg_channels(r2)
        d = r2.get_data() * 1e6
        ecg_i = [i for i, c in enumerate(r2.ch_names) if 'ecg' in c.lower() or 'ekg' in c.lower()][0]
        ecg = d[ecg_i]
        save('int_ecg_uv', ecg)
        bp = hep6.bandpass_ecg(np.asarray(ecg).astype(float), sfreq)
        save('int_bandpassed', bp)
        x = np.abs(bp)
        win = max(int(0.08 * sfreq), 3) | 1
        from scipy import signal
        xs = signal.savgol_filter(x, win, polyorder=2)
        save('int_smoothed', xs)
        pk = hep6.detect_rpeaks_abs(bp, sfreq)
        save('int_abs_rpeaks', np.asarray(pk, dtype=np.int64))
        inv, _ = hep6.decide_inversion_from_template(bp, pk, sfreq)
        ints['inverted'] = bool(inv)
        fixed = -ecg if inv else ecg
        clean, _ = hep6.clean_ecg_high_fidelity(np.asarray(fixed, float), sampling_rate=sfreq)
        save('int_ecg_clean', clean)
        xq = wp.XQRS(sig=clean, fs=sfreq)
        xq.detect(verbose=False)
        save('int_xqrs', np.asarray(xq.qrs_inds, dtype=np.int64))
        if hasattr(xq, 'sig_f'):
            save('int_sig_f', xq.sig_f)
            save('int_sig_i', xq.sig_i)
            save('int_peak_inds_i', np.asarray(xq.peak_inds_i, dtype=np.int64))
            ints['xqrs'] = {'learned': bool(xq.learned_init_params), 'transform_gain': float(xq.transform_gain),
                            'qrs_thr_final': float(xq.qrs_thr), 'rr_recent_final': float(xq.rr_recent),
                            'n_backsearch': len(xq.backsearch_qrs_inds)}
        if len(xq.qrs_inds) > 0:
            cp = wp.correct_peaks(clean, xq.qrs_inds, search_radius=int(0.05 * sfreq),
                                  smooth_window_size=int(0.1 * sfreq))
            save('int_corrected', np.asarray(cp, dtype=np.int64))
    except Exception as e:  # mirrors worker failures (e.g. too-short signals)
        ints['error'] = repr(e)
    summary['intermediates'] = ints
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    with open(os.path.join(a.out, 'result.json'), 'w') as f:
        json.dump(clean(summary), f, indent=1)
    print(json.dumps({'out': a.out, 'result_none': res is None, 't_worker_s': t_worker}))


if __name__ == '__main__':
    main()
