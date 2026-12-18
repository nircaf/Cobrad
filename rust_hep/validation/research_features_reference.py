"""Reference values for the Rust research feature families (src/features/*), computed with the
standard Python libraries, dumped as JSON for `research_check` (src/bin/research_check.rs).

Usage:
  python research_features_reference.py hrv RPEAKS.npy OUT.json [--sfreq 256]
      neurokit2.hrv_time / hrv_frequency / hrv_nonlinear on the R-peak indices, plus the
      interpolated RR series of intervals_process (first/last 2000 samples + length).
  python research_features_reference.py hypno PY_DUMP_DIR OUT.json [--stage light_sleep]
      yasa.sleep_statistics(hypno, sf_hyp=1/30) on yasa_preds_<el>.npy for every electrode, and on
      the bridged (find_stage_epochs, bridge_gap=6) and smoothed (smooth_sleep_stages) versions;
      the two pipeline helpers are taken verbatim from HEP_parquet_generation.py (AST-extracted).
  python research_features_reference.py bandpower SEGMENT.parquet OUT.json
      per 30 s epoch x EEG channel: yasa.bandpower (relative=True and False) on the data in uV,
      antropy.spectral_entropy(method='welch', nperseg=4*sf, normalize=True),
      antropy.hjorth_params, np.var, and np.polyfit(log10 f, log10 psd, 1) over 2-40 Hz of
      scipy.signal.welch(nperseg=4*sf, window='hamming', average='median') (yasa's PSD).
  python research_features_reference.py qc CLEAN_DUMP_DIR OUT.json
      from a dump_clean_intermediates.py directory: NoisyChannels flags/scores of the first call,
      robust z of std/ptp (edf_cleaning formula), fix_bad bads, PREP outcome, and the AutoReject
      reject-log labels recomputed with autoreject's own _AutoReject.get_reject_log on ar_in.npy
      with the dumped thresholds / consensus / n_interpolate.
"""
import argparse, ast, json, os, sys, warnings
import numpy as np

warnings.filterwarnings('ignore')
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        # floats as repr strings: serde_json's default float parser is not always correctly
        # rounded, Rust's str::parse::<f64> is (research_check parses these strings)
        return repr(float(o))
    return o


def dump(obj, path):
    with open(path, 'w') as f:
        json.dump(jsonable(obj), f)
    print('wrote', path)


def cmd_hrv(a):
    import neurokit2 as nk
    from neurokit2.hrv.hrv_utils import _hrv_format_input
    from neurokit2.hrv.intervals_process import intervals_process
    peaks = np.load(a.rpeaks).astype(np.int64)
    sf = a.sfreq
    out = {}
    for name, fn in [('time', nk.hrv_time), ('frequency', nk.hrv_frequency), ('nonlinear', nk.hrv_nonlinear)]:
        df = fn(peaks, sampling_rate=sf)
        out[name] = {k: float(df[k].iloc[0]) for k in df.columns}
    rri, rri_time, _ = _hrv_format_input(peaks, sampling_rate=sf)
    y, t, _ = intervals_process(rri, intervals_time=rri_time, interpolate=True, interpolation_rate=100)
    out['interp'] = {'n': len(y), 'head': y[:2000], 'tail': y[-2000:], 't_head': t[:5], 't_tail': t[-5:]}
    out['rri'] = rri
    dump(out, a.out)


def _pipeline_funcs():
    src = open(os.path.join(REPO, 'HEP_parquet_generation.py')).read()
    tree = ast.parse(src)
    ns = {'np': np}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('smooth_sleep_stages', 'find_stage_epochs'):
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'HEP_parquet_generation.py', 'exec'), ns)
    return ns['find_stage_epochs'], ns['smooth_sleep_stages']


def cmd_hypno(a):
    import yasa
    find_stage_epochs, smooth = _pipeline_funcs()
    targets = ['N1', 'N2'] if a.stage == 'light_sleep' else [a.stage]
    out = {}
    for el in ['Cz', 'C3', 'C4']:
        p = os.path.join(a.dump, f'yasa_preds_{el}.npy')
        if not os.path.exists(p):
            continue
        preds = np.load(p, allow_pickle=True).astype(str)
        mutated = preds.copy()
        find_stage_epochs(mutated, targets, bridge_gap=6)
        sm = smooth(mutated)
        res = {'n_epochs': len(preds)}
        for kind, h in [('pred', preds), ('after_bridge', mutated), ('smoothed', sm)]:
            hi = yasa.hypno_str_to_int(h)
            try:
                res[kind] = yasa.sleep_statistics(hi, sf_hyp=1 / 30)
            except IndexError as e:
                res[kind] = {'error': str(e)}
            res[kind + '_labels'] = list(h)
        proba = np.load(os.path.join(a.dump, f'yasa_proba_{el}.npy'))
        res['proba'] = proba
        out[el] = res
    dump(out, a.out)


def cmd_bandpower(a):
    import pyarrow.parquet as pq
    import yasa, antropy, scipy.signal
    tbl = pq.read_table(a.segment)
    meta = tbl.schema.metadata
    sf = float(meta[b'cobrad.sfreq'])
    types = json.loads(meta[b'cobrad.ch_types'])
    names = json.loads(meta[b'cobrad.ch_names'])
    eeg = [n for n, t in zip(names, types) if t == 'eeg']
    data = np.vstack([tbl.column(n).to_numpy() for n in eeg]) * 1e6
    spe = int(round(30 * sf))
    n_ep = data.shape[1] // spe
    win = int(4 * sf)
    bands = [(0.5, 4, 'Delta'), (4, 8, 'Theta'), (8, 12, 'Alpha'), (12, 16, 'Sigma'), (16, 30, 'Beta'), (30, 40, 'Gamma')]
    res = []
    for e in range(n_ep):
        x = data[:, e * spe:(e + 1) * spe]
        rel = yasa.bandpower(x, sf=sf, ch_names=eeg, win_sec=4, relative=True, bands=bands)
        ab = yasa.bandpower(x, sf=sf, ch_names=eeg, win_sec=4, relative=False, bands=bands)
        se = antropy.spectral_entropy(x, sf, method='welch', nperseg=win, normalize=True, axis=-1)
        mob, com = antropy.hjorth_params(x, axis=-1)
        act = np.var(x, axis=-1)
        f, p = scipy.signal.welch(x, sf, nperseg=win, average='median', window='hamming')
        m = (f >= 2) & (f <= 40)
        rows = []
        for c, ch in enumerate(eeg):
            sl, off = np.polyfit(np.log10(f[m]), np.log10(p[c, m]), 1)
            row = {'channel': ch}
            for b in bands:
                row['abs_' + b[2].lower()] = ab.loc[ch, b[2]]
                row['rel_' + b[2].lower()] = rel.loc[ch, b[2]]
            row['TotalAbsPow'] = rel.loc[ch, 'TotalAbsPow']
            row['FreqRes'] = rel.loc[ch, 'FreqRes']
            row['spectral_entropy'] = se[c]
            row['hjorth_activity'] = act[c]
            row['hjorth_mobility'] = mob[c]
            row['hjorth_complexity'] = com[c]
            row['aperiodic_slope'] = sl
            row['aperiodic_offset'] = off
            rows.append(row)
        res.append(rows)
    dump({'sfreq': sf, 'channels': eeg, 'n_epochs': n_ep, 'epochs': res}, a.out)


def cmd_qc(a):
    import mne
    from autoreject.autoreject import _AutoReject
    mne.set_log_level('ERROR')
    d = a.dump
    inp = json.load(open(os.path.join(d, 'input.json')))
    out = {}
    n0 = json.load(open(os.path.join(d, 'noisy_0.json')))
    out['noisy0'] = n0
    fb = json.load(open(os.path.join(d, 'fixbad_out.json')))
    out['fixbad_bads'] = fb['bads']
    eeg_names = fb['ch_names']
    # robust z of the EEG rows entering fix_bad_eeg_channels (edf_cleaning formula)
    fin = np.load(os.path.join(d, 'fixbad_in.npy'))
    idx = [inp['ch_names'].index(n) for n in eeg_names]
    x = fin[idx]

    def robust_z(v):
        med = np.median(v)
        mad = np.median(np.abs(v - med)) + 1e-12
        return 0.6745 * (v - med) / mad

    out['std_z'] = robust_z(np.std(x, axis=1))
    out['ptp_z'] = robust_z(np.ptp(x, axis=1))
    out['prep'] = json.load(open(os.path.join(d, 'prep.json')))
    arj = json.load(open(os.path.join(d, 'autoreject.json')))
    out['ar'] = {k: arj[k] for k in ('threshes', 'consensus', 'n_interpolate', 'bad_epochs', 'ch_names')}
    ar_in_p = os.path.join(d, 'ar_in.npy')
    if os.path.exists(ar_in_p):
        ar_in = np.load(ar_in_p)
        names = arj['ch_names']
        info = mne.create_info(names, 256.0, 'eeg')
        raw = mne.io.RawArray(ar_in, info, verbose=False)
        ep = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True, verbose=False)
        obj = _AutoReject.__new__(_AutoReject)
        obj.threshes_ = arj['threshes']
        obj.consensus_ = arj['consensus']
        obj.n_interpolate_ = arj['n_interpolate']
        obj.picks_ = np.arange(len(names))
        obj.verbose = False
        log = obj.get_reject_log(ep)
        out['reject_log'] = {'labels': np.nan_to_num(log.labels, nan=-1).astype(int), 'bad_epochs': log.bad_epochs}
    dump(out, a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('hrv'); p.add_argument('rpeaks'); p.add_argument('out'); p.add_argument('--sfreq', type=float, default=256.0)
    p = sub.add_parser('hypno'); p.add_argument('dump'); p.add_argument('out'); p.add_argument('--stage', default='light_sleep')
    p = sub.add_parser('bandpower'); p.add_argument('segment'); p.add_argument('out')
    p = sub.add_parser('qc'); p.add_argument('dump'); p.add_argument('out')
    a = ap.parse_args()
    if a.cmd == 'hrv' and float(a.sfreq).is_integer():
        a.sfreq = int(a.sfreq)
    {'hrv': cmd_hrv, 'hypno': cmd_hypno, 'bandpower': cmd_bandpower, 'qc': cmd_qc}[a.cmd](a)


if __name__ == '__main__':
    main()
