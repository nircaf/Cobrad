"""Run edf_cleaning.clean_mne_raw on a saved Raw and dump its intermediates.

Usage: python dump_clean_intermediates.py IN_DIR OUT_DIR [--seed N]

IN_DIR must contain segment_before_clean.npy/.json (as written by run_python_reference.py or
make_clean_inputs.py). OUT_DIR receives:
  input.npy/.json            the Raw passed to clean_mne_raw (copied)
  fixbad_in.npy              EEG data entering fix_bad_eeg_channels (after resample/filter/standardise)
  montage.json               head-frame loc of each EEG channel + EEG dig points after set_montage
  fixbad_out.npy/.json       data + bad channel list returned by fix_bad_eeg_channels
  noisy_<k>.json             every NoisyChannels.find_all_bads call (bads per detector, z-scores)
  prep.json                  PrepPipeline outcome (exception text or bads/interpolated channels)
  prep_line_clean.npy        EEG after PREP line-noise removal (if reached)
  ar_in.npy                  data passed to apply_autoreject_to_signal
  autoreject.json            thresholds per channel, consensus, n_interpolate, loss, bad_epochs, BO traces
  origins.json               every origin used by Raw.interpolate_bads (origin='auto')
  cleaned.npy/.json          the returned Raw
  timing.json
The RNG used by NoisyChannels (RANSAC, random_state=None) is seeded with --seed via
np.random.seed so RANSAC runs are repeatable in Python too (the pipeline itself is unseeded).
"""
import argparse, json, os, sys, time
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in (sorted(o) if isinstance(o, set) else o)]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--seed', type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = os.path.abspath(a.out)
    sys.argv = ['x']
    cwd = os.getcwd()
    import mne
    mne.set_log_level('WARNING')
    import edf_cleaning
    os.chdir(cwd)
    import pyprep.find_noisy_channels as fnc
    import pyprep.reference as pref
    import pyprep.prep_pipeline as ppp
    import autoreject.autoreject as ara
    import mne.channels.channels as mcc

    def save(name, arr):
        np.save(os.path.join(out, name + '.npy'), np.asarray(arr))

    def savej(name, obj):
        with open(os.path.join(out, name + '.json'), 'w') as f:
            json.dump(jsonable(obj), f, indent=1)

    meta = json.load(open(os.path.join(a.inp, 'segment_before_clean.json')))
    X = np.load(os.path.join(a.inp, 'segment_before_clean.npy'))
    save('input', X)
    savej('input', meta)

    # ---- fix_bad_eeg_channels
    orig_fix = edf_cleaning.fix_bad_eeg_channels

    def fix_spy(raw, *args, **kw):
        save('fixbad_in', raw.get_data())
        eeg = mne.pick_types(raw.info, eeg=True)
        savej('montage', {
            'ch_names': raw.ch_names,
            'types': raw.get_channel_types(),
            'loc': {raw.ch_names[i]: raw.info['chs'][i]['loc'][:6] for i in eeg},
            'dig': [{'kind': int(d['kind']), 'ident': int(d['ident']), 'r': d['r']} for d in (raw.info['dig'] or [])],
        })
        r, bads = orig_fix(raw, *args, **kw)
        save('fixbad_out', r.get_data())
        savej('fixbad_out', {'ch_names': r.ch_names, 'bads': bads})
        return r, bads
    edf_cleaning.fix_bad_eeg_channels = fix_spy

    # ---- NoisyChannels
    calls = {'n': 0}
    orig_find = fnc.NoisyChannels.find_all_bads

    def find_spy(self, *args, **kw):
        if a.seed is not None and kw.get('ransac', self.ransac):
            self.random_state = np.random.RandomState(a.seed)
        orig_find(self, *args, **kw)
        k = calls['n']
        calls['n'] += 1
        ei = self._extra_info
        rec = {
            'ch_names': self.ch_names_original, 'usable': self.usable_idx,
            'bads': self.get_bads(as_dict=True),
            'deviation_z': ei['bad_by_deviation'].get('robust_channel_deviations'),
            'hf_z': ei['bad_by_hf_noise'].get('hf_noise_zscores'),
            'corr_median_max': ei['bad_by_correlation'].get('median_max_correlations'),
            'corr_bad_frac': ei['bad_by_correlation'].get('bad_window_fractions'),
            'psd_z': ei['bad_by_psd'].get('psd_zscore'),
            'psd_low': ei['bad_by_psd'].get('band_power_low'),
            'psd_mid': ei['bad_by_psd'].get('band_power_mid'),
            'psd_high': ei['bad_by_psd'].get('band_power_high'),
            'ransac_frac': ei['bad_by_ransac'].get('bad_window_fractions') if ei['bad_by_ransac'] else None,
            'ransac': bool(self.ransac),
        }
        savej(f'noisy_{k}', rec)
    fnc.NoisyChannels.find_all_bads = find_spy

    # ---- origins
    orig_co = mcc._check_origin
    origins = []

    def co_spy(origin, info, *args, **kw):
        o = orig_co(origin, info, *args, **kw)
        origins.append({'origin': o, 'bads': list(info['bads'])})
        return o
    mcc._check_origin = co_spy

    # ---- PREP
    prep_rec = {}
    orig_rln = ppp.PrepPipeline.remove_line_noise

    def rln_spy(self, *args, **kw):
        orig_rln(self, *args, **kw)
        save('prep_line_clean', self.EEG)
        prep_rec['line_freqs'] = list(self.prep_params['line_freqs'])
    ppp.PrepPipeline.remove_line_noise = rln_spy
    orig_rr = pref.Reference.robust_reference

    def rr_spy(self, *args, **kw):
        try:
            res = orig_rr(self, *args, **kw)
        except Exception as e:
            prep_rec['robust_reference_error'] = str(e)
            raise
        prep_rec['robust_noisy'] = self.noisy_channels
        save('prep_reference_signal', self.reference_signal)
        return res
    pref.Reference.robust_reference = rr_spy
    orig_pr = pref.Reference.perform_reference

    def pr_spy(self, *args, **kw):
        r = orig_pr(self, *args, **kw)
        prep_rec['interpolated_channels'] = self.interpolated_channels
        prep_rec['still_noisy_channels'] = self.still_noisy_channels
        prep_rec['bad_before_interpolation'] = self.bad_before_interpolation
        return r
    pref.Reference.perform_reference = pr_spy

    # ---- AutoReject
    ar_rec = {'bo': []}
    orig_aar = edf_cleaning.apply_autoreject_to_signal

    def aar_spy(sig, qc_raw):
        save('ar_in', sig)
        ar_rec['ch_names'] = qc_raw.ch_names
        ar_rec['bads'] = qc_raw.info['bads']
        return orig_aar(sig, qc_raw)
    edf_cleaning.apply_autoreject_to_signal = aar_spy
    orig_bo = ara.bayes_opt

    def bo_spy(f, initial_x, all_x, acq, max_iter=100, debug=False):
        seq = []

        def f2(x):
            v = f(x)
            seq.append([float(x), float(v)])
            return v
        bx, bf = orig_bo(f2, initial_x, all_x, acq, max_iter=max_iter, debug=debug)
        ar_rec['bo'].append({'evals': seq, 'best_x': float(bx), 'best_f': float(bf)})
        return bx, bf
    ara.bayes_opt = bo_spy
    orig_fit = ara.AutoReject.fit

    def fit_spy(self, epochs):
        r = orig_fit(self, epochs)
        ar_rec['threshes'] = self.threshes_
        ar_rec['consensus'] = self.consensus_
        ar_rec['n_interpolate'] = self.n_interpolate_
        ar_rec['loss'] = {k: v for k, v in self.loss_.items()}
        ar_rec['n_epochs'] = len(epochs)
        return r
    ara.AutoReject.fit = fit_spy
    orig_grl = ara.AutoReject.get_reject_log

    def grl_spy(self, epochs, picks=None):
        rl = orig_grl(self, epochs, picks)
        ar_rec['bad_epochs'] = rl.bad_epochs
        return rl
    ara.AutoReject.get_reject_log = grl_spy

    info = mne.create_info(meta['ch_names'], meta['sfreq'], meta['types'])
    raw = mne.io.RawArray(X, info, verbose=False)
    t = time.time()
    try:
        res = edf_cleaning.clean_mne_raw(raw, 'fixture')
        err = None
    except Exception as e:  # Python raised: record it
        res = None
        err = repr(e)
    dt = time.time() - t
    if res is not None:
        save('cleaned', res.get_data())
        savej('cleaned', {'ch_names': res.ch_names, 'types': res.get_channel_types(), 'sfreq': res.info['sfreq']})
    savej('prep', prep_rec)
    savej('autoreject', ar_rec)
    savej('origins', origins)
    savej('timing', {'clean_mne_raw_seconds': dt, 'error': err, 'returned_none': res is None and err is None,
                     'n_noisy_calls': calls['n']})
    print(json.dumps({'seconds': dt, 'error': err, 'noisy_calls': calls['n']}))


if __name__ == '__main__':
    main()
