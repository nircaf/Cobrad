"""Run the ORIGINAL ICA variant of the per-patient HEP worker of 6_hep_group_comparison.py
(`_process_patient_worker((pkl, pid, True, group))` -> `_apply_ica_ecg_removal`) on a cleaned
stage segment pickle and dump everything the Rust port (`ica_check`) compares against.

Usage: python ica_reference.py --pkl SEG.pkl --out DIR [--pid PID]

Outputs in DIR (all .npy are float64 unless noted):
  raw_in.npy / raw_in.json      raw handed to _apply_ica_ecg_removal (after process_file_data)
  raw_out.npy                   raw after ica.apply (the cleaned EEG fed to process_and_invert_hep)
  pre_whitener.npy, pca_mean.npy, pca_components.npy, pca_explained_variance.npy,
  unmixing.npy, mixing.npy      fitted (and variance-sorted) MNE ICA attributes
  picard_W.npy, picard_X.npy    raw picard output W (before MNE's 1/sqrt(ev) scaling / sorting)
                                and the whitened PCA data picard saw (n_components x n_samples)
  sources_filt.npy              ica.get_sources(raw_filt) (n_components x n_times)
  ecg_scores.npy                find_bads_ecg scores
  ic_topo.npy, ic_psd.npy, ic_autocorr.npy   ICLabel features (float32 values, as float64)
  ic_proba.npy                  ICLabel network output (n_components x 7)
  hep.npy, hep_times.npy, rpeaks.npy (int64), ecg_hep.npy        worker outputs
  result.json                   everything discrete (ECG inds, labels, exclusions, n_iter,
                                flipped channels, timings, stdout of the ICA step)
"""
import argparse, contextlib, importlib.util, io, json, os, pickle, sys, time
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def load_hep6():
    sys.argv = ['x']
    spec = importlib.util.spec_from_file_location('hep6', os.path.join(REPO, '6_hep_group_comparison.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pid', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pid = a.pid or os.path.basename(a.pkl).split('_')[0].upper()
    import mne
    mne.set_log_level('ERROR')
    hep6 = load_hep6()
    import picard as picard_mod
    from mne.preprocessing import ICA
    from mne_icalabel.iclabel.features import get_iclabel_features
    from mne_icalabel.iclabel.network import run_iclabel

    def save(name, arr):
        np.save(os.path.join(a.out, name + '.npy'), np.ascontiguousarray(arr))

    cap = {}

    # ---- spies -------------------------------------------------------------------------------
    orig_picard = picard_mod.picard

    def picard_spy(X, **kw):
        cap['picard_X'] = np.array(X, copy=True)
        cap['picard_kw'] = {k: (v if isinstance(v, (int, float, bool, str, type(None))) else repr(v)) for k, v in kw.items()}
        t0 = time.perf_counter()
        out = orig_picard(X, **kw)
        cap['t_picard'] = time.perf_counter() - t0
        cap['picard_W'] = np.array(out[1], copy=True)
        cap['picard_n_iter'] = int(out[3])
        return out
    picard_mod.picard = picard_spy

    orig_fit = ICA.fit

    def fit_spy(self, inst, *args, **kw):
        t0 = time.perf_counter()
        r = orig_fit(self, inst, *args, **kw)
        cap['t_fit'] = time.perf_counter() - t0
        cap['ica'] = self
        cap['raw_filt'] = inst.copy()
        return r
    ICA.fit = fit_spy

    orig_find = ICA.find_bads_ecg

    def find_spy(self, inst, *args, **kw):
        t0 = time.perf_counter()
        inds, scores = orig_find(self, inst, *args, **kw)
        cap['t_find_bads_ecg'] = time.perf_counter() - t0
        cap['ecg_inds'] = [int(i) for i in inds]
        cap['ecg_scores'] = np.asarray(scores, dtype=float)
        return inds, scores
    ICA.find_bads_ecg = find_spy

    orig_label = hep6.label_components

    def label_spy(inst, ica, method):
        t0 = time.perf_counter()
        try:
            out = orig_label(inst, ica, method=method)
        except Exception as e:  # recorded, then re-raised like the original
            cap['iclabel_error'] = repr(e)
            raise
        cap['t_iclabel'] = time.perf_counter() - t0
        cap['ic_labels'] = list(out['labels'])
        cap['ic_y_pred_proba'] = np.asarray(out['y_pred_proba'], dtype=float)
        return out
    hep6.label_components = label_spy

    orig_apply_ica = ICA.apply

    def apply_spy(self, inst, *args, **kw):
        cap['exclude'] = [int(i) for i in self.exclude]
        return orig_apply_ica(self, inst, *args, **kw)
    ICA.apply = apply_spy

    orig_ica_step = hep6._apply_ica_ecg_removal

    def ica_step_spy(raw, patient_id):
        cap['raw_in'] = raw.get_data().copy()
        cap['raw_in_names'] = list(raw.ch_names)
        cap['raw_in_types'] = list(raw.get_channel_types())
        buf = io.StringIO()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            out = orig_ica_step(raw, patient_id)
        cap['t_ica_step'] = time.perf_counter() - t0
        cap['ica_stdout'] = buf.getvalue()
        sys.stdout.write(buf.getvalue())
        cap['raw_out'] = out.get_data().copy()
        return out
    hep6._apply_ica_ecg_removal = ica_step_spy

    t0 = time.perf_counter()
    res = hep6._process_patient_worker((a.pkl, pid, True, 'VAL'))
    t_worker = time.perf_counter() - t0

    summary = {'pid': pid, 'pkl': a.pkl, 't_worker_s': t_worker,
               'picard_installed': True, 'mne': mne.__version__}
    for k in ('t_ica_step', 't_fit', 't_picard', 't_find_bads_ecg', 't_iclabel', 'ecg_inds', 'ic_labels',
              'exclude', 'ica_stdout', 'iclabel_error', 'picard_n_iter', 'picard_kw', 'raw_in_names', 'raw_in_types'):
        if k in cap:
            summary[k] = cap[k]
    if 'raw_in' in cap:
        save('raw_in', cap['raw_in'])
        json.dump({'ch_names': cap['raw_in_names'], 'types': cap['raw_in_types'], 'sfreq': 256.0},
                  open(os.path.join(a.out, 'raw_in.json'), 'w'))
        save('raw_out', cap['raw_out'])
    if 'ica' in cap:
        ica = cap['ica']
        summary['ica'] = {'method': ica.method, 'n_components_': int(ica.n_components_), 'n_iter_': int(ica.n_iter_),
                          'ch_names': list(ica.ch_names), 'fit_params': {k: v for k, v in ica.fit_params.items()}}
        save('pre_whitener', ica.pre_whitener_)
        save('pca_mean', ica.pca_mean_)
        save('pca_components', ica.pca_components_)
        save('pca_explained_variance', ica.pca_explained_variance_)
        save('unmixing', ica.unmixing_matrix_)
        save('mixing', ica.mixing_matrix_)
        save('picard_W', cap['picard_W'])
        save('picard_X', cap['picard_X'])
        save('sources_filt', ica.get_sources(cap['raw_filt']).get_data())
        save('raw_filt', cap['raw_filt'].get_data(picks=ica.ch_names))
        # ICLabel features + full probability matrix on the exact fitted objects
        try:
            topo, psd, ac = get_iclabel_features(cap['raw_filt'], ica)
            save('ic_topo', topo.astype(np.float64))
            save('ic_psd', psd.astype(np.float64))
            save('ic_autocorr', ac.astype(np.float64))
            save('ic_proba', np.asarray(run_iclabel(topo, psd, ac, backend=None), dtype=np.float64))
        except Exception as e:
            summary['iclabel_feature_error'] = repr(e)
    if 'ecg_scores' in cap:
        save('ecg_scores', cap['ecg_scores'])
    if 'ic_y_pred_proba' in cap:
        save('ic_y_pred_proba', cap['ic_y_pred_proba'])

    if res is None:
        summary['result'] = None
    else:
        (pid_, hep_data, times, chn, rpeaks, ecg_hep, ecg_ch, log_msg, flipped) = res
        save('hep', hep_data if hep_data is not None else np.zeros(0))
        save('hep_times', times if times is not None else np.zeros(0))
        save('rpeaks', np.asarray(rpeaks, dtype=np.int64))
        save('ecg_hep', ecg_hep if ecg_hep is not None else np.zeros(0))
        summary['result'] = {'hep_is_none': hep_data is None, 'ch_names': list(chn) if chn is not None else None,
                             'ecg_ch_names': list(ecg_ch) if ecg_ch is not None else None,
                             'flipped': list(flipped), 'n_rpeaks': int(len(rpeaks))}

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
    print(json.dumps({'out': a.out, 'result_none': res is None, 't_worker_s': t_worker,
                      't_ica_step': cap.get('t_ica_step'), 'exclude': cap.get('exclude'),
                      'ecg_inds': cap.get('ecg_inds'), 'labels': cap.get('ic_labels'),
                      'n_iter': cap.get('picard_n_iter')}))


if __name__ == '__main__':
    main()
