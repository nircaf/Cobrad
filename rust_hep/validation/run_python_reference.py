"""Run the ORIGINAL Python pipeline on EDF file(s) and dump every intermediate.

Usage: python run_python_reference.py --edf-root DIR --stage N3 --workdir WD [--dump DUMPDIR]

Runs HEP_parquet_generation.process_patients_n1_stage_hep (YASA staging + edf_cleaning.clean_mne_raw)
then the 6_hep_group_comparison per-patient HEP worker on the produced pickles. Intermediates are
saved as .npy/.json in DUMPDIR so the Rust port (`cobrad-hep --dump`) can be compared stage by stage.
"""
import argparse, os, sys, json, time, pickle, glob, importlib.util, types
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--edf-root', required=True)
    ap.add_argument('--stage', default='N3')
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--dump', default=None)
    ap.add_argument('--step-sec', type=int, default=5)
    a = ap.parse_args()
    edf_root = os.path.abspath(a.edf_root)
    dump = os.path.abspath(a.dump or os.path.join(a.workdir, 'py_dump'))
    os.makedirs(dump, exist_ok=True)
    os.makedirs(a.workdir, exist_ok=True)
    os.chdir(a.workdir)
    sys.argv = ['x']
    import mne
    import HEP_parquet_generation as H
    import edf_cleaning
    import yasa

    counter = {'n': 0}

    def save(name, arr):
        np.save(os.path.join(dump, name + '.npy'), np.asarray(arr))

    # --- capture preprocessing output (raw right before YASA candidates) and YASA preds
    orig_prep = H.prep_for_yasa

    def prep_spy(raw, eeg_name):
        out = orig_prep(raw=raw, eeg_name=eeg_name)
        if out is not None:
            save(f'yasa_input_{eeg_name}', out.get_data())
            with open(os.path.join(dump, f'yasa_input_{eeg_name}.json'), 'w') as f:
                json.dump({'ch_names': out.ch_names, 'sfreq': out.info['sfreq']}, f)
        return out
    H.prep_for_yasa = prep_spy

    orig_predict = yasa.SleepStaging.predict

    def predict_spy(self, *args, **kw):
        preds = orig_predict(self, *args, **kw)
        save(f'yasa_preds_{self.ch_names[0]}', np.asarray(preds).astype(str))
        save(f'yasa_proba_{self.ch_names[0]}', self._proba.values if hasattr(self, '_proba') else np.zeros(0))
        save(f'yasa_features_{self.ch_names[0]}', self._features.values if hasattr(self, '_features') else np.zeros(0))
        with open(os.path.join(dump, f'yasa_features_{self.ch_names[0]}.json'), 'w') as f:
            json.dump(list(self._features.columns) if hasattr(self, '_features') else [], f)
        return preds
    yasa.SleepStaging.predict = predict_spy

    orig_clean = edf_cleaning.clean_mne_raw

    def clean_spy(raw, filename):
        save('segment_before_clean', raw.get_data())
        with open(os.path.join(dump, 'segment_before_clean.json'), 'w') as f:
            json.dump({'ch_names': raw.ch_names, 'sfreq': raw.info['sfreq'],
                       'types': raw.get_channel_types()}, f)
        out = orig_clean(raw, filename)
        if out is not None:
            save('segment_cleaned', out.get_data())
            with open(os.path.join(dump, 'segment_cleaned.json'), 'w') as f:
                json.dump({'ch_names': out.ch_names, 'sfreq': out.info['sfreq']}, f)
        return out
    edf_cleaning.clean_mne_raw = clean_spy

    # capture full preprocessed raw (after notch/filter/resample/rename) via rename_channels spy
    orig_rename = H.rename_channels

    def rename_spy(raw):
        out = orig_rename(raw)
        save('preprocessed_raw', out.get_data())
        with open(os.path.join(dump, 'preprocessed_raw.json'), 'w') as f:
            json.dump({'ch_names': out.ch_names, 'sfreq': out.info['sfreq']}, f)
        return out
    H.rename_channels = rename_spy

    t0 = time.time()
    H.process_patients_n1_stage_hep(edf_root=edf_root, step_sec=a.step_sec, stage=a.stage)
    t_clean = time.time() - t0

    # --- HEP stage (6_hep_group_comparison worker) on produced pickles
    spec = importlib.util.spec_from_file_location('hep6', os.path.join(REPO, '6_hep_group_comparison.py'))
    hep6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hep6)
    project = H.get_project_name(edf_root)
    pkls = sorted(glob.glob(os.path.join('pickles_sleep_stage', project, a.stage, '*.pkl')))
    t1 = time.time()
    results = {}
    for p in pkls:
        pid = os.path.basename(p).split(f'_{a.stage}_')[0]
        res = hep6._process_patient_worker((p, pid, False, project))
        if res is None:
            results[pid] = None
            continue
        (pid, hep_data, times, ch_names, rpeaks, ecg_hep, ecg_ch, log_msg, flipped) = res
        save(f'hep_{pid}', hep_data if hep_data is not None else np.zeros(0))
        save(f'hep_times_{pid}', times)
        save(f'rpeaks_{pid}', rpeaks)
        save(f'ecg_hep_{pid}', ecg_hep if ecg_hep is not None else np.zeros(0))
        results[pid] = {'ch_names': list(ch_names), 'ecg_ch_names': list(ecg_ch or []),
                        'flipped': list(flipped), 'n_rpeaks': int(len(rpeaks)),
                        'log_msg': str(log_msg)}
    t_hep = time.time() - t1
    with open(os.path.join(dump, 'summary.json'), 'w') as f:
        json.dump({'results': results, 'seconds_stage_extraction_cleaning': t_clean,
                   'seconds_hep': t_hep, 'pickles': pkls}, f, indent=2)
    print(json.dumps({'t_clean': t_clean, 't_hep': t_hep, 'n': len(pkls)}))


if __name__ == '__main__':
    main()
