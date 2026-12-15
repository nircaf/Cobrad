"""Export the YASA 0.5.0 LightGBM sleep-staging classifiers to LightGBM text format for the Rust port.

Only the four models reachable from HEP_parquet_generation (no metadata -> no "+demo"):
clf_eeg, clf_eeg+eog, clf_eeg+emg, clf_eeg+eog+emg (latest version picked exactly like
yasa.SleepStaging._load_model('auto'): np.sort(glob(name + '*.joblib'))[-1]).

Writes rust_hep/assets/yasa/<name>.txt.gz (booster_.model_to_string(), gzip -9) and
<name>.json ({feature_name_, classes_, best_iteration_, source}).
Usage: python export_yasa_models.py
"""
import glob, gzip, json, os
import joblib
import numpy as np
import yasa

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'assets', 'yasa'))
CLF_DIR = os.path.join(os.path.dirname(yasa.__file__), 'classifiers') + '/'


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in ['clf_eeg', 'clf_eeg+eog', 'clf_eeg+emg', 'clf_eeg+eog+emg']:
        path = np.sort(glob.glob(CLF_DIR + name + '*.joblib'))[-1]
        clf = joblib.load(path)
        booster = clf.booster_
        text = booster.model_to_string()
        # sanity: no categorical splits / linear trees (the Rust inference only does numerical splits)
        for line in text.splitlines():
            if line.startswith('num_cat='):
                assert line == 'num_cat=0', line
            if line.startswith('is_linear='):
                assert line == 'is_linear=0', line
        best = clf.best_iteration_
        meta = {
            'source': os.path.basename(path),
            'feature_name_': list(clf.feature_name_),
            'classes_': [str(c) for c in clf.classes_],
            'best_iteration_': None if best is None else int(best),
            'objective': str(clf.objective_),
            'num_trees': int(booster.num_trees()),
        }
        with gzip.open(os.path.join(OUT, name + '.txt.gz'), 'wb', compresslevel=9) as f:
            f.write(text.encode())
        with open(os.path.join(OUT, name + '.json'), 'w') as f:
            json.dump(meta, f, indent=1)
        print(name, os.path.basename(path), len(text), 'bytes ->',
              os.path.getsize(os.path.join(OUT, name + '.txt.gz')))


if __name__ == '__main__':
    main()
