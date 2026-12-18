"""Turn a synthetic EDF (make_synthetic_edf.py) into an EDF+ fixture for the feature / recording checks.

Adds EDF+ annotations (sleep-stage style labels, hyphenated labels, a long list so that
`str(raw.annotations)` gets shortened), a measurement date, and rewrites the per-channel
prefiltering fields so that MNE's highpass / lowpass parsing (max / min over channels,
"DC", decimal commas) is exercised.

Usage: python make_feature_fixtures.py IN.edf OUT.edf [--n-annot 60] [--date 2021-03-15T22:13:05]
       [--prefilter mixed|plain]
"""
import argparse
from datetime import datetime, timezone

import mne
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--n-annot', type=int, default=60)
    ap.add_argument('--date', default='2021-03-15T22:13:05')
    ap.add_argument('--prefilter', default='mixed')
    a = ap.parse_args()
    raw = mne.io.read_raw_edf(a.inp, preload=True, verbose=False)
    if a.date:
        raw.set_meas_date(datetime.fromisoformat(a.date).replace(tzinfo=timezone.utc))
    dur = raw.times[-1]
    rng = np.random.default_rng(1)
    labels = ['Sleep stage W', 'Sleep stage N1', 'Sleep stage N2', 'Sleep stage N3', 'Sleep stage R',
              'Lights-off', 'Arousal_resp', 'EEG-Fp1 artifact', 'Desat 3%', 'Movement time']
    onsets = np.sort(rng.uniform(0, dur - 1, a.n_annot)).round(3)
    descs = [labels[i % len(labels)] for i in range(a.n_annot)]
    durs = [30.0 if d.startswith('Sleep') else float(rng.integers(0, 15)) for d in descs]
    if a.n_annot:
        raw.set_annotations(mne.Annotations(onsets, durs, descs))
    mne.export.export_raw(a.out, raw, fmt='edf', overwrite=True, verbose=False)
    if a.prefilter == 'mixed':
        with open(a.out, 'r+b') as f:
            h = f.read(256)
            ns = int(h[252:256])
            off = 256 + ns * (16 + 80 + 8 + 8 * 4)
            pre = ['HP:0.3Hz LP:70Hz N:50Hz', 'HP:0,5Hz LP:35Hz', 'HP:DC LP:100Hz', 'HP: 0.16Hz LP:70Hz N:50Hz']
            for i in range(ns):
                f.seek(off + 80 * i)
                cur = f.read(80)
                if b'Annotations' in cur:
                    continue
                f.seek(off + 80 * i)
                f.write(pre[i % len(pre)].encode().ljust(80))
    r2 = mne.io.read_raw_edf(a.out, preload=False, encoding='latin1', verbose=False)
    print('wrote', a.out, r2.times[-1] / 60, 'min', r2.info['sfreq'], 'Hz', r2.info['meas_date'],
          r2.info['highpass'], r2.info['lowpass'], str(r2.annotations))


if __name__ == '__main__':
    main()
