"""Synthetic 'cleaned' segment for the eeg_data_to_features check: some channels alpha/beta
dominated (no PSWE window -> Python int 0 columns), others with delta bursts of varying length
(isolated and consecutive PSWE windows), one constant-offset channel, plus non-EEG channels.
Writes OUT.pkl (pickled mne RawArray, like the pipeline's pickles) and OUT.parquet (Rust segment).

Usage: python make_feature_segment.py OUT_PREFIX [--sfreq 256] [--minutes 10] [--seed 0] [--all-alpha]
"""
import argparse, json, pickle

import mne
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--sfreq', type=float, default=256.0)
    ap.add_argument('--minutes', type=float, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--all-alpha', action='store_true')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sf = a.sfreq
    n = int(a.minutes * 60 * sf)
    t = np.arange(n) / sf
    names = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'Fz', 'Cz']
    data = []
    for i, ch in enumerate(names):
        x = 3e-6 * rng.standard_normal(n) + 10e-6 * np.sin(2 * np.pi * (9.5 + 0.2 * i) * t + i)
        x += 4e-6 * np.sin(2 * np.pi * 21 * t)
        if i >= 6 and not a.all_alpha:
            # delta bursts: windows of 5 s, bursts of 1..8 windows
            env = np.zeros(n)
            pos = int(rng.uniform(0, 20) * sf)
            while pos < n:
                L = int(rng.integers(1, 9) * 5 * sf)
                env[pos:pos + L] = 1.0
                pos += L + int(rng.integers(1, 6) * 5 * sf + rng.integers(0, 3) * sf)
            x = x * (1 - 0.9 * env) + 60e-6 * env * np.sin(2 * np.pi * (1.0 + 0.3 * i) * t)
        data.append(x)
    data[5] = data[5] + 2e-5  # DC offset
    ecg = 1e-3 * np.sin(2 * np.pi * 1.1 * t) ** 21
    misc = rng.standard_normal(n) * 1e-6
    info = mne.create_info(names + ['ECG', 'Resp'], sf, ['eeg'] * len(names) + ['ecg', 'misc'])
    raw = mne.io.RawArray(np.vstack(data + [ecg, misc]), info, verbose=False)
    pickle.dump(raw, open(a.out + '.pkl', 'wb'))
    d = raw.get_data()
    tbl = pa.table({nm: d[i] for i, nm in enumerate(raw.ch_names)})
    tbl = tbl.replace_schema_metadata({b'cobrad.sfreq': repr(float(sf)).encode(),
                                       b'cobrad.ch_types': json.dumps(raw.get_channel_types()).encode(),
                                       b'cobrad.ch_names': json.dumps(raw.ch_names).encode()})
    pq.write_table(tbl, a.out + '.parquet')
    print('wrote', a.out, d.shape)


if __name__ == '__main__':
    main()
