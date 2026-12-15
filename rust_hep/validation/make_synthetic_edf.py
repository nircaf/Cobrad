"""Generate a synthetic PSG EDF (EEG + ECG + EOG + EMG) with sleep-like stage blocks.

Used as a deterministic fixture to compare the Rust port against the Python pipeline.
Usage: python make_synthetic_edf.py OUT.edf [--minutes 120] [--sfreq 512] [--seed 0] [--n-eeg 12]
"""
import argparse
import numpy as np
import mne
import neurokit2 as nk

ALL_EEG = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8',
           'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']


def pink(n, rng):
    f = np.fft.rfftfreq(n)
    spec = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    return x / x.std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--minutes', type=float, default=120)
    ap.add_argument('--sfreq', type=float, default=512)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-eeg', type=int, default=12)
    ap.add_argument('--line', type=float, default=50.0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sf = a.sfreq
    n = int(a.minutes * 60 * sf)
    t = np.arange(n) / sf
    # stage plan (minutes): W, N2, N3, N2, R, N3, W ...
    plan = [('W', 10), ('N2', 15), ('N3', 30), ('N2', 10), ('R', 15), ('N3', 25), ('W', 15)]
    stage_of = np.empty(n, dtype=object)
    cur = 0
    while cur < n:
        for st, mins in plan:
            m = int(mins * 60 * sf)
            stage_of[cur:cur + m] = st
            cur += m
            if cur >= n:
                break
    stage_of = stage_of[:n]
    eeg_names = ALL_EEG[:a.n_eeg]
    common = pink(n, rng)
    delta = np.sin(2 * np.pi * 1.0 * t + rng.uniform(0, 6)) + 0.5 * np.sin(2 * np.pi * 0.7 * t)
    alpha = np.sin(2 * np.pi * 10 * t)
    theta = np.sin(2 * np.pi * 6 * t)
    spindle = np.sin(2 * np.pi * 13 * t) * (np.sin(2 * np.pi * 0.05 * t) > 0.95)
    is_ = {s: (stage_of == s).astype(float) for s in ['W', 'N2', 'N3', 'R']}
    data = []
    for i, ch in enumerate(eeg_names):
        x = 8e-6 * pink(n, rng) + 6e-6 * common
        x += 60e-6 * delta * is_['N3'] + 15e-6 * delta * is_['N2']
        x += 20e-6 * alpha * is_['W'] + 10e-6 * theta * (is_['R'] + is_['N2'])
        x += 25e-6 * spindle * is_['N2']
        data.append(x)
    ecg = nk.ecg_simulate(duration=int(np.ceil(n / sf)), sampling_rate=int(sf), heart_rate=62, random_state=a.seed)[:n]
    ecg = 1e-3 * ecg
    # cardiac field artifact into EEG
    for i in range(len(data)):
        data[i] = data[i] + (0.004 + 0.002 * i / len(data)) * ecg * (1 if i % 3 else -1)
    eog_l = 30e-6 * pink(n, rng) + 80e-6 * np.sin(2 * np.pi * 0.3 * t) * (is_['R'] + is_['W'])
    eog_r = -eog_l + 10e-6 * pink(n, rng)
    emg = (5e-6 + 20e-6 * is_['W']) * rng.standard_normal(n)
    line = 5e-6 * np.sin(2 * np.pi * a.line * t)
    names = eeg_names + ['ECG', 'LOC', 'ROC', 'EMG1+']
    arr = np.vstack(data + [ecg, eog_l, eog_r, emg]) + line
    types = ['eeg'] * len(eeg_names) + ['ecg', 'eog', 'eog', 'emg']
    info = mne.create_info(names, sf, types)
    raw = mne.io.RawArray(arr, info, verbose=False)
    mne.export.export_raw(a.out, raw, fmt='edf', overwrite=True, verbose=False)
    print('wrote', a.out, arr.shape)


if __name__ == '__main__':
    main()
