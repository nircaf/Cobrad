"""Build synthetic `segment_before_clean.npy/.json` inputs for clean_mne_raw validation.

Usage: python make_clean_inputs.py OUT_DIR [--kind smooth|bad] [--n-eeg 19] [--seconds 300]
                                   [--sfreq 256] [--seed 0]

EEG = spatially smooth mixture of a few cortical-like sources (Gaussian falloff over the
standard_1020 head-frame positions) + small independent noise + 50 Hz line noise; this keeps
channels well correlated so PyPREP's robust reference can succeed. Non-EEG channels (ECG, LOC,
ROC, emg, LOC-ROC) are appended as in the real pipeline.

--kind decorr swaps the Fp1 and O2 signals (RANSAC targets). --kind bad additionally makes one EEG channel flat and one dominated by broadband high-frequency
noise, so bad-channel detection and spherical-spline interpolation are exercised.
"""
import argparse
import json
import os
import warnings

import numpy as np
import mne

EEG19 = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3', 'Pz',
         'P4', 'T6', 'O1', 'O2']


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
    ap.add_argument('--kind', default='smooth', choices=['smooth', 'bad', 'decorr'])
    ap.add_argument('--n-eeg', type=int, default=19)
    ap.add_argument('--seconds', type=float, default=300)
    ap.add_argument('--sfreq', type=float, default=256)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sf, n = a.sfreq, int(a.seconds * a.sfreq)
    t = np.arange(n) / sf
    names = EEG19[:a.n_eeg]

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mont = mne.channels.make_standard_montage('standard_1020')
        info = mne.create_info(names, sf, 'eeg')
        info.set_montage(mont)
    pos = np.array([info['chs'][i]['loc'][:3] for i in range(len(names))])
    center = pos.mean(0)
    radius = np.linalg.norm(pos - center, axis=1).mean()

    n_src = 6
    eeg = np.zeros((len(names), n))
    for _ in range(n_src):
        v = rng.standard_normal(3)
        v[2] = abs(v[2])
        src = center + radius * v / np.linalg.norm(v)
        w = np.exp(-np.sum((pos - src) ** 2, 1) / (2 * (0.6 * radius) ** 2))
        f_alpha = rng.uniform(8, 12)
        s = pink(n, rng) + 0.8 * np.sin(2 * np.pi * f_alpha * t + rng.uniform(0, 2 * np.pi)) * (
            1 + 0.5 * np.sin(2 * np.pi * 0.05 * t + rng.uniform(0, 6)))
        eeg += np.outer(w, s)
    eeg /= eeg.std()
    eeg += 0.08 * rng.standard_normal(eeg.shape)
    eeg *= 15e-6
    eeg += 3e-6 * np.sin(2 * np.pi * 50.0 * t)[None, :] * rng.uniform(0.6, 1.4, (len(names), 1))
    # occasional large artefacts (movement) on a few epochs
    for _ in range(int(a.seconds / 60)):
        i0 = rng.integers(0, n - int(2 * sf))
        eeg[:, i0:i0 + int(sf)] += rng.uniform(80e-6, 200e-6) * np.hanning(int(sf))[None, :] * rng.choice([-1, 1])
    if a.kind == 'decorr':
        # swapped electrode pair: each channel stays well correlated with one (distant) channel,
        # so only RANSAC's spatial prediction can flag it
        if 'Fp1' in names and 'O2' in names:
            i, j = names.index('Fp1'), names.index('O2')
            eeg[[i, j]] = eeg[[j, i]]
    if a.kind == 'bad':
        flat = names.index('T4') if 'T4' in names else len(names) - 1
        noisy = names.index('Pz') if 'Pz' in names else 0
        eeg[flat] = 0.0
        hf = rng.standard_normal(n)
        eeg[noisy] += 60e-6 * hf

    # non-EEG channels
    hr = 1.1
    ecg = np.zeros(n)
    beat = np.arange(0.3, a.seconds, 1 / hr) + rng.normal(0, 0.02, int(np.ceil(a.seconds * hr)))[:len(np.arange(0.3, a.seconds, 1 / hr))]
    for b in beat:
        ecg += np.exp(-((t - b) / 0.012) ** 2) - 0.15 * np.exp(-((t - b - 0.25) / 0.05) ** 2)
    ecg = ecg * 1e-3 + 2e-5 * pink(n, rng)
    loc = 40e-6 * pink(n, rng)
    roc = -0.8 * loc + 10e-6 * pink(n, rng)
    emg = 5e-6 * rng.standard_normal(n)
    X = np.vstack([eeg, ecg, loc, roc, emg, loc - roc])
    ch = names + ['ECG', 'LOC', 'ROC', 'emg', 'LOC-ROC']
    types = ['eeg'] * len(names) + ['ecg', 'misc', 'misc', 'emg', 'misc']
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, 'segment_before_clean.npy'), X)
    with open(os.path.join(a.out, 'segment_before_clean.json'), 'w') as f:
        json.dump({'ch_names': ch, 'sfreq': sf, 'types': types}, f)
    print(a.out, X.shape)


if __name__ == '__main__':
    main()
