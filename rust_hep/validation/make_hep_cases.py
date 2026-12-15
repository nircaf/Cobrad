"""Build extra cleaned-segment-like inputs for validating the Rust HEP port.

Usage: python make_hep_cases.py --base segment_cleaned.npy --base-json segment_cleaned.json --out DIR

Each case is written as DIR/<case>/input.npy (volts, n_ch x n_times) + input.json
(ch_names, sfreq, types). Cases cover: inverted / noisy ECG, neurokit2-simulated ECG at several
heart rates and sampling rates (200/250/256/500 Hz), injected cardiac-field artefacts of both
polarities (to exercise the flip logic), very short recordings (< 2 R-peaks, too short to filter),
an R-peak inside the first 0.3 s (pynapple edge window), flat / pure-noise / missing ECG, extra
channels that drop_non_eeg_channels removes, and a different EEG montage.
"""
import argparse, json, os
import numpy as np
from scipy import signal

DEFAULT_TYPES = {'ECG': 'ecg', 'LOC': 'misc', 'ROC': 'misc', 'LOC-ROC': 'misc', 'emg': 'emg'}


def write(out, name, data, ch_names, sfreq, types=None):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    types = types or [DEFAULT_TYPES.get(c, 'eeg') for c in ch_names]
    np.save(os.path.join(d, 'input.npy'), np.ascontiguousarray(np.asarray(data, dtype=np.float64)))
    with open(os.path.join(d, 'input.json'), 'w') as f:
        json.dump({'ch_names': list(ch_names), 'sfreq': float(sfreq), 'types': list(types)}, f)


def pink(rng, n, n_ch, scale):
    x = rng.standard_normal((n_ch, n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    X = np.fft.rfft(x, axis=1) / np.sqrt(f)
    y = np.fft.irfft(X, n=n, axis=1)
    y /= y.std(axis=1, keepdims=True)
    return y * scale


def sim_ecg(nk, duration, fs, hr, seed, noise=0.01):
    return nk.ecg_simulate(duration=duration, sampling_rate=fs, heart_rate=hr, noise=noise,
                           random_state=seed, method='ecgsyn')


def synth_case(nk, rng, fs, duration, hr, seed, ch_names, artefact=None, ecg_scale=1e-3, noise=0.01):
    """EEG = pink noise (~15 uV) + optional ECG-locked artefact; ECG from neurokit2 (mV -> V)."""
    n = int(round(duration * fs))
    ecg = sim_ecg(nk, duration, fs, hr, seed, noise)[:n]
    ecg_v = ecg * ecg_scale
    data = []
    eeg_names = [c for c in ch_names if DEFAULT_TYPES.get(c, 'eeg') == 'eeg']
    eeg = pink(rng, n, len(eeg_names), 15e-6)
    k = 0
    for c in ch_names:
        if c == 'ECG':
            data.append(ecg_v)
        elif c in eeg_names:
            tr = eeg[k].copy()
            if artefact is not None and c in artefact:
                tr += artefact[c] * ecg_v * 0.01
            data.append(tr)
            k += 1
        else:
            data.append(pink(rng, n, 1, 20e-6)[0])
    return np.vstack(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--base-json', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import neurokit2 as nk
    rng = np.random.default_rng(12345)
    base = np.load(a.base)
    meta = json.load(open(a.base_json))
    names = meta['ch_names']
    fs = float(meta['sfreq'])
    ecg_i = names.index('ECG')

    # 1. inverted ECG
    d = base.copy(); d[ecg_i] *= -1
    write(a.out, 'base_inverted_ecg', d, names, fs)
    # 2. noisy ECG + EEG (first 300 s)
    n300 = int(300 * fs)
    d = base[:, :n300].copy()
    d[ecg_i] += rng.standard_normal(n300) * 0.25 * d[ecg_i].std()
    d += rng.standard_normal(d.shape) * 2e-6
    write(a.out, 'base_noisy_300s', d, names, fs)
    # 3. base cropped so that an R-peak lies inside the first 0.3 s (pynapple edge window)
    rp = np.load(os.path.join(os.path.dirname(a.base), 'rpeaks_SYN-001.npy')) if os.path.exists(
        os.path.join(os.path.dirname(a.base), 'rpeaks_SYN-001.npy')) else None
    if rp is not None:
        s0 = int(rp[10] - 0.15 * fs)
        write(a.out, 'base_edge_rpeak_start', base[:, s0:s0 + int(120 * fs)], names, fs)
        s1 = int(rp[10] - 0.35 * fs)  # first peak just outside the 0.3 s edge
        write(a.out, 'base_rpeak_near_start_ok', base[:, s1:s1 + int(120 * fs)], names, fs)
        e0 = int(rp[200] + 0.2 * fs)  # last R-peak inside the final 0.4 s
        write(a.out, 'base_edge_rpeak_end', base[:, e0 - int(120 * fs):e0], names, fs)
    # 4. very short recordings
    write(a.out, 'short_1s', base[:, :int(1 * fs)], names, fs)
    write(a.out, 'short_3s', base[:, :int(3 * fs)], names, fs)
    write(a.out, 'short_20samples', base[:, :20], names, fs)
    write(a.out, 'short_60samples', base[:, :60], names, fs)
    # 5. flat ECG, pure-noise ECG, no ECG channel
    d = base[:, :int(60 * fs)].copy(); d[ecg_i] = 0.0
    write(a.out, 'flat_ecg', d, names, fs)
    d = base[:, :int(120 * fs)].copy(); d[ecg_i] = rng.standard_normal(d.shape[1]) * 1e-4
    write(a.out, 'noise_ecg', d, names, fs)
    keep = [i for i in range(len(names)) if i != ecg_i]
    write(a.out, 'no_ecg', base[keep][:, :int(60 * fs)], [names[i] for i in keep], fs)
    # 6. resampled base at 200 / 250 Hz (first 300 s)
    for new in (200, 250):
        from fractions import Fraction
        fr = Fraction(new, int(fs))
        d = signal.resample_poly(base[:, :n300], fr.numerator, fr.denominator, axis=1)
        write(a.out, f'base_resampled_{new}Hz', d, names, new)

    # 7. neurokit2-simulated ECG at several HR / fs, with injected cardiac artefacts of both signs
    std_names = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'ECG', 'LOC', 'ROC', 'emg', 'LOC-ROC']
    art = {'Fp1': -1.0, 'F4': -0.6, 'C3': 0.8, 'O2': -1.5, 'P4': 0.5}
    for (sf, hr, seed) in [(256, 60, 1), (256, 95, 2), (250, 72, 3), (200, 55, 4), (200, 110, 5), (500, 80, 6)]:
        d = synth_case(nk, rng, sf, 240, hr, seed, std_names, artefact=art)
        write(a.out, f'sim_{sf}Hz_hr{hr}', d, std_names, sf)
    d = synth_case(nk, rng, 256, 240, 70, 7, std_names, artefact=art, noise=0.3)
    write(a.out, 'sim_256Hz_hr70_noisy', d, std_names, 256)
    d = synth_case(nk, rng, 256, 240, 70, 8, std_names, artefact={k: -v for k, v in art.items()})
    d[std_names.index('ECG')] *= -1
    write(a.out, 'sim_256Hz_inverted_ecg_flipped_art', d, std_names, 256)
    # different montage + channels removed by drop_non_eeg_channels + 'EKG' name
    mont = ['Fz', 'Cz', 'Pz', 'T3', 'T4', 'A1', 'EKG', 'SpO2', 'eog', 'Pulse', 'Beat', 'el1', 'EEG Fpz-Cz']
    types = ['eeg'] * 6 + ['ecg', 'misc', 'eog', 'misc', 'misc', 'misc', 'eeg']
    d = synth_case(nk, rng, 256, 180, 66, 9, ['Fz', 'Cz', 'Pz', 'T3', 'T4', 'A1', 'ECG', 'SpO2', 'eog', 'Pulse', 'Beat', 'el1', 'EEGX'],
                   artefact={'Fz': -1.0, 'Cz': 1.0, 'T3': -2.0, 'EEGX': -1.0})
    write(a.out, 'sim_montage_ekg', d, mont, 256, types)
    # few beats: ~4 s at 60 bpm, R-peaks near both edges
    d = synth_case(nk, rng, 256, 4, 60, 10, std_names, artefact=art)
    write(a.out, 'sim_4s', d, std_names, 256)
    print('cases written to', a.out)


if __name__ == '__main__':
    main()
