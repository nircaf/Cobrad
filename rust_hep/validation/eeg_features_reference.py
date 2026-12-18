"""Python reference for the Rust port of `eeg_data_to_features` and the edf_cleaning
whole-recording mode (`process_file`). Runs the ORIGINAL functions and dumps their results.

Modes
-----
features  IN(.pkl|.edf) OUT_DIR [--stub-network]
    eeg_data_to_features(raw) on a pickled mne Raw (e.g. a cleaned stage segment) or an EDF.
    Writes OUT_DIR/meta.json ([[key, type, value], ...] in dict order), OUT_DIR/{psd,freqs,mpf,
    dominant_freq}.npy (per-window values captured from the psd_array_welch calls; psd is
    (channels*windows, freqs)),
    OUT_DIR/timing.json.
metadata  EDF OUT_DIR
    read_edf_mne(path) metadata -> OUT_DIR/edf_meta.json ([[key, type, str(value)], ...]).
process   EDF_PROJECT_DIR WORKDIR [--files a.edf,b.edf]
    edf_cleaning.process_file on every EDF of the project directory (rows from
    list_files_and_find_duplicates, exactly like eeg_edf_cleaning_pipeline), run inside WORKDIR
    (it writes parquet_results/<project>/ and pickles/<project>/). RANSAC's unseeded global RNG
    is replaced by RandomState(0) per NoisyChannels.find_all_bads call (the Rust default seed).
    Writes WORKDIR/py_timing.json.

--stub-network replaces compute_network_features (computed per window but never used by
eeg_data_to_features' outputs) with a constant, to save time; outputs are unchanged.
"""
import argparse, json, os, pickle, sys, time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)


def typed(v):
    import datetime
    if isinstance(v, bool):
        return ['bool', v]
    if isinstance(v, int):
        return ['int', v]
    if isinstance(v, float):
        return ['float', repr(float(v))]
    if v is None:
        return ['none', None]
    if isinstance(v, datetime.datetime):
        return ['datetime', str(v)]
    if isinstance(v, list):
        return ['list', [str(x) for x in v]]
    return [type(v).__name__, str(v)]


def load_raw(path):
    import mne
    if path.endswith('.pkl'):
        return pickle.load(open(path, 'rb'))
    return mne.io.read_raw_edf(path, preload=True, encoding='latin1', verbose=False)


def mode_features(a):
    import mne
    import utils.eeg_utils as U
    if a.stub_network:
        U.compute_network_features = lambda *args, **kw: (0.0, 0.0, 0.0, 0.0)
    raw = load_raw(a.inp)
    calls = []
    orig = mne.time_frequency.psd_array_welch

    def spy(*args, **kw):
        out = orig(*args, **kw)
        calls.append(out)
        return out
    mne.time_frequency.psd_array_welch = spy
    t0 = time.time()
    meta, conn_df = U.eeg_data_to_features(raw)
    dt = time.time() - t0
    mne.time_frequency.psd_array_welch = orig
    os.makedirs(a.out, exist_ok=True)
    json.dump([[k] + typed(v) for k, v in meta.items()], open(os.path.join(a.out, 'meta.json'), 'w'))
    n_ch = len(raw.copy().pick_types(eeg=True).ch_names)
    psd = np.array([c[0].squeeze() for c in calls])
    freqs = calls[0][1] if calls else np.zeros(0)
    n_win = len(calls) // max(n_ch, 1)
    psd = psd.reshape(n_ch, n_win, -1)
    mpf = np.array([[np.sum(p * freqs) / np.sum(p) for p in ch] for ch in psd])
    dfq = np.array([[freqs[np.argmax(p)] for p in ch] for ch in psd])
    for name, arr in (('psd', psd.reshape(n_ch * n_win, -1)), ('freqs', freqs), ('mpf', mpf), ('dominant_freq', dfq)):
        np.save(os.path.join(a.out, name + '.npy'), np.ascontiguousarray(arr, dtype=np.float64))
    json.dump({'seconds': dt, 'conn_df_empty': bool(conn_df.empty), 'stub_network': a.stub_network},
              open(os.path.join(a.out, 'timing.json'), 'w'))
    print(f'eeg_data_to_features: {len(meta)} keys, {dt:.2f} s')


def mode_metadata(a):
    from utils.eeg_utils import read_edf_mne
    meta, raw = read_edf_mne(a.inp)
    os.makedirs(a.out, exist_ok=True)
    json.dump([[k] + typed(v) for k, v in meta.items()], open(os.path.join(a.out, 'edf_meta.json'), 'w'))
    print(json.dumps([[k] + typed(v) for k, v in meta.items()])[:2000])


def mode_process(a):
    proj_dir = os.path.abspath(a.inp)
    work = os.path.abspath(a.out)
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    sys.argv = ['x']
    import edf_cleaning as E
    import pyprep.find_noisy_channels as fnc
    if a.stub_network:
        import utils.eeg_utils as U
        U.compute_network_features = lambda *args, **kw: (0.0, 0.0, 0.0, 0.0)
    orig_find = fnc.NoisyChannels.find_all_bads

    def find_seeded(self, *args, **kw):
        if kw.get('ransac', self.ransac):
            self.random_state = np.random.RandomState(0)
        return orig_find(self, *args, **kw)
    fnc.NoisyChannels.find_all_bads = find_seeded
    project = proj_dir.rstrip('/').split('/')[-1]
    E.project_name = project
    E.temp_dir = f'parquet_results/{project}'
    os.makedirs(E.temp_dir, exist_ok=True)
    os.makedirs(f'pickles/{project}', exist_ok=True)
    df = E.list_files_and_find_duplicates(proj_dir)
    df.drop_duplicates(subset='file_name', inplace=True)
    if a.files:
        df = df[df['file_name'].isin(a.files.split(','))]
    timing = {}
    for _, row in df.iterrows():
        t0 = time.time()
        E.process_file(row, f'{project}.parquet', E.is_prod)
        timing[row['file_name']] = time.time() - t0
        print(f"process_file {row['file_name']}: {timing[row['file_name']]:.1f} s", flush=True)
    json.dump(timing, open(os.path.join(work, 'py_timing.json'), 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['features', 'metadata', 'process'])
    ap.add_argument('inp')
    ap.add_argument('out')
    ap.add_argument('--stub-network', action='store_true')
    ap.add_argument('--files', default=None)
    a = ap.parse_args()
    {'features': mode_features, 'metadata': mode_metadata, 'process': mode_process}[a.mode](a)


if __name__ == '__main__':
    main()
