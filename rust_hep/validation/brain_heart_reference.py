"""Reference dump for the Rust port of `HEP_parquet_generation.compute_brain_heart_coupling`.

Runs the *real* functions (their source is extracted from HEP_parquet_generation.py and
utils/eeg_utils.py with `ast` and exec'd, because importing those modules has side effects: log
files, yasa, streamlit, ...) with probes around `nk.ecg_process`, `nk.ecg_peaks`,
`filter_by_ecg_quality` and `compute_network_features`, and writes per EDF i:

  f{i}_ecg_filt.npy              band-passed ECG passed to nk.ecg_process
  f{i}_nk_clean.npy              signals['ECG_Clean'] (or the ecg_clean fallback)
  f{i}_quality.npy               signals['ECG_Quality']
  f{i}_rpeaks_process.npy        info['ECG_R_Peaks'] of ecg_process (Kubios-corrected)
  f{i}_ecg_quality_filtered.npy  output of filter_by_ecg_quality
  f{i}_rpeaks.npy                nk.ecg_peaks(ecg_clean)['ECG_R_Peaks']
  f{i}_windows.npy               per window: SD1, SD2, then (Efficiency, Clustering, Modularity,
                                 Assortativity) columns for delta, theta, alpha, beta, gamma
                                 (Python's column naming: 'Modularity' holds the 3rd return value
                                 of compute_network_features, i.e. the assortativity)
  avg_{band}.npy                 returned DataFrame, columns in the fixed order
                                 Efficiency, Clustering, Modularity, Assortativity, Vagal_SD1, Sympathetic_SD2
  reference.json                 skips, fallbacks, column order of list(set(...)), timings
  seg{i}.parquet                 the input segment in the Rust segment layout

Usage:
  python brain_heart_reference.py <repo_root> <out_dir> <segment.pkl>... [--pid PID] [--step-sec 5]
         [--variant none|noisy_ecg|flat_ecg|no_ecg|no_eeg|short|resample250|resample500|invert]
Run it from a scratch directory.
"""
import argparse, ast, json, os, pickle, sys, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FIXED_COLS = ["Efficiency", "Clustering", "Modularity", "Assortativity", "Vagal_SD1", "Sympathetic_SD2"]


def extract(path, names):
    src = open(path).read()
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.Assign)):
            nm = node.name if isinstance(node, ast.FunctionDef) else getattr(node.targets[0], "id", None)
            if nm in names:
                out[nm] = ast.get_source_segment(src, node)
    missing = set(names) - set(out)
    if missing:
        raise KeyError(missing)
    return out


def write_segment_parquet(raw, dst):
    import pyarrow as pa, pyarrow.parquet as pq
    data = raw.get_data()
    tbl = pa.table({n: data[i] for i, n in enumerate(raw.ch_names)})
    meta = {b"cobrad.sfreq": repr(float(raw.info["sfreq"])).encode(),
            b"cobrad.ch_types": json.dumps(raw.get_channel_types()).encode(),
            b"cobrad.ch_names": json.dumps(raw.ch_names).encode(), b"cobrad.source_file": b"brain_heart_reference"}
    pq.write_table(tbl.replace_schema_metadata(meta), dst)


def make_variant(raw, variant, rng):
    import mne
    raw = raw.copy()
    if variant in ("none", ""):
        return raw
    ecg = [i for i, c in enumerate(raw.ch_names) if "ecg" in c.lower() or "ekg" in c.lower()]
    data = raw._data
    sf = raw.info["sfreq"]
    if variant == "noisy_ecg":
        e = ecg[0]
        n = data.shape[1]
        amp = np.std(data[e])
        for _ in range(12):  # bursts of artefact so that some beats get low quality
            s = int(rng.integers(0, n - int(8 * sf)))
            L = int(rng.uniform(1, 6) * sf)
            data[e, s:s + L] += rng.standard_normal(L) * amp * 4
        return raw
    if variant == "invert":
        data[ecg[0]] *= -1
        return raw
    if variant == "flat_ecg":
        data[ecg[0]] = 0.0
        return raw
    if variant == "no_ecg":
        return raw.drop_channels([raw.ch_names[i] for i in ecg])
    if variant == "no_eeg":
        keep = [c for c in raw.ch_names if c in ("ECG", "LOC", "ROC", "emg", "LOC-ROC")]
        return raw.pick(keep)
    if variant == "short":
        return raw.crop(0, 13.0)
    if variant == "nan_ecg":
        data[ecg[0], 1000:1300] = np.nan
        data[ecg[0], 5000] = np.inf
        return raw
    if variant.startswith("resample"):
        return raw.resample(float(variant[len("resample"):]))
    raise ValueError(variant)


class Probe:
    def __init__(self):
        self.files = []
        self.cur = None

    def new_file(self):
        self.cur = {"skipped": None, "fallback": False, "nf": []}
        self.files.append(self.cur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("out")
    ap.add_argument("pkls", nargs="+")
    ap.add_argument("--pid", default="PID")
    ap.add_argument("--step-sec", type=float, default=5)
    ap.add_argument("--variant", default="none")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, a.repo)

    import neurokit2 as nk_real
    import networkx as nx
    from itertools import combinations
    from scipy.signal import butter, filtfilt, coherence, windows

    cfg = json.load(open(os.path.join(a.repo, "utils", "config.json")))
    eu = extract(os.path.join(a.repo, "utils", "eeg_utils.py"), ["power_bands", "compute_network_features"])
    hp = extract(os.path.join(a.repo, "HEP_parquet_generation.py"),
                 ["clean_ecg_signal", "_interpolate_nans_1d", "_ensure_finite_1d", "filter_by_ecg_quality",
                  "plot_ecg_signal", "compute_brain_heart_coupling"])

    probe = Probe()
    g = {"np": np, "pd": pd, "nx": nx, "combinations": combinations, "coherence": coherence, "windows": windows,
         "butter": butter, "filtfilt": filtfilt, "eeg_channels": cfg["eeg_channels"], "SAVE_DIR": a.out}
    exec(eu["power_bands"], g)
    exec(eu["compute_network_features"], g)
    for k in ["clean_ecg_signal", "_interpolate_nans_1d", "_ensure_finite_1d", "filter_by_ecg_quality",
              "plot_ecg_signal", "compute_brain_heart_coupling"]:
        exec(hp[k], g)

    real_cnf = g["compute_network_features"]
    real_fq = g["filter_by_ecg_quality"]

    def cnf(segment, sfreq, band):
        r = real_cnf(segment, sfreq, band)
        probe.cur["nf"].append(r)
        return r

    def fq(ecg_clean, data_all, quality, threshold=0.5):
        r = real_fq(ecg_clean, data_all, quality, threshold)
        probe.cur["ecg_quality_filtered"] = np.array(r[0])
        return r

    class NK:
        @staticmethod
        def ecg_process(x, sampling_rate):
            probe.cur["ecg_filt"] = np.array(x)
            try:
                s, info = nk_real.ecg_process(x, sampling_rate=sampling_rate)
            except Exception as e:
                probe.cur["fallback"] = True
                probe.cur["fallback_error"] = repr(e)
                raise
            probe.cur["nk_clean"] = s["ECG_Clean"].values.copy()
            probe.cur["quality"] = s["ECG_Quality"].values.astype(float).copy()
            probe.cur["rpeaks_process"] = np.asarray(info["ECG_R_Peaks"]).astype(float)
            return s, info

        @staticmethod
        def ecg_clean(x, sampling_rate, method="neurokit"):
            r = nk_real.ecg_clean(x, sampling_rate=sampling_rate, method=method)
            probe.cur["nk_clean"] = np.array(r)
            probe.cur["quality"] = np.ones_like(r, dtype=float)
            probe.cur["rpeaks_process"] = np.array([], dtype=float)
            return r

        @staticmethod
        def ecg_peaks(x, sampling_rate):
            s, info = nk_real.ecg_peaks(x, sampling_rate=sampling_rate)
            probe.cur["rpeaks"] = np.asarray(info["ECG_R_Peaks"]).astype(float)
            probe.cur["sfreq"] = sampling_rate
            return s, info

    def pr(*args, **kw):
        msg = " ".join(str(x) for x in args)
        if "Processing EDF" in msg:
            probe.new_file()
        elif "has no ECG channel" in msg:
            probe.cur["skipped"] = "no_ecg"
        elif "has no expected EEG channels" in msg:
            probe.cur["skipped"] = "no_eeg"
        elif "Number of windows" in msg:
            probe.cur["n_windows_msg"] = msg

    g["compute_network_features"] = cnf
    g["filter_by_ecg_quality"] = fq
    g["nk"] = NK
    g["print"] = pr

    rng = np.random.default_rng(a.seed)
    raws = []
    for i, p in enumerate(a.pkls):
        raw = pickle.load(open(p, "rb"))
        raw = make_variant(raw, a.variant, rng)
        write_segment_parquet(raw, os.path.join(a.out, f"seg{i}.parquet"))
        raws.append(raw)

    t0 = time.time()
    err = None
    try:
        res = g["compute_brain_heart_coupling"](raws, a.pid, step_sec=a.step_sec)
    except Exception as e:
        err = repr(e)
        res = {}
    py_s = time.time() - t0

    bands = list(g["power_bands"].keys())
    meta_files = []
    for i, f in enumerate(probe.files):
        pre = os.path.join(a.out, f"f{i}_")
        for k in ["ecg_filt", "nk_clean", "quality", "rpeaks_process", "ecg_quality_filtered", "rpeaks"]:
            if k in f:
                np.save(pre + k + ".npy", np.asarray(f[k], dtype=float))
        if f["skipped"] is None and "rpeaks" in f:
            sfreq = f["sfreq"]
            rpeaks = np.asarray(f["rpeaks"])
            r_times = rpeaks / sfreq
            nw = len(f["nf"]) // len(bands)
            w_eeg = int(15 * sfreq)
            step = int(a.step_sec * sfreq)
            rows = []
            for w in range(nw):
                start = w * step
                end = start + w_eeg
                t0_, t1_ = start / sfreq, end / sfreq
                idx = np.where((r_times >= t0_) & (r_times <= t1_))[0]
                if len(idx) > 2:
                    ibi = np.diff(rpeaks[idx].astype(int)) / sfreq
                    dibi = np.diff(ibi)
                    sd1 = np.std(dibi) / np.sqrt(2)
                    sd2 = np.sqrt(max(0, 2 * np.std(ibi) ** 2 - 0.5 * np.std(dibi) ** 2))
                else:
                    sd1 = sd2 = np.nan
                row = [sd1, sd2]
                for b in range(len(bands)):
                    eff, clu, mod, ass = f["nf"][w * len(bands) + b]
                    row += [eff, clu, mod, ass]
                rows.append(row)
            np.save(pre + "windows.npy", np.array(rows, dtype=float).reshape(-1, 2 + 4 * len(bands)))
        meta_files.append({"skipped": f["skipped"], "fallback": f["fallback"],
                           "fallback_error": f.get("fallback_error"), "n_windows_msg": f.get("n_windows_msg")})

    col_orders = {}
    for b, df in res.items():
        col_orders[b] = list(df.columns)
        if len(df.columns) == 0:
            continue
        np.save(os.path.join(a.out, f"avg_{b}.npy"), np.ascontiguousarray(df[FIXED_COLS].to_numpy(dtype=float)))
    json.dump({"pid": a.pid, "variant": a.variant, "step_sec": a.step_sec, "pkls": a.pkls, "files": meta_files, "python_s": py_s,
               "error": err, "column_order_list_set": col_orders, "pythonhashseed": os.environ.get("PYTHONHASHSEED")},
              open(os.path.join(a.out, "reference.json"), "w"), indent=1)
    print(json.dumps({"out": a.out, "python_s": round(py_s, 2), "error": err,
                      "files": [{k: v for k, v in m.items() if k != "n_windows_msg"} for m in meta_files]}))


if __name__ == "__main__":
    main()
