"""Compare Rust HEP Parquet outputs with the Python reference dump (run_python_reference.py).
usage: compare_hep_outputs.py RUST_OUT PY_DUMP PROJECT STAGE"""
import json, sys
import numpy as np, pandas as pd

out, dump, project, stage = sys.argv[1:5]
summ = json.load(open(f"{dump}/summary.json"))["results"]
worst = 0.0
ok = True
for pid_py, info in summ.items():
    pid = pid_py.upper()
    df = pd.read_parquet(f"{out}/hep/{project}/{stage}/{pid}.parquet")
    hep = df[df.kind == "hep"]
    chans = list(dict.fromkeys(hep.channel))
    R = np.array([hep[hep.channel == c].amplitude_v.to_numpy() for c in chans])
    T = hep[hep.channel == chans[0]].time_s.to_numpy()
    P = np.load(f"{dump}/hep_{pid_py}.npy"); PT = np.load(f"{dump}/hep_times_{pid_py}.npy")
    rp = df[df.kind == "rpeak"]["sample"].to_numpy(); prp = np.load(f"{dump}/rpeaks_{pid_py}.npy")
    ecg = df[df.kind == "ecg_hep"].amplitude_v.to_numpy(); pecg = np.load(f"{dump}/ecg_hep_{pid_py}.npy").ravel()
    flipped = sorted(set(hep[hep.flipped].channel))
    rel = lambda a, b: float(np.nanmax(np.abs(a - b)) / np.nanmax(np.abs(b)))
    checks = {
        "ch_names": chans == info["ch_names"],
        "flipped": flipped == sorted(info["flipped"]),
        "rpeaks": np.array_equal(rp, prp),
        "times": np.array_equal(T, PT),
        "shape": R.shape == P.shape and ecg.shape == pecg.shape,
    }
    r1 = rel(R, P) if checks["shape"] else np.inf
    r2 = rel(ecg, pecg) if checks["shape"] else np.inf
    nan_same = checks["shape"] and np.array_equal(np.isnan(R), np.isnan(P)) and np.array_equal(np.isnan(ecg), np.isnan(pecg))
    worst = max(worst, r1, r2)
    good = all(checks.values()) and nan_same
    ok &= good
    print(f"{pid}: {'OK ' if good else 'BAD'} {checks} nan_pattern={nan_same} n_rpeaks={len(rp)}/{len(prp)} "
          f"hep_rel={r1:.2e} ecg_hep_rel={r2:.2e}")
print(f"WORST rel diff {worst:.2e}; all discrete outputs equal: {ok}")
sys.exit(0 if ok else 1)
