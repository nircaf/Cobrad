"""Compare Rust cleaned-segment Parquet files with Python pickles (mne Raw).
usage: compare_segments.py RUST_SEG_DIR PY_PICKLE_DIR"""
import glob, json, os, pickle, sys
import numpy as np, pyarrow.parquet as pq

rdir, pdir = sys.argv[1:3]
ok = True
for pk in sorted(glob.glob(f"{pdir}/*.pkl")):
    name = os.path.basename(pk)[:-4]
    pid, rest = name.split("_", 1)
    rp = f"{rdir}/{pid.upper()}_{rest}.parquet"
    raw = pickle.load(open(pk, "rb"))
    if not os.path.exists(rp):
        print(f"{name}: MISSING rust file {rp}"); ok = False; continue
    t = pq.read_table(rp)
    md = {k.decode(): v.decode() for k, v in (pq.read_metadata(rp).metadata or {}).items()}
    names = json.loads(md["cobrad.ch_names"]); types = json.loads(md["cobrad.ch_types"])
    R = np.array([t.column(i).to_numpy() for i in range(t.num_columns)])
    P = raw.get_data()
    same_names = names == raw.ch_names
    same_types = types == raw.get_channel_types()
    same_sf = float(md["cobrad.sfreq"]) == raw.info["sfreq"]
    shape = R.shape == P.shape
    rel = float(np.max(np.abs(R - P)) / np.max(np.abs(P))) if shape else np.inf
    per_ch = np.max(np.abs(R - P), axis=1) / np.max(np.abs(P), axis=1) if shape else []
    good = same_names and same_types and same_sf and shape
    ok &= good
    print(f"{name}: {'OK ' if good else 'BAD'} names={same_names} types={same_types} sfreq={same_sf} shape={R.shape}/{P.shape} "
          f"max_rel={rel:.2e} worst_ch={names[int(np.argmax(per_ch))] if shape else '-'}")
sys.exit(0 if ok else 1)
