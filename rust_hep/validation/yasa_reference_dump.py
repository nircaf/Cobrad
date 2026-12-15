"""Run `run_python_reference.py` with extra spies for the YASA staging / segment-selection port.

Usage: python yasa_reference_dump.py --edf-root DIR --stage W --workdir WD [--dump DUMPDIR]

Besides everything `run_python_reference.py` dumps, this writes into DUMPDIR:
  * yasa_features64_<eeg>.npy / .json : the SleepStaging features right before the float32 downcast
    (float64, sorted columns) so the Rust feature extraction can be compared without f32 rounding.
  * yasa_preds_mutated_<eeg>.npy      : the predictions after `find_stage_epochs` mutated them.
  * selection.json                    : per-candidate longest streak, chosen electrode, final segment,
                                        failure reason (parsed from the pipeline's log_stage calls).
Always use a fresh --workdir (the pipeline writes run_status.json / pickles there).
"""
import argparse, os, sys, json, re, inspect, threading, textwrap
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--edf-root', required=True)
    ap.add_argument('--stage', default='N3')
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--dump', default=None)
    a, _ = ap.parse_known_args()
    a.workdir = os.path.abspath(a.workdir)
    a.edf_root = os.path.abspath(a.edf_root)
    dump = os.path.abspath(a.dump or os.path.join(a.workdir, 'py_dump'))
    os.makedirs(dump, exist_ok=True)
    os.makedirs(a.workdir, exist_ok=True)
    os.chdir(a.workdir)
    sys.argv = ['x']

    import yasa
    import yasa.staging as st
    import HEP_parquet_generation as H

    tls = threading.local()

    # ---- SleepStaging.fit with a capture of the float64 features before the downcast
    src = textwrap.dedent(inspect.getsource(st.SleepStaging.fit))
    marker = "features[cols_float] = features[cols_float].astype(np.float32)"
    assert marker in src
    indent = re.search(r"\n([ ]*)" + re.escape(marker), src).group(1)
    src = src.replace(marker, "self._features64 = features.copy()\n" + indent + marker)
    ns = {}
    exec(compile(src, st.__file__, 'exec'), st.__dict__, ns)
    patched_fit = ns['fit']

    def fit_spy(self):
        patched_fit(self)
        f64 = self._features64.sort_index(axis=1)
        name = self.ch_names[0]
        tls.candidate = name
        np.save(os.path.join(dump, f'yasa_features64_{name}.npy'), f64.to_numpy(dtype=np.float64))
        with open(os.path.join(dump, f'yasa_features64_{name}.json'), 'w') as f:
            json.dump(list(f64.columns), f)
    st.SleepStaging.fit = fit_spy

    # ---- predictions after find_stage_epochs mutated them
    orig_fse = H.find_stage_epochs

    def fse_spy(preds, target_stages, bridge_gap=2):
        out = orig_fse(preds, target_stages, bridge_gap=bridge_gap)
        name = getattr(tls, 'candidate', 'unknown')
        np.save(os.path.join(dump, f'yasa_preds_mutated_{name}.npy'), np.asarray(preds).astype(str))
        return out
    H.find_stage_epochs = fse_spy

    # ---- selection outcome from the log messages
    sel = {'candidates': {}, 'selected': None, 'segment': None, 'failure': None, 'stage': a.stage}
    import logging

    class SelHandler(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            m = re.search(r"Electrode '([^']+)' produced longest streak of (\d+) epochs", message)
            if m:
                sel['candidates'][m.group(1)] = int(m.group(2))
            m = re.search(r"No .* epochs found with electrode '([^']+)'", message)
            if m:
                sel['candidates'][m.group(1)] = 0
            m = re.search(r"Accepted final staging electrode '([^']+)'", message)
            if m:
                sel['selected'] = m.group(1)
            m = re.search(r"Stage 6/6: cleaning selected segment ([0-9.]+)s-([0-9.]+)s", message)
            if m:
                sel['segment'] = [float(m.group(1)), float(m.group(2))]
            if 'All electrodes exhausted' in message:
                sel['failure'] = 'no_stage'
            if '] No continuous' in message:
                sel['failure'] = 'no_continuous'
            if '] CRASHED' in message:
                sel['failure'] = 'processing_error: ' + message
    H.logger.addHandler(SelHandler(level=logging.DEBUG))
    if H.logger.level == logging.NOTSET or H.logger.level > logging.INFO:
        H.logger.setLevel(logging.INFO)

    import run_python_reference as R
    sys.argv = [sys.argv[0], '--edf-root', a.edf_root, '--stage', a.stage, '--workdir', a.workdir,
                '--dump', dump]
    R.main()
    with open(os.path.join(dump, 'selection.json'), 'w') as f:
        json.dump(sel, f, indent=2)
    print(json.dumps(sel))


if __name__ == '__main__':
    main()
