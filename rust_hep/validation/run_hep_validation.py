"""Run the Python reference worker + the Rust `hep_check` on every case built by make_hep_cases.py.

Usage: python run_hep_validation.py --cases DIR --hep-check PATH/TO/hep_check [--only NAME ...]

For each DIR/<case>/ (input.npy + input.json) this runs hep_reference_dump.py into DIR/<case>/ref
and then hep_check, and prints one summary row per case (R-peaks identical, flips identical, max
relative diffs of HEP / ECG-HEP, kept windows, timings).
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', required=True)
    ap.add_argument('--hep-check', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--skip-python', action='store_true')
    a = ap.parse_args()
    rows = []
    for case in sorted(os.listdir(a.cases)):
        d = os.path.join(a.cases, case)
        if not os.path.exists(os.path.join(d, 'input.npy')):
            continue
        if a.only and case not in a.only:
            continue
        ref = os.path.join(d, 'ref')
        if not a.skip_python:
            p = subprocess.run([sys.executable, os.path.join(HERE, 'hep_reference_dump.py'), '--npy', os.path.join(d, 'input.npy'),
                                '--json', os.path.join(d, 'input.json'), '--out', ref, '--pid', case],
                               capture_output=True, text=True)
            if p.returncode != 0:
                print(case, 'PYTHON FAILED', p.stderr[-2000:])
                continue
        r = subprocess.run([a.hep_check, os.path.join(d, 'input.npy'), os.path.join(d, 'input.json'), ref, '--pid', case],
                           capture_output=True, text=True)
        try:
            out = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            print(case, 'RUST FAILED', r.stdout[-1000:], r.stderr[-2000:])
            continue
        py = json.load(open(os.path.join(ref, 'result.json')))
        row = {
            'case': case,
            'py_none': out['py_result_none'], 'rust_none': out['rust_result_none'],
            'rpeaks_eq': out.get('rpeaks', {}).get('identical'), 'n_rpeaks': out.get('rpeaks', {}).get('n_py'),
            'flip_eq': out.get('flipped', {}).get('identical'), 'flipped': out.get('flipped', {}).get('py'),
            'hep_rel': out.get('hep', {}).get('max_rel_diff'), 'ecg_rel': out.get('ecg_hep', {}).get('max_rel_diff'),
            'windows': out.get('windows'), 'log_eq': out.get('log_identical'),
            'mask_eq': out.get('intermediates', {}).get('mask0', {}).get('identical'),
            'xqrs_eq': out.get('intermediates', {}).get('xqrs', {}).get('identical'),
            'py_s': py.get('t_worker_s'), 'rust_s': out.get('rust_worker_s'),
            'rust_error': out.get('rust_error'), 'py_err': py.get('intermediates', {}).get('error'),
            'ALL': out['ALL_DISCRETE_MATCH'],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    ok = all(r['ALL'] for r in rows)
    print(f'{len(rows)} cases, all discrete outputs match: {ok}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
