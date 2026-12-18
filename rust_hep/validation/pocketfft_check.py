"""Bitwise check of the Rust pocketfft port (dsp::fft::rfft/irfft) against scipy.fft.

usage: python pocketfft_check.py YASA_CHECK_BIN WORKDIR [n1 n2 ...]
Runs `yasa_check --probe-fft IN.npy OUT` for each length and compares rfft (re/im) and
irfft(rfft(x), n) with scipy.fft bit for bit.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.fft as sf

DEFAULT = [
    1, 2, 3, 5, 6, 7, 11, 13, 14, 17, 22, 26, 49, 53, 77, 91, 97, 101, 121, 143, 169,
    202, 289, 1009, 2018, 3027, 4004, 7 * 7 * 13 * 4, 10007, 20014, 65537, 100003,
    131074, 1000003, 2000006, 15625 * 7, 23 * 29 * 4, 1031 * 1033, 2 * 3 * 5 * 7 * 11 * 13 * 17,
    # resample lengths seen in practice (n_in * 256 / 500 with npad='auto')
    1966080, 3932160, 1474563, 737281, 999983, 1999966,
]


def main():
    exe, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    lengths = [int(a) for a in sys.argv[3:]] or DEFAULT
    rng = np.random.default_rng(12345)
    bad = 0
    for n in lengths:
        x = rng.standard_normal(n)
        np.save(work / "x.npy", x)
        subprocess.run([exe, "--probe-fft", str(work / "x.npy"), str(work / "o")], check=True,
                       stdout=subprocess.DEVNULL)
        re = np.load(work / "o_re.npy")
        im = np.load(work / "o_im.npy")
        inv = np.load(work / "o_inv.npy")
        X = sf.rfft(x)
        y = sf.irfft(X, n)
        ok_f = np.array_equal(re.view(np.uint64), X.real.view(np.uint64)) and np.array_equal(
            im.view(np.uint64), X.imag.view(np.uint64))
        ok_i = np.array_equal(inv.view(np.uint64), y.view(np.uint64))
        dfw = max(np.max(np.abs(re - X.real)), np.max(np.abs(im - X.imag)))
        dinv = np.max(np.abs(inv - y))
        nbad_f = int(np.sum(re != X.real) + np.sum(im != X.imag))
        nbad_i = int(np.sum(inv != y))
        print(f"n={n:>8} fwd {'OK ' if ok_f else 'BAD'} ({nbad_f} diff, max {dfw:.3g})  "
              f"inv {'OK ' if ok_i else 'BAD'} ({nbad_i} diff, max {dinv:.3g})", flush=True)
        bad += (not ok_f) + (not ok_i)
    print("ALL BITWISE" if bad == 0 else f"{bad} mismatching transforms")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
