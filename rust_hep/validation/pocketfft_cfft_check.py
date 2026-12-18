"""Bitwise check of yasa::pocketfft::cfft (pocketfft c2c incl. pass7/11/generic/Bluestein)
against numpy.fft.fft / ifft and scipy.fft.fft / ifft.

usage: python pocketfft_cfft_check.py YASA_CHECK_BIN WORKDIR [n1 n2 ...]
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.fft as sf

DEFAULT = [1, 2, 3, 7, 8, 11, 13, 16, 22, 49, 56, 77, 88, 97, 121, 169, 256, 500, 1000, 1009,
           2048, 3000, 7680, 10007, 65536, 100003, 77 * 13 * 8, 2 * 3 * 5 * 7 * 11 * 13 * 17,
           1000003]


def bits_equal(a, b):
    return np.array_equal(np.ascontiguousarray(a).view(np.uint64), np.ascontiguousarray(b).view(np.uint64))


def main():
    exe, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    lengths = [int(a) for a in sys.argv[3:]] or DEFAULT
    rng = np.random.default_rng(7)
    bad = 0
    for n in lengths:
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        np.save(work / "c_re.npy", x.real.copy())
        np.save(work / "c_im.npy", x.imag.copy())
        subprocess.run([exe, "--probe-cfft", str(work / "c"), str(work / "o")], check=True,
                       stdout=subprocess.DEVNULL)
        f = np.load(work / "o_fre.npy") + 1j * np.load(work / "o_fim.npy")
        i = np.load(work / "o_ire.npy") + 1j * np.load(work / "o_iim.npy")
        res = []
        for name, ref_f, ref_i in [("numpy", np.fft.fft(x), np.fft.ifft(x)),
                                   ("scipy", sf.fft(x), sf.ifft(x))]:
            ok = (bits_equal(f.real, ref_f.real) and bits_equal(f.imag, ref_f.imag)
                  and bits_equal(i.real, ref_i.real) and bits_equal(i.imag, ref_i.imag))
            res.append(f"{name} {'OK ' if ok else 'BAD'} (max {max(np.abs(f - ref_f).max(), np.abs(i - ref_i).max()):.3g})")
            bad += not ok
        print(f"n={n:>8} " + "  ".join(res), flush=True)
    print("ALL BITWISE" if bad == 0 else f"{bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
