"""fp32 accuracy of two builds of libkangd3.so (e.g. --fmad=false and --fmad=true) against fp64.

    python3 python/tests/compare_libs.py LIB_STRICT LIB_OTHER

The fp64 reference is computed with LIB_STRICT (one thread per atom). Both libraries are run in
fp32 with the default settings; the errors against fp64 and the difference between the two
libraries are printed. Needs a GPU. Build the libraries in separate directories:
    cmake -S lib -B /tmp/lib_strict -D CMAKE_CUDA_ARCHITECTURES=89 -D KANGD3_FMAD=OFF && cmake --build /tmp/lib_strict -j
    cmake -S lib -B /tmp/lib_fmad -D CMAKE_CUDA_ARCHITECTURES=89 -D KANGD3_FMAD=ON && cmake --build /tmp/lib_fmad -j
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "test"))
from kangd3 import D3                                     # noqa: E402
from structures import struct_interface, struct_triclinic_small   # noqa: E402

if len(sys.argv) != 3:
    raise SystemExit("usage: python3 python/tests/compare_libs.py LIB_STRICT LIB_OTHER")
lib_a, lib_b = sys.argv[1], sys.argv[2]
print(f"{'system':18s} {'damping':9s} {'lib':8s} {'max|dF| vs fp64':>16s} {'|dE|/atom vs fp64':>18s}   (eV/A, eV)")
worse = False
for name, (numbers, pos, cell, pbc) in [("interface_ppp", struct_interface(True)),
                                        ("interface_ppf", struct_interface(False)),
                                        ("triclinic_small", struct_triclinic_small())]:
    for damping in ("bj", "original"):
        ref = D3(damping, "pbe", precision="fp64", kernel="thread", library=lib_a).compute(numbers, pos, cell, pbc)
        res = {}
        errs = {}
        for tag, lib in (("strict", lib_a), ("other", lib_b)):
            r = D3(damping, "pbe", library=lib).compute(numbers, pos, cell, pbc)
            res[tag] = r
            dF = np.abs(r["forces"] - ref["forces"]).max()
            dE = abs(r["energy"] - ref["energy"]) / len(numbers)
            print(f"{name:18s} {damping:9s} {tag:8s} {dF:16.3e} {dE:18.3e}")
            errs[tag] = (dF, dE)
        worse |= errs["other"][0] > 1.5 * errs["strict"][0] + 1e-9
        print(f"{'':18s} {'':9s} {'a vs b':8s} {np.abs(res['strict']['forces'] - res['other']['forces']).max():16.3e}")
print("OTHER LIBRARY LESS ACCURATE (force error > 1.5 x strict)" if worse else "OTHER LIBRARY NOT LESS ACCURATE")
