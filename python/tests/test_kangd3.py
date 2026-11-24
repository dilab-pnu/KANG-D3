"""Checks of the Python interface (libkangd3.so).

    python3 python/tests/test_kangd3.py [cpu|gpu]

1. against simple-dftd3 (pip install dftd3): energy, forces, virial, fp64, bj and zero damping
2. forces and stress against finite differences of the energy
3. gpu only: fp32 vs fp64, and every threads_per_atom against fp64 (same results)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "test"))
from kangd3 import D3                                     # noqa: E402
from structures import struct_interface, struct_triclinic_small   # noqa: E402

AU = 0.52917726
HA = 27.21138505
device = sys.argv[1] if len(sys.argv) > 1 else "gpu"
ok = True


def report(name, err, tol):
    global ok
    good = err < tol
    ok &= good
    print(f"  {name:48s} {err:9.2e}  (tol {tol:.0e})  {'ok' if good else 'FAIL'}")


def reference(numbers, pos, cell, pbc, damping, rc, rcn):
    from dftd3.interface import DispersionModel, RationalDampingParam, ZeroDampingParam
    cell = cell.copy()
    for d in range(3):
        if not pbc[d]:
            cell[d, d] = 400.0
    m = DispersionModel(numbers, pos / AU, lattice=cell / AU, periodic=np.array([True, True, True]))
    m.set_realspace_cutoff(rc / AU, 0.0, rcn / AU)
    if damping == "bj":     # PBE parameters (as in src/d3_kang_funcpar.h)
        par = RationalDampingParam(s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407, s9=0.0)
    else:
        par = ZeroDampingParam(s6=1.0, s8=0.722, rs6=1.217, rs8=1.0, alp=14.0, s9=0.0)
    r = m.get_dispersion(par, grad=True)
    return r["energy"] * HA, -r["gradient"] * HA / AU, r["virial"] * HA


print(f"device: {device}")
rc, rcn = 30.0, 15.0        # smaller than the defaults to keep the CPU check fast
for name, (numbers, pos, cell, pbc) in [("triclinic_small", struct_triclinic_small()),
                                        ("interface_ppf", struct_interface(False))]:
    for damping in ("bj", "original"):
        d3 = D3(damping, "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device)
        r = d3.compute(numbers, pos, cell, pbc)
        try:
            e, f, w = reference(numbers, pos, cell, pbc, "bj" if damping == "bj" else "zero", rc, rcn)
            print(f"{name} {damping} vs simple-dftd3")
            report("energy (relative)", abs(r["energy"] - e) / abs(e), 1e-5)
            report("forces (max |dF| / max |F|)", np.abs(r["forces"] - f).max() / np.abs(f).max(), 1e-4)
            vir = np.array([w[0, 0], w[1, 1], w[2, 2], w[0, 1], w[0, 2], w[1, 2]])
            report("virial (max |dW| / max |W|)", np.abs(-r["virial"] - vir).max() / np.abs(vir).max(), 1e-4)
        except ImportError:
            print("  simple-dftd3 not installed (pip install dftd3): reference check skipped")

# finite differences (fp64)
numbers, pos, cell, pbc = struct_triclinic_small()
d3 = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device)
r = d3.compute(numbers, pos, cell, pbc)
h = 1e-4
print("finite differences (triclinic_small, fp64)")
fd = np.zeros((4, 3))
for a in range(4):
    for k in range(3):
        p1, p2 = pos.copy(), pos.copy()
        p1[a, k] += h
        p2[a, k] -= h
        fd[a, k] = -(d3.compute(numbers, p1, cell, pbc)["energy"] - d3.compute(numbers, p2, cell, pbc)["energy"]) / (2 * h)
report("forces vs -dE/dx", np.abs(fd - r["forces"][:4]).max() / np.abs(r["forces"]).max(), 1e-6)
vol = abs(np.linalg.det(cell))
st = np.zeros(6)
voigt = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
hs = 1e-6     # small strain: a larger one moves pairs across the cutoff
for v, (i, j) in enumerate(voigt):
    def energy(eps):
        strain = np.eye(3)
        strain[i, j] += eps / (2 if i != j else 1)
        strain[j, i] += eps / 2 if i != j else 0
        return d3.compute(numbers, pos @ strain.T, cell @ strain.T, pbc)["energy"]
    st[v] = (energy(hs) - energy(-hs)) / (2 * hs) / vol
report("stress vs (1/V) dE/d(strain)", np.abs(st - r["stress"]).max() / np.abs(r["stress"]).max(), 1e-5)

# forces-only mode (energy=False): no energy/virial buffer is written; forces unchanged, energy/virial NaN
print(f"forces-only path ({device})")
rf = d3.compute(numbers, pos, cell, pbc, energy=False)
report("forces-only vs energy-mode forces", np.abs(rf["forces"] - r["forces"]).max() / np.abs(r["forces"]).max(), 1e-12)
report("forces-only energy is NaN", 0.0 if np.isnan(rf["energy"]) else 1.0, 0.5)

# an atom type outside 0..ntypes-1 must be rejected by the C API (it indexes tables directly)
bad_types = d3._types(numbers).copy()
bad_types[0] = 999
good_types = d3._types
d3._types = lambda _numbers: bad_types
try:
    d3.compute(numbers, pos, cell, pbc)
    rejected = False
except RuntimeError:
    rejected = True
finally:
    d3._types = good_types
report("out-of-range atom type is rejected", 0.0 if rejected else 1.0, 0.5)

# optional speed-ups: prune must not change anything, fast_math only the last digits
print("prune / fast_math against the reference path, prune no + math strict (cutoffs 30 / 15 A)")
for name, (numbers, pos, cell, pbc) in [("triclinic_small", struct_triclinic_small()),
                                        ("interface_ppf", struct_interface(False)),
                                        ("interface_ppp", struct_interface(True))]:
    for prec, tol_fast in (("fp64", 1e-12), ("fp32", 2e-5)):
        kw = dict(cutoff=rc, cn_cutoff=rcn, precision=prec, device=device, fast_math=False)
        base = D3("bj", "pbe", prune=False, **kw).compute(numbers, pos, cell, pbc)
        fmax = np.abs(base["forces"]).max()
        for damping in ("bj", "original"):
            b = base if damping == "bj" else D3(damping, "pbe", prune=False, **kw).compute(numbers, pos, cell, pbc)
            r = D3(damping, "pbe", prune=True, **kw).compute(numbers, pos, cell, pbc)
            report(f"{name} {prec} {damping} prune: max |dF| (must be 0)", np.abs(r["forces"] - b["forces"]).max(), 1e-300)
            report(f"{name} {prec} {damping} prune: |dE| (must be 0)", abs(r["energy"] - b["energy"]), 1e-300)
        kw["fast_math"] = True
        r = D3("bj", "pbe", prune=True, **kw).compute(numbers, pos, cell, pbc)
        report(f"{name} {prec} bj fast_math: max |dF| / max |F|", np.abs(r["forces"] - base["forces"]).max() / fmax, tol_fast)
        report(f"{name} {prec} bj fast_math: |dE| / |E|", abs(r["energy"] - base["energy"]) / abs(base["energy"]), tol_fast)

if device == "gpu":
    numbers, pos, cell, pbc = struct_interface(True)
    ref = D3("bj", "pbe", precision="fp64", kernel="thread").compute(numbers, pos, cell, pbc)
    print("gpu: interface_ppp (1,002 atoms), default cutoffs, against fp64 one thread per atom")
    for tpa in (2, 8, 32, 128, 256, 512):
        r = D3("bj", "pbe", precision="fp64", threads_per_atom=tpa).compute(numbers, pos, cell, pbc)
        report(f"fp64 threads_per_atom {tpa}: max |dF| (eV/A)", np.abs(r["forces"] - ref["forces"]).max(), 1e-10)
    d = D3("bj", "pbe")
    r = d.compute(numbers, pos, cell, pbc)
    report(f"fp32 auto ({d.threads_per_atom} threads/atom): max |dF| (eV/A)", np.abs(r["forces"] - ref["forces"]).max(), 1e-5)
    report("fp32 auto: |dE| per atom (eV)", abs(r["energy"] - ref["energy"]) / len(numbers), 1e-6)

print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
