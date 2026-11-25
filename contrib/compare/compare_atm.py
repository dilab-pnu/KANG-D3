#!/usr/bin/env python3
"""ATM accuracy: energy, forces and pressure of D3(BJ)+ATM against simple-dftd3 and LASP-D3.

    python3 compare_atm.py [--data examples/slab_pe.data,examples/water85.data,examples/hea_fcc_n4_256.data]
                           [--impl kangd3_fp64,kangd3,lasp_d3] [--out results.txt]

One static evaluation (no MD) of each data file, PBE, BJ damping, s9 = 1. Reference: simple-dftd3
(CPU, fp64). Cutoffs follow dftd3 (dispersion 50.2021628 A, CN 21.1670904 A, ATM 21.1670904 A).
Every code is run with and without ATM; "total" compares the full D3(BJ)+ATM result, "ATM part"
compares (with ATM - without ATM), i.e. the three-body term alone.

Pressure P = -tr(sigma)/3, sigma = (1/V) dE/d(strain) (ASE sign), reported in bar.
The reference stress sign is checked against a finite difference of the reference energy under
hydrostatic strain, so a convention error cannot hide behind the comparison.

KANG-D3 library: build it with -DKANGD3_PARAM_AU_TO_ANG=0.529177210903 (contrib/slurm/bench/submit_compare_atm.sbatch
does), because simple-dftd3 converts the tabulated radii with the CODATA Bohr radius and the default
build with 0.52917726. This removes the constant offset (ATM part agrees to ~1e-9 eV); a ~1e-6 eV
residual in the two-body part remains from the rounded r2r4 tables.

Needs: pip install dftd3 (conda env d3cmp), libkangd3.so (python/kangd3), and for lasp_d3
LASPD3_LIB=/path/to/libd3.so (contrib/slurm/build/build-laspd3.sh). Missing codes are skipped.
LASP-D3 multiplies the CN counting function by tanh^3(Rcn - r), so its energy differs slightly
from standard D3 near the CN cutoff; that difference is not an ATM error.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "python"))
AU = 0.52917726                 # A per Bohr
HA = 27.21138505                # eV per Hartree
BAR = 1.602176634e6             # bar per eV/A^3
RC, RCN = 50.2021628, 21.1670904
RATM = float(os.environ.get("D3CMP_RATM", "21.1670904"))     # ATM cutoff (A); env only for convergence tests
PBE_BJ = dict(s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407)
MASS_Z = {1.008: 1, 12.011: 6, 15.999: 8, 26.9815385: 13, 51.9961: 24, 54.938: 25, 55.845: 26,
          58.9332: 27, 58.6934: 28}


def read_data(path):
    """LAMMPS data file (atomic or molecular style, orthogonal box) -> Z, positions (A), cell (A)."""
    box, masses, atoms, sec, style = {}, {}, [], None, "atomic"
    for ln in Path(path).read_text().splitlines():
        t = ln.split("#")[0].split()
        if t and t[0] == "Atoms":
            sec = "Atoms"
            style = "molecular" if "molecular" in ln else "atomic"
            continue
        if not t:
            continue
        if len(t) >= 4 and t[2].endswith("lo"):
            box[t[2][0]] = float(t[1]) - float(t[0])
        elif t[0] == "Masses":
            sec = "Masses"
        elif t[0][0].isalpha():
            sec = None
        elif sec == "Masses":
            masses[int(t[0])] = float(t[1])
        elif sec == "Atoms":
            if style == "molecular":
                atoms.append((int(t[2]), *map(float, t[3:6])))
            else:
                atoms.append((int(t[1]), *map(float, t[2:5])))
    zmap = {k: MASS_Z[min(MASS_Z, key=lambda m: abs(m - v))] for k, v in masses.items()}
    z = np.array([zmap[a[0]] for a in atoms])
    pos = np.array([a[1:] for a in atoms])
    return z, pos, np.diag([box["x"], box["y"], box["z"]])


# ---------------------------------------------------------------- codes: (E eV, F eV/A, sigma 3x3 eV/A^3)
def run_simple_dftd3(z, pos, cell, atm):
    from dftd3.interface import DispersionModel, RationalDampingParam
    par = RationalDampingParam(s9=1.0 if atm else 0.0, **PBE_BJ)
    m = DispersionModel(z, pos / AU, lattice=cell / AU, periodic=np.array([True, True, True]))
    m.set_realspace_cutoff(RC / AU, RATM / AU if atm else 0.0, RCN / AU)
    r = m.get_dispersion(par, grad=True)
    vol = abs(np.linalg.det(cell))
    return (r["energy"] * HA, -np.asarray(r["gradient"]) * HA / AU,
            np.asarray(r["virial"]) * HA / vol)           # sign fixed below against a finite difference


def make_kangd3(precision):
    def run(z, pos, cell, atm):
        from kangd3 import D3
        d3 = D3("bj", "pbe", cutoff=RC, cn_cutoff=RCN, precision=precision, atm=atm, rcut3=RATM,
                device=os.environ.get("KANGD3_DEVICE", "gpu"))
        r = d3.compute(z, pos, cell, True)
        s = r["stress"]                                    # Voigt xx yy zz yz xz xy
        sig = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
        return r["energy"], np.asarray(r["forces"]), sig
    return run


def lasp_session(z, atm):
    """LASP-D3 handle for one composition: returns call(pos, cell) -> (E, F, sigma) and close()."""
    import ctypes as C
    lib = C.CDLL(os.environ.get("LASPD3_LIB", "libd3.so"))
    dbl = os.environ.get("LASPD3_DOUBLE") == "1"            # LASP-D3 rebuilt with real_t = double (diagnosis)
    rt, ct = (np.float64, C.c_double) if dbl else (np.float32, C.c_float)
    f32p = np.ctypeslib.ndpointer(rt, flags="C_CONTIGUOUS")
    u16p = np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS")
    n = len(z)
    elems = np.ascontiguousarray(np.unique(z), dtype=np.uint16)
    lib.set_atoms.argtypes = [C.c_void_p, f32p, u16p, C.c_uint64]
    lib.set_cell.argtypes = [C.c_void_p, f32p]
    lib.compute_dispersion_energy_from_handle_status.restype = C.c_uint16
    lib.compute_dispersion_energy_from_handle_status.argtypes = [C.c_void_p, C.POINTER(ct), f32p, f32p]
    lib.free_d3_handle.argtypes = [C.c_void_p]
    lib.init_d3_handle.restype = lib.init_d3_handle_with_atm.restype = C.c_void_p
    if atm:   # (elements, n_el, max_atoms, cutoff, cn_cutoff, atm_cutoff, BJ_DAMPING = 1, PBE = 0), Bohr
        lib.init_d3_handle_with_atm.argtypes = [u16p, C.c_uint64, C.c_uint64, ct, ct, ct, C.c_int, C.c_int]
        h = lib.init_d3_handle_with_atm(elems, len(elems), n, RC / AU, RCN / AU, RATM / AU, 1, 0)
    else:
        lib.init_d3_handle.argtypes = [u16p, C.c_uint64, C.c_uint64, ct, ct, C.c_int, C.c_int]
        h = lib.init_d3_handle(elems, len(elems), n, RC / AU, RCN / AU, 1, 0)
    zz = np.ascontiguousarray(z, dtype=np.uint16)
    f = np.zeros((n, 3), rt)
    s = np.zeros(9, rt)

    def call(pos, cell):
        lib.set_atoms(h, np.ascontiguousarray(pos, dtype=rt), zz, n)
        lib.set_cell(h, np.ascontiguousarray(cell, dtype=rt))
        e = ct()
        st = lib.compute_dispersion_energy_from_handle_status(h, C.byref(e), f, s)
        if st & 1:
            raise RuntimeError("LASP-D3: neighbour list overflow")
        return float(e.value), f.astype(np.float64), s.reshape(3, 3).astype(np.float64)
    return call, lambda: lib.free_d3_handle(h)


def run_lasp_d3(z, pos, cell, atm):
    call, close = lasp_session(z, atm)
    try:
        return call(pos, cell)
    finally:
        close()


IMPLS = {"kangd3_fp64": make_kangd3("fp64"), "kangd3": make_kangd3("fp32"), "lasp_d3": run_lasp_d3}


# ---------------------------------------------------------------- helpers
def pressure_bar(sig):
    return -np.trace(sig) / 3 * BAR


def reference(z, pos, cell, atm):
    """simple-dftd3 with the stress sign fixed by a finite difference of its own energy."""
    e, f, sig = run_simple_dftd3(z, pos, cell, atm)
    d = 1e-4
    ep = run_simple_dftd3(z, pos * (1 + d), cell * (1 + d), atm)[0]
    em = run_simple_dftd3(z, pos * (1 - d), cell * (1 - d), atm)[0]
    dedeps = (ep - em) / (2 * d)                           # tr(dE/d strain) = V tr(sigma)
    tr = np.trace(sig) * abs(np.linalg.det(cell))
    if abs(tr - dedeps) > abs(tr + dedeps):
        sig = -sig
    return e, f, sig, abs(np.trace(sig) * abs(np.linalg.det(cell)) - dedeps)


def fixed_sign(sig, ref_sig):
    """LASP-D3 documents no stress sign: pick the sign that agrees with the reference trace."""
    return sig if abs(np.trace(sig) - np.trace(ref_sig)) <= abs(np.trace(sig) + np.trace(ref_sig)) else -sig


def metrics(a, b, n):
    (ea, fa, sa), (eb, fb, sb) = a, b
    return dict(dE=ea - eb, dE_atom=1e3 * (ea - eb) / n, dF=np.abs(fa - fb).max(),
                relF=np.abs(fa - fb).max() / max(np.abs(fb).max(), 1e-30),
                dP=pressure_bar(sa) - pressure_bar(sb), dS=np.abs(sa - sb).max() * BAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=",".join(f"examples/{n}.data" for n in ("slab_pe", "water85", "hea_fcc_n4_256")))
    ap.add_argument("--impl", default="kangd3_fp64,kangd3,lasp_d3")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None, help="pairwise metrics for plot_atm.py")
    args = ap.parse_args()
    lines = []
    store = {}
    errs = {}                                               # error of each code against the reference

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    out(f"D3(BJ) PBE + ATM (s9 = 1); cutoffs {RC} / CN {RCN} / ATM {RATM} A; reference simple-dftd3 (fp64)")
    for path in args.data.split(","):
        p = Path(path) if Path(path).is_absolute() else REPO / path
        z, pos, cell = read_data(p)
        n = len(z)
        ref1, ref0 = None, None
        try:
            ref1 = reference(z, pos, cell, True)
            ref0 = reference(z, pos, cell, False)
        except Exception as ex:                             # noqa: BLE001
            out(f"{p.name}: simple-dftd3 unavailable ({type(ex).__name__}: {ex})")
            continue
        out(f"\n{p.name}: {n} atoms, cell {np.diag(cell).round(3).tolist()} A")
        out(f"  reference: E = {ref1[0]:.6f} eV (ATM part {ref1[0] - ref0[0]:.6f} eV), "
            f"P = {pressure_bar(ref1[2]):.3f} bar (ATM part {pressure_bar(ref1[2]) - pressure_bar(ref0[2]):.3f} bar), "
            f"max|F_ATM| = {np.abs(ref1[1] - ref0[1]).max():.3e} eV/A; "
            f"stress vs finite difference: {ref1[3] * BAR / abs(np.linalg.det(cell)):.2e} bar")
        out(f"  {'code':<12} {'':<9} {'dE (eV)':>11} {'dE/N (meV)':>11} {'max dF (eV/A)':>14} {'dF/Fmax':>9} {'dP (bar)':>10} {'max dsigma (bar)':>17}")
        r1, r0 = ref1[:3], ref0[:3]
        res = store[p.name] = {"atoms": n, "simple_dftd3": (r1, r0)}
        for name in args.impl.split(","):
            try:
                a1 = IMPLS[name](z, pos, cell, True)
                a0 = IMPLS[name](z, pos, cell, False)
                if name == "lasp_d3":
                    a1 = (*a1[:2], fixed_sign(a1[2], r1[2]))
                    a0 = (*a0[:2], fixed_sign(a0[2], r0[2]))
            except Exception as ex:                         # noqa: BLE001
                out(f"  {name:<12} skipped: {type(ex).__name__}: {str(ex)[:90]}")
                continue
            res[name] = (a1, a0)
            part = lambda x, y: (x[0] - y[0], x[1] - y[1], x[2] - y[2])     # noqa: E731
            for label, m in (("total", metrics(a1, r1, n)), ("ATM part", metrics(part(a1, a0), part(r1, r0), n))):
                errs.setdefault(p.name, {}).setdefault(label, {})[name] = {k: float(v) for k, v in m.items()}
                out(f"  {name:<12} {label:<9} {m['dE']:11.3e} {m['dE_atom']:11.3e} {m['dF']:14.3e} {m['relF']:9.2e} "
                    f"{m['dP']:10.3e} {m['dS']:17.3e}")
    # pairwise differences between the codes (KANG-D3 fp32 in the middle); ATM part = with - without
    pairs = [("simple_dftd3", "kangd3"), ("kangd3", "lasp_d3"), ("simple_dftd3", "lasp_d3")]
    part = lambda x, y: tuple(x[i] - y[i] for i in range(3))            # noqa: E731
    js = {}
    out("\npairwise differences (KANG-D3 = fp32 library; LASP-D3 = fp32):")
    for sname, res in store.items():
        for a, b in pairs:
            if a in res and b in res:
                for label, fa, fb in (("total", res[a][0], res[b][0]), ("ATM part", part(*res[a]), part(*res[b]))):
                    m = metrics(fa, fb, res["atoms"])
                    js.setdefault(sname, {}).setdefault(label, {})[f"{a}|{b}"] = {k: float(v) for k, v in m.items()}
                    out(f"  {sname:<22} {a:>12} - {b:<12} {label:<9} dE/N {m['dE_atom']:10.3e} meV  max dF {m['dF']:10.3e} eV/A  dP {m['dP']:10.3e} bar")
    if args.json:
        import json
        Path(args.json).write_text(json.dumps({"pairs": js, "errors": errs}, indent=1))
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
