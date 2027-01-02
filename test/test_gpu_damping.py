#!/usr/bin/env python3
"""Full GPU verification of all 119 (damping, functional) entries in src/d3_kang_funcpar*.h.

Dual oracle against simple-dftd3:
  1. Explicit-parameter oracle (all 119/119): passes the header parameters directly to simple-dftd3,
     checking energy, forces, and virial in fp64 and fp32 on a 36-atom Al/C/H triclinic periodic cell.
  2. DB-name oracle: resolves each functional via simple-dftd3's built-in method database to verify
     the header table values themselves (known 4-decimal vs 8-decimal rounding difference: bj/r2scan).

Also checks central finite-difference forces, forces-only mode (energy=False), fast_math consistency,
and fail-closed rejection of unsupported (damping, functional) combinations.

Run with PYTHONPATH=<repo>/python (and KANGD3_LIB=<libkangd3.so> if not next to the package).
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
from dftd3.interface import (
    DispersionModel,
    ModifiedRationalDampingParam,
    ModifiedZeroDampingParam,
    RationalDampingParam,
    ZeroDampingParam,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "python"))
from kangd3 import D3

BOHR = 0.52917721090449243
HARTREE = 27.211386245988
CUT, CNCUT = 50.2, 20.0

TABLE_SPECS = (
    ("src/d3_kang_funcpar.h", "ZERO", "original", 48),
    ("src/d3_kang_funcpar.h", "BJ", "bj", 55),
    ("src/d3_kang_funcpar_m.h", "ZEROM", "zerom", 8),
    ("src/d3_kang_funcpar_m.h", "BJM", "bjm", 8),
)
KINDS = {
    "original": ZeroDampingParam,
    "bj": RationalDampingParam,
    "zerom": ModifiedZeroDampingParam,
    "bjm": ModifiedRationalDampingParam,
}
DB_ALIASES = {
    "b-p": ["bp86"],
    "b-lyp": ["blyp"],
    "b3-lyp": ["b3lyp"],
    "lc-wpbe": ["lcwpbe"],
    "o-pbe": ["opbe"],
    "opbe": ["o-pbe"],
    "m052x": ["m05-2x"],
    "m062x": ["m06-2x"],
    "m06hf": ["m06-hf"],
    "m06l": ["m06-l"],
    "b2-plyp": ["b2plyp"],
    "b2gp-plyp": ["b2gpplyp"],
    "bh-lyp": ["bhlyp"],
    "o-lyp": ["olyp"],
    "b97-d": ["b97d"],
    "cam-b3lyp": ["camb3lyp"],
    "rpw86-pbe": ["rpw86pbe"],
    "dsd-blyp": ["dsdblyp"],
    "dsd-blyp-fc": ["dsdblypfc"],
    "pbeh-3c": ["pbeh3c"],
    "pbeh3c": ["pbeh-3c"],
    "wb97m": ["wb97mv", "wb97m-v", "wb97md3bj"],
    "hf3c": ["hf-3c"],
}
# SevenNet's pair_d3.cu stores r2scan rounded to 4 decimals (0.4948, 0.7898, 5.7308),
# whereas simple-dftd3 stores the 8-decimal Ehlert 2021 values (~2.02e-4 relative energy diff).
KNOWN_DB_DIFF = {("bj", "r2scan")}

SPECIAL_CASES = (
    ("bj", "r2scan"),
    ("bj", "ssb"),
    ("original", "slater-dirac-exchange"),
    ("original", "m062x"),
    ("zerom", "pbe"),
    ("zerom", "b-p"),
    ("zerom", "b2-plyp"),
    ("bjm", "b3-lyp"),
)

ROW_RE = re.compile(r'\{"([^"]+)",\s*([-+0-9.eE]+),\s*([-+0-9.eE]+),\s*([-+0-9.eE]+),\s*([-+0-9.eE]+)\}')


def load_header_tables():
    """Parse all (damping, functional, s6, p1, s8, p2) rows directly from src/d3_kang_funcpar*.h."""
    entries = []
    counts = {}
    for rel_path, tag, damping_name, expected in TABLE_SPECS:
        with open(REPO / rel_path, encoding="utf-8") as f:
            txt = f.read()
        m = re.search(rf"FUNCPAR_{tag}\[\]\s*=\s*\{{(.*?)\}};", txt, re.S)
        if m is None:
            raise RuntimeError(f"FUNCPAR_{tag} not found in {rel_path}")
        rows = ROW_RE.findall(m.group(1))
        if len(rows) != expected:
            raise AssertionError(f"FUNCPAR_{tag}: expected {expected} entries, parsed {len(rows)}")
        counts[tag] = len(rows)
        for name, s6, p1, s8, p2 in rows:
            entries.append((damping_name, name, float(s6), float(p1), float(s8), float(p2)))
    if len(entries) != 119:
        raise AssertionError(f"expected 119 total entries, parsed {len(entries)}")
    return entries, counts


def structure():
    """Deterministic 36-atom Al/C/H rattled triclinic periodic cell (all 6 element pairs active)."""
    cell = np.array(
        [
            [12.0, 0.0, 0.0],
            [1.4, 12.0, 0.0],
            [0.8, -1.1, 14.4],
        ],
        dtype=np.float64,
    )
    frac = np.array(
        [[i / 3.0, j / 3.0, k / 4.0] for i in range(3) for j in range(3) for k in range(4)],
        dtype=np.float64,
    )
    pos = frac @ cell + np.random.default_rng(3).normal(scale=0.14, size=(36, 3))
    numbers = np.array([13, 6, 1] * 12, dtype=np.int32)
    return numbers, pos, cell


def eval_simple_dftd3(model, par):
    res = model.get_dispersion(par, grad=True)
    sig = res["virial"]
    vir = -np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[0, 1], sig[0, 2], sig[1, 2]], dtype=np.float64) * HARTREE
    return float(res["energy"] * HARTREE), -res["gradient"] * HARTREE / BOHR, vir


def explicit_param(kind, s6, p1, s8, p2):
    if kind == "original":
        return ZeroDampingParam(s6=s6, rs6=p1, s8=s8, rs8=p2, alp=14.0, s9=0.0)
    if kind in ("bj", "bjm"):
        return RationalDampingParam(s6=s6, a1=p1, s8=s8, a2=p2, s9=0.0)
    if kind == "zerom":
        return ModifiedZeroDampingParam(s6=s6, rs6=p1, s8=s8, rs8=1.0, bet=p2, alp=14.0, s9=0.0)
    raise ValueError(f"unknown damping kind: {kind}")


def db_candidates(name):
    cands = [name, name.replace("-", "")]
    cands.extend(DB_ALIASES.get(name, []))
    return list(dict.fromkeys(cands))


def _nanmax(a, b):
    return float("nan") if (np.isnan(a) or np.isnan(b)) else max(a, b)


def resolve_db_param(kind, name):
    cls = KINDS[kind]
    last_err = None
    for cand in db_candidates(name):
        try:
            return cls(method=cand), cand
        except Exception as ex:
            last_err = f"{type(ex).__name__}: {ex}"
    return None, last_err


def rel_errs(e, f, w, e_ref, f_ref, w_ref):
    e_scale = max(abs(e_ref), 1e-12)
    f_scale = max(float(np.abs(f_ref).max()), 1e-12)
    w_scale = max(float(np.abs(w_ref).max()), 1e-12)
    return (
        abs(e - e_ref) / e_scale,
        float(np.abs(f - f_ref).max()) / f_scale,
        float(np.abs(w - w_ref).max()) / w_scale,
    )


def main():
    entries, counts = load_header_tables()
    numbers, pos, cell = structure()
    n = len(numbers)
    model = DispersionModel(numbers, pos / BOHR, lattice=cell / BOHR, periodic=np.array([True, True, True]))
    model.set_realspace_cutoff(CUT / BOHR, 0.0, CNCUT / BOHR)

    print(f"Loaded header tables: {counts} (total={len(entries)})")
    print(f"{n} atoms (Al/C/H triclinic), cutoffs {CUT} / {CNCUT} A")
    print(f"{'damp':9s} {'func':22s} {'db':14s} {'fp64 dE/dF/dW':>24s} {'fp32 dE/dF/dW':>24s} {'db rel':>10s}")

    ok = True
    checked = 0
    no_db = []
    worst_exp = {"fp64": [0.0, 0.0, 0.0], "fp32": [0.0, 0.0, 0.0]}
    worst_db_other = 0.0
    r2scan_db_err = None

    for kind, fn, s6, p1, s8, p2 in entries:
        e_exp, f_exp, w_exp = eval_simple_dftd3(model, explicit_param(kind, s6, p1, s8, p2))
        par_db, db_name = resolve_db_param(kind, fn)
        if par_db is None:
            no_db.append((kind, fn, db_name))
            db_str = "MISSING"
            db_max = float("nan")
            ok = False
        else:
            e_db, f_db, w_db = eval_simple_dftd3(model, par_db)
            db_err = rel_errs(e_db, f_db, w_db, e_exp, f_exp, w_exp)
            db_max = float(np.max(db_err))
            db_str = db_name
            if (kind, fn) in KNOWN_DB_DIFF:
                r2scan_db_err = db_max
                if not (np.isfinite(db_max) and db_max < 5e-4):
                    print(f"  FAIL KNOWN_DB_DIFF {(kind, fn)}: db_max={db_max:.3e} >= 5e-4")
                    ok = False
            else:
                worst_db_other = _nanmax(worst_db_other, db_max)
                if not (np.isfinite(db_max) and db_max < 1e-5):
                    print(f"  FAIL DB oracle {(kind, fn)} (db={db_name}): db_err={db_err}")
                    ok = False

        err_pair = {}
        for prec, tols in (("fp64", (1e-5, 1e-5, 1e-5)), ("fp32", (5e-5, 2e-4, 5e-5))):
            d3 = D3(damping=kind, functional=fn, cutoff=CUT, cn_cutoff=CNCUT, precision=prec)
            r = d3.compute(numbers, pos, cell, pbc=True)
            finite = bool(
                np.isfinite(r["energy"]) and np.isfinite(r["forces"]).all() and np.isfinite(r["virial"]).all()
            )
            if not finite:
                print(f"  FAIL non-finite output: {kind}/{fn} {prec}")
                ok = False
                err_pair[prec] = (float("inf"), float("inf"), float("inf"))
                continue
            errs = rel_errs(r["energy"], r["forces"], r["virial"], e_exp, f_exp, w_exp)
            err_pair[prec] = errs
            for k in range(3):
                worst_exp[prec][k] = _nanmax(worst_exp[prec][k], errs[k])
            if not all(np.isfinite(x) and x < t for x, t in zip(errs, tols)):
                print(f"  FAIL explicit oracle {kind}/{fn} {prec}: errs={errs} tols={tols}")
                ok = False

        checked += 1
        e64 = f"{err_pair['fp64'][0]:.1e}/{err_pair['fp64'][1]:.1e}/{err_pair['fp64'][2]:.1e}"
        e32 = f"{err_pair['fp32'][0]:.1e}/{err_pair['fp32'][1]:.1e}/{err_pair['fp32'][2]:.1e}"
        note = " *" if (kind, fn) in KNOWN_DB_DIFF else ""
        print(f"{kind:9s} {fn:22s} {db_str:14s} {e64:>24s} {e32:>24s} {db_max:9.1e}{note}")

    if checked != 119:
        print(f"FAIL: expected checked == 119, got {checked}")
        ok = False
    if no_db:
        print(f"FAIL: unresolved simple-dftd3 DB entries ({len(no_db)}): {no_db}")
        ok = False
    print(f"\nChecked: {checked}/119  no_db: {len(no_db)}")
    print(
        f"Worst explicit oracle fp64 (dE/dF/dW): {worst_exp['fp64'][0]:.2e} / {worst_exp['fp64'][1]:.2e} / {worst_exp['fp64'][2]:.2e}"
    )
    print(
        f"Worst explicit oracle fp32 (dE/dF/dW): {worst_exp['fp32'][0]:.2e} / {worst_exp['fp32'][1]:.2e} / {worst_exp['fp32'][2]:.2e}"
    )
    print(f"Worst DB oracle (118 exact entries): {worst_db_other:.2e}")
    if r2scan_db_err is not None:
        print(f"Known DB rounding diff (* bj/r2scan, 4-dec header vs 8-dec Ehlert 2021): {r2scan_db_err:.3e} (< 5e-4)")

    # Special cases: central FD forces (fp64), energy=False (fp64/fp32), fast_math (fp64/fp32)
    print("\n=== Special cases: FD forces, energy=False, fast_math ===")
    h = 1e-4
    # Pick one Al (13), C (6), H (1) atom each farthest from the hard 20.0/50.2 A cutoffs
    # (min margin >= 1.7e-3 A >> h; atom 1 has a periodic image at 50.200020 A).
    fd_atoms = (9, 4, 2)
    for kind, fn in SPECIAL_CASES:
        d64_strict = D3(damping=kind, functional=fn, cutoff=CUT, cn_cutoff=CNCUT, precision="fp64", fast_math=False)
        r_base = d64_strict.compute(numbers, pos, cell, pbc=True)
        if not (np.isfinite(r_base["energy"]) and np.isfinite(r_base["forces"]).all()):
            worst_fd = float("nan")
        else:
            f_scale = max(float(np.abs(r_base["forces"]).max()), 1e-12)
            worst_fd = 0.0
            for ai in fd_atoms:
                for comp in range(3):
                    pp, pm = pos.copy(), pos.copy()
                    pp[ai, comp] += h
                    pm[ai, comp] -= h
                    ep = d64_strict.compute(numbers, pp, cell, pbc=True)["energy"]
                    em = d64_strict.compute(numbers, pm, cell, pbc=True)["energy"]
                    if not (np.isfinite(ep) and np.isfinite(em)):
                        worst_fd = float("nan")
                    else:
                        f_fd = -(ep - em) / (2.0 * h)
                        worst_fd = _nanmax(worst_fd, abs(f_fd - r_base["forces"][ai, comp]) / f_scale)
        ok_fd = bool(np.isfinite(worst_fd) and worst_fd < 1e-6)
        ok &= ok_fd

        ok_nf = True
        ok_fm = True
        for prec, tol_nf, tol_fm_bj in (("fp64", 1e-12, 1e-12), ("fp32", 1e-5, 2e-5)):
            d_s = D3(damping=kind, functional=fn, cutoff=CUT, cn_cutoff=CNCUT, precision=prec, fast_math=False)
            d_f = D3(damping=kind, functional=fn, cutoff=CUT, cn_cutoff=CNCUT, precision=prec, fast_math=True)
            rs = d_s.compute(numbers, pos, cell, pbc=True, energy=True)
            rf = d_f.compute(numbers, pos, cell, pbc=True, energy=True)
            r_noev = d_f.compute(numbers, pos, cell, pbc=True, energy=False)
            fs = max(float(np.abs(rf["forces"]).max()), 1e-12)
            df_nf = float(np.abs(r_noev["forces"] - rf["forces"]).max()) / fs
            nan_ok = bool(np.isnan(r_noev["energy"]) and np.isnan(r_noev["virial"]).all())
            ok_nf &= bool(np.isfinite(df_nf) and df_nf < tol_nf and nan_ok)

            df_fm = float(np.abs(rf["forces"] - rs["forces"]).max())
            de_fm = abs(rf["energy"] - rs["energy"])
            dw_fm = float(np.abs(rf["virial"] - rs["virial"]).max())
            if kind in ("original", "zerom"):
                ok_fm &= bool(
                    np.isfinite(df_fm)
                    and np.isfinite(de_fm)
                    and np.isfinite(dw_fm)
                    and df_fm == 0.0
                    and de_fm == 0.0
                    and dw_fm == 0.0
                )
            else:
                e_sc = max(abs(rs["energy"]), 1e-12)
                f_sc = max(float(np.abs(rs["forces"]).max()), 1e-12)
                w_sc = max(float(np.abs(rs["virial"]).max()), 1e-12)
                ok_fm &= bool(
                    np.isfinite(df_fm)
                    and np.isfinite(de_fm)
                    and np.isfinite(dw_fm)
                    and df_fm / f_sc < tol_fm_bj
                    and de_fm / e_sc < tol_fm_bj
                    and dw_fm / w_sc < tol_fm_bj
                )
        ok &= ok_nf and ok_fm
        print(
            f"  {kind:9s} {fn:22s} FD={worst_fd:.2e} ({'ok' if ok_fd else 'FAIL'})  "
            f"noev={'ok' if ok_nf else 'FAIL'}  fast_math={'ok' if ok_fm else 'FAIL'}"
        )

    # Fail-closed negative checks
    print("\n=== Fail-closed negative checks ===")
    for kind, fn, expect_msg in (
        ("zerom", "r2scan", "functional r2scan unknown for zerom"),
        ("bjm", "pbesol", "functional pbesol unknown for bjm"),
        ("bad_damping", "pbe", "unknown damping bad_damping"),
    ):
        try:
            D3(damping=kind, functional=fn, cutoff=CUT, cn_cutoff=CNCUT)
            rejected = False
            detail = "no error"
        except RuntimeError as ex:
            rejected = expect_msg in str(ex)
            detail = str(ex)
        ok &= rejected
        print(f"  rejects ({kind}, {fn}): {'PASS' if rejected else 'FAIL'} ({detail[:80]})")

    print("\nGPU damping test:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
