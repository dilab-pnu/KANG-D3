#!/usr/bin/env python3
"""Suite C: Unified KANG-D3 v0.1.0 three-body ATM benchmark (LAMMPS, Python, rcut3 sweep)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

from common import (
    AU,
    CN_CUTOFF,
    CUTOFF,
    HA,
    RCUT3,
    REPO,
    STRUCTS,
    TIERS,
    VERSION,
    atm_lammps_warmup_steps,
    classify_failure,
    load_lammps_replicated,
    parse_lammps_loop_ms,
    sample_gpu_mem,
    tier_atoms,
    tier_to_k,
    time_python_calls,
    to_text,
    write_manifest,
)

PBE_BJ = dict(s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407)
ATM_TIERS = TIERS[:6]  # T1..T6 (~300 to ~131k atoms)


def make_atm_runner(impl: str, rcut3: float = RCUT3):
    sys.path.insert(0, str(REPO / "python"))

    if impl in ("kangd3", "kangd3_fp64"):
        from kangd3 import D3
        prec = "fp64" if impl == "kangd3_fp64" else "fp32"
        d3 = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec, kernel="auto", atm=True, rcut3=rcut3, device="gpu")

        def run(z, pos, cell):
            r = d3.compute(z, pos, cell, True)
            return float(r["energy"]), np.asarray(r["forces"], dtype=np.float64)

        run.d3 = d3
        return run, None

    if impl in ("lasp_d3", "lasp_d3_fp64"):
        import ctypes as C
        dbl = impl == "lasp_d3_fp64"
        lib = C.CDLL(os.environ["LASPD3_LIB_FP64" if dbl else "LASPD3_LIB"])
        rt, ct = (np.float64, C.c_double) if dbl else (np.float32, C.c_float)
        fp = np.ctypeslib.ndpointer(rt, flags="C_CONTIGUOUS")
        u16p = np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS")
        lib.init_d3_handle_with_atm.restype = C.c_void_p
        lib.init_d3_handle_with_atm.argtypes = [u16p, C.c_uint64, C.c_uint64, ct, ct, ct, C.c_int, C.c_int]
        lib.set_atoms.argtypes = [C.c_void_p, fp, u16p, C.c_uint64]
        lib.set_cell.argtypes = [C.c_void_p, fp]
        lib.compute_dispersion_energy_from_handle_status.restype = C.c_uint16
        lib.compute_dispersion_energy_from_handle_status.argtypes = [C.c_void_p, C.POINTER(ct), fp, fp]
        st: dict = {}

        def run(z, pos, cell):
            n = len(z)
            if "h" not in st:
                elems = np.ascontiguousarray(np.unique(z), dtype=np.uint16)
                st["h"] = lib.init_d3_handle_with_atm(elems, len(elems), n, CUTOFF / AU, CN_CUTOFF / AU, rcut3 / AU, 1, 0)
                st["z"] = np.ascontiguousarray(z, dtype=np.uint16)
                st["f"] = np.zeros((n, 3), rt)
                st["s"] = np.zeros(9, rt)
            lib.set_atoms(st["h"], np.ascontiguousarray(pos, dtype=rt), st["z"], n)
            lib.set_cell(st["h"], np.ascontiguousarray(cell, dtype=rt))
            e = ct()
            rc = lib.compute_dispersion_energy_from_handle_status(st["h"], C.byref(e), st["f"], st["s"])
            if rc & 1:
                raise RuntimeError("LASP-D3 ATM neighbor overflow")
            return float(e.value), st["f"].astype(np.float64)

        return run, None

    if impl == "simple_dftd3":
        from dftd3.interface import DispersionModel, RationalDampingParam
        par = RationalDampingParam(s9=1.0, **PBE_BJ)

        def run(z, pos, cell):
            m = DispersionModel(z, pos / AU, lattice=cell / AU, periodic=np.array([True, True, True]))
            m.set_realspace_cutoff(CUTOFF / AU, rcut3 / AU, CN_CUTOFF / AU)
            r = m.get_dispersion(par, grad=True)
            return float(r["energy"] * HA), -np.asarray(r["gradient"], dtype=np.float64) * HA / AU

        return run, None

    if impl == "torch_dftd":
        import torch
        from ase import Atoms
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        calc = TorchDFTD3Calculator(damping="bj", xc="pbe", device="cuda", cutoff=CUTOFF, cnthr=CN_CUTOFF, abc=True, dtype=torch.float32)
        st = {}

        def run(z, pos, cell):
            if "a" not in st:
                st["a"] = Atoms(numbers=z, positions=pos, cell=cell, pbc=True)
                st["a"].calc = calc
            st["a"].set_positions(pos)
            calc.reset()
            f = st["a"].get_forces()
            e = float(st["a"].get_potential_energy())
            torch.cuda.synchronize()
            return e, np.asarray(f, dtype=np.float64)

        return run, torch.cuda.synchronize

    raise ValueError(f"Unknown ATM impl: {impl}")


def worker_mode(impl: str, struct: str, k: int, rcut3: float, force_out: str):
    z, pos, cell = load_lammps_replicated(struct, k)
    t0 = time.perf_counter()
    run, sync_fn = make_atm_runner(impl, rcut3=rcut3)
    e0, f0 = run(z, pos, cell)
    if sync_fn:
        sync_fn()
    first_ms = 1e3 * (time.perf_counter() - t0)
    ntune = 1
    if impl.startswith("kangd3"):
        d3 = run.d3
        while d3.tuning and ntune < 400:
            e0, f0 = run(z, pos, cell)
            ntune += 1
    ms, n_calls = time_python_calls(lambda: run(z, pos, cell), n_min=3 if len(z) > 10000 else 5, target_s=1.0, sync_fn=sync_fn)
    e_fin, f_fin = run(z, pos, cell)
    if force_out:
        np.save(force_out, f_fin)
    print(json.dumps({"ok": True, "ms": ms, "n_calls": n_calls, "first_ms": first_ms, "ntune": ntune, "energy": e_fin}))


def run_lammps_atm(out_dir: Path, timeout_s: int):
    lmp = Path(os.environ.get("KANGD3_D3_LMP", str(Path.home() / "lammps" / "builds" / "d3only-v010-sm89" / "install" / "bin" / "lmp")))
    tsv = out_dir / "suite_c_lammps_atm.tsv"
    cols = ["version", "struct", "tier", "k", "atoms", "variant", "status", "steady_ms_med", "steady_ms_min", "steady_ms_max", "n_reps", "peak_mib", "note"]
    rows: list[list] = []

    def flush():
        with tsv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(cols)
            w.writerows(rows)

    for struct in ("al_alkane", "water", "hea"):
        spec = STRUCTS[struct]
        for prec in ("fp32", "fp64"):
            var = f"kang-{prec}-atm"
            d3args = f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision {prec} three_body yes rcut3 {RCUT3}"
            skip = False
            for tier in ATM_TIERS:
                k = tier_to_k(struct, tier)
                atoms = tier_atoms(struct, k)
                if skip:
                    rows.append([VERSION, struct, tier, k, atoms, var, "SKIP", "-", "-", "-", 0, 0, "prior failure"])
                    flush()
                    continue
                warm = atm_lammps_warmup_steps(tier, prec)
                nsteps = 20 if tier in ("T1", "T2", "T3") else (10 if tier in ("T4", "T5") else 5)
                nx = ny = k
                nz = k if spec["is_3d"] else 1
                rep_ms, rep_mib = [], []
                fail_st, fail_note = None, ""
                for rep in (1, 2, 3):
                    tag = f"lmp_{struct}_{tier}_{var}_r{rep}"
                    cmd = [
                        str(lmp), "-in", str(Path(__file__).resolve().parent / "bench.lmp"),
                        "-var", "data", str(spec["file"]), "-var", "atomstyle", spec["atom_style"],
                        "-var", "nx", str(nx), "-var", "ny", str(ny), "-var", "nz", str(nz),
                        "-var", "elems", spec["elems"], "-var", "d3args", d3args,
                        "-var", "warmup", str(warm), "-var", "nsteps", str(nsteps), "-var", "static", "1",
                        "-log", str(out_dir / f"{tag}.log"),
                    ]
                    t0 = time.perf_counter()
                    with sample_gpu_mem(out_dir / f"{tag}.mem") as mstat:
                        try:
                            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
                            rc = p.returncode
                            comb = p.stdout + "\n" + p.stderr
                        except subprocess.TimeoutExpired as ex:
                            rc = 124
                            comb = to_text(ex.stdout) + "\n" + to_text(ex.stderr) + "\nTIMEOUT"
                    el = time.perf_counter() - t0
                    ms = parse_lammps_loop_ms(comb, nsteps) if rc == 0 else None
                    rep_mib.append(mstat["peak_delta_mib"])
                    if rc != 0 or ms is None:
                        fail_st = classify_failure(rc if rc != 0 else 1, comb)
                        fail_note = " | ".join(ln.strip() for ln in comb.splitlines()[-4:] if ln.strip())[:160]
                        break
                    rep_ms.append(ms)
                    if rep == 1 and el > 300.0:
                        break
                if fail_st:
                    rows.append([VERSION, struct, tier, k, atoms, var, fail_st, "-", "-", "-", len(rep_ms), max(rep_mib), fail_note])
                    skip = True
                else:
                    rows.append([VERSION, struct, tier, k, atoms, var, "OK", f"{median(rep_ms):.4f}", f"{min(rep_ms):.4f}", f"{max(rep_ms):.4f}", len(rep_ms), max(rep_mib), ""])
                flush()
                print(f"[SuiteC LAMMPS] {struct} {tier} {var}: {rows[-1][6]} {rows[-1][7]} ms peak={rows[-1][11]} MiB", flush=True)


def run_python_atm(out_dir: Path, timeout_s: int, only_kang: bool = False):
    tsv = out_dir / "suite_c_python_atm.tsv"
    cols = ["version", "impl", "struct", "tier", "k", "atoms", "status", "ms_med", "ms_min", "ms_max", "n_reps", "peak_mib", "dE_atom_eV", "dF_max_eV_A", "note"]
    rows: list[list] = []
    ref_dir = out_dir / "ref_atm"
    ref_dir.mkdir(exist_ok=True)

    def flush():
        with tsv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(cols)
            w.writerows(rows)

    impls = ["kangd3_fp64", "kangd3"] if only_kang else ["kangd3_fp64", "kangd3", "lasp_d3", "lasp_d3_fp64", "simple_dftd3", "torch_dftd"]
    for impl in impls:
        tiers = ["T1"] if impl == "torch_dftd" else ATM_TIERS
        for struct in ("al_alkane", "water", "hea"):
            skip = False
            for tier in tiers:
                k = tier_to_k(struct, tier)
                atoms = tier_atoms(struct, k)
                if skip:
                    rows.append([VERSION, impl, struct, tier, k, atoms, "SKIP", "-", "-", "-", 0, 0, "-", "-", "prior failure"])
                    flush()
                    continue
                rep_ms, rep_mib = [], []
                fail_st, fail_note = None, ""
                eval_val = None
                f_tmp = out_dir / f"atm_f_{impl}_{struct}_{tier}.npy"
                ref_meta = ref_dir / f"ref_{struct}_{tier}.json"
                ref_f = ref_dir / f"ref_{struct}_{tier}.npy"
                for rep in (1, 2, 3):
                    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--impl", impl, "--struct", struct, "--k", str(k), "--rcut3", str(RCUT3)]
                    if rep == 1:
                        cmd += ["--force-out", str(ref_f if impl == "kangd3_fp64" else f_tmp)]
                    t0 = time.perf_counter()
                    with sample_gpu_mem(out_dir / f"pyatm_{impl}_{struct}_{tier}_r{rep}.mem") as mstat:
                        try:
                            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
                            rc = p.returncode
                            comb = p.stdout + "\n" + p.stderr
                        except subprocess.TimeoutExpired as ex:
                            rc = 124
                            comb = to_text(ex.stdout) + "\n" + to_text(ex.stderr) + "\nTIMEOUT"
                    el = time.perf_counter() - t0
                    rep_mib.append(mstat["peak_delta_mib"])
                    data = None
                    if rc == 0:
                        for ln in reversed(p.stdout.splitlines()):
                            if ln.strip().startswith("{"):
                                data = json.loads(ln)
                                break
                    if rc != 0 or data is None:
                        fail_st = classify_failure(rc if rc != 0 else 1, comb)
                        fail_note = " | ".join(ln.strip() for ln in comb.splitlines()[-4:] if ln.strip())[:160]
                        break
                    rep_ms.append(float(data["ms"]))
                    eval_val = float(data["energy"])
                    if rep == 1 and el > 300.0:
                        break
                if fail_st:
                    rows.append([VERSION, impl, struct, tier, k, atoms, fail_st, "-", "-", "-", len(rep_ms), max(rep_mib), "-", "-", fail_note])
                    skip = True
                else:
                    de_s, df_s = "-", "-"
                    if impl == "kangd3_fp64":
                        ref_meta.write_text(json.dumps({"energy": eval_val}), encoding="utf-8")
                        de_s, df_s = "0.00e+00", "0.00e+00"
                    elif ref_meta.is_file() and ref_f.is_file() and f_tmp.is_file():
                        re_val = json.loads(ref_meta.read_text(encoding="utf-8"))["energy"]
                        de_s = f"{abs(eval_val - re_val) / atoms:.3e}"
                        df_s = f"{float(np.abs(np.load(f_tmp) - np.load(ref_f)).max()):.3e}"
                    if f_tmp.is_file():
                        f_tmp.unlink()
                    rows.append([VERSION, impl, struct, tier, k, atoms, "OK", f"{median(rep_ms):.4f}", f"{min(rep_ms):.4f}", f"{max(rep_ms):.4f}", len(rep_ms), max(rep_mib), de_s, df_s, ""])
                flush()
                print(f"[SuiteC Py] {impl} {struct} {tier}: {rows[-1][6]} {rows[-1][7]} ms", flush=True)


def run_rcut3_sweep(out_dir: Path, timeout_s: int):
    tsv = out_dir / "suite_c_rcut3.tsv"
    cols = ["version", "impl", "struct", "tier", "k", "atoms", "rcut3_A", "status", "ms_med", "peak_mib"]
    rows: list[list] = []
    for impl in ("kangd3", "kangd3_fp64"):
        for struct in ("al_alkane", "water", "hea"):
            k = tier_to_k(struct, "T1")
            atoms = tier_atoms(struct, k)
            for r3 in (8.0, 12.0, 16.0, RCUT3):
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--impl", impl, "--struct", struct, "--k", str(k), "--rcut3", str(r3)]
                with sample_gpu_mem(out_dir / f"r3_{impl}_{struct}_{r3}.mem") as mstat:
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
                data = json.loads([ln for ln in p.stdout.splitlines() if ln.strip().startswith("{")][-1]) if p.returncode == 0 else None
                rows.append([VERSION, impl, struct, "T1", k, atoms, f"{r3:.7f}", "OK" if data else "FAIL", f"{data['ms']:.4f}" if data else "-", mstat["peak_delta_mib"]])
    with tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(cols)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--impl", default="")
    ap.add_argument("--struct", default="")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--rcut3", type=float, default=RCUT3)
    ap.add_argument("--force-out", default="")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--only-kang", action="store_true", help="run only kangd3 and kangd3_fp64 in Python ATM")
    args = ap.parse_args()
    if args.worker:
        worker_mode(args.impl, args.struct, args.k, args.rcut3, args.force_out)
        return
    out_d = Path(args.out_dir).resolve()
    out_d.mkdir(parents=True, exist_ok=True)
    write_manifest(out_d, "suite_c_atm", extra={"timeout_s": args.timeout, "only_kang": args.only_kang})
    run_rcut3_sweep(out_d, args.timeout)
    run_lammps_atm(out_d, args.timeout)
    run_python_atm(out_d, args.timeout, only_kang=args.only_kang)


if __name__ == "__main__":
    main()
