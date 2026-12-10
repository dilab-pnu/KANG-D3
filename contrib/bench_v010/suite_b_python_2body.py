#!/usr/bin/env python3
"""Suite B: Unified Python two-body DFT-D3 timing and accuracy benchmark (RTX 4090, matched T1-T8)."""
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
    REPO,
    STRUCTS,
    TIERS,
    VERSION,
    classify_failure,
    load_lammps_replicated,
    sample_gpu_mem,
    tier_atoms,
    tier_to_k,
    time_python_calls,
    to_text,
    write_manifest,
)

PBE_BJ = dict(s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407)

GROUPS = {
    "d3cmp": ["kangd3", "kangd3_fp64", "lasp_d3", "lasp_d3_fp64", "torch_dftd", "alchemi", "simple_dftd3"],
    "symx": ["symx_d3", "symx_d3_fp64"],
}


def make_runner(impl: str):
    sys.path.insert(0, str(REPO / "python"))

    if impl in ("kangd3", "kangd3_fp64"):
        from kangd3 import D3
        prec = "fp64" if impl == "kangd3_fp64" else "fp32"
        d3 = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec, kernel="auto", device="gpu")

        def run(z, pos, cell):
            r = d3.compute(z, pos, cell, True)
            return float(r["energy"]), np.asarray(r["forces"], dtype=np.float64)

        run.d3 = d3
        return run, None

    if impl in ("lasp_d3", "lasp_d3_fp64"):
        import ctypes as C
        dbl = impl == "lasp_d3_fp64"
        env_var = "LASPD3_LIB_FP64" if dbl else "LASPD3_LIB"
        lib = C.CDLL(os.environ[env_var])
        rt, ct = (np.float64, C.c_double) if dbl else (np.float32, C.c_float)
        fp = np.ctypeslib.ndpointer(rt, flags="C_CONTIGUOUS")
        u16p = np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS")
        lib.init_d3_handle.restype = C.c_void_p
        lib.init_d3_handle.argtypes = [u16p, C.c_uint64, C.c_uint64, ct, ct, C.c_int, C.c_int]
        lib.set_atoms.argtypes = [C.c_void_p, fp, u16p, C.c_uint64]
        lib.set_cell.argtypes = [C.c_void_p, fp]
        lib.compute_dispersion_energy_from_handle_status.restype = C.c_uint16
        lib.compute_dispersion_energy_from_handle_status.argtypes = [C.c_void_p, C.POINTER(ct), fp, fp]
        st: dict = {}

        def run(z, pos, cell):
            n = len(z)
            if "h" not in st:
                elems = np.ascontiguousarray(np.unique(z), dtype=np.uint16)
                st["h"] = lib.init_d3_handle(elems, len(elems), n, CUTOFF / AU, CN_CUTOFF / AU, 1, 0)
                st["z"] = np.ascontiguousarray(z, dtype=np.uint16)
                st["f"] = np.zeros((n, 3), rt)
                st["s"] = np.zeros(9, rt)
            lib.set_atoms(st["h"], np.ascontiguousarray(pos, dtype=rt), st["z"], n)
            lib.set_cell(st["h"], np.ascontiguousarray(cell, dtype=rt))
            e = ct()
            rc = lib.compute_dispersion_energy_from_handle_status(st["h"], C.byref(e), st["f"], st["s"])
            if rc & 1:
                raise RuntimeError("LASP-D3 neighbor overflow")
            return float(e.value), st["f"].astype(np.float64)

        return run, None

    if impl == "torch_dftd":
        import torch
        from ase import Atoms
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        calc = TorchDFTD3Calculator(damping="bj", xc="pbe", device="cuda", cutoff=CUTOFF, cnthr=CN_CUTOFF, abc=False, dtype=torch.float32)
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

    if impl == "alchemi":
        import re as _re
        import torch
        from nvalchemiops.torch.interactions.dispersion import D3Parameters, dftd3
        from nvalchemiops.torch.neighbors import neighbor_list
        num = r"[-+]?\d*\.\d+(?:[Ee][-+]?\d+)?|[-+]?\d+"
        hdr = (REPO / "src" / "d3_kang_pars.h").read_text(encoding="utf-8")
        body = hdr[hdr.index("#define KANGD3_C6AB_TABLE"):].split("{", 1)[1]
        c6 = np.array([float(x) for x in _re.findall(num, body)], dtype=np.float64).reshape(-1, 5)
        c6ab = np.zeros((95, 95, 5, 5))
        cnr = np.zeros((95, 95, 5, 5))
        for ref, a1, a2, cn1, cn2 in c6:
            a1, a2 = int(a1), int(a2)
            p, q = (a1 - 1) // 100, (a2 - 1) // 100
            z1, z2 = (a1 - 1) % 100 + 1, (a2 - 1) % 100 + 1
            c6ab[z1, z2, p, q] = c6ab[z2, z1, q, p] = ref
            cnr[z1, z2, p, q] = cn1
            cnr[z2, z1, q, p] = cn2
        el = (REPO / "src" / "d3_kang_elempar.h").read_text(encoding="utf-8")
        arr = lambda nm: np.concatenate([[0.0], [float(x) for x in _re.findall(num, el[el.index(nm):].split("{", 1)[1].split("}", 1)[0])]])
        dev = torch.device("cuda")
        t32 = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        par = D3Parameters(rcov=t32(arr("RCOV_REF")), r4r2=t32(arr("R2R4_REF")), c6ab=t32(c6ab), cn_ref=t32(cnr))
        pbc = torch.tensor([True, True, True], device=dev)
        st = {}

        def run(z, pos, cell):
            if "z" not in st:
                st["z"] = torch.tensor(z, dtype=torch.int32, device=dev)
                st["cell"] = torch.tensor(cell / AU, dtype=torch.float32, device=dev).reshape(1, 3, 3)
            p = torch.tensor(pos / AU, dtype=torch.float32, device=dev)
            nm, _num, shifts = neighbor_list(p, cutoff=CUTOFF / AU, cell=st["cell"], pbc=pbc, return_neighbor_list=False)
            out = dftd3(p, st["z"], a1=PBE_BJ["a1"], a2=PBE_BJ["a2"], s8=PBE_BJ["s8"], s6=PBE_BJ["s6"],
                        d3_params=par, cell=st["cell"], neighbor_matrix=nm, neighbor_matrix_shifts=shifts,
                        compute_virial=True)
            torch.cuda.synchronize()
            return float(out[0].sum()) * HA, out[1].double().cpu().numpy() * HA / AU

        return run, torch.cuda.synchronize

    if impl == "simple_dftd3":
        from dftd3.interface import DispersionModel, RationalDampingParam
        par = RationalDampingParam(s9=0.0, **PBE_BJ)
        st = {}

        def run(z, pos, cell):
            key = (len(z), z.tobytes())
            if st.get("key") != key:
                m = DispersionModel(z, pos / AU, lattice=cell / AU, periodic=np.array([True, True, True]))
                m.set_realspace_cutoff(CUTOFF / AU, 0.0, CN_CUTOFF / AU)
                st["m"] = m
                st["key"] = key
            else:
                st["m"].update(positions=pos / AU, lattice=cell / AU)
            r = st["m"].get_dispersion(par, grad=True)
            return float(r["energy"] * HA), -np.asarray(r["gradient"], dtype=np.float64) * HA / AU

        return run, None

    if impl in ("symx_d3", "symx_d3_fp64"):
        os.environ.setdefault("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
        import symmetrix
        from ase import Atoms
        from symmetrix import D3Correction
        from symmetrix.corrections import CorrectionPipeline
        native = symmetrix.load_backend(os.environ.get("D3CMP_SYMX_BACKEND", "cuda12-sm89"))
        if not native._kokkos_is_initialized():
            native._init_kokkos()
        dtype = np.float32 if impl == "symx_d3" else np.float64
        pipe = CorrectionPipeline([D3Correction(functional="pbe", damping="bj", cutoff=CUTOFF, coordination_cutoff=CN_CUTOFF, skin=0.5)],
                                  native=native, dtype=dtype)
        st = {"props": ("energy", "forces")}

        def run(z, pos, cell):
            if "a" not in st:
                st["a"] = Atoms(numbers=z, positions=pos, cell=cell, pbc=True)
            st["a"].positions[:] = pos
            try:
                r = pipe.calculate(st["a"], st["props"])
            except Exception:
                st["props"] = ("energy", "forces", "stress")
                r = pipe.calculate(st["a"], st["props"])
            return float(r["energy"]), np.asarray(r["forces"], dtype=np.float64)

        return run, None

    raise ValueError(f"Unknown impl: {impl}")


def worker_mode(impl: str, struct: str, k: int, force_file: Path | None):
    z, pos, cell = load_lammps_replicated(struct, k)
    t_init0 = time.perf_counter()
    run, sync_fn = make_runner(impl)
    e0, f0 = run(z, pos, cell)
    if sync_fn:
        sync_fn()
    first_ms = 1e3 * (time.perf_counter() - t_init0)
    ntune = 1
    tune_s = first_ms / 1e3
    if impl.startswith("kangd3"):
        d3 = run.d3
        t_t0 = time.perf_counter()
        while d3.tuning and ntune < 500:
            e0, f0 = run(z, pos, cell)
            ntune += 1
        tune_s += time.perf_counter() - t_t0
    ms, n_calls = time_python_calls(lambda: run(z, pos, cell), n_min=5, target_s=1.0, sync_fn=sync_fn)
    e_fin, f_fin = run(z, pos, cell)
    if force_file is not None:
        np.save(force_file, f_fin)
    print(json.dumps({"ok": True, "ms": ms, "n_calls": n_calls, "first_ms": first_ms, "ntune": ntune, "tune_s": tune_s, "energy": e_fin}))


def run_driver(group: str, out_dir: Path, timeout_s: int, ref_dir: Path, only_kang: bool = False,
               impl_filter: list[str] | None = None):
    impls = GROUPS[group]
    if only_kang:
        impls = [x for x in impls if x.startswith("kangd3")]
    if impl_filter:
        unknown = [x for x in impl_filter if x not in GROUPS[group]]
        if unknown:
            raise ValueError(f"Unknown --impls for group {group!r}: {unknown} (valid: {GROUPS[group]})")
        allow = set(impl_filter)
        impls = [x for x in impls if x in allow]
    write_manifest(
        out_dir, f"suite_b_{group}",
        binaries={k: Path(os.environ[k]) for k in ("KANGD3_LIB", "LASPD3_LIB", "LASPD3_LIB_FP64") if k in os.environ},
        extra={"group": group, "timeout_s": timeout_s, "python": sys.executable},
    )
    ref_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / f"suite_b_{group}.tsv"
    cols = [
        "version", "group", "impl", "struct", "tier", "k", "atoms", "status",
        "ms_med", "ms_min", "ms_max", "n_reps", "n_calls_per_rep", "ntune", "tune_s",
        "peak_mib", "dE_atom_eV", "dF_max_eV_A", "note",
    ]
    rows: list[list] = []

    def flush():
        with tsv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(cols)
            w.writerows(rows)

    order_impls = sorted(impls, key=lambda x: 0 if x == "kangd3_fp64" else 1)
    for impl in order_impls:
        for struct in ("al_alkane", "water", "hea"):
            skip_rest = False
            for tier in TIERS:
                k = tier_to_k(struct, tier)
                atoms = tier_atoms(struct, k)
                if skip_rest:
                    rows.append([VERSION, group, impl, struct, tier, k, atoms, "SKIP", "-", "-", "-", 0, 0, 0, "0.000", 0, "-", "-", "prior failure"])
                    flush()
                    continue
                ref_meta_f = ref_dir / f"ref_{struct}_{tier}.json"
                ref_force_f = ref_dir / f"ref_{struct}_{tier}.npy"
                rep_ms: list[float] = []
                rep_mibs: list[int] = []
                ncalls = 0
                ntune = 0
                tune_s = 0.0
                energy_val = None
                force_tmp = out_dir / f"f_{impl}_{struct}_{tier}.npy"
                fail_status = None
                fail_note = ""

                for rep in (1, 2, 3):
                    mem_f = out_dir / f"mem_{impl}_{struct}_{tier}_r{rep}.txt"
                    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--impl", impl, "--struct", struct, "--k", str(k)]
                    if rep == 1:
                        cmd += ["--force-out", str(ref_force_f if impl == "kangd3_fp64" else force_tmp)]
                    t0 = time.perf_counter()
                    with sample_gpu_mem(mem_f) as mstat:
                        try:
                            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
                            rc = p.returncode
                            combined = p.stdout + "\n" + p.stderr
                        except subprocess.TimeoutExpired as ex:
                            rc = 124
                            combined = to_text(ex.stdout) + "\n" + to_text(ex.stderr) + "\nTIMEOUT"
                    el = time.perf_counter() - t0
                    rep_mibs.append(mstat["peak_delta_mib"])
                    data = None
                    if rc == 0:
                        for ln in reversed(p.stdout.splitlines()):
                            if ln.strip().startswith("{"):
                                data = json.loads(ln)
                                break
                    if rc != 0 or data is None:
                        fail_status = classify_failure(rc if rc != 0 else 1, combined)
                        fail_note = " | ".join(ln.strip() for ln in combined.splitlines()[-4:] if ln.strip())[:180]
                        break
                    rep_ms.append(float(data["ms"]))
                    ncalls = int(data["n_calls"])
                    ntune = int(data["ntune"])
                    tune_s = float(data["tune_s"])
                    energy_val = float(data["energy"])
                    if rep == 1 and el > 300.0:
                        break

                if fail_status is not None:
                    rows.append([VERSION, group, impl, struct, tier, k, atoms, fail_status, "-", "-", "-", len(rep_ms), ncalls, ntune, f"{tune_s:.3f}", max(rep_mibs), "-", "-", fail_note])
                    skip_rest = True
                else:
                    de_str, df_str = "-", "-"
                    if impl == "kangd3_fp64":
                        ref_meta_f.write_text(json.dumps({"energy": energy_val}), encoding="utf-8")
                        de_str, df_str = "0.00e+00", "0.00e+00"
                    elif ref_meta_f.is_file() and ref_force_f.is_file() and force_tmp.is_file():
                        re_val = json.loads(ref_meta_f.read_text(encoding="utf-8"))["energy"]
                        rf = np.load(ref_force_f)
                        cf = np.load(force_tmp)
                        de_str = f"{abs(energy_val - re_val) / atoms:.3e}"
                        df_str = f"{float(np.abs(cf - rf).max()):.3e}"
                    if force_tmp.is_file():
                        force_tmp.unlink()
                    rows.append([
                        VERSION, group, impl, struct, tier, k, atoms, "OK",
                        f"{median(rep_ms):.4f}", f"{min(rep_ms):.4f}", f"{max(rep_ms):.4f}",
                        len(rep_ms), ncalls, ntune, f"{tune_s:.3f}", max(rep_mibs), de_str, df_str, "",
                    ])
                flush()
                print(f"[SuiteB:{group}] {impl} {struct} {tier}: {rows[-1][7]} med={rows[-1][8]} ms dF={rows[-1][17]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--group", choices=sorted(GROUPS), default="d3cmp")
    ap.add_argument("--impl", default="")
    ap.add_argument("--struct", default="")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--force-out", default="")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--ref-dir", default="")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--only-kang", action="store_true", help="run only kangd3 and kangd3_fp64 implementations")
    ap.add_argument("--impls", default="", help="comma-separated subset of implementations to run")
    args = ap.parse_args()
    if args.worker:
        worker_mode(args.impl, args.struct, args.k, Path(args.force_out) if args.force_out else None)
    else:
        out_d = Path(args.out_dir).resolve()
        ref_d = Path(args.ref_dir).resolve() if args.ref_dir else (out_d.parent / "ref_fp64")
        filt = [s.strip() for s in args.impls.split(",") if s.strip()] if args.impls else None
        run_driver(args.group, out_d, args.timeout, ref_d, only_kang=args.only_kang, impl_filter=filt)


if __name__ == "__main__":
    main()
