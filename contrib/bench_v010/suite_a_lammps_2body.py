#!/usr/bin/env python3
"""Suite A: LAMMPS two-body DFT-D3 benchmark (RTX 4090, matched T1-T8 tiers)."""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from statistics import median

from common import (
    CN_CUTOFF,
    CUTOFF,
    STRUCTS,
    TIERS,
    VERSION,
    classify_failure,
    lammps_warmup_steps,
    parse_lammps_loop_ms,
    sample_gpu_mem,
    tier_atoms,
    tier_to_k,
    to_text,
    write_manifest,
)

HERE = Path(__file__).resolve().parent


def measured_steps_for_tier(tier: str) -> int:
    if tier in ("T1", "T2", "T3"):
        return 100
    if tier in ("T4", "T5", "T6"):
        return 50
    return 20


def build_variant_specs(home: Path) -> list[dict]:
    builds = home / "lammps" / "builds"
    mpirun = os.environ.get("KANGD3_MPIRUN") or shutil.which("mpirun") or "mpirun"
    d3_lmp = Path(os.environ.get("KANGD3_D3_LMP", str(builds / "d3only-v010-sm89" / "install" / "bin" / "lmp")))
    return [
        {
            "name": "kang-fp32",
            "lmp": d3_lmp,
            "extra": [],
            "launcher": [],
            "atomstyle": None,
            "d3args": f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp32",
            "kang_warm": True,
        },
        {
            "name": "kang-fp64",
            "lmp": d3_lmp,
            "extra": [],
            "launcher": [],
            "atomstyle": None,
            "d3args": f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp64",
            "kang_warm": True,
        },
        {
            "name": "sevennet",
            "lmp": d3_lmp,
            "extra": [],
            "launcher": [],
            "atomstyle": None,
            "d3args": "d3 9000 1600 damp_bj pbe",
            "kang_warm": False,
        },
        {
            "name": "marc-fp32",
            "lmp": builds / "marcd3-single-sm89" / "install" / "bin" / "lmp",
            "extra": ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "neigh", "half", "newton", "on", "gpu/aware", "off"],
            "launcher": [],
            "atomstyle": "kk",
            "d3args": f"dispersion/d3/kk bj pbe {CUTOFF} {CN_CUTOFF}",
            "kang_warm": False,
        },
        {
            "name": "marc-fp64",
            "lmp": builds / "marcd3-double-sm89" / "install" / "bin" / "lmp",
            "extra": ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "neigh", "half", "newton", "on", "gpu/aware", "off"],
            "launcher": [],
            "atomstyle": "kk",
            "d3args": f"dispersion/d3/kk bj pbe {CUTOFF} {CN_CUTOFF}",
            "kang_warm": False,
        },
        {
            "name": "cpu-6mpi",
            "lmp": d3_lmp,
            "extra": [],
            "launcher": [mpirun, "-np", "6"],
            "atomstyle": None,
            "d3args": f"dispersion/d3 bj pbe {CUTOFF} {CN_CUTOFF}",
            "kang_warm": False,
        },
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--struct", required=True, choices=sorted(STRUCTS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--only-kang", action="store_true", help="run only kang-fp32 and kang-fp64 variants")
    ap.add_argument("--tiers", default="", help="comma-separated subset of tiers (e.g. T1,T2)")
    args = ap.parse_args()
    tier_list = [t.strip() for t in args.tiers.split(",") if t.strip()] if args.tiers else list(TIERS)
    bad_tiers = [t for t in tier_list if t not in TIERS]
    if bad_tiers:
        raise ValueError(f"Unknown --tiers: {bad_tiers} (valid: {TIERS})")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = STRUCTS[args.struct]
    home = Path.home()
    variants = build_variant_specs(home)
    if args.only_kang:
        variants = [v for v in variants if v["name"].startswith("kang-")]

    bins = {v["name"]: v["lmp"] for v in variants}
    write_manifest(out_dir, f"suite_a_{args.struct}", binaries=bins, extra={"struct": args.struct, "timeout_s": args.timeout})

    tsv_path = out_dir / f"suite_a_{args.struct}.tsv"
    cols = [
        "version", "struct", "tier", "k", "atoms", "variant", "status",
        "steady_ms_med", "steady_ms_min", "steady_ms_max", "n_reps",
        "warmup_steps", "nsteps", "peak_mib", "elapsed_s", "note",
    ]
    rows: list[list] = []

    def flush():
        with tsv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(cols)
            w.writerows(rows)

    for v in variants:
        if not v["lmp"].is_file():
            raise FileNotFoundError(f"Missing LAMMPS binary for {v['name']}: {v['lmp']}")
        skip_rest = False
        for tier in tier_list:
            k = tier_to_k(args.struct, tier)
            atoms = tier_atoms(args.struct, k)
            if skip_rest:
                rows.append([VERSION, args.struct, tier, k, atoms, v["name"], "SKIP", "-", "-", "-", 0, 0, 0, 0, "0.00", "prior failure"])
                flush()
                continue

            warm = lammps_warmup_steps(tier) if v["kang_warm"] else 20
            nsteps = measured_steps_for_tier(tier)
            nx = ny = k
            nz = k if spec["is_3d"] else 1
            astyle = spec["atom_style"] if v["atomstyle"] is None else f"{spec['atom_style']}/{v['atomstyle']}"

            rep_ms: list[float] = []
            rep_mibs: list[int] = []
            rep_el: list[float] = []
            fail_status = None
            fail_note = ""

            for rep in (1, 2, 3):
                tag = f"{args.struct}.{tier}.{v['name']}.r{rep}"
                log_f = out_dir / f"{tag}.log"
                scr_f = out_dir / f"{tag}.screen"
                mem_f = out_dir / f"{tag}.mem"
                cmd = (
                    v["launcher"]
                    + [str(v["lmp"])]
                    + v["extra"]
                    + [
                        "-in", str(HERE / "bench.lmp"),
                        "-var", "data", str(spec["file"]),
                        "-var", "atomstyle", astyle,
                        "-var", "nx", str(nx),
                        "-var", "ny", str(ny),
                        "-var", "nz", str(nz),
                        "-var", "elems", spec["elems"],
                        "-var", "d3args", v["d3args"],
                        "-var", "neighone", "70000",
                        "-var", "warmup", str(warm),
                        "-var", "nsteps", str(nsteps),
                        "-var", "static", "1",
                        "-log", str(log_f),
                    ]
                )
                t0 = time.perf_counter()
                with sample_gpu_mem(mem_f) as mstat:
                    try:
                        p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                        rc = p.returncode
                        combined = p.stdout + "\n" + p.stderr
                    except subprocess.TimeoutExpired as ex:
                        rc = 124
                        combined = to_text(ex.stdout) + "\n" + to_text(ex.stderr) + "\nTIMEOUT"
                el = time.perf_counter() - t0
                scr_f.write_text(combined, encoding="utf-8", errors="ignore")

                ms = parse_lammps_loop_ms(combined, nsteps) if rc == 0 else None
                if rc != 0 or ms is None:
                    fail_status = classify_failure(rc if rc != 0 else 1, combined)
                    err_lines = [
                        ln.strip() for ln in combined.splitlines()
                        if ln.strip() and re.search(r"ERROR|Exception|Segmentation|Aborted|Killed|out of memory|cuda error|TIMEOUT", ln, re.I)
                    ]
                    if err_lines:
                        fail_note = " | ".join(err_lines[:3])[:300]
                    else:
                        last_lines = " | ".join(ln.strip() for ln in combined.splitlines()[-5:] if ln.strip())
                        fail_note = last_lines[:300]
                    rep_mibs.append(mstat["peak_delta_mib"])
                    rep_el.append(el)
                    break

                rep_ms.append(ms)
                rep_mibs.append(mstat["peak_delta_mib"])
                rep_el.append(el)
                if rep == 1 and el > 300.0:
                    break

            if fail_status is not None:
                rows.append([
                    VERSION, args.struct, tier, k, atoms, v["name"], fail_status,
                    "-", "-", "-", len(rep_ms), warm, nsteps,
                    max(rep_mibs) if rep_mibs else 0, f"{sum(rep_el):.2f}", fail_note,
                ])
                skip_rest = True
            else:
                rows.append([
                    VERSION, args.struct, tier, k, atoms, v["name"], "OK",
                    f"{median(rep_ms):.4f}", f"{min(rep_ms):.4f}", f"{max(rep_ms):.4f}",
                    len(rep_ms), warm, nsteps, max(rep_mibs), f"{median(rep_el):.2f}", "",
                ])
            flush()
            print(f"[{args.struct}] {tier} k={k} {v['name']}: {rows[-1][6]} med={rows[-1][7]} ms peak={rows[-1][13]} MiB", flush=True)


if __name__ == "__main__":
    main()
