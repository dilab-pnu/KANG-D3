#!/usr/bin/env python3
"""Suite D: MACE-MPA-0 + KANG-D3 v0.1.0 300 K NVE coupling benchmark (Symmetrix-XL 0.1.2, RTX 4090)."""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import time
from pathlib import Path
from statistics import median

from common import (
    CN_CUTOFF,
    CUTOFF,
    RCUT3,
    REPO,
    STRUCTS,
    TIERS,
    VERSION,
    classify_failure,
    lammps_warmup_steps,
    sample_gpu_mem,
    tier_atoms,
    tier_to_k,
    to_text,
    write_manifest,
)

MACE_TIERS = TIERS[:6]  # T1..T6

MD_IN_TMPL = """units metal
atom_style ${atomstyle}
atom_modify map yes
read_data ${data}
replicate ${nx} ${ny} ${nz}
newton on
include ${pair_in}
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 14.0
velocity all create 300 4321 mom yes rot no dist gaussian
fix int all nve
timestep 0.001
thermo_style custom step temp pe ke etotal press
thermo_modify norm no format float %.12g
thermo 50
run ${warm_steps}
run ${blk_steps}
run ${blk_steps}
run ${blk_steps}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--jit-args", required=True)
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    home = Path.home()
    lmp = Path(os.environ.get("KANGD3_SYM_LMP", str(home / "lammps" / "builds" / "sym-0.1.2-v010-sm89" / "lammps-install" / "bin" / "lmp")))
    model = home / "lammps" / "models" / "mace-mpa-0-medium.json"
    bench_dir = Path(__file__).resolve().parent

    md_in = out_dir / "md.in"
    md_in.write_text(MD_IN_TMPL, encoding="utf-8")

    write_manifest(out_dir, "suite_d_mace", binaries={"lmp_sym": lmp, "model": model}, extra={"timeout_s": args.timeout})

    tsv = out_dir / "suite_d_mace.tsv"
    cols = [
        "version", "struct", "mode", "tier", "k", "atoms", "status",
        "steady_ms_med", "steady_ms_min", "steady_ms_max",
        "warm_steps", "blk_steps", "peak_mib", "elapsed_s", "note",
    ]
    rows: list[list] = []

    def flush():
        with tsv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(cols)
            w.writerows(rows)

    for struct in ("al_alkane", "water", "hea"):
        spec = STRUCTS[struct]
        for mode in ("symonly", "two", "atm"):
            skip = False
            blk_steps = 20 if mode == "atm" else 100
            pair_in = bench_dir / ("pair_symonly.in" if mode == "symonly" else "pair_sym.in")
            d3name = "none" if mode == "symonly" else "d3/kang"
            if mode == "two":
                d3args = f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp32"
            elif mode == "atm":
                d3args = f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp32 three_body yes rcut3 {RCUT3}"
            else:
                d3args = ""

            for tier in MACE_TIERS:
                k = tier_to_k(struct, tier)
                atoms = tier_atoms(struct, k)
                if skip:
                    rows.append([VERSION, struct, mode, tier, k, atoms, "SKIP", "-", "-", "-", 0, blk_steps, 0, "0.00", "prior failure"])
                    flush()
                    continue
                warm = lammps_warmup_steps(tier) if mode != "symonly" else 60
                nx = ny = k
                nz = k if spec["is_3d"] else 1
                tag = f"{struct}.{mode}.{tier}"
                cmd = [
                    "mpirun", "-np", "1", str(lmp),
                    "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half", "gpu/aware", "off",
                    "-in", str(md_in),
                    "-var", "pair_in", str(pair_in),
                    "-var", "atomstyle", spec["atom_style"],
                    "-var", "data", str(spec["file"]),
                    "-var", "nx", str(nx), "-var", "ny", str(ny), "-var", "nz", str(nz),
                    "-var", "elems", spec["elems"],
                    "-var", "model", str(model),
                    "-var", "jit_arguments", args.jit_args,
                    "-var", "d3name", d3name,
                    "-var", "d3args", d3args,
                    "-var", "warm_steps", str(warm),
                    "-var", "blk_steps", str(blk_steps),
                    "-log", str(out_dir / f"{tag}.log"),
                ]
                t0 = time.perf_counter()
                with sample_gpu_mem(out_dir / f"{tag}.mem") as mstat:
                    try:
                        p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                        rc = p.returncode
                        comb = p.stdout + "\n" + p.stderr
                    except subprocess.TimeoutExpired as ex:
                        rc = 124
                        comb = to_text(ex.stdout) + "\n" + to_text(ex.stderr) + "\nTIMEOUT"
                el = time.perf_counter() - t0
                (out_dir / f"{tag}.screen").write_text(comb, encoding="utf-8", errors="ignore")
                loops = [1e3 * float(x) / blk_steps for x in re.findall(r"^Loop time of\s+([0-9.eE+-]+)\s+on", comb, flags=re.M)]
                if rc != 0 or len(loops) < 4:
                    st = classify_failure(rc if rc != 0 else 1, comb)
                    note = " | ".join(ln.strip() for ln in comb.splitlines()[-4:] if ln.strip())[:160]
                    rows.append([VERSION, struct, mode, tier, k, atoms, st, "-", "-", "-", warm, blk_steps, mstat["peak_delta_mib"], f"{el:.2f}", note])
                    skip = True
                else:
                    blks = loops[-3:]
                    rows.append([
                        VERSION, struct, mode, tier, k, atoms, "OK",
                        f"{median(blks):.4f}", f"{min(blks):.4f}", f"{max(blks):.4f}",
                        warm, blk_steps, mstat["peak_delta_mib"], f"{el:.2f}", "",
                    ])
                flush()
                print(f"[SuiteD] {struct} {mode} {tier}: {rows[-1][6]} med={rows[-1][7]} ms peak={rows[-1][12]} MiB", flush=True)


if __name__ == "__main__":
    main()
