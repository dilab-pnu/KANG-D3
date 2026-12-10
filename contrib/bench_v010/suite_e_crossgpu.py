#!/usr/bin/env python3
"""Suite E: Cross-GPU v0.1.0 autotuner vs exhaustive oracle + VdwMinBlocks launch-bound sweep."""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from statistics import median

from common import (
    CN_CUTOFF,
    CUTOFF,
    REPO,
    TIERS,
    VERSION,
    load_lammps_replicated,
    tier_to_k,
    write_manifest,
)

sys.path.insert(0, str(REPO / "python"))
from kangd3 import D3  # noqa: E402

WFACS = (0.20, 0.25, 0.40, 0.50)
IN_SPACE_WFACS = (0.25, 0.40, 0.50)
TPAS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
WBASE_A = max(CN_CUTOFF, (21.1670904 / 50.2021628) * CUTOFF)


def time_calls(d3, z, pos, cell, warm=2, reps=5, energy=True):
    for _ in range(warm):
        d3.compute(z, pos, cell, True, energy=energy)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        d3.compute(z, pos, cell, True, energy=energy)
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(median(ts))


def measure_auto_and_oracle(lib_path: str, prec: str, struct: str, tier: str):
    k = tier_to_k(struct, tier)
    z, pos, cell = load_lammps_replicated(struct, k)
    atoms = len(z)

    d3_a = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec, kernel="auto",
              timing=False, library=lib_path, device="gpu")
    t_t0 = time.perf_counter()
    ntune = 0
    while ntune == 0 or d3_a.tuning:
        d3_a.compute(z, pos, cell, True)
        ntune += 1
        if ntune > 2000:
            raise RuntimeError(f"Autotuning did not converge within 2000 calls ({prec} {struct} {tier})")
    tune_s = time.perf_counter() - t_t0
    auto_tpa = d3_a.threads_per_atom

    t_probe = time_calls(d3_a, z, pos, cell, warm=1, reps=3)
    reps = 9 if t_probe < 2.0 else 5
    auto_ms = time_calls(d3_a, z, pos, cell, warm=2, reps=reps)

    # Sweep 4 wfac x 10 tpa x 2 prune values using symmetric warm-up and repetitions;
    # report both full 80-point oracle (including out-of-grid 0.20) and 60-point in-space oracle.
    best = None
    best_cfg = None
    in_best = None
    in_best_cfg = None
    for wfac in WFACS:
        cw = wfac * WBASE_A
        for prune_on in (0, 1):
            for tpa in TPAS:
                if atoms * tpa > 200_000_000:
                    continue
                d3_o = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec,
                          kernel="auto", threads_per_atom=tpa, cell_width=cw, prune=prune_on,
                          timing=False, library=lib_path, device="gpu")
                ms = time_calls(d3_o, z, pos, cell, warm=2, reps=reps)
                del d3_o
                if best is None or ms < best:
                    best = ms
                    best_cfg = (tpa, wfac, prune_on)
                if wfac in IN_SPACE_WFACS and (in_best is None or ms < in_best):
                    in_best = ms
                    in_best_cfg = (tpa, wfac, prune_on)

    best_tpa, best_wfac, best_prune = best_cfg
    in_tpa, in_wfac, in_prune = in_best_cfg
    del d3_a
    return {
        "prec": prec,
        "struct": struct,
        "tier": tier,
        "k": k,
        "atoms": atoms,
        "auto_ms": auto_ms,
        "auto_tpa": auto_tpa,
        "ntune": ntune,
        "tune_s": tune_s,
        "best_ms": best,
        "best_tpa": best_tpa,
        "best_wfac": best_wfac,
        "best_prune": best_prune,
        "ratio": auto_ms / best,
        "in_best_ms": in_best,
        "in_best_tpa": in_tpa,
        "in_best_wfac": in_wfac,
        "in_best_prune": in_prune,
        "in_ratio": auto_ms / in_best,
    }


def measure_minblocks(lib_std: str, lib_m1: str, struct: str, tier: str, energy_on: int):
    k = tier_to_k(struct, tier)
    z, pos, cell = load_lammps_replicated(struct, k)
    e_bool = bool(energy_on)

    def run_auto(lib_p: str):
        d3_auto = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision="fp32", kernel="auto",
                     timing=False, library=lib_p, device="gpu")
        n = 0
        while n == 0 or d3_auto.tuning:
            d3_auto.compute(z, pos, cell, True, energy=e_bool)
            n += 1
        t_probe = time_calls(d3_auto, z, pos, cell, warm=1, reps=3, energy=e_bool)
        reps = 9 if t_probe < 2.0 else 5
        ms_auto = time_calls(d3_auto, z, pos, cell, warm=2, reps=reps, energy=e_bool)
        tpa = d3_auto.threads_per_atom
        cw = d3_auto.cell_width
        pr = d3_auto.prune
        del d3_auto
        return ms_auto, tpa, cw, pr, reps

    m8_auto, tpa8, cw8, pr8, reps8 = run_auto(lib_std)
    if cw8 <= 0.0:
        raise RuntimeError(f"lib_std ({lib_std}) does not expose kangd3_cell_width; cannot run controlled ablation")
    m1_auto, tpa1, _cw1, _pr1, reps1 = run_auto(lib_m1)
    reps_fix = max(reps8, reps1)

    # Controlled ablation: evaluate BOTH std (m8/10) and m1 at the exact same (tpa8, cw8, pr8)
    d3_8_fix = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision="fp32", kernel="auto",
                  threads_per_atom=tpa8, cell_width=cw8, prune=pr8, timing=False, library=lib_std, device="gpu")
    m8_fix = time_calls(d3_8_fix, z, pos, cell, warm=2, reps=reps_fix, energy=e_bool)
    del d3_8_fix

    d3_1_fix = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision="fp32", kernel="auto",
                  threads_per_atom=tpa8, cell_width=cw8, prune=pr8, timing=False, library=lib_m1, device="gpu")
    m1_fix = time_calls(d3_1_fix, z, pos, cell, warm=2, reps=reps_fix, energy=e_bool)
    del d3_1_fix

    return {
        "energy": energy_on,
        "struct": struct,
        "tier": tier,
        "k": k,
        "atoms": len(z),
        "m8_auto": m8_auto,
        "m1_auto": m1_auto,
        "ratio_auto": m1_auto / m8_auto,
        "m8_fix": m8_fix,
        "m1_fix": m1_fix,
        "ratio_fix": m1_fix / m8_fix,
        "tpa8": tpa8,
        "tpa1": tpa1,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lib-std", required=True)
    ap.add_argument("--lib-minblk1", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(out_dir, f"suite_e_{args.tag}", binaries={"lib_std": Path(args.lib_std), "lib_minblk1": Path(args.lib_minblk1)})

    oracle_tsv = out_dir / f"suite_e_oracle_{args.tag}.tsv"
    o_cols = [
        "version", "gpu_tag", "prec", "struct", "tier", "k", "atoms",
        "v2_ms", "v2_tpa", "v2_ntune", "v2_tune_s",
        "best_ms", "best_tpa", "best_wfac", "best_prune", "ratio",
        "in_best_ms", "in_best_tpa", "in_best_wfac", "in_best_prune", "in_ratio",
    ]
    o_rows = []
    for prec, tier_list in (("fp32", TIERS[:7]), ("fp64", TIERS[:5])):
        for struct in ("al_alkane", "water", "hea"):
            for tier in tier_list:
                r = measure_auto_and_oracle(args.lib_std, prec, struct, tier)
                o_rows.append([
                    VERSION, args.tag, r["prec"], r["struct"], r["tier"], r["k"], r["atoms"],
                    f"{r['auto_ms']:.4f}", r["auto_tpa"], r["ntune"], f"{r['tune_s']:.3f}",
                    f"{r['best_ms']:.4f}", r["best_tpa"], f"{r['best_wfac']:.2f}", r["best_prune"], f"{r['ratio']:.3f}",
                    f"{r['in_best_ms']:.4f}", r["in_best_tpa"], f"{r['in_best_wfac']:.2f}", r["in_best_prune"], f"{r['in_ratio']:.3f}",
                ])
                with oracle_tsv.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f, delimiter="\t")
                    w.writerow(o_cols)
                    w.writerows(o_rows)
                print(
                    f"[SuiteE:{args.tag}] {prec} {struct} {tier}: v2={r['auto_ms']:.3f} (tpa={r['auto_tpa']}) "
                    f"best={r['best_ms']:.3f} (ratio={r['ratio']:.3f}) in={r['in_best_ms']:.3f} (in_ratio={r['in_ratio']:.3f})",
                    flush=True,
                )

    mb_tsv = out_dir / f"suite_e_minblocks_{args.tag}.tsv"
    m_cols = ["version", "gpu_tag", "energy", "struct", "tier", "k", "atoms", "m8_auto_ms", "m1_auto_ms", "ratio_auto", "m8_fix_ms", "m1_fix_ms", "ratio_fix", "tpa8", "tpa1"]
    m_rows = []
    for energy_on in (1, 0):
        for struct in ("al_alkane", "water", "hea"):
            for tier in ("T1", "T3", "T5", "T6"):
                r = measure_minblocks(args.lib_std, args.lib_minblk1, struct, tier, energy_on)
                m_rows.append([
                    VERSION, args.tag, r["energy"], r["struct"], r["tier"], r["k"], r["atoms"],
                    f"{r['m8_auto']:.4f}", f"{r['m1_auto']:.4f}", f"{r['ratio_auto']:.3f}",
                    f"{r['m8_fix']:.4f}", f"{r['m1_fix']:.4f}", f"{r['ratio_fix']:.3f}",
                    r["tpa8"], r["tpa1"],
                ])
                with mb_tsv.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f, delimiter="\t")
                    w.writerow(m_cols)
                    w.writerows(m_rows)
                print(f"[SuiteE:{args.tag} mb] E={energy_on} {struct} {tier}: m8={r['m8_auto']:.3f} m1={r['m1_auto']:.3f} ratio={r['ratio_auto']:.3f}", flush=True)


if __name__ == "__main__":
    main()
