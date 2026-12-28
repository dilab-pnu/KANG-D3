#!/usr/bin/env python3
"""Fair RTX 4090 benchmark suite for KANG-D3 v0.2.0 vs v0.1.3/v0.1.2 (SPEC-v020 S6).

# INVARIANTS:
#   denom = exact N_completed / N_total reported per suite; exit non-zero if any case fails
#   units = Angstrom / eV / eV/A / MiB (1024^2 bytes); cutoffs = 50.2021628 / 21.1670904 A
#   split = none (physics/kernel benchmark; fixed RNG seeds 20260200, 4321, 42; ABABAB interleaved)
#   cache_key = binary/script/structure SHA256 written to manifest_<suite>.json; isolated SYMMETRIX_JIT_CACHE
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parents[1]
sys.path.insert(0, str(REPO / "contrib" / "bench_v010"))
sys.path.insert(0, str(REPO / "python"))

from common import (
    CN_CUTOFF,
    CUTOFF,
    STRUCTS,
    VERSION,
    classify_failure,
    load_lammps_replicated,
    query_gpu_info,
    read_lammps_data,
    sample_gpu_mem,
    sha256_file,
    tier_atoms,
    tier_to_k,
    to_text,
    write_manifest,
)

WBASE_A = max(CN_CUTOFF, (21.1670904 / 50.2021628) * CUTOFF)
WFACS = (0.20, 0.25, 0.40, 0.50)
TPAS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
MAXC = 5
BOOTSTRAP_SEED = 20260200
BOOTSTRAP_N = 2000

TORCH_TIERS = ("T1", "T4", "T6", "T8")
KOKKOS_TIERS = ("T1", "T4", "T6")
B2_TIERS = ("T1", "T2", "T3")
B1_TIERS = ("T5", "T6", "T7")
ALL_STRUCTS = ("al_alkane", "water", "hea")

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

MD_AUDIT_TMPL = """units metal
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
thermo_style custom step temp pe
thermo_modify norm no format float %.12g
thermo 10
run 50
"""

PAIR_SYMONLY_TMPL = (
    "pair_style    symmetrix/mace/float32/kk no_domain_decomposition streamed_edges direct profile capacity ${jit_arguments}\n"
    "pair_coeff    * * ${model} ${elems}\n"
)

PAIR_SYM_HYBRID_TMPL = (
    "pair_style    hybrid/overlay symmetrix/mace/float32/kk no_domain_decomposition streamed_edges direct profile capacity ${jit_arguments} ${d3args}\n"
    "pair_coeff    * * symmetrix/mace/float32/kk ${model} ${elems}\n"
    "pair_coeff    * * ${d3name} ${elems}\n"
)


def flush_csv(path: Path, cols: list[str], rows: list[list[Any]]) -> None:
    """Write a TSV file atomically for incremental monitoring."""
    for idx, row in enumerate(rows):
        if len(row) != len(cols):
            raise ValueError(f"{path.name} row {idx} has {len(row)} fields, expected {len(cols)}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(cols)
        w.writerows(rows)
    tmp.replace(path)


def paired_interval(
    a_vals: list[float],
    b_vals: list[float],
    mode: str = "ratio",
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float, str]:
    """Paired median and interval. Uses bootstrap 95% CI for n >= 6; exact min..max range for n < 6."""
    import numpy as np

    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError(f"paired interval requires matching non-empty arrays, got {a.shape} vs {b.shape}")
    if mode == "ratio":
        if np.any(b == 0.0):
            return float("nan"), float("nan"), float("nan"), "invalid_div0"
        stat = a / b
    elif mode == "diff":
        stat = a - b
    elif mode == "ovh_red_pct":
        if np.any(b <= 0.0):
            return float("nan"), float("nan"), float("nan"), "invalid_denom"
        stat = (1.0 - a / b) * 100.0
    else:
        raise ValueError(f"unknown interval mode: {mode}")
    obs = float(np.median(stat))
    if len(stat) < 6:
        return obs, float(np.min(stat)), float(np.max(stat)), f"range_n{len(stat)}"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(stat), size=(n_boot, len(stat)))
    boots = np.median(stat[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi), f"boot95_n{len(stat)}"


def tune_until_done(d3, call_fn, max_calls: int = 2000) -> tuple[int, float, float]:
    """Advance autotuner until convergence; return (ntune, tune_s, min_cell_width_seen)."""
    t0 = time.perf_counter()
    ntune = 0
    min_cw = float("inf")
    while ntune == 0 or d3.tuning:
        call_fn()
        cw = float(d3.cell_width)
        if cw > 0.0 and cw < min_cw:
            min_cw = cw
        ntune += 1
        if ntune > max_calls:
            raise RuntimeError(f"autotuning did not converge within {max_calls} calls")
    return ntune, time.perf_counter() - t0, (0.0 if min_cw == float("inf") else min_cw)


def time_block(fn, sync_fn, warm: int, reps: int) -> float:
    """Warm up and return median ms/call with explicit device synchronization."""
    for _ in range(warm):
        fn()
    sync_fn()
    ts: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync_fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(median(ts))


def kokkos_warmup_steps(tier: str) -> int:
    """Conservative warm-up so v0.2.0 autotuner always finishes before block 0 (incl. B1/B2)."""
    if tier == "T1":
        return 260
    if tier == "T4":
        return 120
    return 100


def load_carbon_supercell(nx: int = 16, ny: int = 16, nz: int = 8):
    """Build a replicated pure-carbon cell on the hea.data lattice (524,288 atoms at 16x16x8)."""
    import numpy as np

    spec = STRUCTS["hea"]
    _, pos0, cell0 = read_lammps_data(spec["file"], spec["type_z"])
    shifts = np.array(
        [cell0[0] * ix + cell0[1] * iy + cell0[2] * iz for ix in range(nx) for iy in range(ny) for iz in range(nz)],
        dtype=np.float64,
    )
    pos = np.ascontiguousarray((pos0[None, :, :] + shifts[:, None, :]).reshape(-1, 3), dtype=np.float64)
    cell = cell0.copy()
    cell[0] *= nx
    cell[1] *= ny
    cell[2] *= nz
    return pos, np.ascontiguousarray(cell, dtype=np.float64)


def run_b5_vram_probe(lib_path: str, nt_user: int, fp64: int, nx: int, ny: int, nz: int) -> dict[str, Any]:
    """Run one clean isolated subprocess measuring CUDA device memory delta via mem_get_info()."""
    probe_code = r"""
import ctypes, json, sys
import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
from common import CN_CUTOFF, CUTOFF, read_lammps_data, STRUCTS
from kangd3 import load_library

lib_path, nt_user, fp64, nx, ny, nz = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
_, pos0, cell0 = read_lammps_data(STRUCTS["hea"]["file"], STRUCTS["hea"]["type_z"])
shifts = np.array(
    [cell0[0] * ix + cell0[1] * iy + cell0[2] * iz for ix in range(nx) for iy in range(ny) for iz in range(nz)],
    dtype=np.float64,
)
pos = np.ascontiguousarray((pos0[None, :, :] + shifts[:, None, :]).reshape(-1, 3), dtype=np.float64)
cell = cell0.copy()
cell[0] *= nx
cell[1] *= ny
cell[2] *= nz
n = len(pos)
types = np.ascontiguousarray(np.arange(n, dtype=np.int32) % nt_user, dtype=np.int32)
z_elems = np.full(nt_user, 6, dtype=np.int32)
origin = np.zeros(3, dtype=np.float64)
pbc = np.ones(3, dtype=np.int32)
forces = np.zeros((n, 3), dtype=np.float64)
virial = np.zeros(6, dtype=np.float64)
e = ctypes.c_double(0.0)

_ = torch.zeros(1, device="cuda")
torch.cuda.synchronize()
free_before, total_b = torch.cuda.mem_get_info()

lib = load_library(lib_path)
h = lib.kangd3_new()
assert h
assert lib.kangd3_set_method(h, b"bj", b"pbe") == 0
assert lib.kangd3_set_cutoffs(h, CUTOFF, CN_CUTOFF) == 0
assert lib.kangd3_set_options(h, fp64, 0, 1, 0.0, 1) == 0
assert lib.kangd3_set_tuning(h, 1, 1) == 0
assert lib.kangd3_set_timing(h, 0) == 0
assert lib.kangd3_set_elements(h, nt_user, z_elems) == 0
uniq = int(lib.kangd3_unique_elements(h)) if hasattr(lib, "kangd3_unique_elements") else nt_user
assert lib.kangd3_compute(h, n, pos, types, cell, origin, pbc, ctypes.byref(e), forces, virial, None) == 0
torch.cuda.synchronize()
free_after, _ = torch.cuda.mem_get_info()
delta_mib = (free_before - free_after) / (1024.0 * 1024.0)
lib.kangd3_free(h)
print(json.dumps({"n": n, "nt_user": nt_user, "unique_elements": uniq, "vram_delta_mib": delta_mib, "free_before_mib": free_before / 1048576.0, "free_after_mib": free_after / 1048576.0, "total_mib": total_b / 1048576.0}))
"""
    cmd = [
        sys.executable,
        "-c",
        probe_code,
        str(REPO / "contrib" / "bench_v010"),
        str(REPO / "python"),
        str(lib_path),
        str(nt_user),
        str(fp64),
        str(nx),
        str(ny),
        str(nz),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(
            f"B5 VRAM probe failed (rc={proc.returncode}, lib={lib_path}, nt={nt_user}, fp64={fp64}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    return json.loads(last_line)


def run_suite_torch(args, out_dir: Path) -> tuple[int, int]:
    """Sub-suite 1: PyTorch CUDA zero-copy (R2a) vs v0.1.3 host/e2e and v0.2.0 host."""
    import numpy as np
    import torch
    from kangd3 import D3

    tsv = out_dir / "bench_v020_torch.tsv"
    cyc_tsv = out_dir / "bench_v020_torch_cycles.tsv"
    cols = [
        "struct", "tier", "k", "atoms", "energy", "status",
        "n_cycles_done", "n_cycles_total", "rel_dF_torch_vs_v013", "abs_dE_per_atom",
        "v013_host_ms", "v013_e2e_ms", "v020_host_ms", "v020_torch_ms",
        "delta_e2e_ms", "delta_e2e_lo", "delta_e2e_hi",
        "speedup_e2e_med", "speedup_e2e_lo", "speedup_e2e_hi", "interval_kind",
        "ratio_torch_vs_e2e", "ratio_host_v020_vs_v013",
        "v013_h_tpa", "v013_h_cw", "v013_h_pr",
        "v013_e_tpa", "v013_e_cw", "v013_e_pr",
        "v020_h_tpa", "v020_h_cw", "v020_h_pr",
        "v020_t_tpa", "v020_t_cw", "v020_t_pr",
        "v013_h_ntune", "v013_e_ntune", "v020_h_ntune", "v020_t_ntune",
        "v013_h_tune_s", "v013_e_tune_s", "v020_h_tune_s", "v020_t_tune_s",
        "note",
    ]
    cyc_cols = ["struct", "tier", "atoms", "energy", "cycle", "arm", "ms_per_call", "reps"]
    rows: list[list[Any]] = []
    cyc_rows: list[list[Any]] = []
    n_cycles = 6
    total_cases = len(ALL_STRUCTS) * len(TORCH_TIERS) * 2
    ok_cases = 0
    sync = torch.cuda.synchronize

    for struct in ALL_STRUCTS:
        for tier in TORCH_TIERS:
            k = tier_to_k(struct, tier)
            z_np, pos_np, cell_np = load_lammps_replicated(struct, k)
            atoms = len(z_np)
            uniq_z = np.unique(z_np)
            z_gpu = torch.as_tensor(z_np, dtype=torch.int32, device="cuda")
            pos_gpu = torch.as_tensor(pos_np, dtype=torch.float64, device="cuda")
            reps = 15 if tier in ("T1", "T4") else 5

            for e_on in (True, False):
                d_v13_h = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision="fp32",
                             kernel="auto", timing=False, library=args.lib_v013, device="gpu")
                d_v13_e = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision="fp32",
                             kernel="auto", timing=False, library=args.lib_v013, device="gpu")
                d_v20_h = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision="fp32",
                             kernel="auto", timing=False, library=args.lib_v020, device="gpu")
                d_v20_t = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision="fp32",
                             kernel="auto", timing=False, library=args.lib_v020, device="gpu")
                d_v20_t.set_elements(uniq_z)

                def call_v13_h(d=d_v13_h, z=z_np, p=pos_np, c=cell_np, e=e_on):
                    return d.compute(z, p, c, True, energy=e)

                def call_v13_e(d=d_v13_e, z=z_np, pg=pos_gpu, c=cell_np, e=e_on):
                    p_cpu = pg.cpu().numpy()
                    res = d.compute(z, p_cpu, c, True, energy=e)
                    f_g = torch.from_numpy(res["forces"]).to(pg.device)
                    if e:
                        _ = torch.tensor(res["energy"], dtype=torch.float64, device=pg.device)
                        _ = torch.from_numpy(res["virial"]).to(pg.device)
                    return f_g

                def call_v20_h(d=d_v20_h, z=z_np, p=pos_np, c=cell_np, e=e_on):
                    return d.compute(z, p, c, True, energy=e)

                def call_v20_t(d=d_v20_t, zg=z_gpu, pg=pos_gpu, c=cell_np, e=e_on):
                    return d.compute_torch(zg, pg, c, True, energy=e)

                n13_h, t13_h, _ = tune_until_done(d_v13_h, call_v13_h)
                n13_e, t13_e, _ = tune_until_done(d_v13_e, call_v13_e)
                n20_h, t20_h, _ = tune_until_done(d_v20_h, call_v20_h)
                n20_t, t20_t, _ = tune_until_done(d_v20_t, call_v20_t)
                sync()

                ref = call_v13_h()
                got = call_v20_t()
                sync()
                f_ref = ref["forces"]
                f_got = got["forces"].cpu().numpy()
                fmax = float(np.abs(f_ref).max())
                rel_df = float(np.abs(f_got - f_ref).max() / max(fmax, 1e-30))
                if e_on:
                    abs_de_pa = float(abs(float(got["energy"].item()) - float(ref["energy"])) / atoms)
                else:
                    abs_de_pa = 0.0 if (np.isnan(ref["energy"]) and bool(torch.isnan(got["energy"]).item())) else float("inf")
                if rel_df > 1e-5 or abs_de_pa > 1e-6:
                    raise RuntimeError(
                        f"torch parity FAIL on {struct} {tier} energy={e_on}: rel_dF={rel_df:.3e}, |dE|/N={abs_de_pa:.3e}"
                    )

                arms = [
                    ("v013_host", call_v13_h),
                    ("v013_e2e", call_v13_e),
                    ("v020_host", call_v20_h),
                    ("v020_torch", call_v20_t),
                ]
                per_arm: dict[str, list[float]] = {name: [] for name, _ in arms}
                for cyc in range(n_cycles):
                    order = arms if (cyc % 2 == 0) else list(reversed(arms))
                    for name, fn in order:
                        ms = time_block(fn, sync, warm=2, reps=reps)
                        per_arm[name].append(ms)
                        cyc_rows.append([struct, tier, atoms, int(e_on), cyc, name, f"{ms:.4f}", reps])

                d_ms, d_lo, d_hi, ik = paired_interval(per_arm["v013_e2e"], per_arm["v020_torch"], mode="diff")
                sp_e2e, sp_lo, sp_hi, _ = paired_interval(per_arm["v013_e2e"], per_arm["v020_torch"], mode="ratio")
                r_te, _, _, _ = paired_interval(per_arm["v020_torch"], per_arm["v013_e2e"], mode="ratio")
                r_host, _, _, _ = paired_interval(per_arm["v020_host"], per_arm["v013_host"], mode="ratio")

                ok_cases += 1
                rows.append([
                    struct, tier, k, atoms, int(e_on), "OK",
                    n_cycles, n_cycles, f"{rel_df:.3e}", f"{abs_de_pa:.3e}",
                    f"{median(per_arm['v013_host']):.4f}",
                    f"{median(per_arm['v013_e2e']):.4f}",
                    f"{median(per_arm['v020_host']):.4f}",
                    f"{median(per_arm['v020_torch']):.4f}",
                    f"{d_ms:.4f}", f"{d_lo:.4f}", f"{d_hi:.4f}",
                    f"{sp_e2e:.4f}", f"{sp_lo:.4f}", f"{sp_hi:.4f}", ik,
                    f"{r_te:.4f}", f"{r_host:.4f}",
                    d_v13_h.threads_per_atom, f"{d_v13_h.cell_width:.3f}", d_v13_h.prune,
                    d_v13_e.threads_per_atom, f"{d_v13_e.cell_width:.3f}", d_v13_e.prune,
                    d_v20_h.threads_per_atom, f"{d_v20_h.cell_width:.3f}", d_v20_h.prune,
                    d_v20_t.threads_per_atom, f"{d_v20_t.cell_width:.3f}", d_v20_t.prune,
                    n13_h, n13_e, n20_h, n20_t,
                    f"{t13_h:.3f}", f"{t13_e:.3f}", f"{t20_h:.3f}", f"{t20_t:.3f}",
                    "",
                ])
                flush_csv(tsv, cols, rows)
                flush_csv(cyc_tsv, cyc_cols, cyc_rows)
                print(
                    f"[torch {ok_cases}/{total_cases}] {struct} {tier} E={int(e_on)}: "
                    f"v013_e2e={rows[-1][11]} v020_torch={rows[-1][13]} ms "
                    f"(Δ={d_ms:+.2f} ms [{d_lo:+.2f},{d_hi:+.2f}], {sp_e2e:.3f}x {ik}) rel_dF={rel_df:.2e}",
                    flush=True,
                )
                del order, fn, arms, call_v13_h, call_v13_e, call_v20_h, call_v20_t, ref, got
                del d_v13_h, d_v13_e, d_v20_h, d_v20_t
                torch.cuda.empty_cache()

            del z_gpu, pos_gpu
            torch.cuda.empty_cache()
    print(f"[torch] DONE {ok_cases}/{total_cases}", flush=True)
    return ok_cases, total_cases


def parse_step0_poteng(log_text: str) -> float | None:
    """Extract step-0 PotEng from a LAMMPS thermo table."""
    in_tbl = False
    pe_idx = None
    for line in log_text.splitlines():
        toks = line.split()
        if len(toks) >= 3 and toks[0] == "Step" and "PotEng" in toks:
            in_tbl = True
            pe_idx = toks.index("PotEng")
            continue
        if in_tbl:
            if line.strip().startswith("Loop time"):
                in_tbl = False
                continue
            if toks and toks[0] == "0" and pe_idx is not None and len(toks) > pe_idx:
                return float(toks[pe_idx])
    return None


def _run_lmp_pg(cmd: list[str], timeout_s: int) -> tuple[int, str]:
    """Run LAMMPS in its own process group so TimeoutExpired kills child lmp processes too."""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=(os.name != "nt"),
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return proc.returncode, out + "\n" + err
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        out, err = proc.communicate()
        return 124, to_text(out) + "\n" + to_text(err) + "\nTIMEOUT"


def run_suite_kokkos(args, out_dir: Path) -> tuple[int, int]:
    """Sub-suite 2: Symmetrix-XL + d3/kang/kk 300 K NVE (R2b) with same-binary controls."""
    work_dir = out_dir / "kokkos_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    md_in = work_dir / "md.in"
    md_in.write_text(MD_IN_TMPL, encoding="utf-8")
    md_audit = work_dir / "md_audit.in"
    md_audit.write_text(MD_AUDIT_TMPL, encoding="utf-8")
    pair_symonly = work_dir / "pair_symonly.in"
    pair_symonly.write_text(PAIR_SYMONLY_TMPL, encoding="utf-8")
    pair_hybrid = work_dir / "pair_sym_hybrid.in"
    pair_hybrid.write_text(PAIR_SYM_HYBRID_TMPL, encoding="utf-8")

    # Separate 50-step fixed-tpa=64 timing=yes audit on T1 al_alkane proving device path selected
    timing_re = re.compile(r"upload\s+([0-9.]+)\s+\|\s+CN")
    audit: dict[str, Any] = {}
    for arm_name, d3name, d3args in (
        ("v020_kk_d3", "d3/kang/kk",
         f"d3/kang/kk bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp32 threads_per_atom 64 timing yes"),
        ("v020_host_d3", "d3/kang/kk/host",
         f"d3/kang/kk/host bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp32 threads_per_atom 64 timing yes"),
    ):
        spec = STRUCTS["al_alkane"]
        tag = f"audit.{arm_name}"
        cmd = [
            "mpirun", "-np", "1", str(args.lmp_sym_v020),
            "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half", "gpu/aware", "off",
            "-in", str(md_audit),
            "-var", "pair_in", str(pair_hybrid),
            "-var", "atomstyle", spec["atom_style"],
            "-var", "data", str(spec["file"]),
            "-var", "nx", "1", "-var", "ny", "1", "-var", "nz", "1",
            "-var", "elems", spec["elems"],
            "-var", "model", str(args.model),
            "-var", "jit_arguments", args.jit_args,
            "-var", "d3name", d3name,
            "-var", "d3args", d3args,
            "-log", str(work_dir / f"{tag}.log"),
        ]
        rc, comb = _run_lmp_pg(cmd, timeout_s=600)
        (work_dir / f"{tag}.screen").write_text(comb, encoding="utf-8", errors="ignore")
        if rc != 0:
            raise RuntimeError(f"kokkos device-path audit failed ({arm_name}, rc={rc}):\n{comb[-2500:]}")
        m = timing_re.search(comb)
        if not m:
            log_txt = (work_dir / f"{tag}.log").read_text(encoding="utf-8", errors="ignore")
            m = timing_re.search(log_txt)
        upload_s = float(m.group(1)) if m else None
        audit[arm_name] = {
            "meaning": "device path selected (internal upload timer = 0.0) vs host fallback (> 0.0); hardware cudaMemcpy count requires nsys --trace=cuda",
            "upload_s": upload_s,
            "timing_line": m.group(0) if m else "MISSING",
        }
    if audit["v020_kk_d3"]["upload_s"] != 0.0 or audit["v020_host_d3"]["upload_s"] is None or audit["v020_host_d3"]["upload_s"] <= 0.0:
        raise RuntimeError(f"kokkos device-path audit FAILED: {audit}")
    (out_dir / "bench_v020_kokkos_device_path_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[kokkos] device-path audit PASS: {audit}", flush=True)

    tsv = out_dir / "bench_v020_kokkos_mace.tsv"
    cyc_tsv = out_dir / "bench_v020_kokkos_cycles.tsv"
    cols = [
        "struct", "tier", "k", "atoms", "status",
        "n_cycles_done", "n_cycles_total", "warm_steps", "blk_steps", "interval_kind",
        "d3_step0_dE_kk_vs_host_pa", "d3_step0_dE_v012_vs_host_pa",
        "v012_symonly_ms", "v020_symonly_ms", "v012_host_ms", "v020_host_ms", "v020_kk_ms",
        "d3_ovh_v012_host_ms", "d3_ovh_v020_host_ms", "d3_ovh_v020_kk_ms",
        "ovh_red_pct_vs_v020h_med", "ovh_red_vs_v020h_lo", "ovh_red_vs_v020h_hi",
        "ovh_red_pct_vs_v012h_med", "ovh_red_vs_v012h_lo", "ovh_red_vs_v012h_hi",
        "ratio_kk_vs_v020_host", "r20_lo", "r20_hi",
        "ratio_kk_vs_v012_host", "r12_lo", "r12_hi",
        "peak_mib_v012_sym", "peak_mib_v020_sym", "peak_mib_v012_host", "peak_mib_v020_host", "peak_mib_v020_kk",
        "note",
    ]
    cyc_cols = [
        "struct", "tier", "atoms", "cycle", "arm", "status",
        "block_med_ms", "blk0_ms", "blk1_ms", "blk2_ms", "peak_delta_mib", "step0_pe", "elapsed_s",
    ]
    rows: list[list[Any]] = []
    cyc_rows: list[list[Any]] = []

    arm_defs = [
        ("v012_symonly", args.lmp_sym_v012, pair_symonly, "none", ""),
        ("v020_symonly", args.lmp_sym_v020, pair_symonly, "none", ""),
        ("v012_host_d3", args.lmp_sym_v012, pair_hybrid, "d3/kang",
         f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp32 timing no"),
        ("v020_host_d3", args.lmp_sym_v020, pair_hybrid, "d3/kang/kk/host",
         f"d3/kang/kk/host bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp32 timing no"),
        ("v020_kk_d3", args.lmp_sym_v020, pair_hybrid, "d3/kang/kk",
         f"d3/kang/kk bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp32 timing no"),
    ]
    total_cases = len(ALL_STRUCTS) * len(KOKKOS_TIERS)
    ok_cases = 0

    for struct in ALL_STRUCTS:
        spec = STRUCTS[struct]
        for tier in KOKKOS_TIERS:
            k = tier_to_k(struct, tier)
            atoms = tier_atoms(struct, k)
            nx = ny = k
            nz = k if spec["is_3d"] else 1
            warm = kokkos_warmup_steps(tier)
            blk_steps = 100 if tier in ("T1", "T4") else 40
            n_cycles = 6 if tier in ("T1", "T4") else 3

            per_arm_cyc: dict[str, list[float]] = {a[0]: [] for a in arm_defs}
            per_arm_blks: dict[str, list[float]] = {a[0]: [] for a in arm_defs}
            per_arm_mib: dict[str, list[int]] = {a[0]: [] for a in arm_defs}
            step0_pes: dict[str, float] = {}
            failed_notes: list[str] = []

            for cyc in range(n_cycles):
                order = arm_defs if (cyc % 2 == 0) else list(reversed(arm_defs))
                for arm_name, lmp_exe, pair_in, d3name, d3args in order:
                    tag = f"{struct}.{tier}.c{cyc}.{arm_name}"
                    cmd = [
                        "mpirun", "-np", "1", str(lmp_exe),
                        "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half", "gpu/aware", "off",
                        "-in", str(md_in),
                        "-var", "pair_in", str(pair_in),
                        "-var", "atomstyle", spec["atom_style"],
                        "-var", "data", str(spec["file"]),
                        "-var", "nx", str(nx), "-var", "ny", str(ny), "-var", "nz", str(nz),
                        "-var", "elems", spec["elems"],
                        "-var", "model", str(args.model),
                        "-var", "jit_arguments", args.jit_args,
                        "-var", "d3name", d3name,
                        "-var", "d3args", d3args,
                        "-var", "warm_steps", str(warm),
                        "-var", "blk_steps", str(blk_steps),
                        "-log", str(work_dir / f"{tag}.log"),
                    ]
                    t0 = time.perf_counter()
                    with sample_gpu_mem(work_dir / f"{tag}.mem") as mstat:
                        rc, comb = _run_lmp_pg(cmd, timeout_s=1800)
                    el = time.perf_counter() - t0
                    (work_dir / f"{tag}.screen").write_text(comb, encoding="utf-8", errors="ignore")
                    loops = [1e3 * float(x) / blk_steps for x in re.findall(r"^Loop time of\s+([0-9.eE+-]+)\s+on", comb, flags=re.MULTILINE)]
                    log_path = work_dir / f"{tag}.log"
                    log_txt = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""
                    pe0 = parse_step0_poteng(log_txt)
                    if rc != 0 or len(loops) < 4 or pe0 is None:
                        st = classify_failure(rc if rc != 0 else 1, comb) if (rc != 0 or len(loops) < 4) else "PARSE_ERR"
                        note = " | ".join(ln.strip() for ln in comb.splitlines()[-4:] if ln.strip())[:160]
                        failed_notes.append(f"{arm_name}@c{cyc}:{st}:{note}")
                        cyc_rows.append([struct, tier, atoms, cyc, arm_name, st, "-", "-", "-", "-", mstat["peak_delta_mib"], pe0 if pe0 is not None else "-", f"{el:.2f}"])
                    else:
                        blks = loops[-3:]
                        bmed = float(median(blks))
                        per_arm_cyc[arm_name].append(bmed)
                        per_arm_blks[arm_name].extend(blks)
                        per_arm_mib[arm_name].append(int(mstat["peak_delta_mib"]))
                        if cyc == 0:
                            step0_pes[arm_name] = pe0
                        cyc_rows.append([struct, tier, atoms, cyc, arm_name, "OK", f"{bmed:.4f}", f"{blks[0]:.4f}", f"{blks[1]:.4f}", f"{blks[2]:.4f}", mstat["peak_delta_mib"], f"{pe0:.12g}", f"{el:.2f}"])
                    flush_csv(cyc_tsv, cyc_cols, cyc_rows)

            if failed_notes:
                rows.append([
                    struct, tier, k, atoms, "FAIL",
                    min(len(per_arm_cyc[a[0]]) for a in arm_defs), n_cycles, warm, blk_steps, "-",
                    "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-",
                    "-", "-", "-", "-", "-", "; ".join(failed_notes)[:240],
                ])
                flush_csv(tsv, cols, rows)
                print(f"[kokkos] {struct} {tier}: FAIL ({failed_notes})", flush=True)
                continue

            # Same-binary D3-only step-0 energy per atom check
            d3_e_kk = (step0_pes["v020_kk_d3"] - step0_pes["v020_symonly"]) / atoms
            d3_e_v20h = (step0_pes["v020_host_d3"] - step0_pes["v020_symonly"]) / atoms
            d3_e_v12h = (step0_pes["v012_host_d3"] - step0_pes["v012_symonly"]) / atoms
            de_kk_pa = abs(d3_e_kk - d3_e_v20h)
            de_12_pa = abs(d3_e_v12h - d3_e_v20h)
            if de_kk_pa > 1e-6 or de_12_pa > 1e-6:
                rows.append([
                    struct, tier, k, atoms, "PARITY_FAIL",
                    n_cycles, n_cycles, warm, blk_steps, "-",
                    f"{de_kk_pa:.3e}", f"{de_12_pa:.3e}",
                    "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-",
                    "-", "-", "-", "-", "-", "step0 D3 energy mismatch > 1e-6 eV/atom",
                ])
                flush_csv(tsv, cols, rows)
                print(f"[kokkos] {struct} {tier}: PARITY_FAIL dE_kk={de_kk_pa:.3e} dE_v12={de_12_pa:.3e}", flush=True)
                continue

            # Same-binary per-cycle overheads
            ovh_v12_cyc = [h - s for h, s in zip(per_arm_cyc["v012_host_d3"], per_arm_cyc["v012_symonly"])]
            ovh_v20h_cyc = [h - s for h, s in zip(per_arm_cyc["v020_host_d3"], per_arm_cyc["v020_symonly"])]
            ovh_v20k_cyc = [k_ - s for k_, s in zip(per_arm_cyc["v020_kk_d3"], per_arm_cyc["v020_symonly"])]

            red20, red20_lo, red20_hi, ik = paired_interval(ovh_v20k_cyc, ovh_v20h_cyc, mode="ovh_red_pct")
            red12, red12_lo, red12_hi, _ = paired_interval(ovh_v20k_cyc, ovh_v12_cyc, mode="ovh_red_pct")
            r20, r20_lo, r20_hi, _ = paired_interval(per_arm_cyc["v020_kk_d3"], per_arm_cyc["v020_host_d3"], mode="ratio")
            r12, r12_lo, r12_hi, _ = paired_interval(per_arm_cyc["v020_kk_d3"], per_arm_cyc["v012_host_d3"], mode="ratio")

            ok_cases += 1
            rows.append([
                struct, tier, k, atoms, "OK",
                n_cycles, n_cycles, warm, blk_steps, ik,
                f"{de_kk_pa:.3e}", f"{de_12_pa:.3e}",
                f"{median(per_arm_blks['v012_symonly']):.4f}",
                f"{median(per_arm_blks['v020_symonly']):.4f}",
                f"{median(per_arm_blks['v012_host_d3']):.4f}",
                f"{median(per_arm_blks['v020_host_d3']):.4f}",
                f"{median(per_arm_blks['v020_kk_d3']):.4f}",
                f"{median(ovh_v12_cyc):.4f}", f"{median(ovh_v20h_cyc):.4f}", f"{median(ovh_v20k_cyc):.4f}",
                f"{red20:.2f}", f"{red20_lo:.2f}", f"{red20_hi:.2f}",
                f"{red12:.2f}", f"{red12_lo:.2f}", f"{red12_hi:.2f}",
                f"{r20:.4f}", f"{r20_lo:.4f}", f"{r20_hi:.4f}",
                f"{r12:.4f}", f"{r12_lo:.4f}", f"{r12_hi:.4f}",
                max(per_arm_mib["v012_symonly"]), max(per_arm_mib["v020_symonly"]),
                max(per_arm_mib["v012_host_d3"]), max(per_arm_mib["v020_host_d3"]),
                max(per_arm_mib["v020_kk_d3"]),
                "",
            ])
            flush_csv(tsv, cols, rows)
            print(
                f"[kokkos {ok_cases}/{total_cases}] {struct} {tier} ({ik}): "
                f"ovh_v12={median(ovh_v12_cyc):.2f} ovh_v20h={median(ovh_v20h_cyc):.2f} ovh_v20kk={median(ovh_v20k_cyc):.2f} ms "
                f"(red20={red20:+.1f}% [{red20_lo:+.1f},{red20_hi:+.1f}]) dE_kk={de_kk_pa:.2e}",
                flush=True,
            )
    print(f"[kokkos] DONE {ok_cases}/{total_cases}", flush=True)
    return ok_cases, total_cases


def run_suite_autotuner(args, out_dir: Path) -> tuple[int, int]:
    """Sub-suite 3: B2 (fp64 interleaved 80-pt oracle) and B1 (mixed T5-T7 RTX 4090 parity)."""
    import torch
    from kangd3 import D3

    tsv = out_dir / "bench_v020_autotuner_b1b2.tsv"
    cols = [
        "part", "prec", "struct", "tier", "k", "atoms", "energy", "status",
        "n_cycles_done", "n_cycles_total", "interval_kind",
        "v013_ms", "v020_ms", "ratio_v020_vs_v013", "ratio_lo", "ratio_hi",
        "v013_ntune", "v020_ntune", "v013_tune_s", "v020_tune_s",
        "v013_tpa", "v013_wfac", "v013_prune", "v020_tpa", "v020_wfac", "v020_prune", "v020_vdw_cap",
        "b2_evaluated", "b2_selected",
        "oracle80_scan_ms", "oracle80_ms", "oracle80_cfg",
        "v013_oracle80_ratio", "v020_oracle80_ratio", "v020_o_lo", "v020_o_hi",
    ]
    rows: list[list[Any]] = []
    sync = torch.cuda.synchronize
    n_cycles = 6

    cases: list[tuple[str, str, str, str, bool, bool]] = []
    for struct in ALL_STRUCTS:
        for tier in B2_TIERS:
            cases.append(("B2_fp64", "fp64", struct, tier, True, True))
    for struct in ALL_STRUCTS:
        for tier in B1_TIERS:
            cases.append(("B1_mixed", "fp32", struct, tier, True, False))
        cases.append(("B1_mixed", "fp32", struct, "T6", False, False))

    ok_cases = 0
    for part, prec, struct, tier, e_on, do_oracle in cases:
        k = tier_to_k(struct, tier)
        z_np, pos_np, cell_np = load_lammps_replicated(struct, k)
        atoms = len(z_np)

        d13 = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec,
                 kernel="auto", timing=False, library=args.lib_v013, device="gpu")
        d20 = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec,
                 kernel="auto", timing=False, library=args.lib_v020, device="gpu")

        def c13(d=d13, z=z_np, p=pos_np, c=cell_np, e=e_on):
            return d.compute(z, p, c, True, energy=e)

        def c20(d=d20, z=z_np, p=pos_np, c=cell_np, e=e_on):
            return d.compute(z, p, c, True, energy=e)

        n13, t13_s, _ = tune_until_done(d13, c13)
        n20, t20_s, min_cw20 = tune_until_done(d20, c20)
        t_probe = time_block(c20, sync, warm=1, reps=3)
        reps = 9 if t_probe < 2.0 else 5

        tpa13 = d13.threads_per_atom
        wfac13 = d13.cell_width / WBASE_A if d13.cell_width > 0 else 0.0
        pr13 = d13.prune
        tpa20 = d20.threads_per_atom
        wfac20 = d20.cell_width / WBASE_A if d20.cell_width > 0 else 0.0
        pr20 = d20.prune
        cap20 = d20.vdw_cap
        b2_eval = int(0.0 < min_cw20 < 0.24 * WBASE_A)
        b2_sel = int(0.0 < wfac20 < 0.24)

        if do_oracle:
            best_scan_ms = None
            best_tuple = None
            for wfac in WFACS:
                cw = wfac * WBASE_A
                for prune_on in (0, 1):
                    for tpa in TPAS:
                        if atoms * tpa > 200_000_000:
                            continue
                        d_o = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec,
                                 kernel="auto", threads_per_atom=tpa, cell_width=cw, prune=prune_on,
                                 timing=False, library=args.lib_v020, device="gpu")
                        ms = time_block(
                            lambda d=d_o, z=z_np, p=pos_np, c=cell_np, e=e_on: d.compute(z, p, c, True, energy=e),
                            sync, warm=2, reps=reps,
                        )
                        del d_o
                        if best_scan_ms is None or ms < best_scan_ms:
                            best_scan_ms = ms
                            best_tuple = (tpa, wfac, prune_on)
            assert best_scan_ms is not None and best_tuple is not None
            btpa, bwfac, bpr = best_tuple
            d_best = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec,
                        kernel="auto", threads_per_atom=btpa, cell_width=bwfac * WBASE_A, prune=bpr,
                        timing=False, library=args.lib_v020, device="gpu")

            def c_best(d=d_best, z=z_np, p=pos_np, c=cell_np, e=e_on):
                return d.compute(z, p, c, True, energy=e)

            arms = [("v013", c13), ("v020", c20), ("oracle_best", c_best)]
            per_arm: dict[str, list[float]] = {"v013": [], "v020": [], "oracle_best": []}
            for cyc in range(n_cycles):
                order = arms if (cyc % 2 == 0) else list(reversed(arms))
                for name, fn in order:
                    per_arm[name].append(time_block(fn, sync, warm=2, reps=reps))
            o_ms = float(median(per_arm["oracle_best"]))
            m13 = float(median(per_arm["v013"]))
            m20 = float(median(per_arm["v020"]))
            rat, r_lo, r_hi, ik = paired_interval(per_arm["v020"], per_arm["v013"], mode="ratio")
            r20_o, r20_o_lo, r20_o_hi, _ = paired_interval(per_arm["v020"], per_arm["oracle_best"], mode="ratio")
            r13_o = m13 / o_ms
            o_scan_s = f"{best_scan_ms:.4f}"
            o_ms_s = f"{o_ms:.4f}"
            o_cfg = f"tpa={btpa},wfac={bwfac:.2f},prune={bpr}"
            r13_o_s = f"{r13_o:.4f}"
            r20_o_s = f"{r20_o:.4f}"
            r20_olo_s = f"{r20_o_lo:.4f}"
            r20_ohi_s = f"{r20_o_hi:.4f}"
            del order, fn, arms, c_best, d_best
        else:
            arms = [("v013", c13), ("v020", c20)]
            per_arm = {"v013": [], "v020": []}
            for cyc in range(n_cycles):
                order = arms if (cyc % 2 == 0) else list(reversed(arms))
                for name, fn in order:
                    per_arm[name].append(time_block(fn, sync, warm=2, reps=reps))
            m13 = float(median(per_arm["v013"]))
            m20 = float(median(per_arm["v020"]))
            rat, r_lo, r_hi, ik = paired_interval(per_arm["v020"], per_arm["v013"], mode="ratio")
            o_scan_s = o_ms_s = o_cfg = r13_o_s = r20_o_s = r20_olo_s = r20_ohi_s = "-"
            del order, fn, arms

        del c13, c20, d13, d20
        ok_cases += 1
        rows.append([
            part, prec, struct, tier, k, atoms, int(e_on), "OK",
            n_cycles, n_cycles, ik,
            f"{m13:.4f}", f"{m20:.4f}", f"{rat:.4f}", f"{r_lo:.4f}", f"{r_hi:.4f}",
            n13, n20, f"{t13_s:.3f}", f"{t20_s:.3f}",
            tpa13, f"{wfac13:.3f}", pr13, tpa20, f"{wfac20:.3f}", pr20, cap20,
            b2_eval, b2_sel,
            o_scan_s, o_ms_s, o_cfg,
            r13_o_s, r20_o_s, r20_olo_s, r20_ohi_s,
        ])
        flush_csv(tsv, cols, rows)
        print(
            f"[autotuner {ok_cases}/{len(cases)}] {part} {prec} {struct} {tier} E={int(e_on)}: "
            f"v013={m13:.3f} v020={m20:.3f} ms (v20/v13={rat:.3f}) ntune={n13}->{n20} "
            f"wfac={wfac20:.2f} b2_eval={b2_eval} cap={cap20} oracle80={r13_o_s}->{r20_o_s}",
            flush=True,
        )
    print(f"[autotuner] DONE {ok_cases}/{len(cases)}", flush=True)
    return ok_cases, len(cases)


def run_suite_b5b6(args, out_dir: Path) -> tuple[int, int]:
    """Sub-suite 4: B5 (element deduplication VRAM & latency) and B6 (200 A vacuum synthetic trajectory)."""
    import numpy as np
    import torch
    from kangd3 import D3, load_library

    sync = torch.cuda.synchronize
    ok_cases = 0
    total_cases = 6  # 2 B5 + 2 B6 stable + 2 B6 drift_5A

    # --- B5: 5x duplicate Carbon types (N = 524,288, hea lattice 16x16x8) ---
    b5_tsv = out_dir / "bench_v020_b5_dedup.tsv"
    b5_cols = [
        "prec", "atoms", "nt_user", "unique_v020", "G_mib_no_dedup", "G_mib_dedup",
        "vram_delta_v013_5dup_mib", "vram_delta_v020_5dup_mib", "vram_delta_v020_1uniq_mib",
        "vram_saving_v013_minus_v020_mib",
        "v013_5dup_ms", "v020_5dup_ms", "v020_1uniq_ms",
        "ratio_v020_5dup_vs_v013_5dup", "ci_lo", "ci_hi", "interval_kind",
        "abs_dE_bitwise", "max_dF_bitwise", "n_cycles_done", "n_cycles_total",
    ]
    b5_rows: list[list[Any]] = []
    nx, ny, nz = 16, 16, 8
    pos_c, cell_c = load_carbon_supercell(nx, ny, nz)
    n_c = len(pos_c)
    origin0 = np.zeros(3, dtype=np.float64)
    pbc1 = np.ones(3, dtype=np.int32)
    types_5 = np.ascontiguousarray(np.arange(n_c, dtype=np.int32) % 5, dtype=np.int32)
    types_1 = np.zeros(n_c, dtype=np.int32)
    z5 = np.full(5, 6, dtype=np.int32)
    z1 = np.array([6], dtype=np.int32)

    for prec in ("fp32", "fp64"):
        fp64_flag = int(prec == "fp64")
        g_bytes_per_el = 8 if fp64_flag else 4
        p_v13_5 = run_b5_vram_probe(args.lib_v013, 5, fp64_flag, nx, ny, nz)
        p_v20_5 = run_b5_vram_probe(args.lib_v020, 5, fp64_flag, nx, ny, nz)
        p_v20_1 = run_b5_vram_probe(args.lib_v020, 1, fp64_flag, nx, ny, nz)

        lib13 = load_library(args.lib_v013)
        lib20 = load_library(args.lib_v020)

        def make_handle(lib, nt, z_arr, fp64_v=fp64_flag):
            h = lib.kangd3_new()
            assert h
            assert lib.kangd3_set_method(h, b"bj", b"pbe") == 0
            assert lib.kangd3_set_cutoffs(h, CUTOFF, CN_CUTOFF) == 0
            assert lib.kangd3_set_options(h, fp64_v, 0, 1, 0.0, 1) == 0
            assert lib.kangd3_set_tuning(h, 1, 1) == 0
            assert lib.kangd3_set_timing(h, 0) == 0
            assert lib.kangd3_set_elements(h, nt, z_arr) == 0
            return h

        h13_5 = make_handle(lib13, 5, z5)
        h20_5 = make_handle(lib20, 5, z5)
        h20_1 = make_handle(lib20, 1, z1)
        f13_5 = np.zeros((n_c, 3), dtype=np.float64)
        f20_5 = np.zeros((n_c, 3), dtype=np.float64)
        f20_1 = np.zeros((n_c, 3), dtype=np.float64)
        v13_5 = np.zeros(6, dtype=np.float64)
        v20_5 = np.zeros(6, dtype=np.float64)
        v20_1 = np.zeros(6, dtype=np.float64)
        e13_5 = ctypes.c_double(0.0)
        e20_5 = ctypes.c_double(0.0)
        e20_1 = ctypes.c_double(0.0)

        def call_b5(lib, h, tp, ev, fv, vv):
            assert lib.kangd3_compute(h, n_c, pos_c, tp, cell_c, origin0, pbc1, ctypes.byref(ev), fv, vv, None) == 0

        call_b5(lib20, h20_5, types_5, e20_5, f20_5, v20_5)
        call_b5(lib20, h20_1, types_1, e20_1, f20_1, v20_1)
        call_b5(lib13, h13_5, types_5, e13_5, f13_5, v13_5)
        abs_de = abs(e20_5.value - e20_1.value)
        max_df = float(np.abs(f20_5 - f20_1).max())
        if abs_de != 0.0 or max_df != 0.0 or p_v20_5["unique_elements"] != 1:
            raise RuntimeError(
                f"B5 FAIL ({prec}): uniq={p_v20_5['unique_elements']}, |dE|={abs_de:.3e}, max|dF|={max_df:.3e}"
            )

        reps = 5 if prec == "fp32" else 3
        n_cycles = 6
        arms = [
            ("v013_5dup", lambda lb=lib13, h=h13_5, tp=types_5, ev=e13_5, fv=f13_5, vv=v13_5: call_b5(lb, h, tp, ev, fv, vv)),
            ("v020_5dup", lambda lb=lib20, h=h20_5, tp=types_5, ev=e20_5, fv=f20_5, vv=v20_5: call_b5(lb, h, tp, ev, fv, vv)),
            ("v020_1uniq", lambda lb=lib20, h=h20_1, tp=types_1, ev=e20_1, fv=f20_1, vv=v20_1: call_b5(lb, h, tp, ev, fv, vv)),
        ]
        per_arm: dict[str, list[float]] = {a[0]: [] for a in arms}
        for cyc in range(n_cycles):
            order = arms if (cyc % 2 == 0) else list(reversed(arms))
            for name, fn in order:
                per_arm[name].append(time_block(fn, sync, warm=2, reps=reps))

        del order, fn, arms
        lib13.kangd3_free(h13_5)
        lib20.kangd3_free(h20_5)
        lib20.kangd3_free(h20_1)

        rat, r_lo, r_hi, ik = paired_interval(per_arm["v020_5dup"], per_arm["v013_5dup"], mode="ratio")
        g_full_mib = n_c * 5 * MAXC * g_bytes_per_el / (1024.0 * 1024.0)
        g_dedup_mib = n_c * p_v20_5["unique_elements"] * MAXC * g_bytes_per_el / (1024.0 * 1024.0)
        vram_saving = p_v13_5["vram_delta_mib"] - p_v20_5["vram_delta_mib"]
        b5_rows.append([
            prec, n_c, 5, p_v20_5["unique_elements"],
            f"{g_full_mib:.2f}", f"{g_dedup_mib:.2f}",
            f"{p_v13_5['vram_delta_mib']:.2f}", f"{p_v20_5['vram_delta_mib']:.2f}", f"{p_v20_1['vram_delta_mib']:.2f}",
            f"{vram_saving:.2f}",
            f"{median(per_arm['v013_5dup']):.4f}", f"{median(per_arm['v020_5dup']):.4f}", f"{median(per_arm['v020_1uniq']):.4f}",
            f"{rat:.4f}", f"{r_lo:.4f}", f"{r_hi:.4f}", ik,
            f"{abs_de:.3e}", f"{max_df:.3e}", n_cycles, n_cycles,
        ])
        flush_csv(b5_tsv, b5_cols, b5_rows)
        ok_cases += 1
        print(
            f"[B5] {prec} N={n_c}: uniq={p_v20_5['unique_elements']} G={g_full_mib:.1f}->{g_dedup_mib:.1f} MiB "
            f"VRAM_saving={vram_saving:.1f} MiB (v13={p_v13_5['vram_delta_mib']:.1f} v20_5={p_v20_5['vram_delta_mib']:.1f}), "
            f"ratio={rat:.3f}",
            flush=True,
        )

    # --- B6: 200 A vacuum box, synthetic 100-step non-periodic displacement trajectories ---
    b6_tsv = out_dir / "bench_v020_b6_vacuum.tsv"
    b6_cols = [
        "prec", "traj_mode", "kernel_mode", "atoms", "n_steps", "n_cycles_done", "n_cycles_total", "interval_kind",
        "v013_host_traj_ms", "v020_host_traj_ms", "v020_torch_traj_ms",
        "v020_host_step_med_ms", "v020_torch_step_med_ms",
        "speedup_host_vs_v013", "sp_h_lo", "sp_h_hi",
        "speedup_torch_vs_v013", "sp_t_lo", "sp_t_hi",
        "v013_offsets_gen", "offsets_gen_start_h", "offsets_gen_end_h", "offsets_gen_start_t", "offsets_gen_end_t",
        "step99_abs_dE", "step99_max_dF",
    ]
    b6_rows: list[list[Any]] = []
    spec_hea = STRUCTS["hea"]
    z0, pos0, cell0 = read_lammps_data(spec_hea["file"], spec_hea["type_z"])
    shifts_b6 = np.array([cell0[0] * ix for ix in range(2)], dtype=np.float64)
    base_pos = np.ascontiguousarray((pos0[None, :, :] + shifts_b6[:, None, :]).reshape(-1, 3), dtype=np.float64)
    z_b6 = np.tile(z0, 2)
    vac_cell = np.diag([200.0, 200.0, 200.0])
    base_pos = base_pos - base_pos.mean(axis=0) + 100.0
    n_steps = 100
    rng = np.random.default_rng(42)
    disp = np.zeros_like(base_pos)
    traj_stable: list[np.ndarray] = []
    traj_drift5: list[np.ndarray] = []
    for s in range(n_steps):
        disp = np.clip(disp + rng.normal(0.0, 0.03, size=base_pos.shape), -0.8, 0.8)
        traj_stable.append(np.ascontiguousarray(base_pos + disp, dtype=np.float64))
        # Rigidly move atom 0 (low-y edge of hea 2x1x1, span ~12.75 A -> 2 cells) outward in -y
        # by 0.06 A/step (5.94 A total > ~4.2 A margin) so the cache must safely expand to 3 cells.
        p_d = base_pos + disp
        p_d[0, 1] -= 0.06 * s
        traj_drift5.append(np.ascontiguousarray(p_d, dtype=np.float64))

    z_b6_gpu = torch.as_tensor(z_b6, dtype=torch.int32, device="cuda")
    uniq_b6 = np.unique(z_b6)

    for traj_mode, traj_np in (("stable_0p8A", traj_stable), ("drift_6A", traj_drift5)):
        traj_gpu = [torch.as_tensor(p, dtype=torch.float64, device="cuda") for p in traj_np]
        for prec in ("fp32", "fp64"):
            d13 = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec,
                     kernel="block", threads_per_atom=128, timing=False, library=args.lib_v013, device="gpu")
            d20_h = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec,
                       kernel="block", threads_per_atom=128, timing=False, library=args.lib_v020, device="gpu")
            d20_t = D3("bj", "pbe", cutoff=CUTOFF, cn_cutoff=CN_CUTOFF, precision=prec,
                       kernel="block", threads_per_atom=128, timing=False, library=args.lib_v020, device="gpu")
            d20_t.set_elements(uniq_b6)

            r13_0 = d13.compute(z_b6, traj_np[0], vac_cell, False)
            r20h_0 = d20_h.compute(z_b6, traj_np[0], vac_cell, False)
            r20t_0 = d20_t.compute_torch(z_b6_gpu, traj_gpu[0], vac_cell, False)
            sync()
            og_h0 = d20_h.offsets_gen
            og_t0 = d20_t.offsets_gen
            del r13_0, r20h_0, r20t_0

            n_cycles = 6
            per_arm_traj: dict[str, list[float]] = {"v013_host": [], "v020_host": [], "v020_torch": []}
            step_meds_h: list[float] = []
            step_meds_t: list[float] = []
            last_res: dict[str, Any] = {}

            def run_traj(arm_name: str, h13=d13, h20=d20_h, t20=d20_t, tn=traj_np, tg=traj_gpu):
                sync()
                t0_all = time.perf_counter()
                step_ts: list[float] = []
                out = None
                for st_i in range(n_steps):
                    ts = time.perf_counter()
                    if arm_name == "v013_host":
                        out = h13.compute(z_b6, tn[st_i], vac_cell, False)
                    elif arm_name == "v020_host":
                        out = h20.compute(z_b6, tn[st_i], vac_cell, False)
                    else:
                        out = t20.compute_torch(z_b6_gpu, tg[st_i], vac_cell, False)
                    sync()
                    step_ts.append((time.perf_counter() - ts) * 1e3)
                return (time.perf_counter() - t0_all) * 1e3, float(median(step_ts)), out

            for cyc in range(n_cycles):
                order = ("v013_host", "v020_host", "v020_torch") if (cyc % 2 == 0) else ("v020_torch", "v020_host", "v013_host")
                for name in order:
                    tot_ms, smed, out = run_traj(name)
                    per_arm_traj[name].append(tot_ms)
                    if name == "v020_host":
                        step_meds_h.append(smed)
                    elif name == "v020_torch":
                        step_meds_t.append(smed)
                    last_res[name] = out

            og_h1 = d20_h.offsets_gen
            og_t1 = d20_t.offsets_gen
            og_13 = d13.offsets_gen if hasattr(d13._lib, "kangd3_offsets_gen") else "UNKNOWN"
            if traj_mode == "stable_0p8A" and (og_h0 != 1 or og_h1 != 1 or og_t0 != 1 or og_t1 != 1):
                raise RuntimeError(f"B6 stable_0p8A offsets_gen FAIL ({prec}): h={og_h0}->{og_h1}, t={og_t0}->{og_t1}")
            if traj_mode == "drift_6A" and (og_h1 <= og_h0 or og_t1 <= og_t0):
                raise RuntimeError(f"B6 drift_6A did not invalidate ({prec}): h={og_h0}->{og_h1}, t={og_t0}->{og_t1}")
            abs_de = abs(float(last_res["v020_host"]["energy"]) - float(last_res["v013_host"]["energy"]))
            max_df_h = float(np.abs(last_res["v020_host"]["forces"] - last_res["v013_host"]["forces"]).max())
            max_df_t = float(np.abs(last_res["v020_torch"]["forces"].cpu().numpy() - last_res["v013_host"]["forces"]).max())
            max_df = max(max_df_h, max_df_t)
            tol_f = 1e-12 if prec == "fp64" else 1e-6
            if max_df > tol_f:
                raise RuntimeError(f"B6 step99 parity FAIL ({traj_mode} {prec}): max|dF|={max_df:.3e} > {tol_f:.1e}")

            sp_h, sph_lo, sph_hi, ik = paired_interval(per_arm_traj["v013_host"], per_arm_traj["v020_host"], mode="ratio")
            sp_t, spt_lo, spt_hi, _ = paired_interval(per_arm_traj["v013_host"], per_arm_traj["v020_torch"], mode="ratio")
            b6_rows.append([
                prec, traj_mode, "block_128", len(z_b6), n_steps, n_cycles, n_cycles, ik,
                f"{median(per_arm_traj['v013_host']):.3f}",
                f"{median(per_arm_traj['v020_host']):.3f}",
                f"{median(per_arm_traj['v020_torch']):.3f}",
                f"{median(step_meds_h):.4f}", f"{median(step_meds_t):.4f}",
                f"{sp_h:.4f}", f"{sph_lo:.4f}", f"{sph_hi:.4f}",
                f"{sp_t:.4f}", f"{spt_lo:.4f}", f"{spt_hi:.4f}",
                og_13, og_h0, og_h1, og_t0, og_t1,
                f"{abs_de:.3e}", f"{max_df:.3e}",
            ])
            flush_csv(b6_tsv, b6_cols, b6_rows)
            ok_cases += 1
            print(
                f"[B6] {traj_mode} {prec}: v13={median(per_arm_traj['v013_host']):.1f} "
                f"v20h={median(per_arm_traj['v020_host']):.1f} ({sp_h:.2f}x) "
                f"v20t={median(per_arm_traj['v020_torch']):.1f} ms ({sp_t:.2f}x) "
                f"og_h={og_h0}->{og_h1} og_t={og_t0}->{og_t1} max|dF|={max_df:.2e}",
                flush=True,
            )
            del run_traj, last_res, d13, d20_h, d20_t
        del traj_gpu
    print(f"[b5b6] DONE {ok_cases}/{total_cases}", flush=True)
    return ok_cases, total_cases


def print_dry_run(suites: list[str]) -> None:
    """Print planned matrix without importing torch/CUDA or calling LAMMPS."""
    summary = {
        "torch": [
            f"{s} {t} (N={tier_atoms(s, tier_to_k(s, t))}, energy={e}, R=6)"
            for s in ALL_STRUCTS for t in TORCH_TIERS for e in (True, False)
        ],
        "kokkos": [
            f"{s} {t} (N={tier_atoms(s, tier_to_k(s, t))}, 5 arms x R={'6' if t in ('T1','T4') else '3'} x 3 blks, warm={kokkos_warmup_steps(t)})"
            for s in ALL_STRUCTS for t in KOKKOS_TIERS
        ],
        "autotuner": (
            [f"B2_fp64 {s} {t} (R=6 + interleaved 80-pt oracle)" for s in ALL_STRUCTS for t in B2_TIERS]
            + [f"B1_mixed {s} {t} (E=1, R=6)" for s in ALL_STRUCTS for t in B1_TIERS]
            + [f"B1_mixed {s} T6 (E=0, R=6)" for s in ALL_STRUCTS]
        ),
        "b5b6": [
            "B5 fp32 N=524288 (16x16x8 hea carbon, 5 dup vs 1 uniq, 3 subprocess VRAM probes + R=6)",
            "B5 fp64 N=524288 (16x16x8 hea carbon, 5 dup vs 1 uniq, 3 subprocess VRAM probes + R=6)",
            "B6 stable_0p8A fp32 N=512 (200 A vac, 100 steps, 3 arms x R=6)",
            "B6 stable_0p8A fp64 N=512 (200 A vac, 100 steps, 3 arms x R=6)",
            "B6 drift_6A fp32 N=512 (200 A vac, 100 steps, 6 A edge drift, 3 arms x R=6)",
            "B6 drift_6A fp64 N=512 (200 A vac, 100 steps, 6 A edge drift, 3 arms x R=6)",
        ],
    }
    print(f"KANG-D3 v0.2.0 RTX 4090 benchmark DRY RUN (version={VERSION}, cutoffs={CUTOFF}/{CN_CUTOFF} A)")
    for s in suites:
        items = summary[s]
        print(f"  suite '{s}': {len(items)} cases")
        for line in items:
            print(f"    - {line}")


def main() -> None:
    ap = argparse.ArgumentParser(description="KANG-D3 v0.2.0 vs v0.1.3/v0.1.2 RTX 4090 fair benchmark suite")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lib-v013", required=True)
    ap.add_argument("--lib-v020", required=True)
    ap.add_argument("--lmp-sym-v012", required=True)
    ap.add_argument("--lmp-sym-v020", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--jit-args", required=True)
    ap.add_argument("--suites", default="all", help="comma-separated: torch,kokkos,autotuner,b5b6 or all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    valid = ("torch", "kokkos", "autotuner", "b5b6")
    suites = list(valid) if args.suites.strip().lower() == "all" else [x.strip() for x in args.suites.split(",") if x.strip()]
    bad = [x for x in suites if x not in valid]
    if bad:
        raise ValueError(f"unknown suites: {bad} (valid: {valid})")

    if args.dry_run:
        print_dry_run(suites)
        return

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch

    binaries = {
        "script": Path(__file__),
        "common_py": REPO / "contrib" / "bench_v010" / "common.py",
        "kangd3_init_py": REPO / "python" / "kangd3" / "__init__.py",
        "lib_v013": Path(args.lib_v013),
        "lib_v020": Path(args.lib_v020),
        "lmp_sym_v012": Path(args.lmp_sym_v012),
        "lmp_sym_v020": Path(args.lmp_sym_v020),
        "model": Path(args.model),
    }
    for name, p in binaries.items():
        if not p.is_file():
            raise FileNotFoundError(f"missing required input {name}: {p}")

    extra = {
        "suites": suites,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "n_boot": BOOTSTRAP_N},
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_torch": torch.version.cuda,
        "symmetrix_jit_cache": os.environ.get("SYMMETRIX_JIT_CACHE", "unset"),
        "gpu_probe": query_gpu_info(),
        "script_sha256": sha256_file(Path(__file__)),
    }
    tag = "_".join(suites)
    write_manifest(out_dir / f"meta_{tag}", f"bench_v020_rtx4090_{tag}", binaries=binaries, extra=extra)

    any_fail = False
    for name, fn in (
        ("torch", run_suite_torch),
        ("kokkos", run_suite_kokkos),
        ("autotuner", run_suite_autotuner),
        ("b5b6", run_suite_b5b6),
    ):
        if name in suites:
            ok_n, tot_n = fn(args, out_dir)
            print(f"SUITE_SUMMARY {name}: {ok_n}/{tot_n} OK", flush=True)
            if ok_n < tot_n:
                any_fail = True

    if any_fail:
        print("BENCH_V020_INCOMPLETE_OR_FAILED", flush=True)
        sys.exit(1)
    print("BENCH_V020_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
