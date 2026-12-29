#!/usr/bin/env python3
"""Parity and device-path regression checks for LAMMPS pair_style d3/kang/kk.

Covers:
  1. Standalone d3/kang/kk, d3/kang/kk/device, and d3/kang/kk/host vs. host d3/kang on:
     - examples/al_alkane.data (molecular, fp64 + fp32)
     - examples/hea.data (atomic, fp64)
     - triclinic periodic box (fp64)
     - non-periodic f f f / m m m / p p f cluster boxes (fp64; init_style auto_sync=1 guard)
     - multi-run (run 2; run 2) on f f f cluster
     - three-body ATM (three_body yes, fp64)
     - per-atom energy (pe/atom) and stress (stress/atom) parity
  2. Device-path timing check (threads_per_atom 64, run 50, timing yes):
     - d3/kang/kk reports upload == 0.0
     - d3/kang/kk/host reports upload > 0.0
  3. Optional non-Kokkos LMP_D3ONLY parity check (when LMP_D3ONLY is set).
  4. Optional Symmetrix-XL + d3/kang/kk 50-step 300 K NVE + pe/atom sum check
     (when both SYMMETRIX_MODEL and JIT_ARGUMENTS are set).

Usage:
  LMP_KK=/path/to/kokkos/lmp [LMP_D3ONLY=/path/to/d3only/lmp] \
    [SYMMETRIX_MODEL=/path/to/model.json JIT_ARGUMENTS="..."] \
    python3 test/test_kokkos_lammps.py
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

DATA_ELEMS = {
    "al_alkane.data": "Al C H",
    "hea.data": "Cr Mn Fe Co Ni",
}

DATA_STYLE = {
    "al_alkane.data": "molecular",
    "hea.data": "atomic",
    "al_alkane_tri.data": "molecular",
    "cluster.data": "atomic",
}

THERMO_RE = re.compile(
    r"^\s*(\d+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)"
    r"\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$"
)
TIMING_RE = re.compile(r"upload\s+([0-9.]+)\s+\|\s+CN")


def run_lmp(exe: str, args: list[str], script: str, cwd: Path) -> str:
    in_path = cwd / "in.lmp"
    log_path = cwd / "log.lammps"
    in_path.write_text(script, encoding="utf-8")
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    cmd = [str(exe), *args, "-in", str(in_path), "-log", str(log_path), "-screen", "none"]
    proc = subprocess.run(
        cmd, check=False, cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    log_text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""
    if proc.returncode != 0:
        raise RuntimeError(
            f"LAMMPS exited {proc.returncode}\nCMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}\nLOG:\n{log_text[-2000:]}"
        )
    return log_text


def parse_thermo(log_text: str) -> dict[int, np.ndarray]:
    rows: dict[int, np.ndarray] = {}
    in_thermo = False
    for line in log_text.splitlines():
        if line.strip().startswith("Step ") and "PotEng" in line:
            in_thermo = True
            continue
        if in_thermo:
            if line.strip().startswith("Loop time"):
                in_thermo = False
                continue
            m = THERMO_RE.match(line)
            if m:
                rows[int(m.group(1))] = np.array([float(m.group(i)) for i in range(2, 10)], dtype=np.float64)
    if not rows:
        raise RuntimeError("No thermo rows parsed from log:\n" + log_text[-2000:])
    return rows


def parse_dump(path: Path) -> dict[int, tuple[list[str], np.ndarray]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    idx = 0
    frames: dict[int, tuple[list[str], np.ndarray]] = {}
    while idx < len(lines):
        if lines[idx].strip() == "ITEM: TIMESTEP":
            step = int(lines[idx + 1].strip())
            natoms = int(lines[idx + 3].strip())
            cols = lines[idx + 8].split()[2:]
            arr = np.zeros((natoms, len(cols)), dtype=np.float64)
            for k in range(natoms):
                arr[k] = [float(x) for x in lines[idx + 9 + k].split()]
            order = np.argsort(arr[:, cols.index("id")])
            frames[step] = (cols, arr[order])
            idx += 9 + natoms
        else:
            idx += 1
    return frames


def make_triclinic_data(src_path: Path, dst_path: Path, xy: float = 1.25, xz: float = -0.75, yz: float = 0.5) -> None:
    lines = src_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    inserted = False
    for line in lines:
        out.append(line)
        if not inserted and line.strip().endswith("zlo zhi"):
            out.append(f"{xy:.6f} {xz:.6f} {yz:.6f} xy xz yz")
            inserted = True
    if not inserted:
        raise RuntimeError(f"Could not find zlo zhi in {src_path}")
    dst_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def make_nonperiodic_cluster_data(dst_path: Path) -> None:
    rng = np.random.default_rng(7)
    base = (
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.4, 0.0, 0.0],
                [0.7, 1.2, 0.2],
                [2.1, 1.1, -0.3],
                [0.0, 2.4, 0.1],
                [1.5, 2.5, 0.4],
                [-1.1, 0.8, 0.5],
                [2.8, 0.2, 0.6],
                [0.4, -1.2, 0.2],
                [1.9, -1.1, -0.2],
                [-0.8, 2.2, -0.6],
                [2.9, 2.1, 0.3],
            ]
        )
        + rng.uniform(-0.08, 0.08, (12, 3))
        + 50.0
    )
    types = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    lines = [
        "cluster 12 atoms",
        "12 atoms",
        "3 atom types",
        "0.0 100.0 xlo xhi",
        "0.0 100.0 ylo yhi",
        "0.0 100.0 zlo zhi",
        "",
        "Masses",
        "",
        "1 12.011",
        "2 1.008",
        "3 15.999",
        "",
        "Atoms",
        "",
    ]
    if len(types) != len(base):
        raise AssertionError(f"cluster length mismatch: {len(types)} vs {len(base)}")
    for i in range(len(types)):
        x, y, z = base[i]
        lines.append(f"{i + 1} {types[i]} {x:.8f} {y:.8f} {z:.8f}")
    dst_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def standalone_script(
    data_path: Path,
    elems: str,
    pair_style: str,
    boundary: str = "p p p",
    extra_pair: str = "",
    dump_file: str = "dump.dat",
    nsteps: int = 0,
    with_ev_atom: bool = True,
    timing: bool = False,
    tpa: int = 16,
    atom_style: str = "atomic",
) -> str:
    ev_computes = ""
    dump_cols = "id fx fy fz"
    if with_ev_atom:
        ev_computes = "compute pea all pe/atom\ncompute sa all stress/atom NULL"
        dump_cols = "id fx fy fz c_pea c_sa[1] c_sa[2] c_sa[3] c_sa[4] c_sa[5] c_sa[6]"
    tstr = f" threads_per_atom {tpa} timing yes" if timing else ""
    rs = "run_style verlet/kk\n" if atom_style.endswith("/kk") else ""
    vel = "velocity all create 300.0 42 dist gaussian\nfix 1 all nve" if nsteps > 0 else ""
    return (
        f"units metal\n"
        f"atom_style {atom_style}\n"
        f"boundary {boundary}\n"
        f"read_data {data_path}\n"
        f"{rs}pair_style {pair_style}{extra_pair}{tstr}\n"
        f"pair_coeff * * {elems}\n"
        f"{ev_computes}\n"
        f"thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz\n"
        f"thermo 1\n"
        f"thermo_modify format float %.15g\n"
        f"dump d1 all custom {max(1, nsteps)} {dump_file} {dump_cols}\n"
        f"dump_modify d1 format float %.15g sort id\n"
        f"{vel}\n"
        f"run {nsteps}\n"
    )


def hybrid_script(
    data_path: Path,
    elems: str,
    model_path: str,
    jit_args: str,
    kk_mode: str,
    dump_file: str = "dump.dat",
    nsteps: int = 50,
    with_pea: bool = False,
    atom_style: str = "molecular",
) -> str:
    sym_opts = (
        f"symmetrix/mace/float32/kk no_domain_decomposition streamed_edges direct profile capacity {jit_args}".strip()
    )
    if kk_mode == "kk_zero_copy":
        pstyle = f"hybrid/overlay {sym_opts} d3/kang/kk bj pbe precision fp32 threads_per_atom 16 timing yes"
        fix_cmd = "fix 1 all nve"
        eff_style = atom_style
        rs = ""
        d3_name = "d3/kang/kk"
    elif kk_mode == "host_d3":
        pstyle = f"hybrid/overlay/kk {sym_opts} d3/kang bj pbe precision fp32 threads_per_atom 16 timing yes"
        fix_cmd = "fix 1 all nve/kk"
        eff_style = f"{atom_style}/kk"
        rs = "run_style verlet/kk\n"
        d3_name = "d3/kang"
    else:
        raise ValueError(kk_mode)
    ev_c = "compute pea all pe/atom" if with_pea else ""
    dump_cols = "id fx fy fz c_pea" if with_pea else "id fx fy fz"
    return (
        f"units metal\n"
        f"atom_style {eff_style}\n"
        f"atom_modify map yes\n"
        f"boundary p p p\n"
        f"newton on\n"
        f"read_data {data_path}\n"
        f"{rs}pair_style {pstyle}\n"
        f"pair_coeff * * symmetrix/mace/float32/kk {model_path} {elems}\n"
        f"pair_coeff * * {d3_name} {elems}\n"
        f"{ev_c}\n"
        f"velocity all create 300.0 42 dist gaussian\n"
        f"{fix_cmd}\n"
        f"thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz\n"
        f"thermo 10\n"
        f"thermo_modify format float %.15g\n"
        f"dump d1 all custom {max(1, nsteps)} {dump_file} {dump_cols}\n"
        f"dump_modify d1 format float %.15g sort id\n"
        f"run {nsteps}\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Regression checks for LAMMPS pair_style d3/kang/kk")
    ap.add_argument("--lmp-kk", default=os.environ.get("LMP_KK", os.environ.get("LMP", "lmp")))
    ap.add_argument("--lmp-d3only", default=os.environ.get("LMP_D3ONLY", ""))
    ap.add_argument("--symmetrix-model", default=os.environ.get("SYMMETRIX_MODEL", ""))
    ap.add_argument("--jit-arguments", default=os.environ.get("JIT_ARGUMENTS", ""))
    args = ap.parse_args()

    fails: list[tuple[str, object, object]] = []

    def check(name: str, val: float, tol: float) -> None:
        ok = bool(np.isfinite(val) and val <= tol)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {val:.3e} (tol {tol:.1e})")
        if not ok:
            fails.append((name, val, tol))

    def check_true(name: str, cond: bool, detail: str = "") -> None:
        msg = f" ({detail})" if detail else ""
        print(f"[{'PASS' if cond else 'FAIL'}] {name}{msg}")
        if not cond:
            fails.append((name, detail, True))

    def compare_runs(
        label: str,
        log_a: str,
        dump_a: Path,
        log_b: str,
        dump_b: Path,
        tol_e: float,
        tol_f: float,
        tol_p: float,
        with_ev_atom: bool = True,
        step: int = 0,
    ) -> None:
        ta = parse_thermo(log_a)[step]
        tb = parse_thermo(log_b)[step]
        check(f"{label} |dE|", float(abs(ta[1] - tb[1])), tol_e)
        p_scale = max(float(np.abs(ta[2:]).max()), 1.0)
        check(f"{label} rel |dP|", float(np.abs(ta[2:] - tb[2:]).max()) / p_scale, tol_p)
        cols_a, arr_a = parse_dump(dump_a)[step]
        cols_b, arr_b = parse_dump(dump_b)[step]
        if cols_a != cols_b:
            raise AssertionError(f"dump columns mismatch: {cols_a} vs {cols_b}")
        f_scale = max(float(np.abs(arr_a[:, 1:4]).max()), 1e-12)
        check(f"{label} rel |dF|", float(np.abs(arr_a[:, 1:4] - arr_b[:, 1:4]).max()) / f_scale, tol_f)
        if with_ev_atom:
            check(f"{label} max |deatom|", float(np.abs(arr_a[:, 4] - arr_b[:, 4]).max()), tol_e)
            s_scale = max(float(np.abs(arr_a[:, 5:11]).max()), 1.0)
            check(f"{label} rel |dvatom|", float(np.abs(arr_a[:, 5:11] - arr_b[:, 5:11]).max()) / s_scale, tol_p)

    al_data = REPO / "examples" / "al_alkane.data"
    hea_data = REPO / "examples" / "hea.data"
    kk_pk = ["-k", "on", "g", "1", "-pk", "kokkos", "newton", "on", "neigh", "half", "gpu/aware", "off"]
    kk_sf = ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half", "gpu/aware", "off"]

    with tempfile.TemporaryDirectory(prefix="test_kokkos_lammps_") as td:
        root = Path(td)
        tri_data = root / "al_alkane_tri.data"
        clus_data = root / "cluster.data"
        make_triclinic_data(al_data, tri_data)
        make_nonperiodic_cluster_data(clus_data)

        log_a64 = ""
        d_a64 = root / "a_d3only_fp64"
        if args.lmp_d3only:
            print("\n=== Non-Kokkos LMP_D3ONLY smoke ===")
            d_a64.mkdir()
            log_a64 = run_lmp(
                args.lmp_d3only,
                [],
                standalone_script(
                    al_data, DATA_ELEMS["al_alkane.data"], "d3/kang bj pbe precision fp64", atom_style="molecular"
                ),
                d_a64,
            )
            check_true("non-Kokkos d3only fp64 ran", 0 in parse_thermo(log_a64))
        else:
            print("SKIP: non-Kokkos LMP_D3ONLY check (set LMP_D3ONLY to enable)")

        print("\n=== Standalone Kokkos parity ===")
        cases = [
            (
                "al_alkane_fp64",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "bj pbe precision fp64",
                "p p p",
                "",
                1e-11,
                1e-11,
                1e-10,
            ),
            (
                "al_alkane_fp32",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "bj pbe precision fp32",
                "p p p",
                "",
                1e-5,
                1e-6,
                1e-5,
            ),
            ("hea_fp64", hea_data, DATA_ELEMS["hea.data"], "bj pbe precision fp64", "p p p", "", 1e-11, 1e-11, 1e-10),
            (
                "triclinic_fp64",
                tri_data,
                DATA_ELEMS["al_alkane.data"],
                "bj pbe precision fp64",
                "p p p",
                "",
                1e-11,
                1e-11,
                1e-10,
            ),
            ("cluster_fff_fp64", clus_data, "C H O", "bj pbe precision fp64", "f f f", "", 1e-11, 1e-11, 1e-10),
            ("cluster_mmm_fp64", clus_data, "C H O", "bj pbe precision fp64", "m m m", "", 1e-11, 1e-11, 1e-10),
            ("cluster_ppf_fp64", clus_data, "C H O", "bj pbe precision fp64", "p p f", "", 1e-11, 1e-11, 1e-10),
            (
                "atm_fp64",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "bj pbe precision fp64",
                "p p p",
                " three_body yes",
                1e-11,
                1e-11,
                1e-10,
            ),
            (
                "al_bj_r2scan_fp64",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "bj r2scan precision fp64",
                "p p p",
                "",
                1e-11,
                1e-11,
                1e-10,
            ),
            (
                "al_orig_pbe_fp64",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "original pbe precision fp64",
                "p p p",
                "",
                1e-11,
                1e-11,
                1e-10,
            ),
            (
                "al_dampzero_pbe_fp32",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "damp_zero pbe precision fp32",
                "p p p",
                "",
                1e-5,
                1e-6,
                1e-5,
            ),
            (
                "al_zerom_pbe_fp64",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "zerom pbe precision fp64",
                "p p p",
                "",
                1e-11,
                1e-11,
                1e-10,
            ),
            (
                "al_dampzerom_b2plyp_fp64",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "damp_zerom b2-plyp precision fp64",
                "p p p",
                "",
                1e-11,
                1e-11,
                1e-10,
            ),
            (
                "al_bjm_b3lyp_fp64",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "bjm b3-lyp precision fp64",
                "p p p",
                "",
                1e-11,
                1e-11,
                1e-10,
            ),
            (
                "al_dampbjm_pbe_fp32",
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "damp_bjm pbe precision fp32",
                "p p p",
                "",
                1e-5,
                1e-6,
                1e-5,
            ),
        ]
        for name, dpath, elems, opts, bnd, extra, tol_e, tol_f, tol_p in cases:
            astyle = DATA_STYLE[dpath.name]
            d_ref = root / f"b_{name}_ref"
            d_kk = root / f"b_{name}_kk"
            d_ref.mkdir()
            d_kk.mkdir()
            log_ref = run_lmp(
                args.lmp_kk,
                [],
                standalone_script(dpath, elems, f"d3/kang {opts}", bnd, extra, atom_style=astyle),
                d_ref,
            )
            log_kk = run_lmp(
                args.lmp_kk,
                kk_sf,
                standalone_script(dpath, elems, f"d3/kang {opts}", bnd, extra, timing=True, atom_style=astyle),
                d_kk,
            )
            compare_runs(
                f"{name} kk vs ref", log_ref, d_ref / "dump.dat", log_kk, d_kk / "dump.dat", tol_e, tol_f, tol_p
            )
            m = TIMING_RE.search(log_kk)
            check_true(f"{name} kk prints upload timing", m is not None, m.group(0) if m else "missing")
            if m:
                check(f"{name} kk upload == 0.0", float(m.group(1)), 0.0)
            if name == "al_dampzero_pbe_fp32":
                d_can = root / "b_al_orig_pbe_fp32_canon"
                d_can.mkdir()
                log_can = run_lmp(
                    args.lmp_kk,
                    [],
                    standalone_script(
                        dpath, elems, "d3/kang original pbe precision fp32", bnd, extra, atom_style=astyle
                    ),
                    d_can,
                )
                compare_runs(
                    "damp_zero alias vs original pbe",
                    log_can,
                    d_can / "dump.dat",
                    log_ref,
                    d_ref / "dump.dat",
                    0.0,
                    0.0,
                    0.0,
                )
            elif name == "al_dampzerom_b2plyp_fp64":
                d_can = root / "b_al_zerom_b2plyp_canon"
                d_can.mkdir()
                log_can = run_lmp(
                    args.lmp_kk,
                    [],
                    standalone_script(
                        dpath, elems, "d3/kang zerom b2-plyp precision fp64", bnd, extra, atom_style=astyle
                    ),
                    d_can,
                )
                compare_runs(
                    "damp_zerom alias vs zerom b2-plyp",
                    log_can,
                    d_can / "dump.dat",
                    log_ref,
                    d_ref / "dump.dat",
                    0.0,
                    0.0,
                    0.0,
                )
            elif name == "al_dampbjm_pbe_fp32":
                d_can = root / "b_al_bjm_pbe_canon"
                d_can.mkdir()
                log_can = run_lmp(
                    args.lmp_kk,
                    [],
                    standalone_script(dpath, elems, "d3/kang bjm pbe precision fp32", bnd, extra, atom_style=astyle),
                    d_can,
                )
                compare_runs(
                    "damp_bjm alias vs bjm pbe",
                    log_can,
                    d_can / "dump.dat",
                    log_ref,
                    d_ref / "dump.dat",
                    0.0,
                    0.0,
                    0.0,
                )
            if name == "al_alkane_fp64":
                if args.lmp_d3only:
                    compare_runs(
                        "d3only vs ref fp64",
                        log_a64,
                        d_a64 / "dump.dat",
                        log_ref,
                        d_ref / "dump.dat",
                        1e-12,
                        1e-12,
                        1e-11,
                    )
                d_kh = root / "b_al_kkhost"
                d_kd = root / "b_al_kkdev"
                d_kh.mkdir()
                d_kd.mkdir()
                log_kh = run_lmp(
                    args.lmp_kk,
                    kk_pk,
                    standalone_script(dpath, elems, f"d3/kang/kk/host {opts}", bnd, extra, atom_style=f"{astyle}/kk"),
                    d_kh,
                )
                compare_runs(
                    "al_alkane_fp64 kk/host vs ref",
                    log_ref,
                    d_ref / "dump.dat",
                    log_kh,
                    d_kh / "dump.dat",
                    1e-12,
                    1e-12,
                    1e-11,
                )
                log_kd = run_lmp(
                    args.lmp_kk,
                    kk_pk,
                    standalone_script(
                        dpath, elems, f"d3/kang/kk/device {opts}", bnd, extra, timing=True, atom_style=f"{astyle}/kk"
                    ),
                    d_kd,
                )
                compare_runs(
                    "al_alkane_fp64 kk/device vs ref",
                    log_ref,
                    d_ref / "dump.dat",
                    log_kd,
                    d_kd / "dump.dat",
                    1e-11,
                    1e-11,
                    1e-10,
                )
                md = TIMING_RE.search(log_kd)
                check_true(
                    "al_alkane_fp64 kk/device upload == 0.0",
                    md is not None and float(md.group(1)) == 0.0,
                    md.group(0) if md else "missing",
                )

        print("\n=== Invalid damping/functional & device cpu fail-closed ===")
        for label_bad, style_bad, extra_args, astyle_bad, expect_msg in (
            (
                "zerom r2scan",
                "d3/kang zerom r2scan precision fp64",
                kk_sf,
                "molecular",
                "functional r2scan unknown for zerom",
            ),
            (
                "bad_damp pbe",
                "d3/kang bad_damp pbe precision fp64",
                kk_sf,
                "molecular",
                "unknown damping bad_damp",
            ),
            (
                "kk device cpu",
                "d3/kang/kk bj pbe precision fp64 device cpu",
                kk_pk,
                "molecular/kk",
                "device cpu is not supported",
            ),
        ):
            d_bad = root / f"bad_{label_bad.replace(' ', '_')}"
            d_bad.mkdir()
            try:
                run_lmp(
                    args.lmp_kk,
                    extra_args,
                    standalone_script(
                        al_data,
                        DATA_ELEMS["al_alkane.data"],
                        style_bad,
                        atom_style=astyle_bad,
                    ),
                    d_bad,
                )
                rejected_lmp = False
                detail_lmp = "unexpectedly succeeded"
            except RuntimeError as ex:
                rejected_lmp = expect_msg in str(ex)
                detail_lmp = str(ex).splitlines()[-1][:120]
            check_true(f"rejects {label_bad}", rejected_lmp, detail_lmp)

        print("\n=== d3/kang device cpu vs device gpu & re-issue reset ===")
        prev_omp = os.environ.get("OMP_NUM_THREADS")
        try:
            for prec_d, tol_e, tol_f, tol_p, nthr in (
                ("fp64", 1e-11, 1e-11, 1e-10, "4"),
                ("fp32", 1e-5, 1e-5, 1e-5, "1"),
            ):
                os.environ["OMP_NUM_THREADS"] = nthr
                d_dg = root / f"b_dev_gpu_{prec_d}"
                d_dc = root / f"b_dev_cpu_{prec_d}"
                d_dg.mkdir()
                d_dc.mkdir()
                log_dg = run_lmp(
                    args.lmp_kk,
                    [],
                    standalone_script(
                        al_data,
                        DATA_ELEMS["al_alkane.data"],
                        f"d3/kang bj pbe precision {prec_d} device gpu threads_per_atom 1 timing yes",
                        atom_style="molecular",
                    ),
                    d_dg,
                )
                log_dc = run_lmp(
                    args.lmp_kk,
                    [],
                    standalone_script(
                        al_data,
                        DATA_ELEMS["al_alkane.data"],
                        f"d3/kang bj pbe precision {prec_d} device cpu threads_per_atom 1 timing yes",
                        atom_style="molecular",
                    ),
                    d_dc,
                )
                compare_runs(
                    f"device cpu (OMP={nthr}) vs gpu {prec_d}",
                    log_dg,
                    d_dg / "dump.dat",
                    log_dc,
                    d_dc / "dump.dat",
                    tol_e,
                    tol_f,
                    tol_p,
                )
                check_true(f"device cpu {prec_d} logs device cpu", "pair d3/kang: device cpu" in log_dc, "missing log")
                check_true(
                    f"device cpu {prec_d} omits GPU memory log",
                    "GPU memory in use" not in log_dc,
                    "unexpected GPU memory line",
                )
            d_rst = root / "b_dev_reissue_reset"
            d_rst.mkdir()
            rst_script = (
                f"units metal\natom_style molecular\nboundary p p p\nread_data {al_data}\n"
                f"pair_style d3/kang bj pbe precision fp64 device cpu\n"
                f"pair_coeff * * {DATA_ELEMS['al_alkane.data']}\nrun 0\n"
                f"pair_style d3/kang bj pbe precision fp64\n"
                f"pair_coeff * * {DATA_ELEMS['al_alkane.data']}\nrun 0\n"
            )
            log_rst = run_lmp(args.lmp_kk, [], rst_script, d_rst)
            check_true(
                "pair_style reissue resets device cpu -> gpu",
                ("pair d3/kang: device cpu" in log_rst) and ("pair d3/kang: device gpu" in log_rst),
                "missing device cpu/gpu transition log",
            )
        finally:
            if prev_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = prev_omp

        print("\n=== Non-periodic multi-run (run 2; run 2) ===")
        d_mr_ref = root / "b_cluster_multirun_ref"
        d_mr = root / "b_cluster_multirun"
        d_mr_ref.mkdir()
        d_mr.mkdir()
        mr_script = (
            f"units metal\natom_style atomic\nboundary f f f\nread_data {clus_data}\n"
            f"pair_style d3/kang bj pbe precision fp64 threads_per_atom 16 timing yes\n"
            f"pair_coeff * * C H O\nvelocity all create 300.0 42 dist gaussian\nfix 1 all nve\n"
            f"thermo_style custom step temp pe pxx pyy pzz pxy pxz pyz\nthermo 1\n"
            f"thermo_modify format float %.15g\nrun 2\nrun 2\n"
        )
        log_mr_ref = run_lmp(args.lmp_kk, [], mr_script, d_mr_ref)
        log_mr = run_lmp(args.lmp_kk, kk_sf, mr_script, d_mr)
        tmr_ref = parse_thermo(log_mr_ref)
        tmr = parse_thermo(log_mr)
        check_true("cluster f f f multi-run completed", 0 in tmr and 4 in tmr and bool(np.isfinite(tmr[4][1])))
        if 4 in tmr_ref and 4 in tmr:
            check("cluster f f f multi-run step-4 |dE|", float(abs(tmr_ref[4][1] - tmr[4][1])), 1e-11)
        mmr = TIMING_RE.search(log_mr)
        check_true(
            "cluster f f f multi-run kk upload == 0.0",
            mmr is not None and float(mmr.group(1)) == 0.0,
            mmr.group(0) if mmr else "missing",
        )

        print("\n=== Device-path timing check (fixed tpa=64, run 50) ===")
        d_aud_k = root / "audit_kk"
        d_aud_h = root / "audit_host"
        d_aud_k.mkdir()
        d_aud_h.mkdir()
        log_ak = run_lmp(
            args.lmp_kk,
            kk_sf,
            standalone_script(
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "d3/kang bj pbe precision fp32",
                nsteps=50,
                with_ev_atom=False,
                timing=True,
                tpa=64,
                atom_style="molecular",
            ),
            d_aud_k,
        )
        log_ah = run_lmp(
            args.lmp_kk,
            kk_pk,
            standalone_script(
                al_data,
                DATA_ELEMS["al_alkane.data"],
                "d3/kang/kk/host bj pbe precision fp32",
                nsteps=50,
                with_ev_atom=False,
                timing=True,
                tpa=64,
                atom_style="molecular/kk",
            ),
            d_aud_h,
        )
        mk = TIMING_RE.search(log_ak)
        mh = TIMING_RE.search(log_ah)
        check_true(
            "audit d3/kang/kk upload == 0.0",
            mk is not None and float(mk.group(1)) == 0.0,
            mk.group(0) if mk else "missing",
        )
        check_true(
            "audit d3/kang/kk/host upload > 0.0",
            mh is not None and float(mh.group(1)) > 0.0,
            mh.group(0) if mh else "missing",
        )

        if bool(args.symmetrix_model) != bool(args.jit_arguments):
            ap.error("SYMMETRIX_MODEL and JIT_ARGUMENTS must both be set or both omitted")
        if args.symmetrix_model and args.jit_arguments:
            print("\n=== Symmetrix-XL + d3/kang/kk 50-step 300 K NVE ===")
            d_hh = root / "c_hyb_host"
            d_hk = root / "c_hyb_kk"
            d_pea = root / "c_hyb_pea"
            d_hh.mkdir()
            d_hk.mkdir()
            d_pea.mkdir()
            log_hh = run_lmp(
                args.lmp_kk,
                kk_pk,
                hybrid_script(
                    al_data,
                    DATA_ELEMS["al_alkane.data"],
                    args.symmetrix_model,
                    args.jit_arguments,
                    "host_d3",
                    nsteps=50,
                ),
                d_hh,
            )
            log_hk = run_lmp(
                args.lmp_kk,
                kk_sf,
                hybrid_script(
                    al_data,
                    DATA_ELEMS["al_alkane.data"],
                    args.symmetrix_model,
                    args.jit_arguments,
                    "kk_zero_copy",
                    nsteps=50,
                ),
                d_hk,
            )
            mhk = TIMING_RE.search(log_hk)
            mhh = TIMING_RE.search(log_hh)
            check_true(
                "hybrid d3/kang/kk upload == 0.0",
                mhk is not None and float(mhk.group(1)) == 0.0,
                mhk.group(0) if mhk else "missing",
            )
            check_true(
                "hybrid host d3/kang upload > 0.0",
                mhh is not None and float(mhh.group(1)) > 0.0,
                mhh.group(0) if mhh else "missing",
            )
            thh = parse_thermo(log_hh)
            thk = parse_thermo(log_hk)
            check("hybrid step-0 |dE|", float(abs(thh[0][1] - thk[0][1])), 1e-4)
            ps0 = max(float(np.abs(thh[0][2:]).max()), 1.0)
            check("hybrid step-0 rel |dP|", float(np.abs(thh[0][2:] - thk[0][2:]).max()) / ps0, 1e-4)
            _, fhh = parse_dump(d_hh / "dump.dat")[0]
            _, fhk = parse_dump(d_hk / "dump.dat")[0]
            fs0 = max(float(np.abs(fhh[:, 1:4]).max()), 1e-12)
            check("hybrid step-0 rel |dF|", float(np.abs(fhh[:, 1:4] - fhk[:, 1:4]).max()) / fs0, 1e-5)
            check("hybrid step-50 |dE|", float(abs(thh[50][1] - thk[50][1])), 1e-2)
            check("hybrid step-50 |dT|", float(abs(thh[50][0] - thk[50][0])), 0.5)
            log_pea = run_lmp(
                args.lmp_kk,
                kk_sf,
                hybrid_script(
                    al_data,
                    DATA_ELEMS["al_alkane.data"],
                    args.symmetrix_model,
                    args.jit_arguments,
                    "kk_zero_copy",
                    nsteps=0,
                    with_pea=True,
                ),
                d_pea,
            )
            tpea = float(parse_thermo(log_pea)[0][1])
            _, arr_pea = parse_dump(d_pea / "dump.dat")[0]
            check("hybrid kk pe/atom sum vs PotEng", float(abs(float(arr_pea[:, 4].sum()) - tpea)), 1e-3)
        else:
            print("SKIP: Symmetrix-XL hybrid check (set SYMMETRIX_MODEL and JIT_ARGUMENTS to enable)")

    if fails:
        print(f"\nLAMMPS Kokkos test: FAIL ({len(fails)} check(s))")
        for item in fails:
            print("  FAIL:", item)
        sys.exit(1)
    print("\nLAMMPS Kokkos test: PASS")


if __name__ == "__main__":
    main()
