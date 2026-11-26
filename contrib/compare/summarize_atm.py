#!/usr/bin/env python3
"""Aggregate final ATM benchmark raw outputs into TSV tables and Korean README.

Reads from results/atm_20261126/raw/ by default and writes:
  - lammps_atm.tsv
  - python_atm.tsv
  - rcut3.tsv
  - failures.tsv
  - README.md

Usage:
  python3 contrib/compare/summarize_atm.py [ATM_DIR]
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from statistics import median


REPO = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO / "results" / "atm_20261126"

BASE_ATOMS = {"slab_pe": 440, "water85": 255, "hea": 256}
LMP_JOB_DIRS = {
    "slab_pe": "lmp-slab_pe-9909",
    "water85": "lmp-water85-9910",
    "hea": "lmp-hea-9908",
}
STRUCT_ORDER = ("slab_pe", "water85", "hea")
LMP_VAR_ORDER = ("kang-fp32-atm", "kang-fp64-atm")
PY_IMPL_ORDER = ("kangd3", "kangd3_fp64", "lasp_d3", "lasp_d3_fp64", "torch_dftd", "simple_dftd3")
RCUT3_VALUES = ("8", "12", "16", "21.1670904")


def cell_to_k(cell: str) -> int:
    m = re.match(r"^[nwh](\d+)$", cell.strip())
    if not m:
        raise ValueError(f"Unexpected cell tag: {cell}")
    return int(m.group(1))


def parse_idle_mib(gpu_csv: Path) -> int:
    if not gpu_csv.exists():
        return 1
    for ln in gpu_csv.read_text(encoding="utf-8", errors="replace").splitlines():
        if "MiB" in ln and "," in ln:
            tok = ln.split(",")[-1].strip().split()[0]
            try:
                return int(tok)
            except ValueError:
                pass
    return 1


def _parse_lmp_case(case: str) -> tuple[int, str, str | None]:
    parts = case.split(".")
    if parts[0].startswith("k") and parts[0][1:].isdigit():
        k_val = int(parts[0][1:])
        var = parts[1]
        rep = parts[2] if len(parts) > 2 else None
    elif len(parts) >= 3 and parts[1].startswith("k") and parts[1][1:].isdigit():
        k_val = int(parts[1][1:])
        var = parts[2]
        rep = parts[3] if len(parts) > 3 else None
    else:
        raise ValueError(f"Unexpected LAMMPS case name: {case}")
    return k_val, var, rep


def collect_lammps(raw_dir: Path, failures: list[tuple[str, ...]]) -> list[dict]:
    rows = []
    for struct in STRUCT_ORDER:
        d = raw_dir / LMP_JOB_DIRS[struct]
        if not d.exists():
            continue
        idle = parse_idle_mib(d / "gpu.csv")
        status_map = {}
        with (d / "status.tsv").open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                case = r["case"]
                status_map[case] = r
                if r["exit"] != "0":
                    k_val, var, rep = _parse_lmp_case(case)
                    detail = r["elapsed_s"] if r["exit"] == "124" else ("skipped" if r["exit"] == "SKIP" else f"exit {r['exit']} ({r['elapsed_s']}s)")
                    short_case = f"k{k_val}.{var}" + (f".{rep}" if rep else "")
                    failures.append(("lammps", struct, short_case, r["exit"], r["peak_mib"], detail))

        parsed_map = {}
        with (d / "parsed_logs.tsv").open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                parsed_map[r["file"]] = r

        grouped: dict[tuple[str, str, int, int], list[tuple[float, float, int]]] = {}
        for case, srow in status_map.items():
            if srow["exit"] != "0":
                continue
            k_val, var, _rep = _parse_lmp_case(case)
            prow = parsed_map.get(f"{case}.log")
            if not prow or not prow["loops"]:
                continue
            loops = [float(x) for x in prow["loops"].split(",") if x]
            if len(loops) < 2:
                continue
            # lmp_atm_final.sbatch uses warm=60 and nsteps=20
            warm_ms = (loops[0] / 60.0) * 1000.0
            steady_ms = (loops[-1] / 20.0) * 1000.0
            atoms = int(prow["atoms"])
            peak_mib = max(0, int(srow["peak_mib"]) - idle)
            grouped.setdefault((struct, var, k_val, atoms), []).append((steady_ms, warm_ms, peak_mib))

        for (st, var, k_val, atoms), vals in sorted(
            grouped.items(),
            key=lambda x: (LMP_VAR_ORDER.index(x[0][1]), x[0][2]),
        ):
            steadies = [v[0] for v in vals]
            warms = [v[1] for v in vals]
            peaks = [v[2] for v in vals]
            rows.append({
                "struct": st,
                "variant": var,
                "k": k_val,
                "atoms": atoms,
                "n_rep": len(vals),
                "steady_ms_med": median(steadies),
                "steady_min": min(steadies),
                "steady_max": max(steadies),
                "warm_ms_med": median(warms),
                "peak_mib": max(peaks),
            })
    return rows


def parse_summary_txt(path: Path, struct: str) -> list[dict]:
    if not path.exists():
        return []
    out = []
    in_table = False
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            if in_table:
                break
            continue
        if s.startswith("cell "):
            in_table = True
            continue
        if not in_table:
            continue
        parts = s.split(None, 10)
        if len(parts) < 11:
            continue
        cell, atoms, impl, ms, first_ms, setup_s, warm, mib, de, df, status = parts
        out.append({
            "struct": struct,
            "cell": cell,
            "atoms": atoms,
            "impl": impl,
            "ms": ms,
            "first_ms": first_ms,
            "setup_s": setup_s,
            "warm": warm,
            "gpu_mib": mib,
            "dE_atom": de,
            "dF_max": df,
            "status": status,
        })
    return out


def parse_progress_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    cell_struct = {"n": "slab_pe", "w": "water85", "h": "hea"}
    out = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or not re.match(r"^[nwh]\d+\s+", s):
            continue
        parts = s.split(None, 10)
        if len(parts) < 11:
            continue
        cell, atoms, impl, ms, first_ms, setup_s, warm, mib, de, df, status = parts
        out.append({
            "struct": cell_struct[cell[0]],
            "cell": cell,
            "atoms": atoms,
            "impl": impl,
            "ms": ms,
            "first_ms": first_ms,
            "setup_s": setup_s,
            "warm": warm,
            "gpu_mib": mib,
            "dE_atom": de,
            "dF_max": df,
            "status": status,
        })
    return out


def collect_python(raw_dir: Path, failures: list[tuple[str, ...]]) -> list[dict]:
    merged: list[dict] = []
    # Keep per-struct ordering: py-9911 (kangd3, kangd3_fp64), py-atm-9882 (lasp_d3, lasp_d3_fp64, simple_dftd3), py-atm-smoke-9880 (torch_dftd)
    smoke_rows = parse_progress_lines(raw_dir / "py-atm-smoke-9880" / "progress_smoke.txt")
    for struct in STRUCT_ORDER:
        p9911 = parse_summary_txt(raw_dir / "py-9911" / f"summary_{struct}.txt", struct)
        p9882 = parse_summary_txt(raw_dir / "py-atm-9882" / f"summary_{struct}.txt", struct)
        by_key: dict[tuple[str, str], dict] = {}
        for r in p9882:
            if r["impl"] in ("lasp_d3", "lasp_d3_fp64", "simple_dftd3"):
                by_key[(r["cell"], r["impl"])] = r
        for r in p9911:
            if r["impl"] in ("kangd3", "kangd3_fp64"):
                by_key[(r["cell"], r["impl"])] = r
        for r in smoke_rows:
            if r["struct"] == struct and r["impl"] == "torch_dftd":
                by_key[(r["cell"], r["impl"])] = r

        cells = sorted({c for c, _ in by_key}, key=cell_to_k)
        for cell in cells:
            for impl in PY_IMPL_ORDER:
                if (cell, impl) in by_key:
                    row = by_key[(cell, impl)]
                    merged.append(row)
                    if row["status"] != "ok" and "skipped" not in row["status"]:
                        failures.append(("python", struct, f"{row['cell']}.{row['impl']}", "FAIL", row["gpu_mib"], row["status"]))
    return merged


def collect_rcut3(raw_dir: Path) -> list[dict]:
    cell_struct = {"n": "slab_pe", "w": "water85", "h": "hea"}
    rows = []
    for rcut in RCUT3_VALUES:
        p = raw_dir / "py-9911" / f"summary_rcut3_{rcut}.txt"
        if not p.exists():
            continue
        in_table = False
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                if in_table:
                    break
                continue
            if s.startswith("cell "):
                in_table = True
                continue
            if not in_table:
                continue
            parts = s.split(None, 10)
            if len(parts) < 11:
                continue
            cell, atoms, impl, ms, _first, _setup, _warm, _mib, de, df, status = parts
            rows.append({
                "struct": cell_struct[cell[0]],
                "cell": cell,
                "atoms": atoms,
                "rcut3": rcut,
                "impl": impl,
                "ms": ms,
                "dE_atom": de,
                "dF_max": df,
                "status": status,
            })
    return rows


def write_tsv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def write_readme(out_dir: Path, lmp_rows: list[dict], py_rows: list[dict], rcut3_rows: list[dict], failures: list[tuple[str, ...]]) -> None:
    lines = [
        "# KANG-D3 ATM 최종 벤치마크 요약 (2026-11-26)",
        "",
        "- **환경**: NVIDIA GeForce RTX 4090 (24 GB, driver 580.105.08), CUDA 12.8",
        "- **조건**: PBE-D3(BJ), dispersion cutoff = 50.2021628 A, CN cutoff = 21.1670904 A, ATM on (s9 = 1, rcut3 = 21.1670904 A)",
        "- **LAMMPS ATM 잡**: `9909` (`slab_pe`), `9910` (`water85`), `9908` (`hea`) — `d3only-atm2-sm89` (`develop` @ `4f19db3`)",
        "- **Python ATM 잡**: KANG-D3(`kangd3`, `kangd3_fp64`)는 `9911`, LASP-D3/simple-dftd3는 `9882`, `torch_dftd` OOM 기록은 `9880`",
        "",
        "## LAMMPS ATM 최대 완료 규모 (RTX 4090)",
        "",
        "| 구조 | 변형 | 최대 k | 원자 수 | steady ms/step | peak - idle MiB |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for st in STRUCT_ORDER:
        for var in LMP_VAR_ORDER:
            sub = [r for r in lmp_rows if r["struct"] == st and r["variant"] == var]
            if not sub:
                continue
            best = max(sub, key=lambda r: r["atoms"])
            lines.append(f"| {st} | {var} | {best['k']} | {best['atoms']:,} | {best['steady_ms_med']:.2f} | {best['peak_mib']} |")

    lines.extend([
        "",
        "## Python ATM 비교 요약",
        "",
        "| 구조 | 구현 | 최대 완료 셀 (원자 수) | ms/call (k=1) | 최대 dF (eV/A) |",
        "|---|---|---|---:|---:|",
    ])
    for st in STRUCT_ORDER:
        for impl in PY_IMPL_ORDER:
            sub = [r for r in py_rows if r["struct"] == st and r["impl"] == impl and r["status"] == "ok"]
            if not sub:
                continue
            best = max(sub, key=lambda r: int(r["atoms"]))
            k1 = next((r for r in sub if cell_to_k(r["cell"]) == 1), None)
            dfs = [float(r["dF_max"]) for r in sub if r["dF_max"] != "-"]
            df_txt = f"{max(dfs):.2e}" if dfs else "-"
            k1_ms = f"{float(k1['ms']):.2f}" if k1 else "-"
            lines.append(f"| {st} | {impl} | {best['cell']} ({int(best['atoms']):,}) | {k1_ms} | {df_txt} |")

    lines.extend([
        "",
        f"- 생성된 행 수: `lammps_atm.tsv`={len(lmp_rows)}, `python_atm.tsv`={len(py_rows)}, `rcut3.tsv`={len(rcut3_rows)}, `failures.tsv`={len(failures)}",
        "",
    ])
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DIR
    raw_dir = out_dir / "raw"
    failures: list[tuple[str, ...]] = []

    lmp_rows = collect_lammps(raw_dir, failures)
    py_rows = collect_python(raw_dir, failures)
    rcut3_rows = collect_rcut3(raw_dir)

    write_tsv(
        out_dir / "lammps_atm.tsv",
        ["struct", "variant", "k", "atoms", "n_rep", "steady_ms_med", "steady_min", "steady_max", "warm_ms_med", "peak_mib"],
        [
            [
                r["struct"], r["variant"], r["k"], r["atoms"], r["n_rep"],
                f"{r['steady_ms_med']:.4f}", f"{r['steady_min']:.4f}", f"{r['steady_max']:.4f}",
                f"{r['warm_ms_med']:.4f}", r["peak_mib"],
            ]
            for r in lmp_rows
        ],
    )
    write_tsv(
        out_dir / "python_atm.tsv",
        ["struct", "cell", "atoms", "impl", "ms", "first_ms", "setup_s", "warm", "gpu_mib", "dE_atom", "dF_max", "status"],
        [
            [r["struct"], r["cell"], r["atoms"], r["impl"], r["ms"], r["first_ms"],
             r["setup_s"], r["warm"], r["gpu_mib"], r["dE_atom"], r["dF_max"], r["status"]]
            for r in py_rows
        ],
    )
    write_tsv(
        out_dir / "rcut3.tsv",
        ["struct", "cell", "atoms", "rcut3", "impl", "ms", "dE_atom", "dF_max", "status"],
        [
            [r["struct"], r["cell"], r["atoms"], r["rcut3"], r["impl"], r["ms"], r["dE_atom"], r["dF_max"], r["status"]]
            for r in rcut3_rows
        ],
    )
    write_tsv(
        out_dir / "failures.tsv",
        ["track", "struct", "case", "code", "peak_mib", "detail"],
        [list(f) for f in failures],
    )
    write_readme(out_dir, lmp_rows, py_rows, rcut3_rows, failures)
    print(f"Wrote ATM summaries in {out_dir}: lammps={len(lmp_rows)}, python={len(py_rows)}, rcut3={len(rcut3_rows)}, failures={len(failures)}")


if __name__ == "__main__":
    main()
