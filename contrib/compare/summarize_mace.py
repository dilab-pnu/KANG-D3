#!/usr/bin/env python3
"""Aggregate MACE-MPA-0 (Symmetrix 0.1.2, float32) + KANG-D3 coupling benchmark logs.

Reads from results/atm_20261126/raw/mace-{symtwo,atm}/ and writes
results/atm_20261126/mace_coupling.tsv.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from statistics import median


REPO = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO / "results" / "atm_20261126"

STRUCT_ORDER = ("slab_pe", "water85", "hea")
MODE_ORDER = ("symonly", "two", "atm")
LOOP_RE = re.compile(r"Loop time of ([\d.eE+-]+) on \d+ procs for (\d+) steps with (\d+) atoms")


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


def parse_log(log_path: Path) -> tuple[int | None, float | None, float | None, list[float], str | None]:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    matches = LOOP_RE.findall(txt)
    m_pe = re.search(r"^\s*Step\s+Temp\s+PotEng.*\n\s*0\s+[-+eE0-9.]+\s+([-+eE0-9.]+)", txt, re.M)
    pe0 = float(m_pe.group(1)) if m_pe else None
    if not matches:
        return None, None, None, [], pe0
    atoms = int(matches[-1][2])
    warm_ms = None
    blocks = []
    # First loop is run 60 (warm-up), followed by three run 100 blocks
    w_t, w_s, _ = float(matches[0][0]), int(matches[0][1]), int(matches[0][2])
    warm_ms = (w_t / w_s) * 1000.0
    for t_s, steps_s, _ in matches[1:]:
        blocks.append((float(t_s) / int(steps_s)) * 1000.0)
    return atoms, warm_ms, median(blocks) if blocks else None, blocks, pe0


def main() -> None:
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DIR
    raw_dir = out_dir / "raw"
    rows_by_key: dict[tuple[str, str, int], dict] = {}

    for sub_name in ("mace-symtwo", "mace-atm"):
        d = raw_dir / sub_name
        if not d.exists():
            continue
        idle = parse_idle_mib(d / "gpu.csv")
        status_p = d / "status.tsv"
        if not status_p.exists():
            continue
        with status_p.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                st = r["struct"]
                mode = r["mode"]
                k = int(r["k"])
                rc = r["exit"]
                peak_raw = int(r["peak_mib"]) if r["peak_mib"].isdigit() else 0
                peak_mib = max(0, peak_raw - idle) if peak_raw else 0
                log_p = d / f"{st}.k{k}.{mode}.log"
                if rc != "0" or not log_p.exists():
                    rows_by_key.setdefault((st, mode, k), {
                        "struct": st,
                        "k": k,
                        "atoms": "-",
                        "mode": mode,
                        "steady_ms_med": "-",
                        "steady_min": "-",
                        "steady_max": "-",
                        "warm_ms_med": "-",
                        "peak_mib": str(peak_mib),
                        "pe0": "-",
                        "status": f"FAIL:{rc}",
                    })
                    continue
                atoms, warm_ms, med_ms, blocks, pe0 = parse_log(log_p)
                if not blocks or med_ms is None or atoms is None:
                    continue
                # Prefer sym-0.1.2-atm2-sm89 run if duplicate two_check exists (record only if not already set or overwrite with atm run check)
                rec = {
                    "struct": st,
                    "k": k,
                    "atoms": str(atoms),
                    "mode": mode,
                    "steady_ms_med": f"{med_ms:.4f}",
                    "steady_min": f"{min(blocks):.4f}",
                    "steady_max": f"{max(blocks):.4f}",
                    "warm_ms_med": f"{warm_ms:.4f}" if warm_ms is not None else "-",
                    "peak_mib": str(peak_mib),
                    "pe0": f"{pe0:.6f}" if pe0 is not None else "-",
                    "status": "ok",
                }
                if (st, mode, k) not in rows_by_key:
                    rows_by_key[(st, mode, k)] = rec

    ordered = sorted(
        rows_by_key.values(),
        key=lambda x: (STRUCT_ORDER.index(x["struct"]), MODE_ORDER.index(x["mode"]), int(x["k"])),
    )
    out_path = out_dir / "mace_coupling.tsv"
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["struct", "k", "atoms", "mode", "steady_ms_med", "steady_min", "steady_max", "warm_ms_med", "peak_mib", "pe0", "status"])
        for x in ordered:
            w.writerow([x["struct"], x["k"], x["atoms"], x["mode"], x["steady_ms_med"], x["steady_min"], x["steady_max"], x["warm_ms_med"], x["peak_mib"], x["pe0"], x["status"]])
    print(f"Wrote {len(ordered)} rows to {out_path}")


if __name__ == "__main__":
    main()
