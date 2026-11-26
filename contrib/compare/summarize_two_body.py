#!/usr/bin/env python3
"""Summarize and plot the new 3-structure two-body benchmark results (jobs 9859-9863).

Usage: python3 summarize_two_body.py [NEW_2BODY_DIR]
Note: Slurm job folder names (lmp-slab_pe-9859, lmp-water85-9860, lmp-hea-9861, py-9862, symx-9863)
are hardcoded for the 2026-11-26 run.
"""
import sys
import csv
import re
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)

LMP_DIRS = {
    "slab_pe": ROOT / "lmp-slab_pe-9859",
    "water85": ROOT / "lmp-water85-9860",
    "hea": ROOT / "lmp-hea-9861",
}
PY_DIR = ROOT / "py-9862"
SYMX_DIR = ROOT / "symx-9863"

STRUCT_TITLES = {
    "slab_pe": "Slab (Al+PE, 440×k²)",
    "water85": "Water (255×k³)",
    "hea": "HEA (CrMnFeCoNi, 256×k³)",
}

LMP_STYLE = {
    "kang-fp32":   dict(label="KANG-D3 (fp32/mixed)", color="#0b3c8a", marker="o", ls="-"),
    "kang-fp64":   dict(label="KANG-D3 (fp64)",       color="#5b9bd5", marker="s", ls="-"),
    "sevennet":    dict(label="SevenNet GPU (mixed)", color="#2ca02c", marker="^", ls="-"),
    "marc-single": dict(label="MarcD3 (single)",      color="#ff7f0e", marker="D", ls="-"),
    "marc-double": dict(label="MarcD3 (double)",      color="#d62728", marker="v", ls="-"),
    "cpu":         dict(label="LAMMPS CPU (6 MPI)",   color="#666666", marker="+", ls="--"),
}

LMP_GROUPS = {
    "fp32": ("fp32 / mixed", ["kang-fp32", "sevennet", "marc-single"]),
    "fp64": ("fp64",         ["kang-fp64", "marc-double", "cpu"]),
}

PY_STYLE = {
    "kangd3":       dict(label="KANG-D3 (fp32/mixed)", color="#0b3c8a", marker="o", ls="-"),
    "kangd3_fp64":  dict(label="KANG-D3 (fp64)",       color="#5b9bd5", marker="s", ls="-"),
    "lasp_d3":      dict(label="LASP-D3 (fp32)",       color="#9467bd", marker="P", ls="-"),
    "torch_dftd":   dict(label="torch-dftd (fp32)",    color="#8c564b", marker="X", ls="-"),
    "alchemi":      dict(label="ALCHEMI (fp32)",       color="#e377c2", marker="*", ls="-"),
    "simple_dftd3": dict(label="simple-dftd3 (CPU 6T)",color="#666666", marker="+", ls="--"),
    "symx_d3":      dict(label="Symmetrix D3 (fp32)",  color="#ff7f0e", marker="D", ls="-"),
    "symx_d3_fp64": dict(label="Symmetrix D3 (fp64)",  color="#d62728", marker="v", ls="-"),
}

PY_GROUPS = {
    "fp32": ("fp32 / mixed", ["kangd3", "lasp_d3", "torch_dftd", "alchemi", "symx_d3"]),
    "fp64": ("fp64",         ["kangd3_fp64", "simple_dftd3", "symx_d3_fp64"]),
}

LASP_TRANSITION = {"slab_pe": 112640, "water85": 440640, "hea": 442368}

LOOP_RE = re.compile(r"Loop time of ([\d.eE+-]+) on \d+ procs for (\d+) steps with (\d+) atoms")


def parse_idle_mib(gpu_csv: Path) -> int:
    for ln in gpu_csv.read_text().splitlines():
        if "MiB" in ln and "," in ln:
            val = ln.split(",")[-1].strip().split()[0]
            try:
                return int(val)
            except ValueError:
                pass
    return 0


def collect_lammps():
    rows = []
    failures = []
    # Keep track of first failed k per (struct, variant)
    first_fail = {}
    for struct, d in LMP_DIRS.items():
        idle = parse_idle_mib(d / "gpu.csv")
        status_rows = {}
        with (d / "status.tsv").open() as fh:
            r = csv.DictReader(fh, delimiter="\t")
            for row in r:
                status_rows[row["case"]] = row
                if row["exit"] != "0":
                    failures.append(("lammps", struct, row["case"], row["exit"], row["peak_mib"], row["elapsed_s"]))
                    parts = row["case"].split(".")
                    if row["exit"] != "SKIP" and len(parts) >= 2:
                        k_val = int(parts[0][1:])
                        var = parts[1]
                        if (struct, var) not in first_fail:
                            first_fail[(struct, var)] = (k_val, row["exit"])

        grouped = {}
        for case_name, srow in status_rows.items():
            if srow["exit"] != "0":
                continue
            parts = case_name.split(".")
            k_val = int(parts[0][1:])
            var = parts[1]
            logp = d / f"{case_name}.log"
            matches = LOOP_RE.findall(logp.read_text(errors="ignore"))
            if len(matches) < 2:
                continue
            w_t, w_s, atoms = float(matches[0][0]), int(matches[0][1]), int(matches[0][2])
            s_t, s_s, _ = float(matches[-1][0]), int(matches[-1][1]), int(matches[-1][2])
            warm_ms = (w_t / w_s) * 1000.0
            steady_ms = (s_t / s_s) * 1000.0
            peak_raw = int(srow["peak_mib"])
            peak_mib = max(0, peak_raw - idle) if var != "cpu" else 0
            grouped.setdefault((struct, var, k_val, atoms), []).append((steady_ms, warm_ms, peak_mib))

        for (st, var, k_val, atoms), vals in sorted(grouped.items(), key=lambda x: (list(LMP_STYLE).index(x[0][1]), x[0][2])):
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

    with (ROOT / "lammps_summary.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["struct", "variant", "k", "atoms", "n_rep", "steady_ms_med", "steady_min", "steady_max", "warm_ms_med", "peak_mib"])
        for r in rows:
            w.writerow([
                r["struct"], r["variant"], r["k"], r["atoms"], r["n_rep"],
                f"{r['steady_ms_med']:.4f}", f"{r['steady_min']:.4f}", f"{r['steady_max']:.4f}",
                f"{r['warm_ms_med']:.4f}", r["peak_mib"],
            ])
    return rows, failures, first_fail


def parse_python_file(path: Path, struct: str, only_prefix: str = None):
    out = []
    in_table = False
    for ln in path.read_text().splitlines():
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
        if only_prefix and not impl.startswith(only_prefix):
            continue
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


def collect_python(failures):
    rows = []
    for struct in ("slab_pe", "water85", "hea"):
        rows.extend(parse_python_file(PY_DIR / f"summary_{struct}.txt", struct))
        rows.extend(parse_python_file(SYMX_DIR / f"summary_{struct}.txt", struct, only_prefix="symx"))

    with (ROOT / "python_summary.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["struct", "cell", "atoms", "impl", "ms", "first_ms", "setup_s", "warm", "gpu_mib", "dE_atom", "dF_max", "status"])
        for r in rows:
            w.writerow([r["struct"], r["cell"], r["atoms"], r["impl"], r["ms"], r["first_ms"], r["setup_s"],
                        r["warm"], r["gpu_mib"], r["dE_atom"], r["dF_max"], r["status"]])
            if r["status"] != "ok" and "skipped" not in r["status"]:
                failures.append(("python", r["struct"], f"{r['cell']}.{r['impl']}", "FAIL", r["gpu_mib"], r["status"]))
    return rows


def plot_lammps(rows, first_fail):
    for mode, ycol, suffix, subtitle in [
        ("steady", "steady_ms_med", "steady", "steady state"),
        ("warmup", "warm_ms_med", "warmup", "warm-up incl. tuning"),
    ]:
        for struct in ("slab_pe", "water85", "hea"):
            fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150, sharey=True)
            srows = [r for r in rows if r["struct"] == struct]
            for ax, gkey in zip(axes, ("fp32", "fp64")):
                gtitle, gvars = LMP_GROUPS[gkey]
                for var in gvars:
                    st = LMP_STYLE[var]
                    vrows = [r for r in srows if r["variant"] == var]
                    if not vrows:
                        continue
                    x = np.array([r["atoms"] for r in vrows], dtype=float)
                    y = np.array([r[ycol] for r in vrows], dtype=float)
                    if mode == "steady":
                        ymin = np.array([r["steady_min"] for r in vrows], dtype=float)
                        ymax = np.array([r["steady_max"] for r in vrows], dtype=float)
                        yerr = np.vstack([np.maximum(0.0, y - ymin), np.maximum(0.0, ymax - y)])
                        ax.errorbar(x, y, yerr=yerr, label=st["label"], color=st["color"],
                                    marker=st["marker"], linestyle=st["ls"], markersize=5, capsize=2, linewidth=1.6)
                    else:
                        ax.plot(x, y, label=st["label"], color=st["color"],
                                marker=st["marker"], linestyle=st["ls"], markersize=5, linewidth=1.6)
                    if (struct, var) in first_fail:
                        ax.scatter([x[-1] * 1.15], [y[-1]], marker="x", s=70, color=st["color"], linewidths=2.0, zorder=6)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel("Atoms")
                ax.set_title(gtitle)
                ax.grid(True, which="both", alpha=0.25)
                ax.legend(fontsize=8, loc="best")
            axes[0].set_ylabel("Time (ms / step)")
            fig.suptitle(f"{STRUCT_TITLES[struct]} — RTX 4090, D3(BJ)/PBE 50.2/21.2 Å, {subtitle}", y=0.99)
            fig.tight_layout()
            fig.savefig(PLOTS / f"lammps_{suffix}_{struct}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    # lammps_memory.png: 2x3 subplots (rows: fp32, fp64; cols: structures), GPU variants only
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=150, sharey=True)
    for row_idx, gkey in enumerate(("fp32", "fp64")):
        gtitle, gvars = LMP_GROUPS[gkey]
        for col_idx, struct in enumerate(("slab_pe", "water85", "hea")):
            ax = axes[row_idx, col_idx]
            srows = [r for r in rows if r["struct"] == struct]
            for var in gvars:
                if var == "cpu":
                    continue
                st = LMP_STYLE[var]
                vrows = [r for r in srows if r["variant"] == var and r["peak_mib"] > 0]
                if not vrows:
                    continue
                x = [r["atoms"] for r in vrows]
                y = [r["peak_mib"] for r in vrows]
                ax.plot(x, y, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], markersize=5, linewidth=1.6)
            ax.set_xscale("log")
            ax.set_yscale("log")
            if row_idx == 1:
                ax.set_xlabel("Atoms")
            ax.set_title(f"{STRUCT_TITLES[struct]} ({gtitle})")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=8, loc="best")
        axes[row_idx, 0].set_ylabel("Peak - idle GPU memory (MiB)")
    fig.suptitle("LAMMPS GPU Memory Usage (RTX 4090, D3(BJ)/PBE 50.2/21.2 Å)", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS / "lammps_memory.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_python(py_rows):
    for struct in ("slab_pe", "water85", "hea"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150, sharey=True)
        srows = [r for r in py_rows if r["struct"] == struct and r["status"] == "ok"]
        for ax, gkey in zip(axes, ("fp32", "fp64")):
            gtitle, gimpls = PY_GROUPS[gkey]
            for impl in gimpls:
                st = PY_STYLE[impl]
                irows = [r for r in srows if r["impl"] == impl]
                if not irows:
                    continue
                x = [int(r["atoms"]) for r in irows]
                y = [float(r["ms"]) for r in irows]
                ax.plot(x, y, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], markersize=5, linewidth=1.6)
            if gkey == "fp32":
                tx = LASP_TRANSITION[struct]
                ax.axvline(tx, color="#9467bd", linestyle=":", linewidth=1.4, label=f"LASP cell-list onset ({tx:,})")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Atoms")
            ax.set_title(gtitle)
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=8, loc="best")
        axes[0].set_ylabel("Time (ms / call)")
        fig.suptitle(f"{STRUCT_TITLES[struct]} — Python Single-Point (RTX 4090, D3(BJ)/PBE 50.2/21.2 Å, steady state)", y=0.99)
        fig.tight_layout()
        fig.savefig(PLOTS / f"python_{struct}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # python_startup.png: 2x3 subplots (rows: fp32, fp64; cols: structures)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=150, sharey=True)
    for row_idx, gkey in enumerate(("fp32", "fp64")):
        gtitle, gimpls = PY_GROUPS[gkey]
        for col_idx, struct in enumerate(("slab_pe", "water85", "hea")):
            ax = axes[row_idx, col_idx]
            srows = [r for r in py_rows if r["struct"] == struct and r["status"] == "ok"]
            for impl in gimpls:
                st = PY_STYLE[impl]
                irows = [r for r in srows if r["impl"] == impl]
                if not irows:
                    continue
                x = [int(r["atoms"]) for r in irows]
                y = [float(r["first_ms"]) for r in irows]
                ax.plot(x, y, label=st["label"], color=st["color"], marker=st["marker"], linestyle=st["ls"], markersize=5, linewidth=1.6)
            ax.set_xscale("log")
            ax.set_yscale("log")
            if row_idx == 1:
                ax.set_xlabel("Atoms")
            ax.set_title(f"{STRUCT_TITLES[struct]} ({gtitle})")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=8, loc="best")
        axes[row_idx, 0].set_ylabel("First call incl. setup (ms)")
    fig.suptitle("Python First-Call / Graph-Setup Cost (RTX 4090, D3(BJ)/PBE 50.2/21.2 Å)", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS / "python_startup.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    lmp_rows, failures, first_fail = collect_lammps()
    py_rows = collect_python(failures)
    with (ROOT / "failures.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["track", "struct", "case", "code", "peak_mib", "detail"])
        for f in failures:
            w.writerow(f)
    plot_lammps(lmp_rows, first_fail)
    plot_python(py_rows)
    print(f"Wrote {len(lmp_rows)} LAMMPS rows, {len(py_rows)} Python rows, {len(failures)} failure rows, plots in {PLOTS}")


if __name__ == "__main__":
    main()
