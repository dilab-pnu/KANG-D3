#!/usr/bin/env python3
"""Regenerate docs/performance.png and two-body Python plots from repository benchmark TSVs."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
TWO_BODY = REPO / "results" / "two_body_20261126"
ATM_DIR = REPO / "results" / "atm_20261126"
DOCS_FIG = REPO / "docs" / "performance.png"


def _read_tsv(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def refresh_two_body_python_plots():
    sys.path.insert(0, str(REPO / "contrib" / "compare"))
    import summarize_two_body as s2b

    orig_root = s2b.ROOT
    orig_plots = s2b.PLOTS
    try:
        s2b.ROOT = TWO_BODY
        s2b.PLOTS = TWO_BODY / "plots"
        s2b.PLOTS.mkdir(exist_ok=True)
        py_rows = _read_tsv(TWO_BODY / "python_summary.tsv")
        s2b.plot_python(py_rows)
    finally:
        s2b.ROOT = orig_root
        s2b.PLOTS = orig_plots


def plot_readme_performance():
    lmp_rows = _read_tsv(TWO_BODY / "lammps_summary.tsv")
    py_rows = _read_tsv(TWO_BODY / "python_summary.tsv")
    mace_rows = _read_tsv(ATM_DIR / "mace_coupling.tsv")

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.8,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
    })

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(12.2, 4.15), dpi=220)
    fig.patch.set_facecolor("white")

    # (a) LAMMPS two-body on CrMnFeCoNi HEA
    lmp_series = [
        ("kang-fp32", "d3/kang (mixed)", "#E66100", "o", "#E66100", "-", 1.9, 5),
        ("kang-fp64", "d3/kang (fp64)", "#E66100", "o", "white", "-", 1.6, 4),
        ("sevennet", "SevenNet d3 (mixed)", "#1B7837", "s", "#1B7837", "-", 1.6, 4),
        ("marc-single", "MarcD3 (single)", "#003366", "^", "#003366", "-", 1.5, 3),
        ("cpu", "dispersion/d3 (CPU 6 MPI, fp64)", "#777777", "D", "white", "--", 1.3, 2),
    ]
    for var, lbl, col, mk, mfc, ls, lw, zo in lmp_series:
        sub = sorted(
            [r for r in lmp_rows if r["struct"] == "hea" and r["variant"] == var],
            key=lambda r: int(r["atoms"]),
        )
        x = [int(r["atoms"]) for r in sub]
        y = [float(r["steady_ms_med"]) for r in sub]
        ax_a.plot(x, y, label=lbl, color=col, marker=mk, mfc=mfc, mec=col,
                  ms=4.8, mew=1.1, ls=ls, lw=lw, zorder=zo)
        if var == "sevennet":
            ax_a.annotate("fails (k=6)", xy=(x[-1], y[-1]), xytext=(x[-1] * 0.72, y[-1] * 1.32),
                          fontsize=7.2, color=col, ha="right", va="bottom")
        elif var == "marc-single":
            ax_a.annotate("OOM (k=8)", xy=(x[-1], y[-1]), xytext=(x[-1] * 0.95, y[-1] * 2.3),
                          fontsize=7.2, color=col, ha="center", va="bottom")

    ax_a.axhline(1000.0, color="#333333", ls=":", lw=1.0, zorder=1)
    ax_a.text(2.1e6, 1220.0, "1 s/step", fontsize=7.2, color="#333333", ha="right", va="bottom")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(170, 2.5e6)
    ax_a.set_ylim(0.15, 4.0e5)
    ax_a.set_xlabel("Number of atoms")
    ax_a.set_ylabel("Time per step (ms)")
    ax_a.set_title("(a) LAMMPS two-body (CrMnFeCoNi HEA)", fontweight="bold")
    ax_a.grid(True, which="major", alpha=0.25)
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.92)

    # (b) LAMMPS MACE-MPA-0 coupling on slab_pe (k=1..16 -> up to 112,640 atoms)
    mace_series = [
        ("symonly", "MACE-MPA-0 only (fp32)", "#777777", "D", "white", "--", 1.5, 3),
        ("two", "MACE-MPA-0 + d3/kang (2-body)", "#E66100", "o", "#E66100", "-", 1.9, 5),
        ("atm", "MACE-MPA-0 + d3/kang (2-body + ATM)", "#5E3C99", "s", "#5E3C99", "-", 1.6, 4),
    ]
    for mode, lbl, col, mk, mfc, ls, lw, zo in mace_series:
        sub = sorted(
            [r for r in mace_rows if r["struct"] == "slab_pe" and r["mode"] == mode and r["status"] == "ok"],
            key=lambda r: int(r["atoms"]),
        )
        x = [int(r["atoms"]) for r in sub]
        y = [float(r["steady_ms_med"]) for r in sub]
        ax_b.plot(x, y, label=lbl, color=col, marker=mk, mfc=mfc, mec=col,
                  ms=4.8, mew=1.1, ls=ls, lw=lw, zorder=zo)

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(300, 6e4)
    ax_b.set_ylim(1.0, 2.0e3)
    ax_b.set_xlabel("Number of atoms")
    ax_b.set_ylabel("Time per step (ms)")
    ax_b.set_title("(b) LAMMPS + MACE-MPA-0 (Al slab + PE)", fontweight="bold")
    ax_b.grid(True, which="major", alpha=0.25)
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.92)

    # (c) Python two-body on CrMnFeCoNi HEA
    py_series = [
        ("kangd3", "KANG-D3 (mixed)", "#E66100", "o", "#E66100", "-", 1.9, 6),
        ("kangd3_fp64", "KANG-D3 (fp64)", "#E66100", "o", "white", "-", 1.6, 5),
        ("lasp_d3", "LASP-D3 (fp32)", "#5E3C99", "P", "#5E3C99", "-", 1.6, 4),
        ("symx_d3", "Symmetrix-XL D3 (fp32)", "#2B83BA", "s", "#2B83BA", "-", 1.5, 4),
        ("alchemi", "ALCHEMI (fp32)", "#B2182B", "^", "#B2182B", "None", 0.0, 4),
        ("torch_dftd", "torch-dftd (fp32)", "#8C510A", "v", "#8C510A", "None", 0.0, 4),
        ("simple_dftd3", "simple-dftd3 (CPU 6T, fp64)", "#777777", "D", "white", "--", 1.3, 2),
    ]
    for impl, lbl, col, mk, mfc, ls, lw, zo in py_series:
        sub = sorted(
            [r for r in py_rows if r["struct"] == "hea" and r["impl"] == impl and r["status"] == "ok"],
            key=lambda r: int(r["atoms"]),
        )
        if not sub:
            continue
        x = [int(r["atoms"]) for r in sub]
        y = [float(r["ms"]) for r in sub]
        ax_c.plot(x, y, label=lbl, color=col, marker=mk, mfc=mfc, mec=col,
                  ms=4.8, mew=1.1, ls=ls, lw=lw, zorder=zo)

    ax_c.axhline(1000.0, color="#333333", ls=":", lw=1.0, zorder=1)
    ax_c.text(2.1e6, 1250.0, "1 s/call", fontsize=7.2, color="#333333", ha="right", va="bottom")
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(170, 2.5e6)
    ax_c.set_ylim(0.12, 3.0e6)
    ax_c.set_xlabel("Number of atoms")
    ax_c.set_ylabel("Time per call (ms)")
    ax_c.set_title("(c) Python interface (CrMnFeCoNi HEA)", fontweight="bold")
    ax_c.grid(True, which="major", alpha=0.25)
    ax_c.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92, ncol=1)

    for ax in (ax_a, ax_b, ax_c):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(DOCS_FIG, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {DOCS_FIG}")


if __name__ == "__main__":
    refresh_two_body_python_plots()
    plot_readme_performance()
