#!/usr/bin/env python3
"""Plot the errors against the reference written by compare_atm.py --json.

    python3 plot_atm.py atm_compare.json [atm_compare.png]

One figure: columns = energy per atom, largest force error, pressure; rows = total D3+ATM and the
ATM part alone. Groups from left to right: simple-dftd3 (the reference, fp64, error 0 by definition),
KANG-D3 fp64, KANG-D3 fp32, LASP-D3 fp32. One bar per structure; log scale, |error|.
KANG-D3 is built with the CODATA Bohr radius for the tabulated radii (simple-dftd3 does the same).
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

data = json.load(open(sys.argv[1]))["errors"]
png = sys.argv[2] if len(sys.argv) > 2 else "atm_compare.png"
pairs = [None, "kangd3_fp64", "kangd3", "lasp_d3"]
labels = ["simple-dftd3\nfp64 (reference)", "KANG-D3\nfp64", "KANG-D3\nfp32", "LASP-D3\nfp32"]
cols = [("dE_atom", "|ΔE| per atom (meV)"), ("dF", "max |ΔF| (eV/Å)"), ("dP", "|ΔP| (bar)")]
colors = ["#4477aa", "#ee6677", "#228833"]
names = list(data)
fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
w = 0.8 / len(names)
for r, kind in enumerate(("total", "ATM part")):
    for c, (key, title) in enumerate(cols):
        ax = axs[r, c]
        for i, nm in enumerate(names):
            v = [np.nan if p is None else abs(data[nm][kind].get(p, {}).get(key, np.nan)) for p in pairs]
            v = [max(x, 1e-16) if np.isfinite(x) else np.nan for x in v]
            ax.bar(np.arange(4) + (i - (len(names) - 1) / 2) * w, v, w, color=colors[i % 3], label=nm.replace(".data", ""))
        ax.set_yscale("log")
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f"{title}" + (" — total" if r == 0 else " — ATM part"), fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.text(0, 0.04, "reference", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="gray")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=len(names), fontsize=9, frameon=False)
fig.suptitle("D3(BJ)+ATM, PBE: error against simple-dftd3 (single points)", fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(png, dpi=160)
print("wrote", png)
