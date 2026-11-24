#!/usr/bin/env python3
"""Summarise bench/bench_d3.sh: atoms, peak GPU memory, ms/step, d3/kang ms/call, status."""
import re, sys, pathlib
d = pathlib.Path(sys.argv[1])
info = (d / "info.txt").read_text()
base = int(re.search(r"baseline_mem_MiB=(\d+)", info).group(1))
status = {}
for line in (d / "status.txt").read_text().splitlines():
    m = re.match(r"(\S+) rc=(\d+) wall=([\d.]+)", line)
    if m: status[m.group(1)] = (int(m.group(2)), float(m.group(3)))
rows = {}
stages = {}
rep_rows, rep_stages = {}, {}     # repeated runs (tag@r1, tag@r2, ...): the median is reported
for fulltag, (rc, wall) in status.items():
    tag = fulltag
    n, var = fulltag.split("@")[0].split("_", 1)   # n<k> (replicated slab) or s<m> (small fcc Al cell)
    log = d / f"log_{tag}.lammps"
    scr = d / f"screen_{tag}.txt"
    text = (log.read_text(errors="ignore") if log.exists() else "") + (scr.read_text(errors="ignore") if scr.exists() else "")
    atoms = re.findall(r"Loop time of [\d.eE+-]+ on \d+ procs for (\d+) steps with (\d+) atoms", text)
    loops = re.findall(r"Loop time of ([\d.eE+-]+) on \d+ procs for (\d+) steps", text)
    natoms = int(atoms[-1][1]) if atoms else None
    if natoms is None:
        m = re.search(r"(\d+) atoms", text.split("replicate")[-1]) if "replicate" in text else None
        natoms = int(m.group(1)) if m else None
    ms_step = None
    if loops and int(loops[-1][1]) > 0:
        ms_step = 1000 * float(loops[-1][0]) / int(loops[-1][1])
    mc = re.search(r"\(([\d.]+) ms per call\)", text)
    mt = re.search(r"(\d+) thread\(s\) per atom", text)
    mcalls = re.search(r"timing over (\d+) calls", text)
    mst = re.search(r"host cell list ([\d.]+) \| upload ([\d.]+) \| CN ([\d.]+) \| weights ([\d.]+) \| "
                    r"two-body ([\d.]+) \| CN force ([\d.]+) \| download[^\d]*([\d.]+)", text)
    if mcalls and mst:
        rep_stages.setdefault((n, var), []).append([1e3 * float(x) / int(mcalls.group(1)) for x in mst.groups()])
    mem = d / f"mem_{tag}.txt"
    vals = [int(x) for x in mem.read_text().split() if x.isdigit()] if mem.exists() else []
    peak = max(vals) - base if vals else None
    mdev = re.search(r"GPU memory in use after the first call: (\d+) MiB", text)
    if mdev:                                   # short runs can end between two nvidia-smi samples
        peak = max(peak or 0, int(mdev.group(1)) - base)
    if rc == 0 and ms_step is not None: st = "ok"
    elif rc == 124: st = "timeout"
    else:
        err = re.search(r"(ERROR[^\n]*|CUDA[^\n]*error[^\n]*|illegal[^\n]*|out of memory[^\n]*|Segmentation[^\n]*)", text, re.I)
        st = "FAIL: " + (err.group(1)[:60] if err else f"rc={rc}")
    rep_rows.setdefault((n, var), []).append((natoms, peak, ms_step, float(mc.group(1)) if mc else None, wall, st, int(mt.group(1)) if mt else None))


def med(vals):
    vals = sorted(v for v in vals if v is not None)
    return vals[len(vals) // 2] if vals else None


for key, rr in rep_rows.items():
    good = [r for r in rr if r[5] == "ok"] or rr
    st = good[0][5] if len(rr) == 1 else (f"ok (median of {len(good)})" if good[0][5] == "ok" else good[0][5])
    if len(good) > 1:
        calls = [r[3] if r[3] is not None else r[2] for r in good]
        st += f", spread {100 * (max(calls) - min(calls)) / med(calls):.0f} %"
    tpas = sorted({r[6] for r in good if r[6] is not None})
    rows[key] = (good[0][0], med([r[1] for r in good]), med([r[2] for r in good]), med([r[3] for r in good]),
                 sum(r[4] for r in rr), st, tpas[0] if len(tpas) == 1 else None)
    if len(tpas) > 1:
        rows[key] = rows[key][:5] + (st + f", tpa {'/'.join(map(str, tpas))}",) + (None,)
for key, ss in rep_stages.items():
    stages[key] = [med([x[c] for x in ss]) for c in range(7)]
order = ["ref", "lmp_d3", "kang_thread", "kang_block", "kang_auto", "kang_strict", "kang_noprune", "kang_nofast", "kang_legacy", "kang_nofmad", "kang_fp64", "mlip", "mlip+d3", "mlip+kang_thread", "mlip+kang_block", "mlip+kang_auto"]
def vkey(v):
    if v in order: return order.index(v)
    if v.startswith("grid_"): return 100 + int("".join(c for c in v if c in "01"), 2)
    if "tpa" in v: return 50 + int(v.split("tpa")[1])
    if "cell" in v: return 20 + float(v.split("cell")[1]) / 100
    return 999
print(info.strip())
print()
print(f"{'cell':>5} {'atoms':>8} {'variant':<17} {'tpa':>4} {'peak GPU MiB':>12} {'ms/step':>10} {'d3/kang ms/call':>15} {'wall s':>8}  status")
for key in sorted(rows, key=lambda k: ("snv".index(k[0][0]) if k[0][0] in "snv" else 9, int(k[0][1:]), vkey(k[1]))):
    a, p, s, c, w, st, tp = rows[key]
    f = lambda v, fmt: (fmt % v) if v is not None else "-"
    print(f"{key[0]:>5} {f(a,'%d'):>8} {key[1]:<17} {f(tp,'%d'):>4} {f(p,'%d'):>12} {f(s,'%.2f'):>10} {f(c,'%.2f'):>15} {w:>8.1f}  {st}")
if stages:
    print()
    print("d3/kang time per call by stage (ms): host cell list, upload, CN, weights, two-body, CN force, download")
    print(f"{'cell':>5} {'variant':<17} {'cells':>7} {'upload':>7} {'CN':>7} {'weights':>7} {'2-body':>7} {'CNforce':>7} {'downl.':>7}")
    for key in sorted(stages, key=lambda k: ("snv".index(k[0][0]) if k[0][0] in "snv" else 9, int(k[0][1:]), vkey(k[1]))):
        print(f"{key[0]:>5} {key[1]:<17} " + " ".join(f"{v:7.3f}" for v in stages[key]))
print()
print("peak GPU MiB = max nvidia-smi memory.used during the run minus the idle baseline (100 ms sampling).")
print("ms/step = LAMMPS loop time / steps of the NVE run (includes neighbor list and integration).")
print("tpa = threads per atom used by d3/kang (from its timing line). ref = SevenNet d3 (GPU), lmp_d3 = LAMMPS dispersion/d3 (CPU, all cores of the job).")
print("cell: s<m> = fcc Al m x m x m (no vacuum); n<k> = test slab replicated k x k (box z 60 A, 39 A vacuum);")
print("      v<lz> = test slab replicated VAC_N x VAC_N with box length lz along z (atoms span 21 A).")
