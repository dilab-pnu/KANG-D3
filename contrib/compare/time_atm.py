#!/usr/bin/env python3
"""Time per energy+force call with and without ATM: KANG-D3 (fp32), LASP-D3 (fp32), simple-dftd3 (CPU).

    python3 time_atm.py [--data examples/slab_pe.data,...] [--repeat 20] [--out timing.json]

Handles/objects are created once; positions are set and the full energy + forces + stress call is timed
(median of --repeat calls after warm-up). Same cutoffs as compare_atm.py. ATM cost = (with ATM) - (without).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import compare_atm as C

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=",".join(f"examples/{n}.data" for n in ("slab_pe", "water85", "hea_fcc_n4_256")))
ap.add_argument("--repeat", type=int, default=20)
ap.add_argument("--out", default=None)
args = ap.parse_args()


def median_ms(fn, repeat, warm):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


def kang_timer(z, pos, cell, atm, precision):
    from kangd3 import D3
    import os
    d3 = D3("bj", "pbe", cutoff=C.RC, cn_cutoff=C.RCN, precision=precision, atm=atm, rcut3=C.RATM,
            device=os.environ.get("KANGD3_DEVICE", "gpu"))
    return lambda: d3.compute(z, pos, cell, True), 14      # 14 warm-up calls: the kernel choice is measured first


def lasp_timer(z, pos, cell, atm):
    call, _ = C.lasp_session(z, atm)
    return lambda: call(pos, cell), 3


def simple_timer(z, pos, cell, atm):
    return lambda: C.run_simple_dftd3(z, pos, cell, atm), 1


res = {}
print(f"{'structure':<22} {'code':<14} {'no ATM (ms)':>12} {'ATM (ms)':>10} {'ATM cost (ms)':>14} {'ratio':>7}")
for path in args.data.split(","):
    p = Path(path) if Path(path).is_absolute() else C.REPO / path
    z, pos, cell = C.read_data(p)
    for name, mk, rep in (("kangd3_fp32", lambda a: kang_timer(z, pos, cell, a, "fp32"), args.repeat),
                          ("lasp_d3", lambda a: lasp_timer(z, pos, cell, a), args.repeat),
                          ("simple_dftd3", lambda a: simple_timer(z, pos, cell, a), 3)):
        try:
            t = {}
            for atm in (False, True):
                fn, warm = mk(atm)
                t[atm] = median_ms(fn, rep, warm)
        except Exception as ex:                                   # noqa: BLE001
            print(f"{p.name:<22} {name:<14} skipped: {type(ex).__name__}: {str(ex)[:80]}")
            continue
        res.setdefault(p.name, {"atoms": len(z)})[name] = {"off_ms": t[False], "on_ms": t[True]}
        print(f"{p.name:<22} {name:<14} {t[False]:12.3f} {t[True]:10.3f} {t[True] - t[False]:14.3f} {t[True] / t[False]:7.2f}")
if args.out:
    Path(args.out).write_text(json.dumps(res, indent=1))
