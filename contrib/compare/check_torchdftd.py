#!/usr/bin/env python3
"""torch-dftd (unmodified, GPU, fp64 / fp32) against simple-dftd3 (fp64): accuracy and time, D3(BJ) PBE with and
without ATM. Cutoffs as in compare_atm.py (50.2021628 / CN and ATM 21.1670904 A).
    python check_torchdftd.py [data files]"""
import sys, time
import numpy as np
import torch
from ase import Atoms
import compare_atm as C
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

dev = "cuda"
print("device", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/2**30:.0f} GiB")

def run(z, pos, cell, atm, dtype):
    a = Atoms(numbers=z, positions=pos, cell=cell, pbc=True)
    a.calc = TorchDFTD3Calculator(damping="bj", xc="pbe", device=dev, dtype=dtype, abc=atm, cutoff=C.RC, cnthr=C.RCN)
    t = time.perf_counter()
    e = a.get_potential_energy(); f = a.get_forces(); s = a.get_stress(voigt=False)
    torch.cuda.synchronize()
    return (e, np.asarray(f), np.asarray(s)), time.perf_counter() - t

files = sys.argv[1:] or [str(C.REPO / "examples" / n) for n in ("slab_pe.data", "water85.data", "hea_fcc_n4_256.data")]
for p in files:
    z, pos, cell = C.read_data(p); n = len(z)
    print(p.split("/")[-1], n, "atoms", flush=True)
    for atm in (False, True):
        ref = C.reference(z, pos, cell, atm)[:3]
        for name, dt in (("fp64", torch.float64), ("fp32", torch.float32)):
            try:
                run(z, pos, cell, atm, dt)                      # warm-up
                (e, f, s), _ = run(z, pos, cell, atm, dt)
                ts = [run(z, pos, cell, atm, dt)[1] for _ in range(3)]
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  ATM={'on ' if atm else 'off'} torch-dftd {name}  out of GPU memory", flush=True)
                continue
            m = C.metrics((e, f, C.fixed_sign(s, ref[2])), ref, n)
            print(f"  ATM={'on ' if atm else 'off'} torch-dftd {name}  dE/N {m['dE_atom']:+.3e} meV  max dF {m['dF']:.3e} eV/A  "
                  f"dP {m['dP']:+.3e} bar  time {1e3*np.median(ts):.0f} ms", flush=True)
