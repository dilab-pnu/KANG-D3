import sys, numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
import compare_atm as C
for n in ("slab_pe", "water85", "hea_fcc_n4_256"):
    z, pos, cell = C.read_data(str(C.REPO/"examples"/f"{n}.data"))
    a = Atoms(numbers=z, positions=pos, cell=cell, pbc=True)
    i = neighbor_list("i", a, C.RCN)
    c = np.bincount(i, minlength=len(z)).astype(float)
    print(n, len(z), "mean neighbours within 21.17 A:", c.mean().round(0), " triplets i>=j>=k-ish ~ sum n(n-1)/2 =", f"{(c*(c-1)/2).sum():.3e}",
          " (each ~ >=60 B on GPU ->", f"{(c*(c-1)/2).sum()*60/2**30:.0f} GiB)")
