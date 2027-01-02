"""Check that the C6 reference table permits per-atom factorisation of the CN interpolation weights.

Usage: python3 tools/check_factor.py <src/d3_kang_pars.h>
"""
import re, sys
import numpy as np
with open(sys.argv[1], encoding="utf-8") as f:
    hdr = f.read()
NUM = r'[-+]?\d*\.\d+(?:[Ee][-+]?\d+)?'
c6 = np.array([float(s) for s in re.findall(NUM, hdr[hdr.index('#define KANGD3_C6AB_TABLE'):].split('{', 1)[1])]).reshape(-1, 5)
MAXC = 5
tab = -np.ones((95, 95, MAXC, MAXC, 3))
mxc = np.zeros(95, int)
for ref, a1, a2, cn1, cn2 in c6:
    a1, a2 = int(a1), int(a2)
    gi, gj = (a1 - 1) // 100, (a2 - 1) // 100
    z1, z2 = (a1 - 1) % 100 + 1, (a2 - 1) % 100 + 1
    mxc[z1] = max(mxc[z1], gi + 1); mxc[z2] = max(mxc[z2], gj + 1)
    tab[z1, z2, gi, gj] = (ref, cn1, cn2)
    tab[z2, z1, gj, gi] = (ref, cn2, cn1)
bad_pos = bad_cn = 0
cnref = np.full((95, MAXC), np.nan)
for z1 in range(1, 95):
    for z2 in range(1, 95):
        for a in range(mxc[z1]):
            for b in range(mxc[z2]):
                r, c1, c2 = tab[z1, z2, a, b]
                if not r > 0: bad_pos += 1
                if np.isnan(cnref[z1, a]): cnref[z1, a] = c1
                elif cnref[z1, a] != c1: bad_cn += 1
print('entries with c6ref <= 0 inside (mxc_i, mxc_j) range:', bad_pos)
print('entries whose reference CN differs from the per-element value:', bad_cn)
print('mxc H, C, Al:', mxc[1], mxc[6], mxc[13], ' cnref H:', cnref[1,:mxc[1]], 'C:', cnref[6,:mxc[6]], 'Al:', cnref[13,:mxc[13]])
