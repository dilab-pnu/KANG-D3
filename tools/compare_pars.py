"""Compare SevenNet pair_d3 parameter tables against the reference dftd3-lib (Grimme) tables.

Usage: python3 compare_pars.py <sevennet pair_e3gnn dir> <dftd3-lib lib dir>
"""
import re
import sys

import numpy as np

sev_dir, ref_dir = sys.argv[1], sys.argv[2]
NUM = r'[-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?|[-+]?\d+\.(?:[EeDd][-+]?\d+)?'


def nums(text):
    return [float(s.replace('D', 'E').replace('d', 'e').replace('_wp', '')) for s in re.findall(NUM, text)]


# ---------------- SevenNet ----------------
with open(f'{sev_dir}/pair_d3_pars.h', encoding='utf-8') as f:
    hdr = f.read()
i_r0 = hdr.index('#define R0AB_TABLE')
i_c6 = hdr.index('#define C6AB_TABLE')
sev_r0ab = np.array(nums(hdr[i_r0:i_c6].split('\n', 1)[0] + hdr[i_r0:i_c6].split('{', 1)[1])).reshape(94, 94)
sev_c6 = np.array(nums(hdr[i_c6:].split('{', 1)[1])).reshape(-1, 5)

with open(f'{sev_dir}/pair_d3.cu', encoding='utf-8') as f:
    cu = f.read()


def cu_array(name):
    m = re.search(name + r'\[94\]\s*=\s*\{(.*?)\};', cu, re.S)
    return np.array(nums(m.group(1)))


sev_r2r4 = cu_array('r2r4_ref')
sev_rcov = cu_array('rcov_ref')

# ---------------- Reference (dftd3-lib) ----------------
with open(f'{ref_dir}/pars.f90', encoding='utf-8') as f:
    pars = f.read()
body = pars[pars.index('subroutine init_pars'):]
ref_c6 = []
for blk in re.findall(r'=\(/&(.*?)/\)', body, re.S):
    ref_c6 += nums(blk)
ref_c6 = np.array(ref_c6).reshape(-1, 5)

with open(f'{ref_dir}/core.f90', encoding='utf-8') as f:
    core = f.read()


def strip_comments(t):
    return '\n'.join(l for l in t.split('\n') if not l.lstrip().startswith('!'))


def data_block(name):
    m = re.search(r'\n\s*data ' + name + r'\s*/(.*?)/\n', core, re.S)
    return np.array(nums(strip_comments(m.group(1))))


ref_r2r4 = data_block('r2r4')
ref_rcov = data_block('rcov')

s = core[core.index('subroutine setr0ab'):core.index('end subroutine setr0ab')]
tri = []
for blk in re.findall(r'=\(/(.*?)/\)', s, re.S):
    tri += nums(blk)
tri = np.array(tri)
ref_r0ab = np.zeros((94, 94))
k = 0
for i in range(94):
    for j in range(i + 1):
        ref_r0ab[i, j] = ref_r0ab[j, i] = tri[k]
        k += 1


# ---------------- Compare ----------------
def report(name, a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        print(f'{name}: SHAPE MISMATCH sevennet {a.shape} vs reference {b.shape}')
        return
    d64 = np.abs(a - b)
    same64 = int((a == b).sum())
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    same32 = int((a32 == b32).sum())
    # relative rounding error introduced by fp32 storage of the reference value
    nz = b != 0
    rel32 = np.abs(b32.astype(np.float64)[nz] - b[nz]) / np.abs(b[nz])
    print(f'{name}: n={a.size}  identical as fp64: {same64}/{a.size}  '
          f'max|diff|={d64.max():.3e}  identical after fp32 cast: {same32}/{a.size}  '
          f'fp32 rounding of reference: max rel={rel32.max():.2e}, mean rel={rel32.mean():.2e}')


print(f'c6ab rows: sevennet {sev_c6.shape}, reference {ref_c6.shape}')
report('c6ab (C6ref, Z1, Z2, CN1, CN2)', sev_c6, ref_c6)
report('r0ab [Angstrom, before /autoang]', sev_r0ab, ref_r0ab)
report('r2r4', sev_r2r4, ref_r2r4)
report('rcov', sev_rcov, ref_rcov)

AU = 0.52917726
r0_sev = (sev_r0ab / AU).astype(np.float32)
r0_ref = (ref_r0ab / AU).astype(np.float32)
print(f'r0ab after /autoang then fp32: identical {int((r0_sev == r0_ref).sum())}/{r0_sev.size}')
