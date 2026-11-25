#!/usr/bin/env python3
"""LAMMPS pair style d3/kang with three_body yes against the library (kangd3, fp64) on the same structure.

Compares energy, forces and pressure tensor of LAMMPS (Al32 triclinic, periodic) with python/kangd3, for
atm off (bit-for-bit vs the same style) and atm on with the dftd3 cutoffs (cn_cutoff = rcut3 = 21.1670904) and with the
VASP default (cn_cutoff 20.0, rcut3 default = 20.0). Also: rcut3 > cn_cutoff must stop LAMMPS with an error.
Usage: PYTHONPATH=<repo>/python KANGD3_LIB=<libkangd3.so> LMP=<lmp> python test_atm_lammps.py
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'python'))
from kangd3 import D3
from structures import struct_triclinic_small

LMP = os.environ.get('LMP', 'lmp')
BAR_EV_A3 = 1.0 / 1.602176634e6          # bar -> eV/A^3


def run_lmp(z, pos, cell, args, tag):
    data, inp, dump, log = (os.path.join(HERE, f'_{tag}.{x}') for x in ('data', 'in', 'dump', 'log'))
    with open(data, 'w') as f:
        f.write('LAMMPS data\n\n%d atoms\n1 atom types\n\n0 %.16g xlo xhi\n0 %.16g ylo yhi\n0 %.16g zlo zhi\n'
                '%.16g %.16g %.16g xy xz yz\n\nMasses\n\n1 26.98\n\nAtoms\n\n' %
                (len(z), cell[0, 0], cell[1, 1], cell[2, 2], cell[1, 0], cell[2, 0], cell[2, 1]))
        for i, p in enumerate(pos):
            f.write('%d 1 %.16g %.16g %.16g\n' % (i + 1, *p))
    with open(inp, 'w') as f:
        f.write(f'units metal\nboundary p p p\natom_style atomic\nread_data {data}\n'
                f'pair_style d3/kang bj pbe {args}\npair_coeff * * Al\n'
                'thermo_style custom step pe pxx pyy pzz pxy pxz pyz\nthermo_modify format float %.15g\n'
                f'dump d all custom 1 {dump} id fx fy fz\ndump_modify d sort id format float %.15g\nrun 0\n')
    r = subprocess.run([LMP, '-in', inp, '-log', log, '-screen', 'none'], capture_output=True, text=True, cwd=HERE)
    return r, dump, log


def read(dump, log):
    lines = open(dump).read().splitlines()
    i = lines.index(next(l for l in lines if l.startswith('ITEM: ATOMS'))) + 1
    f = np.array([l.split()[1:4] for l in lines[i:]], dtype=float)
    ll = open(log).read().splitlines()
    k = next(j for j, l in enumerate(ll) if l.strip().startswith('Step')) + 1
    v = np.array(ll[k].split(), dtype=float)
    return v[1], f, v[2:]


def main():
    z, pos, cell, _ = struct_triclinic_small()
    ok = True
    vol = abs(np.linalg.det(cell))
    print(f'{"case":28s} {"dE/E":>9s} {"dF/Fmax":>9s} {"dP/Pmax":>9s}')
    for name, args, cn, atm, rc3 in [
            ('atm off', 'cutoff 50.2 cn_cutoff 20.0 precision fp64', 20.0, False, None),
            ('atm on, dftd3 cutoffs', 'cutoff 50.2 cn_cutoff 21.1670904 rcut3 21.1670904 three_body yes precision fp64', 21.1670904, True, 21.1670904),
            ('atm on, VASP default', 'cutoff 50.2 cn_cutoff 20.0 three_body yes precision fp64', 20.0, True, None),
            ('atm on, rcut3 10', 'cutoff 50.2 cn_cutoff 20.0 rcut3 10.0 three_body yes precision fp64', 20.0, True, 10.0)]:
        r, dump, log = run_lmp(z, pos, cell, args, 'a')
        if r.returncode:
            print(name, 'LAMMPS failed:\n', r.stderr[-500:], r.stdout[-500:]); ok = False; continue
        e, f, p = read(dump, log)
        ref = D3('bj', 'pbe', 50.2, cn, 'fp64', atm=atm, rcut3=rc3).compute(z, pos, cell, True)
        pref = -np.array([ref['stress'][0], ref['stress'][1], ref['stress'][2], ref['stress'][5], ref['stress'][4], ref['stress'][3]])
        # LAMMPS pressure (bar) = -stress; reference virial/stress in eV/A^3
        pl = -p * BAR_EV_A3 * -1.0
        err = [abs(e - ref['energy']) / abs(ref['energy']), np.abs(f - ref['forces']).max() / np.abs(ref['forces']).max(),
               np.abs(p * BAR_EV_A3 - (-ref['stress'][[0, 1, 2, 5, 4, 3]])).max() / np.abs(ref['stress']).max()]
        ok &= err[0] < 1e-12 and err[1] < 1e-9 and err[2] < 1e-6
        print(f'{name:28s} {err[0]:9.1e} {err[1]:9.1e} {err[2]:9.1e}')
    r, _, log = run_lmp(z, pos, cell, 'cutoff 50.2 cn_cutoff 20.0 rcut3 25.0 three_body yes precision fp64', 'b')
    text = r.stdout + r.stderr + (open(log).read() if os.path.exists(log) else '')
    bad = r.returncode != 0 and 'rcut3' in text
    if not bad:
        print('  returncode', r.returncode, '|', text[-400:])
    ok &= bad
    print('rcut3 > cn_cutoff stops with an error:', bad)
    for x in os.listdir(HERE):
        if x.startswith('_') and x.split('.')[-1] in ('data', 'in', 'dump', 'log'):
            os.remove(os.path.join(HERE, x))
    print('LAMMPS ATM test:', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
