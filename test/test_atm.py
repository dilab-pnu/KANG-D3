"""Check the three-body (ATM) term of the CPU build of the kernel bodies.

1. ATM energy, force and virial (= run with ATM minus run without) against simple-dftd3 (s9 = 1 minus s9 = 0).
2. Forces of the full run (two-body + ATM) against central finite differences of the energy.

Requirements:  pip install dftd3 numpy ;  g++
Usage:         python3 test_atm.py            (run from the test/ directory)
"""
import os
import subprocess
import sys

import numpy as np
from dftd3.interface import DispersionModel, RationalDampingParam, ZeroDampingParam

from structures import struct_triclinic_small
from run_tests import (AU_TO_ANG, CNTHR, EXE_CODATA, HERE, PBE_BJ, PBE_ZERO, RTHR, build_exe)

RTHR3 = CNTHR                                  # Bohr^2: 40 Bohr, the dftd3 default
rng = np.random.default_rng(7)


def struct_cluster():
    """Small Al/C/H cluster in a periodic 14 A box (mixed elements, few atoms)."""
    pos = rng.uniform(1.0, 13.0, (14, 3))
    numbers = np.array([13, 13, 13, 13, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1])
    return numbers, pos, np.diag([14.0, 14.0, 14.0]), [1, 1, 1]


def ref(numbers, pos, cell, damping, s9):
    model = DispersionModel(numbers, pos / AU_TO_ANG, lattice=cell / AU_TO_ANG, periodic=np.array([True] * 3))
    model.set_realspace_cutoff(np.sqrt(RTHR), np.sqrt(RTHR3), np.sqrt(CNTHR))
    par = (RationalDampingParam(s9=s9, **PBE_BJ) if damping == 'bj' else ZeroDampingParam(s9=s9, **PBE_ZERO))
    r = model.get_dispersion(par, grad=True)
    sig = r['virial']
    return r['energy'], -r['gradient'], -np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[0, 1], sig[0, 2], sig[1, 2]])


def ours(tag, numbers, pos, cell, damping, atm):
    sfile, ofile = os.path.join(HERE, f'_{tag}.txt'), os.path.join(HERE, f'_{tag}.out')
    with open(sfile, 'w') as f:
        f.write(f'{len(numbers)}\n')
        for row in cell:
            f.write('%.16g %.16g %.16g\n' % tuple(row))
        f.write('1 1 1\n')
        for z, p in zip(numbers, pos):
            f.write('%d %.16g %.16g %.16g\n' % (z, *p))
    env = {**os.environ}
    if atm:
        env['KANGD3_TEST_ATM'] = str(RTHR3)
    subprocess.run([EXE_CODATA, sfile, damping, 'pbe', 'fp64', str(RTHR), str(CNTHR), '20.0', ofile],
                   check=True, capture_output=True, text=True, env=env)
    with open(ofile) as f:
        e = float(f.readline())
        vir = np.array(f.readline().split(), dtype=float)
        rest = np.loadtxt(f, ndmin=2)
    os.remove(sfile)
    os.remove(ofile)
    return e, rest[:, :3], vir


def main():
    build_exe()
    ok = True
    print('ATM only (run with ATM minus run without) vs simple-dftd3 (s9 = 1 minus s9 = 0); atomic units')
    print(f'{"case":10s} {"damp":5s} {"E_atm (Ha)":>14s} {"dE/E":>9s} {"dF/Fmax":>9s} {"dW/Wmax":>9s}')
    cases = [('al32', struct_triclinic_small()), ('cluster', struct_cluster())]
    for name, (numbers, pos, cell, periodic) in cases:
        for damping in ('bj', 'zero'):
            e1, f1, w1 = ref(numbers, pos, cell, damping, 1.0)
            e0, f0, w0 = ref(numbers, pos, cell, damping, 0.0)
            e_ref, f_ref, w_ref = e1 - e0, f1 - f0, w1 - w0
            a, fa, wa = ours('a', numbers, pos, cell, damping, True)
            b, fb, wb = ours('b', numbers, pos, cell, damping, False)
            e, f, w = a - b, fa - fb, wa - wb
            err = [abs(e - e_ref) / abs(e_ref), np.abs(f - f_ref).max() / np.abs(f_ref).max(),
                   np.abs(w - w_ref).max() / np.abs(w_ref).max()]
            ok &= err[0] < 1e-9 and err[1] < 1e-7 and err[2] < 1e-8
            print(f'{name:10s} {damping:5s} {e_ref:14.8e} {err[0]:9.1e} {err[1]:9.1e} {err[2]:9.1e}')

    print('\nforces of the full run (two-body + ATM) vs central finite differences (cluster, fp64)')
    numbers, pos, cell, _ = struct_cluster()
    _, f_full, _ = ours('c', numbers, pos, cell, 'bj', True)
    h = 2.0e-4                                   # Angstrom
    worst = 0.0
    for i in (0, 4, 10):
        for k in range(3):
            pp, pm = pos.copy(), pos.copy()
            pp[i, k] += h
            pm[i, k] -= h
            ep = ours('p', numbers, pp, cell, 'bj', True)[0]
            em = ours('m', numbers, pm, cell, 'bj', True)[0]
            f_fd = -(ep - em) / (2 * h / AU_TO_ANG)        # Ha/Bohr
            worst = max(worst, abs(f_fd - f_full[i, k]) / np.abs(f_full).max())
    ok &= worst < 1e-6
    print(f'max |F_fd - F| / max|F| over 9 components: {worst:.1e}')
    print('\nATM test:', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
