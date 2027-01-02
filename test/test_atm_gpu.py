#!/usr/bin/env python3
"""GPU check of the three-body (ATM) term (python/kangd3, libkangd3.so) against simple-dftd3.

ATM-only = (run with atm) - (run without). Reference = simple-dftd3 with s9 = 1 minus s9 = 0.
Cutoffs: pair 50.2 A, CN and ATM 21.1670904 A (40 Bohr, the dftd3 default).
Also: determinism (two runs bit-identical), non-periodic cluster, fp32, and rcut3 < cn_cutoff.
Usage: PYTHONPATH=<repo>/python KANGD3_LIB=<libkangd3.so> python test_atm_gpu.py [dump.npz | --dump-off file.npz]
  dump.npz: save the results with atm off (to compare bitwise with another library build).
"""
import os
import sys

import numpy as np
from dftd3.interface import (
    DispersionModel,
    ModifiedRationalDampingParam,
    ModifiedZeroDampingParam,
    RationalDampingParam,
    ZeroDampingParam,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'python'))
from kangd3 import D3
from structures import struct_triclinic_small
from run_tests import PBE_BJ, PBE_ZERO

BOHR = 0.52917721090449243
HARTREE = 27.211386245988
CUT, RC = 50.2, 21.1670904
rng = np.random.default_rng(11)


def cluster(periodic):
    pos = rng.uniform(1.0, 13.0, (14, 3))
    z = np.array([13, 13, 13, 13, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1])
    return z, pos, np.diag([14.0] * 3), periodic


# D3M parameters matching src/d3_kang_funcpar_m.h
PBE_ZEROM = dict(s6=1.0, rs6=2.340218, s8=0.0, rs8=1.0, bet=0.129434, alp=14.0)
B2PLYP_ZEROM = dict(s6=0.64, rs6=1.313134, s8=0.717543, rs8=1.0, bet=0.016035, alp=14.0)
PBE_BJM = dict(s6=1.0, s8=0.35894, a1=0.012092, a2=5.938951)


def ref(z, pos, cell, pbc, damping, func, s9):
    kw = dict(lattice=cell / BOHR, periodic=np.array([pbc] * 3)) if pbc else {}
    m = DispersionModel(z, pos / BOHR, **kw)
    m.set_realspace_cutoff(CUT / BOHR, RC / BOHR, RC / BOHR)
    if damping == 'bj' and func == 'pbe':
        par = RationalDampingParam(s9=s9, **PBE_BJ)
    elif damping == 'zero' and func == 'pbe':
        par = ZeroDampingParam(s9=s9, **PBE_ZERO)
    elif damping == 'zerom' and func == 'pbe':
        par = ModifiedZeroDampingParam(s9=s9, **PBE_ZEROM)
    elif damping == 'zerom' and func == 'b2-plyp':
        par = ModifiedZeroDampingParam(s9=s9, **B2PLYP_ZEROM)
    elif damping == 'bjm' and func == 'pbe':
        par = ModifiedRationalDampingParam(s9=s9, **PBE_BJM)
    else:
        raise ValueError(f'unsupported ATM test pair: {damping}/{func}')
    r = m.get_dispersion(par, grad=True)
    sig = r['virial']
    vir = -np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[0, 1], sig[0, 2], sig[1, 2]]) * HARTREE if pbc else None
    return r['energy'] * HARTREE, -r['gradient'] * HARTREE / BOHR, vir


def run_kangd3_gpu(z, pos, cell, pbc, damping, func, prec, atm, rcut3=None, cn=RC):
    d = D3(damping=damping, functional=func, cutoff=CUT, cn_cutoff=cn, precision=prec, atm=atm, rcut3=rcut3)
    return d.compute(z, pos, cell, pbc)


def dump_off(path):
    z, pos, cell, pbc = struct_triclinic_small()
    r = run_kangd3_gpu(z, pos, cell, True, 'bj', 'pbe', 'fp64', False)
    np.savez(path, off_e=r['energy'], off_f=r['forces'], off_v=r['virial'])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--dump-off':
        if len(sys.argv) < 3:
            print('usage: test_atm_gpu.py --dump-off <file.npz>', file=sys.stderr)
            sys.exit(2)
        return dump_off(sys.argv[2])
    ok = True
    dump = {}
    print(f'{"case":9s} {"damp":6s} {"func":8s} {"prec":4s} {"E_atm (eV)":>13s} {"dE/E":>8s} {"dF/Fmax":>8s} {"dW/Wmax":>8s}')
    cases = [('al32', struct_triclinic_small()), ('cluster', cluster([1] * 3)), ('molecule', cluster(None))]
    pairs = [('bj', 'pbe'), ('zero', 'pbe'), ('zerom', 'pbe'), ('zerom', 'b2-plyp'), ('bjm', 'pbe')]
    for name, (z, pos, cell, pbc) in cases:
        pbc = bool(pbc and all(pbc)) if pbc is not None else False
        for damping, func in pairs:
            e1, f1, w1 = ref(z, pos, cell, pbc, damping, func, 1.0)
            e0, f0, w0 = ref(z, pos, cell, pbc, damping, func, 0.0)
            e_ref, f_ref = e1 - e0, f1 - f0
            dmp = 'original' if damping == 'zero' else damping
            for prec in ('fp64', 'fp32'):
                a = run_kangd3_gpu(z, pos, cell, pbc, dmp, func, prec, True)
                b = run_kangd3_gpu(z, pos, cell, pbc, dmp, func, prec, False)
                e, f = a['energy'] - b['energy'], a['forces'] - b['forces']
                err = [abs(e - e_ref) / abs(e_ref), np.abs(f - f_ref).max() / np.abs(f_ref).max(), 0.0]
                if pbc:
                    w, w_ref = a['virial'] - b['virial'], w1 - w0
                    err[2] = np.abs(w - w_ref).max() / np.abs(w_ref).max()
                tol = (2e-6, 2e-6, 2e-6) if prec == 'fp64' else (1e-5, 2e-4, 1e-5)   # fp64: 8e-7 = unit constants of the library vs dftd3
                ok &= all(x < t for x, t in zip(err, tol))
                print(f'{name:9s} {damping:6s} {func:8s} {prec:4s} {e_ref:13.6e} {err[0]:8.1e} {err[1]:8.1e} {err[2]:8.1e}')
                if name == 'al32' and damping == 'bj' and func == 'pbe' and prec == 'fp64':
                    dump['off_e'] = b['energy']; dump['off_f'] = b['forces']; dump['off_v'] = b['virial']

    z, pos, cell, pbc = struct_triclinic_small()
    print('\ndeterminism (two runs, fp64 and fp32)')
    for prec in ('fp64', 'fp32'):
        r1 = run_kangd3_gpu(z, pos, cell, True, 'bj', 'pbe', prec, True)
        r2 = run_kangd3_gpu(z, pos, cell, True, 'bj', 'pbe', prec, True)
        same = r1['energy'] == r2['energy'] and (r1['forces'] == r2['forces']).all() and (r1['virial'] == r2['virial']).all()
        ok &= bool(same)
        print(f'  {prec}: bit-identical = {same}')
        d_nf = D3(damping='bj', functional='pbe', cutoff=CUT, cn_cutoff=RC, precision=prec, kernel='block', atm=True)
        r_ev = d_nf.compute(z, pos, cell, True, energy=True)
        r_nf = d_nf.compute(z, pos, cell, True, energy=False)
        rel_nf = np.abs(r_nf['forces'] - r_ev['forces']).max() / np.abs(r_ev['forces']).max()
        tol_nf = 1e-12 if prec == 'fp64' else 1e-5
        f_eq = bool(rel_nf < tol_nf and np.isnan(r_nf['energy']) and np.isnan(r_nf['virial']).all())
        ok &= f_eq
        print(f'  {prec} forces-only vs energy=True: rel_dF={rel_nf:.1e} (ok={f_eq})')

    print('\nrcut3 = 10 A < cn_cutoff 21.17 A (fp64) vs simple-dftd3 with the same 3-body cutoff')
    m = DispersionModel(z, pos / BOHR, lattice=cell / BOHR, periodic=np.array([True] * 3))
    def eatm(s9):
        m.set_realspace_cutoff(CUT / BOHR, 10.0 / BOHR, RC / BOHR)
        return m.get_dispersion(RationalDampingParam(s9=s9, **PBE_BJ), grad=False)['energy'] * HARTREE
    e_ref = eatm(1.0) - eatm(0.0)
    e = run_kangd3_gpu(z, pos, cell, True, 'bj', 'pbe', 'fp64', True, rcut3=10.0)['energy'] - run_kangd3_gpu(z, pos, cell, True, 'bj', 'pbe', 'fp64', False)['energy']
    err = abs(e - e_ref) / abs(e_ref)
    ok &= err < 2e-6
    print(f'  E_atm {e:.8e} eV, rel. diff to dftd3 {err:.1e}')

    print('\nrcut3 > cn_cutoff must fail:', end=' ')
    try:
        run_kangd3_gpu(z, pos, cell, True, 'bj', 'pbe', 'fp64', True, rcut3=25.0)
        print('NO ERROR'); ok = False
    except Exception as ex:
        print('error as expected (%s)' % str(ex)[:60])
    if len(sys.argv) > 1:
        np.savez(sys.argv[1], **dump)
    print('\nGPU ATM test:', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
