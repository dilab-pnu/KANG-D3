#!/usr/bin/env python3
"""GPU check of all damping variants of kangd3 (python/kangd3, libkangd3.so) against simple-dftd3.

For every damping (zero = "original", bj, zerom, bjm) and every functional that exists for it, a rattled
fcc Al cell (3 x 3 x 3, 108 atoms) is evaluated by kangd3 (fp32 and fp64) and by simple-dftd3, whose
damping parameters are loaded from its own database (method name), so this also checks the parameter tables
of src/d3_kang_funcpar*.h. Two-body only, cutoffs 50.2 / 20.0 A.
Run with PYTHONPATH=<repo>/python (and KANGD3_LIB=<libkangd3.so> if it is not next to the package).
"""
import os
import sys

import numpy as np
from dftd3.interface import (DispersionModel, ModifiedRationalDampingParam, ModifiedZeroDampingParam,
                             RationalDampingParam, ZeroDampingParam)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'python'))
from kangd3 import D3

BOHR = 0.52917721090449243
HARTREE = 27.211386245988
CUT, CNCUT = 50.2, 20.0

# our name -> candidate simple-dftd3 method names
FUNCS = {
    'pbe': ['pbe'], 'pbe0': ['pbe0'], 'b3-lyp': ['b3lyp', 'b3-lyp'], 'b-lyp': ['blyp', 'b-lyp'],
    'b-p': ['bp', 'bp86', 'b-p'], 'b97-d': ['b97d', 'b97-d'], 'b2-plyp': ['b2plyp', 'b2-plyp'],
    'lc-wpbe': ['lcwpbe', 'lc-wpbe', 'wb97x'],
}
KINDS = {'original': ZeroDampingParam, 'bj': RationalDampingParam,
         'zerom': ModifiedZeroDampingParam, 'bjm': ModifiedRationalDampingParam}
MODIFIED = ('zerom', 'bjm')


def structure():
    a = 4.05
    base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * a
    pos = np.array([base + a * np.array([i, j, k]) for i in range(3) for j in range(3) for k in range(3)]).reshape(-1, 3)
    pos = pos + np.random.default_rng(3).normal(scale=0.12, size=pos.shape)
    return np.full(len(pos), 13), pos, np.eye(3) * 3 * a


def reference(kind, funcs, numbers, pos, cell):
    last = None
    for name in funcs:
        try:
            par = KINDS[kind](method=name)
            break
        except Exception as e:      # unknown method name for this damping
            last = e
    else:
        return None, str(last)
    model = DispersionModel(numbers, pos / BOHR, lattice=cell / BOHR, periodic=np.array([True] * 3))
    model.set_realspace_cutoff(CUT / BOHR, 0.0, CNCUT / BOHR)
    res = model.get_dispersion(par, grad=True)
    return (res['energy'] * HARTREE, -res['gradient'] * HARTREE / BOHR), name


def _nanmax(a, b):
    return float('nan') if (np.isnan(a) or np.isnan(b)) else max(a, b)


def main():
    numbers, pos, cell = structure()
    n = len(numbers)
    print(f'{n} atoms, cutoffs {CUT} / {CNCUT} A. dE per atom (eV), max |dF| (eV/A) against simple-dftd3\n')
    print(f'{"damping":9s} {"functional":9s} {"sdftd3 name":11s} {"E (eV)":>12s} {"fp64 dE/at":>11s} {"fp64 dF":>9s} {"fp32 dE/at":>11s} {"fp32 dF":>9s}')
    worst = {}
    ok = True
    checked = 0
    for kind in KINDS:
        for fn, names in FUNCS.items():
            ref, used = reference(kind, names, numbers, pos, cell)
            if ref is None:
                print(f'{kind:9s} {fn:9s} {"-":11s} reference unavailable: {used[:60]}')
                continue
            out = []
            for prec in ('fp64', 'fp32'):
                try:
                    d3 = D3(damping=kind, functional=fn, cutoff=CUT, cn_cutoff=CNCUT, precision=prec)
                    r = d3.compute(numbers, pos, cell, pbc=True)
                    out += [abs(r['energy'] - ref[0]) / n, np.abs(r['forces'] - ref[1]).max()]
                except Exception as e:
                    out += [float('nan'), float('nan')]
                    ok = False
                    print(f'   {kind} {fn} {prec}: {e}')
            print(f'{kind:9s} {fn:9s} {used:11s} {ref[0]:12.6f} {out[0]:11.1e} {out[1]:9.1e} {out[2]:11.1e} {out[3]:9.1e}')
            checked += 1
            if not np.isfinite(out).all():
                ok = False
            elif not (out[0] < 1e-5 and out[1] < 1e-3 and out[2] < 5e-5 and out[3] < 2e-3):
                ok = False
            worst[kind] = _nanmax(worst.get(kind, 0.0), out[1])
    ok &= checked > 0
    print('\nworst fp64 max |dF| per damping (eV/A):', {k: f'{v:.1e}' for k, v in worst.items()})
    print('GPU damping test:', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
