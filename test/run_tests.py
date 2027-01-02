"""Check the cell-list D3 workers (CPU build of the GPU kernel bodies) against
simple-dftd3 (https://github.com/dftd3/simple-dftd3), an independent fp64 implementation.

Requirements:  pip install dftd3 numpy ;  g++
Usage:         python3 run_tests.py            (run from the test/ directory)

Everything is compared in atomic units (Hartree, Bohr) with the same Bohr radius
on both sides, so unit-conversion constants do not enter the comparison.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from dftd3.interface import DispersionModel, RationalDampingParam, ZeroDampingParam

from structures import struct_interface, struct_large_box, struct_triclinic_small

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'src')
EXE = os.path.join(HERE, 'test_cpu')                # production constants (dftd3 / SevenNet tables)
EXE_CODATA = os.path.join(HERE, 'test_cpu_codata')  # r0ab, rcov, r2r4 built the way simple-dftd3 builds them
CODATA_BOHR = '0.52917721090449243'                 # value used by simple-dftd3 (mctc-lib)
AU_TO_ANG = 0.52917726
RTHR, CNTHR = 9000.0, 1600.0          # Bohr^2, same as "pair_style d3 9000 1600"
# PBE parameters (must match src/d3_kang_funcpar.h)
PBE_BJ = dict(s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407)
PBE_ZERO = dict(s6=1.0, s8=0.722, rs6=1.217, rs8=1.0, alp=14.0)

def build_exe():
    cmd = ['g++', '-O2', '-fopenmp', '-I' + SRC, os.path.join(HERE, 'test_cpu.cpp')]
    subprocess.run(cmd + ['-o', EXE], check=True)
    subprocess.run(cmd + ['-DKANGD3_PARAM_AU_TO_ANG=' + CODATA_BOHR, '-DTEST_SDFTD3_CONSTANTS', '-o', EXE_CODATA], check=True)


# ---------------------------------------------------------------- runners
def reference(numbers, pos, cell, periodic, damping):
    # simple-dftd3 with mixed periodicity does not give the slab limit (checked: its result differs
    # from the fully periodic one even with 400 A of vacuum). A non-periodic direction is therefore
    # referenced by a fully periodic cell that is padded to 400 A along that direction.
    cell = cell.copy()
    for d in range(3):
        if not periodic[d]:
            cell[d, d] = 400.0
    model = DispersionModel(numbers, pos / AU_TO_ANG, lattice=cell / AU_TO_ANG, periodic=np.array([True, True, True]))
    model.set_realspace_cutoff(np.sqrt(RTHR), 0.0, np.sqrt(CNTHR))
    if damping in ('bjm', 'zerom'):
        from dftd3.interface import ModifiedRationalDampingParam, ModifiedZeroDampingParam
        par = (ModifiedRationalDampingParam if damping == 'bjm' else ModifiedZeroDampingParam)(method="pbe")
    elif damping == 'bj':
        par = RationalDampingParam(s9=0.0, **PBE_BJ)
    else:
        par = ZeroDampingParam(s9=0.0, **PBE_ZERO)
    res = model.get_dispersion(par, grad=True)
    return res['energy'], -res['gradient'], res['virial']


def run_kangd3_cpu(name, numbers, pos, cell, periodic, damping, prec, cell_width, exe=None, noev=False, atm_rthr3=None):
    env = dict(os.environ)
    if noev:
        env['KANGD3_TEST_NOEV'] = '1'
    else:
        env.pop('KANGD3_TEST_NOEV', None)
    if atm_rthr3 is not None:
        env['KANGD3_TEST_ATM'] = str(atm_rthr3)
    else:
        env.pop('KANGD3_TEST_ATM', None)
    with tempfile.TemporaryDirectory() as workdir:
        sfile = os.path.join(workdir, f'_{name}.txt')
        ofile = os.path.join(workdir, f'_{name}.out')
        with open(sfile, 'w', encoding='utf-8') as f:
            f.write(f'{len(numbers)}\n')
            for row in cell:
                f.write('%.16g %.16g %.16g\n' % tuple(row))
            f.write('%d %d %d\n' % tuple(periodic))
            for z, p in zip(numbers, pos):
                f.write('%d %.16g %.16g %.16g\n' % (z, *p))
        r = subprocess.run([exe or EXE, sfile, damping, 'pbe', prec, str(RTHR), str(CNTHR), str(cell_width), ofile],
                           check=True, capture_output=True, text=True, env=env)
        with open(ofile, encoding='utf-8') as f:
            e = float(f.readline())
            vir = np.array(f.readline().split(), dtype=float)
            rest = np.loadtxt(f, ndmin=2)
    return e, rest[:, :3], vir, r.stderr.strip()


def _nanmax(a, b):
    return float('nan') if (np.isnan(a) or np.isnan(b)) else max(a, b)


def main():
    build_exe()
    cases = [
        ('triclinic_small', struct_triclinic_small(), [8.0, 20.0, 1000.0]),
        ('interface_ppp', struct_interface(True), [10.0, 20.0, 45.0]),
        ('interface_ppf', struct_interface(False), [20.0]),
        ('large_box', struct_large_box(), [20.0, 47.0]),
    ]
    print('Columns: relative energy error, max force error / max force, max virial error / max virial.')
    print('"codata" = r0ab, rcov, r2r4 built like simple-dftd3 (CODATA Bohr radius, unrounded sources): strict check of the code;')
    print('"prod"   = production constants (original dftd3 radii, as in SevenNet).\n')
    print(f'{"case":16s} {"damp":5s} {"prec":5s} {"cellw":>6s} {"consts":>7s} {"E_ref (Ha)":>14s} {"dE/E":>9s} {"dF/Fmax":>9s} {"dW/Wmax":>9s}')
    worst = {}
    for name, (numbers, pos, cell, periodic), widths in cases:
        for damping in ('bj', 'zero', 'bjm', 'zerom'):
            e_ref, f_ref, sig_ref = reference(numbers, pos, cell, periodic, damping)
            # simple-dftd3 returns the strain derivative dE/d(eps); the LAMMPS virial is its negative
            w_ref = -np.array([sig_ref[0, 0], sig_ref[1, 1], sig_ref[2, 2], sig_ref[0, 1], sig_ref[0, 2], sig_ref[1, 2]])
            for prec in ('fp64', 'fp32'):
                for cw in widths:
                    for consts, exe in (('codata', EXE_CODATA), ('prod', EXE)):
                        e, f, w, info = run_kangd3_cpu(name, numbers, pos, cell, periodic, damping, prec, cw, exe)
                        err = [abs(e - e_ref) / abs(e_ref), np.abs(f - f_ref).max() / np.abs(f_ref).max(),
                               np.abs(w - w_ref).max() / np.abs(w_ref).max()]
                        key = (prec, consts)
                        worst[key] = [_nanmax(a, b) for a, b in zip(worst.get(key, [0.0, 0.0, 0.0]), err)]
                        print(f'{name:16s} {damping:5s} {prec:5s} {cw:6.0f} {consts:>7s} {e_ref:14.8f} {err[0]:9.1e} {err[1]:9.1e} {err[2]:9.1e}')
    # Replication check: a 2x2x1 supercell must give 4x the energy and virial and the same forces.
    numbers, pos, cell, periodic = struct_interface(True)
    e1, f1, w1, _ = run_kangd3_cpu('rep1', numbers, pos, cell, periodic, 'bj', 'fp64', 20.0)
    shifts = [i * cell[0] + j * cell[1] for i in range(2) for j in range(2)]
    pos4 = np.concatenate([pos + sh for sh in shifts])
    cell4 = cell * np.array([[2], [2], [1]])
    e4, f4, w4, info4 = run_kangd3_cpu('rep4', np.tile(numbers, 4), pos4, cell4, periodic, 'bj', 'fp64', 20.0)
    rep_err = [abs(e4 - 4 * e1) / abs(4 * e1), np.abs(f4 - np.tile(f1, (4, 1))).max() / np.abs(f1).max(),
               np.abs(w4 - 4 * w1).max() / np.abs(4 * w1).max()]
    ok_rep = bool(np.isfinite(rep_err).all() and max(rep_err) < 1e-10)
    print(f'\nreplication 2x2x1 ({4 * len(numbers)} atoms) vs 1x1x1: energy {rep_err[0]:.1e}, force {rep_err[1]:.1e}, '
          f'virial {rep_err[2]:.1e}  [{info4}]')

    # Forces-only check (energy = False): no energy/virial buffer (nullptr); forces must be identical.
    try:
        _, f_noev, _, _ = run_kangd3_cpu('noev', numbers, pos, cell, periodic, 'bj', 'fp64', 20.0, noev=True)
        noev_err = np.abs(f_noev - f1).max() / np.abs(f1).max()
    except subprocess.CalledProcessError as ex:
        noev_err = float('inf')
        print(ex.stderr)
    ok_noev = bool(np.isfinite(noev_err) and noev_err == 0.0)
    print(f'forces-only run (no energy/virial buffer) vs full run: max force difference {noev_err:.1e}')

    # Negative check: unknown damping name must exit non-zero (instead of falling back to bj).
    with tempfile.TemporaryDirectory() as workdir:
        sfile = os.path.join(workdir, '_bad.txt')
        ofile = os.path.join(workdir, '_bad.out')
        with open(sfile, 'w', encoding='utf-8') as f:
            f.write(f'{len(numbers)}\n')
            for row in cell:
                f.write('%.16g %.16g %.16g\n' % tuple(row))
            f.write('%d %d %d\n' % tuple(periodic))
            for z, p in zip(numbers, pos):
                f.write('%d %.16g %.16g %.16g\n' % (z, *p))
        bad_damp = subprocess.run([EXE, sfile, 'invalid_damp', 'pbe', 'fp64', str(RTHR), str(CNTHR), '20.0', ofile],
                                  capture_output=True, text=True)
    ok_bad_damp = bad_damp.returncode != 0 and 'unknown damping' in bad_damp.stderr
    print(f'unknown damping rejected by test_cpu: {"PASS" if ok_bad_damp else "FAIL"}')

    # High-CN FCC Al (a = 4.10 A -> CN ~ 8.0, p[1] ~ 1e-41 pre-fix): test_cpu asserts zero FP_SUBNORMAL stored in buffers.
    a_al = 4.10
    al_basis = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]], dtype=float)
    al_pos = np.array(
        [(b + np.array([ix, iy, iz])) * a_al for ix in range(2) for iy in range(2) for iz in range(2) for b in al_basis],
        dtype=float,
    )
    al_cell = np.eye(3, dtype=float) * (2.0 * a_al)
    al_nums = np.full(len(al_pos), 13, dtype=int)
    ok_subnormal = True
    for s_name, s_atm in (('fcc_al_subnormal_2b', None), ('fcc_al_subnormal_atm', CNTHR)):
        try:
            e_al, f_al, w_al, _ = run_kangd3_cpu(s_name, al_nums, al_pos, al_cell, (1, 1, 1), 'bj', 'fp32', 20.0, atm_rthr3=s_atm)
            if not (np.isfinite(e_al) and np.isfinite(f_al).all() and np.isfinite(w_al).all()):
                ok_subnormal = False
                print(f'{s_name}: non-finite output')
        except subprocess.CalledProcessError as ex:
            ok_subnormal = False
            print(f'{s_name}: {ex.stderr.strip()}')
    print(f'high-CN FCC Al (a=4.10 A) zero FP_SUBNORMAL buffer check (2B+ATM fp32): {"PASS" if ok_subnormal else "FAIL"}')

    print()
    for key in sorted(worst):
        print(f'worst {key[0]} {key[1]:6s}: energy {worst[key][0]:.1e}, force {worst[key][1]:.1e}, virial {worst[key][2]:.1e}')
    w64 = worst[('fp64', 'codata')]
    w32 = worst[('fp32', 'prod')]
    ok64 = w64[0] < 1e-10 and w64[1] < 1e-8 and w64[2] < 1e-9
    ok32 = w32[0] < 5e-6 and w32[1] < 5e-5 and w32[2] < 5e-6
    print('fp64 code check against simple-dftd3 (same constants):', 'PASS' if ok64 else 'FAIL')
    print('fp32 production build within single-precision tolerance:', 'PASS' if ok32 else 'FAIL')
    print('supercell replication consistency (fp64):', 'PASS' if ok_rep else 'FAIL')
    print('forces-only run (energy = False) gives the same forces:', 'PASS' if ok_noev else 'FAIL')
    print('high-CN FCC Al subnormal buffer flush (fp32 2B+ATM):', 'PASS' if ok_subnormal else 'FAIL')
    sys.exit(0 if (ok64 and ok32 and ok_rep and ok_noev and ok_bad_damp and ok_subnormal) else 1)


if __name__ == '__main__':
    main()
