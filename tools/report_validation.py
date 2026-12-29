"""Summarise a validate/run_validate.sh run directory (pure Python, no numpy).

Usage: python3 tools/report_validation.py RUN_DIR ENGINE      (ENGINE = mliap | sym)

Reads log_<pairfile>_<test>_<variant>.lammps and forces_<pairfile>_sp_<variant>.dat for the
variants ref (SevenNet d3, or d3/kang fp64), kang_fp32 and kang_fp64 (d3/kang) and prints
  - single point: differences in energy, forces and pressure tensor against ref
  - MD (NVE):     total-energy drift, potential-energy deviation from ref, timings
"""
import math
import os
import re
import sys

VARIANTS = ('ref', 'kang_fp32', 'kang_fp64')


def read_log(path):
    """Return (header, rows, loop_time, pair_time, kang_ms) of the last thermo block."""
    if not os.path.exists(path):
        return None
    header, rows, loop, pair, d3ms = None, [], None, None, None
    in_block = False
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            w = line.split()
            if not w:
                continue
            if w[0] == 'Step' and len(w) > 1:
                header, rows, in_block = w, [], True
                continue
            if line.startswith('Loop time of'):
                loop, in_block = float(w[3]), False
                continue
            if in_block and len(w) == len(header):
                try:
                    rows.append([float(x) for x in w])
                except ValueError:
                    pass
            if w[0] == 'Pair' and len(w) > 2 and w[1] == '|':
                pair = float(w[2])
            m = re.search(r'\(([\d.eE+-]+) ms per call\)', line)
            if m:
                d3ms = float(m.group(1))
    if header is None or not rows:
        return None
    return header, rows, loop, pair, d3ms


def read_forces(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        lines = f.read().split('\n')
    start = max(i for i, l in enumerate(lines) if l.startswith('ITEM: ATOMS')) + 1
    rows = [l.split() for l in lines[start:] if l.strip()]
    rows.sort(key=lambda r: int(r[0]))
    return [[float(r[2]), float(r[3]), float(r[4])] for r in rows]


def col(header, rows, name):
    k = header.index(name)
    return [r[k] for r in rows]


def single_point(run, pairfile, title):
    print(f'\n== Single point: {title} ==')
    data = {}
    for v in VARIANTS:
        log = read_log(f'{run}/log_{pairfile}_sp_{v}.lammps')
        frc = read_forces(f'{run}/forces_{pairfile}_sp_{v}.dat')
        if log and frc:
            h, rows, *_ = log
            data[v] = (rows[-1][h.index('PotEng')], [rows[-1][h.index(c)] for c in ('Pxx', 'Pyy', 'Pzz', 'Pxy', 'Pxz', 'Pyz')], frc)
        else:
            print(f'  {v}: no result (run failed or missing)')
    if 'ref' not in data:
        print('  reference (SevenNet d3) missing: cannot compare')
        return
    e0, p0, f0 = data['ref']
    n = len(f0)
    fmax = max(abs(x) for row in f0 for x in row)
    print(f'  ref: {n} atoms, E = {e0:.8f} eV, max|F| = {fmax:.6f} eV/A, max|P| = {max(abs(x) for x in p0):.4f} bar')
    print(f'  {"variant":10s} {"dE (eV)":>12s} {"dE/atom (eV)":>13s} {"max|dF| (eV/A)":>15s} {"rms dF (eV/A)":>14s} {"max|dP| (bar)":>14s}')
    for v in VARIANTS[1:]:
        if v not in data:
            continue
        e, p, f = data[v]
        d = [a - b for ra, rb in zip(f, f0) for a, b in zip(ra, rb)]
        print(f'  {v:10s} {e - e0:12.3e} {(e - e0) / n:13.3e} {max(abs(x) for x in d):15.3e} '
              f'{math.sqrt(sum(x * x for x in d) / len(d)):14.3e} {max(abs(a - b) for a, b in zip(p, p0)):14.3e}')


def md(run, engine):
    print(f'\n== NVE MD: {engine} + D3 ==')
    data = {}
    natoms = None
    for v in VARIANTS:
        log = read_log(f'{run}/log_{engine}_md_{v}.lammps')
        if log:
            data[v] = log
        else:
            print(f'  {v}: no result (run failed or missing)')
    sp = read_forces(f'{run}/forces_{engine}_sp_ref.dat') or read_forces(f'{run}/forces_d3only_sp_ref.dat')
    natoms = len(sp) if sp else None
    if not data:
        return
    any_log = next(iter(data.values()))
    steps = col(any_log[0], any_log[1], 'Step')
    times = col(any_log[0], any_log[1], 'Time')
    nsteps = int(steps[-1] - steps[0])
    dt_fs = 1000.0 * (times[-1] - times[0]) / max(nsteps, 1)
    print(f'  {nsteps} steps, timestep {dt_fs:.3f} fs, {natoms} atoms')
    print(f'  {"variant":10s} {"Etot drift (eV)":>16s} {"drift/atom/ps (eV)":>19s} {"Etot std (eV)":>14s} '
          f'{"max|PE-PE_ref| (eV)":>20s} {"final T (K)":>12s} {"loop (s)":>9s} {"Pair (s)":>9s} {"steps/s":>8s} {"d3/kang ms/call":>16s}')
    pe_ref = col(data['ref'][0], data['ref'][1], 'PotEng') if 'ref' in data else None
    for v in VARIANTS:
        if v not in data:
            continue
        h, rows, loop, pair, d3ms = data[v]
        et = col(h, rows, 'TotEng')
        pe = col(h, rows, 'PotEng')
        drift = et[-1] - et[0]
        mean = sum(et) / len(et)
        std = math.sqrt(sum((x - mean) ** 2 for x in et) / len(et))
        ps = (times[-1] - times[0])
        per = drift / natoms / ps if natoms and ps > 0 else float('nan')
        dpe = max(abs(a - b) for a, b in zip(pe, pe_ref)) if (pe_ref and len(pe_ref) == len(pe)) else float('nan')
        tfin = col(h, rows, 'Temp')[-1]
        sps = nsteps / loop if loop else float('nan')
        print(f'  {v:10s} {drift:16.6e} {per:19.3e} {std:14.3e} {dpe:20.3e} {tfin:12.3f} '
              f'{loop if loop is not None else float("nan"):9.2f} {pair if pair is not None else float("nan"):9.2f} {sps:8.2f} '
              f'{("%.3f" % d3ms) if d3ms is not None else "-":>16s}')
    print('  Pair = time of all pair styles (MLIP + D3) from the LAMMPS timing breakdown;')
    print('  d3/kang ms/call = time of d3/kang alone, from its own timer.')


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    run, engine = sys.argv[1], sys.argv[2]
    info = f'{run}/info.txt'
    if os.path.exists(info):
        with open(info, encoding='utf-8') as f:
            print(f.read().rstrip())
    single_point(run, 'd3only', 'D3 alone')
    single_point(run, engine, f'{engine} + D3')
    md(run, engine)


if __name__ == '__main__':
    main()
