"""Write the Al slab + hydrocarbon test structure (1,002 atoms) as a LAMMPS data file.

Conventions: atom_style molecular, types 1 Al, 2 C, 3 H.
validate/ replicates this cell to reach 2,004, 4,008, 6,012, ... atoms.

Usage: python3 tools/make_lammps_data.py al_slab_hydrocarbon.data   (not part of examples/ any more)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'test'))
from structures import struct_interface  # noqa: E402

numbers, pos, cell, _ = struct_interface(True)
type_of = {13: 1, 6: 2, 1: 3}
mass = {1: 26.9815385, 2: 12.011, 3: 1.008}
with open(sys.argv[1], 'w', encoding='utf-8') as f:
    f.write('Al(100) slab + hydrocarbon chains + vacuum, test structure for pair d3/kang (types: 1 Al, 2 C, 3 H)\n\n')
    f.write(f'{len(numbers)} atoms\n3 atom types\n\n')
    f.write(f'0.0 {cell[0, 0]:.10f} xlo xhi\n0.0 {cell[1, 1]:.10f} ylo yhi\n0.0 {cell[2, 2]:.10f} zlo zhi\n\nMasses\n\n')
    for t in (1, 2, 3):
        f.write(f'{t} {mass[t]}\n')
    f.write('\nAtoms # molecular\n\n')
    for i, (z, p) in enumerate(zip(numbers, pos)):
        mol = 0 if z == 13 else 1
        f.write(f'{i + 1} {mol} {type_of[z]} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n')
print(f'wrote {sys.argv[1]}: {len(numbers)} atoms')
