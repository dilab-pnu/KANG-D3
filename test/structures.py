"""Test structures shared by run_tests.py and tools/make_lammps_data.py (positions in Angstrom)."""
import numpy as np

rng = np.random.default_rng(20261112)


def fcc_al(nx, ny, nz, a=4.05):
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]) * a
    pos = [base + np.array([i, j, k]) * a for i in range(nx) for j in range(ny) for k in range(nz)]
    return np.concatenate(pos)


def struct_triclinic_small():
    """32 Al atoms, tilted cell much smaller than both cutoffs (many periodic images)."""
    cell = np.array([[8.1, 0, 0], [1.2, 8.1, 0], [0.7, -0.9, 8.1]])
    frac = fcc_al(2, 2, 2) / 8.1
    pos = frac @ cell + rng.normal(0, 0.08, (32, 3))
    return np.full(32, 13), pos, cell, [1, 1, 1]


def struct_interface(periodic_z=True):
    """Al slab + hydrocarbon chains + vacuum, Al/C/H (about 1100 atoms)."""
    a = 4.05
    al = fcc_al(6, 6, 3, a)
    al += rng.normal(0, 0.05, al.shape)
    L = 6 * a
    numbers, pos = [13] * len(al), [al]
    nC = int(L // 1.27)
    for layer in range(2):
        for row in range(5):
            y0 = 2.0 + row * 4.6
            z0 = 3 * a + 3.2 + layer * 4.3
            for ic in range(nC):
                x = 0.3 + ic * 1.27
                zc = z0 + (0.43 if ic % 2 else -0.43)
                pos.append([[x, y0, zc]])
                numbers.append(6)
                sgn = 1 if ic % 2 else -1
                pos.append([[x, y0 + 0.89, zc + sgn * 0.63], [x, y0 - 0.89, zc + sgn * 0.63]])
                numbers += [1, 1]
    pos = np.concatenate(pos)
    pos[len(al):] += rng.normal(0, 0.03, pos[len(al):].shape)
    cell = np.diag([L, L, 60.0])
    return np.array(numbers), pos, cell, [1, 1, 1 if periodic_z else 0]


def struct_large_box():
    """Sparse random Al/C/H atoms in a box larger than twice the dispersion cutoff."""
    L, n = 110.0, 2500
    pts = []
    grid = {}
    while len(pts) < n:
        p = rng.uniform(0, L, 3)
        key = tuple((p // 2.0).astype(int))
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for q in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), []):
                        if np.sum((p - q) ** 2) < 1.6 ** 2:
                            ok = False
        if ok:
            grid.setdefault(key, []).append(p)
            pts.append(p)
    numbers = rng.choice([13, 6, 1], size=n, p=[0.3, 0.3, 0.4])
    return numbers, np.array(pts), np.diag([L, L, L]), [1, 1, 1]
