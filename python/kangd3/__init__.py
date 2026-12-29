"""KANG-D3 from Python: the same GPU DFT-D3 code as LAMMPS pair_style d3/kang.

    from kangd3 import D3
    d3 = D3(damping="bj", functional="pbe")                 # cutoffs 50.2 / 20.0 A (VASP)
    res = d3.compute(numbers, positions, cell, pbc)          # Angstrom in
    res["energy"], res["forces"], res["virial"], res["stress"]   # eV, eV/A, eV, eV/A^3
    # Zero-copy PyTorch CUDA path (no host round-trip for GPU positions/forces):
    # res_gpu = d3.compute_torch(numbers_gpu, positions_gpu, cell, pbc)

    from kangd3 import KangD3Calculator                      # ASE calculator
    atoms.calc = KangD3Calculator(functional="pbe")

The shared library libkangd3.so is looked up in $KANGD3_LIB, next to this file, then on the
system library path. Build it with:  cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=89
&& cmake --build build-lib

GNU General Public License version 2. Author: Huiyeol Lee, polar2251@pusan.ac.kr
"""

import ctypes
import os
import sys
import weakref
from pathlib import Path

import numpy as np

__version__ = "0.2.0"
__all__ = ["D3", "KangD3Calculator", "load_library", "__version__"]

_KERNELS = {"thread": 0, "block": 1, "auto": 2}
_DEV_POS_FP32 = 1 << 0
_DEV_FORCE_FP32 = 1 << 1
_DEV_ACCUMULATE = 1 << 2
_DEV_TYPE_1BASED = 1 << 3
_DEV_EV_ON_DEVICE = 1 << 4
_DEV_SYNC_CHECK = 1 << 5
_lib = None


def _configure_lib(lib):
    """Attach ctypes argtypes and restypes to a loaded libkangd3 handle."""
    P = ctypes.c_void_p
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")

    class _OptDP:
        @staticmethod
        def from_param(obj):
            return None if obj is None else dp.from_param(obj)

    lib.kangd3_new.restype = P
    lib.kangd3_free.argtypes = [P]
    lib.kangd3_error.restype = ctypes.c_char_p
    lib.kangd3_error.argtypes = [P]
    lib.kangd3_set_method.argtypes = [P, ctypes.c_char_p, ctypes.c_char_p]
    lib.kangd3_set_cutoffs.argtypes = [P, ctypes.c_double, ctypes.c_double]
    lib.kangd3_set_options.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]
    lib.kangd3_set_tuning.argtypes = [P, ctypes.c_int, ctypes.c_int]
    lib.kangd3_set_timing.argtypes = [P, ctypes.c_int]
    if hasattr(lib, "kangd3_set_atm"):
        lib.kangd3_set_atm.argtypes = [P, ctypes.c_int, ctypes.c_double]
        lib.kangd3_set_atm.restype = ctypes.c_int
    lib.kangd3_set_elements.argtypes = [P, ctypes.c_int, ip]
    lib.kangd3_compute.argtypes = [
        P,
        ctypes.c_int,
        dp,
        ip,
        dp,
        dp,
        ip,
        ctypes.POINTER(ctypes.c_double),
        _OptDP,
        _OptDP,
        _OptDP,
    ]
    if hasattr(lib, "kangd3_compute_device"):
        lib.kangd3_compute_device.argtypes = [
            P,
            ctypes.c_int,
            P,
            ctypes.c_int,
            ctypes.c_int,
            P,
            dp,
            dp,
            ip,
            P,
            P,
            ctypes.c_int,
            ctypes.c_int,
            P,
            P,
            P,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            P,
        ]
        lib.kangd3_compute_device.restype = ctypes.c_int
    lib.kangd3_threads_per_atom.argtypes = [P]
    if hasattr(lib, "kangd3_set_energy"):
        lib.kangd3_set_energy.argtypes = [P, ctypes.c_int]
    if hasattr(lib, "kangd3_tuning"):  # older libraries do not have it
        lib.kangd3_tuning.argtypes = [P]
        lib.kangd3_tuning.restype = ctypes.c_int
    if hasattr(lib, "kangd3_cell_width"):
        lib.kangd3_cell_width.argtypes = [P]
        lib.kangd3_cell_width.restype = ctypes.c_double
    if hasattr(lib, "kangd3_prune"):
        lib.kangd3_prune.argtypes = [P]
        lib.kangd3_prune.restype = ctypes.c_int
    if hasattr(lib, "kangd3_vdw_cap"):
        lib.kangd3_vdw_cap.argtypes = [P]
        lib.kangd3_vdw_cap.restype = ctypes.c_int
    if hasattr(lib, "kangd3_unique_elements"):
        lib.kangd3_unique_elements.argtypes = [P]
        lib.kangd3_unique_elements.restype = ctypes.c_int
    if hasattr(lib, "kangd3_offsets_gen"):
        lib.kangd3_offsets_gen.argtypes = [P]
        lib.kangd3_offsets_gen.restype = ctypes.c_long
    lib.kangd3_timing.argtypes = [P, dp]
    lib.kangd3_timing.restype = ctypes.c_long
    if hasattr(lib, "kangd3_timing_atm"):
        lib.kangd3_timing_atm.argtypes = [P]
        lib.kangd3_timing_atm.restype = ctypes.c_double
    for f in (
        "kangd3_set_method",
        "kangd3_set_cutoffs",
        "kangd3_set_options",
        "kangd3_set_tuning",
        "kangd3_set_timing",
        "kangd3_set_elements",
        "kangd3_compute",
    ):
        getattr(lib, f).restype = ctypes.c_int
    return lib


def _platform_lib_names():
    if sys.platform == "darwin":
        return ("libkangd3.dylib",)
    if sys.platform == "win32":
        return ("kangd3.dll", "libkangd3.dll")
    return ("libkangd3.so",)


def load_library(path=None):
    """Load libkangd3 shared library (explicit path, or $KANGD3_LIB / this package directory / system path)."""
    global _lib
    if path is not None:
        return _configure_lib(ctypes.CDLL(os.fspath(path)))
    env_lib = os.environ.get("KANGD3_LIB")
    if env_lib:
        try:
            return _configure_lib(ctypes.CDLL(env_lib))
        except OSError as e:
            raise OSError(f"Failed to load library from KANGD3_LIB={env_lib!r}: {e}") from e
    if _lib is not None:
        return _lib
    lib_names = _platform_lib_names()
    candidates = [*(str(Path(__file__).with_name(n)) for n in lib_names), *lib_names]
    errors = []
    for c in candidates:
        if not c:
            continue
        try:
            lib = _configure_lib(ctypes.CDLL(c))
            break
        except OSError as e:
            errors.append(f"{c}: {e}")
    else:
        raise OSError(
            f"{lib_names[0]} not found; build it with cmake -S lib -B build-lib "
            "-D CMAKE_CUDA_ARCHITECTURES=<arch> or set KANGD3_LIB.\n" + "\n".join(errors)
        )
    _lib = lib
    return lib


def _parse_bool(val, name):
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("on", "yes", "true", "1"):
            return True
        if s in ("off", "no", "false", "0"):
            return False
    raise ValueError(f"{name} must be bool, 0/1, or 'on'/'off', got {val!r}")


def _parse_prune(prune):
    if prune == "auto":
        return 2
    if isinstance(prune, (bool, np.bool_)):
        return int(prune)
    if isinstance(prune, (int, np.integer)) and prune in (0, 1):
        return int(prune)
    if isinstance(prune, str):
        val = prune.strip().lower()
        if val in ("on", "yes", "true"):
            return 1
        if val in ("off", "no", "false"):
            return 0
    raise ValueError(f"prune must be 'auto', bool, or 'on'/'off', got {prune!r}")


class D3:
    """DFT-D3 (two-body and optional three-body ATM) on the GPU.

    damping: "bj", "original" (zero damping), "bjm" or "zerom" (modified damping, D3M); functional: e.g. "pbe";
    cutoff, cn_cutoff: Angstrom (defaults 50.2 and 20.0 as in VASP);
    precision: "fp32" or "fp64"; kernel: "auto", "block" or "thread";
    threads_per_atom: 0 (from kernel) or 1, 2, ..., 512; device: "gpu" or "cpu" (same code on
    the host, slow, for checks); timing: accumulate per-stage times (see .timing());
    prune: skip neighbor cells out of range of each atom ("auto" by default: on unless autotuned off);
    fast_math: BJ pair term without sqrt (results change in the last digits, True by default);
    atm: add the three-body (ATM) term, s9 = 1, with cutoff rcut3 (Angstrom, default min(21.1670904, cn_cutoff), i.e. 20.0 at default cn_cutoff, must not exceed cn_cutoff).
    """

    def __init__(
        self,
        damping="bj",
        functional="pbe",
        cutoff=50.2,
        cn_cutoff=20.0,
        precision="fp32",
        kernel="auto",
        threads_per_atom=0,
        cell_width=0.0,
        device="gpu",
        timing=False,
        library=None,
        prune="auto",
        fast_math=True,
        atm=False,
        rcut3=None,
    ):
        if not isinstance(damping, str) or not isinstance(functional, str):
            raise ValueError("damping and functional must be strings")
        if precision not in ("fp32", "fp64"):
            raise ValueError("precision must be fp32 or fp64")
        if kernel not in _KERNELS:
            raise ValueError("kernel must be auto, block or thread")
        if device not in ("gpu", "cpu"):
            raise ValueError("device must be gpu or cpu")
        if not isinstance(threads_per_atom, (int, np.integer)) or isinstance(threads_per_atom, (bool, np.bool_)):
            raise ValueError(f"threads_per_atom must be an integer (0 or 1..512), got {threads_per_atom!r}")
        tpa = int(threads_per_atom)
        prune_code = _parse_prune(prune)
        fast_math_on = _parse_bool(fast_math, "fast_math")
        timing_on = _parse_bool(timing, "timing")
        atm_on = _parse_bool(atm, "atm")
        if rcut3 is not None:
            if not atm_on:
                raise ValueError("rcut3 cannot be set when atm=False")
            r3 = float(rcut3)
            if not np.isfinite(r3) or r3 <= 0.0:
                raise ValueError("rcut3 must be finite and positive")
            if r3 > float(cn_cutoff) * (1.0 + 1e-12):
                raise ValueError(f"rcut3 ({r3}) must not exceed cn_cutoff ({cn_cutoff})")
            if r3 > float(cn_cutoff):
                r3 = float(cn_cutoff)
        else:
            r3 = 0.0
        self._h = None
        self._init_kwargs = dict(
            damping=damping,
            functional=functional,
            cutoff=cutoff,
            cn_cutoff=cn_cutoff,
            precision=precision,
            kernel=kernel,
            threads_per_atom=tpa,
            cell_width=cell_width,
            device=device,
            timing=timing_on,
            library=library,
            prune=prune,
            fast_math=fast_math_on,
            atm=atm_on,
            rcut3=rcut3,
        )
        self._lib = load_library(library)
        if atm_on and not hasattr(self._lib, "kangd3_set_atm"):
            raise RuntimeError("loaded libkangd3 library is too old for atm=True")
        self._h = self._lib.kangd3_new()
        if not self._h:
            raise MemoryError("kangd3_new failed")
        self._check(self._lib.kangd3_set_method(self._h, damping.lower().encode(), functional.lower().encode()))
        self._check(self._lib.kangd3_set_cutoffs(self._h, float(cutoff), float(cn_cutoff)))
        self._check(
            self._lib.kangd3_set_options(
                self._h, int(precision == "fp64"), _KERNELS[kernel], tpa, float(cell_width), int(device == "gpu")
            )
        )
        self._check(self._lib.kangd3_set_tuning(self._h, prune_code, int(fast_math_on)))
        self._check(self._lib.kangd3_set_timing(self._h, int(timing_on)))
        if atm_on:
            self._check(self._lib.kangd3_set_atm(self._h, 1, r3))
        self._elements = None
        self._type_of = None
        self._lut = None
        self._elements_locked = False
        self._torch_lut_cache = {}
        self._torch_num_cache = None
        self._torch_voigt_idx_cache = {}

    def __copy__(self):
        clone = D3(**self._init_kwargs)
        if not getattr(self, "_energy_on", True):
            if not hasattr(clone._lib, "kangd3_set_energy"):
                raise RuntimeError("loaded libkangd3 library is too old for energy=False")
            clone._check(clone._lib.kangd3_set_energy(clone._h, 0))
            clone._energy_on = False
        return clone

    def __deepcopy__(self, memo):
        return self.__copy__()

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self._lib.kangd3_free(h)
            self._h = None

    def _check(self, rc):
        if rc != 0:
            err = self._lib.kangd3_error(self._h)
            raise RuntimeError(err.decode() if err else f"kangd3 error ({rc})")

    def _types(self, numbers):
        raw = np.asarray(numbers)
        if raw.ndim != 1:
            raise ValueError(f"numbers must be a 1D array of atomic numbers, got shape {raw.shape}")
        if len(raw) == 0:
            return np.empty(0, dtype=np.int32)
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"atomic numbers must be integers, got dtype {raw.dtype}")
        zmin = int(raw.min())
        zmax = int(raw.max())
        if zmin < 1 or zmax > 94:
            raise ValueError(f"atomic number outside 1..94 ({zmin}..{zmax})")
        counts = np.bincount(raw, minlength=zmax + 1)
        elems = tuple(np.flatnonzero(counts).tolist())
        if elems != self._elements:
            self._check(self._lib.kangd3_set_elements(self._h, len(elems), np.asarray(elems, dtype=np.int32)))
            self._elements = elems
            self._type_of = {z: i for i, z in enumerate(elems)}
            lut = np.full(95, -1, dtype=np.int32)
            for z, i in self._type_of.items():
                lut[z] = i
            self._lut = lut
            self._elements_locked = False
            self._torch_lut_cache.clear()
            self._torch_num_cache = None
        lut = self._lut
        if lut is None:
            raise RuntimeError("element LUT not initialized")
        return np.ascontiguousarray(lut[raw], dtype=np.int32)

    def set_elements(self, unique_numbers):
        """Pre-register allowed atomic numbers (1..94) to avoid first-call D2H in compute_torch."""
        raw = np.asarray(unique_numbers)
        if raw.ndim != 1 or len(raw) == 0:
            raise ValueError(f"unique_numbers must be a non-empty 1D sequence, got shape {raw.shape}")
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"atomic numbers must be integers, got dtype {raw.dtype}")
        zmin, zmax = int(raw.min()), int(raw.max())
        if zmin < 1 or zmax > 94:
            raise ValueError(f"atomic number outside 1..94 ({zmin}..{zmax})")
        elems = tuple(dict.fromkeys(int(z) for z in raw.tolist()))
        self._check(self._lib.kangd3_set_elements(self._h, len(elems), np.asarray(elems, dtype=np.int32)))
        self._elements = elems
        self._type_of = {z: i for i, z in enumerate(elems)}
        lut = np.full(95, -1, dtype=np.int32)
        for z, i in self._type_of.items():
            lut[z] = i
        self._lut = lut
        self._elements_locked = True
        self._torch_lut_cache.clear()
        self._torch_num_cache = None
        return self

    @staticmethod
    def _box_device(cell, pbc):
        """Compute (lattice, origin, pbc) on host without touching GPU atom positions."""
        pbc_arr = np.asarray(pbc)
        if pbc_arr.ndim == 0:
            pbc_vals = np.repeat(pbc_arr.reshape(1), 3)
        elif pbc_arr.shape == (3,):
            pbc_vals = pbc_arr
        else:
            raise ValueError(f"pbc must be a bool or sequence of length 3, got shape {pbc_arr.shape}")
        if pbc_vals.dtype == np.bool_:
            pbcv = pbc_vals.copy()
        elif np.issubdtype(pbc_vals.dtype, np.integer) and np.all((pbc_vals == 0) | (pbc_vals == 1)):
            pbcv = pbc_vals.astype(bool)
        else:
            raise ValueError(f"pbc flags must be booleans or 0/1 integers, got {pbc_arr!r}")
        if cell is None:
            lat = np.zeros((3, 3), dtype=np.float64)
        else:
            lat = np.array(cell, dtype=np.float64)
            if lat.shape != (3, 3):
                raise ValueError(f"cell must have shape (3, 3), got {lat.shape}")
            if not np.isfinite(lat).all():
                raise ValueError("cell must contain only finite values")
        if pbcv.any() and not pbcv.all():
            per_idx = [d for d in range(3) if pbcv[d]]
            non_idx = [d for d in range(3) if not pbcv[d]]
            if any(np.linalg.norm(lat[d]) < 1e-8 for d in non_idx):
                if len(per_idx) == 2:
                    nrm = np.cross(lat[per_idx[0]], lat[per_idx[1]])
                    nlen = np.linalg.norm(nrm)
                    if nlen >= 1e-8 and np.linalg.norm(lat[non_idx[0]]) < 1e-8:
                        lat[non_idx[0]] = nrm / nlen
                elif len(per_idx) == 1:
                    v0 = lat[per_idx[0]]
                    v0n = np.linalg.norm(v0)
                    if v0n >= 1e-8:
                        a0, a1 = non_idx
                        n0 = np.linalg.norm(lat[a0]) < 1e-8
                        n1 = np.linalg.norm(lat[a1]) < 1e-8
                        if n0 and n1:
                            e0 = v0 / v0n
                            trial = np.eye(3)[int(np.argmin(np.abs(e0)))]
                            e1 = np.cross(e0, trial)
                            e1 /= np.linalg.norm(e1)
                            lat[a0] = e1
                            lat[a1] = np.cross(e0, e1)
                        elif n0 != n1:
                            a_mis = a0 if n0 else a1
                            a_sup = a1 if n0 else a0
                            cross_v = np.cross(v0, lat[a_sup])
                            cn = np.linalg.norm(cross_v)
                            if cn >= 1e-8:
                                lat[a_mis] = cross_v / cn
        if abs(np.linalg.det(lat)) < 1e-8:
            if pbcv.any():
                raise ValueError("a periodic system needs a cell with non-zero volume")
            return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), pbcv
        return lat, np.zeros(3, dtype=np.float64), pbcv

    @staticmethod
    def _box(positions, cell, pbc):
        """Lattice rows and origin. Non-periodic directions are stretched so that all atoms lie
        inside the box (the cell list assumes this); a missing cell for a fully non-periodic
        system becomes an orthogonal bounding box."""
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"positions must have shape (n, 3), got {pos.shape}")
        if not np.isfinite(pos).all():
            raise ValueError("positions must contain only finite values")
        pbc_arr = np.asarray(pbc)
        if pbc_arr.ndim == 0:
            pbc_vals = np.repeat(pbc_arr.reshape(1), 3)
        elif pbc_arr.shape == (3,):
            pbc_vals = pbc_arr
        else:
            raise ValueError(f"pbc must be a bool or sequence of length 3, got shape {pbc_arr.shape}")
        if pbc_vals.dtype == np.bool_:
            pbc = pbc_vals.copy()
        elif np.issubdtype(pbc_vals.dtype, np.integer) and np.all((pbc_vals == 0) | (pbc_vals == 1)):
            pbc = pbc_vals.astype(bool)
        else:
            raise ValueError(f"pbc flags must be booleans or 0/1 integers, got {pbc_arr!r}")
        if cell is None:
            lat = np.zeros((3, 3), dtype=np.float64)
        else:
            lat = np.array(cell, dtype=np.float64)
            if lat.shape != (3, 3):
                raise ValueError(f"cell must have shape (3, 3), got {lat.shape}")
            if not np.isfinite(lat).all():
                raise ValueError("cell must contain only finite values")
        if pbc.any() and not pbc.all():
            per_idx = [d for d in range(3) if pbc[d]]
            non_idx = [d for d in range(3) if not pbc[d]]
            if any(np.linalg.norm(lat[d]) < 1e-8 for d in non_idx):
                if len(per_idx) == 2:
                    nrm = np.cross(lat[per_idx[0]], lat[per_idx[1]])
                    nlen = np.linalg.norm(nrm)
                    if nlen >= 1e-8 and np.linalg.norm(lat[non_idx[0]]) < 1e-8:
                        lat[non_idx[0]] = nrm / nlen
                elif len(per_idx) == 1:
                    v0 = lat[per_idx[0]]
                    v0n = np.linalg.norm(v0)
                    if v0n >= 1e-8:
                        a0, a1 = non_idx
                        n0 = np.linalg.norm(lat[a0]) < 1e-8
                        n1 = np.linalg.norm(lat[a1]) < 1e-8
                        if n0 and n1:
                            e0 = v0 / v0n
                            trial = np.eye(3)[int(np.argmin(np.abs(e0)))]
                            e1 = np.cross(e0, trial)
                            e1 /= np.linalg.norm(e1)
                            lat[a0] = e1
                            lat[a1] = np.cross(e0, e1)
                        elif n0 != n1:
                            a_mis = a0 if n0 else a1
                            a_sup = a1 if n0 else a0
                            cross_v = np.cross(v0, lat[a_sup])
                            cn = np.linalg.norm(cross_v)
                            if cn >= 1e-8:
                                lat[a_mis] = cross_v / cn
        margin = 1.0
        if abs(np.linalg.det(lat)) < 1e-8:
            if pbc.any():
                raise ValueError("a periodic system needs a cell with non-zero volume")
            if len(pos) == 0:
                return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), pbc
            lo, hi = pos.min(axis=0) - margin, pos.max(axis=0) + margin
            return np.diag(hi - lo), lo, pbc
        origin = np.zeros(3, dtype=np.float64)
        return lat, origin, pbc

    def compute(self, numbers, positions, cell=None, pbc=False, atom_energies=False, energy=True):
        """numbers: atomic numbers [n]; positions [n,3] Angstrom; cell [3,3] rows (Angstrom);
        pbc: bool or 3 bools. Returns dict with energy (eV), forces [n,3] (eV/A),
        virial [6] (eV, xx yy zz xy xz yz, sum of r (x) f), stress [6] (eV/A^3, ASE Voigt order
        xx yy zz yz xz xy; only for 3D periodic systems) and optionally energies [n].
        energy=False: forces only (faster); energy, virial and stress are NaN."""
        energy_on = _parse_bool(energy, "energy")
        atom_energies_on = _parse_bool(atom_energies, "atom_energies")
        want = bool(energy_on or atom_energies_on)
        if getattr(self, "_energy_on", True) != want:
            if not hasattr(self._lib, "kangd3_set_energy"):
                raise RuntimeError("loaded libkangd3 library is too old for energy=False")
            self._check(self._lib.kangd3_set_energy(self._h, int(want)))
            self._energy_on = want
        pos_in = np.asarray(positions, dtype=np.float64)
        if pos_in.ndim != 2 or pos_in.shape[1] != 3:
            raise ValueError(f"positions must have shape (n, 3), got {pos_in.shape}")
        pos = np.ascontiguousarray(pos_in, dtype=np.float64)
        n = len(pos)
        num_in = np.asarray(numbers)
        if num_in.ndim != 1 or len(num_in) != n:
            raise ValueError(f"numbers must have shape ({n},), got {num_in.shape}")
        types = self._types(num_in)
        lat, origin, pbcv = self._box(pos, cell, pbc)
        e = ctypes.c_double(0.0)
        forces = np.zeros((n, 3))
        virial = np.zeros(6)
        energies = np.zeros(n) if atom_energies_on else None
        self._check(
            self._lib.kangd3_compute(
                self._h,
                n,
                pos,
                types,
                np.ascontiguousarray(lat),
                np.ascontiguousarray(origin),
                pbcv.astype(np.int32),
                ctypes.byref(e),
                forces,
                virial,
                energies,
            )
        )
        out = {"energy": e.value, "forces": forces, "virial": virial}
        if pbcv.all():
            vol = abs(np.linalg.det(lat))
            xx, yy, zz, xy, xz, yz = virial
            out["stress"] = -np.array([xx, yy, zz, yz, xz, xy]) / vol
        if atom_energies_on:
            out["energies"] = energies
        return out

    def compute_torch(
        self,
        numbers,
        positions,
        cell=None,
        pbc=False,
        atom_energies=False,
        energy=True,
        out_forces=None,
        accumulate=False,
        sync_check=None,
    ):
        """Zero-copy PyTorch CUDA entry point (no host round-trip for GPU positions/forces).

        positions: CUDA torch.Tensor of shape (n, 3), dtype float32 or float64, requires_grad=False.
        numbers: 1D CUDA or CPU integer tensor/array of atomic numbers (1..94).
        out_forces: optional preallocated CUDA torch.Tensor (n, 3), float32/float64, requires_grad=False.
        accumulate: if True, add (+=) into out_forces (requires out_forces).
        sync_check: synchronize and check GPU error flag even when energy=False (defaults to energy or atom_energies).
        """
        import torch  # noqa: PLC0415  # ty: ignore[import-not-found]

        if not hasattr(self._lib, "kangd3_compute_device"):
            raise RuntimeError("loaded libkangd3 library is too old for compute_torch")
        if self._init_kwargs["device"] != "gpu":
            raise RuntimeError("compute_torch requires device='gpu'")
        if not isinstance(positions, torch.Tensor) or not positions.is_cuda:
            raise ValueError("positions must be a CUDA torch.Tensor")
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"positions must have shape (n, 3), got {tuple(positions.shape)}")
        if positions.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"positions dtype must be float32 or float64, got {positions.dtype}")
        if positions.requires_grad:
            raise ValueError("positions must have requires_grad=False (analytic forces are returned directly)")
        n = int(positions.shape[0])
        p_s0, p_s1 = int(positions.stride(0)), int(positions.stride(1))
        if n > 0 and (p_s0 <= 0 or p_s1 <= 0):
            raise ValueError(f"positions strides must be positive, got ({p_s0}, {p_s1})")

        accumulate_on = _parse_bool(accumulate, "accumulate")
        energy_on = _parse_bool(energy, "energy")
        atom_energies_on = _parse_bool(atom_energies, "atom_energies")
        want = bool(energy_on or atom_energies_on)
        do_sync_check = want if sync_check is None else _parse_bool(sync_check, "sync_check")

        if out_forces is None:
            if accumulate_on:
                raise ValueError("accumulate=True requires out_forces")
            forces = torch.empty((n, 3), dtype=positions.dtype, device=positions.device)
        else:
            if not isinstance(out_forces, torch.Tensor) or not out_forces.is_cuda:
                raise ValueError("out_forces must be a CUDA torch.Tensor")
            if out_forces.device != positions.device:
                raise ValueError(f"out_forces must be on {positions.device}, got {out_forces.device}")
            if out_forces.shape != (n, 3):
                raise ValueError(f"out_forces must have shape ({n}, 3), got {tuple(out_forces.shape)}")
            if out_forces.dtype not in (torch.float32, torch.float64):
                raise ValueError(f"out_forces dtype must be float32 or float64, got {out_forces.dtype}")
            if out_forces.requires_grad:
                raise ValueError("out_forces must have requires_grad=False")
            forces = out_forces
        f_s0, f_s1 = int(forces.stride(0)), int(forces.stride(1))
        if n > 0 and (f_s0 <= 0 or f_s1 <= 0):
            raise ValueError(f"out_forces strides must be positive, got ({f_s0}, {f_s1})")
        if n > 1 and not ((f_s0 >= 3 * f_s1) or (f_s1 >= n * f_s0)):
            raise ValueError(f"out_forces strides overlap for n={n}: ({f_s0}, {f_s1})")

        dev = positions.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        lat, origin, pbcv = self._box_device(cell, pbc)

        if n == 0:
            if isinstance(numbers, torch.Tensor):
                if numbers.ndim != 1 or int(numbers.shape[0]) != 0:
                    raise ValueError(f"numbers must have shape (0,), got {tuple(numbers.shape)}")
                if numbers.dtype == torch.bool or numbers.is_floating_point() or numbers.is_complex():
                    raise ValueError(f"atomic numbers must be integers, got dtype {numbers.dtype}")
                if numbers.device.type not in ("cpu", "cuda"):
                    raise ValueError(f"numbers must be on CPU or CUDA, got {numbers.device}")
            else:
                num_arr = np.asarray(numbers)
                if num_arr.ndim != 1 or len(num_arr) != 0:
                    raise ValueError(f"numbers must have shape (0,), got {num_arr.shape}")
            types_gpu = torch.empty((0,), dtype=torch.int32, device=dev)
        elif isinstance(numbers, torch.Tensor) and numbers.is_cuda:
            if numbers.ndim != 1 or int(numbers.shape[0]) != n:
                raise ValueError(f"numbers must have shape ({n},), got {tuple(numbers.shape)}")
            if numbers.dtype == torch.bool or numbers.is_floating_point() or numbers.is_complex():
                raise ValueError(f"atomic numbers must be integers, got dtype {numbers.dtype}")
            if numbers.stride(0) <= 0:
                raise ValueError(f"numbers stride must be positive, got {int(numbers.stride(0))}")
            num_key = (
                int(numbers.data_ptr()),
                int(numbers.stride(0)),
                numbers.dtype,
                int(getattr(numbers, "_version", -1)),
                n,
                dev_idx,
            )
            cached = self._torch_num_cache
            if cached is not None and cached[0]() is numbers and cached[1] == num_key:
                types_gpu = cached[2]
            else:
                if not self._elements_locked:
                    uniq = torch.unique(numbers).cpu().tolist()
                    if min(uniq) < 1 or max(uniq) > 94:
                        raise ValueError(f"atomic number outside 1..94 ({min(uniq)}..{max(uniq)})")
                    elems = tuple(int(z) for z in uniq)
                    if elems != self._elements:
                        self._check(
                            self._lib.kangd3_set_elements(self._h, len(elems), np.asarray(elems, dtype=np.int32))
                        )
                        self._elements = elems
                        self._type_of = {z: i for i, z in enumerate(elems)}
                        lut_np = np.full(95, -1, dtype=np.int32)
                        for z, i in self._type_of.items():
                            lut_np[z] = i
                        self._lut = lut_np
                        self._torch_lut_cache.clear()
                lut_gpu = self._torch_lut_cache.get(dev_idx)
                if lut_gpu is None:
                    lut_gpu = torch.as_tensor(self._lut, dtype=torch.int32, device=dev)
                    self._torch_lut_cache[dev_idx] = lut_gpu
                valid = (numbers >= 1) & (numbers <= 94)
                types_gpu = torch.where(
                    valid, lut_gpu[numbers.clamp(0, 94).long()], torch.tensor(-1, dtype=torch.int32, device=dev)
                ).contiguous()
                try:
                    self._torch_num_cache = (weakref.ref(numbers), num_key, types_gpu)
                except TypeError:
                    self._torch_num_cache = None
        else:
            if isinstance(numbers, torch.Tensor):
                if numbers.device.type != "cpu":
                    raise ValueError(f"numbers must be on CPU or CUDA, got {numbers.device}")
                nums_cpu = numbers.detach().numpy()
            else:
                nums_cpu = np.asarray(numbers)
            if nums_cpu.ndim != 1 or len(nums_cpu) != n:
                raise ValueError(f"numbers must have shape ({n},), got {nums_cpu.shape}")
            if nums_cpu.dtype == np.bool_ or not np.issubdtype(nums_cpu.dtype, np.integer):
                raise ValueError(f"atomic numbers must be integers, got dtype {nums_cpu.dtype}")
            if self._elements_locked:
                zmin, zmax = int(nums_cpu.min()), int(nums_cpu.max())
                if zmin < 1 or zmax > 94:
                    raise ValueError(f"atomic number outside 1..94 ({zmin}..{zmax})")
                lut = self._lut
                if lut is None:
                    raise RuntimeError("element LUT not initialized")
                types_np = np.ascontiguousarray(lut[nums_cpu], dtype=np.int32)
                if (types_np < 0).any():
                    bad = int(nums_cpu[int(np.flatnonzero(types_np < 0)[0])])
                    raise RuntimeError(f"element Z={bad} is not registered via set_elements()")
            else:
                types_np = self._types(nums_cpu)
            types_gpu = torch.as_tensor(types_np, dtype=torch.int32, device=dev)

        if getattr(self, "_energy_on", True) != want:
            if not hasattr(self._lib, "kangd3_set_energy"):
                raise RuntimeError("loaded libkangd3 library is too old for energy=False")
            self._check(self._lib.kangd3_set_energy(self._h, int(want)))
            self._energy_on = want

        flags = _DEV_EV_ON_DEVICE
        if positions.dtype == torch.float32:
            flags |= _DEV_POS_FP32
        if forces.dtype == torch.float32:
            flags |= _DEV_FORCE_FP32
        if accumulate_on:
            flags |= _DEV_ACCUMULATE
        if do_sync_check:
            flags |= _DEV_SYNC_CHECK

        energy_t = torch.empty((), dtype=torch.float64, device=dev)
        virial_t = torch.empty((6,), dtype=torch.float64, device=dev)
        energies_t = torch.empty((n,), dtype=torch.float64, device=dev) if atom_energies_on else None
        if n == 0 and not want:
            energy_t.fill_(float("nan"))
            virial_t.fill_(float("nan"))

        with torch.cuda.device(dev):
            stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
            self._check(
                self._lib.kangd3_compute_device(
                    self._h,
                    n,
                    ctypes.c_void_p(int(positions.data_ptr())),
                    p_s0,
                    p_s1,
                    ctypes.c_void_p(int(types_gpu.data_ptr())),
                    np.ascontiguousarray(lat, dtype=np.float64),
                    np.ascontiguousarray(origin, dtype=np.float64),
                    pbcv.astype(np.int32),
                    ctypes.c_void_p(int(energy_t.data_ptr())),
                    ctypes.c_void_p(int(forces.data_ptr())),
                    f_s0,
                    f_s1,
                    ctypes.c_void_p(int(virial_t.data_ptr())),
                    ctypes.c_void_p(int(energies_t.data_ptr())) if energies_t is not None else None,
                    None,
                    6,
                    1,
                    flags,
                    stream_ptr,
                )
            )

        out = {"energy": energy_t, "forces": forces, "virial": virial_t}
        if pbcv.all():
            vol = abs(float(np.linalg.det(lat)))
            voigt_idx = self._torch_voigt_idx_cache.get(dev_idx)
            if voigt_idx is None:
                voigt_idx = torch.tensor([0, 1, 2, 5, 4, 3], dtype=torch.long, device=dev)
                self._torch_voigt_idx_cache[dev_idx] = voigt_idx
            out["stress"] = -virial_t.index_select(0, voigt_idx) / vol
        if atom_energies_on:
            out["energies"] = energies_t
        return out

    @property
    def threads_per_atom(self):
        """Threads per atom used by the last compute."""
        return self._lib.kangd3_threads_per_atom(self._h)

    @property
    def tuning(self):
        """True while kernel auto is still timing candidates (results are valid, the calls are only slower)."""
        return bool(self._lib.kangd3_tuning(self._h)) if hasattr(self._lib, "kangd3_tuning") else False

    @property
    def cell_width(self):
        """Active spatial cell width in Angstrom (fixed or selected by kernel auto)."""
        return float(self._lib.kangd3_cell_width(self._h)) if hasattr(self._lib, "kangd3_cell_width") else 0.0

    @property
    def prune(self):
        """Active cell-pruning state (0 off, 1 on)."""
        return int(self._lib.kangd3_prune(self._h)) if hasattr(self._lib, "kangd3_prune") else 1

    @property
    def vdw_cap(self):
        """Active VdwMinBlocks occupancy-cap state for fp32 (0 off, 1 on)."""
        return int(self._lib.kangd3_vdw_cap(self._h)) if hasattr(self._lib, "kangd3_vdw_cap") else 1

    @property
    def unique_elements(self):
        """Number of deduplicated internal element slots."""
        return int(self._lib.kangd3_unique_elements(self._h)) if hasattr(self._lib, "kangd3_unique_elements") else 0

    @property
    def offsets_gen(self):
        """Monotonic counter incremented whenever neighbor cell offsets are rebuilt."""
        return int(self._lib.kangd3_offsets_gen(self._h)) if hasattr(self._lib, "kangd3_offsets_gen") else 0

    def timing(self):
        """(ncalls, dict of accumulated seconds per stage), with timing=True (on GPU weights is fused into cn)."""
        t = np.zeros(7)
        nc = self._lib.kangd3_timing(self._h, t)
        names = ("cell_list", "upload", "cn", "weights", "two_body", "cn_force", "download")
        out = dict(zip(names, t))
        if hasattr(self._lib, "kangd3_timing_atm"):
            out["atm"] = self._lib.kangd3_timing_atm(self._h)
        return nc, out


try:
    from ase.calculators.calculator import Calculator, all_changes  # ty: ignore[import-not-found]

    class KangD3Calculator(Calculator):
        """ASE calculator: energy, forces, stress (3D periodic), per-atom energies."""

        implemented_properties = ["energy", "free_energy", "forces", "stress", "energies"]

        def __init__(
            self,
            damping="bj",
            functional="pbe",
            cutoff=50.2,
            cn_cutoff=20.0,
            precision="fp32",
            kernel="auto",
            threads_per_atom=0,
            device="gpu",
            atm=False,
            rcut3=None,
            cell_width=0.0,
            prune="auto",
            fast_math=True,
            timing=False,
            library=None,
            **kwargs,
        ):
            super().__init__(**kwargs)
            self.d3 = D3(
                damping,
                functional,
                cutoff,
                cn_cutoff,
                precision,
                kernel,
                threads_per_atom,
                cell_width=cell_width,
                device=device,
                timing=timing,
                library=library,
                prune=prune,
                fast_math=fast_math,
                atm=atm,
                rcut3=rcut3,
            )

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            a = self.atoms
            if a is None:
                raise RuntimeError("ASE atoms not attached")
            r = self.d3.compute(a.numbers, a.positions, a.cell.array, a.pbc, atom_energies=True)
            self.results["energy"] = self.results["free_energy"] = r["energy"]
            self.results["forces"] = r["forces"]
            self.results["energies"] = r["energies"]
            if "stress" in r:
                self.results["stress"] = r["stress"]
except ImportError:  # ASE not installed: D3 still works
    KangD3Calculator = None
