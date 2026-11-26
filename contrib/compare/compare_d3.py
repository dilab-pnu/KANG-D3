#!/usr/bin/env python3
"""Compare DFT-D3 implementations on the same structures: time per energy+force call,
peak GPU memory, and agreement with a reference.

    python3 compare_d3.py [--impl kangd3,kangd3_fp64,simple_dftd3,tad_dftd3,alchemi]
                          [--sizes s3,s5,n1,n2,n4,n10] [--repeat 5] [--out results.txt]

Structures: s<m> = fcc Al, m x m x m cubic cells (4 m^3 atoms); n<k> = the 440-atom slab
(examples/slab_pe.data, Al(111) + polyethylene) replicated k x k. All periodic in x, y, z.
Method: D3(BJ), PBE, two-body only, cutoffs 50.2 A (dispersion) and 20.0 A (CN); change with
--cutoff/--cn-cutoff. s38 (219k atoms, 154 A cube) is the smallest fcc cell in which LASP-D3 uses
its cell list at the default cutoff (it falls back to a full loop if any box height < 3 cutoffs).
Every implementation runs in its own process (clean GPU memory, a crash only loses one entry);
peak GPU memory is sampled with nvidia-smi. Time per call includes everything the code needs
for one energy+forces evaluation from positions (neighbour list or cell list included),
after warm-up calls. Reference for the energy/force differences: kangd3 in fp64.

This is the Python-side comparison: every code is used through its own Python interface
(KANG-D3 through python/kangd3). Codes that ship a LAMMPS pair style (d3/kang, SevenNet pair d3,
LAMMPS dispersion/d3) are compared inside LAMMPS by contrib/slurm/bench/bench_d3.sh instead.

Implementations (each is skipped with a message if its package is missing):
  kangd3, kangd3_fp64   this repository (python/kangd3, libkangd3.so)
  kangd3_strict         the same without the default speed-ups (prune=False, fast_math=False)
  simple_dftd3          pip install dftd3            (CPU, Fortran/OpenMP; OMP_NUM_THREADS cores)
  tad_dftd3             pip install tad-dftd3        (PyTorch; no PBC -> skipped for these periodic cells)
  alchemi               pip install nvalchemi-toolkit-ops (Warp, real-space dftd3 + its neighbour list;
                        tables from this repository's headers)
  torch_dftd            pip install torch-dftd       (PyTorch, ASE calculator, fp32 on GPU)
  sevennet_d3           pip install sevenn           (SevenNet D3Calculator, ASE; CUDA, compiled on first use)
  lasp_d3               LASP-D3 (CUDA, fp32, MIT): bash contrib/slurm/build/build-laspd3.sh sm89,
                        then export LASPD3_LIB=/path/to/libd3.so
                        Note: LASP-D3 multiplies the CN counting function by tanh^3(Rcn - r) (smooth
                        CN cutoff), so its energies differ slightly from standard D3 near the CN cutoff.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "python"))
AU = 0.52917726
HA = 27.21138505
RC = float(os.environ.get("D3CMP_CUTOFF", "50.2"))      # set by --cutoff / --cn-cutoff
RCN = float(os.environ.get("D3CMP_CN_CUTOFF", "20.0"))
ATM = os.environ.get("D3CMP_ATM", "0") == "1"
RATM = float(os.environ.get("D3CMP_RATM", "21.1670904"))
PBE_BJ = dict(s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407)


# ------------------------------------------------------------------ structures
def read_lammps_data(path, zmap=None):
    lines = Path(path).read_text().splitlines()
    box = {}
    atoms = []
    sec = None
    style = None
    for ln in lines:
        raw = ln
        t = ln.split("#")[0].split()
        if not t:
            continue
        if len(t) >= 4 and t[2].endswith("lo"):
            box[t[2][0]] = (float(t[0]), float(t[1]))
            continue
        if t[0] in ("Masses", "Atoms"):
            sec = t[0]
            if sec == "Atoms" and "#" in raw:
                hint = raw.split("#", 1)[1].strip().split()
                if hint and hint[0] in ("atomic", "molecular"):
                    style = hint[0]
            continue
        if t[0][0].isalpha():
            sec = None
            continue
        if sec == "Atoms":
            is_atomic = (style == "atomic") if style is not None else (len(t) in (5, 8))
            off = 1 if is_atomic else 2
            atoms.append((int(t[0]), int(t[off]), float(t[off + 1]), float(t[off + 2]), float(t[off + 3])))
    atoms.sort(key=lambda a: a[0])
    if zmap is None:
        zmap = {1: 13, 2: 6, 3: 1}       # Al C H (slab_pe convention)
    types = np.array([a[1] for a in atoms])
    pos = np.array([a[2:] for a in atoms])
    cell = np.diag([box[k][1] - box[k][0] for k in "xyz"])
    return np.array([zmap[t] for t in types]), pos, cell


def _replicate(z, pos, cell, nx, ny, nz):
    shifts = [cell[0] * i + cell[1] * j + cell[2] * l
              for i in range(nx) for j in range(ny) for l in range(nz)]
    pos = np.concatenate([pos + s for s in shifts])
    z = np.tile(z, nx * ny * nz)
    cell = cell.copy()
    cell[0] *= nx
    cell[1] *= ny
    cell[2] *= nz
    return z, pos, cell


def structure(tag):
    if tag[0] == "s":
        m = int(tag[1:])
        a = 4.05
        basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
        g = np.array([[i, j, k] for i in range(m) for j in range(m) for k in range(m)])
        pos = ((g[:, None, :] + basis[None]).reshape(-1, 3)) * a
        return np.full(len(pos), 13), pos, np.eye(3) * a * m
    k = int(tag[1:])
    if tag[0] == "d":
        # d<k>: pre-built slab .data file in D3CMP_DATA_DIR (no replication)
        matches = sorted(Path(os.environ["D3CMP_DATA_DIR"]).glob(f"alslab_hc_k{k}_*.data"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected 1 file for k={k} in {os.environ['D3CMP_DATA_DIR']}, got {matches}")
        return read_lammps_data(matches[0])
    if tag[0] == "f":
        # f<k>: manuscript slab (D3CMP_DATA, 1,002 atoms, 24.3 x 24.3 A), vacuum extended to
        # D3CMP_ZLEN (default 160 A) and replicated k x k x 1. Atoms are not moved in z.
        z, pos, cell = read_lammps_data(os.environ["D3CMP_DATA"])
        cell = cell.copy()
        cell[2, 2] = float(os.environ.get("D3CMP_ZLEN", "160"))
        return _replicate(z, pos, cell, k, k, 1)
    if tag[0] == "w":
        z, pos, cell = read_lammps_data(REPO / "examples" / "water85.data", {1: 8, 2: 1})
        return _replicate(z, pos, cell, k, k, k)
    if tag[0] == "h":
        z, pos, cell = read_lammps_data(REPO / "examples" / "hea_fcc_n4_256.data",
                                        {1: 24, 2: 25, 3: 26, 4: 27, 5: 28})
        return _replicate(z, pos, cell, k, k, k)
    z, pos, cell = read_lammps_data(REPO / "examples" / "slab_pe.data")
    return _replicate(z, pos, cell, k, k, 1)


# ------------------------------------------------------------------ implementations
def make_kangd3(precision, **opts):
    from kangd3 import D3
    opts.setdefault("kernel", os.environ.get("D3CMP_KANG_KERNEL", "auto"))
    if ATM:
        opts.setdefault("atm", True)
        opts.setdefault("rcut3", RATM)
    d3 = D3("bj", "pbe", cutoff=RC, cn_cutoff=RCN, precision=precision, **opts,
            device=os.environ.get("KANGD3_DEVICE", "gpu"))      # cpu only for testing this script

    def run(z, pos, cell):
        r = d3.compute(z, pos, cell, True)
        return r["energy"], r["forces"]
    run.d3 = d3
    return run


def make_simple_dftd3():
    from dftd3.interface import DispersionModel, RationalDampingParam
    par = RationalDampingParam(s9=1.0 if ATM else 0.0, **PBE_BJ)

    def run(z, pos, cell):
        m = DispersionModel(z, pos / AU, lattice=cell / AU, periodic=np.array([True, True, True]))
        m.set_realspace_cutoff(RC / AU, RATM / AU if ATM else 0.0, RCN / AU)
        r = m.get_dispersion(par, grad=True)
        return r["energy"] * HA, -np.asarray(r["gradient"]) * HA / AU
    return run


def make_tad_dftd3():
    if ATM:
        raise NotImplementedError("no ATM support")
    # tad-dftd3 (0.7) has no periodic boundary conditions: it treats the cell as a molecule, so it
    # is skipped here (all structures in this script are periodic). Kept for molecular tests.
    if os.environ.get("D3CMP_ALLOW_NONPERIODIC") != "1":
        raise NotImplementedError("tad-dftd3 has no periodic boundary conditions (molecules only)")
    import torch
    import tad_dftd3 as d3
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    param = {k: torch.tensor(v, dtype=torch.float64, device=dev) for k, v in PBE_BJ.items()}

    def run(z, pos, cell):
        numbers = torch.tensor(z, device=dev)
        p = torch.tensor(pos / AU, dtype=torch.float64, device=dev, requires_grad=True)
        e = d3.dftd3(numbers, p, param).sum()
        (g,) = torch.autograd.grad(e, p)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return float(e) * HA, -g.cpu().numpy() * HA / AU
    return run


def _d3_tables_from_headers():
    """Reference tables of this repository (generated from dftd3-lib) in the dense layout used by
    ALCHEMI: c6ab[Zi, Zj, p, q] (0 = no reference), cn_ref[Zi, Zj, p, q] = CN of Zi's reference p,
    rcov (k2-scaled, Bohr) and r4r2, all indexed by atomic number (0 unused)."""
    import re
    num = r"[-+]?\d*\.\d+(?:[Ee][-+]?\d+)?|[-+]?\d+"
    hdr = (REPO / "src" / "d3_kang_pars.h").read_text()
    body = hdr[hdr.index("#define KANGD3_C6AB_TABLE"):].split("{", 1)[1]
    c6 = np.array([float(x) for x in re.findall(num, body)], dtype=np.float64).reshape(-1, 5)
    c6ab = np.zeros((95, 95, 5, 5))
    cnr = np.zeros((95, 95, 5, 5))
    for ref, a1, a2, cn1, cn2 in c6:
        a1, a2 = int(a1), int(a2)
        p, q = (a1 - 1) // 100, (a2 - 1) // 100
        z1, z2 = (a1 - 1) % 100 + 1, (a2 - 1) % 100 + 1
        c6ab[z1, z2, p, q] = c6ab[z2, z1, q, p] = ref
        cnr[z1, z2, p, q] = cn1
        cnr[z2, z1, q, p] = cn2
    el = (REPO / "src" / "d3_kang_elempar.h").read_text()

    def arr(name):
        blk = el[el.index(name):].split("{", 1)[1].split("}", 1)[0]
        return np.concatenate([[0.0], [float(x) for x in re.findall(num, blk)]])
    return c6ab, cnr, arr("RCOV_REF"), arr("R2R4_REF")


def make_alchemi():
    if ATM:
        raise NotImplementedError("no ATM support")
    # NVIDIA ALCHEMI toolkit-ops, real-space DFT-D3(BJ) (Warp kernels) with its own neighbour list.
    # One cutoff for everything: its CN sum uses the same neighbour list as the dispersion sum,
    # so CN pairs beyond RCN are included (negligible: the CN counting function is ~0 there).
    import torch
    from nvalchemiops.torch.interactions.dispersion import dftd3, D3Parameters
    from nvalchemiops.torch.neighbors import neighbor_list
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c6ab, cnr, rcov, r4r2 = _d3_tables_from_headers()
    t32 = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)        # noqa: E731
    par = D3Parameters(rcov=t32(rcov), r4r2=t32(r4r2), c6ab=t32(c6ab), cn_ref=t32(cnr))
    pbc = torch.tensor([True, True, True], device=dev)
    st = {}

    def run(z, pos, cell):
        if "z" not in st:
            st["z"] = torch.tensor(z, dtype=torch.int32, device=dev)
            st["cell"] = torch.tensor(cell / AU, dtype=torch.float32, device=dev).reshape(1, 3, 3)
        p = torch.tensor(pos / AU, dtype=torch.float32, device=dev)
        nl, ptr, shifts = neighbor_list(p, cutoff=RC / AU, cell=st["cell"], pbc=pbc, return_neighbor_list=True)
        out = dftd3(p, st["z"], a1=PBE_BJ["a1"], a2=PBE_BJ["a2"], s8=PBE_BJ["s8"], s6=PBE_BJ["s6"],
                    d3_params=par, cell=st["cell"], neighbor_list=nl, neighbor_ptr=ptr, unit_shifts=shifts)
        e, f = out[0], out[1]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return float(e.sum()) * HA, f.double().cpu().numpy() * HA / AU
    return run


def _ase_runner(calc):
    # one Atoms object; positions updated and the calculator reset every call (no cached results)
    from ase import Atoms
    st = {}

    def run(z, pos, cell):
        if "a" not in st:
            st["a"] = Atoms(numbers=z, positions=pos, cell=cell, pbc=True)
            st["a"].calc = calc
        a = st["a"]
        a.set_positions(pos)
        calc.reset()
        f = a.get_forces()
        return float(a.get_potential_energy()), np.asarray(f)
    return run


def make_torch_dftd():
    import torch
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return _ase_runner(TorchDFTD3Calculator(damping="bj", xc="pbe", device=dev, cutoff=RC,
                                            cnthr=RCN, abc=ATM, dtype=torch.float32))


def make_sevennet_d3():
    if ATM:
        raise NotImplementedError("no ATM support")
    from sevenn.calculator import D3Calculator
    return _ase_runner(D3Calculator(damping_type="damp_bj", functional_name="pbe",
                                    vdw_cutoff=(RC / AU) ** 2, cn_cutoff=(RCN / AU) ** 2))


def make_lasp_d3(double=False):
    # LASP-D3 C API (src/d3.h): positions/cell in A (converted inside), cutoffs in Bohr,
    # enums BJ_DAMPING=1, PBE=0, elements = atomic numbers (uint16).
    import ctypes as C
    env_var = "LASPD3_LIB_FP64" if double else "LASPD3_LIB"
    lib = C.CDLL(os.environ.get(env_var, "libd3.so"))
    rt, ct = (np.float64, C.c_double) if double else (np.float32, C.c_float)
    fp = np.ctypeslib.ndpointer(rt, flags="C_CONTIGUOUS")
    u16p = np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS")
    lib.init_d3_handle.restype = C.c_void_p
    lib.init_d3_handle.argtypes = [u16p, C.c_uint64, C.c_uint64, ct, ct, C.c_int, C.c_int]
    if ATM:
        lib.init_d3_handle_with_atm.restype = C.c_void_p
        lib.init_d3_handle_with_atm.argtypes = [u16p, C.c_uint64, C.c_uint64, ct, ct, ct, C.c_int, C.c_int]
    lib.set_atoms.argtypes = [C.c_void_p, fp, u16p, C.c_uint64]
    lib.set_cell.argtypes = [C.c_void_p, fp]
    lib.compute_dispersion_energy_from_handle_status.restype = C.c_uint16
    lib.compute_dispersion_energy_from_handle_status.argtypes = [C.c_void_p, C.POINTER(ct), fp, fp]
    lib.free_d3_handle.argtypes = [C.c_void_p]
    state = {}

    def run(z, pos, cell):
        n = len(z)
        if "h" not in state:
            elems = np.ascontiguousarray(np.unique(z), dtype=np.uint16)
            if ATM:
                state["h"] = lib.init_d3_handle_with_atm(elems, len(elems), n, RC / AU, RCN / AU, RATM / AU, 1, 0)
            else:
                state["h"] = lib.init_d3_handle(elems, len(elems), n, RC / AU, RCN / AU, 1, 0)
            state["z"] = np.ascontiguousarray(z, dtype=np.uint16)
            state["f"] = np.zeros((n, 3), rt)
            state["s"] = np.zeros(9, rt)
        h = state["h"]
        lib.set_atoms(h, np.ascontiguousarray(pos, dtype=rt), state["z"], n)
        lib.set_cell(h, np.ascontiguousarray(cell, dtype=rt))     # rows = lattice vectors
        e = ct()
        st = lib.compute_dispersion_energy_from_handle_status(h, C.byref(e), state["f"], state["s"])
        if st & 1:
            raise RuntimeError("LASP-D3: neighbour list overflow")
        return float(e.value), state["f"].astype(np.float64)
    return run


def make_symx_d3(precision):
    if ATM:
        raise NotImplementedError("no ATM support")
    os.environ.setdefault("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    import symmetrix
    from symmetrix import D3Correction
    from symmetrix.corrections import CorrectionPipeline
    from ase import Atoms
    native = symmetrix.load_backend(os.environ.get("D3CMP_SYMX_BACKEND", "cuda12-sm89"))
    if not native._kokkos_is_initialized():
        native._init_kokkos()
    dtype = np.float32 if precision == "fp32" else np.float64
    pipe = CorrectionPipeline(
        [D3Correction(functional="pbe", damping="bj", cutoff=RC, coordination_cutoff=RCN,
                      skin=float(os.environ.get("D3CMP_SYMX_SKIN", "0.5")))],
        native=native, dtype=dtype,
    )
    st = {"props": ("energy", "forces")}

    def run(z, pos, cell):
        if "a" not in st:
            st["a"] = Atoms(numbers=z, positions=pos, cell=cell, pbc=True)
        a = st["a"]
        a.positions[:] = pos
        try:
            r = pipe.calculate(a, st["props"])
        except Exception:
            if st["props"] != ("energy", "forces", "stress"):
                st["props"] = ("energy", "forces", "stress")
                r = pipe.calculate(a, st["props"])
            else:
                raise
        return float(r["energy"]), np.asarray(r["forces"], dtype=np.float64)
    return run


IMPLS = {"kangd3_strict": lambda: make_kangd3("fp32", prune=False, fast_math=False),
         "kangd3": lambda: make_kangd3("fp32"), "kangd3_fp64": lambda: make_kangd3("fp64"),
         "simple_dftd3": make_simple_dftd3, "tad_dftd3": make_tad_dftd3, "alchemi": make_alchemi,
         "lasp_d3": lambda: make_lasp_d3(False), "lasp_d3_fp64": lambda: make_lasp_d3(True),
         "torch_dftd": make_torch_dftd, "sevennet_d3": make_sevennet_d3,
         "symx_d3": lambda: make_symx_d3("fp32"), "symx_d3_fp64": lambda: make_symx_d3("fp64")}


# ------------------------------------------------------------------ worker / driver
def worker(impl, tag, repeat, outfile):
    z, pos, cell = structure(tag)
    res = {"impl": impl, "tag": tag, "atoms": int(len(z))}
    try:
        t_setup0 = time.perf_counter()
        run = IMPLS[impl]()
        run(z, pos, cell)
        first_ms = 1e3 * (time.perf_counter() - t_setup0)
        run(z, pos, cell)
        warm_calls = 2
        if impl.startswith("kangd3"):
            if "D3CMP_KANG_WARMUP" in os.environ:
                n_extra = int(os.environ["D3CMP_KANG_WARMUP"])
                for _ in range(n_extra):
                    run(z, pos, cell)
                warm_calls += n_extra
            else:
                n_extra = 0
                while getattr(run, "d3", None) is not None and run.d3.tuning and n_extra < 400:
                    run(z, pos, cell)
                    n_extra += 1
                warm_calls += n_extra
        setup_s = time.perf_counter() - t_setup0
        ts = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            e, f = run(z, pos, cell)
            ts.append(time.perf_counter() - t0)
        res.update(ok=True, ms=1e3 * float(np.median(ts)), first_ms=first_ms, setup_s=setup_s,
                   warm_calls=warm_calls, energy=float(e),
                   mem_in_worker=gpu_mem())     # read while this process still holds its GPU memory
        np.save(outfile, np.asarray(f))
    except Exception as ex:                       # noqa: BLE001
        res.update(ok=False, error=f"{type(ex).__name__}: {ex}"[:200])
    print(json.dumps(res))


def gpu_mem():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0])
    except Exception:                             # noqa: BLE001
        return None


def driver(args):
    impls = args.impl.split(",")
    tags = args.sizes.split(",")
    base = gpu_mem()
    rows = []
    failed = set()
    tmp = Path(tempfile.mkdtemp(prefix="d3cmp."))
    for tag in tags:
        ref_f = ref_e = None
        for impl in ["kangd3_fp64"] + [i for i in impls if i != "kangd3_fp64"]:
            if impl in failed:
                r = {"impl": impl, "tag": tag, "ok": False, "error": "skipped after failure"}
                if impl in impls:
                    rows.append(r)
                    print(fmt(r), flush=True)
                continue
            fout = tmp / f"{impl}_{tag}.npy"
            peak = [base or 0]
            stop = threading.Event()

            def sample():
                while not stop.is_set():
                    m = gpu_mem()
                    if m is not None:
                        peak[0] = max(peak[0], m)
                    time.sleep(0.1)
            th = threading.Thread(target=sample, daemon=True)
            th.start()
            try:
                p = subprocess.run([sys.executable, __file__, "--worker", impl, tag, str(args.repeat), str(fout)],
                                   capture_output=True, text=True, timeout=args.timeout)
                lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
                r = json.loads(lines[-1]) if lines else {"impl": impl, "tag": tag, "ok": False,
                                                          "error": (p.stderr.strip().splitlines() or ["no output"])[-1][:200]}
            except subprocess.TimeoutExpired:
                r = {"impl": impl, "tag": tag, "ok": False, "error": f"timeout {args.timeout} s"}
            stop.set()
            th.join()
            if r.get("mem_in_worker") is not None:          # short runs end between two samples
                peak[0] = max(peak[0], r["mem_in_worker"])
            r["gpu_mib"] = (peak[0] - base) if base is not None else None
            if r.get("ok"):
                f = np.load(fout)
                if impl == "kangd3_fp64":
                    ref_e, ref_f = r["energy"], f
                if ref_f is not None:
                    r["dE_atom"] = abs(r["energy"] - ref_e) / r["atoms"]
                    r["dF_max"] = float(np.abs(f - ref_f).max())
            else:
                failed.add(impl)
            if impl in impls:
                rows.append(r)
                print(fmt(r), flush=True)
    atm_hdr = f", ATM on, rcut3 {RATM} A" if ATM else ""
    text = "\n".join([f"D3(BJ)/PBE, cutoff {float(os.environ.get('D3CMP_CUTOFF', 50.2))} A, CN cutoff {float(os.environ.get('D3CMP_CN_CUTOFF', 20.0))} A{atm_hdr}", HEADER] + [fmt(r) for r in rows] + ["", NOTE])
    if args.out:
        Path(args.out).write_text(text + "\n")
    print("\n" + text)


HEADER = (f"{'cell':>5} {'atoms':>7} {'implementation':<14} {'ms/call':>10} {'first_ms':>10} "
          f"{'setup_s':>8} {'warm':>5} {'GPU MiB':>8} {'dE/atom (eV)':>13} {'max dF (eV/A)':>14}  status")
NOTE = ("ms/call: median wall time of one energy+forces evaluation from positions (after warm-up).\n"
        "first_ms: wall time from implementation construction through the first call (includes handle/graph setup).\n"
        "setup_s: total wall time from implementation construction through all warm-up calls.\n"
        "warm: total warm-up calls before timed repeats (KANG-D3 runs until d3.tuning finishes unless D3CMP_KANG_WARMUP is set).\n"
        "symx_d3 / symx_d3_fp64: Symmetrix D3Correction reuses its neighbor graph on fixed positions; graph build cost is in first_ms.\n"
        f"CPU codes use OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')} threads.\n"
        "GPU MiB: peak nvidia-smi memory.used minus the idle value (all processes on the GPU).\n"
        "dE, dF: against kangd3 in fp64.")


def fmt(r):
    f = lambda v, s: (s % v) if isinstance(v, (int, float)) else "-"   # noqa: E731
    st = "ok" if r.get("ok") else "FAIL: " + r.get("error", "")
    return (f"{r['tag']:>5} {f(r.get('atoms'), '%d'):>7} {r['impl']:<14} {f(r.get('ms'), '%.2f'):>10} "
            f"{f(r.get('first_ms'), '%.2f'):>10} {f(r.get('setup_s'), '%.2f'):>8} {f(r.get('warm_calls'), '%d'):>5} "
            f"{f(r.get('gpu_mib'), '%d'):>8} {f(r.get('dE_atom'), '%.2e'):>13} {f(r.get('dF_max'), '%.2e'):>14}  {st}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
        sys.exit(0)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cutoff", type=float, default=None, help="dispersion cutoff in A (default 50.2)")
    ap.add_argument("--cn-cutoff", type=float, default=None, help="CN cutoff in A (default 20.0)")
    ap.add_argument("--impl", default="kangd3,simple_dftd3,lasp_d3,sevennet_d3,torch_dftd,tad_dftd3,alchemi")
    ap.add_argument("--sizes", default="s3,s5,n1,n2,n4,n10")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cutoff is not None:
        os.environ["D3CMP_CUTOFF"] = str(a.cutoff)          # read by the worker processes
    if a.cn_cutoff is not None:
        os.environ["D3CMP_CN_CUTOFF"] = str(a.cn_cutoff)
    driver(a)
