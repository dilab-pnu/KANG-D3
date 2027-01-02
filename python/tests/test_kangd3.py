"""Checks of the Python interface (libkangd3.so).

    python3 python/tests/test_kangd3.py [cpu|gpu]

1. against simple-dftd3 (pip install dftd3): energy, forces, virial, fp64, bj and zero damping
2. forces and stress against finite differences of the energy
3. gpu only: fp32 vs fp64, and every threads_per_atom against fp64 (same results)
"""
import copy
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "test"))
from kangd3 import D3, KangD3Calculator, __version__, has_cuda, load_library     # noqa: E402
from structures import struct_interface, struct_triclinic_small   # noqa: E402

AU = 0.52917726
HA = 27.21138505

def reference(numbers, pos, cell, pbc, damping, rc, rcn):
    from dftd3.interface import (
        DispersionModel,
        ModifiedRationalDampingParam,
        ModifiedZeroDampingParam,
        RationalDampingParam,
        ZeroDampingParam,
    )
    cell = cell.copy()
    for d in range(3):
        if not pbc[d]:
            cell[d, d] = 400.0
    m = DispersionModel(numbers, pos / AU, lattice=cell / AU, periodic=np.array([True, True, True]))
    m.set_realspace_cutoff(rc / AU, 0.0, rcn / AU)
    if damping == "bj":     # PBE parameters (as in src/d3_kang_funcpar.h)
        par = RationalDampingParam(s6=1.0, s8=0.7875, a1=0.4289, a2=4.4407, s9=0.0)
    elif damping == "zerom":
        par = ModifiedZeroDampingParam(method="pbe")
    elif damping == "bjm":
        par = ModifiedRationalDampingParam(method="pbe")
    else:
        par = ZeroDampingParam(s6=1.0, s8=0.722, rs6=1.217, rs8=1.0, alp=14.0, s9=0.0)
    r = m.get_dispersion(par, grad=True)
    return r["energy"] * HA, -r["gradient"] * HA / AU, r["virial"] * HA


def run_suite(device="gpu"):
    if device not in ("cpu", "gpu"):
        raise ValueError(f"device must be 'cpu' or 'gpu', got {device!r}")
    ok = True

    def report(name, err, tol):
        nonlocal ok
        good = err < tol
        ok &= good
        print(f"  {name:48s} {err:9.2e}  (tol {tol:.0e})  {'ok' if good else 'FAIL'}")

    print(f"device: {device} (has_cuda={has_cuda()})")
    require_dftd3 = os.environ.get("KANGD3_REQUIRE_DFTD3") == "1"
    rc, rcn = 30.0, 15.0        # smaller than the defaults to keep the CPU check fast
    for name, (numbers, pos, cell, pbc) in [("triclinic_small", struct_triclinic_small()),
                                            ("interface_ppf", struct_interface(False))]:
        for damping in ("bj", "original", "zerom", "bjm"):
            d3 = D3(damping, "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device)
            r = d3.compute(numbers, pos, cell, pbc)
            try:
                e, f, w = reference(numbers, pos, cell, pbc, "zero" if damping == "original" else damping, rc, rcn)
                print(f"{name} {damping} vs simple-dftd3")
                report("energy (relative)", abs(r["energy"] - e) / abs(e), 5e-6)
                report("forces (max |dF| / max |F|)", np.abs(r["forces"] - f).max() / np.abs(f).max(), 5e-6)
                vir = np.array([w[0, 0], w[1, 1], w[2, 2], w[0, 1], w[0, 2], w[1, 2]])
                report("virial (max |dW| / max |W|)", np.abs(-r["virial"] - vir).max() / np.abs(vir).max(), 5e-6)
            except ImportError:
                if require_dftd3:
                    report(f"{name} {damping} simple-dftd3 required", 1.0, 0.5)
                else:
                    print("  simple-dftd3 not installed (pip install dftd3): reference check skipped")

    # finite differences (fp64)
    numbers, pos, cell, pbc = struct_triclinic_small()
    d3 = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device)
    r = d3.compute(numbers, pos, cell, pbc)
    h = 1e-4
    print("finite differences (triclinic_small, fp64)")
    fd = np.zeros((4, 3))
    for a in range(4):
        for k in range(3):
            p1, p2 = pos.copy(), pos.copy()
            p1[a, k] += h
            p2[a, k] -= h
            fd[a, k] = -(d3.compute(numbers, p1, cell, pbc)["energy"] - d3.compute(numbers, p2, cell, pbc)["energy"]) / (2 * h)
    report("forces vs -dE/dx", np.abs(fd - r["forces"][:4]).max() / np.abs(r["forces"]).max(), 1e-6)
    vol = abs(np.linalg.det(cell))
    st = np.zeros(6)
    voigt = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    hs = 1e-6     # small strain: a larger one moves pairs across the cutoff
    for v, (i, j) in enumerate(voigt):
        def energy(eps):
            strain = np.eye(3)
            strain[i, j] += eps / (2 if i != j else 1)
            strain[j, i] += eps / 2 if i != j else 0
            return d3.compute(numbers, pos @ strain.T, cell @ strain.T, pbc)["energy"]
        st[v] = (energy(hs) - energy(-hs)) / (2 * hs) / vol
    report("stress vs (1/V) dE/d(strain)", np.abs(st - r["stress"]).max() / np.abs(r["stress"]).max(), 1e-5)

    # forces-only mode (energy=False): no energy/virial buffer is written; forces unchanged, energy/virial NaN
    print(f"forces-only path ({device})")
    rf = d3.compute(numbers, pos, cell, pbc, energy=False)
    report("forces-only vs energy-mode forces", np.abs(rf["forces"] - r["forces"]).max() / np.abs(r["forces"]).max(), 1e-12)
    report("forces-only energy is NaN", 0.0 if np.isnan(rf["energy"]) else 1.0, 0.5)

    # an atom type outside 0..ntypes-1 must be rejected by the C API (it indexes tables directly)
    bad_types = d3._types(numbers).copy()
    bad_types[0] = 999
    good_types = d3._types
    d3._types = lambda _numbers: bad_types
    try:
        d3.compute(numbers, pos, cell, pbc)
        rejected = False
    except RuntimeError:
        rejected = True
    finally:
        d3._types = good_types
    report("out-of-range atom type is rejected", 0.0 if rejected else 1.0, 0.5)

    # per-atom energies optional vs omitted, plus Python/C-API input validation
    print(f"atom_energies & input validation ({device})")
    r_ae = d3.compute(numbers, pos, cell, pbc, atom_energies=True)
    report("atom_energies=False omits energies key", 0.0 if "energies" not in r else 1.0, 0.5)
    report("atom_energies=True sums to total energy", abs(r_ae["energies"].sum() - r_ae["energy"]) / abs(r_ae["energy"]), 1e-12)

    for label, fn in [
        ("mismatched numbers length", lambda: d3.compute(numbers[:-1], pos, cell, pbc)),
        ("bad positions shape", lambda: d3.compute(numbers[:1], np.array([0.0, 0.0, 0.0]), cell, pbc)),
        ("bad pbc length", lambda: d3.compute(numbers, pos, cell, [True, False])),
        ("bad cell shape", lambda: d3.compute(numbers, pos, np.zeros((2, 3)), True)),
        ("non-finite position", lambda: d3.compute(numbers, np.where(np.arange(pos.size).reshape(pos.shape) == 0, np.nan, pos), cell, pbc)),
    ]:
        try:
            fn()
            bad_rejected = False
        except ValueError:
            bad_rejected = True
        report(f"rejects {label}", 0.0 if bad_rejected else 1.0, 0.5)

    c_types = d3._types(numbers)
    c_pos = np.ascontiguousarray(pos, dtype=np.float64)
    c_orig = np.zeros(3, dtype=np.float64)
    c_pbc = np.array([1, 1, 1], dtype=np.int32)
    c_e = ctypes.c_double(0.0)
    c_f = np.zeros_like(c_pos)
    for label, lat_bad, pbc_bad in [
        ("singular C lattice", np.zeros((3, 3), dtype=np.float64), c_pbc),
        ("NaN C lattice", np.full((3, 3), np.nan, dtype=np.float64), c_pbc),
        ("invalid C pbc flag", np.ascontiguousarray(cell, dtype=np.float64), np.array([2, 1, 1], dtype=np.int32)),
    ]:
        rc_bad = d3._lib.kangd3_compute(d3._h, len(c_pos), c_pos, c_types, lat_bad, c_orig, pbc_bad, ctypes.byref(c_e), c_f, None, None)
        report(f"C API rejects {label}", 0.0 if rc_bad != 0 else 1.0, 0.5)

    bash_exe = shutil.which("bash")
    if bash_exe:
        base_env = {k: v for k, v in os.environ.items() if k != "KANGD3_CPU_ONLY"}
        with tempfile.TemporaryDirectory() as td:
            lmp_dir = Path(td) / "lammps"
            (lmp_dir / "src").mkdir(parents=True)
            (lmp_dir / "cmake").mkdir(parents=True)
            (lmp_dir / "src" / "pair.h").write_text("// stub\n")
            cm = lmp_dir / "cmake" / "CMakeLists.txt"
            orig_cm = 'file(GLOB ALL_SOURCES "${LAMMPS_SOURCE_DIR}/*.cu")\n'
            cm.write_text(orig_cm)
            subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_dir)], env=base_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            report("install.sh detects /*.cu glob", 0.0 if cm.read_text() == orig_cm else 1.0, 0.5)
            proc_fmad = subprocess.run(
                [bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_dir)],
                env={**base_env, "KANGD3_FMAD": "invalid"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            report(
                "install.sh rejects invalid KANGD3_FMAD",
                0.0 if (proc_fmad.returncode != 0 and b"KANGD3_FMAD" in proc_fmad.stdout) else 1.0,
                0.5,
            )
            for bad_val in ("", "invalid"):
                proc_bad_cpu = subprocess.run(
                    [bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_dir)],
                    env={**base_env, "KANGD3_CPU_ONLY": bad_val},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                report(
                    f"install.sh rejects KANGD3_CPU_ONLY={bad_val!r}",
                    0.0 if (proc_bad_cpu.returncode != 0 and b"KANGD3_CPU_ONLY" in proc_bad_cpu.stdout) else 1.0,
                    0.5,
                )
            lmp_glob_cpu = Path(td) / "lmp_glob_cpu"
            (lmp_glob_cpu / "src").mkdir(parents=True)
            (lmp_glob_cpu / "cmake").mkdir(parents=True)
            (lmp_glob_cpu / "src" / "pair.h").write_text("// stub\n")
            (lmp_glob_cpu / "cmake" / "CMakeLists.txt").write_text(orig_cm)
            proc_glob_cpu = subprocess.run(
                [bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_glob_cpu)],
                env={**base_env, "KANGD3_CPU_ONLY": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            report(
                "install.sh rejects CPU-only on /*.cu glob tree",
                0.0
                if (
                    proc_glob_cpu.returncode != 0
                    and b"*.cu glob" in proc_glob_cpu.stdout
                    and not (lmp_glob_cpu / "src" / "pair_d3_kang.cpp").exists()
                )
                else 1.0,
                0.5,
            )
            if sys.platform != "win32":
                lmp_mv = Path(td) / "lmp_mv"
                stub_bin = Path(td) / "stub_bin"
                (lmp_mv / "src").mkdir(parents=True)
                (lmp_mv / "cmake").mkdir(parents=True)
                stub_bin.mkdir(parents=True)
                (lmp_mv / "src" / "pair.h").write_text("// stub\n")
                (lmp_mv / "cmake" / "CMakeLists.txt").write_text("# KANG-D3 pair d3/kang\n--fmad=true;--expt-relaxed-constexpr\n")
                fake_mv = stub_bin / "mv"
                fake_mv.write_text("#!/bin/sh\nexit 1\n")
                os.chmod(fake_mv, 0o755)
                proc_mv = subprocess.run(
                    [bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_mv)],
                    env={**base_env, "KANGD3_FMAD": "false", "PATH": f"{stub_bin}{os.pathsep}{base_env.get('PATH', '')}"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                tmp_left = (lmp_mv / "cmake" / "CMakeLists.txt.tmp_kangd3").exists()
                report("install.sh cleans up .tmp_kangd3 on mv failure", 0.0 if (proc_mv.returncode != 0 and not tmp_left) else 1.0, 0.5)

    # optional speed-ups: prune must not change anything, fast_math only the last digits
    print("prune / fast_math against the reference path, prune no + math strict (cutoffs 30 / 15 A)")
    for name, (numbers, pos, cell, pbc) in [("triclinic_small", struct_triclinic_small()),
                                            ("interface_ppf", struct_interface(False)),
                                            ("interface_ppp", struct_interface(True))]:
        for prec, tol_fast in (("fp64", 1e-12), ("fp32", 2e-5)):
            kw = dict(cutoff=rc, cn_cutoff=rcn, precision=prec, device=device, fast_math=False)
            base = D3("bj", "pbe", prune=False, **kw).compute(numbers, pos, cell, pbc)
            fmax = np.abs(base["forces"]).max()
            for damping in ("bj", "original"):
                b = base if damping == "bj" else D3(damping, "pbe", prune=False, **kw).compute(numbers, pos, cell, pbc)
                r = D3(damping, "pbe", prune=True, **kw).compute(numbers, pos, cell, pbc)
                report(f"{name} {prec} {damping} prune: max |dF| (must be 0)", np.abs(r["forces"] - b["forces"]).max(), 1e-300)
                report(f"{name} {prec} {damping} prune: |dE| (must be 0)", abs(r["energy"] - b["energy"]), 1e-300)
            kw["fast_math"] = True
            r = D3("bj", "pbe", prune=True, **kw).compute(numbers, pos, cell, pbc)
            report(f"{name} {prec} bj fast_math: max |dF| / max |F|", np.abs(r["forces"] - base["forces"]).max() / fmax, tol_fast)
            report(f"{name} {prec} bj fast_math: |dE| / |E|", abs(r["energy"] - base["energy"]) / abs(base["energy"]), tol_fast)

    if device == "gpu":
        numbers, pos, cell, pbc = struct_interface(True)
        for prec in ("fp64", "fp32"):
            d_sw = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision=prec, device="cpu")
            r_cpu = d_sw.compute(numbers, pos, cell, pbc)
            rc_sw = d_sw._lib.kangd3_set_options(d_sw._h, int(prec == "fp64"), 2, 0, 0.0, 1)
            if rc_sw != 0:
                raise RuntimeError(d_sw._lib.kangd3_error(d_sw._h).decode())
            r_gpu = d_sw.compute(numbers, pos, cell, pbc)
            tol_sw = 1e-12 if prec == "fp64" else 1e-5
            report(f"CPU->GPU handle switch ({prec}): |dE|/|E|", abs(r_gpu["energy"] - r_cpu["energy"]) / abs(r_cpu["energy"]), tol_sw)
            report(f"CPU->GPU handle switch ({prec}): max |dF|", np.abs(r_gpu["forces"] - r_cpu["forces"]).max(), tol_sw)
            rc_back = d_sw._lib.kangd3_set_options(d_sw._h, int(prec == "fp64"), 2, 0, 0.0, 0)
            if rc_back != 0:
                raise RuntimeError(d_sw._lib.kangd3_error(d_sw._h).decode())
            r_cpu2 = d_sw.compute(numbers, pos, cell, pbc)
            report(f"GPU->CPU handle switch ({prec}): |dE|/|E|", abs(r_cpu2["energy"] - r_cpu["energy"]) / abs(r_cpu["energy"]), 1e-12 if prec == "fp64" else 1e-5)
            report(f"GPU->CPU handle switch ({prec}): max |dF|", np.abs(r_cpu2["forces"] - r_cpu["forces"]).max(), 1e-12 if prec == "fp64" else 1e-5)
        ref = D3("bj", "pbe", precision="fp64", kernel="thread").compute(numbers, pos, cell, pbc)
        print("gpu: interface_ppp (1,002 atoms), default cutoffs, against fp64 one thread per atom")
        for tpa in (2, 8, 32, 128, 256, 512):
            r = D3("bj", "pbe", precision="fp64", threads_per_atom=tpa).compute(numbers, pos, cell, pbc)
            report(f"fp64 threads_per_atom {tpa}: max |dF| (eV/A)", np.abs(r["forces"] - ref["forces"]).max(), 1e-10)
        d = D3("bj", "pbe")
        r = d.compute(numbers, pos, cell, pbc)
        report(f"fp32 auto ({d.threads_per_atom} threads/atom): max |dF| (eV/A)", np.abs(r["forces"] - ref["forces"]).max(), 1e-5)
        report("fp32 auto: |dE| per atom (eV)", abs(r["energy"] - ref["energy"]) / len(numbers), 1e-6)

        # CUDA device switching check: test multi-GPU switch if >= 2 GPUs, and round-trip otherwise
        try:
            cudart = ctypes.CDLL("libcudart.so")
            ndev = ctypes.c_int(0)
            if cudart.cudaGetDeviceCount(ctypes.byref(ndev)) == 0 and ndev.value >= 1:
                d_dev = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device="gpu")
                r_dev0 = d_dev.compute(numbers, pos, cell, pbc)
                target = 1 if ndev.value >= 2 else 0
                if cudart.cudaSetDevice(target) == 0:
                    r_dev1 = d_dev.compute(numbers, pos, cell, pbc)
                    cudart.cudaSetDevice(0)
                    report(f"CUDA device {target} switch: |dE|/|E|", abs(r_dev1["energy"] - r_dev0["energy"]) / abs(r_dev0["energy"]), 1e-12)
                    report(f"CUDA device {target} switch: max |dF|", np.abs(r_dev1["forces"] - r_dev0["forces"]).max(), 1e-12)
        except OSError:
            pass

    # Regression checks (handle lifetime, validation, edge cases, install.sh guards)
    print(f"regression checks ({device})")
    # copy/deepcopy creates independent handles
    d_orig = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device)
    d_shallow = copy.copy(d_orig)
    d_deep = copy.deepcopy(d_orig)
    r_orig = d_orig.compute(numbers, pos, cell, pbc)
    del d_orig
    r_sh = d_shallow.compute(numbers, pos, cell, pbc)
    r_dp = d_deep.compute(numbers, pos, cell, pbc)
    report("copy.copy survives original del", abs(r_sh["energy"] - r_orig["energy"]), 1e-12)
    report("copy.deepcopy survives original del", abs(r_dp["energy"] - r_orig["energy"]), 1e-12)

    # forces-only C call fills requested atom_energy buffer with NaNs
    d_noev = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device)
    c_types_ae = d_noev._types(numbers)
    c_pos_ae = np.ascontiguousarray(pos, dtype=np.float64)
    c_lat_ae = np.ascontiguousarray(cell, dtype=np.float64)
    c_orig_ae = np.zeros(3, dtype=np.float64)
    c_pbc_ae = np.array([1, 1, 1], dtype=np.int32)
    c_ae = np.zeros(len(pos), dtype=np.float64)
    c_f_ae = np.zeros_like(c_pos_ae)
    c_e_ae = ctypes.c_double(0.0)
    assert d_noev._lib.kangd3_set_energy(d_noev._h, 0) == 0
    assert d_noev._lib.kangd3_compute(d_noev._h, len(c_pos_ae), c_pos_ae, c_types_ae, c_lat_ae, c_orig_ae, c_pbc_ae,
                                      ctypes.byref(c_e_ae), c_f_ae, None, c_ae) == 0
    report("forces-only C call sets atom_energy NaN", 0.0 if np.isnan(c_ae).all() else 1.0, 0.5)

    # empty input works on a fresh handle
    d_empty = D3("bj", "pbe", device=device)
    r_empty = d_empty.compute([], np.empty((0, 3)))
    report("fresh handle handles n=0", 0.0 if (r_empty["energy"] == 0.0 and r_empty["forces"].shape == (0, 3)) else 1.0, 0.5)

    # coincident atoms and non-finite options raise RuntimeError instead of silent NaN
    pos_dup = pos.copy()
    pos_dup[1] = pos_dup[0]
    for label, bad_call in [
        ("coincident atoms", lambda: D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device).compute(numbers, pos_dup, cell, pbc)),
        ("infinite cutoff", lambda: D3("bj", "pbe", cutoff=float("inf"), device=device)),
        ("NaN cell_width", lambda: D3("bj", "pbe", cell_width=float("nan"), device=device)),
    ]:
        try:
            bad_call()
            raised = False
        except RuntimeError:
            raised = True
        report(f"rejects {label}", 0.0 if raised else 1.0, 0.5)

    # non-integer atomic numbers and invalid pbc flags raise ValueError
    for label, bad_val in [
        ("fractional atomic number", lambda: D3("bj", "pbe", device=device).compute([6.7], np.zeros((1, 3)))),
        ("boolean atomic number", lambda: D3("bj", "pbe", device=device).compute([True], np.zeros((1, 3)))),
        ("invalid pbc=2", lambda: D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, device=device).compute(numbers, pos, cell, [2, 0, 0])),
    ]:
        try:
            bad_val()
            raised_v = False
        except ValueError:
            raised_v = True
        report(f"rejects {label}", 0.0 if raised_v else 1.0, 0.5)

    # explicit missing library path fails fast with OSError
    try:
        D3(library="/nonexistent/libkangd3_missing.so")
        missing_failed = False
    except OSError:
        missing_failed = True
    report("explicit missing library raises OSError", 0.0 if missing_failed else 1.0, 0.5)

    # fp32 fast_math=True does not drop long-range dimer (400 A, cutoff 450 A)
    dimer_pos = np.array([[0.0, 0.0, 0.0], [400.0, 0.0, 0.0]])
    dimer_nums = np.array([6, 6], dtype=np.int32)
    e_strict = D3("bj", "pbe", cutoff=450.0, cn_cutoff=20.0, precision="fp32", fast_math=False, device=device).compute(dimer_nums, dimer_pos)["energy"]
    e_fast = D3("bj", "pbe", cutoff=450.0, cn_cutoff=20.0, precision="fp32", fast_math=True, device=device).compute(dimer_nums, dimer_pos)["energy"]
    report("fp32 fast_math long-range dimer |dE|/|E|", abs(e_fast - e_strict) / abs(e_strict) if e_fast != 0.0 else 1.0, 1e-5)

    # 2D periodic slab with zero vacuum cell vector matches padded cell
    s_num, s_pos, s_cell, s_pbc = struct_interface(False)
    s_cell_zero = s_cell.copy()
    s_cell_zero[2] = 0.0
    r_pad = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device).compute(s_num, s_pos, s_cell, s_pbc)
    r_zero = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device).compute(s_num, s_pos, s_cell_zero, s_pbc)
    report("2D slab zero vacuum vector |dE|", abs(r_zero["energy"] - r_pad["energy"]), 1e-12)
    report("2D slab zero vacuum vector max |dF|", np.abs(r_zero["forces"] - r_pad["forces"]).max(), 1e-12)

    # install.sh ignores unrelated examples/*.cu globs and fails when cp fails
    if bash_exe:
        base_env = {k: v for k, v in os.environ.items() if k != "KANGD3_CPU_ONLY"}
        with tempfile.TemporaryDirectory() as td:
            lmp_ex = Path(td) / "lmp_ex"
            (lmp_ex / "src").mkdir(parents=True)
            (lmp_ex / "cmake").mkdir(parents=True)
            (lmp_ex / "src" / "pair.h").write_text("// stub\n")
            cm_ex = lmp_ex / "cmake" / "CMakeLists.txt"
            cm_ex.write_text('file(GLOB EX_SOURCES "examples/*.cu")\n')
            subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_ex)], env=base_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            report("install.sh ignores examples/*.cu glob", 0.0 if "pair_d3_kang.cu" in cm_ex.read_text() else 1.0, 0.5)
            cm_gpu = lmp_ex / "cmake" / "CMakeLists.txt"
            cm_gpu.write_text('file(GLOB GPU_SRCS "${LAMMPS_SOURCE_DIR}/GPU/*.cu")\n')
            subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_ex)], env=base_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            report("install.sh ignores GPU/*.cu subdir glob", 0.0 if "pair_d3_kang.cu" in cm_gpu.read_text() else 1.0, 0.5)
            if sys.platform != "win32":
                (lmp_ex / "src" / "pair_d3_kang.cu").write_text("// stale\n")
                stub_cp_bin = Path(td) / "stub_cp_bin"
                stub_cp_bin.mkdir(parents=True, exist_ok=True)
                fake_cp = stub_cp_bin / "cp"
                fake_cp.write_text('#!/bin/sh\necho "stub cp failed" >&2\nexit 1\n')
                os.chmod(fake_cp, 0o755)
                proc_ro = subprocess.run(
                    [bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_ex)],
                    env={**base_env, "PATH": f"{stub_cp_bin}{os.pathsep}{base_env.get('PATH', '')}"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                cp_fail_ok = (
                    proc_ro.returncode != 0
                    and b"stub cp failed" in proc_ro.stdout
                    and (lmp_ex / "src" / "pair_d3_kang.cu").read_text() == "// stale\n"
                )
                report("install.sh aborts when cp fails", 0.0 if cp_fail_ok else 1.0, 0.5)
            # install.sh copies Kokkos wrapper only when src/KOKKOS exists and refreshes on rerun
            lmp_nokk = Path(td) / "lmp_nokk"
            (lmp_nokk / "src").mkdir(parents=True)
            (lmp_nokk / "cmake").mkdir(parents=True)
            (lmp_nokk / "src" / "pair.h").write_text("// stub\n")
            (lmp_nokk / "cmake" / "CMakeLists.txt").write_text("# plain\n")
            subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_nokk)], env=base_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            report("install.sh skips KOKKOS dir when absent", 0.0 if not (lmp_nokk / "src" / "KOKKOS").exists() else 1.0, 0.5)
            lmp_kk = Path(td) / "lmp_kk"
            (lmp_kk / "src" / "KOKKOS").mkdir(parents=True)
            (lmp_kk / "cmake").mkdir(parents=True)
            (lmp_kk / "src" / "pair.h").write_text("// stub\n")
            (lmp_kk / "cmake" / "CMakeLists.txt").write_text("# KANG-D3 pair d3/kang\n--fmad=true;--expt-relaxed-constexpr\n")
            out_kk1 = subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_kk)], env=base_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
            out_kk2 = subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_kk)], env=base_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
            ok_kk1 = (
                (lmp_kk / "src" / "KOKKOS" / "pair_d3_kang_kokkos.h").is_file()
                and (lmp_kk / "src" / "KOKKOS" / "pair_d3_kang_kokkos.cpp").is_file()
                and "copied src/KOKKOS/pair_d3_kang_kokkos.h" in out_kk1
                and "copied src/KOKKOS/pair_d3_kang_kokkos.cpp" in out_kk1
            )
            ok_kk2 = (
                "unchanged src/KOKKOS/pair_d3_kang_kokkos.h" in out_kk2
                and "unchanged src/KOKKOS/pair_d3_kang_kokkos.cpp" in out_kk2
            )
            report("install.sh copies KOKKOS files even with existing mark", 0.0 if ok_kk1 else 1.0, 0.5)
            report("install.sh reports unchanged KOKKOS files on rerun", 0.0 if ok_kk2 else 1.0, 0.5)
            # CPU-only install.sh mode isolation, conflict rejection, and --uninstall
            proc_sw_cpu = subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_nokk)], env={**base_env, "KANGD3_CPU_ONLY": "1"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            report("install.sh rejects GPU->CPU switch without uninstall", 0.0 if (proc_sw_cpu.returncode != 0 and b"already has GPU KANG-D3" in proc_sw_cpu.stdout and not (lmp_nokk / "src" / "pair_d3_kang.cpp").exists()) else 1.0, 0.5)
            lmp_cpu_inst = Path(td) / "lmp_cpu_inst"
            (lmp_cpu_inst / "src" / "KOKKOS").mkdir(parents=True)
            (lmp_cpu_inst / "cmake").mkdir(parents=True)
            (lmp_cpu_inst / "src" / "pair.h").write_text("// stub\n")
            cm_cpu = lmp_cpu_inst / "cmake" / "CMakeLists.txt"
            cm_cpu.write_text("# plain cpu\n")
            subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_cpu_inst)], env={**base_env, "KANGD3_CPU_ONLY": "1"}, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            cpp_txt = (lmp_cpu_inst / "src" / "pair_d3_kang.cpp").read_text() if (lmp_cpu_inst / "src" / "pair_d3_kang.cpp").is_file() else ""
            cpu_inst_ok = (
                "#define KANGD3_CPU_ONLY 1" in cpp_txt
                and "# KANG-D3 pair d3/kang (CPU-only)" in cm_cpu.read_text()
                and not (lmp_cpu_inst / "src" / "pair_d3_kang.cu").exists()
                and not (lmp_cpu_inst / "src" / "KOKKOS" / "pair_d3_kang_kokkos.cpp").exists()
            )
            report("install.sh CPU-only generates .cpp and skips KOKKOS", 0.0 if cpu_inst_ok else 1.0, 0.5)
            proc_sw_gpu = subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), str(lmp_cpu_inst)], env=base_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            report("install.sh rejects CPU->GPU switch without uninstall", 0.0 if (proc_sw_gpu.returncode != 0 and b"already has CPU-only KANG-D3" in proc_sw_gpu.stdout and not (lmp_cpu_inst / "src" / "pair_d3_kang.cu").exists()) else 1.0, 0.5)
            subprocess.run([bash_exe, str(HERE.parent.parent / "install.sh"), "--uninstall", str(lmp_cpu_inst)], env=base_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            uninst_ok = (
                not (lmp_cpu_inst / "src" / "pair_d3_kang.cpp").exists()
                and not (lmp_cpu_inst / "src" / "pair_d3_kang.h").exists()
                and cm_cpu.read_text() == "# plain cpu\n"
            )
            report("install.sh --uninstall removes files and restores backup", 0.0 if uninst_ok else 1.0, 0.5)

    # P0 option parsing, version, and C API rcut3 sentinel checks
    report("package version is 0.2.0", 0.0 if __version__ == "0.2.0" else 1.0, 0.5)
    n_t, p_t, c_t, pbc_t = struct_triclinic_small()
    e_2b = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device=device).compute(n_t, p_t, c_t, pbc_t)["energy"]
    e_atm_off = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", atm="off", device=device).compute(n_t, p_t, c_t, pbc_t)["energy"]
    report("atm='off' matches two-body energy", abs(e_atm_off - e_2b), 1e-12)
    e_fm_off = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", fast_math="off", device=device).compute(n_t, p_t, c_t, pbc_t)["energy"]
    e_fm_false = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", fast_math=False, device=device).compute(n_t, p_t, c_t, pbc_t)["energy"]
    report("fast_math='off' matches fast_math=False", abs(e_fm_off - e_fm_false), 1e-12)
    e_np_prune = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", prune=np.bool_(False), device=device).compute(n_t, p_t, c_t, pbc_t)["energy"]
    report("prune=np.bool_(False) accepted", abs(e_np_prune - e_2b), 1e-12)
    for label, fn in [
        ("float threads_per_atom=2.9", lambda: D3(threads_per_atom=2.9, device=device)),
        ("bool threads_per_atom=True", lambda: D3(threads_per_atom=True, device=device)),
        ("rcut3 with atm=False", lambda: D3(atm=False, rcut3=10.0, device=device)),
        ("rcut3 > cn_cutoff", lambda: D3(atm=True, rcut3=25.0, cn_cutoff=20.0, device=device)),
    ]:
        try:
            fn()
            rejected_opt = False
        except ValueError:
            rejected_opt = True
        report(f"rejects {label}", 0.0 if rejected_opt else 1.0, 0.5)
    d_c_atm = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", atm=True, device=device)
    e_atm_pos = d_c_atm.compute(n_t, p_t, c_t, pbc_t)["energy"]
    assert d_c_atm._lib.kangd3_set_atm(d_c_atm._h, 1, -1.0) == 0
    e_atm_neg = d_c_atm.compute(n_t, p_t, c_t, pbc_t)["energy"]
    report("C API rcut3 <= 0 uses default", abs(e_atm_neg - e_atm_pos), 1e-12)

    # ATM forces-only (energy=False) must match energy=True forces within working-precision tolerance
    for prec, tol_nf in (("fp64", 1e-12), ("fp32", 1e-5)):
        d_atm_noev = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision=prec, kernel="block", atm=True, device=device)
        r_ev = d_atm_noev.compute(n_t, p_t, c_t, pbc_t, energy=True)
        r_noev = d_atm_noev.compute(n_t, p_t, c_t, pbc_t, energy=False)
        report(f"ATM forces-only ({prec}) vs full forces", np.abs(r_noev["forces"] - r_ev["forces"]).max() / np.abs(r_ev["forces"]).max(), tol_nf)
        report(f"ATM forces-only ({prec}) energy is NaN", 0.0 if np.isnan(r_noev["energy"]) else 1.0, 0.5)

    # rcut3 within 1e-12 boundary tolerance above cn_cutoff succeeds and matches rcut3 == cn_cutoff
    e_rc3_exact = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", atm=True, rcut3=rcn, device=device).compute(n_t, p_t, c_t, pbc_t)["energy"]
    e_rc3_tol = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", atm=True, rcut3=rcn * (1.0 + 5e-13), device=device).compute(n_t, p_t, c_t, pbc_t)["energy"]
    report("rcut3 within 1e-12 tolerance matches cn_cutoff", abs(e_rc3_tol - e_rc3_exact), 1e-12)

    # Direct C API call: non-periodic triclinic atoms outside [origin, origin + lat] must match shifted-inside reference
    d_c_tri = D3("bj", "pbe", cutoff=25.0, cn_cutoff=15.0, precision="fp64", device=device)
    tri_nums = np.array([13, 13, 6, 6], dtype=np.int32)
    tri_lat = np.array([[20.0, 0.0, 0.0], [30.0, 10.0, 0.0], [0.0, 0.0, 15.0]], dtype=np.float64)
    tri_orig = np.zeros(3, dtype=np.float64)
    tri_pbc = np.array([1, 0, 0], dtype=np.int32)
    tri_pos_out = np.array([[1.0, -24.0, 2.0], [1.5, -18.5, 3.0], [5.0, -20.0, 2.5], [10.0, -15.0, 4.0]], dtype=np.float64)
    tri_pos_in = tri_pos_out + np.array([0.0, 26.0, 0.0])
    tri_types = d_c_tri._types(tri_nums)
    e_out, e_in = ctypes.c_double(0.0), ctypes.c_double(0.0)
    f_out, f_in = np.zeros_like(tri_pos_out), np.zeros_like(tri_pos_in)
    assert d_c_tri._lib.kangd3_compute(d_c_tri._h, len(tri_pos_out), tri_pos_out, tri_types, tri_lat, tri_orig, tri_pbc, ctypes.byref(e_out), f_out, None, None) == 0
    tri_lat_big = tri_lat.copy()
    tri_lat_big[1] *= 3.0
    assert d_c_tri._lib.kangd3_compute(d_c_tri._h, len(tri_pos_in), tri_pos_in, tri_types, tri_lat_big, tri_orig, tri_pbc, ctypes.byref(e_in), f_in, None, None) == 0
    report("C API non-periodic triclinic outside box |dE|", abs(e_out.value - e_in.value), 1e-12)
    report("C API non-periodic triclinic outside box |dF|", np.abs(f_out - f_in).max(), 1e-12)

    # Auto-tuner reset, warm-up cap, getter properties, and ATM fast convergence
    if device == "gpu":
        n_if, p_if, c_if, pbc_if = struct_interface(True)
        d_tune = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", kernel="auto", device="gpu")
        n_steps_2b = 0
        for _ in range(300):
            d_tune.compute(n_if, p_if, c_if, pbc_if)
            n_steps_2b += 1
            if not d_tune.tuning:
                break
        report("kernel auto finishes tuning (<300 calls)", 0.0 if (not d_tune.tuning and 0 < n_steps_2b < 300) else 1.0, 0.5)
        report("tuned cell_width positive", 0.0 if d_tune.cell_width > 0.0 else 1.0, 0.5)
        report("tuned prune in {0,1}", 0.0 if d_tune.prune in (0, 1) else 1.0, 0.5)
        for label, setter in [
            ("set_cutoffs", lambda: d_tune._lib.kangd3_set_cutoffs(d_tune._h, rc - 1.0, rcn)),
            ("set_method", lambda: d_tune._lib.kangd3_set_method(d_tune._h, b"original", b"pbe")),
            ("set_atm", lambda: d_tune._lib.kangd3_set_atm(d_tune._h, 1, 10.0)),
        ]:
            assert setter() == 0
            still_tuning_before = d_tune.tuning
            d_tune.compute(n_if, p_if, c_if, pbc_if)
            still_tuning_after = d_tune.tuning
            report(f"auto-tuner resets after {label}", 0.0 if (still_tuning_before and still_tuning_after) else 1.0, 0.5)
        # ATM auto-tuning must skip 2-body tpa sweep and converge rapidly
        d_atm_auto = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", kernel="auto", atm=True, rcut3=10.0, device="gpu")
        n_steps_atm = 0
        for _ in range(80):
            r_atm_auto = d_atm_auto.compute(n_if, p_if, c_if, pbc_if)
            n_steps_atm += 1
            if not d_atm_auto.tuning:
                break
        report("ATM kernel auto finishes tuning (<=80 calls)", 0.0 if (not d_atm_auto.tuning and 0 < n_steps_atm <= 80) else 1.0, 0.5)
        r_atm_blk = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", kernel="block", atm=True, rcut3=10.0, device="gpu").compute(n_if, p_if, c_if, pbc_if)
        report("ATM kernel auto matches block |dF|", np.abs(r_atm_auto["forces"] - r_atm_blk["forces"]).max(), 1e-5)

    # extreme short-range heavy dimer in zero/zerom fp32 must remain finite (exercises both t6d6 and t8d8 guards)
    short_nums = np.array([55, 55], dtype=np.int32)   # Cs-Cs: at r = 0.01 A, both u6 > 615 and u8 > 505 overflow fp32
    short_pos = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]], dtype=np.float64)
    for short_range_damp, short_range_func in (("original", "pbe"), ("zerom", "b-p")):
        r_short_range = D3(short_range_damp, short_range_func, cutoff=rc, cn_cutoff=rcn, precision="fp32", device=device).compute(short_nums, short_pos)
        short_range_ok = bool(np.isfinite(r_short_range["energy"]) and np.isfinite(r_short_range["forces"]).all())
        report(f"short-range {short_range_damp}/{short_range_func} fp32 finite", 0.0 if short_range_ok else 1.0, 0.5)

    # alternating energy=False / energy=True steps during GPU kernel auto must converge cleanly on majority regime
    if device == "gpu":
        ref_mixed_ev = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute(n_if, p_if, c_if, pbc_if)
        d_mixed_ev = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", kernel="auto", device="gpu")
        for step in range(300):
            d_mixed_ev.compute(n_if, p_if, c_if, pbc_if, energy=(step % 5 == 0))
            if not d_mixed_ev.tuning:
                break
        report("kernel auto converges with mixed energy=T/F (<300 calls)", 0.0 if not d_mixed_ev.tuning else 1.0, 0.5)
        r_mixed_ev = d_mixed_ev.compute(n_if, p_if, c_if, pbc_if, energy=True)
        report("mixed energy=T/F post-tune forces match fp64", np.abs(r_mixed_ev["forces"] - ref_mixed_ev["forces"]).max(), 1e-5)

    # duplicate element types must deduplicate internally and match unique-type output bit-identically
    print(f"element deduplication ({device})")
    dedup_pos = np.array([
        [0.0, 0.0, 0.0],
        [1.4, 0.0, 0.0],
        [1.4, 1.1, 0.0],
        [0.0, 1.4, 0.2],
        [-0.8, 1.8, 0.3],
        [2.8, 0.2, 0.4],
        [3.9, 1.2, 0.1],
        [2.6, 1.7, -0.5],
    ], dtype=np.float64)
    dedup_cell = np.diag([25.0, 25.0, 25.0]).astype(np.float64)
    dedup_orig = np.zeros(3, dtype=np.float64)
    dedup_pbc = np.array([1, 1, 1], dtype=np.int32)
    dedup_dup_z = np.array([6, 6, 1, 8, 1], dtype=np.int32)
    dedup_dup_t = np.array([0, 1, 2, 3, 4, 1, 0, 4], dtype=np.int32)
    dedup_uniq_z = np.array([6, 1, 8], dtype=np.int32)
    dedup_uniq_t = np.array([0, 0, 1, 2, 1, 0, 0, 1], dtype=np.int32)
    for prec, use_atm in (("fp64", False), ("fp32", False), ("fp64", True)):
        d_dup = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision=prec, kernel="thread", atm=use_atm, rcut3=10.0 if use_atm else None, device=device)
        d_uniq = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision=prec, kernel="thread", atm=use_atm, rcut3=10.0 if use_atm else None, device=device)
        assert d_dup._lib.kangd3_set_elements(d_dup._h, len(dedup_dup_z), dedup_dup_z) == 0
        assert d_uniq._lib.kangd3_set_elements(d_uniq._h, len(dedup_uniq_z), dedup_uniq_z) == 0
        if prec == "fp64" and not use_atm:
            report("dedup unique_elements == 3 for 5 dup types", 0.0 if d_dup.unique_elements == 3 else 1.0, 0.5)
        e_d, e_u = ctypes.c_double(0.0), ctypes.c_double(0.0)
        f_d, f_u = np.zeros_like(dedup_pos), np.zeros_like(dedup_pos)
        w_d, w_u = np.zeros(6, dtype=np.float64), np.zeros(6, dtype=np.float64)
        assert d_dup._lib.kangd3_compute(d_dup._h, len(dedup_pos), dedup_pos, dedup_dup_t, dedup_cell, dedup_orig, dedup_pbc, ctypes.byref(e_d), f_d, w_d, None) == 0
        assert d_uniq._lib.kangd3_compute(d_uniq._h, len(dedup_pos), dedup_pos, dedup_uniq_t, dedup_cell, dedup_orig, dedup_pbc, ctypes.byref(e_u), f_u, w_u, None) == 0
        tag = f"{prec}{'_atm' if use_atm else ''}"
        report(f"dedup {tag} energy bitwise match", abs(e_d.value - e_u.value), 1e-300)
        report(f"dedup {tag} forces bitwise match", float(np.abs(f_d - f_u).max()), 1e-300)
        report(f"dedup {tag} virial bitwise match", float(np.abs(w_d - w_u).max()), 1e-300)
        if prec == "fp64" and not use_atm:
            bad_t = dedup_dup_t.copy()
            bad_t[0] = 5
            rc_oob = d_dup._lib.kangd3_compute(d_dup._h, len(dedup_pos), dedup_pos, bad_t, dedup_cell, dedup_orig, dedup_pbc, ctypes.byref(e_d), f_d, w_d, None)
            report("dedup rejects user type == nt_user (5)", 0.0 if rc_oob != 0 else 1.0, 0.5)

    # non-periodic vacuum quantization keeps offsets_gen constant under small displacements and rebuilds on large jump
    print(f"non-periodic box cache ({device})")
    rng_vac = np.random.default_rng(42)
    vac_base_pos = rng_vac.uniform(0.0, 18.0, size=(12, 3))
    vac_base_pos += np.arange(12)[:, None] * 0.25  # keep atoms well separated
    vac_nums = np.array([6, 6, 6, 6, 1, 1, 1, 1, 8, 8, 8, 8], dtype=np.int32)
    vac_cell = np.diag([200.0, 200.0, 200.0]).astype(np.float64)
    vac_ref_cell = np.diag([400.0, 400.0, 400.0]).astype(np.float64)
    d_vac = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device=device)
    d_vac_ref = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device=device)
    r_vac_0 = d_vac.compute(vac_nums, vac_base_pos, vac_cell, [False, False, False])
    r_vac_0_ref = d_vac_ref.compute(vac_nums, vac_base_pos, vac_ref_cell, [True, True, True])
    gen_vac_0 = d_vac.offsets_gen
    report("vacuum box initial matches 400 A ref |dE|", abs(r_vac_0["energy"] - r_vac_0_ref["energy"]), 1e-12)
    report("vacuum box initial matches 400 A ref |dF|", float(np.abs(r_vac_0["forces"] - r_vac_0_ref["forces"]).max()), 1e-12)
    vac_cur = vac_base_pos.copy()
    for _ in range(30):
        vac_cur = vac_base_pos + rng_vac.uniform(-0.1, 0.1, size=vac_base_pos.shape)
        r_vac_step = d_vac.compute(vac_nums, vac_cur, vac_cell, [False, False, False])
    gen_vac_30 = d_vac.offsets_gen
    r_vac_30_ref = d_vac_ref.compute(vac_nums, vac_cur, vac_ref_cell, [True, True, True])
    report("vacuum box offsets_gen unchanged over 30 small steps", 0.0 if (gen_vac_0 == 1 and gen_vac_30 == gen_vac_0) else 1.0, 0.5)
    report("vacuum box step 29 matches 400 A ref |dE|", abs(r_vac_step["energy"] - r_vac_30_ref["energy"]), 1e-12)
    report("vacuum box step 29 matches 400 A ref |dF|", float(np.abs(r_vac_step["forces"] - r_vac_30_ref["forces"]).max()), 1e-12)
    vac_jump = vac_cur.copy()
    vac_jump[0, 0] = vac_cur[:, 0].max() + 20.0
    r_vac_jump = d_vac.compute(vac_nums, vac_jump, vac_cell, [False, False, False])
    r_vac_jump_ref = d_vac_ref.compute(vac_nums, vac_jump, vac_ref_cell, [True, True, True])
    report("vacuum box offsets_gen increments on large jump", 0.0 if d_vac.offsets_gen > gen_vac_30 else 1.0, 0.5)
    report("vacuum box jump matches 400 A ref |dE|", abs(r_vac_jump["energy"] - r_vac_jump_ref["energy"]), 1e-12)
    report("vacuum box jump matches 400 A ref |dF|", float(np.abs(r_vac_jump["forces"] - r_vac_jump_ref["forces"]).max()), 1e-12)
    # Triclinic mixed-periodicity non-periodic stability
    vac_tri_lat = np.array([[20.0, 0.0, 0.0], [10.0, 20.0, 0.0], [0.0, 0.0, 200.0]], dtype=np.float64)
    vac_tri_pos = np.array([[2.0, 2.0, 10.0], [4.0, 5.0, 12.0], [8.0, 7.0, 14.5], [12.0, 11.0, 17.0]], dtype=np.float64)
    vac_tri_nums = np.array([13, 13, 6, 8], dtype=np.int32)
    d_vac_tri = D3("bj", "pbe", cutoff=25.0, cn_cutoff=15.0, precision="fp64", kernel="thread", device=device)
    d_vac_tri.compute(vac_tri_nums, vac_tri_pos, vac_tri_lat, [True, False, False])
    gen_tri_0 = d_vac_tri.offsets_gen
    for _ in range(10):
        vac_tri_step = vac_tri_pos + rng_vac.uniform(-0.05, 0.05, size=vac_tri_pos.shape)
        r_vac_tri = d_vac_tri.compute(vac_tri_nums, vac_tri_step, vac_tri_lat, [True, False, False])
    report("vacuum triclinic offsets_gen stable over 10 steps", 0.0 if d_vac_tri.offsets_gen == gen_tri_0 else 1.0, 0.5)
    vac_tri_ref_lat = vac_tri_lat.copy()
    vac_tri_ref_lat[1] *= 10.0
    vac_tri_ref_lat[2] *= 2.0
    r_vac_tri_ref = D3("bj", "pbe", cutoff=25.0, cn_cutoff=15.0, precision="fp64", kernel="thread", device=device).compute(vac_tri_nums, vac_tri_step, vac_tri_ref_lat, [True, True, True])
    report("vacuum triclinic step 10 matches ref |dF|", float(np.abs(r_vac_tri["forces"] - r_vac_tri_ref["forces"]).max()), 1e-12)

    # GPU autotuner VdwMinBlocks runtime occupancy cap & conditional wfac=0.20 expansion
    if device == "gpu":
        print("GPU autotuner occupancy-cap and wfac=0.20 checks")
        report("fp32 auto vdw_cap in {0, 1}", 0.0 if d_tune.vdw_cap in (0, 1) else 1.0, 0.5)
        # Tile interface_ppp 3x3x1 (~9,018 atoms) so RTX 4090 selects tpa <= 32 and actually runs the cap_trials_left trial
        cap_shifts = [ix * c_if[0] + iy * c_if[1] for ix in range(3) for iy in range(3)]
        n_cap = np.tile(n_if, len(cap_shifts))
        p_cap = np.concatenate([p_if + sh for sh in cap_shifts])
        c_cap = c_if * np.array([[3.0], [3.0], [1.0]])
        d_cap_big = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", kernel="auto", prune=False, device="gpu")
        for _ in range(300):
            r_cap_big = d_cap_big.compute(n_cap, p_cap, c_cap, pbc_if)
            if not d_cap_big.tuning:
                break
        r_cap_big_ref = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="block", device="gpu").compute(n_cap, p_cap, c_cap, pbc_if)
        report("large fp32 auto (prune=False) converges", 0.0 if not d_cap_big.tuning else 1.0, 0.5)
        report("large fp32 auto exercises tpa <= 32", 0.0 if (1 <= d_cap_big.threads_per_atom <= 32) else 1.0, 0.5)
        report("large fp32 auto vdw_cap in {0, 1}", 0.0 if d_cap_big.vdw_cap in (0, 1) else 1.0, 0.5)
        report("large fp32 auto matches fp64 |dF|", np.abs(r_cap_big["forces"] - r_cap_big_ref["forces"]).max(), 1e-5)
        d_fp64_auto = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="auto", device="gpu")
        for _ in range(300):
            r_fp64_auto = d_fp64_auto.compute(n_if, p_if, c_if, pbc_if)
            if not d_fp64_auto.tuning:
                break
        wbase_rc = max(rcn, (21.1670904 / 50.2021628) * rc)
        report("fp64 auto converges (<300 calls)", 0.0 if not d_fp64_auto.tuning else 1.0, 0.5)
        report("fp64 auto keeps vdw_cap == 1", 0.0 if d_fp64_auto.vdw_cap == 1 else 1.0, 0.5)
        report("fp64 auto cell_width positive", 0.0 if d_fp64_auto.cell_width > 0.0 else 1.0, 0.5)
        report("ATM auto skips wfac=0.20 (>= 0.25*wbase)", 0.0 if d_atm_auto.cell_width >= 0.25 * wbase_rc - 1e-6 else 1.0, 0.5)
        report("fp64 auto matches thread |dF|", np.abs(r_fp64_auto["forces"] - ref_mixed_ev["forces"]).max(), 1e-10)

        # PyTorch CUDA zero-copy compute_torch checks (skipped cleanly when torch/CUDA unavailable)
        try:
            import torch  # noqa: PLC0415
            has_cuda_torch = bool(torch.cuda.is_available())
        except ImportError:
            torch = None
            has_cuda_torch = False
        if not has_cuda_torch:
            print("PyTorch CUDA not available: compute_torch checks skipped")
        else:
            print("PyTorch CUDA zero-copy checks")
            for name_t, (nums_t, pos_t, cell_t, pbc_loop) in [
                ("triclinic_small", struct_triclinic_small()),
                ("interface_ppp", struct_interface(True)),
                ("interface_ppf", struct_interface(False)),
            ]:
                for prec_t, tol_t in (("fp64", 1e-13), ("fp32", 1e-6)):
                    # triclinic_small (32 FCC Al in 8.1 A tilted box) has ~1e4 force cancellation under 1-ULP FMA differences
                    tol_f_t = 1e-11 if (prec_t == "fp64" and name_t == "triclinic_small") else tol_t
                    d_ref_t = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision=prec_t, kernel="thread", device="gpu")
                    d_pt_t = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision=prec_t, kernel="thread", device="gpu")
                    ref_t = d_ref_t.compute(nums_t, pos_t, cell_t, pbc_loop, atom_energies=True)
                    nums_g = torch.as_tensor(nums_t, dtype=torch.int32, device="cuda")
                    pos_g = torch.as_tensor(pos_t, dtype=torch.float64, device="cuda")
                    pt_t = d_pt_t.compute_torch(nums_g, pos_g, cell_t, pbc_loop, atom_energies=True)
                    torch.cuda.synchronize()
                    is_gpu = pt_t["forces"].is_cuda and pt_t["energy"].is_cuda and pt_t["virial"].is_cuda
                    report(f"torch {name_t} {prec_t} outputs on CUDA", 0.0 if is_gpu else 1.0, 0.5)
                    report(f"torch {name_t} {prec_t} |dE|/|E|", abs(pt_t["energy"].item() - ref_t["energy"]) / abs(ref_t["energy"]), tol_t)
                    report(f"torch {name_t} {prec_t} max |dF|", float(np.abs(pt_t["forces"].cpu().numpy() - ref_t["forces"]).max()) / float(np.abs(ref_t["forces"]).max()), tol_f_t)
                    report(f"torch {name_t} {prec_t} max |dW|", float(np.abs(pt_t["virial"].cpu().numpy() - ref_t["virial"]).max()) / float(np.abs(ref_t["virial"]).max()), tol_t)
                    report(f"torch {name_t} {prec_t} max |dAE|", float(np.abs(pt_t["energies"].cpu().numpy() - ref_t["energies"]).max()) / float(np.abs(ref_t["energies"]).max()), tol_t)
                    if all(pbc_loop):
                        report(f"torch {name_t} {prec_t} max |dStress|", float(np.abs(pt_t["stress"].cpu().numpy() - ref_t["stress"]).max()) / float(np.abs(ref_t["stress"]).max()), tol_t)

            # Single-cell (ncells == 1) vs multi-cell (ncells > 1)
            n_tc, p_tc, c_tc, pbc_tc = struct_triclinic_small()
            nums_tc_g = torch.as_tensor(n_tc, dtype=torch.int32, device="cuda")
            pos_tc_g = torch.as_tensor(p_tc, dtype=torch.float64, device="cuda")
            for cw_tc in (1000.0, 8.0):
                r_ref_cw = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", cell_width=cw_tc, device="gpu").compute(n_tc, p_tc, c_tc, pbc_tc)
                r_pt_cw = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", cell_width=cw_tc, device="gpu").compute_torch(nums_tc_g, pos_tc_g, c_tc, pbc_tc)
                torch.cuda.synchronize()
                report(f"torch cw={cw_tc:.0f} |dF|/|F|", float(np.abs(r_pt_cw["forces"].cpu().numpy() - r_ref_cw["forces"]).max()) / float(np.abs(r_ref_cw["forces"]).max()), 1e-11)

            # float32 positions & float32 out_forces, plus mixed fp64 pos -> fp32 out_forces
            r_ref_32 = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", kernel="thread", device="gpu").compute(n_tc, p_tc, c_tc, pbc_tc)
            pos_tc_f32 = pos_tc_g.float()
            out_f32 = torch.empty((len(n_tc), 3), dtype=torch.float32, device="cuda")
            r_pt_f32 = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", kernel="thread", device="gpu").compute_torch(nums_tc_g, pos_tc_f32, c_tc, pbc_tc, out_forces=out_f32)
            torch.cuda.synchronize()
            report("torch fp32 pos+forces max |dF|/|F|", float(np.abs(r_pt_f32["forces"].cpu().numpy() - r_ref_32["forces"]).max()) / float(np.abs(r_ref_32["forces"]).max()), 1e-5)
            out_mix32 = torch.empty((len(n_tc), 3), dtype=torch.float32, device="cuda")
            r_pt_mix32 = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute_torch(nums_tc_g, pos_tc_g, c_tc, pbc_tc, out_forces=out_mix32)
            r_ref_64 = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute(n_tc, p_tc, c_tc, pbc_tc)
            torch.cuda.synchronize()
            report("torch fp64 pos + fp32 forces max |dF|/|F|", float(np.abs(r_pt_mix32["forces"].cpu().numpy() - r_ref_64["forces"]).max()) / float(np.abs(r_ref_64["forces"]).max()), 1e-6)

            # Non-contiguous strided slice and LayoutLeft (column-major) positions + out_forces
            pos_padded = torch.zeros((len(n_tc), 6), dtype=torch.float64, device="cuda")
            pos_padded[:, ::2] = pos_tc_g
            pos_strided = pos_padded[:, ::2]
            out_ll = torch.empty((3, len(n_tc)), dtype=torch.float64, device="cuda").t()
            assert out_ll.stride(0) == 1 and out_ll.stride(1) == len(n_tc)
            r_pt_str = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute_torch(nums_tc_g, pos_strided, c_tc, pbc_tc, out_forces=out_ll)
            torch.cuda.synchronize()
            report("torch strided pos + LayoutLeft out_forces", float(np.abs(r_pt_str["forces"].cpu().numpy() - r_ref_64["forces"]).max()) / float(np.abs(r_ref_64["forces"]).max()), 1e-11)
            pos_ll = pos_tc_g.t().contiguous().t()
            assert pos_ll.stride(0) == 1 and pos_ll.stride(1) == len(n_tc)
            r_pt_ll = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute_torch(nums_tc_g, pos_ll, c_tc, pbc_tc)
            torch.cuda.synchronize()
            report("torch LayoutLeft pos max |dF|/|F|", float(np.abs(r_pt_ll["forces"].cpu().numpy() - r_ref_64["forces"]).max()) / float(np.abs(r_ref_64["forces"]).max()), 1e-11)

            # Accumulate mode (+=)
            out_acc = torch.full((len(n_tc), 3), 1.5, dtype=torch.float64, device="cuda")
            D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute_torch(nums_tc_g, pos_tc_g, c_tc, pbc_tc, out_forces=out_acc, accumulate=True)
            torch.cuda.synchronize()
            report("torch accumulate (+=1.5) max |dF|/|F|", float(np.abs((out_acc.cpu().numpy() - 1.5) - r_ref_64["forces"]).max()) / float(np.abs(r_ref_64["forces"]).max()), 1e-11)

            # Forces-only (energy=False, async no-D2H path)
            d_pt_nf = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu")
            r_pt_nf = d_pt_nf.compute_torch(nums_tc_g, pos_tc_g, c_tc, pbc_tc, energy=False)
            torch.cuda.synchronize()
            report("torch energy=False forces match", float(np.abs(r_pt_nf["forces"].cpu().numpy() - r_ref_64["forces"]).max()) / float(np.abs(r_ref_64["forces"]).max()), 1e-11)
            report("torch energy=False energy/virial NaN", 0.0 if (torch.isnan(r_pt_nf["energy"]).item() and torch.isnan(r_pt_nf["virial"]).all().item()) else 1.0, 0.5)

            # ATM three-body (fp64 and fp32)
            for prec_a, tol_a in (("fp64", 1e-11), ("fp32", 1e-5)):
                r_ref_a = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision=prec_a, kernel="block", atm=True, rcut3=10.0, device="gpu").compute(n_tc, p_tc, c_tc, pbc_tc)
                r_pt_a = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision=prec_a, kernel="block", atm=True, rcut3=10.0, device="gpu").compute_torch(nums_tc_g, pos_tc_g, c_tc, pbc_tc)
                torch.cuda.synchronize()
                report(f"torch ATM {prec_a} |dE|/|E|", abs(r_pt_a["energy"].item() - r_ref_a["energy"]) / abs(r_ref_a["energy"]), tol_a)
                report(f"torch ATM {prec_a} max |dF|/|F|", float(np.abs(r_pt_a["forces"].cpu().numpy() - r_ref_a["forces"]).max()) / float(np.abs(r_ref_a["forces"]).max()), tol_a)

            # Non-periodic cell=None + offsets_gen stability
            vac_np_pos_g = torch.as_tensor(vac_base_pos, dtype=torch.float64, device="cuda")
            vac_np_num_g = torch.as_tensor(vac_nums, dtype=torch.int32, device="cuda")
            d_pt_np = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu")
            d_pt_np.set_elements([6, 1, 8])
            r_pt_np0 = d_pt_np.compute_torch(vac_np_num_g, vac_np_pos_g, cell=None, pbc=False)
            g_pt0 = d_pt_np.offsets_gen
            g_pt = torch.Generator(device="cuda").manual_seed(7)
            for _ in range(10):
                noise_pt = (torch.rand(vac_np_pos_g.shape, dtype=torch.float64, device="cuda", generator=g_pt) - 0.5) * 0.1
                vac_np_step = vac_np_pos_g + noise_pt
                r_pt_np = d_pt_np.compute_torch(vac_np_num_g, vac_np_step, cell=None, pbc=False)
            r_np_ref = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute(vac_nums, vac_np_step.cpu().numpy(), vac_ref_cell, [True, True, True])
            report("torch non-periodic offsets_gen stable", 0.0 if d_pt_np.offsets_gen == g_pt0 else 1.0, 0.5)
            report("torch non-periodic cell=None matches ref |dF|", float(np.abs(r_pt_np["forces"].cpu().numpy() - r_np_ref["forces"]).max()), 1e-12)
            assert torch.isfinite(r_pt_np0["energy"]).item()

            # Empty tensor n=0 (both energy=True and energy=False)
            d_pt_empty = D3("bj", "pbe", precision="fp64", device="gpu")
            e0_z = torch.empty((0,), dtype=torch.int32, device="cuda")
            e0_p = torch.empty((0, 3), dtype=torch.float64, device="cuda")
            r_pt_e0 = d_pt_empty.compute_torch(e0_z, e0_p, c_tc, pbc_tc)
            report("torch n=0 empty tensor ok", 0.0 if (r_pt_e0["forces"].shape == (0, 3) and r_pt_e0["energy"].item() == 0.0) else 1.0, 0.5)
            r_pt_e0_nf = d_pt_empty.compute_torch(e0_z, e0_p, c_tc, pbc_tc, energy=False)
            report("torch n=0 energy=False returns NaN", 0.0 if (torch.isnan(r_pt_e0_nf["energy"]).item() and torch.isnan(r_pt_e0_nf["virial"]).all().item()) else 1.0, 0.5)

            # kernel="auto" async monitor (cudaEventQuery) lifecycle over tuning + steady-state steps
            d_pt_auto = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp32", kernel="auto", device="gpu")
            for _ in range(300):
                d_pt_auto.compute_torch(nums_tc_g, pos_tc_g, c_tc, pbc_tc, energy=False)
                if not d_pt_auto.tuning:
                    break
            for _ in range(15):
                r_pt_auto = d_pt_auto.compute_torch(nums_tc_g, pos_tc_g, c_tc, pbc_tc, energy=False)
            torch.cuda.synchronize()
            report("torch kernel=auto converges (energy=False)", 0.0 if not d_pt_auto.tuning else 1.0, 0.5)
            report("torch kernel=auto matches fp64 |dF|/|F|", float(np.abs(r_pt_auto["forces"].cpu().numpy() - r_ref_64["forces"]).max()) / float(np.abs(r_ref_64["forces"]).max()), 1e-5)

            # _torch_num_cache invalidation: in-place mutation, strided view aliasing, and GC reuse
            d_pt_nc = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu")
            z_mut = torch.tensor([6, 6, 1, 1], dtype=torch.int32, device="cuda")
            e_mut1 = d_pt_nc.compute_torch(z_mut, pos_tc_g[:4], c_tc, pbc_tc)["energy"].item()
            z_mut[0] = 8
            e_mut2 = d_pt_nc.compute_torch(z_mut, pos_tc_g[:4], c_tc, pbc_tc)["energy"].item()
            e_mut2_ref = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute([8, 6, 1, 1], p_tc[:4], c_tc, pbc_tc)["energy"]
            report("torch num_cache invalidates on in-place edit", 0.0 if (abs(e_mut1 - e_mut2) > 1e-6 and abs(e_mut2 - e_mut2_ref) < 1e-12) else 1.0, 0.5)
            z_mat = torch.tensor([[6, 8], [1, 1]], dtype=torch.int32, device="cuda")
            e_row = d_pt_nc.compute_torch(z_mat[0, :], pos_tc_g[:2], c_tc, pbc_tc)["energy"].item()
            e_col = d_pt_nc.compute_torch(z_mat[:, 0], pos_tc_g[:2], c_tc, pbc_tc)["energy"].item()
            e_col_ref = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute([6, 1], p_tc[:2], c_tc, pbc_tc)["energy"]
            report("torch num_cache distinguishes strided views", 0.0 if (abs(e_row - e_col) > 1e-6 and abs(e_col - e_col_ref) < 1e-12) else 1.0, 0.5)

            # Direct C API check: KANGD3_DEV_TYPE_1BASED + d_atom_virial (LayoutRight & LayoutLeft)
            d_pt_1b = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu")
            d_pt_1b.set_elements(np.unique(n_tc))
            z_1b_g = torch.as_tensor([d_pt_1b._type_of[int(z)] + 1 for z in n_tc], dtype=torch.int32, device="cuda")
            f_1b_g = torch.empty((len(n_tc), 3), dtype=torch.float64, device="cuda")
            v_1b_ll = torch.empty((6, len(n_tc)), dtype=torch.float64, device="cuda").t()
            c_e_1b = ctypes.c_double(0.0)
            c_w_1b = np.zeros(6, dtype=np.float64)
            rc_1b = d_pt_1b._lib.kangd3_compute_device(
                d_pt_1b._h, len(n_tc),
                ctypes.c_void_p(int(pos_tc_g.data_ptr())), 3, 1,
                ctypes.c_void_p(int(z_1b_g.data_ptr())),
                np.ascontiguousarray(c_tc, dtype=np.float64), np.zeros(3, dtype=np.float64), np.array([1, 1, 1], dtype=np.int32),
                ctypes.byref(c_e_1b),
                ctypes.c_void_p(int(f_1b_g.data_ptr())), 3, 1,
                c_w_1b.ctypes.data_as(ctypes.c_void_p),
                None,
                ctypes.c_void_p(int(v_1b_ll.data_ptr())), 1, len(n_tc),
                1 << 3, None,  # KANGD3_DEV_TYPE_1BASED
            )
            assert rc_1b == 0
            v_sum_1b = v_1b_ll.sum(dim=0).cpu().numpy()
            report("C API TYPE_1BASED + LayoutLeft d_atom_virial", float(np.abs(v_sum_1b - r_ref_64["virial"]).max()) / float(np.abs(r_ref_64["virial"]).max()), 1e-12)
            report("C API TYPE_1BASED host virial match", float(np.abs(c_w_1b - r_ref_64["virial"]).max()) / float(np.abs(r_ref_64["virial"]).max()), 1e-12)

            # Multi-damping / multi-functional compute_torch parity (4 dampings x 7 functionals)
            for damp_m, func_m in (
                ("bj", "r2scan"),
                ("bj", "ssb"),
                ("original", "pbe"),
                ("original", "m062x"),
                ("zerom", "pbe"),
                ("zerom", "b2-plyp"),
                ("bjm", "b3-lyp"),
            ):
                nums_if_g = torch.as_tensor(n_if, dtype=torch.int32, device="cuda")
                pos_if_g = torch.as_tensor(p_if, dtype=torch.float64, device="cuda")
                for prec_m, tol_m in (("fp64", 1e-11), ("fp32", 1e-5)):
                    r_ref_m = D3(damp_m, func_m, cutoff=rc, cn_cutoff=rcn, precision=prec_m, kernel="thread", device="gpu").compute(n_if, p_if, c_if, pbc_if)
                    r_pt_m = D3(damp_m, func_m, cutoff=rc, cn_cutoff=rcn, precision=prec_m, kernel="thread", device="gpu").compute_torch(nums_if_g, pos_if_g, c_if, pbc_if)
                    torch.cuda.synchronize()
                    de_m = abs(r_pt_m["energy"].item() - r_ref_m["energy"]) / max(abs(r_ref_m["energy"]), 1e-12)
                    df_m = float(np.abs(r_pt_m["forces"].cpu().numpy() - r_ref_m["forces"]).max()) / max(float(np.abs(r_ref_m["forces"]).max()), 1e-12)
                    dw_m = float(np.abs(r_pt_m["virial"].cpu().numpy() - r_ref_m["virial"]).max()) / max(float(np.abs(r_ref_m["virial"]).max()), 1e-12)
                    ds_m = float(np.abs(r_pt_m["stress"].cpu().numpy() - r_ref_m["stress"]).max()) / max(float(np.abs(r_ref_m["stress"]).max()), 1e-12)
                    report(f"torch {damp_m}/{func_m} {prec_m} max rel err", float(np.max([de_m, df_m, dw_m, ds_m])), tol_m)
            # Forces-only (energy=False) on zerom/pbe
            r_zm_ref = D3("zerom", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute(n_if, p_if, c_if, pbc_if)
            r_zm_nf = D3("zerom", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="thread", device="gpu").compute_torch(
                torch.as_tensor(n_if, dtype=torch.int32, device="cuda"),
                torch.as_tensor(p_if, dtype=torch.float64, device="cuda"),
                c_if,
                pbc_if,
                energy=False,
            )
            torch.cuda.synchronize()
            report(
                "torch zerom/pbe energy=False forces match",
                float(np.abs(r_zm_nf["forces"].cpu().numpy() - r_zm_ref["forces"]).max()) / max(float(np.abs(r_zm_ref["forces"]).max()), 1e-12),
                1e-11,
            )
            report(
                "torch zerom/pbe energy=False E/W NaN",
                0.0 if (torch.isnan(r_zm_nf["energy"]).item() and torch.isnan(r_zm_nf["virial"]).all().item()) else 1.0,
                0.5,
            )

            # Fail-closed error checks
            d_pt_chk = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device="gpu")
            for label_pt, fn_pt, exc_pt in [
                ("CPU positions tensor", lambda: d_pt_chk.compute_torch(nums_tc_g, pos_tc_g.cpu(), c_tc, pbc_tc), ValueError),
                ("requires_grad=True pos", lambda: d_pt_chk.compute_torch(nums_tc_g, pos_tc_g.clone().requires_grad_(True), c_tc, pbc_tc), ValueError),
                ("accumulate without out_forces", lambda: d_pt_chk.compute_torch(nums_tc_g, pos_tc_g, c_tc, pbc_tc, accumulate=True), ValueError),
                ("zero pos stride", lambda: d_pt_chk.compute_torch(nums_tc_g, pos_tc_g[:1].expand(len(n_tc), 3), c_tc, pbc_tc), ValueError),
                ("CPU handle compute_torch", lambda: D3("bj", "pbe", device="cpu").compute_torch(nums_tc_g, pos_tc_g, c_tc, pbc_tc), RuntimeError),
                ("NaN device position", lambda: d_pt_chk.compute_torch(nums_tc_g, torch.where(torch.arange(pos_tc_g.numel(), device="cuda").reshape(pos_tc_g.shape) == 0, torch.tensor(float("nan"), dtype=torch.float64, device="cuda"), pos_tc_g), c_tc, pbc_tc), RuntimeError),
            ]:
                try:
                    fn_pt()
                    bad_pt = False
                except exc_pt:
                    bad_pt = True
                report(f"torch rejects {label_pt}", 0.0 if bad_pt else 1.0, 0.5)
            d_pt_lock = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", device="gpu")
            d_pt_lock.set_elements([6])
            for lbl_lk, num_lk in [
                ("CUDA unregistered", torch.tensor([6, 8], dtype=torch.int32, device="cuda")),
                ("CPU unregistered", np.array([6, 8], dtype=np.int32)),
            ]:
                try:
                    d_pt_lock.compute_torch(num_lk, pos_tc_g[:2], c_tc, pbc_tc)
                    unreg_rej = False
                except RuntimeError:
                    unreg_rej = True
                report(f"torch rejects {lbl_lk} after set_elements", 0.0 if unreg_rej else 1.0, 0.5)
            pos_dup_g = pos_tc_g.clone()
            pos_dup_g[1] = pos_dup_g[0]
            try:
                d_pt_chk.compute_torch(nums_tc_g, pos_dup_g, c_tc, pbc_tc)
                dup_rej = False
            except RuntimeError:
                dup_rej = True
            report("torch rejects coincident device atoms", 0.0 if dup_rej else 1.0, 0.5)

            # Negative-stride / overlapping-stride check via direct C API
            c_e_bad = ctypes.c_double(0.0)
            rc_ov = d_pt_chk._lib.kangd3_compute_device(
                d_pt_chk._h, len(n_tc),
                ctypes.c_void_p(int(pos_tc_g.data_ptr())), 3, 1,
                ctypes.c_void_p(int(torch.zeros(len(n_tc), dtype=torch.int32, device="cuda").data_ptr())),
                np.ascontiguousarray(c_tc, dtype=np.float64), np.zeros(3, dtype=np.float64), np.array([1, 1, 1], dtype=np.int32),
                ctypes.byref(c_e_bad),
                ctypes.c_void_p(int(out_acc.data_ptr())), 2, 1,
                None, None, None, 6, 1, 0, None,
            )
            report("C API device rejects overlapping force strides", 0.0 if rc_ov != 0 else 1.0, 0.5)

    # High-CN FCC Al subnormal weight regression (fp32 vs fp64, 2B and ATM; a=4.10 A puts CN ~ 8.0, p[1] ~ 1e-41)
    print(f"high-CN FCC Al subnormal regression ({device})")
    a_al = 4.10
    al_basis = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64)
    al_pos = np.array([(b + np.array([ix, iy, iz])) * a_al
                       for ix in range(2) for iy in range(2) for iz in range(2) for b in al_basis], dtype=np.float64)
    al_cell = np.eye(3, dtype=np.float64) * (2.0 * a_al)
    al_nums = np.full(len(al_pos), 13, dtype=np.int32)
    al_pbc = np.array([True, True, True])
    for mode_lbl, atm_kw in [("2B", {}), ("ATM", {"atm": True, "rcut3": 15.0})]:
        r64_al = D3("bj", "pbe", cutoff=30.0, cn_cutoff=15.0, precision="fp64", device=device, **atm_kw).compute(
            al_nums, al_pos, al_cell, al_pbc
        )
        r32_al = D3("bj", "pbe", cutoff=30.0, cn_cutoff=15.0, precision="fp32", device=device, **atm_kw).compute(
            al_nums, al_pos, al_cell, al_pbc
        )
        fin_al = (np.isfinite(r64_al["energy"]) and np.isfinite(r32_al["energy"])
                  and bool(np.isfinite(r64_al["forces"]).all()) and bool(np.isfinite(r32_al["forces"]).all()))
        report(f"FCC Al {mode_lbl} fp32/fp64 finite", 0.0 if fin_al else 1.0, 0.5)
        report(f"FCC Al {mode_lbl} |dE|/N (fp32 vs fp64)", abs(r32_al["energy"] - r64_al["energy"]) / len(al_nums), 1e-6)
        report(f"FCC Al {mode_lbl} max |dF| (fp32 vs fp64)", float(np.abs(r32_al["forces"] - r64_al["forces"]).max()), 1e-5)

    # CPU-only fail-closed contract checks (zero GPU->CPU fallback)
    if not has_cuda():
        print("CPU-only build fail-closed checks")
        for lbl_fc, fn_fc in [
            ("default D3() fails on CPU-only build", lambda: D3()),
            ("D3(device='gpu') fails on CPU-only build", lambda: D3(device="gpu")),
            ("compute_torch fails before import torch", lambda: D3(device="cpu").compute_torch([], np.zeros((0, 3)))),
        ]:
            try:
                fn_fc()
                fc_ok = False
            except RuntimeError as ex:
                fc_ok = ("CPU-only build" in str(ex)) or ("requires GPU mode" in str(ex))
            report(lbl_fc, 0.0 if fc_ok else 1.0, 0.5)
        lib_fc = load_library()
        h_fc = lib_fc.kangd3_new()
        try:
            assert lib_fc.kangd3_set_method(h_fc, b"bj", b"pbe") == 0
            z_fc = np.array([6], dtype=np.int32)
            assert lib_fc.kangd3_set_elements(h_fc, 1, z_fc) == 0
            rc_opt = lib_fc.kangd3_set_options(h_fc, 1, 2, 0, 0.0, 1)
            msg_opt = lib_fc.kangd3_error(h_fc).decode()
            report("C API set_options(use_gpu=1) fails on CPU-only", 0.0 if (rc_opt == -1 and "CPU-only build" in msg_opt) else 1.0, 0.5)
            lat_fc = np.eye(3, dtype=np.float64) * 20.0
            orig_fc = np.zeros(3, dtype=np.float64)
            pbc_fc = np.array([1, 1, 1], dtype=np.int32)
            rc_fresh0 = lib_fc.kangd3_compute(h_fc, 0, np.zeros(3, dtype=np.float64), np.zeros(1, dtype=np.int32), lat_fc, orig_fc, pbc_fc, None, None, None, None)
            msg_f0 = lib_fc.kangd3_error(h_fc).decode()
            report("C API fresh handle compute(n=0) fails", 0.0 if (rc_fresh0 == -1 and "CPU-only build" in msg_f0) else 1.0, 0.5)
            rc_fresh1 = lib_fc.kangd3_compute(h_fc, 1, np.zeros(3, dtype=np.float64), np.zeros(1, dtype=np.int32), lat_fc, orig_fc, pbc_fc, None, None, None, None)
            msg_f1 = lib_fc.kangd3_error(h_fc).decode()
            report("C API fresh handle compute(n=1) fails", 0.0 if (rc_fresh1 == -1 and "CPU-only build" in msg_f1) else 1.0, 0.5)
            rc_dev = lib_fc.kangd3_compute_device(h_fc, 0, None, 3, 1, None, lat_fc, orig_fc, pbc_fc, None, None, 3, 1, None, None, None, 6, 1, 0, None)
            msg_dv = lib_fc.kangd3_error(h_fc).decode()
            report("C API compute_device fails on CPU-only", 0.0 if (rc_dev == -1 and "CPU-only build" in msg_dv) else 1.0, 0.5)
        finally:
            lib_fc.kangd3_free(h_fc)

    # ASE KangD3Calculator check (when ASE is installed)
    if KangD3Calculator is not None:
        from ase import Atoms
        atoms = Atoms(numbers=n_t, positions=p_t, cell=c_t, pbc=pbc_t)
        atoms.calc = KangD3Calculator("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="block",
                                      device=device, cell_width=10.0, prune=False, fast_math=False, timing=True)
        r_ref_ase = D3("bj", "pbe", cutoff=rc, cn_cutoff=rcn, precision="fp64", kernel="block", device=device,
                       cell_width=10.0, prune=False, fast_math=False).compute(n_t, p_t, c_t, pbc_t, atom_energies=True)
        report("ASE KangD3Calculator energy", abs(atoms.get_potential_energy() - r_ref_ase["energy"]), 1e-12)
        report("ASE KangD3Calculator forces", np.abs(atoms.get_forces() - r_ref_ase["forces"]).max(), 1e-12)
        report("ASE KangD3Calculator stress", np.abs(atoms.get_stress() - r_ref_ase["stress"]).max(), 1e-12)
        report("ASE KangD3Calculator energies", np.abs(atoms.get_potential_energies() - r_ref_ase["energies"]).max(), 1e-12)
        nc_ase, _ = atoms.calc.d3.timing()
        report("ASE KangD3Calculator forwards timing/options", 0.0 if (nc_ase >= 1 and abs(atoms.calc.d3.cell_width - 10.0) < 1e-6 and atoms.calc.d3.prune == 0) else 1.0, 0.5)

    return ok


def test_kangd3():
    assert run_suite(os.environ.get("KANGD3_TEST_DEVICE", "cpu"))


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "gpu"
    if dev not in ("cpu", "gpu"):
        raise SystemExit(f"usage: {sys.argv[0]} [cpu|gpu]")
    ok_all = run_suite(dev)
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)
