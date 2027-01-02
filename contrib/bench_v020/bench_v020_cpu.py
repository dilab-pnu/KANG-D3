#!/usr/bin/env python3
"""Multi-core CPU benchmark for KANG-D3 (Suites A, B, and C).

# INVARIANTS:
# - Matches paper v0.1.2 physical parameters (PBE-D3(BJ), cutoff=50.2021628 A,
#   cn_cutoff=21.1670904 A, rcut3=21.1670904 A, AU=0.52917726, HA=27.21138505).
# - Every arm uses the exact same core budget (default 6 physical cores, no HT):
#   OpenMP arms run OMP_NUM_THREADS=6 with BLAS=1; MPI baseline runs mpirun -np 6
#   with I_MPI_HYDRA_BOOTSTRAP=fork, OMP_NUM_THREADS=1, and BLAS=1.
# - Memory is tracked over the descendant process tree using kernel VmHWM (peak
#   RSS) and smaps_rollup Pss (shared-page-fair), sampled with low-overhead
#   backoff (0.05 -> 0.5 s); sampler CPU time is logged per row.
# - simple-dftd3 (both 2B and ATM) reuses DispersionModel via .update() so no
#   baseline suffers a repeated-init handicap.
# - Timeouts snapshot tracked descendant (pid, starttime) pairs, send SIGTERM to
#   mpirun (10 s grace), then SIGKILL any survivors; abort if any lmp survives.
# - Sentinel verifies: physical core topology, has_cuda() is False for CPU lib,
#   CPU-vs-GPU fp64 parity (2B & ATM), simple-dftd3 T3 multi-core usage,
#   lmp_cpu vs d3only-v020-sm89 T1+T3 interleaved control (0.95..1.05), exact
#   6 MPI lmp descendants, and cpu-6mpi PotEng parity.
# - Smoke mode fails closed (exit 1) if any row is not OK or TSV counts mismatch.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re

try:
    import resource
except ImportError:  # Windows local smoke tests
    resource = None  # type: ignore[assignment]
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "contrib" / "bench_v010"))

import numpy as np  # noqa: E402
from common import (  # noqa: E402
    AU,
    CN_CUTOFF,
    CUTOFF,
    HA,
    RCUT3,
    STRUCTS,
    TIERS,
    VERSION,
    load_lammps_replicated,
    parse_lammps_loop_ms,
    sha256_file,
    tier_atoms,
    tier_to_k,
    time_python_calls,
)

BENCH_LMP = REPO / "contrib" / "bench_v010" / "bench.lmp"
PBE_BJ = {"s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407}
ATM_TIERS = TIERS[:6]  # T1..T6 (~255 to ~131k atoms)
RCUT3_SWEEP = (8.0, 12.0, 16.0, RCUT3)

# Locked Gate-1 accuracy limits vs KANG-D3 fp64
LIM_DE_SIMPLE = 2e-8
LIM_DF_SIMPLE = 2e-8
LIM_DE_MIXED = 1e-6
LIM_DF_MIXED = 1e-5
LIM_DE_LMP = 1e-6
LIM_LMP_POTENG_EQ = 1e-8  # LAMMPS default % -14.8g thermo precision


def arm_env(omp_threads: int, is_mpi: bool = False, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a clean subprocess environment with explicit OpenMP, BLAS, and MPI caps."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["OMP_PROC_BIND"] = "false"
    if is_mpi:
        env["I_MPI_HYDRA_BOOTSTRAP"] = "fork"
    if extra:
        env.update(extra)
    return env


def _is_finite_le(val: float | None, lim: float) -> bool:
    return val is not None and math.isfinite(val) and val <= lim


def _fmt_mib(val: float | None) -> str:
    return f"{val:.1f}" if val is not None else "-"


def _max_pss_str(vals: list[float | None]) -> str:
    valid = [v for v in vals if v is not None]
    return f"{max(valid):.1f}" if valid else "-"


def _read_proc_stat_fields(pid: int) -> tuple[int, str, str, str] | None:
    """Return (ppid, comm, starttime_ticks, state) from /proc/<pid>/stat, or None if gone."""
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="ascii", errors="ignore")
    except OSError:
        return None
    lpar = raw.find("(")
    rpar = raw.rfind(")")
    if lpar < 0 or rpar <= lpar:
        return None
    comm = raw[lpar + 1 : rpar]
    rest = raw[rpar + 2 :].split()
    if len(rest) < 20:
        return None
    try:
        state = rest[0]
        ppid = int(rest[1])
        starttime = rest[19]
    except ValueError:
        return None
    return ppid, comm, starttime, state


def _read_proc_hwm_kib(pid: int) -> int:
    """Read kernel peak RSS (VmHWM, fallback VmRSS) in KiB from /proc/<pid>/status."""
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="ascii", errors="ignore")
    except OSError:
        return 0
    vm_hwm = 0
    vm_rss = 0
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                vm_hwm = int(parts[1])
        elif line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                vm_rss = int(parts[1])
    return vm_hwm if vm_hwm > 0 else vm_rss


def _read_proc_pss_kib(pid: int) -> int:
    """Read proportional set size (Pss) in KiB from /proc/<pid>/smaps_rollup."""
    try:
        text = Path(f"/proc/{pid}/smaps_rollup").read_text(encoding="ascii", errors="ignore")
    except OSError:
        return 0
    for line in text.splitlines():
        if line.startswith("Pss:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return 0


def _snapshot_tree(root_pid: int) -> dict[int, tuple[str, str, int]]:
    """Return {pid: (comm, starttime, vm_hwm_kib)} for root_pid and live descendants."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return {}
    children: dict[int, list[int]] = {}
    meta: dict[int, tuple[str, str]] = {}
    for entry in proc_root.iterdir():
        name = entry.name
        if not name.isdigit():
            continue
        pid = int(name)
        st = _read_proc_stat_fields(pid)
        if st is None:
            continue
        ppid, comm, startt, _state = st
        meta[pid] = (comm, startt)
        children.setdefault(ppid, []).append(pid)

    found: dict[int, tuple[str, str, int]] = {}
    q: deque[int] = deque([root_pid])
    while q:
        pid = q.popleft()
        if pid in found or pid not in meta:
            continue
        comm, startt = meta[pid]
        found[pid] = (comm, startt, _read_proc_hwm_kib(pid))
        for ch in children.get(pid, ()):
            if ch not in found:
                q.append(ch)
    return found


def _sum_pss_kib(pids: list[int]) -> int:
    return sum(_read_proc_pss_kib(pid) for pid in pids)


def _children_cpu_s() -> float:
    if resource is None:
        return 0.0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def _self_cpu_s() -> float:
    return float(time.process_time())


def _safe_loadavg() -> float:
    try:
        return float(os.getloadavg()[0])
    except (OSError, AttributeError):
        return -1.0


def _classify_run_failure(rc: int, combined: str, timed_out: bool) -> str:
    """Classify non-zero exit without confusing SIGKILL OOM with timeout."""
    if timed_out:
        return "TIMEOUT"
    low = combined.lower()
    if any(
        tok in low
        for tok in (
            "out of memory",
            "memory allocation",
            "insufficient memory",
            "bad_alloc",
            "cannot allocate memory",
            "memoryerror",
            "failed to allocate",
            "failed to reallocate",
        )
    ):
        return "OOM"
    if rc == -9 or rc == 137 or "killed by signal: 9" in low:
        return "KILLED"
    return "RUNTIME_ERR"


def _kill_tracked_survivors(tracked: dict[int, tuple[str, str]], wait_s: float = 60.0) -> list[str]:
    """Send SIGKILL to live non-zombie (pid, starttime) entries and poll up to wait_s for exit."""
    perm_errors: list[str] = []
    for pid, (comm, startt) in tracked.items():
        st = _read_proc_stat_fields(pid)
        if st is None or st[2] != startt or st[3] in ("Z", "X", "x"):
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            continue
        except PermissionError:
            perm_errors.append(f"{pid}:{comm}")
    deadline = time.perf_counter() + float(wait_s)
    while True:
        alive_lmp: list[str] = list(perm_errors)
        for pid, (comm, startt) in tracked.items():
            st = _read_proc_stat_fields(pid)
            if st is not None and st[2] == startt and st[3] not in ("Z", "X", "x") and "lmp" in comm:
                alive_lmp.append(f"{pid}:{comm}")
        if not alive_lmp or time.perf_counter() >= deadline:
            return alive_lmp
        time.sleep(0.5)


def run_with_monitors(
    cmd: list[str],
    env: dict[str, str],
    timeout_s: float,
    match_desc_substr: str = "",
) -> dict[str, Any]:
    """Run cmd, tracking peak tree VmHWM, Pss, effective cores, sampler CPU, and MPI-safe timeout kill."""
    cpu_children_0 = _children_cpu_s()
    load_0 = _safe_loadavg()
    t0 = time.perf_counter()
    use_pg = hasattr(os, "killpg") and hasattr(os, "setsid")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=use_pg,
    )
    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(stream, bucket: list[str]) -> None:
        if stream is None:
            return
        try:
            bucket.append(stream.read())
        finally:
            stream.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    tracked_hwm: dict[tuple[int, str], tuple[str, int]] = {}  # (pid, startt) -> (comm, max_hwm_kib)
    peak_tree_hwm_kib = 0
    peak_pss_kib = 0
    has_valid_pss = False
    max_matched_desc = 0
    max_matched_desc_min_hwm_kib = 0
    sampler_cpu_s = 0.0
    next_pss_t = 0.0
    poll_s = 0.05
    timed_out = False
    deadline = t0 + float(timeout_s)

    while True:
        ts0 = _self_cpu_s()
        snap = _snapshot_tree(proc.pid)
        cur_sum_hwm = 0
        matched_hwms: list[int] = []
        for pid, (comm, startt, hwm_kib) in snap.items():
            key = (pid, startt)
            prev = tracked_hwm.get(key)
            best = max(hwm_kib, prev[1] if prev else 0)
            tracked_hwm[key] = (comm, best)
            cur_sum_hwm += best
            if match_desc_substr and pid != proc.pid and match_desc_substr in comm:
                matched_hwms.append(best)
        if cur_sum_hwm > peak_tree_hwm_kib:
            peak_tree_hwm_kib = cur_sum_hwm
        if len(matched_hwms) > max_matched_desc:
            max_matched_desc = len(matched_hwms)
            max_matched_desc_min_hwm_kib = min(matched_hwms) if matched_hwms else 0
        elif matched_hwms and len(matched_hwms) == max_matched_desc:
            max_matched_desc_min_hwm_kib = max(max_matched_desc_min_hwm_kib, min(matched_hwms))

        now = time.perf_counter()
        if snap and now >= next_pss_t:
            t_p0 = now
            cur_pss = _sum_pss_kib(list(snap.keys()))
            pss_cost = time.perf_counter() - t_p0
            if cur_pss > 0:
                has_valid_pss = True
                if cur_pss > peak_pss_kib:
                    peak_pss_kib = cur_pss
            next_pss_t = time.perf_counter() + max(min(2.0, 0.1 + 0.25 * (now - t0)), 100.0 * pss_cost)
        sampler_cpu_s += _self_cpu_s() - ts0

        if proc.poll() is not None:
            break
        now = time.perf_counter()
        if now >= deadline:
            timed_out = True
            # Snapshot live descendants before terminating mpirun (Hydra calls setsid on children).
            final_snap = _snapshot_tree(proc.pid)
            for pid, (comm, startt, hwm_kib) in final_snap.items():
                key = (pid, startt)
                tracked_hwm[key] = (comm, max(hwm_kib, tracked_hwm[key][1] if key in tracked_hwm else 0))
            tracked_by_pid = {pid: (comm, startt) for (pid, startt), (comm, _) in tracked_hwm.items()}
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if use_pg:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            survivors = _kill_tracked_survivors(tracked_by_pid)
            if survivors:
                raise RuntimeError(f"Orphan lmp process(es) survived timeout kill: {survivors}")
            break

        try:
            proc.wait(timeout=min(poll_s, max(0.01, deadline - now)))
            break
        except subprocess.TimeoutExpired:
            poll_s = min(0.5, poll_s * 2.0)

    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    t_out.join(timeout=5)
    t_err.join(timeout=5)

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    cpu_children_s = max(0.0, _children_cpu_s() - cpu_children_0)
    eff_cores = cpu_children_s / elapsed_s
    stdout_txt = "".join(out_chunks)
    stderr_txt = "".join(err_chunks)
    if timed_out:
        stderr_txt += "\nTIMEOUT"
        rc = 124
    else:
        rc = int(proc.returncode if proc.returncode is not None else 1)

    return {
        "rc": rc,
        "stdout": stdout_txt,
        "stderr": stderr_txt,
        "combined": stdout_txt + "\n" + stderr_txt,
        "timed_out": timed_out,
        "elapsed_s": elapsed_s,
        "peak_rss_mib": peak_tree_hwm_kib / 1024.0,
        "peak_pss_mib": (peak_pss_kib / 1024.0) if has_valid_pss else None,
        "effective_cores": eff_cores,
        "sampler_cpu_ms": sampler_cpu_s * 1e3,
        "loadavg_1m": load_0,
        "max_matched_desc": max_matched_desc,
        "max_matched_desc_min_hwm_kib": max_matched_desc_min_hwm_kib,
    }


def parse_lammps_pe_token(screen_text: str) -> tuple[float | None, str]:
    """Extract final PotEng (float, raw_token) from LAMMPS thermo output."""
    lines = screen_text.splitlines()
    last_val: float | None = None
    last_tok = "-"
    i = 0
    while i < len(lines):
        tokens = lines[i].strip().split()
        if len(tokens) >= 3 and tokens[0] == "Step" and "PotEng" in tokens:
            pe_idx = tokens.index("PotEng")
            j = i + 1
            while j < len(lines):
                row = lines[j].strip().split()
                if len(row) <= pe_idx or row[0] == "Loop":
                    break
                try:
                    int(row[0])
                    tok = row[pe_idx]
                    val = float(tok)
                    last_val = val
                    last_tok = tok
                except ValueError:
                    break
                j += 1
            i = j
            continue
        i += 1
    return last_val, last_tok


def parse_omp_threads_log(screen_text: str) -> int | None:
    """Parse active OpenMP thread count reported by pair d3/kang device cpu."""
    m = re.search(r"pair d3/kang:\s*device cpu\s*\((\d+)\s*OpenMP thread", screen_text)
    return int(m.group(1)) if m else None


def check_physical_cores(expected_cpus: int) -> dict[str, Any]:
    """Verify and pin to exactly expected_cpus distinct physical cores (no HT siblings)."""
    info: dict[str, Any] = {"expected_cpus": expected_cpus, "affinity": [], "distinct_cores": []}
    if not hasattr(os, "sched_getaffinity"):
        info["skipped"] = "no sched_getaffinity"
        return info
    aff = sorted(os.sched_getaffinity(0))
    info["affinity_initial"] = aff
    by_core: dict[tuple[str, str], list[int]] = {}
    for cpu_id in aff:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/topology")
        pkg_f = topo / "physical_package_id"
        core_f = topo / "core_id"
        if pkg_f.is_file() and core_f.is_file():
            pkg = pkg_f.read_text(encoding="ascii").strip()
            cid = core_f.read_text(encoding="ascii").strip()
            by_core.setdefault((pkg, cid), []).append(cpu_id)
    if not by_core:
        if sys.platform.startswith("linux"):
            raise RuntimeError(f"Physical core check failed: /sys topology unreadable for affinity={aff}")
        info["skipped"] = "no /sys topology"
        return info
    unique_cores = sorted(by_core.keys())
    if len(unique_cores) < expected_cpus:
        raise RuntimeError(
            f"Physical core check failed: affinity={aff} maps to {len(unique_cores)} distinct core(s), expected {expected_cpus}"
        )
    chosen_cpus = sorted(by_core[c][0] for c in unique_cores[:expected_cpus])
    if len(aff) != expected_cpus or aff != chosen_cpus:
        os.sched_setaffinity(0, chosen_cpus)
        aff = sorted(os.sched_getaffinity(0))
    sockets: dict[str, int] = {}
    for pkg, _cid in unique_cores[:expected_cpus]:
        sockets[pkg] = sockets.get(pkg, 0) + 1
    info["affinity"] = aff
    info["distinct_cores"] = [f"{p}:{c}" for p, c in unique_cores[:expected_cpus]]
    info["socket_split"] = sockets
    if len(aff) != expected_cpus or len(unique_cores[:expected_cpus]) != expected_cpus:
        raise RuntimeError(
            f"Physical core check failed after pinning: affinity={aff}, expected {expected_cpus} distinct cores"
        )
    return info


def query_memory_limits() -> dict[str, str]:
    """Read host MemTotal and cgroup memory limit for provenance."""
    out: dict[str, str] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                out["mem_total"] = line.split(":", 1)[1].strip()
                break
    for cg_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        p = Path(cg_path)
        if p.is_file():
            try:
                out["cgroup_limit"] = f"{cg_path}={p.read_text(encoding='ascii').strip()}"
                break
            except OSError:
                continue
    return out


def query_cpu_info() -> dict[str, Any]:
    """Collect CPU model name and core count for provenance."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                info["model_name"] = line.split(":", 1)[1].strip()
                break
    return info


def _resolve_simple_dftd3_so(site: Path) -> Path:
    """Validate an isolated simple-dftd3 site-packages dir and return its unique _libdftd3*.so."""
    resolved = site.resolve()
    if not resolved.is_dir():
        raise RuntimeError(f"simple-dftd3 site-packages dir not found: {site}")
    if not (resolved / "dftd3" / "__init__.py").is_file():
        raise RuntimeError(f"missing dftd3/__init__.py under {resolved}")
    so_list = sorted(p for p in (resolved / "dftd3").glob("_libdftd3*.so") if p.is_file())
    if len(so_list) != 1:
        raise RuntimeError(f"expected exactly 1 _libdftd3*.so under {resolved / 'dftd3'}, got {len(so_list)}")
    return so_list[0].resolve()


def query_pkg_versions(simple_site: Path | None = None) -> dict[str, str]:
    """Return installed Python, numpy, and dftd3 versions (plus resolved dftd3 path)."""
    out: dict[str, str] = {"python": sys.version.split()[0], "numpy": np.__version__}
    if simple_site is not None:
        site_res = simple_site.resolve()
        _resolve_simple_dftd3_so(site_res)
        if str(site_res) not in sys.path:
            sys.path.insert(0, str(site_res))
        import dftd3  # noqa: PLC0415

        if dftd3.__file__ is None:
            raise RuntimeError("dftd3.__file__ is None")
        dftd3_path = Path(dftd3.__file__).resolve()
        if not dftd3_path.is_relative_to(site_res):
            raise RuntimeError(f"Wrong dftd3 imported: {dftd3_path} is not under {site_res}")
        out["dftd3"] = getattr(dftd3, "__version__", "installed")
        out["dftd3_file"] = str(dftd3_path)
        return out
    try:
        import dftd3  # noqa: PLC0415

        out["dftd3"] = getattr(dftd3, "__version__", "installed")
        if dftd3.__file__ is not None:
            out["dftd3_file"] = str(Path(dftd3.__file__).resolve())
    except ImportError:
        out["dftd3"] = "missing"
    return out


def query_mpirun_info(mpirun: str) -> dict[str, str]:
    """Return resolved mpirun path and first version lines."""
    resolved = shutil.which(mpirun) or mpirun
    info: dict[str, str] = {"path": resolved, "version": "unknown"}
    try:
        p = subprocess.run([resolved, "--version"], capture_output=True, text=True, timeout=10)
        lines = [ln.strip() for ln in (p.stdout + "\n" + p.stderr).splitlines() if ln.strip()]
        if lines:
            info["version"] = " | ".join(lines[:2])
    except Exception as exc:
        info["version"] = f"error: {exc}"
    return info


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, timeout=5).strip()
    except Exception:
        return "unknown"


def write_cpu_manifest(out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Write JSON provenance manifest for the CPU benchmark run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    binaries = {
        "libkangd3_cpu": str(args.cpu_lib),
        "libkangd3_gpu": str(args.gpu_lib),
        "lmp_cpu": str(args.lmp_cpu),
        "lmp_d3only": str(args.lmp_d3only),
    }
    if args.simple_dftd3_site is not None:
        binaries["simple_dftd3_so"] = str(_resolve_simple_dftd3_so(args.simple_dftd3_site))
    topo = check_physical_cores(args.cpus)
    manifest = {
        "suite": args.suite,
        "version": VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "hostname": platform.node(),
        "cpus": args.cpus,
        "structs": list(args.struct_list),
        "only_kang": bool(args.only_kang),
        "topology": topo,
        "timeout_s": args.timeout,
        "smoke": bool(args.smoke),
        "cutoffs": {"cutoff_A": CUTOFF, "cn_cutoff_A": CN_CUTOFF, "rcut3_A": RCUT3},
        "bohr_to_ang": AU,
        "hartree_to_ev": HA,
        "cpu": query_cpu_info(),
        "memory_limits": query_memory_limits(),
        "packages": query_pkg_versions(args.simple_dftd3_site),
        "mpirun": query_mpirun_info(args.mpirun),
        "binaries_sha256": {k: sha256_file(Path(v)) for k, v in binaries.items()},
        "binaries_path": binaries,
        "structures_sha256": {name: sha256_file(spec["file"]) for name, spec in STRUCTS.items()},
        "scripts_sha256": {
            "bench_v020_cpu.py": sha256_file(Path(__file__).resolve()),
            "common.py": sha256_file(REPO / "contrib" / "bench_v010" / "common.py"),
            "bench.lmp": sha256_file(BENCH_LMP),
            "kangd3_init.py": sha256_file(REPO / "python" / "kangd3" / "__init__.py"),
        },
        "git_sha": _git_sha(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _import_python_backend(impl: str, simple_site: Path | None = None) -> str | None:
    """Import heavy Python modules and load libkangd3 before timing first_ms."""
    sys.path.insert(0, str(REPO / "python"))
    if impl in ("kangd3_cpu", "kangd3_cpu_fp64", "kangd3_gpu_fp64"):
        import kangd3  # noqa: PLC0415

        kangd3.load_library()
        return None
    elif impl == "simple_dftd3":
        if simple_site is not None:
            site_res = simple_site.resolve()
            _resolve_simple_dftd3_so(site_res)
            sys.path.insert(0, str(site_res))
        import dftd3  # noqa: PLC0415
        import dftd3.interface  # noqa: F401, PLC0415

        if dftd3.__file__ is None:
            raise RuntimeError("dftd3.__file__ is None")
        dftd3_path = Path(dftd3.__file__).resolve()
        if simple_site is not None and not dftd3_path.is_relative_to(simple_site.resolve()):
            raise RuntimeError(f"Expected simple-dftd3 under {simple_site.resolve()}, got {dftd3_path}")
        return str(dftd3_path)
    else:
        raise ValueError(f"Unknown Python impl: {impl!r}")


def _make_python_runner(impl: str, atm: bool, rcut3: float, device: str):
    if impl in ("kangd3_cpu", "kangd3_cpu_fp64", "kangd3_gpu_fp64"):
        from kangd3 import D3  # noqa: PLC0415

        prec = "fp64" if "fp64" in impl else "fp32"
        dev = "gpu" if impl == "kangd3_gpu_fp64" else device
        kw: dict[str, Any] = {
            "cutoff": CUTOFF,
            "cn_cutoff": CN_CUTOFF,
            "precision": prec,
            "kernel": "auto" if dev == "gpu" else "thread",
            "device": dev,
        }
        if atm:
            kw["atm"] = True
            kw["rcut3"] = rcut3
        d3 = D3("bj", "pbe", **kw)

        def run(z: np.ndarray, pos: np.ndarray, cell: np.ndarray) -> tuple[float, np.ndarray]:
            r = d3.compute(z, pos, cell, True)
            return float(r["energy"]), np.asarray(r["forces"], dtype=np.float64)

        return run, d3

    if impl == "simple_dftd3":
        from dftd3.interface import DispersionModel, RationalDampingParam  # noqa: PLC0415

        s9 = 1.0 if atm else 0.0
        par = RationalDampingParam(s9=s9, **PBE_BJ)
        rc3_au = (rcut3 / AU) if atm else 0.0
        state: dict[str, Any] = {}

        def run(z: np.ndarray, pos: np.ndarray, cell: np.ndarray) -> tuple[float, np.ndarray]:
            key = (len(z), z.tobytes())
            if state.get("key") != key:
                model = DispersionModel(z, pos / AU, lattice=cell / AU, periodic=np.array([True, True, True]))
                model.set_realspace_cutoff(CUTOFF / AU, rc3_au, CN_CUTOFF / AU)
                state["model"] = model
                state["key"] = key
            else:
                state["model"].update(positions=pos / AU, lattice=cell / AU)
            r = state["model"].get_dispersion(par, grad=True)
            return float(r["energy"] * HA), -np.asarray(r["gradient"], dtype=np.float64) * HA / AU

        return run, None

    raise ValueError(f"Unknown Python impl: {impl!r}")


def worker_mode(args: argparse.Namespace) -> None:
    """Isolated subprocess worker for Python 2B/ATM timing or parity sentinel."""
    z, pos, cell = load_lammps_replicated(args.struct, args.k)
    dev = "gpu" if args.impl == "kangd3_gpu_fp64" else "cpu"
    # Pre-import before timing first_ms so import overhead is excluded.
    dftd3_file = _import_python_backend(args.impl, args.simple_dftd3_site)
    t_init0 = time.perf_counter()
    run, d3_obj = _make_python_runner(args.impl, atm=bool(args.atm), rcut3=args.rcut3, device=dev)
    e0, f0 = run(z, pos, cell)
    first_ms = 1e3 * (time.perf_counter() - t_init0)
    if not math.isfinite(e0) or not bool(np.isfinite(f0).all()):
        raise RuntimeError(f"Non-finite energy/forces on initial call for {args.impl}")

    has_cuda_flag: bool | None = bool(d3_obj.has_cuda) if d3_obj is not None else None
    if args.parity_only:
        if args.force_out:
            np.save(args.force_out, f0)
        print(
            json.dumps(
                {
                    "ok": True,
                    "energy": e0,
                    "first_ms": first_ms,
                    "has_cuda": has_cuda_flag,
                    "dftd3_file": dftd3_file,
                }
            )
        )
        return

    t_cpu0 = time.process_time()
    t_w0 = time.perf_counter()
    if args.smoke:
        ts = time.perf_counter()
        e_fin, f_fin = run(z, pos, cell)
        ms = (time.perf_counter() - ts) * 1e3
        n_calls = 1
    else:
        n_min = 3 if (args.atm and len(z) > 10000) else 5
        ms, n_calls = time_python_calls(lambda: run(z, pos, cell), n_min=n_min, target_s=1.0)
        e_fin, f_fin = run(z, pos, cell)
    timed_eff_cores = (time.process_time() - t_cpu0) / max(time.perf_counter() - t_w0, 1e-6)
    if not math.isfinite(e_fin) or not bool(np.isfinite(f_fin).all()):
        raise RuntimeError(f"Non-finite energy/forces on final call for {args.impl}")

    if args.force_out:
        np.save(args.force_out, f_fin)
    print(
        json.dumps(
            {
                "ok": True,
                "ms": ms,
                "n_calls": n_calls,
                "first_ms": first_ms,
                "timed_eff_cores": timed_eff_cores,
                "energy": e_fin,
                "has_cuda": has_cuda_flag,
                "dftd3_file": dftd3_file,
            }
        )
    )


def _run_py_worker(
    impl: str,
    struct: str,
    k: int,
    atm: bool,
    rcut3: float,
    cpus: int,
    timeout_s: float,
    lib_path: Path,
    force_out: Path | None = None,
    smoke: bool = False,
    parity_only: bool = False,
    simple_site: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--impl",
        impl,
        "--struct",
        struct,
        "--k",
        str(k),
        "--rcut3",
        str(rcut3),
    ]
    if atm:
        cmd.append("--atm")
    if force_out is not None:
        cmd += ["--force-out", str(force_out)]
    if smoke:
        cmd.append("--smoke")
    if parity_only:
        cmd.append("--parity-only")
    if simple_site is not None:
        cmd += ["--simple-dftd3-site", str(simple_site)]

    omp = 1 if impl == "kangd3_gpu_fp64" else cpus
    py_path = f"{simple_site}{os.pathsep}{REPO / 'python'}" if simple_site is not None else str(REPO / "python")
    env = arm_env(omp, is_mpi=False, extra={"KANGD3_LIB": str(lib_path), "PYTHONPATH": py_path})
    res = run_with_monitors(cmd, env=env, timeout_s=timeout_s)
    data = None
    if res["rc"] == 0:
        for ln in reversed(res["stdout"].splitlines()):
            s = ln.strip()
            if s.startswith("{"):
                data = json.loads(s)
                break
    return res, data


def _build_lammps_cmd(
    lmp_bin: Path,
    launcher: list[str],
    struct: str,
    k: int,
    d3args: str,
    warmup: int,
    nsteps: int,
    log_f: Path,
) -> list[str]:
    spec = STRUCTS[struct]
    nx = ny = k
    nz = k if spec["is_3d"] else 1
    return [
        *launcher,
        str(lmp_bin),
        "-in",
        str(BENCH_LMP),
        "-var",
        "data",
        str(spec["file"]),
        "-var",
        "atomstyle",
        spec["atom_style"],
        "-var",
        "nx",
        str(nx),
        "-var",
        "ny",
        str(ny),
        "-var",
        "nz",
        str(nz),
        "-var",
        "elems",
        spec["elems"],
        "-var",
        "d3args",
        d3args,
        "-var",
        "neighone",
        "70000",
        "-var",
        "warmup",
        str(warmup),
        "-var",
        "nsteps",
        str(nsteps),
        "-var",
        "static",
        "1",
        "-log",
        str(log_f),
    ]


def _write_csv(path: Path, cols: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(cols)
        w.writerows(rows)


def _extract_error_note(combined: str) -> str:
    err_lines = [
        ln.strip()
        for ln in combined.splitlines()
        if ln.strip()
        and re.search(
            r"ERROR|Exception|Segmentation|Aborted|Killed|out of memory|TIMEOUT|Traceback",
            ln,
            re.I,
        )
    ]
    if err_lines:
        return " | ".join(err_lines[:3])[:240]
    tail = " | ".join(ln.strip() for ln in combined.splitlines()[-5:] if ln.strip())
    return tail[:240]


def _record_smoke_check(failures: list[str], label: str, status: str, note: str = "") -> None:
    if status != "OK":
        failures.append(f"{label}: {status} {note}".strip())


def run_sentinel(args: argparse.Namespace, out_dir: Path) -> None:
    """Verify backend invariants, CPU-vs-GPU parity, simple-dftd3, MPI descendants, and LAMMPS binary control."""
    sent_dir = out_dir / "sentinel"
    sent_dir.mkdir(parents=True, exist_ok=True)
    struct = "al_alkane"
    k_t1 = tier_to_k(struct, "T1")
    atoms_t1 = tier_atoms(struct, k_t1)
    k_t3 = tier_to_k(struct, "T3")
    report: dict[str, Any] = {
        "struct": struct,
        "cpus": args.cpus,
        "checks": {},
    }

    # 1. Python 2B and ATM: libkangd3_cpu.so (device=cpu) vs libkangd3_v020.so (device=gpu)
    for label, atm_flag in (("py_2b", False), ("py_atm", True)):
        f_cpu = sent_dir / f"{label}_cpu.npy"
        f_gpu = sent_dir / f"{label}_gpu.npy"
        rc_c, dc = _run_py_worker(
            "kangd3_cpu_fp64",
            struct,
            k_t1,
            atm_flag,
            RCUT3,
            args.cpus,
            180.0,
            args.cpu_lib,
            f_cpu,
            parity_only=True,
            simple_site=args.simple_dftd3_site,
        )
        if rc_c["rc"] != 0 or dc is None:
            raise RuntimeError(
                f"Sentinel {label} CPU failed (rc={rc_c['rc']}): {_extract_error_note(rc_c['combined'])}"
            )
        if dc.get("has_cuda") is not False:
            raise RuntimeError(f"Sentinel {label}: expected libkangd3_cpu.so has_cuda=False, got {dc.get('has_cuda')}")
        if rc_c["peak_rss_mib"] <= 0.0:
            raise RuntimeError(f"Sentinel {label}: RSS sampler returned {rc_c['peak_rss_mib']} MiB")

        rc_g, dg = _run_py_worker(
            "kangd3_gpu_fp64",
            struct,
            k_t1,
            atm_flag,
            RCUT3,
            args.cpus,
            180.0,
            args.gpu_lib,
            f_gpu,
            parity_only=True,
            simple_site=args.simple_dftd3_site,
        )
        if rc_g["rc"] != 0 or dg is None:
            raise RuntimeError(
                f"Sentinel {label} GPU failed (rc={rc_g['rc']}): {_extract_error_note(rc_g['combined'])}"
            )
        if dg.get("has_cuda") is not True:
            raise RuntimeError(f"Sentinel {label}: expected libkangd3_v020.so has_cuda=True, got {dg.get('has_cuda')}")

        de_atom = abs(float(dc["energy"]) - float(dg["energy"])) / atoms_t1
        df_max = float(np.abs(np.load(f_cpu) - np.load(f_gpu)).max())
        f_cpu.unlink(missing_ok=True)
        f_gpu.unlink(missing_ok=True)
        report["checks"][label] = {
            "dE_atom_eV": de_atom,
            "dF_max_eV_A": df_max,
            "cpu_has_cuda": dc["has_cuda"],
            "gpu_has_cuda": dg["has_cuda"],
            "peak_rss_mib": rc_c["peak_rss_mib"],
            "peak_pss_mib": rc_c["peak_pss_mib"],
        }
        if not (_is_finite_le(de_atom, 1e-12) and _is_finite_le(df_max, 1e-11)):
            raise RuntimeError(f"Sentinel {label} parity failed: dE/N={de_atom:.3e}, dF={df_max:.3e}")
        print(
            f"[Sentinel] {label}: PASS dE/N={de_atom:.3e} dF={df_max:.3e} rss={rc_c['peak_rss_mib']:.1f} MiB",
            flush=True,
        )

    # 2. simple-dftd3 parity, PSS ratio & multi-core check (T1 in smoke, T3 in full)
    chk_tier = "T1" if args.smoke else "T3"
    k_chk = k_t1 if args.smoke else k_t3
    atoms_chk = tier_atoms(struct, k_chk)
    f_ref_s = sent_dir / "simp_ref.npy"
    f_smp_s = sent_dir / "simp_chk.npy"
    rs_r, ds_r = _run_py_worker(
        "kangd3_cpu_fp64",
        struct,
        k_chk,
        False,
        RCUT3,
        args.cpus,
        300.0,
        args.cpu_lib,
        f_ref_s,
        smoke=bool(args.smoke),
        simple_site=args.simple_dftd3_site,
    )
    rs_s, ds_s = _run_py_worker(
        "simple_dftd3",
        struct,
        k_chk,
        False,
        RCUT3,
        args.cpus,
        300.0,
        args.cpu_lib,
        f_smp_s,
        smoke=bool(args.smoke),
        simple_site=args.simple_dftd3_site,
    )
    if rs_r["rc"] != 0 or ds_r is None or rs_s["rc"] != 0 or ds_s is None:
        raise RuntimeError(f"Sentinel simple_dftd3 ({chk_tier}) failed: ref_rc={rs_r['rc']} simp_rc={rs_s['rc']}")
    de_s = abs(float(ds_s["energy"]) - float(ds_r["energy"])) / atoms_chk
    df_s = float(np.abs(np.load(f_smp_s) - np.load(f_ref_s)).max())
    f_ref_s.unlink(missing_ok=True)
    f_smp_s.unlink(missing_ok=True)
    kang_teff = float(ds_r["timed_eff_cores"])
    simp_teff = float(ds_s["timed_eff_cores"])
    report["checks"][f"simple_dftd3_{chk_tier}"] = {
        "dE_atom_eV": de_s,
        "dF_max_eV_A": df_s,
        "kang_eff_cores": rs_r["effective_cores"],
        "kang_timed_eff_cores": kang_teff,
        "kang_pss_mib": rs_r["peak_pss_mib"],
        "kang_rss_mib": rs_r["peak_rss_mib"],
        "simple_eff_cores": rs_s["effective_cores"],
        "simple_timed_eff_cores": simp_teff,
        "simple_pss_mib": rs_s["peak_pss_mib"],
        "simple_rss_mib": rs_s["peak_rss_mib"],
        "simple_ms": ds_s["ms"],
        "simple_dftd3_file": ds_s.get("dftd3_file"),
    }
    if not (_is_finite_le(de_s, LIM_DE_SIMPLE) and _is_finite_le(df_s, LIM_DF_SIMPLE)):
        raise RuntimeError(f"Sentinel simple_dftd3 ({chk_tier}) parity failed: dE/N={de_s:.3e}, dF={df_s:.3e}")
    if not args.smoke:
        if rs_r["peak_pss_mib"] is None or rs_r["peak_pss_mib"] < 0.5 * rs_r["peak_rss_mib"]:
            raise RuntimeError(
                f"Sentinel T3 PSS sanity failed: pss={rs_r['peak_pss_mib']} vs rss={rs_r['peak_rss_mib']}"
            )
        min_cores = 0.5 * args.cpus
        if kang_teff < min_cores or simp_teff < min_cores:
            raise RuntimeError(
                f"Sentinel T3 multi-core check failed: kang_timed_eff={kang_teff:.2f}, "
                f"simple_timed_eff={simp_teff:.2f} (need >= {min_cores:.2f})"
            )
    print(
        f"[Sentinel] simple_dftd3 ({chk_tier}): PASS dE/N={de_s:.3e} dF={df_s:.3e} "
        f"timed_eff(kang={kang_teff:.2f}, simple={simp_teff:.2f})",
        flush=True,
    )

    # 3. LAMMPS binary control: lmp_cpu vs d3only-v020-sm89 (interleaved 3 reps on T1 & T3 in full; T1 1 rep in smoke)
    ctrl_tiers = ("T1",) if args.smoke else ("T1", "T3")
    ctrl_reps = (1,) if args.smoke else (1, 2, 3)
    lmp_pe_t1: dict[str, float] = {}
    for tier_c in ctrl_tiers:
        kc = tier_to_k(struct, tier_c)
        ac = tier_atoms(struct, kc)
        warm = 5 if args.smoke else 20
        nsteps = 10 if args.smoke else 50
        for prec in ("fp64", "fp32"):
            d3args = f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision {prec} device cpu"
            ms_map: dict[str, list[float]] = {"lmp_cpu": [], "d3only_cpu": []}
            pe_map: dict[str, float] = {}
            for rep in ctrl_reps:
                order = ("lmp_cpu", "d3only_cpu") if rep % 2 == 1 else ("d3only_cpu", "lmp_cpu")
                for bname in order:
                    bpath = args.lmp_cpu if bname == "lmp_cpu" else args.lmp_d3only
                    tag = f"{bname}_{tier_c}_{prec}_r{rep}"
                    cmd = _build_lammps_cmd(bpath, [], struct, kc, d3args, warm, nsteps, sent_dir / f"{tag}.log")
                    res = run_with_monitors(cmd, env=arm_env(args.cpus), timeout_s=300.0)
                    pe, _ = parse_lammps_pe_token(res["combined"])
                    ms = parse_lammps_loop_ms(res["combined"], nsteps)
                    omp_n = parse_omp_threads_log(res["combined"])
                    if res["rc"] != 0 or pe is None or ms is None:
                        raise RuntimeError(
                            f"Sentinel {tag} failed (rc={res['rc']}): {_extract_error_note(res['combined'])}"
                        )
                    if omp_n != args.cpus:
                        raise RuntimeError(f"Sentinel {tag}: expected {args.cpus} OpenMP thread(s), got {omp_n}")
                    if res["peak_rss_mib"] <= 0.0:
                        raise RuntimeError(f"Sentinel {tag}: RSS sampler returned {res['peak_rss_mib']} MiB")
                    ms_map[bname].append(ms)
                    pe_map[bname] = pe
            de_bin = abs(pe_map["lmp_cpu"] - pe_map["d3only_cpu"]) / ac
            med_lmp = float(median(ms_map["lmp_cpu"]))
            med_d3o = float(median(ms_map["d3only_cpu"]))
            ratio = med_lmp / med_d3o
            tol = LIM_LMP_POTENG_EQ if prec == "fp64" else 1e-6
            report["checks"][f"lmp_ctrl_{tier_c}_{prec}"] = {
                "dE_atom_eV": de_bin,
                "lmp_cpu_ms": med_lmp,
                "d3only_ms": med_d3o,
                "lmp_cpu_over_d3only": ratio,
            }
            if tier_c == "T1":
                lmp_pe_t1[prec] = pe_map["lmp_cpu"]
            if not _is_finite_le(de_bin, tol):
                raise RuntimeError(f"Sentinel lmp_ctrl_{tier_c}_{prec} parity failed: dE/N={de_bin:.3e} > {tol:.1e}")
            if not args.smoke and not (0.95 <= ratio <= 1.05):
                if tier_c == "T3":
                    raise RuntimeError(
                        f"Sentinel lmp_ctrl_{tier_c}_{prec} speed gate failed: ratio={ratio:.4f} "
                        f"outside [0.95, 1.05] ({med_lmp:.4f} vs {med_d3o:.4f} ms)"
                    )
                print(
                    f"[Sentinel] WARNING lmp_ctrl_{tier_c}_{prec}: ratio={ratio:.4f} outside [0.95, 1.05] "
                    f"({med_lmp:.4f} vs {med_d3o:.4f} ms)",
                    flush=True,
                )
            print(
                f"[Sentinel] lmp_ctrl_{tier_c}_{prec}: PASS dE/N={de_bin:.3e} ratio(lmp_cpu/d3only)={ratio:.4f}",
                flush=True,
            )

    # 4. LAMMPS cpu-6mpi (dispersion/d3): verify exact N=6 lmp descendants under fork bootstrap + PotEng parity
    d3_mpi = f"dispersion/d3 bj pbe {CUTOFF} {CN_CUTOFF}"
    warm_m = 2 if args.smoke else 10
    nsteps_m = 5 if args.smoke else 20
    cmd_mpi = _build_lammps_cmd(
        args.lmp_d3only,
        [args.mpirun, "-np", str(args.cpus)],
        struct,
        k_t1,
        d3_mpi,
        warm_m,
        nsteps_m,
        sent_dir / "mpi.log",
    )
    res_m = run_with_monitors(cmd_mpi, env=arm_env(1, is_mpi=True), timeout_s=300.0, match_desc_substr="lmp")
    pe_m, _ = parse_lammps_pe_token(res_m["combined"])
    ms_m = parse_lammps_loop_ms(res_m["combined"], nsteps_m)
    if res_m["rc"] != 0 or pe_m is None or ms_m is None:
        raise RuntimeError(f"Sentinel cpu-6mpi failed (rc={res_m['rc']}): {_extract_error_note(res_m['combined'])}")
    if res_m["max_matched_desc"] != args.cpus or res_m["max_matched_desc_min_hwm_kib"] < 1024:
        raise RuntimeError(
            f"Sentinel cpu-6mpi descendant check failed: saw {res_m['max_matched_desc']} lmp proc(s) "
            f"(min VmHWM={res_m['max_matched_desc_min_hwm_kib']} KiB), expected {args.cpus} with >=1024 KiB"
        )
    de_mpi = abs(pe_m - lmp_pe_t1["fp64"]) / atoms_t1
    report["checks"]["cpu_6mpi"] = {
        "pe_eV": pe_m,
        "ms_step": ms_m,
        "dE_atom_eV": de_mpi,
        "peak_rss_mib": res_m["peak_rss_mib"],
        "peak_pss_mib": res_m["peak_pss_mib"],
        "lmp_descendants": res_m["max_matched_desc"],
        "min_rank_hwm_mib": res_m["max_matched_desc_min_hwm_kib"] / 1024.0,
        "eff_cores": res_m["effective_cores"],
        "sampler_cpu_ms": res_m["sampler_cpu_ms"],
    }
    if not _is_finite_le(de_mpi, LIM_DE_LMP):
        raise RuntimeError(f"Sentinel cpu-6mpi parity failed: dE/N={de_mpi:.3e}")
    print(
        f"[Sentinel] cpu-6mpi: PASS ranks={res_m['max_matched_desc']} dE/N={de_mpi:.3e} "
        f"rss={res_m['peak_rss_mib']:.1f} MiB pss={_fmt_mib(res_m['peak_pss_mib'])} MiB eff_cores={res_m['effective_cores']:.2f}",
        flush=True,
    )

    # 5. MPI Hydra timeout-kill drill (ensure orphan cleanup returns cleanly without raising)
    cmd_drill = _build_lammps_cmd(
        args.lmp_d3only,
        [args.mpirun, "-np", str(args.cpus)],
        struct,
        k_t3,
        d3_mpi,
        10,
        500,
        sent_dir / "mpi_timeout_drill.log",
    )
    res_dr = run_with_monitors(cmd_drill, env=arm_env(1, is_mpi=True), timeout_s=5.0, match_desc_substr="lmp")
    if not res_dr["timed_out"]:
        raise RuntimeError(f"Sentinel mpi_timeout_drill did not time out as expected (rc={res_dr['rc']})")
    report["checks"]["mpi_timeout_drill"] = {
        "timed_out": True,
        "elapsed_s": res_dr["elapsed_s"],
        "lmp_descendants": res_dr["max_matched_desc"],
    }
    print(
        f"[Sentinel] mpi_timeout_drill: PASS timed_out=True elapsed={res_dr['elapsed_s']:.2f}s "
        f"ranks={res_dr['max_matched_desc']}",
        flush=True,
    )

    (out_dir / "sentinel.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_suite_a(args: argparse.Namespace, out_dir: Path, smoke_failures: list[str], parity_fails: list[str]) -> None:
    """Suite A: LAMMPS 2-body CPU benchmark (configurable structs; T1-T8)."""
    variants = [
        {
            "name": "kang-cpu-fp64",
            "lmp": args.lmp_cpu,
            "launcher": [],
            "omp": args.cpus,
            "is_mpi": False,
            "d3args": f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp64 device cpu",
        },
        {
            "name": "kang-cpu-fp32",
            "lmp": args.lmp_cpu,
            "launcher": [],
            "omp": args.cpus,
            "is_mpi": False,
            "d3args": f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision fp32 device cpu",
        },
    ]
    if not args.only_kang:
        variants.append(
            {
                "name": "cpu-6mpi",
                "lmp": args.lmp_d3only,
                "launcher": [args.mpirun, "-np", str(args.cpus)],
                "omp": 1,
                "is_mpi": True,
                "d3args": f"dispersion/d3 bj pbe {CUTOFF} {CN_CUTOFF}",
            }
        )
    tiers = ["T1"] if args.smoke else list(TIERS)
    reps = (1,) if args.smoke else (1, 2, 3)
    timeout_s = 120.0 if args.smoke else float(args.timeout)
    cols = [
        "version",
        "struct",
        "tier",
        "k",
        "atoms",
        "variant",
        "status",
        "steady_ms_med",
        "steady_ms_min",
        "steady_ms_max",
        "n_reps",
        "warmup_steps",
        "nsteps",
        "peak_rss_mib",
        "peak_pss_mib",
        "eff_cores",
        "loadavg_1m",
        "sampler_cpu_ms",
        "elapsed_s",
        "pe_raw",
        "dE_atom_eV",
        "note",
    ]

    for struct in args.struct_list:
        tsv_path = out_dir / f"suite_a_cpu_{struct}.tsv"
        rows: list[list[Any]] = []
        ref_pe: dict[str, float] = {}
        for v in variants:
            skip_rest = False
            for tier in tiers:
                k = tier_to_k(struct, tier)
                atoms = tier_atoms(struct, k)
                if skip_rest:
                    rows.append(
                        [
                            VERSION,
                            struct,
                            tier,
                            k,
                            atoms,
                            v["name"],
                            "SKIP",
                            "-",
                            "-",
                            "-",
                            0,
                            0,
                            0,
                            "0.0",
                            "0.0",
                            "-",
                            "-",
                            "0.0",
                            "0.00",
                            "-",
                            "-",
                            "prior failure",
                        ]
                    )
                    _write_csv(tsv_path, cols, rows)
                    continue

                warm = 2 if args.smoke else 20
                nsteps = (
                    5
                    if args.smoke
                    else (100 if tier in ("T1", "T2", "T3") else (50 if tier in ("T4", "T5", "T6") else 20))
                )
                rep_ms: list[float] = []
                rep_rss: list[float] = []
                rep_pss: list[float] = []
                rep_eff: list[float] = []
                rep_load: list[float] = []
                rep_scpu: list[float] = []
                rep_el: list[float] = []
                pe_val: float | None = None
                pe_tok = "-"
                fail_status: str | None = None
                fail_note = ""

                for rep in reps:
                    tag = f"sa_{struct}_{tier}_{v['name']}_r{rep}"
                    log_f = out_dir / f"{tag}.log"
                    scr_f = out_dir / f"{tag}.screen"
                    cmd = _build_lammps_cmd(v["lmp"], v["launcher"], struct, k, v["d3args"], warm, nsteps, log_f)
                    res = run_with_monitors(cmd, env=arm_env(v["omp"], is_mpi=v["is_mpi"]), timeout_s=timeout_s)
                    scr_f.write_text(res["combined"], encoding="utf-8", errors="ignore")
                    ms = parse_lammps_loop_ms(res["combined"], nsteps) if res["rc"] == 0 else None
                    pe, tok = parse_lammps_pe_token(res["combined"]) if res["rc"] == 0 else (None, "-")
                    rep_rss.append(res["peak_rss_mib"])
                    rep_pss.append(res["peak_pss_mib"])
                    rep_eff.append(res["effective_cores"])
                    rep_load.append(res["loadavg_1m"])
                    rep_scpu.append(res["sampler_cpu_ms"])
                    rep_el.append(res["elapsed_s"])
                    if res["rc"] != 0 or ms is None:
                        fail_status = _classify_run_failure(res["rc"], res["combined"], res["timed_out"])
                        fail_note = _extract_error_note(res["combined"])
                        break
                    rep_ms.append(ms)
                    pe_val = pe
                    pe_tok = tok
                    if rep == 1 and res["elapsed_s"] > 300.0:
                        break

                if fail_status is not None:
                    rows.append(
                        [
                            VERSION,
                            struct,
                            tier,
                            k,
                            atoms,
                            v["name"],
                            fail_status,
                            "-",
                            "-",
                            "-",
                            len(rep_ms),
                            warm,
                            nsteps,
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            f"{sum(rep_el):.2f}",
                            "-",
                            "-",
                            fail_note,
                        ]
                    )
                    _record_smoke_check(smoke_failures, f"SuiteA:{struct}:{tier}:{v['name']}", fail_status, fail_note)
                    skip_rest = True
                else:
                    status = "OK"
                    note = ""
                    if v["name"] == "kang-cpu-fp64":
                        if pe_val is not None and math.isfinite(pe_val):
                            ref_pe[tier] = pe_val
                            de_s = "0.000e+00"
                        else:
                            status = "PARITY_FAIL"
                            de_s = "nan"
                            note = f"non-finite ref pe_raw={pe_tok}"
                    elif tier in ref_pe and pe_val is not None:
                        de_val = abs(pe_val - ref_pe[tier]) / atoms
                        de_s = f"{de_val:.3e}"
                        if not _is_finite_le(de_val, LIM_DE_LMP):
                            status = "PARITY_FAIL"
                            note = f"dE/N={de_val:.3e} > {LIM_DE_LMP:.1e}"
                    else:
                        status = "OK_NOREF"
                        de_s = "-"
                        note = "missing fp64 ref"
                    if status == "PARITY_FAIL":
                        parity_fails.append(f"SuiteA:{struct}:{tier}:{v['name']}: {note}")
                    rows.append(
                        [
                            VERSION,
                            struct,
                            tier,
                            k,
                            atoms,
                            v["name"],
                            status,
                            f"{median(rep_ms):.4f}",
                            f"{min(rep_ms):.4f}",
                            f"{max(rep_ms):.4f}",
                            len(rep_ms),
                            warm,
                            nsteps,
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            f"{median(rep_el):.2f}",
                            pe_tok,
                            de_s,
                            note,
                        ]
                    )
                    _record_smoke_check(smoke_failures, f"SuiteA:{struct}:{tier}:{v['name']}", status, note)
                _write_csv(tsv_path, cols, rows)
                print(
                    f"[SuiteA-CPU] {struct} {tier} {v['name']}: {rows[-1][6]} med={rows[-1][7]} ms "
                    f"rss={rows[-1][13]} pss={rows[-1][14]} MiB eff={rows[-1][15]} dE/N={rows[-1][20]}",
                    flush=True,
                )
        if args.smoke and len(rows) != len(variants) * len(tiers):
            smoke_failures.append(f"SuiteA:{struct}: row count {len(rows)} != {len(variants) * len(tiers)}")


def run_suite_b(args: argparse.Namespace, out_dir: Path, smoke_failures: list[str], parity_fails: list[str]) -> None:
    """Suite B: Python 2-body CPU benchmark (configurable structs; T1-T8)."""
    impls = ["kangd3_cpu_fp64", "kangd3_cpu"] if args.only_kang else ["kangd3_cpu_fp64", "kangd3_cpu", "simple_dftd3"]
    tiers = ["T1"] if args.smoke else list(TIERS)
    reps = (1,) if args.smoke else (1, 2, 3)
    timeout_s = 120.0 if args.smoke else float(args.timeout)
    ref_dir = out_dir / "ref_2b"
    ref_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / "suite_b_cpu.tsv"
    cols = [
        "version",
        "impl",
        "struct",
        "tier",
        "k",
        "atoms",
        "status",
        "ms_med",
        "ms_min",
        "ms_max",
        "n_reps",
        "n_calls_per_rep",
        "first_ms_med",
        "peak_rss_mib",
        "peak_pss_mib",
        "eff_cores",
        "loadavg_1m",
        "sampler_cpu_ms",
        "dE_atom_eV",
        "dF_max_eV_A",
        "note",
    ]
    rows: list[list[Any]] = []

    for impl in impls:
        for struct in args.struct_list:
            skip_rest = False
            for tier in tiers:
                k = tier_to_k(struct, tier)
                atoms = tier_atoms(struct, k)
                if skip_rest:
                    rows.append(
                        [
                            VERSION,
                            impl,
                            struct,
                            tier,
                            k,
                            atoms,
                            "SKIP",
                            "-",
                            "-",
                            "-",
                            0,
                            0,
                            "-",
                            "0.0",
                            "0.0",
                            "-",
                            "-",
                            "0.0",
                            "-",
                            "-",
                            "prior failure",
                        ]
                    )
                    _write_csv(tsv_path, cols, rows)
                    continue

                ref_meta_f = ref_dir / f"ref_{struct}_{tier}.json"
                ref_force_f = ref_dir / f"ref_{struct}_{tier}.npy"
                force_tmp = out_dir / f"tmp_2b_{impl}_{struct}_{tier}.npy"
                rep_ms: list[float] = []
                rep_first: list[float] = []
                rep_rss: list[float] = []
                rep_pss: list[float] = []
                rep_eff: list[float] = []
                rep_load: list[float] = []
                rep_scpu: list[float] = []
                ncalls = 0
                energy_val: float | None = None
                fail_status: str | None = None
                fail_note = ""

                for rep in reps:
                    fout = (ref_force_f if impl == "kangd3_cpu_fp64" else force_tmp) if rep == 1 else None
                    res, data = _run_py_worker(
                        impl,
                        struct,
                        k,
                        False,
                        RCUT3,
                        args.cpus,
                        timeout_s,
                        args.cpu_lib,
                        fout,
                        smoke=bool(args.smoke),
                        simple_site=args.simple_dftd3_site,
                    )
                    rep_rss.append(res["peak_rss_mib"])
                    rep_pss.append(res["peak_pss_mib"])
                    rep_eff.append(res["effective_cores"])
                    rep_load.append(res["loadavg_1m"])
                    rep_scpu.append(res["sampler_cpu_ms"])
                    if res["rc"] != 0 or data is None:
                        fail_status = _classify_run_failure(res["rc"], res["combined"], res["timed_out"])
                        fail_note = _extract_error_note(res["combined"])
                        break
                    rep_ms.append(float(data["ms"]))
                    rep_first.append(float(data["first_ms"]))
                    ncalls = int(data["n_calls"])
                    energy_val = float(data["energy"])
                    if rep == 1 and res["elapsed_s"] > 300.0:
                        break

                if fail_status is not None:
                    force_tmp.unlink(missing_ok=True)
                    rows.append(
                        [
                            VERSION,
                            impl,
                            struct,
                            tier,
                            k,
                            atoms,
                            fail_status,
                            "-",
                            "-",
                            "-",
                            len(rep_ms),
                            ncalls,
                            "-",
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            "-",
                            "-",
                            fail_note,
                        ]
                    )
                    _record_smoke_check(smoke_failures, f"SuiteB:{impl}:{struct}:{tier}", fail_status, fail_note)
                    skip_rest = True
                else:
                    status = "OK"
                    note = ""
                    de_s, df_s = "-", "-"
                    if impl == "kangd3_cpu_fp64":
                        if energy_val is not None and math.isfinite(energy_val):
                            ref_meta_f.write_text(json.dumps({"energy": energy_val}), encoding="utf-8")
                            de_s, df_s = "0.000e+00", "0.000e+00"
                        else:
                            status = "PARITY_FAIL"
                            de_s, df_s = "nan", "nan"
                            note = "non-finite fp64 ref energy"
                    elif (
                        ref_meta_f.is_file()
                        and ref_force_f.is_file()
                        and force_tmp.is_file()
                        and energy_val is not None
                    ):
                        re_val = float(json.loads(ref_meta_f.read_text(encoding="utf-8"))["energy"])
                        de_val = abs(energy_val - re_val) / atoms
                        df_val = float(np.abs(np.load(force_tmp) - np.load(ref_force_f)).max())
                        de_s = f"{de_val:.3e}"
                        df_s = f"{df_val:.3e}"
                        lim_e, lim_f = (
                            (LIM_DE_SIMPLE, LIM_DF_SIMPLE) if impl == "simple_dftd3" else (LIM_DE_MIXED, LIM_DF_MIXED)
                        )
                        if not (_is_finite_le(de_val, lim_e) and _is_finite_le(df_val, lim_f)):
                            status = "PARITY_FAIL"
                            note = f"dE/N={de_val:.3e} dF={df_val:.3e}"
                    else:
                        status = "OK_NOREF"
                        note = "missing fp64 ref"
                    if status == "PARITY_FAIL":
                        parity_fails.append(f"SuiteB:{impl}:{struct}:{tier}: {note}")
                    force_tmp.unlink(missing_ok=True)
                    rows.append(
                        [
                            VERSION,
                            impl,
                            struct,
                            tier,
                            k,
                            atoms,
                            status,
                            f"{median(rep_ms):.4f}",
                            f"{min(rep_ms):.4f}",
                            f"{max(rep_ms):.4f}",
                            len(rep_ms),
                            ncalls,
                            f"{median(rep_first):.3f}",
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            de_s,
                            df_s,
                            note,
                        ]
                    )
                    _record_smoke_check(smoke_failures, f"SuiteB:{impl}:{struct}:{tier}", status, note)
                _write_csv(tsv_path, cols, rows)
                print(
                    f"[SuiteB-CPU] {impl} {struct} {tier}: {rows[-1][6]} med={rows[-1][7]} ms "
                    f"rss={rows[-1][13]} pss={rows[-1][14]} MiB eff={rows[-1][15]} dF={rows[-1][19]}",
                    flush=True,
                )
    if args.smoke and len(rows) != len(impls) * len(args.struct_list) * len(tiers):
        smoke_failures.append(f"SuiteB: row count {len(rows)} != {len(impls) * len(args.struct_list) * len(tiers)}")


def run_suite_c(args: argparse.Namespace, out_dir: Path, smoke_failures: list[str], parity_fails: list[str]) -> None:
    """Suite C: 3-body ATM CPU benchmark (Python T1-T6, LAMMPS T1-T6, T1 rcut3 sweep)."""
    timeout_s = 120.0 if args.smoke else float(args.timeout)
    reps = (1,) if args.smoke else (1, 2, 3)
    atm_tiers = ["T1"] if args.smoke else list(ATM_TIERS)
    sweep_vals = (8.0,) if args.smoke else RCUT3_SWEEP

    # C1: Python ATM
    tsv_py = out_dir / "suite_c_cpu_python_atm.tsv"
    cols_py = [
        "version",
        "impl",
        "struct",
        "tier",
        "k",
        "atoms",
        "status",
        "ms_med",
        "ms_min",
        "ms_max",
        "n_reps",
        "n_calls_per_rep",
        "first_ms_med",
        "peak_rss_mib",
        "peak_pss_mib",
        "eff_cores",
        "loadavg_1m",
        "sampler_cpu_ms",
        "dE_atom_eV",
        "dF_max_eV_A",
        "note",
    ]
    rows_py: list[list[Any]] = []
    ref_dir = out_dir / "ref_atm"
    ref_dir.mkdir(parents=True, exist_ok=True)
    py_impls = ("kangd3_cpu_fp64", "kangd3_cpu") if args.only_kang else ("kangd3_cpu_fp64", "kangd3_cpu", "simple_dftd3")
    for impl in py_impls:
        for struct in args.struct_list:
            skip_rest = False
            for tier in atm_tiers:
                k = tier_to_k(struct, tier)
                atoms = tier_atoms(struct, k)
                if skip_rest:
                    rows_py.append(
                        [
                            VERSION,
                            impl,
                            struct,
                            tier,
                            k,
                            atoms,
                            "SKIP",
                            "-",
                            "-",
                            "-",
                            0,
                            0,
                            "-",
                            "0.0",
                            "0.0",
                            "-",
                            "-",
                            "0.0",
                            "-",
                            "-",
                            "prior failure",
                        ]
                    )
                    _write_csv(tsv_py, cols_py, rows_py)
                    continue
                ref_meta_f = ref_dir / f"ref_{struct}_{tier}.json"
                ref_force_f = ref_dir / f"ref_{struct}_{tier}.npy"
                force_tmp = out_dir / f"tmp_atm_{impl}_{struct}_{tier}.npy"
                rep_ms, rep_first, rep_rss, rep_pss, rep_eff, rep_load, rep_scpu = [], [], [], [], [], [], []
                ncalls = 0
                energy_val: float | None = None
                fail_status: str | None = None
                fail_note = ""
                for rep in reps:
                    fout = (ref_force_f if impl == "kangd3_cpu_fp64" else force_tmp) if rep == 1 else None
                    res, data = _run_py_worker(
                        impl,
                        struct,
                        k,
                        True,
                        RCUT3,
                        args.cpus,
                        timeout_s,
                        args.cpu_lib,
                        fout,
                        smoke=bool(args.smoke),
                        simple_site=args.simple_dftd3_site,
                    )
                    rep_rss.append(res["peak_rss_mib"])
                    rep_pss.append(res["peak_pss_mib"])
                    rep_eff.append(res["effective_cores"])
                    rep_load.append(res["loadavg_1m"])
                    rep_scpu.append(res["sampler_cpu_ms"])
                    if res["rc"] != 0 or data is None:
                        fail_status = _classify_run_failure(res["rc"], res["combined"], res["timed_out"])
                        fail_note = _extract_error_note(res["combined"])
                        break
                    rep_ms.append(float(data["ms"]))
                    rep_first.append(float(data["first_ms"]))
                    ncalls = int(data["n_calls"])
                    energy_val = float(data["energy"])
                    if rep == 1 and res["elapsed_s"] > 300.0:
                        break
                if fail_status is not None:
                    force_tmp.unlink(missing_ok=True)
                    rows_py.append(
                        [
                            VERSION,
                            impl,
                            struct,
                            tier,
                            k,
                            atoms,
                            fail_status,
                            "-",
                            "-",
                            "-",
                            len(rep_ms),
                            ncalls,
                            "-",
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            "-",
                            "-",
                            fail_note,
                        ]
                    )
                    _record_smoke_check(smoke_failures, f"SuiteC-Py:{impl}:{struct}:{tier}", fail_status, fail_note)
                    skip_rest = True
                else:
                    status = "OK"
                    note = ""
                    de_s, df_s = "-", "-"
                    if impl == "kangd3_cpu_fp64":
                        if energy_val is not None and math.isfinite(energy_val):
                            ref_meta_f.write_text(json.dumps({"energy": energy_val}), encoding="utf-8")
                            de_s, df_s = "0.000e+00", "0.000e+00"
                        else:
                            status = "PARITY_FAIL"
                            de_s, df_s = "nan", "nan"
                            note = "non-finite fp64 ref energy"
                    elif (
                        ref_meta_f.is_file()
                        and ref_force_f.is_file()
                        and force_tmp.is_file()
                        and energy_val is not None
                    ):
                        re_val = float(json.loads(ref_meta_f.read_text(encoding="utf-8"))["energy"])
                        de_val = abs(energy_val - re_val) / atoms
                        df_val = float(np.abs(np.load(force_tmp) - np.load(ref_force_f)).max())
                        de_s = f"{de_val:.3e}"
                        df_s = f"{df_val:.3e}"
                        lim_e, lim_f = (
                            (LIM_DE_SIMPLE, LIM_DF_SIMPLE) if impl == "simple_dftd3" else (LIM_DE_MIXED, LIM_DF_MIXED)
                        )
                        if not (_is_finite_le(de_val, lim_e) and _is_finite_le(df_val, lim_f)):
                            status = "PARITY_FAIL"
                            note = f"dE/N={de_val:.3e} dF={df_val:.3e}"
                    else:
                        status = "OK_NOREF"
                        note = "missing fp64 ref"
                    if status == "PARITY_FAIL":
                        parity_fails.append(f"SuiteC-Py:{impl}:{struct}:{tier}: {note}")
                    force_tmp.unlink(missing_ok=True)
                    rows_py.append(
                        [
                            VERSION,
                            impl,
                            struct,
                            tier,
                            k,
                            atoms,
                            status,
                            f"{median(rep_ms):.4f}",
                            f"{min(rep_ms):.4f}",
                            f"{max(rep_ms):.4f}",
                            len(rep_ms),
                            ncalls,
                            f"{median(rep_first):.3f}",
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            de_s,
                            df_s,
                            note,
                        ]
                    )
                    _record_smoke_check(smoke_failures, f"SuiteC-Py:{impl}:{struct}:{tier}", status, note)
                _write_csv(tsv_py, cols_py, rows_py)
                print(
                    f"[SuiteC-Py-CPU] {impl} {struct} {tier}: {rows_py[-1][6]} med={rows_py[-1][7]} ms "
                    f"rss={rows_py[-1][13]} pss={rows_py[-1][14]} MiB dF={rows_py[-1][19]}",
                    flush=True,
                )
    if args.smoke and len(rows_py) != len(py_impls) * len(args.struct_list) * len(atm_tiers):
        smoke_failures.append(f"SuiteC-Py: row count {len(rows_py)} != {len(py_impls) * len(args.struct_list) * len(atm_tiers)}")

    # C2: LAMMPS ATM
    tsv_lmp = out_dir / "suite_c_cpu_lammps_atm.tsv"
    cols_lmp = [
        "version",
        "struct",
        "tier",
        "k",
        "atoms",
        "variant",
        "status",
        "steady_ms_med",
        "steady_ms_min",
        "steady_ms_max",
        "n_reps",
        "warmup_steps",
        "nsteps",
        "peak_rss_mib",
        "peak_pss_mib",
        "eff_cores",
        "loadavg_1m",
        "sampler_cpu_ms",
        "elapsed_s",
        "pe_raw",
        "dE_atom_eV",
        "note",
    ]
    rows_lmp: list[list[Any]] = []
    for struct in args.struct_list:
        ref_pe_atm: dict[str, float] = {}
        for prec in ("fp64", "fp32"):
            var = f"kang-cpu-{prec}-atm"
            d3args = f"d3/kang bj pbe cutoff {CUTOFF} cn_cutoff {CN_CUTOFF} precision {prec} three_body yes rcut3 {RCUT3} device cpu"
            skip_rest = False
            for tier in atm_tiers:
                k = tier_to_k(struct, tier)
                atoms = tier_atoms(struct, k)
                if skip_rest:
                    rows_lmp.append(
                        [
                            VERSION,
                            struct,
                            tier,
                            k,
                            atoms,
                            var,
                            "SKIP",
                            "-",
                            "-",
                            "-",
                            0,
                            0,
                            0,
                            "0.0",
                            "0.0",
                            "-",
                            "-",
                            "0.0",
                            "0.00",
                            "-",
                            "-",
                            "prior failure",
                        ]
                    )
                    _write_csv(tsv_lmp, cols_lmp, rows_lmp)
                    continue
                warm = 2 if args.smoke else 5
                nsteps = (
                    3 if args.smoke else (20 if tier in ("T1", "T2", "T3") else (10 if tier in ("T4", "T5") else 5))
                )
                rep_ms, rep_rss, rep_pss, rep_eff, rep_load, rep_scpu, rep_el = [], [], [], [], [], [], []
                pe_val: float | None = None
                pe_tok = "-"
                fail_status: str | None = None
                fail_note = ""
                for rep in reps:
                    tag = f"sc_{struct}_{tier}_{var}_r{rep}"
                    cmd = _build_lammps_cmd(args.lmp_cpu, [], struct, k, d3args, warm, nsteps, out_dir / f"{tag}.log")
                    res = run_with_monitors(cmd, env=arm_env(args.cpus), timeout_s=timeout_s)
                    ms = parse_lammps_loop_ms(res["combined"], nsteps) if res["rc"] == 0 else None
                    pe, tok = parse_lammps_pe_token(res["combined"]) if res["rc"] == 0 else (None, "-")
                    rep_rss.append(res["peak_rss_mib"])
                    rep_pss.append(res["peak_pss_mib"])
                    rep_eff.append(res["effective_cores"])
                    rep_load.append(res["loadavg_1m"])
                    rep_scpu.append(res["sampler_cpu_ms"])
                    rep_el.append(res["elapsed_s"])
                    if res["rc"] != 0 or ms is None:
                        fail_status = _classify_run_failure(res["rc"], res["combined"], res["timed_out"])
                        fail_note = _extract_error_note(res["combined"])
                        break
                    rep_ms.append(ms)
                    pe_val = pe
                    pe_tok = tok
                    if rep == 1 and res["elapsed_s"] > 300.0:
                        break
                if fail_status is not None:
                    rows_lmp.append(
                        [
                            VERSION,
                            struct,
                            tier,
                            k,
                            atoms,
                            var,
                            fail_status,
                            "-",
                            "-",
                            "-",
                            len(rep_ms),
                            warm,
                            nsteps,
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            f"{sum(rep_el):.2f}",
                            "-",
                            "-",
                            fail_note,
                        ]
                    )
                    _record_smoke_check(smoke_failures, f"SuiteC-LMP:{struct}:{tier}:{var}", fail_status, fail_note)
                    skip_rest = True
                else:
                    status = "OK"
                    note = ""
                    if prec == "fp64":
                        if pe_val is not None and math.isfinite(pe_val):
                            ref_pe_atm[tier] = pe_val
                            de_s = "0.000e+00"
                        else:
                            status = "PARITY_FAIL"
                            de_s = "nan"
                            note = f"non-finite ref pe_raw={pe_tok}"
                    elif tier in ref_pe_atm and pe_val is not None:
                        de_val = abs(pe_val - ref_pe_atm[tier]) / atoms
                        de_s = f"{de_val:.3e}"
                        if not _is_finite_le(de_val, LIM_DE_LMP):
                            status = "PARITY_FAIL"
                            note = f"dE/N={de_val:.3e}"
                    else:
                        status = "OK_NOREF"
                        de_s = "-"
                        note = "missing fp64 ref"
                    if status == "PARITY_FAIL":
                        parity_fails.append(f"SuiteC-LMP:{struct}:{tier}:{var}: {note}")
                    rows_lmp.append(
                        [
                            VERSION,
                            struct,
                            tier,
                            k,
                            atoms,
                            var,
                            status,
                            f"{median(rep_ms):.4f}",
                            f"{min(rep_ms):.4f}",
                            f"{max(rep_ms):.4f}",
                            len(rep_ms),
                            warm,
                            nsteps,
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            f"{median(rep_el):.2f}",
                            pe_tok,
                            de_s,
                            note,
                        ]
                    )
                    _record_smoke_check(smoke_failures, f"SuiteC-LMP:{struct}:{tier}:{var}", status, note)
                _write_csv(tsv_lmp, cols_lmp, rows_lmp)
                print(
                    f"[SuiteC-LMP-CPU] {struct} {tier} {var}: {rows_lmp[-1][6]} med={rows_lmp[-1][7]} ms "
                    f"rss={rows_lmp[-1][13]} pss={rows_lmp[-1][14]} MiB",
                    flush=True,
                )
    if args.smoke and len(rows_lmp) != len(args.struct_list) * 2 * len(atm_tiers):
        smoke_failures.append(f"SuiteC-LMP: row count {len(rows_lmp)} != {len(args.struct_list) * 2 * len(atm_tiers)}")

    # C3: T1 rcut3 sweep
    tsv_sw = out_dir / "suite_c_cpu_rcut3.tsv"
    cols_sw = [
        "version",
        "impl",
        "struct",
        "tier",
        "k",
        "atoms",
        "rcut3_A",
        "status",
        "ms_med",
        "ms_min",
        "ms_max",
        "n_reps",
        "peak_rss_mib",
        "peak_pss_mib",
        "eff_cores",
        "loadavg_1m",
        "sampler_cpu_ms",
        "dE_atom_eV",
        "dF_max_eV_A",
        "note",
    ]
    rows_sw: list[list[Any]] = []
    ref_sw_dir = out_dir / "ref_rcut3"
    ref_sw_dir.mkdir(parents=True, exist_ok=True)
    for impl in py_impls:
        for struct in args.struct_list:
            k = tier_to_k(struct, "T1")
            atoms = tier_atoms(struct, k)
            for rc3 in sweep_vals:
                rc3_tag = f"{rc3:.2f}".replace(".", "p")
                ref_meta_f = ref_sw_dir / f"ref_{struct}_{rc3_tag}.json"
                ref_force_f = ref_sw_dir / f"ref_{struct}_{rc3_tag}.npy"
                force_tmp = out_dir / f"tmp_sw_{impl}_{struct}_{rc3_tag}.npy"
                rep_ms, rep_rss, rep_pss, rep_eff, rep_load, rep_scpu = [], [], [], [], [], []
                energy_val: float | None = None
                fail_status: str | None = None
                fail_note = ""
                for rep in reps:
                    fout = (ref_force_f if impl == "kangd3_cpu_fp64" else force_tmp) if rep == 1 else None
                    res, data = _run_py_worker(
                        impl,
                        struct,
                        k,
                        True,
                        rc3,
                        args.cpus,
                        timeout_s,
                        args.cpu_lib,
                        fout,
                        smoke=bool(args.smoke),
                        simple_site=args.simple_dftd3_site,
                    )
                    rep_rss.append(res["peak_rss_mib"])
                    rep_pss.append(res["peak_pss_mib"])
                    rep_eff.append(res["effective_cores"])
                    rep_load.append(res["loadavg_1m"])
                    rep_scpu.append(res["sampler_cpu_ms"])
                    if res["rc"] != 0 or data is None:
                        fail_status = _classify_run_failure(res["rc"], res["combined"], res["timed_out"])
                        fail_note = _extract_error_note(res["combined"])
                        break
                    rep_ms.append(float(data["ms"]))
                    energy_val = float(data["energy"])
                    if rep == 1 and res["elapsed_s"] > 300.0:
                        break
                if fail_status is not None:
                    force_tmp.unlink(missing_ok=True)
                    rows_sw.append(
                        [
                            VERSION,
                            impl,
                            struct,
                            "T1",
                            k,
                            atoms,
                            f"{rc3:.4f}",
                            fail_status,
                            "-",
                            "-",
                            "-",
                            len(rep_ms),
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            "-",
                            "-",
                            fail_note,
                        ]
                    )
                    _record_smoke_check(
                        smoke_failures, f"SuiteC-rcut3:{impl}:{struct}:{rc3:.2f}", fail_status, fail_note
                    )
                else:
                    status = "OK"
                    note = ""
                    de_s, df_s = "-", "-"
                    if impl == "kangd3_cpu_fp64":
                        if energy_val is not None and math.isfinite(energy_val):
                            ref_meta_f.write_text(json.dumps({"energy": energy_val}), encoding="utf-8")
                            de_s, df_s = "0.000e+00", "0.000e+00"
                        else:
                            status = "PARITY_FAIL"
                            de_s, df_s = "nan", "nan"
                            note = "non-finite fp64 ref energy"
                    elif (
                        ref_meta_f.is_file()
                        and ref_force_f.is_file()
                        and force_tmp.is_file()
                        and energy_val is not None
                    ):
                        re_val = float(json.loads(ref_meta_f.read_text(encoding="utf-8"))["energy"])
                        de_val = abs(energy_val - re_val) / atoms
                        df_val = float(np.abs(np.load(force_tmp) - np.load(ref_force_f)).max())
                        de_s = f"{de_val:.3e}"
                        df_s = f"{df_val:.3e}"
                        lim_e, lim_f = (
                            (LIM_DE_SIMPLE, LIM_DF_SIMPLE) if impl == "simple_dftd3" else (LIM_DE_MIXED, LIM_DF_MIXED)
                        )
                        if not (_is_finite_le(de_val, lim_e) and _is_finite_le(df_val, lim_f)):
                            status = "PARITY_FAIL"
                            note = f"dE/N={de_val:.3e} dF={df_val:.3e}"
                    else:
                        status = "OK_NOREF"
                        note = "missing fp64 ref"
                    if status == "PARITY_FAIL":
                        parity_fails.append(f"SuiteC-rcut3:{impl}:{struct}:{rc3:.2f}: {note}")
                    force_tmp.unlink(missing_ok=True)
                    rows_sw.append(
                        [
                            VERSION,
                            impl,
                            struct,
                            "T1",
                            k,
                            atoms,
                            f"{rc3:.4f}",
                            status,
                            f"{median(rep_ms):.4f}",
                            f"{min(rep_ms):.4f}",
                            f"{max(rep_ms):.4f}",
                            len(rep_ms),
                            f"{max(rep_rss):.1f}",
                            _max_pss_str(rep_pss),
                            f"{median(rep_eff):.2f}",
                            f"{median(rep_load):.2f}",
                            f"{max(rep_scpu):.1f}",
                            de_s,
                            df_s,
                            note,
                        ]
                    )
                    _record_smoke_check(smoke_failures, f"SuiteC-rcut3:{impl}:{struct}:{rc3:.2f}", status, note)
                _write_csv(tsv_sw, cols_sw, rows_sw)
                print(
                    f"[SuiteC-rcut3] {impl} {struct} rcut3={rc3:.2f}: {rows_sw[-1][7]} med={rows_sw[-1][8]} ms",
                    flush=True,
                )
    if args.smoke and len(rows_sw) != len(py_impls) * len(args.struct_list) * len(sweep_vals):
        smoke_failures.append(f"SuiteC-rcut3: row count {len(rows_sw)} != {len(py_impls) * len(args.struct_list) * len(sweep_vals)}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Multi-core CPU benchmark for KANG-D3")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--impl", default="")
    ap.add_argument("--struct", default="al_alkane")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--atm", action="store_true")
    ap.add_argument("--rcut3", type=float, default=RCUT3)
    ap.add_argument("--force-out", default="")
    ap.add_argument("--parity-only", action="store_true")

    ap.add_argument("--suite", choices=("all", "sentinel", "a", "b", "ba", "c"), default="all")
    ap.add_argument("--structs", default="al_alkane,water,hea", help="comma-separated structure list")
    ap.add_argument("--only-kang", action="store_true", help="skip simple_dftd3 and cpu-6mpi in Suites A/B/C1/C3")
    ap.add_argument("--smoke", action="store_true", help="run sentinel + T1 single-rep smoke (fail-closed)")
    ap.add_argument("--out-dir", type=Path, default=Path("cpu_bench_out"))
    ap.add_argument("--cpus", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--cpu-lib", type=Path, default=Path(os.environ.get("KANGD3_CPU_LIB", "libkangd3_cpu.so")))
    ap.add_argument("--gpu-lib", type=Path, default=Path(os.environ.get("KANGD3_GPU_LIB", "libkangd3_v020.so")))
    ap.add_argument("--lmp-cpu", type=Path, default=Path(os.environ.get("KANGD3_LMP_CPU", "lmp_cpu")))
    ap.add_argument("--lmp-d3only", type=Path, default=Path(os.environ.get("KANGD3_D3_LMP", "lmp")))
    ap.add_argument("--mpirun", default=os.environ.get("KANGD3_MPIRUN", "mpirun"))
    env_simple_site = os.environ.get("KANGD3_SIMPLE_DFTD3_SITE", "")
    ap.add_argument("--simple-dftd3-site", type=Path, default=Path(env_simple_site) if env_simple_site else None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker:
        worker_mode(args)
        return
    if args.cpus < 1:
        raise SystemExit(f"ERROR: --cpus must be >= 1 (got {args.cpus})")
    args.struct_list = tuple(dict.fromkeys(s.strip() for s in args.structs.split(",") if s.strip()))
    if not args.struct_list:
        raise SystemExit("ERROR: --structs must name at least one structure")
    invalid_structs = [s for s in args.struct_list if s not in STRUCTS]
    if invalid_structs:
        raise SystemExit(f"ERROR: unknown structure(s) in --structs: {invalid_structs} (valid: {sorted(STRUCTS)})")
    for label, path in (
        ("cpu-lib", args.cpu_lib),
        ("gpu-lib", args.gpu_lib),
        ("lmp-cpu", args.lmp_cpu),
        ("lmp-d3only", args.lmp_d3only),
        ("bench.lmp", BENCH_LMP),
    ):
        if not path.is_file():
            raise SystemExit(f"ERROR: missing {label}: {path}")
    if args.simple_dftd3_site is not None:
        _resolve_simple_dftd3_so(args.simple_dftd3_site)
    if shutil.which(args.mpirun) is None and not Path(args.mpirun).is_file():
        raise SystemExit(f"ERROR: missing mpirun: {args.mpirun}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_cpu_manifest(out_dir, args)

    smoke_failures: list[str] = []
    parity_fails: list[str] = []
    if args.suite in ("all", "sentinel"):
        run_sentinel(args, out_dir)
    if args.suite in ("all", "b", "ba"):
        run_suite_b(args, out_dir, smoke_failures, parity_fails)
    if args.suite in ("all", "a", "ba"):
        run_suite_a(args, out_dir, smoke_failures, parity_fails)
    if args.suite in ("all", "c"):
        run_suite_c(args, out_dir, smoke_failures, parity_fails)

    print(f"PARITY_FAIL_COUNT={len(parity_fails)}", flush=True)
    if parity_fails:
        for msg in parity_fails:
            print(f"  PARITY_FAIL: {msg}", file=sys.stderr)
    if args.smoke and smoke_failures:
        print("SMOKE_FAIL:", file=sys.stderr)
        for msg in smoke_failures:
            print(f"  - {msg}", file=sys.stderr)
        raise SystemExit(1)
    if parity_fails:
        raise SystemExit(2)
    print("CPU_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
