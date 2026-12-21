"""Shared definitions, data loaders, GPU memory sampling, and provenance helpers for KANG-D3 v0.1.0 benchmarks."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

REPO = Path(__file__).resolve().parents[2]


def _detect_version() -> str:
    env_ver = os.environ.get("KANGD3_BENCH_VERSION", "").strip()
    if env_ver:
        return env_ver
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO), "describe", "--tags", "--always", "--dirty"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    init_py = REPO / "python" / "kangd3" / "__init__.py"
    if init_py.is_file():
        m = re.search(r'__version__\s*=\s*"([^"]+)"', init_py.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    return "unknown"


VERSION = _detect_version()
CUTOFF = 50.2021628
CN_CUTOFF = 21.1670904
RCUT3 = 21.1670904
AU = 0.52917726
HA = 27.21138505

STRUCTS = {
    "al_alkane": {
        "file": REPO / "examples" / "al_alkane.data",
        "atom_style": "molecular",
        "elems": "Al C H",
        "type_z": {1: 13, 2: 6, 3: 1},
        "is_3d": False,
        "base_atoms": 440,
        "ks": [1, 2, 4, 6, 12, 16, 32, 48],
    },
    "water": {
        "file": REPO / "examples" / "water.data",
        "atom_style": "atomic",
        "elems": "O H",
        "type_z": {1: 8, 2: 1},
        "is_3d": True,
        "base_atoms": 255,
        "ks": [1, 2, 3, 4, 6, 8, 12, 16],
    },
    "hea": {
        "file": REPO / "examples" / "hea.data",
        "atom_style": "atomic",
        "elems": "Cr Mn Fe Co Ni",
        "type_z": {1: 24, 2: 25, 3: 26, 4: 27, 5: 28},
        "is_3d": True,
        "base_atoms": 256,
        "ks": [1, 2, 3, 4, 6, 8, 12, 16],
    },
}

TIERS = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]


def tier_to_k(struct: str, tier: str) -> int:
    """Return replication factor k for a structure and tier T1..T8."""
    idx = TIERS.index(tier)
    return int(STRUCTS[struct]["ks"][idx])


def k_to_tier(struct: str, k: int) -> str:
    """Return canonical tier name T1..T8 for a structure and replication k."""
    idx = STRUCTS[struct]["ks"].index(k)
    return TIERS[idx]


def tier_atoms(struct: str, k: int) -> int:
    """Return expected atom count at replication factor k."""
    s = STRUCTS[struct]
    return int(s["base_atoms"]) * (k * k * k if s["is_3d"] else k * k)


def lammps_warmup_steps(tier: str) -> int:
    """Adaptive KANG-D3 LAMMPS warm-up so runtime autotuning always settles before measurement."""
    if tier == "T1":
        return 260
    if tier == "T2":
        return 160
    if tier in ("T3", "T4"):
        return 90
    return 60


def atm_lammps_warmup_steps(tier: str, prec: str = "fp32") -> int:
    """Adaptive ATM LAMMPS warm-up matched to ATM autotuning (<= 21 tune calls + warm-up)."""
    if prec == "fp64":
        return 30 if tier == "T1" else 25
    if tier == "T1":
        return 50
    if tier == "T2":
        return 40
    if tier in ("T3", "T4"):
        return 30
    return 25


def read_lammps_data(path: Path, type_z: dict[int, int]):
    """Read an orthogonal LAMMPS data file (atomic or molecular) and return (numbers, pos, cell)."""
    import numpy as np
    lines = path.read_text(encoding="utf-8").splitlines()
    box: dict[str, tuple[float, float]] = {}
    atoms: list[tuple[int, int, float, float, float]] = []
    sec: str | None = None
    style: str | None = None
    for ln in lines:
        raw = ln
        t = ln.split("#")[0].split()
        if not t:
            continue
        if len(t) >= 4 and t[2].endswith("lo") and t[2][0] in "xyz":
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
    types = np.array([a[1] for a in atoms], dtype=np.int32)
    pos = np.array([a[2:] for a in atoms], dtype=np.float64)
    cell = np.diag([box[ax][1] - box[ax][0] for ax in "xyz"]).astype(np.float64)
    numbers = np.array([type_z[int(tp)] for tp in types], dtype=np.int32)
    return numbers, pos, cell


def load_lammps_replicated(struct: str, k: int):
    """Load and replicate a canonical benchmark structure by k."""
    import numpy as np
    spec = STRUCTS[struct]
    z0, pos0, cell0 = read_lammps_data(spec["file"], spec["type_z"])
    nx = ny = k
    nz = k if spec["is_3d"] else 1
    if nx == 1 and ny == 1 and nz == 1:
        return z0, pos0, cell0
    shifts = np.array(
        [cell0[0] * ix + cell0[1] * iy + cell0[2] * iz for ix in range(nx) for iy in range(ny) for iz in range(nz)],
        dtype=np.float64,
    )
    pos = (pos0[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    z = np.tile(z0, nx * ny * nz)
    cell = cell0.copy()
    cell[0] *= nx
    cell[1] *= ny
    cell[2] *= nz
    return z, np.ascontiguousarray(pos, dtype=np.float64), np.ascontiguousarray(cell, dtype=np.float64)


def sha256_file(path: Path) -> str | None:
    """Compute SHA256 hex digest of a file if it exists."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def query_gpu_info() -> dict[str, Any]:
    """Return GPU model, driver, VRAM, and SM/mem clocks via nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return {"gpu": "none"}
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.memory,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return {"raw": lines, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset")}


def query_idle_mib() -> int:
    """Query current baseline GPU memory in MiB before launching a timed workload."""
    if shutil.which("nvidia-smi") is None:
        return 0
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    vals = [int(x.strip()) for x in res.stdout.splitlines() if x.strip().isdigit()]
    return vals[0] if vals else 0


@contextmanager
def sample_gpu_mem(mem_file: Path, interval_ms: int = 50):
    """Background 50 ms nvidia-smi peak memory sampler context manager."""
    if shutil.which("nvidia-smi") is None:
        yield {"idle_mib": 0, "peak_raw_mib": 0, "peak_delta_mib": 0}
        return
    idle = query_idle_mib()
    f = mem_file.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", str(interval_ms)],
        stdout=f,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    stats: dict[str, int] = {"idle_mib": idle, "peak_raw_mib": idle, "peak_delta_mib": 0}
    try:
        yield stats
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        f.close()
        vals = [int(x.strip()) for x in mem_file.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip().isdigit()]
        if vals:
            peak_raw = max(vals)
            stats["peak_raw_mib"] = peak_raw
            stats["peak_delta_mib"] = max(0, peak_raw - idle)


def to_text(val: str | bytes | None) -> str:
    """Decode subprocess stdout/stderr (which may be bytes on TimeoutExpired) safely."""
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def classify_failure(rc: int, text: str) -> str:
    """Classify non-zero exit deterministically as OOM, TIMEOUT, or RUNTIME_ERR."""
    if rc == 124 or rc == -9 or "timed out" in text.lower() or "timeout" in text.lower():
        return "TIMEOUT"
    low = text.lower()
    if any(tok in low for tok in ("out of memory", "cuda error: out of memory", "oom", "memory allocation", "insufficient memory", "bad_alloc")):
        return "OOM"
    return "RUNTIME_ERR"


def git_info() -> dict[str, str]:
    """Read git HEAD and VERSION_INFO if staged without .git."""
    vi = REPO / "VERSION_INFO.txt"
    if vi.is_file():
        return {"version_info": vi.read_text(encoding="utf-8").strip()}
    try:
        sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--short"], text=True).strip()
        return {"git_sha": sha, "dirty": dirty}
    except Exception:
        return {"git_sha": "unknown"}


def write_manifest(out_dir: Path, suite: str, binaries: dict[str, Path] | None = None, extra: dict[str, Any] | None = None):
    """Write standardized JSON provenance manifest for a benchmark run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "suite": suite,
        "version": VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "hostname": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "windows"),
        "cutoffs": {"cutoff_A": CUTOFF, "cn_cutoff_A": CN_CUTOFF, "rcut3_A": RCUT3},
        "gpu": query_gpu_info(),
        "repo": git_info(),
        "structures_sha256": {name: sha256_file(spec["file"]) for name, spec in STRUCTS.items()},
    }
    if binaries:
        data["binaries_sha256"] = {k: sha256_file(Path(v)) for k, v in binaries.items()}
    if extra:
        data["extra"] = extra
    (out_dir / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def parse_lammps_loop_ms(screen_text: str, nsteps: int) -> float | None:
    """Extract steady-state Loop time (ms/step) from the final run block in LAMMPS output."""
    matches = re.findall(r"^Loop time of\s+([0-9.eE+-]+)\s+on", screen_text, flags=re.M)
    if not matches:
        return None
    return 1e3 * float(matches[-1]) / float(nsteps)


def time_python_calls(fn, n_min: int = 5, target_s: float = 1.0, sync_fn=None) -> tuple[float, int]:
    """Run two warm-up calls then adaptive repetitions targeting at least target_s total elapsed time."""
    import math
    for _ in range(2):
        fn()
    if sync_fn is not None:
        sync_fn()
    t0 = time.perf_counter()
    fn()
    if sync_fn is not None:
        sync_fn()
    dt_one = max(time.perf_counter() - t0, 1e-6)
    reps = max(n_min, min(200, int(math.ceil(target_s / dt_one))))
    if dt_one > 2.0:
        reps = 3
    times: list[float] = []
    for _ in range(reps):
        ts = time.perf_counter()
        fn()
        if sync_fn is not None:
            sync_fn()
        times.append((time.perf_counter() - ts) * 1e3)
    return float(median(times)), reps
