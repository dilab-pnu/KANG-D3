import ctypes
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.command.develop import develop

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
except ImportError:
    _editable_wheel = None

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        _bdist_wheel = None


ROOT = Path(__file__).resolve().parent


def _split_cmake_args(raw):
    """Split CMAKE_ARGS respecting quotes without mangling Windows backslashes."""
    if sys.platform != "win32":
        return shlex.split(raw)
    args = []
    cur = []
    in_quote = False
    has_token = False
    for ch in raw:
        if ch == '"':
            in_quote = not in_quote
            has_token = True
        elif ch.isspace() and not in_quote:
            if has_token:
                args.append("".join(cur))
                cur = []
                has_token = False
        else:
            cur.append(ch)
            has_token = True
    if has_token:
        args.append("".join(cur))
    if in_quote:
        raise ValueError(f"Unmatched quote in CMAKE_ARGS: {raw!r}")
    return args


def _parse_cpu_only_env(raw):
    """Parse KANGD3_CPU_ONLY with unified strict vocabulary (unset -> None)."""
    if raw is None:
        return None
    s = raw.strip().lower()
    if s in ("1", "true", "on", "yes"):
        return True
    if s in ("0", "false", "off", "no"):
        return False
    raise ValueError(
        f"Invalid KANGD3_CPU_ONLY={raw!r}; expected one of 0/1/true/false/on/off/yes/no (or unset for CUDA default)"
    )


def _extract_cmake_cuda_flag(extra_args):
    """Scan CMAKE_ARGS tokens for explicit -DKANGD3_CUDA=... and return 'ON'/'OFF' or None."""
    found = None
    i = 0
    while i < len(extra_args):
        tok = extra_args[i]
        val = None
        if tok == "-D" and i + 1 < len(extra_args):
            nxt = extra_args[i + 1]
            if nxt.startswith("KANGD3_CUDA=") or nxt.startswith("KANGD3_CUDA:"):
                val = nxt.split("=", 1)[1] if "=" in nxt else ""
                i += 1
        elif tok == "-UKANGD3_CUDA" or (tok == "-U" and i + 1 < len(extra_args) and extra_args[i + 1] == "KANGD3_CUDA"):
            raise ValueError("Removing KANGD3_CUDA via -U in CMAKE_ARGS is not allowed")
        elif tok.startswith("-DKANGD3_CUDA=") or tok.startswith("-DKANGD3_CUDA:"):
            val = tok.split("=", 1)[1] if "=" in tok else ""
        if val is not None:
            if val not in ("ON", "OFF"):
                raise ValueError(f"Invalid -DKANGD3_CUDA={val!r} in CMAKE_ARGS; expected strictly 'ON' or 'OFF'")
            if found is not None and found != val:
                raise ValueError(f"Conflicting -DKANGD3_CUDA values in CMAKE_ARGS: {found} vs {val}")
            found = val
        i += 1
    return found


def _resolve_build_cuda(extra_args):
    """Resolve effective KANGD3_CUDA ('ON' or 'OFF') with strict conflict checks and no auto-fallback."""
    env_raw = os.environ.get("KANGD3_CPU_ONLY")
    env_cpu = _parse_cpu_only_env(env_raw)
    cmake_cuda = _extract_cmake_cuda_flag(extra_args)
    if env_cpu is not None and cmake_cuda is not None:
        want_cuda = "OFF" if env_cpu else "ON"
        if cmake_cuda != want_cuda:
            raise ValueError(f"Conflicting KANGD3_CPU_ONLY={env_raw!r} and CMAKE_ARGS -DKANGD3_CUDA={cmake_cuda}")
        return want_cuda
    if env_cpu is not None:
        return "OFF" if env_cpu else "ON"
    if cmake_cuda is not None:
        return cmake_cuda
    return "ON"


def build_libkangd3(out_dir, build_temp, debug=False, parallel=None):
    """Build libkangd3 shared library with CMake and copy it into out_dir."""
    extra_args = _split_cmake_args(os.environ.get("CMAKE_ARGS", ""))
    cuda_mode = _resolve_build_cuda(extra_args)
    cpu_only = cuda_mode == "OFF"

    # Mode-specific build directory prevents stale CMakeCache.txt from switching CUDA <-> CPU silently.
    build_temp = Path(build_temp) / ("kangd3-cpu" if cpu_only else "kangd3-cuda")
    build_temp.mkdir(parents=True, exist_ok=True)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = "Debug" if debug else "Release"
    cmake_args = [
        "-S",
        str(ROOT / "lib"),
        "-B",
        str(build_temp),
        f"-DCMAKE_BUILD_TYPE={cfg}",
        "-DKANGD3_COPY_TO_PYTHON=OFF",
        f"-DKANGD3_CUDA={cuda_mode}",
    ]

    if not cpu_only:
        arch = (
            os.environ.get("KANGD3_CUDA_ARCH")
            or os.environ.get("CUDAARCHS")
            or os.environ.get("CMAKE_CUDA_ARCHITECTURES")
        )
        if arch:
            arch_clean = ";".join(re.sub(r"^sm_?", "", a.strip()) for a in arch.split(";") if a.strip())
            cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch_clean}")

        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if cuda_home and not any("CMAKE_CUDA_COMPILER" in a for a in extra_args):
            nvcc = Path(cuda_home) / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
            if nvcc.exists():
                cmake_args.append(f"-DCUDAToolkit_ROOT={cuda_home}")
                cmake_args.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
    cmake_args.extend(extra_args)

    subprocess.run(["cmake", *cmake_args], check=True)
    jobs = str(parallel or os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or os.cpu_count() or 4)
    subprocess.run(["cmake", "--build", str(build_temp), "--parallel", jobs], check=True)

    built = None
    for pat in ("libkangd3.so*", "libkangd3.dylib", "kangd3.dll", "libkangd3.dll"):
        matches = sorted(p for p in build_temp.rglob(pat) if p.is_file())
        if matches:
            built = matches[0]
            break
    if built is None:
        raise FileNotFoundError(f"Built libkangd3 shared library not found under {build_temp}")

    dest_name = "libkangd3.so" if built.name.startswith("libkangd3.so") else built.name
    dest_path = out_dir / dest_name
    shutil.copy2(built, dest_path)

    # Post-build invariant check: verify the built binary matches the requested CUDA/CPU-only mode.
    lib = ctypes.CDLL(str(dest_path))
    if not hasattr(lib, "kangd3_has_cuda"):
        raise RuntimeError(f"Built library {dest_path} is missing required symbol kangd3_has_cuda")
    lib.kangd3_has_cuda.restype = ctypes.c_int
    lib.kangd3_has_cuda.argtypes = []
    actual_cuda = bool(lib.kangd3_has_cuda())
    expected_cuda = not cpu_only
    if actual_cuda != expected_cuda:
        raise RuntimeError(
            f"Built library mode mismatch for {dest_path}: kangd3_has_cuda()={actual_cuda}, expected {expected_cuda}"
        )


class BinaryDistribution(Distribution):
    """Force platform-specific wheel tags even though ctypes loads libkangd3 dynamically."""

    def has_ext_modules(self):
        return True


class CMakeBuildPy(build_py):
    def run(self):
        super().run()
        if not self.dry_run and not getattr(self, "editable_mode", False):
            build_cmd = self.get_finalized_command("build")
            build_libkangd3(
                Path(self.build_lib) / "kangd3",
                Path(build_cmd.build_temp),
                debug=bool(getattr(build_cmd, "debug", False)),
            )


class CMakeDevelop(develop):
    def run(self):
        if not self.dry_run:
            build_cmd = self.get_finalized_command("build")
            build_libkangd3(
                ROOT / "python" / "kangd3",
                Path(build_cmd.build_temp),
                debug=bool(getattr(build_cmd, "debug", False)),
            )
        super().run()


cmdclass = {
    "build_py": CMakeBuildPy,
    "develop": CMakeDevelop,
}

if _editable_wheel is not None:

    class CMakeEditableWheel(_editable_wheel):
        def run(self):
            if not self.dry_run:
                build_cmd = self.get_finalized_command("build")
                build_libkangd3(
                    ROOT / "python" / "kangd3",
                    Path(build_cmd.build_temp),
                    debug=bool(getattr(build_cmd, "debug", False)),
                )
            super().run()

    cmdclass["editable_wheel"] = CMakeEditableWheel

if _bdist_wheel is not None:

    class BdistWheel(_bdist_wheel):  # ty: ignore[unsupported-base]
        def get_tag(self):
            _, _, plat = super().get_tag()
            return "py3", "none", plat

    cmdclass["bdist_wheel"] = BdistWheel


setup(
    package_dir={"": "python"},
    packages=find_packages(where="python", include=["kangd3*"]),
    distclass=BinaryDistribution,
    cmdclass=cmdclass,
)
