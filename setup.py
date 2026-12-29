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


def build_libkangd3(out_dir, build_temp, debug=False, parallel=None):
    """Build libkangd3 shared library with CMake and copy it into out_dir."""
    build_temp = Path(build_temp)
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
    ]

    arch = (
        os.environ.get("KANGD3_CUDA_ARCH") or os.environ.get("CUDAARCHS") or os.environ.get("CMAKE_CUDA_ARCHITECTURES")
    )
    if arch:
        arch_clean = ";".join(re.sub(r"^sm_?", "", a.strip()) for a in arch.split(";") if a.strip())
        cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch_clean}")

    extra_args = _split_cmake_args(os.environ.get("CMAKE_ARGS", ""))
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
    shutil.copy2(built, out_dir / dest_name)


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
                Path(build_cmd.build_temp) / "kangd3",
                debug=bool(getattr(build_cmd, "debug", False)),
            )


class CMakeDevelop(develop):
    def run(self):
        if not self.dry_run:
            build_cmd = self.get_finalized_command("build")
            build_libkangd3(
                ROOT / "python" / "kangd3",
                Path(build_cmd.build_temp) / "kangd3",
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
                    Path(build_cmd.build_temp) / "kangd3",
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
