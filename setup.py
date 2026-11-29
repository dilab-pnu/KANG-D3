import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    _bdist_wheel = None


ROOT = Path(__file__).resolve().parent


class CMakeBuildExt(build_ext):
    """Build libkangd3 shared library with CMake and place it inside the kangd3 package."""

    def build_extension(self, ext):
        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)
        out_dir = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)

        cfg = "Debug" if self.debug else "Release"
        cmake_args = [
            "-S", str(ROOT / "lib"),
            "-B", str(build_temp),
            f"-DCMAKE_BUILD_TYPE={cfg}",
            "-DKANGD3_COPY_TO_PYTHON=OFF",
        ]

        arch = os.environ.get("KANGD3_CUDA_ARCH") or os.environ.get("CUDAARCHS") or os.environ.get("CMAKE_CUDA_ARCHITECTURES")
        if arch:
            cmake_args.append(f"-DCMAKE_CUDA_ARCHITECTURES={re.sub(r'^sm_?', '', arch)}")

        extra_args = shlex.split(os.environ.get("CMAKE_ARGS", ""))
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if cuda_home and not any("CMAKE_CUDA_COMPILER" in a for a in extra_args):
            nvcc = Path(cuda_home) / "bin" / "nvcc"
            if nvcc.exists():
                cmake_args.append(f"-DCUDAToolkit_ROOT={cuda_home}")
                cmake_args.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
        cmake_args.extend(extra_args)

        subprocess.run(["cmake", *cmake_args], check=True)
        jobs = str(self.parallel or os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or os.cpu_count() or 4)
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


cmdclass = {"build_ext": CMakeBuildExt}
if _bdist_wheel is not None:
    class BdistWheel(_bdist_wheel):
        def get_tag(self):
            _, _, plat = super().get_tag()
            return "py3", "none", plat

    cmdclass["bdist_wheel"] = BdistWheel


setup(
    package_dir={"": "python"},
    packages=find_packages(where="python", include=["kangd3*"]),
    ext_modules=[Extension("kangd3._kangd3_lib", sources=[])],
    cmdclass=cmdclass,
)
