#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH -t 01:00:00
#SBATCH --output=perf-runs/perf_check.%j.out
#SBATCH --error=perf-runs/perf_check.%j.err
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "$HOME/lammps/site.sh"
kangd3_load_env d3cmp
export OMP_NUM_THREADS=6
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
export D3CMP_ATM=1
export D3CMP_RATM=21.1670904

rev=$(git rev-parse --short HEAD)
out="$PWD/perf-runs/${SLURM_JOB_ID:-manual}-${rev}"
mkdir -p "$out"

{
  echo "rev=$rev"
  date -Iseconds
  nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
} > "$out/meta.txt"

echo "=== BUILD libkangd3.so ==="
bash contrib/slurm/build/build-lib.sh sm89
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export KANGD3_LIB="$PWD/python/kangd3/libkangd3.so"

base_so="$PWD/perf-runs/libkangd3_baseline.so"
if [ "${SAVE_BASELINE:-0}" = "1" ] || [ ! -f "$base_so" ]; then
  cp -f "$KANGD3_LIB" "$base_so"
  echo "Saved baseline library: $base_so ($(git rev-parse --short HEAD))"
fi

echo "=== test/test_atm_gpu.py ==="
python3 test/test_atm_gpu.py | tee "$out/test_atm_gpu.txt"

echo "=== python/tests/test_kangd3.py gpu ==="
python3 python/tests/test_kangd3.py gpu | tee "$out/test_kangd3_gpu.txt"

echo "=== compare_d3.py ==="
cmp_sizes="${CMP_SIZES:-n1,n2,n3,n4,w1,h1}"
cmp_sizes="${cmp_sizes//:/,}"
python3 contrib/compare/compare_d3.py \
  --impl kangd3,kangd3_fp64 \
  --sizes "$cmp_sizes" \
  --cutoff 50.2021628 --cn-cutoff 21.1670904 \
  --repeat "${CMP_REPEAT:-5}" --timeout 600 \
  --out "$out/compare_d3.txt"

if [ "${RUN_CPU:-1}" = "1" ]; then
  echo "=== CPU tests (run_tests.py + test_atm.py) ==="
  (cd test && python3 run_tests.py | tee "$out/run_tests.txt" && python3 test_atm.py | tee "$out/test_atm_cpu.txt")
fi

echo "=== fp64 energy & force check vs baseline ($base_so) ==="
python3 - "$base_so" "$KANGD3_LIB" "$PWD/contrib/compare/compare_d3.py" <<'PY' | tee "$out/fp64_vs_base.txt"
import importlib.util, json, subprocess, sys

base_so, new_so, cmp_py = sys.argv[1], sys.argv[2], sys.argv[3]
worker_code = r"""
import importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("cmp_d3", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
os.environ["KANGD3_LIB"] = sys.argv[2]
import kangd3
z, pos, cell = m.structure(sys.argv[3])
d3 = kangd3.D3("bj", "pbe", cutoff=50.2021628, cn_cutoff=21.1670904, precision="fp64", atm=True, rcut3=21.1670904)
r = d3.compute(z, pos, cell, [True, True, True])
print(json.dumps({"E": float(r["energy"]), "F": r["forces"].tolist()}))
"""
import numpy as np
ok = True
for tag in ["n1", "n2", "n3", "w1", "h1"]:
    rb = json.loads(subprocess.check_output([sys.executable, "-c", worker_code, cmp_py, base_so, tag], text=True))
    rn = json.loads(subprocess.check_output([sys.executable, "-c", worker_code, cmp_py, new_so, tag], text=True))
    rel_de = abs(rn["E"] - rb["E"]) / abs(rb["E"])
    df_max = float(np.abs(np.array(rn["F"]) - np.array(rb["F"])).max())
    good = rel_de <= 1e-12
    ok &= good
    print(f"  {tag:4s} fp64 E_base={rb['E']:.12f} E_new={rn['E']:.12f} rel_dE={rel_de:.3e} max_dF={df_max:.3e} {'ok' if good else 'FAIL'}")
if not ok:
    sys.exit(1)
PY

if [ "${RUN_NCU:-1}" = "1" ] && command -v ncu >/dev/null 2>&1; then
  echo "=== ncu profile on n2 fp32 ATM ==="
  ncu --target-processes all \
    --kernel-name-base demangled \
    --kernel-name "regex:kangd3_kernel_atm" \
    --launch-skip 1 --launch-count 1 \
    --set full \
    python3 -c '
import importlib.util, kangd3
spec = importlib.util.spec_from_file_location("cmp_d3", "contrib/compare/compare_d3.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
z, pos, cell = m.structure("n2")
d3 = kangd3.D3("bj", "pbe", cutoff=50.2021628, cn_cutoff=21.1670904, precision="fp32", atm=True, rcut3=21.1670904, threads_per_atom=32)
d3.compute(z, pos, cell, [True, True, True])
d3.compute(z, pos, cell, [True, True, True])
' > "$out/ncu_n2.txt" 2>&1 || echo "ncu exited nonzero (captured in ncu_n2.txt)"
else
  echo "ncu skipped (RUN_NCU=${RUN_NCU:-1})"
fi

echo "DONE $out"
