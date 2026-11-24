#!/bin/bash
#SBATCH --job-name=d3_lmpdamp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
# Smoke test: pair d3/kang with original / bj / zerom / bjm inside LAMMPS (fp32 only, RTX 4090) against
# simple-dftd3 on examples/al_slab_hydrocarbon.data (PBE, cutoffs 50.2 / 20.0 A).
cd "${SLURM_SUBMIT_DIR:?}"
here=$(pwd -P); repo=$(cd "$here/../../.." && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
source "$here/env_d3only.sh"
data="$repo/examples/al_slab_hydrocarbon.data"
out="$repo/results/lmp_damping_${SLURM_JOB_ID}.txt"; mkdir -p "$repo/results"
tmp=$(mktemp -d); cd "$tmp"
{
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  lmp=$LMP_BIN"
for d in original bj zerom bjm; do for p in fp32; do
cat > in.lmp <<EOT
units metal
boundary p p p
atom_style molecular
atom_modify map yes
read_data $data
pair_style d3/kang $d pbe cutoff 50.2 cn_cutoff 20.0 precision $p
pair_coeff * * Al C H
neighbor 2.0 bin
thermo_style custom step pe
thermo_modify format float %.10f
run 0
EOT
e=$("$LMP_BIN" -in in.lmp -log none -screen none -echo none 2>&1 >/dev/null | head -3; "$LMP_BIN" -in in.lmp -log none 2>&1 | awk '/^ +0 /{print $2}')
echo "LAMMPS $d $p pe(eV) = $e"
done; done
kangd3_load_env "${KANGD3_CONDA_COMPARE:-d3cmp}"
python3 - "$data" <<'EOT'
import sys, numpy as np
from dftd3.interface import *
L = open(sys.argv[1]).read().split('\n'); i = L.index('Atoms # molecular') + 2
A = np.array([l.split() for l in L[i:i+1002]], float)
Z = np.array([13, 6, 1])[A[:, 2].astype(int) - 1]; pos = A[:, 3:6]
cell = np.diag([24.3, 24.3, 60.0]); B = 0.52917721090449243; H = 27.211386245988
for name, P in [('original', ZeroDampingParam), ('bj', RationalDampingParam), ('zerom', ModifiedZeroDampingParam), ('bjm', ModifiedRationalDampingParam)]:
    m = DispersionModel(Z, pos / B, lattice=cell / B, periodic=np.array([True] * 3))
    m.set_realspace_cutoff(50.2 / B, 0.0, 20.0 / B)
    print(f'simple-dftd3 {name} pe(eV) = {m.get_dispersion(P(method="pbe"), grad=False)["energy"] * H:.10f}')
EOT
} 2>&1 | tee "$out"
