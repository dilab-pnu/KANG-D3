#!/bin/bash
# ATM term inside the Symmetrix-XL (MACE) + d3/kang LAMMPS build.
#
#   LMP_BIN=<lmp of the ATM build> sbatch ... run_atm_sym.sh [DATA]
#
# 1. single point, D3 alone: E and forces with "three_body yes" minus "three_body no"      (ATM only)
# 2. single point, MACE + D3: the same difference                           (must equal 1.: the MLIP part cancels)
# 3. NVE MD, MACE + D3 with and without ATM (rcut3 10 A): energy conservation and speed.
# Cutoffs of 1. and 2.: pair 50.2021628, cn 21.1670904, rcut3 default (= dftd3 parity); fp64.
# Environment (optional): DT, NSTEPS, ELEMS, DAMP, RCUT3_MD.
set -o pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
data=$(realpath "${1:-$repo/examples/al_slab_hydrocarbon.data}")
elems=${ELEMS:-Al C H}
damp=${DAMP:-damp_bj}
dt=${DT:-0.001}
nsteps=${NSTEPS:-200}
rc3md=${RCUT3_MD:-10.0}
export KANGD3_SITE=${KANGD3_SITE:-$HOME/lammps/site.sh}
source "$here/env_sym.sh"
run_dir=$(mktemp -d "${SLURM_SUBMIT_DIR:-$PWD}/run.atmsym.$ARCH.${SLURM_JOB_ID:-manual}.XXXXXX")
cd "$run_dir"
echo "lammps=$(readlink -f "$LMP_BIN") data=$data model=$MODEL arch=$ARCH job=${SLURM_JOB_ID:-manual}"
echo "KANG-D3 commit=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null) $(git -C "$repo" status --short src 2>/dev/null | head -3 | tr '\n' ' ')"
"$LMP_BIN" -help > lammps-help.txt 2>&1 || true
grep -qw "d3/kang" lammps-help.txt || { echo "no d3/kang in $LMP_BIN"; exit 1; }
read -r -a lmp_args <<< "$LMP_ARGS"
KC="cutoff 50.2021628 cn_cutoff 21.1670904"

run_one() {   # test pairfile tag d3args
  if mpirun -np 1 "$LMP_BIN" "${lmp_args[@]}" -in "$here/$1.lmp" \
       -var here "$here" -var data "$data" -var model "$MODEL" -var elems "$elems" \
       -var pairfile "$2" -var tag "$3" -var d3name d3/kang -var d3args "$4" \
       -var dt "$dt" -var nsteps "$nsteps" "${EXTRA_VARS[@]}" -log "log_$3.lammps" > "screen_$3.txt" 2>&1; then
    echo "done   $3"
  else
    echo "FAILED $3 (screen_$3.txt)"; tail -5 "screen_$3.txt"
  fi
}
for p in d3only sym; do
  run_one sp $p ${p}_off "d3/kang $damp pbe $KC precision fp64"
  run_one sp $p ${p}_on  "d3/kang $damp pbe $KC three_body yes precision fp64"
done
run_one md sym md_off "d3/kang $damp pbe cutoff 50.2021628 cn_cutoff 20.0 timing yes"
run_one md sym md_on  "d3/kang $damp pbe cutoff 50.2021628 cn_cutoff 20.0 three_body yes rcut3 $rc3md timing yes"

python3 - <<'PY'
import re, numpy as np
def thermo(path):
    L = open(path).read().splitlines()
    k = max(i for i, l in enumerate(L) if l.strip().startswith('Step'))
    hdr = L[k].split(); rows = []
    for l in L[k + 1:]:
        t = l.split()
        if len(t) != len(hdr): break
        try: rows.append([float(x) for x in t])
        except ValueError: break
    return hdr, np.array(rows)
def forces(tag):
    L = open(f'forces_{tag}.dat').read().splitlines()
    return np.array([l.split()[2:5] for l in L[9:]], dtype=float)
def sp(tag):
    h, r = thermo(f'screen_{tag}.txt'); return r[-1][h.index('PotEng')], forces(tag), r[-1][h.index('Press')]
res = {}
for p in ('d3only', 'sym'):
    try:
        e1, f1, p1 = sp(f'{p}_on'); e0, f0, p0 = sp(f'{p}_off')
        res[p] = (e1 - e0, f1 - f0, p1 - p0)
        print(f'{p:7s} E_atm {e1-e0: .10e} eV   max|dF| {np.abs(f1-f0).max():.4e} eV/A   dPress {p1-p0: .6e} bar')
    except Exception as ex:
        print(p, 'failed:', ex)
if len(res) == 2:
    de = abs(res['sym'][0] - res['d3only'][0]) / abs(res['d3only'][0])
    df = np.abs(res['sym'][1] - res['d3only'][1]).max() / np.abs(res['d3only'][1]).max()
    print(f'MACE+D3 vs D3 alone (ATM part): dE/E {de:.2e}  dF/Fmax {df:.2e}')
for tag in ('md_off', 'md_on'):
    try:
        h, r = thermo(f'screen_{tag}.txt'); e = r[:, h.index('TotEng')]
        wall = re.findall(r'Loop time of ([0-9.]+)', open(f'screen_{tag}.txt').read())
        print(f'{tag:7s} steps {len(r)} Etot drift {e[-1]-e[0]: .3e} eV  std {e.std():.3e} eV  loop {wall[-1] if wall else "?"} s')
    except Exception as ex:
        print(tag, 'failed:', ex)
PY
