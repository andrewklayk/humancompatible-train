#!/bin/bash
#SBATCH --job-name=e1_fairness
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=1G
#SBATCH --output=slurm-%x-%j.out

# Run one Hydra sweep inside this allocation (jobs run one after another).
#   Run from paper/e1_fairness/:   sbatch sweep.sh                     # +sweep=alm (36 runs, ~20 min)
#   Extra Hydra overrides go last: sbatch sweep.sh data.states=[VA] epochs=40
#   No sweep file, grid on the CLI: SWEEP= sbatch sweep.sh method=nupi method.dual.ki=0.001,0.01 torch_seed=0,1,2
#   Ghost:                          SCRIPT=train_ghost.py SWEEP= sbatch --partition=cpulong sweep.sh method=ghost torch_seed=0,1,2
#   One SLURM job per run instead (from a LOGIN node, not under sbatch):
#                                   LAUNCHER=slurm bash sweep.sh
# Memory: loading FL peaks at ~2.2 GB, so keep cpus * mem-per-cpu >= 3G.
set -euo pipefail

: "${SCRIPT:=train.py}"
SWEEP=${SWEEP-alm}         # set SWEEP= (empty) to pass the grid on the command line instead
: "${LAUNCHER:=}"          # empty = run here; slurm = conf/hydra/launcher/slurm.yaml
: "${VENV:=../../benchmark/new_bench/env_empty}"

# Cluster modules + venv, as in benchmark/new_bench/scripts/_env.sh (skipped off-cluster).
if command -v ml >/dev/null 2>&1; then
  ml PyTorch/2.11.0-foss-2025b-CUDA-12.9.1
  ml Hydra/1.3.2-GCCcore-14.3.0
  source "${VENV}/bin/activate"
  pip install -q ../../ folktables scikit-learn qpsolvers hydra-submitit-launcher
fi
# Under sbatch these leak into submitit child jobs and clash with the launcher's mem_per_cpu.
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU

SWEEP_ARG=${SWEEP:+"+sweep=${SWEEP}"}
LAUNCHER_ARG=${LAUNCHER:+"hydra/launcher=${LAUNCHER}"}
set -f                     # keep [..] list overrides away from shell globbing
python3 -u "${SCRIPT}" -m ${LAUNCHER_ARG} ${SWEEP_ARG} "$@"
