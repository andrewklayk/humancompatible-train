#!/bin/bash
# One-time: create the venv that sweep.sh activates. Run on a cluster login node from paper/e1_fairness/:
#   bash setup_env.sh
# Torch and Hydra come from the cluster modules (same ones sweep.sh loads); the venv sees them
# via --system-site-packages and only adds what the modules lack.
set -euo pipefail

: "${VENV:=.venv}"

ml PyTorch/2.11.0-foss-2025b-CUDA-12.9.1
ml Hydra/1.3.2-GCCcore-14.3.0

python3 -m venv --system-site-packages "${VENV}"
source "${VENV}/bin/activate"
pip install -U pip
pip install ../../ folktables scikit-learn qpsolvers pandas hydra-submitit-launcher

python3 -c "import torch, hydra, humancompatible.train; print('ok, cuda:', torch.cuda.is_available())"
