# E4 (sparse LLM): hyperparameter grids

We fine-tune Llama-3.2-1B on Python code with L0 gates on the `down_proj` (MLP) and `o_proj` (attention) layers. The constraint requires the expected density of the gated layers to be at most 0.7, which means at least 30% sparsity.

The defaults are set in `default_params()` in `train_sparse_llm.py`. Each line of `grid.txt` is one configuration: it overrides those defaults with `--set key=value`.
Every configuration is run with 3 seeds, `--seed` ∈ {0, 1, 2}.

## Setup

Requires a GPU with H200-class memory (micro-batch 16 × 1024 tokens) and Python ≥ 3.11. From the repository root:

```bash
pip install .                    # humancompatible-train, with torch, numpy, scipy and qpsolvers[osqp]
pip install transformers "datasets<4.5" "accelerate>=0.26.0" pandas matplotlib
```

The paper's runs used the cluster modules loaded in `train_sparse_llm.sh`: Python 3.13.5, PyTorch 2.11.0 (CUDA 12.9.1), Transformers 4.57.1 and tokenizers 0.22.1.

`meta-llama/Llama-3.2-1B` is a gated model on Hugging Face. Request access to it, then log in with `huggingface-cli login`.

On the first run, the script downloads the CodeParrot dataset (`huggingface-course/codeparrot-ds-train` / `-valid`), tokenizes it and saves it to `data/codeparrot_tokenized_lamma32_1B_1024/`. Later runs load it from there. Run a single configuration before launching the full grid, so that parallel jobs do not all tokenize at once.

## Shared settings

| Setting | Value |
|---|---|
| Model | `meta-llama/Llama-3.2-1B` |
| Data | CodeParrot (`huggingface-course/codeparrot-ds-*`), context length 1024 |
| `batch_size` (micro-batch) | 16 |
| `gradient_accumulation_steps` | 8 |
| `max_steps` (micro-batches) | 40050 (≈ 0.66B tokens, 1 epoch cap) |
| `eval_steps` (optimizer updates) | 800 |
| Primal optimizer | AdamW, weights: `primal_lr` = 5e-5, weight decay 0.01; gates: `primal_lr_gates`, weight decay 0 |
| Learning-rate schedule | linear warmup over the first 1000 optimizer updates, then linear decay that would reach 0 at the end of one full epoch (training stops at `max_steps`, before that); applies to the weights and the gates |
| Gradient clipping | gradient norm ≤ 1.0: all parameters for the unconstrained run; network weights only, not the gates, for the constrained methods |
| Precision | bf16 autocast for the forward pass and loss |
| Sparsified layers | `mlp.down_proj`, `self_attn.o_proj` |
| L0 gates | structured: one gate per input feature of each sparsified layer; `init_mean` = 4.5 (initial gate log α ≈ 4.5), log α clamped to [log 0.01, log 100] after every update |
| `target_density` (constraint: expected density − 0.7 ≤ 0) | 0.7 |
| `per_layer` | True: one constraint per sparsified layer |

## Per-method grids

### Unconstrained (AdamW, no gates)

`--method unconstrained`, `primal_lr` = 5e-5. 1 configuration.

### SPBM

Fixed: `moreau.mu` = 0.0, `spbm.penalty_update` = alm, `spbm.penalty_range` = [0.1, 200], `primal_lr_gates` = 1.0, `primal_lr` = 5e-5, and the remaining defaults `spbm.kappa` = 0.5, `spbm.pbf` = quadratic_logarithmic, `spbm.init_duals` = 0.1, `spbm.init_penalties` = 1.0, `spbm.dual_range` = (1e-4, 100).

| `spbm.gamma` | `spbm.rho` |
|---|---|
| 0.95 | 2.0 |
| 0.99 | 2.0 |
| 0.99 | 1.0 |
| 0.9 | 2.0 |
| 0.8 | 2.0 |
| 0.7 | 2.0 |
| 0.6 | 2.0 |

### ALM

Fixed: `alm.penalty` = 1.0, `alm.init_duals` = 0.001, `alm.dual_range` = (−100, 100), `primal_lr` = 5e-5.
Swept: `alm.lr` ∈ {0.1, 0.01} × `primal_lr_gates` ∈ {1.0, 3.0}. 4 configurations.

### nuPI

Fixed: `nupi.nu` = 0.0, `nupi.kp` = 1.0, `nupi.init_duals` = 0.001, `nupi.dual_range` = (−100, 100), `primal_lr_gates` = 1.0, `primal_lr` = 5e-5.
Swept: `nupi.ki` ∈ {0.01, 0.1, 0.2}. 3 configurations.

### iALM

Fixed: `iALM.penalty` = 1.0, `iALM.init_duals` = 0.001, `iALM.dual_range` = (−100, 100), `primal_lr_gates` = 1.0, `primal_lr` = 5e-5.

| `iALM.gamma` | `iALM.sigma` |
|---|---|
| 1.0 | 1.0001 |
| 1.0 | 1.00005 |
| 0.03 | 1.0 |
| 0.01 | 1.0 |
| 0.003 | 1.0 |

## Running the experiment

Run from `paper/e4/`. One configuration:

```bash
python train_sparse_llm.py --method alm --set alm.lr=0.1 --set primal_lr_gates=1.0 --set primal_lr=0.00005 --seed 0
```

The grid on SLURM: `grid.txt` contains all 20 configurations. Submit from a login node with `bash`, not `sbatch`. The script submits itself as a job array, with one task per grid line and seed:

```bash
SEEDS="0 1 2" bash train_sparse_llm.sh                  # grid.txt
GRID=my_grid.txt SEEDS="0 1 2" bash train_sparse_llm.sh # another grid file
```

`train_sparse_llm.sh` loads the cluster modules and activates a virtual environment `env_empty/`. Adjust both for your cluster.

Each run writes `results/runs/<model>_<method>_seed<s>_<config hash>/` with `params.json` (all settings) and `metrics.csv`.

## Selection and plot

```bash
python plot.py                 # x axis = tokens; also --x update or --x time
```

For each method, `plot.py` picks the configuration with the lowest final train loss (mean over seeds), among those whose mean final maximum constraint violation is at most `--tol` (default 0.01). If no configuration of a method is feasible, it shows the least-violating one.
