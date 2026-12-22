# E1 (fairness): hyperparameter grids

The grids are defined in `conf/sweep/<method>.yaml`, and the fixed values in `conf/config.yaml`, `conf/data/income.yaml` and `conf/method/<method>.yaml`.
Every configuration is run with 3 seeds, `torch_seed` ∈ {0, 1, 2}. The seed controls model initialization and batch order.

## Setup

Requires Python ≥ 3.11. From the repository root:

```bash
pip install .                    # humancompatible-train, with torch, numpy, scipy and qpsolvers[osqp]
pip install hydra-core omegaconf pandas scikit-learn folktables
pip install matplotlib jupyter   # only for the plotting notebook plot_results.ipynb
```

The scripts read the ACS data from disk and do not download it. To download it once, run from `paper/e1_fairness/`:

```bash
python -c "
from folktables import ACSDataSource
src = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person', root_dir='data')
src.get_data(states=['FL'], download=True)
src.get_definitions(download=True)
"
```

This writes the data to `data/2018/1-Year/`.

The commands below were tested with Python 3.15.2, torch 2.15.0, numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, scikit-learn 1.9.1, folktables 0.0.12, hydra-core 1.3.8, omegaconf 2.3.1, qpsolvers 4.13.0 and osqp 1.1.3.

## Shared settings

| Setting | Value |
|---|---|
| Dataset | ACS Income (2018, 1-Year), Florida |
| Sensitive attribute | `MAR` (one constraint per group) |
| Sampling | proportional |
| `batch_size` | 100 |
| `epochs` | 20 |
| `bound` (constraint: c − bound ≤ 0) | 0.1 |
| `split_seed` (train/val/test split) | 0 |

## Per-method grids

| Method | Swept | Fixed | # configs |
|---|---|---|---|
| Adam (unconstrained) | `primal_lr` ∈ {1e-3, 5e-3} | — | 2 |
| ALM | `dual.lr` ∈ {0.005, 0.01, 0.05}<br>`dual.penalty` ∈ {0, 1} | `primal_lr` = 1e-3 | 6 |
| iALM | `primal_lr` ∈ {1e-3, 5e-3}<br>`dual.sigma` ∈ {1.0001, 1.0002} | `dual.penalty` = 1.0 | 4 |
| nuPI | `primal_lr` ∈ {1e-3, 5e-3}<br>`dual.ki` ∈ {0.005, 0.01, 0.05}<br>`dual.nu` ∈ {0, 0.9, 0.99} | `dual.kp` = 1.0 | 18 |
| SPBM | `primal_lr` ∈ {1e-3, 5e-3}<br>`dual.gamma` ∈ {0.9, 0.99}<br>`dual.kappa` ∈ {0.5, 0.9} | — | 8 |
| GHOST | `gamma_power` ∈ {0.5, 0.9}<br>`tau` ∈ {1, 10}<br>`lambda_` ∈ {0.5, 0.9} | `gamma0` = 0.9<br>`rho` = 0.8<br>`solve_dual` = True<br>`solve_relaxed` = True | 8 |

Each GHOST step uses the loss and constraints of one loader batch (`batch_size` = 100).

## Reproducing a sweep

Run from `paper/e1_fairness/`:

```bash
python train.py -m +sweep=<method>          # adam, alm, ialm, nupi, spbm
python train_ghost.py -m +sweep=ghost_rd    # GHOST
```

## Selected configurations

For each method, we select the configuration and epoch with the lowest mean validation loss, among those whose mean validation constraint value is at most `bound` + 0.01. Adam is unconstrained, so it is selected on validation loss alone. The "Epoch" column gives the selected epoch.

| Method | Hyperparameters | Epoch |
|---|---|---|
| Adam | `primal_lr` = 1e-3 | 3 |
| ALM | `primal_lr` = 1e-3, `dual.lr` = 0.05, `dual.penalty` = 0 | 1 |
| iALM | `primal_lr` = 1e-3, `dual.penalty` = 1.0, `dual.sigma` = 1.0001 | 3 |
| nuPI | `primal_lr` = 1e-3, `dual.ki` = 0.05, `dual.kp` = 1.0, `dual.nu` = 0.99 | 2 |
| SPBM | `primal_lr` = 1e-3, `dual.gamma` = 0.9, `dual.kappa` = 0.9 | 2 |
| GHOST | `gamma0` = 0.9, `gamma_power` = 0.5, `tau` = 10, `lambda_` = 0.5 | 16 |

To run the selected configurations (3 seeds each, from `paper/e1_fairness/`):

```bash
python train.py -m method=adam method.primal_lr=1e-3 torch_seed=0,1,2
python train.py -m method=alm method.primal_lr=1e-3 method.dual.lr=0.05 method.dual.penalty=0.0 torch_seed=0,1,2
python train.py -m method=ialm method.primal_lr=1e-3 method.dual.penalty=1.0 method.dual.sigma=1.0001 torch_seed=0,1,2
python train.py -m method=nupi method.primal_lr=1e-3 method.dual.ki=0.05 method.dual.kp=1.0 method.dual.nu=0.99 torch_seed=0,1,2
python train.py -m method=spbm method.primal_lr=1e-3 method.dual.gamma=0.9 method.dual.kappa=0.9 torch_seed=0,1,2
python train_ghost.py -m method=ghost_rd method.gamma0=0.9 method.gamma_power=0.5 method.tau=10 method.lambda_=0.5 torch_seed=0,1,2
```
