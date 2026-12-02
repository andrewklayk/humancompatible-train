"""prepare_results_plotting.py — plotting data backend over aggregate.py's output.

Reads the per-cell aggregates `aggregate.py` writes under `selection/aggregated/`
(one `<cell>.json` metadata + `<cell>.parquet` long curves per cell, `.csv` for
older aggregated dirs); never re-scans the raw multirun tree, so run `aggregate.py`
first. Best-config selection is a separate step (`select_best.py`, used only by
plot_fair).

Public API (consumed by the plot_* scripts):
    ExperimentSpec                                    -- name, task, data, bound, agg_root
    aggregate_experiment(spec, methods, split, tail)  -> {method: per-config DataFrame}
        columns: config, loss_mean, loss_std, violation_constr_mean,
                 violation_constr_std, n_seeds_found, feasible_mean_viol
    config_trajectory(spec, method, cfg, split)
        -> (loss_mean[L], loss_std[L], cons_mean[m,L]|None, cons_std[m,L]|None) | None
    metric_trajectory(spec, method, cfg, split, metric)
        -> (mean[L], std[L]|None, std_init[L]|None, epochs[L]) | None
    dual_trajectory(spec, method, cfg, split)
        -> (lambda_mean[m,L], lambda_std[m,L], epochs[L]) | None
    config_params(spec, method, cfg) -> {dotted_hparam: value}   (e.g. 'moreau.mu': 0.0)
    list_configs(spec, method, where=None) -> [config_index, ...]
        where: {dotted_hparam: value|predicate} keeps only matching configs
    best_config_in(spec, method, where, split="opt") -> (source_method, config_index | None)
        feasible argmin-loss config among configs matching `where` (see list_configs);
        source_method == method unless pool_subtypes pooled in a subtype's config
"""
import glob
import json
import os
import re
import sys
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

# `collapse` (curve -> representative scalar) lives in select_best.py, the selector;
# import it so selection and plots use identical windowing semantics. `read_curves`
# (parquet, falling back to CSV for older aggregated dirs) lives in aggregate.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from select_best import collapse as _collapse  # noqa: E402
from aggregate import read_curves as _read_curves  # noqa: E402

DEFAULT_METHODS = ["adam", "pbm", "alm_proj", "alm_max", "ssg"]

# subtype method -> base method it also gets pooled into when pool_subtypes is set on
# best_config_in. Mirrors select_best.py's / plot_profiles_morewild.py's SUBTYPE_TO_BASE
# -- keep in sync by hand.
SUBTYPE_TO_BASE = {
    # "pbm_gamma0": "pbm",
    # "pbm_kappa0": "pbm",
    # "pbm_mu0": "pbm",
    "alm_proj_fix": "alm_proj"
}


def _pooled_members(base, only=None):
    """[base] + its subtypes from SUBTYPE_TO_BASE. `only`, if given, keeps just
    the subtypes named in it; base itself is always included."""
    subtypes = [s for s, b in SUBTYPE_TO_BASE.items() if b == base]
    if only is not None:
        subtypes = [s for s in subtypes if s in only]
    return [base] + subtypes


@dataclass
class ExperimentSpec:
    name: str                                # label for plots / logs
    task: str                                # aggregated 'task', e.g. "folktables_positive_rate_pair"
    data: str                                # aggregated 'data', e.g. "income"
    bound: float                             # feasibility threshold
    agg_root: str = "selection/aggregated"   # dir of aggregate.py's <cell>.csv + <cell>.json


@lru_cache(maxsize=None)
def _load(agg_root, task, data):
    """(task, data) -> {method: {config_index: curves DataFrame}}. Reads every
    <cell>.json matching (task, data) and its sibling curves (parquet, or CSV for
    older aggregated dirs -- see aggregate.read_curves), split by config."""
    out = {}
    for json_path in sorted(glob.glob(os.path.join(agg_root, "*.json"))):
        with open(json_path) as f:
            meta = json.load(f)
        if meta.get("task") != task or meta.get("data") != data:
            continue
        curves = _read_curves(json_path[:-5])
        out[meta["algorithm"]] = {int(i): g for i, g in curves.groupby("config")}
    return out


def _flatten(d, prefix=""):
    """Flatten a nested hyperparameters dict to {dotted_key: value}; non-dict leaves
    (incl. lists like penalty_range) are kept as-is. E.g. {'primal': {'lr': 0.01}} ->
    {'primal.lr': 0.01}."""
    flat = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(_flatten(v, prefix=key + "."))
        else:
            flat[key] = v
    return flat


@lru_cache(maxsize=None)
def _load_hparams(agg_root, task, data):
    """(task, data) -> {method: {config_index: flat_hparams}}. Reads each matching
    <cell>.json's `configs` list and flattens hyperparameters to dotted keys."""
    out = {}
    for json_path in sorted(glob.glob(os.path.join(agg_root, "*.json"))):
        with open(json_path) as f:
            meta = json.load(f)
        if meta.get("task") != task or meta.get("data") != data:
            continue
        out[meta["algorithm"]] = {int(c["config_index"]): _flatten(c.get("hyperparameters", {}))
                                  for c in meta.get("configs", [])}
    return out


def _curve(spec, method, config_index, split):
    """Per-epoch DataFrame for one (method, config, split), epoch-sorted, or None."""
    df = _load(spec.agg_root, spec.task, spec.data).get(method, {}).get(int(config_index))
    if df is None:
        return None
    df = df[df["split"] == split]
    if df.empty:
        return None
    return df.drop(columns=["config", "split"]).sort_values("epoch").reset_index(drop=True)


def config_params(spec, method, config_index):
    """Flattened dotted-key hyperparameters for one config (e.g. {'primal.lr': 0.01,
    'moreau.mu': 0.0, 'dual.penalty_mult': 0.5}), or {} if unavailable. Handy for
    labeling filtered curves."""
    return _load_hparams(spec.agg_root, spec.task, spec.data).get(method, {}).get(int(config_index), {})


def list_configs(spec, method, where=None):
    """Sorted config indices for one method (empty if none). If ``where`` is given, keep
    only configs whose (flattened, dotted) hyperparameters match EVERY entry: map a
    dotted key to a value for equality (e.g. ``{'moreau.mu': 0.0}``) or to a callable
    predicate for ranges (e.g. ``{'primal.lr': lambda v: v < 0.02}``). Keys may be given
    with or without an 'algorithm.' prefix; a key absent from a config excludes it."""
    idx = sorted(_load(spec.agg_root, spec.task, spec.data).get(method, {}))
    if not where:
        return idx
    hp = _load_hparams(spec.agg_root, spec.task, spec.data).get(method, {})

    def match(ci):
        params = hp.get(ci, {})
        for key, cond in where.items():
            k = key[len("algorithm."):] if key.startswith("algorithm.") else key
            if k not in params:
                return False
            val = params[k]
            if not (cond(val) if callable(cond) else val == cond):
                return False
        return True

    return [ci for ci in idx if match(ci)]


def aggregate_method(spec, method, split="val", tail=10, last_epoch=True):
    """Per-config scalar table for one method: each config's curve collapsed to a
    representative (loss, violation). None if the method has no such configs."""
    records = []
    for config_index in list_configs(spec, method):
        curve = _curve(spec, method, config_index, split)
        if curve is None or "loss_mean" not in curve.columns:
            continue
        c = _collapse(curve, tail, last_epoch)
        records.append({"config": config_index,
                        "loss_mean": c["loss_mean"], "loss_std": c["loss_std"],
                        "violation_constr_mean": c["viol_mean"],
                        "violation_constr_std": c["viol_std"],
                        "n_seeds_found": int(curve["n_seeds"].max())})
    if not records:
        return None
    table = pd.DataFrame(records)
    table["feasible_mean_viol"] = table["violation_constr_mean"] <= spec.bound
    return table


def best_config_in(spec, method, where, split="opt", tail=5, last_epoch=True, pool_subtypes=False, tol_mult=1.1,
                   negate=False):
    """Feasible argmin-loss config among ``method``'s configs matching ``where``
    (see ``list_configs``), else least-infeasible (min violation); (method, None)
    if no config matches or there's no aggregated data. Mirrors select_best.py's
    winner rule (feasible-argmin-loss, least-infeasible fallback), scoped to a
    subset -- the building block for splitting one method's plotted curve by a
    hyperparameter.

    pool_subtypes: False (default) searches only ``method``'s own cell; True pools
    every subtype SUBTYPE_TO_BASE maps to it; a collection of subtype names pools
    only those. Each source cell is queried independently and tagged with its own
    name before concatenating -- config indices are only unique WITHIN their own
    source cell, so they're never merged/looked-up across cells by bare index
    (the same collision select_best.py's pooling guards against). Always returns
    (source_method, config_index_or_None); source_method == method when unpooled.

    negate: search the configs NOT matching ``where`` (complement within each source cell).
    """
    only = None if pool_subtypes is True else (pool_subtypes or None)
    sources = _pooled_members(method, only=only) if pool_subtypes else [method]

    frames = []
    for src in sources:
        configs = list_configs(spec, src, where=where)
        if negate:
            configs = sorted(set(list_configs(spec, src)) - set(configs))
        if not configs:
            continue
        table = aggregate_method(spec, src, split=split, tail=tail, last_epoch=last_epoch)
        if table is None:
            continue
        sub = table[table["config"].isin(configs)]
        if not sub.empty:
            frames.append(sub.assign(source=src))

    if not frames:
        return method, None
    pool = pd.concat(frames, ignore_index=True)
    feasible = pool[pool["violation_constr_mean"] <= spec.bound * tol_mult]
    cand, col = (feasible, "loss_mean") if not feasible.empty else (pool, "violation_constr_mean")
    row = cand.loc[cand[col].idxmin()]
    return row["source"], int(row["config"])


def aggregate_experiment(spec, methods=DEFAULT_METHODS, split="val", tail=10, last_epoch=True):
    """{method: per-config DataFrame}; methods with no aggregated configs are skipped."""
    per_method = {}
    for method in methods:
        table = aggregate_method(spec, method, split=split, tail=tail, last_epoch=last_epoch)
        if table is None:
            print(f"  [{spec.name}] {method}: no aggregated configs, skipping")
            continue
        n_feasible = int(table["feasible_mean_viol"].sum())
        print(f"  [{spec.name}] {method}: {len(table)} configs, {n_feasible} feasible "
              f"(mean viol <= {spec.bound}), seeds/config ~{int(table['n_seeds_found'].median())}")
        per_method[method] = table
    return per_method


def _load_config_trajectory(spec, method, config_idx, companion="test"):
    """Seed-averaged trajectories for one config, from the aggregated curves.

    Plots train + a ``companion`` split ('val' or 'test'). Returns
    (loss_m, loss_s, cons_tr_m, cons_tr_s, comp_m, comp_s, cons_co_m, cons_co_s);
    the comp_* / cons_co_* are None when the companion split is not stored (e.g.
    image tasks have no per-epoch val curve in some setups). Train and companion
    arrays are truncated to a common length."""
    tr = config_trajectory(spec, method, config_idx, "train")
    if tr is None:
        return None
    loss_m, loss_s, cons_tr_m, cons_tr_s = tr

    co = config_trajectory(spec, method, config_idx, companion)
    if co is not None:
        comp_m, comp_s, cons_co_m, cons_co_s = co
        L = min(len(loss_m), len(comp_m))
        loss_m, loss_s = loss_m[:L], loss_s[:L]
        comp_m, comp_s = comp_m[:L], comp_s[:L]
        if cons_tr_m is not None:
            cons_tr_m, cons_tr_s = cons_tr_m[:, :L], cons_tr_s[:, :L]
        if cons_co_m is not None:
            cons_co_m, cons_co_s = cons_co_m[:, :L], cons_co_s[:, :L]
    else:
        comp_m = comp_s = cons_co_m = cons_co_s = None
    return loss_m, loss_s, cons_tr_m, cons_tr_s, comp_m, comp_s, cons_co_m, cons_co_s


def config_trajectory(spec, method, config_index, split):
    """Seed-averaged per-epoch (loss_mean, loss_std, cons_mean[m,L], cons_std[m,L]) for
    one config/split, or None. cons_* are None when the split has no constraint columns."""
    curve = _curve(spec, method, config_index, split)
    if curve is None or "loss_mean" not in curve.columns:
        return None
    c_cols = sorted((c[:-5] for c in curve.columns if re.fullmatch(r"c_\d+_mean", c)),
                    key=lambda s: int(s.split("_")[1]))

    def stack(suffix):
        rows = [curve[f"{c}_{suffix}"].to_numpy() for c in c_cols]
        return np.vstack(rows) if rows else None

    return curve["loss_mean"].to_numpy(), curve["loss_std"].to_numpy(), stack("mean"), stack("std")


def acc_trajectory(spec, method, config_index, split):
    """Seed-averaged per-epoch per-class accuracy for one config/split:
    (acc_mean[K, L], acc_std[K, L], epochs[L]) or None if the split has no acc_j
    columns (only the image tasks, aggregated with expand_acc, have them). K = number
    of classes, rows ordered acc_0..acc_{K-1}."""
    curve = _curve(spec, method, config_index, split)
    if curve is None:
        return None
    acc_cols = sorted((c.removesuffix("_mean") for c in curve.columns
                       if re.fullmatch(r"acc_\d+_mean", c)),
                      key=lambda s: int(s.split("_")[1]))
    if not acc_cols:
        return None

    def stack(suffix):
        return np.vstack([curve[f"{c}_{suffix}"].to_numpy() for c in acc_cols])

    return stack("mean"), stack("std"), curve["epoch"].to_numpy()


def metric_trajectory(spec, method, config_index, split, metric):
    """Seed-averaged per-epoch curve of an arbitrary metric: (mean, std|None,
    std_init|None, epochs), or None if the config/split/metric is absent. Used by the
    KKT plots over the 'opt' split (metric e.g. 'grad_norm', 'max_viol', 'compl')."""
    curve = _curve(spec, method, config_index, split)
    if curve is None or f"{metric}_mean" not in curve.columns:
        return None

    def col(name):
        return curve[name].to_numpy() if name in curve.columns else None

    return col(f"{metric}_mean"), col(f"{metric}_std"), col(f"{metric}_std_init"), curve["epoch"].to_numpy()


def dual_trajectory(spec, method, config_index, split="opt"):
    """Seed-averaged per-epoch dual variables for one config/split:
    (lambda_mean[m,L], lambda_std[m,L] | None, epochs[L]), or None if the split has no
    lambda_j columns (unconstrained methods / SSG store no duals). m = number of
    constraints, rows ordered lambda_0..lambda_{m-1}."""
    curve = _curve(spec, method, config_index, split)
    if curve is None:
        return None
    lam = sorted((c[:-5] for c in curve.columns if re.fullmatch(r"lambda_\d+_mean", c)),
                 key=lambda s: int(s.split("_")[1]))
    if not lam:
        return None

    def stack(suffix):
        if f"{lam[0]}_{suffix}" not in curve.columns:  # aggregate.py stores no lambda std
            return None
        return np.vstack([curve[f"{c}_{suffix}"].to_numpy() for c in lam])

    # aggregate.py stores only lambda_j_mean (no spread), so lambda_std is None then
    std = stack("std") if f"{lam[0]}_std" in curve.columns else None
    return stack("mean"), std, curve["epoch"].to_numpy()


if __name__ == "__main__":
    spec = ExperimentSpec("demo", "folktables_positive_rate_pair", "income", 0.1,
                          agg_root=sys.argv[1] if len(sys.argv) > 1 else "selection/aggregated")
    for method, table in aggregate_experiment(spec, split="val", tail=5).items():
        print(f"\n=== {method} ===\n{table.head().to_string(index=False)}")
