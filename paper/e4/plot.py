"""
Aggregates the runs in the results/runs folder and plots the best possible run for each
method - best possible is selected based on the best train loss and the constraint satisfaction
from all feasible plot the one with the smallest loss function in the last iteration

    python plot.py                  # x axis = optimizer updates
    python plot.py --x time --tol 1e-3
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "results" / "e4"
TEXT_WIDTH, ROW_H = 6.9, 2.0   # inches: full 2-column width, height per subplot row
STYLE = {  # method -> (label, color, linestyle)
    "unconstrained": ("Adam", "#4C4C4C", "--"), "spbm": ("SPBM", "#D1495B", "-"),
    "alm": ("ALM", "#7F7F7F", "-"), "nupi": (r"$\nu$PI", "#008000", "-"), "iALM": ("iALM", "#BBBBBB", "-"),
}
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "lines.linewidth": 1.0, "axes.linewidth": 0.6,
    "grid.linestyle": "--", "grid.alpha": 0.4, "axes.grid": True,
    "legend.frameon": False, "savefig.bbox": "tight",
    "figure.dpi": 150, "savefig.dpi": 300,
})
PANELS = {"loss": "train loss", "val_loss": "val loss",
          "constraint_max_viol": "max constraint violation", "network_size": "network size [%]"}
TICK_FORMAT = {"loss": "%.2f", "val_loss": "%.2f", "network_size": "%.1f"}
TOTAL_TOKENS = 1024 * 40050 * 16

def load_runs(root):
    """Every row of every run, tagged with its method, config hash and seed."""
    frames = []
    for csv_path in sorted(Path(root).glob("*/metrics.csv")):
        params = json.loads((csv_path.parent / "params.json").read_text())
        cfg = csv_path.parent.name.rsplit("_", 1)[1]   # run dirs end in the seed-independent config hash
        frames.append(pd.read_csv(csv_path).assign(method=params["method"], cfg=cfg, seed=params["seed"]))
    if not frames:
        sys.exit(f"no runs found in {root}")
    return pd.concat(frames, ignore_index=True)


def pick_best(runs, tol):
    """Per method: among configs feasible at the last row (seed mean), the one with the smallest train loss."""
    last = runs.sort_values("update").groupby(["method", "cfg", "seed"]).tail(1)
    final = last.groupby(["method", "cfg"]).agg(loss=("loss", "mean"), viol=("constraint_max_viol", "mean"),
                                                 seeds=("seed", "nunique")).reset_index()
    final["feasible"] = (final["method"] == "unconstrained") | (final["viol"] <= tol)
    best = []
    for method, g in final.groupby("method"):
        feasible = g[g["feasible"]]
        # shortcut: a method with no feasible config shows its least-violating one, flagged in the legend
        best.append(feasible.loc[feasible["loss"].idxmin()] if len(feasible) else g.loc[g["viol"].idxmin()])
    return pd.DataFrame(best)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--x", choices=["update", "time", "tokens"], default="tokens")
    parser.add_argument("--tol", type=float, default=0.01, help="feasible if max constraint <= tol")
    args = parser.parse_args()

    runs = load_runs(args.runs)

    best = pick_best(runs, args.tol)
    print(best.to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 2 * ROW_H))
    axes = axes.ravel().tolist()
    tokens_per_second = {}
    time_per_step_dict = {}
    for _, b in best.iterrows():
        label, color, ls = STYLE.get(b["method"], (b["method"], "#888888", "-"))
        label += "" if b["feasible"] else " (infeasible)"
        # mean +- std over seeds, aligned on the update index (wall time differs per seed)
        stats = runs[(runs["method"] == b["method"]) & (runs["cfg"] == b["cfg"])].groupby("update")[
            ["time_s", *PANELS]].agg(["mean", "std"])

        if args.x == "time":
            x = stats[("time_s", "mean")] / 60
        elif args.x == "update":
            x = stats.index
        else:
            x = stats[("time_s", "mean")] / 60
            t_max = x.max()
            x = ((x / t_max) * TOTAL_TOKENS) / 1e6

        for ax, (col, name) in zip(axes, PANELS.items()):
            if col == "constraint_max_viol" and b["method"] == "unconstrained":
                continue   # unconstrained logs a placeholder, not a real constraint
            mean, std = stats[(col, "mean")], stats[(col, "std")]
            ax.plot(x, mean, color=color, ls=ls, label=label if ax is axes[0] else None)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2, lw=0)
            ax.set_ylabel(name)
            if col in TICK_FORMAT:
                ax.yaxis.set_major_formatter(plt.FormatStrFormatter(TICK_FORMAT[col]))
            else:
                ax.ticklabel_format(axis="y", useOffset=False)   # show 0.23, not an offset like "+2.3e-1"


        # save the tokens per second 
        x = stats[("time_s", "mean")]
        t_max = x.max()
        tokens_per_second_m = TOTAL_TOKENS / (t_max) / 1e3
        tokens_per_second[b["method"]] = tokens_per_second_m
        print("Tokens per second (M):", tokens_per_second)

        # save time per step (seconds)
        time_per_step = stats[("time_s", "mean")].max() / 40050
        time_per_step_dict[b["method"]] = time_per_step
        print("Time per step [s]:", time_per_step)

    axes[2].axhline(args.tol, color="0.6", lw=0.5, ls=(0, (1, 2)))   # feasibility threshold
    for ax in axes[2:]:
        if args.x == "tokens":
            ax.set_xlabel("tokens [M]")
        else:
            ax.set_xlabel("wall time [min]" if args.x == "time" else "optimizer updates")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"best_runs_{args.x}.pdf")
    print(f"  figure -> {OUT / f'best_runs_{args.x}.pdf'}")

    # save the tokens per second into a csv file
    tokens_per_second_df = pd.DataFrame(list(tokens_per_second.items()), columns=['method', '1k_tokens_per_second'])
    
    # append relative speed 
    unconstrained_speed = tokens_per_second_df.loc[tokens_per_second_df['method'] == 'unconstrained', '1k_tokens_per_second'].values[0]
    tokens_per_second_df['relative_speed'] = tokens_per_second_df['1k_tokens_per_second'] / unconstrained_speed * 100.0
    tokens_per_second_df['time_per_step_s'] = tokens_per_second_df['method'].map(time_per_step_dict)

    tokens_per_second_df.to_csv(OUT / "tokens_per_second.csv", index=False)


if __name__ == "__main__":
    main()
