"""Plots for hard-negative training, from EXISTING results files only (no retraining, no new numbers).

Sources (all already in reports/):
  * reports/experiment_F_xgb_plus_grid.csv    -- Experiment F: XGBoost alone, 'plus' features, per weight
  * reports/final_results_by_seed.csv        -- final ensemble / final single / paper baseline, 3 seeds, cap op
  * reports/experiment_F_xgb_plus_selected.csv

Outputs (PNG for local viewing, SVG for the repository -- SVG is text, so it can be pushed with the
text-only snapshot push; the PNGs are the same figures):
  * reports/figures/hardneg_fp_vs_weight.{png,svg}
  * reports/figures/hardneg_fp_comparison.{png,svg}
  * reports/figures/hardneg_fp_early_late_vs_weight.{png,svg}

    python scripts/make_hardneg_plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

grid = pd.read_csv(REPORTS / "experiment_F_xgb_plus_grid.csv")
final = pd.read_csv(REPORTS / "final_results_by_seed.csv")
cap = final[final["operating_point"] == "cap"].groupby("system")[["false_alarms_FP", "recall"]].mean()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)
    print(f"saved reports/figures/{name}.png + .svg")


# ---------------------------------------------------------------- 1. FP vs weight (Experiment F)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(grid["weight"], grid["test_fp"], marker="o", label="Test false positives")
ax.plot(grid["weight"], grid["val_fp"], marker="s", label="Validation false positives")
ax.set_xscale("log")
ax.set_xlabel("Hard-negative weight (log scale; 1 = no hard-negative training)")
ax.set_ylabel("False positives")
ax.set_title("Experiment F (XGBoost alone): false positives vs hard-negative weight")
for _, r in grid.iterrows():
    ax.annotate(f"{int(r['test_fp'])}", (r["weight"], r["test_fp"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
ax.annotate("chosen (validation): w=20\n94 test FPs", xy=(20, 94), xytext=(60, 130),
            arrowprops=dict(arrowstyle="->", color="grey"), fontsize=9)
ax.annotate("w=500: 77 test FPs,\nrejected on validation", xy=(500, 77), xytext=(180, 105),
            arrowprops=dict(arrowstyle="->", color="grey"), fontsize=9)
ax.grid(alpha=0.3)
ax.legend()
save(fig, "hardneg_fp_vs_weight")

# ---------------------------------------------------------------- 2. FP comparison across systems (same test set, FPR cap 0.01%)
systems = [
    ("Paper baseline\nensemble", float(cap.loc["paper_ensemble", "false_alarms_FP"]),
     float(cap.loc["paper_ensemble", "recall"]), "paper reproduction"),
    ("Experiment F\nXGBoost, w=1", float(grid.loc[grid["weight"] == 1, "test_fp"].iloc[0]),
     float(grid.loc[grid["weight"] == 1, "test_recall"].iloc[0]), "no hard-negative training"),
    ("Experiment F\nXGBoost, w=20", float(grid.loc[grid["weight"] == 20, "test_fp"].iloc[0]),
     float(grid.loc[grid["weight"] == 20, "test_recall"].iloc[0]), "chosen weight"),
    ("Experiment F\nXGBoost, w=500", float(grid.loc[grid["weight"] == 500, "test_fp"].iloc[0]),
     float(grid.loc[grid["weight"] == 500, "test_recall"].iloc[0]), "rejected on validation"),
    ("Final single\nRandom Forest", float(cap.loc["final_single", "false_alarms_FP"]),
     float(cap.loc["final_single", "recall"]), "no hard-negative training"),
    ("Final ensemble\nRF + XGBoost", float(cap.loc["final_ensemble", "false_alarms_FP"]),
     float(cap.loc["final_ensemble", "recall"]), "no hard-negative training yet"),
]
fig, ax = plt.subplots(figsize=(9, 4.6))
bars = ax.bar([s[0] for s in systems], [s[1] for s in systems],
              color=["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"])
ax.set_ylabel("Test false positives")
ax.set_title("False alarms at the production operating point (FPR <= 0.01%, mean over 3 seeds where applicable)\n"
             "Hard-negative training is measured on XGBoost alone only;\n"
             "the final-ensemble hard-negative effect is NOT yet measured")
for bar, (_, fp, rec, note) in zip(bars, systems):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
            f"{fp:.0f} FP\nrecall {rec:.4f}\n({note})", ha="center", va="bottom", fontsize=7.5)
ax.set_ylim(0, 135)
ax.tick_params(axis="x", labelsize=8)
save(fig, "hardneg_fp_comparison")

# ---------------------------------------------------------------- 3. Early vs late test FP by weight (Experiment F)
fig, ax = plt.subplots(figsize=(7, 4.2))
x = range(len(grid))
w = 0.35
ax.bar([i - w / 2 for i in x], grid["early_fp"], width=w, label="Early test regime (steps <= 500)")
ax.bar([i + w / 2 for i in x], grid["late_fp"], width=w, label="Late test regime (steps > 500)")
ax.set_xticks(list(x))
ax.set_xticklabels([f"w={int(v)}" if v == int(v) else f"w={v}" for v in grid["weight"]])
ax.set_xlabel("Hard-negative weight")
ax.set_ylabel("Test false positives")
ax.set_title("Experiment F: false positives by test regime vs hard-negative weight\n"
             "Recall stays ~0.9998 at every weight (1 fraud missed in 4,250 at most)")
ax.grid(axis="y", alpha=0.3)
ax.legend()
save(fig, "hardneg_fp_early_late_vs_weight")

print("All plots are from existing CSVs; no new measurements were made.")
