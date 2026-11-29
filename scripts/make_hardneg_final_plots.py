"""Plots for the MEASURED final-ensemble hard-negative retrain (seed 42), from existing CSVs only.

Provenance — every number below comes from the PaySim retrain that finished
2026-11-28 16:15 UTC (see reports/TRAINING_LOG_2026-11-28.txt):
  * reports/final_hardneg_grid.csv       -- per-weight test/val FP, recall, PR-AUC (seed 42)
  * reports/final_hardneg_selected.csv   -- baseline vs chosen weight (seed 42)
  * reports/final_results_by_seed.csv    -- pre-hardneg baseline, 3 seeds (identical to
                                            reports/final_results_by_seed_ORIGINAL_w1.csv)

Scope limits, stated on the figures where they matter:
  * Hard-negative numbers are seed 42 only. The 3-seed final_evaluate run
    (step 4 of the training log) did NOT finish — its log ends after the
    backup of the original results — so no 3-seed hard-negative mean exists yet.
  * Precision / MCC / F2 in plot 6 are DERIVED from the measured counts
    (TP = 4,250 test frauds caught, FN = 0, test legit = 1,244,486), not
    read from a results file. The derivation is shown in the code.
  * Weights were chosen on validation only (ensemble w=20, single w=100);
    test numbers are the held-out measurement at those weights.

Outputs (PNG for local viewing, SVG for the repo — SVG is text):
  * reports/figures/final_hardneg_ensemble_fp_vs_weight.{png,svg}
  * reports/figures/final_hardneg_single_fp_vs_weight.{png,svg}
  * reports/figures/final_hardneg_fp_comparison.{png,svg}
  * reports/figures/final_hardneg_recall_vs_weight.{png,svg}
  * reports/figures/final_hardneg_val_fp_vs_weight.{png,svg}
  * reports/figures/final_hardneg_precision_mcc.{png,svg}
  * reports/figures/final_hardneg_alert_cost.{png,svg}

    ~/workspace/iafd-venv/bin/python scripts/make_hardneg_final_plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

grid = pd.read_csv(REPORTS / "final_hardneg_grid.csv")
sel = pd.read_csv(REPORTS / "final_hardneg_selected.csv")
base = pd.read_csv(REPORTS / "final_results_by_seed.csv")

# Test-set sizes (from the training log, chronological split steps 356-743)
TEST_FRAUD = 4250
TEST_LEGIT = 1248736 - TEST_FRAUD  # 1,244,486
ALERT_COST = 10000  # as used in the original repo's final_evaluate


def derived_metrics(tp, fp, fn, tn):
    """Precision / MCC / F2 from measured counts (TP, FP, FN, TN)."""
    precision = tp / (tp + fp)
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    mcc = ((tp * tn - fp * fn)
           / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    f2 = 5 * precision * recall / (4 * precision + recall)
    return precision, recall, mcc, f2


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)
    print(f"saved reports/figures/{name}.png + .svg")


# ---------------------------------------------------------------- 1. Ensemble test FP vs weight
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(grid["weight"], grid["ensemble_test_fp"], marker="o", color="#1f77b4",
        label="Ensemble test false positives (seed 42)")
ax.set_xscale("log")
ax.set_xlabel("Hard-negative weight (log scale; 1 = no hard-negative training)")
ax.set_ylabel("Test false positives")
ax.set_title("Final ensemble (RF + XGBoost): test false alarms vs hard-negative weight\n"
             "Recall = 1.0000 (0 missed frauds) at every weight")
for _, r in grid.iterrows():
    ax.annotate(f"{int(r['ensemble_test_fp'])}", (r["weight"], r["ensemble_test_fp"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
ax.annotate("chosen on validation: w=20\n64 → 22 false alarms (−66%)",
            xy=(20, 22), xytext=(4, 55),
            arrowprops=dict(arrowstyle="->", color="grey"), fontsize=9)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
save(fig, "final_hardneg_ensemble_fp_vs_weight")

# ---------------------------------------------------------------- 2. Single RF test FP vs weight
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(grid["weight"], grid["single_test_fp"], marker="o", color="#9467bd",
        label="Single RF test false positives (seed 42)")
ax.set_xscale("log")
ax.set_xlabel("Hard-negative weight (log scale; 1 = no hard-negative training)")
ax.set_ylabel("Test false positives")
ax.set_title("Final single model (Random Forest): test false alarms vs hard-negative weight\n"
             "Recall = 1.0000 (0 missed frauds) at every weight")
for _, r in grid.iterrows():
    ax.annotate(f"{int(r['single_test_fp'])}", (r["weight"], r["single_test_fp"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
ax.annotate("chosen on validation: w=100\n40 → 1 false alarm",
            xy=(100, 1), xytext=(6, 30),
            arrowprops=dict(arrowstyle="->", color="grey"), fontsize=9)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
save(fig, "final_hardneg_single_fp_vs_weight")

# ---------------------------------------------------------------- 3. Paper vs baseline vs hard-neg (matched recall)
# Paper at >=99.5% recall: mean over 3 seeds from final_results_by_seed.csv.
paper_recall_rows = base[(base["system"] == "paper_ensemble")
                         & (base["operating_point"] == "recall")]
paper_fp = paper_recall_rows["false_alarms_FP"].mean()  # 37,868
cap = base[base["operating_point"] == "cap"].groupby("system")["false_alarms_FP"].mean()
systems = [
    ("Paper baseline\nensemble", paper_fp, "≥99.5% recall, mean 3 seeds"),
    ("Final ensemble\nbaseline (w=1)", float(cap.loc["final_ensemble"]), "cap, mean 3 seeds"),
    ("Final ensemble\n+ hard-neg (w=20)", 22.0, "cap, seed 42 only"),
    ("Final single\nbaseline (w=1)", float(cap.loc["final_single"]), "cap, mean 3 seeds"),
    ("Final single\n+ hard-neg (w=100)", 1.0, "cap, seed 42 only"),
]
fig, ax = plt.subplots(figsize=(9, 4.6))
bars = ax.bar([s[0] for s in systems], [s[1] for s in systems],
              color=["#7f7f7f", "#ff7f0e", "#2ca02c", "#9467bd", "#2ca02c"])
ax.set_yscale("log")
ax.set_ylabel("Test false positives (log scale)")
ax.set_title("False alarms at matched recall (≥99.5% / 0 missed frauds for the final models)\n"
             "Paper needs ~38k false alarms to reach the recall the final models reach with 22")
for bar, (_, fp, note) in zip(bars, systems):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.15,
            f"{fp:,.0f} FP\n({note})", ha="center", va="bottom", fontsize=8)
ax.set_ylim(0.5, 200000)
ax.tick_params(axis="x", labelsize=8)
save(fig, "final_hardneg_fp_comparison")

# ---------------------------------------------------------------- 4. Recall vs weight (no recall cost)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(grid["weight"], grid["ensemble_test_recall"], marker="o", label="Ensemble test recall")
ax.plot(grid["weight"], grid["single_test_recall"], marker="s", label="Single RF test recall")
ax.set_xscale("log")
ax.set_xlabel("Hard-negative weight (log scale)")
ax.set_ylabel("Test recall")
ax.set_ylim(0.995, 1.001)
ax.set_title("Recall vs hard-negative weight (seed 42)\n"
             "Both models keep recall 1.0000 (0 of 4,250 test frauds missed) at every weight")
ax.grid(alpha=0.3)
ax.legend()
save(fig, "final_hardneg_recall_vs_weight")

# ---------------------------------------------------------------- 5. Validation FP vs weight (how the weight was chosen)
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(len(grid))
w = 0.35
ax.bar(x - w / 2, grid["ensemble_val_fp"], width=w, label="Ensemble validation FP")
ax.bar(x + w / 2, grid["single_val_fp"], width=w, label="Single RF validation FP")
ax.set_xticks(x)
ax.set_xticklabels([f"w={int(v)}" for v in grid["weight"]])
ax.set_xlabel("Hard-negative weight (chosen on validation only)")
ax.set_ylabel("Validation false positives")
ax.set_title("Validation false positives vs weight — the weight was picked here,\n"
             "before the test set was touched (ensemble w=20, single w=100)")
ax.grid(axis="y", alpha=0.3)
ax.legend()
save(fig, "final_hardneg_val_fp_vs_weight")

# ---------------------------------------------------------------- 6. Derived precision / MCC / F2, baseline vs chosen
rows = []
for label, fp in [("Ensemble\nbaseline (w=1)", 64.0), ("Ensemble\n+ hard-neg (w=20)", 22.0),
                  ("Single RF\nbaseline (w=1)", 40.0), ("Single RF\n+ hard-neg (w=100)", 1.0)]:
    p, r, mcc, f2 = derived_metrics(TEST_FRAUD, fp, 0, TEST_LEGIT - fp)
    rows.append((label, p, mcc, f2))
labels = [r[0] for r in rows]
prec = [r[1] for r in rows]
mcc = [r[2] for r in rows]
f2 = [r[3] for r in rows]
x = np.arange(len(labels))
w = 0.25
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.bar(x - w, prec, width=w, label="Precision (derived)")
ax.bar(x, mcc, width=w, label="MCC (derived)")
ax.bar(x + w, f2, width=w, label="F2 (derived)")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Score")
ax.set_ylim(0.97, 1.001)
ax.set_title("Precision / MCC / F2, baseline vs hard-negative (seed 42, recall = 1.0 throughout)\n"
             "Derived from the measured counts: TP = 4,250, FN = 0, test legit = 1,244,486")
for i, (p_, m_, f_) in enumerate(zip(prec, mcc, f2)):
    for j, v in enumerate((p_, m_, f_)):
        ax.text(i + (j - 1) * w, v + 0.0006, f"{v:.4f}", ha="center", fontsize=7.5)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8)
save(fig, "final_hardneg_precision_mcc")

# ---------------------------------------------------------------- 7. Alert cost, baseline vs chosen
cost_rows = [
    ("Ensemble\nbaseline (w=1)", 64 * ALERT_COST),
    ("Ensemble\n+ hard-neg (w=20)", 22 * ALERT_COST),
    ("Single RF\nbaseline (w=1)", 40 * ALERT_COST),
    ("Single RF\n+ hard-neg (w=100)", 1 * ALERT_COST),
]
fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.bar([r[0] for r in cost_rows], [r[1] for r in cost_rows],
              color=["#ff7f0e", "#2ca02c", "#9467bd", "#2ca02c"])
ax.set_ylabel("Alert cost on the test set (₹-units, cost 10,000 per false alarm)")
ax.set_title("False-alarm cost on the test set, baseline vs hard-negative (seed 42)\n"
             "Ensemble: 640,000 → 220,000 (−420,000); single RF: 400,000 → 10,000")
for bar, (_, c) in zip(bars, cost_rows):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 12000,
            f"{c:,}", ha="center", fontsize=9)
ax.set_ylim(0, 720000)
ax.tick_params(axis="x", labelsize=9)
save(fig, "final_hardneg_alert_cost")

print("All 7 plots are from the measured seed-42 retrain CSVs; "
      "precision/MCC/F2 derived from measured counts as labelled.")
