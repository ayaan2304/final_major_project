# Hard-negative training in the final models

## What hard-negative training is

A **hard negative** is a legitimate transaction that looks like fraud to the model: a legit
train row that a model scores highly when it has *not* seen that row during training
(out-of-fold scores). In-sample scores cannot be used, because a flexible model memorises
its own training rows and legit rows then look easy.

Hard-negative training up-weights those rows when the model is retrained, so the decision
boundary is pushed away from the legit transactions that are hardest to tell apart from
fraud. The intended effect is **fewer false alarms at the same recall** — it is a
false-positive fix, not a recall fix.

## What Experiment F already measured (XGBoost alone, `plus` features)

Source: `reports/experiment_F_xgb_plus_grid.csv` and `reports/experiment_F_xgb_plus_selected.csv`
(run by `scripts/run_hardneg.py`; test set = 1,248,736 transactions, 4,250 frauds,
threshold chosen on validation at FPR cap 0.01%).

| Hard-negative weight | Validation FP | Test recall | Test FP | Early test FP | Late test FP |
| --- | --- | --- | --- | --- | --- |
| 1 (baseline, no hard-negative training) | 192 | 0.9998 | 107 | 89 | 18 |
| 5 | 190 | 0.9998 | 101 | 80 | 21 |
| **20 (chosen on validation)** | 188 | 0.9998 | **94** | 78 | 16 |
| 100 | 192 | 0.9998 | 83 | 64 | 19 |
| 500 | 192 | 0.9998 | 77 | 68 | 9 |

Reading the table:

- **Recall does not improve.** Test recall is 0.9998 at every weight (one fraud missed out of
  4,250). Hard-negative training does not catch more fraud here; the final ensemble already
  catches all of it.
- **False alarms fall as the weight rises**: 107 → 94 at the chosen weight 20 (−12%), 107 → 77
  at weight 500 (−28%).
- **Weight 500 was rejected anyway.** The weight is chosen on *validation* by the rule: highest
  validation recall at the FPR cap, then fewest validation false positives, then highest
  validation PR-AUC, then the smaller weight. At weight 500 the validation false positives
  (192) are no better than baseline, so weight 20 wins even though weight 500 has fewer *test*
  false alarms. Choosing on test would be leakage; the rule deliberately does not do that.
- The plots in `reports/figures/hardneg_fp_vs_weight.*`,
  `reports/figures/hardneg_fp_comparison.*` and
  `reports/figures/hardneg_fp_early_late_vs_weight.*` are drawn from these files
  (`python scripts/make_hardneg_plots.py`).

## What was integrated in this fork (the part Experiment F did not do)

Experiment F applied hard-negative weighting to **XGBoost alone**. The final production models
— the Random Forest (sqrtw) single model and the RF (sqrtw) + XGBoost (plain) weighted-logit
ensemble — never used it, so the final 66 false alarms came only from type gating and the
tuned threshold. This fork wires the same weighting into the final-model path:

| File | Change |
| --- | --- |
| `src/iafd/hardneg.py` | New `hardneg_sample_weights(n, mask, weight)`: row weights of 1.0 everywhere and `weight` on hard negatives (weight 1.0 is an exact no-op; weights below 1.0 are rejected). New `mine_for_model(make_model, X, y, steps, folds, mine_fpr)`: mines hard negatives for one model from its own out-of-fold scores and returns the mask plus diagnostics. Module docstring now states the integration and the unmeasured status. |
| `scripts/final_select.py` | New `--hardneg-weight` (default 1.0), `--hardneg-folds` (default 4), `--hardneg-mine-fpr` (default 0.001). When the weight is above 1, hard negatives are mined once per model on the gated train rows, and every fit of that model uses the hard-negative sample weights on top of its class weight (plain/sqrtw). The chosen weight and per-model mined counts are recorded in `reports/final_selection.json` under `hardneg`. |
| `scripts/final_evaluate.py` | New `--hardneg-weight`, `--hardneg-folds`, `--hardneg-mine-fpr` with the same meaning. Each final member is mined and retrained with its own hard-negative weights; the paper baseline is never hard-negative weighted. The weight is recorded in the saved `models/final_*.joblib` bundles and in `reports/FINAL_RESULTS.md`. |
| `scripts/run_final_hardneg.py` | **New.** The entry point for the final-model tuning: loads `reports/final_selection.json`, mines hard negatives once per final member, grid-searches the weight (default 1, 5, 20, 100, 500 from `configs/config.yaml` → `hardneg`), chooses the weight on validation only with the Experiment F rule, evaluates the chosen weight once on test, and saves `models/final_ensemble_hardneg.joblib`, `models/final_single_hardneg.joblib`, `reports/final_hardneg_grid.csv`, `reports/final_hardneg_selected.csv` and `reports/final_hardneg_selection.json`. |
| `configs/config.yaml` | New `hardneg:` section: `weights: [1, 5, 20, 100, 500]`, `mine_fpr: 0.001`, `folds: 4`. |
| `src/iafd/serving.py` | `load_bundles()` also loads `models/final_*_hardneg.joblib` when they exist, so the app can score with the hard-negative models. |
| `app/app.py` | The model picker offers the hard-negative models when their bundles exist, and shows the hard-negative weight in the caption. |
| `tests/test_hardneg.py` | Two new tests for `hardneg_sample_weights` and `mine_for_model` (135 tests pass, 1 skipped). |

## How the parameters work

- **`weight`** (the hard-negative weight): how many times more a mined hard negative counts
  in training than an ordinary row. 1.0 = off. 20 = each hard negative counts as 20 rows.
  Larger weights push the boundary further from hard legit rows, but too large a weight can
  distort the model (validation is the guard: weight 500 lost on validation even though it
  looked best on test).
- **`mine_fpr`** (default 0.001): the out-of-fold false-positive rate that defines a hard
  negative. Legit train rows whose out-of-fold score is above the threshold that gives 0.1%
  FPR on the legit rows are mined — roughly the top 0.1% hardest legit rows.
- **`folds`** (default 4): the train rows are split into 4 contiguous time blocks; each block
  is scored by a model trained on the other 3. This keeps mining honest (no in-sample scores)
  and time-ordered (no future leakage).
- **Interaction with class weights**: the sample weights *multiply* the class weight. The
  final Random Forest already uses `sqrtw` (fraud weighted by √(neg/pos) ≈ 28×); a hard
  negative legit row with weight 20 counts 20× *within* the legit class. The two mechanisms
  do different jobs: the class weight fixes the 1:774 imbalance, the hard-negative weight
  fixes the boundary near confusing legit rows.

## How to run it (exact commands)

```bash
# 0. Prepare PaySim once (download PS_20174392719_1491204439457_log.csv from Kaggle into data/raw/)
python scripts/prepare_data.py

# 1. Select the final models (unchanged, validation only)
python scripts/final_select.py

# 2. Tune the hard-negative weight for the FINAL ensemble + single model (validation only for the
#    choice; test is evaluated once afterwards). This is the step Experiment F never did.
python scripts/run_final_hardneg.py

# 3. Reproduce the final evaluation at the chosen weight (read it from
#    reports/final_hardneg_selection.json first, e.g. 20)
python scripts/final_evaluate.py --hardneg-weight 20

# 4. Try the hard-negative models in the app (they appear in the model picker once step 2 has run)
streamlit run app/app.py
```

## Honest status — what is NOT yet measured

**The effect of hard-negative training on the final ensemble has not been measured.** The
numbers above (107 → 94 test false positives) are for XGBoost alone. The final ensemble's
66 false alarms and the final single model's 41 false alarms are *without* hard-negative
training. Do not quote a final-ensemble hard-negative false-alarm number until steps 1–3
above have been run on PaySim: the PaySim CSV and the trained models are gitignored and were
not available when this fork was built, so no retraining was done here and no new
final-model numbers exist. The integration is code-complete and tested (135 tests pass on
synthetic data); the measurement is the remaining step, and it is a retrain, not a code change.
