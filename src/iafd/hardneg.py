"""Hard-negative mining (experiment F) and hard-negative training for the FINAL models.

Hard negatives = legit TRAIN rows that a model scores high when it has NOT seen them (out-of-fold).
In-sample scores cannot be used: a flexible model memorises its own training rows, so legit rows look easy.
Mining uses train rows only; validation and test are never touched.

Experiment F measured this on XGBoost alone ('plus' features): test false positives fell from 107 (weight 1)
to 94 at the validation-chosen weight 20, and to 77 at weight 500 (rejected on validation), while test
recall stayed at ~0.9998. The same weighting is wired into the final ensemble/single models by
scripts/final_select.py, scripts/final_evaluate.py and scripts/run_final_hardneg.py: each final member is
trained with ``fit_weighted`` on sample weights from ``hardneg_sample_weights`` (1.0 everywhere, the chosen
weight on that member's own mined hard negatives). The weight itself is always chosen on VALIDATION only.
The integrated final-ensemble effect has NOT been measured yet: it needs a retrain on PaySim
(see reports/HARDNEG_INTEGRATION.md). Never quote a measured final-ensemble hard-negative number.
"""
from __future__ import annotations
import numpy as np
from .evaluate import threshold_at_fpr


def block_folds(steps: np.ndarray, k: int) -> np.ndarray:
    """Assign each row to one of k contiguous blocks of the step axis (time-ordered folds)."""
    if k < 2:
        raise ValueError("need at least 2 folds")
    steps = np.asarray(steps)
    edges = np.linspace(steps.min(), steps.max() + 1, k + 1)
    return np.clip(np.searchsorted(edges, steps, side="right") - 1, 0, k - 1)


def fit_weighted(model, X, y, sample_weight):
    """Fit a sklearn-style model (or a Pipeline whose last step takes sample_weight) with row weights."""
    if hasattr(model, "steps"):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)


def oof_scores(make_model, X, y, folds: np.ndarray) -> np.ndarray:
    """Out-of-fold fraud scores: each fold is scored by a model trained on the other folds only."""
    scores = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        scores[te] = make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return scores


def mine_hard_negatives(oof: np.ndarray, y: np.ndarray, fpr: float) -> np.ndarray:
    """Boolean mask of legit rows whose out-of-fold score is above the threshold giving `fpr` on the legit rows."""
    thr = threshold_at_fpr(y, oof, fpr)
    return (y == 0) & (oof > thr)


def hardneg_sample_weights(n: int, hn_mask: np.ndarray, weight: float) -> np.ndarray:
    """Row weights for hard-negative training: 1.0 everywhere, `weight` on hard negatives.

    weight == 1.0 is an exact no-op (the unweighted baseline). Weights below 1.0 are
    rejected: hard negatives must never be down-weighted, only emphasised.
    """
    if weight < 1.0:
        raise ValueError(f"hard-negative weight must be >= 1.0, got {weight}")
    sw = np.ones(int(n), dtype="float64")
    sw[np.asarray(hn_mask, dtype=bool)] = float(weight)
    return sw


def mine_for_model(make_model, X, y, steps: np.ndarray, folds: int = 4, mine_fpr: float = 0.001) -> dict:
    """Mine hard negatives for one model on the rows it will train on.

    Out-of-fold scores come from `folds` contiguous time blocks of the training rows
    only (validation and test are never touched). Returns the mask plus diagnostics
    for logging/reporting. The caller trains the real model with
    ``fit_weighted(model, X, y, hardneg_sample_weights(len(y), mask, weight))``.
    """
    fold_ids = block_folds(np.asarray(steps), folds)
    oof = oof_scores(make_model, X, y, fold_ids)
    hn = mine_hard_negatives(oof, y, mine_fpr)
    return {"mask": hn, "count": int(hn.sum()), "oof_min": float(oof[hn].min()) if hn.any() else float("nan"),
            "oof_max": float(oof[hn].max()) if hn.any() else float("nan")}
