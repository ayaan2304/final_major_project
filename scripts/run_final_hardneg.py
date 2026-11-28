"""Choose the hard-negative weight for the FINAL models, on VALIDATION only, then evaluate once on TEST.

This is the integration point for hard-negative training in the final ensemble: Experiment F measured it on
XGBoost alone (test false positives 107 -> 94 at the validation-chosen weight 20, recall ~0.9998 unchanged),
but the final RF (sqrtw) + XGBoost (plain) weighted-logit ensemble never used it. This script closes that gap:

1. Load reports/final_selection.json (the selected members, aggregator, weights, feature set and gating).
2. For each member, mine hard negatives ONCE from the gated TRAIN rows (out-of-fold scores, 4 contiguous time
   blocks, mining FPR --mine-fpr). Mining uses train rows only; validation and test are never touched.
3. For each candidate weight, retrain every member with sample weights 1.0 everywhere and `weight` on its own
   mined hard negatives (on top of the member's class weight), combine the members with the selection's
   aggregator/weights, and score on VALIDATION at the headline FPR cap.
4. Choose the weight by the same rule as Experiment F: highest validation recall at the cap, then fewest
   validation false positives, then highest validation PR-AUC, then the smaller weight. Test is printed only
   after the choice.
5. Save the chosen-weight models (models/final_ensemble_hardneg.joblib, models/final_single_hardneg.joblib)
   plus reports/final_hardneg_grid.csv, reports/final_hardneg_selected.csv and reports/final_hardneg_selection.json.

The final single model (the selected RF) is tuned the same way, with its own mined hard negatives.

    python scripts/run_final_hardneg.py
    python scripts/run_final_hardneg.py --weights 1 5 20 100 500 --seeds 1
    python scripts/run_final_hardneg.py --dev        # quick check (NOT reportable)

The chosen weight is a training hyper-parameter: re-running scripts/final_evaluate.py with
--hardneg-weight <chosen> reproduces the final evaluation. The paper baseline is never hard-negative weighted.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iafd.config import load_config, resolve
from iafd.data import load_dataset, chronological_split, check_split
from iafd.features import build_features
from iafd.models import build_model
from iafd.evaluate import threshold_at_fpr, evaluate_scores, confusion_at_threshold, wilson_interval
from iafd.final import combine_spec, strategy_pos_weight, allowed_mask, predict_gated
from iafd.hardneg import mine_for_model, hardneg_sample_weights, fit_weighted


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", type=float, default=None,
                    help="candidate hard-negative weights (default: from configs/config.yaml hardneg.weights)")
    ap.add_argument("--folds", type=int, default=None, help="out-of-fold time blocks (default: config hardneg.folds)")
    ap.add_argument("--mine-fpr", type=float, default=None,
                    help="out-of-fold FPR defining a hard negative (default: config hardneg.mine_fpr)")
    ap.add_argument("--dev", action="store_true", help="use the dev sample (NOT reportable)")
    args = ap.parse_args()
    hn_cfg = cfg.get("hardneg", {}) or {}
    weights = args.weights or [float(w) for w in hn_cfg.get("weights", [1, 5, 20, 100, 500])]
    folds = args.folds or int(hn_cfg.get("folds", 4))
    mine_fpr = args.mine_fpr if args.mine_fpr is not None else float(hn_cfg.get("mine_fpr", 0.001))
    if 1.0 not in weights:
        weights = [1.0] + weights
    if any(w < 1.0 for w in weights):
        ap.error("hard-negative weights must all be >= 1.0")

    tag = "dev_" if args.dev else ""
    out_dir = resolve(cfg["paths"]["reports_dir"])
    sel_path = out_dir / f"{tag}final_selection.json"
    if not sel_path.exists():
        sys.exit(f"{sel_path} not found. Run scripts/final_select.py first.")
    sel = json.loads(sel_path.read_text())
    fs = sel["feature_set"]
    members = [m if isinstance(m, dict) else {"model": m, "strategy": "plain"} for m in sel["ensemble"]["members"]]
    agg_mode, agg_weights = sel["ensemble"]["aggregator"], sel["ensemble"].get("weights")
    single_model, single_strategy = sel["single"]["model"], sel["single"]["strategy"]
    gate, allowed = sel.get("gate", False), sel.get("allowed_types", [])
    seed = cfg["seed"]

    path = resolve(cfg["paths"]["dev_parquet" if args.dev else "parquet"])
    if not path.exists():
        sys.exit(f"{path} not found. Run scripts/prepare_data.py first.")
    df = load_dataset(path)
    s = cfg["split"]
    train, val, test = chronological_split(df, s["train_end_step"], s["val_end_step"])
    print("Split:", check_split(train, val, test))
    ytr, yva, yte = (d["isFraud"].to_numpy() for d in (train, val, test))
    Xtr, Xva, Xte = (build_features(d, fs) for d in (train, val, test))
    gm = {k: (allowed_mask(d["type"], allowed) if gate else np.ones(len(d), bool))
          for k, d in (("tr", train), ("va", val), ("te", test))}
    cap = cfg["constraints"]["fpr_cap"]
    mdesc = "+".join(f"{m['model']}({m['strategy']})" for m in members)
    print(f"Final ensemble: {mdesc} [{agg_mode} {agg_weights or ''}] on '{fs}' | final single: {single_model} ({single_strategy}) | "
          f"type gating={'ON ' + str(allowed) if gate else 'OFF'} | headline cap={cap:.4%} | "
          f"candidate weights={weights} | mining OOF FPR={mine_fpr:.3%} | folds={folds}\n", flush=True)

    # Mine hard negatives once per final member (and once for the single model) on the gated train rows.
    needed = {(m["model"], m["strategy"]) for m in members} | {(single_model, single_strategy)}
    hn_masks, hn_counts = {}, {}
    for name, strategy in sorted(needed):
        t0 = time.time()
        info = mine_for_model(lambda n=name: build_model(n, seed, cfg.get("models", {}).get(n)),
                              Xtr[gm["tr"]], ytr[gm["tr"]], train["step"].to_numpy()[gm["tr"]],
                              folds=folds, mine_fpr=mine_fpr)
        mask = np.zeros(len(ytr), dtype=bool)
        mask[np.flatnonzero(gm["tr"])[info["mask"]]] = True
        hn_masks[name] = mask
        hn_counts[name] = info["count"]
        print(f"  hard negatives mined for {name}: {info['count']:,} of {int(gm['tr'].sum()):,} gated train rows "
              f"(OOF score {info['oof_min']:.4f}..{info['oof_max']:.4f}) ({time.time() - t0:.0f}s)", flush=True)

    member_cache = {}

    def train_member(name, strategy, weight):
        """Train one final member on the gated train rows, with hard-negative sample weights.

        Results are cached per (name, strategy, weight): the final single model is one of the
        ensemble members (RF), so it is trained once per weight, not twice.
        """
        key = (name, strategy, weight)
        if key not in member_cache:
            w = strategy_pos_weight(ytr[gm["tr"]], strategy)
            sw = hardneg_sample_weights(len(ytr), hn_masks[name], weight)[gm["tr"]]
            m = fit_weighted(build_model(name, seed, cfg.get("models", {}).get(name), pos_weight=w),
                             Xtr[gm["tr"]], ytr[gm["tr"]], sw)
            member_cache[key] = (m, predict_gated(m, Xva, gm["va"]), predict_gated(m, Xte, gm["te"]))
        return member_cache[key]

    def evaluate(pv, pt):
        thr = threshold_at_fpr(yva, pv, cap)
        v, t = evaluate_scores(yva, pv, thr), evaluate_scores(yte, pt, thr)
        lo, hi = wilson_interval(t["tp"], t["tp"] + t["fn"])
        return {"val_recall": v["recall"], "val_fp": v["fp"], "val_pr_auc": v["pr_auc"],
                "test_recall": t["recall"], "recall_ci_lo": lo, "recall_ci_hi": hi, "test_fp": t["fp"],
                "threshold": thr}

    print("\nVALIDATION (used to choose the weight):")
    grid = []
    for w in weights:
        t1 = time.time()
        mem = [train_member(m["model"], m["strategy"], w) for m in members]
        pv = combine_spec([x[1] for x in mem], agg_mode, agg_weights)
        pt = combine_spec([x[2] for x in mem], agg_mode, agg_weights)
        sm, spv, spt = train_member(single_model, single_strategy, w)
        r = {"weight": w, **{f"ensemble_{k}": v for k, v in evaluate(pv, pt).items()},
             **{f"single_{k}": v for k, v in evaluate(spv, spt).items()}}
        grid.append(r)
        print(f"  w={w:>6g}: ensemble val recall@cap={r['ensemble_val_recall']:.4f} val fp={r['ensemble_val_fp']:>4d} "
              f"val PR-AUC={r['ensemble_val_pr_auc']:.4f} | single val recall@cap={r['single_val_recall']:.4f} "
              f"val fp={r['single_val_fp']:>4d} ({time.time() - t1:.0f}s)", flush=True)
    gdf = pd.DataFrame(grid)

    def choose(col_prefix):
        g = gdf.assign(r=lambda d: d[f"{col_prefix}_val_recall"].round(4))
        return float(g.sort_values([f"r", f"{col_prefix}_val_fp", f"{col_prefix}_val_pr_auc", "weight"],
                                   ascending=[False, True, False, True]).iloc[0]["weight"])

    best_ens, best_sin = choose("ensemble"), choose("single")
    print(f"\nChosen hard-negative weight (by validation): ensemble w={best_ens:g}, single w={best_sin:g}")

    # Free the models for weights that were not chosen before saving (a fitted RF on 3.4M rows is large).
    for key in [k for k in member_cache if k[2] not in (best_ens, best_sin)]:
        del member_cache[key]

    out_dir.mkdir(parents=True, exist_ok=True)
    gdf.to_csv(out_dir / f"{tag}final_hardneg_grid.csv", index=False)
    rows = []
    for lab, w in [("w=1 (baseline)", 1.0)]:
        rows.append({"setting": lab, **gdf[gdf["weight"] == w].iloc[0].to_dict()})
    for sysname, w in [("ensemble", best_ens), ("single", best_sin)]:
        if w != 1.0:
            rows.append({"setting": f"{sysname} w={w:g} (chosen)",
                         **gdf[gdf["weight"] == w].iloc[0].to_dict()})
    pd.DataFrame(rows).to_csv(out_dir / f"{tag}final_hardneg_selected.csv", index=False)

    mdir = resolve(cfg["paths"]["models_dir"])
    mdir.mkdir(parents=True, exist_ok=True)
    cols = list(Xtr.columns)
    # train_member caches per (name, strategy, weight), so these are the models already scored above.
    ens_models = [train_member(m["model"], m["strategy"], best_ens)[0] for m in members]
    joblib.dump({"members": members, "models": ens_models, "aggregator": agg_mode, "weights": agg_weights,
                 "gate": gate, "allowed_types": allowed,
                 "thresholds": {"cap": float(gdf[gdf["weight"] == best_ens].iloc[0]["ensemble_threshold"])},
                 "columns": cols, "feature_set": fs, "hardneg_weight": best_ens},
                mdir / f"{tag}final_ensemble_hardneg.joblib")
    sin_model = train_member(single_model, single_strategy, best_sin)[0]
    joblib.dump({"model": single_model, "strategy": single_strategy, "estimator": sin_model,
                 "gate": gate, "allowed_types": allowed,
                 "thresholds": {"cap": float(gdf[gdf["weight"] == best_sin].iloc[0]["single_threshold"])},
                 "columns": cols, "feature_set": fs, "hardneg_weight": best_sin},
                mdir / f"{tag}final_single_hardneg.joblib")

    choice = {"feature_set": fs, "selection_seed": seed, "gate": gate, "allowed_types": allowed,
              "mine_fpr": mine_fpr, "folds": folds, "mined_per_model": hn_counts,
              "ensemble": {"members": members, "aggregator": agg_mode, "weights": agg_weights,
                           "chosen_hardneg_weight": best_ens},
              "single": {"model": single_model, "strategy": single_strategy, "chosen_hardneg_weight": best_sin}}
    (out_dir / f"{tag}final_hardneg_selection.json").write_text(json.dumps(choice, indent=2))

    pd.set_option("display.width", 220)
    show = pd.DataFrame(rows)
    print(f"\nTEST at FPR cap {cap:.4%} (threshold chosen on validation): baseline vs chosen weight")
    print(show[["setting", "ensemble_test_recall", "ensemble_test_fp", "single_test_recall", "single_test_fp"]]
          .round(4).to_string(index=False))
    print(f"\nSaved reports/{tag}final_hardneg_grid.csv, _selected.csv, _selection.json and "
          f"models/{tag}final_ensemble_hardneg.joblib, models/{tag}final_single_hardneg.joblib")


if __name__ == "__main__":
    main()
