"""Reviewer-requested fix: the UCI-864 random forest (F1=0.567) is fit on 20x16=320
raw flattened, highly autocorrelated timesteps with no hyperparameter search, while a
single raw channel (PIR) alone reaches F1=0.985 -- a result the reviewer flags as
implausibly weak for a model as good at feature selection as RF.

Replaces the raw-flatten input with per-window summary statistics (mean/std/min/max/
last per channel, 16*5=80 features) and adds a small grid search (selected on the
validation split, never on test) over n_estimators/max_depth/min_samples_leaf.

-> results_rf_uci_fe.json
"""
import json, os, sys, time
import numpy as np
from itertools import product

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from common import cls_metrics
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MODS = ["temp", "light", "sound", "co2", "pir"]
SEEDS = list(range(12))

GRID = {
    "n_estimators": [300, 500],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 2, 5],
}


def featurize(X):
    """X: [N, L, C] -> [N, C*5] summary stats per channel (mean/std/min/max/last)."""
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    mn = X.min(axis=1)
    mx = X.max(axis=1)
    last = X[:, -1, :]
    return np.concatenate([mean, std, mn, mx, last], axis=1)


def main():
    t0 = time.time()
    full = D.uci864_task(MODS)
    Xtr, ytr = full["train"]
    Xva, yva = full["val"]
    Xte, yte = full["tests"]["uci_test"]
    Ftr, Fva, Fte = featurize(Xtr), featurize(Xva), featurize(Xte)

    # ---------- grid search on the validation split (seed 0, never touches test) ----------
    print("grid search on val split...", flush=True)
    best_f1, best_params = -1.0, None
    for n_est, depth, leaf in product(GRID["n_estimators"], GRID["max_depth"], GRID["min_samples_leaf"]):
        rf = RandomForestClassifier(n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf,
                                    random_state=0, n_jobs=-1).fit(Ftr, ytr)
        f1 = cls_metrics(yva, rf.predict_proba(Fva)[:, 1])["f1"]
        if f1 > best_f1:
            best_f1, best_params = f1, dict(n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf)
        print(f"  n_est={n_est} depth={depth} leaf={leaf} -> val F1={f1:.3f}", flush=True)
    print(f"best params: {best_params} (val F1={best_f1:.3f})", flush=True)

    # ---------- final: fit on train+val, evaluate on test, across 12 seeds ----------
    Ftrva = np.concatenate([Ftr, Fva]); ytrva = np.concatenate([ytr, yva])
    Ftrva_raw = np.concatenate([Xtr, Xva]).reshape(len(ytrva), -1)  # raw-flatten baseline for comparison
    Fte_raw = Xte.reshape(len(Xte), -1)

    fe_metrics, raw_metrics = [], []
    for s in SEEDS:
        rf_fe = RandomForestClassifier(random_state=s, n_jobs=-1, **best_params).fit(Ftrva, ytrva)
        fe_metrics.append(cls_metrics(yte, rf_fe.predict_proba(Fte)[:, 1]))
        rf_raw = RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=-1).fit(Ftrva_raw, ytrva)
        raw_metrics.append(cls_metrics(yte, rf_raw.predict_proba(Fte_raw)[:, 1]))
        print(f"  seed {s}: fe F1={fe_metrics[-1]['f1']:.3f}  raw F1={raw_metrics[-1]['f1']:.3f}", flush=True)

    def agg(ms):
        return {k + "_mean": float(np.nanmean([m[k] for m in ms])) for k in ms[0]} | \
               {k + "_std": float(np.nanstd([m[k] for m in ms])) for k in ms[0]}

    R = {"seeds": SEEDS, "best_params": best_params, "val_f1_selected": best_f1,
         "rf_feature_engineered": agg(fe_metrics), "rf_raw_flatten": agg(raw_metrics)}
    json.dump(R, open(os.path.join(RES, "results_rf_uci_fe.json"), "w"), indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s")
    print("  RF (feature-engineered + tuned) F1:", R["rf_feature_engineered"]["f1_mean"])
    print("  RF (raw-flatten, n_estimators=300, untuned) F1:", R["rf_raw_flatten"]["f1_mean"])


if __name__ == "__main__":
    main()
