"""Reviewer-response experiments -> results2.json.

Adds: classical ML baselines (RF/XGBoost/LogReg), attention-gated modality fusion,
per-seed metrics with paired significance tests, confusion matrix, parameter counts,
and class-balance statistics.
"""
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from models import build_model, count_params
from common import set_seed, train_model, predict, cls_metrics

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from scipy.stats import ttest_rel, wilcoxon
import xgboost as xgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 80


def flat(X):
    return X.reshape(len(X), -1)


# ---------------- classical baselines ----------------
def classical(spec, seeds=SEEDS):
    """RF / XGB / LogReg on flattened windows; train on train+val, eval on each test set."""
    Xtr = np.concatenate([spec["train"][0], spec["val"][0]])
    ytr = np.concatenate([spec["train"][1], spec["val"][1]])
    Xtr = flat(Xtr)
    out = {}
    models = {
        "RandomForest": lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=-1),
        "XGBoost": lambda s: xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                               subsample=0.9, eval_metric="logloss", random_state=s,
                                               n_jobs=-1, verbosity=0),
        "LogReg": lambda s: LogisticRegression(max_iter=2000, C=1.0),
    }
    for mname, mk in models.items():
        per_test = {name: [] for name in spec["tests"]}
        seed_list = seeds if mname != "LogReg" else [0]  # LogReg deterministic
        for s in seed_list:
            clf = mk(s)
            clf.fit(Xtr, ytr.astype(int))
            for name, (Xte, yte) in spec["tests"].items():
                prob = clf.predict_proba(flat(Xte))[:, 1]
                per_test[name].append(cls_metrics(yte, prob))
        out[mname] = {name: _agg(ms) for name, ms in per_test.items()}
        # keep raw per-seed F1 on primary test for significance (use last/largest test set)
    return out


def _agg(dicts):
    o = {}
    for k in dicts[0]:
        v = np.array([d[k] for d in dicts], float)
        o[k + "_mean"] = float(np.nanmean(v))
        o[k + "_std"] = float(np.nanstd(v))
    return o


# ---------------- deep per-seed ----------------
def deep_perseed(spec, kind, test_name, seeds=SEEDS, batch=256):
    """Return per-seed F1 & AUC arrays on `test_name`, plus mean gate weights if gated."""
    f1s, aucs, gates = [], [], []
    Xte, yte = spec["tests"][test_name]
    for seed in seeds:
        set_seed(seed)
        model = build_model(kind, spec["in_ch"], "cls")
        model = train_model(model, *spec["train"], *spec["val"], task="cls",
                            epochs=EPOCHS, batch=batch, pos_weight=spec.get("pos_weight"))
        prob = predict(model, Xte, "cls")
        m = cls_metrics(yte, prob)
        f1s.append(m["f1"]); aucs.append(m["auc"])
        if kind == "gated" and model._last_gates is not None:
            # recompute gates on the test set for interpretability
            import torch
            with torch.no_grad():
                model(torch.tensor(Xte, dtype=torch.float32))
            gates.append(model._last_gates.mean(0).cpu().numpy())
    res = {"f1": f1s, "auc": aucs, "params": count_params(build_model(kind, spec["in_ch"], "cls"))}
    if gates:
        res["gate_weights"] = np.mean(gates, 0).tolist()
    return res


def sig(a, b):
    """Paired tests between two per-seed arrays (a vs b)."""
    a, b = np.array(a, float), np.array(b, float)
    out = {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "delta": float(a.mean() - b.mean())}
    try:
        t, p = ttest_rel(a, b)
        out["ttest_p"] = float(p)
    except Exception:
        out["ttest_p"] = None
    try:
        if np.any(a - b != 0):
            w, pw = wilcoxon(a, b)
            out["wilcoxon_p"] = float(pw)
        else:
            out["wilcoxon_p"] = 1.0
    except Exception:
        out["wilcoxon_p"] = None
    return out


def main():
    t0 = time.time()
    R = {"seeds": SEEDS}

    # ---- class balance ----
    print("class balance...", flush=True)
    cb = {}
    for split in ["datatraining", "datatest", "datatest2"]:
        import pandas as pd
        df = pd.read_csv(os.path.join(D.CAND, split + ".txt"))
        cb["candanedo_" + split] = {"n": len(df), "pos_rate": float(df["Occupancy"].mean())}
    s1 = D.sharjah_occupancy_task(["temp", "hum", "energy"])
    for part in ["train", "val"]:
        y = s1[part][1]
        cb["sharjah_" + part] = {"n": int(len(y)), "pos_rate": float(y.mean())}
    cb["sharjah_test"] = {"n": int(len(s1["tests"]["sharjah_test"][1])),
                          "pos_rate": float(s1["tests"]["sharjah_test"][1].mean())}
    R["class_balance"] = cb

    # ---- C1 classical baselines ----
    print("C1 classical...", flush=True)
    c_full = D.candanedo_task(D.CAND_MODS)
    R["C1_classical"] = classical(c_full)

    # ---- C1 deep per-seed (cnn/transformer/hybrid/gated) on datatest2 ----
    print("C1 deep per-seed...", flush=True)
    R["C1_perseed"] = {}
    for kind in ["cnn", "transformer", "hybrid", "gated"]:
        R["C1_perseed"][kind] = deep_perseed(c_full, kind, "datatest2")
        print(f"  {kind}: F1 mean={np.mean(R['C1_perseed'][kind]['f1']):.3f} params={R['C1_perseed'][kind]['params']}", flush=True)

    # ---- significance tests (C1 datatest2 F1) ----
    ps = {k: R["C1_perseed"][k]["f1"] for k in R["C1_perseed"]}
    R["C1_sig"] = {
        "transformer_vs_cnn": sig(ps["transformer"], ps["cnn"]),
        "hybrid_vs_cnn": sig(ps["hybrid"], ps["cnn"]),
        "hybrid_vs_transformer": sig(ps["hybrid"], ps["transformer"]),
        "gated_vs_hybrid": sig(ps["gated"], ps["hybrid"]),
    }
    # classical best per-seed vs hybrid: approximate using classical F1 mean (RF has per-seed)
    # (RF per-seed not stored above; recompute quickly for RF)
    rf_f1 = []
    Xtr = flat(np.concatenate([c_full["train"][0], c_full["val"][0]]))
    ytr = np.concatenate([c_full["train"][1], c_full["val"][1]]).astype(int)
    Xte, yte = c_full["tests"]["datatest2"]
    for s in SEEDS:
        clf = RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=-1).fit(Xtr, ytr)
        rf_f1.append(cls_metrics(yte, clf.predict_proba(flat(Xte))[:, 1])["f1"])
    R["C1_sig"]["hybrid_vs_randomforest"] = sig(ps["hybrid"], rf_f1)
    R["C1_sig"]["transformer_vs_randomforest"] = sig(ps["transformer"], rf_f1)

    # ---- confusion matrix: best model (by mean F1) on datatest2, summed over seeds ----
    print("confusion matrix...", flush=True)
    best = max(ps, key=lambda k: np.mean(ps[k]))
    cm_sum = np.zeros((2, 2))
    for seed in SEEDS:
        set_seed(seed)
        model = build_model(best, c_full["in_ch"], "cls")
        model = train_model(model, *c_full["train"], *c_full["val"], task="cls",
                            epochs=EPOCHS, batch=256, pos_weight=c_full.get("pos_weight"))
        pred = (predict(model, Xte, "cls") >= 0.5).astype(int)
        cm_sum += confusion_matrix(yte.astype(int), pred, labels=[0, 1])
    R["C1_confusion"] = {"model": best, "matrix_sum": cm_sum.tolist(),
                         "matrix_mean": (cm_sum / len(SEEDS)).tolist()}

    # ---- S1 classical baseline (show simple models also near-chance) ----
    print("S1 classical...", flush=True)
    R["S1_classical"] = classical(s1)
    R["S1_hybrid_params"] = count_params(build_model("hybrid", s1["in_ch"], "cls"))
    R["S1_train_n"] = int(len(s1["train"][1]))

    out = os.path.join(RES, "results2.json")
    json.dump(R, open(out, "w"), indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
