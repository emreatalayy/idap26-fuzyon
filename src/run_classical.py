"""12-seed classical baselines (RF/XGB/LogReg) -> results_classical.json.

Makes the classical baselines use the SAME 12 seeds as the deep models, so Table IV and
the paired RF comparisons in Table V are on equal footing (12 vs 12).
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from common import cls_metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = list(range(12))


def flat(X):
    return X.reshape(len(X), -1)


def agg(dicts):
    o = {}
    for k in dicts[0]:
        v = np.array([d[k] for d in dicts], float)
        o[k + "_mean"] = float(np.nanmean(v)); o[k + "_std"] = float(np.nanstd(v))
    return o


def classical(spec):
    Xtr = flat(np.concatenate([spec["train"][0], spec["val"][0]]))
    ytr = np.concatenate([spec["train"][1], spec["val"][1]]).astype(int)
    models = {
        "RandomForest": lambda s: RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=-1),
        "XGBoost": lambda s: xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                               subsample=0.9, eval_metric="logloss", random_state=s,
                                               n_jobs=-1, verbosity=0),
        "LogReg": lambda s: LogisticRegression(max_iter=2000, C=1.0, random_state=s),
    }
    out = {}
    raw = {}  # per-seed F1 on datatest2 for significance parity
    for mname, mk in models.items():
        per = {name: [] for name in spec["tests"]}
        for s in SEEDS:
            clf = mk(s).fit(Xtr, ytr)
            for name, (Xte, yte) in spec["tests"].items():
                per[name].append(cls_metrics(yte, clf.predict_proba(flat(Xte))[:, 1]))
        out[mname] = {name: agg(ms) for name, ms in per.items()}
        if "datatest2" in spec["tests"]:
            raw[mname] = [m["f1"] for m in per["datatest2"]]
    return out, raw


def main():
    R = {"seeds": SEEDS}
    c = D.candanedo_task(D.CAND_MODS)
    R["C1"], R["C1_rf_f1_perseed"] = classical(c)
    print("C1 RF datatest2 F1 %.3f | XGB %.3f | LogReg %.3f" % (
        R["C1"]["RandomForest"]["datatest2"]["f1_mean"],
        R["C1"]["XGBoost"]["datatest2"]["f1_mean"],
        R["C1"]["LogReg"]["datatest2"]["f1_mean"]), flush=True)
    print("C1 RF datatest F1 %.3f" % R["C1"]["RandomForest"]["datatest"]["f1_mean"], flush=True)
    s1 = D.sharjah_occupancy_task(["temp", "hum", "energy"])
    R["S1"], _ = classical(s1)
    print("S1 RF F1 %.3f AUC %.3f" % (R["S1"]["RandomForest"]["sharjah_test"]["f1_mean"],
                                      R["S1"]["RandomForest"]["sharjah_test"]["auc_mean"]), flush=True)
    json.dump(R, open(os.path.join(ROOT, "results", "results_classical.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
