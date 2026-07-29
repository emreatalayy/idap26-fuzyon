"""12-seed architecture ablation on BOTH Candanedo test splits -> results4.json.

Makes Table II consistent with the 12-seed Tables IV/V (same seeds => identical datatest2
numbers). Also recomputes the confusion matrix of the best model at 12 seeds.
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from models import build_model
from common import set_seed, train_model, predict, cls_metrics
from sklearn.metrics import confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = list(range(12))


def agg(dicts):
    o = {}
    for k in dicts[0]:
        v = np.array([d[k] for d in dicts], float)
        o[k + "_mean"] = float(np.nanmean(v)); o[k + "_std"] = float(np.nanstd(v))
    return o


def main():
    c = D.candanedo_task(D.CAND_MODS)
    R = {"n_seeds": len(SEEDS), "arch": {}}
    # majority baseline
    ytr = c["train"][1]
    maj = 1.0 if ytr.mean() >= 0.5 else 0.0
    R["majority"] = {name: cls_metrics(yte, np.full(len(yte), maj)) for name, (_, yte) in c["tests"].items()}

    best_perseed = {}
    for kind in ["cnn", "transformer", "hybrid"]:
        per = {name: [] for name in c["tests"]}
        f1_dt2 = []
        for seed in SEEDS:
            set_seed(seed)
            m = build_model(kind, c["in_ch"], "cls")
            m = train_model(m, *c["train"], *c["val"], task="cls", epochs=80, batch=256,
                           pos_weight=c.get("pos_weight"))
            for name, (Xte, yte) in c["tests"].items():
                per[name].append(cls_metrics(yte, predict(m, Xte, "cls")))
            f1_dt2.append(per["datatest2"][-1]["f1"])
        R["arch"][kind] = {name: agg(ms) for name, ms in per.items()}
        best_perseed[kind] = np.mean(f1_dt2)
        print(f"  {kind}: dt2 F1={best_perseed[kind]:.3f}", flush=True)

    # confusion for best model at 12 seeds
    best = max(best_perseed, key=best_perseed.get)
    Xte, yte = c["tests"]["datatest2"]
    cm = np.zeros((2, 2))
    for seed in SEEDS:
        set_seed(seed)
        m = build_model(best, c["in_ch"], "cls")
        m = train_model(m, *c["train"], *c["val"], task="cls", epochs=80, batch=256,
                       pos_weight=c.get("pos_weight"))
        pred = (predict(m, Xte, "cls") >= 0.5).astype(int)
        cm += confusion_matrix(yte.astype(int), pred, labels=[0, 1])
    R["confusion"] = {"model": best, "matrix_mean": (cm / len(SEEDS)).tolist()}

    json.dump(R, open(os.path.join(ROOT, "results", "results4.json"), "w"), indent=2)
    print("DONE ->", best, flush=True)


if __name__ == "__main__":
    main()
