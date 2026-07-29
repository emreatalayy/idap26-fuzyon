"""Reviewer round 2 -> results3.json.

Increases seeds to 12 (escapes the Wilcoxon n=5 floor), adds multiple-comparison
correction (Holm + Benjamini-Hochberg), and a gated-fusion sanity check that hard-fixes
the gate to the Light channel to show the failure is learned-selection, not a bug.
"""
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from models import build_model, count_params, GatedFusion
from common import set_seed, train_model, predict, cls_metrics

from sklearn.ensemble import RandomForestClassifier
from scipy.stats import ttest_rel, wilcoxon, false_discovery_control

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SEEDS = list(range(12))
SANITY_SEEDS = list(range(5))
EPOCHS = 80
LIGHT_IDX = D.CAND_MODS.index("Light")  # = 2


def flat(X):
    return X.reshape(len(X), -1)


def deep_f1_auc(spec, kind, Xte, yte, seeds, fixed_channel=None):
    f1s, aucs = [], []
    for seed in seeds:
        set_seed(seed)
        if fixed_channel is not None:
            model = GatedFusion(spec["in_ch"], 1, fixed_channel=fixed_channel)
        else:
            model = build_model(kind, spec["in_ch"], "cls")
        model = train_model(model, *spec["train"], *spec["val"], task="cls",
                            epochs=EPOCHS, batch=256, pos_weight=spec.get("pos_weight"))
        prob = predict(model, Xte, "cls")
        m = cls_metrics(yte, prob)
        f1s.append(m["f1"]); aucs.append(m["auc"])
    return f1s, aucs


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


def main():
    t0 = time.time()
    c = D.candanedo_task(D.CAND_MODS)
    Xte, yte = c["tests"]["datatest2"]

    per = {}
    for kind in ["cnn", "transformer", "hybrid", "gated"]:
        f1s, aucs = deep_f1_auc(c, kind, Xte, yte, SEEDS)
        per[kind] = {"f1": f1s, "auc": aucs, "params": count_params(build_model(kind, c["in_ch"], "cls"))}
        print(f"  {kind}: F1={np.mean(f1s):.3f}+-{np.std(f1s):.3f} ({len(SEEDS)} seeds)", flush=True)

    # Random forest per-seed
    Xtr = flat(np.concatenate([c["train"][0], c["val"][0]]))
    ytr = np.concatenate([c["train"][1], c["val"][1]]).astype(int)
    rf_f1 = []
    for s in SEEDS:
        clf = RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=-1).fit(Xtr, ytr)
        rf_f1.append(cls_metrics(yte, clf.predict_proba(flat(Xte))[:, 1])["f1"])
    print(f"  randomforest: F1={np.mean(rf_f1):.3f}+-{np.std(rf_f1):.3f}", flush=True)

    # Sanity check: gate hard-fixed to Light
    fl_f1, fl_auc = deep_f1_auc(c, "gated", Xte, yte, SANITY_SEEDS, fixed_channel=LIGHT_IDX)
    print(f"  gated_fixed_light: F1={np.mean(fl_f1):.3f}+-{np.std(fl_f1):.3f} AUC={np.mean(fl_auc):.3f}", flush=True)

    # ---- pairwise significance with correction ----
    arr = {k: np.array(per[k]["f1"], float) for k in per}
    arr["randomforest"] = np.array(rf_f1, float)
    comps = [
        ("transformer_vs_cnn", "transformer", "cnn"),
        ("hybrid_vs_cnn", "hybrid", "cnn"),
        ("hybrid_vs_transformer", "hybrid", "transformer"),
        ("gated_vs_hybrid", "gated", "hybrid"),
        ("hybrid_vs_randomforest", "hybrid", "randomforest"),
        ("transformer_vs_randomforest", "transformer", "randomforest"),
    ]
    raw_t, raw_w, deltas, names = [], [], [], []
    for name, a, b in comps:
        t, pt = ttest_rel(arr[a], arr[b])
        try:
            _, pw = wilcoxon(arr[a], arr[b]) if np.any(arr[a] - arr[b] != 0) else (0, 1.0)
        except Exception:
            pw = None
        raw_t.append(float(pt)); raw_w.append(float(pw) if pw is not None else np.nan)
        deltas.append(float(arr[a].mean() - arr[b].mean())); names.append(name)
    holm_t = holm(raw_t)
    bh_t = false_discovery_control(raw_t, method="bh")

    sig = {}
    for i, name in enumerate(names):
        sig[name] = {"delta": deltas[i], "t_p": raw_t[i], "wilcoxon_p": raw_w[i],
                     "holm_p": float(holm_t[i]), "bh_p": float(bh_t[i])}

    # min achievable two-sided Wilcoxon p for this n (structural floor)
    n = len(SEEDS)
    wilcoxon_floor = 2.0 / (2 ** n)

    R = {
        "n_seeds": n, "wilcoxon_floor": wilcoxon_floor,
        "perseed": per, "rf_f1": rf_f1,
        "gated_learned_f1": float(np.mean(arr["gated"])), "gated_learned_f1_std": float(np.std(arr["gated"])),
        "gated_fixed_light": {"f1_mean": float(np.mean(fl_f1)), "f1_std": float(np.std(fl_f1)),
                              "auc_mean": float(np.mean(fl_auc))},
        "sig": sig,
    }
    json.dump(R, open(os.path.join(RES, "results3.json"), "w"), indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s. Wilcoxon floor (n={n}) = {wilcoxon_floor:.5f}", flush=True)
    print("gated_vs_hybrid Holm p =", sig["gated_vs_hybrid"]["holm_p"], flush=True)


if __name__ == "__main__":
    main()
