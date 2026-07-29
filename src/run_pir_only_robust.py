"""Reviewer-requested addition: a 'best single modality' (PIR-only) row for the
UCI-864 robustness table, mirroring the Candanedo 'Light-only' row already present
in run_ugf.py. Clean numbers already exist in results_ugf_uci.json['ablation']['pir'];
this adds the missing fault-robustness numbers for that same single-sensor model.

-> results_pir_only_robust.json
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from models import build_model
from common import set_seed, train_model, predict, cls_metrics
from run_ugf import corrupt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CORR = ["dropout", "noise", "stuck", "drift"]
SEEDS = list(range(12))


def agg(ms):
    return {k + "_mean": float(np.nanmean([m[k] for m in ms])) for k in ms[0]} | \
           {k + "_std": float(np.nanstd([m[k] for m in ms])) for k in ms[0]}


def main():
    t0 = time.time()
    sp = D.uci864_task(["pir"])
    Xte, yte = sp["tests"]["uci_test"]
    gidx = sp["groups"][0]   # both PIR channels

    clean, robust = [], {c: [] for c in CORR}
    for s in SEEDS:
        rng = np.random.default_rng(s)
        set_seed(s)
        mod = train_model(build_model("hybrid", sp["in_ch"], "cls"), *sp["train"], *sp["val"],
                          task="cls", epochs=80, batch=256, pos_weight=sp.get("pos_weight"))
        clean.append(cls_metrics(yte, predict(mod, Xte, "cls")))
        for c in CORR:
            Xc = corrupt(Xte, gidx, c, rng)
            robust[c].append(cls_metrics(yte, predict(mod, Xc, "cls")))
        print(f"  seed {s} done ({time.time()-t0:.0f}s)", flush=True)

    R = {"seeds": SEEDS, "clean": agg(clean), "robust": {c: agg(v) for c, v in robust.items()}}
    json.dump(R, open(os.path.join(RES, "results_pir_only_robust.json"), "w"), indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s")
    print("  clean F1:", R["clean"]["f1_mean"])
    for c in CORR:
        print(f"  {c:8s} F1={R['robust'][c]['f1_mean']:.3f}")


if __name__ == "__main__":
    main()
