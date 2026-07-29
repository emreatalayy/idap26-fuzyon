"""UGF+ ablation: does corruption-augmented evidential training close the noise/drift gap?

Compares UGF (modality-dropout training only) vs UGF+ (dropout + noise/stuck/drift
augmentation) under the same clean/faulty test protocol on Candanedo.
-> results_ugf_aug.json
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from common import set_seed, cls_metrics
from run_ugf import train_ugf, ugf_predict, corrupt
from models import EvidentialModalityFusion, count_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MODS = D.CAND_MODS
LIGHT = MODS.index("Light")
CORR = ["dropout", "noise", "stuck", "drift"]


def agg(ms):
    return {k + "_mean": float(np.nanmean([m[k] for m in ms])) for k in ms[0]} | \
           {k + "_std": float(np.nanstd([m[k] for m in ms])) for k in ms[0]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=12)
    args = ap.parse_args(); SEEDS = list(range(args.seeds))
    t0 = time.time()
    spec = D.candanedo_task(MODS)
    Xte, yte = spec["tests"]["datatest2"]
    R = {"seeds": SEEDS, "modalities": MODS}
    variants = {"ugf": False, "ugf_aug": True}
    clean = {k: [] for k in variants}
    robust = {k: {c: [] for c in CORR} for k in variants}
    unc = {k: {c: [] for c in ["clean"] + CORR} for k in variants}

    for s in SEEDS:
        rng = np.random.default_rng(s)
        for name, aug in variants.items():
            m = train_ugf(spec, s, aug=aug)
            p, u = ugf_predict(m, Xte)
            clean[name].append(cls_metrics(yte, p))
            unc[name]["clean"].append(u.mean(0).tolist())
            for c in CORR:
                Xc = corrupt(Xte, LIGHT, c, rng)
                pc, uc = ugf_predict(m, Xc)
                robust[name][c].append(cls_metrics(yte, pc))
                unc[name][c].append(uc.mean(0).tolist())
        print(f"  seed {s} done ({time.time()-t0:.0f}s)", flush=True)

    R["clean"] = {k: agg(v) for k, v in clean.items()}
    R["robust"] = {k: {c: agg(v[c]) for c in CORR} for k, v in robust.items()}
    R["uncertainty"] = {k: {c: np.mean(v, axis=0).tolist() for c, v in d.items()} for k, d in unc.items()}
    R["params"] = count_params(EvidentialModalityFusion(spec["in_ch"], 2))
    json.dump(R, open(os.path.join(RES, "results_ugf_aug.json"), "w"), indent=2)

    print(f"\nDONE in {time.time()-t0:.0f}s")
    for k in variants:
        print(f"  {k:8s} clean F1={R['clean'][k]['f1_mean']:.3f} | " +
              " ".join(f"{c}={R['robust'][k][c]['f1_mean']:.3f}" for c in CORR))
    for k in variants:
        print(f"  {k:8s} u(clean)  ", [round(x, 3) for x in R["uncertainty"][k]["clean"]])
        print(f"  {k:8s} u(noise)  ", [round(x, 3) for x in R["uncertainty"][k]["noise"]])


if __name__ == "__main__":
    main()
