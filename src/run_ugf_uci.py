"""UGF on UCI-864 (Room Occupancy Estimation) -> results_ugf_uci.json

Second, independent testbed for the UGF claims: 5 real modality *types*
(temperature, light, sound, CO2, PIR) with several spatially distributed nodes each.
Runs: single-modality ablation (ground truth), clean comparison, sensor-failure
robustness on the dominant modality, and XAI faithfulness.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from models import build_model, EvidentialModalityFusion, count_params
from common import set_seed, train_model, predict, cls_metrics
from run_ugf import train_ugf, ugf_predict, corrupt
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import spearmanr, kendalltau

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MODS = ["temp", "light", "sound", "co2", "pir"]
CORR = ["dropout", "noise", "stuck", "drift"]


def agg(ms):
    return {k + "_mean": float(np.nanmean([m[k] for m in ms])) for k in ms[0]} | \
           {k + "_std": float(np.nanstd([m[k] for m in ms])) for k in ms[0]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=12)
    args = ap.parse_args(); SEEDS = list(range(args.seeds))
    t0 = time.time()
    full = D.uci864_task(MODS)
    groups = full["groups"]
    Xte, yte = full["tests"]["uci_test"]
    R = {"seeds": SEEDS, "modalities": MODS, "groups": groups,
         "split": {"train_n": int(len(full["train"][1])), "val_n": int(len(full["val"][1])),
                   "test_n": int(len(yte)),
                   "train_pos": float(full["train"][1].mean()),
                   "val_pos": float(full["val"][1].mean()), "test_pos": float(yte.mean())}}

    # ---------- single-modality ablation = ground-truth importance ----------
    print("single-modality ablation...", flush=True)
    R["ablation"] = {}
    for m in MODS:
        sp = D.uci864_task([m])
        Xt, yt = sp["tests"]["uci_test"]
        ms = []
        for s in SEEDS:
            set_seed(s)
            mod = train_model(build_model("hybrid", sp["in_ch"], "cls"), *sp["train"], *sp["val"],
                              task="cls", epochs=80, batch=256, pos_weight=sp.get("pos_weight"))
            ms.append(cls_metrics(yt, predict(mod, Xt, "cls")))
        R["ablation"][m] = agg(ms)
        print(f"  {m:6s} F1={R['ablation'][m]['f1_mean']:.3f}", flush=True)
    gt = [R["ablation"][m]["f1_mean"] for m in MODS]
    dom = int(np.argmax(gt)); R["dominant_modality"] = MODS[dom]
    print("  dominant:", MODS[dom], flush=True)

    # ---------- clean + robustness ----------
    print("main comparison...", flush=True)
    clean = {k: [] for k in ["hybrid", "ugf", "rf"]}
    robust = {k: {c: [] for c in CORR} for k in ["hybrid", "ugf", "rf"]}
    unc = {c: [] for c in ["clean"] + CORR}
    perm_imp, ugf_imp = [], []
    Xtr_f = np.concatenate([full["train"][0], full["val"][0]]).reshape(
        len(full["train"][0]) + len(full["val"][0]), -1)
    ytr_f = np.concatenate([full["train"][1], full["val"][1]]).astype(int)
    gidx = groups[dom]

    for s in SEEDS:
        rng = np.random.default_rng(s)
        set_seed(s)
        hyb = train_model(build_model("hybrid", full["in_ch"], "cls"), *full["train"], *full["val"],
                          task="cls", epochs=80, batch=256, pos_weight=full.get("pos_weight"))
        ugf = train_ugf(full, s)            # group-aware evidential fusion
        rf = RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=-1).fit(Xtr_f, ytr_f)

        clean["hybrid"].append(cls_metrics(yte, predict(hyb, Xte, "cls")))
        p_u, u_c = ugf_predict(ugf, Xte)
        clean["ugf"].append(cls_metrics(yte, p_u))
        clean["rf"].append(cls_metrics(yte, rf.predict_proba(Xte.reshape(len(Xte), -1))[:, 1]))
        unc["clean"].append(u_c.mean(0).tolist())
        ugf_imp.append((1.0 / u_c.mean(0)).tolist())

        for c in CORR:
            Xc = corrupt(Xte, gidx, c, rng)
            robust["hybrid"][c].append(cls_metrics(yte, predict(hyb, Xc, "cls")))
            pc, uc = ugf_predict(ugf, Xc)
            robust["ugf"][c].append(cls_metrics(yte, pc))
            unc[c].append(uc.mean(0).tolist())
            robust["rf"][c].append(cls_metrics(yte, rf.predict_proba(Xc.reshape(len(Xc), -1))[:, 1]))

        base = cls_metrics(yte, predict(hyb, Xte, "cls"))["f1"]
        imp = []
        for g in groups:
            Xp = Xte.copy()
            Xp[:, :, g] = Xp[rng.permutation(len(Xp))][:, :, g]
            imp.append(base - cls_metrics(yte, predict(hyb, Xp, "cls"))["f1"])
        perm_imp.append(imp)
        print(f"  seed {s} done ({time.time()-t0:.0f}s)", flush=True)

    R["clean"] = {k: agg(v) for k, v in clean.items()}
    R["robust"] = {k: {c: agg(v[c]) for c in CORR} for k, v in robust.items()}
    R["clean_raw_f1"] = {k: [m["f1"] for m in v] for k, v in clean.items()}
    R["robust_raw_f1"] = {k: {c: [m["f1"] for m in v[c]] for c in CORR} for k, v in robust.items()}
    R["ugf_uncertainty"] = {c: np.mean(v, axis=0).tolist() for c, v in unc.items()}
    R["perm_importance"] = np.mean(perm_imp, axis=0).tolist()
    R["ugf_importance"] = np.mean(ugf_imp, axis=0).tolist()
    R["gt_ablation_f1"] = gt
    R["ugf_params"] = count_params(EvidentialModalityFusion(full["in_ch"], 2, modality_groups=groups))
    R["faithfulness"] = {}
    for name, vec in [("permutation", R["perm_importance"]), ("ugf_inverse_uncertainty", R["ugf_importance"])]:
        rho, p1 = spearmanr(gt, vec); tau, p2 = kendalltau(gt, vec)
        R["faithfulness"][name] = {"spearman": float(rho), "spearman_p": float(p1),
                                   "kendall": float(tau), "kendall_p": float(p2),
                                   "top1_hit": bool(int(np.argmax(vec)) == dom)}

    json.dump(R, open(os.path.join(RES, "results_ugf_uci.json"), "w"), indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s")
    for k in R["clean"]:
        print(f"  clean {k:6s} F1={R['clean'][k]['f1_mean']:.3f}")
    print(f"  robustness ({MODS[dom]} corrupted):")
    for k in R["robust"]:
        print(f"    {k:7s} " + " ".join(f"{c}={R['robust'][k][c]['f1_mean']:.3f}" for c in CORR))
    print("  uncertainty clean :", [round(x, 3) for x in R["ugf_uncertainty"]["clean"]])
    print("  uncertainty dropout:", [round(x, 3) for x in R["ugf_uncertainty"]["dropout"]])
    print("  faithfulness:", json.dumps(R["faithfulness"]))


if __name__ == "__main__":
    main()
