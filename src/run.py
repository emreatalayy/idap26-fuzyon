"""Run all experiments, aggregate over seeds, write results/*.json + results/summary.csv.

Experiments
-----------
C1  Candanedo occupancy   : architecture ablation + modality ablation (F1/AUC/Acc)
S1  Sharjah occupancy proxy: architecture ablation + modality ablation (F1/AUC/Acc)
S2  Sharjah energy regress : architecture ablation + modality ablation (RMSE/MAE Watts)
X1  Cross-dataset {Temp,Hum}: train-A/test-B generalization (F1/AUC)

Usage:  python src/run.py            (full: 5 seeds)
        python src/run.py --smoke    (1 seed, 6 epochs, sanity check)
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from models import build_model
from common import set_seed, train_model, predict, cls_metrics, reg_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)


def cls_baseline(spec):
    """Majority-class predictor per test set (F1/AUC/Acc)."""
    ytr = spec["train"][1]
    maj = 1.0 if ytr.mean() >= 0.5 else 0.0
    out = {}
    for name, (_, yte) in spec["tests"].items():
        prob = np.full(len(yte), maj, dtype=float)
        out[name] = cls_metrics(yte, prob)
    return out


def reg_baseline(spec):
    """Predict the training-median Watt for every test point."""
    ymu, ysd = spec["y_inverse"]
    tr_watt = np.expm1(spec["train"][1] * ysd + ymu)
    med = float(np.median(tr_watt))
    out = {}
    for name in spec["tests"]:
        true_watt = spec["y_watt_test"]
        pred = np.full(len(true_watt), med)
        out[name] = reg_metrics(true_watt, pred)
    return out


def agg(dicts):
    """Aggregate a list of metric dicts -> mean/std per key."""
    out = {}
    keys = dicts[0].keys()
    for k in keys:
        vals = np.array([d[k] for d in dicts], dtype=float)
        out[k + "_mean"] = float(np.nanmean(vals))
        out[k + "_std"] = float(np.nanstd(vals))
    return out


def run_cls(spec, kind, seeds, epochs, batch):
    """Train `kind` on spec, evaluate on every test set. Returns {testname: agg_metrics}."""
    per_test = {name: [] for name in spec["tests"]}
    for seed in seeds:
        set_seed(seed)
        model = build_model(kind, spec["in_ch"], "cls")
        model = train_model(model, *spec["train"], *spec["val"], task="cls",
                            epochs=epochs, batch=batch, pos_weight=spec.get("pos_weight"))
        for name, (Xte, yte) in spec["tests"].items():
            prob = predict(model, Xte, "cls")
            per_test[name].append(cls_metrics(yte, prob))
    return {name: agg(ms) for name, ms in per_test.items()}


def run_reg(spec, kind, seeds, epochs, batch):
    ymu, ysd = spec["y_inverse"]
    per_test = {name: [] for name in spec["tests"]}
    for seed in seeds:
        set_seed(seed)
        model = build_model(kind, spec["in_ch"], "reg")
        model = train_model(model, *spec["train"], *spec["val"], task="reg",
                            epochs=epochs, batch=batch)
        for name in spec["tests"]:
            Xte, _ = spec["tests"][name]
            pz = predict(model, Xte, "reg")
            pred_watt = np.expm1(pz * ysd + ymu)
            true_watt = spec["y_watt_test"]
            per_test[name].append(reg_metrics(true_watt, pred_watt))
    return {name: agg(ms) for name, ms in per_test.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        seeds, epochs = [0], 6
        cand_batch = 256
    else:
        seeds, epochs = list(range(12)), 80
        cand_batch = 256

    t0 = time.time()
    results = {"config": {"seeds": seeds, "epochs": epochs}, "C1": {}, "S1": {}, "S2": {}, "X1": {}}

    # ---------------- C1: Candanedo occupancy ----------------
    print("== C1 Candanedo occupancy ==", flush=True)
    full_mods = D.CAND_MODS
    spec_full = D.candanedo_task(full_mods)
    results["C1"]["baseline:majority"] = cls_baseline(spec_full)
    for kind in ["cnn", "transformer", "hybrid"]:
        r = run_cls(spec_full, kind, seeds, epochs, cand_batch)
        results["C1"][f"arch:{kind}|mods:all"] = r
        print(f"  arch {kind:11s} test2 F1={r['datatest2']['f1_mean']:.3f} AUC={r['datatest2']['auc_mean']:.3f}", flush=True)
    for mod in full_mods:
        spec = D.candanedo_task([mod])
        r = run_cls(spec, "hybrid", seeds, epochs, cand_batch)
        results["C1"][f"arch:hybrid|mods:{mod}"] = r
        print(f"  mod  {mod:13s} test2 F1={r['datatest2']['f1_mean']:.3f} AUC={r['datatest2']['auc_mean']:.3f}", flush=True)

    # ---------------- S1: Sharjah occupancy proxy ----------------
    print("== S1 Sharjah occupancy proxy ==", flush=True)
    results["S1"]["baseline:majority"] = cls_baseline(D.sharjah_occupancy_task(["temp", "hum", "energy"]))
    for kind in ["cnn", "transformer", "hybrid"]:
        spec = D.sharjah_occupancy_task(["temp", "hum", "energy"])
        r = run_cls(spec, kind, seeds, epochs, 64)
        results["S1"][f"arch:{kind}|mods:all"] = r
        print(f"  arch {kind:11s} F1={r['sharjah_test']['f1_mean']:.3f} AUC={r['sharjah_test']['auc_mean']:.3f}", flush=True)
    for mods in [["temp"], ["hum"], ["energy"], ["temp", "hum"]]:
        spec = D.sharjah_occupancy_task(mods)
        r = run_cls(spec, "hybrid", seeds, epochs, 64)
        results["S1"][f"arch:hybrid|mods:{'+'.join(mods)}"] = r
        print(f"  mod  {'+'.join(mods):13s} F1={r['sharjah_test']['f1_mean']:.3f} AUC={r['sharjah_test']['auc_mean']:.3f}", flush=True)

    # ---------------- S2: Sharjah energy regression ----------------
    print("== S2 Sharjah energy regression ==", flush=True)
    results["S2"]["baseline:median"] = reg_baseline(D.sharjah_energy_task(["temp", "hum", "time"]))
    for kind in ["cnn", "transformer", "hybrid"]:
        spec = D.sharjah_energy_task(["temp", "hum", "time"])
        r = run_reg(spec, kind, seeds, epochs, 64)
        results["S2"][f"arch:{kind}|mods:all"] = r
        print(f"  arch {kind:11s} RMSE={r['sharjah_test']['rmse_mean']:.1f} MAE={r['sharjah_test']['mae_mean']:.1f}", flush=True)
    for mods in [["temp"], ["hum"], ["time"], ["temp", "hum"]]:
        spec = D.sharjah_energy_task(mods)
        r = run_reg(spec, "hybrid", seeds, epochs, 64)
        results["S2"][f"arch:hybrid|mods:{'+'.join(mods)}"] = r
        print(f"  mod  {'+'.join(mods):13s} RMSE={r['sharjah_test']['rmse_mean']:.1f} MAE={r['sharjah_test']['mae_mean']:.1f}", flush=True)

    # ---------------- X1: cross-dataset {Temp,Hum} ----------------
    print("== X1 Cross-dataset generalization {Temp,Hum} ==", flush=True)
    cand, shar = D.cross_dataset_th()
    # within-domain references
    r_cc = run_cls(cand, "hybrid", seeds, epochs, cand_batch)
    results["X1"]["train:cand|test:cand(test2)"] = {"t": r_cc["datatest2"]}
    r_ss = run_cls(shar, "hybrid", seeds, epochs, 64)
    results["X1"]["train:shar|test:shar"] = {"t": r_ss["sharjah_test"]}
    # cross: train on candanedo, test on sharjah
    cross_ct, cross_st = [], []
    for seed in seeds:
        set_seed(seed)
        m = build_model("hybrid", 2, "cls")
        m = train_model(m, *cand["train"], *cand["val"], task="cls", epochs=epochs,
                        batch=cand_batch, pos_weight=cand.get("pos_weight"))
        Xte, yte = shar["tests"]["sharjah_test"]
        cross_ct.append(cls_metrics(yte, predict(m, Xte, "cls")))

        set_seed(seed)
        m2 = build_model("hybrid", 2, "cls")
        m2 = train_model(m2, *shar["train"], *shar["val"], task="cls", epochs=epochs,
                         batch=64, pos_weight=shar.get("pos_weight"))
        Xte2, yte2 = cand["tests"]["datatest2"]
        cross_st.append(cls_metrics(yte2, predict(m2, Xte2, "cls")))
    results["X1"]["train:cand|test:shar"] = {"t": agg(cross_ct)}
    results["X1"]["train:shar|test:cand(test2)"] = {"t": agg(cross_st)}
    print(f"  cand->cand F1={r_cc['datatest2']['f1_mean']:.3f}  cand->shar F1={agg(cross_ct)['f1_mean']:.3f}", flush=True)
    print(f"  shar->shar F1={r_ss['sharjah_test']['f1_mean']:.3f}  shar->cand F1={agg(cross_st)['f1_mean']:.3f}", flush=True)

    out = os.path.join(RES, "results_smoke.json" if args.smoke else "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
