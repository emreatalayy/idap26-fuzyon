"""UCI-864 counterpart of run_control.py: plain fusion trained with the identical
modality-dropout augmentation as UGF, isolating augmentation from architecture on the
second, independent benchmark (the Candanedo-only control was flagged as a limitation).

-> results_control_uci.json
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from models import build_model
from common import set_seed, predict, cls_metrics, DEVICE
from run_ugf import corrupt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MODS = ["temp", "light", "sound", "co2", "pir"]
CORR = ["dropout", "noise", "stuck", "drift"]
SEEDS = list(range(12))


def train_hybrid_dropout(spec, seed, epochs=80, batch=256, mod_dropout=0.3, patience=12):
    set_seed(seed)
    Xtr, ytr = spec["train"]; Xva, yva = spec["val"]
    groups = spec.get("groups") or [[c] for c in range(spec["in_ch"])]
    model = build_model("hybrid", spec["in_ch"], "cls").to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pw = torch.tensor([spec["pos_weight"]], dtype=torch.float32) if spec.get("pos_weight") else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32); ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32); yva_t = torch.tensor(yva, dtype=torch.float32)
    n = len(Xtr_t); best_val = float("inf"); best_state = None; bad = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb = Xtr_t[idx].clone()
            drop = torch.rand(len(xb), len(groups)) < mod_dropout
            for gi, g in enumerate(groups):
                rows = drop[:, gi].nonzero(as_tuple=True)[0]
                if len(rows):
                    xb[rows[:, None], :, torch.tensor(g)[None, :]] = 0.0
            opt.zero_grad()
            out = model(xb).squeeze(-1)
            loss = loss_fn(out, ytr_t[idx])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xva_t).squeeze(-1), yva_t).item()
        if vloss < best_val - 1e-5:
            best_val, best_state, bad = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def agg(ms):
    return {k + "_mean": float(np.nanmean([m[k] for m in ms])) for k in ms[0]} | \
           {k + "_std": float(np.nanstd([m[k] for m in ms])) for k in ms[0]}


def main():
    t0 = time.time()
    full = D.uci864_task(MODS)
    Xte, yte = full["tests"]["uci_test"]
    gidx = full["groups"][MODS.index("pir")]
    R = {"seeds": SEEDS, "modalities": MODS, "note": "plain fusion (Hybrid) trained with the same "
         "modality-dropout augmentation as UGF (mod_dropout=0.3) on UCI-864; isolates augmentation "
         "from architecture on the second benchmark."}

    clean, robust = [], {c: [] for c in CORR}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        m = train_hybrid_dropout(full, seed)
        clean.append(cls_metrics(yte, predict(m, Xte, "cls")))
        for c in CORR:
            Xc = corrupt(Xte, gidx, c, rng)
            robust[c].append(cls_metrics(yte, predict(m, Xc, "cls")))
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)", flush=True)

    R["clean"] = agg(clean)
    R["robust"] = {c: agg(v) for c, v in robust.items()}
    R["clean_raw_f1"] = [m["f1"] for m in clean]
    R["robust_raw_f1"] = {c: [m["f1"] for m in v] for c, v in robust.items()}
    json.dump(R, open(os.path.join(RES, "results_control_uci.json"), "w"), indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s")
    print("  clean F1:", R["clean"]["f1_mean"])
    for c in CORR:
        print(f"  {c:8s} F1={R['robust'][c]['f1_mean']:.3f}")


if __name__ == "__main__":
    main()
