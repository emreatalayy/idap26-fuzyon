"""UGF experiments -> results_ugf.json

(1) Uncertainty-Gated Fusion (evidential) vs plain fusion / gated / CNN / RF, clean.
(2) Sensor-failure robustness: corrupt one modality at test time, measure degradation.
(3) XAI faithfulness: do explanation-derived modality rankings match the ablation
    ground-truth ranking? (Spearman/Kendall vs single-modality F1 from results.json)
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as D
from models import build_model, EvidentialModalityFusion, evidential_loss, count_params
from common import set_seed, train_model, predict, cls_metrics, DEVICE
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import spearmanr, kendalltau

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MODS = D.CAND_MODS                      # Temperature, Humidity, Light, CO2, HumidityRatio
LIGHT = MODS.index("Light")


# ---------------------------------------------------------------- corruptions
def corrupt(X, gidx, kind, rng):
    """Return a copy of X with modality `gidx` corrupted (z-scored space).

    `gidx` may be a single channel index or a list of channel indices (a modality
    group with several sensor nodes); it is normalized to a list so all faults act
    on the whole modality.
    """
    Z = X.copy()
    if kind == "clean":
        return Z
    g = np.atleast_1d(gidx)
    if kind == "dropout":          # dead sensor -> reads the training mean (0 in z-space)
        Z[:, :, g] = 0.0
    elif kind == "noise":          # heavy additive noise
        Z[:, :, g] += rng.normal(0, 2.0, size=Z[:, :, g].shape)
    elif kind == "stuck":          # stuck-at: freeze first sample across the window
        Z[:, :, g] = Z[:, :1, g]
    elif kind == "drift":          # slow calibration drift
        L = Z.shape[1]
        ramp = np.linspace(0, 3.0, L).reshape(1, L, 1)
        Z[:, :, g] += ramp
    return Z


# ---------------------------------------------------------------- UGF training
def _aug_corrupt_batch(xb, groups, p, gen):
    """Corruption-augmented training: apply a random fault to a random modality group.

    Plain modality dropout only teaches the model about *absent* inputs; real sensors
    also fail while still producing values (noise, stuck-at, drift). Exposing the
    evidential heads to those faults teaches them to emit LOW evidence for a
    *present but untrustworthy* modality, not just for a missing one.
    """
    B = len(xb)
    hit = torch.rand(B, generator=gen) < p
    rows = hit.nonzero(as_tuple=True)[0]
    if len(rows) == 0:
        return xb
    gi = torch.randint(len(groups), (len(rows),), generator=gen)
    kind = torch.randint(4, (len(rows),), generator=gen)   # 0 zero,1 noise,2 stuck,3 drift
    L = xb.shape[1]
    ramp = torch.linspace(0, 3.0, L).view(1, L, 1)
    for j, r in enumerate(rows):
        g = torch.tensor(groups[gi[j]])
        k = int(kind[j])
        if k == 0:
            xb[r][:, g] = 0.0
        elif k == 1:
            xb[r][:, g] += torch.randn(L, len(g), generator=gen) * 2.0
        elif k == 2:
            xb[r][:, g] = xb[r][0, g].expand(L, len(g))
        else:
            xb[r][:, g] += ramp[0].expand(L, len(g))
    return xb


def train_ugf(spec, seed, epochs=60, batch=256, mod_dropout=0.3, lam_max=0.5, aug=False,
              aug_fn=None):
    # aug_fn lets a caller swap in a different corruption schedule while reusing this
    # exact training loop. Default is _aug_corrupt_batch, i.e. unchanged behaviour.
    set_seed(seed)
    Xtr, ytr = spec["train"]; Xva, yva = spec["val"]
    C = spec["in_ch"]
    # modality grouping: datasets may define multi-channel modalities (e.g. 4 light nodes)
    groups = spec.get("groups") or [[c] for c in range(C)]
    gen = torch.Generator().manual_seed(seed)
    model = EvidentialModalityFusion(C, n_classes=2, modality_groups=groups).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr).long()
    Xva_t = torch.tensor(Xva); yva_t = torch.tensor(yva).long()
    n = len(Xtr_t); best = float("inf"); best_state = None; bad = 0
    for ep in range(epochs):
        lam = lam_max * min(1.0, ep / max(1, epochs * 0.5))   # annealed KL
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb = Xtr_t[idx].clone()
            if aug:
                # corruption-augmented: absent OR present-but-faulty modalities
                xb = (aug_fn or _aug_corrupt_batch)(xb, groups, mod_dropout, gen)
            elif mod_dropout > 0:
                # modality dropout (whole groups): teach the model to emit LOW evidence
                # when a modality is missing -> graceful degradation at test time
                drop = torch.rand(len(xb), len(groups)) < mod_dropout
                for gi, g in enumerate(groups):
                    rows = drop[:, gi].nonzero(as_tuple=True)[0]
                    if len(rows):
                        xb[rows[:, None], :, torch.tensor(g)[None, :]] = 0.0
            opt.zero_grad()
            ev = model(xb)
            loss = evidential_loss(ev, F.one_hot(ytr_t[idx], 2).float(), lam)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vloss = evidential_loss(model(Xva_t), F.one_hot(yva_t, 2).float(), lam).item()
        if vloss < best - 1e-5:
            best, best_state, bad = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 12: break
    if best_state: model.load_state_dict(best_state)
    return model


@torch.no_grad()
def ugf_predict(model, X):
    model.eval()
    ev = model(torch.tensor(X, dtype=torch.float32))
    alpha = ev + 1.0
    p = (alpha / alpha.sum(1, keepdim=True))[:, 1]
    u = model.modality_uncertainty()          # [B, M]
    return p.cpu().numpy(), (u.cpu().numpy() if u is not None else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args(); SEEDS = list(range(args.seeds))
    t0 = time.time()
    spec = D.candanedo_task(MODS)
    Xte, yte = spec["tests"]["datatest2"]
    R = {"seeds": SEEDS, "modalities": MODS}

    # ---------- classical + deep baselines (trained once per seed) ----------
    print("training models...", flush=True)
    per = {k: {"clean": []} for k in ["hybrid", "gated", "ugf", "rf"]}
    corr_kinds = ["dropout", "noise", "stuck", "drift"]
    robust = {k: {c: [] for c in corr_kinds} for k in ["hybrid", "gated", "ugf", "rf", "light_only"]}
    ugf_unc = {c: [] for c in ["clean"] + corr_kinds}
    perm_imp = []          # permutation importance (hybrid) per seed
    ugf_imp = []           # UGF inverse-uncertainty importance per seed

    Xtr_f = np.concatenate([spec["train"][0], spec["val"][0]]).reshape(
        len(spec["train"][0]) + len(spec["val"][0]), -1)
    ytr_f = np.concatenate([spec["train"][1], spec["val"][1]]).astype(int)

    # Light-only spec for the single-sensor robustness reference
    spec_light = D.candanedo_task(["Light"])
    Xte_l, yte_l = spec_light["tests"]["datatest2"]

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        # deep baselines
        set_seed(seed)
        hyb = train_model(build_model("hybrid", spec["in_ch"], "cls"), *spec["train"], *spec["val"],
                          task="cls", epochs=80, batch=256, pos_weight=spec.get("pos_weight"))
        set_seed(seed)
        gat = train_model(build_model("gated", spec["in_ch"], "cls"), *spec["train"], *spec["val"],
                          task="cls", epochs=80, batch=256, pos_weight=spec.get("pos_weight"))
        ugf = train_ugf(spec, seed)
        rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1).fit(Xtr_f, ytr_f)
        set_seed(seed)
        lit = train_model(build_model("hybrid", 1, "cls"), *spec_light["train"], *spec_light["val"],
                          task="cls", epochs=80, batch=256, pos_weight=spec_light.get("pos_weight"))

        # ---- clean ----
        per["hybrid"]["clean"].append(cls_metrics(yte, predict(hyb, Xte, "cls")))
        per["gated"]["clean"].append(cls_metrics(yte, predict(gat, Xte, "cls")))
        p_u, u_clean = ugf_predict(ugf, Xte)
        per["ugf"]["clean"].append(cls_metrics(yte, p_u))
        per["rf"]["clean"].append(cls_metrics(yte, rf.predict_proba(Xte.reshape(len(Xte), -1))[:, 1]))
        ugf_unc["clean"].append(u_clean.mean(0).tolist())
        ugf_imp.append((1.0 / u_clean.mean(0)).tolist())

        # ---- robustness: corrupt the DOMINANT modality (Light) ----
        for c in corr_kinds:
            Xc = corrupt(Xte, LIGHT, c, rng)
            robust["hybrid"][c].append(cls_metrics(yte, predict(hyb, Xc, "cls")))
            robust["gated"][c].append(cls_metrics(yte, predict(gat, Xc, "cls")))
            pc, uc = ugf_predict(ugf, Xc)
            robust["ugf"][c].append(cls_metrics(yte, pc))
            ugf_unc[c].append(uc.mean(0).tolist())
            robust["rf"][c].append(cls_metrics(yte, rf.predict_proba(Xc.reshape(len(Xc), -1))[:, 1]))
            Xl = corrupt(Xte_l, 0, c, rng)
            robust["light_only"][c].append(cls_metrics(yte_l, predict(lit, Xl, "cls")))

        # ---- permutation importance on the plain-fusion hybrid ----
        base = cls_metrics(yte, predict(hyb, Xte, "cls"))["f1"]
        imp = []
        for m in range(spec["in_ch"]):
            Xp = Xte.copy()
            Xp[:, :, m] = Xp[rng.permutation(len(Xp)), :, m]
            imp.append(base - cls_metrics(yte, predict(hyb, Xp, "cls"))["f1"])
        perm_imp.append(imp)
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)", flush=True)

    def agg(ms):
        return {k + "_mean": float(np.nanmean([m[k] for m in ms])) for k in ms[0]} | \
               {k + "_std": float(np.nanstd([m[k] for m in ms])) for k in ms[0]}

    R["clean"] = {k: agg(v["clean"]) for k, v in per.items()}
    R["robust"] = {k: {c: agg(v[c]) for c in corr_kinds} for k, v in robust.items()}
    R["clean_raw_f1"] = {k: [m["f1"] for m in v["clean"]] for k, v in per.items()}
    R["robust_raw_f1"] = {k: {c: [m["f1"] for m in v[c]] for c in corr_kinds} for k, v in robust.items()}
    R["ugf_uncertainty"] = {c: np.mean(v, axis=0).tolist() for c, v in ugf_unc.items()}
    R["perm_importance"] = np.mean(perm_imp, axis=0).tolist()
    R["ugf_importance"] = np.mean(ugf_imp, axis=0).tolist()
    R["ugf_params"] = count_params(EvidentialModalityFusion(spec["in_ch"], 2))

    # ---------- XAI faithfulness vs ablation ground truth ----------
    gt = []
    r1 = json.load(open(os.path.join(RES, "results.json")))
    for m in MODS:
        gt.append(r1["C1"][f"arch:hybrid|mods:{m}"]["datatest2"]["f1_mean"])
    R["gt_ablation_f1"] = gt
    R["faithfulness"] = {}
    for name, vec in [("permutation", R["perm_importance"]), ("ugf_inverse_uncertainty", R["ugf_importance"])]:
        rho, p1 = spearmanr(gt, vec); tau, p2 = kendalltau(gt, vec)
        R["faithfulness"][name] = {"spearman": float(rho), "spearman_p": float(p1),
                                   "kendall": float(tau), "kendall_p": float(p2),
                                   "top1_hit": bool(int(np.argmax(vec)) == int(np.argmax(gt)))}

    json.dump(R, open(os.path.join(RES, "results_ugf.json"), "w"), indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s")
    for k in R["clean"]:
        print(f"  clean {k:8s} F1={R['clean'][k]['f1_mean']:.3f}")
    print("  robustness (Light corrupted), F1:")
    for k in R["robust"]:
        print(f"    {k:11s} " + " ".join(f"{c}={R['robust'][k][c]['f1_mean']:.3f}" for c in corr_kinds))
    print("  UGF mean uncertainty per modality (clean):",
          [round(x, 3) for x in R["ugf_uncertainty"]["clean"]])
    print("  UGF uncertainty (Light dropout):",
          [round(x, 3) for x in R["ugf_uncertainty"]["dropout"]])
    print("  faithfulness:", json.dumps(R["faithfulness"], indent=2))


if __name__ == "__main__":
    main()
