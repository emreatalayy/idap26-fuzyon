"""Stage 1 reporting: turns stage1_raw.json into the report blocks.

Adds the three quantities the sweep does not persist:
  * absolute per-modality u (raw file stores only delta_u)   -> Table VII
  * per-sample statistical-detector ROC                      -> 1.5 / 1.6
  * permutation importance on plain+dropout                  -> Table IX

Inference only; no training. Writes stage1_report.json / stage1_report.txt.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

import stage1_analysis as S

HERE = Path(__file__).resolve().parent        # <repo>/kod/analysis
ROOT = HERE.parents[1]                        # <repo>
OUT = HERE / "out"
RAW = json.loads((OUT / "stage1_raw.json").read_text())
MODELS = ["ugf", "plain_fusion", "plain_dropout", "random_forest"]
DATASETS = ["candanedo", "uci864"]
NONCLEAN = [f for f in S.FAULTS if f != "clean"]
DET_FOR = {"dead": "dead", "noise": "noise", "stuck": "stuck", "drift": "drift",
           "offset1": "offset", "offset2": "offset", "offset3": "offset"}

out, lines = {}, []


def emit(s=""):
    print(s, flush=True)
    lines.append(s)


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f}+-{v.std():.3f}"


# =============================================================================
# 1.1 threshold calibration
# =============================================================================
emit("## Esik kalibrasyonu")
out["calibration"] = []
for ds in DATASETS:
    for m in MODELS:
        rows = [r for r in RAW if r["kind"] == "calibration" and r["ds"] == ds
                and r["model"] == m]
        rec = {"ds": ds, "model": m, "n_seeds": len(rows),
               "threshold": ms([r["threshold"] for r in rows]),
               "f1_at_0.5": ms([r["f1_at_0p5"] for r in rows]),
               "f1_calibrated": ms([r["f1_calibrated"] for r in rows]),
               "auc": ms([r["auc"] for r in rows])}
        out["calibration"].append(rec)
        emit(f"[{ds}] [{m}] threshold={rec['threshold']} "
             f"f1@0.5={rec['f1_at_0.5']} f1_calibrated={rec['f1_calibrated']} "
             f"auc={rec['auc']}")

# =============================================================================
# 1.2 / Table VI -- dominant modality faulted, calibrated threshold held fixed
# =============================================================================
for metric, title in [("f1", "Tablo VI -- fault robustness (kalibre esik, F1 mean+-std, 12 seed)"),
                      ("auc", "Tablo VI-AUC -- ayni hucreler")]:
    emit()
    emit(f"## {title}")
    out[f"table6_{metric}"] = []
    for ds in DATASETS:
        dom = S.SPECS[ds].dominant
        for m in MODELS:
            cal = [r for r in RAW if r["kind"] == "calibration" and r["ds"] == ds
                   and r["model"] == m]
            clean = [r["f1_calibrated" if metric == "f1" else "auc"] for r in cal]
            cells = {"clean": ms(clean)}
            for f in NONCLEAN:
                v = [r[metric] for r in RAW if r["kind"] == "sweep" and r["ds"] == ds
                     and r["model"] == m and r["modality"] == dom and r["fault"] == f]
                cells[f] = ms(v)
            out[f"table6_{metric}"].append({"ds": ds, "model": m,
                                            "faulted_modality": dom, **cells})
            emit(f"[{ds}] [{m}] " + " ".join(f"{k}={v}" for k, v in cells.items()))
    emit(f"  (faulted modality: candanedo={S.SPECS['candanedo'].dominant}, "
         f"uci864={S.SPECS['uci864'].dominant})")

# =============================================================================
# recompute absolute u (Table VII) -- raw file keeps only the delta
# =============================================================================
U_CLEAN = {}
for ds in DATASETS:
    Xte, _ = S.load_split(ds, "test")
    for seed in S.SEEDS:
        U_CLEAN[(ds, seed)] = S.per_modality_uncertainty(
            S.load_model("ugf", ds, seed), Xte).mean(0)

emit()
emit("## Tablo VII -- faulted modalitenin u ve Delta-u (5 ondalik)")
out["table7"] = []
for ds in DATASETS:
    spec = S.SPECS[ds]
    mods = list(spec.modalities)
    emit(f"[{ds}]  (u_clean per modality, 12-seed mean)")
    for mi, mod in enumerate(mods):
        u0 = np.mean([U_CLEAN[(ds, s)][mi] for s in S.SEEDS])
        row = [f"{mod:14s} u_clean={u0:.5f}"]
        rec = {"ds": ds, "modality": mod, "u_clean": float(u0)}
        for f in NONCLEAN:
            d = [r["delta_u_faulted"] for r in RAW if r["kind"] == "sweep"
                 and r["ds"] == ds and r["model"] == "ugf"
                 and r["modality"] == mod and r["fault"] == f]
            rec[f"u_{f}"] = float(u0 + np.mean(d))
            rec[f"delta_u_{f}"] = float(np.mean(d))
            row.append(f"{f}: u={u0 + np.mean(d):.5f} du={np.mean(d):+.5f}")
        out["table7"].append(rec)
        emit("   " + row[0])
        for r in row[1:]:
            emit(f"       {r}")

    ug = [r for r in RAW if r["kind"] == "sweep" and r["ds"] == ds
          and r["model"] == "ugf" and "delta_u_faulted" in r]
    cells = {}
    for r in ug:
        cells.setdefault((r["modality"], r["fault"]), []).append(r["delta_u_faulted"])
    cellmean = {k: float(np.mean(v)) for k, v in cells.items()}
    det = sum(1 for v in cellmean.values() if v > 0.25)
    emit(f"   Delta-u>0.25 tespit (hucre ort.): {det}/{len(cellmean)}")
    emit(f"   Delta-u>0.25 tespit (per-seed):   "
         f"{sum(1 for r in ug if r['delta_u_faulted'] > 0.25)}/{len(ug)}")
    emit(f"   ROC AUROC={np.mean([r['roc_auroc'] for r in ug]):.4f} ; "
         f"temiz FPR={np.mean([r['roc_fpr_at_0.25'] for r in ug]):.4f}")
    emit(f"   max |Delta-u| intact head={max(r['max_delta_u_intact'] for r in ug):.2e}")
    emit(f"   Delta-u<0 olan hucre: "
         f"{sum(1 for v in cellmean.values() if v < 0)}/{len(cellmean)}")
    out.setdefault("table7_summary", []).append(
        {"ds": ds, "detected_cells": det, "n_cells": len(cellmean),
         "auroc": float(np.mean([r["roc_auroc"] for r in ug])),
         "clean_fpr": float(np.mean([r["roc_fpr_at_0.25"] for r in ug])),
         "max_intact": max(r["max_delta_u_intact"] for r in ug),
         "negative_cells": sum(1 for v in cellmean.values() if v < 0)})

# =============================================================================
# 1.5 / 1.6 per-modality sweep: does Delta-u track damage?
# =============================================================================
emit()
emit("## Modalite-basina tarama")
out["sweep"] = []
for ds in DATASETS:
    spec = S.SPECS[ds]
    Xte, _ = S.load_split(ds, "test")
    ug = [r for r in RAW if r["kind"] == "sweep" and r["ds"] == ds
          and r["model"] == "ugf" and "delta_u_faulted" in r]
    du = np.array([r["delta_u_faulted"] for r in ug])
    dmg = np.array([-r["delta_f1"] for r in ug])
    rho = S.spearman_tie_aware(du, dmg)
    p = stats.spearmanr(du, dmg).pvalue

    # per-sample statistical detectors, fault-matched, at a 5% clean FPR
    auroc, hit5 = [], []
    for mod, chans in spec.modalities.items():
        for f in NONCLEAN:
            a, h = [], []
            for seed in S.SEEDS:
                Xf = S.inject(Xte, chans, f, S._cell_rng("ugf", seed, mod, f))
                sc_c = S.detector_scores(Xte, chans)[DET_FOR[f]]
                sc_f = S.detector_scores(Xf, chans)[DET_FOR[f]]
                lab = np.r_[np.ones(len(sc_f)), np.zeros(len(sc_c))]
                a.append(roc_auc_score(lab, np.r_[sc_f, sc_c]))
                h.append((sc_f > np.quantile(sc_c, 0.95)).mean())
            auroc.append(np.mean(a))
            hit5.append(np.mean(h))
    auroc, hit5 = np.array(auroc), np.array(hit5)
    dmg_cell = np.array([np.mean([r["delta_f1"] for r in ug
                                  if r["modality"] == mod and r["fault"] == f]) * -1
                         for mod in spec.modalities for f in NONCLEAN])
    du_cell = np.array([np.mean([r["delta_u_faulted"] for r in ug
                                 if r["modality"] == mod and r["fault"] == f])
                        for mod in spec.modalities for f in NONCLEAN])
    rho_det = S.spearman_tie_aware(auroc, dmg_cell)
    rho_du_cell = S.spearman_tie_aware(du_cell, dmg_cell)
    n_det = int((hit5 > 0.5).sum())

    emit(f"[{ds}]  ({len(ug)} per-seed hucre / {len(dmg_cell)} modalite x fault hucresi)")
    emit(f"   Spearman(Delta-u, hasar) per-seed  : rho={rho:+.3f} p={p:.4f}")
    emit(f"   Spearman(Delta-u, hasar) hucre ort.: rho={rho_du_cell:+.3f} "
         f"p={stats.spearmanr(du_cell, dmg_cell).pvalue:.4f}")
    emit(f"   Spearman(dedektor AUROC, hasar)    : rho={rho_det:+.3f} "
         f"p={stats.spearmanr(auroc, dmg_cell).pvalue:.4f}")
    emit(f"   dedektor tespit orani (%5 FPR)     : {n_det}/{len(hit5)} "
         f"; ortalama AUROC={auroc.mean():.3f} ; FPR=0.050 (tasarim)")
    out["sweep"].append({"ds": ds, "rho_du_perseed": rho, "p_du_perseed": float(p),
                         "rho_du_cell": rho_du_cell, "rho_det_cell": rho_det,
                         "det_hits": n_det, "n_cells": len(hit5),
                         "det_mean_auroc": float(auroc.mean())})

# =============================================================================
# Table IX reanalysis
# =============================================================================
emit()
emit("## Tablo IX yeniden analiz")
GT = {"candanedo": json.loads((ROOT / "kod/results/results_ugf.json").read_text())["gt_ablation_f1"],
      "uci864": json.loads((ROOT / "kod/results/results_ugf_uci.json").read_text())["gt_ablation_f1"]}
out["table9"] = []
pool_gt, pool_ugf, pool_perm = [], [], []
for ds in DATASETS:
    spec = S.SPECS[ds]
    Xte, yte = S.load_split(ds, "test")
    gt = np.array(GT[ds])
    rho_ugf, rho_perm, perm_seeds = [], [], []
    for seed in S.SEEDS:
        inv = 1.0 / U_CLEAN[(ds, seed)]
        rho_ugf.append(S.spearman_tie_aware(gt, inv))
        pd_model = S.load_model("plain_dropout", ds, seed)
        base = f1_score(yte, (S.predict_proba(pd_model, Xte) >= 0.5).astype(int),
                        zero_division=0)
        imp = []
        for mod, chans in spec.modalities.items():
            rng = S._cell_rng("plain_dropout", seed, mod, "perm")
            Xp = Xte.copy()
            Xp[:, :, chans] = Xp[rng.permutation(len(Xp))][:, :, chans]
            imp.append(base - f1_score(yte, (S.predict_proba(pd_model, Xp) >= 0.5).astype(int),
                                       zero_division=0))
        perm_seeds.append(imp)
        rho_perm.append(S.spearman_tie_aware(gt, np.array(imp)))
    pool_gt += list(gt)
    pool_ugf += list(1.0 / np.mean([U_CLEAN[(ds, s)] for s in S.SEEDS], axis=0))
    pool_perm += list(np.mean(perm_seeds, axis=0))
    emit(f"[{ds}]")
    emit(f"   rho(UGF 1/u, ablation GT) per-seed : "
         f"{np.mean(rho_ugf):+.3f}+-{np.std(rho_ugf):.3f}  (tie duzeltmeli, n=5)")
    emit(f"   rho(perm.imp plain+dropout, GT)    : "
         f"{np.mean(rho_perm):+.3f}+-{np.std(rho_perm):.3f}")
    out["table9"].append({"ds": ds, "rho_ugf_mean": float(np.mean(rho_ugf)),
                          "rho_ugf_std": float(np.std(rho_ugf)),
                          "rho_perm_mean": float(np.mean(rho_perm)),
                          "rho_perm_std": float(np.std(rho_perm))})

pool_gt, pool_ugf, pool_perm = map(np.array, (pool_gt, pool_ugf, pool_perm))
r_u = S.spearman_tie_aware(pool_gt, pool_ugf)
r_p = S.spearman_tie_aware(pool_gt, pool_perm)
emit(f"   havuzlanmis n={len(pool_gt)} permutasyon testi:")
emit(f"      UGF 1/u          rho={r_u:+.3f} p={S.exact_permutation_p(pool_gt, pool_ugf):.4f}")
emit(f"      perm.imp p+drop  rho={r_p:+.3f} p={S.exact_permutation_p(pool_gt, pool_perm):.4f}")
out["table9_pooled"] = {"n": len(pool_gt), "rho_ugf": r_u, "rho_perm": r_p,
                        "p_ugf": S.exact_permutation_p(pool_gt, pool_ugf),
                        "p_perm": S.exact_permutation_p(pool_gt, pool_perm)}

(OUT / "stage1_report.json").write_text(json.dumps(out, indent=2))
(OUT / "stage1_report.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nwrote stage1_report.json / stage1_report.txt")
