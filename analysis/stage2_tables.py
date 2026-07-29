"""Stage 2 report: does the per-modality signal survive without modality dropout,
and does a non-evidential late-fusion baseline match it?

Reads stage1_raw.json (ugf, plain_fusion, plain_dropout, random_forest) and
stage2_out/stage1_raw.json (ugf_nodrop, lf_avg) and reports them side by side.
Signal column: u_m = K/S_m for the evidential models, per-modality predictive
entropy in bits for lf_avg -- both on [0, 1], so the 0.25 criterion is comparable.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

import stage1_analysis as S

OUT = Path(__file__).resolve().parent / "out"  # <repo>/kod/analysis/out
RAW = json.loads((OUT / "stage1_raw.json").read_text())
for extra in ["stage2_out", "stage3_out", "stage4_out"]:
    f = OUT / extra / "stage1_raw.json"
    if f.exists():
        RAW += json.loads(f.read_text())
# models exposing a per-modality signal; grouped by augmentation for readability
# 2 x 4 grid: {UGF, LF-avg} x {none, dropout, aug, aug-matched}
ARMS = [("none", "ugf_nodrop", "lf_avg"), ("dropout", "ugf", "lf_avg_drop"),
        ("aug", "ugf_aug", "lf_avg_aug"), ("augm", "ugf_augm", "lf_avg_augm")]
SIGNAL = [m for _, a, b in ARMS for m in (a, b)]
ALL = SIGNAL + ["plain_fusion", "plain_dropout", "random_forest"]
NONCLEAN = [f for f in S.FAULTS if f != "clean"]
lines = []


def emit(s=""):
    print(s, flush=True)
    lines.append(s)


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f}+-{v.std():.3f}"


def sel(**kw):
    return [r for r in RAW if all(r.get(k) == v for k, v in kw.items())]


# ---------------------------------------------------------------- clean / calibration
emit("## Stage 2 -- temiz basarim ve kalibrasyon")
for ds in ["candanedo", "uci864"]:
    for m in ALL:
        rows = sel(kind="calibration", ds=ds, model=m)
        if not rows:
            continue
        emit(f"[{ds}] [{m:14s}] threshold={ms([r['threshold'] for r in rows])} "
             f"f1@0.5={ms([r['f1_at_0p5'] for r in rows])} "
             f"f1_cal={ms([r['f1_calibrated'] for r in rows])} "
             f"auc={ms([r['auc'] for r in rows])}")

# ---------------------------------------------------------------- Table VI
emit()
emit("## Stage 2 -- Tablo VI (kalibre esik, dominant modalite bozuk)")
for ds in ["candanedo", "uci864"]:
    dom = S.SPECS[ds].dominant
    for m in ALL:
        cal = sel(kind="calibration", ds=ds, model=m)
        if not cal:
            continue
        cells = {"clean": ms([r["f1_calibrated"] for r in cal])}
        for f in NONCLEAN:
            cells[f] = ms([r["f1"] for r in sel(kind="sweep", ds=ds, model=m,
                                                modality=dom, fault=f)])
        emit(f"[{ds}] [{m:14s}] " + " ".join(f"{k}={v}" for k, v in cells.items()))
    emit(f"  (bozulan: {dom})")

# ---------------------------------------------------------------- headline
emit()
emit("## Stage 2 -- per-modalite sinyal, hasar takibi ve tespit")
emit(f"{'ds':10s} {'model':12s} {'rho(dS,hasar)':>14s} {'p':>7s} {'AUROC':>7s} "
     f"{'>0.25':>7s} {'dS<0':>7s} {'dS(dead)':>9s} {'dS(off3)':>9s}")
out = []
for ds in ["candanedo", "uci864"]:
    for m in SIGNAL:
        rows = [r for r in sel(kind="sweep", ds=ds, model=m) if "delta_u_faulted" in r]
        if not rows:
            continue
        # rho is computed over the 35 modality x fault CELL MEANS, not over the
        # 420 per-seed rows: those 420 are not independent (12 seeds share one
        # fixed test split), so a p-value on them is anti-conservative.
        cells, dmg_cells = {}, {}
        for r in rows:
            key = (r["modality"], r["fault"])
            cells.setdefault(key, []).append(r["delta_u_faulted"])
            dmg_cells.setdefault(key, []).append(-r["delta_f1"])
        keys = sorted(cells)
        cm = {k: float(np.mean(cells[k])) for k in keys}
        dS = np.array([cm[k] for k in keys])
        dmg = np.array([float(np.mean(dmg_cells[k])) for k in keys])
        rho = S.spearman_tie_aware(dS, dmg)
        p = stats.spearmanr(dS, dmg).pvalue
        dead = np.mean([v for k, v in cm.items() if k[1] == "dead"])
        off3 = np.mean([v for k, v in cm.items() if k[1] == "offset3"])
        auroc = np.mean([r["roc_auroc"] for r in rows])
        emit(f"{ds:10s} {m:12s} {rho:+14.3f} {p:7.4f} {auroc:7.3f} "
             f"{sum(1 for v in cm.values() if v > 0.25):4d}/{len(cm):<2d} "
             f"{sum(1 for v in cm.values() if v < 0):4d}/{len(cm):<2d} "
             f"{dead:+9.4f} {off3:+9.4f}")
        out.append({"ds": ds, "model": m, "rho": rho, "p": float(p), "auroc": float(auroc),
                    "detected": sum(1 for v in cm.values() if v > 0.25),
                    "negative": sum(1 for v in cm.values() if v < 0), "n_cells": len(cm),
                    "dead_mean": float(dead), "offset3_mean": float(off3),
                    "max_intact": max(r["max_delta_u_intact"] for r in rows)})
    emit()

emit("dS = Delta sinyal: u_m (ugf, ugf_nodrop) veya predictive entropy/bit (lf_avg).")
emit("dS(dead)/dS(off3) = 5 modalite ortalamasi, o fault icin.")

# ---------------------------------------------------------------- dropout artifact test
emit()
emit("## Augmentasyon x mimari: fault basina dS")
emit("   kol -> (UGF, LF-avg): " + " | ".join(f"{a}=({b},{c})" for a, b, c in ARMS))
for ds in ["candanedo", "uci864"]:
    emit(f"[{ds}]")
    emit("   " + f"{'fault':9s}" + "".join(f"{m:>13s}" for m in SIGNAL))
    for f in NONCLEAN:
        vals = []
        for m in SIGNAL:
            rr = [r["delta_u_faulted"] for r in sel(kind="sweep", ds=ds, model=m, fault=f)
                  if "delta_u_faulted" in r]
            vals.append(np.mean(rr) if rr else float("nan"))
        emit(f"   {f:9s}" + "".join(f"{v:+13.4f}" for v in vals))

emit()
emit("## Intact-head kontrolu (Stage 2 modelleri)")
for ds in ["candanedo", "uci864"]:
    for m in SIGNAL:
        rows = [r for r in sel(kind="sweep", ds=ds, model=m) if "max_delta_u_intact" in r]
        if rows:
            emit(f"   {ds:10s} {m:12s} max |dS| intact = "
                 f"{max(r['max_delta_u_intact'] for r in rows):.2e}")

(OUT / "stage2_report.json").write_text(json.dumps(out, indent=2))
(OUT / "stage2_report.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nwrote stage2_report.json / stage2_report.txt")
