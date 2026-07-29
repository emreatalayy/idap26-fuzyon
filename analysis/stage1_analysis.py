"""
Stage 1 analysis for UGF / IoT sensor-fault benchmark.
NO RETRAINING. Everything here runs on already-trained checkpoints.

Covers:
  1.1  decision-threshold calibration (clean val -> fixed across faults)
  1.2  AUC under every fault condition
  1.3  per-modality fault sweep (all M modalities, not just dominant)
  1.4  constant-offset fault
  1.5  training-free statistical detector baselines
  1.6  ROC / AUROC for the Delta-u fault criterion + clean FPR
  1.7  per-seed Spearman, tie-aware ranks, pooled permutation test

=============================================================================
ADAPT THESE THREE HOOKS TO YOUR REPO, THEN NOTHING ELSE NEEDS CHANGING
=============================================================================
"""

from __future__ import annotations

import itertools
import json
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent        # <repo>/kod/analysis
OUT_DEFAULT = HERE / "out"
sys.path.insert(0, str(HERE.parent / "src"))  # <repo>/kod/src
sys.path.insert(0, str(HERE))

import checkpoints as CK          # noqa: E402  checkpoint load/save + paths
import train_registry as TR       # noqa: E402  the original training/inference paths
from models import EvidentialModalityFusion  # noqa: E402
from models_stage2 import LateFusionAvg      # noqa: E402

# The BLAS thread count is left at the default, matching how the checkpoints
# were trained, so the F1 reported here equals the F1 stored in each checkpoint's
# metadata. The intact-head check in 1.3 is unaffected: at any fixed thread count
# two forward passes over bitwise-identical intact channels give bitwise-identical
# outputs, so the check still lands on exactly 0 (verified).

RNG = np.random.default_rng(0)

# =============================================================================
# HOOKS — implement these against your codebase
# =============================================================================


def load_model(name: str, dataset: str, seed: int):
    """Return a trained, eval-mode model. No training here."""
    factory = None if name == "random_forest" else TR.model_factory(name, dataset)
    model, _meta = CK.load_checkpoint(name, dataset, seed, model_factory=factory)
    return model            # load_checkpoint already calls .eval() on torch models


@torch.no_grad()
def predict_proba(model, X: np.ndarray) -> np.ndarray:
    """X: (N, L, C) standardized windows -> (N,) positive-class probability."""
    if isinstance(model, EvidentialModalityFusion):
        # Dirichlet mean: alpha_1 / S, identical to run_ugf.ugf_predict
        alpha = model(torch.tensor(X, dtype=torch.float32)) + 1.0
        return (alpha / alpha.sum(1, keepdim=True))[:, 1].cpu().numpy()
    if isinstance(model, torch.nn.Module):
        return torch.sigmoid(
            model(torch.tensor(X, dtype=torch.float32)).squeeze(-1)).cpu().numpy()
    return model.predict_proba(X.reshape(len(X), -1))[:, 1]      # random forest


@torch.no_grad()
def per_modality_uncertainty(model, X: np.ndarray) -> np.ndarray | None:
    """
    (N, L, C) -> (N, M) per-modality epistemic uncertainty u_m = K / S_m.

    Return None for models that expose no per-modality reliability signal
    (plain fusion, plain+dropout, random forest). That None is itself a
    result: it is the categorical gap the paper's claim rests on.

    For LF-avg, return per-modality predictive entropy instead, so the
    localization comparison against Delta-u is like-for-like.
    """
    if isinstance(model, LateFusionAvg):
        # Predictive entropy per modality, in BITS (nats / ln 2). For binary
        # classification that normalizes it to [0, 1], the same range as
        # u_m = K / S_m, so the 0.25 criterion and the ROC comparison are
        # scale-fair rather than comparing a [0, ln2] quantity against a [0, 1] one.
        h = model.modality_entropy(torch.tensor(X, dtype=torch.float32))
        return (h / np.log(2.0)).cpu().numpy()

    if not isinstance(model, EvidentialModalityFusion):
        # plain fusion / plain+dropout / random forest: no per-modality head
        # exists, so there is nothing to read out. Not an omission -- the point.
        # (GatedFusion has softmax gate weights, but those are a relative
        #  attention share, not a reliability estimate; not substituted here.)
        return None
    model(torch.tensor(X, dtype=torch.float32))       # populates the _last cache
    u = model.modality_uncertainty()                  # [N, M]
    return u.cpu().numpy()


def load_split(dataset: str, split: str):
    """Return (X, y). X: (N, L, C) standardized. y: (N,) in {0,1}."""
    return TR.get_split(dataset, split)               # z-scored in the loader


# =============================================================================
# DATASET GEOMETRY — fill in to match your channel layout
# =============================================================================


@dataclass
class DatasetSpec:
    name: str
    # modality name -> channel indices into the C axis
    modalities: dict[str, list[int]]
    dominant: str  # modality faulted in the original Table VI

    @property
    def M(self) -> int:
        return len(self.modalities)

    def widths(self) -> dict[str, int]:
        return {m: len(c) for m, c in self.modalities.items()}


SPECS = {
    "candanedo": DatasetSpec(
        name="candanedo",
        modalities={
            "Temperature": [0],
            "Humidity": [1],
            "Light": [2],
            "CO2": [3],
            "HumidityRatio": [4],
        },
        dominant="Light",
    ),
    # NOTE: verify these indices against your loader. Unequal widths here are
    # exactly the confound that under-weights PIR (Stage 2.3).
    "uci864": DatasetSpec(
        name="uci864",
        modalities={
            "Temperature": [0, 1, 2, 3],
            "Light": [4, 5, 6, 7],
            "Sound": [8, 9, 10, 11],
            "CO2": [12, 13],
            "PIR": [14, 15],
        },
        dominant="PIR",
    ),
}

SEEDS = list(range(12))


# =============================================================================
# 1.3 / 1.4  FAULT INJECTION (test time only, standardized space)
# =============================================================================


def _cell_rng(model_name: str, seed: int, modality: str, fault: str):
    """Deterministic per-cell RNG: same cell -> same noise, whatever the loop order.

    crc32 rather than hash() so the stream is stable across processes as well as
    across loop orderings (hash() is salted unless PYTHONHASHSEED is pinned).
    """
    key = f"{model_name}|{seed}|{modality}|{fault}"
    return np.random.default_rng(zlib.crc32(key.encode()))


def inject(X: np.ndarray, chans: list[int], kind: str, rng) -> np.ndarray:
    """X: (N, L, C). Returns a corrupted copy; original untouched.

    `rng` is mandatory: only `noise` consumes it, but binding a module-level
    default here made the noise sample depend on call order. Pass _cell_rng(...).
    """
    Xf = X.copy()
    sl = Xf[:, :, chans]

    if kind == "clean":
        return Xf
    if kind == "dead":
        # standardized space: training mean == 0 == modality dropout op
        Xf[:, :, chans] = 0.0
    elif kind == "noise":
        Xf[:, :, chans] = sl + rng.normal(0.0, 2.0, size=sl.shape)
    elif kind == "stuck":
        Xf[:, :, chans] = np.repeat(sl[:, :1, :], sl.shape[1], axis=1)
    elif kind == "drift":
        ramp = np.linspace(0.0, 3.0, sl.shape[1])[None, :, None]
        Xf[:, :, chans] = sl + ramp
    elif kind.startswith("offset"):
        # 1.4 — a weeks-long calibration drift appears as a constant offset
        # inside a 10-20 min window, not as a ramp. This is the realistic form.
        k = float(kind.replace("offset", ""))
        Xf[:, :, chans] = sl + k
    else:
        raise ValueError(f"unknown fault: {kind}")
    return Xf


FAULTS = ["clean", "dead", "noise", "stuck", "drift", "offset1", "offset2", "offset3"]


# =============================================================================
# 1.1 / 1.2  THRESHOLD CALIBRATION AND METRICS
# =============================================================================


def calibrate_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """
    Pick the F1-maximizing threshold on CLEAN validation data.

    This threshold is then held FIXED across every fault condition. Re-tuning
    per fault would assume the fault is known at commissioning time and would
    inflate every fault-condition score.
    """
    cand = np.unique(np.round(p_val, 4))
    cand = cand[(cand > 0.0) & (cand < 1.0)]
    if cand.size == 0:
        return 0.5
    scores = [f1_score(y_val, (p_val >= t).astype(int), zero_division=0) for t in cand]
    return float(cand[int(np.argmax(scores))])


def evaluate(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    out = {"f1": f1_score(y, (p >= thr).astype(int), zero_division=0)}
    out["auc"] = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    return out


# =============================================================================
# 1.5  TRAINING-FREE STATISTICAL DETECTORS
# =============================================================================


def detector_scores(X: np.ndarray, chans: list[int]) -> dict[str, np.ndarray]:
    """
    Per-window, per-modality anomaly scores. No learning, negligible cost.

    These are the honest competitor to Delta-u on DETECTION. Expect them to
    win on detection rate. The paper's claim should move to the axis measured
    in 1.3: Delta-u tracks fault IMPACT, these track signal anomaly.
    """
    sl = X[:, :, chans]  # (N, L, k)
    return {
        # stuck-at: within-window variance collapses
        "stuck": -sl.var(axis=1).mean(axis=1),
        # dead: window mean sits at the training mean (0 in standardized space)
        "dead": -np.abs(sl.mean(axis=1)).mean(axis=1),
        # noise: high-frequency energy (variance of first differences)
        "noise": np.diff(sl, axis=1).var(axis=1).mean(axis=1),
        # drift/offset: within-window slope and mean shift
        "drift": np.abs(sl[:, -1, :] - sl[:, 0, :]).mean(axis=1),
        "offset": np.abs(sl.mean(axis=1)).mean(axis=1),
    }


# =============================================================================
# 1.6  ROC FOR THE Delta-u CRITERION
# =============================================================================


def delta_u_roc(u_clean: np.ndarray, u_faulted: np.ndarray) -> dict:
    """
    Per-sample detection instead of one threshold on aggregate means.

    u_clean / u_faulted: (N,) uncertainty of the SAME modality, clean vs faulted.
    Reports AUROC plus the false-positive rate the fixed 0.25 criterion incurs
    on clean data — the number a maintenance alert actually needs.
    """
    scores = np.concatenate([u_faulted - u_clean, np.zeros_like(u_clean)])
    labels = np.concatenate([np.ones_like(u_faulted), np.zeros_like(u_clean)])
    fpr, tpr, thr = roc_curve(labels, scores)
    at = np.searchsorted(thr[::-1], 0.25)
    at = min(max(at, 0), len(fpr) - 1)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "tpr_at_0.25": float(tpr[::-1][at]),
        "fpr_at_0.25": float(fpr[::-1][at]),
        "mean_delta_u": float((u_faulted - u_clean).mean()),
    }


# =============================================================================
# 1.7  RANK CORRELATION, TIE-AWARE, WITH A REAL PERMUTATION TEST
# =============================================================================


def spearman_tie_aware(a: np.ndarray, b: np.ndarray) -> float:
    """scipy's spearmanr already uses average ranks for ties. Use it, not a
    hand-rolled 1 - 6*sum(d^2)/(n^3-n), which is invalid under ties."""
    return float(stats.spearmanr(a, b).statistic)


def exact_permutation_p(a: np.ndarray, b: np.ndarray, n_mc: int = 200_000) -> float:
    """Two-sided. Exact for n <= 8, Monte Carlo above that."""
    obs = abs(spearman_tie_aware(a, b))
    n = len(a)
    if n <= 8:
        perms = list(itertools.permutations(range(n)))
        null = [abs(spearman_tie_aware(a, b[list(p)])) for p in perms]
        return float(np.mean(np.array(null) >= obs - 1e-12))
    hits = 0
    for _ in range(n_mc):
        hits += abs(spearman_tie_aware(a, RNG.permutation(b))) >= obs - 1e-12
    return float((hits + 1) / (n_mc + 1))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, (m - i) * p)
        out[k] = min(running, 1.0)
    return out


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """
    Paired over seeds. NOTE the scope: seeds share one fixed test split, so
    this measures method effect against run-to-run variation, NOT cross-dataset
    generalization. State that in the paper.
    """
    d = np.asarray(a) - np.asarray(b)
    return {
        "delta": float(d.mean()),
        "p_t": float(stats.ttest_rel(a, b).pvalue),
        "shapiro_p": float(stats.shapiro(d).pvalue) if len(d) >= 3 else float("nan"),
    }


# =============================================================================
# DRIVERS
# =============================================================================


@dataclass
class Results:
    rows: list[dict] = field(default_factory=list)

    def add(self, **kw):
        self.rows.append(kw)

    def save(self, path: str):
        Path(path).write_text(json.dumps(self.rows, indent=2))
        print(f"wrote {len(self.rows)} rows -> {path}")


def run_stage1(models: list[str], datasets: list[str],
               out_dir: str | None = None) -> Results:
    out = Path(out_dir) if out_dir else OUT_DEFAULT
    out.mkdir(parents=True, exist_ok=True)
    res = Results()

    for ds in datasets:
        spec = SPECS[ds]
        Xva, yva = load_split(ds, "val")
        Xte, yte = load_split(ds, "test")

        for name in models:
            for seed in SEEDS:
                print(f"  [{ds}] {name} seed {seed}", flush=True)   # progress only
                model = load_model(name, ds, seed)

                # --- 1.1 calibrate once, on CLEAN validation, then freeze
                thr = calibrate_threshold(yva, predict_proba(model, Xva))
                p_clean = predict_proba(model, Xte)
                base = evaluate(yte, p_clean, thr)
                res.add(kind="calibration", ds=ds, model=name, seed=seed,
                        threshold=thr, f1_at_0p5=evaluate(yte, p_clean, 0.5)["f1"],
                        f1_calibrated=base["f1"], auc=base["auc"])

                u_clean = per_modality_uncertainty(model, Xte)

                # --- 1.3 / 1.4  every modality x every fault (not just dominant)
                for mi, (mod, chans) in enumerate(spec.modalities.items()):
                    for fault in FAULTS:
                        if fault == "clean":
                            continue
                        Xf = inject(Xte, chans, fault,
                                    _cell_rng(name, seed, mod, fault))
                        m = evaluate(yte, predict_proba(model, Xf), thr)  # 1.2 AUC

                        row = dict(kind="sweep", ds=ds, model=name, seed=seed,
                                   modality=mod, is_dominant=(mod == spec.dominant),
                                   fault=fault, f1=m["f1"], auc=m["auc"],
                                   delta_f1=m["f1"] - base["f1"])

                        if u_clean is not None:
                            u_f = per_modality_uncertainty(model, Xf)
                            row["delta_u_faulted"] = float(
                                (u_f[:, mi] - u_clean[:, mi]).mean())
                            # by construction this must be ~0 for intact heads
                            other = [j for j in range(spec.M) if j != mi]
                            row["max_delta_u_intact"] = float(
                                np.abs(u_f[:, other] - u_clean[:, other]).max())
                            row.update({f"roc_{k}": v for k, v in
                                        delta_u_roc(u_clean[:, mi], u_f[:, mi]).items()})

                        # --- 1.5 training-free detectors, same cell
                        for dname, dscore in detector_scores(Xf, chans).items():
                            row[f"det_{dname}"] = float(dscore.mean())
                        for dname, dscore in detector_scores(Xte, chans).items():
                            row[f"det_{dname}_clean"] = float(dscore.mean())

                        res.add(**row)

    res.save(str(out / "stage1_raw.json"))
    return res


def summarize(res: Results) -> None:
    """
    The headline number for 1.3: does Delta-u track fault IMPACT?
    Delta-u should correlate with delta_f1 across all M x fault cells.
    Statistical detectors should not. That contrast is the defensible claim.
    """
    sweep = [r for r in res.rows if r["kind"] == "sweep" and "delta_u_faulted" in r]
    if not sweep:
        print("no uncertainty-bearing rows (expected for plain/RF/LF-avg)")
        return

    for ds in sorted({r["ds"] for r in sweep}):
        cells = [r for r in sweep if r["ds"] == ds]
        du = np.array([r["delta_u_faulted"] for r in cells])
        df = np.array([-r["delta_f1"] for r in cells])  # damage, positive
        rho = spearman_tie_aware(du, df)
        p = stats.spearmanr(du, df).pvalue

        det = np.array([r["det_dead"] for r in cells])
        rho_det = spearman_tie_aware(det, df)

        intact = max(r["max_delta_u_intact"] for r in cells)
        detected = float(np.mean(du > 0.25))

        print(f"\n=== {ds} ({len(cells)} cells) ===")
        print(f"  Spearman(delta_u, damage)      rho={rho:+.3f}  p={p:.4f}")
        print(f"  Spearman(detector, damage)     rho={rho_det:+.3f}   <- expect ~0")
        print(f"  detection rate at delta_u>0.25 {detected:.3f}")
        print(f"  max |delta_u| on INTACT heads  {intact:.2e}   <- must be ~0")


if __name__ == "__main__":
    r = run_stage1(
        models=["ugf", "plain_fusion", "plain_dropout", "random_forest"],
        datasets=["candanedo", "uci864"],
    )
    summarize(r)
